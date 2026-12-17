#!/usr/bin/env python3
"""Invariants and property proofs for RX 7800 XT Universal Expert Source, Direct Prefetch & Residency.

Covers R53 Stream 6 (Model-Agnostic & Quant-Agnostic Universal Expert Source Pipeline):
  1. Dynamic env hygiene across all four owned files:
     - Zero `static const ... getenv(` and zero raw `atoi(` / `std::atoi(`.
     - Shared `expert_source_env_bool` / `expert_source_env_size` backed by `parse_env_long`.
     - Dynamic `cold_overlap_env()` and `fetch_pvm_enabled()` without permanent static latching.
  2. Zero-byte I/O, copy, and null-pointer guards:
     - `pread_full`, `warm_scored`, `io_worker`, `ExpertSource::copy_blob`, `ExpertSource::copy_blobs`.
     - `prefetch`, `prefetch_begin`, `claim_todo`, `wait_landed`, `fill_many`,
       `drop_mapping_verified`, `begin_startup_unbuffered`.
     - `stage_exchange`, `validate_resident_swap`, `commit_exchanges`, `commit_copies`,
       `commit_flip`, `ram_stage`, `ram_worker`.
  3. O(1)/O(log N) lookup, allocation elimination, lock-free fast-paths, and safe teardown:
     - `zc_roles()` O(log N) binary search + O(1) bounds reject on sorted/unique `zc_keys_`.
     - `claim_todo()` skips `cached_bytes()` on resident/override experts and avoids duplicate `stage_of_.find`.
     - `FetchWorkerPool` bounded `Batch` free-list recycling with acquire/release `finished` fence and O(1) swap-and-pop `wait_async`.
     - `warm_scored()` pre-filters/sorts outside `io_mu_` and uses O(1) `io_dedup_get` set cleaned up in `io_stop()`.
     - `ram_stage()` / `ram_queued()` / `ram_install()` / `ram_stop()` lock-free `g_ram_active_jobs` fast-path,
       O(1) `active_keys`, O(N) in-place compaction (no `ram_jobs_.erase`), buffer recycling, and clean teardown.
     - Single-pass `device_alias()` and `blob_stable()` without redundant `pinned()` / `blob()` re-entry.
     - `FileExpertSource::close()` queries live copy events before `cudaEventSynchronize`.
  4. Property proofs:
     - Sorted/unique `zc_keys_` binary search matches linear scan across 500 random routings.
     - In-place `ram_install` compaction matches erase-in-loop across 500 random queues.
     - `warm_scored` pre-filter + O(1) dedup matches reference O(N*M) admission across 500 random schedules.
     - `FetchWorkerPool::wait_async` swap-and-pop matches linear erase across 500 random async lifecycles.
"""
from __future__ import annotations

import bisect
import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "engine" / "src" / "core"
EXPERT_SOURCE_CPP = CORE / "expert_source.cpp"
FILE_IO_INL = CORE / "expert_source_file_io.inl"
PREFETCH_DIRECT_INL = CORE / "expert_source_prefetch_direct.inl"
RESIDENT_INL = CORE / "expert_source_resident.inl"

OWNED_FILES = [
    EXPERT_SOURCE_CPP,
    FILE_IO_INL,
    PREFETCH_DIRECT_INL,
    RESIDENT_INL,
]


def _extract_fn(text: str, signature_prefix: str) -> str:
    idx = text.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"Function not found: {signature_prefix}")
    brace = text.find("{", idx)
    if brace < 0:
        raise AssertionError(f"Opening brace not found for: {signature_prefix}")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"Unbalanced braces for: {signature_prefix}")


class TestExpertSourceEnvHygiene(unittest.TestCase):
    def test_zero_static_const_getenv_and_zero_raw_atoi(self) -> None:
        static_const_getenv = re.compile(
            r"static\s+const\b[^;]*\b(?:std::)?getenv\s*\("
        )
        raw_atoi = re.compile(r"\b(?:std::)?atoi\s*\(")
        for path in OWNED_FILES:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                static_const_getenv.search(text),
                f"Forbidden static const getenv in {path.name}",
            )
            self.assertIsNone(
                raw_atoi.search(text),
                f"Forbidden raw atoi() in {path.name}",
            )

    def test_shared_env_helpers_use_parse_env_long(self) -> None:
        text = EXPERT_SOURCE_CPP.read_text(encoding="utf-8")
        fn_bool = _extract_fn(text, "inline bool expert_source_env_bool(")
        fn_size = _extract_fn(text, "inline size_t expert_source_env_size(")
        self.assertIn("parse_env_long(", fn_bool)
        self.assertIn("parse_env_long(", fn_size)

    def test_prefetch_direct_env_readers_are_dynamic(self) -> None:
        text = PREFETCH_DIRECT_INL.read_text(encoding="utf-8")
        self.assertNotIn("cached_cold_overlap_env", text)
        self.assertNotIn("cached_fetch_pvm_enabled", text)
        fn_cold = _extract_fn(text, "inline int cold_overlap_env()")
        fn_pvm = _extract_fn(text, "inline bool fetch_pvm_enabled()")
        self.assertNotIn("static ", fn_cold)
        self.assertNotIn("static ", fn_pvm)
        self.assertIn("parse_env_long(", fn_cold)
        self.assertIn("expert_source_env_bool(", fn_pvm)

    def test_ram_stage_parses_env_outside_lock(self) -> None:
        text = RESIDENT_INL.read_text(encoding="utf-8")
        fn = _extract_fn(text, "bool FileExpertSource::ram_stage(")
        env_pos = fn.find('expert_source_env_size("STRATA_RAM_ADAPT_QUEUE"')
        lock_pos = fn.find("std::lock_guard<std::mutex> lk(ram_mu_);")
        self.assertGreater(env_pos, 0)
        self.assertGreater(lock_pos, env_pos)


class TestZeroByteAndNullGuards(unittest.TestCase):
    def test_file_io_zero_byte_and_null_guards(self) -> None:
        text = FILE_IO_INL.read_text(encoding="utf-8")
        pread_fn = _extract_fn(text, "bool pread_full(")
        self.assertIn("if (n == 0)", pread_fn)

        warm_fn = _extract_fn(text, "void FileExpertSource::warm_scored(")
        self.assertIn("experts == nullptr", warm_fn)
        self.assertIn("if (bytes == 0) return;", warm_fn)

        worker_fn = _extract_fn(text, "void FileExpertSource::io_worker()")
        self.assertIn("layer_blob_bytes_[(size_t) layer] == 0", worker_fn)
        self.assertIn("sp[i].n == 0", worker_fn)

        copy_blob_fn = _extract_fn(text, "bool ExpertSource::copy_blob(")
        self.assertIn("if (bytes == 0) return true;", copy_blob_fn)

        copy_blobs_fn = _extract_fn(text, "bool ExpertSource::copy_blobs(")
        self.assertIn("if (n == 0) return true;", copy_blobs_fn)
        self.assertIn(
            "if (layers == nullptr || experts == nullptr || dst == nullptr) return false;",
            copy_blobs_fn,
        )

    def test_prefetch_direct_zero_byte_and_null_guards(self) -> None:
        text = PREFETCH_DIRECT_INL.read_text(encoding="utf-8")
        pf_fn = _extract_fn(text, "void FileExpertSource::prefetch(")
        self.assertIn("experts == nullptr", pf_fn)

        pfb_fn = _extract_fn(text, "int64_t FileExpertSource::prefetch_begin(")
        self.assertIn("experts == nullptr", pfb_fn)
        self.assertIn("if (pending != nullptr)", pfb_fn)

        claim_fn = _extract_fn(text, "void FileExpertSource::claim_todo(")
        self.assertIn("experts == nullptr", claim_fn)

        wait_fn = _extract_fn(text, "int64_t FileExpertSource::wait_landed(")
        self.assertIn("experts == nullptr || state == nullptr", wait_fn)

        fill_fn = _extract_fn(text, "void FileExpertSource::fill_many(")
        self.assertIn("if (role_bytes_[i] == 0) continue;", fill_fn)
        self.assertIn("if (!ranges.empty())", fill_fn)

        drop_v = _extract_fn(text, "bool FileExpertSource::drop_mapping_verified(")
        self.assertIn("layer_blob_bytes_[0] == 0", drop_v)

        begin_ub = _extract_fn(text, "bool FileExpertSource::begin_startup_unbuffered(")
        self.assertIn("layer_blob_bytes_[0] == 0", begin_ub)

    def test_resident_zero_byte_and_empty_staged_guards(self) -> None:
        text = RESIDENT_INL.read_text(encoding="utf-8")
        stage_fn = _extract_fn(text, "bool FileExpertSource::stage_exchange(")
        self.assertIn("if (bbytes == 0) return false;", stage_fn)

        val_fn = _extract_fn(text, "bool FileExpertSource::validate_resident_swap(")
        self.assertIn("bytes > 0", val_fn)

        for sig in (
            "int64_t FileExpertSource::commit_exchanges()",
            "void FileExpertSource::commit_copies()",
            "int64_t FileExpertSource::commit_flip()",
        ):
            fn = _extract_fn(text, sig)
            self.assertIn("if (staged_.empty())", fn, f"Missing empty-staged fast-path in {sig}")
            self.assertIn("x.bytes > 0", fn, f"Missing zero-byte memcpy guard in {sig}")

        rw_fn = _extract_fn(text, "void FileExpertSource::ram_worker()")
        self.assertIn("if (bytes == 0)", rw_fn)


class TestLookupAllocationAndLockOptimizations(unittest.TestCase):
    def test_zc_roles_uses_binary_search_and_range_guard(self) -> None:
        text = PREFETCH_DIRECT_INL.read_text(encoding="utf-8")
        claim_fn = _extract_fn(text, "void FileExpertSource::claim_todo(")
        self.assertIn("std::sort(zc_keys_.begin(), zc_keys_.end());", claim_fn)
        self.assertIn("std::unique(zc_keys_.begin(), zc_keys_.end())", claim_fn)
        self.assertIn("if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy: skip mincore()", claim_fn)
        self.assertIn("const bool claimed = claim_stage(key, v, fill);", claim_fn)

        zc_fn = _extract_fn(text, "bool FileExpertSource::zc_roles(")
        self.assertIn("p == nullptr", zc_fn)
        self.assertIn("key < zc_keys_.front() || key > zc_keys_.back()", zc_fn)
        self.assertIn("std::binary_search(zc_keys_.begin(), zc_keys_.end(), key)", zc_fn)
        self.assertNotIn("std::find(", zc_fn)

    def test_wait_landed_skips_mutex_when_no_pending(self) -> None:
        text = PREFETCH_DIRECT_INL.read_text(encoding="utf-8")
        fn = _extract_fn(text, "int64_t FileExpertSource::wait_landed(")
        check_pos = fn.find("if (!any_pending) return 0;")
        lock_pos = fn.find("std::unique_lock<std::mutex> lk(stage_mu_);")
        self.assertGreater(check_pos, 0)
        self.assertGreater(lock_pos, check_pos)

    def test_fetch_worker_pool_recycles_batches_and_swap_pops(self) -> None:
        text = PREFETCH_DIRECT_INL.read_text(encoding="utf-8")
        self.assertIn("free_batches_", text)
        self.assertIn("wait_and_recycle(", text)
        self.assertIn("finished.store(true, std::memory_order_release);", text)
        start_fn = _extract_fn(text, "void start_async(")
        self.assertIn("if (!b) return;", start_fn)
        wait_fn = _extract_fn(text, "bool wait_async(")
        self.assertIn("active_async_.pop_back();", wait_fn)
        self.assertNotIn("active_async_.erase(", wait_fn)

    def test_warm_scored_uses_o1_dedup_and_clean_teardown(self) -> None:
        text = FILE_IO_INL.read_text(encoding="utf-8")
        warm_fn = _extract_fn(text, "void FileExpertSource::warm_scored(")
        self.assertIn("io_dedup_get(this)", warm_fn)
        self.assertIn("dedup->insert(job_key)", warm_fn)
        filter_pos = warm_fn.find("if (cand_n == 0) return;")
        lock_pos = warm_fn.find("std::lock_guard<std::mutex> lk(io_mu_);")
        self.assertGreater(filter_pos, 0)
        self.assertGreater(lock_pos, filter_pos)

        stop_fn = _extract_fn(text, "void FileExpertSource::io_stop()")
        self.assertIn("io_dedup_erase(this);", stop_fn)

        close_fn = _extract_fn(text, "void FileExpertSource::close()")
        self.assertIn("cudaEventQuery((cudaEvent_t) stage_ev_[i]) == cudaErrorNotReady", close_fn)

    def test_ram_queue_lockfree_fastpath_o1_lookup_and_compaction(self) -> None:
        text = RESIDENT_INL.read_text(encoding="utf-8")
        queued_fn = _extract_fn(text, "bool FileExpertSource::ram_queued(")
        self.assertIn("g_ram_active_jobs.load(std::memory_order_acquire) == 0", queued_fn)
        self.assertIn("aux->active_keys.count(key)", queued_fn)

        install_fn = _extract_fn(text, "int64_t FileExpertSource::ram_install(")
        self.assertIn("g_ram_active_jobs.load(std::memory_order_acquire) == 0", install_fn)
        self.assertNotIn("ram_jobs_.erase(", install_fn)
        self.assertIn("ram_jobs_.resize(w);", install_fn)
        self.assertIn("aux->free_bufs.push_back(", install_fn)

        stop_fn = _extract_fn(text, "void FileExpertSource::ram_stop()")
        self.assertIn("ram_aux_erase(this);", stop_fn)

    def test_device_alias_and_blob_stable_single_pass(self) -> None:
        text = RESIDENT_INL.read_text(encoding="utf-8")
        da_fn = _extract_fn(text, "const uint8_t* FileExpertSource::device_alias(")
        self.assertNotIn("pinned(layer, expert)", da_fn)

        bs_fn = _extract_fn(text, "const uint8_t* FileExpertSource::blob_stable(")
        self.assertIn("if (const uint8_t* res = resident_blob(index))", bs_fn)


class TestAlgorithmicPropertyProofs(unittest.TestCase):
    def test_zc_keys_binary_search_equivalence(self) -> None:
        rng = random.Random(530601)
        for _ in range(500):
            raw = [rng.randint(0, 2000) for _ in range(rng.randint(0, 64))]
            sorted_unique = sorted(set(raw))
            for q in [rng.randint(-5, 2005) for _ in range(20)]:
                ref = q in raw
                if not sorted_unique or q < sorted_unique[0] or q > sorted_unique[-1]:
                    opt = False
                else:
                    pos = bisect.bisect_left(sorted_unique, q)
                    opt = pos < len(sorted_unique) and sorted_unique[pos] == q
                self.assertEqual(opt, ref)

    def test_ram_install_compaction_equivalence(self) -> None:
        rng = random.Random(530602)
        for _ in range(500):
            # (id, state) where state >= 2 is finished
            jobs = [(i, rng.choice([0, 1, 2, 3])) for i in range(rng.randint(0, 48))]
            # Reference erase-in-loop
            ref_rem = list(jobs)
            ref_done = []
            i = 0
            while i < len(ref_rem):
                if ref_rem[i][1] >= 2:
                    ref_done.append(ref_rem.pop(i))
                else:
                    i += 1
            # Single-pass compaction
            opt_rem = list(jobs)
            opt_done = []
            w = 0
            for r in range(len(opt_rem)):
                if opt_rem[r][1] >= 2:
                    opt_done.append(opt_rem[r])
                else:
                    if w != r:
                        opt_rem[w] = opt_rem[r]
                    w += 1
            opt_rem = opt_rem[:w]
            self.assertEqual(opt_done, ref_done)
            self.assertEqual(opt_rem, ref_rem)

    def test_warm_scored_prefilter_and_o1_dedup_equivalence(self) -> None:
        rng = random.Random(530603)
        for _ in range(500):
            n_expert = 128
            layer = rng.randint(0, 31)
            bytes_per_blob = 1_048_576
            budget = rng.randint(1, 20) * bytes_per_blob
            minconf = 0.35
            sort_conf = rng.choice([False, True])
            n = rng.randint(0, 32)
            experts = [rng.randint(-2, n_expert + 2) for _ in range(n)]
            conf = [rng.random() for _ in range(n)]
            resident = {rng.randint(0, n_expert - 1) for _ in range(rng.randint(0, 64))}
            initial_jobs = [(layer, rng.randint(0, n_expert - 1)) for _ in range(rng.randint(0, 10))]

            # Reference algorithm
            ref_jobs = list(initial_jobs)
            ref_q_bytes = len(ref_jobs) * bytes_per_blob
            ref_win_bytes = 0
            order = list(range(n))
            if sort_conf and n > 1:
                order.sort(key=lambda idx: conf[idx], reverse=True)
            for j in order:
                e = experts[j]
                if e < 0 or e >= n_expert or e in resident:
                    continue
                pressure = min(1.0, ref_q_bytes / max(1, budget))
                bar = minconf + (1.0 - minconf) * pressure
                if conf[j] < bar:
                    continue
                if ref_win_bytes + bytes_per_blob > budget:
                    continue
                if any(ql == layer and qe == e for ql, qe in ref_jobs):
                    continue
                ref_jobs.append((layer, e))
                ref_q_bytes += bytes_per_blob
                ref_win_bytes += bytes_per_blob

            # Optimized pre-filter + O(1) dedup algorithm
            opt_jobs = list(initial_jobs)
            opt_dedup = {ql * n_expert + qe for ql, qe in opt_jobs}
            opt_q_bytes = len(opt_jobs) * bytes_per_blob
            opt_win_bytes = 0
            cands = [j for j in range(n) if 0 <= experts[j] < n_expert and experts[j] not in resident]
            if sort_conf and len(cands) > 1:
                cands.sort(key=lambda idx: conf[idx], reverse=True)
            for j in cands:
                e = experts[j]
                pressure = min(1.0, opt_q_bytes / max(1, budget))
                bar = minconf + (1.0 - minconf) * pressure
                if conf[j] < bar:
                    continue
                if opt_win_bytes + bytes_per_blob > budget:
                    continue
                key = layer * n_expert + e
                if key in opt_dedup:
                    continue
                opt_dedup.add(key)
                opt_jobs.append((layer, e))
                opt_q_bytes += bytes_per_blob
                opt_win_bytes += bytes_per_blob

            self.assertEqual(opt_jobs, ref_jobs)

    def test_wait_async_swap_and_pop_equivalence(self) -> None:
        rng = random.Random(530604)
        for _ in range(500):
            ref: dict[int, int] = {}
            opt: list[tuple[int, int]] = []
            for step in range(40):
                owner = rng.randint(0, 7)
                if rng.random() < 0.55:
                    batch_id = step + 1
                    ref[owner] = batch_id
                    updated = False
                    for idx, (k, _) in enumerate(opt):
                        if k == owner:
                            opt[idx] = (owner, batch_id)
                            updated = True
                            break
                    if not updated:
                        opt.append((owner, batch_id))
                else:
                    ref_val = ref.pop(owner, None)
                    opt_val = None
                    for idx in range(len(opt)):
                        if opt[idx][0] == owner:
                            opt_val = opt[idx][1]
                            if idx + 1 < len(opt):
                                opt[idx] = opt[-1]
                            opt.pop()
                            break
                    self.assertEqual(opt_val, ref_val)
            self.assertEqual(dict(opt), ref)


if __name__ == "__main__":
    unittest.main()
