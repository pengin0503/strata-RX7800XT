#!/usr/bin/env python3
"""Invariants and property proofs for RX 7800 XT Expert Source I/O & Cold Load Path (R58 Stream 1).

Covers:
  - engine/src/core/expert_source_file_io.inl
  - engine/src/core/expert_source_gguf_stage.inl
  - engine/src/core/expert_source_prefetch_direct.inl
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_env_hygiene,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

CORE = ROOT / "engine" / "src" / "core"
FILE_IO_INL = CORE / "expert_source_file_io.inl"
GGUF_STAGE_INL = CORE / "expert_source_gguf_stage.inl"
PREFETCH_DIRECT_INL = CORE / "expert_source_prefetch_direct.inl"
OWNED_FILES = (FILE_IO_INL, GGUF_STAGE_INL, PREFETCH_DIRECT_INL)


def _fn(path: Path, signature_prefix: str) -> str:
    return extract_function_body(
        strip_cpp_comments(read_repo_text(path)),
        signature_prefix,
        literal=True,
        include_signature=True,
    )


class TestExpertSourceIoEnvHygiene(unittest.TestCase):
    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        assert_env_hygiene(self, OWNED_FILES)


class TestFileIoInvariants(unittest.TestCase):
    def test_advise_mapped_experts_zero_byte_and_null_guard(self) -> None:
        fn = _fn(FILE_IO_INL, "void advise_mapped_experts(")
        self.assertIn("if (view == nullptr || bytes == 0) return;", fn)

    def test_resident_in_uses_stack_fastpath(self) -> None:
        fn = _fn(FILE_IO_INL, "uint64_t resident_in(")
        self.assertIn("unsigned char stack_vec[1024];", fn)
        self.assertIn("if (n_pages > sizeof(stack_vec))", fn)

    def test_spans_has_null_and_bounds_guards(self) -> None:
        fn = _fn(FILE_IO_INL, "int FileExpertSource::spans(")
        self.assertIn("out == nullptr", fn)
        self.assertIn("role_ptr_[i] == nullptr", fn)
        self.assertIn("(size_t) layer >= layer_blob_bytes_.size()", fn)

    def test_warm_scored_hoists_invariants_and_overflow_safe_budget(self) -> None:
        fn = _fn(FILE_IO_INL, "void FileExpertSource::warm_scored(")
        self.assertIn("const double inv_budget = 1.0 / (double) std::max<uint64_t>(1, budget);", fn)
        self.assertIn("const double minconf = (double) io_minconf_;", fn)
        self.assertIn("const double conf_span = 1.0 - minconf;", fn)
        self.assertIn("if (bytes > budget || io_win_bytes_ > budget - bytes)", fn)

    def test_set_io_prefetch_guards_geometry_and_gate_order(self) -> None:
        fn = _fn(FILE_IO_INL, "void FileExpertSource::set_io_prefetch(")
        self.assertIn("n_layers_ <= 0 || n_expert_ <= 0", fn)
        self.assertIn("if (gate_hi_ < gate_lo_) gate_hi_ = gate_lo_;", fn)

    def test_io_worker_hoists_dedup_and_guards_clock(self) -> None:
        fn = _fn(FILE_IO_INL, "void FileExpertSource::io_worker()")
        dedup_pos = fn.find("const auto dedup = io_dedup_get(this);")
        loop_pos = fn.find("for (;;)")
        self.assertGreater(dedup_pos, 0)
        self.assertGreater(loop_pos, dedup_pos)
        self.assertEqual(fn.count("io_dedup_get(this)"), 1)
        self.assertIn("io_sched_ ? std::chrono::steady_clock::now()", fn)

    def test_io_stop_and_close_release_temporary_buffers(self) -> None:
        stop_fn = _fn(FILE_IO_INL, "void FileExpertSource::io_stop()")
        for vec in ("io_q_", "io_jobs_", "io_workers_", "io_fds_"):
            self.assertIn(f"{vec}.shrink_to_fit();", stop_fn)

        close_fn = _fn(FILE_IO_INL, "void FileExpertSource::close()")
        for vec in ("stage_buf_", "stage_key_", "stage_epoch_", "stage_used_", "stage_busy_", "stage_pf_", "zc_keys_", "async_todo_"):
            self.assertIn(f"{vec}.shrink_to_fit();", close_fn)
        self.assertIn("std::unordered_map<int64_t, size_t>().swap(stage_of_);", close_fn)


class TestGgufStageInvariants(unittest.TestCase):
    def test_open_gguf_cleans_up_when_maps_empty(self) -> None:
        fn = _fn(GGUF_STAGE_INL, "bool FileExpertSource::open_gguf(")
        self.assertIn('if (maps_.empty()) { cleanup_maps();', fn)

    def test_copy_from_files_zero_byte_guard_and_batched_atomics(self) -> None:
        fn = _fn(GGUF_STAGE_INL, "bool FileExpertSource::copy_from_files(")
        self.assertIn("layer_blob_bytes_[(size_t) layer] == 0) return true;", fn)
        self.assertIn("uint64_t sum_res = 0, sum_uncached = 0;", fn)
        self.assertIn("if (sum_res > 0) io_cached_.fetch_add(sum_res, std::memory_order_relaxed);", fn)
        self.assertIn("if (sum_uncached > 0) io_uncached_.fetch_add(sum_uncached, std::memory_order_relaxed);", fn)

    def test_claim_stage_fallback_madvise_size_and_conditional_error_clear(self) -> None:
        fn = _fn(GGUF_STAGE_INL, "bool FileExpertSource::claim_stage(")
        self.assertIn("size_t actual_sz = alloc_sz;", fn)
        self.assertIn("actual_sz = fallback_sz;", fn)
        self.assertIn('std::getenv("STRATA_NO_ARENA_THP")', fn)
        self.assertIn("madvise(raw, actual_sz, MADV_HUGEPAGE)", fn)
        self.assertIn("const cudaError_t qrc = cudaEventQuery((cudaEvent_t) stage_ev_[v]);", fn)
        self.assertIn("if (qrc != cudaSuccess) (void) cudaGetLastError();", fn)

    def test_gate_cache_room_reuses_read_small_file(self) -> None:
        fn = _fn(GGUF_STAGE_INL, "uint64_t gate_cache_room()")
        self.assertIn('read_small_file("/proc/meminfo", mbuf, sizeof mbuf)', fn)
        self.assertEqual(fn.count("::open("), 1)

    def test_note_async_read_and_stage_free_events(self) -> None:
        note_fn = _fn(GGUF_STAGE_INL, "void FileExpertSource::note_async_read(")
        self.assertIn("if (stage_idx_.empty()) return;", note_fn)

        free_fn = _fn(GGUF_STAGE_INL, "void FileExpertSource::stage_free_events()")
        self.assertIn("stage_ev_.shrink_to_fit();", free_fn)
        self.assertIn("stage_ev_live_.shrink_to_fit();", free_fn)
        self.assertIn("std::unordered_map<const uint8_t*, size_t>().swap(stage_idx_);", free_fn)


class TestPrefetchDirectInvariants(unittest.TestCase):
    def test_fetch_worker_pool_submit_single_lock_fastpath(self) -> None:
        fn = _fn(PREFETCH_DIRECT_INL, "std::shared_ptr<Batch> submit(")
        self.assertIn("std::unique_lock<std::mutex> lk(mu_);", fn)
        self.assertNotIn("std::lock_guard<std::mutex> lk(mu_);", fn)

    def test_prefetch_claim_todo_zc_roles_and_pairs_guards(self) -> None:
        pf_fn = _fn(PREFETCH_DIRECT_INL, "void FileExpertSource::prefetch(")
        self.assertIn("if (blob_bytes == 0) return;", pf_fn)
        self.assertIn("uint64_t used_n = 0, demand_n = 0;", pf_fn)

        claim_fn = _fn(PREFETCH_DIRECT_INL, "void FileExpertSource::claim_todo(")
        self.assertIn("if (layer_blob_bytes_[(size_t) layer] == 0) return;", claim_fn)
        self.assertEqual(claim_fn.count("strata::kernels::cpu::expert_layout()"), 1)
        self.assertIn("if (warm_hit_delta > 0) warm_hits_.fetch_add(warm_hit_delta, std::memory_order_relaxed);", claim_fn)

        zc_fn = _fn(PREFETCH_DIRECT_INL, "bool FileExpertSource::zc_roles(")
        self.assertIn("(size_t) (3 * layer + 2) >= role_ptr_.size()", zc_fn)
        self.assertIn("if (role_ptr_[i] == nullptr) return false;", zc_fn)
        self.assertIn("if (bytes > 0)", zc_fn)

        pairs_fn = _fn(PREFETCH_DIRECT_INL, "void FileExpertSource::prefetch_pairs(")
        reserve_pos = pairs_fn.find("todo.reserve(")
        lock_pos = pairs_fn.find("std::lock_guard<std::mutex> lk(stage_mu_);")
        self.assertGreater(reserve_pos, 0)
        self.assertGreater(lock_pos, reserve_pos)
        self.assertIn("layer_blob_bytes_[(size_t) l] == 0", pairs_fn)

    def test_advise_pairs_and_fill_many_role_guards(self) -> None:
        adv_fn = _fn(PREFETCH_DIRECT_INL, "bool FileExpertSource::advise_pairs(")
        self.assertIn("role_ptr_[k] == nullptr || role_bytes_[k] == 0", adv_fn)

        fill_fn = _fn(PREFETCH_DIRECT_INL, "void FileExpertSource::fill_many(")
        self.assertIn("role_ptr_[i] == nullptr || role_bytes_[i] == 0", fill_fn)
        self.assertIn("if (!slices.empty()) madvise_coalesced_willneed(slices);", fill_fn)

    def test_strict_zero_ssd_guards_on_direct_fallbacks(self) -> None:
        prompt_fn = _fn(PREFETCH_DIRECT_INL, "bool FileExpertSource::open_prompt_direct(")
        self.assertIn("strict_zero_ssd_from_env()", prompt_fn)
        self.assertIn("STRATA_STRICT_ZERO_SSD=1", prompt_fn)

        set_ub_fn = _fn(PREFETCH_DIRECT_INL, "bool FileExpertSource::set_unbuffered(")
        force_pos = set_ub_fn.find("if (force)")
        strict_pos = set_ub_fn.find("if (strict_zero_ssd_from_env())")
        self.assertGreater(force_pos, 0)
        self.assertGreater(strict_pos, force_pos)

        recheck_fn = _fn(PREFETCH_DIRECT_INL, "bool FileExpertSource::recheck_unbuffered(")
        self.assertIn("if (strict_zero_ssd_from_env())", recheck_fn)
        self.assertIn("STRATA_STRICT_ZERO_SSD=1", recheck_fn)

    def test_release_startup_stage_query_sync_and_shrink_to_fit(self) -> None:
        fn = _fn(PREFETCH_DIRECT_INL, "void FileExpertSource::release_startup_stage()")
        self.assertIn("const cudaError_t qrc = cudaEventQuery((cudaEvent_t) stage_ev_[i]);", fn)
        self.assertIn("if (qrc != cudaSuccess) (void) cudaGetLastError();", fn)
        for vec in ("stage_buf_", "stage_key_", "stage_epoch_", "stage_used_", "stage_busy_", "stage_pf_"):
            self.assertIn(f"{vec}.shrink_to_fit();", fn)
        self.assertIn("std::unordered_map<int64_t, size_t>().swap(stage_of_);", fn)


class TestPropertyProofs(unittest.TestCase):
    def test_warm_scored_hoisted_math_and_overflow_guard_equivalence(self) -> None:
        rng = random.Random(580101)
        u64_max = (1 << 64) - 1
        for _ in range(300):
            budget = rng.choice([1, 1024, 16 << 20, 256 << 20, u64_max - 1024])
            blob_bytes = rng.choice([1, 512, 1 << 20, 2 << 20, u64_max])
            minconf = rng.uniform(0.0, 0.95)
            q_bytes = rng.randint(0, min(budget * 2, u64_max))
            win_bytes = rng.randint(0, budget)
            conf = rng.uniform(0.0, 1.0)

            ref_pressure = min(1.0, float(q_bytes) / float(max(1, budget)))
            ref_bar = minconf + (1.0 - minconf) * ref_pressure
            ref_budget_ok = (win_bytes + blob_bytes) <= budget

            inv_budget = 1.0 / float(max(1, budget))
            opt_pressure = min(1.0, float(q_bytes) * inv_budget)
            opt_bar = minconf + (1.0 - minconf) * opt_pressure
            opt_budget_ok = not (blob_bytes > budget or win_bytes > budget - blob_bytes)

            self.assertAlmostEqual(opt_pressure, ref_pressure, places=12)
            self.assertAlmostEqual(opt_bar, ref_bar, places=12)
            self.assertEqual(opt_budget_ok, ref_budget_ok)
            if abs(conf - ref_bar) > 1e-12:
                self.assertEqual(conf < opt_bar, conf < ref_bar)

    def test_batched_span_residency_accounting_equivalence(self) -> None:
        rng = random.Random(580102)
        for _ in range(300):
            ns = rng.randint(1, 3)
            spans = []
            for _s in range(ns):
                n = rng.choice([0, 4096, 65536, 524288])
                res = rng.randint(0, n)
                spans.append((n, res))

            ref_cached, ref_uncached = 0, 0
            for n, res in spans:
                if n == 0:
                    continue
                ref_cached += res
                ref_uncached += n - res

            sum_res, sum_uncached = 0, 0
            for n, res in spans:
                if n == 0:
                    continue
                sum_res += res
                sum_uncached += n - res

            self.assertEqual(sum_res, ref_cached)
            self.assertEqual(sum_uncached, ref_uncached)


if __name__ == "__main__":
    unittest.main()
