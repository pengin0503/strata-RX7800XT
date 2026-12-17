#!/usr/bin/env python3
"""Compact hardware-free invariants for R56 Stream 7:
Multi-Turn Conversation Snapshot Swap & Expert Foresight / Arena / Router Lookahead.

Verifies across all 5 owned `.inl` files:
  1. Env hygiene: zero `static ... getenv`, zero raw `atoi/atol/atoll`, zero per-step
     `std::getenv` in `ForesightSwap::request_locked`, and safe `parse_env_long`-backed
     dynamic env parsing in `foresight_swap_from_env`.
  2. Allocation, sync, and algorithmic invariants:
     - `conversation_state_snapshot.inl`: `park_trace_on()` guards `steady_clock::now()`,
       hoisted `ignore` scratch string, cheap guards precede `swap_env_disabled()`.
     - `conversation_snapshot_swap_async.inl`: O(N log N) dual-space `swap_ranges_valid`,
       `Query`-before-`Synchronize` helpers, zero-byte guards, O(N) slot compaction,
       and short-circuiting `conversation_park_join_for`.
     - `expert_source_arena_helpers.inl`: single reusable 64 KiB hash scratch buffer,
       O(1) `unordered_set` shard dedup, pre-reserved `inputs_`/`pool`, hoisted divisions.
     - `expert_source_foresight.inl`: per-instance atomic fast-path antithrash table
       populated in `init()` and cleaned in `~ForesightSwap()`, `Query`-before-`Synchronize`,
       zero-byte copy guard, and lock-free failed/bounds fast-paths.
     - `router_lookahead.inl`: `cv_.wait`/`notify_all` in `set_foresight`/`run`,
       O(1) `pcie_mask` bitset in `stats_score`, sequential min-heap top-`kmax` selector,
       and hoisted `inv_k_depth`.
  3. Property proofs (exact equivalence against reference algorithms).
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "engine" / "src" / "core"

STATE_SNAP_INL = CORE / "conversation_state_snapshot.inl"
SWAP_ASYNC_INL = CORE / "conversation_snapshot_swap_async.inl"
ARENA_HELPERS_INL = CORE / "expert_source_arena_helpers.inl"
FORESIGHT_INL = CORE / "expert_source_foresight.inl"
LOOKAHEAD_INL = CORE / "router_lookahead.inl"

OWNED_FILES = [
    STATE_SNAP_INL,
    SWAP_ASYNC_INL,
    ARENA_HELPERS_INL,
    FORESIGHT_INL,
    LOOKAHEAD_INL,
]


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def extract_fn(src: str, sig_prefix: str) -> str:
    idx = src.find(sig_prefix)
    if idx < 0:
        raise AssertionError(f"Function not found: {sig_prefix}")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"Opening brace not found for: {sig_prefix}")
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise AssertionError(f"Unbalanced braces for: {sig_prefix}")


class TestStream7EnvHygiene(unittest.TestCase):
    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        static_getenv = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;=\n]*\b(?:std::)?getenv\s*\("
        )
        raw_atoi = re.compile(r"\b(?:std::)?a(?:toi|tol|toll)\s*\(")
        for path in OWNED_FILES:
            code = strip_comments(path.read_text(encoding="utf-8"))
            self.assertIsNone(static_getenv.search(code), f"static getenv in {path.name}")
            self.assertIsNone(raw_atoi.search(code), f"raw atoi/atol/atoll in {path.name}")

    def test_foresight_no_per_step_getenv_and_safe_env_parser(self) -> None:
        code = strip_comments(FORESIGHT_INL.read_text(encoding="utf-8"))
        req = extract_fn(code, "void ForesightSwap::request_locked(")
        self.assertNotIn("getenv", req)
        self.assertIn("fs_get_antithrash(this)", req)

        init_fn = extract_fn(code, "bool ForesightSwap::init(")
        self.assertIn('expert_source_env_bool("STRATA_FS_ANTITHRASH", true)', init_fn)
        dtor_fn = extract_fn(code, "ForesightSwap::~ForesightSwap()")
        self.assertIn("fs_erase_antithrash(this);", dtor_fn)

        from_env = extract_fn(code, "ForesightSwap* foresight_swap_from_env(")
        self.assertIn("fs_env_int_clamped(", from_env)
        self.assertIn("expert_source_env_bool(", from_env)
        env_helper = extract_fn(code, "int fs_env_int_clamped(")
        self.assertIn("parse_env_long(", env_helper)


class TestConversationSnapshotAndSwapInvariants(unittest.TestCase):
    def test_state_snapshot_guards_and_hoisting(self) -> None:
        code = strip_comments(STATE_SNAP_INL.read_text(encoding="utf-8"))
        save_fn = extract_fn(code, "bool conversation_snapshot_save(")
        self.assertIn("auto maybe_now = [ptr]()", save_fn)
        self.assertIn("std::string ignore;", save_fn)
        self.assertLess(save_fn.index("std::string ignore;"), save_fn.index("auto stage_bytes ="))

        prep_fn = extract_fn(code, "bool conversation_snapshot_swap_prepare(")
        self.assertIn("swap_env_disabled()", prep_fn)
        self.assertLess(prep_fn.index("incoming.live.dev_tag"), prep_fn.index("swap_env_disabled()"))

    def test_swap_async_onlogn_sync_zerobyte_and_compaction(self) -> None:
        code = strip_comments(SWAP_ASYNC_INL.read_text(encoding="utf-8"))
        valid_fn = extract_fn(code, "bool swap_ranges_valid(")
        self.assertIn("swap_ranges_have_overlap(dev_ranges)", valid_fn)
        self.assertIn("swap_ranges_have_overlap(host_ranges)", valid_fn)
        self.assertNotIn("swap_overlap(", valid_fn)

        self.assertIn("cudaStreamQuery(s)", extract_fn(code, "cudaError_t stream_sync_if_busy("))
        self.assertIn("cudaEventQuery(ev)", extract_fn(code, "cudaError_t event_sync_if_busy("))
        self.assertIn("stream_sync_if_busy(", extract_fn(code, "void conversation_park_async_abandon()"))
        launch_fn = extract_fn(code, "bool conversation_park_async_launch(")
        self.assertIn("stream_sync_if_busy(s)", launch_fn)
        self.assertIn("event_sync_if_busy(done[k])", launch_fn)
        self.assertIn("if (it.n == 0) continue;", launch_fn)

        reserve_fn = extract_fn(code, "bool conversation_kv_swap_reserve(")
        self.assertIn("if (layer.pooled.size() == 0) continue;", reserve_fn)
        exch_fn = extract_fn(code, "bool conversation_kv_swap_exchange(")
        self.assertIn("if (layer.incoming_bytes[4] > 0)", exch_fn)
        src_fn = extract_fn(code, "bool conversation_kv_source(")
        self.assertIn("if (n == 0) return true;", src_fn)

        rel_fn = extract_fn(code, "size_t conversation_park_vram_release_all()")
        self.assertNotIn("v.slots.erase(", rel_fn)
        self.assertIn("v.slots.resize(w);", rel_fn)

        join_fn = extract_fn(code, "void conversation_park_join_for(")
        self.assertIn("if (image.kv.empty()) return;", join_fn)


class TestArenaForesightAndLookaheadInvariants(unittest.TestCase):
    def test_arena_helpers_scratch_reuse_and_o1_dedup(self) -> None:
        code = strip_comments(ARENA_HELPERS_INL.read_text(encoding="utf-8"))
        hash_fn = extract_fn(code, "bool shared_arena_pack_hash(")
        self.assertIn("std::vector<uint8_t> scratch(64u << 10);", hash_fn)
        self.assertIn("std::unordered_set<std::string> seen_names;", hash_fn)
        self.assertNotIn("std::find(", hash_fn)
        self.assertNotIn("std::vector<uint8_t> buf(", extract_fn(code, "bool hash_small_file("))
        self.assertNotIn("std::vector<uint8_t> buf(", extract_fn(code, "bool hash_sampled_file("))

        rec_fn = extract_fn(code, "void ExpertSource::record_inputs(")
        self.assertIn("inputs_.reserve(", rec_fn)
        load_fn = extract_fn(code, "LoadStats load_experts_gguf(")
        self.assertIn("const uint64_t count = n / per[r];", load_fn)
        self.assertIn("pool.reserve(", load_fn)

    def test_foresight_sync_zero_byte_and_fastpaths(self) -> None:
        code = strip_comments(FORESIGHT_INL.read_text(encoding="utf-8"))
        self.assertIn("cudaStreamQuery(s)", extract_fn(code, "bool fs_stream_sync_if_busy("))
        self.assertIn("fs_stream_sync_if_busy(", extract_fn(code, "ForesightSwap::~ForesightSwap()"))
        self.assertIn("fs_stream_sync_if_busy(", extract_fn(code, "bool ForesightSwap::take("))
        self.assertIn("sl.bytes == 0", extract_fn(code, "void ForesightSwap::fill_loop()"))
        miss_fn = extract_fn(code, "void ForesightSwap::note_miss(")
        pred_fn = extract_fn(code, "void ForesightSwap::predict(")
        self.assertLess(miss_fn.index("failed.load("), miss_fn.index("std::lock_guard"))
        self.assertLess(pred_fn.index("failed.load("), pred_fn.index("std::lock_guard"))

    def test_router_lookahead_cv_bitset_and_minheap_topk(self) -> None:
        code = strip_comments(LOOKAHEAD_INL.read_text(encoding="utf-8"))
        set_fn = extract_fn(code, "void RouterLookahead::set_foresight(")
        self.assertIn("cv_.wait(", set_fn)
        self.assertNotIn("sleep_for(", set_fn)

        score_fn = extract_fn(code, "void RouterLookahead::stats_score(")
        self.assertIn("pcie_mask", score_fn)
        self.assertNotIn("std::find(", score_fn)

        run_fn = extract_fn(code, "void RouterLookahead::run()")
        self.assertIn("std::make_heap(topk.begin(), topk.end(), better);", run_fn)
        self.assertIn("const float inv_k_depth = depth_scale / (float) k_;", run_fn)
        self.assertIn("cv_.notify_all();", run_fn)
        self.assertNotIn("std::partial_sort(", run_fn)


class TestAlgorithmicPropertyProofs(unittest.TestCase):
    def test_dual_space_swap_range_overlap_equivalence(self) -> None:
        def overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
            x, an = a
            y, bn = b
            if an == 0 or bn == 0:
                return False
            return (an > y - x) if x < y else (bn > x - y)

        def sweep_overlap(ranges: list[tuple[int, int]]) -> bool:
            nz = [(lo, ln) for lo, ln in ranges if ln > 0]
            if len(nz) < 2:
                return False
            nz.sort()
            return any(nz[i][0] - nz[i - 1][0] < nz[i - 1][1] for i in range(1, len(nz)))

        rng = random.Random(560701)
        for _ in range(300):
            scratch = (rng.randint(100, 5000), rng.choice([0, 16, 64]))
            n_layers = rng.randint(1, 5)
            d_pools = [[(rng.randint(100, 5000), rng.choice([0, 8, 32])) for _ in range(5)] for _ in range(n_layers)]
            # Allow UVA aliasing between host_active[0..3] and d_pools[0..3]
            a_pools = [
                [d_pools[l][p] if rng.random() < 0.5 else (rng.randint(100, 5000), d_pools[l][p][1]) for p in range(4)]
                for l in range(n_layers)
            ]
            bufs = [(rng.randint(100, 5000), rng.choice([0, 12, 24])) for _ in range(rng.randint(0, 8))]

            # Reference O(N^2) check matching original swap_ranges_valid semantics
            ref_bad = False
            for l in range(n_layers):
                for p in range(5):
                    if overlap(d_pools[l][p], scratch) or (p < 4 and overlap(a_pools[l][p], scratch)):
                        ref_bad = True
                    for m in range(n_layers):
                        for q in range(5):
                            if (l != m or p != q) and overlap(d_pools[l][p], d_pools[m][q]):
                                ref_bad = True
                            if p < 4 and q < 4 and (l != m or p != q) and overlap(a_pools[l][p], a_pools[m][q]):
                                ref_bad = True
                            if p < 4 and q == 4 and overlap(a_pools[l][p], d_pools[m][q]):
                                ref_bad = True
            for i, b in enumerate(bufs):
                if overlap(b, scratch):
                    ref_bad = True
                for l in range(n_layers):
                    for q in range(5):
                        if overlap(b, d_pools[l][q]) or (q < 4 and overlap(b, a_pools[l][q])):
                            ref_bad = True
                for j, b2 in enumerate(bufs):
                    if i != j and overlap(b, b2):
                        ref_bad = True

            # Optimized O(N log N) dual-space sweep
            dev_ranges = [scratch] + [r for row in d_pools for r in row] + bufs
            host_ranges = [scratch] + [r for row in a_pools for r in row] + [row[4] for row in d_pools] + bufs
            opt_bad = sweep_overlap(dev_ranges) or sweep_overlap(host_ranges)
            self.assertEqual(opt_bad, ref_bad)

    def test_minheap_topk_equivalence(self) -> None:
        rng = random.Random(560702)
        for _ in range(300):
            n_exp = rng.randint(1, 128)
            kmax = rng.randint(1, min(20, n_exp))
            logits = [rng.choice([-2.0, -0.5, 0.0, 0.5, 1.0, rng.uniform(-5.0, 5.0)]) for _ in range(n_exp)]

            # Reference deterministic top-kmax
            ref = sorted(range(n_exp), key=lambda i: (-logits[i], i))[:kmax]

            # Mirror C++ min-heap top-kmax
            def better(a: tuple[float, int], b: tuple[float, int]) -> bool:
                return a[0] > b[0] or (a[0] == b[0] and a[1] < b[1])

            topk = [(logits[e], e) for e in range(kmax)]
            if kmax < n_exp:
                # Build min-heap (worst at index 0)
                for start in range(kmax // 2 - 1, -1, -1):
                    cur = start
                    while True:
                        lc = cur * 2 + 1
                        if lc >= kmax:
                            break
                        worst = lc
                        rc = lc + 1
                        if rc < kmax and better(topk[lc], topk[rc]):
                            worst = rc
                        if not better(topk[cur], topk[worst]):
                            break
                        topk[cur], topk[worst] = topk[worst], topk[cur]
                        cur = worst
                for e in range(kmax, n_exp):
                    v = logits[e]
                    if v > topk[0][0]:
                        topk[0] = (v, e)
                        cur = 0
                        while True:
                            lc = cur * 2 + 1
                            if lc >= kmax:
                                break
                            worst = lc
                            rc = lc + 1
                            if rc < kmax and better(topk[lc], topk[rc]):
                                worst = rc
                            if not better(topk[cur], topk[worst]):
                                break
                            topk[cur], topk[worst] = topk[worst], topk[cur]
                            cur = worst
            topk.sort(key=lambda x: (-x[0], x[1]))
            self.assertEqual([idx for _, idx in topk], ref)

    def test_vram_slot_compaction_and_pcie_bitset_equivalence(self) -> None:
        rng = random.Random(560703)
        for _ in range(200):
            slots = list(range(rng.randint(0, 24)))
            keep_id = rng.choice(slots + [-1])
            ref = [s for s in slots if s == keep_id]
            opt = list(slots)
            w = 0
            for r in range(len(opt)):
                if opt[r] == keep_id:
                    if w != r:
                        opt[w] = opt[r]
                    w += 1
            opt = opt[:w]
            self.assertEqual(opt, ref)

            # PCIe suffix bitset equivalence
            n_exp = 128
            order_miss = rng.sample(range(n_exp), rng.randint(0, 32))
            pcie_num = rng.randint(0, 256)
            m = (len(order_miss) * pcie_num) >> 8
            suffix = order_miss[len(order_miss) - min(m, len(order_miss)) :] if m > 0 else []
            mask = [0] * ((n_exp + 63) // 64)
            for pe in suffix:
                mask[pe >> 6] |= 1 << (pe & 63)
            for e in range(n_exp):
                self.assertEqual(bool(m > 0 and (mask[e >> 6] & (1 << (e & 63)))), e in suffix)


if __name__ == "__main__":
    unittest.main()
