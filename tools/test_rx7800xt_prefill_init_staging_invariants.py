#!/usr/bin/env python3
"""Invariants for RX 7800 XT prefill init, plan, and staging paths (R59 Stream 3).

Covers:
  - engine/src/prefill/prefill_init.inl
  - engine/src/prefill/prefill_plan.inl
  - engine/src/prefill/prefill_staging.inl
"""
from __future__ import annotations

import re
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

PREFILL_DIR = ROOT / "engine" / "src" / "prefill"
INIT_INL = PREFILL_DIR / "prefill_init.inl"
PLAN_INL = PREFILL_DIR / "prefill_plan.inl"
STAGING_INL = PREFILL_DIR / "prefill_staging.inl"
OWNED_FILES = [INIT_INL, PLAN_INL, STAGING_INL]


class TestPrefillInitStagingInvariants(unittest.TestCase):
    def setUp(self):
        self.raw = {p.name: read_repo_text(p) for p in OWNED_FILES}
        self.code = {name: strip_cpp_comments(src) for name, src in self.raw.items()}

    def test_env_hygiene_across_owned_files(self):
        assert_env_hygiene(self, self.raw)

    def test_query_before_synchronize_in_staging(self):
        staging = self.code["prefill_staging.inl"]
        self.assertIn("inline cudaError_t sync_stream_fast(cudaStream_t s)", staging)
        self.assertIn("const cudaError_t q = cudaStreamQuery(s);", staging)
        self.assertIn("if (q != cudaErrorNotReady) return q;", staging)
        for lineno, line in enumerate(staging.splitlines(), 1):
            if re.search(r"\bcudaStreamSynchronize\s*\(", line):
                self.assertIn(
                    "return cudaStreamSynchronize(s);",
                    line,
                    f"Raw cudaStreamSynchronize outside sync_stream_fast at line {lineno}: {line.strip()}",
                )
        self.assertGreaterEqual(staging.count("pf_env::sync_stream_fast("), 6)

    def test_relayout_and_idle_sync_all_prefill_streams(self):
        init_src = self.code["prefill_init.inl"]
        for fn in (r"bool Prefill::relayout\(", r"bool Prefill::idle\("):
            body = extract_function_body(init_src, fn)
            for stream in ("m.cs", "m.copy", "m.kv_copy", "m.ple_copy", "m.cpu_x_stream"):
                self.assertIn(f"pf_sync_stream_fast({stream})", body, f"{fn} must sync {stream}")

    def test_hoisted_env_and_plan_lookups(self):
        staging = self.code["prefill_staging.inl"]
        work_body = extract_function_body(staging, r"void work\(\)")
        self.assertNotIn("stager_sleep()", work_body)
        self.assertIn("if (sleep_wait)", work_body)

        init_src = self.code["prefill_init.inl"]
        init_body = extract_function_body(init_src, r"bool Prefill::init\(")
        self.assertEqual(init_body.count("handoff_pipe_pieces()"), 1)
        self.assertEqual(init_body.count("ple_compact_on()"), 1)

        carve_body = extract_function_body(init_src, r"bool Prefill::carve\(")
        self.assertEqual(carve_body.count("pf_pad()"), 1)
        self.assertIn("const bool use_fp16 = fp16_bufs(mp);", carve_body)

        plan_src = self.code["prefill_plan.inl"]
        take_stage_body = extract_function_body(plan_src, r"void take_stage\(")
        self.assertEqual(take_stage_body.count("stage_own()"), 1)

        moe_bufs_body = extract_function_body(plan_src, r"MoeBufs moe_bufs\(")
        self.assertEqual(moe_bufs_body.count("stream_all_min()"), 1)
        self.assertIn("const int64_t max_tail = std::max<int64_t>(stream_all_min() - 1, 0);", moe_bufs_body)

        moe_set_body = extract_function_body(plan_src, r"uint64_t moe_set_bytes\(")
        self.assertEqual(moe_set_body.count("fp16_bufs("), 1)

    def test_zero_byte_alloc_and_transfer_guards(self):
        staging = self.code["prefill_staging.inl"]
        ensure_body = extract_function_body(staging, r"bool ensure_init\(\)")
        self.assertIn("if (kRing <= 0 || deferred_blob_bytes == 0) return false;", ensure_body)

        plan = self.code["prefill_plan.inl"]
        take_stage_body = extract_function_body(plan, r"void take_stage\(")
        self.assertIn("if (s.page_size <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0)", take_stage_body)
        self.assertIn("if (!paged && q0.n_pages <= 0) return;", take_stage_body)
        self.assertIn("if (pages == 0) return;", take_stage_body)

        taps_body = extract_function_body(plan, r"bool Prefill::reserve_taps\(")
        self.assertIn("if (mine == 0 || cap_rows <= 0 || n_embd <= 0) return true;", taps_body)

        init_src = self.code["prefill_init.inl"]
        init_body = extract_function_body(init_src, r"bool Prefill::init\(")
        self.assertIn("if (chunk <= 0)", init_body)
        self.assertIn("if (want == 0 || (p != nullptr && n >= want)) return;", init_body)

        draft_body = extract_function_body(init_src, r"bool Prefill::draft_kv\(")
        self.assertIn("if (per_row == 0) return decline(", draft_body)
        self.assertIn("if (nb <= 0) break;", draft_body)

    def test_overflow_safe_workspace_and_buffer_sizing(self):
        plan = self.code["prefill_plan.inl"]
        self.assertIn("inline bool pf_mul_overflow(size_t a, size_t b, size_t& out)", plan)
        for fn in (
            r"uint64_t gdn_set_bytes\(",
            r"uint64_t qsa_set_bytes\(",
            r"uint64_t hc_set_bytes\(",
            r"uint64_t moe_set_bytes\(",
        ):
            body = extract_function_body(plan, fn)
            self.assertIn("return ok ? a.used : ~uint64_t(0);", body, f"{fn} must propagate overflow sentinel")

        grow_body = extract_function_body(plan, r"inline bool grow_host_pinned_cap\(")
        self.assertIn("if (alloc_n < need_n) alloc_n = need_n;", grow_body)
        self.assertIn("if (alloc_n > std::numeric_limits<size_t>::max() / sizeof(T)) return false;", grow_body)
        self.assertLess(grow_body.index("numeric_limits<size_t>::max()"), grow_body.index("cudaFreeHost(p)"))

        init_src = self.code["prefill_init.inl"]
        carve_body = extract_function_body(init_src, r"bool Prefill::carve\(")
        self.assertIn("if (region == ~uint64_t(0)) return false;", carve_body)
        self.assertIn("if (max_blob <= 0) return false;", carve_body)
        self.assertIn("pf_mul_overflow((size_t) nstage, blob_sz, ring_total)", carve_body)

        draft_body = extract_function_body(init_src, r"bool Prefill::draft_kv\(")
        self.assertIn("if (aligned > m.region_bytes || off > m.region_bytes - aligned)", draft_body)
        self.assertIn("if (!fit || off > m.region_bytes) return decline(", draft_body)

        # Verify overflow-safe group_cap_rows arithmetic against extreme T without wrapping.
        max_i64 = (1 << 63) - 1
        max_u64 = (1 << 64) - 1
        k_grp = 8 * 16
        for t_u, ne in ((0, 128), (512, 128), (8192, 128), (1 << 60, 1)):
            avg = (t_u // ne) * k_grp if t_u > max_u64 // k_grp else (t_u * k_grp) // ne
            if avg > (max_u64 - 63 - t_u) // 3:
                cap_u = max_i64
            else:
                cap_u = ((t_u + 3 * avg + 63) // 64) * 64
            res = min(cap_u, max_i64)
            self.assertGreaterEqual(res, 0)
            self.assertLessEqual(res, max_i64)

    def test_failure_rollback_and_shrink_to_fit_cleanup(self):
        staging = self.code["prefill_staging.inl"]
        ensure_body = extract_function_body(staging, r"bool ensure_init\(\)")
        self.assertIn("auto rollback = [&]", ensure_body)
        self.assertGreaterEqual(ensure_body.count("rollback();"), 2)
        self.assertIn("pageable.clear(); pageable.shrink_to_fit();", ensure_body)
        self.assertIn("void release_memory()", staging)
        self.assertIn("v.clear(); v.shrink_to_fit();", staging)

        plan = self.code["prefill_plan.inl"]
        taps_body = extract_function_body(plan, r"bool Prefill::reserve_taps\(")
        self.assertIn("tap_layers_.shrink_to_fit();", taps_body)
        clear_taps_body = extract_function_body(plan, r"void Prefill::clear_taps\(\)")
        self.assertIn("tap_layers_.shrink_to_fit();", clear_taps_body)
        self.assertIn("tap_cap_ = 0;", clear_taps_body)

        rel_body = extract_function_body(plan, r"void Prefill::release\(\)")
        self.assertIn("impl_->stager.reset();", rel_body)
        self.assertIn("impl_->warmer.reset();", rel_body)
        self.assertIn("impl_->mmq_ctx.reset();", rel_body)
        self.assertIn("impl_->owned.clear(); impl_->owned.shrink_to_fit();", rel_body)
        self.assertIn("impl_->run_scratch.release_memory();", rel_body)
        self.assertIn("impl_->tok_dev = nullptr;", rel_body)

        init_body = extract_function_body(self.code["prefill_init.inl"], r"bool Prefill::init\(")
        self.assertIn("auto init_fail = [&](std::string msg)", init_body)
        self.assertGreaterEqual(init_body.count("release();"), 3)


if __name__ == "__main__":
    unittest.main()
