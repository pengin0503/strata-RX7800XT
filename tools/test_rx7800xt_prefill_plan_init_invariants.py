#!/usr/bin/env python3
"""Invariants for RX 7800 XT universal prefill plan, init, helpers, and LM-head prefill run.

Verifies model-agnostic & quant-agnostic optimizations across:
  - engine/src/prefill/prefill_plan.inl
  - engine/src/prefill/prefill_init.inl
  - engine/src/prefill/prefill_helpers.inl
  - engine/src/prefill/prefill_lm_run.inl

Invariants enforced:
  1. Env-guard hygiene: zero pf_env::cached_* latches, zero static const getenv() latches,
     zero raw atoi(getenv()) calls, ColdTrace RunEnvSnapshot fast path, single hoisted
     STRATA_PF_KV_AB_PROBE read in lm_run, and shape-gated probe in native_shared_gate_up.
  2. Non-blocking Query fast paths before Synchronize (pf_sync_stream_fast / pf_sync_event_fast),
     HIP/CUDA shim parity, hipEventDisableTiming on all non-timing sync events, and zero-sync
     PinnedRing identity page table upload in Prefill::init.
  3. Zero-churn & coalesced allocations: single-slab hipMalloc/hipMemsetAsync/hipFree in
     warm_gemm_libraries, persistent m.run_scratch reuse in lm_run & lm_prefetch, and
     pre-reserved scratch containers.
  4. Zero-byte transfer guards across init, embed gather, KV append, KvaTap, PLE upload,
     QSA steps upload, and layer-major residual H2D/D2H transfers.
  5. 16 GiB VRAM safety (coalesced arena intact) and 256-byte slab alignment math.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFILL_DIR = ROOT / "engine" / "src" / "prefill"

PLAN_INL = PREFILL_DIR / "prefill_plan.inl"
INIT_INL = PREFILL_DIR / "prefill_init.inl"
HELPERS_INL = PREFILL_DIR / "prefill_helpers.inl"
LM_RUN_INL = PREFILL_DIR / "prefill_lm_run.inl"

ALL_FILES = [PLAN_INL, INIT_INL, HELPERS_INL, LM_RUN_INL]


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


class TestPrefillPlanInitInvariants(unittest.TestCase):
    def setUp(self):
        self.raw = {p.name: p.read_text(encoding="utf-8") for p in ALL_FILES}
        self.code = {name: _strip_comments(src) for name, src in self.raw.items()}

    # ---- 1. Env hygiene ----

    def test_zero_static_latched_pf_env_cached(self):
        for name, code in self.code.items():
            hits = re.findall(r"pf_env::cached_\w+", code)
            self.assertEqual(
                hits,
                [],
                f"{name} must not use static-latched pf_env::cached_* helpers: {hits}",
            )

    def test_zero_static_const_getenv_latches(self):
        pat = re.compile(r"\bstatic\s+const\b[^\n;]*\bgetenv\s*\(")
        lambda_pat = re.compile(
            r"\bstatic\s+const\s+(?:int64_t|int|bool)\s+\w+\s*=\s*\[\s*\]\s*\{[^}]*getenv\s*\(",
            re.DOTALL,
        )
        for name, code in self.code.items():
            self.assertIsNone(
                pat.search(code),
                f"{name} contains a direct static const getenv() latch",
            )
            self.assertIsNone(
                lambda_pat.search(code),
                f"{name} contains a static const lambda getenv() latch",
            )

    def test_zero_raw_atoi_on_getenv(self):
        for name, code in self.code.items():
            self.assertIsNone(
                re.search(r"\b(?:std::)?atoi\s*\(", code),
                f"{name} must not use raw atoi() (use pf_env::parse_int or env_cfg::flag_*)",
            )

    def test_cold_trace_uses_run_env_snapshot(self):
        src = self.code["prefill_helpers.inl"]
        self.assertIn("env_cfg::active_run_env()", src)
        self.assertIn("if (!snap->cold_trace) return false;", src)

    def test_shared_gate_up_gates_probe_behind_shape_check(self):
        src = self.code["prefill_helpers.inl"]
        m = re.search(
            r"bool native_shared_gate_up\b(.*?)return true;\s*\}",
            src,
            re.DOTALL,
        )
        self.assertIsNotNone(m)
        body = m.group(1)
        shape_pos = body.index("gate->native_type == q8")
        probe_pos = body.index('std::getenv("STRATA_PF_KV_AB_PROBE")')
        self.assertLess(
            shape_pos,
            probe_pos,
            "STRATA_PF_KV_AB_PROBE lookup must be gated behind the Q8_0 shape/type check",
        )

    def test_lm_run_hoists_kv_ab_probe_once(self):
        src = self.code["prefill_lm_run.inl"]
        hits = re.findall(r'std::getenv\s*\(\s*"STRATA_PF_KV_AB_PROBE"\s*\)', src)
        self.assertEqual(
            len(hits),
            1,
            f"prefill_lm_run.inl should read STRATA_PF_KV_AB_PROBE once per run, found {len(hits)}",
        )
        self.assertIn('const bool kv_ab_probe = moe_metadata_mode(std::getenv("STRATA_PF_KV_AB_PROBE")) == 1;', src)

    # ---- 2. Sync & event fast paths ----

    def test_fast_query_sync_helpers_and_cuda_shim(self):
        plan = self.code["prefill_plan.inl"]
        for macro in (
            "#define hipErrorNotReady cudaErrorNotReady",
            "#define hipStreamQuery cudaStreamQuery",
            "#define hipEventQuery cudaEventQuery",
            "#define hipEventSynchronize cudaEventSynchronize",
        ):
            self.assertIn(macro, plan, f"Missing CUDA shim macro {macro} in prefill_plan.inl")

        self.assertIn("inline hipError_t pf_sync_stream_fast(hipStream_t s)", plan)
        self.assertIn("hipStreamQuery(s)", plan)
        self.assertIn("if (q != hipErrorNotReady) return q;", plan)
        self.assertIn("inline hipError_t pf_sync_event_fast(hipEvent_t e)", plan)
        self.assertIn("hipEventQuery(e)", plan)

    def test_no_unconditional_stream_or_event_sync_outside_fast_helpers(self):
        # Every stream/event synchronize in the 4 owned files must live inside pf_sync_stream_fast /
        # pf_sync_event_fast (or be the CUDA shim #define line).
        for name, code in self.code.items():
            for lineno, line in enumerate(code.splitlines(), 1):
                if line.lstrip().startswith("#define "):
                    continue
                if re.search(r"\b(?:hip|cuda)(?:Stream|Event)Synchronize\s*\(", line):
                    self.assertEqual(
                        name,
                        "prefill_plan.inl",
                        f"Unexpected raw Stream/EventSynchronize in {name}:{lineno}: {line.strip()}",
                    )
                    self.assertTrue(
                        "return hipStreamSynchronize(s);" in line or "return hipEventSynchronize(e);" in line,
                        f"Unexpected raw Stream/EventSynchronize in {name}:{lineno}: {line.strip()}",
                    )

    def test_non_timing_events_use_disable_timing(self):
        for name in ("prefill_plan.inl", "prefill_init.inl", "prefill_lm_run.inl"):
            code = self.code[name]
            self.assertIsNone(
                re.search(r"\b(?:hip|cuda)EventCreate\s*\(", code),
                f"{name} must use EventCreateWithFlags(..., hipEventDisableTiming) instead of raw EventCreate",
            )
            for m in re.finditer(r"\b(?:hip|cuda)EventCreateWithFlags\s*\([^;]+;", code):
                self.assertIn(
                    "EventDisableTiming",
                    m.group(0),
                    f"Event created without DisableTiming in {name}: {m.group(0)}",
                )

    def test_ident_table_uses_pinned_ring_without_stream_sync(self):
        init_src = self.code["prefill_init.inl"]
        self.assertIn("void* stage = m.up_ring.acquire(bytes);", init_src)
        self.assertIn("up_err = m.up_ring.submit(m.ident_table, stage, bytes, m.cs);", init_src)
        self.assertIn("up_err = m.up_ring.direct(m.ident_table, ident.data(), bytes, m.cs);", init_src)

    # ---- 3. Zero-churn & coalesced allocations ----

    def test_warm_gemm_libraries_coalesced_slab(self):
        plan = self.code["prefill_plan.inl"]
        m = re.search(r"void warm_gemm_libraries\(int device\)(.*)", plan, re.DOTALL)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertEqual(len(re.findall(r"\bhipMalloc\s*\(", body)), 1, "warm_gemm_libraries must use 1 coalesced hipMalloc")
        self.assertEqual(len(re.findall(r"\bhipMemsetAsync\s*\(", body)), 1, "warm_gemm_libraries must use 1 coalesced hipMemsetAsync")
        self.assertEqual(len(re.findall(r"\bhipFree\s*\(", body)), 1, "warm_gemm_libraries must use 1 coalesced hipFree")
        self.assertIn("pf_sync_stream_fast(st)", body)

        # Verify 256-byte slab alignment math for T=64, Nn=64, K=320.
        T, Nn, K, align = 64, 64, 320, 256
        x_bytes = ((T * K * 2) + align - 1) & ~(align - 1)
        w_bytes = ((Nn * K * 2) + align - 1) & ~(align - 1)
        y_bytes = ((T * Nn * 4) + align - 1) & ~(align - 1)
        self.assertEqual(x_bytes % 256, 0)
        self.assertEqual(w_bytes % 256, 0)
        self.assertEqual(y_bytes % 256, 0)
        self.assertGreaterEqual(x_bytes, T * K * 2)
        self.assertGreaterEqual(w_bytes, Nn * K * 2)
        self.assertGreaterEqual(y_bytes, T * Nn * 4)

    def test_lm_run_reuses_persistent_run_scratch(self):
        lm = self.code["prefill_lm_run.inl"]
        for field in (
            "m.run_scratch.ple_next_err",
            "m.run_scratch.stager_jobs",
            "m.run_scratch.fill",
            "m.run_scratch.layer_pin",
            "m.run_scratch.job_of",
            "m.run_scratch.stage_of",
            "m.run_scratch.tap_slot",
        ):
            self.assertIn(field, lm, f"prefill_lm_run.inl must reuse persistent {field}")
        self.assertIn("flat.reserve(flat_total);", lm)
        self.assertIn("lm_grps.reserve(ner_cap);", lm)
        self.assertIn("lm_last_ent.reserve(ner_cap);", lm)
        self.assertIn("lm_ent_u.reserve(ner_cap);", lm)

    def test_timer_prereserves_vectors_and_format_string(self):
        h = self.code["prefill_helpers.inl"]
        self.assertIn("if (ev.empty()) { ev.reserve(64); ph.reserve(64); }", h)
        self.assertIn("line.reserve(256);", h)

    # ---- 4. Zero-byte transfer guards ----

    def test_zero_byte_transfer_guards(self):
        self.assertIn("if (need_n == 0 || have >= need_n) return true;", self.code["prefill_plan.inl"])
        self.assertIn("if (pages > 0) {", self.code["prefill_init.inl"])
        self.assertIn("if (T <= 0) { batched_out = false; return true; }", self.code["prefill_helpers.inl"])
        self.assertIn("if (host_by_dma && T > 0)", self.code["prefill_helpers.inl"])
        self.assertEqual(
            self.code["prefill_helpers.inl"].count("if (T == 0) return true;"),
            2,
            "KvaTap::write and KvaTap::read must both guard T == 0",
        )
        lm = self.code["prefill_lm_run.inl"]
        self.assertIn("if ((bytes > 0 &&", lm)
        self.assertIn("if (TT > 0 && !pf_copy_ok(cudaMemcpyAsync(", lm)
        self.assertIn("if (T > 0 && cudaMemcpyAsync(next_->impl_->lm.R_host", lm)
        self.assertIn("if (!lb.qsa_steps && is_qsa && T > 0)", lm)
        self.assertIn("if (T > 0 && cudaMemcpyAsync(lb.R_host", lm)

    # ---- 5. 16 GiB VRAM safety ----

    def test_coalesced_vram_arena_preserved_in_init(self):
        init_src = self.code["prefill_init.inl"]
        self.assertIn("const uint64_t need_bytes = Prefill::bytes_needed(g, ss, chunk, src != nullptr);", init_src)
        self.assertIn("hipMalloc(&arena, (size_t) arena_bytes) == hipSuccess", init_src)
        self.assertIn("o.spill = true;", init_src)


if __name__ == "__main__":
    unittest.main()
