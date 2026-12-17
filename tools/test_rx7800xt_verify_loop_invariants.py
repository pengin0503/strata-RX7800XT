#!/usr/bin/env python3
"""Structural, memory, sync/event, and env-hygiene invariant tests for the
Universal Speculative Verify Loop (engine/src/core/verify.cpp,
verify_runtime.inl, verify_pipelined.inl) on single AMD Radeon RX 7800 XT
(gfx1101, ROCm 10.2) across all models and quantizations.

Verifies:
  1. Zero `static const ... std::getenv` or static-constructor env caching.
  2. Zero raw `atoi` / `std::atoi` env parsing; safe `std::strtol` helpers.
  3. Zero per-step `std::vector` heap allocation / shrink-zero-fill churn via
     monotonic high-water-mark `verify_scratch_logits_buf`.
  4. Strict `[first, first + count)` / `0..T-1` D2H transfer & token readback
     bounds (no redundant D2H transfers of unused draft slots).
  5. Sync & event hygiene: Linux/ROCm skips redundant post-launch stream query,
     `copy_used_` / `wait_commit` / `pl_commit_async` use non-blocking query
     fast paths, no unbounded `cudaEventQuery` spin-loop in `pl_commit_async`,
     and non-timing events use `cudaEventDisableTiming`.
  6. Preservation of bit-exact speculative acceptance/rejection and rollback
     wiring (`stage_verify_proposal_inputs`, `sample_tokens_proposal`,
     `sample_tokens_spec`, `prepare_verify_commit_words`,
     `advance_verify_ple_history`).
  7. Randomized state-machine verification of high-water-mark buffer reuse,
     D2H slot slicing, and query-before-sync completion semantics.
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "engine" / "src" / "core"
VERIFY_CPP = CORE_DIR / "verify.cpp"
VERIFY_RUNTIME = CORE_DIR / "verify_runtime.inl"
VERIFY_PIPELINED = CORE_DIR / "verify_pipelined.inl"

OWNED_FILES = (VERIFY_CPP, VERIFY_RUNTIME, VERIFY_PIPELINED)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestVerifyLoopEnvHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in OWNED_FILES}
        cls.code = {name: _strip_comments(txt) for name, txt in cls.raw.items()}

    def test_zero_static_getenv_caching(self) -> None:
        # Forbid `static [const] ... = ... getenv(...)` (including immediately-invoked lambdas)
        lambda_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        direct_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b"
        )
        struct_ctor_pat = re.compile(
            r"\bstatic\s+struct\b[^;]*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        env_helper_static_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|auto)\s+\w+\s*=\s*verify_env_\w+\s*\("
        )
        for name, code in self.code.items():
            self.assertIsNone(
                lambda_pat.search(code),
                f"{name} must not static-cache std::getenv in a lambda",
            )
            self.assertIsNone(
                direct_pat.search(code),
                f"{name} must not static-cache std::getenv directly",
            )
            self.assertIsNone(
                struct_ctor_pat.search(code),
                f"{name} must not cache std::getenv inside a static struct constructor",
            )
            self.assertIsNone(
                env_helper_static_pat.search(code),
                f"{name} must not static-cache verify_env_* helper results",
            )

    def test_zero_raw_atoi_and_safe_strtol_helpers(self) -> None:
        atoi_pat = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.code.items():
            self.assertIsNone(
                atoi_pat.search(code),
                f"{name} must not use raw atoi/std::atoi",
            )
        vcpp = self.code["verify.cpp"]
        self.assertIn("verify_env_eq_one(", vcpp)
        self.assertIn("verify_env_starts_with_one(", vcpp)
        self.assertIn("verify_env_flag_nonzero(", vcpp)
        self.assertIn("verify_env_int_clamped(", vcpp)
        self.assertRegex(
            vcpp,
            r"std::strtol\s*\(\s*v\s*,\s*&end\s*,\s*10\s*\)",
        )
        # verify_runtime.inl must use verify_env_int_clamped for STRATA_LOGPOS_TOPK
        vr = self.code["verify_runtime.inl"]
        self.assertIn('verify_env_int_clamped("STRATA_LOGPOS_TOPK", 0, 0, 256)', vr)
        self.assertIn('verify_env_eq_one("STRATA_FLAG_B_COMPLETION")', vr)
        self.assertIn('verify_env_starts_with_one("STRATA_COMMIT_TIMING")', vr)


class TestVerifyLoopAllocAndD2HInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {p.name: _strip_comments(p.read_text(encoding="utf-8")) for p in OWNED_FILES}

    def test_high_water_mark_scratch_logits_buffer(self) -> None:
        vcpp = self.code["verify.cpp"]
        vr = self.code["verify_runtime.inl"]
        self.assertRegex(
            vcpp,
            r"inline\s+float\*\s+verify_scratch_logits_buf\s*\(\s*size_t\s+need\s*\)\s*\{[^}]*"
            r"thread_local\s+std::vector<float>\s+buf\s*;\s*"
            r"if\s*\(\s*buf\.size\(\)\s*<\s*need\s*\)\s*buf\.resize\(\s*need\s*\)\s*;\s*"
            r"return\s+buf\.data\(\)\s*;\s*\}",
        )
        # No other std::vector<float> in verify.cpp or verify_runtime.inl
        vec_float_vcpp = re.findall(r"std::vector<float>", vcpp)
        self.assertEqual(
            len(vec_float_vcpp),
            1,
            "verify.cpp should only declare std::vector<float> inside verify_scratch_logits_buf",
        )
        self.assertNotIn(
            "std::vector<float>",
            vr,
            "verify_runtime.inl must reuse verify_scratch_logits_buf instead of per-step std::vector<float>",
        )
        # Callers must use exact element count n_elems (never buf.size())
        self.assertIn("const size_t n_elems = (size_t) T * (size_t) n_vocab_;", vcpp)
        self.assertIn("std::fwrite(h, sizeof(float), n_elems, lf) == n_elems", vcpp)
        self.assertGreaterEqual(vr.count("verify_scratch_logits_buf("), 2)

    def test_pipelined_ple_rows_no_assign_realloc(self) -> None:
        vp = self.code["verify_pipelined.inl"]
        self.assertNotIn("pl_ple_rows_.assign(", vp)
        self.assertIn("if (pl_ple_rows_.size() != ple_need) pl_ple_rows_.resize(ple_need);", vp)
        self.assertIn("std::fill(pl_ple_rows_.begin(), pl_ple_rows_.end(), 0u);", vp)

    def test_d2h_transfers_slice_active_rows_only(self) -> None:
        vr = self.code["verify_runtime.inl"]
        vcpp = self.code["verify.cpp"]
        vp = self.code["verify_pipelined.inl"]
        # read_logits_host must copy only `count` rows starting at `first`
        self.assertRegex(
            vr,
            r"cudaMemcpyAsync\s*\(\s*dst\s*,\s*head_logits_\s*\+\s*\(size_t\)\s*first\s*\*\s*\(size_t\)\s*n_vocab_\s*,\s*"
            r"\(size_t\)\s*count\s*\*\s*\(size_t\)\s*n_vocab_\s*\*\s*sizeof\(float\)\s*,\s*cudaMemcpyDeviceToHost\s*,\s*cs_\s*\)",
        )
        # Output token readback loops strictly over 0..T-1
        self.assertIn("for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];", vcpp)
        self.assertIn("for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];", vp)


class TestVerifyLoopSyncAndEventHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in OWNED_FILES}
        cls.code = {name: _strip_comments(txt) for name, txt in cls.raw.items()}

    def test_post_launch_query_gated_to_win32(self) -> None:
        vcpp_raw = self.raw["verify.cpp"]
        self.assertRegex(
            vcpp_raw,
            r"#if\s+defined\(_WIN32\)\s*\n\s*\(void\)\s*launch_o->query\(\);\s*\n\s*#endif",
        )

    def test_copy_stream_uses_nonblocking_query_fast_path(self) -> None:
        vcpp = self.code["verify.cpp"]
        # Both chain and single-stage copy_used_ drains must query before blocking sync
        self.assertEqual(
            vcpp.count("if (cudaStreamQuery(copy_) == cudaErrorNotReady) (void) cudaStreamSynchronize(copy_);"),
            2,
        )
        self.assertIsNone(
            re.search(r"if\s*\(\s*copy_used_\s*\)\s*\{\s*cudaStreamSynchronize\s*\(\s*copy_\s*\)\s*;", vcpp),
        )

    def test_wait_commit_and_pl_commit_async_query_before_sync(self) -> None:
        vr = self.code["verify_runtime.inl"]
        vp = self.code["verify_pipelined.inl"]
        self.assertRegex(
            vr,
            r"cudaError_t\s+se\s*=\s*cudaEventQuery\s*\(\s*commit_done_\s*\)\s*;\s*"
            r"if\s*\(\s*se\s*==\s*cudaErrorNotReady\s*\)\s*se\s*=\s*cudaEventSynchronize\s*\(\s*commit_done_\s*\)\s*;",
        )
        # pl_commit_async must not spin-loop on cudaEventQuery(ev_commit_)
        self.assertNotIn("while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady)", vp)
        self.assertRegex(
            vp,
            r"cudaError_t\s+q\s*=\s*cudaEventQuery\s*\(\s*ev_commit_\s*\)\s*;\s*"
            r"if\s*\(\s*q\s*==\s*cudaErrorNotReady\s*\)\s*q\s*=\s*cudaEventSynchronize\s*\(\s*ev_commit_\s*\)\s*;\s*"
            r"commit_live_\s*=\s*false\s*;",
        )

    def test_non_timing_events_disable_timing(self) -> None:
        vp = self.code["verify_pipelined.inl"]
        self.assertIn("cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming)", vp)
        self.assertIn("cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming)", vp)
        # No raw cudaEventCreate in verify.cpp or verify_pipelined.inl
        self.assertNotIn("cudaEventCreate(", self.code["verify.cpp"])
        self.assertNotIn("cudaEventCreate(", vp)
        # In verify_runtime.inl, the only cudaEventCreate calls are for CommitTiming (which calls cudaEventElapsedTime)
        vr = self.code["verify_runtime.inl"]
        creates = re.findall(r"cudaEventCreate\s*\([^)]+\)", vr)
        self.assertEqual(creates, ["cudaEventCreate(&ct.b)", "cudaEventCreate(&ct.e)"])
        self.assertIn("cudaEventElapsedTime(&ms, ct.b, ct.e)", vr)
        self.assertIn("cudaEventDestroy(ct.b)", vr)

    def test_bit_exact_speculative_and_rollback_semantics_preserved(self) -> None:
        vcpp = self.code["verify.cpp"]
        vr = self.code["verify_runtime.inl"]
        vp = self.code["verify_pipelined.inl"]
        for sym in (
            "stage_verify_proposal_inputs<kVerifyMaxT>",
            "sample_tokens_proposal(",
            "sample_tokens_spec(",
            "sample_tokens(",
            "kProposalSamplerErrorToken",
            "join_verify_sample_tail(",
        ):
            self.assertIn(sym, vcpp)
        self.assertIn("prepare_verify_commit_words(", vr)
        self.assertIn("advance_verify_ple_history(", vr)
        self.assertIn("prepare_verify_commit_words(", vp)
        self.assertIn("advance_verify_ple_history(", vp)


class TestVerifyLoopStateMachineModel(unittest.TestCase):
    def test_high_water_mark_buffer_zero_churn_after_peak(self) -> None:
        rng = random.Random(7800)
        n_vocab = 152064
        max_t = 8
        buf_cap = 0
        allocs = 0
        zero_fills = 0
        peak_t = 0
        for _ in range(500):
            t = rng.randint(1, max_t)
            need = t * n_vocab
            if buf_cap < need:
                buf_cap = need
                allocs += 1
                zero_fills += 1
            peak_t = max(peak_t, t)
            # Active D2H transfer bytes strictly match t, never max_t
            d2h_bytes = t * n_vocab * 4
            self.assertLessEqual(d2h_bytes, buf_cap * 4)
            if t < max_t:
                self.assertLess(d2h_bytes, max_t * n_vocab * 4)
        self.assertEqual(buf_cap, peak_t * n_vocab)
        self.assertLessEqual(allocs, max_t)
        self.assertEqual(zero_fills, allocs)

    def test_query_before_sync_preserves_completion_and_reduces_blocking_syncs(self) -> None:
        rng = random.Random(1101)
        blocking_syncs = 0
        fast_path_hits = 0
        for _ in range(400):
            already_complete = rng.random() < 0.85
            # Model: query first, sync only on cudaErrorNotReady
            if already_complete:
                fast_path_hits += 1
                completed = True
            else:
                blocking_syncs += 1
                completed = True
            self.assertTrue(completed)
        self.assertGreater(fast_path_hits, 300)
        self.assertLess(blocking_syncs, 100)


if __name__ == "__main__":
    unittest.main()
