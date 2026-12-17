#!/usr/bin/env python3
"""Invariants for R56 Stream 5: Verify Batch Run, Post-Verify & Capture Optimization.

Covers pengin0503/strata-RX7800XT (model-agnostic & quant-agnostic):
  - engine/src/core/verify_batch_run.inl
  - engine/src/core/verify_record_post.inl
  - engine/src/core/verify_capture.inl

Verifies:
  1. Env hygiene: zero static-latched getenv (direct or lambda), zero raw atoi/std::atoi,
     zero per-layer/per-chunk env lookups inside hot loops, and consolidated probe env reads.
  2. Stream sync hygiene: zero raw cudaStreamSynchronize (all syncs use
     verify_helper_sync_stream Query-before-Synchronize), and post-launch
     cudaStreamQuery(cs_) gated to _WIN32.
  3. Zero-churn allocations & zero-byte guards: stack fast-path + high-water-mark
     fallback in commit_slots, zero-alloc dynamic STRATA_NAN_INJECT parser,
     zero-byte guards on profile/trace/bal/alesha/tap transfers & memsets.
  4. Deduplication & regression guard preservation.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "engine" / "src" / "core"
VERIFY_BATCH_RUN = CORE_DIR / "verify_batch_run.inl"
VERIFY_RECORD_POST = CORE_DIR / "verify_record_post.inl"
VERIFY_CAPTURE = CORE_DIR / "verify_capture.inl"
TARGET_FILES = (VERIFY_BATCH_RUN, VERIFY_RECORD_POST, VERIFY_CAPTURE)


def _strip_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _extract_block(code: str, start_marker: str, end_marker: str) -> str:
    start = code.find(start_marker)
    if start < 0:
        raise AssertionError(f"start marker not found: {start_marker!r}")
    end = code.find(end_marker, start)
    if end < 0:
        raise AssertionError(f"end marker not found: {end_marker!r}")
    return code[start:end]


class TestRx7800xtVerifyBatchCaptureInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p: p.read_text(encoding="utf-8") for p in TARGET_FILES}
        cls.code = {p: _strip_comments(txt) for p, txt in cls.raw.items()}

    def test_zero_static_getenv_and_zero_raw_atoi(self) -> None:
        static_lambda_re = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        static_direct_re = re.compile(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b")
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for p, code in self.code.items():
            self.assertNotRegex(code, static_lambda_re, f"{p.name}: must not static-latch getenv in a lambda")
            self.assertNotRegex(code, static_direct_re, f"{p.name}: must not static-latch getenv directly")
            self.assertNotRegex(code, atoi_re, f"{p.name}: must not use raw atoi/std::atoi")

    def test_env_helpers_and_hot_loop_hoisting(self) -> None:
        vb = self.code[VERIFY_BATCH_RUN]
        self.assertIn('verify_env_eq_one("STRATA_SLOT_SAMPLE_RUNS")', vb)
        self.assertIn('return env_opt_bool("STRATA_NAN_GUARD") != 0;', vb)
        self.assertNotIn("nan_inject_list", vb)
        self.assertIn("nan_inject_should_trigger(", vb)
        self.assertIn("errno = 0;", vb)
        self.assertIn("std::strtoll(q, &end, 10)", vb)

        vp = self.code[VERIFY_RECORD_POST]
        post_body = _extract_block(vp, "auto post = [&]", "const bool alesha_active =")
        hot_env_re = re.compile(
            r"\b(?:std::getenv|getenv|env_opt_bool|env_nonzero|env_on|env_default_on|"
            r"fuse_wait_on|fuse_rows_on|fuse_hits_on|native_moe_combine_enabled)\s*\("
        )
        self.assertNotRegex(post_body, hot_env_re, "verify_record_post.inl: post() must not query env per layer")
        head_loop = _extract_block(vp, "for (int h0 = 0; h0 < T; h0 += kFusedGrMaxT)", "if (!bitplane &&")
        head_env_re = re.compile(
            r"\b(?:std::getenv|getenv|env_opt_bool|env_nonzero|head_mix_multi_enabled|"
            r"nan_guard_on|argmax_rows_wanted|lm_head_lora_runtime)\s*\("
        )
        self.assertNotRegex(head_loop, head_env_re, "verify_record_post.inl: head chunk loop must not query env/runtime")

        vc = self.code[VERIFY_CAPTURE]
        self.assertEqual(vc.count('env_opt_bool("STRATA_AB_DECODE_PROBE")'), 1)
        self.assertIn("verify_helper_parse_int(vn, 0)", vc)
        self.assertIn('env_default_on("STRATA_COMMIT_BATCH")', vc)

    def test_stream_sync_and_post_launch_query_hygiene(self) -> None:
        raw_sync_re = re.compile(r"\b(?:cuda|hip)StreamSynchronize\s*\(")
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.code.items():
            self.assertNotRegex(code, raw_sync_re, f"{p.name}: must use verify_helper_sync_stream")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: must not call DeviceSynchronize")

        vb = self.code[VERIFY_BATCH_RUN]
        self.assertGreaterEqual(vb.count("verify_helper_sync_stream("), 6)
        vc = self.code[VERIFY_CAPTURE]
        self.assertGreaterEqual(vc.count("verify_helper_sync_stream("), 2)

        win32_query_re = re.compile(
            r"#if\s+defined\(_WIN32\)\s*\n\s*\(void\)\s*cudaStreamQuery\s*\(\s*cs_\s*\)\s*;\s*\n\s*#endif"
        )
        self.assertEqual(len(win32_query_re.findall(self.raw[VERIFY_BATCH_RUN])), 2)
        self.assertEqual(len(win32_query_re.findall(self.raw[VERIFY_CAPTURE])), 1)

    def test_zero_churn_allocations_zero_byte_guards_and_dedup(self) -> None:
        vb = self.code[VERIFY_BATCH_RUN]
        commit_slots = _extract_block(vb, "bool Verifier::commit_slots(", "bool Verifier::commit_slot_prefixes(")
        self.assertNotIn(".assign(", commit_slots)
        self.assertIn("int keep_stack[kStackSlots];", commit_slots)
        self.assertIn("if (keep_heap.size() < n_slots) keep_heap.resize(n_slots);", commit_slots)
        self.assertIn("auto check_stalled_layer =", vb)
        # Preserve pr19_w2_session_verify_test.cpp regression guard verbatim
        self.assertIn("if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;", vb)

        vp = self.code[VERIFY_RECORD_POST]
        self.assertIn("if (mix_q8 || fuse_head_gr || (head_mix_multi && head_loaded))", vp)
        self.assertEqual(vp.count("fused_gr_read_multi("), 1)
        self.assertEqual(vp.count("T > 0 && r_bytes > 0 && cudaMemcpyAsync("), 2)
        self.assertIn("!tap_layers_.empty() && T > 0 && N > 0", vp)

        vc = self.code[VERIFY_CAPTURE]
        self.assertIn("bool ensure_alesha_scratch(", vc)
        self.assertIn("if (buf_bytes == 0) return true;", vc)
        self.assertEqual(vc.count("ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)"), 2)
        self.assertIn("if (prof_ == nullptr || prof_h_.empty()) return;", vc)
        self.assertIn("if (trace_h_ != nullptr && trace_n_ > 0) std::memset(", vc)
        self.assertIn("if (h_bal_ != nullptr && !bal_p_.empty()) std::memset(", vc)

    def test_nan_inject_dynamic_parser_model(self) -> None:
        def parse_and_match(raw: str | None, nf_mask: int, counter: list[int]) -> bool:
            if not raw:
                return False
            vals = []
            for tok in raw.split(","):
                tok = tok.strip()
                if not tok:
                    break
                try:
                    n = int(tok, 10)
                except ValueError:
                    break
                if n > 0:
                    vals.append(n)
            if not vals:
                return False
            counter[0] += 1
            k = counter[0]
            return nf_mask == 0 and k in vals

        c = [0]
        self.assertFalse(parse_and_match(None, 0, c))
        self.assertEqual(c[0], 0)
        self.assertFalse(parse_and_match("0,-3,abc", 0, c))
        self.assertEqual(c[0], 0)
        self.assertFalse(parse_and_match("2,4", 0, c))
        self.assertEqual(c[0], 1)
        self.assertTrue(parse_and_match("2,4", 0, c))
        self.assertEqual(c[0], 2)
        self.assertFalse(parse_and_match("2,4", 1, c))
        self.assertEqual(c[0], 3)
        self.assertTrue(parse_and_match("2,4", 0, c))
        self.assertEqual(c[0], 4)


if __name__ == "__main__":
    unittest.main()
