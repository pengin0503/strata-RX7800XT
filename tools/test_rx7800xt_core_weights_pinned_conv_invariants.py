#!/usr/bin/env python3
"""Invariants and property proofs for R60 Stream 2: core weight loading,
pinned memory staging, and conversation file persistence on RX 7800 XT
(gfx1101, 16 GiB VRAM, Wave32, ROCm 10.2).

Covers:
  - engine/src/core/weights.cpp
  - engine/src/core/pinned.cu
  - engine/src/core/conversation_file.cpp
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import (
    REPO_ROOT as ROOT,
    assert_no_raw_atoi_getenv,
    assert_no_static_getenv,
    extract_function_body,
    read_repo_text,
    strip_cpp_comments,
)

WEIGHTS_CPP = ROOT / "engine" / "src" / "core" / "weights.cpp"
PINNED_CU = ROOT / "engine" / "src" / "core" / "pinned.cu"
CONV_FILE_CPP = ROOT / "engine" / "src" / "core" / "conversation_file.cpp"
AUDIT_SHARED = ROOT / "tools" / "audit_shared_align.py"
AUDIT_ROOFLINE = ROOT / "tools" / "audit_rdna3_roofline.py"

_RE_ATOL_FAMILY = re.compile(r"\b(?:std::)?a(?:toi|tol|toll)\s*\(")
UINT64_MAX = (1 << 64) - 1


def _model_query_before_sync(query_status: int, sync_status: int) -> tuple[int, bool, bool]:
    """Reference model for sync_stream_query_first / StreamGuard::sync.

    Returns (returned_error, called_sync, cleared_sticky_error).
    0 = cudaSuccess, 600 = cudaErrorNotReady, other = error.
    """
    if query_status == 0:
        return 0, False, False
    if query_status != 600:
        return query_status, False, True
    return sync_status, True, (sync_status != 0)


def _model_load_experts_overflow(blob_bytes: int, blobs_per_layer: int, layers: int) -> bool:
    if blob_bytes > 0 and blobs_per_layer > UINT64_MAX // blob_bytes:
        return True
    layer_bytes = blobs_per_layer * blob_bytes
    if layer_bytes > 0 and layers > UINT64_MAX // layer_bytes:
        return True
    return False


class TestCoreWeightsPinnedConvInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.weights_raw = read_repo_text(WEIGHTS_CPP)
        cls.pinned_raw = read_repo_text(PINNED_CU)
        cls.conv_raw = read_repo_text(CONV_FILE_CPP)
        cls.weights = strip_cpp_comments(cls.weights_raw)
        cls.pinned = strip_cpp_comments(cls.pinned_raw)
        cls.conv = strip_cpp_comments(cls.conv_raw)

    # --- 1. Env hygiene across all 3 owned files ---
    def test_env_hygiene_zero_static_getenv_and_raw_atoi(self) -> None:
        for name, raw in (
            ("weights.cpp", self.weights_raw),
            ("pinned.cu", self.pinned_raw),
            ("conversation_file.cpp", self.conv_raw),
        ):
            assert_no_static_getenv(self, raw, name)
            assert_no_raw_atoi_getenv(self, raw, name, pattern=_RE_ATOL_FAMILY)

    def test_weights_env_hoisted_and_safe_parsed(self) -> None:
        pf = extract_function_body(self.weights, r"uint64_t\s+prefault_window_bytes\s*\(\s*\)")
        self.assertIn('std::getenv("STRATA_WEIGHT_PREFAULT_MIB")', pf)
        self.assertIn("std::from_chars(", pf)
        self.assertNotIn("static", pf)

        load_fn = extract_function_body(self.weights, r"bool\s+WeightTable::load\s*\([^)]*\)")
        idx_budget = load_fn.index("const uint64_t prefault_budget =")
        idx_loop = load_fn.rindex("for (size_t row_i = 0; row_i < rows.size(); ++row_i)")
        self.assertLess(idx_budget, idx_loop)

    # --- 2. pinned.cu invariants ---
    def test_pinned_query_before_sync_and_sticky_error_clearing(self) -> None:
        helper = extract_function_body(
            self.pinned, r"inline\s+cudaError_t\s+sync_stream_query_first\s*\([^)]*\)\s*noexcept"
        )
        self.assertIn("cudaStreamQuery(s)", helper)
        self.assertIn("cudaErrorNotReady", helper)
        self.assertIn("cudaStreamSynchronize(s)", helper)
        self.assertIn("cudaGetLastError()", helper)

        sb = extract_function_body(self.pinned, r"StreamStats\s+stream_bandwidth\s*\([^)]*\)")
        self.assertGreaterEqual(sb.count("sync_stream_query_first("), 4)
        self.assertNotIn("cudaStreamSynchronize(", sb)
        self.assertGreaterEqual(sb.count("cudaGetLastError()"), 5)
        # Bounds & overflow checks precede st.bytes multiplication
        self.assertIn("bytes > UINT64_MAX / (uint64_t) iters", sb)
        self.assertLess(sb.index("iters <= 0"), sb.index("st.bytes = bytes * (uint64_t) iters;"))

    def test_pinned_overflow_guards_nothrow_and_teardown(self) -> None:
        le = extract_function_body(self.pinned, r"LoadStats\s+load_experts\s*\([^)]*\)")
        self.assertIn("UINT64_MAX / blob_bytes", le)
        self.assertIn("UINT64_MAX / layer_bytes", le)

        ler = extract_function_body(
            self.pinned,
            r"LoadStats\s+load_experts_ranges\s*\([^)]*const\s+PadMap\*\s+pad,\s*bool\s+drop_behind\s*\)",
        )
        self.assertIn("pad->dst_off.size() < layers", ler)
        self.assertIn("b > UINT64_MAX - st.bytes || b > UINT64_MAX - off", ler)
        self.assertIn("new (std::nothrow) uint8_t[(size_t) chunk]", ler)
        self.assertIn("if (pad != nullptr && !buf)", ler)

        dtor = extract_function_body(self.pinned, r"PinnedArena::~PinnedArena\s*\(\s*\)")
        self.assertIn("cudaGetLastError()", dtor)
        self.assertIn("pin_ranges.shrink_to_fit();", dtor)
        self.assertIn("locked_ranges.shrink_to_fit();", dtor)
        self.assertIn("slice_starts.shrink_to_fit();", dtor)
        self.assertIn("bounds_.shrink_to_fit();", dtor)
        self.assertIn("alias_claims.shrink_to_fit();", dtor)

        unreg = extract_function_body(self.pinned, r"int\s+unregister_arena_ranges\s*\(\s*\)")
        self.assertIn("g_reg_starts.shrink_to_fit();", unreg)

        reg_slices = extract_function_body(self.pinned, r"void\s+PinnedArena::register_slices\s*\([^)]*\)")
        self.assertIn("INT_MAX - 1", reg_slices)
        self.assertIn("registered_bytes < capacity", reg_slices)

    def test_pinned_rdna3_static_audits_zero_findings(self) -> None:
        for script, extra in ((AUDIT_SHARED, ["--fail-on", "P2"]), (AUDIT_ROOFLINE, ["--fail-on", "P2", "--audit"])):
            proc = subprocess.run(
                [sys.executable, str(script), *extra, str(PINNED_CU)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{script.name} failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("P0=0", proc.stdout)
            self.assertIn("P1=0", proc.stdout)
            self.assertIn("P2=0", proc.stdout)

    # --- 3. weights.cpp invariants ---
    def test_weights_query_before_sync_and_guards(self) -> None:
        sg = extract_function_body(self.weights, r"struct\s+StreamGuard")
        self.assertIn("cudaStreamQuery(s)", sg)
        self.assertIn("cudaErrorNotReady", sg)
        self.assertIn("cudaStreamSynchronize(s)", sg)
        self.assertIn("cudaGetLastError()", sg)
        self.assertIn("s = nullptr;", sg)

        load_fn = extract_function_body(self.weights, r"bool\s+WeightTable::load\s*\([^)]*\)")
        self.assertIn("cudaEventQuery(slot_ev.ev[cur_slot])", load_fn)
        self.assertIn("cudaEventSynchronize(slot_ev.ev[cur_slot])", load_fn)
        self.assertIn("stage_bytes > (std::numeric_limits<size_t>::max)()", load_fn)
        self.assertIn("scratch_bytes > (std::numeric_limits<size_t>::max)()", load_fn)
        self.assertIn("pack_dir_.shrink_to_fit();", load_fn)

        read_next = extract_function_body(self.weights, r"bool\s+read_next\s*\([^)]*\)")
        self.assertIn("if (n == 0) return true;", read_next)
        self.assertIn("if (f == nullptr || dst == nullptr)", read_next)

        seek_to = extract_function_body(self.weights, r"bool\s+seek_to\s*\([^)]*\)")
        self.assertIn("if (f == nullptr)", seek_to)

        gather = extract_function_body(self.weights, r"void\s+gather_bf16_high\s*\([^)]*\)\s*noexcept")
        self.assertIn("if (count == 0 || src == nullptr || dst == nullptr) return;", gather)

        bf16_read = extract_function_body(self.weights, r"bool\s+WeightTable::Bf16Reader::read_impl\s*\([^)]*\)")
        self.assertIn("new (std::nothrow) uint8_t[needed]", bf16_read)
        self.assertIn("resize->shrink_to_fit();", bf16_read)

        hc_q8 = extract_function_body(self.weights, r"bool\s+WeightTable::load_hc_q8\s*\([^)]*\)")
        self.assertIn("w.src_off > INT64_MAX || w.src_bytes > INT64_MAX - w.src_off", hc_q8)

    # --- 4. conversation_file.cpp invariants ---
    def test_conversation_file_guards_and_cleanup(self) -> None:
        out_raw = extract_function_body(self.conv, r"void\s+raw\s*\(\s*const\s+void\*\s+p,\s*size_t\s+c\s*\)")
        self.assertIn("if (!p) { ok = false; return; }", out_raw)

        out_vec = extract_function_body(self.conv, r"template<class T>\s*void\s+vec\s*\(\s*const\s+std::vector<T>&\s+v\s*\)")
        self.assertIn("sizeof(T)", out_vec)
        self.assertIn("overflow = true;", out_vec)

        out_src = extract_function_body(
            self.conv, r"void\s+source\s*\(\s*const\s+SessionKvSource&\s+s,\s*size_t\s+part\s*\)"
        )
        self.assertIn("if (part >= s.sizes.size())", out_src)
        self.assertIn("if (!d || c == 0)", out_src)

        in_raw = extract_function_body(self.conv, r"bool\s+raw\s*\(\s*void\*\s+p,\s*size_t\s+c\s*\)")
        self.assertIn('if (!f) return fail("null file source");', in_raw)

        in_vec = extract_function_body(self.conv, r"template<class T>\s*bool\s+vec\s*\(")
        self.assertIn("v.shrink_to_fit();", in_vec)

        in_buf = extract_function_body(self.conv, r"bool\s+buffer\s*\(\s*ConversationBuffer&\s+b,\s*size_t\s+part\s*\)")
        self.assertIn("b = {};", in_buf)

        hasher = extract_function_body(self.conv, r"void\s+SessionHasher::update\s*\([^)]*\)")
        self.assertIn("if (!n || !data) return;", hasher)

        save_cp = extract_function_body(self.conv, r"bool\s+session_save_checkpoints\s*\([^)]*\)")
        self.assertIn("out.shrink_to_fit();", save_cp)
        self.assertIn("out.reserve(1);", save_cp)

        write_impl = extract_function_body(self.conv, r"bool\s+write_impl\s*\([^)]*\)")
        self.assertIn("bytes = 0;", write_impl)
        self.assertIn("error.clear();", write_impl)
        self.assertIn("if (path.empty())", write_impl)

        read_impl = extract_function_body(self.conv, r"bool\s+read_impl\s*\([^)]*\)")
        self.assertIn("bytes = 0;", read_impl)
        self.assertIn("if (path.empty())", read_impl)
        self.assertIn("(void) raw.close();", read_impl)

    # --- 5. Property proofs ---
    def test_query_before_sync_model_proof(self) -> None:
        # Already complete: avoids blocking sync, no error clear needed
        self.assertEqual(_model_query_before_sync(0, 0), (0, False, False))
        # Pending then succeeds: calls sync once, no sticky error
        self.assertEqual(_model_query_before_sync(600, 0), (0, True, False))
        # Pending then fails: calls sync once and clears sticky error
        self.assertEqual(_model_query_before_sync(600, 700), (700, True, True))
        # Immediate error on query: skips blocking sync and clears sticky error
        self.assertEqual(_model_query_before_sync(700, 0), (700, False, True))

    def test_load_experts_overflow_model_proof(self) -> None:
        self.assertFalse(_model_load_experts_overflow(0, UINT64_MAX, UINT64_MAX))
        self.assertFalse(_model_load_experts_overflow(1 << 20, 128, 64))
        self.assertTrue(_model_load_experts_overflow(1 << 40, 1 << 30, 1))
        self.assertTrue(_model_load_experts_overflow(1 << 30, 1 << 20, 1 << 20))


if __name__ == "__main__":
    unittest.main()
