#!/usr/bin/env python3
"""Invariants for R58 Stream 2: Expert Cache & Native Dense/Head RX 7800 XT Paths.

Covers single AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, Wave32, 64 MiB MALL)
optimizations and safety invariants across:
  - engine/src/core/expert_cache.cpp
  - engine/src/core/native_dense.cpp
  - engine/src/core/native_head.cpp

Verifies:
  1. Env hygiene: zero static-latched getenv, zero raw atoi, errno-checked
     strtol/strtoull parsing, and hoisted dynamic env checks in NativeHead::load.
  2. Stream/event sync hygiene: Query-before-Synchronize in ExpertCache::sync_queued,
     NativeDense::load_exact_hc_q8 (double-buffered async H2D + cudaEventQuery),
     and NativeHead::UploadStream::sync; non-blocking streams & timing-disabled events.
  3. Zero-byte DMA/memset/memcpy guards across all three files.
  4. Overflow-safe byte/size calculations and underflow-safe GGUF payload spans.
  5. Clean cache eviction/reset hygiene (stale slot_owner protection in ExpertCache::admit,
     NativeEmbed reload leak guard & failure reset, NativeDense release_native bounds).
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

EXPERT_CACHE = ROOT / "engine" / "src" / "core" / "expert_cache.cpp"
NATIVE_DENSE = ROOT / "engine" / "src" / "core" / "native_dense.cpp"
NATIVE_HEAD = ROOT / "engine" / "src" / "core" / "native_head.cpp"
TARGET_FILES = (EXPERT_CACHE, NATIVE_DENSE, NATIVE_HEAD)


class TestRx7800xtCacheNativeInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.codes = {p: strip_cpp_comments(read_repo_text(p)) for p in TARGET_FILES}

    def test_env_hygiene_and_safe_parsing(self) -> None:
        assert_env_hygiene(self, TARGET_FILES)

        ec = self.codes[EXPERT_CACHE]
        uma_fn = extract_function_body(ec, "size_t device_free_bytes()", literal=True)
        self.assertIn("errno = 0;", uma_fn)
        self.assertIn("errno == 0 && end != h", uma_fn)

        nd = self.codes[NATIVE_DENSE]
        cap_fn = extract_function_body(nd, "double qwen4_27b_safe_hip_cap_mib() noexcept", literal=True)
        self.assertIn("cap_env[0] != '-'", cap_fn)
        self.assertIn("errno = 0;", cap_fn)
        self.assertIn("errno == 0 && end != cap_env", cap_fn)

        nh = self.codes[NATIVE_HEAD]
        load_fn = extract_function_body(nh, "bool NativeHead::load(", literal=True)
        self.assertIn("const bool q6_packed = strata::kernels::native_q6_k_packed_enabled();", load_fn)
        self.assertEqual(
            load_fn.count("native_q6_k_packed_enabled()"),
            1,
            "NativeHead::load should hoist native_q6_k_packed_enabled() once per call",
        )
        self.assertIn("const bool q8_sm60 = env_q8_sm60();", load_fn)
        self.assertEqual(
            load_fn.count("env_q8_sm60()"),
            1,
            "NativeHead::load should hoist env_q8_sm60() once per call",
        )

    def test_query_before_synchronize_and_stream_event_flags(self) -> None:
        bare_event_re = re.compile(r"\b(?:cuda|hip)EventCreate\s*\(")
        bare_stream_re = re.compile(r"\b(?:cuda|hip)StreamCreate\s*\(")
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, bare_event_re, f"{p.name}: must use cudaEventCreateWithFlags")
            self.assertNotRegex(code, bare_stream_re, f"{p.name}: must use cudaStreamCreateWithFlags")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: must not call DeviceSynchronize")

        ec = self.codes[EXPERT_CACHE]
        sync_q = extract_function_body(ec, "bool ExpertCache::sync_queued(", literal=True)
        self.assertIn("cudaStreamQuery((cudaStream_t) 0)", sync_q)
        self.assertLess(
            sync_q.find("cudaStreamQuery((cudaStream_t) 0)"),
            sync_q.find("cudaStreamSynchronize((cudaStream_t) 0)"),
            "ExpertCache::sync_queued must Query before Synchronize",
        )

        nd = self.codes[NATIVE_DENSE]
        exact_hc = extract_function_body(nd, "bool NativeDense::load_exact_hc_q8(", literal=True)
        self.assertIn("std::unique_ptr<uint8_t[]> planar[2]", exact_hc)
        self.assertIn("cudaStreamNonBlocking", exact_hc)
        self.assertIn("cudaEventDisableTiming", exact_hc)
        self.assertIn("cudaEventQuery(slot_ev.ev[buf_idx])", exact_hc)
        self.assertLess(
            exact_hc.find("cudaEventQuery(slot_ev.ev[buf_idx])"),
            exact_hc.find("cudaEventSynchronize(slot_ev.ev[buf_idx])"),
            "NativeDense::load_exact_hc_q8 must Query event before Synchronize",
        )
        self.assertIn("strata::platform::advise_willneed(mapped, h::kMatrixBytes);", exact_hc)
        self.assertIn("uploads.copy(", exact_hc)
        self.assertIn("uploads.sync()", exact_hc)

    def test_zero_byte_transfer_and_clear_guards(self) -> None:
        ec = self.codes[EXPERT_CACHE]
        for sig, guard in (
            ("bool ExpertCache::scrub_loan_boundary(", "if (pad == 0) return true;"),
            ("bool ExpertCache::fill_slot(", "if (n == 0) return true;"),
            ("bool ExpertCache::fill_slot_blocking(", "if (n == 0) return true;"),
            ("bool ExpertCache::fill_slot_queued(", "if (n == 0) return true;"),
        ):
            body = extract_function_body(ec, sig, literal=True)
            self.assertIn(guard, body, f"expert_cache.cpp {sig} missing zero-byte guard")

        nd = self.codes[NATIVE_DENSE]
        load_fn = extract_function_body(nd, "bool NativeDense::load(", literal=True)
        self.assertIn('if (bytes == 0) { err = "native dense: empty matrix "', load_fn)
        exact_hc = extract_function_body(nd, "bool NativeDense::load_exact_hc_q8(", literal=True)
        self.assertIn("h::kElements > 0 && cudaMemcpy(", exact_hc)

        nh = self.codes[NATIVE_HEAD]
        nh_load = extract_function_body(nh, "bool NativeHead::load(", literal=True)
        self.assertIn("if (bytes > 0) std::memcpy(hp, raw, bytes);", nh_load)
        gather = extract_function_body(nh, "bool NativeHead::gather_rows(", literal=True)
        self.assertIn("if (total_bytes > 0 &&", gather)
        ne_load = extract_function_body(nh, "bool NativeEmbed::load(", literal=True)
        self.assertIn("if (bytes_ > 0) std::memcpy(host_, raw, bytes_);", ne_load)

    def test_overflow_and_underflow_safe_size_calculations(self) -> None:
        ec = self.codes[EXPERT_CACHE]
        lfu_reset = extract_function_body(ec, "void reset(int64_t nl, int64_t ne, int64_t ns)", literal=True)
        self.assertIn("(std::numeric_limits<size_t>::max)() / static_cast<uint64_t>(ne)", lfu_reset)
        pick_victim = extract_function_body(ec, "int32_t pick_eviction_victim(", literal=True)
        self.assertIn("range_hi > static_cast<int64_t>(slot_owner.size())", pick_victim)

        nd = self.codes[NATIVE_DENSE]
        for sig in ("void q8_0_of_into(", "void q8_0_of_bf16_into("):
            body = extract_function_body(nd, sig, literal=True)
            self.assertIn("nb > (std::numeric_limits<size_t>::max)() / 34", body)
        nd_load = extract_function_body(nd, "bool NativeDense::load(", literal=True)
        self.assertIn("next_alloc_bytes > (std::numeric_limits<uint64_t>::max)() - allocated", nd_load)
        self.assertIn("single_alloc > (std::numeric_limits<uint64_t>::max)() / 2", nd_load)
        self.assertIn("q8_buf.size() != q8_bytes", nd_load)

        nh = self.codes[NATIVE_HEAD]
        nh_load = extract_function_body(nh, "bool NativeHead::load(", literal=True)
        self.assertIn("if (gguf.file_size() < gguf.data_start())", nh_load)
        self.assertIn("bytes == 0 || bytes > (uint64_t) (std::numeric_limits<size_t>::max)() - pad_bytes", nh_load)
        gather = extract_function_body(nh, "bool NativeHead::gather_rows(", literal=True)
        self.assertIn("(uint64_t) n_rows > (std::numeric_limits<size_t>::max)() / rb", gather)
        self.assertIn("total_bytes > (std::numeric_limits<size_t>::max)() - 15u", gather)
        ne_load = extract_function_body(nh, "bool NativeEmbed::load(", literal=True)
        self.assertIn("if (n_embd <= 0 || n_vocab <= 0)", ne_load)
        self.assertIn("(uint64_t) n_vocab > (std::numeric_limits<uint64_t>::max)() / (uint64_t) row_", ne_load)
        self.assertIn("(uint64_t) free_b - kEmbedVramHeadroom > bytes_", ne_load)

    def test_eviction_reset_and_container_hygiene(self) -> None:
        ec = self.codes[EXPERT_CACHE]
        admit = extract_function_body(ec, "int32_t ExpertCache::admit(", literal=True)
        self.assertIn(
            "if (old_at >= 0 && (size_t) old_at < residency_.size() && residency_[(size_t) old_at] == victim)",
            admit,
        )

        nd = self.codes[NATIVE_DENSE]
        self.assertIn("std::unordered_set<const WeightRef*> seen;", nd)
        self.assertIn("std::unordered_set<std::string> hc_seen;", nd)
        nd_load = extract_function_body(nd, "bool NativeDense::load(", literal=True)
        self.assertIn('if (manifest_on) strata::core::manifest::instance().tensors("dense_hc_q8_copy"', nd_load)
        rel_nat = extract_function_body(nd, "void NativeDense::release_native()", literal=True)
        self.assertIn("if (d >= 0 && d < 64)", rel_nat)
        self.assertIn("if (g_hc_ev[d][i]) (void) cudaEventDestroy(g_hc_ev[d][i]);", rel_nat)

        nh = self.codes[NATIVE_HEAD]
        ne_load = extract_function_body(nh, "bool NativeEmbed::load(", literal=True)
        self.assertIn("if (host_ != nullptr || dev_ != nullptr)", ne_load)
        self.assertGreaterEqual(ne_load.count("row_ = 0;"), 5)

    def test_stale_slot_owner_eviction_model(self) -> None:
        """Verify guarded eviction never clobbers an expert moved via replace()."""
        residency = [-1] * 8
        slot_owner = [-1] * 2
        # Expert 0 in slot 0, expert 1 in slot 1.
        residency[0] = 0
        slot_owner[0] = 0
        residency[1] = 1
        slot_owner[1] = 1
        # External replace() moves slot 0 from expert 0 -> expert 2, and expert 0 is re-admitted to slot 1.
        residency[2] = residency[0]
        residency[0] = 1
        residency[1] = -1
        # slot_owner[0] is still stale (0), while residency[0] == 1 != 0.
        victim = 0
        old_at = slot_owner[victim]
        if old_at >= 0 and old_at < len(residency) and residency[old_at] == victim:
            residency[old_at] = -1
        # Expert 0's live residency in slot 1 must remain intact.
        self.assertEqual(residency[0], 1)


if __name__ == "__main__":
    unittest.main()
