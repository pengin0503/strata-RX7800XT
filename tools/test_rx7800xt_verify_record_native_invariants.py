#!/usr/bin/env python3
"""Invariants for R55 Stream 9: Verify Record & Native Dense/Head Execution.

Covers pengin0503/strata-RX7800XT R55 Stream 9 (model-agnostic & quant-agnostic):
  - engine/src/core/verify_record.inl
  - engine/src/core/verify_record_qsa.inl
  - engine/src/core/native_dense.cpp
  - engine/src/core/native_head.cpp

Verifies:
  1. Env hygiene: zero raw atoi/std::atoi, zero static-latched getenv (including
     static std::atomic caches in vr_env_* and static const env_opt_bool in loops),
     zero per-layer/per-shard env lookups inside hot loops, and errno-checked strtol.
  2. Stream & event sync hygiene: Query-before-Synchronize on all stream sync paths,
     cudaEventDisableTiming on all event creations, cudaStreamNonBlocking on all
     stream creations, and zero cudaDeviceSynchronize/hipDeviceSynchronize.
  3. Zero-byte transfer/clear guards across verify_record, verify_record_qsa,
     native_dense, and native_head (plus self-copy skip in materialize_logits).
  4. Zero-churn allocation invariants: stack-backed layer/HC scratch in verify_record,
     zero std::vector allocations in verify_record_qsa, hoisted shard vectors and
     string_view prefix/suffix filtering in native_dense, and conditional pos0/pos1
     allocation in native_head::gather_rows.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFY_RECORD = ROOT / "engine" / "src" / "core" / "verify_record.inl"
VERIFY_RECORD_QSA = ROOT / "engine" / "src" / "core" / "verify_record_qsa.inl"
NATIVE_DENSE = ROOT / "engine" / "src" / "core" / "native_dense.cpp"
NATIVE_HEAD = ROOT / "engine" / "src" / "core" / "native_head.cpp"
TARGET_FILES = (VERIFY_RECORD, VERIFY_RECORD_QSA, NATIVE_DENSE, NATIVE_HEAD)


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


class TestRx7800xtVerifyRecordNativeInvariants(unittest.TestCase):
    def setUp(self):
        self.texts = {p: p.read_text(encoding="utf-8") for p in TARGET_FILES}
        self.codes = {p: _strip_comments(txt) for p, txt in self.texts.items()}

    def test_zero_raw_atoi_and_safe_strtol_parsing(self):
        atoi_re = re.compile(r"\b(?:std::)?atoi\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, atoi_re, f"{p.name}: must not use raw atoi/std::atoi")

        vr = self.codes[VERIFY_RECORD]
        self.assertIn("errno = 0;", vr)
        self.assertIn("std::strtol(s, &endp, 10)", vr)

        nh = self.codes[NATIVE_HEAD]
        self.assertNotIn("env_atoi_nonzero", nh)
        self.assertIn("env_int_nonzero", nh)
        self.assertIn("std::strtol(s, &end, 10)", nh)

    def test_zero_static_latched_getenv(self):
        static_env_re = re.compile(
            r"\bstatic\b[^;{}]*\b(?:std::getenv|getenv|env_opt_bool|env_nonzero|env_default_on|env_is_one)\s*\("
        )
        for p, code in self.codes.items():
            self.assertNotRegex(
                code,
                static_env_re,
                f"{p.name}: must not static-latch getenv or env helpers",
            )

        # Verify all vr_env_* helpers in verify_record.inl are dynamic (no static std::atomic cache).
        vr = self.codes[VERIFY_RECORD]
        vr_helpers = _extract_block(vr, "namespace {", "bool Verifier::record_window")
        self.assertNotIn(
            "static std::atomic",
            vr_helpers,
            "verify_record.inl: vr_env_* helpers must not static-latch env vars via static std::atomic",
        )

    def test_zero_env_lookups_inside_hot_loops(self):
        vr = self.codes[VERIFY_RECORD]
        pre_body = _extract_block(vr, "auto pre = [&]", '#include "verify_record_ffn.inl"')
        env_call_re = re.compile(
            r"\b(?:std::getenv|getenv|env_opt_bool|env_nonzero|env_default_on|env_is_one|vr_env_[a-z0-9_]+)\s*\("
        )
        self.assertNotRegex(
            pre_body,
            env_call_re,
            "verify_record.inl: pre() per-layer lambda must not query env vars directly",
        )
        self.assertIn("const bool eq8_fused_ok =", _extract_block(vr, "bool Verifier::record_window", "auto pre = [&]"))
        self.assertIn("const bool ple_nat_bf16 =", _extract_block(vr, "bool Verifier::record_window", "auto pre = [&]"))

        vrq = self.codes[VERIFY_RECORD_QSA]
        self.assertNotRegex(
            vrq,
            env_call_re,
            "verify_record_qsa.inl: per-layer QSA recording must not query env vars",
        )

        nd = self.codes[NATIVE_DENSE]
        load_body = _extract_block(nd, "bool NativeDense::load(", "bool NativeDense::gguf_carries_q8_hc(")
        shard_loop = _extract_block(load_body, "for (const auto& path : shards)", "if (manifest_on)")
        self.assertNotRegex(
            shard_loop,
            re.compile(r"\b(?:std::)?getenv\s*\("),
            "native_dense.cpp: per-shard loop in NativeDense::load must not call getenv",
        )

    def test_stream_and_event_sync_hygiene(self):
        bare_event_re = re.compile(r"\b(?:cuda|hip)EventCreate\s*\(")
        bare_stream_re = re.compile(r"\b(?:cuda|hip)StreamCreate\s*\(")
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")
        for p, code in self.codes.items():
            self.assertNotRegex(code, bare_event_re, f"{p.name}: must use cudaEventCreateWithFlags(DisableTiming)")
            self.assertNotRegex(code, bare_stream_re, f"{p.name}: must use cudaStreamCreateWithFlags(NonBlocking)")
            self.assertNotRegex(code, dev_sync_re, f"{p.name}: must not call cudaDeviceSynchronize/hipDeviceSynchronize")

        # Verify Query-before-Synchronize on all stream sync sites.
        vr = self.codes[VERIFY_RECORD]
        self.assertNotIn("cudaStreamSynchronize(", vr, "verify_record.inl must use verify_helper_sync_stream")
        self.assertIn("verify_helper_sync_stream(cs_)", vr)

        vrq = self.codes[VERIFY_RECORD_QSA]
        self.assertNotIn("cudaStreamSynchronize(", vrq)

        nd = self.codes[NATIVE_DENSE]
        shard_sync = _extract_block(nd, "struct ShardUploads", "bool NativeDense::served_names")
        self.assertIn("cudaStreamQuery(stream)", shard_sync)
        self.assertLess(
            shard_sync.find("cudaStreamQuery(stream)"),
            shard_sync.find("cudaStreamSynchronize(stream)"),
            "native_dense.cpp: ShardUploads::sync must Query before Synchronize",
        )
        self.assertIn("cudaEventDisableTiming", nd)
        self.assertIn("cudaStreamNonBlocking", nd)

        nh = self.codes[NATIVE_HEAD]
        up_sync = _extract_block(nh, "struct UploadStream", "void ck_cuda")
        self.assertIn("cudaStreamQuery(s)", up_sync)
        self.assertLess(
            up_sync.find("cudaStreamQuery(s)"),
            up_sync.find("cudaStreamSynchronize(s)"),
            "native_head.cpp: UploadStream::sync must Query before Synchronize",
        )
        self.assertIn("cudaEventDisableTiming", nh)
        self.assertIn("cudaStreamNonBlocking", nh)

    def test_zero_byte_transfer_and_clear_guards(self):
        vr = self.codes[VERIFY_RECORD]
        rs_body = _extract_block(vr, "std::string Verifier::route_stats_report()", "std::string Verifier::profile_report()")
        self.assertIn("if (L <= 0) return std::string();", rs_body)
        self.assertIn("stats_bytes == 0", rs_body)

        vrq = self.codes[VERIFY_RECORD_QSA]
        self.assertIn("rows > 0 && HD > 0", vrq)
        self.assertIn("if (TS <= 0) return;", vrq)

        nd = self.codes[NATIVE_DENSE]
        shard_uploads = _extract_block(nd, "struct ShardUploads", "bool NativeDense::served_names")
        self.assertIn("if (bytes == 0) return cudaSuccess;", shard_uploads)

        nh = self.codes[NATIVE_HEAD]
        self.assertIn("if (ok1 && peer_arg_bytes > 0)", nh)
        self.assertIn("if (status == cudaSuccess && host == nullptr && bytes > 0)", nh)
        self.assertIn("if (rb == 0)", nh)
        self.assertIn("if (q8_bytes > 0)", nh)
        self.assertIn("if (n == 0 || (!peer && dst == src)) return true;", nh)
        self.assertIn("if (bytes_ == 0) return false;", nh)

    def test_zero_churn_allocation_and_prefetch_invariants(self):
        vr = self.codes[VERIFY_RECORD]
        self.assertIn("int64_t gdn_idx_stack[256], qsa_idx_stack[256];", vr)
        self.assertIn("FusedGrArgs fa[kFusedGrWideT];", vr)
        self.assertIn("const bool use_eq8_fused =", vr)

        vrq = self.codes[VERIFY_RECORD_QSA]
        self.assertNotIn("std::vector", vrq, "verify_record_qsa.inl must not allocate std::vector per layer")
        self.assertGreaterEqual(vrq.count("vr_prefetch_r("), 4)

        nd = self.codes[NATIVE_DENSE]
        load_body = _extract_block(nd, "bool NativeDense::load(", "bool NativeDense::gguf_carries_q8_hc(")
        before_loop = _extract_block(load_body, "bool have_architecture = false;", "for (const auto& path : shards)")
        self.assertIn("std::vector<uint64_t> offsets;", before_loop)
        self.assertIn("std::vector<Projection> projections;", before_loop)
        self.assertIn("hc_q8_name_sv(std::string_view", nd)
        add_skip = _extract_block(nd, "bool NativeDense::add_hc_skip(", "const uint16_t* NativeDense::hc_bf16_view(")
        self.assertIn("std::string_view n(name);", add_skip)

        nh = self.codes[NATIVE_HEAD]
        gather = _extract_block(nh, "bool NativeHead::gather_rows(", "void NativeHead::run_verify_split(")
        self.assertIn("if (both_halves) {", gather)
        self.assertIn("if (both_halves) pos0.push_back(i);", gather)
        self.assertIn("if (both_halves) pos1.push_back(i);", gather)


if __name__ == "__main__":
    unittest.main()
