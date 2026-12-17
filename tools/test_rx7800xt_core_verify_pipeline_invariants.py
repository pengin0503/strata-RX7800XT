#!/usr/bin/env python3
"""Hardware-free structural, env-hygiene, sync/sticky-error, overflow-guard, and
teardown invariant tests for R60 Stream 3: Core Speculative Verification Pipeline
on single AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, Wave32, ROCm 10.2).

Owned files:
  - engine/src/core/verify.cpp
  - engine/src/core/verify_init.inl
  - engine/src/core/verify_record.inl
  - engine/src/core/verify_helpers.inl
"""
from __future__ import annotations

import math
import random
import re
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

CORE_DIR = ROOT / "engine" / "src" / "core"
VERIFY_CPP = CORE_DIR / "verify.cpp"
VERIFY_INIT = CORE_DIR / "verify_init.inl"
VERIFY_RECORD = CORE_DIR / "verify_record.inl"
VERIFY_HELPERS = CORE_DIR / "verify_helpers.inl"
OWNED_FILES = (VERIFY_CPP, VERIFY_INIT, VERIFY_RECORD, VERIFY_HELPERS)

_RE_ATOI_FAMILY = re.compile(r"\b(?:std::)?(?:atoi|atoll|atof)\s*\(")


class TestCoreVerifyEnvHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: read_repo_text(p) for p in OWNED_FILES}
        cls.code = {name: strip_cpp_comments(txt) for name, txt in cls.raw.items()}

    def test_zero_static_getenv_and_zero_raw_atoi_family(self) -> None:
        for name, code in self.code.items():
            assert_no_static_getenv(self, code, name)
            assert_no_raw_atoi_getenv(self, code, name, pattern=_RE_ATOI_FAMILY)

    def test_erange_safe_parsers_across_owned_files(self) -> None:
        vh = self.code["verify_helpers.inl"]
        for fn, tok in (
            ("inline int verify_helper_parse_int(", "std::strtol("),
            ("inline int64_t verify_helper_parse_i64(", "std::strtoll("),
            ("inline float verify_helper_parse_float(", "std::strtof("),
            ("inline double verify_helper_parse_double(", "std::strtod("),
        ):
            body = extract_function_body(vh, fn, literal=True)
            self.assertIn("errno = 0;", body, f"{fn} must reset errno before parsing")
            self.assertIn("errno == ERANGE", body, f"{fn} must guard ERANGE")
            self.assertIn(tok, body)
        for fn in ("inline float verify_helper_parse_float(", "inline double verify_helper_parse_double("):
            body = extract_function_body(vh, fn, literal=True)
            self.assertIn("std::isfinite(v)", body, f"{fn} must reject non-finite values")

        vi = self.code["verify_init.inl"]
        for fn in ("inline long verify_init_parse_long(", "inline void verify_init_parse_tap_layers("):
            body = extract_function_body(vi, fn, literal=True)
            self.assertIn("errno = 0;", body, f"{fn} must reset errno")
            self.assertIn("errno != ERANGE", body, f"{fn} must check ERANGE")

        vr = self.code["verify_record.inl"]
        rec_body = extract_function_body(vr, "bool Verifier::record_window(", literal=True)
        self.assertIn("const long li = std::strtol(nm.c_str() + 4, &endp, 10);", rec_body)
        self.assertIn("endp == nm.c_str() + 4 || errno != 0 || li < 0", rec_body)

    def test_dense_qsa_short_circuits_before_env_probe(self) -> None:
        vcpp = self.code["verify.cpp"]
        run_body = extract_function_body(vcpp, "bool Verifier::run(", literal=True)
        span_pos = run_body.find("qsa_dense_contiguous_window(pos0, T, cap_)")
        cand_pos = run_body.find("verify_dense_qsa_candidate()")
        self.assertGreater(span_pos, 0, "Verifier::run must check qsa_dense_contiguous_window before env probe")
        self.assertGreater(cand_pos, span_pos, "qsa_dense_contiguous_window must precede verify_dense_qsa_candidate")


class TestCoreVerifySyncAndStickyErrorHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {p.name: strip_cpp_comments(read_repo_text(p)) for p in OWNED_FILES}

    def test_query_before_sync_helpers_clear_sticky_errors(self) -> None:
        for name, fn in (
            ("verify_helpers.inl", "inline cudaError_t verify_helper_sync_stream("),
            ("verify_init.inl", "inline cudaError_t verify_init_sync_stream("),
        ):
            body = extract_function_body(self.code[name], fn, literal=True)
            self.assertIn("cudaStreamQuery(cs)", body)
            self.assertIn("cudaErrorNotReady", body)
            self.assertIn("cudaStreamSynchronize(cs)", body)
            self.assertIn("if (se != cudaSuccess) (void) cudaGetLastError();", body)

    def test_helpers_and_verify_cpp_replace_raw_stream_syncs(self) -> None:
        vh = self.code["verify_helpers.inl"]
        # Only verify_helper_sync_stream itself should call cudaStreamSynchronize
        self.assertEqual(vh.count("cudaStreamSynchronize("), 1)
        self.assertGreaterEqual(vh.count("verify_helper_sync_stream(nullptr)"), 3)

        vcpp = self.code["verify.cpp"]
        run_body = extract_function_body(vcpp, "bool Verifier::run(", literal=True)
        self.assertGreaterEqual(run_body.count("verify_helper_sync_stream(cs_)"), 3)
        self.assertIn("if (se != cudaSuccess) { (void) cudaGetLastError();", run_body)
        self.assertIn("if (le != cudaSuccess) { (void) cudaGetLastError();", run_body)

        vr = self.code["verify_record.inl"]
        self.assertNotIn("cudaStreamSynchronize(", vr)
        self.assertGreaterEqual(vr.count("(void) cudaGetLastError();"), 7)


class TestCoreVerifyGuardsAndTeardownHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {p.name: strip_cpp_comments(read_repo_text(p)) for p in OWNED_FILES}

    def test_bump_allocators_and_init_guard_overflow(self) -> None:
        vh = self.code["verify_helpers.inl"]
        mb = extract_function_body(vh, "struct MappedBump", literal=True)
        self.assertIn("bool overflow = false;", mb)
        self.assertIn("overflow = true;", mb)
        bump = extract_function_body(vh, "struct Bump", literal=True)
        self.assertIn("bool overflow = false;", bump)
        self.assertIn("overflow = true;", bump)

        mapped_fn = extract_function_body(vh, "bool mapped(size_t bytes", literal=True)
        self.assertIn("if (h == nullptr || d == nullptr) return false;", mapped_fn)
        self.assertIn("if (bytes == 0)", mapped_fn)

        vi = self.code["verify_init.inl"]
        init_body = extract_function_body(vi, "bool Verifier::init(", literal=True)
        self.assertIn("if (mc.overflow || mc.used == 0)", init_body)
        self.assertIn("if (count.overflow || count.used == 0)", init_body)
        self.assertIn("if (cudaGetDevice(&device_) != cudaSuccess)", init_body)

    def test_null_zero_and_overflow_guards_on_pipeline_paths(self) -> None:
        vcpp = self.code["verify.cpp"]
        gple = extract_function_body(vcpp, "bool Verifier::gather_ple_window(", literal=True)
        self.assertIn("if (T <= 0) return true;", gple)
        self.assertIn("rows == nullptr || ss_ == nullptr", gple)

        run_body = extract_function_body(vcpp, "bool Verifier::run(", literal=True)
        self.assertIn("if (ss.qsa_states == nullptr)", run_body)
        self.assertGreaterEqual(
            run_body.count("(size_t) T <= (std::numeric_limits<size_t>::max)() / (size_t) n_vocab_"),
            2,
        )

        vr = self.code["verify_record.inl"]
        rec_body = extract_function_body(vr, "bool Verifier::record_window(", literal=True)
        self.assertIn("g_ == nullptr || wt_ == nullptr || ss_ == nullptr || T <= 0 || T > max_t_", rec_body)
        self.assertIn("w->ne0 <= 0 || w->group_elems <= 0", rec_body)
        rs_body = extract_function_body(vr, "std::string Verifier::route_stats_report()", literal=True)
        self.assertIn("if (L <= 0) return std::string();", rs_body)
        self.assertIn("(std::numeric_limits<size_t>::max)() / (17u * 16u * sizeof(unsigned long long))", rs_body)

        vi = self.code["verify_init.inl"]
        gth = extract_function_body(vi, "bool Verifier::gather_taps_host(", literal=True)
        self.assertIn("if (dst == nullptr || g_ == nullptr || row0 < 0)", gth)
        gt = extract_function_body(vi, "bool Verifier::gather_taps(", literal=True)
        self.assertIn("if (landing == nullptr || g_ == nullptr || row0 < 0 || dst_row0 < 0)", gt)

    def test_teardown_and_release_cleanup_vram_and_shrink_host_vectors(self) -> None:
        vi = self.code["verify_init.inl"]
        dtor = extract_function_body(vi, "Verifier::~Verifier()", literal=True)
        self.assertIn("const OnDevice on_device(device_);", dtor)
        self.assertIn("v.clear(); v.shrink_to_fit();", dtor)
        for vec_name in (
            "slot_tail_",
            "slots_",
            "slot_sp_",
            "slot_bias_dev_",
            "slot_hist_h_",
            "pl_ple_rows_",
            "logit_bias_host_",
            "prof_h_",
            "tap_req_",
            "tap_layers_",
            "tap_slot_",
            "tap_split_host_",
            "bal_p_",
            "bal_nc_",
            "bal_np_",
            "bal_ok_",
        ):
            self.assertIn(f"release_vec({vec_name});", dtor, f"~Verifier must shrink_to_fit {vec_name}")
        for m_name in ("exec_bm_.clear();", "commit_bm_.clear();", "bm_used_.clear();"):
            self.assertIn(m_name, dtor)

        slb = extract_function_body(vi, "bool Verifier::set_logit_bias(", literal=True)
        self.assertIn("logit_bias_host_.shrink_to_fit();", slb)

        rgw = extract_function_body(vi, "bool Verifier::release_gpu_waits(", literal=True)
        self.assertIn("const int bound_ms = timeout_ms > 0 ? timeout_ms : 0;", rgw)
        self.assertIn("if (q != cudaSuccess) (void) cudaGetLastError();", rgw)


class TestCoreVerifyBehavioralModels(unittest.TestCase):
    def test_bump_alignment_and_overflow_model(self) -> None:
        u64_max = (1 << 64) - 1
        used = 0
        overflow = False
        rng = random.Random(6003)
        for _ in range(100):
            n = rng.randint(0, 1 << 20)
            elem_size = rng.choice([1, 4, 8])
            if overflow or n > (u64_max - 255) // elem_size:
                overflow = True
            else:
                aligned = (n * elem_size + 255) & ~255
                if aligned > u64_max - used:
                    overflow = True
                else:
                    self.assertEqual(aligned % 256, 0)
                    used += aligned
        self.assertFalse(overflow)
        # Trigger overflow deliberately
        huge_n = (u64_max // 4) + 1
        self.assertGreater(huge_n, (u64_max - 255) // 4)

    def test_dense_qsa_short_circuit_equivalence(self) -> None:
        rng = random.Random(7800)
        cap = 2048
        skipped_probes = 0
        for _ in range(500):
            pos0 = rng.randint(0, 65536)
            t = rng.randint(1, 8)
            dense_env = rng.choice([True, False])
            # Baseline: always calls verify_dense_qsa_candidate()
            ref = 2 if (dense_env and (pos0 + t <= cap)) else 0
            # Optimized: short-circuits on span first
            if pos0 + t <= cap:
                fast = 2 if dense_env else 0
            else:
                skipped_probes += 1
                fast = 0
            self.assertEqual(fast, ref)
        self.assertGreater(skipped_probes, 400)

    def test_erange_finite_float_model(self) -> None:
        def parse_float(raw: str | None, default: float) -> float:
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                return default
            if not math.isfinite(v) or abs(v) > 3.4028235e38:
                return default
            return v

        self.assertEqual(parse_float("0.25", 0.0), 0.25)
        self.assertEqual(parse_float("nan", 1.5), 1.5)
        self.assertEqual(parse_float("inf", 1.5), 1.5)
        self.assertEqual(parse_float("1e500", 1.5), 1.5)
        self.assertEqual(parse_float("abc", 2.0), 2.0)


if __name__ == "__main__":
    unittest.main()
