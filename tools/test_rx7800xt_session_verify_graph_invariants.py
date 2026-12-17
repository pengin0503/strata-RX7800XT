#!/usr/bin/env python3
"""Hardware-free structural, env-hygiene, zero-churn, and sync/event invariant tests
for R54 Stream 8: Universal Session Token Graph & Verify Graph Capture/Init on
single AMD Radeon RX 7800 XT (gfx1101, ROCm 10.2) across all models & quantizations.

Covers:
  - engine/src/core/session_token_graph.inl
  - engine/src/core/verify_batch_capture.inl
  - engine/src/core/verify_helpers.inl
  - engine/src/core/verify_init.inl
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "engine" / "src" / "core"

SESSION_TOKEN_GRAPH = CORE_DIR / "session_token_graph.inl"
VERIFY_BATCH_CAPTURE = CORE_DIR / "verify_batch_capture.inl"
VERIFY_HELPERS = CORE_DIR / "verify_helpers.inl"
VERIFY_INIT = CORE_DIR / "verify_init.inl"

OWNED_FILES = (
    SESSION_TOKEN_GRAPH,
    VERIFY_BATCH_CAPTURE,
    VERIFY_HELPERS,
    VERIFY_INIT,
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"Function/struct signature not found: {signature_prefix}")
    brace_start = src.find("{", idx)
    if brace_start < 0:
        raise AssertionError(f"Opening brace not found for: {signature_prefix}")
    depth = 0
    for i in range(brace_start, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start + 1 : i]
    raise AssertionError(f"Unclosed brace for: {signature_prefix}")


class TestEnvHygieneAcrossOwnedFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in OWNED_FILES}
        cls.code = {name: _strip_comments(txt) for name, txt in cls.raw.items()}

    def test_zero_static_const_getenv_caching(self) -> None:
        lambda_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
            re.DOTALL,
        )
        direct_pat = re.compile(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b")
        env_helper_static_pat = re.compile(
            r"\bstatic\s+(?:const\s+)?(?:bool|int|auto)\s+\w+\s*=\s*env_\w+\s*\("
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
                env_helper_static_pat.search(code),
                f"{name} must not static-cache env_* helper results",
            )

    def test_zero_raw_atoi_atoll_atof_and_safe_strto_helpers(self) -> None:
        forbidden = re.compile(r"\b(?:std::)?(?:atoi|atoll|atof)\s*\(")
        for name, code in self.code.items():
            self.assertIsNone(
                forbidden.search(code),
                f"{name} must not use raw atoi/atoll/atof",
            )
        vh = self.code["verify_helpers.inl"]
        self.assertIn("verify_helper_parse_int(", vh)
        self.assertIn("verify_helper_parse_i64(", vh)
        self.assertIn("verify_helper_parse_float(", vh)
        self.assertIn("std::strtol(", vh)
        self.assertIn("std::strtoll(", vh)
        self.assertIn("std::strtof(", vh)

    def test_zero_per_step_env_lookups_in_token_graph_and_verify_hot_paths(self) -> None:
        # session_run_token uses capture-snapshotted flush_us & strict_fence
        stg = self.code["session_token_graph.inl"]
        run_body = _extract_body(stg, "bool session_run_token(")
        self.assertNotIn("STRATA_TG_FLUSH_US", run_body)
        self.assertNotIn("STRATA_VERIFY_STRICT_FENCE", run_body)
        self.assertIn("meta.matches_runtime(&tg, cur_sig)", run_body)
        self.assertIn("meta.last_runtime_env(flush_us, strict_fence)", run_body)

        # verify_select_variant short-circuits on position threshold before select_long_on()
        vh = self.code["verify_helpers.inl"]
        sv_body = _extract_body(vh, "inline int verify_select_variant(")
        self.assertIn("pos0 + T >= select_long_at() && select_long_on()", sv_body)

        # capture_commit_batch hoists g_batch_gdn_groups and one_row outside layer loop
        vbc = self.code["verify_batch_capture.inl"]
        ccb_body = _extract_body(vbc, "bool Verifier::capture_commit_batch(")
        hoist_pos = ccb_body.find("const bool batch_gdn_groups = g_batch_gdn_groups && one_row;")
        loop_pos = ccb_body.find("for (int64_t l = lb_; l < le_ && ok; ++l)")
        self.assertGreaterEqual(hoist_pos, 0, "capture_commit_batch must hoist batch_gdn_groups")
        self.assertGreater(loop_pos, hoist_pos, "batch_gdn_groups must be hoisted before the layer loop")
        self.assertNotIn("g_batch_gdn_groups", ccb_body[loop_pos:])

        # verify_init.inl init-only helpers do not stale-cache env in static std::atomic
        vi = self.code["verify_init.inl"]
        for fn in ("verify_init_piped_concurrent_prio(", "verify_init_copy_hip_prio("):
            body = _extract_body(vi, fn)
            self.assertNotIn("static std::atomic", body, f"{fn} must not stale-cache env in static atomic")


class TestZeroChurnAndZeroByteGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {p.name: _strip_comments(p.read_text(encoding="utf-8")) for p in OWNED_FILES}

    def test_lm_head_lora_high_water_mark_vector_reuse(self) -> None:
        vh = self.code["verify_helpers.inl"]
        body = _extract_body(vh, "inline bool lm_head_lora_apply_device(")
        self.assertIn("if (mixed_elems == 0 || logits_elems == 0) return true;", body)
        self.assertIn("if (h_mixed.size() < mixed_elems) h_mixed.resize(mixed_elems);", body)
        self.assertIn("if (h_logits.size() < logits_elems) h_logits.resize(logits_elems);", body)
        self.assertIn("mixed_elems * sizeof(float)", body)
        self.assertIn("logits_elems * sizeof(float)", body)
        self.assertNotIn("h_mixed.size() * sizeof(float)", body)
        self.assertNotIn("h_logits.size() * sizeof(float)", body)

    def test_session_token_graph_zero_to_string_allocs(self) -> None:
        stg = self.code["session_token_graph.inl"]
        self.assertNotIn("std::to_string(", stg)

    def test_apply_node_priorities_hoists_vectors_outside_node_loop(self) -> None:
        vbc = self.code["verify_batch_capture.inl"]
        body = _extract_body(vbc, "void Verifier::apply_node_priorities(")
        while_pos = body.find("while (!stack.empty())")
        self.assertGreater(while_pos, 0)
        self.assertNotIn("std::vector<cudaGraphNode_t>", body[while_pos:])
        self.assertIn("if (deps.size() < nd_n) deps.resize(nd_n);", body[while_pos:])

    def test_zero_byte_guards_and_contiguous_tap_coalescing(self) -> None:
        vh = self.code["verify_helpers.inl"]
        mapped_body = _extract_body(vh, "bool mapped(size_t bytes")
        self.assertIn("if (bytes == 0)", mapped_body)

        vbc = self.code["verify_batch_capture.inl"]
        cd_body = _extract_body(vbc, "bool Verifier::capture_deferred(")
        self.assertIn("if (n <= 0) return;", cd_body)

        vi = self.code["verify_init.inl"]
        for fn in ("bool Verifier::gather_taps_host(", "bool Verifier::gather_taps("):
            body = _extract_body(vi, fn)
            self.assertIn("if (rows <= 0) return true;", body)
            self.assertIn("if (nt_all <= 0 || N <= 0) return true;", body)
            self.assertIn("if (nv == nt_all && slot0 == 0)", body)

        slb = _extract_body(vi, "bool Verifier::set_logit_bias(")
        self.assertIn("else if (bias.empty())", slb)
        self.assertIn("logit_bias_host_.clear();", slb)


class TestSyncStreamAndEventHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code = {p.name: _strip_comments(p.read_text(encoding="utf-8")) for p in OWNED_FILES}

    def test_nonblocking_capture_stream_and_query_before_sync_helpers(self) -> None:
        stg = self.code["session_token_graph.inl"]
        cap_body = _extract_body(stg, "bool session_capture_token(")
        self.assertIn("cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking)", cap_body)
        self.assertNotIn("cudaStreamCreate(&cs)", cap_body)

        for name, helper in (
            ("session_token_graph.inl", "token_graph_sync_stream"),
            ("verify_helpers.inl", "verify_helper_sync_stream"),
            ("verify_batch_capture.inl", "verify_batch_sync_stream"),
            ("verify_init.inl", "verify_init_sync_stream"),
        ):
            code = self.code[name]
            hbody = _extract_body(code, f"inline cudaError_t {helper}(")
            self.assertIn("cudaStreamQuery(cs)", hbody)
            self.assertIn("cudaErrorNotReady", hbody)
            self.assertIn("cudaStreamSynchronize(cs)", hbody)

    def test_linux_rocm_skips_redundant_post_launch_stream_query(self) -> None:
        guard = "#if !defined(__linux__) || (!defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP))"
        stg_run = _extract_body(self.code["session_token_graph.inl"], "bool session_run_token(")
        self.assertIn(guard, stg_run)

        vbc = self.code["verify_batch_capture.inl"]
        for fn in ("bool Verifier::batch_launch_rows(", "bool Verifier::batch_commit_rows("):
            body = _extract_body(vbc, fn)
            self.assertIn(guard, body, f"{fn} must skip redundant post-launch WDDM query on Linux/ROCm")

    def test_batch_graph_preupload_and_alesha_scratch_dedup(self) -> None:
        vbc = self.code["verify_batch_capture.inl"]
        self.assertIn("verify_batch_preupload_graph(", vbc)
        for fn in (
            "bool Verifier::capture_batch(",
            "bool Verifier::capture_commit_batch(",
            "bool Verifier::capture_deferred(",
        ):
            body = _extract_body(vbc, fn)
            self.assertIn("verify_batch_preupload_graph(", body, f"{fn} must pre-upload instantiated graph")
            self.assertIn("verify_batch_ensure_alesha_scratch(", body, f"{fn} must use shared alesha scratch helper")

    def test_verify_init_disable_timing_events_tap_cleanup_and_cached_dev_props(self) -> None:
        vi = self.code["verify_init.inl"]
        # Every event created in verify_init.inl must use cudaEventDisableTiming
        self.assertNotIn("cudaEventCreate(", vi)
        self.assertGreaterEqual(vi.count("cudaEventDisableTiming"), 10)

        # ~Verifier must clean up lazily created tap_cs_ and tap_ev_
        dtor = _extract_body(vi, "Verifier::~Verifier()")
        self.assertIn("if (tap_cs_)", dtor)
        self.assertIn("cudaStreamDestroy(tap_cs_)", dtor)
        self.assertIn("if (tap_ev_)", dtor)
        self.assertIn("cudaEventDestroy(tap_ev_)", dtor)

        # Verifier::init must query cudaGetDeviceProperties only once via get_dev_props()
        init_body = _extract_body(vi, "bool Verifier::init(")
        self.assertEqual(
            init_body.count("cudaGetDeviceProperties("),
            1,
            "Verifier::init must cache cudaGetDeviceProperties via get_dev_props()",
        )
        self.assertIn("get_dev_props()", init_body)


class TestBehavioralModels(unittest.TestCase):
    def test_high_water_mark_buffer_reuse_model(self) -> None:
        rng = random.Random(20261217)
        cap = 0
        allocs = 0
        max_seen = 0
        for _ in range(500):
            T = rng.choice([1, 2, 3, 4, 6, 8, 12, 16])
            dim = 2048
            need = T * dim
            if cap < need:
                cap = need
                allocs += 1
            if need > max_seen:
                max_seen = need
            self.assertGreaterEqual(cap, need)
            self.assertEqual(cap, max_seen)
        # Monotonic high-water-mark grows at most len(unique T) times
        self.assertLessEqual(allocs, 8)

    def test_contiguous_tap_coalescing_equivalence(self) -> None:
        rng = random.Random(5408)
        for _ in range(100):
            rows = rng.randint(0, 8)
            row0 = rng.randint(0, 4)
            dst_row0 = rng.randint(0, 4)
            nt_all = rng.randint(1, 5)
            N = rng.choice([16, 32])
            nv = nt_all
            slot0 = 0
            src = [rng.random() for _ in range((row0 + rows + 2) * nv * N)]
            dst_ref = [0.0] * ((dst_row0 + rows + 2) * nt_all * N)
            dst_fast = list(dst_ref)

            # Reference per-row copy
            for r in range(rows):
                s_off = (row0 + r) * (nv * N)
                d_off = ((dst_row0 + r) * nt_all + slot0) * N
                dst_ref[d_off : d_off + nv * N] = src[s_off : s_off + nv * N]

            # Coalesced single copy
            if rows > 0 and nv == nt_all and slot0 == 0:
                s_off = row0 * (nv * N)
                d_off = dst_row0 * (nt_all * N)
                total = rows * nv * N
                dst_fast[d_off : d_off + total] = src[s_off : s_off + total]

            self.assertEqual(dst_fast, dst_ref)

    def test_verify_select_variant_short_circuit_equivalence(self) -> None:
        threshold = 131072
        for pos0 in (0, 1024, 32768, 131068, 131072, 200000):
            for T in (1, 2, 4, 8):
                for dense_ok in (False, True):
                    for long_on in (False, True):
                        calls = 0

                        def check_long() -> bool:
                            nonlocal calls
                            calls += 1
                            return long_on

                        ref = 2 if dense_ok else (1 if (long_on and pos0 + T >= threshold) else 0)
                        fast = 2 if dense_ok else (1 if (pos0 + T >= threshold and check_long()) else 0)
                        self.assertEqual(fast, ref)
                        if not dense_ok and pos0 + T < threshold:
                            self.assertEqual(calls, 0, "short context must not call select_long_on()")


if __name__ == "__main__":
    unittest.main()
