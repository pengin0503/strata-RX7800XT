#!/usr/bin/env python3
"""Hardware-free invariants for RX 7800 XT R52 Stream 4: Session Execution & Per-Token Dispatch.

Verifies model-agnostic and quant-agnostic optimizations in:
  - engine/include/strata/core/session.hpp
  - engine/src/core/session.cpp

Checks:
  1. Reusable pre-reserved scratch buffers (`SessionDispatchCache`, `SessionLoopScratch::ensure`,
     `SessionLoopScratch::alesha_host_r`, `EventGuard` thread_local pool).
  2. Zero per-token `std::string` / `std::to_string` churn in hot dispatch functions.
  3. Model-agnostic incremental QSA/GDN dispatch arithmetic in `session_token` (mathematical
     equivalence across dense & hybrid geometries) and cached stride usage in `stage_token` /
     `gdn_point_at` / `session_zero`.
  4. Dynamic env hygiene (zero `static const ... std::getenv`, zero raw `atoi(getenv)`,
     per-token `STRATA_SESSION_SKIP_TIMING` hoisted outside the per-layer loop).
  5. ABI/API compatibility and doorbell polling invariants (`cudaEventQuery` + `strata_load_fence`).
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION_HPP = ROOT / "engine" / "include" / "strata" / "core" / "session.hpp"
SESSION_CPP = ROOT / "engine" / "src" / "core" / "session.cpp"


def extract_function_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"Function signature not found: {signature_prefix}")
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


class TestRx7800XtSessionDispatchInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.hpp = SESSION_HPP.read_text(encoding="utf-8")
        self.cpp = SESSION_CPP.read_text(encoding="utf-8")

    def test_session_dispatch_cache_defined_and_populated(self) -> None:
        self.assertIn("struct SessionDispatchCache", self.hpp)
        for field in (
            "gdn_state_stride",
            "gdn_conv_offset",
            "qsa_token_copy_bytes",
            "n_head",
            "qsa_interval",
            "parts_bytes",
            "residual_elems",
            "valid",
        ):
            self.assertIn(field, self.hpp, f"SessionDispatchCache missing field {field}")
        self.assertIn("SessionDispatchCache dispatch;", self.hpp)

        # Verify SessionState remains copyable (no mutex or unique_ptr members).
        state_body = extract_function_body(self.hpp, "struct SessionState")
        self.assertNotIn("std::mutex", state_body)
        self.assertNotIn("std::unique_ptr", state_body)
        self.assertNotIn("std::atomic", state_body)

        init_body = extract_function_body(self.cpp, "uint64_t session_init(")
        self.assertIn("s.dispatch.gdn_state_stride", init_body)
        self.assertIn("s.dispatch.gdn_conv_offset", init_body)
        self.assertIn("s.dispatch.qsa_token_copy_bytes", init_body)
        self.assertIn("s.dispatch.valid = true;", init_body)

        rel_body = extract_function_body(self.cpp, "void session_release(")
        self.assertIn("s.dispatch.valid = false;", rel_body)

    def test_scratch_buffer_reuse_and_ensure_method(self) -> None:
        self.assertIn("size_t parts_capacity = 0;", self.hpp)
        self.assertIn("std::vector<float> alesha_host_r;", self.hpp)
        self.assertIn("bool ensure(size_t parts_bytes_in, std::string& err);", self.hpp)

        ensure_body = extract_function_body(self.cpp, "bool SessionLoopScratch::ensure(")
        self.assertIn("parts_capacity >= parts_bytes_in", ensure_body)
        self.assertIn("y_miss != nullptr && probe != nullptr", ensure_body)
        self.assertIn("std::memset(y_miss, 0, parts_bytes)", ensure_body)

        free_body = extract_function_body(self.cpp, "void SessionLoopScratch::free()")
        self.assertIn("parts_capacity = 0;", free_body)
        self.assertIn("alesha_host_r.clear();", free_body)

    def test_event_guard_reuses_thread_local_vector(self) -> None:
        eg_body = extract_function_body(self.cpp, "struct EventGuard")
        self.assertIn("thread_local TlsPool pool;", eg_body)
        self.assertIn("ev.clear();", eg_body)
        self.assertIn("pool.in_use", eg_body)

    def test_zero_per_token_string_and_vector_churn_in_hot_paths(self) -> None:
        hot_funcs = [
            "bool poll_doorbell(",
            "bool finish_layer_post(",
            "bool session_replay(",
            "bool session_replay_full(",
            "bool session_loop(",
            "bool session_token(",
        ]
        for sig in hot_funcs:
            body = extract_function_body(self.cpp, sig)
            self.assertNotIn(
                "std::to_string(",
                body,
                f"Hot function {sig} must not allocate temporary strings via std::to_string",
            )
            self.assertIsNone(
                re.search(r"std::string\s*\([^)]*\)\s*\+", body),
                f"Hot function {sig} must not construct temporary std::string concatenations",
            )

        # session_loop should reuse scratch->alesha_host_r instead of declaring thread_local std::vector
        loop_body = extract_function_body(self.cpp, "bool session_loop(")
        self.assertIn("scratch->alesha_host_r", loop_body)
        self.assertNotIn("thread_local std::vector<float>", loop_body)

    def test_stage_token_and_gdn_point_at_use_dispatch_cache(self) -> None:
        stage_body = extract_function_body(self.cpp, "void stage_token(")
        self.assertIn("s.dispatch.valid", stage_body)
        self.assertIn("s.dispatch.qsa_token_copy_bytes", stage_body)
        self.assertIn("s.qsa_states == nullptr", stage_body)

        gdn_body = extract_function_body(self.cpp, "void gdn_point_at(")
        self.assertIn("s.dispatch.valid", gdn_body)
        self.assertIn("s.dispatch.gdn_state_stride", gdn_body)
        self.assertIn("s.dispatch.gdn_conv_offset", gdn_body)

    def test_session_token_incremental_dispatch_and_model_agnostic_equivalence(self) -> None:
        tok_body = extract_function_body(self.cpp, "bool session_token(")
        self.assertNotIn("gdn_point_at(", tok_body)
        self.assertNotIn("is_qsa_layer(", tok_body)
        self.assertIn("qsa_rem == qsa_target", tok_body)
        self.assertIn("s.dispatch.gdn_state_stride", tok_body)
        self.assertIn("session_prepend_layer_err(err, l);", tok_body)

        # Verify bit-exact equivalence across diverse model geometries (dense + hybrid).
        for qsa_interval in (1, 2, 3, 4, 6, 8):
            for n_layers in (1, 8, 16, 32, 40, 48, 64, 80):
                qsa_target = qsa_interval - 1
                qsa_rem = 0
                qsa_index = 0
                gdn_index = 0
                ref_qsa_index = 0
                for layer in range(n_layers):
                    fast_qsa = qsa_rem == qsa_target
                    ref_qsa = (layer % qsa_interval) == (qsa_interval - 1)
                    self.assertEqual(fast_qsa, ref_qsa)
                    if fast_qsa:
                        qsa_rem = 0
                        self.assertEqual(qsa_index, ref_qsa_index)
                        qsa_index += 1
                        ref_qsa_index += 1
                    else:
                        qsa_rem += 1
                        ref_gdn_index = layer - (layer // qsa_interval)
                        self.assertEqual(gdn_index, ref_gdn_index)
                        gdn_index += 1

    def test_session_loop_timing_accumulation_and_dynamic_env_hygiene(self) -> None:
        for path, text in ((SESSION_HPP, self.hpp), (SESSION_CPP, self.cpp)):
            self.assertIsNone(
                re.search(r"\bstatic\s+(?:const\s+)?[^;]*\b(?:std::)?getenv\s*\(", text),
                f"{path.name} must never cache getenv in a static local/global",
            )
            self.assertIsNone(
                re.search(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(", text),
                f"{path.name} must never use raw atoi(getenv(...))",
            )

        loop_body = extract_function_body(self.cpp, "bool session_loop(")
        env_pos = loop_body.find('session_env_flag_enabled("STRATA_SESSION_SKIP_TIMING")')
        for_pos = loop_body.find("for (int64_t l = 0; l < n_layers; ++l)")
        self.assertGreaterEqual(env_pos, 0, "STRATA_SESSION_SKIP_TIMING dynamic check missing")
        self.assertGreater(for_pos, env_pos, "env lookup must be hoisted outside per-layer loop")
        self.assertIn("ring_ns", loop_body)
        self.assertIn("host_ns", loop_body)
        self.assertIn("gr.ms_to_ring += static_cast<double>(ring_ns) * 1e-6;", loop_body)
        self.assertIn("gr.ms_host += static_cast<double>(host_ns) * 1e-6;", loop_body)

    def test_doorbell_and_abi_invariants_preserved(self) -> None:
        poll_body = extract_function_body(self.cpp, "bool poll_doorbell(")
        self.assertIn("cudaEventQuery(probe)", poll_body)
        self.assertIn("STRATA_SPIN_PAUSE()", poll_body)
        self.assertIn("strata_load_fence()", poll_body)

        for api in (
            "uint64_t session_bytes(",
            "uint64_t session_init(",
            "void session_release(",
            "void session_zero(",
            "bool session_token(",
            "bool session_capture(",
            "bool session_replay(",
            "bool session_replay_full(",
            "void session_graphs_free(",
            "bool session_loop(",
            "bool session_capture_token(",
            "bool session_run_token(",
            "void token_graph_free(",
        ):
            self.assertIn(api, self.hpp, f"Public API missing from session.hpp: {api}")


if __name__ == "__main__":
    unittest.main()
