#!/usr/bin/env python3
"""Hardware-free invariants for RX 7800 XT (gfx1101 / ROCm 10.2) HIP Graph optimizations.

Verifies:
  1. `cudaGraphUpload` (mapped to `hipGraphUpload` on ROCm) is invoked after
     `cudaGraphInstantiate` in both `engine/src/core/graph.cpp` and
     `engine/src/core/session_token_graph.inl` with sticky-error cleanup.
  2. Dynamic `STRATA_HIP_GRAPH` guard (never `static const ... std::getenv`,
     never raw `atoi(getenv(...))`, handles `0`/`false`/`off`/`no`).
  3. Pointer-fingerprint invalidation safety in `token_graph_state_signature`
     (source coverage + 64-bit hash model mutation sensitivity).
  4. Hot-path hygiene in `session_token_graph.inl` (no temporary `std::string`
     concatenations on replay path, lightweight atomic replay/recapture/invalidation
     counters).
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH_CPP = ROOT / "engine" / "src" / "core" / "graph.cpp"
TOKEN_GRAPH_INL = ROOT / "engine" / "src" / "core" / "session_token_graph.inl"
BATCH_KEY_HPP = ROOT / "engine" / "include" / "strata" / "core" / "batch_graph_key.hpp"
STRATA_HIP_H = ROOT / "engine" / "include" / "strata" / "platform" / "hip_compat" / "strata_hip.h"
HIP_CUDA_RT_H = ROOT / "engine" / "include" / "strata" / "hip_compat" / "cuda_runtime.h"

MASK64 = (1 << 64) - 1


def fold64(h: int, v: int) -> int:
    h = (h ^ ((v + 0x9E3779B97F4A7C15) & MASK64)) & MASK64
    h = (h * 0xBF58476D1CE4E5B9) & MASK64
    h = (h ^ (h >> 31)) & MASK64
    return h


def finalize64(h: int) -> int:
    h = (h ^ (h >> 30)) & MASK64
    h = (h * 0xBF58476D1CE4E5B9) & MASK64
    h = (h ^ (h >> 27)) & MASK64
    h = (h * 0x94D049BB133111EB) & MASK64
    h = (h ^ (h >> 31)) & MASK64
    return h


def model_state_signature(fields: list[int]) -> int:
    h0 = 0xCBF29CE484222325
    h1 = 0x517CC1B727220A95
    for idx, val in enumerate(fields):
        if (idx & 1) == 0:
            h0 = fold64(h0, val & MASK64)
        else:
            h1 = fold64(h1, val & MASK64)
    return finalize64(h0 ^ fold64(h1, 0x94D049BB133111EB))


class TestRx7800XtHipGraphInvariants(unittest.TestCase):
    def setUp(self):
        self.graph_cpp = GRAPH_CPP.read_text(encoding="utf-8")
        self.token_inl = TOKEN_GRAPH_INL.read_text(encoding="utf-8")
        self.batch_hpp = BATCH_KEY_HPP.read_text(encoding="utf-8")

    def test_hip_compat_maps_cuda_graph_upload_to_hip_graph_upload(self):
        for hdr in (STRATA_HIP_H, HIP_CUDA_RT_H):
            text = hdr.read_text(encoding="utf-8")
            self.assertRegex(
                text,
                re.compile(r"^\s*#define\s+cudaGraphUpload\s+hipGraphUpload\b", re.MULTILINE),
                f"{hdr.relative_to(ROOT)} must map cudaGraphUpload to hipGraphUpload",
            )

    def test_graph_cpp_calls_cuda_graph_upload_after_instantiate(self):
        m = re.search(
            r"bool\s+CapturedGraph::end_unchecked\s*\([^)]*\)\s*\{(.*?)\n\}",
            self.graph_cpp,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "CapturedGraph::end_unchecked not found in graph.cpp")
        body = m.group(1)

        inst_pos = body.find("cudaGraphInstantiate(&exec_, graph_")
        upload_pos = body.find("cudaGraphUpload(exec_, (cudaStream_t) stream)")
        event_pos = body.find("cudaEventCreateWithFlags(&done_")

        self.assertGreaterEqual(inst_pos, 0, "cudaGraphInstantiate missing in end_unchecked")
        self.assertGreater(upload_pos, inst_pos, "cudaGraphUpload must run after cudaGraphInstantiate")
        self.assertGreater(event_pos, upload_pos, "cudaGraphUpload should precede completion event creation")
        self.assertIn("defined(__HIP_PLATFORM_AMD__)", body)
        self.assertIn("defined(STRATA_USE_HIP)", body)
        self.assertIn("CUDART_VERSION >= 11010", body)
        self.assertIn("cudaGetLastError()", body[upload_pos:], "failed warmup upload must clear sticky error")

    def test_session_token_graph_calls_cuda_graph_upload_after_instantiate(self):
        m = re.search(
            r"bool\s+session_capture_token\s*\([^)]*\)\s*\{(.*?)\n\}",
            self.token_inl,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "session_capture_token not found in session_token_graph.inl")
        body = m.group(1)

        inst_pos = body.find("cudaGraphInstantiate(&tg.exec, graph, 0)")
        upload_pos = body.find("cudaGraphUpload(tg.exec, cs)")
        self.assertGreaterEqual(inst_pos, 0, "cudaGraphInstantiate missing in session_capture_token")
        self.assertGreater(upload_pos, inst_pos, "cudaGraphUpload must run after cudaGraphInstantiate")
        self.assertIn("cudaStreamSynchronize(cs)", body[upload_pos:])
        self.assertIn("cudaGetLastError()", body[upload_pos:])

    def test_dynamic_strata_hip_graph_guard_and_zero_static_const_getenv(self):
        # Dynamic guard in graph.cpp -> batch_graph_key.hpp
        self.assertIn("hip_graph_explicitly_disabled()", self.graph_cpp)
        self.assertIn('read_env("STRATA_HIP_GRAPH")', self.batch_hpp)

        # Dynamic guard in session_token_graph.inl
        self.assertIn('std::getenv("STRATA_HIP_GRAPH")', self.token_inl)
        for token in ('"0"', '"false"', '"off"', '"no"'):
            self.assertIn(token, self.token_inl, f"STRATA_HIP_GRAPH guard must handle {token}")

        # Zero static const ... getenv and zero raw atoi(getenv(...))
        static_getenv_re = re.compile(r"static\s+const\b[^;\n]*\bgetenv\s*\(")
        raw_atoi_getenv_re = re.compile(r"\batoi\s*\(\s*(?:std::)?getenv\s*\(")
        for path, text in (
            (GRAPH_CPP, self.graph_cpp),
            (TOKEN_GRAPH_INL, self.token_inl),
            (BATCH_KEY_HPP, self.batch_hpp),
        ):
            for lineno, line in enumerate(text.splitlines(), 1):
                code = line.split("//", 1)[0]
                self.assertIsNone(
                    static_getenv_re.search(code),
                    f"static const getenv violation in {path.name}:{lineno}",
                )
                self.assertIsNone(
                    raw_atoi_getenv_re.search(code),
                    f"raw atoi(getenv) violation in {path.name}:{lineno}",
                )
        self.assertNotIn("std::atoi", self.token_inl, "prefer strtol helper over std::atoi")

    def test_pointer_fingerprint_invalidation_safety(self):
        m = re.search(
            r"uint64_t\s+token_graph_state_signature\s*\([^)]*\)\s*noexcept\s*\{(.*?)\n\}",
            self.token_inl,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "token_graph_state_signature not found")
        sig_body = m.group(1)

        required_fields = [
            "y_miss_host",
            "s.gdn_state",
            "s.qsa_states",
            "s.qsa_state_arena",
            "s.qsa_buf_arena",
            "s.moe_arena",
            "s.block_arena",
            "s.block.R",
            "s.block.mixed",
            "s.moe.ids",
            "s.ple_hist",
            "q.k_pool",
            "q.v_pool",
            "q.k_q",
            "q.v_q",
            "q.k_scale",
            "q.v_scale",
            "q.k_q4",
            "q.v_q4",
            "q.page_table",
            "q.idx_pooled",
            "q.max_cells",
            "q.n_pages",
            "q.n_slots",
            "kv_flags",
            "s.db->d_flag",
            "s.db->d_seq",
            "s.db->d_x_f",
            "s.db->d_ids",
            "s.db->d_weights",
        ]
        for field in required_fields:
            self.assertIn(field, sig_body, f"token_graph_state_signature missing field {field}")

        # Verify runtime & capture invalidation sites call token_graph_free on mismatch
        run_m = re.search(
            r"bool\s+session_run_token\s*\([^)]*\)\s*\{(.*?)\n\}",
            self.token_inl,
            re.DOTALL,
        )
        self.assertIsNotNone(run_m)
        run_body = run_m.group(1)
        self.assertIn("matches_runtime(&tg, cur_sig)", run_body)
        self.assertIn("token_graph_free(tg);", run_body)

        # Mathematical sensitivity check on the dual-lane fold64 + finalize64 model
        rng = random.Random(20261217)
        base = [rng.getrandbits(64) for _ in range(36)]
        base_sig = model_state_signature(base)
        # Every single-field pointer/capacity mutation changes signature
        for i in range(len(base)):
            for delta in (1, 16, 4096, 1 << 32):
                mut = list(base)
                mut[i] = (mut[i] + delta) & MASK64
                self.assertNotEqual(
                    model_state_signature(mut),
                    base_sig,
                    f"collision on field {i} delta={delta}",
                )
        # Adjacent pointer swaps (e.g. k_pool <-> v_pool) change signature
        for i in range(0, len(base) - 1, 2):
            if base[i] != base[i + 1]:
                swapped = list(base)
                swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                self.assertNotEqual(
                    model_state_signature(swapped),
                    base_sig,
                    f"collision when swapping fields {i} and {i + 1}",
                )

    def test_hot_path_zero_temp_string_allocs_and_lightweight_counters(self):
        run_m = re.search(
            r"bool\s+session_run_token\s*\([^)]*\)\s*\{(.*?)\n\}",
            self.token_inl,
            re.DOTALL,
        )
        self.assertIsNotNone(run_m)
        run_body = run_m.group(1)
        self.assertNotIn("std::string(", run_body, "session_run_token should avoid temporary std::string allocations")
        self.assertNotIn("std::to_string(", run_body, "session_run_token should avoid std::to_string allocations")

        for counter in ("captures", "recaptures", "reuses", "replays", "invalidations", "hip_blocked"):
            self.assertRegex(
                self.token_inl,
                rf"std::atomic<uint64_t>\s+{counter}\s*\{{0u?\}}",
                f"TokenGraphMetaStore missing lightweight atomic counter {counter}",
            )
        self.assertIn("note_replay()", run_body)
        self.assertIn("note_invalidation()", run_body)
        self.assertIn("note_capture(was_recapture)", self.token_inl)
        self.assertIn("TokenGraphStatsSnapshot snapshot()", self.token_inl)


if __name__ == "__main__":
    unittest.main()
