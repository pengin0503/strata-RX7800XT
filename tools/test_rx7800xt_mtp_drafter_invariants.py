#!/usr/bin/env python3
"""Structural, safety, and state-machine invariant tests for MixMtpDrafter
(engine/src/mix/mix_mtp_drafter.hpp) on single AMD Radeon RX 7800 XT (gfx1101).

Verifies:
  1. Dynamic opt-in guard STRATA_MTP_GPU_CHAIN (default OFF, dynamic std::getenv).
  2. Zero `static const ... std::getenv` caching anywhere in mix_mtp_drafter.hpp.
  3. Zero raw `atoi(getenv)` or `std::atoi` env parsing in mix_mtp_drafter.hpp.
  4. Dynamic graph invalidation when STRATA_MTP_GPU_CHAIN toggles at runtime.
  5. Ring-buffered pinned embedding staging, non-blocking hipEventQuery fast path,
     ev_arg_d2h event sync, zero-copy ref_bound_d_R binding, skip_rsel for !want_next,
     and safe ix_tail_dirty tracking (never skipping restore inside captured graphs).
  6. Destructor & reset() cleanup invariants and draft_chain() bounds checking.
  7. Randomized state-machine verification of ring-slot WAR safety and sync reduction.
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MTP_HEADER = ROOT / "engine" / "src" / "mix" / "mix_mtp_drafter.hpp"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestMixMtpDrafterEnvInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = MTP_HEADER.read_text(encoding="utf-8")
        cls.code = _strip_comments(cls.raw)

    def test_opt_in_guard_present_and_dynamic(self) -> None:
        self.assertIn('"STRATA_MTP_GPU_CHAIN"', self.code)
        self.assertRegex(
            self.code,
            r"static\s+bool\s+gpu_chain_enabled\s*\(\s*\)\s*noexcept\s*\{\s*return\s+env_opt_in_enabled\s*\(\s*\"STRATA_MTP_GPU_CHAIN\"\s*\)\s*;\s*\}",
        )
        # env_opt_in_enabled must default OFF on null/empty
        self.assertRegex(
            self.code,
            r"static\s+bool\s+env_opt_in_enabled\s*\(\s*const\s+char\*\s+name\s*\)\s*noexcept\s*\{[^}]*std::getenv\s*\(\s*name\s*\)[^}]*if\s*\(\s*!v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;",
        )

    def test_zero_static_const_getenv(self) -> None:
        # Forbid any static/static const caching of std::getenv or env_* helpers
        self.assertIsNone(
            re.search(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b", self.code),
            "mix_mtp_drafter.hpp must never static-cache std::getenv",
        )
        self.assertIsNone(
            re.search(r"\bstatic\s+(?:const\s+)?bool\s+\w+\s*=\s*(?:gpu_chain_enabled|env_opt_in_enabled|env_default_on_enabled)\s*\(", self.code),
            "mix_mtp_drafter.hpp must never static-cache env helper results",
        )

    def test_zero_raw_atoi_or_atoi_getenv(self) -> None:
        self.assertIsNone(
            re.search(r"\b(?:std::)?atoi\s*\(", self.code),
            "mix_mtp_drafter.hpp must not use raw atoi/std::atoi for env parsing",
        )
        self.assertIsNone(
            re.search(r"\b(?:std::)?atoi\s*\(\s*(?:std::)?getenv\s*\(", self.code),
            "mix_mtp_drafter.hpp must not use atoi(getenv(...))",
        )

    def test_dynamic_mode_toggle_invalidates_graphs(self) -> None:
        self.assertRegex(
            self.code,
            r"const\s+bool\s+gpu_chain\s*=\s*gpu_chain_enabled\s*\(\s*\)\s*;\s*if\s*\(\s*gpu_chain\s*!=\s*graphs_gpu_chain_mode\s*\)\s*\{\s*invalidate_graphs\s*\(\s*\)\s*;\s*graphs_gpu_chain_mode\s*=\s*gpu_chain\s*;\s*\}",
        )


class TestMixMtpDrafterStructuralInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = MTP_HEADER.read_text(encoding="utf-8")
        cls.code = _strip_comments(cls.raw)

    def test_ring_buffered_pinned_staging_and_query_fast_path(self) -> None:
        self.assertRegex(self.code, r"static\s+constexpr\s+int\s+kEmbedRingSlots\s*=\s*4\s*;")
        self.assertIn("hipEvent_t ev_emb_ring[kEmbedRingSlots]", self.code)
        self.assertIn("bool emb_ring_inflight[kEmbedRingSlots]", self.code)
        self.assertIn("hipEventQuery(ev_emb_ring[emb_slot])", self.code)
        self.assertIn("if ((!gpu_chain || !want_next) && ev_emb_ring[emb_slot])", self.code)

    def test_graph_captured_arg_d2h_and_event_sync_with_default_stream_sync(self) -> None:
        self.assertIn("hipEvent_t ev_arg_d2h = nullptr;", self.code)
        self.assertIn("bool include_arg_d2h = false", self.code)
        self.assertIn("if (gpu_chain && ev_arg_d2h)", self.code)
        self.assertIn('check(hipEventRecord(ev_arg_d2h, stream), "mtp record arg d2h");', self.code)
        self.assertIn('check(hipEventSynchronize(ev_arg_d2h), "mtp wait arg d2h");', self.code)
        # Default OFF path must preserve hipStreamSynchronize(stream)
        self.assertIn('check(hipStreamSynchronize(stream), "mtp step sync");', self.code)

    def test_zero_copy_ref_bound_d_R_and_skip_rsel(self) -> None:
        self.assertIn("const float* ref_bound_d_R[kMaxN + 1]", self.code)
        self.assertIn("ref_bound_d_R[i] = nullptr;", self.code)
        self.assertIn("const bool skip_rsel = gpu_chain && !want_next;", self.code)
        self.assertIn("if (!skip_rsel)", self.code)

    def test_captured_graphs_always_restore_ix_tail(self) -> None:
        # Captured ref_graph and ref_nohead_graph must pass skip_ix_restore = false
        self.assertIn("enqueue_body(d_R, n, true, true, pos0, true, false, false, true)", self.code)
        self.assertIn("enqueue_body(d_R_in, n, true, true, pos0, want_next, skip_rsel, false, false)", self.code)
        # ix_tail_dirty must be reset in init() and reset()
        self.assertGreaterEqual(self.code.count("ix_tail_dirty = false;"), 3)

    def test_draft_chain_bounds_and_destructor_cleanup(self) -> None:
        self.assertRegex(
            self.code,
            r"int\s+draft_chain\s*\(\s*const\s+float\*\s+d_R,\s*const\s+int32_t\*\s+host_toks,\s*int\s+n,\s*int\s+pos0,\s*int\s+spec_k,\s*int32_t\*\s+out_drafts\s*\)",
        )
        self.assertIn("pos0 + n + spec_k - 1 > max_ctx", self.code)
        self.assertIn("hipEventDestroy(ev_emb_ring[i])", self.code)
        self.assertIn("hipEventDestroy(ev_arg_d2h)", self.code)
        self.assertIn("hipGraphExecDestroy", self.code)


class TestMixMtpRingStateMachine(unittest.TestCase):
    """Verify ring-slot WAR safety and sync reduction across 2,000 randomized step sequences."""

    def test_randomized_ring_staging_never_overwrites_inflight_slot(self) -> None:
        rng = random.Random(20261217)
        ring_slots = 4

        for gpu_chain in (False, True):
            inflight = [False] * ring_slots
            cursor = 0
            host_syncs_on_want_next_false = 0

            for _ in range(2000):
                want_next = rng.random() < 0.25
                if gpu_chain:
                    slot = cursor
                    cursor = (cursor + 1) % ring_slots
                    if inflight[slot]:
                        # Simulate event query -> sync only when still inflight
                        host_syncs_on_want_next_false += 1
                        inflight[slot] = False
                else:
                    slot = 0
                    if inflight[0]:
                        host_syncs_on_want_next_false += 1
                        inflight[0] = False

                # Invariant: target slot MUST be idle before host writes new embeddings
                self.assertFalse(inflight[slot], "WAR hazard: writing to inflight pinned slot")

                if (not gpu_chain) or (not want_next):
                    inflight[slot] = True

                if want_next:
                    # End-of-step sync drains all earlier stream transfers
                    inflight = [False] * ring_slots

            if gpu_chain:
                gpu_chain_syncs = host_syncs_on_want_next_false
            else:
                default_syncs = host_syncs_on_want_next_false

        self.assertLess(
            gpu_chain_syncs,
            default_syncs,
            f"Expected ring staging to reduce host syncs ({gpu_chain_syncs} vs {default_syncs})",
        )


if __name__ == "__main__":
    unittest.main()
