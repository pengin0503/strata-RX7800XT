#!/usr/bin/env python3
"""Hardware-free invariants for R58 Stream 5 prefill helpers, run, and LM run paths.

Covers RX 7800 XT (gfx1101, 16 GiB VRAM, Wave32, 32 GiB DDR5) optimizations across:
  - engine/src/prefill/prefill_helpers.inl
  - engine/src/prefill/prefill_run.inl
  - engine/src/prefill/prefill_lm_run.inl

Enforces:
  1. Env hygiene: zero static getenv() latches, zero raw atoi/atol/atof calls,
     and hoisted per-run GdnRunEnv / kv_ab_probe_override (zero per-layer getenv
     inside run_gdn_mixer).
  2. Stream-scoped & Query-before-Synchronize discipline: zero unconditional
     cudaDeviceSynchronize() or cudaStreamSynchronize() across all three files,
     stream-threaded ColdTrace and STRATA_HC_REQ8 scratch sync via gm.stream().
  3. Zero-byte / zero-row guards on projection helpers, QSA/GDN helpers,
     diagnostic readbacks, and layer-major QSA step uploads.
  4. Loop-invariant hoisting (ldx/xf16/ld_y, hc_upmix_min_t, mmq_plan, rope_scaling,
     qsa_kv_format, gate_asked, use_pattn) and deduplicated shared helpers
     (kPfHcNames, pf_is_gfx1101, pf_parse_flag01).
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

PREFILL_DIR = ROOT / "engine" / "src" / "prefill"
HELPERS_INL = PREFILL_DIR / "prefill_helpers.inl"
RUN_INL = PREFILL_DIR / "prefill_run.inl"
LM_RUN_INL = PREFILL_DIR / "prefill_lm_run.inl"
OWNED_FILES = (HELPERS_INL, RUN_INL, LM_RUN_INL)

_RE_ATOI_FAMILY = re.compile(r"\b(?:std::)?ato(?:i|l|ll|f)\s*\(")


def _model_pf_parse_flag01(val: str | None) -> int:
    if val is not None and len(val) == 1 and val in ("0", "1"):
        return ord(val) - ord("0")
    return -1


class TestRx7800xtPrefillRunInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: read_repo_text(p) for p in OWNED_FILES}
        cls.code = {name: strip_cpp_comments(src) for name, src in cls.raw.items()}

    # ---- 1. Env hygiene & hoisting ----

    def test_env_hygiene_across_owned_files(self) -> None:
        assert_env_hygiene(self, OWNED_FILES, atoi_pattern=_RE_ATOI_FAMILY)

    def test_gdn_run_env_hoisted_out_of_per_layer_mixer(self) -> None:
        h = self.code["prefill_helpers.inl"]
        run = self.code["prefill_run.inl"]
        lm = self.code["prefill_lm_run.inl"]

        self.assertIn("struct GdnRunEnv", h)
        self.assertIn("static GdnRunEnv load(", h)

        gdn_body = extract_function_body(h, r"bool run_gdn_mixer\b")
        self.assertNotRegex(
            gdn_body,
            r"\b(?:std::)?getenv\s*\(",
            "run_gdn_mixer must not call getenv() per layer; read hoisted GdnRunEnv",
        )
        self.assertIn("const GdnRunEnv run_gdn_env = GdnRunEnv::load(kv_compare, true);", run)
        self.assertIn("&run_gdn_env)) return false;", run)
        self.assertIn("const GdnRunEnv lm_gdn_env = GdnRunEnv::load();", lm)
        self.assertIn("&lm_gdn_env)) return false;", lm)

    def test_lm_run_passes_hoisted_kv_ab_probe_to_shared_gate_up(self) -> None:
        h = self.code["prefill_helpers.inl"]
        lm = self.code["prefill_lm_run.inl"]
        self.assertIn("int kv_ab_probe_override = -1", h)
        self.assertIn("kv_ab_probe_override >= 0", h)
        self.assertIn("int(kv_ab_probe))) return false;", lm)

    # ---- 2. Sync & Query-before-Synchronize hygiene ----

    def test_no_unconditional_device_synchronize(self) -> None:
        dev_sync_re = re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\(")

        for name in ("prefill_run.inl", "prefill_lm_run.inl"):
            self.assertIsNone(
                dev_sync_re.search(self.code[name]),
                f"{name} must not call cudaDeviceSynchronize/hipDeviceSynchronize",
            )

        h = self.code["prefill_helpers.inl"]
        hits = [
            (lineno, line.strip())
            for lineno, line in enumerate(h.splitlines(), 1)
            if dev_sync_re.search(line)
        ]
        self.assertEqual(
            len(hits),
            1,
            f"prefill_helpers.inl should only have the single Query-guarded fallback in pf_sync_stream_or_device, found: {hits}",
        )
        self.assertIn(
            "if (cudaStreamQuery(nullptr) == cudaErrorNotReady) (void) cudaDeviceSynchronize();",
            hits[0][1],
        )

        # Verify ColdTrace, native_proj, and bf16_proj route through pf_sync_stream_or_device with gm.stream().
        self.assertIn("inline void pf_sync_stream_or_device(void* stream)", h)
        self.assertIn("pf_sync_stream_or_device(stream);", h)
        self.assertIn("void* const sync_stream = gm.stream();", h)
        self.assertIn("void* const sync_stream = stream ? stream : gm.stream();", h)
        self.assertIn("pf_sync_stream_or_device(sync_stream);", h)

    def test_no_unconditional_stream_synchronize(self) -> None:
        raw_sync_re = re.compile(r"\b(?:cuda|hip)(?:Stream|Event)Synchronize\s*\(")
        for name in ("prefill_helpers.inl", "prefill_lm_run.inl"):
            self.assertIsNone(
                raw_sync_re.search(self.code[name]),
                f"{name} must use pf_sync_stream_fast / pf_sync_event_fast instead of raw Synchronize",
            )

        # In prefill_run.inl, every remaining cudaStreamSynchronize must be immediately guarded by
        # cudaStreamQuery(...) == cudaErrorNotReady (KvDrain and on_chunk/on_stage_chunk).
        lines = self.code["prefill_run.inl"].splitlines()
        sync_lines = [i for i, line in enumerate(lines) if raw_sync_re.search(line)]
        self.assertEqual(len(sync_lines), 2, f"Unexpected raw StreamSynchronize count in prefill_run.inl: {sync_lines}")
        for idx in sync_lines:
            window = "\n".join(lines[max(0, idx - 2) : idx + 1])
            self.assertIn("cudaStreamQuery(", window)
            self.assertIn("cudaErrorNotReady", window)

        # Cancellation path in prefill_run.inl uses stream-scoped fast syncs.
        run = self.code["prefill_run.inl"]
        self.assertIn("(void) pf_sync_stream_fast((hipStream_t) m.cs);", run)
        self.assertIn("(void) pf_sync_stream_fast((hipStream_t) m.copy);", run)

    # ---- 3. Zero-byte & zero-row guards ----

    def test_zero_byte_and_zero_row_guards(self) -> None:
        h = self.code["prefill_helpers.inl"]
        run = self.code["prefill_run.inl"]
        lm = self.code["prefill_lm_run.inl"]

        self.assertIn("if (T <= 0) return true;", extract_function_body(h, r"bool native_proj\b"))
        self.assertIn("if (t <= 0) return true;", extract_function_body(h, r"bool native_shared_gate_up\b"))
        self.assertIn("if (T <= 0) return true;", extract_function_body(h, r"bool bf16_proj\b"))
        self.assertIn("if (T <= 0) return true;", extract_function_body(h, r"bool run_gdn_mixer\b"))
        self.assertIn("if (T <= 0) return;", extract_function_body(h, r"void run_qsa_kv_append\b"))
        self.assertIn("if (T <= 0) return true;", extract_function_body(h, r"bool run_qsa_paged_attn\b"))
        self.assertIn("if (T <= 0 && query.rows <= 0) return;", extract_function_body(h, r"QsaRopeUse\* rope_use = nullptr\)"))
        self.assertIn("if (T <= 0) return true;", extract_function_body(h, r"bool run_qsa_indexer_append\b"))

        self.assertIn("if (want_checks > done_checks && T > 0)", run)
        self.assertIn("if (n_el <= 0) return int64_t(0);", run)
        self.assertIn("if (segs.empty()) return true;", lm)
        self.assertIn("if (bytes > 0 && m.up_ring.h2d(lb.qsa_steps,", lm)

    # ---- 4. Loop-invariant hoisting & boilerplate deduplication ----

    def test_loop_invariant_hoisting_and_deduplication(self) -> None:
        h = self.code["prefill_helpers.inl"]
        run = self.code["prefill_run.inl"]
        lm = self.code["prefill_lm_run.inl"]

        # Shared HC names table (no per-file duplicate kHcNames / kLmHcNames).
        self.assertIn("static const std::string kPfHcNames[2][4]", h)
        self.assertNotIn("kHcNames[", run)
        self.assertNotIn("kLmHcNames[", lm)
        self.assertIn("kPfHcNames[half][0]", run)
        self.assertIn("kPfHcNames[half][0]", lm)

        # Shared gfx1101 probe and 0/1 flag parser.
        self.assertIn("inline bool pf_is_gfx1101(int device)", h)
        self.assertIn("inline int pf_parse_flag01(const char* s)", h)
        self.assertIn("const bool is_gfx1101 = pf_is_gfx1101(m.device);", run)

        # Hoisted per-run / per-chunk invariants in prefill_run.inl.
        self.assertIn("const int64_t run_hc_upmix_min_t = std::max(run_pf_switch_min_t, hc_upmix_min_t());", run)
        self.assertIn("const int64_t run_pad_min_t = std::max<int64_t>(run_pf_switch_min_t, 64);", run)
        self.assertIn("const auto& run_mmq_plan = mmq_plan();", run)

        # Hoisted per-run invariants in prefill_lm_run.inl.
        self.assertIn("const auto& lm_mmq_plan = mmq_plan();", lm)
        self.assertIn("const auto& lm_rope_sc = strata::kernels::rope_scaling();", lm)

        # Hoisted loop invariants in QSA helpers.
        paged_body = extract_function_body(h, r"bool run_qsa_paged_attn\b")
        self.assertIn("const auto kv_fmt = core::qsa_kv_format(st);", paged_body)
        self.assertIn("const bool use_pattn = allow_pattn && pattn_mode() != 0;", paged_body)
        qprep_body = extract_function_body(h, r"QsaRopeUse\* rope_use = nullptr\)")
        self.assertEqual(qprep_body.count("qsa_fuse_nr()"), 1)
        self.assertEqual(qprep_body.count("strata::kernels::rope_scaling()"), 1)
        idx_body = extract_function_body(h, r"bool run_qsa_indexer_append\b")
        self.assertEqual(idx_body.count("strata::kernels::rope_scaling()"), 1)

    def test_pf_parse_flag01_semantics(self) -> None:
        self.assertEqual(_model_pf_parse_flag01("0"), 0)
        self.assertEqual(_model_pf_parse_flag01("1"), 1)
        for bad in (None, "", "2", "01", "10", "true", "false", " 1", "1 "):
            self.assertEqual(_model_pf_parse_flag01(bad), -1)


if __name__ == "__main__":
    unittest.main()
