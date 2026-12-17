#!/usr/bin/env python3
"""Compact structural & safety invariant tests for MTP Core
(mtp.cpp, mtp_load_bind.inl, mtp_bind_record.inl, mtp_prefill_draft.inl, mtp_batch_slots.inl).

Verifies:
  1. ZERO `static ... getenv` and ZERO static-init `DraftTiming()` env latching across all 5 files.
  2. ZERO raw `atoi(getenv)` or `std::atoi(` across all 5 files.
  3. Safe bounded `env_tristate_int` (via `std::strtol`) and `env_flag_*` helpers in `mtp.cpp`.
  4. Hoisted per-call env/feature checks (no hot-loop `mtp_hip_graph_disabled()` in `prefill()`,
     hoisted `native_router`/`native_combine` in `record_rest`/`record_rest_slots`, hoisted chunk
     flags in `draft_slots()`, hoisted `full_head`/distill checks in `bind()`).
  5. Cold-load & bind optimizations: lazy single-query `get_dev_prop`, `tensors.reserve`,
     `row.reserve(max_cols)`, `ident_` row-0 `std::memcpy`, `kinds.reserve`, `out.reserve(512)`.
  6. Deduplicated `stage_step_pos` in `draft_slots()` and combined `fuse_head_gr || head_mix_multi_on`.
  7. Zero-byte transfer/memset guards across all 5 files.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "engine" / "src" / "core"

MTP_FILES = {
    "mtp.cpp": CORE / "mtp.cpp",
    "mtp_load_bind.inl": CORE / "mtp_load_bind.inl",
    "mtp_bind_record.inl": CORE / "mtp_bind_record.inl",
    "mtp_prefill_draft.inl": CORE / "mtp_prefill_draft.inl",
    "mtp_batch_slots.inl": CORE / "mtp_batch_slots.inl",
}


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


class TestMtpCoreEnvSafetyInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = {
            name: _strip_comments(path.read_text(encoding="utf-8"))
            for name, path in MTP_FILES.items()
        }

    def test_zero_static_getenv_across_all_five_files(self) -> None:
        pat = re.compile(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b")
        for name, code in self.codes.items():
            self.assertIsNone(
                pat.search(code),
                f"{name} must never static-cache std::getenv",
            )
        # DraftTiming must not latch std::getenv in its global static constructor
        prefill = self.codes["mtp_prefill_draft.inl"]
        self.assertIn("DraftTiming() = default;", prefill)
        self.assertIn("void refresh() noexcept", prefill)

    def test_zero_raw_atoi_across_all_five_files(self) -> None:
        pat = re.compile(r"\b(?:std::)?atoi\s*\(")
        for name, code in self.codes.items():
            self.assertIsNone(
                pat.search(code),
                f"{name} must not use raw atoi/std::atoi",
            )

    def test_safe_bounded_env_helpers_defined(self) -> None:
        mtp = self.codes["mtp.cpp"]
        self.assertIn("int env_tristate_int(const char* name) noexcept", mtp)
        self.assertIn("std::strtol(v, &end, 10)", mtp)
        self.assertIn("bool env_flag_nonzero(const char* name, bool default_val) noexcept", mtp)
        self.assertIn("bool env_flag_exact_1(const char* name) noexcept", mtp)
        self.assertIn("bool env_flag_exact_0(const char* name) noexcept", mtp)
        self.assertIn("bool env_flag_nonempty_nonzero(const char* name) noexcept", mtp)


class TestMtpCorePerformanceAndCleanlinessInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codes = {
            name: _strip_comments(path.read_text(encoding="utf-8"))
            for name, path in MTP_FILES.items()
        }

    def test_prefill_hoists_eager_mode_out_of_chunk_loops(self) -> None:
        prefill = self.codes["mtp_prefill_draft.inl"]
        m = re.search(
            r"bool\s+MtpDrafter::prefill\s*\([^)]*\)\s*\{(.*?)\n\}\n",
            prefill,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m, "MtpDrafter::prefill definition not found")
        body = m.group(1)
        self.assertEqual(
            body.count("mtp_hip_graph_disabled()"),
            1,
            "prefill() must evaluate mtp_hip_graph_disabled() once before chunk loops",
        )
        self.assertIn("const bool eager_mode = mtp_hip_graph_disabled();", body)

    def test_draft_hoists_repeated_env_checks(self) -> None:
        prefill = self.codes["mtp_prefill_draft.inl"]
        m = re.search(
            r"bool\s+MtpDrafter::draft\s*\([^)]*\)\s*\{(.*?)\n\}\n",
            prefill,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m, "MtpDrafter::draft definition not found")
        body = m.group(1)
        self.assertEqual(body.count("mtp_catchup_all()"), 1)
        self.assertEqual(body.count("mtp_hip_graph_disabled()"), 1)
        self.assertEqual(body.count("mtp_adaptive_spec_enabled()"), 1)
        self.assertIn("g_dt.refresh();", body)

    def test_cold_load_bind_and_vector_reserves(self) -> None:
        lb = self.codes["mtp_load_bind.inl"]
        self.assertIn("auto get_dev_prop = [&]() -> const cudaDeviceProp*", lb)
        self.assertIn("tensors.reserve(32);", lb)
        self.assertIn("row.reserve(max_cols);", lb)
        self.assertIn("std::memcpy(id.data() + (size_t) (t * (uint64_t) cap_), id.data(), row_bytes);", lb)
        self.assertIn("const bool full_head = full_head_env();", lb)

        br = self.codes["mtp_bind_record.inl"]
        self.assertIn("out.reserve(512);", br)
        self.assertGreaterEqual(br.count("kinds.reserve("), 2)

    def test_deduplicated_boilerplate_and_hoisted_loop_flags(self) -> None:
        br = self.codes["mtp_bind_record.inl"]
        bs = self.codes["mtp_batch_slots.inl"]
        self.assertIn("if (fuse_head_gr || head_mix_multi_on)", br)
        self.assertIn("if (fuse_head_gr || head_mix_multi_on)", bs)
        self.assertIn("const bool native_router = native_router_enabled()", br)
        self.assertIn("const bool native_combine = native_moe_combine_enabled();", br)
        self.assertIn("const bool native_router = native_router_enabled()", bs)
        self.assertIn("const bool native_combine = native_moe_combine_enabled();", bs)
        # draft_slots reuses stage_step_pos instead of defining duplicate put_step
        self.assertNotIn("auto put_step", bs)
        self.assertIn("stage_step_pos(h_bm_step_, h_bm_pos_, NH,", bs)
        self.assertIn("const auto batch_catchup_trial = kv_only_trial(", bs)

    def test_zero_byte_transfer_and_memset_guards(self) -> None:
        self.assertIn("if (bytes > 0) std::memset(*h, 0, bytes);", self.codes["mtp.cpp"])
        lb = self.codes["mtp_load_bind.inl"]
        self.assertIn("if (total == 0) return true;", lb)
        self.assertIn("if (!dst.empty() &&", lb)
        self.assertIn("if (n == 0) return true;", lb)
        self.assertIn("if (count.used > 0 && cudaMemsetAsync(arena_, 0, count.used, cs_) != cudaSuccess)", lb)
        self.assertIn("if (experts_host_bytes_ > 0 &&", lb)
        self.assertIn("if (!on || d == nullptr || h.empty()) return;", self.codes["mtp_bind_record.inl"])
        self.assertIn("if (query && rows > 0 && dim > 0)", self.codes["mtp_bind_record.inl"])
        pf = self.codes["mtp_prefill_draft.inl"]
        self.assertIn("if (bytes == 0) return true;", pf)
        self.assertGreaterEqual(pf.count("hcn_bytes > 0"), 3)
        bs = self.codes["mtp_batch_slots.inl"]
        self.assertIn("if (count.used > 0 && cudaMemsetAsync(bm_arena_, 0, count.used, cs_) != cudaSuccess)", bs)
        self.assertIn("if (hcn_bytes > 0)", bs)


if __name__ == "__main__":
    unittest.main()
