"""Hardware-free regression tests for Lane 8: gfx1101 Wave32 Deduplicated Grouped MoE Overhaul.

Verifies:
  (a) Expert-ID deduplication across speculative verify windows T=1..5 preserves
      exact token-expert weight summation and streams each active expert once.
  (b) Lock-free std::atomic + std::strtol env parsing for STRATA_GFX11_MOE_DEDUP_WAVE
      (zero `static const ... std::getenv`, zero `std::atoi(std::getenv(...))`).
  (c) Balanced `#if/#ifdef/#ifndef/#elif/#else/#endif` across all owned C++/HIP files.
  (d) Zero DPP `bound_ctrl=false` hazards across all owned C++/HIP files.
  (e) `tools/audit_shared_align.py` reports `P0=0 P1=0 P2=0` and explicit
      `__launch_bounds__` for 60-CU bounded VGPR occupancy.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_shared_align  # noqa: E402

OWNED_KERNEL_FILES = (
    REPO_ROOT / "engine/src/kernels/cuda/native_moe.cu",
    REPO_ROOT / "engine/src/kernels/cuda/iq_kernels_grouped.cuh",
    REPO_ROOT / "engine/src/kernels/cuda/iq_kernels_amd_lds.cuh",
)

OWNED_HEADER_FILES = (
    REPO_ROOT / "engine/include/strata/kernels/native_moe.hpp",
    REPO_ROOT / "engine/include/strata/core/moe_wave_plan.hpp",
)

ALL_OWNED_CPP_FILES = OWNED_KERNEL_FILES + OWNED_HEADER_FILES

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_comments(src: str) -> str:
    return _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", src))


def _run_compiled_binary(exe: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    except PermissionError:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create(exe.name)
            try:
                os.write(fd, exe.read_bytes())
                return subprocess.run(
                    [f"/proc/self/fd/{fd}"], capture_output=True, text=True, check=False, pass_fds=(fd,)
                )
            finally:
                os.close(fd)
        raise


HOST_DEDUP_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>
#include "strata/core/moe_wave_plan.hpp"

using namespace strata::core;

static int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// Deterministic synthetic expert output for (expert_id, token, col)
static float synthetic_expert_out(int32_t expert_id, int32_t token, int32_t col) {
    const float a = static_cast<float>((expert_id * 17 + col * 3 + 1) % 29) * 0.125f - 1.5f;
    const float b = static_cast<float>((token * 11 + col * 5 + 3) % 23) * 0.0625f + 0.25f;
    return a * b;
}

static int verify_window_t(int32_t T, int32_t top_k, int32_t n_experts, int32_t n_embd) {
    std::vector<int32_t> ids(static_cast<size_t>(T * top_k));
    std::vector<float> weights(static_cast<size_t>(T * top_k));
    std::vector<float> shared(static_cast<size_t>(T * n_embd));

    // Construct overlapping expert assignments across verify window T=1..5
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < top_k; ++k) {
            // Deliberately create high overlap across tokens (shared hot experts + token-specific experts)
            const int32_t eid = (k < 2) ? (k * 3) : ((k < 4) ? (20 + k * 3 + (t % 2)) : ((t * 7 + k * 5) % n_experts));
            ids[static_cast<size_t>(t * top_k + k)] = eid;
            weights[static_cast<size_t>(t * top_k + k)] = 0.05f * static_cast<float>(k + 1) + 0.01f * static_cast<float>(t);
        }
        for (int32_t c = 0; c < n_embd; ++c) {
            shared[static_cast<size_t>(t * n_embd + c)] = 0.03125f * static_cast<float>((t * 13 + c) % 19 - 9);
        }
    }

    const Gfx11MoeDedupWavePlan plan = build_gfx11_moe_dedup_wave_plan(
        ids.data(), weights.data(), T, top_k, n_experts);

    if (!plan.valid()) return fail("plan.valid() returned false");
    if (plan.n_tokens != T || plan.top_k != top_k) return fail("plan token/top_k mismatch");
    if (plan.n_entries != T * top_k) return fail("plan.n_entries != T * top_k");
    if (plan.persistent_blocks_y < 1 || plan.persistent_blocks_y > kGfx11MoeDedupNumCUs) {
        return fail("persistent_blocks_y out of 1..60 CU range");
    }

    // 1. Verify every active expert appears in EXACTLY ONE group (single weight stream!)
    std::set<int32_t> seen_experts;
    int32_t weight_streams = 0;
    for (int32_t g = 0; g < plan.n_groups; ++g) {
        const int32_t eid = plan.group_expert_ids[static_cast<size_t>(g)];
        if (!seen_experts.insert(eid).second) return fail("duplicate expert_id across groups");
        const int32_t e0 = plan.group_start[static_cast<size_t>(g)];
        const int32_t e1 = plan.group_start[static_cast<size_t>(g + 1)];
        if (e0 >= e1) return fail("empty group in dedup plan");
        ++weight_streams;
        for (int32_t e = e0; e < e1; ++e) {
            const int32_t tok = plan.entry_token[static_cast<size_t>(e)];
            const int32_t rk = plan.entry_rank[static_cast<size_t>(e)];
            const int32_t dst = plan.entry_dst[static_cast<size_t>(e)];
            if (dst != tok * top_k + rk) return fail("entry_dst != tok * top_k + rk");
            if (ids[static_cast<size_t>(dst)] != eid) return fail("entry expert_id mismatch");
            if (tok < 8 && ((plan.group_token_mask[static_cast<size_t>(g)] & (1u << tok)) == 0)) {
                return fail("group_token_mask missing token bit");
            }
        }
    }
    if (weight_streams != plan.n_groups) return fail("weight_streams != n_groups");
    if (T > 1 && plan.weight_reuse_ratio() <= 1.0) {
        return fail("expected weight_reuse_ratio > 1.0 for overlapping verify window");
    }

    // 2. Simulate grouped deduplicated execution (compact [n_entries, n_embd] output)
    std::vector<float> dedup_outputs(static_cast<size_t>(plan.n_entries * n_embd), 0.0f);
    for (int32_t g = 0; g < plan.n_groups; ++g) {
        const int32_t eid = plan.group_expert_ids[static_cast<size_t>(g)];
        const int32_t e0 = plan.group_start[static_cast<size_t>(g)];
        const int32_t e1 = plan.group_start[static_cast<size_t>(g + 1)];
        for (int32_t e = e0; e < e1; ++e) {
            const int32_t tok = plan.entry_token[static_cast<size_t>(e)];
            for (int32_t c = 0; c < n_embd; ++c) {
                dedup_outputs[static_cast<size_t>(e * n_embd + c)] = synthetic_expert_out(eid, tok, c);
            }
        }
    }

    // 3. Simulate combine_dedup_wave32 rank-order accumulation (exact contract: first product rounded, then fmaf)
    std::vector<float> dedup_combined(static_cast<size_t>(T * n_embd), 0.0f);
    for (int32_t tk = 0; tk < T; ++tk) {
        int32_t rank_to_entry[16];
        for (int i = 0; i < 16; ++i) rank_to_entry[i] = -1;
        for (int32_t e = 0; e < plan.n_entries; ++e) {
            const int32_t d = plan.entry_dst[static_cast<size_t>(e)];
            const int32_t tok = d / top_k;
            if (tok == tk) rank_to_entry[d - tok * top_k] = e;
        }
        for (int32_t c = 0; c < n_embd; ++c) {
            float sum = 0.0f;
            bool first = true;
            for (int32_t rk = 0; rk < top_k; ++rk) {
                const int32_t e = rank_to_entry[rk];
                if (e < 0) return fail("missing rank in rank_to_entry");
                const float p = dedup_outputs[static_cast<size_t>(e * n_embd + c)];
                const float w = weights[static_cast<size_t>(tk * top_k + rk)];
                if (first) {
                    sum = p * w;
                    first = false;
                } else {
                    sum = std::fmaf(p, w, sum);
                }
            }
            sum += shared[static_cast<size_t>(tk * n_embd + c)];
            dedup_combined[static_cast<size_t>(tk * n_embd + c)] = sum;
        }
    }

    // 4. Reference ungrouped token-major evaluation + rank-order FMA combine
    for (int32_t tk = 0; tk < T; ++tk) {
        for (int32_t c = 0; c < n_embd; ++c) {
            float ref = 0.0f;
            for (int32_t rk = 0; rk < top_k; ++rk) {
                const int32_t eid = ids[static_cast<size_t>(tk * top_k + rk)];
                const float p = synthetic_expert_out(eid, tk, c);
                const float w = weights[static_cast<size_t>(tk * top_k + rk)];
                ref = (rk == 0) ? (p * w) : std::fmaf(p, w, ref);
            }
            ref += shared[static_cast<size_t>(tk * n_embd + c)];
            const float got = dedup_combined[static_cast<size_t>(tk * n_embd + c)];
            if (f32_bits(ref) != f32_bits(got)) {
                std::fprintf(stderr, "Mismatch at T=%d tk=%d c=%d: ref=%.9g got=%.9g\n", T, tk, c, ref, got);
                return fail("bitwise token-expert weight summation mismatch");
            }
        }
    }
    return 0;
}

int main() {
    for (int32_t T = 1; T <= kGfx11MoeDedupMaxVerifyT; ++T) {
        if (int rc = verify_window_t(T, 10, 128, 32)) return rc;
        if (int rc = verify_window_t(T, 4, 64, 16)) return rc;
    }
    // Edge case: empty input
    const Gfx11MoeDedupWavePlan empty = build_gfx11_moe_dedup_wave_plan(nullptr, nullptr, 0, 10);
    if (!empty.valid() || empty.n_groups != 0 || empty.n_entries != 0) {
        return fail("empty plan failed invariants");
    }
    return 0;
}
"""


class TestArchRedesignMoeDedupWave32(unittest.TestCase):
    def test_a_expert_id_deduplication_exact_summation_t1_to_t5(self) -> None:
        """(a) Expert-ID deduplication across T=1..5 streams each active expert once and preserves bitwise summation."""
        cxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(cxx, "C++ compiler required to run host Gfx11MoeDedupWavePlan verification")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_file = tmp_path / "test_dedup.cpp"
            exe_file = tmp_path / "test_dedup"
            src_file.write_text(HOST_DEDUP_CPP, encoding="utf-8")
            cmd = [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'engine/include'}",
                str(src_file),
                "-o",
                str(exe_file),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(comp.returncode, 0, f"Host compile failed:\n{comp.stderr}")
            run = _run_compiled_binary(exe_file)
            self.assertEqual(run.returncode, 0, f"Host dedup test failed:\n{run.stderr}\n{run.stdout}")

    def test_b_lock_free_atomic_strtol_env_parsing(self) -> None:
        """(b) STRATA_GFX11_MOE_DEDUP_WAVE uses lock-free std::atomic + std::strtol; no atoi/static const getenv."""
        for path in OWNED_KERNEL_FILES:
            text = _strip_comments(path.read_text(encoding="utf-8"))
            self.assertIn("STRATA_GFX11_MOE_DEDUP_WAVE", text, f"{path.name} missing STRATA_GFX11_MOE_DEDUP_WAVE")
            self.assertIn("std::atomic", text, f"{path.name} missing std::atomic")
            self.assertIn("std::strtol", text, f"{path.name} missing std::strtol")
            self.assertNotRegex(
                text,
                r"\bstatic\s+const\b[^;\n]*std::getenv",
                f"{path.name} has forbidden `static const ... std::getenv`",
            )
            self.assertNotRegex(
                text,
                r"\b(?:std::)?atoi\s*\(",
                f"{path.name} has forbidden `atoi(...)`",
            )

    def test_c_balanced_preprocessor_conditionals(self) -> None:
        """(c) Balanced #if/#ifdef/#ifndef/#elif/#else/#endif across all owned C++/HIP files."""
        open_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
        mid_re = re.compile(r"^\s*#\s*(?:elif|else)\b")
        close_re = re.compile(r"^\s*#\s*endif\b")
        for path in ALL_OWNED_CPP_FILES:
            depth = 0
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if open_re.match(line):
                    depth += 1
                elif mid_re.match(line):
                    self.assertGreater(depth, 0, f"{path.name}:{lineno} stray #else/#elif")
                elif close_re.match(line):
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"{path.name}:{lineno} unmatched #endif")
            self.assertEqual(depth, 0, f"{path.name} unbalanced preprocessor directives (final depth={depth})")

    def test_d_zero_dpp_bound_ctrl_false_hazards(self) -> None:
        """(d) Zero __builtin_amdgcn_update_dpp(..., false) hazards across all owned files."""
        dpp_false_re = re.compile(r"__builtin_amdgcn_update_dpp\s*\([^;]*,\s*false\s*\)")
        for path in ALL_OWNED_CPP_FILES:
            text = _strip_comments(path.read_text(encoding="utf-8"))
            match = dpp_false_re.search(text)
            self.assertIsNone(match, f"{path.name} contains DPP bound_ctrl=false hazard: {match.group(0) if match else ''}")

    def test_e_shared_alignment_audit_and_launch_bounds(self) -> None:
        """(e) audit_shared_align reports P0=0 P1=0 P2=0 and kernels carry explicit __launch_bounds__."""
        report = audit_shared_align.audit_paths(list(OWNED_KERNEL_FILES))
        counts = report["counts"]
        self.assertEqual(counts, {"P0": 0, "P1": 0, "P2": 0}, f"Shared alignment findings: {report['findings']}")

        native_moe_src = (REPO_ROOT / "engine/src/kernels/cuda/native_moe.cu").read_text(encoding="utf-8")
        grp_src = (REPO_ROOT / "engine/src/kernels/cuda/iq_kernels_grouped.cuh").read_text(encoding="utf-8")
        lds_src = (REPO_ROOT / "engine/src/kernels/cuda/iq_kernels_amd_lds.cuh").read_text(encoding="utf-8")

        self.assertIn("combine_dedup_wave32_vec4", native_moe_src)
        self.assertIn("__launch_bounds__(kMoeDedupThreads, kMoeDedupMinBlocks)", native_moe_src)
        self.assertIn("native_gu_dedup_wave32_kernel", grp_src)
        self.assertIn("native_down_dedup_wave32_kernel", grp_src)
        self.assertIn("STRATA_IQ_DEDUP_LB(kGfx11DedupThreads, kGfx11DedupBlocksPerCu)", grp_src)
        self.assertIn("native_gu_lds_dedup_wave32_kernel", lds_src)
        self.assertIn("STRATA_LDS_DEDUP_LAUNCH_BOUNDS", lds_src)
        self.assertIn("dispatch_ntc5", lds_src)


if __name__ == "__main__":
    unittest.main()
