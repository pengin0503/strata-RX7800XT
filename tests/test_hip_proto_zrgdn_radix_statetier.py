#!/usr/bin/env python3
"""Unit tests for Zero-Copy Radix-GDN Tiered Checkpoint Fusion (ZR-GDN).

Compiles and runs C++20 host verification binaries against
zrgdn_radix_statetier_gfx1101.cuh using g++ -std=c++20 -Wall -Wextra -Werror,
and performs static P0/P1/P2 hazard auditing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
HEADER_PATH = (
    ROOT_DIR
    / "tools"
    / "patches"
    / "qwen4_specific_prototypes"
    / "zrgdn_radix_statetier_gfx1101.cuh"
)

DEFAULT_OFF_TEST_CPP = r"""
#include <cassert>
#include <iostream>
#include "zrgdn_radix_statetier_gfx1101.cuh"

int main() {
  static_assert(!strata::rx7800xt::zrgdn::kZrGdnFeatureEnabled,
                "ZR-GDN must be default-OFF when macro is not defined.");
  std::cout << "DEFAULT_OFF_OK\n";
  return 0;
}
"""

HOST_VERIFY_TEST_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "zrgdn_radix_statetier_gfx1101.cuh"

using namespace strata::rx7800xt::zrgdn;

namespace {

constexpr uint32_t kTestDim = 64U;

// Independent reference Gated DeltaNet rank-1 update for verification.
void reference_gdn_step(std::vector<float>& state,
                        const DeltaFactorEdge<kTestDim>& edge) {
  std::vector<float> proj(kTestDim, 0.0F);
  for (uint32_t j = 0U; j < kTestDim; ++j) {
    double acc = 0.0;
    for (uint32_t i = 0U; i < kTestDim; ++i) {
      acc += static_cast<double>(edge.k_t[i]) *
             static_cast<double>(state[i * kTestDim + j]);
    }
    proj[j] = static_cast<float>(acc);
  }
  for (uint32_t i = 0U; i < kTestDim; ++i) {
    for (uint32_t j = 0U; j < kTestDim; ++j) {
      const uint32_t idx = i * kTestDim + j;
      const double decayed = static_cast<double>(edge.alpha_t) *
                             static_cast<double>(state[idx]);
      const double corr =
          static_cast<double>(edge.beta_t) *
          static_cast<double>(edge.k_t[i]) *
          (static_cast<double>(edge.v_t[j]) -
           static_cast<double>(edge.alpha_t) * static_cast<double>(proj[j]));
      state[idx] = static_cast<float>(decayed + corr);
    }
  }
}

DeltaFactorEdge<kTestDim> make_random_edge(std::mt19937& rng,
                                           uint32_t token_id) {
  std::normal_distribution<float> norm(0.0F, 1.0F);
  std::uniform_real_distribution<float> alpha_dist(0.88F, 0.99F);
  std::uniform_real_distribution<float> beta_dist(0.05F, 0.30F);

  DeltaFactorEdge<kTestDim> edge{};
  edge.alpha_t = alpha_dist(rng);
  edge.beta_t = beta_dist(rng);
  edge.token_id = token_id;

  double k_norm_sq = 0.0;
  for (uint32_t i = 0U; i < kTestDim; ++i) {
    edge.k_t[i] = norm(rng);
    edge.v_t[i] = norm(rng) * 0.5F;
    k_norm_sq += static_cast<double>(edge.k_t[i]) * static_cast<double>(edge.k_t[i]);
  }
  const float inv_norm =
      (k_norm_sq > 1e-12) ? static_cast<float>(1.0 / std::sqrt(k_norm_sq)) : 1.0F;
  for (uint32_t i = 0U; i < kTestDim; ++i) {
    edge.k_t[i] *= inv_norm;
  }
  return edge;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0.0;
  for (std::size_t i = 0U; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > m) {
      m = d;
    }
  }
  return m;
}

}  // namespace

int main() {
  static_assert(kZrGdnFeatureEnabled, "ZR-GDN must be enabled in host test.");
  static_assert((alignof(StatetierInt8Anchor<kTestDim>) % 16U) == 0U);
  static_assert((alignof(DeltaFactorEdge<kTestDim>) % 16U) == 0U);
  static_assert((alignof(StrataSnapHeader) % 16U) == 0U);
  static_assert((alignof(RamBudgetReport) % 16U) == 0U);

  std::mt19937 rng(20261209U);
  std::normal_distribution<float> state_dist(0.0F, 1.0F);
  std::uniform_real_distribution<float> row_gain_dist(0.2F, 4.0F);

  // 1. Anchor INT8 round-trip quantization error bounds.
  std::vector<float> raw_state(kTestDim * kTestDim, 0.0F);
  for (uint32_t r = 0U; r < kTestDim; ++r) {
    const float gain = (r == 7U) ? 0.0F : row_gain_dist(rng);
    for (uint32_t c = 0U; c < kTestDim; ++c) {
      raw_state[r * kTestDim + c] = state_dist(rng) * gain;
    }
  }

  StatetierInt8Anchor<kTestDim> anchor{};
  anchor.quantize_from_fp32(raw_state.data());
  std::vector<float> deq_state(kTestDim * kTestDim, 0.0F);
  anchor.dequantize_to_fp32(deq_state.data());

  double max_row_rel_err = 0.0;
  double dot_ab = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;
  for (uint32_t r = 0U; r < kTestDim; ++r) {
    double row_max = 0.0;
    double row_max_err = 0.0;
    for (uint32_t c = 0U; c < kTestDim; ++c) {
      const uint32_t idx = r * kTestDim + c;
      const double a = static_cast<double>(raw_state[idx]);
      const double b = static_cast<double>(deq_state[idx]);
      row_max = std::max(row_max, std::fabs(a));
      row_max_err = std::max(row_max_err, std::fabs(a - b));
      dot_ab += a * b;
      norm_a += a * a;
      norm_b += b * b;
    }
    if (row_max > 1e-12) {
      max_row_rel_err = std::max(max_row_rel_err, row_max_err / row_max);
    }
  }
  const double cosine_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b));

  // 2. Multi-branch Radix Tree (8 branches, 64 turns = 8 turns/branch).
  constexpr uint32_t kNumBranches = 8U;
  constexpr uint32_t kTurnsPerBranch = 8U;
  constexpr uint32_t kTotalTurns = kNumBranches * kTurnsPerBranch;

  ZrGdnCheckpointManager<kTestDim> mgr;
  std::vector<uint32_t> fork_ids;
  std::vector<std::vector<DeltaFactorEdge<kTestDim>>> branch_edges(kNumBranches);

  // Root fork (branch 0)
  const uint32_t root_fork = mgr.anchor_quantize(kInvalidForkId, 0U, raw_state.data());
  fork_ids.push_back(root_fork);
  for (uint32_t t = 0U; t < kTurnsPerBranch; ++t) {
    const auto edge = make_random_edge(rng, 100U + t);
    branch_edges[0].push_back(edge);
    mgr.append_delta(root_fork, edge);
  }

  // Fork 7 child branches off intermediate prefixes of prior branches.
  for (uint32_t b = 1U; b < kNumBranches; ++b) {
    const uint32_t parent_idx = (b - 1U) / 2U;
    const uint32_t split_depth = 2U + (b % 4U);
    std::vector<float> fork_state(kTestDim * kTestDim, 0.0F);
    const bool ok = mgr.reconstruct_forward(fork_ids[parent_idx], split_depth,
                                            fork_state.data());
    if (!ok) {
      std::cerr << "Failed to reconstruct parent fork\n";
      return 2;
    }
    const uint32_t fid =
        mgr.anchor_quantize(fork_ids[parent_idx], split_depth, fork_state.data());
    fork_ids.push_back(fid);

    for (uint32_t t = 0U; t < kTurnsPerBranch; ++t) {
      const auto edge = make_random_edge(rng, 1000U * b + t);
      branch_edges[b].push_back(edge);
      mgr.append_delta(fid, edge);
    }
  }

  // Verify exact forward & rollback reconstruction across all 8 branches.
  double max_fwd_abs_err = 0.0;
  double max_rollback_abs_err = 0.0;
  for (uint32_t b = 0U; b < kNumBranches; ++b) {
    const uint32_t fid = fork_ids[b];
    const auto* f_anchor = mgr.get_anchor(fid);
    if (f_anchor == nullptr) {
      return 3;
    }

    std::vector<float> ref_state(kTestDim * kTestDim, 0.0F);
    f_anchor->dequantize_to_fp32(ref_state.data());

    // Exact rollback to fork anchor (depth 0)
    std::vector<float> rb0_state(kTestDim * kTestDim, 0.0F);
    if (!mgr.rollback_to_fork(fid, rb0_state.data(), 0U)) {
      return 4;
    }
    max_rollback_abs_err =
        std::max(max_rollback_abs_err, max_abs_diff(rb0_state, ref_state));

    for (uint32_t depth = 1U; depth <= kTurnsPerBranch; ++depth) {
      reference_gdn_step(ref_state, branch_edges[b][depth - 1U]);

      std::vector<float> fwd_state(kTestDim * kTestDim, 0.0F);
      if (!mgr.reconstruct_forward(fid, depth, fwd_state.data())) {
        return 5;
      }
      max_fwd_abs_err =
          std::max(max_fwd_abs_err, max_abs_diff(fwd_state, ref_state));

      if (depth == 3U || depth == 6U) {
        std::vector<float> rb_partial(kTestDim * kTestDim, 0.0F);
        if (!mgr.rollback_to_fork(fid, rb_partial.data(), depth)) {
          return 6;
        }
        max_rollback_abs_err = std::max(max_rollback_abs_err,
                                        max_abs_diff(rb_partial, ref_state));
      }
    }
  }

  // 3. .strata-snap cross-session zero-SSD restore & corruption detection.
  const std::vector<uint8_t> snap = mgr.export_strata_snap();
  ZrGdnCheckpointManager<kTestDim> restored_mgr;
  const bool snap_restore_ok = restored_mgr.restore_strata_snap(snap);

  std::vector<uint8_t> corrupt_snap = snap;
  corrupt_snap.back() ^= 0xFFU;
  ZrGdnCheckpointManager<kTestDim> corrupt_mgr;
  const bool corrupt_rejected = !corrupt_mgr.restore_strata_snap(corrupt_snap);

  double max_snap_abs_err = 0.0;
  if (snap_restore_ok) {
    for (uint32_t b = 0U; b < kNumBranches; ++b) {
      std::vector<float> orig_out(kTestDim * kTestDim, 0.0F);
      std::vector<float> rest_out(kTestDim * kTestDim, 0.0F);
      mgr.reconstruct_forward(fork_ids[b], kTurnsPerBranch, orig_out.data());
      restored_mgr.reconstruct_forward(fork_ids[b], kTurnsPerBranch, rest_out.data());
      max_snap_abs_err =
          std::max(max_snap_abs_err, max_abs_diff(orig_out, rest_out));
    }
  }

  // 4. RAM budget accounting (8 branches / 64 turns, 64 tokens/turn).
  const RamBudgetReport budget = restored_mgr.compute_ram_budget(kTotalTurns, 64U);

  std::cout << std::fixed << std::setprecision(9)
            << "{"
            << "\"max_row_rel_err\":" << max_row_rel_err << ","
            << "\"cosine_sim\":" << cosine_sim << ","
            << "\"max_fwd_abs_err\":" << max_fwd_abs_err << ","
            << "\"max_rollback_abs_err\":" << max_rollback_abs_err << ","
            << "\"snap_restore_ok\":" << (snap_restore_ok ? "true" : "false") << ","
            << "\"corrupt_rejected\":" << (corrupt_rejected ? "true" : "false") << ","
            << "\"max_snap_abs_err\":" << max_snap_abs_err << ","
            << "\"num_forks\":" << budget.num_forks << ","
            << "\"total_turns\":" << budget.total_turns << ","
            << "\"naive_fp32_bytes\":" << budget.naive_fp32_bytes << ","
            << "\"naive_int8_bytes\":" << budget.naive_int8_bytes << ","
            << "\"zrgdn_bytes\":" << budget.zrgdn_bytes << ","
            << "\"savings_vs_fp32_pct\":" << budget.savings_vs_fp32_pct << ","
            << "\"savings_vs_int8_pct\":" << budget.savings_vs_int8_pct << ","
            << "\"live_savings_vs_fp32_pct\":" << budget.live_savings_vs_fp32_pct << ","
            << "\"live_savings_vs_int8_pct\":" << budget.live_savings_vs_int8_pct << ","
            << "\"fits_wddm_vram_cap\":" << budget.fits_wddm_vram_cap << ","
            << "\"ssd_bytes_read\":" << budget.ssd_bytes_read
            << "}\n";
  return 0;
}
"""


class TestZrGdnRadixStatetier(unittest.TestCase):
    """Verification suite for ZR-GDN C++20/HIP prototype header."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="zrgdn_test_")
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.include_dir = HEADER_PATH.parent

        # Compile & run full C++20 host verification binary once for all checks.
        src_path = cls.tmp_path / "host_verify.cpp"
        bin_path = cls.tmp_path / "host_verify"
        src_path.write_text(HOST_VERIFY_TEST_CPP, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSTRATA_RX7800XT_ZRGDN_RADIX_STATETIER=1",
            f"-I{cls.include_dir}",
            str(src_path),
            "-o",
            str(bin_path),
        ]
        cls.compile_proc = subprocess.run(
            compile_cmd, capture_output=True, text=True, check=False
        )
        if cls.compile_proc.returncode != 0:
            raise AssertionError(
                f"Host C++20 compile failed:\nSTDOUT:\n{cls.compile_proc.stdout}\n"
                f"STDERR:\n{cls.compile_proc.stderr}"
            )

        cls.run_proc = subprocess.run(
            [str(bin_path)], capture_output=True, text=True, check=False
        )
        if cls.run_proc.returncode != 0:
            raise AssertionError(
                f"Host C++20 binary failed (rc={cls.run_proc.returncode}):\n"
                f"STDOUT:\n{cls.run_proc.stdout}\nSTDERR:\n{cls.run_proc.stderr}"
            )
        cls.metrics = json.loads(cls.run_proc.stdout.strip())

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_01_default_off_compile_guard(self) -> None:
        """Header compiles cleanly under -Wall -Wextra -Werror with default-OFF guard."""
        src_path = self.tmp_path / "default_off.cpp"
        bin_path = self.tmp_path / "default_off"
        src_path.write_text(DEFAULT_OFF_TEST_CPP, encoding="utf-8")

        proc = subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{self.include_dir}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Default-OFF build failed:\n{proc.stderr}",
        )
        run = subprocess.run(
            [str(bin_path)], capture_output=True, text=True, check=True
        )
        self.assertEqual(run.stdout.strip(), "DEFAULT_OFF_OK")

    def test_02_anchor_int8_quantization_bounds(self) -> None:
        """Anchor INT8 round-trip meets max_rel_err < 1.5% and cosine_sim > 0.9999."""
        max_rel_err = self.metrics["max_row_rel_err"]
        cosine_sim = self.metrics["cosine_sim"]
        self.assertLess(
            max_rel_err,
            0.015,
            f"Expected max_row_rel_err < 0.015, got {max_rel_err:.6f}",
        )
        self.assertGreater(
            cosine_sim,
            0.9999,
            f"Expected cosine_sim > 0.9999, got {cosine_sim:.8f}",
        )

    def test_03_exact_forward_and_rollback_reconstruction(self) -> None:
        """Forward replay and rollback across 8 Radix forks match direct pass (< 1e-5)."""
        self.assertLess(
            self.metrics["max_fwd_abs_err"],
            1e-5,
            f"Forward reconstruction error too large: {self.metrics['max_fwd_abs_err']}",
        )
        self.assertLess(
            self.metrics["max_rollback_abs_err"],
            1e-5,
            f"Rollback error too large: {self.metrics['max_rollback_abs_err']}",
        )

    def test_04_strata_snap_zero_ssd_restore(self) -> None:
        """Cross-session .strata-snap restores exact state with 0 B SSD reads."""
        self.assertTrue(self.metrics["snap_restore_ok"])
        self.assertTrue(self.metrics["corrupt_rejected"])
        self.assertEqual(self.metrics["max_snap_abs_err"], 0.0)
        self.assertEqual(self.metrics["ssd_bytes_read"], 0)

    def test_05_ram_savings_ge_70_percent_8branch_64turn(self) -> None:
        """8-branch / 64-turn workload achieves >= 70% RAM savings with 0 B SSD read."""
        self.assertEqual(self.metrics["num_forks"], 8)
        self.assertEqual(self.metrics["total_turns"], 64)
        self.assertEqual(self.metrics["ssd_bytes_read"], 0)
        self.assertEqual(self.metrics["fits_wddm_vram_cap"], 1)

        # Model-scale Qwen4-35B-A3B (30 GDN layers)
        self.assertGreaterEqual(
            self.metrics["savings_vs_fp32_pct"],
            70.0,
            f"FP32 savings below 70%: {self.metrics['savings_vs_fp32_pct']:.2f}%",
        )
        self.assertGreaterEqual(
            self.metrics["savings_vs_int8_pct"],
            70.0,
            f"INT8 savings below 70%: {self.metrics['savings_vs_int8_pct']:.2f}%",
        )

        # Live C++ instance bytes
        self.assertGreaterEqual(
            self.metrics["live_savings_vs_fp32_pct"],
            70.0,
            f"Live FP32 savings below 70%: {self.metrics['live_savings_vs_fp32_pct']:.2f}%",
        )
        self.assertGreaterEqual(
            self.metrics["live_savings_vs_int8_pct"],
            70.0,
            f"Live INT8 savings below 70%: {self.metrics['live_savings_vs_int8_pct']:.2f}%",
        )

    def test_06_zero_static_audit_hazards(self) -> None:
        """Static audit confirms 0 P0/P1/P2 hazards and exact repo conventions."""
        text = HEADER_PATH.read_text(encoding="utf-8")
        lines = text.splitlines()

        # P0: header guard and default-OFF macro
        self.assertEqual(lines[0].strip(), "#pragma once")
        self.assertIn("#ifndef STRATA_RX7800XT_ZRGDN_RADIX_STATETIER", text)
        self.assertIn("#define STRATA_RX7800XT_ZRGDN_RADIX_STATETIER 0", text)

        # P0: forbidden unsafe / non-portable / device-hazard patterns
        p0_patterns = {
            "raw_malloc_free": r"\b(malloc|calloc|realloc|free)\s*\(",
            "raw_new_delete": r"\b(new|delete)\b\s*[\[\(A-Za-z_]",
            "unsafe_c_str": r"\b(strcpy|strcat|sprintf|gets|scanf)\s*\(",
            "device_printf": r"\bprintf\s*\(",
            "inline_ptx": r"\basm\s+volatile\b",
            "divergent_barrier": r"\b__syncthreads\s*\(",
        }
        for name, pat in p0_patterns.items():
            self.assertIsNone(
                re.search(pat, text),
                f"P0 static audit hazard detected ({name})",
            )

        # P1: alignment, type-punning, and control-flow hazards
        for struct_name in (
            "StatetierInt8Anchor",
            "DeltaFactorEdge",
            "StrataSnapHeader",
            "RamBudgetReport",
        ):
            self.assertRegex(
                text,
                rf"struct\s+alignas\(16\)\s+{struct_name}\b",
                f"P1 hazard: {struct_name} missing alignas(16)",
            )
        self.assertNotIn("reinterpret_cast", text, "P1 hazard: reinterpret_cast found")
        self.assertIsNone(re.search(r"\bgoto\b", text), "P1 hazard: goto found")

        # P2: clean -Wall -Wextra -Werror build already verified in setUpClass
        self.assertEqual(self.compile_proc.stderr.strip(), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
