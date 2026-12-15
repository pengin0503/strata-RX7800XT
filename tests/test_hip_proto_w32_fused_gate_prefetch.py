from pathlib import Path
#!/usr/bin/env python3
"""Unit test suite for W32-GTPD (w32_fused_gate_prefetch_gfx1101.cuh)."""

import pathlib
import re
import subprocess
import tempfile
import unittest

HEADER_PATH = pathlib.Path(
    str(Path(__file__).resolve().parents[1] / "tools" / "patches" / "qwen4_specific_prototypes" / "w32_fused_gate_prefetch_gfx1101.cuh")
)

CPP_TEST_HARNESS = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "w32_fused_gate_prefetch_gfx1101.cuh"

// Verify default-OFF feature gate macro when not pre-defined.
static_assert(STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH == 0,
              "Feature gate macro must default to OFF (0)");

using namespace strata::rx7800xt::w32_gtpd;

namespace {

struct NaiveResult {
    std::array<uint32_t, kTopK> ids{};
    std::array<double, kTopK> weights_f64{};
    std::array<float, kTopK> weights_f32{};
};

NaiveResult naive_full_sort_reference(const std::array<float, kNumExperts>& logits) {
    // Double-precision full-256 softmax + full std::sort with identical tie-break.
    double max_v = static_cast<double>(logits[0]);
    for (uint32_t i = 1u; i < kNumExperts; ++i) {
        if (static_cast<double>(logits[i]) > max_v) {
            max_v = static_cast<double>(logits[i]);
        }
    }

    std::array<double, kNumExperts> probs{};
    double sum_exp = 0.0;
    for (uint32_t i = 0u; i < kNumExperts; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i]) - max_v);
        sum_exp += probs[i];
    }
    for (uint32_t i = 0u; i < kNumExperts; ++i) {
        probs[i] /= sum_exp;
    }

    // Float-precision softmax for exact float-order tie matching.
    float max_f = logits[0];
    for (uint32_t i = 1u; i < kNumExperts; ++i) {
        if (logits[i] > max_f) {
            max_f = logits[i];
        }
    }
    std::array<float, kNumExperts> probs_f{};
    float sum_f = 0.0f;
    for (uint32_t i = 0u; i < kNumExperts; ++i) {
        probs_f[i] = std::exp(logits[i] - max_f);
        sum_f += probs_f[i];
    }
    const float inv_sum_f = 1.0f / sum_f;
    for (uint32_t i = 0u; i < kNumExperts; ++i) {
        probs_f[i] *= inv_sum_f;
    }

    std::array<uint32_t, kNumExperts> order{};
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (probs_f[a] != probs_f[b]) {
            return probs_f[a] > probs_f[b];
        }
        return a < b;
    });

    NaiveResult res{};
    double topk_sum_d = 0.0;
    float topk_sum_f = 0.0f;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        res.ids[k] = order[k];
        topk_sum_d += probs[order[k]];
        topk_sum_f += probs_f[order[k]];
    }
    for (uint32_t k = 0u; k < kTopK; ++k) {
        res.weights_f64[k] = probs[order[k]] / topk_sum_d;
        res.weights_f32[k] = probs_f[order[k]] / topk_sum_f;
    }
    return res;
}

double compute_kld(const std::array<double, kTopK>& p,
                   const float* q) {
    double q_sum = 0.0;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        q_sum += static_cast<double>(q[k]);
    }
    double kld = 0.0;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        const double pk = p[k];
        const double qk = static_cast<double>(q[k]) / q_sum;
        if (pk > 0.0 && qk > 0.0) {
            kld += pk * std::log(pk / qk);
        }
    }
    return std::abs(kld);
}

bool check_case(const char* name,
                const std::array<float, kNumExperts>& logits,
                const LayerResidencyMask& mask,
                uint32_t layer_idx,
                uint32_t inflight_sdma_used,
                double& out_max_err,
                double& out_max_kld) {
    const NaiveResult ref = naive_full_sort_reference(logits);
    const FusedGateDispatchOutput got =
        w32_fused_gate_topk_dispatch_host(logits.data(), mask, layer_idx, inflight_sdma_used);

    // 1. Verify exact top-8 expert IDs and softmax weights.
    double w_sum = 0.0;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        if (got.topk_ids[k] != ref.ids[k]) {
            std::cerr << "[FAIL] " << name << " topk_id mismatch at rank " << k
                      << ": got=" << got.topk_ids[k] << " expected=" << ref.ids[k] << "\n";
            return false;
        }
        const double abs_err =
            std::abs(static_cast<double>(got.topk_weights[k]) - ref.weights_f64[k]);
        if (abs_err > out_max_err) {
            out_max_err = abs_err;
        }
        if (abs_err >= 1e-6) {
            std::cerr << "[FAIL] " << name << " weight abs_err >= 1e-6 at rank " << k
                      << ": err=" << abs_err << "\n";
            return false;
        }
        w_sum += static_cast<double>(got.topk_weights[k]);
    }

    if (std::abs(w_sum - 1.0) >= 1e-6) {
        std::cerr << "[FAIL] " << name << " weight sum != 1.0: sum=" << w_sum << "\n";
        return false;
    }

    const double kld = compute_kld(ref.weights_f64, got.topk_weights);
    if (kld > out_max_kld) {
        out_max_kld = kld;
    }
    if (kld >= 1e-12) {
        std::cerr << "[FAIL] " << name << " KLD non-zero: kld=" << kld << "\n";
        return false;
    }

    // 2. Verify hot/cold partition invariant (hot_count + cold_count == 8).
    if (got.hot_count + got.cold_count != kTopK) {
        std::cerr << "[FAIL] " << name << " hot_count + cold_count != 8\n";
        return false;
    }

    // 3. Verify dlc_bypass_mask set strictly for cold experts.
    uint32_t expected_dlc_mask = 0u;
    uint32_t h_idx = 0u;
    uint32_t c_idx = 0u;
    double split_w_sum = 0.0;
    for (uint32_t k = 0u; k < kTopK; ++k) {
        const uint32_t eid = got.topk_ids[k];
        const bool is_hot = mask.is_hot(eid);
        if (is_hot) {
            if (got.hot_ids[h_idx] != eid || got.hot_weights[h_idx] != got.topk_weights[k]) {
                std::cerr << "[FAIL] " << name << " hot_list mismatch at " << h_idx << "\n";
                return false;
            }
            split_w_sum += static_cast<double>(got.hot_weights[h_idx]);
            ++h_idx;
        } else {
            expected_dlc_mask |= (1u << k);
            if (got.cold_ids[c_idx] != eid || got.cold_weights[c_idx] != got.topk_weights[k]) {
                std::cerr << "[FAIL] " << name << " cold_list mismatch at " << c_idx << "\n";
                return false;
            }
            split_w_sum += static_cast<double>(got.cold_weights[c_idx]);
            ++c_idx;
        }
    }

    if (h_idx != got.hot_count || c_idx != got.cold_count) {
        std::cerr << "[FAIL] " << name << " hot/cold count mismatch\n";
        return false;
    }
    if (got.dlc_bypass_mask != expected_dlc_mask) {
        std::cerr << "[FAIL] " << name << " dlc_bypass_mask mismatch: got=0x"
                  << std::hex << got.dlc_bypass_mask << " expected=0x"
                  << expected_dlc_mask << std::dec << "\n";
        return false;
    }
    if (static_cast<uint32_t>(std::popcount(got.dlc_bypass_mask)) != got.cold_count) {
        std::cerr << "[FAIL] " << name << " popcount(dlc_bypass_mask) != cold_count\n";
        return false;
    }
    if (std::abs(split_w_sum - 1.0) >= 1e-6) {
        std::cerr << "[FAIL] " << name << " hot+cold weight sum != 1.0\n";
        return false;
    }

    // 4. Verify bounded WDDM SDMA prefetch cap (<= 2 and <= remaining budget).
    const uint32_t rem_budget =
        (inflight_sdma_used < kMaxSdmaInflight) ? (kMaxSdmaInflight - inflight_sdma_used) : 0u;
    const uint32_t expected_sdma = std::min(got.cold_count, rem_budget);
    if (got.sdma_prefetch_count > kMaxSdmaInflight ||
        got.sdma_prefetch_count != expected_sdma) {
        std::cerr << "[FAIL] " << name << " sdma_prefetch_count mismatch: got="
                  << got.sdma_prefetch_count << " expected=" << expected_sdma << "\n";
        return false;
    }

    const uint32_t expected_next_layer =
        (layer_idx + 1u < kNumMoeLayers) ? (layer_idx + 1u) : layer_idx;
    for (uint32_t s = 0u; s < got.sdma_prefetch_count; ++s) {
        const auto& d = got.sdma_descriptors[s];
        if (d.expert_id != got.cold_ids[s] || d.dlc_bypass != 1u ||
            d.layer_idx != expected_next_layer || d.priority_rank != s) {
            std::cerr << "[FAIL] " << name << " SDMA descriptor mismatch at slot " << s << "\n";
            return false;
        }
    }

    return true;
}

}  // namespace

int main() {
    // Verify 40-layer residency table size == 1,280 B.
    ResidencyMaskTable table{};
    if (sizeof(LayerResidencyMask) != 32u || sizeof(table) != 1280u) {
        std::cerr << "[FAIL] Residency table size invariant failed\n";
        return 1;
    }

    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> dist_std(-6.0f, 6.0f);
    std::uniform_real_distribution<float> dist_shifted(950.0f, 1020.0f);

    double max_abs_err = 0.0;
    double max_kld = 0.0;

    // Populate 40-layer residency table with diverse hot-expert bitmasks.
    for (uint32_t layer = 0u; layer < kNumMoeLayers; ++layer) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (layer == 0u) {
                table.layers[layer].set_hot(e);  // All hot
            } else if (layer == 1u) {
                table.layers[layer].set_cold(e);  // All cold
            } else if (((e * 7u + layer * 13u) % 3u) == 0u) {
                table.layers[layer].set_hot(e);
            }
        }
    }

    // Test all 40 layers across 5 tokens/layer = 200 randomized MoE gating passes.
    for (uint32_t layer = 0u; layer < kNumMoeLayers; ++layer) {
        for (uint32_t tok = 0u; tok < 5u; ++tok) {
            std::array<float, kNumExperts> logits{};
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                logits[e] = (tok == 4u) ? dist_shifted(rng) : dist_std(rng);
            }
            const uint32_t inflight = tok % 4u;  // Tests 0, 1, 2, 3
            if (!check_case("random_40layer", logits, table.layers[layer], layer, inflight,
                            max_abs_err, max_kld)) {
                return 1;
            }
        }
    }

    // Test exact-tie deterministic tie-breaking (all equal logits -> IDs 0..7).
    {
        std::array<float, kNumExperts> ties{};
        ties.fill(2.5f);
        LayerResidencyMask half_mask{};
        for (uint32_t e = 0u; e < kNumExperts; e += 2u) {
            half_mask.set_hot(e);
        }
        if (!check_case("exact_ties", ties, half_mask, 19u, 0u, max_abs_err, max_kld)) {
            return 1;
        }
    }

    // Test spiky logits (extreme dynamic range).
    {
        std::array<float, kNumExperts> spiky{};
        spiky.fill(-40.0f);
        const uint32_t hot_spikes[8] = {255u, 191u, 128u, 64u, 33u, 17u, 5u, 0u};
        for (uint32_t i = 0u; i < 8u; ++i) {
            spiky[hot_spikes[i]] = 12.0f - static_cast<float>(i) * 0.25f;
        }
        LayerResidencyMask empty_mask{};
        if (!check_case("spiky_all_cold", spiky, empty_mask, 39u, 0u, max_abs_err, max_kld)) {
            return 1;
        }
    }

    std::printf(
        "PASS: table_bytes=%zu max_abs_err=%.3e max_kld=%.3e cases=202\n",
        sizeof(table), max_abs_err, max_kld);
    return 0;
}
"""


class TestW32FusedGatePrefetch(unittest.TestCase):
    """Verify W32-GTPD header correctness, residency sizing, and static audit."""

    def test_01_header_exists_and_static_audit_zero_hazards(self) -> None:
        self.assertTrue(HEADER_PATH.is_file(), f"Missing header: {HEADER_PATH}")
        src = HEADER_PATH.read_text(encoding="utf-8")

        # Repo conventions: #pragma once and default-OFF feature gate macro.
        self.assertIn("#pragma once", src)
        self.assertRegex(
            src,
            r"#ifndef\s+STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH\s+"
            r"#define\s+STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH\s+0\s+"
            r"#endif",
        )

        # Required gfx1101 Wave32 DPP & MALL dlc=1 primitives.
        self.assertIn("v_permlanex16_b32", src)
        self.assertIn("row_xmask", src)
        self.assertIn("global_load_b32", src)
        self.assertIn("dlc", src)
        self.assertIn("static_assert(sizeof(LayerResidencyMask) == 32", src)
        self.assertIn("static_assert(sizeof(ResidencyMaskTable) == 1280", src)

        # P0/P1/P2 static audit hazard checks (must be zero hits).
        forbidden_patterns = {
            "P0_LDS_shared_memory": r"\b__shared__\b",
            "P0_CUDA_shfl_sync": r"\b__shfl_xor_sync\b",
            "P0_CUDA_ballot_sync": r"\b__ballot_sync\b",
            "P0_Wave64_assumption": r"warpSize\s*==\s*64",
            "P1_device_sync": r"\bhipDeviceSynchronize\b|\bhipStreamSynchronize\b",
            "P1_global_atomic": r"\batomicAdd\b|\batomicCAS\b",
            "P2_dynamic_alloc": r"\bmalloc\s*\(|\bfree\s*\(",
            "P2_todo_marker": r"\bTODO\b|\bFIXME\b|\bHACK\b",
        }
        for label, pattern in forbidden_patterns.items():
            self.assertIsNone(
                re.search(pattern, src),
                f"Static audit hazard detected ({label}): matched {pattern}",
            )

    def test_02_cpp20_host_reference_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            src_file = tmp / "test_w32_gtpd.cpp"
            bin_file = tmp / "test_w32_gtpd"
            src_file.write_text(CPP_TEST_HARNESS, encoding="utf-8")

            compile_cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(HEADER_PATH.parent),
                str(src_file),
                "-o",
                str(bin_file),
            ]
            comp = subprocess.run(
                compile_cmd, capture_output=True, text=True, check=False
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"g++ compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

            run = subprocess.run(
                [str(bin_file)], capture_output=True, text=True, check=False
            )
            self.assertEqual(
                run.returncode,
                0,
                f"Host verification binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("PASS: table_bytes=1280", run.stdout)

    def test_03_enabled_flag_compile_clean(self) -> None:
        """Ensure header also compiles cleanly with -DSTRATA_RX7800XT_W32_FUSED_GATE_PREFETCH=1."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            src_file = tmp / "test_enabled.cpp"
            bin_file = tmp / "test_enabled"
            src_file.write_text(
                '#include "w32_fused_gate_prefetch_gfx1101.cuh"\n'
                "static_assert(STRATA_RX7800XT_W32_FUSED_GATE_PREFETCH == 1);\n"
                "int main() {\n"
                "    strata::rx7800xt::w32_gtpd::ResidencyMaskTable t{};\n"
                "    return sizeof(t) == 1280 ? 0 : 1;\n"
                "}\n",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DSTRATA_RX7800XT_W32_FUSED_GATE_PREFETCH=1",
                    "-I",
                    str(HEADER_PATH.parent),
                    str(src_file),
                    "-o",
                    str(bin_file),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"Enabled-flag compile failed:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
