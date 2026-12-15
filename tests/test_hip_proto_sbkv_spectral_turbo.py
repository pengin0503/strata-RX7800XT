import json
import subprocess
import tempfile
import unittest
from pathlib import Path

HEADER_PATH = Path(__file__).resolve().parents[1] / "tools" / "patches" / "qwen4_specific_prototypes" / "sbkv_spectral_turbo_gfx1101.cuh"

CPP_HARNESS = r'''
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "sbkv_spectral_turbo_gfx1101.cuh"

using namespace strata::rx7800xt::sbkv;

static float dot256(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
        s += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    return static_cast<float>(s);
}

int main() {
    std::mt19937 rng(20261209U);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    // -------------------------------------------------------------------------
    // 1. Verify single-rotation FWHT orthonormality
    // -------------------------------------------------------------------------
    float max_ortho_err = 0.0f;
    for (int trial = 0; trial < 32; ++trial) {
        float q[SBKV_HEAD_DIM], k[SBKV_HEAD_DIM];
        float qr[SBKV_HEAD_DIM], kr[SBKV_HEAD_DIM];
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            q[d] = norm_dist(rng);
            k[d] = norm_dist(rng);
        }
        sbkv_rotate_fwht_d256(q, qr);
        sbkv_rotate_fwht_d256(k, kr);
        const float exact = dot256(q, k);
        const float rot   = dot256(qr, kr);
        const float err   = std::fabs(exact - rot);
        if (err > max_ortho_err) max_ortho_err = err;
    }

    // -------------------------------------------------------------------------
    // 2. Verify LOCKS shared-frame upper bound safety & 100% needle recall
    // -------------------------------------------------------------------------
    constexpr uint32_t kNumPages = 64;
    constexpr uint32_t kTotalTokens = kNumPages * SBKV_PAGE_TOKENS;
    constexpr uint32_t kNumTrials = 32;

    uint64_t total_dot_checks = 0;
    uint64_t dot_ub_violations = 0;
    uint64_t lse_ub_violations = 0;
    uint32_t needle_hits = 0;
    uint64_t total_pages_pruned = 0;

    for (uint32_t trial = 0; trial < kNumTrials; ++trial) {
        // Realistic locally-clustered LLM KV pages: page centroid + small within-page spread
        std::vector<float> raw_keys(kTotalTokens * SBKV_HEAD_DIM);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            float centroid[SBKV_HEAD_DIM];
            for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
                centroid[d] = norm_dist(rng) * 0.5f;
            }
            for (uint32_t t = 0; t < SBKV_PAGE_TOKENS; ++t) {
                const size_t base = static_cast<size_t>(p * SBKV_PAGE_TOKENS + t) * SBKV_HEAD_DIM;
                for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
                    raw_keys[base + d] = centroid[d] + norm_dist(rng) * 0.08f;
                }
            }
        }

        // Generate query q
        float raw_q[SBKV_HEAD_DIM];
        float q_norm_sq = 0.0f;
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            raw_q[d] = norm_dist(rng);
            q_norm_sq += raw_q[d] * raw_q[d];
        }
        const float q_inv_norm = 1.0f / std::sqrt(q_norm_sq);
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            raw_q[d] *= q_inv_norm * 4.0f;
        }

        // Inject a strong needle token into a rotating page index
        const uint32_t needle_page = (trial * 7U + 3U) % kNumPages;
        const uint32_t needle_slot = trial % SBKV_PAGE_TOKENS;
        const uint32_t needle_idx  = needle_page * SBKV_PAGE_TOKENS + needle_slot;
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            raw_keys[needle_idx * SBKV_HEAD_DIM + d] = raw_q[d] * 1.25f + norm_dist(rng) * 0.05f;
        }

        // Build Retrieval pages via SINGLE shared FWHT per key
        std::vector<SbkvPageSummary> summaries(kNumPages);
        std::vector<SbkvQuantizedKey> paged_keys(kTotalTokens);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            const bool ok = sbkv_build_retrieval_page_host(
                raw_keys.data() + static_cast<size_t>(p) * SBKV_PAGE_TOKENS * SBKV_HEAD_DIM,
                static_cast<uint16_t>(SBKV_PAGE_TOKENS),
                p,
                SbkvHeadRole::RETRIEVAL,
                paged_keys.data() + static_cast<size_t>(p) * SBKV_PAGE_TOKENS,
                &summaries[p]);
            if (!ok) return 10;
        }

        const float true_needle_dot = dot256(raw_q, raw_keys.data() + needle_idx * SBKV_HEAD_DIM);
        // Set aggressive pruning threshold at 80% of true needle dot
        const float prune_thresh = true_needle_dot * 0.80f;

        SbkvPruneScoreResult res = sbkv_prune_and_score_host(
            raw_q, SbkvHeadRole::RETRIEVAL, summaries, paged_keys, prune_thresh, 0);

        total_pages_pruned += res.pruned_pages;

        // Check every page upper bound against every true token dot & true page LSE
        constexpr float kInvSqrtD = 0.0625f;
        for (uint32_t p = 0; p < kNumPages; ++p) {
            float max_true = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < SBKV_PAGE_TOKENS; ++t) {
                const uint32_t idx = p * SBKV_PAGE_TOKENS + t;
                const float td = dot256(raw_q, raw_keys.data() + idx * SBKV_HEAD_DIM);
                if (td > max_true) max_true = td;
                if (res.page_dot_upper_bounds[p] < td) {
                    ++dot_ub_violations;
                }
                ++total_dot_checks;
            }
            double sum_exp = 0.0;
            for (uint32_t t = 0; t < SBKV_PAGE_TOKENS; ++t) {
                const uint32_t idx = p * SBKV_PAGE_TOKENS + t;
                const float td = dot256(raw_q, raw_keys.data() + idx * SBKV_HEAD_DIM);
                sum_exp += std::exp(static_cast<double>(td - max_true) * kInvSqrtD);
            }
            const float true_lse = max_true * kInvSqrtD + static_cast<float>(std::log(sum_exp));
            if (res.page_lse_upper_bounds[p] < true_lse) {
                ++lse_ub_violations;
            }
        }

        // Verify needle page was NEVER pruned
        bool found_needle = false;
        for (uint32_t sp : res.selected_pages) {
            if (sp == needle_page) {
                found_needle = true;
                break;
            }
        }
        if (found_needle) {
            ++needle_hits;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Verify 1-bit QJL residual reduces quantization MSE vs PolarQuant-only
    // -------------------------------------------------------------------------
    double sum_sq_err_polar = 0.0;
    double sum_sq_err_sbkv  = 0.0;
    double sum_bias_sbkv    = 0.0;
    constexpr uint32_t kMseSamples = 1024;

    for (uint32_t i = 0; i < kMseSamples; ++i) {
        float raw_q[SBKV_HEAD_DIM], raw_k[SBKV_HEAD_DIM], k_rot[SBKV_HEAD_DIM];
        for (uint32_t d = 0; d < SBKV_HEAD_DIM; ++d) {
            raw_q[d] = norm_dist(rng);
            raw_k[d] = norm_dist(rng) + ((i % 4 == 0) ? 0.35f * raw_q[d] : 0.0f);
        }
        const float exact_dot = dot256(raw_q, raw_k);

        SbkvPreparedQuery pq;
        sbkv_prepare_query(raw_q, pq);

        sbkv_rotate_fwht_d256(raw_k, k_rot);
        SbkvQuantizedKey qk;
        sbkv_encode_rotated_key(k_rot, qk);

        const float score_polar = sbkv_score_key_udot8_qjl(pq, qk, false);
        const float score_sbkv  = sbkv_score_key_udot8_qjl(pq, qk, true);

        const double e_polar = static_cast<double>(score_polar - exact_dot);
        const double e_sbkv  = static_cast<double>(score_sbkv  - exact_dot);
        sum_sq_err_polar += e_polar * e_polar;
        sum_sq_err_sbkv  += e_sbkv  * e_sbkv;
        sum_bias_sbkv    += e_sbkv;
    }
    const double mse_polar = sum_sq_err_polar / static_cast<double>(kMseSamples);
    const double mse_sbkv  = sum_sq_err_sbkv  / static_cast<double>(kMseSamples);
    const double mean_bias_sbkv = sum_bias_sbkv / static_cast<double>(kMseSamples);

    // -------------------------------------------------------------------------
    // 4. Verify DuoAttention Streaming Head: 0 cold-page metadata & 0 cold KV traffic
    // -------------------------------------------------------------------------
    float dummy_keys[SBKV_PAGE_TOKENS * SBKV_HEAD_DIM] = {};
    SbkvQuantizedKey dummy_qkeys[SBKV_PAGE_TOKENS];
    SbkvPageSummary dummy_summary{};
    const bool stream_built = sbkv_build_retrieval_page_host(
        dummy_keys, SBKV_PAGE_TOKENS, 0, SbkvHeadRole::STREAMING, dummy_qkeys, &dummy_summary);

    float dummy_q[SBKV_HEAD_DIM] = {};
    std::vector<SbkvPageSummary> dummy_summaries(16);
    std::vector<SbkvQuantizedKey> dummy_paged(16 * SBKV_PAGE_TOKENS);
    SbkvPruneScoreResult stream_res = sbkv_prune_and_score_host(
        dummy_q, SbkvHeadRole::STREAMING, dummy_summaries, dummy_paged, -1e9f, 0);

    // -------------------------------------------------------------------------
    // 5. Exact VRAM / RAM metadata savings (Qwen4-35B-A3B @ 256K context)
    // -------------------------------------------------------------------------
    const SbkvMetadataReport rep_duo_256k = sbkv_compute_metadata_savings(
        262144U, SBKV_QSA_LAYERS, SBKV_KV_HEADS, 1U, SBKV_PAGE_TOKENS);
    const SbkvMetadataReport rep_allret_256k = sbkv_compute_metadata_savings(
        262144U, SBKV_QSA_LAYERS, SBKV_KV_HEADS, 2U, SBKV_PAGE_TOKENS);

    std::cout << "{"
              << "\"max_ortho_err\":" << max_ortho_err << ","
              << "\"total_dot_checks\":" << total_dot_checks << ","
              << "\"dot_ub_violations\":" << dot_ub_violations << ","
              << "\"lse_ub_violations\":" << lse_ub_violations << ","
              << "\"needle_hits\":" << needle_hits << ","
              << "\"needle_trials\":" << kNumTrials << ","
              << "\"total_pages_pruned\":" << total_pages_pruned << ","
              << "\"mse_polar\":" << mse_polar << ","
              << "\"mse_sbkv\":" << mse_sbkv << ","
              << "\"mean_bias_sbkv\":" << mean_bias_sbkv << ","
              << "\"stream_built\":" << (stream_built ? "true" : "false") << ","
              << "\"stream_cold_meta_bytes\":" << stream_res.cold_metadata_bytes << ","
              << "\"stream_cold_kv_bytes\":" << stream_res.cold_kv_read_bytes << ","
              << "\"stream_selected_pages\":" << stream_res.selected_pages.size() << ","
              << "\"duo256k_uncoupled_meta_bytes\":" << rep_duo_256k.uncoupled_total_meta_bytes << ","
              << "\"duo256k_sbkv_meta_bytes\":" << rep_duo_256k.sbkv_total_meta_bytes << ","
              << "\"duo256k_reduction_ratio\":" << rep_duo_256k.reduction_ratio << ","
              << "\"duo256k_fits_rx7800xt_cap\":" << (rep_duo_256k.fits_rx7800xt_cap ? "true" : "false") << ","
              << "\"allret256k_reduction_ratio\":" << rep_allret_256k.reduction_ratio
              << "}\n";
    return 0;
}
'''


class TestHipProtoSbkvSpectralTurbo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="sbkv_test_")
        cls.tmp_path = Path(cls.tmpdir.name)
        cls.harness_cpp = cls.tmp_path / "test_sbkv_host.cpp"
        cls.harness_bin = cls.tmp_path / "test_sbkv_host"
        cls.harness_cpp.write_text(CPP_HARNESS, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DSTRATA_RX7800XT_SBKV_SPECTRAL_TURBO=1",
            f"-I{HEADER_PATH.parent}",
            str(cls.harness_cpp),
            "-o",
            str(cls.harness_bin),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C++20 host compile failed:\n{res.stderr}")

        run_res = subprocess.run([str(cls.harness_bin)], capture_output=True, text=True, check=True)
        cls.metrics = json.loads(run_res.stdout.strip())

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_01_header_conventions_and_default_off_compile(self):
        text = HEADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#pragma once", text)
        self.assertIn("#ifndef STRATA_RX7800XT_SBKV_SPECTRAL_TURBO", text)
        self.assertIn("#define STRATA_RX7800XT_SBKV_SPECTRAL_TURBO 0", text)
        lower_text = text.lower()
        self.assertNotIn("sdot8", lower_text)
        self.assertNotIn("v_dot8_i32_i4", lower_text)
        self.assertIn("__builtin_amdgcn_udot8", text)
        self.assertIn("SBKV_WAVE_SIZE         = 32", text)

        off_cpp = self.tmp_path / "test_default_off.cpp"
        off_bin = self.tmp_path / "test_default_off"
        off_cpp.write_text('#include "sbkv_spectral_turbo_gfx1101.cuh"\nint main() { return 0; }\n', encoding="utf-8")
        res = subprocess.run(
            [
                "g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                f"-I{HEADER_PATH.parent}", str(off_cpp), "-o", str(off_bin),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=f"Default-OFF compile failed: {res.stderr}")

    def test_02_single_rotation_upper_bound_safety_and_needle_recall(self):
        self.assertLess(self.metrics["max_ortho_err"], 1e-3)
        self.assertGreaterEqual(self.metrics["total_dot_checks"], 32768)
        self.assertEqual(self.metrics["dot_ub_violations"], 0, "Upper bound underestimated a true inner product!")
        self.assertEqual(self.metrics["lse_ub_violations"], 0, "LSE upper bound underestimated true page LSE!")
        self.assertEqual(
            self.metrics["needle_hits"],
            self.metrics["needle_trials"],
            "100% needle recall violated!",
        )
        self.assertGreater(self.metrics["total_pages_pruned"], 0, "Expected non-needle pages to be pruned")

    def test_03_qjl_residual_reduces_mse_vs_polarquant_only(self):
        mse_polar = self.metrics["mse_polar"]
        mse_sbkv = self.metrics["mse_sbkv"]
        self.assertLess(
            mse_sbkv,
            mse_polar,
            f"Expected QJL residual to reduce MSE: sbkv={mse_sbkv:.6f} vs polar={mse_polar:.6f}",
        )
        self.assertLess(mse_sbkv, mse_polar * 0.75)
        self.assertLess(abs(self.metrics["mean_bias_sbkv"]), 0.5)

    def test_04_streaming_head_zero_cold_metadata_and_traffic(self):
        self.assertFalse(self.metrics["stream_built"])
        self.assertEqual(self.metrics["stream_cold_meta_bytes"], 0)
        self.assertEqual(self.metrics["stream_cold_kv_bytes"], 0)
        self.assertEqual(self.metrics["stream_selected_pages"], 0)

    def test_05_metadata_footprint_reduction_ge_40_percent(self):
        self.assertGreaterEqual(self.metrics["duo256k_reduction_ratio"], 0.40)
        self.assertGreaterEqual(self.metrics["duo256k_reduction_ratio"], 0.70)
        self.assertTrue(self.metrics["duo256k_fits_rx7800xt_cap"])
        self.assertGreaterEqual(self.metrics["allret256k_reduction_ratio"], 0.40)


if __name__ == "__main__":
    unittest.main()
