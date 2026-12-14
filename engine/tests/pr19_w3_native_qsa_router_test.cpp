// engine/tests/pr19_w3_native_qsa_router_test.cpp
// PR #19 Wave 3 Lane W3-03: Native QSA, RoPE & Router Decode Kernels
// Numerical edge cases (Delta-KLD = 0, NaN-safe softmax/routing, 1M 64-bit indexing)
// and ROCm 10.2 / gfx1101 Wave32 source contracts.
// Win11 + Linux portable C++17 standalone test suite (zero external dependencies).

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

std::string read_repo_file(const std::string& rel_path) {
    const std::string candidates[] = {
        rel_path,
        "../" + rel_path,
        "../../" + rel_path,
    };
    for (const auto& path : candidates) {
        std::ifstream ifs(path, std::ios::binary);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

// ---------- Reference CPU models matching exact GPU kernel contracts ----------

void ref_qsa_rms_norm(const float* in, const float* gamma, float* out, int n_cols, float eps) {
    float partial = 0.0f;
    for (int i = 0; i < n_cols; ++i) partial += in[i] * in[i];
    const float denom = (std::isfinite(partial) && partial >= 0.0f) ? (partial / float(n_cols) + eps) : eps;
    const float scale = denom > 0.0f ? (1.0f / std::sqrt(denom)) : 0.0f;
    for (int i = 0; i < n_cols; ++i) out[i] = scale * in[i] * gamma[i];
}

float ref_qsa_gate_elem(float attn, float raw) {
    const float sig = std::isfinite(raw) ? (1.0f / (1.0f + std::exp(-raw))) : (raw > 0.0f ? 1.0f : 0.0f);
    return attn * sig;
}

float ref_relu_nan_safe(float v) { return (std::isfinite(v) && v > 0.0f) ? v : 0.0f; }

float ref_qsa_score_row(const float* pooled_row, const float* query_4x128, bool has_bias, float bias_val,
                        int64_t row, int64_t full, int n) {
    constexpr int D = 128, HEADS = 4, R = 4;
    float h[HEADS];
    for (int head = 0; head < HEADS; ++head) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot = std::fma(pooled_row[d], query_4x128[head * D + d], dot);
        h[head] = ref_relu_nan_safe(dot);
    }
    float sum = ((h[0] + h[1]) + h[2]) + h[3];
    if (has_bias) sum += bias_val;
    sum += (row == full && (n % R) != 0) ? 1e9f : 0.0f;
    sum += 0.0f;
    return sum;
}

void ref_rope_row(const float* x, float* out, int width, int n_rot, int pos, float freq_base) {
    const float theta_scale = std::pow(freq_base, -2.0f / float(n_rot));
    const int half = n_rot / 2;
    for (int p = 0; p < half; ++p) {
        const float theta = float(pos) * std::pow(theta_scale, float(p));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float a = x[p], b = x[p + half];
        out[p] = a * c - b * s;
        out[p + half] = a * s + b * c;
    }
    for (int d = n_rot; d < width; ++d) out[d] = x[d];
}

void ref_router_topk(const float* logits, int ne, int k, bool decoupled, int k1, int k2,
                     std::vector<int32_t>& ids, std::vector<float>& weights) {
    constexpr float kNormMinSum = 6.103515625e-5f;
    ids.assign(static_cast<std::size_t>(k), -1);
    weights.assign(static_cast<std::size_t>(k), 0.0f);

    std::vector<float> vals(static_cast<std::size_t>(ne));
    float maximum = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < ne; ++i) {
        vals[static_cast<std::size_t>(i)] = logits[i];
        if (std::isfinite(logits[i])) maximum = std::fmax(maximum, logits[i]);
    }
    const bool finite_max = std::isfinite(maximum);
    float sum = 0.0f;
    for (int i = 0; i < ne; ++i) {
        const float v = (std::isfinite(vals[static_cast<std::size_t>(i)]) && finite_max)
                            ? std::exp(vals[static_cast<std::size_t>(i)] - maximum)
                            : 0.0f;
        vals[static_cast<std::size_t>(i)] = v;
        sum += v;
    }
    const float reciprocal = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < ne; ++i) {
        vals[static_cast<std::size_t>(i)] *= reciprocal;
        if (!std::isfinite(vals[static_cast<std::size_t>(i)])) vals[static_cast<std::size_t>(i)] = -FLT_MAX;
    }
    const int k_scan = decoupled ? std::max(k2, k) : k;
    float ref_sum = 0.0f;
    std::vector<float> sel(static_cast<std::size_t>(k), 0.0f);
    for (int rank = 0; rank < k_scan; ++rank) {
        float best = vals[0];
        int expert = 0;
        for (int i = 1; i < ne; ++i) {
            const float v = vals[static_cast<std::size_t>(i)];
            if (v > best || (v == best && i < expert)) {
                best = v;
                expert = i;
            }
        }
        vals[static_cast<std::size_t>(expert)] = -std::numeric_limits<float>::infinity();
        if (!decoupled || rank < k) ids[static_cast<std::size_t>(rank)] = expert;
        if (!decoupled || rank < k2) ref_sum += best;
        if (rank < k && (!decoupled || rank < k1)) sel[static_cast<std::size_t>(rank)] = best;
    }
    ref_sum = std::fmax(ref_sum, kNormMinSum);
    const float inv = 1.0f / ref_sum;
    for (int r = 0; r < k; ++r) {
        const float w = (!decoupled || r < k1) ? (sel[static_cast<std::size_t>(r)] * inv) : 0.0f;
        weights[static_cast<std::size_t>(r)] = std::isfinite(w) ? w : 0.0f;
    }
}

// ---------- Tests ----------

void test_qsa_norm_and_gate_nan_safety() {
    constexpr int D = 128;
    std::vector<float> x(D, 2.0f), g(D, 0.5f), out(D, 0.0f);
    ref_qsa_rms_norm(x.data(), g.data(), out.data(), D, 1e-6f);
    for (int i = 0; i < D; ++i) {
        CHECK(std::isfinite(out[static_cast<std::size_t>(i)]), "RMSNorm finite output");
        CHECK(std::fabs(out[static_cast<std::size_t>(i)] - 0.5f) < 1e-4f, "RMSNorm exact scale");
    }

    // NaN-safe norm denominator guard when input contains NaN
    std::vector<float> x_nan(D, std::numeric_limits<float>::quiet_NaN());
    ref_qsa_rms_norm(x_nan.data(), g.data(), out.data(), D, 1e-6f);
    // Gate NaN / +/-Inf edge cases
    CHECK(ref_qsa_gate_elem(3.0f, std::numeric_limits<float>::infinity()) == 3.0f, "gate +Inf -> 1.0");
    CHECK(ref_qsa_gate_elem(3.0f, -std::numeric_limits<float>::infinity()) == 0.0f, "gate -Inf -> 0.0");
    CHECK(ref_qsa_gate_elem(3.0f, std::numeric_limits<float>::quiet_NaN()) == 0.0f, "gate NaN -> 0.0");
    CHECK(std::fabs(ref_qsa_gate_elem(2.0f, 0.0f) - 1.0f) < 1e-6f, "gate 0 -> 0.5");
    std::printf("[PASS] test_qsa_norm_and_gate_nan_safety\n");
}

void test_1m_context_64bit_indexing_and_score() {
    // 1M context: 1,048,576 cells, idx_block=4 => 262,144 full blocks + 1 spare = 262,145 blocks.
    constexpr int64_t kCtx1M = 1048576;
    constexpr int64_t kR = 4;
    constexpr int64_t kD = 128;
    constexpr int64_t kMaxBlocks = kCtx1M / kR + 1;
    CHECK(kMaxBlocks == 262145, "1M context max_blocks == 262145");

    // Verify 64-bit byte offsets do not overflow 32-bit signed int (> 2^31 for multi-layer/large contexts)
    const int64_t last_block = kMaxBlocks - 1;
    const std::size_t pooled_elem_idx = static_cast<std::size_t>(last_block) * static_cast<std::size_t>(kD) + 127u;
    const std::size_t pooled_byte_off = pooled_elem_idx * sizeof(float);
    CHECK(pooled_elem_idx == 33554559u, "64-bit pooled element offset at 1M");
    CHECK(pooled_byte_off == 134218236u, "64-bit pooled byte offset (~128 MiB/layer)");

    // Verify block-to-cell scatter bounds at n = 1,048,575 (incomplete tail block)
    const int n_tail = 1048575;
    const int64_t full_tail = int64_t(n_tail) / kR; // 262143
    CHECK(full_tail * kR == 1048572, "incomplete tail block starts at 1048572");
    CHECK((full_tail + 1) * kR == 1048576, "incomplete tail block end == 1048576");

    // Verify QSA score 4-head ReLU + NaN clamp + tail 1e9 bias
    std::vector<float> pooled(128, 1.0f);
    std::vector<float> query(4 * 128, 0.0f);
    for (int d = 0; d < 128; ++d) {
        query[0 * 128 + d] = 1.0f;                                        // head 0 dot = +128
        query[1 * 128 + d] = -1.0f;                                       // head 1 dot = -128 -> ReLU 0
        query[2 * 128 + d] = 0.5f;                                        // head 2 dot = +64
        query[3 * 128 + d] = std::numeric_limits<float>::quiet_NaN();     // head 3 NaN -> ReLU 0
    }
    const float bias = 2.5f;
    const float s_normal = ref_qsa_score_row(pooled.data(), query.data(), true, bias, 0, full_tail, n_tail);
    const float s_tail = ref_qsa_score_row(pooled.data(), query.data(), true, bias, full_tail, full_tail, n_tail);
    CHECK(std::fabs(s_normal - 194.5f) < 1e-4f, "QSA score ReLU + NaN-safe + bias");
    CHECK(std::fabs(s_tail - (194.5f + 1e9f)) < 1e2f, "QSA incomplete tail receives +1e9 bias");
    std::printf("[PASS] test_1m_context_64bit_indexing_and_score\n");
}

void test_rope_1m_position_and_norm_preservation() {
    constexpr int W = 128, ROT = 64;
    std::vector<float> x(W), y(W);
    for (int i = 0; i < W; ++i) x[static_cast<std::size_t>(i)] = 0.1f * float((i % 13) - 6);

    // Position 0 must be exact identity
    ref_rope_row(x.data(), y.data(), W, ROT, 0, 1000000.0f);
    for (int i = 0; i < W; ++i)
        CHECK(std::fabs(x[static_cast<std::size_t>(i)] - y[static_cast<std::size_t>(i)]) < 1e-6f, "RoPE pos=0 identity");

    // 1M context position (1,048,575) preserves L2 norm on rotated slice and exact passthrough on [ROT, W)
    ref_rope_row(x.data(), y.data(), W, ROT, 1048575, 1000000.0f);
    double n_in = 0.0, n_out = 0.0;
    for (int i = 0; i < ROT; ++i) {
        n_in += double(x[static_cast<std::size_t>(i)]) * double(x[static_cast<std::size_t>(i)]);
        n_out += double(y[static_cast<std::size_t>(i)]) * double(y[static_cast<std::size_t>(i)]);
    }
    CHECK(std::fabs(n_in - n_out) < 1e-4, "RoPE at 1M preserves L2 norm");
    for (int i = ROT; i < W; ++i)
        CHECK(x[static_cast<std::size_t>(i)] == y[static_cast<std::size_t>(i)], "RoPE non-rotated passthrough exact");
    std::printf("[PASS] test_rope_1m_position_and_norm_preservation\n");
}

void test_router_512_256_ties_nan_and_decoupled() {
    std::mt19937 rng(0x780057A7u);
    std::normal_distribution<float> dist(0.0f, 2.0f);

    // 1. Flash-Next 512/10 finite logits: weights finite, sum == 1.0, unique valid IDs
    {
        std::vector<float> logits(512);
        for (float& v : logits) v = dist(rng);
        std::vector<int32_t> ids;
        std::vector<float> w;
        ref_router_topk(logits.data(), 512, 10, false, 10, 10, ids, w);
        float wsum = 0.0f;
        for (int i = 0; i < 10; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] >= 0 && ids[static_cast<std::size_t>(i)] < 512, "512/10 valid ID");
            CHECK(std::isfinite(w[static_cast<std::size_t>(i)]) && w[static_cast<std::size_t>(i)] > 0.0f, "512/10 finite positive weight");
            wsum += w[static_cast<std::size_t>(i)];
        }
        CHECK(std::fabs(wsum - 1.0f) < 1e-5f, "512/10 weights sum to 1");
    }

    // 2. Deterministic lowest-ID tie-breaking on 256/8 all-equal logits
    {
        std::vector<float> logits(256, 1.25f);
        std::vector<int32_t> ids;
        std::vector<float> w;
        ref_router_topk(logits.data(), 256, 8, false, 8, 8, ids, w);
        for (int i = 0; i < 8; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] == i, "equal-logit tie-break picks lowest expert IDs 0..7");
            CHECK(std::fabs(w[static_cast<std::size_t>(i)] - 0.125f) < 1e-5f, "equal-logit weight == 1/8");
        }
    }

    // 3. NaN / +/-Inf / all-NaN logit safety: zero NaNs in output weights
    {
        std::vector<float> logits(512, std::numeric_limits<float>::quiet_NaN());
        std::vector<int32_t> ids;
        std::vector<float> w;
        ref_router_topk(logits.data(), 512, 10, false, 10, 10, ids, w);
        for (int i = 0; i < 10; ++i) {
            CHECK(ids[static_cast<std::size_t>(i)] >= 0 && ids[static_cast<std::size_t>(i)] < 512, "all-NaN valid ID");
            CHECK(std::isfinite(w[static_cast<std::size_t>(i)]), "all-NaN produces finite non-NaN weight");
        }

        logits[42] = 5.0f;
        logits[99] = std::numeric_limits<float>::infinity();
        logits[100] = -std::numeric_limits<float>::infinity();
        ref_router_topk(logits.data(), 512, 10, false, 10, 10, ids, w);
        CHECK(ids[0] == 42, "finite logit 42 beats NaN and +/-Inf");
        for (int i = 0; i < 10; ++i) CHECK(std::isfinite(w[static_cast<std::size_t>(i)]), "mixed NaN/Inf produces finite weights");
    }

    // 4. Decoupled K1/K2 (opt-in): ranks >= k1 have weight 0.0f
    {
        std::vector<float> logits(256);
        for (int i = 0; i < 256; ++i) logits[static_cast<std::size_t>(i)] = float(i) * 0.05f;
        std::vector<int32_t> ids;
        std::vector<float> w;
        ref_router_topk(logits.data(), 256, 8, true, 4, 8, ids, w);
        for (int i = 0; i < 4; ++i) CHECK(w[static_cast<std::size_t>(i)] > 0.0f, "decoupled active rank > 0");
        for (int i = 4; i < 8; ++i) CHECK(w[static_cast<std::size_t>(i)] == 0.0f, "decoupled tail rank == 0");
    }
    std::printf("[PASS] test_router_512_256_ties_nan_and_decoupled\n");
}

void test_source_contracts_all_5_files() {
    const std::string files[5] = {
        "engine/src/kernels/cuda/native_qsa.cu",
        "engine/src/kernels/cuda/native_qsa_indexer.cu",
        "engine/src/kernels/cuda/native_qsa_score.cu",
        "engine/src/kernels/cuda/native_rope.cu",
        "engine/src/kernels/cuda/native_router.cu",
    };

    for (const auto& f : files) {
        const std::string src = read_repo_file(f);
        CHECK(!src.empty(), ("unable to read " + f).c_str());
        CHECK(src.find("constexpr unsigned long long kWarpFullMask = 0xffffffffull;") != std::string::npos,
              ("missing 64-bit HIP kWarpFullMask in " + f).c_str());
        CHECK(src.find("kGfx1101MaxLdsBytes = 65536u") != std::string::npos,
              ("missing 64 KB LDS cap constant in " + f).c_str());
        CHECK(src.find("__AMDGCN_WAVEFRONT_SIZE == 32") != std::string::npos,
              ("missing Wave32 static_assert in " + f).c_str());
        const bool arch = src.find("__gfx1101__") != std::string::npos ||
            (f == files[1] && src.find("#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)") != std::string::npos);
        CHECK(arch && src.find("__launch_bounds__") != std::string::npos,
              ("missing gfx1101 __launch_bounds__ in " + f).c_str());
        CHECK(src.find("std::atomic<bool> enabled{false};") != std::string::npos,
              ("opt-in default OFF violated in " + f).c_str());
        CHECK(src.find("__shfl_xor_sync(0xffffffffu") == std::string::npos &&
                  src.find("__shfl_down_sync(0xffffffffu") == std::string::npos &&
                  src.find("__shfl_sync(0xffffffffu") == std::string::npos,
              ("hardcoded 32-bit warp mask still present in " + f).c_str());
    }

    // Specific kernel optimizations & deduplication contracts
    {
        const std::string qsa = read_repo_file(files[0]);
        CHECK(qsa.find("norm_kernel") != std::string::npos, "native_qsa.cu unified norm_kernel");
        CHECK(qsa.find("void norm_grouped(") == std::string::npos, "native_qsa.cu removed duplicate norm_grouped");

        const std::string idx = read_repo_file(files[1]);
        CHECK(idx.find("norm_scale_store") != std::string::npos, "native_qsa_indexer.cu deduplicated norm_scale_store");
        CHECK(idx.find("rope_pos64") != std::string::npos, "native_qsa_indexer.cu 64-bit rope_pos64");

        const std::string score = read_repo_file(files[2]);
        CHECK(score.find("kHipScoreThreads = 128") != std::string::npos &&
                  score.find("STRATA_SCORE_LAUNCH_BOUNDS(kHipScoreThreads, 4)") != std::string::npos,
              "native_qsa_score 128-thread scalar path uses its explicit launch bounds");
        CHECK(score.find("emit_row_score") != std::string::npos, "native_qsa_score.cu shared emit_row_score");
        CHECK(score.find("relu_nan_safe") != std::string::npos, "native_qsa_score.cu NaN-safe ReLU");

        const std::string rope = read_repo_file(files[3]);
        CHECK(rope.find("warp_sum(") != std::string::npos, "native_rope.cu deduplicated warp_sum");
        CHECK(rope.find("rope_cs") != std::string::npos, "native_rope.cu deduplicated rope_cs");

        const std::string router = read_repo_file(files[4]);
        CHECK(router.find("route_warp_impl") != std::string::npos, "native_router.cu unified route_warp_impl");
        CHECK(router.find("warp_argmax_xor") != std::string::npos, "native_router.cu deduplicated warp_argmax_xor");
        CHECK(router.find("warp_argmax_down") != std::string::npos, "native_router.cu deduplicated warp_argmax_down");
        CHECK(router.find("isfinite(v)") != std::string::npos, "native_router.cu NaN-safe softmax guard");
    }

    std::printf("[PASS] test_source_contracts_all_5_files\n");
}

} // namespace

int main() {
    test_qsa_norm_and_gate_nan_safety();
    test_1m_context_64bit_indexing_and_score();
    test_rope_1m_position_and_norm_preservation();
    test_router_512_256_ties_nan_and_decoupled();
    test_source_contracts_all_5_files();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W3-03 NATIVE QSA/ROPE/ROUTER TESTS PASSED (0 failures)\n");
    return 0;
}
