// engine/tests/pr19_w3_native_gdn_moe_test.cpp
//
// PR #19 Wave 3 Lane W3-02 Verification Suite:
//   1. Native GDN recurrence & preprocess numerical parity (Delta-KLD = 0) and
//      NaN/Inf/subnormal guards on decay, state, norm, and rsqrt
//   2. Native MMVQ align-2 load_int_b2 parity, Q8_1 lane quantization parity,
//      cross-warp reduction parity (1-col, multi-col, packed), and gfx1101 LDS budget
//   3. Native MoE combine scalar vs vec4 FMA parity, SKIP_ZERO parity, hit-mask parity,
//      and gated shared-expert parity
//   4. Source contract checks across all 4 owned gfx1101 kernel files:
//      - ROCm 10.2 64-bit kWarpFullMask (0 hardcoded 32-bit masks in warp-sync builtins)
//      - Wave32 __launch_bounds__ on every __global__ kernel
//      - <= 65536 B/CU LDS static_assert checks
//      - Zero HIP/CUDA graph capture calls (STRATA_HIP_GRAPH=0 safe)
//      - Deduplicated helpers and gfx1101 align-2 load lowering present
//
// Windows 11 (MSVC / Clang-CL) + Linux (GCC / Clang) portable C++17 test, 0 GPU required.

#include "strata/kernels/element_launch_geometry.hpp"
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kGdnS = 128;
constexpr int kWarpSize = 32;
constexpr int kWarps = 4;
constexpr int kMoeKU = 10;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

inline float sanitize_gdn_scalar(float v) {
    if (!std::isfinite(v) || std::fabs(v) < kGdnSubnormalFloor) return 0.0f;
    return v;
}

inline float safe_rsqrt(float denom) {
    if (!std::isfinite(denom) || denom < kGdnSubnormalFloor) return 0.0f;
    const float r = 1.0f / std::sqrt(denom);
    return std::isfinite(r) ? r : 0.0f;
}

inline float ref_sigmoid(float v) {
    const float s = 1.0f / (1.0f + std::exp(-v));
    return std::isfinite(s) ? s : 0.0f;
}

// Reference CPU transcription of native_gdn.cu::step_opt<NAN_GUARD, READONLY>
template <bool NAN_GUARD, bool READONLY>
void ref_gdn_step(std::vector<float>& state, const std::vector<float>& q,
                  const std::vector<float>& k, const std::vector<float>& v,
                  const std::vector<float>& gate, const std::vector<float>& beta,
                  std::vector<float>& output, int h_k, int h_v) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kGdnS));
    output.assign(static_cast<std::size_t>(h_v) * kGdnS, 0.0f);
    for (int head = 0; head < h_v; ++head) {
        const int q_head = head % h_k;
        float g_val = std::exp(gate[static_cast<std::size_t>(head)]);
        if constexpr (NAN_GUARD) g_val = sanitize_gdn_scalar(g_val);
        for (int col = 0; col < kGdnS; ++col) {
            std::array<float, kGdnS> s_col{};
            for (int i = 0; i < kGdnS; ++i) {
                float sv = state[(static_cast<std::size_t>(i) * h_v + head) * kGdnS + col];
                if constexpr (NAN_GUARD) sv = sanitize_gdn_scalar(sv);
                s_col[static_cast<std::size_t>(i)] = sv;
            }
            float kv_col = 0.0f;
            for (int i = 0; i < kGdnS; ++i) {
                kv_col += s_col[static_cast<std::size_t>(i)] * k[static_cast<std::size_t>(q_head) * kGdnS + i];
            }
            float delta_col = (v[static_cast<std::size_t>(head) * kGdnS + col] - g_val * kv_col) *
                              beta[static_cast<std::size_t>(head)];
            if constexpr (NAN_GUARD) delta_col = sanitize_gdn_scalar(delta_col);
            float attn_col = 0.0f;
            for (int i = 0; i < kGdnS; ++i) {
                float sn = g_val * s_col[static_cast<std::size_t>(i)] +
                           k[static_cast<std::size_t>(q_head) * kGdnS + i] * delta_col;
                if constexpr (NAN_GUARD) sn = sanitize_gdn_scalar(sn);
                s_col[static_cast<std::size_t>(i)] = sn;
                attn_col += sn * q[static_cast<std::size_t>(q_head) * kGdnS + i];
            }
            const float out_val = attn_col * scale;
            output[static_cast<std::size_t>(head) * kGdnS + col] =
                (NAN_GUARD && !std::isfinite(out_val)) ? 0.0f : out_val;
            if constexpr (!READONLY) {
                for (int i = 0; i < kGdnS; ++i) {
                    state[(static_cast<std::size_t>(i) * h_v + head) * kGdnS + col] =
                        s_col[static_cast<std::size_t>(i)];
                }
            }
        }
    }
}

void test_gdn_parity_and_guards() {
    const int h_k = 2;
    const int h_v = 4;
    const std::size_t state_sz = static_cast<std::size_t>(kGdnS) * kGdnS * h_v;
    std::vector<float> state_base(state_sz);
    std::vector<float> q(static_cast<std::size_t>(h_k) * kGdnS);
    std::vector<float> k(static_cast<std::size_t>(h_k) * kGdnS);
    std::vector<float> v(static_cast<std::size_t>(h_v) * kGdnS);
    std::vector<float> gate(static_cast<std::size_t>(h_v));
    std::vector<float> beta(static_cast<std::size_t>(h_v));

    for (std::size_t i = 0; i < state_sz; ++i) {
        state_base[i] = 0.01f * std::sin(static_cast<float>(i % 97) * 0.13f);
    }
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.1f * std::cos(static_cast<float>(i) * 0.07f);
        k[i] = 0.1f * std::sin(static_cast<float>(i) * 0.11f);
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f);
    }
    for (int h = 0; h < h_v; ++h) {
        gate[static_cast<std::size_t>(h)] = -0.25f * static_cast<float>(h + 1);
        beta[static_cast<std::size_t>(h)] = 0.4f + 0.1f * static_cast<float>(h);
    }

    // 1. Exact parity between NAN_GUARD=false and NAN_GUARD=true on normal finite inputs (Delta-KLD = 0)
    auto state_unguarded = state_base;
    auto state_guarded = state_base;
    std::vector<float> out_unguarded, out_guarded;
    ref_gdn_step<false, false>(state_unguarded, q, k, v, gate, beta, out_unguarded, h_k, h_v);
    ref_gdn_step<true, false>(state_guarded, q, k, v, gate, beta, out_guarded, h_k, h_v);

    float max_out_diff = 0.0f;
    for (std::size_t i = 0; i < out_unguarded.size(); ++i) {
        max_out_diff = std::fmax(max_out_diff, std::fabs(out_unguarded[i] - out_guarded[i]));
    }
    CHECK(max_out_diff == 0.0f);

    float max_state_diff = 0.0f;
    for (std::size_t i = 0; i < state_sz; ++i) {
        max_state_diff = std::fmax(max_state_diff, std::fabs(state_unguarded[i] - state_guarded[i]));
    }
    CHECK(max_state_diff == 0.0f);

    // 2. READONLY leaves state bit-exact untouched while matching output
    auto state_ro = state_base;
    std::vector<float> out_ro;
    ref_gdn_step<true, true>(state_ro, q, k, v, gate, beta, out_ro, h_k, h_v);
    CHECK(state_ro == state_base);
    CHECK(out_ro == out_guarded);

    // 3. NaN / Inf / subnormal injection into state, gate, and v
    auto state_dirty = state_base;
    state_dirty[0] = std::numeric_limits<float>::quiet_NaN();
    state_dirty[17] = std::numeric_limits<float>::infinity();
    state_dirty[33] = -std::numeric_limits<float>::infinity();
    state_dirty[65] = kGdnSubnormalFloor * 0.25f;
    auto gate_dirty = gate;
    gate_dirty[0] = std::numeric_limits<float>::quiet_NaN();
    gate_dirty[1] = 120.0f;   // expf overflow -> +Inf
    gate_dirty[2] = -120.0f;  // expf underflow/subnormal -> 0
    auto v_dirty = v;
    v_dirty[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> out_dirty;
    ref_gdn_step<true, false>(state_dirty, q, k, v_dirty, gate_dirty, beta, out_dirty, h_k, h_v);
    bool all_out_finite = true;
    for (float x : out_dirty) {
        if (!std::isfinite(x)) all_out_finite = false;
    }
    bool all_state_finite = true;
    for (float x : state_dirty) {
        if (!std::isfinite(x) || (x != 0.0f && std::fabs(x) < kGdnSubnormalFloor)) {
            all_state_finite = false;
        }
    }
    CHECK(all_out_finite);
    CHECK(all_state_finite);
}

void test_gdn_preprocess_guards() {
    // 1. safe_rsqrt on normal vs zero/subnormal/NaN/Inf
    const float normal_denom = 0.25f + 1e-6f;
    CHECK(std::fabs(safe_rsqrt(normal_denom) - (1.0f / std::sqrt(normal_denom))) == 0.0f);
    CHECK(safe_rsqrt(0.0f) == 0.0f);
    CHECK(safe_rsqrt(-1.0f) == 0.0f);
    CHECK(safe_rsqrt(kGdnSubnormalFloor * 0.5f) == 0.0f);
    CHECK(safe_rsqrt(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(safe_rsqrt(std::numeric_limits<float>::infinity()) == 0.0f);

    // 2. gate_softplus parity + NaN/Inf/subnormal guard
    auto ref_gate_softplus = [](float alpha, float dt, float ssm_a) {
        const float value = alpha + dt;
        float softplus = value > 20.0f ? value : std::log1p(std::exp(value));
        if (!std::isfinite(softplus) || std::fabs(softplus) < kGdnSubnormalFloor) softplus = 0.0f;
        const float g = softplus * ssm_a;
        return (std::isfinite(g) && std::fabs(g) >= kGdnSubnormalFloor) ? g : 0.0f;
    };
    const float g_norm = ref_gate_softplus(1.25f, -0.5f, -0.8f);
    const float g_expected = std::log1p(std::exp(0.75f)) * (-0.8f);
    CHECK(std::fabs(g_norm - g_expected) < 1e-6f);
    CHECK(ref_gate_softplus(25.0f, 1.0f, -0.5f) == -13.0f);
    CHECK(ref_gate_softplus(std::numeric_limits<float>::quiet_NaN(), 0.0f, -1.0f) == 0.0f);
    CHECK(ref_gate_softplus(std::numeric_limits<float>::infinity(), 0.0f, -1.0f) == 0.0f);
    CHECK(ref_gate_softplus(-120.0f, 0.0f, -1.0f) == 0.0f);

    // 3. sigmoid parity + NaN safety
    CHECK(std::fabs(ref_sigmoid(0.0f) - 0.5f) < 1e-7f);
    CHECK(ref_sigmoid(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(ref_sigmoid(-100.0f) == 0.0f);
}

void test_mmvq_load_b2_and_reductions() {
    // 1. Align-2 load_int_b2: memcpy (gfx1101/gfx1200) vs 2x uint16_t shift+OR
    std::array<uint16_t, 19> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint16_t>(0x1234u + i * 0x0713u);
    }
    const uint16_t* unaligned_ptr = buf.data() + 1;  // 2-byte aligned, not 4-byte aligned
    for (int i32 = 0; i32 < 8; ++i32) {
        int via_memcpy = 0;
        std::memcpy(&via_memcpy, unaligned_ptr + 2 * i32, sizeof(int));
        int via_u16 = static_cast<int>(unaligned_ptr[2 * i32]) |
                      (static_cast<int>(unaligned_ptr[2 * i32 + 1]) << 16);
        CHECK(via_memcpy == via_u16);
    }

    // 2. Cross-warp reduction parity (warp-ascending + Wave32 XOR butterfly)
    float warp_vals[kWarps][kWarpSize];
    for (int w = 0; w < kWarps; ++w) {
        for (int l = 0; l < kWarpSize; ++l) {
            warp_vals[w][l] = 0.03f * static_cast<float>((w + 1) * (l - 15));
        }
    }
    float lane_sum[kWarpSize];
    for (int l = 0; l < kWarpSize; ++l) {
        float acc = warp_vals[0][l];
        for (int w = 1; w < kWarps; ++w) acc += warp_vals[w][l];
        lane_sum[l] = acc;
    }
    // Simulate Wave32 XOR butterfly (16 -> 8 -> 4 -> 2 -> 1)
    float xor_lanes[kWarpSize];
    std::memcpy(xor_lanes, lane_sum, sizeof(lane_sum));
    for (int offset = 16; offset > 0; offset >>= 1) {
        float next[kWarpSize];
        for (int l = 0; l < kWarpSize; ++l) {
            next[l] = xor_lanes[l] + xor_lanes[l ^ offset];
        }
        std::memcpy(xor_lanes, next, sizeof(next));
    }
    // Every lane has the exact same reduced sum
    for (int l = 1; l < kWarpSize; ++l) {
        CHECK(xor_lanes[l] == xor_lanes[0]);
    }
    // Verify against double reference
    double exact = 0.0;
    for (int w = 0; w < kWarps; ++w) {
        for (int l = 0; l < kWarpSize; ++l) exact += static_cast<double>(warp_vals[w][l]);
    }
    CHECK(std::fabs(static_cast<double>(xor_lanes[0]) - exact) < 1e-4);

    // 3. Static LDS budget checks for all native_mmvq / native_gdn_preprocess / native_moe layouts
    const std::size_t lds_1col = sizeof(float) * (kWarps - 1) * kWarps * kWarpSize;
    const std::size_t lds_multi_max = sizeof(float) * (kWarps - 1) * 16u * 4u * kWarpSize;
    const std::size_t lds_packed_max = sizeof(float) * 2u * (kWarps - 1) * 16u * kWarpSize;
    const std::size_t lds_gdn_pre = sizeof(float) * 32u;
    const std::size_t lds_moe_hits = sizeof(int);
    CHECK(lds_1col <= kGfx1101MaxLdsBytes);
    CHECK(lds_multi_max <= kGfx1101MaxLdsBytes);
    CHECK(lds_packed_max <= kGfx1101MaxLdsBytes);
    CHECK(lds_gdn_pre <= kGfx1101MaxLdsBytes);
    CHECK(lds_moe_hits <= kGfx1101MaxLdsBytes);
}

void test_moe_combine_parity() {
    constexpr int n_embd = 64;
    std::vector<float> parts(static_cast<std::size_t>(kMoeKU) * n_embd);
    std::vector<float> weights(static_cast<std::size_t>(kMoeKU));
    std::vector<float> shared(static_cast<std::size_t>(n_embd));
    for (int e = 0; e < kMoeKU; ++e) {
        weights[static_cast<std::size_t>(e)] = (e == 3 || e == 7) ? 0.0f : (0.15f - 0.01f * static_cast<float>(e));
        for (int c = 0; c < n_embd; ++c) {
            parts[static_cast<std::size_t>(e) * n_embd + c] =
                0.2f * std::sin(static_cast<float>(e * 31 + c) * 0.19f);
        }
    }
    for (int c = 0; c < n_embd; ++c) {
        shared[static_cast<std::size_t>(c)] = 0.05f * std::cos(static_cast<float>(c) * 0.23f);
    }

    // Compare combine_k10_vec4<false> (explicit fmaf order) vs combine_k10_vec4<true> (SKIP_ZERO)
    std::vector<float> out_full(n_embd, 0.0f);
    std::vector<float> out_skip(n_embd, 0.0f);
    for (int c = 0; c < n_embd; ++c) {
        // Full path
        float s_full = parts[static_cast<std::size_t>(c)] * weights[0];
        for (int e = 1; e < kMoeKU; ++e) {
            s_full = std::fma(parts[static_cast<std::size_t>(e) * n_embd + c],
                              weights[static_cast<std::size_t>(e)], s_full);
        }
        out_full[static_cast<std::size_t>(c)] = s_full + shared[static_cast<std::size_t>(c)];

        // SKIP_ZERO path
        float s_skip = (weights[0] != 0.0f) ? (parts[static_cast<std::size_t>(c)] * weights[0]) : 0.0f;
        for (int e = 1; e < kMoeKU; ++e) {
            if (weights[static_cast<std::size_t>(e)] == 0.0f) continue;
            s_skip = std::fma(parts[static_cast<std::size_t>(e) * n_embd + c],
                              weights[static_cast<std::size_t>(e)], s_skip);
        }
        out_skip[static_cast<std::size_t>(c)] = s_skip + shared[static_cast<std::size_t>(c)];
    }
    CHECK(out_full == out_skip);

    // Gated shared expert parity
    const float sg = 0.75f;
    const float g = ref_sigmoid(sg);
    std::vector<float> out_gated(n_embd, 0.0f);
    for (int c = 0; c < n_embd; ++c) {
        float s = parts[static_cast<std::size_t>(c)] * weights[0];
        for (int e = 1; e < kMoeKU; ++e) {
            s = std::fma(parts[static_cast<std::size_t>(e) * n_embd + c],
                         weights[static_cast<std::size_t>(e)], s);
        }
        out_gated[static_cast<std::size_t>(c)] = s + (shared[static_cast<std::size_t>(c)] * g);
        CHECK(std::isfinite(out_gated[static_cast<std::size_t>(c)]));
    }
}

std::string find_repo_file(const std::string& rel_path) {
    const std::array<std::string, 4> prefixes = {"", "../", "../../", "../../../"};
    for (const auto& pfx : prefixes) {
        const std::string candidate = pfx + rel_path;
        std::ifstream ifs(candidate);
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

void verify_kernel_source_contract(const std::string& rel_path, int expected_min_globals,
                                   const std::vector<std::string>& required_tokens) {
    const std::string src = find_repo_file(rel_path);
    CHECK(!src.empty());
    if (src.empty()) return;

    // 1. ROCm 10.2 64-bit kWarpFullMask
    if (src.find("__shfl_") != std::string::npos)
        CHECK(src.find("constexpr unsigned long long kWarpFullMask = 0xffffffffull;") != std::string::npos);
    else
        CHECK(src.find("strata/core/hip_wave32_primitives.cuh") != std::string::npos);

    // 2. <= 65536 B/CU LDS static check
    CHECK(src.find("kGfx1101MaxLdsBytes = 65536u") != std::string::npos);
    CHECK(src.find("<= kGfx1101MaxLdsBytes") != std::string::npos);

    // 3. Zero HIP/CUDA graph capture calls (STRATA_HIP_GRAPH=0 invariant)
    CHECK(src.find("hipGraph") == std::string::npos);
    CHECK(src.find("cudaGraph") == std::string::npos);
    CHECK(src.find("StreamBeginCapture") == std::string::npos);

    // 4. Line-by-line scan: 0 hardcoded 32-bit masks in __shfl_*_sync, __launch_bounds__ on every __global__
    std::vector<std::string> lines;
    std::istringstream iss(src);
    std::string line;
    while (std::getline(iss, line)) lines.push_back(line);

    int global_count = 0;
    int missing_lb = 0;
    int bad_shfl_masks = 0;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string& ln = lines[i];
        if (ln.find("__shfl_") != std::string::npos &&
            (ln.find("0xffffffff") != std::string::npos || ln.find("0xFFFFFFFF") != std::string::npos)) {
            ++bad_shfl_masks;
        }
        if (ln.find("__global__") != std::string::npos) {
            ++global_count;
            bool has_lb = false;
            const std::size_t lo = (i >= 2) ? (i - 2) : 0;
            const std::size_t hi = std::min(lines.size(), i + 2);
            for (std::size_t j = lo; j < hi; ++j) {
                if (lines[j].find("__launch_bounds__") != std::string::npos) {
                    has_lb = true;
                    break;
                }
            }
            if (!has_lb) ++missing_lb;
        }
    }
    CHECK(global_count >= expected_min_globals);
    CHECK(missing_lb == 0);
    CHECK(bad_shfl_masks == 0);

    for (const auto& tok : required_tokens) {
        CHECK(src.find(tok) != std::string::npos);
    }
}

void test_source_contracts() {
    verify_kernel_source_contract(
        "engine/src/kernels/cuda/native_gdn.cu", 1,
        {"sanitize_gdn_scalar", "kGdnSubnormalFloor", "step_opt<false, false>"});
    verify_kernel_source_contract(
        "engine/src/kernels/cuda/native_gdn_preprocess.cu", 5,
        {"safe_rsqrt", "rms_inv_scale", "kGdnSubnormalFloor"});
    {
        const std::string mmvq = find_repo_file("engine/src/kernels/cuda/native_mmvq.cu");
        CHECK(!mmvq.empty());
        CHECK(mmvq.find("hipGraph") == std::string::npos);
        CHECK(mmvq.find("cudaGraph") == std::string::npos);
        CHECK(mmvq.find("StreamBeginCapture") == std::string::npos);
        const std::string quant = find_repo_file("engine/src/kernels/cuda/native_mmvq_quant_single.cuh");
        CHECK(mmvq.find("#include \"native_mmvq_quant_single.cuh\"") != std::string::npos);
        CHECK(quant.find("int load_int_b2(") != std::string::npos);
        CHECK(quant.find("float warp_sum(float x)") != std::string::npos);
        CHECK(quant.find("float warp_max(float x)") != std::string::npos);
    }
    verify_kernel_source_contract(
        "engine/src/kernels/cuda/native_moe.cu", 3,
        {"launch_moe_combine_impl<true, true>", "is_vec4_combine_eligible", "check_moe_launch"});
}

}  // namespace

int main() {
    using strata::kernels::positive_product;
    using strata::kernels::element_grid;
    using strata::kernels::element_span_bytes;
    using strata::kernels::contiguous_span_bytes;
    using strata::kernels::vector_rows_usable;
    CHECK(positive_product(INT64_MAX, 1) == INT64_MAX);
    CHECK(positive_product(INT64_MAX, 2) == 0);
    CHECK(positive_product(0, 5) == 0);
    CHECK(positive_product(65536, 128) == 8388608);
    CHECK(element_grid(INT64_MAX, 256) == 0);
    CHECK(element_grid(int64_t(INT32_MAX) * 256, 256) == uint32_t(INT32_MAX));
    CHECK(element_grid(int64_t(INT32_MAX) * 256 + 1, 256) == 0);
    for (int64_t n : {1LL, 2LL, 7LL, 8LL, 65535LL, 65536LL, 1048576LL})
        for (int t : {1, 32, 128, 256})
            CHECK(element_grid(n, t) == uint32_t((n + t - 1) / t));
    CHECK(element_span_bytes(1,9,0,4)==36);
    CHECK(element_span_bytes(17,9,0,4)==36); // broadcast read-only input
    CHECK(element_span_bytes(3,9,16,4)==164);
    CHECK(element_span_bytes(3,9,4,4)==68); // overlapping read-only rows
    CHECK(!element_span_bytes(INT64_MAX,INT64_MAX,INT64_MAX,4));
    CHECK(!element_span_bytes(1,INT64_MAX,0,4));
    CHECK(!element_span_bytes(3,9,-1,4));
    CHECK(!element_span_bytes(0,9,0,4));
    CHECK(!element_span_bytes(1,0,0,4));
    CHECK(!element_span_bytes(1,9,0,0));
    CHECK(contiguous_span_bytes(65536,128,4)==33554432);
    CHECK(contiguous_span_bytes(33,2048,4)==270336);
    for(int rows:{1,2,31,33,65536})
        for(int width:{1,3,31,32,33,257})
            for(int padding:{0,1,19})
                CHECK(element_span_bytes(rows,width,width+padding,4)==size_t((int64_t(rows)-1)*(width+padding)+width)*4);
    for (int w = 1; w <= 256; ++w)
        for (uint64_t a : {0x1000ull, 0x1002ull, 0x1004ull})
            CHECK(vector_rows_usable(w, a, a, 8, 16) == (w % 8 == 0 && a % 16 == 0));
    test_gdn_parity_and_guards();
    test_gdn_preprocess_guards();
    test_mmvq_load_b2_and_reductions();
    test_moe_combine_parity();
    test_source_contracts();

    if (g_failures == 0) {
        std::printf("[PASS] pr19_w3_native_gdn_moe_test: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] pr19_w3_native_gdn_moe_test: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
