#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int S = 128;
constexpr int RG = 4;
constexpr int RPG = S / RG;  // 32
constexpr int kVec4Cols = S / 4;                           // 32
constexpr int kVec4LdsStride = kVec4Cols + 1;              // 33
constexpr int kVec4PlaneStride = RG * kVec4LdsStride + 4;  // 136 (8 mod 32)
constexpr int kSplitCols = 64;
constexpr int kSplitVec4Cols = kSplitCols / 4;             // 16
constexpr int kSplitVec4LdsStride = kSplitVec4Cols;        // 16
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGdnSubnormalFloor = 1.17549435e-38f;

static_assert(kVec4Cols * 4 == S, "S must be a multiple of 4");
static_assert(kVec4Cols * RG == S, "vec4 block must have S threads");
static_assert((kVec4PlaneStride & 31) == 8, "kVec4PlaneStride must be 8 mod 32");
static_assert(kSplitVec4Cols * RG == 64, "split2 vec4 block must have 64 threads");

struct Float4 {
    float x, y, z, w;
};

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

struct SplitMix32 {
    uint32_t state;
    explicit SplitMix32(uint32_t seed) : state(seed) {}
    uint32_t next_u32() {
        uint32_t z = (state += 0x9e3779b9u);
        z = (z ^ (z >> 16)) * 0x85ebca6bu;
        z = (z ^ (z >> 13)) * 0xc2b2ae35u;
        return z ^ (z >> 16);
    }
    float next_f32(float scale = 1.0f) {
        // Uniform in [-scale, +scale]
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 8388608.0f) - 1.0f;
        return u * scale;
    }
};

// Exact software model of GFX11 v_permlanex16_b32(v, v, 0x76543210, 0xfedcba98, false, false)
// followed by 4x v_add_f32 with DPP row_xmask (0x168, 0x164, 0x162, 0x161, bound_ctrl=true, old=0).
std::array<float, 32> model_gfx11_wave32_dpp_sum(const std::array<float, 32>& in, uint32_t exec_mask) {
    std::array<float, 32> v = in;
    // Step 1: permlanex16 swaps lane i with lane (i ^ 16) within the 32-lane wave.
    // Inactive lanes in exec_mask do not update; reads from active/inactive lanes in permlanex16
    // are modeled with full active wave for uniform reductions (exec_mask == 0xffffffffu).
    {
        std::array<float, 32> next = v;
        for (int i = 0; i < 32; ++i) {
            if (((exec_mask >> i) & 1u) == 0u) continue;
            const int src = i ^ 16;
            const float partner = ((exec_mask >> src) & 1u) ? v[src] : 0.0f;
            next[i] = v[i] + partner;
        }
        v = next;
    }
    // Steps 2..5: DPP row_xmask with offset in {8, 4, 2, 1}, bound_ctrl=true, old=0 -> inactive lane reads 0.0f.
    for (int offset : {8, 4, 2, 1}) {
        std::array<float, 32> next = v;
        for (int i = 0; i < 32; ++i) {
            if (((exec_mask >> i) & 1u) == 0u) continue;
            const int src = i ^ offset;
            const float partner = ((exec_mask >> src) & 1u) ? v[src] : 0.0f;
            next[i] = v[i] + partner;
        }
        v = next;
    }
    return v;
}

// Reference 5-step Wave32 __shfl_xor_sync(0xffffffffu, v, o) butterfly reduction (16 -> 8 -> 4 -> 2 -> 1).
std::array<float, 32> model_shfl_xor_wave32_sum(const std::array<float, 32>& in) {
    std::array<float, 32> v = in;
    for (int o = 16; o > 0; o >>= 1) {
        std::array<float, 32> next = v;
        for (int i = 0; i < 32; ++i) {
            next[i] = v[i] + v[i ^ o];
        }
        v = next;
    }
    return v;
}

inline float gdn_rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}

// Reference scalar gdn_step_norm_kernel<SILU> (matches engine/src/kernels/cuda/fused_gdn.cu).
template <bool SILU>
void ref_gdn_step_norm_scalar(std::vector<float>& state,
                              const std::vector<float>& q,
                              const std::vector<float>& k,
                              const std::vector<float>& v,
                              const std::vector<float>& gate,
                              const std::vector<float>& beta,
                              const std::vector<float>& z,
                              const std::vector<float>& gamma,
                              float eps,
                              std::vector<float>& y,
                              int h_k,
                              int h_v) {
    for (int head = 0; head < h_v; ++head) {
        const int qh = head / (h_v / h_k);
        const float* sk = k.data() + static_cast<std::size_t>(qh) * S;
        const float* sq = q.data() + static_cast<std::size_t>(qh) * S;
        const float g_raw = std::exp(gate[head]);
        const float g = std::isfinite(g_raw) ? g_raw : 0.0f;

        float red_kv[RG][S]{};
        float red_o[RG][S]{};

        for (int rg = 0; rg < RG; ++rg) {
            for (int col = 0; col < S; ++col) {
                float kv = 0.0f;
                for (int r = 0; r < RPG; ++r) {
                    const std::size_t sidx = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col;
                    kv = std::fma(state[sidx], sk[rg * RPG + r], kv);
                }
                red_kv[rg][col] = kv;
            }
        }

        for (int rg = 0; rg < RG; ++rg) {
            for (int col = 0; col < S; ++col) {
                const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
                const float delta = (v[static_cast<std::size_t>(head) * S + col] - g * kv_col) * beta[head];
                float o = 0.0f;
                for (int r = 0; r < RPG; ++r) {
                    const std::size_t sidx = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col;
                    const float s_new = std::fma(g, state[sidx], sk[rg * RPG + r] * delta);
                    o = std::fma(s_new, sq[rg * RPG + r], o);
                    state[sidx] = s_new;
                }
                red_o[rg][col] = o;
            }
        }

        std::array<float, S> oc{};
        std::array<float, 4> wsum{};
        for (int w = 0; w < 4; ++w) {
            std::array<float, 32> lane_sq{};
            for (int lane = 0; lane < 32; ++lane) {
                const int col = w * 32 + lane;
                oc[col] = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * gdn_rsqrtf(static_cast<float>(S));
                lane_sq[lane] = oc[col] * oc[col];
            }
            const auto reduced = model_shfl_xor_wave32_sum(lane_sq);
            wsum[w] = reduced[0];
        }

        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = std::fmax(ss / static_cast<float>(S) + eps, kGdnSubnormalFloor);
        const float scale = std::isfinite(denom) ? gdn_rsqrtf(denom) : 0.0f;
        for (int col = 0; col < S; ++col) {
            const std::size_t idx = static_cast<std::size_t>(head) * S + col;
            const float zz = z[idx];
            if constexpr (SILU) {
                y[idx] = oc[col] * scale * gamma[col] * (zz / (1.0f + std::exp(-zz)));
            } else {
                y[idx] = oc[col] * scale * gamma[col] * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
    }
}

// Model of RDNA3 16-byte aligned float4 gdn_step_norm_vec4_kernel<SILU>.
template <bool SILU>
void model_gdn_step_norm_vec4(std::vector<float>& state,
                              const std::vector<float>& q,
                              const std::vector<float>& k,
                              const std::vector<float>& v,
                              const std::vector<float>& gate,
                              const std::vector<float>& beta,
                              const std::vector<float>& z,
                              const std::vector<float>& gamma,
                              float eps,
                              std::vector<float>& y,
                              int h_k,
                              int h_v) {
    for (int head = 0; head < h_v; ++head) {
        const int qh = head / (h_v / h_k);
        const float* sk = k.data() + static_cast<std::size_t>(qh) * S;
        const float* sq = q.data() + static_cast<std::size_t>(qh) * S;
        const float g_raw = std::exp(gate[head]);
        const float g = std::isfinite(g_raw) ? g_raw : 0.0f;

        float red_kv[4][kVec4PlaneStride]{};
        float red_o[4][kVec4PlaneStride]{};

        // Pass 1: float4 loads across 32 rows per row group
        for (int rg = 0; rg < RG; ++rg) {
            for (int col4 = 0; col4 < kVec4Cols; ++col4) {
                float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
                for (int r = 0; r < RPG; ++r) {
                    const std::size_t base = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col4 * 4;
                    const Float4 sv{state[base], state[base + 1], state[base + 2], state[base + 3]};
                    const float kr = sk[rg * RPG + r];
                    kv0 = std::fma(sv.x, kr, kv0);
                    kv1 = std::fma(sv.y, kr, kv1);
                    kv2 = std::fma(sv.z, kr, kv2);
                    kv3 = std::fma(sv.w, kr, kv3);
                }
                red_kv[0][rg * kVec4LdsStride + col4] = kv0;
                red_kv[1][rg * kVec4LdsStride + col4] = kv1;
                red_kv[2][rg * kVec4LdsStride + col4] = kv2;
                red_kv[3][rg * kVec4LdsStride + col4] = kv3;
            }
        }

        // Pass 2: float4 L2/MALL-hot reload, update, float4 store
        for (int rg = 0; rg < RG; ++rg) {
            for (int col4 = 0; col4 < kVec4Cols; ++col4) {
                const float kv_col0 = red_kv[0][0 * kVec4LdsStride + col4] + red_kv[0][1 * kVec4LdsStride + col4] +
                                      red_kv[0][2 * kVec4LdsStride + col4] + red_kv[0][3 * kVec4LdsStride + col4];
                const float kv_col1 = red_kv[1][0 * kVec4LdsStride + col4] + red_kv[1][1 * kVec4LdsStride + col4] +
                                      red_kv[1][2 * kVec4LdsStride + col4] + red_kv[1][3 * kVec4LdsStride + col4];
                const float kv_col2 = red_kv[2][0 * kVec4LdsStride + col4] + red_kv[2][1 * kVec4LdsStride + col4] +
                                      red_kv[2][2 * kVec4LdsStride + col4] + red_kv[2][3 * kVec4LdsStride + col4];
                const float kv_col3 = red_kv[3][0 * kVec4LdsStride + col4] + red_kv[3][1 * kVec4LdsStride + col4] +
                                      red_kv[3][2 * kVec4LdsStride + col4] + red_kv[3][3 * kVec4LdsStride + col4];
                const std::size_t vbase = static_cast<std::size_t>(head) * S + col4 * 4;
                const Float4 vv{v[vbase], v[vbase + 1], v[vbase + 2], v[vbase + 3]};
                const float b = beta[head];
                const float delta0 = (vv.x - g * kv_col0) * b;
                const float delta1 = (vv.y - g * kv_col1) * b;
                const float delta2 = (vv.z - g * kv_col2) * b;
                const float delta3 = (vv.w - g * kv_col3) * b;

                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int r = 0; r < RPG; ++r) {
                    const std::size_t base = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col4 * 4;
                    Float4 sv{state[base], state[base + 1], state[base + 2], state[base + 3]};
                    const float kr = sk[rg * RPG + r];
                    const float qr = sq[rg * RPG + r];
                    sv.x = std::fma(g, sv.x, kr * delta0);
                    sv.y = std::fma(g, sv.y, kr * delta1);
                    sv.z = std::fma(g, sv.z, kr * delta2);
                    sv.w = std::fma(g, sv.w, kr * delta3);
                    o0 = std::fma(sv.x, qr, o0);
                    o1 = std::fma(sv.y, qr, o1);
                    o2 = std::fma(sv.z, qr, o2);
                    o3 = std::fma(sv.w, qr, o3);
                    state[base] = sv.x;
                    state[base + 1] = sv.y;
                    state[base + 2] = sv.z;
                    state[base + 3] = sv.w;
                }
                red_o[0][rg * kVec4LdsStride + col4] = o0;
                red_o[1][rg * kVec4LdsStride + col4] = o1;
                red_o[2][rg * kVec4LdsStride + col4] = o2;
                red_o[3][rg * kVec4LdsStride + col4] = o3;
            }
        }

        // Epilogue: 4 uniform Wave32s using GFX11 DPP + permlanex16 reduction
        std::array<float, S> oc{};
        std::array<float, 4> wsum{};
        for (int w = 0; w < 4; ++w) {
            std::array<float, 32> lane_sq{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w * 32 + lane;
                const int plane = tid & 3;
                const int c4 = tid >> 2;
                oc[tid] = (red_o[plane][0 * kVec4LdsStride + c4] + red_o[plane][1 * kVec4LdsStride + c4] +
                           red_o[plane][2 * kVec4LdsStride + c4] + red_o[plane][3 * kVec4LdsStride + c4]) *
                          gdn_rsqrtf(static_cast<float>(S));
                lane_sq[lane] = oc[tid] * oc[tid];
            }
            const auto reduced = model_gfx11_wave32_dpp_sum(lane_sq, 0xffffffffu);
            wsum[w] = reduced[0];
        }

        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = std::fmax(ss / static_cast<float>(S) + eps, kGdnSubnormalFloor);
        const float scale = std::isfinite(denom) ? gdn_rsqrtf(denom) : 0.0f;
        for (int tid = 0; tid < S; ++tid) {
            const std::size_t idx = static_cast<std::size_t>(head) * S + tid;
            const float zz = z[idx];
            if constexpr (SILU) {
                y[idx] = oc[tid] * scale * gamma[tid] * (zz / (1.0f + std::exp(-zz)));
            } else {
                y[idx] = oc[tid] * scale * gamma[tid] * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
    }
}

// Model of RDNA3 2-block-per-head split2 float4 kernel + gdn_step_out_norm_128_kernel<SILU>.
template <bool SILU>
void model_gdn_step_split2_vec4(std::vector<float>& state,
                                const std::vector<float>& q,
                                const std::vector<float>& k,
                                const std::vector<float>& v,
                                const std::vector<float>& gate,
                                const std::vector<float>& beta,
                                const std::vector<float>& z,
                                const std::vector<float>& gamma,
                                float eps,
                                std::vector<float>& y,
                                int h_k,
                                int h_v) {
    for (int head = 0; head < h_v; ++head) {
        const int qh = head / (h_v / h_k);
        const float* sk = k.data() + static_cast<std::size_t>(qh) * S;
        const float* sq = q.data() + static_cast<std::size_t>(qh) * S;
        const float g_raw = std::exp(gate[head]);
        const float g = std::isfinite(g_raw) ? g_raw : 0.0f;

        for (int by = 0; by < 2; ++by) {
            float red_kv[4][RG][kSplitVec4LdsStride]{};
            float red_o[4][RG][kSplitVec4LdsStride]{};

            for (int rg = 0; rg < RG; ++rg) {
                for (int lc4 = 0; lc4 < kSplitVec4Cols; ++lc4) {
                    const int col4 = by * kSplitVec4Cols + lc4;
                    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
                    for (int r = 0; r < RPG; ++r) {
                        const std::size_t base = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col4 * 4;
                        const Float4 sv{state[base], state[base + 1], state[base + 2], state[base + 3]};
                        const float kr = sk[rg * RPG + r];
                        kv0 = std::fma(sv.x, kr, kv0);
                        kv1 = std::fma(sv.y, kr, kv1);
                        kv2 = std::fma(sv.z, kr, kv2);
                        kv3 = std::fma(sv.w, kr, kv3);
                    }
                    red_kv[0][rg][lc4] = kv0;
                    red_kv[1][rg][lc4] = kv1;
                    red_kv[2][rg][lc4] = kv2;
                    red_kv[3][rg][lc4] = kv3;
                }
            }

            for (int rg = 0; rg < RG; ++rg) {
                for (int lc4 = 0; lc4 < kSplitVec4Cols; ++lc4) {
                    const int col4 = by * kSplitVec4Cols + lc4;
                    const float kv_col0 = red_kv[0][0][lc4] + red_kv[0][1][lc4] + red_kv[0][2][lc4] + red_kv[0][3][lc4];
                    const float kv_col1 = red_kv[1][0][lc4] + red_kv[1][1][lc4] + red_kv[1][2][lc4] + red_kv[1][3][lc4];
                    const float kv_col2 = red_kv[2][0][lc4] + red_kv[2][1][lc4] + red_kv[2][2][lc4] + red_kv[2][3][lc4];
                    const float kv_col3 = red_kv[3][0][lc4] + red_kv[3][1][lc4] + red_kv[3][2][lc4] + red_kv[3][3][lc4];
                    const std::size_t vbase = static_cast<std::size_t>(head) * S + col4 * 4;
                    const Float4 vv{v[vbase], v[vbase + 1], v[vbase + 2], v[vbase + 3]};
                    const float b = beta[head];
                    const float delta0 = (vv.x - g * kv_col0) * b;
                    const float delta1 = (vv.y - g * kv_col1) * b;
                    const float delta2 = (vv.z - g * kv_col2) * b;
                    const float delta3 = (vv.w - g * kv_col3) * b;

                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    for (int r = 0; r < RPG; ++r) {
                        const std::size_t base = (static_cast<std::size_t>(rg * RPG + r) * h_v + head) * S + col4 * 4;
                        Float4 sv{state[base], state[base + 1], state[base + 2], state[base + 3]};
                        const float kr = sk[rg * RPG + r];
                        const float qr = sq[rg * RPG + r];
                        sv.x = std::fma(g, sv.x, kr * delta0);
                        sv.y = std::fma(g, sv.y, kr * delta1);
                        sv.z = std::fma(g, sv.z, kr * delta2);
                        sv.w = std::fma(g, sv.w, kr * delta3);
                        o0 = std::fma(sv.x, qr, o0);
                        o1 = std::fma(sv.y, qr, o1);
                        o2 = std::fma(sv.z, qr, o2);
                        o3 = std::fma(sv.w, qr, o3);
                        state[base] = sv.x;
                        state[base + 1] = sv.y;
                        state[base + 2] = sv.z;
                        state[base + 3] = sv.w;
                    }
                    red_o[0][rg][lc4] = o0;
                    red_o[1][rg][lc4] = o1;
                    red_o[2][rg][lc4] = o2;
                    red_o[3][rg][lc4] = o3;
                }
            }

            const float inv_sqrt_s = gdn_rsqrtf(static_cast<float>(S));
            for (int lc4 = 0; lc4 < kSplitVec4Cols; ++lc4) {
                const int col4 = by * kSplitVec4Cols + lc4;
                const std::size_t ybase = static_cast<std::size_t>(head) * S + col4 * 4;
                y[ybase]     = (red_o[0][0][lc4] + red_o[0][1][lc4] + red_o[0][2][lc4] + red_o[0][3][lc4]) * inv_sqrt_s;
                y[ybase + 1] = (red_o[1][0][lc4] + red_o[1][1][lc4] + red_o[1][2][lc4] + red_o[1][3][lc4]) * inv_sqrt_s;
                y[ybase + 2] = (red_o[2][0][lc4] + red_o[2][1][lc4] + red_o[2][2][lc4] + red_o[2][3][lc4]) * inv_sqrt_s;
                y[ybase + 3] = (red_o[3][0][lc4] + red_o[3][1][lc4] + red_o[3][2][lc4] + red_o[3][3][lc4]) * inv_sqrt_s;
            }
        }

        // gdn_step_out_norm_128_kernel<SILU>
        std::array<float, 4> wsum{};
        for (int w = 0; w < 4; ++w) {
            std::array<float, 32> lane_sq{};
            for (int lane = 0; lane < 32; ++lane) {
                const float oc = y[static_cast<std::size_t>(head) * S + w * 32 + lane];
                lane_sq[lane] = oc * oc;
            }
            const auto reduced = model_gfx11_wave32_dpp_sum(lane_sq, 0xffffffffu);
            wsum[w] = reduced[0];
        }
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = std::fmax(ss / static_cast<float>(S) + eps, kGdnSubnormalFloor);
        const float scale = std::isfinite(denom) ? gdn_rsqrtf(denom) : 0.0f;
        for (int col = 0; col < S; ++col) {
            const std::size_t idx = static_cast<std::size_t>(head) * S + col;
            const float oc = y[idx];
            const float zz = z[idx];
            if constexpr (SILU) {
                y[idx] = oc * scale * gamma[col] * (zz / (1.0f + std::exp(-zz)));
            } else {
                y[idx] = oc * scale * gamma[col] * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
    }
}

bool select_vec4_path(std::uintptr_t state_addr,
                      std::uintptr_t q_addr,
                      std::uintptr_t k_addr,
                      std::uintptr_t v_addr,
                      std::uintptr_t y_addr,
                      bool env_vec4) {
    const std::uintptr_t mask = state_addr | q_addr | k_addr | v_addr | y_addr;
    return env_vec4 && ((mask & 15u) == 0u);
}

}  // namespace

int main() {
    // 1. Verify 0-ULP bit-exact equivalence of 5-step GFX11 Wave32 DPP+permlanex16 reduction vs __shfl_xor_sync.
    {
        SplitMix32 rng(0x20261217u);
        for (int trial = 0; trial < 2048; ++trial) {
            std::array<float, 32> in{};
            for (int lane = 0; lane < 32; ++lane) {
                if (trial == 0) {
                    in[lane] = 0.0f;
                } else if (trial == 1) {
                    in[lane] = (lane & 1) ? -kGdnSubnormalFloor : kGdnSubnormalFloor;
                } else {
                    const float mag = (trial % 5 == 0) ? 1e-4f : ((trial % 5 == 1) ? 1e2f : 1.0f);
                    in[lane] = rng.next_f32(mag);
                }
            }
            const auto dpp = model_gfx11_wave32_dpp_sum(in, 0xffffffffu);
            const auto shfl = model_shfl_xor_wave32_sum(in);
            for (int lane = 0; lane < 32; ++lane) {
                CHECK(std::bit_cast<uint32_t>(dpp[lane]) == std::bit_cast<uint32_t>(shfl[lane]),
                      "Wave32 DPP+permlanex16 sum must be 0-ULP bit-identical to __shfl_xor_sync");
            }
        }

        // Verify bound_ctrl=true, old=0 behavior for partial exec mask (inactive lanes contribute 0.0f, never double).
        std::array<float, 32> ones{};
        ones.fill(1.0f);
        const auto half = model_gfx11_wave32_dpp_sum(ones, 0x0000ffffu);
        for (int lane = 0; lane < 16; ++lane) {
            CHECK(std::bit_cast<uint32_t>(half[lane]) == std::bit_cast<uint32_t>(16.0f),
                  "Partial-wave bound_ctrl=true old=0 reduction must sum only active lanes");
        }
        std::printf("[PASS] 1. 5-step Wave32 DPP+permlanex16 reduction: 0-ULP bit-exact across 2048 trials + partial mask\n");
    }

    // 2. Verify 0/32 LDS bank conflicts and 64 KiB LDS budget for vec4 and split2_vec4 kernels.
    {
        constexpr std::size_t vec4_lds_bytes =
            (2u * S + 4u * kVec4PlaneStride * 2u + (S / 32u)) * sizeof(float);
        static_assert(vec4_lds_bytes <= kGfx1101MaxLdsBytes, "vec4 LDS exceeds 64 KiB");

        // Row-group write/read phase: col4 = 0..31 within each (plane, rg)
        for (int plane = 0; plane < 4; ++plane) {
            for (int rg = 0; rg < RG; ++rg) {
                std::array<int, 32> bank_hits{};
                for (int col4 = 0; col4 < 32; ++col4) {
                    const int bank = (plane * kVec4PlaneStride + rg * kVec4LdsStride + col4) & 31;
                    CHECK(bank_hits[bank] == 0, "vec4 row-group LDS bank conflict");
                    bank_hits[bank] = 1;
                }
            }
        }
        // Epilogue phase: tid = 0..127 (4 Wave32s), plane = tid & 3, c4 = tid >> 2
        for (int w = 0; w < 4; ++w) {
            for (int rg = 0; rg < RG; ++rg) {
                std::array<int, 32> bank_hits{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = w * 32 + lane;
                    const int plane = tid & 3;
                    const int c4 = tid >> 2;
                    const int bank = (plane * kVec4PlaneStride + rg * kVec4LdsStride + c4) & 31;
                    CHECK(bank_hits[bank] == 0, "vec4 epilogue LDS bank conflict");
                    bank_hits[bank] = 1;
                }
            }
        }

        // split2_vec4 write phase: Wave32 #0 has rg=0 (lanes 0..15) and rg=1 (lanes 16..31)
        constexpr std::size_t split2_vec4_lds_bytes =
            (2u * S + 4u * RG * kSplitVec4LdsStride * 2u) * sizeof(float);
        static_assert(split2_vec4_lds_bytes <= kGfx1101MaxLdsBytes, "split2_vec4 LDS exceeds 64 KiB");
        for (int plane = 0; plane < 4; ++plane) {
            for (int wave = 0; wave < 2; ++wave) {
                std::array<int, 32> bank_hits{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int rg = wave * 2 + (lane / kSplitVec4Cols);
                    const int lc4 = lane % kSplitVec4Cols;
                    const int bank = ((plane * RG + rg) * kSplitVec4LdsStride + lc4) & 31;
                    CHECK(bank_hits[bank] == 0, "split2_vec4 write LDS bank conflict");
                    bank_hits[bank] = 1;
                }
            }
        }
        std::printf("[PASS] 2. LDS layout verified: 0/32 bank conflicts (vec4=%zu B, split2_vec4=%zu B <= 65536 B)\n",
                    vec4_lds_bytes, split2_vec4_lds_bytes);
    }

    // 3. Verify 0-ULP bit-exact equivalence of vec4 and split2_vec4 vs scalar reference (SILU=false & SILU=true).
    {
        SplitMix32 rng(0x51a7a049u);
        const struct Case {
            int h_k;
            int h_v;
            int steps;
            float eps;
        } cases[] = {
            {16, 32, 2, 1e-6f},  // Qwen4-35B-A3B geometry
            {4, 8, 3, 1e-5f},    // Multi-step recurrence
            {2, 4, 1, 0.0f},     // Zero-eps subnormal floor boundary
        };

        for (const auto& tc : cases) {
            const std::size_t state_n = static_cast<std::size_t>(S) * tc.h_v * S;
            std::vector<float> state_init(state_n);
            std::vector<float> q(static_cast<std::size_t>(tc.h_k) * S);
            std::vector<float> k(static_cast<std::size_t>(tc.h_k) * S);
            std::vector<float> v(static_cast<std::size_t>(tc.h_v) * S);
            std::vector<float> gate(tc.h_v);
            std::vector<float> beta(tc.h_v);
            std::vector<float> z(static_cast<std::size_t>(tc.h_v) * S);
            std::vector<float> gamma(S);

            for (auto& x : state_init) x = rng.next_f32(0.5f);
            for (auto& x : q) x = rng.next_f32(0.25f);
            for (auto& x : k) x = rng.next_f32(0.25f);
            for (auto& x : v) x = rng.next_f32(0.5f);
            for (auto& x : gate) x = rng.next_f32(1.5f) - 1.5f;
            for (auto& x : beta) x = 0.5f + rng.next_f32(0.45f);
            for (auto& x : z) x = rng.next_f32(2.0f);
            for (auto& x : gamma) x = 1.0f + rng.next_f32(0.25f);

            // Inject overflow-gate and zero-input edge cases on the zero-eps case
            if (tc.eps == 0.0f) {
                gate[0] = 1000.0f;  // expf(1000.0f) == +inf -> g clamped to 0.0f
                std::fill(state_init.begin(), state_init.begin() + S * S, 0.0f);
            }

            // Test SILU = false (sigmoid)
            {
                auto s_ref = state_init;
                auto s_v4 = state_init;
                auto s_sp4 = state_init;
                std::vector<float> y_ref(static_cast<std::size_t>(tc.h_v) * S, 0.0f);
                std::vector<float> y_v4(y_ref.size(), 0.0f);
                std::vector<float> y_sp4(y_ref.size(), 0.0f);

                for (int step = 0; step < tc.steps; ++step) {
                    ref_gdn_step_norm_scalar<false>(s_ref, q, k, v, gate, beta, z, gamma, tc.eps, y_ref, tc.h_k, tc.h_v);
                    model_gdn_step_norm_vec4<false>(s_v4, q, k, v, gate, beta, z, gamma, tc.eps, y_v4, tc.h_k, tc.h_v);
                    model_gdn_step_split2_vec4<false>(s_sp4, q, k, v, gate, beta, z, gamma, tc.eps, y_sp4, tc.h_k, tc.h_v);

                    CHECK(std::memcmp(s_ref.data(), s_v4.data(), s_ref.size() * sizeof(float)) == 0,
                          "SILU=false vec4 state mismatch");
                    CHECK(std::memcmp(y_ref.data(), y_v4.data(), y_ref.size() * sizeof(float)) == 0,
                          "SILU=false vec4 output y mismatch");
                    CHECK(std::memcmp(s_ref.data(), s_sp4.data(), s_ref.size() * sizeof(float)) == 0,
                          "SILU=false split2_vec4 state mismatch");
                    CHECK(std::memcmp(y_ref.data(), y_sp4.data(), y_ref.size() * sizeof(float)) == 0,
                          "SILU=false split2_vec4 output y mismatch");
                }
            }

            // Test SILU = true (Qwen4 / Qwen3.6 SiLU gate)
            {
                auto s_ref = state_init;
                auto s_v4 = state_init;
                auto s_sp4 = state_init;
                std::vector<float> y_ref(static_cast<std::size_t>(tc.h_v) * S, 0.0f);
                std::vector<float> y_v4(y_ref.size(), 0.0f);
                std::vector<float> y_sp4(y_ref.size(), 0.0f);

                for (int step = 0; step < tc.steps; ++step) {
                    ref_gdn_step_norm_scalar<true>(s_ref, q, k, v, gate, beta, z, gamma, tc.eps, y_ref, tc.h_k, tc.h_v);
                    model_gdn_step_norm_vec4<true>(s_v4, q, k, v, gate, beta, z, gamma, tc.eps, y_v4, tc.h_k, tc.h_v);
                    model_gdn_step_split2_vec4<true>(s_sp4, q, k, v, gate, beta, z, gamma, tc.eps, y_sp4, tc.h_k, tc.h_v);

                    CHECK(std::memcmp(s_ref.data(), s_v4.data(), s_ref.size() * sizeof(float)) == 0,
                          "SILU=true vec4 state mismatch");
                    CHECK(std::memcmp(y_ref.data(), y_v4.data(), y_ref.size() * sizeof(float)) == 0,
                          "SILU=true vec4 output y mismatch");
                    CHECK(std::memcmp(s_ref.data(), s_sp4.data(), s_ref.size() * sizeof(float)) == 0,
                          "SILU=true split2_vec4 state mismatch");
                    CHECK(std::memcmp(y_ref.data(), y_sp4.data(), y_ref.size() * sizeof(float)) == 0,
                          "SILU=true split2_vec4 output y mismatch");
                }
                for (float val : y_v4) {
                    CHECK(std::isfinite(val), "output y must remain finite");
                }
            }
        }
        std::printf("[PASS] 3. Vectorized float4 (vec4 & split2_vec4) GDN state update & norm: 0-ULP bit-exact (memcmp == 0)\n");
    }

    // 4. Verify 16-byte alignment guard & safe fallback behavior.
    {
        CHECK(select_vec4_path(0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, true),
              "16B aligned pointers with env=1 must enable vec4");
        CHECK(!select_vec4_path(0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, false),
              "env=0 must disable vec4");
        CHECK(!select_vec4_path(0x1008u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, true),
              "8B-only aligned state must safely fall back");
        CHECK(!select_vec4_path(0x1000u, 0x2004u, 0x3000u, 0x4000u, 0x5000u, true),
              "4B-only aligned q must safely fall back");
        CHECK(!select_vec4_path(0x1000u, 0x2000u, 0x300cu, 0x4000u, 0x5000u, true),
              "unaligned k must safely fall back");
        CHECK(!select_vec4_path(0x1000u, 0x2000u, 0x3000u, 0x4008u, 0x5000u, true),
              "unaligned v must safely fall back");
        CHECK(!select_vec4_path(0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5004u, true),
              "unaligned y must safely fall back");
        std::printf("[PASS] 4. 16-byte alignment guard & safe fallback verified\n");
    }

    std::printf("ALL RX7800XT FUSED GDN TESTS PASSED.\n");
    return 0;
}
