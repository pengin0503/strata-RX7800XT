#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Float4 {
    float x, y, z, w;
};

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline Float4 load_f4(const float* p, bool aligned16) noexcept {
    if (aligned16) {
        Float4 v{};
        std::memcpy(&v, p, sizeof(Float4));
        return v;
    }
    return Float4{p[0], p[1], p[2], p[3]};
}

inline void store_f4(float* p, Float4 v, bool aligned16) noexcept {
    if (aligned16) {
        std::memcpy(p, &v, sizeof(Float4));
    } else {
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
        p[3] = v.w;
    }
}

inline int hc_lds_swiz(int idx) noexcept {
    return idx ^ ((idx >> 5) & 7);
}

inline float sigmoidf_ref(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float siluf_ref(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float fmul_rn(float a, float b) noexcept {
    volatile float r = a * b;
    return r;
}

inline float fadd_rn(float a, float b) noexcept {
    volatile float r = a + b;
    return r;
}

inline float rsqrtf_ref(float x) noexcept {
    return 1.0f / std::sqrt(x);
}

inline float det_f32(uint32_t seed) noexcept {
    uint32_t x = seed * 1664525u + 1013904223u;
    x ^= (x >> 16);
    x *= 0x7feb352du;
    x ^= (x >> 15);
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

inline int8_t det_i8(uint32_t seed) noexcept {
    uint32_t x = seed * 2246822519u + 3266489917u;
    x ^= (x >> 13);
    return static_cast<int8_t>(static_cast<int>(x & 0xFFu) - 128);
}

// Exact 5-step Wave32 descending butterfly XOR reduction (16 -> 8 -> 4 -> 2 -> 1).
inline void wave32_reduce_sum_f32(std::array<float, 32>& lanes) noexcept {
    constexpr int kOffsets[5] = {16, 8, 4, 2, 1};
    for (int off : kOffsets) {
        std::array<float, 32> next{};
        for (int l = 0; l < 32; ++l) {
            next[l] = lanes[l] + lanes[l ^ off];
        }
        lanes = next;
    }
}

// Exact Wave32 FWHT-128 (4 values/lane across 32 lanes, normalized by 1/sqrt(128)).
inline void fwht128_warp_ref(std::array<std::array<float, 4>, 32>& v) noexcept {
    // 2 intra-lane butterfly stages (stride 1, 2)
    for (int l = 0; l < 32; ++l) {
        float a0 = v[l][0], a1 = v[l][1], a2 = v[l][2], a3 = v[l][3];
        float b0 = a0 + a1, b1 = a0 - a1;
        float b2 = a2 + a3, b3 = a2 - a3;
        v[l][0] = b0 + b2;
        v[l][1] = b1 + b3;
        v[l][2] = b0 - b2;
        v[l][3] = b1 - b3;
    }
    // 5 inter-lane butterfly stages (XOR 1, 2, 4, 8, 16)
    constexpr int kStages[5] = {1, 2, 4, 8, 16};
    for (int mask : kStages) {
        auto cur = v;
        for (int l = 0; l < 32; ++l) {
            const int p = l ^ mask;
            const bool hi = (l & mask) != 0;
            for (int i = 0; i < 4; ++i) {
                v[l][i] = hi ? (cur[p][i] - cur[l][i]) : (cur[l][i] + cur[p][i]);
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int l = 0; l < 32; ++l) {
        for (int i = 0; i < 4; ++i) {
            v[l][i] *= kInvSqrt128;
        }
    }
}

// Reference 2-pass scalar k_hc_norm_rot
inline void hc_norm_rot_scalar_ref(
    const float* h, const float* w, int D, float eps, float* hn, float* rot) {
    std::array<float, 8> sh{};
    for (int warp = 0; warp < 8; ++warp) {
        std::array<float, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            float ss = 0.0f;
            for (int d = tid; d < D; d += 256) {
                const float v = h[d];
                ss += v * v;
            }
            lanes[lane] = ss;
        }
        wave32_reduce_sum_f32(lanes);
        sh[warp] = lanes[0];
    }
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf_ref(tot / static_cast<float>(D) + eps);

    std::vector<float> tile(2048, 0.0f);
    for (int d = 0; d < D; ++d) {
        const float v = fmul_rn(fmul_rn(h[d], r), fadd_rn(1.0f, w[d]));
        hn[d] = v;
        if (d < 2048) tile[d] = v;
    }
    if (D <= 2048 && (D & 127) == 0) {
        for (int sl = 0; sl < D / 128; ++sl) {
            std::array<std::array<float, 4>, 32> v{};
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) v[lane][i] = tile[off + i];
            }
            fwht128_warp_ref(v);
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) rot[off + i] = v[lane][i];
            }
        }
    }
}

// Optimized single-read register-cached k_hc_norm_rot (D == 2048) + tail-safe fallback
inline void hc_norm_rot_opt(
    const float* h, const float* w, int D, float eps, float* hn, float* rot) {
    std::array<float, 8> sh{};
    std::vector<float> tile(2048, 0.0f);
    const bool rot_vec4 = is_aligned16(rot);

    if (D == 2048) {
        std::array<std::array<float, 8>, 256> hv_all{};
        for (int warp = 0; warp < 8; ++warp) {
            std::array<float, 32> lanes{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = warp * 32 + lane;
                float ss = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    const float v = h[tid + 256 * k];
                    hv_all[tid][k] = v;
                    ss += v * v;
                }
                lanes[lane] = ss;
            }
            wave32_reduce_sum_f32(lanes);
            sh[warp] = lanes[0];
        }
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sh[i];
        const float r = rsqrtf_ref(tot / 2048.0f + eps);
        for (int tid = 0; tid < 256; ++tid) {
            for (int k = 0; k < 8; ++k) {
                const int d = tid + 256 * k;
                const float v = fmul_rn(fmul_rn(hv_all[tid][k], r), fadd_rn(1.0f, w[d]));
                hn[d] = v;
                tile[hc_lds_swiz(d)] = v;
            }
        }
        for (int sl = 0; sl < 16; ++sl) {
            std::array<std::array<float, 4>, 32> v{};
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) v[lane][i] = tile[hc_lds_swiz(off + i)];
            }
            fwht128_warp_ref(v);
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                store_f4(rot + off, Float4{v[lane][0], v[lane][1], v[lane][2], v[lane][3]}, rot_vec4);
            }
        }
        return;
    }

    for (int warp = 0; warp < 8; ++warp) {
        std::array<float, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            float ss = 0.0f;
            for (int d = tid; d < D; d += 256) {
                const float v = h[d];
                ss += v * v;
            }
            lanes[lane] = ss;
        }
        wave32_reduce_sum_f32(lanes);
        sh[warp] = lanes[0];
    }
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf_ref(tot / static_cast<float>(D) + eps);
    for (int d = 0; d < D; ++d) {
        const float v = fmul_rn(fmul_rn(h[d], r), fadd_rn(1.0f, w[d]));
        hn[d] = v;
        if (d < 2048) tile[hc_lds_swiz(d)] = v;
    }
    if (D <= 2048 && (D & 127) == 0) {
        for (int sl = 0; sl < D / 128; ++sl) {
            std::array<std::array<float, 4>, 32> v{};
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) v[lane][i] = tile[hc_lds_swiz(off + i)];
            }
            fwht128_warp_ref(v);
            for (int lane = 0; lane < 32; ++lane) {
                const int off = sl * 128 + lane * 4;
                store_f4(rot + off, Float4{v[lane][0], v[lane][1], v[lane][2], v[lane][3]}, rot_vec4);
            }
        }
    }
}

inline float hc_dot8_s8_vec(uint32_t w0, uint32_t w1, Float4 xa, Float4 xb) noexcept {
    const uint32_t ww[2] = {w0, w1};
    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) {
        s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
    }
    return s;
}

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

}  // namespace

int main() {
    // 1. LDS XOR swizzle bijection and 0/32 bank conflict verification
    for (int sz : {256, 2048}) {
        std::vector<int> seen(static_cast<size_t>(sz), 0);
        for (int i = 0; i < sz; ++i) {
            const int sw = hc_lds_swiz(i);
            CHECK(sw >= 0 && sw < sz, "hc_lds_swiz out of range");
            CHECK(seen[sw] == 0, "hc_lds_swiz not bijective");
            seen[sw] = 1;
        }
    }
    // Check 0/32 bank conflicts on FWHT-128 lane*4+i writes and GEMV lane*8+j reads
    for (int sl = 0; sl < 16; ++sl) {
        for (int i = 0; i < 4; ++i) {
            std::array<int, 32> banks{};
            for (int lane = 0; lane < 32; ++lane) {
                const int bank = hc_lds_swiz(sl * 128 + lane * 4 + i) & 31;
                CHECK(banks[bank] == 0, "FWHT write bank conflict");
                banks[bank] = 1;
            }
        }
    }
    for (int sb = 0; sb < 8; ++sb) {
        for (int j = 0; j < 8; ++j) {
            std::array<int, 32> banks{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 3;
                const int idx0 = g * 64 + (lane & 7) * 8;
                const int bank = hc_lds_swiz(sb * 256 + idx0 + j) & 31;
                CHECK(banks[bank] == 0, "GEMV read bank conflict");
                banks[bank] = 1;
            }
        }
    }
    std::printf("[PASS] 1. hc_lds_swiz bijection & 0/32 LDS bank conflicts verified\n");

    // 2. 0-ULP bit-exact k_hc_norm_rot parity across aligned, unaligned (+1,+2,+3), and odd/standard D
    constexpr float kEps = 1e-6f;
    const std::vector<int> test_Ds = {1, 3, 5, 7, 15, 31, 32, 33, 63, 127, 128, 129, 255, 256, 257, 512, 513, 1024, 2048};
    for (int D : test_Ds) {
        for (int misalign : {0, 1, 2, 3}) {
            alignas(16) std::vector<float> h_buf(static_cast<size_t>(D + 8), 0.0f);
            alignas(16) std::vector<float> w_buf(static_cast<size_t>(D + 8), 0.0f);
            alignas(16) std::vector<float> hn_ref_buf(static_cast<size_t>(D + 8), 0.0f);
            alignas(16) std::vector<float> hn_opt_buf(static_cast<size_t>(D + 8), 0.0f);
            alignas(16) std::vector<float> rot_ref_buf(static_cast<size_t>(D + 8), 0.0f);
            alignas(16) std::vector<float> rot_opt_buf(static_cast<size_t>(D + 8), 0.0f);

            float* h = h_buf.data() + misalign;
            float* w = w_buf.data() + misalign;
            float* hn_ref = hn_ref_buf.data() + misalign;
            float* hn_opt = hn_opt_buf.data() + misalign;
            float* rot_ref = rot_ref_buf.data() + misalign;
            float* rot_opt = rot_opt_buf.data() + misalign;

            for (int d = 0; d < D; ++d) {
                h[d] = det_f32(static_cast<uint32_t>(D * 97 + d + misalign * 13));
                w[d] = det_f32(static_cast<uint32_t>(D * 193 + d + 777));
            }
            hc_norm_rot_scalar_ref(h, w, D, kEps, hn_ref, rot_ref);
            hc_norm_rot_opt(h, w, D, kEps, hn_opt, rot_opt);

            CHECK(std::memcmp(hn_ref, hn_opt, static_cast<size_t>(D) * sizeof(float)) == 0,
                  "hc_norm_rot hn 0-ULP mismatch");
            if (D <= 2048 && (D & 127) == 0) {
                CHECK(std::memcmp(rot_ref, rot_opt, static_cast<size_t>(D) * sizeof(float)) == 0,
                      "hc_norm_rot rot 0-ULP mismatch");
            }
        }
    }
    std::printf("[PASS] 2. k_hc_norm_rot 0-ULP bit-exact parity across %zu sizes x 4 alignments\n", test_Ds.size());

    // 3. 0-ULP bit-exact hc_dot8_s8_vec parity (aligned vs unaligned float4 loads)
    for (int misalign : {0, 1, 2, 3}) {
        std::vector<float> x_buf(16, 0.0f);
        float* xp = x_buf.data() + misalign;
        for (int i = 0; i < 8; ++i) xp[i] = det_f32(5000u + static_cast<uint32_t>(i + misalign * 17));
        int8_t wb[8];
        for (int i = 0; i < 8; ++i) wb[i] = det_i8(8000u + static_cast<uint32_t>(i + misalign * 29));
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, wb, 4);
        std::memcpy(&w1, wb + 4, 4);

        float ref_dot = 0.0f;
        for (int j = 0; j < 8; ++j) ref_dot += static_cast<float>(wb[j]) * xp[j];

        const bool x_vec4 = is_aligned16(xp);
        const float opt_dot = hc_dot8_s8_vec(w0, w1, load_f4(xp, x_vec4), load_f4(xp + 4, x_vec4));
        CHECK(std::bit_cast<uint32_t>(ref_dot) == std::bit_cast<uint32_t>(opt_dot),
              "hc_dot8_s8_vec 0-ULP mismatch");
    }
    std::printf("[PASS] 3. hc_dot8_s8_vec aligned/unaligned 0-ULP parity verified\n");

    // 4. 0-ULP bit-exact hc_up_mix (sigmoid gate + mean over hc=4 branches + repeat/recompute hn + float4 store + fused FWHT-128)
    constexpr int HC = 4;
    constexpr int D_UP = 128;
    constexpr int RANK = 256;
    constexpr float kInvHc = 1.0f / static_cast<float>(HC);

    for (int misalign : {0, 1, 2, 3}) {
        std::vector<float> t_buf(RANK + 8, 0.0f);
        std::vector<float> h_buf(HC * D_UP + 8, 0.0f);
        std::vector<float> w_buf(HC * D_UP + 8, 0.0f);
        std::vector<float> hn_buf(HC * D_UP + 8, 0.0f);
        std::vector<float> rstd_buf(HC, 0.0f);
        std::vector<int8_t> qu(HC * D_UP * RANK);
        std::vector<float> epu(HC * D_UP * 4);

        float* t = t_buf.data() + misalign;
        float* h = h_buf.data() + misalign;
        float* w = w_buf.data() + misalign;
        float* hn = hn_buf.data() + misalign;
        for (int i = 0; i < RANK; ++i) t[i] = det_f32(10000u + static_cast<uint32_t>(i));
        for (int c = 0; c < HC; ++c) {
            rstd_buf[c] = 0.75f + 0.1f * static_cast<float>(c);
            for (int d = 0; d < D_UP; ++d) {
                const int idx = c * D_UP + d;
                h[idx] = det_f32(20000u + static_cast<uint32_t>(idx));
                w[idx] = det_f32(30000u + static_cast<uint32_t>(idx));
                hn[idx] = fmul_rn(fmul_rn(h[idx], rstd_buf[c]), fadd_rn(1.0f, w[idx]));
            }
        }
        for (size_t i = 0; i < qu.size(); ++i) qu[i] = det_i8(40000u + static_cast<uint32_t>(i));
        for (size_t i = 0; i < epu.size(); ++i) epu[i] = 0.01f + 0.02f * std::fabs(det_f32(50000u + static_cast<uint32_t>(i)));

        // Compute trot via hc_trot_fwht (alignment-safe load_f4 + silu(t * inv_hc) + FWHT-128 + swizzle)
        std::array<float, RANK> trot_ref{};
        std::array<float, RANK> trot_opt{};
        const bool t_vec4 = is_aligned16(t);
        for (int warp = 0; warp < 2; ++warp) {
            std::array<std::array<float, 4>, 32> v_ref{};
            std::array<std::array<float, 4>, 32> v_opt{};
            for (int lane = 0; lane < 32; ++lane) {
                const int off = (warp * 32 + lane) * 4;
                v_ref[lane] = {siluf_ref(t[off + 0] * kInvHc), siluf_ref(t[off + 1] * kInvHc),
                               siluf_ref(t[off + 2] * kInvHc), siluf_ref(t[off + 3] * kInvHc)};
                const Float4 tv = load_f4(t + off, t_vec4);
                v_opt[lane] = {siluf_ref(tv.x * kInvHc), siluf_ref(tv.y * kInvHc),
                               siluf_ref(tv.z * kInvHc), siluf_ref(tv.w * kInvHc)};
            }
            fwht128_warp_ref(v_ref);
            fwht128_warp_ref(v_opt);
            for (int lane = 0; lane < 32; ++lane) {
                const int base = warp * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) {
                    trot_ref[base + i] = v_ref[lane][i];
                    trot_opt[hc_lds_swiz(base + i)] = v_opt[lane][i];
                }
            }
        }

        std::vector<float> x_ref_buf(D_UP + 8, 0.0f);
        std::vector<float> x_opt_buf(D_UP + 8, 0.0f);
        std::vector<float> xr_ref_buf(D_UP + 8, 0.0f);
        std::vector<float> xr_opt_buf(D_UP + 8, 0.0f);
        float* x_ref = x_ref_buf.data() + misalign;
        float* x_opt = x_opt_buf.data() + misalign;
        float* xr_ref = xr_ref_buf.data() + misalign;
        float* xr_opt = xr_opt_buf.data() + misalign;

        // Scalar reference up+mix
        for (int d = 0; d < D_UP; ++d) {
            float sum = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const int row = c * D_UP + d;
                std::array<float, 32> lanes{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 3;
                    const int idx0 = g * 64 + (lane & 7) * 8;
                    const float eff = epu[row * 4 + g];
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        s += static_cast<float>(qu[row * 256 + idx0 + j]) * trot_ref[idx0 + j];
                    }
                    lanes[lane] = eff * s;
                }
                wave32_reduce_sum_f32(lanes);
                sum = fadd_rn(sum, fmul_rn(sigmoidf_ref(lanes[0]), hn[row]));
            }
            x_ref[d] = sum / static_cast<float>(HC);
        }

        // Vectorized DPB=4 up+mix with on-the-fly hn recompute + quad-broadcast float4 store
        const bool x_vec4 = is_aligned16(x_opt);
        for (int blk = 0; blk < D_UP / 4; ++blk) {
            float vals[4]{};
            for (int l = 0; l < 4; ++l) {
                const int d = blk * 4 + l;
                float sum = 0.0f;
                for (int c = 0; c < HC; ++c) {
                    const int row = c * D_UP + d;
                    std::array<float, 32> lanes{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 3;
                        const int idx0 = g * 64 + (lane & 7) * 8;
                        const float eff = epu[row * 4 + g];
                        uint32_t w0 = 0, w1 = 0;
                        std::memcpy(&w0, &qu[row * 256 + idx0], 4);
                        std::memcpy(&w1, &qu[row * 256 + idx0 + 4], 4);
                        Float4 xa{trot_opt[hc_lds_swiz(idx0 + 0)], trot_opt[hc_lds_swiz(idx0 + 1)],
                                  trot_opt[hc_lds_swiz(idx0 + 2)], trot_opt[hc_lds_swiz(idx0 + 3)]};
                        Float4 xb{trot_opt[hc_lds_swiz(idx0 + 4)], trot_opt[hc_lds_swiz(idx0 + 5)],
                                  trot_opt[hc_lds_swiz(idx0 + 6)], trot_opt[hc_lds_swiz(idx0 + 7)]};
                        lanes[lane] = eff * hc_dot8_s8_vec(w0, w1, xa, xb);
                    }
                    wave32_reduce_sum_f32(lanes);
                    const float hnv = fmul_rn(fmul_rn(h[row], rstd_buf[c]), fadd_rn(1.0f, w[row]));
                    sum = fadd_rn(sum, fmul_rn(sigmoidf_ref(lanes[0]), hnv));
                }
                vals[l] = sum * kInvHc;
            }
            store_f4(x_opt + blk * 4, Float4{vals[0], vals[1], vals[2], vals[3]}, x_vec4);
        }

        CHECK(std::memcmp(x_ref, x_opt, D_UP * sizeof(float)) == 0,
              "hc_up_mix x 0-ULP mismatch");

        // Verify trailing fused FWHT-128(x -> xr) with alignment-safe store_f4
        std::array<std::array<float, 4>, 32> vf_ref{};
        std::array<std::array<float, 4>, 32> vf_opt{};
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < 4; ++i) {
                vf_ref[lane][i] = x_ref[lane * 4 + i];
                vf_opt[lane][i] = x_opt[lane * 4 + i];
            }
        }
        fwht128_warp_ref(vf_ref);
        fwht128_warp_ref(vf_opt);
        const bool xr_vec4 = is_aligned16(xr_opt);
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < 4; ++i) xr_ref[lane * 4 + i] = vf_ref[lane][i];
            store_f4(xr_opt + lane * 4,
                     Float4{vf_opt[lane][0], vf_opt[lane][1], vf_opt[lane][2], vf_opt[lane][3]},
                     xr_vec4);
        }
        CHECK(std::memcmp(xr_ref, xr_opt, D_UP * sizeof(float)) == 0,
              "hc_up_mix_fwht xr 0-ULP mismatch");
    }
    std::printf("[PASS] 4. hc_up_mix + fused FWHT-128 0-ULP parity verified across all 4 alignments\n");
    std::printf("ALL RX7800XT Q4 HC TESTS PASSED.\n");
    return 0;
}
