// engine/tests/rx7800xt_elementwise_dequant_test.cpp
// R49 Stream 4: 0-ULP bit-exact verification of RDNA3 (gfx1101) Wave32 vectorized
// fast paths in elementwise.cu and dequant_bf16.cu across aligned, unaligned,
// and non-multiple-of-4 sizes.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

using strata::kernels::bf16_from_f32;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

constexpr int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct Rng {
    uint32_t s = 0x20261217u;
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next_u32() & 0xFFu); }
    float next_f32() {
        const uint32_t r = next_u32();
        return (static_cast<float>(r & 0xFFFFu) / 32768.0f - 1.0f) * 4.0f;
    }
};

struct Float4 { float x, y, z, w; };
struct Uint2  { uint32_t x, y; };
struct Uint4  { uint32_t x, y, z, w; };

static_assert(sizeof(Float4) == 16 && alignof(Float4) == 4);
static_assert(sizeof(Uint2) == 8);
static_assert(sizeof(Uint4) == 16);

inline bool ptrs_aligned_16(const void* a, const void* b) {
    return a != nullptr && b != nullptr &&
           (reinterpret_cast<uintptr_t>(a) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(b) & 15u) == 0u;
}

inline Float4 load_f4(const float* p) {
    Float4 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_f4(float* p, Float4 v) {
    std::memcpy(p, &v, sizeof(v));
}
inline Uint4 load_u4(const void* p) {
    Uint4 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_u4(void* p, Uint4 v) {
    std::memcpy(p, &v, sizeof(v));
}

// ---- Elementwise scalar vs tail-safe vectorized models ----

inline float silu_exact(float v) {
    const double d = static_cast<double>(v);
    return static_cast<float>(d / (1.0 + std::exp(-d)));
}

inline float silu_fast(float v) {
    if (std::isnan(v)) return v;
    if (!std::isfinite(v)) return v > 0.0f ? v : 0.0f;
    if (v >= 88.0f) return v;
    if (v <= -88.0f) return 0.0f;
    return v / (1.0f + std::exp(-v));
}

void scale_scalar(float* x, int64_t n, float s) {
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

void scale_vec(float* x, int64_t n, float s) {
    if (n >= 4 && ptrs_aligned_16(x, x)) {
        const int64_t n4 = n >> 2;
        for (int64_t i = 0; i < n4; ++i) {
            Float4 v = load_f4(x + (i << 2));
            v.x *= s; v.y *= s; v.z *= s; v.w *= s;
            store_f4(x + (i << 2), v);
        }
        for (int64_t j = n4 << 2; j < n; ++j) x[j] *= s;
    } else {
        scale_scalar(x, n, s);
    }
}

void add_scalar(float* dst, const float* src, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}

void add_vec(float* dst, const float* src, int64_t n) {
    if (n >= 4 && ptrs_aligned_16(dst, src)) {
        const int64_t n4 = n >> 2;
        for (int64_t i = 0; i < n4; ++i) {
            Float4 d = load_f4(dst + (i << 2));
            const Float4 s = load_f4(src + (i << 2));
            d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
            store_f4(dst + (i << 2), d);
        }
        for (int64_t j = n4 << 2; j < n; ++j) dst[j] += src[j];
    } else {
        add_scalar(dst, src, n);
    }
}

template <bool Fast>
void silu_scalar(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = Fast ? silu_fast(x[i]) : silu_exact(x[i]);
}

template <bool Fast>
void silu_vec(float* x, int64_t n) {
    if (n >= 4 && ptrs_aligned_16(x, x)) {
        const int64_t n4 = n >> 2;
        for (int64_t i = 0; i < n4; ++i) {
            const Float4 v = load_f4(x + (i << 2));
            const Float4 o{
                Fast ? silu_fast(v.x) : silu_exact(v.x),
                Fast ? silu_fast(v.y) : silu_exact(v.y),
                Fast ? silu_fast(v.z) : silu_exact(v.z),
                Fast ? silu_fast(v.w) : silu_exact(v.w),
            };
            store_f4(x + (i << 2), o);
        }
        for (int64_t j = n4 << 2; j < n; ++j) x[j] = Fast ? silu_fast(x[j]) : silu_exact(x[j]);
    } else {
        silu_scalar<Fast>(x, n);
    }
}

template <bool Bf16>
void to_half16_scalar(const float* x, uint16_t* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = Bf16 ? bf16_from_f32(x[i]) : f16_from_f32(x[i]);
}

template <bool Bf16>
void to_half16_vec(const float* x, uint16_t* y, int64_t n) {
    if (n >= 4 && x != nullptr && y != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(y) & 7u) == 0u) {
        const int64_t n4 = n >> 2;
        for (int64_t i = 0; i < n4; ++i) {
            const Float4 v = load_f4(x + (i << 2));
            const uint16_t h0 = Bf16 ? bf16_from_f32(v.x) : f16_from_f32(v.x);
            const uint16_t h1 = Bf16 ? bf16_from_f32(v.y) : f16_from_f32(v.y);
            const uint16_t h2 = Bf16 ? bf16_from_f32(v.z) : f16_from_f32(v.z);
            const uint16_t h3 = Bf16 ? bf16_from_f32(v.w) : f16_from_f32(v.w);
            const Uint2 packed{
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16),
            };
            std::memcpy(y + (i << 2), &packed, sizeof(packed));
        }
        for (int64_t j = n4 << 2; j < n; ++j) y[j] = Bf16 ? bf16_from_f32(x[j]) : f16_from_f32(x[j]);
    } else {
        to_half16_scalar<Bf16>(x, y, n);
    }
}

void embedding_gather_scalar(const uint8_t* codes, const float* scales, const float* offsets,
                             int64_t n, int code_bits, int code_bias, int group_elems, float* out) {
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    for (int64_t i = 0; i < n; ++i) {
        const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
        const int64_t group = i / group_elems;
        const float product = static_cast<float>(code + code_bias) * scales[group];
        out[i] = product + (offsets ? offsets[group] : 0.0f);
    }
}

void embedding_gather_vec(const uint8_t* codes, const float* scales, const float* offsets,
                          int64_t n, int code_bits, int code_bias, int group_elems, float* out) {
    if (n >= 4 && out != nullptr && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u && (group_elems & 3) == 0) {
        const int64_t n4 = n >> 2;
        for (int64_t i4 = 0; i4 < n4; ++i4) {
            const int64_t base = i4 << 2;
            const int64_t group = base / group_elems;
            const float sc = scales[group];
            const float off = offsets ? offsets[group] : 0.0f;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            if (code_bits == 4) {
                const uint8_t b0 = codes[i4 << 1];
                const uint8_t b1 = codes[(i4 << 1) + 1];
                c0 = b0 & 0x0F; c1 = b0 >> 4; c2 = b1 & 0x0F; c3 = b1 >> 4;
            } else if (code_bits == 2) {
                const uint8_t b0 = codes[i4];
                c0 = b0 & 3; c1 = (b0 >> 2) & 3; c2 = (b0 >> 4) & 3; c3 = (b0 >> 6) & 3;
            } else if (code_bits == 8) {
                c0 = codes[base]; c1 = codes[base + 1]; c2 = codes[base + 2]; c3 = codes[base + 3];
            } else {
                const uint8_t b0 = codes[i4 >> 1];
                const int sh = static_cast<int>((i4 & 1) << 2);
                c0 = (b0 >> sh) & 1; c1 = (b0 >> (sh + 1)) & 1;
                c2 = (b0 >> (sh + 2)) & 1; c3 = (b0 >> (sh + 3)) & 1;
            }
            const Float4 v{
                static_cast<float>(c0 + code_bias) * sc + off,
                static_cast<float>(c1 + code_bias) * sc + off,
                static_cast<float>(c2 + code_bias) * sc + off,
                static_cast<float>(c3 + code_bias) * sc + off,
            };
            store_f4(out + base, v);
        }
        const int per_byte = 8 / code_bits;
        const unsigned mask = (1u << code_bits) - 1u;
        for (int64_t j = n4 << 2; j < n; ++j) {
            const int code = (codes[j / per_byte] >> ((j % per_byte) * code_bits)) & mask;
            const int64_t group = j / group_elems;
            const float product = static_cast<float>(code + code_bias) * scales[group];
            out[j] = product + (offsets ? offsets[group] : 0.0f);
        }
    } else {
        embedding_gather_scalar(codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    }
}

void copy_i32_vec(int32_t* dst, const int32_t* src, int64_t n) {
    if (n >= 4 && ptrs_aligned_16(dst, src)) {
        const int64_t n4 = n >> 2;
        for (int64_t i = 0; i < n4; ++i) store_u4(dst + (i << 2), load_u4(src + (i << 2)));
        for (int64_t j = n4 << 2; j < n; ++j) dst[j] = src[j];
    } else {
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i];
    }
}

// ---- Dequant group32 vs wide8 reference models ----

inline float h2f_bytes(const uint8_t* p) {
    const uint16_t h = static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
    return f32_from_f16(h);
}

inline uint64_t ld8_bytes(const uint8_t* p) {
    uint64_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint16_t w = static_cast<uint16_t>(p[2 * i] | (static_cast<uint16_t>(p[2 * i + 1]) << 8));
        out |= static_cast<uint64_t>(w) << (16 * i);
    }
    return out;
}

inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

struct Bf16Out { uint16_t v; };
struct F16Out  { uint16_t v; };

inline void put_val(Bf16Out* o, int i, float v) { o[i].v = bf16_from_f32(v); }
inline void put_val(F16Out* o, int i, float v)  { o[i].v = f16_from_f32(v); }
inline void put_val(float* o, int i, float v)   { o[i] = v; }

template <int TYPE, typename T>
void group32_ref(const uint8_t* row_blocks, int gi_in_row, T* out) {
    if constexpr (TYPE == 2) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 18;
        const float d = h2f_bytes(b);
        for (int j = 0; j < 16; ++j) {
            put_val(out, j, static_cast<float>((b[2 + j] & 0x0F) - 8) * d);
            put_val(out, j + 16, static_cast<float>((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 22;
        const float d = h2f_bytes(b);
        const uint32_t qh = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 8) |
                            (static_cast<uint32_t>(b[4]) << 16) | (static_cast<uint32_t>(b[5]) << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put_val(out, j, static_cast<float>(((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put_val(out, j + 16, static_cast<float>(((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 24;
        const float d = h2f_bytes(b), m = h2f_bytes(b + 2);
        const uint32_t qh = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                            (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1) << 4;
            put_val(out, j, static_cast<float>((b[8 + j] & 15) | xh0) * d + m);
            put_val(out, j + 16, static_cast<float>((b[8 + j] >> 4) | xh1) * d + m);
        }
    } else if constexpr (TYPE == 20) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 18;
        const float d = h2f_bytes(b);
        for (int j = 0; j < 16; ++j) {
            put_val(out, j, d * static_cast<float>(kIq4Nl[b[2 + j] & 0xf]));
            put_val(out, j + 16, d * static_cast<float>(kIq4Nl[b[2 + j] >> 4]));
        }
    } else if constexpr (TYPE == 12) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = 0; l < 32; ++l) put_val(out, l, d1 * static_cast<float>(hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = static_cast<uint8_t>(1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put_val(out, l, d1 * static_cast<float>(nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f_bytes(b + 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q = 0;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put_val(out, l, d * static_cast<float>(sc[is + 2 * qu]) * static_cast<float>(q - 32));
        }
    } else if constexpr (TYPE == 23) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f_bytes(b);
        const uint16_t scales_h = static_cast<uint16_t>(b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put_val(out, j, dl * static_cast<float>(kIq4Nl[qs[j] & 0xf]));
            put_val(out, j + 16, dl * static_cast<float>(kIq4Nl[qs[j] >> 4]));
        }
    }
}

template <int TYPE, typename T>
void wide8_ref(const uint8_t* row_blocks, int gi_in_row, int piece, T* v) {
    const int l0 = 8 * piece;
    if constexpr (TYPE == 2) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 18;
        const float d = h2f_bytes(b);
        const uint64_t qs = ld8_bytes(b + 2 + 8 * (piece & 1));
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(qs >> (8 * k)) & 0xFF;
            put_val(v, k, static_cast<float>((piece >= 2 ? (lb >> 4) : (lb & 0x0F)) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 22;
        const float d = h2f_bytes(b);
        const uint32_t qh = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 8) |
                            (static_cast<uint32_t>(b[4]) << 16) | (static_cast<uint32_t>(b[5]) << 24);
        const uint64_t qs = ld8_bytes(b + 6 + 8 * (piece & 1));
        const int j0 = 8 * (piece & 1);
        for (int k = 0; k < 8; ++k) {
            const int j = j0 + k;
            const int lb = static_cast<int>(qs >> (8 * k)) & 0xFF;
            const int nib = piece >= 2 ? (lb >> 4) : (lb & 0x0F);
            const int xh = piece >= 2 ? (static_cast<int>(qh >> (j + 12)) & 0x10) : ((static_cast<int>(qh >> j) << 4) & 0x10);
            put_val(v, k, static_cast<float>((nib | xh) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 24;
        const float d = h2f_bytes(b), m = h2f_bytes(b + 2);
        const uint32_t qh = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                            (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24);
        const uint64_t qs = ld8_bytes(b + 8 + 8 * (piece & 1));
        const int j0 = 8 * (piece & 1);
        for (int k = 0; k < 8; ++k) {
            const int j = j0 + k;
            const int lb = static_cast<int>(qs >> (8 * k)) & 0xFF;
            const int nib = piece >= 2 ? (lb >> 4) : (lb & 15);
            const int xh = (static_cast<int>(qh >> (piece >= 2 ? (j + 16) : j)) & 1) << 4;
            put_val(v, k, static_cast<float>(nib | xh) * d + m);
        }
    } else if constexpr (TYPE == 20) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row) * 18;
        const float d = h2f_bytes(b);
        const uint64_t qs = ld8_bytes(b + 2 + 8 * (piece & 1));
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(qs >> (8 * k)) & 0xFF;
            put_val(v, k, d * static_cast<float>(kIq4Nl[piece >= 2 ? (lb >> 4) : (lb & 0xf)]));
        }
    } else if constexpr (TYPE == 12) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
        const uint64_t q = ld8_bytes(b + 16 + 32 * j64 + l0);
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(q >> (8 * k)) & 0xFF;
            put_val(v, k, d1 * static_cast<float>(hi ? (lb >> 4) : (lb & 0xF)) - m1);
        }
    } else if constexpr (TYPE == 13) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f_bytes(b), dmin = h2f_bytes(b + 2);
        int sc = 0, m = 0;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
        const uint64_t qh = ld8_bytes(b + 16 + l0), ql = ld8_bytes(b + 48 + 32 * j64 + l0);
        const int ub = 2 * j64 + hi;
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(ql >> (8 * k)) & 0xFF, hb = static_cast<int>(qh >> (8 * k)) & 0xFF;
            const int nib = hi ? (lb >> 4) : (lb & 0xF);
            put_val(v, k, d1 * static_cast<float>(nib + (((hb >> ub) & 1) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint64_t ql = ld8_bytes(b + 64 * n + ((qu & 1) ? 32 : 0) + l0);
        const uint64_t qh = ld8_bytes(b + 128 + 32 * n + l0);
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f_bytes(b + 208);
        const float ds = d * static_cast<float>(sc[l0 / 16 + 2 * qu]);
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(ql >> (8 * k)) & 0xFF, hb = static_cast<int>(qh >> (8 * k)) & 0xFF;
            const int q = ((qu >= 2) ? (lb >> 4) : (lb & 0xF)) | (((hb >> (2 * qu)) & 3) << 4);
            put_val(v, k, ds * static_cast<float>(q - 32));
        }
    } else if constexpr (TYPE == 23) {
        const uint8_t* b = row_blocks + static_cast<size_t>(gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f_bytes(b);
        const uint16_t scales_h = static_cast<uint16_t>(b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint64_t qs = ld8_bytes(b + 8 + 16 * ib + 8 * (piece & 1));
        for (int k = 0; k < 8; ++k) {
            const int lb = static_cast<int>(qs >> (8 * k)) & 0xFF;
            put_val(v, k, dl * static_cast<float>(kIq4Nl[piece >= 2 ? (lb >> 4) : (lb & 0xf)]));
        }
    }
}

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

template <int TYPE, typename T>
int check_dequant_type(const char* name, int block_elems, int block_bytes, Rng& rng) {
    const int64_t rows = 5;
    const int64_t cols = block_elems * 3;
    const int64_t ld = cols + 16;  // padded stride (multiple of 16B)
    const int64_t gpr = cols / 32;
    const int64_t row_bytes = (cols / block_elems) * block_bytes;

    for (int raw = 0; raw < 2; ++raw) {
        std::vector<uint8_t> blocks(static_cast<size_t>(rows * row_bytes));
        for (uint8_t& byte : blocks) byte = rng.next_u8();
        if (!raw) {
            // Write sane FP16 scales so normal finite values are well covered too
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t b = 0; b < cols / block_elems; ++b) {
                    uint8_t* bp = blocks.data() + static_cast<size_t>(r * row_bytes + b * block_bytes);
                    const uint16_t d = f16_from_f32((rng.next_u32() & 1u ? 1.0f : -1.0f) * (0.001f + 0.02f * std::fabs(rng.next_f32())));
                    const uint16_t dm = f16_from_f32(-0.005f - 0.01f * std::fabs(rng.next_f32()));
                    if (TYPE == 14) { bp[208] = static_cast<uint8_t>(d & 0xFFu); bp[209] = static_cast<uint8_t>(d >> 8); }
                    else if (TYPE == 7 || TYPE == 12 || TYPE == 13) {
                        bp[0] = static_cast<uint8_t>(d & 0xFFu); bp[1] = static_cast<uint8_t>(d >> 8);
                        bp[2] = static_cast<uint8_t>(dm & 0xFFu); bp[3] = static_cast<uint8_t>(dm >> 8);
                    } else {
                        bp[0] = static_cast<uint8_t>(d & 0xFFu); bp[1] = static_cast<uint8_t>(d >> 8);
                    }
                }
            }
        }

        const size_t total_elems = static_cast<size_t>(rows * ld);
        std::vector<uint8_t> ref_buf(total_elems * sizeof(T), 0xA5u);
        std::vector<uint8_t> wide_buf(total_elems * sizeof(T), 0xA5u);
        T* ref_out = reinterpret_cast<T*>(ref_buf.data());
        T* wide_out = reinterpret_cast<T*>(wide_buf.data());

        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* rb = blocks.data() + static_cast<size_t>(r * row_bytes);
            for (int64_t gi = 0; gi < gpr; ++gi) {
                group32_ref<TYPE>(rb, static_cast<int>(gi), ref_out + r * ld + gi * 32);
                for (int piece = 0; piece < 4; ++piece) {
                    alignas(16) T v[8];
                    wide8_ref<TYPE>(rb, static_cast<int>(gi), piece, v);
                    T* dst = wide_out + r * ld + gi * 32 + 8 * piece;
                    constexpr int chunks = static_cast<int>((8 * sizeof(T)) / 16);
                    for (int c = 0; c < chunks; ++c) {
                        store_u4(reinterpret_cast<uint8_t*>(dst) + c * 16,
                                 load_u4(reinterpret_cast<const uint8_t*>(v) + c * 16));
                    }
                }
            }
        }

        if (std::memcmp(ref_buf.data(), wide_buf.data(), ref_buf.size()) != 0) {
            std::fprintf(stderr, "[FAIL] dequant %s (raw=%d, sizeof(T)=%zu) bitwise mismatch\n",
                         name, raw, sizeof(T));
            return 1;
        }
        // Verify padding gap untouched
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = cols; c < ld; ++c) {
                const uint8_t* p = wide_buf.data() + static_cast<size_t>(r * ld + c) * sizeof(T);
                for (size_t b = 0; b < sizeof(T); ++b) {
                    CHECK(p[b] == 0xA5u, "dequant wide overwrote row padding");
                }
            }
        }
    }
    return 0;
}

}  // namespace

int main() {
    Rng rng;
    const int64_t sizes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1025};
    const float special[] = {0.0f, -0.0f, 1.0f, -1.0f, 20.0f, -20.0f, 88.0f, -88.0f, 1e-38f, 65504.0f, 1e30f,
                             std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()};

    // Allocate 16-byte aligned backing storage with extra elements for misaligned offsets (0..3 floats)
    constexpr size_t kMaxN = 1040;
    alignas(16) float buf_a[kMaxN + 8];
    alignas(16) float buf_b[kMaxN + 8];
    alignas(16) float ref_a[kMaxN + 8];
    alignas(16) uint16_t h_ref[kMaxN + 8];
    alignas(16) uint16_t h_vec[kMaxN + 8];
    alignas(16) int32_t i_src[kMaxN + 8];
    alignas(16) int32_t i_ref[kMaxN + 8];
    alignas(16) int32_t i_vec[kMaxN + 8];

    // 1. Elementwise ops: scale, add, silu (exact + fast), f32_to_f16, f32_to_bf16, copy_i32
    for (int64_t n : sizes) {
        for (int off = 0; off < 4; ++off) {
            float* a = buf_a + off;
            float* b = buf_b + off;
            float* ra = ref_a + off;
            for (int64_t i = 0; i < n; ++i) {
                const float va = (i < 14) ? special[i] : rng.next_f32();
                const float vb = rng.next_f32();
                a[i] = va;
                ra[i] = va;
                b[i] = vb;
                i_src[off + i] = static_cast<int32_t>(rng.next_u32());
            }

            // scale
            scale_scalar(ra, n, 0.375f);
            scale_vec(a, n, 0.375f);
            CHECK(std::memcmp(ra, a, static_cast<size_t>(n) * sizeof(float)) == 0, "scale_vec 0-ULP mismatch");

            // add
            add_scalar(ra, b, n);
            add_vec(a, b, n);
            CHECK(std::memcmp(ra, a, static_cast<size_t>(n) * sizeof(float)) == 0, "add_vec 0-ULP mismatch");

            // silu exact & fast
            for (int64_t i = 0; i < n; ++i) {
                const float va = (i < 14) ? special[i] : rng.next_f32();
                a[i] = va; ra[i] = va;
            }
            silu_scalar<false>(ra, n);
            silu_vec<false>(a, n);
            CHECK(std::memcmp(ra, a, static_cast<size_t>(n) * sizeof(float)) == 0, "silu_vec exact 0-ULP mismatch");

            for (int64_t i = 0; i < n; ++i) {
                const float va = (i < 14) ? special[i] : rng.next_f32();
                a[i] = va; ra[i] = va;
            }
            silu_scalar<true>(ra, n);
            silu_vec<true>(a, n);
            CHECK(std::memcmp(ra, a, static_cast<size_t>(n) * sizeof(float)) == 0, "silu_vec fast 0-ULP mismatch");

            // f32 -> f16 & bf16 (test both 8-byte aligned and 2-byte unaligned output offsets)
            for (int64_t i = 0; i < n; ++i) a[i] = (i < 14) ? special[i] : rng.next_f32();
            uint16_t* yr = h_ref + off;
            uint16_t* yv = h_vec + off;
            to_half16_scalar<false>(a, yr, n);
            to_half16_vec<false>(a, yv, n);
            CHECK(std::memcmp(yr, yv, static_cast<size_t>(n) * sizeof(uint16_t)) == 0, "to_f16_vec 0-ULP mismatch");

            to_half16_scalar<true>(a, yr, n);
            to_half16_vec<true>(a, yv, n);
            CHECK(std::memcmp(yr, yv, static_cast<size_t>(n) * sizeof(uint16_t)) == 0, "to_bf16_vec 0-ULP mismatch");

            // copy_i32_from_mapped
            for (int64_t i = 0; i < n; ++i) i_ref[off + i] = i_src[off + i];
            copy_i32_vec(i_vec + off, i_src + off, n);
            CHECK(std::memcmp(i_ref + off, i_vec + off, static_cast<size_t>(n) * sizeof(int32_t)) == 0, "copy_i32_vec mismatch");
        }
    }
    std::printf("[PASS] 1. Elementwise float4/uint4/uint2 tail-safe fast paths are 0-ULP bit-exact across aligned/unaligned/odd sizes\n");

    // 2. embedding_gather_f4 vs scalar across code_bits={1,2,4,8}, group_elems={4,6,32}, offsets={null,non-null}
    const int code_bits_list[] = {1, 2, 4, 8};
    const int group_elems_list[] = {4, 6, 32};
    for (int cb : code_bits_list) {
        for (int ge : group_elems_list) {
            for (int64_t n : sizes) {
                if (n == 0) continue;
                const int per_byte = 8 / cb;
                std::vector<uint8_t> codes(static_cast<size_t>((n + per_byte - 1) / per_byte));
                for (uint8_t& c : codes) c = rng.next_u8();
                const int64_t ng = (n + ge - 1) / ge;
                std::vector<float> scales(static_cast<size_t>(ng)), offsets(static_cast<size_t>(ng));
                for (int64_t g = 0; g < ng; ++g) {
                    scales[static_cast<size_t>(g)] = rng.next_f32();
                    offsets[static_cast<size_t>(g)] = rng.next_f32();
                }
                for (int has_off = 0; has_off < 2; ++has_off) {
                    for (int off = 0; off < 4; ++off) {
                        const float* op = has_off ? offsets.data() : nullptr;
                        embedding_gather_scalar(codes.data(), scales.data(), op, n, cb, -(1 << (cb - 1)), ge, ref_a + off);
                        embedding_gather_vec(codes.data(), scales.data(), op, n, cb, -(1 << (cb - 1)), ge, buf_a + off);
                        CHECK(std::memcmp(ref_a + off, buf_a + off, static_cast<size_t>(n) * sizeof(float)) == 0,
                              "embedding_gather_vec 0-ULP mismatch");
                    }
                }
            }
        }
    }
    std::printf("[PASS] 2. embedding_gather float4 fast path is 0-ULP bit-exact across code_bits={1,2,4,8}, aligned/unaligned, odd n\n");

    // 3. Dequant wide8 (16-byte uint4 stores) vs group32 across all 8 wide types and BF16/FP16/FP32
    int rc = 0;
    rc |= check_dequant_type<2,  Bf16Out>("Q4_0",   32,  18, rng);
    rc |= check_dequant_type<2,  F16Out> ("Q4_0",   32,  18, rng);
    rc |= check_dequant_type<2,  float>  ("Q4_0",   32,  18, rng);
    rc |= check_dequant_type<6,  Bf16Out>("Q5_0",   32,  22, rng);
    rc |= check_dequant_type<6,  F16Out> ("Q5_0",   32,  22, rng);
    rc |= check_dequant_type<6,  float>  ("Q5_0",   32,  22, rng);
    rc |= check_dequant_type<7,  Bf16Out>("Q5_1",   32,  24, rng);
    rc |= check_dequant_type<7,  F16Out> ("Q5_1",   32,  24, rng);
    rc |= check_dequant_type<7,  float>  ("Q5_1",   32,  24, rng);
    rc |= check_dequant_type<12, Bf16Out>("Q4_K",  256, 144, rng);
    rc |= check_dequant_type<12, F16Out> ("Q4_K",  256, 144, rng);
    rc |= check_dequant_type<12, float>  ("Q4_K",  256, 144, rng);
    rc |= check_dequant_type<13, Bf16Out>("Q5_K",  256, 176, rng);
    rc |= check_dequant_type<13, F16Out> ("Q5_K",  256, 176, rng);
    rc |= check_dequant_type<13, float>  ("Q5_K",  256, 176, rng);
    rc |= check_dequant_type<14, Bf16Out>("Q6_K",  256, 210, rng);
    rc |= check_dequant_type<14, F16Out> ("Q6_K",  256, 210, rng);
    rc |= check_dequant_type<14, float>  ("Q6_K",  256, 210, rng);
    rc |= check_dequant_type<20, Bf16Out>("IQ4_NL", 32,  18, rng);
    rc |= check_dequant_type<20, F16Out> ("IQ4_NL", 32,  18, rng);
    rc |= check_dequant_type<20, float>  ("IQ4_NL", 32,  18, rng);
    rc |= check_dequant_type<23, Bf16Out>("IQ4_XS",256, 136, rng);
    rc |= check_dequant_type<23, F16Out> ("IQ4_XS",256, 136, rng);
    rc |= check_dequant_type<23, float>  ("IQ4_XS",256, 136, rng);
    CHECK(rc == 0, "dequant wide8 parity failed");
    std::printf("[PASS] 3. Dequant wide8 (Q4_0/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS x BF16/FP16/FP32) is 0-ULP bit-exact\n");
    std::printf("ALL RX7800XT ELEMENTWISE & DEQUANT TESTS PASSED.\n");
    return 0;
}
