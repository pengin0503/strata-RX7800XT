// src/kernels/cpu/hadamard.cpp - see include/strata/kernels/cpu/hadamard.hpp.
#include "strata/kernels/cpu/hadamard.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#if defined(__AVX512F__) || defined(__AVX2__) || \
    ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
#include <immintrin.h>
#endif

namespace strata::kernels::cpu {
namespace {

HadamardSpec g_spec;

// Scalar normalized fast Walsh-Hadamard transform (Sylvester order: (-1)^popcount(r & c) / sqrt(block)).
inline void fwht_butterfly_block_scalar(float* v, int block, float scale, const float* signs) {
    if (signs) {
        for (int i = 0; i < block; ++i) v[i] *= signs[i];
    }
    for (int len = 1; len < block; len <<= 1) {
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            for (int j = 0; j < len; ++j) {
                const float x0 = a[j], x1 = b[j];
                a[j] = x0 + x1;
                b[j] = x0 - x1;
            }
        }
    }
    for (int i = 0; i < block; ++i) v[i] *= scale;
}

#if defined(__AVX512F__) || \
    (!defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
// GCC <= 12 <avx512fintrin.h> implements _mm512_undefined_* as `__Y = __Y`, triggering -W(maybe-)uninitialized.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#if !defined(__AVX512F__)
__attribute__((target("avx512f")))
#endif
static void fwht_butterfly_block_avx512(float* v, int block, float scale, const float* signs) {
    if (block < 16) {
        fwht_butterfly_block_scalar(v, block, scale, signs);
        return;
    }
    const __m512 vscale = _mm512_set1_ps(scale);
    // Stages len = 1, 2, 4, 8 in-register per 16-float chunk (fuses optional signs multiply into first load).
    for (int i = 0; i < block; i += 16) {
        __m512 x = _mm512_loadu_ps(v + i);
        if (signs) x = _mm512_mul_ps(x, _mm512_loadu_ps(signs + i));
        __m512 sw = _mm512_permute_ps(x, 0xB1);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw), 0xAAAAu, sw, x);
        sw = _mm512_permute_ps(x, 0x4E);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw), 0xCCCCu, sw, x);
        sw = _mm512_shuffle_f32x4(x, x, 0xB1);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw), 0xF0F0u, sw, x);
        sw = _mm512_shuffle_f32x4(x, x, 0x4E);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw), 0xFF00u, sw, x);
        if (block == 16) x = _mm512_mul_ps(x, vscale);
        _mm512_storeu_ps(v + i, x);
    }
    for (int len = 16; len < block; len <<= 1) {
        const bool last = (len << 1) == block;
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            for (int j = 0; j < len; j += 16) {
                const __m512 x0 = _mm512_loadu_ps(a + j);
                const __m512 x1 = _mm512_loadu_ps(b + j);
                __m512 s = _mm512_add_ps(x0, x1);
                __m512 d = _mm512_sub_ps(x0, x1);
                if (last) {
                    s = _mm512_mul_ps(s, vscale);
                    d = _mm512_mul_ps(d, vscale);
                }
                _mm512_storeu_ps(a + j, s);
                _mm512_storeu_ps(b + j, d);
            }
        }
    }
}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif
#endif

#if (defined(__AVX2__) && !defined(__AVX512F__)) || \
    (!defined(__AVX512F__) && !defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)) && \
     (defined(__x86_64__) || defined(_M_X64)))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
static void fwht_butterfly_block_avx2(float* v, int block, float scale, const float* signs) {
    if (block < 8) {
        fwht_butterfly_block_scalar(v, block, scale, signs);
        return;
    }
    const __m256 vscale = _mm256_set1_ps(scale);
    // Stages len = 1, 2, 4 in-register per 8-float chunk (fuses optional signs multiply into first load).
    for (int i = 0; i < block; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        if (signs) x = _mm256_mul_ps(x, _mm256_loadu_ps(signs + i));
        __m256 sw = _mm256_permute_ps(x, 0xB1);
        x = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xAA);
        sw = _mm256_permute_ps(x, 0x4E);
        x = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xCC);
        sw = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_blend_ps(_mm256_add_ps(x, sw), _mm256_sub_ps(sw, x), 0xF0);
        if (block == 8) x = _mm256_mul_ps(x, vscale);
        _mm256_storeu_ps(v + i, x);
    }
    for (int len = 8; len < block; len <<= 1) {
        const bool last = (len << 1) == block;
        for (int i = 0; i < block; i += len << 1) {
            float* a = v + i;
            float* b = a + len;
            for (int j = 0; j < len; j += 8) {
                const __m256 x0 = _mm256_loadu_ps(a + j);
                const __m256 x1 = _mm256_loadu_ps(b + j);
                __m256 s = _mm256_add_ps(x0, x1);
                __m256 d = _mm256_sub_ps(x0, x1);
                if (last) {
                    s = _mm256_mul_ps(s, vscale);
                    d = _mm256_mul_ps(d, vscale);
                }
                _mm256_storeu_ps(a + j, s);
                _mm256_storeu_ps(b + j, d);
            }
        }
    }
}
#endif

// In-place normalized fast Walsh-Hadamard transform (Sylvester order: (-1)^popcount(r & c) / sqrt(block)).
// Bit-exact across Zen 5 AVX-512F, AVX2, and scalar paths (exact add/sub/mul, no FMA).
inline void fwht_butterfly_block(float* v, int block, float scale, const float* signs) {
#if defined(__AVX512F__)
    fwht_butterfly_block_avx512(v, block, scale, signs);
#elif defined(__AVX2__)
    fwht_butterfly_block_avx2(v, block, scale, signs);
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    static const int isa = [] {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (isa == 2) {
        fwht_butterfly_block_avx512(v, block, scale, signs);
        return;
    }
    if (isa == 1) {
        fwht_butterfly_block_avx2(v, block, scale, signs);
        return;
    }
    fwht_butterfly_block_scalar(v, block, scale, signs);
#else
    fwht_butterfly_block_scalar(v, block, scale, signs);
#endif
}

}  // namespace

const HadamardSpec& hadamard_spec() { return g_spec; }
void hadamard_set(HadamardSpec h) { g_spec = std::move(h); }

const float* hadamard_signs(int width) {
    const auto it = g_spec.signs.find(width);
    return it == g_spec.signs.end() ? nullptr : it->second.data();
}

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err) {
    if (n_layers < 0) { err = path + ": negative layer count"; return false; }
    std::ifstream in(path);
    if (!in) { err = "cannot read " + path; return false; }
    h = HadamardSpec{};
    h.roles.assign((size_t) n_layers, 0);
    std::vector<uint8_t> seen((size_t) n_layers, 0);
    std::string line;
    bool versioned = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char tag[] = "# strata hadamard v";
            if (line.compare(0, sizeof tag - 1, tag) == 0) {
                if (std::atoi(line.c_str() + sizeof tag - 1) != 1) {
                    err = path + ": an unknown hadamard.txt version (this engine reads v1)";
                    return false;
                }
                versioned = true;
            }
            continue;
        }
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "block") {
            long long b = 0;
            if (!(ss >> b) || b < 2 || b > 4096 || (b & (b - 1)) != 0 || h.block) {
                err = path + ": a bad or repeated block line: " + line;
                return false;
            }
            h.block = (int) b;
        } else if (key == "signs") {
            long long w = 0;
            if (!(ss >> w) || w <= 0 || w > (1 << 20) || h.signs.count((int) w)) {
                err = path + ": a bad or repeated signs line";
                return false;
            }
            std::vector<float> v((size_t) w);
            for (auto& x : v) {
                int s = 0;
                if (!(ss >> s) || (s != 1 && s != -1)) { err = path + ": sign values must be +1 or -1"; return false; }
                x = (float) s;
            }
            std::string extra;
            if (ss >> extra) { err = path + ": a signs line longer than its width"; return false; }
            h.signs.emplace((int) w, std::move(v));
        } else if (key == "layer") {
            long long l = -1;
            int g = -1, u = -1, d = -1;
            if (!(ss >> l >> g >> u >> d) || l < 0 || l >= n_layers || ((g | u | d) & ~1) || seen[(size_t) l]) {
                err = path + ": a bad or repeated layer line: " + line;
                return false;
            }
            if (g != u) {   // gate and up read one activation: a transform for one of them only is not runnable
                err = path + ": layer " + std::to_string(l) + " folds only one of gate/up";
                return false;
            }
            seen[(size_t) l] = 1;
            h.roles[(size_t) l] = (uint8_t) (g | (u << 1) | (d << 2));
        } else {
            err = path + ": an unknown line: " + line;
            return false;
        }
    }
    if (!versioned || h.block == 0) { err = path + ": no version header or no block line"; return false; }
    for (const auto& [w, v] : h.signs) {
        (void) v;
        if (w % h.block) { err = path + ": sign width " + std::to_string(w) + " is not whole blocks"; return false; }
    }
    return true;
}

void hadamard_rotate(float* x, int n, int block, const float* signs) {
    if (!x || n <= 0 || block <= 0 || (block & (block - 1)) != 0 || (n % block) != 0) return;
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) fwht_butterfly_block(x + b0, block, scale, signs ? signs + b0 : nullptr);
}

}  // namespace strata::kernels::cpu
