// engine/include/strata/kernels/lm_head_lora.hpp
// PR #14 Package F2: Lightweight Rank-R LM-Head (output.weight) LoRA Path (C++17 Header-Only)
// Target: Qwen4-35B-A3B (`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`, rank=29, 13.85 MiB FP16)
//         on single stock-clocked AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM) + CPU reference.
//
// Design:
//   - Strictly opt-in (default OFF):
//       STRATA_LM_HEAD_LORA_PATH=<path.lhl>   (empty / unset => disabled, bit-exact ΔKLD=0)
//       STRATA_LM_HEAD_LORA_SCALE=1.0         (float multiplier, default 1.0)
//   - Zero `ink_*` modifications.
//   - Shareable with MTP heads via `output.weight`: `LmHeadLora` is read-only after load and
//     operates directly on any hidden vector `h[n_embd]` -> `logits[n_vocab]` (single-token
//     decode or multi-token MTP batch).
//   - Compact `.lhl` binary format (little-endian, 28-byte header + contiguous A, B):
//       char     magic[4]  = "LHLR"
//       uint32_t version   = 1
//       uint32_t rank      = R
//       uint32_t n_embd    = D
//       uint32_t n_vocab   = V
//       float    alpha     = lora_alpha
//       uint32_t dtype     = 0 (FP32) or 1 (FP16)
//       payload:
//         A[rank, n_embd]  row-major (rank * n_embd elements)
//         B[n_vocab, rank] row-major (n_vocab * rank elements)
//   - Two-step low-rank projection:
//       Step 1: z[r] = dot(A[r], h)                                (rank=29, D=2048 -> 59,392 MAC)
//       Step 2: logits[v] += (scale * alpha / rank) * dot(B[v], z) (V=248,320, R=29 -> ~7.20M MAC)
//     At R=29, D=2048, V=248320, FP16: payload = 14,521,344 B = 13.85 MiB (< 0.05 ms on RX 7800 XT).
#ifndef STRATA_KERNELS_LM_HEAD_LORA_HPP
#define STRATA_KERNELS_LM_HEAD_LORA_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_LHL_HD __host__ __device__
#else
#define STRATA_LHL_HD
#endif

namespace strata {
namespace kernels {
namespace lm_head_lora {

// -----------------------------------------------------------------------------
// Format Constants & Types
// -----------------------------------------------------------------------------
constexpr char kLhlMagic[4] = {'L', 'H', 'L', 'R'};
constexpr uint32_t kLhlVersion = 1u;
constexpr size_t kLhlHeaderBytes = 28u;

enum class LhlDtype : uint32_t {
    F32 = 0u,
    F16 = 1u,
};

struct LhlHeader {
    char magic[4] = {'L', 'H', 'L', 'R'};
    uint32_t version = kLhlVersion;
    uint32_t rank = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    float alpha = 0.0f;
    uint32_t dtype = static_cast<uint32_t>(LhlDtype::F16);
};

static_assert(sizeof(LhlHeader) == kLhlHeaderBytes, "LhlHeader must be 28 bytes packed");

STRATA_LHL_HD inline uint32_t lhl_dtype_bytes(LhlDtype dtype) noexcept {
    switch (dtype) {
        case LhlDtype::F32: return 4u;
        case LhlDtype::F16: return 2u;
        default: return 0u;
    }
}

// -----------------------------------------------------------------------------
// Opt-in Runtime Configuration (Default OFF)
// -----------------------------------------------------------------------------
struct LmHeadLoraConfig {
    bool enabled = false;
    std::string path;
    float scale = 1.0f;
};

inline LmHeadLoraConfig config_from_env(const char* path_override = nullptr,
                                        const char* scale_override = nullptr) {
    LmHeadLoraConfig cfg;
    const char* path_env =
        (path_override != nullptr) ? path_override : strata::common::default_env_lookup("STRATA_LM_HEAD_LORA_PATH");
    if (path_env != nullptr && path_env[0] != '\0') {
        cfg.enabled = true;
        cfg.path = path_env;
    }

    const char* scale_env =
        (scale_override != nullptr) ? scale_override : strata::common::default_env_lookup("STRATA_LM_HEAD_LORA_SCALE");
    if (scale_env != nullptr && scale_env[0] != '\0') {
        char* endptr = nullptr;
        const float parsed = std::strtof(scale_env, &endptr);
        if (endptr != scale_env && std::isfinite(parsed)) {
            cfg.scale = parsed;
        }
    }
    return cfg;
}

// -----------------------------------------------------------------------------
// Memory Footprint & Compute Cost Calculation
// -----------------------------------------------------------------------------
struct LmHeadLoraFootprint {
    uint64_t a_elements = 0;
    uint64_t b_elements = 0;
    uint64_t a_bytes = 0;
    uint64_t b_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t file_bytes = 0;
    uint64_t stage1_macs = 0;
    uint64_t stage2_macs = 0;
    uint64_t total_macs = 0;
    double payload_mib = 0.0;
    double file_mib = 0.0;
};

STRATA_LHL_HD inline LmHeadLoraFootprint compute_footprint(uint32_t rank,
                                                           uint32_t n_embd,
                                                           uint32_t n_vocab,
                                                           LhlDtype dtype) noexcept {
    LmHeadLoraFootprint fp;
    const uint64_t elem_bytes = static_cast<uint64_t>(lhl_dtype_bytes(dtype));
    fp.a_elements = static_cast<uint64_t>(rank) * static_cast<uint64_t>(n_embd);
    fp.b_elements = static_cast<uint64_t>(n_vocab) * static_cast<uint64_t>(rank);
    fp.a_bytes = fp.a_elements * elem_bytes;
    fp.b_bytes = fp.b_elements * elem_bytes;
    fp.payload_bytes = fp.a_bytes + fp.b_bytes;
    fp.file_bytes = static_cast<uint64_t>(kLhlHeaderBytes) + fp.payload_bytes;
    fp.stage1_macs = fp.a_elements;
    fp.stage2_macs = fp.b_elements;
    fp.total_macs = fp.stage1_macs + fp.stage2_macs;
    constexpr double kBytesPerMiB = 1024.0 * 1024.0;
    fp.payload_mib = static_cast<double>(fp.payload_bytes) / kBytesPerMiB;
    fp.file_mib = static_cast<double>(fp.file_bytes) / kBytesPerMiB;
    return fp;
}

// -----------------------------------------------------------------------------
// IEEE-754 FP16 <-> FP32 Exact Bit Conversions (Host + Device Compatible)
// -----------------------------------------------------------------------------
STRATA_LHL_HD inline float f32_from_f16_bits(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out = 0u;
    if (ex == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint32_t m = man;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            const uint32_t f32_exp = static_cast<uint32_t>(e + 127) << 23;
            out = sign | f32_exp | (m << 13);
        }
    } else if (ex == 31u) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        const uint32_t f32_exp = (ex + 112u) << 23;
        out = sign | f32_exp | (man << 13);
    }
    float f = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &out, 4);
#else
    std::memcpy(&f, &out, 4);
#endif
    return f;
}

STRATA_LHL_HD inline uint16_t f16_bits_from_f32(float f) noexcept {
    uint32_t x = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&x, &f, 4);
#else
    std::memcpy(&x, &f, 4);
#endif
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const int exp = static_cast<int>(rawexp) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}

// -----------------------------------------------------------------------------
// Device-Compatible Core Math Primitives
// -----------------------------------------------------------------------------
STRATA_LHL_HD inline float dot_f16_f32(const uint16_t* a_f16,
                                       const float* x_f32,
                                       uint32_t n) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        acc += f32_from_f16_bits(a_f16[i]) * x_f32[i];
    }
    return acc;
}

STRATA_LHL_HD inline float dot_f32_f32(const float* a_f32,
                                       const float* x_f32,
                                       uint32_t n) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        acc += a_f32[i] * x_f32[i];
    }
    return acc;
}

// -----------------------------------------------------------------------------
// Loaded Adapter Container & Binary (.lhl) Loader
// -----------------------------------------------------------------------------
struct LmHeadLora {
    uint32_t rank = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    float alpha = 0.0f;
    LhlDtype dtype = LhlDtype::F16;
    bool loaded = false;

    // Contiguous row-major payloads:
    //   A: [rank, n_embd]
    //   B: [n_vocab, rank]
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_f16;
    std::vector<float> a_f32;
    std::vector<float> b_f32;

    bool is_active() const noexcept {
        return loaded && rank > 0 && n_embd > 0 && n_vocab > 0;
    }

    float effective_scale(float user_scale = 1.0f) const noexcept {
        if (!is_active()) return 0.0f;
        return user_scale * (alpha / static_cast<float>(rank));
    }

    LmHeadLoraFootprint footprint() const noexcept {
        return compute_footprint(rank, n_embd, n_vocab, dtype);
    }

    void reset() {
        rank = 0;
        n_embd = 0;
        n_vocab = 0;
        alpha = 0.0f;
        dtype = LhlDtype::F16;
        loaded = false;
        a_f16.clear();
        b_f16.clear();
        a_f32.clear();
        b_f32.clear();
    }

    bool load_from_memory(const uint8_t* data, size_t size, std::string* err = nullptr) {
        reset();
        if (data == nullptr || size < kLhlHeaderBytes) {
            if (err) *err = "lhl buffer too small for 28-byte header";
            return false;
        }

        LhlHeader hdr;
        std::memcpy(&hdr, data, kLhlHeaderBytes);

        if (std::memcmp(hdr.magic, kLhlMagic, 4) != 0) {
            if (err) *err = "invalid lhl magic (expected 'LHLR')";
            return false;
        }
        if (hdr.version != kLhlVersion) {
            if (err) *err = "unsupported lhl version (expected 1)";
            return false;
        }
        if (hdr.rank == 0 || hdr.n_embd == 0 || hdr.n_vocab == 0) {
            if (err) *err = "invalid lhl dimensions (rank, n_embd, n_vocab must be > 0)";
            return false;
        }
        if (!std::isfinite(hdr.alpha)) {
            if (err) *err = "invalid lhl alpha (non-finite)";
            return false;
        }
        if (hdr.dtype != static_cast<uint32_t>(LhlDtype::F32) &&
            hdr.dtype != static_cast<uint32_t>(LhlDtype::F16)) {
            if (err) *err = "unsupported lhl dtype (expected 0=FP32 or 1=FP16)";
            return false;
        }

        const LhlDtype parsed_dtype = static_cast<LhlDtype>(hdr.dtype);
        const LmHeadLoraFootprint fp =
            compute_footprint(hdr.rank, hdr.n_embd, hdr.n_vocab, parsed_dtype);
        if (fp.file_bytes != static_cast<uint64_t>(size)) {
            if (err) {
                *err = "lhl file size mismatch: expected " + std::to_string(fp.file_bytes) +
                       " bytes, got " + std::to_string(size);
            }
            return false;
        }

        const uint8_t* ptr_a = data + kLhlHeaderBytes;
        const uint8_t* ptr_b = ptr_a + static_cast<size_t>(fp.a_bytes);

        if (parsed_dtype == LhlDtype::F16) {
            a_f16.resize(static_cast<size_t>(fp.a_elements));
            b_f16.resize(static_cast<size_t>(fp.b_elements));
            std::memcpy(a_f16.data(), ptr_a, static_cast<size_t>(fp.a_bytes));
            std::memcpy(b_f16.data(), ptr_b, static_cast<size_t>(fp.b_bytes));
        } else {
            a_f32.resize(static_cast<size_t>(fp.a_elements));
            b_f32.resize(static_cast<size_t>(fp.b_elements));
            std::memcpy(a_f32.data(), ptr_a, static_cast<size_t>(fp.a_bytes));
            std::memcpy(b_f32.data(), ptr_b, static_cast<size_t>(fp.b_bytes));
        }

        rank = hdr.rank;
        n_embd = hdr.n_embd;
        n_vocab = hdr.n_vocab;
        alpha = hdr.alpha;
        dtype = parsed_dtype;
        loaded = true;
        return true;
    }

    bool load_from_file(const std::string& path, std::string* err = nullptr) {
        reset();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            if (err) *err = "failed to open lhl file: " + path;
            return false;
        }
        const std::streamoff end_pos = ifs.tellg();
        if (end_pos < static_cast<std::streamoff>(kLhlHeaderBytes)) {
            if (err) *err = "lhl file too small: " + path;
            return false;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(end_pos));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), end_pos)) {
            if (err) *err = "failed to read lhl file: " + path;
            return false;
        }
        return load_from_memory(buf.data(), buf.size(), err);
    }
};

// -----------------------------------------------------------------------------
// CPU Reference Execution (Single Token & MTP-Shared Multi-Token Batch)
// -----------------------------------------------------------------------------
// Applies:
//   Step 1: z[r] = dot(A[r], h)                            for r in [0, rank)
//   Step 2: logits[v] += (scale * alpha / rank) * dot(B[v], z) for v in [0, n_vocab)
//
// Strictly no-op (bit-exact ΔKLD=0) when `!lora.is_active()` or `scale == 0.0f` or `alpha == 0.0f`.
inline void apply_lm_head_lora_cpu(const LmHeadLora& lora,
                                   const float* h,
                                   float* logits,
                                   float scale = 1.0f) {
    if (!lora.is_active() || h == nullptr || logits == nullptr) {
        return;
    }
    const float eff_scale = lora.effective_scale(scale);
    if (eff_scale == 0.0f) {
        return;
    }

    const uint32_t R = lora.rank;
    const uint32_t D = lora.n_embd;
    const uint32_t V = lora.n_vocab;

    // Small stack buffer for typical low ranks (e.g. R=29 -> 116 B), heap fallback for large R.
    float z_stack[64];
    std::vector<float> z_heap;
    float* z = z_stack;
    if (R > 64u) {
        z_heap.resize(R);
        z = z_heap.data();
    }

    if (lora.dtype == LhlDtype::F16) {
        const uint16_t* a_ptr = lora.a_f16.data();
        const uint16_t* b_ptr = lora.b_f16.data();
        // Step 1: z[r] = dot(A[r], h)
        for (uint32_t r = 0; r < R; ++r) {
            z[r] = dot_f16_f32(a_ptr + static_cast<size_t>(r) * D, h, D);
        }
        // Step 2: logits[v] += eff_scale * dot(B[v], z)
        for (uint32_t v = 0; v < V; ++v) {
            const float delta = dot_f16_f32(b_ptr + static_cast<size_t>(v) * R, z, R);
            logits[v] += eff_scale * delta;
        }
    } else {
        const float* a_ptr = lora.a_f32.data();
        const float* b_ptr = lora.b_f32.data();
        // Step 1: z[r] = dot(A[r], h)
        for (uint32_t r = 0; r < R; ++r) {
            z[r] = dot_f32_f32(a_ptr + static_cast<size_t>(r) * D, h, D);
        }
        // Step 2: logits[v] += eff_scale * dot(B[v], z)
        for (uint32_t v = 0; v < V; ++v) {
            const float delta = dot_f32_f32(b_ptr + static_cast<size_t>(v) * R, z, R);
            logits[v] += eff_scale * delta;
        }
    }
}

// Config-gated convenience overload (guaranteed no-op when cfg.enabled == false).
inline void apply_lm_head_lora_cpu(const LmHeadLoraConfig& cfg,
                                   const LmHeadLora& lora,
                                   const float* h,
                                   float* logits) {
    if (!cfg.enabled) {
        return;
    }
    apply_lm_head_lora_cpu(lora, h, logits, cfg.scale);
}

// Batched variant for MTP / multi-token decode sharing `output.weight`:
//   h_batch:      [n_tokens, n_embd]
//   logits_batch: [n_tokens, n_vocab]
inline void apply_lm_head_lora_cpu_batch(const LmHeadLora& lora,
                                         const float* h_batch,
                                         float* logits_batch,
                                         uint32_t n_tokens,
                                         float scale = 1.0f) {
    if (!lora.is_active() || h_batch == nullptr || logits_batch == nullptr || n_tokens == 0u) {
        return;
    }
    if (lora.effective_scale(scale) == 0.0f) {
        return;
    }
    const size_t d_stride = static_cast<size_t>(lora.n_embd);
    const size_t v_stride = static_cast<size_t>(lora.n_vocab);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        apply_lm_head_lora_cpu(lora, h_batch + t * d_stride, logits_batch + t * v_stride, scale);
    }
}

// -----------------------------------------------------------------------------
// HIP / CUDA Device Kernels (Compiled Only Under HIPCC / NVCC)
// -----------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__CUDACC__)

// Step 1 kernel: launch grid=(rank), block=(256)
// Computes z[r] = dot(A[r], h) for each rank row r.
template <bool IsF16>
__global__ void lm_head_lora_proj_a_kernel(const void* __restrict__ A,
                                           const float* __restrict__ h,
                                           float* __restrict__ z,
                                           uint32_t rank,
                                           uint32_t n_embd) {
    const uint32_t r = blockIdx.x;
    if (r >= rank) return;

    float partial = 0.0f;
    if constexpr (IsF16) {
        const uint16_t* row = static_cast<const uint16_t*>(A) + static_cast<size_t>(r) * n_embd;
        for (uint32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            partial += f32_from_f16_bits(row[i]) * h[i];
        }
    } else {
        const float* row = static_cast<const float*>(A) + static_cast<size_t>(r) * n_embd;
        for (uint32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            partial += row[i] * h[i];
        }
    }

    __shared__ alignas(16) float smem[256];
    smem[threadIdx.x] = partial;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        z[r] = smem[0];
    }
}

// Step 2 kernel: launch grid=((n_vocab + 255) / 256), block=(256), shared_mem = rank * sizeof(float)
// Computes logits[v] += eff_scale * dot(B[v], z).
template <bool IsF16>
__global__ void lm_head_lora_proj_b_add_kernel(const void* __restrict__ B,
                                               const float* __restrict__ z,
                                               float* __restrict__ logits,
                                               uint32_t rank,
                                               uint32_t n_vocab,
                                               float eff_scale) {
    extern __shared__ alignas(16) float z_shared[];
    for (uint32_t r = threadIdx.x; r < rank; r += blockDim.x) {
        z_shared[r] = z[r];
    }
    __syncthreads();

    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vocab) return;

    float acc = 0.0f;
    if constexpr (IsF16) {
        const uint16_t* row = static_cast<const uint16_t*>(B) + static_cast<size_t>(v) * rank;
        for (uint32_t r = 0; r < rank; ++r) {
            acc += f32_from_f16_bits(row[r]) * z_shared[r];
        }
    } else {
        const float* row = static_cast<const float*>(B) + static_cast<size_t>(v) * rank;
        for (uint32_t r = 0; r < rank; ++r) {
            acc += row[r] * z_shared[r];
        }
    }
    logits[v] += eff_scale * acc;
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace lm_head_lora
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_LM_HEAD_LORA_HPP
