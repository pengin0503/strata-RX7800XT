// engine/include/strata/ngram/cuda_ple_sm86.h
// Pure C ABI for RTX 3060 (sm_86) 12 GB VRAM Resident / Tiered Qwen4 PLE Engine.
// Loaded dynamically (dlopen) when STRATA_PLE_CUDA_VRAM=1 so HIP/ROCm binaries
// (strata, strata-mix) have zero compile-time or header-time CUDA collisions.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum StrataPleCudaFormat {
    STRATA_PLE_CUDA_FMT_IQ4_NL = 0, // 18 B / 32 elems (72 B for dim=128, 90 B for dim=160)
    STRATA_PLE_CUDA_FMT_Q5_1   = 1, // 24 B / 32 elems (96 B for dim=128, 120 B for dim=160)
    STRATA_PLE_CUDA_FMT_Q8_0   = 2, // 34 B / 32 elems (136 B for dim=128, 170 B for dim=160)
    STRATA_PLE_CUDA_FMT_Q5_0   = 3, // 22 B / 32 elems (88 B for dim=128, 110 B for dim=160)
    STRATA_PLE_CUDA_FMT_Q4_0   = 4, // 18 B / 32 elems (72 B for dim=128, 90 B for dim=160)
};

struct StrataPleCudaStats {
    uint64_t total_rows;
    uint64_t vram_rows;        // [0, vram_rows) resident in CUDA VRAM
    uint64_t host_rows;        // [vram_rows, total_rows) resident in host RAM (0 when 100% VRAM)
    uint64_t vram_bytes;
    uint64_t host_bytes;
    uint64_t gather_calls;
    uint64_t gather_rows;
    double   upload_ms;
    double   gather_ms;
    int32_t  device_index;
    int32_t  format;
    uint32_t head_dim;
    uint32_t row_bytes;
    char     device_name[128];
};

// Stream-upload PLE table from `file_path` at `table_offset` directly into CUDA VRAM
// (with zero OS page-cache bloat via POSIX_FADV_DONTNEED). If the full table exceeds
// (free_vram - reserve_vram_bytes), rows [0, vram_rows) live in VRAM and the remainder
// [vram_rows, n_rows) live in ordinary non-pinned host RAM (0 B SSD I/O after open).
void* strata_ple_cuda_open(
    int32_t device_index,
    const char* file_path,
    uint64_t table_offset,
    uint64_t n_rows,
    uint32_t head_dim,
    uint32_t row_bytes,
    int32_t format,
    uint64_t reserve_vram_bytes,
    char* err_buf,
    size_t err_cap);

// Gather & dequantize `n_rows_req` rows to FP32 `out_f32[n_rows_req * head_dim]`.
// Out-of-range IDs (>= n_rows) write exact +0.0f. Returns 1 on success, 0 on error.
int strata_ple_cuda_gather_f32(
    void* handle,
    const uint32_t* row_ids,
    size_t n_rows_req,
    float* out_f32,
    char* err_buf,
    size_t err_cap);

// Gather raw quantized bytes into `out_raw[n_rows_req * row_bytes]`.
// Out-of-range IDs write exact zero-value sentinel bytes (IQ4_NL: scale=0, nibbles=0x88;
// other formats: all-zero bytes). Returns 1 on success, 0 on error.
int strata_ple_cuda_gather_raw(
    void* handle,
    const uint32_t* row_ids,
    size_t n_rows_req,
    uint8_t* out_raw,
    char* err_buf,
    size_t err_cap);

// Optional capability symbol; old libraries may not provide it.
int strata_ple_cuda_host_locked(const void* handle);

// Optional ABI: actual completed gather wire bytes; excludes startup uploads.
struct StrataPleCudaTransferStats {
    uint64_t gather_h2d_bytes;
    uint64_t gather_d2h_bytes;
    uint64_t f32_raw_rows;
    uint32_t f32_raw_enabled;
};
void strata_ple_cuda_get_transfer_stats(const void* handle,struct StrataPleCudaTransferStats* out);

void strata_ple_cuda_get_stats(const void* handle, struct StrataPleCudaStats* out);
void strata_ple_cuda_close(void* handle);

#ifdef __cplusplus
}
#endif
