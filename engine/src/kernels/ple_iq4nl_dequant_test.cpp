// src/kernels/ple_iq4nl_dequant_test.cpp - STRATA_PLE_COMPACT: ple_iq4nl_dequant (raw IQ4_NL PLE rows to floats on the
// device) against iq4nl_dequant_row (the host decode the prompt path used before), bit for bit.  Synthetic bytes, no model.
//
//   - every one of the 65,536 fp16 scale patterns (infinities and NaNs included: those are compared as "both NaN") in
//     every block position, with random codes;
//   - rows of random bytes;
//   - the row the table gives for an index past its end (scale 0, code 8 in every nibble: +0.0f, what PleTable::read_row
//     writes for such a row);
//   - an odd row count (not a multiple of the 256-thread block).
// Exit 77 without a CUDA device.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/quantize_act.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/prefill/kernels.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;

#if defined(STRATA_USE_HIP)
// Reference: the existing packed transfer's FP32 expansion, to_f16 and to_bf16 on this GPU.
bool check_ple_images(const uint8_t* raw, const float* expanded, int64_t n,
                      const uint8_t* slab = nullptr, size_t distinct = 0) {
    using namespace strata::prefill;
    struct Images {
        uint16_t* data = nullptr;
        ~Images() { if (data) cudaFree(data); }
    } storage;
    const size_t bytes = 3 * n * sizeof(uint16_t);
    if (cudaMalloc((void**) &storage.data, bytes) != cudaSuccess) return false;
    auto* hi = storage.data;
    std::vector<uint16_t> ref(3 * n), got(3 * n);
    if (enqueue_ple_q8_image(raw, hi, nullptr, nullptr, n - 1, nullptr) ||
        enqueue_ple_q8_image(raw, hi + 1, nullptr, nullptr, n, nullptr) ||
        enqueue_ple_q8_image(raw, hi, hi + 4, nullptr, n, nullptr) ||
        enqueue_ple_q8_image(reinterpret_cast<const uint8_t*>(hi) + 2, hi, nullptr, nullptr, n, nullptr)) return false;
    set_f16_range(true);
    bool ok = true;
    for (int mode : {0, 1, 2}) for (bool native : {false, true}) {
        set_act_f16(mode == 2);
        auto* lo = mode == 1 ? hi + n : nullptr;
        auto* key = native ? hi + 2 * n : nullptr;
        float a = 0, b = 0;
        unsigned long long count_a = 0, count_b = 0;
        if (!f16_range_read(a, count_a, true) || cudaMemset(hi, 0x5a, bytes) != cudaSuccess) return false;
        if (native) to_f16(expanded, key, n, nullptr);
        to_bf16(expanded, hi, n, nullptr, lo);
        auto enqueue = [&]() {
            if (!slab) return enqueue_ple_q8_image(raw, hi, lo, key, n, nullptr);
            for (int64_t start = 0; start < n / 2048; start += 1399) {
                const int64_t offset = start * 2048;
                const int64_t count = std::min<int64_t>(1399 * 2048, n - offset);
                if (!enqueue_ple_q8_group_image(slab, n / 2048, distinct, start, hi + offset, lo ? lo + offset : nullptr,
                                                key ? key + offset : nullptr, count, nullptr)) return false;
            }
            return true;
        };
        if (cudaMemcpy(ref.data(), hi, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            !f16_range_read(a, count_a, true) || cudaMemset(hi, 0x5a, bytes) != cudaSuccess ||
            !enqueue() ||
            cudaMemcpy(got.data(), hi, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            !f16_range_read(b, count_b, true)) return false;
        // Include untouched planes, signed zeros and NaN bits. Native + act-FP16 must count both images.
        if (ref != got || std::memcmp(&a, &b, sizeof a) || count_a != count_b ||
            ((native || mode == 2) && !count_a)) {
            std::printf("Q8_0 image mismatch mode=%d native=%d count=%llu/%llu\n", mode, int(native), count_a, count_b);
            ok = false;
        }
    }
    set_act_f16(false);
    set_f16_range(false);
    std::printf("  Q8_0 packed vs %s: six image and range comparisons: %s\n", slab ? "indexed" : "fused", ok ? "OK" : "FAILED");
    return ok;
}

// Replay every 16-bit scale in permuted, repeated groups. A nonzero start and
// uneven slices catch applying s0 to the dictionary or advancing the map twice.
bool check_group_images(const std::vector<uint8_t>& seed) {
    using namespace strata::prefill;
    constexpr size_t T = 4096, U = 2048, count = 2 * T, B = 1088;
    if (seed.size() < U * B) return false;
    std::vector<uint8_t> slab(count * 4 + U * B), dense(count * B);
    std::memcpy(slab.data() + count * 4, seed.data(), U * B);
    for (uint32_t g = 0; g < count; ++g) {
        const uint32_t slot = (g * 47 + 23) % U;
        std::memcpy(slab.data() + g * 4, &slot, 4);
        std::memcpy(dense.data() + g * B, seed.data() + slot * B, B);
    }
    struct Device {
        uint8_t* slab = nullptr;
        uint8_t* raw = nullptr;
        float* expanded = nullptr;
        ~Device() { if (expanded) (void) cudaFree(expanded); if (raw) (void) cudaFree(raw); if (slab) (void) cudaFree(slab); }
    } d;
    if (cudaMalloc((void**) &d.slab, slab.size()) != cudaSuccess ||
        cudaMalloc((void**) &d.raw, dense.size()) != cudaSuccess ||
        cudaMalloc((void**) &d.expanded, T * 2048 * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(d.slab, slab.data(), slab.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d.raw, dense.data(), dense.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        !enqueue_dequant_q8_0(d.raw, d.expanded, T * 2048, nullptr)) return false;
    auto* hi = reinterpret_cast<uint16_t*>(d.expanded);
    if (enqueue_ple_q8_group_image(d.slab, T, U, T, hi, nullptr, nullptr, 2048, nullptr) ||
        enqueue_ple_q8_group_image(d.slab, T, U, 0, hi, nullptr, nullptr, 2047, nullptr) ||
        enqueue_ple_q8_group_image(d.slab, T, 0, 0, hi, nullptr, nullptr, 2048, nullptr) ||
        enqueue_ple_q8_group_image(d.slab, T, U, 0, reinterpret_cast<uint16_t*>(d.slab + count * 4), nullptr, nullptr, 2048, nullptr))
        return false;
    return check_ple_images(d.raw, d.expanded, T * 2048, d.slab, U);
}
#endif

int check(const std::vector<uint8_t>& raw, int64_t rows, const char* what, bool q8 = false) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    if (cudaMalloc((void**) &dout, (size_t) rows * PLE_HEAD_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        return 1;
    }
    cudaMemset(dout, 0xff, (size_t) rows * PLE_HEAD_DIM * 4);
    if (q8) {
        if (enqueue_dequant_q8_0(draw, dout, rows * PLE_HEAD_DIM - 1, nullptr) ||
            !enqueue_dequant_q8_0(draw, dout, rows * PLE_HEAD_DIM, nullptr)) {
            std::printf("bad Q8_0 launch status\n");
            return 1;
        }
    } else ple_iq4nl_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    if (cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
#if defined(STRATA_USE_HIP)
    const bool image_ok = !q8 || check_ple_images(draw, dout, rows * PLE_HEAD_DIM);
#else
    const bool image_ok = true;
#endif
    cudaFree(dout);
    cudaFree(draw);
    const auto& fmt = ple_format_info(q8 ? PleFormat::Q8_0 : PleFormat::IQ4_NL);
    for (int64_t r = 0; r < rows; ++r)
        fmt.dequant(raw.data() + (size_t) r * fmt.row_bytes, 1.0f, want.data() + (size_t) r * PLE_HEAD_DIM);
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;   // a NaN scale: any payload is a NaN
        if (a != b) { if (first < 0) first = (long long) i; ++diff; }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    return (diff || !image_ok) ? 1 : 0;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    int bad = 0;
    std::mt19937 rng(20261026u);
    constexpr int blocks = PLE_HEAD_DIM / 32;  // Swift: 4, not 5
    constexpr int scale_rows = (65536 + blocks - 1) / blocks;
    {
        const int64_t rows = scale_rows;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        uint32_t d = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b, ++d) {
                const uint16_t h = (uint16_t) (d & 0xffff);
                std::memcpy(&raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18], &h, 2);
            }
        bad += check(raw, rows, "every fp16 scale pattern, random codes");
    }
    {   // Every scale including signed zero, subnormals and NaNs. Tail is a zero-filled out-of-table row.
        const int64_t rows = scale_rows + 1;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0);
        for (int d = 0; d < 65536; ++d) {
            auto* b = raw.data() + d * 34;
            b[0] = uint8_t(d); b[1] = uint8_t(d >> 8);
            b[2] = 0; b[3] = 128; b[4] = 127;
            for (int i = 5; i < 34; ++i) b[i] = uint8_t(rng());
        }
        bad += check(raw, rows, "Q8_0 signed codes, all scales, zero row", true);
#if defined(STRATA_USE_HIP)
        if (NG_N_EMBD == 2048 && !check_group_images(raw)) ++bad;
#endif
    }
    {   // random rows
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check(raw, rows, "random bytes (odd row count)");
    }
    {   // the out-of-table row of PleTable::gather_raw_iq4nl
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = &raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18];
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        bad += check(raw, rows, "out-of-table row (scale 0, code 8)");
        // and it is +0.0f, not -0.0f, on both sides
        std::vector<float> want(PLE_HEAD_DIM);
        iq4nl_dequant_row(raw.data(), want.data());
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0) { std::printf("  *** the out-of-table row does not decode to +0.0f\n"); ++bad; break; }
        }
    }
    std::printf("ple_iq4nl_dequant_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
