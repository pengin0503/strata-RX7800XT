#include <hip/hip_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/h11p_act_stage.hpp"
#include "strata/prefill/h11p_iq3.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int kRows = 128, kStride = 9, kPitch = kRows * kStride;
constexpr uint32_t kCanary = 0x7f91a560u;
constexpr int kCases = 2 * 2 * 3 * 8;  // widths, source mappings, stage windows, row tails

__host__ __device__ constexpr int width(int b) { return ((b / 48) & 1) ? 2048 : 512; }
__host__ __device__ constexpr int source(int row, int b) { return ((b / 24) & 1) ? (row * 43 % 128) / 2 : row; }
__host__ __device__ constexpr int stage(int b) { return ((b / 8) % 3 == 2) ? width(b) / 64 - 1 : (b / 8) % 3; }
__host__ __device__ constexpr int rows(int b) {
    switch (b % 8) {
        case 0: return 1;
        case 1: return 15;
        case 2: return 16;
        case 3: return 17;
        case 4: return 63;
        case 5: return 65;
        case 6: return 127;
        default: return 128;
    }
}

__global__ void check_stages(const uint4* input, uint4* output, bool tail_zero) {
    __shared__ __align__(16) uint4 lds[kPitch];
    const int tid = threadIdx.x, b = blockIdx.x;
    for (int i = tid; i < kPitch; i += blockDim.x) lds[i] = make_uint4(kCanary, kCanary, kCanary, kCanary);
    __syncthreads();
    if ((tid / 32) * 16 < rows(b)) {
        const int r = min(tid / 2, rows(b) - 1);
        const int half = (tid & 1) * 4;
        const auto* row = input + source(r, b) * width(b) / 8 + half;
        auto* dst = lds + (tid / 2) * kStride + half;
        if (tail_zero) {
            const bool live = strata::prefill::h11p_b_live(tid/2, rows(b));
            strata::prefill::h11p_copy_b_live(dst, live ? row : nullptr, stage(b), live);
        } else {
            strata::prefill::h11p_copy_b_stage(dst, row, stage(b));
        }
    }
    __syncthreads();
    for (int i = tid; i < kPitch; i += blockDim.x) output[b * kPitch + i] = lds[i];
}

// A 98/110 byte stride cycles through all eight legal offsets mod 16.
// Each lane loads a different unit. No synthetic padding past the last block.
template<bool S>
__global__ void check_iq3(const uint8_t* blob, uint4* output) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t words[5]{};
    strata::prefill::h11p_iq3_wide_unit<S>(blob + (t / 8) * (S ? 110 : 98), t % 8, words);
    output[t] = make_uint4(words[0], words[1], words[2], words[3]);
}

void ok(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "h11p B staging parity: %s\n", hipGetErrorString(e));
    std::exit(1);
}

// Compare the actual half-wave crossbar on arbitrary FP32 payloads,
// including signed zeros, NaNs and subnormals, without doing arithmetic.
__global__ void fold_check(const uint32_t* in, uint32_t* out) {
#if defined(__gfx1101__)
    const int lane = threadIdx.x;
    const int pos = 64 * blockIdx.x;
    const auto p = strata::prefill::h11p_fold_pair(__uint_as_float(in[pos + lane]),
            __uint_as_float(in[pos + lane + 32]), lane >> 4, [](float x) {
                return __int_as_float(__builtin_amdgcn_permlanex16(
                    __float_as_int(x), __float_as_int(x), 0x76543210u, 0xfedcba98u, false, false));
            });
    out[pos + 2*lane] = __float_as_uint(p.even);
    out[pos + 2*lane + 1] = __float_as_uint(p.odd);
#else
    (void) in; (void) out;
#endif
}

bool fold_parity() {
    constexpr int words = 65536;
    std::vector<uint32_t> in(words), out(words);
    uint32_t x = 199;
    for (auto& u : in) { x = 1664525u*x + 1013904223u; u = x; }
    in[0] = 0; in[16] = 0x80000000u; in[32] = 1; in[48] = 0x7f800001u;
    uint32_t *a = nullptr, *b = nullptr;
    ok(hipMalloc(&a, words*4)); ok(hipMalloc(&b, words*4));
    ok(hipMemcpy(a, in.data(), words*4, hipMemcpyHostToDevice));
    fold_check<<<words/64,32>>>(a,b);
    ok(hipGetLastError());
    ok(hipMemcpy(out.data(), b, words*4, hipMemcpyDeviceToHost));
    ok(hipFree(a)); ok(hipFree(b));
    for (int i = 0; i < words; ++i)
        if (out[i] != in[(i & ~31) + ((i & 31) >> 1) + (i & 1)*16]) return false;
    return true;
}

// Exercise the matrix core itself: keep each live B column identical,
// change only the padded columns and demand bit parity in every live
// FP32 accumulator cell. Distinct tile/row values expose misrouting.
__global__ void check_wmma_tail(uint32_t* output) {
#if defined(__gfx1101__)
    using In = _Float16 __attribute__((ext_vector_type(16)));
    using Out = float __attribute__((ext_vector_type(8)));
    const int lane = threadIdx.x & 15, hi = threadIdx.x >> 4;
    const int rows = blockIdx.x + 1;
    In a, b, z;
    for (int k = 0; k < 16; ++k) {
        a[k] = _Float16(((k * 41 + lane * 5 + rows) % 73 - 36) * 0x1p-5f);
        b[k] = _Float16(((k * 19 + min(lane, rows - 1) * 23) % 53 - 26) * 0x1p-4f);
        z[k] = strata::prefill::h11p_b_live(lane, rows) ? b[k] : _Float16(0);
    }
    const Out old = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, Out{});
    const Out got = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, z, Out{});
    if (lane < rows) for (int j = 0; j < 8; ++j)
        output[(rows - 1)*256 + 16*lane + 2*j + hi] = __float_as_uint(old[j]) ^ __float_as_uint(got[j]);
#else
    (void) output;
#endif
}

bool wmma_tail_parity() {
    constexpr size_t n = 16*256;
    uint32_t* dev = nullptr;
    ok(hipMalloc(&dev, n*4));
    ok(hipMemset(dev, 0x55, n*4));
    check_wmma_tail<<<16,32>>>(dev);
    ok(hipGetLastError());
    std::vector<uint32_t> out(n);
    ok(hipMemcpy(out.data(), dev, n*4, hipMemcpyDeviceToHost));
    ok(hipFree(dev));
    for (int rows = 1; rows <= 16; ++rows) for (int i = 0; i < 256; ++i)
        if (out[(rows - 1)*256 + i] != (i / 16 < rows ? 0u : 0x55555555u)) return false;
    return true;
}

template<bool S>
bool iq3_parity() {
    constexpr int blocks = 256, size = S ? 110 : 98;
    std::vector<uint8_t> blob(blocks * size);
    std::vector<uint4> out(blocks * 8);
    uint32_t x = 419u;
    for (auto& b : blob) { x = x * 1664525u + 1013904223u; b = x >> 24; }
    uint8_t* d_in = nullptr;
    uint4* d_out = nullptr;
    ok(hipMalloc(reinterpret_cast<void**>(&d_in), blob.size()));
    ok(hipMalloc(reinterpret_cast<void**>(&d_out), out.size() * sizeof(uint4)));
    ok(hipMemcpy(d_in, blob.data(), blob.size(), hipMemcpyHostToDevice));
    ok(hipMemset(d_out, 0xa5, out.size() * sizeof(uint4)));
    check_iq3<S><<<blocks * 8 / 256, 256>>>(d_in, d_out);
    ok(hipGetLastError());
    ok(hipMemcpy(out.data(), d_out, out.size() * sizeof(uint4), hipMemcpyDeviceToHost));
    ok(hipFree(d_out));
    ok(hipFree(d_in));
    for (int t = 0; t < blocks * 8; ++t) {
        uint32_t ref[5]{};
        strata::prefill::h11p_iq3_wide_unit<S>(blob.data() + (t / 8) * size, t % 8, ref);
        const auto v = out[t];
        if (v.x != ref[0] || v.y != ref[1] || v.z != ref[2] || v.w != ref[3]) {
            std::fprintf(stderr, "h11p IQ3 wide mismatch: block size %d, unit %d\n", size, t);
            return false;
        }
    }
    return true;
}
}

int main() {
    int ndev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0 ||
        hipGetDeviceProperties(&prop, 0) != hipSuccess || prop.warpSize != 32 ||
        !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    if (!fold_parity() || !wmma_tail_parity()) return 1;
    if (!iq3_parity<false>() || !iq3_parity<true>()) return 1;
    std::puts("4096 exact gfx1101 IQ3_XXS/S raw units passed");
    std::vector<uint4> input(kRows * 2048 / 8), output(kCases * kPitch);
    uint32_t x = 839u;
    auto next = [&]() { x = x * 1664525u + 1013904223u; return x; };
    for (auto& v : input) v = {next(), next(), next(), next()};
    uint4 *d_in = nullptr, *d_out = nullptr;
    ok(hipMalloc(reinterpret_cast<void**>(&d_in), input.size() * sizeof(uint4)));
    ok(hipMalloc(reinterpret_cast<void**>(&d_out), output.size() * sizeof(uint4)));
    ok(hipMemcpy(d_in, input.data(), input.size() * sizeof(uint4), hipMemcpyHostToDevice));
    const uint4 canary{kCanary, kCanary, kCanary, kCanary};
    for (bool tail_zero : {false, true}) {
        check_stages<<<kCases, 256>>>(d_in, d_out, tail_zero);
        ok(hipGetLastError());
        ok(hipMemcpy(output.data(), d_out, output.size() * sizeof(uint4), hipMemcpyDeviceToHost));
        for (int b = 0; b < kCases; ++b) for (int i = 0; i < kPitch; ++i) {
            const int r = i / kStride, j = i % kStride;
            const uint4 v = output[b * kPitch + i];
            const uint4 want = j < 8 && r / 16 * 16 < rows(b)
                ? tail_zero && r >= rows(b) ? uint4{} :
                  input[source(std::min(r, rows(b) - 1), b) * width(b) / 8 + stage(b) * 8 + j] : canary;
            if (v.x != want.x || v.y != want.y || v.z != want.z || v.w != want.w) {
                std::fprintf(stderr, "h11p B staging mismatch: block %d, offset %d, tail-zero %d\n", b, i, tail_zero);
                return 1;
            }
        }
    }
    ok(hipFree(d_out));
    ok(hipFree(d_in));
    std::printf("%d exact gfx1101 h11p staging tile fixtures passed\n", 2 * kCases);
}
