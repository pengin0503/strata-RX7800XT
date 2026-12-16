// Exercise real grouping, expert blobs, gate/up WMMA+SiLU and down
// WMMA through the production gfx1101 launch, not just helper kernels.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

#include <hip/hip_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {
using namespace strata::prefill::fused;
constexpr int n_expert = 256, n_routed = 32768, n_input = 512;
constexpr int N = 2048, FF = 512;
constexpr std::array<int, 9> bounds{0, 1, 16, 32, 49, 112, 177, 304, 432};
constexpr size_t guard = 64;

void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_prefill_h11p_products_parity: %s\n", hipGetErrorString(e));
        std::exit(2);
    }
}
void flag(const char* key, int mode) {
    const char text[] = {char('0' + mode), '\0'};
    if (setenv(key, text, 1)) std::exit(2);
}
template<class T> struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Device() { check(hipFree(ptr)); }
    Device(const Device&) = delete;
    void up(const std::vector<T>& x) { check(hipMemcpy(ptr, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> down(size_t n) const {
        std::vector<T> y(n);
        check(hipMemcpy(y.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        return y;
    }
};

bool same(const auto& a, const auto& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
}

bool exercise(int t, int block_bytes, int blob_shift, hipStream_t stream, bool scale) {
    const size_t gu_row = N / 256 * block_bytes, d_row = FF / 256 * block_bytes;
    const NativeGeom geom{t, t, gu_row, d_row, gu_row * FF, gu_row * FF * 2};
    const size_t blob_size = geom.down_off + d_row * N;
    if (!h11p_takes_pair(t, t) || !native_supported(t, t)) return false;
    const int live_experts = int(bounds.size()) - 1, live_rows = bounds.back();
    Device<uint8_t> blobs((blob_size + 16) * live_experts), scratch(group_bytes(n_routed, n_expert));
    Device<uint16_t> x(size_t(n_input) * N), h(size_t(n_routed) * FF + guard);
    Device<float> d(size_t(n_routed) * N + guard);
    Device<int> src(n_routed), off(n_expert + 1);
    std::vector<uint8_t> bytes((blob_size + 16) * live_experts, 0);
    std::vector<uint16_t> input(size_t(n_input) * N);
    std::vector<int> source(n_routed), offs(n_expert + 1, live_rows);
    for (int i = 0; i <= live_experts; ++i) offs[i] = bounds[i];
    offs.back() = n_routed; // a large, unlaunched expert, outside this batch
    for (int row = 0; row < n_routed; ++row) source[row] = (row * 213 + 127) & (n_input - 1);
    uint32_t s = 4121;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s; };
    for (size_t j = 0; j < input.size(); ++j)
        input[j] = (rnd() & 0x83ffu) | 0x2400u; // bounded binary16 magnitudes, both signs
    Batch batch{};
    batch.e1 = live_experts;
    for (int e = 0; e < live_experts; ++e) {
        const size_t at = (blob_size + 16) * e + blob_shift;
        batch.blob[e] = blobs.ptr + at;
        for (size_t i = 0; i < blob_size; i += block_bytes) {
            bytes[at + i] = 0;
            bytes[at + i + 1] = 0x1c; // exact positive scale in half precision
            for (int j = 2; j < block_bytes; ++j) bytes[at + i + j] = rnd() >> 24;
        }
    }
    blobs.up(bytes); x.up(input); src.up(source); off.up(offs);
    group_bounds(off.ptr, n_expert, scratch.ptr, stream);
    want_dm_f16(false);
    set_down_rotation(false, nullptr);
    p1a_input(x.ptr, size_t(n_routed) * FF * sizeof(uint16_t));

    const size_t h_cells = size_t(live_rows) * FF, d_cells = size_t(live_rows) * N;
    std::vector<uint16_t> href;
    std::vector<float> dref;
    // Real A/B: no quantized activations are passed. Selecting an
    // unrelated kernel will fail the route check or the device test.
    for (int mode : {0, 1, 2, 3, 4}) {
        if (scale && mode > 1) break;
        const int fold = scale || mode == 4 ? 0 : mode;
        const int zero = !scale && mode == 4 ? 1 : 0;
        flag("STRATA_PF_H11P_IQ3_SCALE_REUSE", scale ? mode : 0);
        flag("STRATA_PF_H11P_FOLD", fold);
        flag("STRATA_PF_H11P_B_TAIL_ZERO", zero);
        check(hipMemsetAsync(h.ptr, 0xff, h_cells * 2, stream));
        check(hipMemsetAsync(d.ptr, 0xff, d_cells * 4, stream));
        check(hipMemsetAsync(h.ptr + h_cells, 0x83, guard * 2, stream));
        check(hipMemsetAsync(d.ptr + d_cells, 0x83, guard * 4, stream));
        experts_native(batch, geom, n_expert, n_routed, scratch.ptr, nullptr, src.ptr, h.ptr, d.ptr, stream);
        const H11pProductRoute route = h11p_product_route();
        const unsigned fold_mask = fold == 1 ? 3u : fold == 2 ? 1u : fold == 3 ? 2u : 0u;
        if (route.short_b != 3u || route.wide_iq3 != (scale ? 3u : 0u) || route.pair_prefix ||
            route.iq3_scale != (scale && mode == 1 ? 3u : 0u) || route.fold != fold_mask ||
            route.b_tail_zero != (zero ? 3u : 0u)
            || dm_f16_used() || p1a_used()) return false;
        check(hipStreamSynchronize(stream));

        auto a = h.down(h_cells + guard);
        auto b = d.down(d_cells + guard);
        for (auto i = h_cells; i < h_cells + guard; ++i) if (a[i] != 0x8383) return false;
        for (auto i = d_cells; i < d_cells + guard; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &b[i], sizeof(bits));
            if (bits != 0x83838383u) return false;
        }
        if (mode == 0) {
            for (size_t i = 0; i < h_cells; ++i)
                if ((a[i] & 0x7c00u) == 0x7c00u) return false;
            bool seen_nonzero = false;
            for (size_t i = 0; i < d_cells; ++i) {
                if (!std::isfinite(b[i])) return false;
                seen_nonzero |= b[i] != 0.0f;
            }
            if (!seen_nonzero) return false;
            href = std::move(a); dref = std::move(b);
        } else if (!same(a, href) || !same(b, dref)) {
            std::fprintf(stderr, "H11P product parity failed type=%d mode=%d shift=%d\n", t, mode, blob_shift);
            return false;
        }
    }
    experts_native(Batch{}, geom, n_expert, n_routed, scratch.ptr, nullptr, src.ptr, h.ptr, d.ptr, stream);
    const auto reset = h11p_product_route();
    if (reset.short_b || reset.fold || reset.b_tail_zero || reset.wide_iq3 || reset.pair_prefix || reset.iq3_scale) return false;
    p1a_input(nullptr, 0);
    std::printf("H11P real H and down, type=%d shift=%d: %d candidates exact; rows=%d\n", t, blob_shift, scale ? 1 : 4, live_rows);
    return true;
}
}

int main(int argc, char** argv) {
    const bool scale = argc == 2 && std::strcmp(argv[1], "--wide-scale") == 0;
    if (argc != 1 && !scale) return 2;
    int n = 0, dev = 0;
    const auto found = hipGetDeviceCount(&n);
    if (found == hipErrorNoDevice || (found == hipSuccess && !n)) return 77;
    check(found); check(hipGetDevice(&dev));
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, dev));
    if (props.warpSize != 32 || !strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101") ||
        kMoeEmbd != N || kMoeFF != FF) return 77;
    flag("STRATA_PF_FUSED", 1); flag("STRATA_PF_F16", 2); flag("STRATA_PF_P1A", 0);
    flag("STRATA_PF_MOE_FUSED_DEQUANT", 1); flag("STRATA_PF_H11P_B_SHORT", 1);
    flag("STRATA_PF_H11P_IQ3_WIDE", scale ? 1 : 0); flag("STRATA_PF_H11P_PAIR_PREFIX", 0);
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int shift : {0, 2, 14})
        if (!exercise(int(strata::quant::Type::IQ3_XXS), 98, shift, stream, scale) ||
            !exercise(int(strata::quant::Type::IQ3_S), 110, shift, stream, scale)) return 1;
    check(hipStreamDestroy(stream));
}
