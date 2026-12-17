// Exercise real grouping, expert blobs, gate/up WMMA+SiLU and down
// WMMA through the production gfx1101 launch, not just helper kernels.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/swift_roster.hpp"
#include <set>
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

// Exercise the Swift layer-major contract: each group is renumbered from
// zero and uses a local GU/H scratch, while the FP16 activation indices
// remain global. Compare one multi-expert dispatch with separate one-expert
// dispatches. This tests grouping, not H11P vs dequant-GEMM quality.
bool lm_mixed_pairs(hipStream_t stream) {
    constexpr int rows[] = {1, 64, 129};
    constexpr int count = rows[0]+rows[1]+rows[2];
    constexpr int ecount = 3;
    std::set<std::pair<int, int>> pairs;
    for (const auto& r : strata::kernels::cpu::kSwiftIq3XxsRoster) {
        if (r[0] == int(strata::quant::Type::IQ1_M)) {
            if (h11p_takes_pair(r[0], r[2])) return false;
        } else {
            pairs.emplace(r[0], r[2]);
        }
    }
    const size_t h_cells = size_t(count)*FF, d_cells = size_t(count)*N;
    Device<uint16_t> x(size_t(n_input)*N), h(h_cells+guard);
    Device<float> d(d_cells+guard);
    Device<int> src(count), offsets(ecount+1);
    Device<uint8_t> scratch(group_bytes(count, ecount));
    std::vector<uint16_t> input(size_t(n_input)*N);
    std::vector<int> ids(count);
    uint32_t seed = 34756;
    auto rnd = [&] { seed = seed*1664525u + 1013904223u; return seed; };
    for (auto& v : input) v = uint16_t((rnd() & 0x83ffu) | 0x2400u);
    for (int r = 0; r < count; ++r) ids[r] = int(rnd() % n_input);
    x.up(input); src.up(ids);
    want_dm_f16(false); set_down_rotation(false, nullptr);
    for (const auto& [gu, down] : pairs) {
        if (!h11p_takes_pair(gu, down) || !native_supported(gu, down)) return false;
        const auto gu_row = strata::quant::row_bytes(gu, N), d_row = strata::quant::row_bytes(down, FF);
        if (!gu_row || !d_row) return false;
        const NativeGeom geom{gu, down, gu_row, d_row, gu_row*FF, gu_row*FF*2};
        const size_t stride = geom.down_off + d_row*N;
        Device<uint8_t> blobs(stride*ecount);
        std::vector<uint8_t> payload(stride*ecount);
        for (int e = 0; e < ecount; ++e) {
            const size_t off = stride*e;
            for (size_t j = 0; j < stride;) {
                const size_t block = j < geom.down_off ? gu_row/(N/256) : d_row/(FF/256);
                payload[off+j] = 0; payload[off+j+1] = 0x1c;
                for (size_t c = 2; c < block; ++c) payload[off+j+c] = uint8_t(rnd() >> 24);
                j += block;
            }
        }
        blobs.up(payload);
        std::vector<uint16_t> href;
        std::vector<float> dref;
        for (bool grouped : {false, true}) {
            check(hipMemsetAsync(h.ptr, 0xff, h_cells*2, stream));
            check(hipMemsetAsync(d.ptr, 0xff, d_cells*4, stream));
            check(hipMemsetAsync(h.ptr+h_cells, 0x83, guard*2, stream));
            check(hipMemsetAsync(d.ptr+d_cells, 0x83, guard*4, stream));
            int at = 0;
            for (int e = 0; e < ecount; e += grouped ? ecount : 1) {
                const int n = grouped ? ecount : 1;
                Batch batch{};
                batch.e1 = n;
                std::vector<int> limits(n+1);
                for (int j = 0; j < n; ++j) {
                    batch.blob[j] = blobs.ptr + (e+j)*stride;
                    limits[j+1] = limits[j] + rows[e+j];
                }
                check(hipStreamSynchronize(stream));  // reusing the same bounds
                offsets.up(limits);
                group_bounds(offsets.ptr, n, scratch.ptr, stream);
                p1a_input(x.ptr, size_t(limits.back())*FF*2);
                experts_native(batch, geom, n, limits.back(), scratch.ptr, nullptr, src.ptr+at,
                               h.ptr + at*FF, d.ptr + at*N, stream);
                p1a_input(nullptr, 0);
                if (dm_f16_used() || p1a_used()) return false;
                at += limits.back();
            }
            check(hipStreamSynchronize(stream));
            const auto h0 = h.down(h_cells+guard);
            const auto d0 = d.down(d_cells+guard);
            if (!grouped) {
                bool live = false;
                for (size_t i = 0; i < h_cells; ++i) if ((h0[i] & 0x7c00u) == 0x7c00u) return false;
                for (size_t i = 0; i < d_cells; ++i) {
                    if (!std::isfinite(d0[i])) return false;
                    live |= d0[i] != 0.f;
                }
                if (!live) return false;
                for (size_t i = 0; i < guard; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &d0[d_cells+i], 4);
                    if (bits != 0x83838383u || h0[h_cells+i] != 0x8383) return false;
                }
                href = h0; dref = d0;
            } else if (!same(href, h0) || !same(dref, d0)) {
                std::fprintf(stderr, "Swift LM H11P group mismatch gu=%d down=%d\n", gu, down);
                return false;
            }
        }
    }
    std::printf("Swift LM H11P: %zu mixed roster pairs matched\n", pairs.size());
    return !pairs.empty();
}

bool exercise(int t, int block_bytes, int blob_shift, hipStream_t stream, bool scale, bool prefix, bool wide) {
    const size_t gu_row = N / 256 * block_bytes, d_row = FF / 256 * block_bytes;
    const NativeGeom geom{t, t, gu_row, d_row, gu_row * FF, gu_row * FF * 2};
    const size_t blob_size = geom.down_off + d_row * N;
    if (!h11p_takes_pair(t, t) || !native_supported(t, t)) return false;
    const int live_experts = int(bounds.size()) - 1, live_rows = bounds.back();
    Device<uint8_t> blobs((blob_size + 16) * live_experts), scratch(group_bytes(n_routed, n_expert + 1));
    Device<uint16_t> x(size_t(n_input) * N), h(size_t(n_routed) * FF + guard);
    Device<float> d(size_t(n_routed) * N + guard);
    Device<int> src(n_routed), off(n_expert + 2);
    std::vector<uint8_t> bytes((blob_size + 16) * live_experts, 0);
    std::vector<uint16_t> input(size_t(n_input) * N);
    std::vector<int> source(n_routed), offs(n_expert + 2, live_rows);
    for (int i = 0; i <= live_experts; ++i) offs[i] = bounds[i];
    offs[n_expert] = offs.back() = n_routed; // a large, unlaunched expert, outside this batch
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
    want_dm_f16(false);
    set_down_rotation(false, nullptr);
    p1a_input(x.ptr, size_t(n_routed) * FF * sizeof(uint16_t));

    const size_t h_cells = size_t(live_rows) * FF, d_cells = size_t(live_rows) * N;
    std::vector<uint16_t> href;
    std::vector<float> dref;
    // Real A/B: no quantized activations are passed. Selecting an
    // unrelated kernel will fail the route check or the device test.
    for (int mode : {0, 1, 2, 3, 4}) {
        if ((prefix || scale) && mode > 1) break;
        // Table format is latched for the process. An extra empty expert
        // forces the stock scan on A without changing any live row, tile,
        // weight, source, or short-B reader. B uses the real prefix layout.
        const int experts = n_expert + int(prefix && !mode);
        group_bounds(off.ptr, experts, scratch.ptr, stream);
        const int fold = prefix || scale || mode == 4 ? 0 : mode;
        const int zero = !prefix && !scale && mode == 4 ? 1 : 0;
        const bool reuse = scale && (prefix || mode);
        flag("STRATA_PF_H11P_IQ3_SCALE_REUSE", reuse);
        flag("STRATA_PF_H11P_FOLD", fold);
        flag("STRATA_PF_H11P_B_TAIL_ZERO", zero);
        check(hipMemsetAsync(h.ptr, 0xff, h_cells * 2, stream));
        check(hipMemsetAsync(d.ptr, 0xff, d_cells * 4, stream));
        check(hipMemsetAsync(h.ptr + h_cells, 0x83, guard * 2, stream));
        check(hipMemsetAsync(d.ptr + d_cells, 0x83, guard * 4, stream));
        const unsigned fold_mask = fold == 1 ? 3u : fold == 2 ? 1u : fold == 3 ? 2u : 0u;
        // A split at expert four exercises the nonzero prefix base.
        const int step = prefix ? 4 : live_experts;
        for (int first = 0; first < live_experts; first += step) {
            Batch part{};
            part.e0 = first;
            part.e1 = first + step;
            for (int i = 0; i < step; ++i) part.blob[i] = batch.blob[first + i];
            experts_native(part, geom, experts, n_routed, scratch.ptr, nullptr, src.ptr, h.ptr, d.ptr, stream);
            const H11pProductRoute route = h11p_product_route();
            if (route.short_b != 3u || route.wide_iq3 != (wide ? 3u : 0u) ||
                route.pair_prefix != (prefix && mode ? 3u : 0u) || route.iq3_scale != (reuse ? 3u : 0u) ||
                route.fold != fold_mask || route.b_tail_zero != (zero ? 3u : 0u) ||
                dm_f16_used() || p1a_used()) return false;
        }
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
    std::printf("H11P real H and down, type=%d shift=%d: %d candidates exact; rows=%d\n", t, blob_shift, (prefix || scale) ? 1 : 4, live_rows);
    return true;
}
}

int main(int argc, char** argv) {
    const bool scale = argc == 2 && std::strcmp(argv[1], "--wide-scale") == 0;
    const bool narrow = argc == 2 && std::strcmp(argv[1], "--short-prefix") == 0;
    const bool wide_only = argc == 2 && std::strcmp(argv[1], "--wide-prefix") == 0;
    const bool scale_prefix = argc == 2 && std::strcmp(argv[1], "--scale-prefix") == 0;
    const bool prefix = narrow || wide_only || scale_prefix;
    const bool wide = scale || wide_only || scale_prefix;
    if (argc != 1 && !scale && !prefix) return 2;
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
    flag("STRATA_PF_H11P_IQ3_WIDE", wide); flag("STRATA_PF_H11P_PAIR_PREFIX", prefix);
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int shift : {0, 2, 14})
        if (!exercise(int(strata::quant::Type::IQ3_XXS), 98, shift, stream, scale || scale_prefix, prefix, wide) ||
            !exercise(int(strata::quant::Type::IQ3_S), 110, shift, stream, scale || scale_prefix, prefix, wide)) return 1;
    if (argc == 1 && !lm_mixed_pairs(stream)) return 1;
    check(hipStreamDestroy(stream));
}
