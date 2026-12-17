// Matched full bytes, including poisoned guard words, on real gfx1101.
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/swift_lm_router_handoff.hpp"
#include "../../src/prefill/mmq_resident_sort.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
void ck(hipError_t e) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(e)); std::exit(2); }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { if (p) ck(hipFree(p)); }
    void up(const std::vector<T>& v) { ck(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> down(size_t n) const {
        std::vector<T> v(n); ck(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v;
    }
};
template<class T> bool exact(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}
}

int main() {
    using namespace strata::prefill;
    int n = 0, dev = 0;
    const auto st = hipGetDeviceCount(&n);
    if (st == hipErrorNoDevice || (st == hipSuccess && !n)) return 77;
    ck(st);
    hipDeviceProp_t props{};
    ck(hipGetDevice(&dev)); ck(hipGetDeviceProperties(&props, dev));
    if (props.warpSize != 32 || !strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;
    // Never admit an ambient candidate as the reference.
    if (unsetenv("STRATA_PF_MOE_ROUTE_WAVE8")) return 2;
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::mt19937 rng(10998271);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    constexpr int N = 2048, K = 8;
    for (int T : {1, 7, 9, 33, 129}) {
        std::vector<float> d(T * K * N), s(T * N), gate(T), weights(T * K), logits(T * 256);
        std::vector<uint16_t> h(d.size());
        std::vector<int32_t> slots(T * K);
        constexpr size_t guard = 16;
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto inf = std::numeric_limits<float>::infinity();
        for (auto& x : d) x = u(rng);
        for (auto& x : h) x = uint16_t(rng() % 0x7400) | ((rng() & 1u) << 15);
        for (auto& x : s) x = u(rng);
        for (auto& x : weights) x = u(rng);
        for (int t = 0; t < T; ++t) {
            static constexpr float g[] = {-0.f, +0.f, 100.f, -100.f, 4.f};
            gate[t] = t % 16 == 15 ? nan : t % 16 == 14 ? inf : t % 16 == 13 ? -inf : g[t % 5];
            for (int i = 0; i < K; ++i) slots[t * K + i] = t * K + (i + t) % K;
            for (int i = 0; i < 256; ++i) logits[t * 256 + i] = t % 3 ? u(rng) : -2.f;
            if (t % 7 == 0) logits[t * 256 + 194] = nan;
            if (t % 11 == 0) logits[t * 256 + 22] = inf;
        }
        Device<float> dd(d.size()), ds(s.size()), dg(gate.size()), dw(weights.size()+guard), dl(logits.size());
        Device<uint16_t> dh(h.size());
        Device<int32_t> di(slots.size()+guard);
        Device<float> rb(s.size() + guard), ob(s.size() + guard);
        dd.up(d); ds.up(s); dg.up(gate); dw.up(weights); dh.up(h); di.up(slots); dl.up(logits);
        {
            std::vector<float> control(s.size() + guard, 17.f), candidate = control;
            std::fill_n(candidate.begin(), s.size(), -23.f);
            rb.up(control); ob.up(candidate);
            moe_shared_init(ds.p, dg.p, rb.p, T, stream);
            moe_swift_shared_init(ds.p, dg.p, ob.p, T, stream);
            ck(hipStreamSynchronize(stream));
            if (!exact(rb.down(control.size()), ob.down(control.size()))) return 1;
        }
        for (bool fp16 : {false, true}) {
            // Distinct payloads before each output catch unwritten cells.
            const std::vector<float> control(s.size() + guard, 17.0f);
            std::vector<float> candidate = control;
            for (size_t j = 0; j < s.size(); ++j) candidate[j] = 29.0f;
            rb.up(control); ob.up(candidate);
            if (fp16) moe_combine16(dh.p, di.p, dw.p, ds.p, dg.p, rb.p, T, stream);
            else moe_combine(dd.p, di.p, dw.p, ds.p, dg.p, rb.p, T, stream, nullptr);
            const void* input = fp16 ? static_cast<const void*>(dh.p) : dd.p;
            if (moe_combine_reuse("0", input, di.p, dw.p, ds.p, dg.p, ob.p, T, stream, fp16) != 0 ||
                moe_combine_reuse("1", input, di.p, dw.p, ds.p, dg.p, ob.p, T, stream, fp16) != 1) return 2;
            ck(hipStreamSynchronize(stream));
            const auto actual = ob.down(candidate.size());
            if (!exact(rb.down(control.size()), actual)) { std::fprintf(stderr, "combine T=%d fp16=%d differs\n", T, int(fp16)); return 1; }
            for (size_t i = s.size(); i < actual.size(); ++i) if (actual[i] != 17.0f) return 1;
        }
        // Compare per-group accumulators directly (including inactive tokens
        // and tail sentinels), so errors cannot cancel across partial groups.
        std::iota(slots.begin(), slots.end(), 0);
        for (int group : {K, T*K}) {
            if (group == K) std::shuffle(slots.begin(), slots.end(), rng);
            else std::reverse(slots.begin(), slots.end());
            std::vector<float> initial = s;
            initial.resize(s.size()+guard, 11.f);
            rb.up(initial); ob.up(initial);
            const int routes = int(slots.size());
            Device<int32_t> meta(2*routes+1), packed(routes), ordered(routes);
            Device<float> w_ref(routes);
            std::vector<int32_t> slot(T, -1), fill;
            for (int first = 0; first < routes; first += group) {
                std::vector<int32_t> ids(group), coded(group), ut(2*group+1), ut_ref(2*group+1);
                std::vector<int32_t> rows(group), words(group);
                std::vector<float> w0(group), ws(group);
                for (int r = 0; r < group; ++r) {
                    coded[r] = slots[first+r]; ids[r] = coded[r] / K;
                    w0[r] = weights[coded[r]];
                }
                const int nu = detail::mmq_compact_csr(ids.data(), w0.data(), group, slot, fill,
                                                       ut_ref.data(), rows.data(), ws.data());
                if (nu != detail::mmq_device_weight_csr(coded.data(), group, slot, fill, ut.data(), words.data())
                    || coded != ids || ut_ref != ut) return 1;
                meta.up(ut); packed.up(words); ordered.up(rows); w_ref.up(ws);
                moe_scatter_add(dd.p + first*N, meta.p, meta.p+nu, ordered.p, w_ref.p, nu, rb.p, stream);
                moe_scatter_device_weights(dd.p + first*N, meta.p, meta.p+nu, packed.p, dw.p, nu, ob.p, stream);
                ck(hipStreamSynchronize(stream));
                const auto actual = ob.down(initial.size());
                if (!exact(rb.down(initial.size()), actual) ||
                    !std::equal(actual.begin()+s.size(), actual.end(), initial.begin()+s.size())) {
                    std::fprintf(stderr, "LM gather T=%d first=%d group=%d differs\n", T, first, group);
                    return 1;
                }
            }
        }
        int32_t *host = nullptr, *mapped = nullptr;
        ck(hipHostMalloc(&host, (slots.size()+guard)*sizeof(int32_t), hipHostMallocMapped));
        ck(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
        ck(hipMemsetAsync(di.p, 0x88, (slots.size()+guard)*4, stream));
        route(dl.p, di.p, dw.p, T, 256, stream);
        ck(hipStreamSynchronize(stream));
        const auto ids = di.down(slots.size() + guard);
        const auto w = dw.down(weights.size());
        for (size_t j = 0; j < slots.size() + guard; ++j) host[j] = -77;
        ck(hipMemsetAsync(dw.p, 0x39, (weights.size()+guard)*4, stream));
        route(dl.p, mapped, dw.p, T, 256, stream);  // same dispatch + fence as prefill host grouping
        ck(hipStreamSynchronize(stream));
        if (std::memcmp(host, ids.data(), slots.size()*4) || !exact(w, dw.down(weights.size()))) return 1;
        for (size_t i = slots.size(); i < slots.size()+guard; ++i) if (host[i] != -77) return 1;
        for (bool use_host : {false, true}) {
            std::vector<float> poison(weights.size()+guard, 13.0f);
            dw.up(poison);
            std::fill_n(host, slots.size()+guard, -99);
            ck(hipMemsetAsync(di.p, 0x77, (slots.size()+guard)*4, stream));
            int32_t* dest = use_host ? mapped : di.p;
            if (moe_route_wave8("1", dl.p, dest, dw.p, T, 512, stream) != -1 ||
                moe_route_wave8("0", dl.p, dest, dw.p, T, 256, stream) != 0 ||
                moe_route_wave8("1", dl.p, dest, dw.p, T, 256, stream) != 1) return 2;
            ck(hipStreamSynchronize(stream));
            const auto device_ids = di.down(slots.size()+guard);
            const auto actual = dw.down(weights.size()+guard);
            const auto* out = use_host ? host : device_ids.data();
            if (std::memcmp(out, ids.data(), slots.size()*4) || std::memcmp(actual.data(), w.data(), w.size()*4)) return 1;
            for (size_t j = slots.size(); j < slots.size()+guard; ++j)
                if (out[j] != (use_host ? -99 : 0x77777777) || actual[j] != 13.f) return 1;
        }
        for (bool use_host : {false, true}) for (bool wave8 : {false, true}) {
            std::vector<float> poison(weights.size()+guard, 13.f);
            dw.up(poison);
            std::memset(host, 0xa7, (slots.size()+guard)*4);
            ck(hipMemsetAsync(di.p, 0xa7, (slots.size()+guard)*4, stream));
            auto* dst = reinterpret_cast<uint8_t*>(use_host ? mapped : di.p);
            // Match the t0*8 byte offsets of successive layer-major subchunks.
            const int split = T/2;
            if (split) moe_route_swift_bytes(dl.p, dst, dw.p, split, wave8, stream);
            moe_route_swift_bytes(dl.p + split*256, dst + split*8, dw.p + split*8, T-split, wave8, stream);
            ck(hipStreamSynchronize(stream));
            const auto got = di.down(slots.size()+guard);
            const auto* out = reinterpret_cast<const uint8_t*>(use_host ? host : got.data());
            const auto actual = dw.down(weights.size()+guard);
            if (!std::equal(ids.begin(), ids.begin()+slots.size(), out) ||
                std::memcmp(actual.data(), w.data(), w.size()*4)) return 1;
            for (size_t j = slots.size(); j < (slots.size()+guard)*4; ++j) if (out[j] != 0xa7) return 1;
            for (size_t j = weights.size(); j < actual.size(); ++j) if (actual[j] != 13.f) return 1;
        }
        ck(hipHostFree(host));
        // Actual stock route versus the direct layer-major layout:
        // both int32/byte IDs, optional device weights, two sub-chunks
        // and poisoned unused bytes behind both output planes.
        const size_t R = slots.size(), H = 2 * R + guard;
        ck(hipHostMalloc(&host, H * sizeof(int32_t), hipHostMallocMapped | hipHostMallocPortable));
        ck(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
        for (int mode : {1, 2}) for (bool device_weights : {false, true}) for (int fmt : {0, 1, 2}) {
            const auto plan = swift_lm_router_handoff(mode, T, T, H, true, device_weights);
            if (!plan.mapped_ids || plan.mapped_weights != (mode == 2 && !device_weights)) return 2;
            auto* const host_w = reinterpret_cast<float*>(host + plan.weights_word_offset());
            auto* const out_w = plan.mapped_weights
                ? reinterpret_cast<float*>(mapped + plan.weights_word_offset()) : dw.p;
            ck(hipMemsetAsync(dw.p, 0xa7, (R + guard) * 4, stream));
            std::memset(host, 0xa7, H * sizeof(int32_t));
            const bool byte_ids = fmt != 0;
            const int split = T / 2;
            auto launch = [&](int t0, int len) {
                if (len == 0) return;
                if (byte_ids) moe_route_swift_bytes(dl.p + t0 * 256, reinterpret_cast<uint8_t*>(mapped) + t0 * K,
                                                   out_w + t0 * K, len, fmt == 2, stream);
                else route(dl.p + t0 * 256, mapped + t0 * K, out_w + t0 * K, len, 256, stream);
            };
            launch(0, split);
            launch(split, T - split);
            if (!device_weights && !plan.mapped_weights)
                ck(hipMemcpyAsync(host_w, dw.p, R * sizeof(float), hipMemcpyDeviceToHost, stream));
            ck(hipStreamSynchronize(stream));
            const auto* out = reinterpret_cast<const uint8_t*>(host);
            if (byte_ids) {
                if (!std::equal(ids.begin(), ids.begin() + R, out)) return 1;
                for (size_t j = R; j < R * 4; ++j) if (out[j] != 0xa7) return 1;
            } else if (std::memcmp(host, ids.data(), R * 4)) return 1;
            if (device_weights) {
                if (!exact(w, dw.down(R))) return 1;
                for (size_t j = R * 4; j < 2 * R * 4; ++j) if (out[j] != 0xa7) return 1;
            } else if (std::memcmp(host_w, w.data(), R * sizeof(float))) return 1;
            for (size_t j = 2 * R * 4; j < H * 4; ++j) if (out[j] != 0xa7) return 1;
        }
        ck(hipHostFree(host));
    }
    for (int N : {1, 7, 256, 257, 32001, 65528, 65537}) {
        constexpr int pad = 11;
        std::vector<int32_t> input_a(N + pad), input_b(N + pad), poison(N + pad, -777);
        for (int i = 0; i < N + pad; ++i) {
            input_a[i] = (int32_t) rng(); input_b[i] = (int32_t) rng();
        }
        Device<int32_t> a(N+pad), b(N+pad), out_a(N+pad), out_b(N+pad);
        a.up(input_a); b.up(input_b); out_a.up(poison); out_b.up(poison);
        if (copy_i32_pair("0", out_a.p, a.p, out_b.p, b.p, N, stream) != 0 ||
            copy_i32_pair("1", out_a.p, a.p, out_b.p, b.p, N, stream) != 1 ||
            copy_i32_pair("1", out_a.p, a.p, out_b.p, b.p, 0, stream) >= 0 ||
            copy_i32_pair("1", out_a.p, a.p, out_a.p, b.p, N, stream) >= 0 ||
            copy_i32_pair("1", out_a.p+1, a.p, out_a.p, b.p, N+1, stream) >= 0) return 2;
        ck(hipStreamSynchronize(stream));
        const auto fa = out_a.down(N+pad), fb = out_b.down(N+pad);
        if (std::memcmp(fa.data(), input_a.data(), N*4) || std::memcmp(fb.data(), input_b.data(), N*4)) return 1;
        for (int i = N; i < N+pad; ++i) if (fa[i] != -777 || fb[i] != -777) return 1;
    }
    // Actual mapped packed words, randomized non-identity permutation,
    // max slot 65535 and the immediate transition to 32-bit slots.
    for (int T : {1, 31, 257, 8191, 8192, 8193, 32768}) {
        const int routes = T * 8, metadata = moe_slot16(routes) ? routes / 2 : routes;
        constexpr int guard = 16;
        std::vector<int32_t> ids(routes), off(257), fill, slot(routes+guard, -77), src(routes+guard, -77);
        for (auto& e : ids) { e = (int32_t)(rng() % 256); ++off[e+1]; }
        for (int e = 0; e < 256; ++e) off[e+1] += off[e];
        detail::mmq_scatter_rows(ids.data(), T, 8, off, fill, slot.data(), src.data());
        int32_t *host = nullptr, *mapped = nullptr;
        ck(hipHostMalloc(&host, (metadata+guard)*sizeof(int32_t), hipHostMallocMapped));
        ck(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
        std::fill_n(host, metadata + guard, -777);
        detail::mmq_scatter_slots(ids.data(), routes, off, fill, host);
        Device<int32_t> a(routes+guard), b(routes+guard);
        const std::vector<int32_t> poison(routes+guard, -77);
        a.up(poison); b.up(poison);
        expand_moe_slots(a.p, b.p, mapped, routes, stream);
        ck(hipStreamSynchronize(stream));
        if (slot != a.down(routes+guard) || src != b.down(routes+guard)) return 1;
        for (int i = 0; i < guard; ++i) if (host[metadata+i] != -777) return 1;
        ck(hipHostFree(host));
    }
    ck(hipStreamDestroy(stream));
    std::puts("PASS MoE combine FP16/FP32, LM device weights and mapped router IDs/weights: 5 chunk shapes");
}
