// Synthetic gfx1101 oracle. Compare separate native dispatch against *one* fused
// grid on the same Q8_1 bytes, including non-zero output offsets and odd tail rows.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

static void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
}

struct Device {
    void* ptr = nullptr;
    void alloc(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Device() { if (ptr) check(hipFree(ptr)); }
};

static void compare(hipStream_t s, int cols, std::array<int, 3> type, std::array<int, 3> rows, unsigned expected, bool capture = false) {
    constexpr int n_in = 2048, guard = 17;
    const int count = rows[2] ? 3 : 2;
    std::mt19937 rng(1234 + type[0] + cols);
    std::vector<float> x(n_in * cols);
    for (auto& f : x) f = (int(rng() % 65536) - 32768) / 32768.f;
    Device dx, xq, w[3], actual[3], ref[3];
    dx.alloc(x.size() * sizeof(float));
    xq.alloc(native_q8_1_bytes(n_in, cols));
    check(hipMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    native_quantize_q8_1(static_cast<float*>(dx.ptr), xq.ptr, n_in, cols, s);
    NativeMmvqProjection p[3]{};
    for (int i = 0; i < count; ++i) {
        const size_t bytes = native_mmvq_weight_bytes(type[i], n_in, rows[i]);
        const size_t block = native_mmvq_weight_bytes(type[i], (type[i] <= 8 || type[i] == 20) ? 32 : 256, 1);
        std::vector<unsigned char> data(bytes);
        for (auto& b : data) b = static_cast<unsigned char>(rng());
        // Finite FP16 d (also dmin in Q4_K and Q5_K), not random NaN/Inf patterns.
        for (size_t j = 0; j < bytes; j += block) {
            data[j + ((type[i] == 11 || type[i] == 14) ? block - 1 : 1)] = 0x20;
            if (type[i] == 12 || type[i] == 13) data[j + 3] = 0x1c;
        }
        w[i].alloc(bytes);
        check(hipMemcpy(w[i].ptr, data.data(), bytes, hipMemcpyHostToDevice));
        const size_t out = size_t(rows[i] * cols + 2 * guard) * sizeof(float);
        actual[i].alloc(out);
        ref[i].alloc(out);
        check(hipMemsetAsync(actual[i].ptr, 0xff, out, s));
        check(hipMemsetAsync(ref[i].ptr, 0xff, out, s));
        p[i] = {type[i], rows[i], w[i].ptr, static_cast<float*>(actual[i].ptr) + guard};
        native_mmvq(type[i], w[i].ptr, xq.ptr, static_cast<float*>(ref[i].ptr) + guard, n_in, rows[i], cols, s);
    }
    native_mmvq_set_multi_exact(false);
    if (native_mmvq_fused(p, count, xq.ptr, n_in, cols, s)) {
        std::fprintf(stderr, "inexact mode incorrectly fused\n");
        std::exit(1);
    }
    native_mmvq_set_multi_exact(true);
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    if (capture) check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    const unsigned mask = native_mmvq_fused(p, count, xq.ptr, n_in, cols, s);
    if (capture) {
        check(hipStreamEndCapture(s, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(hipGraphLaunch(exec, s));
    }
    if (mask != expected) {
        std::fprintf(stderr, "type=%d T=%d: dispatch mask %u, expected %u\n", type[0], cols, mask, expected);
        std::exit(1);
    }
    check(hipStreamSynchronize(s));
    if (capture) { check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph)); }
    for (int i = 0; i < count; ++i) {
        std::vector<float> got(rows[i] * cols + 2 * guard), want(got.size());
        check(hipMemcpy(got.data(), actual[i].ptr, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(want.data(), ref[i].ptr, want.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t j = 0; j < got.size(); ++j) {
            const bool written = (mask & (1u << i)) && j >= guard && j < got.size() - guard;
            const unsigned sentinel = 0xffffffffu;
            const bool ok = written ? std::isfinite(want[j]) && !std::memcmp(&got[j], &want[j], sizeof(float))
                                    : !std::memcmp(&got[j], &sentinel, sizeof(float));
            if (!ok) {
                std::fprintf(stderr, "type=%d T=%d projection=%d offset=%zu mismatch (written=%d)\n",
                             type[i], cols, i, j, int(written));
                std::exit(1);
            }
        }
    }
}

// The ordinary completion path is one target row even when native IQ is
// loaded with a verifier capacity (--spec) of at least two.
static void compare_shared(hipStream_t s, int n_in, int rows, bool fused, bool io_alias) {
    constexpr int guard = 64;
    std::mt19937 rng(0x1101u + n_in + rows);
    const size_t wb = native_mmvq_weight_bytes(8, n_in, rows);
    const size_t xb = native_q8_1_bytes(n_in);
    const size_t yb = native_q8_1_bytes(rows);
    Device wg, wu, ax, xq, gate, up, tmp, actual, ref;
    wg.alloc(wb); wu.alloc(wb); ax.alloc(size_t(n_in) * sizeof(float)); xq.alloc(xb + 2 * guard);
    gate.alloc(size_t(rows) * sizeof(float)); up.alloc(size_t(rows) * sizeof(float));
    tmp.alloc(size_t(rows) * sizeof(float) + 2 * guard);
    actual.alloc(yb + 2 * guard); ref.alloc(yb);
    std::vector<unsigned char> data(wb);
    for (auto* w : {wg.ptr, wu.ptr}) {
        for (auto& v : data) v = rng();
        for (size_t j = 0; j < wb; j += 34) {
            // finite varying signed half scales; include signed zero scales.
            if (j % (34 * 11) == 0) { data[j] = 0; data[j + 1] = 0x80; }
            else data[j + 1] = (j % 3 == 0 ? 0x98 : 0x18);
        }
        check(hipMemcpy(w, data.data(), wb, hipMemcpyHostToDevice));
    }
    std::vector<float> input(n_in);
    for (int i = 0; i < n_in; ++i)
        input[i] = i < 32 ? 0.0f : float(int(rng() % 4096) - 2048) / 1024.0f;
    const auto src = static_cast<unsigned char*>(xq.ptr) + guard;
    const auto dst = io_alias ? src : static_cast<unsigned char*>(actual.ptr) + guard;
    check(hipMemcpy(ax.ptr, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemsetAsync(xq.ptr, 0xa5, xb + 2 * guard, s));
    check(hipMemsetAsync(actual.ptr, 0xa5, yb + 2 * guard, s));
    check(hipMemsetAsync(tmp.ptr, 0xa5, size_t(rows) * sizeof(float) + 2 * guard, s));
    auto* product = reinterpret_cast<float*>(static_cast<unsigned char*>(tmp.ptr) + guard);
    native_quantize_q8_1(static_cast<float*>(ax.ptr), src, n_in, 1, s);
    native_mmvq(8, wg.ptr, src, static_cast<float*>(gate.ptr), n_in, rows, 1, s);
    native_mmvq(8, wu.ptr, src, static_cast<float*>(up.ptr), n_in, rows, 1, s);
    native_swiglu_quantize_q8_1(static_cast<float*>(gate.ptr), static_cast<float*>(up.ptr), ref.ptr, rows, 1, s);
    std::vector<unsigned char> before(xb + 2 * guard);
    check(hipStreamSynchronize(s));
    check(hipMemcpy(before.data(), xq.ptr, before.size(), hipMemcpyDeviceToHost));
    // A non-integral output Q8_1 block must decline without any submission.
    if (native_q8_0_shared_swiglu(wg.ptr, wu.ptr, src, product, dst, n_in, rows - 1, s) ||
        native_q8_0_shared_swiglu(wg.ptr, wu.ptr, src, product, dst, 992, rows, s) ||
        native_q8_0_shared_swiglu(wg.ptr, wu.ptr, src, product, dst, n_in, rows, nullptr)) {
        std::fprintf(stderr, "shared Q8_0 SwiGLU accepted an unsupported shape or stream\n");
        std::exit(1);
    }
    const bool used = native_q8_0_shared_swiglu(wg.ptr, wu.ptr, src, product, dst, n_in, rows, s);
    if (used != fused) {
        std::fprintf(stderr, "shared Q8_0 SwiGLU dispatch was %d, expected %d\n", int(used), int(fused));
        std::exit(1);
    }
    check(hipStreamSynchronize(s));
    if (!io_alias) before.assign(yb + 2 * guard, 0xa5);
    std::vector<unsigned char> got(before.size()), want(yb);
    check(hipMemcpy(got.data(), io_alias ? xq.ptr : actual.ptr, got.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(want.data(), ref.ptr, yb, hipMemcpyDeviceToHost));
    if (used) std::memcpy(before.data() + guard, want.data(), yb);
    std::vector<unsigned char> t(size_t(rows) * sizeof(float) + 2 * guard);
    check(hipMemcpy(t.data(), tmp.ptr, t.size(), hipMemcpyDeviceToHost));
    const size_t tmp_end = used ? guard : t.size() - guard;
    for (size_t i = 0; i < t.size(); ++i)
        if ((!used || i < tmp_end || i >= t.size()-guard) && t[i] != 0xa5) {
            std::fprintf(stderr, "shared Q8_0 SwiGLU scratch overrun or declined write at %zu\n", i);
            std::exit(1);
        }
    if (got != before) {
        std::fprintf(stderr, "shared Q8_0 SwiGLU mismatch for %dx%d aliased=%d\n", n_in, rows, int(io_alias));
        std::exit(1);
    }

    // A successful low-level fixture must also be reachable through the engine
    // call: the down projection consumes the packed product, and the high path
    // must not subsequently rerun the two old projections (which write 'up').
    if (n_in != 2048 || rows != 512) return;
    Device down, out, expected_out;
    const size_t db = native_mmvq_weight_bytes(8, rows, n_in);
    down.alloc(db); out.alloc(input.size() * sizeof(float)); expected_out.alloc(input.size() * sizeof(float));
    check(hipMemcpy(down.ptr, data.data(), db, hipMemcpyHostToDevice)); // same block count as either projection
    native_mmvq(8, down.ptr, ref.ptr, static_cast<float*>(expected_out.ptr), rows, n_in, 1, s);
    native_quantize_q8_1(static_cast<float*>(ax.ptr), src, n_in, 1, s);   // repair the intentional alias
    check(hipMemsetAsync(up.ptr, 0xa5, size_t(rows) * sizeof(float), s));
    NativeSharedWeights nw{};
    nw.gate_type = nw.up_type = nw.down_type = 8;
    nw.gate_data = wg.ptr; nw.up_data = wu.ptr; nw.down_data = down.ptr;
    nw.q8_1 = dst;
    shared_expert_multi(1, static_cast<float*>(ax.ptr), nullptr, nw, nullptr, product,
                        static_cast<float*>(up.ptr), nullptr, static_cast<float*>(out.ptr), n_in, rows, s, src, 1);
    check(hipStreamSynchronize(s));
    std::vector<unsigned char> o(input.size() * sizeof(float)), r(o.size()),
                               up_bytes(size_t(rows) * sizeof(float));
    check(hipMemcpy(o.data(), out.ptr, o.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(r.data(), expected_out.ptr, r.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(up_bytes.data(), up.ptr, up_bytes.size(), hipMemcpyDeviceToHost));
    if (o != r || ((up_bytes == std::vector<unsigned char>(up_bytes.size(), 0xa5)) != used)) {
        std::fprintf(stderr, "shared expert integration produced a different down output or wrong fallback\n");
        std::exit(1);
    }

    // Serial MTP uses the separate single-row entry point. Compare against
    // its original path (no precomputed input) including scalar gate + scale.
    Device bf, scratch;
    bf.alloc(2 * n_in * sizeof(uint16_t));
    scratch.alloc(shared_expert_scratch_bytes(rows));
    check(hipMemsetAsync(bf.ptr, 0, 2 * n_in * sizeof(uint16_t), s));
    const auto* z = static_cast<const uint16_t*>(bf.ptr);
    const SForm none{};
    auto serial = [&](bool precomputed, void* result) {
        // If not precomputed, reserve a full input-width quantization buffer.
        nw.q8_1 = precomputed ? dst : src;
        nw.x_q8_1 = precomputed ? src : nullptr;
        if (precomputed) native_quantize_q8_1(static_cast<float*>(ax.ptr), src, n_in, 1, s);
        check(hipMemsetAsync(scratch.ptr, 0xa5, shared_expert_scratch_bytes(rows), s));
        shared_expert(nullptr, nullptr, z, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                      none, nullptr, nullptr, nullptr, z + n_in, static_cast<float*>(scratch.ptr),
                      static_cast<float*>(result), n_in, rows, 32, s, static_cast<float*>(ax.ptr), &nw);
    };
    serial(false, expected_out.ptr);
    serial(true, out.ptr);
    check(hipStreamSynchronize(s));
    check(hipMemcpy(o.data(), out.ptr, o.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(r.data(), expected_out.ptr, r.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(up_bytes.data(), static_cast<float*>(scratch.ptr) + rows, up_bytes.size(), hipMemcpyDeviceToHost));
    if (o != r || ((up_bytes == std::vector<unsigned char>(up_bytes.size(), 0xa5)) != used)) {
        std::fprintf(stderr, "serial shared Q8_1 output or dispatch mismatch\n");
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    int n = 0;
    const auto e = hipGetDeviceCount(&n);
    if (e == hipErrorNoDevice || (e == hipSuccess && !n)) return 77;
    check(e);
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    hipStream_t s;
    check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    if (argc == 2 && !std::strcmp(argv[1], "--mtp-qkv")) {
        for (bool captured : {false, true}) compare(s, 1, {8,8,8}, {512,512,8192}, 7, captured);
        check(hipStreamDestroy(s));
        std::puts("MTP Q8_0 QKV: 9,216 FP32 outputs match in direct and captured launches");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--expect-fallback")) {
        compare(s, 3, {13,13,13}, {5,7,9}, 0);
        compare(s, 1, {13,13,13}, {4,8,12}, 0);
        check(hipStreamDestroy(s));
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--plain-control")) {
        for (int t : {2,6,11,14,20}) compare(s, 1, {t,t,t}, {4,8,12}, 0);
        for (int t : {8,12,13,23}) compare(s, 1, {t,t,t}, {4,8,12}, 7);
        check(hipStreamDestroy(s));
        return 0;
    }
    if (argc == 2 && (!std::strcmp(argv[1], "--plain") || !std::strcmp(argv[1], "--plain-rdna"))) {
        const bool rdna = !std::strcmp(argv[1], "--plain-rdna");
        for (int t : {2,6,8,11,12,13,14,20,23}) {
            const bool active = !rdna || t == 2 || t == 6 || t == 8 || t == 11 || t == 20;
            compare(s, 1, {t,t,t}, {8192,4096,0}, active ? 3 : 0);
            compare(s, 1, {t,t,t}, {4,8,12}, active ? 7 : 0);
            compare(s, 1, {t,t,t}, {4,7,8}, 0);
        }
        compare(s, 1, {8,8,13}, {512,512,8192}, 3);
        compare(s, 1, {13,8,8}, {7,2,4}, 6); // one partial CTA in Q8 wave mode
        compare(s, 1, {23,23,8}, {2,4,0}, 0);
        compare(s, 1, {14,14,8}, {4,8,0}, rdna ? 0 : 3);
        for (int t : {2,6,11,14,20}) {
            if (!rdna || t != 14) compare(s, 1, {t,8,t}, {6,7,8}, 5, true);
        }
        compare(s, 2, {13,13,8}, {4,8,0}, 0); // T=1 switch cannot opt in verify
        check(hipStreamDestroy(s));
        std::puts("MMVQ plain projection parity, dispatch and guards: PASS");
        return 0;
    }
    if (argc == 2 && (!std::strcmp(argv[1], "--shared-swiglu") ||
                      !std::strcmp(argv[1], "--shared-swiglu-off") ||
                      !std::strcmp(argv[1], "--shared-swiglu-wave"))) {
        const bool on = !std::strcmp(argv[1], "--shared-swiglu");
        const bool wave = !std::strcmp(argv[1], "--shared-swiglu-wave");
        for (auto shape : {std::array{1024,32}, std::array{1056,160}, std::array{2048,512}, std::array{3072,512}})
            for (bool alias : {false, true}) compare_shared(s, shape[0], shape[1], on || (wave && shape[0] == 2048), alias);
        check(hipStreamDestroy(s));
        std::puts("shared Q8_0 SwiGLU: parity, dispatch and guards PASS");
        return 0;
    }
    compare(s, 1, {13,13,8}, {4,8,0}, 0); // verify switch cannot opt in T=1
    for (int c = 2; c <= 8; ++c) {
        for (int t : {2,6,8,12,13,14}) {
            compare(s, c, {t,t,t}, {5,1,129}, 7);
            compare(s, c, {t,t,t}, {512,512,0}, 3);
        }
        if (c > 4) continue;
        for (int t : {8,12,13}) {
            compare(s, c, {t,t,t}, {8192,4096,0}, 3);
            compare(s, c, {t,t,t}, {512,512,8192}, 7);
        }
        compare(s, c, {13,8,13}, {5,7,9}, 5);
        compare(s, c, {13,8,8}, {5,7,9}, 6);
        compare(s, c, {13,8,12}, {5,7,9}, 0);
    }
    check(hipStreamDestroy(s));
    std::puts("MMVQ fused projection bitwise parity and output guards: PASS");
}
