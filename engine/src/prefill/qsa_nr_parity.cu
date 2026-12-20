// src/prefill/qsa_nr_parity.cu - the QSA layer's fused norm + rope (rms_rope_rows, STRATA_QSA_FUSE_NR) against the chain it
// replaces (split_q + rms_rows + rope), compared BIT FOR BIT over the whole output, for the three uses in the prompt path:
//   query   Qf [T, H, 2*D] -> q [T, H, D]            (split, norm, rotate)
//   key     Kc [T, 2, 256] in place                        (norm, rotate)
//   indexer q_idx [T, 4, 128] with row stride 512, in place (norm, rotate)
// Every output element is checked (not a sample), the output buffers are poisoned with NaN first, and T runs through
// 1 .. 8191 with several start positions, so a tile or row that is not written shows up.  Exit 77 when there is no GPU.
//   qsa_nr_parity           the checks;   qsa_nr_parity --bench   and the timings at T = 2048 / 8191
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/qsa_score_slab.hpp"
#include "wmma_gemm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(2);
    return p;
}
template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (!ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download")) std::exit(2);
    return h;
}
void fill(std::vector<float>& v, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    for (float& x : v) x = nd(rng);
}
size_t diffs(const std::vector<float>& a, const std::vector<float>& b, size_t& first) {
    size_t n = 0;
    first = (size_t) -1;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) {
            if (first == (size_t) -1) first = i;
            ++n;
        }
    }
    return n;
}

bool legacy_split_gate_parity() {
    constexpr int64_t H = strata::core::kCompiledGeometry.n_head;
    constexpr int64_t D = strata::core::kCompiledGeometry.head_dim;
    constexpr int64_t W = H * D, Guard = 512 * 64;
    for (const int64_t rows : {1, 3, 7}) for (const int64_t pad : {0, 73}) {
        const int64_t stride = W + pad;
        // Allocate enough extra memory that the historical 24-head
        // overrun on the 16-head profile is caught by canaries, not a hang.
        std::vector<float> qf(size_t(2 * rows * W + Guard), 17.0f), q0(size_t(rows * W + Guard), -53.0f);
        std::vector<float> a(size_t(rows * W + Guard), 4.0f);
        std::vector<uint16_t> out(size_t(rows * stride + Guard), 0x7d5bu);
        for (int64_t t = 0; t < rows; ++t) for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d) {
                const int64_t i = (t * H + h) * D + d;
                qf[(t * H + h) * 2 * D + d] = float(i % 159) - 75.0f;
                qf[(t * H + h) * 2 * D + D + d] = 0.0f;
                if (i % 3 == 0) a[size_t(i)] = -2.0f;
            }
        auto* dqf = dalloc<float>(qf.size());
        auto* da = dalloc<float>(a.size());
        auto* dq = dalloc<float>(q0.size());
        auto* dg = dalloc<uint16_t>(out.size());
        const bool up = ck(cudaMemcpy(dqf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "legacy qf") &&
            ck(cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "legacy a") &&
            ck(cudaMemcpy(dq, q0.data(), q0.size() * 4, cudaMemcpyHostToDevice), "legacy q poison") &&
            ck(cudaMemcpy(dg, out.data(), out.size() * 2, cudaMemcpyHostToDevice), "legacy gate poison");
        if (!up) return false;
        strata::prefill::split_q(dqf, dq, rows, nullptr);
        strata::prefill::gate_attn(da, dqf, dg, rows, nullptr, pad ? stride : 0);
        if (!ck(cudaDeviceSynchronize(), "legacy QSA fallback")) return false;
        const auto q1 = download(dq, q0.size());
        const auto g1 = download(dg, out.size());
        (void) cudaFree(dqf); (void) cudaFree(da); (void) cudaFree(dq); (void) cudaFree(dg);
        for (int64_t t = 0; t < rows; ++t) for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < D; ++d) {
                const int64_t i = (t * H + h) * D + d;
                q0[size_t(i)] = qf[(t * H + h) * 2 * D + d];
                // sigmoid(+0) is exactly 1/2: exact FP16 -1 or +2.
                out[size_t(t * stride + h * D + d)] = i % 3 == 0 ? 0xbc00u : 0x4000u;
            }
        if (q1 != q0 || g1 != out) {
            std::fprintf(stderr, "legacy QSA fallback heads=%lld rows=%lld padding=%lld crossed layout\n",
                         (long long) H, (long long) rows, (long long) pad);
            return false;
        }
    }
    return true;
}

#if defined(STRATA_WMMA_GFX11) && defined(STRATA_USE_HIP) && defined(__linux__)
// A skipped row is poison all the way through the candidate norm + RoPE.
// Compare both the untransformed projection and the rotated live rows with
// the original full 64x64 WMMA launch, including a partial final tile.
int query_suffix_parity() {
    using namespace strata::prefill;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDeviceProperties(&prop, 0), "device properties")) return 2;
    if (!strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101") || prop.warpSize != 32) return 77;
    for (const char* e : {"STRATA_WMMA_GEMM", "STRATA_WMMA_BF16"}) if (setenv(e, "1", 1)) return 2;
    for (const char* e : {"STRATA_WMMA_GEMM_V2", "STRATA_WMMA_UNSLOTH", "STRATA_RDNA3_WMMA_SWIZZLE"})
        if (setenv(e, "0", 1)) return 2;
    constexpr int k = 2048, n = 512, max_t = 8191;
    // Finite candidate canary: a stray norm may propagate a NaN
    // unchanged. A distinct NaN reference also exposes unwritten live rows.
    constexpr uint32_t poison = 0x3f3f3f3fu;
    std::mt19937 rng(24993);
    auto matrix = [&](int rows) {
        std::vector<uint16_t> host(rows * k);
        for (auto& h : host) h = uint16_t(0x3d00u + (rng() & 0x1ffu) + ((rng() & 1u) << 15));
        auto* dev = dalloc<uint16_t>(host.size());
        if (!ck(cudaMemcpy(dev, host.data(), host.size() * 2, cudaMemcpyHostToDevice), "matrix")) std::exit(2);
        return dev;
    };
    auto* x = matrix(max_t);
    auto* w = matrix(n);
    auto* norm = dalloc<float>(128);
    auto* ref = dalloc<float>((max_t + 1) * n);
    auto* got = dalloc<float>((max_t + 1) * n);
    std::vector<float> scale(128);
    fill(scale, rng, 0.625f);
    if (!ck(cudaMemcpy(norm, scale.data(), 128 * 4, cudaMemcpyHostToDevice), "norm")) return 2;
    if (strata_wmma_qsa_query_bf16(x, w, got, 63, nullptr) ||
        strata_wmma_qsa_query_bf16(x + 1, w, got, 64, nullptr)) return 1;
    for (int t : {2112, 2113, 4097, 8191}) {
        for (int pos : {0, 259}) {
            const auto span = qsa_query_span(pos, t, pos ? 1792 : 2048, k, n);
            const size_t count = (t + 1) * n;
            if (!ck(cudaMemset(ref, 0xff, count * 4), "ref poison") ||
                !ck(cudaMemset(got, 0x3f, count * 4), "got poison") ||
                !strata_wmma_gemm_bf16(x, w, ref, t, n, k, n, 0.f, nullptr) ||
                !strata_wmma_qsa_query_bf16(x + span.x0, w, got + span.q0, span.rows, nullptr)) return 1;
            for (int stage = 0; stage < 2; ++stage) {
                if (stage == 1) {
                    auto apply = [&](float* p, int rows, int begin) {
                        rms_rope_rows(p, n, 128, p, n, norm, rows, 4, 128, 1e-6f, begin,
                                      strata::kernels::rope_scaling(), nullptr);
                    };
                    apply(ref, t, pos);
                    apply(got + span.q0, int(span.rows), int(span.pos));
                }
                if (!ck(cudaDeviceSynchronize(), "indexer query")) return 2;
                std::vector<uint32_t> a(count), b(count);
                if (!ck(cudaMemcpy(a.data(), ref, count * 4, cudaMemcpyDeviceToHost), "reference") ||
                    !ck(cudaMemcpy(b.data(), got, count * 4, cudaMemcpyDeviceToHost), "candidate")) return 2;
                for (size_t i = 0; i < count; ++i) {
                    const bool live = i >= size_t(span.q0) && i < size_t(t * n);
                    if (live ? (a[i] != b[i] || (b[i] & 0x7f800000u) == 0x7f800000u) : b[i] != poison) {
                        std::fprintf(stderr, "FAIL: query suffix pos=%d t=%d stage=%d index=%zu\n", pos, t, stage, i);
                        return 1;
                    }
                }
            }
        }
    }
    (void) cudaFree(norm); (void) cudaFree(ref); (void) cudaFree(got);
    (void) cudaFree(x); (void) cudaFree(w);
    std::puts("PASS: QSA projection and absolute-position RMS/RoPE suffix, untouched prefix and tail");
    return 0;
}
#endif

// The E-9 input handoff must preserve both FP16 images, including the pooled
// (not per-stream) residual. Use an offset prefix and a final partial batch:
// a relative vs absolute cell mixup or an overrun must not pass as parity.
#if defined(STRATA_USE_HIP) && defined(__linux__)
int shared_angles_parity() {
    using namespace strata::prefill;
    using namespace strata::kernels;
    cudaDeviceProp props{};
    if (!ck(cudaGetDeviceProperties(&props, 0), "device properties")) return 2;
    if (!gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;
    if (setenv("STRATA_ROPE_TABLE", "0", 1) || setenv("STRATA_PF_QSA_PAIR_RELOAD", "0", 1)) return 2;
    constexpr int rows = 259, max_in = 16 * 2 * 256, max_out = 16 * 256;
    auto* pairs = dalloc<QsaRopePair>(rows * kQsaRopePairs);
    auto* input = dalloc<float>(rows * max_in);
    auto* ref = dalloc<float>(rows * max_out);
    auto* got = dalloc<float>(rows * max_out);
    auto* gamma = dalloc<float>(256);
    std::mt19937 rng(54);
    std::vector<float> x(rows * max_in), w(256);
    fill(x, rng, 0.75f); fill(w, rng, 0.75f);
    x[0] = -0.0f; x[32] = 0.0f;
    if (!ck(cudaMemcpy(input, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "angles input") ||
        !ck(cudaMemcpy(gamma, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "angles gamma")) return 2;

    for (auto type : {RopeScalingType::None, RopeScalingType::Linear, RopeScalingType::YaRN}) {
        RopeScaling rs; rs.type = type;
        if (type != RopeScalingType::None) rs.factor = 4.0f;
        if (type == RopeScalingType::YaRN) rs.ext_factor = 1.0f;
        for (int p0 : {0, 16383, 1048576 - rows}) {
            if (!enqueue_qsa_rope_chunk(pairs, p0, rows, rs, nullptr)) return 1;
            const QsaRopeChunk chunk{pairs, p0, rows};
            struct Layout { int heads, dim, stride, skip; bool in_place; };
            for (const auto f : {Layout{16, 256, 512, 0, false}, Layout{2, 256, 256, 0, true},
                                 Layout{4, 128, 128, 67, true}}) {
                const int i_ts = f.heads * f.stride, o_ts = f.heads * f.dim;
                const auto run = [&](float* output, QsaRopeChunk c) {
                    if (f.in_place && !ck(cudaMemcpy(output, input, size_t(rows) * i_ts * 4, cudaMemcpyDeviceToDevice), "angles copy"))
                        return QsaRopeRowsPath::None;
                    const float* in = f.in_place ? output : input;
                    return rms_rope_rows(in + f.skip * i_ts, i_ts, f.stride, output + f.skip * o_ts, o_ts,
                        gamma, rows - f.skip, f.heads, f.dim, 1.0e-6f, p0 + f.skip, rs, nullptr, c);
                };
                if (run(ref, {}) != QsaRopeRowsPath::Staged || run(got, chunk) != QsaRopeRowsPath::SharedAngles ||
                    !ck(cudaDeviceSynchronize(), "angles sync")) return 1;
                const auto a = download(ref, size_t(rows) * o_ts), b = download(got, size_t(rows) * o_ts);
                if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
                    size_t first;
                    std::fprintf(stderr, "shared RoPE diff: p0=%d skip=%d heads=%d differing=%zu\n", p0, f.skip, f.heads, diffs(a, b, first));
                    return 1;
                }
            }
        }
    }
    // A non-covering image is never indexed.
    const RopeScaling rs;
    if (rms_rope_rows(input, 128, 128, got, 128, gamma, 1, 1, 128, 1e-6f, 259,
                      rs, nullptr, {pairs, 0, rows}) != QsaRopeRowsPath::Staged) return 1;
    if (enqueue_qsa_rope_chunk(pairs, -1, rows, rs, nullptr) ||
        enqueue_qsa_rope_chunk(pairs, 0, 65537, rs, nullptr)) return 1;
    for (auto* p : {input, ref, got, gamma}) (void) cudaFree(p);
    (void) cudaFree(pairs);
    std::puts("PASS: gfx1101 shared dynamic RoPE angles, 27 exact query/key/indexer layouts");
    return 0;
}

int draft_rows_parity() {
    using namespace strata::prefill;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDeviceProperties(&prop, 0), "device properties")) return 2;
    if (!strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101") || prop.warpSize != 32) return 77;
    constexpr int N = 2048, D = 8192, total = 333, start = 13;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(3517);
    std::vector<float> e(total * N), h(total * D), we(N), wh(D);
    fill(e, rng, 1.25f); fill(h, rng, 0.625f); fill(we, rng, 2.f); fill(wh, rng, 0.75f);
    std::fill_n(e.begin() + start * N, N, -0.0f);
    std::fill_n(h.begin() + (start + 1) * D, D, 0.0f);
    for (int j = 0; j < D; ++j) h[(start + 2) * D + j] *= (j < N ? 1e-5f : 1e3f);
    we[42] = 1e6f; wh[D - 33] = -1e6f;   // FP16 saturation
    auto up = [](const std::vector<float>& v) {
        auto* p = dalloc<float>(v.size());
        if (!ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload")) std::exit(2);
        return p;
    };
    auto *de = up(e), *dh = up(h), *dwe = up(we), *dwh = up(wh);
    auto* tmp = dalloc<float>(total * D);
    auto *ref = dalloc<uint16_t>(total * (N + D)), *got = dalloc<uint16_t>(total * (N + D));
    for (int rows : {1, 63, 64, 65, 127, 257, 319}) {
        const size_t bytes = total * (N + D) * 2;
        if (!ck(cudaMemset(ref, 0xa5, bytes), "reference guards") ||
            !ck(cudaMemset(got, 0xa5, bytes), "candidate guards")) return 2;
        for (int b = start; b < start + rows; b += 128) {
            const int n = std::min(128, start + rows - b);
            for (int cols : {N, D}) {
                const auto* in = cols == N ? de : dh;
                if (!ck(cudaMemcpy(tmp, in + b * cols, n * cols * 4, cudaMemcpyDeviceToDevice), "stage")) return 2;
                rms_rows(tmp, cols == N ? dwe : dwh, n, cols, cols, eps, nullptr);
                to_f16(tmp, ref + (cols == N ? 0 : total * N) + b * cols, n * cols, nullptr);
            }
            draft_rows_f16(de + b * N, dh + b * D, dwe, dwh, got + b * N,
                           got + total * N + b * D, n, eps, nullptr);
        }
        if (!ck(cudaDeviceSynchronize(), "draft rows")) return 2;
        std::vector<uint16_t> a(bytes / 2), b(bytes / 2);
        if (!ck(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost), "reference") ||
            !ck(cudaMemcpy(b.data(), got, bytes, cudaMemcpyDeviceToHost), "candidate")) return 2;
        if (a != b) {
            std::fprintf(stderr, "FAIL: draft rows %d first difference %td\n", rows,
                         std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin());
            return 1;
        }
    }
    // With E-9's projection outputs as the sources, compare all three inputs to
    // downstream GEMMs (the BF16 image, its FP32 scales and final FP16 mix).
    // Same offsets and short last batches, no reference/candidate buffer alias.
    constexpr int HC = D / N;
    if (strata::core::kCompiledGeometry.n_embd == N && strata::core::kCompiledGeometry.hc == HC) {
        std::vector<float> gate(total * D);
        fill(gate, rng, 3.f);
        auto *dg = up(gate), *mix = dalloc<float>(total * N);
        auto *sr = dalloc<float>(total * HC), *sv = dalloc<float>(total * HC);
        for (int rows : {1, 63, 64, 65, 127, 257, 319}) {
            const size_t bytes = total * (N + D) * 2, scales = total * HC * 4;
            if (!ck(cudaMemset(ref, 0xa5, bytes), "HC reference guard") ||
                !ck(cudaMemset(got, 0xa5, bytes), "HC view guard") ||
                !ck(cudaMemset(sr, 0x5a, scales), "HC scale reference guard") ||
                !ck(cudaMemset(sv, 0x5a, scales), "HC scale view guard")) return 2;
            for (int b = start; b < start + rows; b += 128) {
                const int n = std::min(128, start + rows - b);
                const auto *hidden = dh + b * D, *embed = de + b * N, *g = dg + b * D;
                const int off = total * N + b * D;
                // Poison active output spans differently: even paired missing stores must fail.
                if (!ck(cudaMemset(got + off, 0x6b, n * D * 2), "HC image poison") ||
                    !ck(cudaMemset(got + b * N, 0x6b, n * N * 2), "HC mix poison") ||
                    !ck(cudaMemset(sv + b * HC, 0x6b, n * HC * 4), "HC scale poison")) return 2;
                strata::kernels::add_streams_broadcast(hidden, embed, tmp, N, HC, n, nullptr);
                gr_norm_rs(tmp, dwh, eps, sr + b * HC, ref + off, n, nullptr);
                gr_mix_r(tmp, sr + b * HC, dwh, g, mix, nullptr, n, nullptr, ref + b * N);
                draft_hc_norm(hidden, embed, dwh, eps, sv + b * HC, got + off, n, nullptr);
                draft_hc_mix(hidden, embed, sv + b * HC, dwh, g, got + b * N, n, nullptr);
            }
            if (!ck(cudaDeviceSynchronize(), "E-9 HC view")) return 2;
            std::vector<uint16_t> a(bytes / 2), b(bytes / 2);
            std::vector<uint32_t> ar(total * HC), br(total * HC);
            if (!ck(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost), "reference") ||
                !ck(cudaMemcpy(b.data(), got, bytes, cudaMemcpyDeviceToHost), "candidate") ||
                !ck(cudaMemcpy(ar.data(), sr, scales, cudaMemcpyDeviceToHost), "reference rs") ||
                !ck(cudaMemcpy(br.data(), sv, scales, cudaMemcpyDeviceToHost), "candidate rs")) return 2;
            if (a != b || ar != br) {
                std::fprintf(stderr, "FAIL: E-9 HC view %d first image/scale difference %td/%td\n", rows,
                             std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin(),
                             std::mismatch(ar.begin(), ar.end(), br.begin()).first - ar.begin());
                return 1;
            }
        }
        for (auto* p : {dg, mix, sr, sv}) (void) cudaFree(p);
        std::puts("PASS: E-9 HC broadcast view, scale and mix images");
    }
    for (auto* p : {de, dh}) {
        const auto& v = p == de ? e : h;
        std::vector<float> snapshot(v.size());
        if (!ck(cudaMemcpy(snapshot.data(), p, v.size() * 4, cudaMemcpyDeviceToHost), "source")) return 2;
        if (std::memcmp(v.data(), snapshot.data(), v.size() * 4) != 0) return 1;
    }
    for (auto* p : {de, dh, dwe, dwh, tmp}) (void) cudaFree(p);
    (void) cudaFree(ref); (void) cudaFree(got);
    std::puts("PASS: E-9 paired FP16 rows, source and guards");
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::prefill;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
#if defined(STRATA_WMMA_GFX11)
    if (argc > 1 && std::string(argv[1]) == "--query-suffix") return query_suffix_parity();
#endif
    if (argc > 1 && std::string(argv[1]) == "--shared-angles") return shared_angles_parity();
    if (argc > 1 && std::string(argv[1]) == "--draft-rows") return draft_rows_parity();
#endif
    if (!legacy_split_gate_parity()) return 1;
    if (argc > 1 && std::string(argv[1]) == "--legacy-layout") {
        std::puts("QSA legacy fallback layout PASS");
        return 0;
    }
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const bool pair = argc > 1 && std::string(argv[1]) == "--pair-reload";
    if (pair) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        cudaDeviceProp prop{};
        if (!ck(cudaGetDeviceProperties(&prop, 0), "device properties")) return 2;
        if (!strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
        if (setenv("STRATA_PF_QSA_PAIR_RELOAD", "1", 1) != 0 ||
            setenv("STRATA_ROPE_TABLE", "0", 1) != 0) return 2;
#else
        return 77;
#endif
    }
    const strata::kernels::RopeScaling& rs = strata::kernels::rope_scaling();
    const int64_t TMAX = 8191;
    constexpr int64_t Heads = strata::core::kCompiledGeometry.n_head;
    constexpr int64_t HeadDim = strata::core::kCompiledGeometry.head_dim;
    constexpr int64_t W = Heads * HeadDim, Full = 2 * W;
    std::mt19937 rng(12345);
    std::vector<float> hqf((size_t) TMAX * Full), hk((size_t) TMAX * 512), hqi((size_t) TMAX * 512), wq(256), wk(256), wi(128);
    fill(hqf, rng, 2.0f);
    fill(hk, rng, 3.0f);
    fill(hqi, rng, 1.5f);
    for (float& x : wq) x = 0.5f + std::abs(std::normal_distribution<float>(0.0f, 1.0f)(rng));
    for (float& x : wk) x = 0.5f + std::abs(std::normal_distribution<float>(0.0f, 1.0f)(rng));
    for (float& x : wi) x = 0.5f + std::abs(std::normal_distribution<float>(0.0f, 1.0f)(rng));
    // a few rows with large and tiny magnitudes, and an all-zero row (rsqrt(eps))
    for (int d = 0; d < 256; ++d) { hqf[(size_t) 3 * Full + 512 * 5 + d] = 0.0f; hqf[(size_t) 4 * Full + d] *= 1e4f; hk[(size_t) 7 * 512 + d] *= 1e-6f; }
    float *dqf = dalloc<float>(hqf.size()), *dk0 = dalloc<float>(hk.size()), *dk1 = dalloc<float>(hk.size()),
          *dq0 = dalloc<float>((size_t) TMAX * W), *dq1 = dalloc<float>((size_t) TMAX * W),
          *di0 = dalloc<float>(hqi.size()), *di1 = dalloc<float>(hqi.size()), *dwq = dalloc<float>(256), *dwk = dalloc<float>(256),
          *dwi = dalloc<float>(128);
    if (!ck(cudaMemcpy(dqf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice), "up") ||
        !ck(cudaMemcpy(dwq, wq.data(), 1024, cudaMemcpyHostToDevice), "up") ||
        !ck(cudaMemcpy(dwk, wk.data(), 1024, cudaMemcpyHostToDevice), "up") ||
        !ck(cudaMemcpy(dwi, wi.data(), 512, cudaMemcpyHostToDevice), "up"))
        return 1;
    const float eps = 1e-6f;
    int fails = 0;
    const int64_t Ts[] = {1, 2, 7, 31, 33, 64, 257, 1000, 2048, 4093, 8191};
    const int64_t P0s[] = {0, 5, 4093, 131071, 1040385};
    for (int64_t T : Ts) {
        for (int64_t p0 : P0s) {
            // old chain
            if (!ck(cudaMemset(dq0, 0xff, (size_t) T * W * 4), "poison") ||
                !ck(cudaMemset(dq1, 0xff, (size_t) T * W * 4), "poison") ||
                !ck(cudaMemcpy(dk0, hk.data(), (size_t) T * 512 * 4, cudaMemcpyHostToDevice), "up") ||
                !ck(cudaMemcpy(dk1, hk.data(), (size_t) T * 512 * 4, cudaMemcpyHostToDevice), "up") ||
                !ck(cudaMemcpy(di0, hqi.data(), (size_t) T * 512 * 4, cudaMemcpyHostToDevice), "up") ||
                !ck(cudaMemcpy(di1, hqi.data(), (size_t) T * 512 * 4, cudaMemcpyHostToDevice), "up"))
                return 1;
            split_q(dqf, dq0, T, nullptr);
            rms_rows(dq0, dwq, T * Heads, HeadDim, HeadDim, eps, nullptr);
            rope(dq0, T, Heads, HeadDim, W, p0, rs, nullptr);
            rms_rows(dk0, dwk, T * 2, 256, 256, eps, nullptr);
            rope(dk0, T, 2, 256, 512, p0, rs, nullptr);
            rms_rows(di0, dwi, T * 4, 128, 128, eps, nullptr);
            rope(di0, T, 4, 128, 512, p0, rs, nullptr);
            // fused
            const auto qpath = rms_rope_rows(dqf, Full, 2 * HeadDim, dq1, W, dwq, T, Heads, HeadDim, eps, p0, rs, nullptr);
            const auto kpath = rms_rope_rows(dk1, 512, 256, dk1, 512, dwk, T, 2, 256, eps, p0, rs, nullptr);
            const auto ipath = rms_rope_rows(di1, 512, 128, di1, 512, dwi, T, 4, 128, eps, p0, rs, nullptr);
            if (pair && (qpath != QsaRopeRowsPath::PairReload || kpath != QsaRopeRowsPath::PairReload ||
                         ipath != QsaRopeRowsPath::PairReload)) {
                std::fputs("FAIL: requested pair-reload path did not run\n", stderr);
                return 1;
            }
            if (!ck(cudaDeviceSynchronize(), "sync")) return 1;
            size_t f0 = 0, f1 = 0, f2 = 0;
            const size_t nq = diffs(download(dq0, (size_t) T * W), download(dq1, (size_t) T * W), f0);
            const size_t nk = diffs(download(dk0, (size_t) T * 512), download(dk1, (size_t) T * 512), f1);
            const size_t ni = diffs(download(di0, (size_t) T * 512), download(di1, (size_t) T * 512), f2);
            // the poison must be gone everywhere in the fused query output
            const std::vector<float> q1 = download(dq1, (size_t) T * W);
            size_t nan = 0;
            for (float x : q1) nan += x != x;
            const bool ok = nq == 0 && nk == 0 && ni == 0 && nan == 0;
            if (!ok) ++fails;
            std::printf("T %5lld p0 %6lld  q diff %zu (first %lld)  k diff %zu (first %lld)  idx diff %zu (first %lld)  NaN %zu  %s\n",
                        (long long) T, (long long) p0, nq, (long long) f0, nk, (long long) f1, ni, (long long) f2, nan, ok ? "OK" : "FAIL");
        }
    }
    if (pair) {
        constexpr int64_t H = 16, D = 256, in_ts = 2 * H * D, out_ts = H * D;
        for (const int64_t T : {1, 33, 257, 8191}) {
            // Explicit Swift 16-head Q layout independent of the build's profile.
            const int64_t p0 = 1048576 - T;
            std::vector<float> h(size_t(T * out_ts));
            for (int64_t j = 0; j < T * H; ++j)
                std::copy_n(hqf.data() + j * 2 * D, D, h.data() + j * D);
            if (!ck(cudaMemcpy(dq0, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "Swift Q reference")) return 1;
            rms_rows(dq0, dwq, T * H, D, D, eps, nullptr);
            rope(dq0, T, H, D, out_ts, p0, rs, nullptr);
            if (rms_rope_rows(dqf, in_ts, 2 * D, dq1, out_ts, dwq, T, H, D, eps, p0, rs, nullptr) !=
                QsaRopeRowsPath::PairReload || !ck(cudaDeviceSynchronize(), "Swift Q sync")) return 1;
            size_t first = 0;
            if (diffs(download(dq0, h.size()), download(dq1, h.size()), first) != 0) ++fails;
        }
        // Shifted overlap is not declared a disjoint fast-path transform.
        if (!ck(cudaMemcpy(dk1, hk.data(), 256 * sizeof(float), cudaMemcpyHostToDevice), "overlap reference")) return 1;
        if (rms_rope_rows(dk1, 256, 256, dk1 + 1, 256, dwk, 1, 1, 256, eps, 0, rs, nullptr) !=
            QsaRopeRowsPath::Staged || !ck(cudaDeviceSynchronize(), "staged overlap sync")) return 1;
    }
    if (bench) {
        cudaEvent_t a = nullptr, b = nullptr;
        if (!ck(cudaEventCreate(&a), "event a") || !ck(cudaEventCreate(&b), "event b")) {
            (void) cudaEventDestroy(a); (void) cudaEventDestroy(b);
            return 1;
        }
        for (int64_t T : {(int64_t) 2048, (int64_t) 8191}) {
            auto time = [&](auto&& fn) {
                for (int i = 0; i < 3; ++i) fn();
                if (!ck(cudaEventRecord(a), "event a")) return 0.0f;
                for (int i = 0; i < 20; ++i) fn();
                if (!ck(cudaEventRecord(b), "event b") || !ck(cudaEventSynchronize(b), "event sync")) return 0.0f;
                float ms = 0;
                if (!ck(cudaEventElapsedTime(&ms, a, b), "elapsed")) return 0.0f;
                return ms / 20.0f;
            };
            const float old_ms = time([&] {
                split_q(dqf, dq0, T, nullptr);
                rms_rows(dq0, dwq, T * Heads, HeadDim, HeadDim, eps, nullptr);
                rope(dq0, T, Heads, HeadDim, W, 100, rs, nullptr);
                rms_rows(dk0, dwk, T * 2, 256, 256, eps, nullptr);
                rope(dk0, T, 2, 256, 512, 100, rs, nullptr);
                rms_rows(di0, dwi, T * 4, 128, 128, eps, nullptr);
                rope(di0, T, 4, 128, 512, 100, rs, nullptr);
            });
            const float new_ms = time([&] {
                rms_rope_rows(dqf, Full, 2 * HeadDim, dq1, W, dwq, T, Heads, HeadDim, eps, 100, rs, nullptr);
                rms_rope_rows(dk1, 512, 256, dk1, 512, dwk, T, 2, 256, eps, 100, rs, nullptr);
                rms_rope_rows(di1, 512, 128, di1, 512, dwi, T, 4, 128, eps, 100, rs, nullptr);
            });
            std::printf("bench T %lld: chain %.3f ms, fused %.3f ms (x%.2f) per QSA layer\n", (long long) T, old_ms, new_ms,
                        new_ms > 0.0f ? old_ms / new_ms : 0.0f);
        }
        (void) cudaEventDestroy(a);
        (void) cudaEventDestroy(b);
    }
    for (float* p : {dqf, dk0, dk1, dq0, dq1, di0, di1, dwq, dwk, dwi}) (void) cudaFree(p);
    std::printf(fails == 0 ? "ALL OK\n" : "%d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
