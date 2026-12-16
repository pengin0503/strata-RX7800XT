// Exact FP16 and planar HC Up versus canonical BF16 through the real RDNA
// verifier reader. Synthetic, gfx1101 only; exit 77 means no evidence.
#include "strata/core/geometry.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/hc_fp16.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
static void ck(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "HC FP16: %s\n", hipGetErrorString(e));
    std::exit(1);
}
template<class T> struct Device {
    T* ptr = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(hipMalloc(&ptr, n * sizeof(T))); }
    ~Device() { ck(hipFree(ptr)); }
    Device(Device const&) = delete;
    void upload(const std::vector<T>& v) {
        if (v.size() != n) std::abort();
        ck(hipMemcpy(ptr, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    void append(std::vector<unsigned char>& bytes) {
        const auto prev = bytes.size();
        bytes.resize(prev + n * sizeof(T));
        ck(hipMemcpy(bytes.data() + prev, ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    }
};
int main(int argc, char** argv) {
    const bool paired_down = argc == 2 && std::strcmp(argv[1], "--down-pair") == 0;
    const bool paired_up = argc == 2 && std::strcmp(argv[1], "--up-pair") == 0;
    const bool mtp_kv_only = argc == 2 && std::strcmp(argv[1], "--mtp-kv-only") == 0;
    const bool fold = argc == 2 && std::strcmp(argv[1], "--fold-once") == 0;
    // Also exercise exact mirror and compact Up when the same reader is
    // admissible; variant 1 keeps the ordinary BF16 Up pointer.
    const bool mtp_compact = argc == 2 && std::strcmp(argv[1], "--mtp-compact") == 0;
    const bool mixed_fused = mtp_compact && std::getenv("STRATA_GR_BF16_FUSED") &&
        !std::strcmp(std::getenv("STRATA_GR_BF16_FUSED"), "1");
    const bool exact = mtp_compact || fold || (argc == 2 && std::strcmp(argv[1], "--exact-q8") == 0);
    if (argc > 1 && !paired_down && !paired_up && !exact && !mtp_kv_only) return 1;
    if (setenv("STRATA_RDNA_GR_UP_PAIR", "0", 1) || setenv("STRATA_RDNA_GR_DOWN_PAIR", "0", 1) ||
        setenv("STRATA_QFUSE_HC_LOCAL", "1", 1)) return 1;
    int gpus = 0;
    const auto ec = hipGetDeviceCount(&gpus);
    if (ec == hipErrorNoDevice || (ec == hipSuccess && gpus == 0)) return 77;
    ck(ec);
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    if (!rdna_gr_up_fp16_supported()) {
        std::fprintf(stderr, "HC FP16: the test requires STRATA_GR_RDNA=1\n");
        return 1;
    }
    constexpr auto geometry = strata::core::kCompiledGeometry;
    if (paired_down || paired_up || exact || mtp_kv_only) {
        if (geometry.n_embd != 2048 || geometry.hc != 4 || geometry.hc_lr != 256) return 77;
        if (setenv("STRATA_RDNA_GR_DOWN_RW", "2", 1) != 0 || setenv("STRATA_DISPATCH_STATS", "1", 1) != 0)
            return 1;
        unsetenv("STRATA_DISPATCH_REPORT");
    }
    if (exact) {
        // A down-paired experiment may keep the previous mirror policy,
        // but cannot enter the compact path even in a one-token window.
        if (!rdna_gr_up_exact_q8_supported(true) || setenv("STRATA_RDNA_GR_DOWN_PAIR", "1", 1) ||
            !rdna_gr_up_exact_q8_supported() || rdna_gr_up_exact_q8_supported(true) ||
            setenv("STRATA_RDNA_GR_DOWN_PAIR", "0", 1)) return 1;
    }
    if (mixed_fused) fused_gr_check();  // allocate the barrier before graph capture
    const auto dispatches = [paired_up, exact, fold, mixed_fused](int rows) {
        const auto j = strata::dispatch::Stats::get().json();
        const auto key = fold ?
            j.find("\"cat\": 3, \"var\": 49, \"type\": 1, \"ncols\": " + std::to_string(rows) +
                   ", \"n_in\": 256, \"n_out\": 8192") :
            exact ?
            j.find("\"cat\": 3, \"var\": " + std::to_string(mixed_fused && rows >= 2 && rows <= 4 ? 54 : 46) +
                   ", \"type\": 1, \"ncols\": " + std::to_string(rows) + ", \"n_in\": 256, \"n_out\": 8192") :
            paired_up ?
            j.find("\"cat\": 3, \"var\": 45, \"type\": 1, \"ncols\": " + std::to_string(rows) +
                   ", \"n_in\": 256, \"n_out\": 8192") :
            j.find("\"cat\": 3, \"var\": 44, \"type\": 1, \"ncols\": 1, \"n_in\": 8192, \"n_out\": 256");
        if (key == std::string::npos) return 0ull;
        const auto count = j.find("\"n\": ", key);
        if (count == std::string::npos) std::abort();
        return std::strtoull(j.c_str() + count + 5, nullptr, 10);
    };
    constexpr int N = int(geometry.n_embd), HC = int(geometry.hc), LR = int(geometry.hc_lr),
                  D = N * HC, TM = kFusedGrMaxT, QB = N / 32 * 36;
    std::mt19937 rng(0x1101);
    auto activations = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = float(int(rng() & 8191) - 4096) / 4096.f;
        return v;
    };
    auto weights = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& w : v) w = uint16_t((rng() & 0x807f) | ((110 + rng() % 11) << 7));
        return v;
    };
    const auto hr = activations(TM * D), hb = activations(TM * N), hi = activations(TM * HC);
    auto hn = activations(D);
    for (auto& v : hn) v += 1.0f;
    auto wd = weights(D * LR);
    const auto wi = weights(D * HC);
    auto wu = weights(D * LR);
    wu[0] = 0x0000; wu[1] = 0x8000; wu[2] = 0x3380; wu[3] = 0xb380;  // ±0 and ±min half subnormal
    std::vector<uint8_t> mirror;
    if (exact) {
        // Independent oracle: materialize the canonical BF16 before the
        // upload. Deliberately include signed zeros and half subnormals.
        mirror.resize(wu.size() + wu.size()/16);
        const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x3ff, 0x83ff, 0x400, 0x8400};
        for (size_t b = 0; b < wu.size()/32; ++b) {
            const uint16_t d = b % 31 == 0 ? edge[b % 8] : uint16_t((rng() & 0x83ff) | ((2 + rng() % 3) << 10));
            std::memcpy(mirror.data() + wu.size() + 2*b, &d, 2);
            for (int j = 0; j < 32; ++j) {
                const size_t i = b*32 + j;
                mirror[i] = uint8_t(rng());
                wu[i] = bf16_from_f32(f32_from_f16(d) * float(int8_t(mirror[i])));
            }
        }
    }
    std::vector<uint8_t> down_mirror;
    if (fold) {
        down_mirror.resize(wd.size() + wd.size()/16);
        for (size_t b = 0; b < wd.size()/32; ++b) {
            const uint16_t h = b % 31 == 0 ? uint16_t((b & 1u) << 15)
                : uint16_t((rng() & 0x83ffu) | ((1u + rng() % 4u) << 10));
            std::memcpy(down_mirror.data() + wd.size() + 2*b, &h, 2);
            for (size_t j = 0; j < 32; ++j) {
                const size_t i = b*32 + j;
                const uint8_t q = uint8_t(rng());
                down_mirror[i] = q;
                wd[i] = bf16_from_f32(f32_from_f16(h) * float(q < 128 ? q : int(q) - 256));
            }
        }
    }
    auto hw = wu;
    if (!exact && !hc_fp16::convert_matrix(hw.data(), hw.size())) std::abort();
    Device<float> stage(fold ? D * TM + 8 : 1);
    Device<float> R(hr.size()), bo(hb.size()), inj(hi.size()), norm(hn.size()), scratch(D * TM),
                  lo(LR * TM), rs(HC * TM), io(HC * TM), mix(N * TM + 1);
    Device<uint16_t> down(wd.size()), up(wu.size()), inject(wi.size()), packed(hw.size()), converted(hw.size() + 16);
    Device<uint8_t> quant(QB * TM), native(QB * TM);
    Device<unsigned> qcnt(N / 32);
    Device<uint8_t> view(exact ? mirror.size() : 1);
    if (exact) view.upload(mirror);
    Device<uint8_t> exact_down(fold ? down_mirror.size() : 1);
    if (fold) exact_down.upload(down_mirror);
    bo.upload(hb); inj.upload(hi); norm.upload(hn);
    down.upload(wd); up.upload(wu); inject.upload(wi); packed.upload(hw);
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (mtp_kv_only) {
        // Both front graphs keep their widths and all live outputs. The MTP
        // K/V-only call passes null injection weights and destination.
        if (!rdna_gr_up_exact_q8_supported(true)) return 1;
        for (int rows = 1; rows <= TM; ++rows) for (bool use_q8 : {false, true}) {
            std::vector<unsigned char> ref;
            for (bool omit : {false, true}) {
                R.upload(hr);
                for (auto* p : {&lo, &rs, &io, &mix, &scratch})
                    ck(hipMemsetAsync(p->ptr, 0xa5, p->n * sizeof(float), stream));
                ck(hipMemsetAsync(quant.ptr, 0xa5, quant.n, stream));
                ck(hipMemsetAsync(qcnt.ptr, 0, qcnt.n * sizeof(unsigned), stream));
                FusedGrArgs a[TM];
                for (int t = 0; t < rows; ++t) {
                    a[t].R = R.ptr + t * D;
                    a[t].w_norm = norm.ptr; a[t].w_down = down.ptr; a[t].w_up = up.ptr;
                    a[t].w_inject = omit ? nullptr : inject.ptr;
                    a[t].lo = lo.ptr + t * LR; a[t].rs = rs.ptr + t * HC;
                    a[t].inject_out = omit ? nullptr : io.ptr + t * HC;
                    a[t].mixed = mix.ptr + t * N;
                    if (use_q8) a[t].q8_mixed = quant.ptr + t * QB;
                }
                hipGraph_t graph{};
                hipGraphExec_t exec{};
                ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                const bool wrote_q8 = fused_gr_read_multi(a, rows, scratch.ptr, stream);
                ck(hipStreamEndCapture(stream, &graph));
                ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                ck(hipGraphLaunch(exec, stream));
                ck(hipStreamSynchronize(stream));
                ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph));
                std::vector<unsigned char> have, inj_bytes;
                R.append(have); lo.append(have); rs.append(have); mix.append(have); quant.append(have);
                io.append(inj_bytes);
                const bool untouched = inj_bytes == std::vector<unsigned char>(inj_bytes.size(), 0xa5);
                if (wrote_q8 != use_q8 || untouched != omit || (omit && ref != have)) {
                    std::fprintf(stderr, "MTP K/V-only HC: mismatch rows=%d q8=%d omit=%d\n",
                                 rows, int(use_q8), int(omit));
                    return 1;
                }
                if (!omit) ref.swap(have);
            }
        }
        ck(hipStreamDestroy(stream));
        std::puts("MTP K/V-only HC: exact captured R, RMS, low rank, mixed and Q8_1; injection untouched");
        return 0;
    }
    {
        // Bracket the one-matrix stream scratch with 16-byte guards.
        ck(hipMemsetAsync(converted.ptr, 0xa5, converted.n * sizeof(uint16_t), stream));
        if (exact) hc_exact_q8_to_bf16(view.ptr, converted.ptr + 8, hw.size(), stream);
        else hc_exact_fp16_to_bf16(packed.ptr, converted.ptr + 8, hw.size(), stream);
        ck(hipStreamSynchronize(stream));
        std::vector<unsigned char> reverted;
        converted.append(reverted);
        std::vector<unsigned char> expected(reverted.size(), 0xa5);
        std::memcpy(expected.data() + 16, wu.data(), wu.size() * sizeof(uint16_t));
        if (reverted != expected) {
            std::fprintf(stderr, "HC: the prefill view did not recover BF16 bytes or corrupted a guard\n");
            return 1;
        }
    }
    for (int rows = 1; rows <= TM; ++rows) for (bool apply : {false, true}) for (bool use_inject : {false,true})
        for (bool paired_f16 : {false, true}) for (int mode = 0; mode <= (fold ? 4 : 3); ++mode) {
            if (!mtp_compact && rows > 3 && rows != TM) continue;
            if (!paired_up && (paired_f16 || (!exact && mode > 1))) continue;
            // No output; ordinary counters; reversed MTP destinations;
            // misaligned counter-free stream fallback (3) and folded (4).
            const bool use_q8 = mode != 0, counter = mode == 1;
            const auto slot = [=](int t) { return mode == 2 ? rows - 1 - t : t; };
            float* const mixed = mix.ptr + (mode >= 3 ? 1 : 0);
            std::vector<unsigned char> oracle;
            // 0: canonical. Fold adds a canonical comparison before the
            // exact-Q8 mirror and compact (no canonical Up address) cases.
            const int last = exact && (rows == 1 || mtp_compact || (fold && rows <= 3)) && mode != 3
                ? (fold ? 3 : 2) : 1;
            // In T1 add exact Down and one misaligned-view fallback.
            for (int variant = 0; variant <= last + (fold ? (rows == 1 ? 6 : 4) : 0); ++variant) {
                const bool stage_try = fold && variant > last;
                const bool f16 = paired_up ? paired_f16 : variant && !paired_down && !exact;
                // Wider mirrors keep canonical Up. The new multi-row reader
                // must run only for the genuinely omitted Up plane.
                const bool active = exact && variant && mode != 3 &&
                    (rows <= (fold ? 3 : 1) || (mtp_compact && variant == 2));
                if (exact && setenv("STRATA_RDNA_GR_STREAM", mode == 3 ? "1" : "0", 1)) return 1;
                if (paired_down &&
                    setenv("STRATA_RDNA_GR_DOWN_PAIR", variant ? "1" : "0", 1) != 0) return 1;
                if (paired_up &&
                    setenv("STRATA_RDNA_GR_UP_PAIR", variant ? "1" : "0", 1) != 0) return 1;
                const auto before = paired_down || paired_up || exact ? dispatches(rows) : 0;
                R.upload(hr);
                if (paired_down || fold) ck(hipMemsetAsync(scratch.ptr, 0xa5, scratch.n * sizeof(float), stream));
                ck(hipMemsetAsync(lo.ptr, 0xa5, lo.n * sizeof(float), stream));
                ck(hipMemsetAsync(rs.ptr, 0xa5, rs.n * sizeof(float), stream));
                ck(hipMemsetAsync(io.ptr, 0xa5, io.n * sizeof(float), stream));
                ck(hipMemsetAsync(mix.ptr, 0xa5, mix.n * sizeof(float), stream));
                ck(hipMemsetAsync(quant.ptr, 0xa5, quant.n, stream));
                ck(hipMemsetAsync(qcnt.ptr, 0, qcnt.n * sizeof(unsigned), stream));
                if (stage_try) ck(hipMemsetAsync(stage.ptr, 0xa5, stage.n * sizeof(float), stream));
                FusedGrArgs a[TM];
                for (int t = 0; t < rows; ++t) {
                    a[t].R = a[t].R_out = R.ptr + t * D; a[t].apply = apply;
                    a[t].bo_prev = bo.ptr + t * N; a[t].inj_prev = inj.ptr + t * HC;
                    a[t].w_norm = norm.ptr; a[t].w_down = down.ptr;
                    a[t].w_up = f16 ? packed.ptr : up.ptr; a[t].up_fp16 = f16;
                    if (exact && !stage_try && variant > int(fold)) {
                        a[t].up_exact_q8 = true;
                        a[t].q8_up = view.ptr;
                        if (variant == 2 + int(fold)) a[t].w_up = nullptr;
                    }
                    a[t].w_inject = use_inject ? inject.ptr : nullptr;
                    a[t].lo = lo.ptr + t * LR; a[t].rs = rs.ptr + t * HC; a[t].inject_out = io.ptr + t * HC;
                    a[t].mixed = mixed + t * N;
                    if (use_q8) { a[t].q8_mixed = quant.ptr + slot(t) * QB; a[t].q8_cnt = counter ? qcnt.ptr : nullptr; }
                }
                // Both comparisons include a real captured and replayed
                // command, following the executable path under test.
                const bool capture = (paired_up || exact || rows == (paired_down ? 1 : 3)) && use_q8 && apply;
                hipGraph_t graph{};
                hipGraphExec_t exec{};
                if (capture) ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                bool folded = true;  // Must be cleared on fallback, even for wider windows.
                HcInputStage input{stage_try ? stage.ptr + 4 : nullptr, size_t(rows) * D, true};
                if (stage_try) {
                    constexpr auto dp = HcInputStage::kDownPair, uq = HcInputStage::kLocalQ8;
                    const unsigned k = unsigned(variant - last - 1);
                    if (k < 4) input.requested = ((k & 1u) ? dp : 0) | ((k & 2u) ? uq : 0);
                    else input.exact_down = exact_down.ptr + unsigned(k == 5);
                }
                const bool wrote = stage_try
                    ? fused_gr_read_multi_staged(a, rows, scratch.ptr, stream, nullptr, 0, &folded, input)
                    : fused_gr_read_multi(a, rows, scratch.ptr, stream, nullptr, 0,
                                          fold && variant ? &folded : nullptr);
                const auto expected_mods = input.issued
                    ? (input.requested & ((rows == 1 ? HcInputStage::kDownPair : 0) |
                                          (use_q8 ? HcInputStage::kLocalQ8 : 0))) |
                      (input.exact_down == exact_down.ptr ? HcInputStage::kExactDown : 0) : 0;
                if (input.applied != expected_mods) {
                    std::fprintf(stderr, "HC input mods: T=%d mode=%d inject=%d issued=%d got=%u expected=%u\n",
                                 rows, mode, use_inject, input.issued, input.applied, expected_mods);
                    return 1;
                }
                if (stage_try && input.issued != (active && use_inject)) {
                    std::fprintf(stderr, "HC input: dispatch mismatch T=%d mode=%d inject=%d\n", rows, mode, use_inject);
                    return 1;
                }
                if (fold && variant && folded != active) {
                    std::fprintf(stderr, "HC fold: dispatch mismatch T=%d mode=%d variant=%d\n", rows, mode, variant);
                    return 1;
                }
                if (exact && dispatches(rows) - before != unsigned(active)) {
                    std::fprintf(stderr, "HC exact Q8: wrong dispatch T=%d mode=%d variant=%d\n", rows, mode, variant);
                    return 1;
                }
                if ((paired_down || paired_up) && dispatches(rows) - before !=
                    (variant && rows <= (paired_up ? 3 : 1) ? 1u : 0u)) {
                    std::fprintf(stderr, "HC: incorrect paired dispatch T=%d variant=%d\n", rows, variant);
                    return 1;
                }
                if (capture) {
                    ck(hipStreamEndCapture(stream, &graph));
                    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    ck(hipGraphLaunch(exec, stream));
                }
                if ((paired_up || exact) && use_q8) {
                    ck(hipMemsetAsync(native.ptr, 0xa5, native.n, stream));
                    for (int t = 0; t < rows; ++t)
                        native_quantize_q8_1(mixed + t * N, native.ptr + slot(t) * QB, N, 1, stream);
                }
                ck(hipStreamSynchronize(stream));
                if (capture) { ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph)); }
                if (wrote != use_q8) std::abort();
                std::vector<unsigned char> have;
                R.append(have); lo.append(have); rs.append(have); io.append(have); mix.append(have); quant.append(have);
                if ((paired_up || exact) && use_q8) {
                    std::vector<unsigned char> reference, counters;
                    native.append(reference);
                    qcnt.append(counters);
                    if (std::memcmp(have.data() + have.size() - quant.n, reference.data(), quant.n) ||
                        counters != std::vector<unsigned char>(counters.size(), 0)) {
                        std::fprintf(stderr, "HC Up Q8 mismatch T=%d mode=%d variant=%d\n", rows, mode, variant);
                        return 1;
                    }
                }
                if (stage_try) {
                    std::vector<unsigned char> bytes;
                    stage.append(bytes);
                    const size_t end = input.issued ? (4 + input.elements) * sizeof(float) : 0;
                    for (size_t j = 0; j < bytes.size(); ++j)
                        if ((j < 4 * sizeof(float) || j >= end) && bytes[j] != 0xa5) {
                            std::fprintf(stderr, "HC input: clobbered inactive byte %zu, T=%d\n", j, rows);
                            return 1;
                        }
                }
                if (fold && active) {
                    // The group scratch is often immediately followed by
                    // another live group. Check every byte beyond the gate plane.
                    std::vector<unsigned char> bytes;
                    scratch.append(bytes);
                    const size_t used = size_t(rows) * (2 * HC * (LR + HC) + 3 * HC) * sizeof(float);
                    for (size_t j = used; j < bytes.size(); ++j) {
                        if (bytes[j] != 0xa5) {
                            std::fprintf(stderr, "HC fold: clobbered scratch byte %zu, T=%d\n", j, rows);
                            return 1;
                        }
                    }
                }
                if (paired_down) scratch.append(have);
                if (!variant) oracle.swap(have);
                else if (oracle != have) {
                    std::fprintf(stderr, "HC %s mismatch T=%d apply=%d inject=%d q8=%d\n",
                                 exact ? "Up exact Q8" : paired_up ? "Up pair" : paired_down ? "Down pair" : "Up FP16", rows, apply, use_inject, use_q8);
                    return 1;
                }
            }
        }
    ck(hipStreamDestroy(stream));
    std::puts(mtp_compact ? "HC compact MTP: T1..8, canonical mirror fallback, replay and Q8_1 bytes PASS" :
              fold ? "HC fold: T1..3 BF16 and paired input staging, T1 mirror, T1..3 compact, stream and wider fallback, graph and native Q8_1 PASS" :
              exact ? "HC Up exact Q8: compact prefill + T1 replay + canonical wider/stream fallback, graph and native Q8_1 PASS" :
              paired_up ? "HC Up pair: BF16/FP16, no-counter, unaligned, graph and native Q8_1 bytes PASS" :
              paired_down ? "HC Down pair: raw partials, state, graph and Q8_1 bytes PASS"
                          : "HC Up FP16: canonical BF16 prefill, state, graph and Q8_1 bytes PASS");
}
