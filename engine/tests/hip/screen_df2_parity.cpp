// Standalone gfx1101 probe, no model required. Compares the corrected
// shortlist path against itself, NOT against a full-vocabulary argmax.
#include "strata/kernels/dflash2.hpp"
#include "strata/core/df2_host_log.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/head_screen_2bit.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include <hip/hip_runtime.h>
#include "../../src/kernels/cuda/head_screen_parity.hpp"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CHECK(e) do { if (!(e)) { std::fprintf(stderr, "FAIL at %d: %s\n", __LINE__, #e); std::exit(1); } } while (0)
#define HIP(e) CHECK((e) == hipSuccess)

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { HIP(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
};

static void selector(hipStream_t s, std::mt19937& rng) {
    constexpr int width = 2048, rows = 8, count = width * rows;
    Buffer<float> x(count), dyn(rows * 512), base(2 * width), h(count), gamma(width), y(count), h_live(count), y_live(count);
    Buffer<uint8_t> q_live(count);
    Buffer<float> d_live(count / 32);
    Buffer<uint8_t> q(count), q_ref(count);
    Buffer<float> d(count / 32), d_ref(count / 32), h_seed(count), y_final(count);
    auto fill = [&](float* dest, int n, bool zero) {
        std::vector<float> v(n);
        for (auto& f : v) f = zero ? 0.f : float(int(rng() % 8193) - 4096) / 4096.f;
        HIP(hipMemcpy(dest, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
    };
    fill(base.ptr, 2 * width, false);
    fill(gamma.ptr, width, false);
    fill(dyn.ptr, rows * 512, false);
    for (int trial = 0; trial < 16; ++trial) {
        fill(x.ptr, count, trial == 0);
        fill(h.ptr, count, trial == 0);
        HIP(hipMemcpyAsync(h_live.ptr, h.ptr, count * sizeof(float), hipMemcpyDeviceToDevice, s));
        HIP(hipMemcpyAsync(h_seed.ptr, h.ptr, count * sizeof(float), hipMemcpyDeviceToDevice, s));
        k::df2_conv_rms_quant(x.ptr, dyn.ptr + 256, 512, base.ptr, h.ptr, gamma.ptr,
                              y.ptr, rows, width, 16, 1e-6f, q.ptr, d.ptr, s);
        for (int n = 1; n < rows; ++n) {
            k::df2_quant_rows(y.ptr + width, width, n, q_ref.ptr, d_ref.ptr, s);
            const int off = k::df2_selector_offset(true, true, width, width, n);
            auto equal = [&](const void* a, const void* b, size_t bytes) {
                std::vector<uint8_t> va(bytes), vb(bytes);
                HIP(hipMemcpyAsync(va.data(), a, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(vb.data(), b, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                CHECK(va == vb);
            };
            equal(q.ptr + off, q_ref.ptr, n * width);
            equal(d.ptr + off / 32, d_ref.ptr, n * width / 32 * sizeof(float));
            if (n == 1 + trial % 7) {
                for (const int begin : {0,1}) for (const bool planar : {false,true}) {
                    const int live = begin ? n : rows;
                    k::df2_swift_final_rms(x.ptr, dyn.ptr + 256, 512, base.ptr, h_seed.ptr, gamma.ptr,
                                          y_final.ptr, live, begin, 1e-6f,
                                          planar ? q_live.ptr : nullptr, planar ? d_live.ptr : nullptr, s);
                    equal(y.ptr + begin*width, y_final.ptr + begin*width, live*width*sizeof(float));
                    // The original residual remains intact for every row.
                    equal(h_seed.ptr, h_live.ptr, count*sizeof(float));
                    if (planar) {
                        equal(q.ptr + begin*width, q_live.ptr + begin*width, live*width);
                        equal(d.ptr + begin*width/32, d_live.ptr + begin*width/32, live*width/32*sizeof(float));
                    }
                }
                // The shortened final norm must still convolve row 1
                // with the real anchor row 0, not a rebased slice.
                k::df2_conv_rms_quant(x.ptr, dyn.ptr + 256, 512, base.ptr, h_live.ptr, gamma.ptr,
                                      y_live.ptr, n, width, 16, 1e-6f, q_live.ptr, d_live.ptr, s, 1);
                equal(y.ptr + width, y_live.ptr + width, n * width * sizeof(float));
                equal(h.ptr + width, h_live.ptr + width, n * width * sizeof(float));
                equal(q.ptr + width, q_live.ptr + width, n * width);
                equal(d.ptr + width / 32, d_live.ptr + width / 32, n * width / 32 * sizeof(float));
            }
        }
    }
}

static void screen(hipStream_t s, std::mt19937& rng, int top_k, bool swift = false) {
    constexpr int width = 2048, stripes = 16;
    const int rows = swift ? 248320 : 32768;
    std::vector<uint8_t> raw(rows * 8 * 210), q8(8 * 64 * 36);
    for (auto& v : raw) v = uint8_t(rng());
    for (size_t i = 208; i < raw.size(); i += 210) {
        raw[i] = uint8_t(rng());
        raw[i + 1] = 0x18; // positive finite FP16 scale
    }
    for (auto& v : q8) v = uint8_t(rng());
    for (size_t i = 0; i < q8.size(); i += 36) q8[i + 1] = 0x20;
    Buffer<uint8_t> weights(raw.size()), x(q8.size());
    Buffer<int32_t> ids(8);
    Buffer<uint32_t> flags(8 * stripes);
    HIP(hipMemcpy(weights.ptr, raw.data(), raw.size(), hipMemcpyHostToDevice));
    // Compare all eight switch combinations against the same reference.
    std::vector<int32_t> reference[8][2];
    std::vector<uint32_t> p1_reference[8][2];
    for (int variant = 0; variant < (swift ? 4 : 8); ++variant) {
        const int mode = swift ? (variant == 3 ? 6 : 2) : variant;
        CHECK(!setenv("STRATA_SWIFT_SCREEN_ROUTE", !swift || variant == 2 ? "2" : variant == 3 ? "3" : variant ? "1" : "0", 1));
        CHECK(!setenv("STRATA_HEAD_SCREEN_X_CACHE", mode & 4 ? "1" : "0", 1));
        CHECK(!setenv("STRATA_HEAD_SCREEN_WAVE_RESCORE", mode & 2 ? "1" : "0", 1));
        CHECK(!setenv("STRATA_HEAD_SCREEN_WAVE_PICK", mode & 1 ? "1" : "0", 1));
        auto* screen = k::head_screen_2bit_create(raw.data(), weights.ptr, width, rows, swift);
        CHECK(screen);
        const auto p1 = k::head_screen::parity_view(screen);
        CHECK(p1.scores && p1.ids && p1.top_ids && p1.top_scores && p1.count == rows / 256 * 4);
        for (int t = 1; t <= 8; ++t) {
            uint8_t route = 0;
            hipGraph_t graph;
            hipGraphExec_t exec;
            HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
            CHECK(k::head_screen_2bit_argmax(screen, nullptr, x.ptr, t, ids.ptr, s, flags.ptr, stripes, &route));
            HIP(hipStreamEndCapture(s, &graph));
            CHECK(route == k::head_screen::route(top_k, mode & 2, mode & 1, (mode & 4) && t >= 3 && t <= 6,
                    swift && (variant != 3 || (t >= 3 && t <= 6)) ? variant : 0));
            HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int trial = 0; trial < 2; ++trial) {
                if (trial) HIP(hipMemsetAsync(x.ptr, 0, q8.size(), s)); // all ties
                else HIP(hipMemcpyAsync(x.ptr, q8.data(), q8.size(), hipMemcpyHostToDevice, s));
                HIP(hipMemsetAsync(ids.ptr, 0xff, t * sizeof(int32_t), s));
                HIP(hipMemsetAsync(flags.ptr, 0xff, t * stripes * sizeof(uint32_t), s));
                HIP(hipGraphLaunch(exec, s));
                std::vector<int32_t> actual(t);
                std::vector<uint32_t> guards(t * stripes);
                // A matching final winner can hide different intermediate shortlists.
                const size_t n = t * p1.count;
                const size_t nk = size_t(top_k) * t;
                std::vector<uint32_t> candidates(n * 2 + nk * 2);
                HIP(hipMemcpyAsync(candidates.data() + 2*n, p1.top_scores, nk * sizeof(float), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(candidates.data() + 2*n + nk, p1.top_ids, nk * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(candidates.data(), p1.scores, n * sizeof(float), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(candidates.data() + n, p1.ids, n * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(actual.data(), ids.ptr, t * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(guards.data(), flags.ptr, guards.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                for (auto v : guards) CHECK(v == 0);
                for (auto id : actual) CHECK(id >= 0 && id < rows && (!trial || id == 0));
                if (!variant) p1_reference[t - 1][trial] = candidates;
                else CHECK(p1_reference[t - 1][trial] == candidates);
                if (!variant) reference[t - 1][trial] = actual;
                else CHECK(reference[t - 1][trial] == actual);
            }
            HIP(hipGraphExecDestroy(exec));
            HIP(hipGraphDestroy(graph));
        }
        k::head_screen_2bit_destroy(screen);
    }
}

static void topk_lane_winners(hipStream_t s, std::mt19937& rng) {
    constexpr int max_cols = 248320, max_drafts = 7, top = k::kDf2TopK;
    constexpr size_t scratch_n = size_t(max_drafts) * k::kDf2TopBlocks * top * 2;
    Buffer<float> logits(size_t(max_cols) * max_drafts), val_ref(max_drafts * top), val_got(max_drafts * top);
    Buffer<int32_t> map(max_cols), id_ref(max_drafts * top), id_got(max_drafts * top);
    Buffer<uint32_t> scratch_ref(scratch_n), scratch_got(scratch_n);
    std::vector<int32_t> ids(max_cols);
    for (int i = 0; i < max_cols; ++i) ids[i] = max_cols - i - 1;
    HIP(hipMemcpy(map.ptr, ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    for (int n : {31, 32768, 95324, max_cols}) for (int rows : {1, 3, 7}) {
        std::vector<float> x(size_t(n) * rows);
        hipGraph_t graph;
        hipGraphExec_t exec;
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        k::df2_topk(logits.ptr, n, map.ptr, rows, scratch_ref.ptr, val_ref.ptr, id_ref.ptr, s, false);
        k::df2_topk(logits.ptr, n, map.ptr, rows, scratch_got.ptr, val_got.ptr, id_got.ptr, s, true);
        HIP(hipStreamEndCapture(s, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int trial = 0; trial < 4; ++trial) {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = 0; i < x.size(); ++i) {
                if (trial == 0) x[i] = float(int(rng() % 8193) - 4096) / 1024.f;
                else if (trial == 1) x[i] = (i & 1) ? -0.f : 0.f;
                else if (trial == 2) x[i] = i % 9 ? nan : -inf;
                else x[i] = i % 17 ? float(i % 51) : inf;
            }
            HIP(hipMemcpyAsync(logits.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, s));
            HIP(hipGraphLaunch(exec, s));
            auto equal = [&](const void* a, const void* b, size_t bytes) {
                std::vector<uint8_t> va(bytes), vb(bytes);
                HIP(hipMemcpyAsync(va.data(), a, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(vb.data(), b, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                CHECK(va == vb);
            };
            equal(val_ref.ptr, val_got.ptr, rows * top * sizeof(float));
            equal(id_ref.ptr, id_got.ptr, rows * top * sizeof(int32_t));
            equal(scratch_ref.ptr, scratch_got.ptr, rows * k::kDf2TopBlocks * top * 2 * sizeof(uint32_t));
        }
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
}

// Compare all retained partials (not only the final quantized columns).
// Masked future V is intentionally hostile in one shape; both paths must
// exhibit the existing PV behavior, not silently substitute a zero tile.
static void causal_prefix(hipStream_t s, std::mt19937& rng) {
    constexpr int h = 128, nh = 16, nkv = 2, width = nh * h, ring_slots = 2064;
    constexpr int nqg = nh / k::kDf2Gqa, chunk_words = nqg * 32 * 130;
    constexpr int part_words = k::kDf2MaxChunks * chunk_words;
    Buffer<float> q(8 * width), kr(nkv * ring_slots * h), vr(nkv * ring_slots * h);
    Buffer<float> kb(8 * nkv * h), vb(8 * nkv * h), ref(part_words), got(part_words);
    Buffer<uint8_t> qref(8 * width), qgot(8 * width);
    Buffer<float> dref(8 * width / 32), dgot(8 * width / 32);
    Buffer<int32_t> anchor(1);
    std::vector<float> block_v(8 * nkv * h);
    auto fill = [&](float* dest, size_t count) {
        std::vector<float> x(count);
        for (auto& v : x) v = float(int(rng() % 2049) - 1024) / 2048.f;
        HIP(hipMemcpy(dest, x.data(), count * sizeof(float), hipMemcpyHostToDevice));
    };
    fill(q.ptr, 8 * width);
    fill(kr.ptr, nkv * ring_slots * h);
    fill(vr.ptr, nkv * ring_slots * h);
    fill(kb.ptr, 8 * nkv * h);
    for (float& v : block_v) v = float(int(rng() % 2049) - 1024) / 1024.f;
    // The diagnostic variant used for measurement cannot change QK/PV in
    // this fixture. STRATA_DFLASH_WMMA=0 can exercise FP32 in another process.
    k::df2_attention_variant(0);
    for (int active : {2, 3, 4, 5, 6, 7}) for (bool causal : {false, true}) {
        hipGraph_t graph;
        hipGraphExec_t exec;
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        k::df2_attention(q.ptr, kr.ptr, vr.ptr, kb.ptr, vb.ptr, anchor.ptr, ring_slots, 2048,
                         ref.ptr, qref.ptr, dref.ptr, s, nullptr, nullptr, nh, nkv, causal, 8);
        k::df2_attention(q.ptr, kr.ptr, vr.ptr, kb.ptr, vb.ptr, anchor.ptr, ring_slots, 2048,
                         got.ptr, qgot.ptr, dgot.ptr, s, nullptr, nullptr, nh, nkv, causal, active);
        HIP(hipStreamEndCapture(s, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int p : {0, 25, 121, 127, 2047, 2049, 32768}) {
            auto v = block_v;
            if (p == 127 || p == 2047) {
                v[7 * nkv * h + 0] = std::numeric_limits<float>::quiet_NaN();
                v[7 * nkv * h + 1] = p == 127 ? 65536.f : std::numeric_limits<float>::infinity();
            }
            HIP(hipMemcpyAsync(vb.ptr, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice, s));
            HIP(hipMemcpyAsync(anchor.ptr, &p, sizeof(p), hipMemcpyHostToDevice, s));
            HIP(hipMemsetAsync(qgot.ptr, 0x5a, 8 * width, s));
            HIP(hipMemsetAsync(dgot.ptr, 0x5a, 8 * width / 32 * sizeof(float), s));
            HIP(hipGraphLaunch(exec, s));
            std::vector<float> pa(part_words), pb(part_words);
            std::vector<uint8_t> qa(8 * width), qb(8 * width), da(8 * width / 8), db(8 * width / 8);
            HIP(hipMemcpyAsync(pa.data(), ref.ptr, pa.size() * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(pb.data(), got.ptr, pb.size() * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(qa.data(), qref.ptr, qa.size(), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(qb.data(), qgot.ptr, qb.size(), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(da.data(), dref.ptr, da.size(), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(db.data(), dgot.ptr, db.size(), hipMemcpyDeviceToHost, s));
            HIP(hipStreamSynchronize(s));
            const int keep = causal ? active : 8;
            for (int i = 0; i < k::kDf2MaxChunks * nqg; ++i)
                CHECK(std::memcmp(pa.data() + i * 32 * 130, pb.data() + i * 32 * 130, keep * 4 * 130 * sizeof(float)) == 0);
            CHECK(std::memcmp(qa.data(), qb.data(), keep * width) == 0);
            CHECK(std::memcmp(da.data(), db.data(), keep * width / 8) == 0);
            for (size_t j = keep * width; j < qb.size(); ++j) CHECK(qb[j] == 0x5a);
            for (size_t j = keep * width / 8; j < db.size(); ++j) CHECK(db[j] == 0x5a);
        }
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
}

// The runtime keeps eight physical GEMM columns even when the final
// layer's short producers leave dead planes untouched. Deliberately vary
// those ignored columns (including nonfinite scales), never the live rows.
static void fixed_width_tail(hipStream_t s, std::mt19937& rng) {
    constexpr int width = 2048, nout = 32, cols = 8, blocks = width * nout / 32;
    Buffer<uint8_t> orig(blocks * 34), tiled(width * nout + 2 * blocks);
    Buffer<uint8_t> xa(cols * width), xb(cols * width);
    Buffer<float> da(cols * width / 32), db(cols * width / 32), ya(cols * nout), yb(cols * nout);
    for (bool q4 : {false, true}) {
        const int block_bytes = q4 ? 18 : 34;
        std::vector<uint8_t> raw(blocks * block_bytes);
        for (auto& v : raw) v = uint8_t(rng());
        for (int b = 0; b < blocks; ++b) raw[b * block_bytes + 1] = 0x20;
        HIP(hipMemcpyAsync(orig.ptr, raw.data(), raw.size(), hipMemcpyHostToDevice, s));
        auto* scale = tiled.ptr + width * nout / (q4 ? 2 : 1);
        if (q4) k::df2_q4_tile(orig.ptr, tiled.ptr, scale, width, blocks, s);
        else k::df2_q8_tile(orig.ptr, tiled.ptr, scale, width, blocks, s);
        for (int live : {2, 3, 4, 5, 6, 7}) {
            std::vector<uint8_t> input(cols * width), poison;
            std::vector<float> scales(cols * width / 32), poison_d;
            for (auto& v : input) v = uint8_t(rng());
            for (auto& v : scales) v = float(1 + rng() % 128) / 8192.f;
            poison = input; poison_d = scales;
            for (size_t i = live * width; i < poison.size(); ++i) poison[i] = uint8_t(rng());
            for (size_t i = live * width / 32; i < poison_d.size(); ++i)
                poison_d[i] = i % 2 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
            HIP(hipMemcpyAsync(xa.ptr, input.data(), input.size(), hipMemcpyHostToDevice, s));
            HIP(hipMemcpyAsync(xb.ptr, poison.data(), poison.size(), hipMemcpyHostToDevice, s));
            HIP(hipMemcpyAsync(da.ptr, scales.data(), scales.size() * sizeof(float), hipMemcpyHostToDevice, s));
            HIP(hipMemcpyAsync(db.ptr, poison_d.data(), poison_d.size() * sizeof(float), hipMemcpyHostToDevice, s));
            const k::Df2Mat a{tiled.ptr, ya.ptr, nout, q4}, b{tiled.ptr, yb.ptr, nout, q4};
            k::df2_gemm(&a, 1, xa.ptr, da.ptr, width, cols, s);
            k::df2_gemm(&b, 1, xb.ptr, db.ptr, width, cols, s);
            std::vector<float> fa(live * nout), fb(live * nout);
            HIP(hipMemcpyAsync(fa.data(), ya.ptr, fa.size() * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP(hipMemcpyAsync(fb.data(), yb.ptr, fb.size() * sizeof(float), hipMemcpyDeviceToHost, s));
            HIP(hipStreamSynchronize(s));
            CHECK(std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)) == 0);
        }
    }
}

// Use the actual Qwen4 FC width and both independent KV matrices. Poison
// every output past the live tail, so extra stores cannot hide in the guard.
static void swift_context_grid(hipStream_t s, std::mt19937& rng) {
    for (bool q4 : {true,false}) for (int matrices : {1,2}) {
        const int in = matrices == 1 ? 10240 : 2048, out = matrices == 1 ? 2048 : 256;
        const int stride = q4 ? 18 : 34, blocks = in * out / 32;
        const int bytes = stride * blocks, plane = 64*out;
        Buffer<uint8_t> weights(matrices*bytes), codes(64*in);
        Buffer<float> scales(64*in/32), ref(plane*matrices), got(plane*matrices);
        std::vector<uint8_t> w(matrices*bytes), q(64*in);
        std::vector<float> d(64*in/32);
        for (auto& v : w) v = uint8_t(rng());
        for (int m=0; m<matrices; ++m)
            for (int b=0; b<blocks; ++b) w[(m+1)*bytes - blocks*2 + 2*b + 1] = 0x30;
        for (auto& v : q) v = uint8_t(rng());
        for (auto& v : d) v = float(rng()%1024 + 1)/4096.f;
        HIP(hipMemcpyAsync(weights.ptr,w.data(),w.size(),hipMemcpyHostToDevice,s));
        HIP(hipMemcpyAsync(codes.ptr,q.data(),q.size(),hipMemcpyHostToDevice,s));
        HIP(hipMemcpyAsync(scales.ptr,d.data(),d.size()*4,hipMemcpyHostToDevice,s));
        k::Df2Mat a[2]{}, b[2]{};
        for(int m=0;m<matrices;++m) {
            a[m]={weights.ptr + m*bytes,ref.ptr+m*plane,out,q4};
            b[m]={weights.ptr + m*bytes,got.ptr+m*plane,out,q4};
        }
        std::vector<uint32_t> left(plane*matrices), right(left.size());
        for(int cols : {8,9,15,16,17,31,32,33,57,63,64}) {
            HIP(hipMemsetAsync(ref.ptr,0x5a,left.size()*4,s));
            HIP(hipMemsetAsync(got.ptr,0x5a,left.size()*4,s));
            k::df2_gemm(a,matrices,codes.ptr,scales.ptr,in,cols,s);
            const bool sent = k::df2_swift_context_grid(b,matrices,codes.ptr,scales.ptr,in,cols,s);
            CHECK(sent == (cols > 8));
            if (!sent) continue;
            HIP(hipMemcpyAsync(left.data(),ref.ptr,left.size()*4,hipMemcpyDeviceToHost,s));
            HIP(hipMemcpyAsync(right.data(),got.ptr,right.size()*4,hipMemcpyDeviceToHost,s));
            HIP(hipStreamSynchronize(s));
            CHECK(left==right);
        }
    }
}

// First retained HIP context batch, straddling the ring boundary. Compare
// independently issued stock and shortened 8-column GEMMs, then overwrite
// the dropped slots one full turn later exactly as the prompt would.
static void context_tail(hipStream_t s, std::mt19937& rng) {
    constexpr int n = 2048, rows = 64, slots = 2064, kv = 256, start = 2061, flags = 7;
    constexpr int blocks = n * n / 32;
    Buffer<uint8_t> orig(blocks * 34), tiled(blocks * 34);
    Buffer<float> taps(n * rows), gamma(n), fc(n * rows);
    Buffer<double> inv(64);
    Buffer<int32_t> epoch(1);
    HIP(hipMemcpy(epoch.ptr, &flags, sizeof(flags), hipMemcpyHostToDevice));
    k::df2_rope_inv(1000000.f, inv.ptr, s);
    std::vector<float> x(n * rows);
    for (float& v : x) v = float(int(rng() % 4097) - 2048) / 2048.f;
    HIP(hipMemcpyAsync(taps.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, s));
    HIP(hipMemcpyAsync(gamma.ptr, x.data(), n * sizeof(float), hipMemcpyHostToDevice, s));
    struct State {
        Buffer<uint8_t> q{rows * n};
        Buffer<float> d{rows * n / 32}, kp{rows * kv}, vp{rows * kv}, rt{rows * 128};
        Buffer<int32_t> pos{rows};
        Buffer<float> kr{slots * kv}, vr{slots * kv};
        Buffer<int64_t> tag{slots};
    } ref, got;
    auto equal = [&](const void* a, const void* b, size_t bytes) {
        std::vector<uint8_t> va(bytes), vb(bytes);
        HIP(hipMemcpyAsync(va.data(), a, bytes, hipMemcpyDeviceToHost, s));
        HIP(hipMemcpyAsync(vb.data(), b, bytes, hipMemcpyDeviceToHost, s));
        HIP(hipStreamSynchronize(s));
        CHECK(va == vb);
    };
    for (bool q4 : {false,true}) {
        const int stride = q4 ? 18 : 34;
        std::vector<uint8_t> raw(blocks * stride);
        for (auto& v : raw) v = uint8_t(rng());
        for (int b = 0; b < blocks; ++b) raw[b * stride + 1] = 0x20;
        HIP(hipMemcpyAsync(orig.ptr, raw.data(), raw.size(), hipMemcpyHostToDevice, s));
        auto* scale = tiled.ptr + n * n / (q4 ? 2 : 1);
        if (q4) k::df2_q4_tile(orig.ptr, tiled.ptr, scale, n, blocks, s);
        else k::df2_q8_tile(orig.ptr, tiled.ptr, scale, n, blocks, s);
        Buffer<uint8_t> wk(kv * n / 32 * stride), wv(kv * n / 32 * stride);
        for (int i : {0,1}) {
            auto* mat = i ? wv.ptr : wk.ptr;
            auto* in = orig.ptr + i * kv * n / 32 * stride;
            auto* scales = mat + kv * n / (q4 ? 2 : 1);
            if (q4) k::df2_q4_tile(in, mat, scales, n, kv*n/32, s);
            else k::df2_q8_tile(in, mat, scales, n, kv*n/32, s);
        }
        auto run = [&](State& b, int cf, int ck) {
            const int count = rows - ck, diff = ck - cf;
            HIP(hipMemsetAsync(b.kr.ptr, 0x5a, slots*kv*4, s));
            HIP(hipMemsetAsync(b.vr.ptr, 0xa5, slots*kv*4, s));
            HIP(hipMemsetAsync(b.tag.ptr, 0xff, slots*8, s));
            const k::Df2Mat m{tiled.ptr, fc.ptr, n, q4};
            k::df2_quant_rows(taps.ptr + cf*n, n, rows-cf, b.q.ptr, b.d.ptr, s);
            k::df2_gemm(&m, 1, b.q.ptr, b.d.ptr, n, rows-cf, s);
            k::df2_rms_quant(fc.ptr, gamma.ptr, nullptr, rows-cf, n, 1e-6f, b.q.ptr, b.d.ptr, s);
            const k::Df2Mat pair[] = {{wk.ptr,b.kp.ptr,kv,q4}, {wv.ptr,b.vp.ptr,kv,q4}};
            if (&b == &got) k::df2_swift_iota_rope(b.pos.ptr,start + ck,count,inv.ptr,b.rt.ptr,s);
            else {
                k::df2_iota_pos(b.pos.ptr, start + ck, count, s);
                k::df2_rope_table_inv(b.pos.ptr, count, inv.ptr, b.rt.ptr, s);
            }
            k::df2_gemm(pair, 2, b.q.ptr + diff*n, b.d.ptr + diff*n/32, n, count, s);
            k::df2_kv_ring(b.kp.ptr,b.vp.ptr,gamma.ptr,b.pos.ptr,b.rt.ptr,b.kr.ptr,b.vr.ptr,
                           slots,count,2,1e-6f,s,b.tag.ptr,epoch.ptr);
        };
        for (int over : {7, 8, 15, 16, 47, 48, 55, 63}) for (bool logging : {false,true}) {
            const auto plan = strata::core::df2_context_tail(true, logging, slots+over, rows, slots);
            run(ref, 0, 0);
            run(got, plan.drop_fc, plan.drop_kv);
            const int live = rows - plan.drop_kv;
            equal(ref.q.ptr + plan.drop_fc*n, got.q.ptr, (rows-plan.drop_fc)*n);
            equal(ref.d.ptr + plan.drop_fc*n/32, got.d.ptr, (rows-plan.drop_fc)*n/8);
            equal(ref.rt.ptr + plan.drop_kv*128, got.rt.ptr, live*128*4);
            equal(ref.kp.ptr + plan.drop_kv*kv, got.kp.ptr, live*kv*4);
            equal(ref.vp.ptr + plan.drop_kv*kv, got.vp.ptr, live*kv*4);
            // Give both rings identical later rows, including the non-multiple-of-eight tail.
            for (auto* b : {&ref, &got}) {
                k::df2_iota_pos(b->pos.ptr,start+slots,over,s);
                k::df2_rope_table_inv(b->pos.ptr,over,inv.ptr,b->rt.ptr,s);
                k::df2_kv_ring(ref.kp.ptr,ref.vp.ptr,gamma.ptr,b->pos.ptr,b->rt.ptr,b->kr.ptr,b->vr.ptr,
                               slots,over,2,1e-6f,s,b->tag.ptr,epoch.ptr);
            }
            equal(ref.kr.ptr,got.kr.ptr,slots*kv*4);
            equal(ref.vr.ptr,got.vr.ptr,slots*kv*4);
            equal(ref.tag.ptr,got.tag.ptr,slots*8);
        }
    }
}

// Two independent input rows (anchor and mask); rows 2..7 must be fully
// reconstructed, including the raw residual needed by the first convolution.
static void mask_reuse(hipStream_t s) {
    constexpr int width = 2048, rows = 8, size = rows*width;
    Buffer<float> h(size), ref(size), out(size), expected(size), d(size/32), rd(size/32), g(width);
    Buffer<int8_t> q(size), rq(size);
    std::vector<float> x(size), gamma(width);
    std::mt19937 rng(227);
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    k::df2_rms_quant(ref.ptr, g.ptr, expected.ptr, rows, width, 1e-6f, rq.ptr, rd.ptr, s);
    k::df2_mask_rms_quant(h.ptr, g.ptr, out.ptr, 1e-6f, q.ptr, d.ptr, s);
    HIP(hipStreamEndCapture(s, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int trial = 0; trial < 64; ++trial) {
        for (float& v : gamma) v = static_cast<float>(int(rng()%1025)-512) / 512;
        for (int i = 0; i < 2*width; ++i)
            x[i] = trial ? static_cast<float>(int(rng()%1025)-512) / 512 : i & 1 ? -0.f : 0.f;
        if (trial==1) x[width+477] = std::numeric_limits<float>::denorm_min();
        if (trial==2) x[width+858] = std::numeric_limits<float>::infinity();
        if (trial==3) x[width+1444] = std::numeric_limits<float>::quiet_NaN();
        if (trial==4) std::copy_n(x.begin(), width, x.begin()+width);
        for (int i = 2; i < rows; ++i) std::copy_n(x.begin()+width, width, x.begin()+i*width);
        HIP(hipMemcpyAsync(g.ptr,gamma.data(),width*4,hipMemcpyHostToDevice,s));
        HIP(hipMemcpyAsync(ref.ptr,x.data(),size*4,hipMemcpyHostToDevice,s));
        HIP(hipMemsetAsync(h.ptr,0xa5,size*4,s));
        HIP(hipMemcpyAsync(h.ptr,x.data(),2*width*4,hipMemcpyHostToDevice,s));
        HIP(hipGraphLaunch(exec,s));
        auto equal = [&](const void* a, const void* b, size_t bytes) {
            std::vector<uint8_t> va(bytes), vb(bytes);
            HIP(hipMemcpyAsync(va.data(),a,bytes,hipMemcpyDeviceToHost,s));
            HIP(hipMemcpyAsync(vb.data(),b,bytes,hipMemcpyDeviceToHost,s));
            HIP(hipStreamSynchronize(s));
            CHECK(va == vb);
        };
        equal(h.ptr,ref.ptr,size*4);
        equal(out.ptr,expected.ptr,size*4);
        equal(q.ptr,rq.ptr,size);
        equal(d.ptr,rd.ptr,size/8);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
}

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 32 || !k::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    CHECK(argc == 2 && (!std::strcmp(argv[1], "256") || !std::strcmp(argv[1], "512")));
    CHECK(!setenv("STRATA_HEAD_SCREEN_TOPK", argv[1], 1));
    hipStream_t s;
    HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    std::mt19937 rng(7);
    mask_reuse(s);
    selector(s, rng);
    topk_lane_winners(s, rng);
    causal_prefix(s, rng);
    fixed_width_tail(s, rng);
    screen(s, rng, std::atoi(argv[1]));
    auto swift_rng = rng;
    screen(s, swift_rng, std::atoi(argv[1]), true);
    context_tail(s, rng);
    swift_context_grid(s, rng);
    HIP(hipStreamDestroy(s));
    std::puts("PASS: DFlash2 selector planes, screened pick IDs and flags, exact DFlash2 Top-16, causal prefix and context tail");
}
