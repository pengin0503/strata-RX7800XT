// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/paged_kv.hpp"
#include "strata/prefill/kernels.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// Exercise the real resolver with a full, deliberately non-CTA-aligned cache. No dependency on
// atomic miss ordering: aim the CLOCK hand at the actual hot slot before each probe.
bool hot_eviction(k::KvStreamMap m, const Pools& slots, const Pools& host, const k::QsaShapes& s) {
    constexpr int n = 1025;
    m.n_slots = n;
    m.hot = {4, 4};
    const int last = (int) m.n_blocks - 1;
    k::kv_stream_reset(m, nullptr);
    int32_t* ids = dalloc<int32_t>(2 * n);
    int32_t* steps = dalloc<int32_t>(2 * k::kStepCount);
    std::vector<int32_t> pt(m.n_blocks), cells(n);
    auto resolve = [&](int width, int live, bool grouped) {
        const int first = grouped ? 1 : 0;   // unused row zero must not control this group's window
        const int32_t st[] = {live - 1, live, live / 4, width};
        ck(cudaMemcpy(ids + first * n, cells.data(), width * sizeof(int32_t), cudaMemcpyHostToDevice), "probe ids");
        ck(cudaMemcpy(steps + first * k::kStepCount, st, sizeof(st), cudaMemcpyHostToDevice), "probe step");
        if (grouped) {
            k::KvResolveGroups g{};
            g.ng = 1; g.map[0] = m; g.map[0].n_slots = 7; g.slots[0] = slots.attn(m.page_table); g.host[0] = host.p;
            g.fmt[0] = k::kKvInt8; g.first[0] = first; g.ntok[0] = 1;
            k::kv_stream_resolve_groups(g, ids, steps, n, s, nullptr);
        } else {
            k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, k::kKvInt8, ids, steps, 1, n, s, nullptr);
        }
        ck(cudaMemcpy(pt.data(), m.page_table, pt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "probe map");
        for (int i = 0; i < width; ++i)
            if (pt[cells[i] / 4] < 0 || pt[cells[i] / 4] >= n) return false;
        return !k::kv_stream_counters(m).overflow;
    };
    for (int i = 0; i < n; ++i) cells[i] = 4 * i;
    cells.back() = 4 * last;
    if (!resolve(n, 4 * (last + 1), false)) return false;
    auto probe = [&](int block, int miss, int live, bool grouped, bool retained) {
        const int32_t slot = pt[block];
        if (slot < 0) return false;
        ck(cudaMemcpy(m.ctl + 1, &slot, sizeof(slot), cudaMemcpyHostToDevice), "probe hand");
        ck(cudaMemset(m.slot_ref, 0, n * sizeof(int32_t)), "probe ref");
        cells[0] = 4 * miss;
        return resolve(1, live, grouped) && pt[block] == (retained ? slot : -1);
    };
    if (!probe(0, n, 4 * (last + 1), false, true) ||
        !probe(last, n + 1, 4 * (last + 1), true, true) ||
        !probe(last, n + 2, 4 * (n + 3), true, false)) return false;   // rollback
    // Entirely disjoint selection with every old page hot: force a complete third pass.
    m.hot.recent = 4 * (last + 1);
    for (int i = 0; i < n; ++i) cells[i] = 4 * (2 * n + i);
    if (!resolve(n, m.hot.recent, false)) return false;
    std::set<int32_t> taken;
    for (int cell : cells) taken.insert(pt[cell / 4]);
    ck(cudaFree(ids), "probe ids free");
    ck(cudaFree(steps), "probe steps free");
    return taken.size() == n;
}

// One hot sink page, two cold pages, the recent tail and a generated page. Compare the actual
// compressed append, identity restage and cold/hot miss path against independently stored INT8.
bool cold_roundtrip(k::KvStreamMap m, const Pools& ref, const Pools& slots, k::KvHostPools hp,
                    const int32_t* identity, const k::QsaShapes& s) {
    constexpr int cells = 20, step = k::kStepCount, stride = 512, pages = cells / 4;
    hp.cold = k::kv_cold_span(16, {4, 4});
    std::vector<int32_t> hst(cells * step);
    std::vector<float> a(cells * stride), b(a.size());
    for (int p = 0; p < cells; ++p) {
        hst[p * step + k::kStepPos] = p;
        hst[p * step + k::kStepNKv] = p + 1;
    }
    for (int i = 0; i < cells * stride; ++i) {
        a[i] = float(i % 251 - 125) / 49;
        b[i] = float(i % 193 - 96) / 11;
    }
    auto* steps = dalloc<int32_t>(hst.size());
    auto* kcur = dalloc<float>(a.size());
    auto* vcur = dalloc<float>(b.size());
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "cold steps");
    ck(cudaMemcpy(kcur, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "cold k");
    ck(cudaMemcpy(vcur, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "cold v");
    auto write = [&](const k::KvHostPools& dst, const k::KvHostPools* host) {
        k::kv_append_q8_steps(dst.k_q, dst.v_q, dst.k_scale, dst.v_scale, identity, steps, step, kcur,
                              vcur, stride, cells, s, nullptr, host);
        // Overwrite one cold cell through the single-token path; its neighbours must be preserved.
        k::kv_append_q8_step(dst.k_q, dst.v_q, dst.k_scale, dst.v_scale, identity, steps + step * 7,
                             vcur, kcur, s, nullptr, host);
    };
    write(ref.p, nullptr);
    write(slots.p, &hp);
    const auto planes = [](const k::KvHostPools& p) {
        return std::array<void*, 4>{p.k_q, p.v_q, p.k_scale, p.v_scale};
    };
    std::vector<int8_t> expected[4];
    for (int j = 0; j < 4; ++j) {
        auto& e = expected[j];
        e.resize(cells * (j < 2 ? stride : 16));
        ck(cudaMemcpy(e.data(), planes(ref.p)[j], e.size(), cudaMemcpyDeviceToHost), "cold dense");
        if (j < 2)
            for (size_t i = hp.cold.begin; i < hp.cold.end; ++i)
                e[i] = k::kv_q4_expand(k::kv_q4_nibble(e[i]));
    }
    auto compare = [&](const int32_t* table) {
        for (int j = 0; j < 4; ++j) {
            const auto bytes = expected[j].size() / pages;
            std::vector<int8_t> data(bytes);
            for (int p = 0; p < pages; ++p) {
                const int sl = table ? table[p] : p;
                if (sl < 0 || sl >= m.n_slots) return false;
                ck(cudaMemcpy(data.data(), (int8_t*) planes(slots.p)[j] + bytes * sl, bytes,
                              cudaMemcpyDeviceToHost), "cold slot");
                if (std::memcmp(data.data(), expected[j].data() + bytes * p, bytes)) return false;
            }
        }
        return true;
    };
    if (!compare(nullptr)) return false;
    for (int j = 0; j < 4; ++j) ck(cudaMemset(planes(slots.p)[j], 0, expected[j].size()), "cold clear");
    k::kv_stage_from_host(slots.attn(identity), hp, k::kKvInt8, pages, s, nullptr);
    if (!compare(nullptr)) return false;
    // Nonzero ring head and wrap: cold pages follow exactly the same packed expansion as staging.
    // Shift the destination table's logical pages by choosing ring offset via b % pages.
    // For the five-page source, a smaller ring drops the first two pages.
    k::kv_ring_restore(slots.attn(identity),hp,k::kKvInt8,0,pages,pages-2,s,nullptr);
    ck(cudaDeviceSynchronize(),"cold ring restore");
    for (int j=0;j<4;++j) {
        const auto bytes=expected[j].size()/pages;
        std::vector<int8_t> data(bytes);
        for(int p=2;p<pages;++p) {
            ck(cudaMemcpy(data.data(),(int8_t*)planes(slots.p)[j]+bytes*(p%(pages-2)),bytes,cudaMemcpyDeviceToHost),"cold ring slot");
            if(std::memcmp(data.data(),expected[j].data()+bytes*p,bytes)) return false;
        }
    }
    k::kv_stream_reset(m, nullptr);
    const int32_t request[] = {cells - 1, cells, pages, pages, 0, 4, 8, 12, 16};
    ck(cudaMemcpy(steps, request, sizeof(request), cudaMemcpyHostToDevice), "cold request");
    k::KvResolveGroups g{};
    g.ng = 1; g.ntok[0] = 1; g.map[0] = m; g.slots[0] = slots.attn(m.page_table);
    g.fmt[0] = k::kKvInt8; g.host[0] = hp;
    k::kv_stream_resolve_groups(g, steps + step, steps, pages, s, nullptr);
    int32_t table[pages];
    ck(cudaMemcpy(table, m.page_table, sizeof(table), cudaMemcpyDeviceToHost), "cold table");
    ck(cudaFree(steps), "free cold steps");
    ck(cudaFree(kcur), "free cold k");
    ck(cudaFree(vcur), "free cold v");
    return compare(table) && !k::kv_stream_counters(m).overflow;
}

#if defined(STRATA_USE_HIP)
bool paged_prompt_parity(k::KvStreamMap m, const Pools& ref, const Pools& slots, const Pools& host,
                          const int32_t* identity, const k::QsaShapes& s) {
    int dev = 0;
    cudaDeviceProp prop{};
    ck(cudaGetDevice(&dev), "device");
    ck(cudaGetDeviceProperties(&prop, dev), "device properties");
    if (!k::gfx_arch_is(prop.gcnArchName, "gfx1101")) return true;
    constexpr int64_t queries = 33;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t qw = s.n_head * s.head_dim;
    const auto ref_pool = ref.attn(identity), cache_pool = slots.attn(m.page_table);
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "paged stream");
    auto* ids = dalloc<int32_t>(queries * cap);
    auto* steps = dalloc<int32_t>(queries * k::kStepCount);
    const int64_t pitch = m.n_blocks + 1;
    auto* scores = dalloc<float>(queries * pitch);
    auto* q = dalloc<float>(queries * qw);
    auto* qf = dalloc<float>(queries * 2 * qw);
    auto* expected = dalloc<float>(queries * qw);
    auto* obtained = dalloc<float>(queries * qw);
    auto* expected16 = dalloc<uint16_t>(queries * (qw + 16));
    auto* obtained16 = dalloc<uint16_t>(queries * (qw + 16));
    auto* scratch = dalloc<float>(queries * k::qsa_decode_attn_scratch_floats(cap, s));
    std::vector<int32_t> hsteps(queries * k::kStepCount);
    std::vector<float> hscore(queries * pitch), hq(queries * qw), hqf(queries * 2 * qw);
    std::vector<uint8_t> a(queries * qw * sizeof(float)), b(a.size());
    std::mt19937 rng(46831);
    for (auto& x : hq) x = float(int(rng() % 707) - 353) / 613.f;
    for (auto& x : hqf) x = float(int(rng() % 2041) - 1020) / 977.f;
    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "paged q");
    ck(cudaMemcpy(qf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice), "paged q gate");
    bool good = true;
    {
        // Overwrite in the middle of a live session, crossing two partial
        // pages. The reference writes into an identity pool; bulk DMA must
        // change only the same cells in host memory, not their old neighbours.
        constexpr int64_t start = 32765, span = 53, stride = 512, ps = 4;
        auto* ksrc = dalloc<float>(span * stride);
        auto* vsrc = dalloc<float>(span * stride);
        ck(cudaMemcpy(ksrc, hq.data(), span * stride * sizeof(float), cudaMemcpyHostToDevice), "append k");
        ck(cudaMemcpy(vsrc, hqf.data(), span * stride * sizeof(float), cudaMemcpyHostToDevice), "append v");
        Pools stage;
        stage.alloc(span / ps, s, k::kKvInt8, false);
        strata::prefill::kv_append(ksrc, vsrc, span, start, identity, ps, nullptr, nullptr, ref.p.k_q, ref.p.v_q,
                                    ref.p.k_scale, ref.p.v_scale, cs);
        const bool queued = strata::prefill::kv_append_paged_dma(ksrc, vsrc, span, start, m.page_table, slots.p,
                                                                host.p, stage.p, s, cs);
        ck(cudaStreamSynchronize(cs), "append bulk");
        auto equal = [&](const void* control, const void* candidate, size_t per_cell) {
            const size_t first_page = start / ps - 1, last_page = (start + span + ps - 1) / ps + 1;
            const size_t offset = first_page * ps * per_cell, bytes = (last_page - first_page) * ps * per_cell;
            ck(cudaMemcpy(a.data(), (const uint8_t*) control + offset, bytes, cudaMemcpyDefault), "append expected");
            ck(cudaMemcpy(b.data(), (const uint8_t*) candidate + offset, bytes, cudaMemcpyDefault), "append actual");
            return std::memcmp(a.data(), b.data(), bytes) == 0;
        };
        good &= queued && equal(ref.p.k_q, host.p.k_q, 512) && equal(ref.p.v_q, host.p.v_q, 512) &&
                equal(ref.p.k_scale, host.p.k_scale, 16) && equal(ref.p.v_scale, host.p.v_scale, 16);
        for (void* p : {static_cast<void*>(ksrc), static_cast<void*>(vsrc), static_cast<void*>(stage.p.k_q),
                        static_cast<void*>(stage.p.v_q), static_cast<void*>(stage.p.k_scale), static_cast<void*>(stage.p.v_scale)})
            ck(cudaFree(p), "append free");
    }
    for (const int64_t nslot : {1024, 1026, 2048}) {
        m.n_slots = nslot;
        for (const int64_t start : {242, 2045, 4034, 8151, 32991, 32000, 32991}) {  // shorter replay, frontier and distant spans
            for (int64_t i = 0; i < queries; ++i) {
                k::qsa_step_fill(hsteps.data() + i * k::kStepCount, start + i, s);
                // Run the real producer, including weighted ties and both
                // selected/unselected tails. This also checks dense identity.
                for (int64_t j = 0; j < pitch; ++j)
                    hscore[i * pitch + j] = float(int(rng() % 9) - 4);
                hscore[i * pitch + hsteps[i * k::kStepCount + k::kStepNBid]] = i % 2 ? 6.F : -6.F;
            }
            ck(cudaMemcpy(scores, hscore.data(), hscore.size() * sizeof(float), cudaMemcpyHostToDevice), "paged scores");
            ck(cudaMemcpy(steps, hsteps.data(), hsteps.size() * 4, cudaMemcpyHostToDevice), "paged steps");
            k::qsa_block_topk(scores, steps, queries, pitch, cap, s, ids, cs, (start + queries) / s.idx_block + 1);
            for (int mode = 0; mode < 3; ++mode) {  // FP32, WMMA, WMMA + padded gate
                auto read = [&](const k::QsaAttnPools& pool, int64_t lo, int64_t count, bool reference) {
                    auto* qi = q + lo * qw;
                    auto* id = ids + lo * cap;
                    auto* step = steps + lo * k::kStepCount;
                    auto* dst = (reference ? expected : obtained) + lo * qw;
                    if (mode == 2)
                        return k::qsa_prompt_attn_batch_gated(qi, pool, id, step, cap, s, qf + lo * 2 * qw,
                            (reference ? expected16 : obtained16) + lo * (qw + 16), qw + 16, count, cs, queries);
                    if (mode == 1)
                        return k::qsa_prompt_attn_batch(qi, pool, id, step, cap, s, dst, count, cs, queries);
                    k::qsa_decode_attn_batch(qi, pool, id, step, cap, s, scratch, dst, count, cs);
                    return true;
                };
                for (const bool strict_pages : {false, true}) {
                    k::kv_stream_reset(m, cs);
                    if (mode == 2) {
                        ck(cudaMemsetAsync(expected16, 0x5a, queries * (qw + 16) * 2, cs), "gated padding");
                        ck(cudaMemsetAsync(obtained16, 0x5a, queries * (qw + 16) * 2, cs), "gated padding");
                    }
                    if (!read(ref_pool, 0, queries, true)) {
                        std::fprintf(stderr, "  paged prompt: expected attention mode %d unavailable\n", mode);
                        good = false; continue;
                    }
                    for (int64_t at = 0; at < queries;) {
                        const auto span = strata::prefill::paged_kv_span(hsteps.data() + at * k::kStepCount,
                            queries - at, m.n_slots, cap, s.page_size, strict_pages);
                        if (span.rows <= 0) { good = false; break; }
                        const int64_t begin = at + span.resolve_first;
                        k::kv_stream_resolve(m, cache_pool, host.p, k::kKvInt8, ids + begin * cap,
                            steps + begin * k::kStepCount, span.resolve_rows, cap, s, cs, strict_pages);
                        if (!read(cache_pool, at, span.rows, false)) { good = false; break; }
                        at += span.rows;
                    }
                    ck(cudaStreamSynchronize(cs), "paged attention");
                    const size_t len = mode == 2 ? queries * (qw + 16) * 2 : a.size();
                    const void* ar = mode == 2 ? (void*) expected16 : (void*) expected;
                    const void* br = mode == 2 ? (void*) obtained16 : (void*) obtained;
                    ck(cudaMemcpy(a.data(), ar, len, cudaMemcpyDeviceToHost), "paged a");
                    ck(cudaMemcpy(b.data(), br, len, cudaMemcpyDeviceToHost), "paged b");
                    const auto c = k::kv_stream_counters(m);
                    if (std::memcmp(a.data(), b.data(), len) || c.overflow || c.calls == 0 || c.misses == 0) good = false;
                }
            }
        }
    }
    ck(cudaStreamDestroy(cs), "paged stream free");
    for (void* p : {static_cast<void*>(ids), static_cast<void*>(steps), static_cast<void*>(scores), static_cast<void*>(q),
                    static_cast<void*>(qf), static_cast<void*>(expected), static_cast<void*>(obtained),
                    static_cast<void*>(expected16), static_cast<void*>(obtained16), static_cast<void*>(scratch)})
        ck(cudaFree(p), "paged free");
    std::printf("  paged prompt reference + strict page candidates (FP32, WMMA, padded fused gate): %s\n", good ? "identical" : "DIFFERS");
    return good;
}
#endif

bool run(int fmt, bool swift_clock = false) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    m.swift_clock = swift_clock;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        // Alternate both dispatches on the same live INT8 map. The policy may change placement,
        // but never what attention reads, including partial pages and repeated hits across queries.
        if (fmt == k::kKvInt8) m.hot = batches % 2 ? k::KvHotConfig{8192, 16} : k::KvHotConfig{};
        // Force rollover with every slot stamped 1. Future-page misses
        // must not read these stale stamps as current non-evictable hits.
        // Probe both solo and grouped launches on the established map.
        const bool rollover = batches == 100 || batches == 102;
        if (rollover) {
            std::vector<int32_t> old_stamp(n_slots, 1);
            const int32_t last_epoch = INT32_MAX;
            ck(cudaMemcpy(m.slot_stamp, old_stamp.data(), n_slots * 4, cudaMemcpyHostToDevice), "stale stamps");
            ck(cudaMemcpy(m.ctl, &last_epoch, sizeof(last_epoch), cudaMemcpyHostToDevice), "last epoch");
        }
        // Cover all four pool layouts on both launchers, independently of
        // the INT8 hot policy above, without doubling the number of windows.
        if (batches & 2) {
            k::KvResolveGroups g{};
            g.ng = 1; g.map[0] = m; g.slots[0] = slots.attn(m.page_table);
            g.host[0] = host.p; g.fmt[0] = fmt; g.ntok[0] = n_q;
            if (k::kv_stream_resolve_groups(g, ids, steps, cap, s, nullptr) != swift_clock) ++bad;
        } else {
            // The dense subset is unconditionally valid for strict QSA pages.
            const bool strict = swift_clock && pos + 1 <= cap;
            if (k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr, strict)
                    != swift_clock) ++bad;
        }
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        if (rollover) {
            int32_t ctl[4]{};
            ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "epoch after rollover");
            if (ctl[0] != 1 || ctl[2] <= 0 || ctl[3] != 0) {
                std::fprintf(stderr, "  %s pos %lld: clock rollover did not reclaim stale stamps\n", name, (long long) pos);
                ++bad;
            }
        }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
#if defined(STRATA_USE_HIP)
    if (fmt == k::kKvInt8 && std::getenv("STRATA_PF_KV_PARITY") &&
        !paged_prompt_parity(m, ref, slots, host, ident, s))
        ++bad;
#endif
    if (fmt == k::kKvInt8 && !hot_eviction(m, slots, host, s)) {
        std::fprintf(stderr, "  INT8 hot CLOCK failed a residency, rollback or pressure probe\n");
        ++bad;
    }
    if (fmt == k::kKvInt8) {
        // Match the two-byte alignment accepted by the x2 append kernel.
        // Keep one aligned pass as well to exercise both copy paths.
        auto shifted = host.p;
        shifted.k_q += 2;
        shifted.v_q += 4;
        if (!cold_roundtrip(m, ref, slots, host.p, ident, s) || !cold_roundtrip(m, ref, slots, shifted, ident, s)) {
            std::fprintf(stderr, "  INT8/Q4_64 append, restage or refetch mismatch\n");
            ++bad;
        }
    }
    return bad == 0;
}
}  // namespace

#if defined(STRATA_USE_HIP) && defined(__linux__)
bool identity_table() {
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "identity stream");
    bool ok = !k::kv_identity_table(nullptr, 1, cs);
    for (int n : {1, 3, 255, 256, 257, 30593, 30720, 30721, 8193, 262144, 262145}) {
        auto* d = dalloc<int32_t>(n + 2);
        std::vector<int32_t> got(n + 2, -7);
        ck(cudaMemcpyAsync(d, got.data(), got.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs), "identity seed");
        ok &= !k::kv_identity_table(d + 1, 0, cs);
        ok &= !k::kv_identity_table(d + 1, int64_t(INT32_MAX) + 1, cs);
        ok &= k::kv_identity_table(d + 1, n, cs);
        ck(cudaMemcpyAsync(got.data(), d, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, cs), "identity read");
        ck(cudaStreamSynchronize(cs), "identity wait");
        ok &= got.front() == -7 && got.back() == -7;
        for (int i = 0; i < n; ++i) ok &= got[i + 1] == i;
        ck(cudaFree(d), "identity free");
    }
    ck(cudaStreamDestroy(cs), "identity destroy");
    return ok;
}
#endif

int main() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (!identity_table()) ++g_fail;
#endif
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (const char* e = std::getenv("STRATA_SWIFT_KV_CLOCK_PARITY"); e && std::strcmp(e, "1") == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.warpSize != 32 ||
            !k::gfx_arch_is(prop.gcnArchName, "gfx1101") || k::qsa_real_shapes().n_head != 16) {
            std::fprintf(stderr, "Swift clock parity requires a q4_lite build on gfx1101\n");
            ++g_fail;
        } else if (!run(k::kKvInt8, true)) ++g_fail;
    }
#endif
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
