// src/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) against the original kernel
// (qsa_block_topk_ref): the selected cells must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Three score sets per case: continuous, 64 levels (many ties at the threshold) and all equal
// (the rule's ties go to the lowest index).  The dispatch is called as a decode window calls it (no block count) and as
// the prompt path does (with the call's largest block count).  The reference and the dispatched kernel are also timed.
//
// Usage: qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted, bool masks = false) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
    }
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    const bool swift_window = !counted && nq <= 8 && (capacity == 40960 || capacity == (1 << 20)) && cap == 2051;
    const auto baseline = [&] {
        // Both wide implementations use ballots; compare each independently
        // to the reference, not just to each other.
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
    };
    const auto candidate = [&] {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (masks) {
            if (!k::try_qsa_block_topk_wide_masks(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr)) {
                std::fprintf(stderr, "wide-mask candidate did not launch\n");
                std::exit(1);
            }
            return;
        }
#endif
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
    };
    auto same = [&](const std::vector<float>& sc) -> int64_t {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        baseline();
        candidate();
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            const auto dst = b.begin() + i * cap;
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, dst) &&
                 (!(swift_window || masks) || std::all_of(dst + w, dst + cap, [](int32_t id) { return id == -1; }));
        }
        return n;
    };
    bool hostile_ok = true;
    if (swift_window || masks) {
        // Probe adjacent keys, then a threshold dominated by signed-zero ties,
        // with NaNs and both infinities also present. Do not time these rows.
        std::vector<float> hostile(scores.size());
        for (size_t i = 0; i < hostile.size(); ++i) {
            const uint32_t bits = 0x3f800001u + uint32_t(i % max_blocks);
            std::memcpy(&hostile[i], &bits, sizeof bits);
        }
        const auto adjacent = same(hostile);
        for (size_t i = 0; i < hostile.size(); ++i) {
            const uint32_t bits = i % 32 == 0 ? 0x7f800000u : i % 32 == 1 ? 0xff800000u :
                                  i % 32 == 2 ? 0x7fc00001u : (i & 1) ? 0x80000000u : 0u;
            std::memcpy(&hostile[i], &bits, sizeof bits);
        }
        const auto special = same(hostile);
        hostile_ok = adjacent == nq && special == nq;
        std::printf("QSA window incl. padding: adjacent %lld/%lld, special %lld/%lld\n",
                    (long long) adjacent, (long long) nq, (long long) special, (long long) nq);
    }
    if (swift_window && capacity == 40960 && ctx >= 32768) {
        // Width 2051 leaves eleven cells below the 510 high blocks.
        // 1.x and 0.75 have the same first order byte (0xbf), but
        // different second bytes. Force the 32-key boundary after either
        // digit or overflow it by one. Put a short tail on either side
        // of the cut and inside ties. No timing of these adversarial rows.
        std::vector<float> fence(scores.size());
        for (int mode : {0, 1, 2}) {
            for (int tail : {0, 1, 3}) {
                for (int64_t i = 0; i < nq; ++i) {
                    const auto* st = steps.data() + i * k::kStepCount;
                    auto* row = fence.data() + i * max_blocks;
                    std::fill_n(row, max_blocks, mode == 0 ? -10.f : .75f);
                    std::fill_n(row, 510, 16.f);
                    const int partial = (st[k::kStepNKv] & 3) != 0;
                    const int full = 32 + (mode == 2) - partial;
                    for (int j = 0; j < full; ++j)
                        row[510 + 229 * j] = 1.f + (j == 0 ? 2 : j % 2) * 0x1p-23f;
                    if (partial) row[st[k::kStepNBid]] = 1.f + tail * 0x1p-23f;
                }
                if (same(fence) != nq) {
                    std::fprintf(stderr, "QSA weighted boundary mismatch mode=%d tail=%d\n", mode, tail);
                    hostile_ok = false;
                }
            }
        }
    }
    const int64_t same_tied = same(tied), same_equal = same(equal), same_cont = same(scores);   // d_scores: continuous
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    const float t_ref = timed(baseline);
    const float t_new = timed(candidate);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
    const bool ok = hostile_ok && same_cont == nq && same_tied == nq && same_equal == nq;
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: %s %.3f ms, "
                "dispatched %.3f ms (%.1fx); identical ids: continuous %lld/%lld, 64 levels %lld/%lld, equal scores "
                "%lld/%lld\n", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity, (long long) max_blocks,
                (long long) nq, counted ? "with their block count" : "without a block count",
                masks ? "reference (mask replay)" : "reference", t_ref, t_new, t_ref / t_new,
                (long long) same_cont, (long long) nq, (long long) same_tied,
                (long long) nq, (long long) same_equal, (long long) nq);
    return ok;
}
bool check_score_free_dense() {
    const auto s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = 40960 / s.idx_block + 2;
    constexpr int64_t rows = 8;
    std::vector<int32_t> steps(rows * k::kStepCount);
    for (int64_t row = 0; row < rows; ++row)
        k::qsa_step_fill(steps.data() + row * k::kStepCount, cap - 5 + row, s);
    const int64_t dense = k::qsa_dense_score_free_prefix(steps.data(), rows, cap);
    if (dense != 5) return false;  // 5 rows with n_kv <= cap, followed by 3 sparse ones.
    int32_t *dt = nullptr, *out = nullptr;
    std::vector<int32_t> ids((size_t) (cap * rows), -1);
    ck(cudaMalloc(&dt, steps.size() * sizeof(int32_t)), "dense steps malloc");
    ck(cudaMalloc(&out, ids.size() * sizeof(int32_t)), "dense ids malloc");
    ck(cudaMemcpy(dt, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "dense steps upload");
    ck(cudaMemset(out, 0xff, ids.size() * sizeof(int32_t)), "dense sentinel");
    // No backing score allocation: a mistaken score read must surface as a device error.
    k::qsa_block_topk_ref(nullptr, dt, dense, max_blocks, cap, s, out, nullptr);
    ck(cudaDeviceSynchronize(), "score-free dense top-k");
    ck(cudaMemcpy(ids.data(), out, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dense ids download");
    ck(cudaFree(dt), "dense steps free");
    ck(cudaFree(out), "dense ids free");
    for (int64_t row = 0; row < rows; ++row) {
        const auto live = row < dense ? steps[(size_t) (row * k::kStepCount + k::kStepWidth)] : 0;
        for (int64_t i = 0; i < cap; ++i)
            if (ids[(size_t) (row * cap + i)] != (i < live ? i : -1)) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const bool compact = argc == 2 && std::strcmp(argv[1], "--compact") == 0;
    const bool rank = argc == 2 && std::strcmp(argv[1], "--wave-rank") == 0;
    const bool wide = argc == 2 && std::strcmp(argv[1], "--wide-mask-replay") == 0;
    if (compact || rank || wide) {
        cudaDeviceProp p{};
        int count = 0, device = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == hipErrorNoDevice || (status == cudaSuccess && !count)) return 77;
        ck(status, "device count");
        ck(cudaGetDevice(&device), "device");
        ck(cudaGetDeviceProperties(&p, device), "device properties");
        if (!k::gfx_arch_is(p.gcnArchName, "gfx1101") || p.warpSize != 32) return 77;
        const auto s = k::qsa_real_shapes();
        if (s.idx_block != 4 || s.idx_top_k != 2048 || k::qsa_selection_width(k::kTopkMaxCells, s) != 2051) return 77;
        if (unsetenv("STRATA_TOPK_OLD")) return 1;
    }
    if (compact || rank) {
        if (unsetenv("STRATA_SHELF_QSA_WAVE") || setenv("STRATA_QSA_WAVE_RANK", rank ? "1" : "0", 1) ||
            setenv("STRATA_QSA_PREFIX", "1", 1) || setenv("STRATA_QSA_COMPACT", "1", 1)) return 1;
        for (const int n : {2054, 32771, 40960})
            if (!run_case(n, 8, 3, 40960, false)) return 1;
        return 0;
    }
    if (wide) {
        if (setenv("STRATA_QSA_WIDE_MASKS", "1", 1)) return 1;
        // Always under the same long score stride, so stock is actually wide.
        // First case also exercises dense identity and unused score padding.
        constexpr int64_t cap = 1 << 20;
        bool ok = true;
        for (int64_t n : {2051, 131072, 524291, 1048576}) {
            ok = run_case(n, 8, 3, cap, false, false) && ok;
            ok = run_case(n, 8, 3, cap, false, true) && ok;
        }
        return ok ? 0 : 1;
    }
#endif
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves
        const int64_t cases[][2] = {{9000, 9000},    {135160, 135160}, {135176, 135176}, {2100, 262144},
                                    {9000, 262144},  {32768, 262144},  {262144, 262144}, {300001, 524288},
                                    {524288, 524288}, {2054, 40960}, {32771, 40960}, {40960, 40960}};
        bool ok = check_score_free_dense();
        std::printf("%s score-free dense rows, padding, and sparse rows untouched\n", ok ? "PASS" : "FAIL");
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}
