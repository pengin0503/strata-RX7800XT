// Exercise the production PLE subbatch loop on CPU. The projections below deliberately overwrite
// their outputs immediately; an early write to the loaned value buffer would corrupt the conversion.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/ple_q8_groups.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/quantize_act.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using cudaStream_t = void*;
namespace k = strata::kernels;
constexpr int64_t N = k::NG_N_EMBD, D = k::NG_HC_DIM, T = 7;
constexpr int kPfPle = 1;
struct PfTimer { void mark(int, void*) {} };
double ms_since(Clock::time_point) { return 0; }
bool bf16x2(bool lo) { return lo; }
uint16_t wk, wv;
struct Audit {
    const uint8_t* raw;
    const float* reference;
    float* residual;
    float* loan;
    int consumed, keys, values, calls, fail;
    bool packed, native, lo, image, recompute;
    uint16_t* key_image = nullptr;
} a;

void to_f16(const float* x, uint16_t* hi, int64_t n, void* cs) {
    assert(!a.image && cs == &a && (a.packed ? a.loan : a.reference + a.consumed * N) == x);
    for (int64_t i = 0; i < n; ++i) {
        assert(x[i] == float((a.consumed * N + i) % 251));
        hi[i] = uint16_t(x[i]);
    }
}
void to_bf16(const float* x, uint16_t* hi, int64_t n, void* cs, uint16_t* lo) {
    to_f16(x, hi, n, cs);
    assert((lo != nullptr) == a.lo);
    if (lo) std::fill_n(lo, n, 999);
}
bool mock_q8_image(uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* cs) {
    assert(a.image && a.packed && cs == &a);
    assert(n == std::min<int64_t>(3, T - a.consumed) * N);
    assert(hi && bool(lo) == a.lo && bool(key) == a.native && (!key || (key != hi && key != lo)));
    if (++a.calls == a.fail) return false;
    a.key_image = key;
    for (int64_t i = 0; i < n; ++i) {
        hi[i] = uint16_t((a.consumed * N + i) % 251);
        if (lo) lo[i] = 999;
        if (key) key[i] = hi[i] + 500;   // deliberately different from the value image
    }
    return true;
}
bool enqueue_ple_q8_image(const uint8_t* raw, uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* cs) {
    assert(raw == a.raw + a.consumed * (N / 32) * 34);
    return mock_q8_image(hi, lo, key, n, cs);
}
bool enqueue_ple_q8_group_image(const uint8_t* raw, size_t tokens, size_t distinct, size_t s0,
                               uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* cs) {
    assert(raw == a.raw && tokens == k::ple_q8_groups::min_tokens && distinct == 1);
    assert(s0 == size_t(a.consumed));
    return mock_q8_image(hi, lo, key, n, cs);
}
struct Gemm {
    void bf16(const uint16_t* x, const uint16_t* w, float* y, int64_t nb,
              int64_t out, int64_t in, int = 0, float beta = 0) {
        const bool value = w == &wv;
        assert(in == N && out == (value ? N : D));
        if (a.packed && !a.image) assert((y == a.loan) == value);
        assert(!value || a.keys == (1 + int(!a.native && a.lo)));
        for (int64_t i = 0; i < nb * N; ++i)
            assert(x[i] == (beta ? 999 : (a.consumed * N + i) % 251 + (a.image && a.native && !value ? 500 : 0)));
        std::fill_n(y, nb * out, -100.0f);
        ++(value ? a.values : a.keys);
    }
    void native(const uint16_t* x, int, const void*, float* y, int64_t nb, int64_t out, int64_t in) {
        assert(a.native && (!a.image || x == a.key_image));
        bf16(x, &wk, y, nb, out, in);
    }
};
struct Model {
    uint8_t* region;
    size_t region_bytes;
    float* ple_emb;
    float* R;
    bool f16_io;
    Gemm gemm{};
    float* ple_norm = nullptr;
};
#define STRATA_USE_HIP 1
#include "engine/src/prefill/prefill_ple_block.inl"
static_assert(ple_batch_rows(64, 0) == 0);
static_assert(ple_batch_rows(64, 3) == 3);
static_assert(ple_batch_rows(64, UINT64_MAX) == 64);
static_assert(ple_batch_rows(INT64_MAX, UINT64_MAX) == (std::numeric_limits<int>::max)());
}  // namespace

namespace strata::kernels {
bool enqueue_dequant_q8_0(const uint8_t* raw, float* dst, int64_t n, void* cs) {
    assert(!a.image && cs == &a && a.packed && raw == a.raw + a.consumed * (N / 32) * 34);
    assert(n == std::min<int64_t>(3, T - a.consumed) * N);
    if (++a.calls == a.fail) return false;
    a.loan = dst;
    std::copy_n(a.reference + a.consumed * N, n, dst);
    return true;
}
static void check_postops(float* key, float* r, const float* val, float* qn, float* gated,
                          float* gate, int nb, void* cs, bool recompute) {
    assert(cs == &a && r == a.residual + a.consumed * D && a.values == 1 + int(a.lo));
    assert(recompute == a.recompute && qn == key + nb * D && gate == val + nb * N);
    if (recompute) assert(gated == nullptr && val == qn + nb * D);
    else assert(gated == qn + nb * D && val == gated + nb * D);
    assert(val[0] == -100.0f && val[nb * N - 1] == -100.0f);
    if (a.image && a.native) {
        assert(reinterpret_cast<uint16_t*>(qn) == a.key_image);
        std::fill_n(qn, nb * D, -27.0f);
    }
    a.consumed += nb;
    a.keys = a.values = 0;
}
void native_ple_postops_batch(float* key, float* r, const float* val, float*, const PleWeights&,
                              float* qn, float* gated, float* gate, int nb, void* cs) {
    check_postops(key, r, val, qn, gated, gate, nb, cs, false);
}
void native_ple_postops_batch_recompute(float* key, float* r, const float* val, float*, const PleWeights&,
                                        float* qn, float* gate, int nb, void* cs) {
    check_postops(key, r, val, qn, nullptr, gate, nb, cs, true);
}
void ple_block(const float*, const float*, const float*, const PleWeights&, PleOut&, void*, void*) { assert(false); }
void ple_history_advance(float*, const float*, void*) { assert(false); }
}

int main() {
    // LM's fixed-size pinned slots keep FP32 as the fallback format.
    size_t bytes_out = 0;
    using Lm = PleLmTransfer;
    for (int mode = -1; mode <= 3; ++mode) for (bool pinned : {false, true}) {
        for (int t : {0, 1, 63, 64, 513, 4095, 4096, 65536, 65537}) {
            const bool request = N == 2048 && (mode == 1 || mode == 2) && pinned && t >= 64;
            assert(Lm::request(mode, pinned, t) == request);
            assert(Lm::request_groups(mode, pinned, t) == (request && mode == 2 && t >= 4096 && t <= 65536));
        }
    }
    assert((Lm{}).bytes(513, bytes_out) && bytes_out == 513 * N * sizeof(float));
    assert(!(Lm{}).bytes(0, bytes_out) && !(Lm{}).bytes(-1, bytes_out));
    assert((Lm{true, 0}).bytes(513, bytes_out) && bytes_out == 513 * k::PLE_N_HEADS * k::PLE_ROW_BYTES_Q8_0);
    assert(!(Lm{false, 1}).bytes(4096, bytes_out));
    assert(!(Lm{true, 1}).bytes(63, bytes_out));
    assert(!(Lm{true, 1}).bytes(4095, bytes_out));
    assert(!(Lm{true, 7169}).bytes(4096, bytes_out));
    if constexpr (N == 2048) {
        assert((Lm{true, 1}).bytes(4096, bytes_out) && bytes_out == 33856);
        assert((Lm{true, 7168}).bytes(4096, bytes_out) && bytes_out == 7831552);
    } else {
        assert(!(Lm{true, 1}).bytes(4096, bytes_out));
    }

    for (bool recompute : {false, true}) {
        assert(ple_batch_token_bytes(true, recompute) - ple_batch_token_bytes(false, recompute) == uint64_t(N) * 2);
        const uint64_t hi_only = 64 * ple_batch_token_bytes(false, recompute);
        assert(ple_batch_budget_ok(hi_only, false, recompute));
        assert(ple_batch_budget_ok(hi_only, true, recompute) == !recompute);
    }
    assert(ple_batch_token_bytes(false, false) - ple_batch_token_bytes(false, true) == uint64_t(D) * sizeof(float));
    std::vector<float> emb(T * N), raw(T * N, -1), residual(T * D);
    for (size_t i = 0; i < emb.size(); ++i) emb[i] = float(i % 251);
    for (bool recompute : {false, true}) for (bool lo : {false, true}) for (bool native : {false, true}) for (int trial : {0, 1, 2, 3, 4}) {
        const bool packed = trial != 0, image = trial >= 3, fail = trial == 2 || trial == 4;
        const size_t bytes = 3 * (((recompute ? 2 : 3) * D + N + 4) * 4 + N * (lo ? 4 : 2) + 4096);
        assert(bytes == 3 * ple_batch_token_bytes(lo, recompute));
        std::vector<float> scratch(bytes / 4 + 4, -123.0f);
        Model m{reinterpret_cast<uint8_t*>(scratch.data()), bytes, packed ? raw.data() : emb.data(), residual.data(), lo};
        a = {reinterpret_cast<const uint8_t*>(raw.data()), emb.data(), residual.data(), nullptr,
             0, 0, 0, 0, fail ? 2 : 0, packed, native, lo, image, recompute};
        k::PleWeights pw{};
        pw.value_bf16 = &wv;
        if (native) pw.key_native_data = &wk;
        else pw.key_bf16 = &wk;
        PfTimer pt;
        double ms = 0;
        std::string err;
        PleImageStats stats;
        bool ok = run_ple_block(m, nullptr, pw, nullptr, T, true, recompute, &a, pt, ms, err, packed, image || !packed, &stats);
        assert(ok == !fail && ok == err.empty());
        assert(a.calls == (!packed ? 0 : fail ? 2 : 3));
        assert(stats.expanded == (packed && !image ? (fail ? 1 : 3) : 0));
        assert(stats.fused == (image ? (fail ? 1 : 3) : 0));
        assert(stats.tokens == (!packed ? 0 : fail ? 3 : T));
        assert(a.consumed == (ok ? T : 3) && a.keys == 0 && a.values == 0);
        assert(std::all_of(raw.begin(), raw.end(), [](float f) { return f == -1; }));
        assert(std::all_of(scratch.end() - 4, scratch.end(), [](float f) { return f == -123.0f; }));
    }
    {
        const size_t bytes = 3 * ple_batch_token_bytes(false, false);
        std::vector<float> scratch(bytes / 4, -123.0f);
        Model m{reinterpret_cast<uint8_t*>(scratch.data()), bytes, raw.data(), residual.data(), false};
        a = {reinterpret_cast<const uint8_t*>(raw.data()), emb.data(), residual.data(),
             nullptr, 0, 0, 0, 0, 2, true, true, false, true, false};
        k::PleWeights pw{};
        pw.value_bf16 = &wv;
        pw.key_native_data = &wk;
        PfTimer pt;
        double ms = 0;
        std::string err;
        PleImageStats stats;
        assert(!run_ple_block(m, nullptr, pw, nullptr, T, true, false, &a, pt, ms, err, true, true, &stats, 1));
        assert(err == "prefill PLE: invalid indexed image layout" && a.calls == 0);
        // Force the second conversion to fail: only two small subbatches need buffers.
        assert(!run_ple_block(m, nullptr, pw, nullptr, k::ple_q8_groups::min_tokens,
                              true, false, &a, pt, ms, err, true, true, &stats, 1));
        if (N == 2048) {
            assert(err == "prefill PLE: indexed Q8_0 image launch failed");
            assert(a.calls == 2 && a.consumed == 3 && stats.indexed == 1 && stats.fused == 1 && stats.tokens == 3);
        } else {
            assert(err == "prefill PLE: invalid indexed image layout");
            assert(a.calls == 0 && stats.indexed == 0);
        }
    }
}
