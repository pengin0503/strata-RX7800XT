// qsa_batch_problem (include/strata/kernels/qsa_batch_check.hpp): each failed predicate of the batch indexer append names itself (#5822).  No GPU.
#include <cstdio>
#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include "strata/kernels/qsa_batch_check.hpp"
#include "strata/kernels/cpu/swift_layout.hpp"

using strata::kernels::QsaBatchArgs;
using strata::kernels::qsa_batch_problem;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

static QsaBatchArgs good() {
    QsaBatchArgs a;
    a.idx_dim = a.want_dim = 128;
    a.idx_block = a.want_block = 4;
    a.n_rot = a.want_rot = 64;
    a.n = 402;
    a.p0 = 100817;
    a.max_cells = 196608;
    a.pos_base = 0;
    a.epsilon = 1e-6f;
    return a;
}

static void tail_writeback() {
    using strata::kernels::qsa_tail_write_plan;
    // Independent reference: append the incoming positions serially; only
    // slots 0..2 survive. A full pooled block must see the original tail.
    for (int p0 : {0, 1, 2, 3, 4, 127, 8191, 1048301}) for (int n = 1; n <= 259; ++n) {
        int completed = -1, first = -1;
        std::array<int, 3> original{-1, -2, -3}, ref = original, got = original;
        for (int pos = p0; pos < p0 + n; ++pos) {
            if (pos % 4 < 3) ref[pos % 4] = pos;
            else {
                if (first < 0) first = pos / 4;
                completed = pos / 4;
            }
        }
        const auto plan = qsa_tail_write_plan(p0, n);
        CHECK(plan.owner == (p0 % 4 || first == -1 ? first : completed));
        if (plan.owner < 0) continue;
        for (int slot = 0; slot < 3; ++slot) {
            const auto src = plan.source(slot);
            if (src >= 0) got[slot] = p0 + int(src);
            CHECK(plan.reuses_key(slot) == (src >= 0 && (p0 + src) / 4 == plan.owner));
        }
        CHECK(got == ref);
    }
}
static void swift_roster() {
    using namespace strata::kernels::cpu;
    strata::core::ModelGeometry g{};
    g.n_embd = 2048; g.n_layers = 40; g.n_head = 16; g.n_ff = g.n_ff_shexp = 512;
    g.n_expert = 256; g.n_expert_used = 8; g.n_mtp_layers = 1;
    g.hc_lr = 256; g.ssm_v_heads = 32; g.ssm_value_dim = 4096; g.ssm_conv_channels = 8192;
    ExpertLayout layout;
    layout.native = true; layout.n_layers = 40; layout.n_expert = 256;
    layout.fmt.resize(40);
    auto set = [&](std::initializer_list<int> layers, int gu, int down) {
        for (int i : layers) {
            auto& f = layout.fmt[i];
            f.gu_type = gu; f.d_type = down; f.n_embd = 2048; f.n_ff = 512;
        }
    };
    set({0,4,9,14},16,21); set({1},29,16); set({2},16,17); set({3,28},22,22);
    set({5,22},17,21); set({6,11,17,18,33},22,21); set({8,10},22,18);
    set({7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39},21,21);
    set({12},17,22); set({13,34},18,21); set({26},17,18); set({35},21,22); set({37},18,18);
    CHECK(is_swift_iq3_xxs(layout, g));
    for (auto& f : layout.fmt) {
        ++f.gu_type; CHECK(!is_swift_iq3_xxs(layout, g)); --f.gu_type;
        ++f.d_type; CHECK(!is_swift_iq3_xxs(layout, g)); --f.d_type;
        f.had_d = true; CHECK(!is_swift_iq3_xxs(layout, g)); f.had_d = false;
        ++f.n_ff; CHECK(!is_swift_iq3_xxs(layout, g)); --f.n_ff;
    }
    ++g.n_head; CHECK(!is_swift_iq3_xxs(layout, g)); --g.n_head;
    layout.native = false; CHECK(!is_swift_iq3_xxs(layout, g)); layout.native = true;
    layout.fmt.pop_back(); CHECK(!is_swift_iq3_xxs(layout, g));
}

int main() {
    swift_roster();
    tail_writeback();
    { auto a = good(); a.n = INT64_MAX; CHECK(has(qsa_batch_problem(a), "positions")); }
    { auto a = good(); a.p0 = INT64_MAX; CHECK(has(qsa_batch_problem(a), "positions")); }
    { auto a = good(); a.pos_base = INT64_MAX - 3; CHECK(has(qsa_batch_problem(a), "passes 2^31")); }
    { auto a = good(); a.n = 0; CHECK(!qsa_batch_problem(a).empty()); }
    { auto a = good(); a.n = -1; CHECK(!qsa_batch_problem(a).empty()); }
    CHECK(qsa_batch_problem(good()).empty());
    { QsaBatchArgs a = good(); a.has_stream = false; CHECK(has(qsa_batch_problem(a), "no stream")); }
    { QsaBatchArgs a = good(); a.idx_dim = 64; CHECK(has(qsa_batch_problem(a), "geometry idx_dim 64")); }
    { QsaBatchArgs a = good(); a.p0 = -1; CHECK(has(qsa_batch_problem(a), "negative")); }
    // the case a prefix reuse can produce: positions past the session's cells; the text carries p0, n and the cells
    { QsaBatchArgs a = good(); a.p0 = 196500; a.n = 402;
      const std::string s = qsa_batch_problem(a);
      CHECK(has(s, "p0 196500") && has(s, "n 402") && has(s, "196608 cells")); }
    { QsaBatchArgs a = good(); a.max_cells = (int64_t) 1 << 32; a.p0 = 0; a.n = 1; CHECK(has(qsa_batch_problem(a), "max_cells")); }
    { QsaBatchArgs a = good(); a.pos_base = 6; CHECK(has(qsa_batch_problem(a), "multiple of the block 4")); }
    { QsaBatchArgs a = good(); a.epsilon = 0.0f; CHECK(has(qsa_batch_problem(a), "epsilon")); }
    { QsaBatchArgs a = good(); a.epsilon = std::numeric_limits<float>::quiet_NaN(); CHECK(has(qsa_batch_problem(a), "epsilon")); }
    { QsaBatchArgs a = good(); a.rope_problem = "freq_base must be positive"; CHECK(has(qsa_batch_problem(a), "RoPE scaling: freq_base must be positive")); }
    // the old text stays the start of every message
    { QsaBatchArgs a = good(); a.epsilon = -1.0f; CHECK(qsa_batch_problem(a).rfind("native QSA indexer (batch): bad geometry, positions, parameters or scaling", 0) == 0); }
    if (failed) { std::fprintf(stderr, "qsa_batch_check_test: %d failed\n", failed); return 1; }
    std::printf("qsa_batch_check_test: ok\n");
    return 0;
}
