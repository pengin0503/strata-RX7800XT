#include "strata/prefill/swift_lm_qsa.hpp"
#include "strata/prefill/projection_label.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); std::abort(); } } while (false)

int main() {
    using namespace strata::prefill;
    size_t cases = 0;
    for (int64_t rows : {1, 63, 64, 65, 255, 256, 257, 512, 2049, 4096, 8192, 32768, 65535, 65536})
        for (int64_t dense : {int64_t(-1), int64_t(0), rows / 2, rows - 1, rows, rows + 1})
            for (int mode = -1; mode <= 2; ++mode)
                for (bool eligible : {false, true}) {
                    const auto p = swift_lm_dense_plan(mode, rows, dense, eligible);
                    const auto original = dense >= 0 && dense <= rows ? dense : 0;
                    const auto omitted = eligible && mode == 1 && rows >= 256 && rows <= 65535 ? original : 0;
                    CHECK(p.before() == original - omitted);
                    CHECK(p.rebuild(false) == omitted);
                    CHECK(p.rebuild(true) == 0);
                    CHECK(p.omitted(true) == omitted && p.omitted(false) == 0);
                    const auto skip = swift_lm_query_skip(mode, rows, dense, eligible);
                    const bool active = mode == 1 && eligible && dense > 0 && dense < rows && rows - dense >= 64;
                    CHECK(skip == (active ? dense - dense % 64 : 0));
                    ++cases;
                }

    struct Sub { int seg; int64_t c0, T, t0; };
    for (int64_t rows : {256, 4096, 4097, 8192, 8193, 32768, 65536}) {
        const auto want = uint64_t(rows) * kQsaRopePairs * sizeof(QsaRopePair);
        CHECK(swift_lm_rope_room(1, rows, 1000, 2000, 3000 + want) == want);
        CHECK(swift_lm_rope_room(1, rows, 1000, 2000, 2999 + want) == 0);
        CHECK(swift_lm_rope_room(0, rows, 0, 0, UINT64_MAX) == 0);
        std::vector<Sub> subs;
        for (int64_t t = 0; t < rows; t += 4096) {
            const auto count = rows - t > 4096 ? 4096 : rows - t;
            subs.push_back({0, 19 + t, count, t});
        }
        CHECK(swift_lm_rope_covers(subs, 127, rows + 19, rows));
        CHECK(!swift_lm_rope_covers(subs, INT32_MAX, rows + 19, rows));
        CHECK(!swift_lm_rope_covers(subs, 127, rows + 18, rows));
        CHECK(!swift_lm_rope_covers(subs, 127, rows + 19, rows - 1));
        auto bad = subs; ++bad.back().t0;
        CHECK(!swift_lm_rope_covers(bad, 127, rows + 19, rows));
        bad = subs; bad.back().seg = 1;
        CHECK(!swift_lm_rope_covers(bad, 127, rows + 19, rows));
        bad = subs; ++bad.back().c0;
        CHECK(!swift_lm_rope_covers(bad, 127, rows + 19, rows));
        bad = subs; bad.back().T = INT64_MAX;
        CHECK(!swift_lm_rope_covers(bad, 127, rows + 19, rows));
        ++cases;
    }
    CHECK(swift_lm_rope_room(1, 65537, 0, 0, UINT64_MAX) == 0);
    CHECK(swift_lm_rope_room(1, 8192, UINT64_MAX, 1, UINT64_MAX) == 0);
    struct View {
        mutable int calls = 0;
        std::string name(const char* suffix) const { ++calls; return std::string("blk.17.") + suffix; }
    } view;
    const std::string hc = "hc_ffn_up.weight";
    for (int i = 0; i < 1024; ++i) {
        const ProjectionLabel<View> desc(view, "indexer.q_proj.weight");
        const ProjectionLabel<View> hc_desc(hc);
        CHECK(view.calls == 0);  // hot path takes neither formatting nor allocation
        (void) desc; (void) hc_desc;
    }
    CHECK(ProjectionLabel<View>(view, "indexer.q_proj.weight").diagnostic() == "blk.17.indexer.q_proj.weight");
    CHECK(view.calls == 1 && ProjectionLabel<View>(hc).diagnostic() == hc);
    std::printf("Swift LM QSA: %zu schedules\n", cases);
}
