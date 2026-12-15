// Compare search pricing with generate.cpp's unaccelerated add_foreign / trim logic.
// Real index files and WeightTable::pool_bytes; the loader is linked but never uploads.
#include "strata/core/weights.hpp"
#include "strata/platform/memory.hpp"
#include "strata/program/split_rules.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>
#include <stdexcept>

namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
void advise_willneed(int, uint64_t, uint64_t) {}
}

namespace fs = std::filesystem;
using strata::core::WeightTable;
using strata::core::SplitPoolIndex;
using Names = std::set<std::string>;
using Layers = std::vector<std::vector<std::string>>;
using Range = std::pair<int, int>;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("split pool check"); } } while (0)

#ifdef SPLIT_POOL_COUNTERS
static int opens, lines;
extern "C" FILE* __real_fopen(const char*, const char*);
extern "C" FILE* __wrap_fopen(const char* path, const char* mode) {
    ++opens;
    return __real_fopen(path, mode);
}
extern "C" char* __real_fgets(char*, int, FILE*);
extern "C" char* __wrap_fgets(char* s, int n, FILE* f) {
    auto* line = __real_fgets(s, n, f);
    if (line) ++lines;
    return line;
}
#endif

// Independent reference for the names, including the original substring PLE rule.
// The primary card's router exemption does not apply to the later cards being priced.
static void names(const std::string& pack, Names& skip, Layers* rows, int lb, int le) {
    FILE* f = std::fopen((pack + "/index.txt").c_str(), "rb");
    CHECK(f);
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (*line == '#' || std::sscanf(line, "%255s", name) != 1 ||
            std::strncmp(name, "blk.", 4) || std::strstr(name, "ple")) continue;
        if (rows) {
            const long l = std::strtol(name + 4, nullptr, 10);
            if (l >= 0 && l < (long) rows->size() && !skip.count(name)) (*rows)[l].push_back(name);
        } else {
            const auto l = std::atoll(name + 4);
            if (l < lb || l >= le) skip.insert(name);
        }
    }
    std::fclose(f);
}

struct Result {
    Layers rows;
    std::vector<uint64_t> bytes;
};

static Result run(const std::string& pack, Names base, int n, const std::set<Range>& ranges, bool fast) {
    Result r{Layers(n), {}};
    std::string err;
#ifdef SPLIT_POOL_COUNTERS
    opens = lines = 0;
    const auto begin = std::chrono::steady_clock::now();
#endif
    SplitPoolIndex plan;
    if (fast) CHECK(plan.prepare(pack, base, r.rows));
    else names(pack, base, &r.rows, 0, 0);
    for (int l = 0; l < n; ++l) {
        uint64_t b = 0;
        if (fast) CHECK(plan.without_layer(l, b));
        else {
            Names without = base;
            without.insert(r.rows[l].begin(), r.rows[l].end());
            CHECK(WeightTable::pool_bytes(pack, b, err, &without));
        }
        r.bytes.push_back(b);
    }
    for (const auto& [lb, le] : ranges) {
        uint64_t b = 0;
        if (fast) CHECK(plan.stage_bytes(lb, le, b));
        else {
            Names skip = base;
            names(pack, skip, nullptr, lb, le);
            CHECK(WeightTable::pool_bytes(pack, b, err, skip.empty() ? nullptr : &skip));
        }
        r.bytes.push_back(b);
    }
#ifdef SPLIT_POOL_COUNTERS
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin);
    std::printf("%s: trim=%d stages=%zu opens=%d parsed_lines=%d ms=%.3f\n",
                fast ? "prefix" : "legacy", n, ranges.size(), opens, lines, elapsed.count());
    if (fast) {
        CHECK(opens <= 1 + n + (int) ranges.size());
        CHECK(lines <= 1022);
    }
#endif
    return r;
}

int main() try {
    const auto dir = fs::temp_directory_path() / ("strata-split-pool-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    const auto pack = dir.string();
    const auto idx = dir / "index.txt";
    // Synthetic, non-uniform 40-layer pack. Use the search's two- and three-card
    // candidate sets, not one price per stage occurrence (carve_memo).
    Names base{"output.weight", "token_embd.weight"};
    std::ofstream f(idx);
    f << "# align 256 pool 999999999 tensors 1021\n";
    int count = 0;
    auto row = [&](const std::string& name) {
        f << name << " 0 0 0 0 0 " << (count++ * 7193 % 65537) << " 256 4 8 0 32 0 0 0 0 0 0 0\n";
    };
    for (const auto& s : base) row(s);
    for (int i = 0; i < 19; ++i) row("global." + std::to_string(i));
    for (int l = 0; l < 40; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        row(p + "ffn_gate_inp.weight");
        row(p + "hc_attn_down.weight");
        row(p + "ple_key.weight");
        for (int j = 0; j < 22; ++j) {
            const auto name = p + "proj_" + std::to_string(j) + ".weight";
            row(name);
            if (j < 6) base.insert(name);
        }
    }
    f.close();
    CHECK(count == 1021 && f.good());
    std::set<Range> two, three;
    for (int i = 2; i < 40; ++i) {
        two.emplace(i, 40);
        for (int j = i + 1; j < 40; ++j) {
            three.emplace(i, j);
            three.emplace(j, 40);
        }
    }
    CHECK(two.size() == 38 && three.size() == 740);
    // Default advice also predicts the chosen placement without the first
    // card(s). Example winning cuts, not measured choices of the search.
    auto advice = [](std::set<Range>& ranges, std::vector<int64_t> cuts) {
        for (int drop = 1; drop <= (int) cuts.size(); ++drop) {
            const auto at = strata::program::split_rules::without_first(cuts, drop);
            for (size_t i = 0; i < at.size(); ++i) ranges.emplace(at[i], i + 1 < at.size() ? at[i + 1] : 40);
        }
    };
    advice(two, {19});
    advice(three, {12, 26});
    CHECK(two.size() == 39 && three.size() == 743);
    for (const auto* ranges : {&two, &three}) {
        const bool reverse = std::getenv("STRATA_TEST_PREFIX_FIRST") != nullptr;
        auto a = run(pack, base, 40, *ranges, reverse);
        auto b = run(pack, base, 40, *ranges, !reverse);
        CHECK(a.rows == b.rows && a.bytes == b.bytes);
    }
    // Non-power-of-two alignment, repeated PLE and zero-size local rows.
    // A foreign zero-byte row still selects compact pricing, not the header.
    const std::string header = "# align 3 pool 99 tensors 4\n";
    const std::string text = header +
        "global 0 0 0 0 0 4\nblk.0.sample 0 0 0 0 0 1\n"
        "blk.0.ffn_gate_inp.weight 0 0 0 0 0 7\nblk.2.zero 0 0 0 0 0 0\n";
    std::ofstream(idx) << text;
    SplitPoolIndex plan;
    Layers layers(3);
    CHECK(plan.prepare(pack, {}, layers));
    uint64_t b = 0;
    CHECK(plan.stage_bytes(0, 3, b) && b == 99);  // nullptr skip
    CHECK(plan.stage_bytes(0, 2, b) && b == 18);  // zero row excluded
    CHECK(plan.stage_bytes(2, 3, b) && b == 9);   // PLE substring survives, router does not
    CHECK(plan.without_layer(1, b) && b == 18);    // &empty skip
    CHECK(plan.without_layer(0, b) && b == 9);
    CHECK(!plan.stage_bytes(-1, 2, b) && !plan.stage_bytes(2, 1, b) && !plan.without_layer(3, b));
    CHECK(plan.prepare(pack, {"missing"}, layers) && plan.stage_bytes(0, 3, b) && b == 18);
    // New contents with the original size and mtime cannot use the old prices.
    const auto when = fs::last_write_time(idx);
    auto changed = text;
    changed[changed.find(" 7\n") + 1] = '1';
    std::ofstream(idx) << changed;
    fs::last_write_time(idx, when);
    CHECK(!plan.stage_bytes(0, 2, b) && !plan.without_layer(0, b));
    Names skip{"blk.2.zero"};
    std::string err;
    CHECK(WeightTable::pool_bytes(pack, b, err, &skip) && b == 12);
    CHECK(plan.prepare(pack, {}, layers));
    std::ofstream(idx, std::ios::app) << "#\n";
    CHECK(!plan.stage_bytes(0, 2, b));
    fs::remove(idx);
    CHECK(!plan.without_layer(1, b) && !plan.prepare(pack, {}, layers));
    CHECK(!WeightTable::pool_bytes(pack, b, err) && err == "cannot open " + pack + "/index.txt");

    // Any invalid fast-path assumption defers to the old skip-sensitive parser.
    const std::string overflow = "# align 3 pool 66 tensors 2\nblk.2.bad 0 0 0 0 0 18446744073709551615\ng 0 0 0 0 0 1\n";
    const std::string one = "blk.0.foo 0 0 0 0 0 3\n";
    for (const auto& bad : {std::string("no header\n"), text + "broken\n", text + header, overflow,
                            "# align 3 pool 18446744073709551616 tensors 1\n" + one,
                            "# align 256 pool 3 tensors 1\n" + one + one,
                            "# align 256 pool 3 tensors 7\n" + one,
                            "# align 0 pool 3 tensors 1\n" + one,
                            std::string("# align 256 pool 3 tensors 1\ng 0 0 0 0 0 18446744073709551615\n"),
                            text + "blk.2.zero 0 0 0 0 0 3\n", text + "blk.4.foo 0 0 0 0 0 1\n",
                            text + std::string("#\0x\n", 4), text + "#" + std::string(1u << 20, 'x')}) {
        std::ofstream(idx, std::ios::binary) << bad;
        const auto before = layers;
        CHECK(!plan.prepare(pack, {}, layers) && layers == before);
        CHECK(!plan.stage_bytes(0, 3, b) && !plan.without_layer(0, b));
    }
    std::ofstream(idx) << overflow;
    CHECK(!WeightTable::pool_bytes(pack, b, err, &skip) &&
          err == "index.txt: compacted pool size overflow in " + pack + "/index.txt");
    skip = {"blk.2.bad"};
    CHECK(WeightTable::pool_bytes(pack, b, err, &skip) && b == 3);
    std::puts("split_pool_index_test: PASS");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
