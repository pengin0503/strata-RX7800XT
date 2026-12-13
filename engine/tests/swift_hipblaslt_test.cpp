#include "../src/prefill/swift_hipblaslt.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <set>
#include <tuple>

using namespace strata::prefill::hipblaslt;

int main() {
    int failures = 0;
#define CHECK(test) do { if (!(test)) { ++failures; std::fprintf(stderr, "line %d: %s\n", __LINE__, #test); } } while (0)
    // Synthetic IDs are used only to check selection. No GPU library or live file.
    const auto run = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("strata-swift-lt-" + std::to_string(run));
    if (!std::filesystem::create_directory(dir)) return 1;
    const auto path = dir / "shapes.txt";
    {
        std::ofstream out(path);
        out << "STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\n"
               "f16 8192 2048 8192 8192 1\n"
               "f16 8192 2048 8192 16384 2\n"
               "f16 2048 4096 2048 16384 3\n"
               "f16 512 2048 512 8192 4\n"
               "bf16 512 2048 512 8192 5\n"
               "bf16 512 2048 1024 8192 6\n"   // different ldy
               "bf16 2560 320 2560 8192 7\n";   // Flash-Next
    }
    TuningTable table;
    std::string err;
    CHECK(table.load(path.string(), "gfx1101", 100500, err));
    std::filesystem::remove(path);
    std::filesystem::remove(dir);
    std::set<std::tuple<int, int>> kept;
    auto resolve = [&](SwiftShape shape, int tokens) {
        const auto* row = table.closest(shape.type, shape.n, shape.k, shape.n, tokens);
        CHECK(row && kept.emplace(tokens, row->solution_id).second);
    };
    for (const char* flag : {"0", "1oops", ""}) {
        SwiftWarm s;
        s.configure("gfx1101", 100500, table, flag, "1");
        CHECK(!s.enabled && s.probe);
        s.prepare(table, 8192, resolve);
    }
    SwiftWarm wrong_gpu, wrong_version;
    wrong_gpu.configure("gfx1100", 100500, table, "1", "1");
    wrong_version.configure("gfx1101", 100501, table, "1", "1");
    CHECK(!wrong_gpu.enabled && !wrong_version.enabled);
    SwiftWarm s;
    s.configure("gfx1101:xnack-", 100500, table, "1", nullptr);
    CHECK(s.enabled && !s.probe);
    for (auto n : {-1, 0, 32769}) s.prepare(table, n, resolve);
    CHECK(kept.empty());
    s.prepare(table, 16384, resolve);
    s.prepare(table, 16384, resolve); // do not warm a second time
    CHECK(kept.size() == 4 && kept.count({16384, 2}) && !kept.count({16384, 1}));
    s.prepare(table, 6153, resolve);  // irregular tail: do not round the actual T
    CHECK(kept.size() == 8 && kept.count({6153, 1}) && !kept.count({8192, 1}));
    CHECK(kept.count({6153, 4}) && kept.count({6153, 5}) && !kept.count({6153, 6}));
    s.prepare(table, 8033, resolve);  // cap: subsequent widths use ordinary resolution
    CHECK(kept.size() == 8);
    return failures ? 1 : 0;
}
