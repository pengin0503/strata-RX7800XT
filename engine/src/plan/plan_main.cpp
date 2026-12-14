// strata-plan: print the hardware-free reference memory plan, or say why it does not close.
#include "strata/plan/plan.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>

int main(int argc, char** argv) {
    uint64_t ctx = 20480;
    uint64_t free_vram = 12000000000ull; // nominal bytes; pass actual free VRAM via --vram
    std::optional<uint64_t> pool;
    strata::plan::Costs costs;
    bool slot_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next = [&]() -> uint64_t {
            const char* flag = argv[i];
            if (++i >= argc) {
                std::fprintf(stderr, "%s needs a value\n", flag);
                std::exit(2);
            }
            const char* end = argv[i] + std::strlen(argv[i]);
            uint64_t value = 0;
            const auto result = std::from_chars(argv[i], end, value, 10);
            if (result.ec != std::errc{} || result.ptr != end) {
                std::fprintf(stderr, "%s needs an unsigned decimal integer, got '%s'\n", flag, argv[i]);
                std::exit(2);
            }
            return value;
        };
        if (a == "--max-context") ctx = next();
        else if (a == "--vram") free_vram = next();
        else if (a == "--dense") costs.dense_bytes = next();
        else if (a == "--embd") costs.embd_bytes = next();
        else if (a == "--mtp") costs.mtp_bytes = next();
        else if (a == "--workspace") costs.workspace_bytes = next();
        else if (a == "--state") costs.state_bytes = next();
        else if (a == "--pool") pool = next();
        else if (a == "--expert-blob") {
            costs.expert_blob = next();
            slot_given = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: strata-plan [--max-context N] [--vram BYTES] [--dense B] [--embd B] [--mtp B]\n"
                        "                   [--workspace B] [--state B] [--pool B] [--expert-blob B]\n"
                        "  --state defaults to the compiled geometry's GDN recurrence + conv history.\n"
                        "  --vram: free bytes before all listed allocations. --pool overrides --vram and\n"
                        "  denotes bytes remaining AFTER dense and embedding weights.\n"
                        "  --expert-blob: actual resident slot width (default: nominal Flash-Next Q2_0).\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (pool) {
        free_vram = *pool;
        costs.dense_bytes = costs.embd_bytes = 0; // already paid before entering this pool
    }
    try {
        const strata::plan::Geometry g;
        auto p = strata::plan::make_plan(ctx, g, costs, free_vram);
        if (!slot_given && g.n_expert)
            p.notes.emplace_back("nominal Flash-Next Q2_0 slot size; supply --expert-blob for the actual pack");
        if (pool) p.notes.emplace_back("pool already excludes dense and embedding bytes");
        std::printf("geometry: %s\n%s", strata::core::kGeometryName, strata::plan::to_string(p).c_str());
        return 0;
    } catch (const strata::plan::DoesNotClose& e) {
        std::fprintf(stderr, "strata-plan: %s\n", e.what());
        return 1;
    }
}
