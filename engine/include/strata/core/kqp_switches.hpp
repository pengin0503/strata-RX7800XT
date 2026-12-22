#pragma once
// Adapted from Niko1221/Strata commit 642d27b6 (Strata 0.2.37) for Linux + AMD RDNA3 (gfx1101, 16 GiB VRAM, 32 GiB RAM).
// Pure C++20 spill/prefetch policy helpers (no CUDA/Metal gates).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace strata::core::kqp_spill {

constexpr std::uint64_t kHeadroomBytes = 192ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kTwelveGiB = 12ULL * 1024ULL * 1024ULL * 1024ULL;

constexpr bool device_ok(bool discrete, std::uint64_t total_vram_bytes) noexcept {
    return discrete && total_vram_bytes > 0;
}

inline bool profile_is_uniform(const std::vector<std::pair<int, int>>& ranks,
                               int n_layers,
                               int n_expert) noexcept {
    if (ranks.empty()) return true;
    const std::size_t want = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert);
    if (n_layers <= 0 || n_expert <= 0 || ranks.size() != want) return false;
    bool exp_major = true;
    bool lay_major = true;
    for (std::size_t i = 0; i < want; ++i) {
        const int ii = static_cast<int>(i);
        if (ranks[i].first != (ii % n_layers) || ranks[i].second != (ii / n_layers)) exp_major = false;
        if (ranks[i].first != (ii / n_expert) || ranks[i].second != (ii % n_expert)) lay_major = false;
        if (!exp_major && !lay_major) return false;
    }
    return true;
}

inline std::string find_strp_profile(const std::string& profile_hint,
                                     const std::string& exe_path,
                                     const std::string& pack_hint,
                                     const char* env_override = nullptr) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (env_override && env_override[0] != '\0') {
        if (fs::is_regular_file(env_override, ec)) return env_override;
    }
    constexpr const char* kName = "qwen4_strp_ranks.bin";
    std::vector<fs::path> candidates;
    if (!profile_hint.empty()) {
        fs::path p(profile_hint);
        candidates.push_back(p.parent_path() / kName);
    }
    if (!pack_hint.empty()) {
        fs::path p(pack_hint);
        candidates.push_back(p / kName);
        candidates.push_back(p.parent_path() / kName);
    }
    if (!exe_path.empty()) {
        fs::path p(exe_path);
        candidates.push_back(p.parent_path() / kName);
        candidates.push_back(p.parent_path() / "data" / kName);
    }
    candidates.emplace_back("terminal/data/" + std::string(kName));
    candidates.emplace_back("data/" + std::string(kName));
    for (const auto& c : candidates) {
        ec.clear();
        if (!c.empty() && fs::is_regular_file(c, ec)) return c.string();
    }
    return {};
}

constexpr bool fast_adapt_applies(double cov) noexcept {
    return cov >= 0.25 && cov < 0.98;
}

constexpr double pin_frac(bool calibrated_strp, double cov) noexcept {
    if (!calibrated_strp) return 0.0;
    if (cov >= 0.55) return 0.35;
    if (cov >= 0.20) return 0.20;
    return 0.0;
}

constexpr bool want_all_gpu(bool exact) noexcept {
    return exact;
}

struct ForesightSwapPlan {
    int auto_slots = 0;
    int budget = 256;
    int depth = 2;
};

constexpr ForesightSwapPlan fs_auto_plan(std::uint64_t total_vram_bytes,
                                         std::uint64_t free_vram_bytes,
                                         std::uint64_t bytes_per_slot,
                                         bool pipelined) noexcept {
    ForesightSwapPlan p{};
    p.budget = 256;
    p.depth = pipelined ? 4 : 2;
    if (bytes_per_slot == 0 || free_vram_bytes <= kHeadroomBytes) {
        p.auto_slots = 0;
        return p;
    }
    const std::uint64_t avail = free_vram_bytes - kHeadroomBytes;
    int s = (total_vram_bytes >= kTwelveGiB) ? 4 : 2;
    while (s > 0 && static_cast<std::uint64_t>(s) * bytes_per_slot > avail) {
        --s;
    }
    p.auto_slots = s;
    return p;
}

}  // namespace strata::core::kqp_spill
