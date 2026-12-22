// src/prefill/rocblas_tuning.hpp - RX 7800 XT (gfx1101) rocBLAS solution table for prompt-path FP16-out GEMMs (ROCm 10.2).
//
// Gemm::f16_inplace reads a tuned solution table through STRATA_ROCBLAS_TUNING. Indices are valid for one
// architecture (feature-normalized, e.g., gfx1101 / gfx1101:xnack-) and one rocBLAS build string.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::rocblas_tuning {

// RX 7800 XT (gfx1101) hardware, workspace & memory cap invariants (opt-in guard default OFF).
inline constexpr int kGfx1101CuCount = 60;
inline constexpr int kGfx1101WgpCount = 30;
inline constexpr int kGfx1101WaveSize = 32;
inline constexpr uint64_t kGfx1101LdsMaxBytes = 65536ULL;
inline constexpr uint64_t kGfx1101MallBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101VramBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101SafeHipCapMiB = 14848ULL;
inline constexpr uint64_t kGfx1101SafeHipCapBytes = kGfx1101SafeHipCapMiB * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101DefaultWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

struct Row {
    int n = 0;
    int k = 0;
    int ldy = 0;
    int t_bucket = 0;
    bool tuned = false;   // false: the default kernel measured best at this bucket (the row bounds its neighbours' reach)
    int solution = 0;     // rocBLAS solution indices can be negative
};

inline bool parse_opt_in_flag(const char* env_val) {
    if (!env_val || !*env_val) return false;
    return env_val[0] == '1' || env_val[0] == 'y' || env_val[0] == 'Y' ||
           env_val[0] == 't' || env_val[0] == 'T';
}

/// Opt-in (default OFF) gfx1101 64 MiB MALL / 14848 MiB Safe HIP Cap workspace guard for rocBLAS.
inline bool gfx1101_workspace_guard_enabled() {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    const bool ok = (_dupenv_s(&buf, &len, "STRATA_GFX1101_ROCBLAS_GUARD") == 0) && buf != nullptr;
    const bool enabled = ok && parse_opt_in_flag(buf);
    if (buf) std::free(buf);
    return enabled;
#else
    return parse_opt_in_flag(std::getenv("STRATA_GFX1101_ROCBLAS_GUARD"));
#endif
}

inline std::string strip_arch_features(const std::string& arch) {
    const auto colon = arch.find(':');
    return colon == std::string::npos ? arch : arch.substr(0, colon);
}

inline bool is_gfx1101_arch(const std::string& arch) {
    return strip_arch_features(arch) == "gfx1101";
}

/// Clamp rocBLAS workspace bytes to gfx1101 64 MiB MALL & 14848 MiB Safe HIP Cap when `guard_enabled` is true.
/// Default OFF (`guard_enabled == false`) leaves `requested_bytes` unchanged.
inline uint64_t clamp_gfx1101_workspace_bytes(uint64_t requested_bytes, uint64_t live_vram_bytes,
                                              const std::string& arch, bool guard_enabled) {
    if (!guard_enabled || !is_gfx1101_arch(arch)) return requested_bytes;
    if (live_vram_bytes >= kGfx1101SafeHipCapBytes) return 0ULL;
    const uint64_t headroom = kGfx1101SafeHipCapBytes - live_vram_bytes;
    return (std::min)({requested_bytes, kGfx1101MallBytes, headroom});
}

/// Recommended RX 7800 XT (gfx1101, 16 GiB VRAM / 64 MiB MALL) rocBLAS workspace size.
inline uint64_t recommend_gfx1101_workspace_bytes(uint64_t live_vram_bytes, bool guard_enabled) {
    return clamp_gfx1101_workspace_bytes(kGfx1101DefaultWorkspaceBytes, live_vram_bytes, "gfx1101", guard_enabled);
}

class Table {
public:
    /// `expected_version`: rocblas_get_version_string() of the library the engine runs with.
    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              std::string& err) {
        std::ifstream input(path);
        if (!input) {
            err = "cannot open rocBLAS tuning file";
            return false;
        }
        bool saw_header = false;
        std::string loaded_arch;
        std::string loaded_version;
        std::vector<Row> loaded_rows;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, arch, version, extra;
                if (!(row >> magic >> arch >> version) || (row >> extra) || magic != "STRATA_ROCBLAS_TUNING_V1") {
                    err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                    return false;
                }
                if (strip_arch_features(arch) != strip_arch_features(expected_arch)) {
                    err = "rocBLAS tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                if (version != expected_version) {
                    err = "rocBLAS version mismatch: file=" + version + " runtime=" + expected_version;
                    return false;
                }
                loaded_arch = std::move(arch);
                loaded_version = std::move(version);
                saw_header = true;
                continue;
            }
            std::string type, solution, extra;
            Row parsed;
            if (!(row >> type >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >> solution) || (row >> extra) ||
                type != "f16o" || parsed.n <= 0 || parsed.k <= 0 || parsed.ldy < parsed.n || parsed.t_bucket <= 0) {
                err = "invalid rocBLAS tuning row at line " + std::to_string(line_number);
                return false;
            }
            if (solution != "default") {
                errno = 0;
                char* end = nullptr;
                const long value = std::strtol(solution.c_str(), &end, 10);
                if (!end || end == solution.c_str() || *end || errno == ERANGE || value < INT_MIN || value > INT_MAX) {
                    err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                    return false;
                }
                parsed.tuned = true;
                parsed.solution = static_cast<int>(value);
            }
            for (const auto& existing : loaded_rows) {
                if (existing.n == parsed.n && existing.k == parsed.k && existing.ldy == parsed.ldy &&
                    existing.t_bucket == parsed.t_bucket) {
                    err = "duplicate rocBLAS tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            loaded_rows.push_back(parsed);
        }
        if (!saw_header) {
            err = "rocBLAS tuning file has no header";
            return false;
        }
        arch_ = std::move(loaded_arch);
        version_ = std::move(loaded_version);
        rows_ = std::move(loaded_rows);
        return true;
    }

    /// The row of this shape whose token bucket is nearest to t (the smaller bucket on a tie); null when the shape
    /// has no row at all (never measured).  A `default` row says the default kernel measured best there, so a tuned
    /// neighbour's solution reaches no further than halfway to it.
    const Row* closest(int n, int k, int ldy, int t) const {
        const Row* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t distance = row.t_bucket >= t ? int64_t(row.t_bucket) - t : int64_t(t) - row.t_bucket;
            if (distance < best_distance || (distance == best_distance && (!best || row.t_bucket < best->t_bucket))) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    const std::vector<Row>& rows() const { return rows_; }
    const std::string& arch() const { return arch_; }
    const std::string& version() const { return version_; }

private:
    std::string arch_;
    std::string version_;
    std::vector<Row> rows_;
};

}  // namespace strata::prefill::rocblas_tuning
