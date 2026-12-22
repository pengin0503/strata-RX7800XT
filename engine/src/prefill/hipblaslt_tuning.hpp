#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::hipblaslt {

// RX 7800 XT (gfx1101) hardware & ROCm 10.2 invariants:
// 60 CUs (30 WGPs), Wave32, 64 KiB LDS/CU, 64 MiB Infinity Cache (MALL), 16 GiB VRAM / 14848 MiB Safe HIP Cap.
inline constexpr int kGfx1101CuCount = 60;
inline constexpr int kGfx1101WgpCount = 30;
inline constexpr int kGfx1101WaveSize = 32;
inline constexpr uint64_t kGfx1101LdsMaxBytes = 65536ULL;
inline constexpr uint64_t kGfx1101MallBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101VramBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101SafeHipCapMiB = 14848ULL;
inline constexpr uint64_t kGfx1101SafeHipCapBytes = kGfx1101SafeHipCapMiB * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101DefaultWorkspaceCapBytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kGfx1101RecommendedWorkspaceBytes = kGfx1101MallBytes;  // 64 MiB MALL-aligned budget
inline constexpr int kGfx1101Rocm102MinVersion = 100500;

enum class InputType : uint8_t { f16, bf16 };

// One record per cached call key (including beta and stride). The diagnostic
// shape omits those two fields, so distinct keys still share the summary set.
struct FallbackRecord {
    bool recorded = false;

    template <class Shapes>
    void note(uint64_t& count, Shapes& shapes, InputType type, int t, int n, int k, int ldy) {
        ++count;
        if (recorded) return;
        shapes.emplace(type, t, n, k, ldy);
        recorded = true;
    }
};

struct TuningRow {
    InputType type = InputType::bf16;
    int n = 0;
    int k = 0;
    int ldy = 0;
    int t_bucket = 0;
    int solution_id = -1;
    std::string kernel_name;   ///< V2 (ROCm 10.2+ hipBLASLt >= 100500): stable getAlgoName() kernel identifier
};

inline std::string strip_arch_features(const std::string& arch) {
    const auto colon = arch.find(':');
    return colon == std::string::npos ? arch : arch.substr(0, colon);
}

inline bool is_gfx1101_arch(const std::string& arch) {
    return strip_arch_features(arch) == "gfx1101";
}

inline bool v2_version_compatible(int file_version, int runtime_version) {
    return file_version >= kGfx1101Rocm102MinVersion &&
           runtime_version >= kGfx1101Rocm102MinVersion &&
           (file_version / 100000) == (runtime_version / 100000);
}

inline bool arch_family_compatible(const std::string& file_arch, const std::string& runtime_arch) {
    if (file_arch == runtime_arch) return true;
    const auto family = [](const std::string& a) -> int {
        const std::string base = strip_arch_features(a);
        if (base == "gfx1200" || base == "gfx1201") return 4;
        if (base == "gfx1100" || base == "gfx1101" || base == "gfx1102") return 3;
        if (base == "gfx1150" || base == "gfx1151" || base == "gfx1152" || base == "gfx1153") return 35;
        return 0;
    };
    const int f0 = family(file_arch);
    return f0 != 0 && f0 == family(runtime_arch);
}

inline bool parse_opt_in_flag(const char* env_val) {
    if (!env_val || !*env_val) return false;
    return env_val[0] == '1' || env_val[0] == 'y' || env_val[0] == 'Y' ||
           env_val[0] == 't' || env_val[0] == 'T';
}

inline bool read_env_opt_in(const char* name) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    const bool ok = (_dupenv_s(&buf, &len, name) == 0) && buf != nullptr;
    const bool enabled = ok && parse_opt_in_flag(buf);
    if (buf) std::free(buf);
    return enabled;
#else
    return parse_opt_in_flag(std::getenv(name));
#endif
}

/// Opt-in (default OFF) gfx1101 64 MiB MALL / 14848 MiB Safe HIP Cap workspace guard.
inline bool gfx1101_workspace_guard_enabled() {
    return read_env_opt_in("STRATA_GFX1101_BLAS_GUARD");
}

/// Clamp a requested hipBLASLt workspace size to both the 64 MiB MALL budget and remaining
/// 14848 MiB Safe HIP Cap headroom on gfx1101. When `guard_enabled` is false (default OFF)
/// or `arch` is not gfx1101, returns `requested_bytes` unchanged.
inline uint64_t clamp_gfx1101_workspace_bytes(uint64_t requested_bytes, uint64_t live_vram_bytes,
                                              const std::string& arch, bool guard_enabled) {
    if (!guard_enabled || !is_gfx1101_arch(arch)) return requested_bytes;
    if (live_vram_bytes >= kGfx1101SafeHipCapBytes) return 0ULL;
    const uint64_t headroom = kGfx1101SafeHipCapBytes - live_vram_bytes;
    return (std::min)({requested_bytes, kGfx1101MallBytes, headroom});
}

/// Recommended RX 7800 XT (gfx1101, 16 GiB VRAM / 64 MiB MALL) hipBLASLt workspace size.
inline uint64_t recommend_gfx1101_workspace_bytes(uint64_t live_vram_bytes, bool guard_enabled) {
    return clamp_gfx1101_workspace_bytes(kGfx1101RecommendedWorkspaceBytes, live_vram_bytes, "gfx1101", guard_enabled);
}

/// Compute FP32 Split-K partial-reduction workspace bytes for (T, N, split_k).
inline uint64_t splitk_workspace_bytes(int64_t T, int64_t N, int split_k) {
    if (T <= 0 || N <= 0 || split_k <= 1) return 0ULL;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    const uint64_t sk_u = static_cast<uint64_t>(split_k);
    const uint64_t t_u = static_cast<uint64_t>(T);
    const uint64_t n_u = static_cast<uint64_t>(N);
    if (t_u > kMaxU64 / sk_u) return kMaxU64;
    const uint64_t st = sk_u * t_u;
    if (n_u > kMaxU64 / st) return kMaxU64;
    const uint64_t stn = st * n_u;
    if (stn > kMaxU64 / sizeof(float)) return kMaxU64;
    return stn * sizeof(float);
}

/// Recommend a Split-K factor for small-M prefill GEMMs on gfx1101 (60 CUs, 64 MiB MALL, 14848 MiB cap).
/// Returns 1 when `opt_in_enabled` is false (default OFF, ΔKLD=0).
inline int recommend_gfx1101_splitk(int64_t T, int64_t N, int64_t K, uint64_t live_vram_bytes,
                                    bool opt_in_enabled) {
    if (!opt_in_enabled || T <= 0 || N <= 0 || K < 1024 || (K % 32) != 0) return 1;
    if (T > 32) return 1;  // large-M prefill already saturates 60 CUs without Split-K
    if (live_vram_bytes >= kGfx1101SafeHipCapBytes) return 1;
    const uint64_t headroom = kGfx1101SafeHipCapBytes - live_vram_bytes;
    const uint64_t max_ws = (std::min)(kGfx1101MallBytes, headroom);
    const uint64_t t_tiles = (static_cast<uint64_t>(T) - 1ULL) / 16ULL + 1ULL;
    const uint64_t n_tiles = (static_cast<uint64_t>(N) - 1ULL) / 64ULL + 1ULL;
    constexpr uint64_t kMaxWavesPerGrid = static_cast<uint64_t>(4 * kGfx1101CuCount);  // 240 blocks across 60 CUs
    const uint64_t tiles = (t_tiles > kMaxWavesPerGrid / n_tiles) ? (kMaxWavesPerGrid + 1ULL) : (t_tiles * n_tiles);
    int best = 1;
    for (int sk : {2, 4, 8}) {
        if ((K % (sk * 32)) != 0 || (K / sk) < 256) continue;
        if (tiles > kMaxWavesPerGrid / static_cast<uint64_t>(sk) && best > 1) break;
        if (splitk_workspace_bytes(T, N, sk) <= max_ws) best = sk;
    }
    return best;
}

class TuningTable {
public:
    bool load(const std::string& path, const std::string& expected_arch, int expected_version, std::string& err) {
        std::ifstream input(path);
        if (!input) {
            err = "cannot open tuning file";
            return false;
        }

        bool saw_header = false;
        int format_v = 1;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || line[first] == '#') continue;

            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, arch, extra;
                int version = 0;
                if (!(row >> magic >> arch >> version) || (row >> extra) ||
                    (magic != "STRATA_HIPBLASLT_TUNING_V1" && magic != "STRATA_HIPBLASLT_TUNING_V2")) {
                    err = "invalid tuning header at line " + std::to_string(line_number);
                    return false;
                }
                format_v = (magic == "STRATA_HIPBLASLT_TUNING_V2") ? 2 : 1;
                if (!arch_family_compatible(arch, expected_arch)) {
                    err = "tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                const bool v2_cross_ok =
                    (format_v == 2 && v2_version_compatible(version, expected_version));
                if (version != expected_version && !v2_cross_ok) {
                    err = "hipBLASLt version mismatch: file=" + std::to_string(version) +
                          " runtime=" + std::to_string(expected_version);
                    return false;
                }
                arch_ = std::move(arch);
                version_ = version;
                format_version_ = format_v;
                saw_header = true;
                continue;
            }

            std::string type_name, kname, extra;
            TuningRow parsed;
            const bool have_cols =
                (format_v == 2)
                    ? (static_cast<bool>(row >> type_name >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >>
                                         parsed.solution_id >> kname) &&
                       !(row >> extra) && !kname.empty())
                    : (static_cast<bool>(row >> type_name >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >>
                                         parsed.solution_id) &&
                       !(row >> extra));
            if (!have_cols || (type_name != "f16" && type_name != "bf16") || parsed.n <= 0 || parsed.k <= 0 ||
                parsed.ldy < parsed.n || parsed.t_bucket <= 0 || parsed.solution_id < 0) {
                err = "invalid tuning row at line " + std::to_string(line_number);
                return false;
            }
            parsed.type = (type_name == "f16") ? InputType::f16 : InputType::bf16;
            parsed.kernel_name = std::move(kname);
            for (const auto& existing : rows_) {
                if (existing.type == parsed.type && existing.n == parsed.n && existing.k == parsed.k &&
                    existing.ldy == parsed.ldy && existing.t_bucket == parsed.t_bucket) {
                    err = "duplicate tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            rows_.push_back(std::move(parsed));
        }
        if (!saw_header) {
            err = "tuning file has no header";
            return false;
        }
        return true;
    }

    const TuningRow* closest(InputType type, int n, int k, int ldy, int t) const {
        const TuningRow* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.type != type || row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t distance = row.t_bucket >= t ? int64_t(row.t_bucket) - t : int64_t(t) - row.t_bucket;
            if (distance < best_distance || (distance == best_distance && (!best || row.t_bucket < best->t_bucket))) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    const std::vector<TuningRow>& rows() const { return rows_; }
    const std::string& arch() const { return arch_; }
    int version() const { return version_; }
    int format_version() const { return format_version_; }

private:
    std::string arch_;
    int version_ = 0;
    int format_version_ = 1;
    std::vector<TuningRow> rows_;
};

/// Parse `/sys/module/amdgpu/parameters/cwsr_enable`: returns 0 when explicitly disabled ("0"), 1 when enabled
/// (non-zero integer such as "1" or "-1"), or -1 when empty/unparseable.
inline int parse_cwsr_enable_value(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return -1;
    const auto last = text.find_last_not_of(" \t\r\n");
    std::istringstream is(text.substr(first, last - first + 1));
    int v = 0;
    char extra = 0;
    if (!(is >> v) || (is >> extra)) return -1;
    return v == 0 ? 0 : 1;
}

/// True when kernel cmdline contains the exact parameter token `amdgpu.cwsr_enable=0`.
inline bool cmdline_has_cwsr_disabled(const std::string& cmdline) {
    std::istringstream is(cmdline);
    std::string tok;
    while (is >> tok) {
        if (tok == "amdgpu.cwsr_enable=0") return true;
    }
    return false;
}

/// #6574 / #6132: On Linux gfx1103 (Radeon 780M), enabling hipBLASLt tuning tables while amdgpu CWSR is active
/// (`cwsr_enable != 0`) can trigger KFD/MES `REMOVE_QUEUE` warm-up crashes. Returns false only on Linux gfx1103
/// when `cwsr_enable` is known non-zero and `amdgpu.cwsr_enable=0` is absent from `/proc/cmdline`.
inline bool gfx1103_hipblaslt_cwsr_safe(const std::string& arch, bool linux_os, int cwsr_enable,
                                        bool cmdline_disabled) {
    if (!linux_os || arch != "gfx1103") return true;
    if (cmdline_disabled || cwsr_enable == 0) return true;
    return cwsr_enable < 0;   // unreadable sysfs: do not falsely block
}

/// hipBLAS status codes that fail before launching a kernel on the device (safe to fall back to plain hipBLAS even
/// when `beta != 0`, since the output buffer `Y` has not been modified).
/// Values match `hipblasStatus_t`: 1=NOT_INITIALIZED, 2=ALLOC_FAILED, 3=INVALID_VALUE, 4=MAPPING_ERROR,
/// 8=ARCH_MISMATCH, 10=NOT_SUPPORTED.
inline bool hipblaslt_prelaunch_error(int status) {
    return status == 1 || status == 2 || status == 3 || status == 4 || status == 8 || status == 10;
}

}  // namespace strata::prefill::hipblaslt
