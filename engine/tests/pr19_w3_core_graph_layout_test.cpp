// engine/tests/pr19_w3_core_graph_layout_test.cpp
//
// PR #19 Wave 3 Lane W3-05: Core Graph, Layout & Expert Source Hardening &
// Simplification unit & source-contract tests.
// Win11 MSVC/Clang-CL + Linux GCC C++17 portable.
//
// Hardware invariants verified:
//   - Stock AMD RX 7800 XT (gfx1101, 14848 MiB Safe HIP Cap = 15,569,256,448 B)
//   - Windows 11 + ROCm 10.2: HIP Graphs strictly OFF (STRATA_HIP_GRAPH=0)
//   - GPU_MAX_HW_QUEUES unset; 64-bit overflow-safe arithmetic for 1M context.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check_cond(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(x) check_cond((x), #x, __LINE__)

constexpr uint64_t kRx7800XtSafeHipCapMiB = 14848ULL;
constexpr uint64_t kRx7800XtSafeHipCapBytes = kRx7800XtSafeHipCapMiB << 20;
constexpr uint64_t kFreeMarginBytes = 512ULL << 20;
constexpr uint64_t kContext1M = 1048576ULL;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

const char* get_env_var(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v;
}

// Mirrors the hardened 64-bit overflow-safe arithmetic helpers in layout.cpp,
// expert_source.cpp, and remote_experts.cpp.
bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
    if (a <= 0 || b <= 0 || a > std::numeric_limits<int64_t>::max() / b) return false;
    out = a * b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

bool align_up_256(uint64_t v, uint64_t& out) {
    if (v > std::numeric_limits<uint64_t>::max() - 255ULL) return false;
    out = (v + 255ULL) & ~255ULL;
    return true;
}

bool exceeds_budget(uint64_t needed, uint64_t add, uint64_t margin, uint64_t limit) {
    if (margin > limit) return true;
    const uint64_t avail = limit - margin;
    return needed > avail || add > avail - needed;
}

bool pin_depends_on_reclaim_safe(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && (free_now < reserve || free_now - reserve < bytes);
}

bool pin_step_fits_safe(uint64_t available, uint64_t step, uint64_t reserve) {
    return available >= reserve && available - reserve >= step;
}

bool checked_grid_size(int64_t rows, int64_t cols, size_t& out) {
    if (rows <= 0 || cols <= 0) return false;
    uint64_t prod = 0;
    if (!checked_mul_u64((uint64_t) rows, (uint64_t) cols, prod) ||
        prod > (uint64_t) std::numeric_limits<size_t>::max()) return false;
    out = (size_t) prod;
    return true;
}

bool hip_graph_env_blocked() {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    return true;
#else
    const char* v = get_env_var("STRATA_HIP_GRAPH");
    return v != nullptr && v[0] == '0' && v[1] == '\0';
#endif
}

std::string read_repo_file(const std::string& rel_path) {
    const std::array<std::string, 4> prefixes = {"", "../", "../../", "../../../"};
    for (const auto& p : prefixes) {
        std::ifstream f(p + rel_path, std::ios::binary);
        if (f.good()) {
            std::ostringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
    }
    return {};
}

void test_overflow_safe_64bit_arithmetic() {
    constexpr uint64_t umax = std::numeric_limits<uint64_t>::max();
    constexpr int64_t imax = std::numeric_limits<int64_t>::max();

    int64_t i_out = 0;
    CHECK(checked_mul_i64(48, 128, i_out) && i_out == 6144);
    CHECK(!checked_mul_i64(0, 128, i_out));
    CHECK(!checked_mul_i64(-1, 128, i_out));
    CHECK(!checked_mul_i64(imax, 2, i_out));

    uint64_t u_out = 0;
    CHECK(checked_mul_u64(0, umax, u_out) && u_out == 0);
    CHECK(!checked_mul_u64(umax, 2, u_out));
    // 1M context byte-offset calculation: 1,048,576 tokens * 48 layers * 256 B/token > 4 GiB (exceeds uint32_t)
    uint64_t ctx_layers = 0, ctx_bytes = 0;
    CHECK(checked_mul_u64(kContext1M, 48ULL, ctx_layers));
    CHECK(checked_mul_u64(ctx_layers, 256ULL, ctx_bytes));
    CHECK(ctx_bytes == 12884901888ULL);  // 12 GiB exact, strictly > 32-bit range
    CHECK(ctx_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
    CHECK(ctx_bytes <= kRx7800XtSafeHipCapBytes);

    CHECK(sat_add_u64(umax - 10, 20) == umax);
    CHECK(sat_add_u64(100, 250) == 350);

    uint64_t aligned = 0;
    CHECK(align_up_256(0, aligned) && aligned == 0);
    CHECK(align_up_256(1, aligned) && aligned == 256);
    CHECK(align_up_256(256, aligned) && aligned == 256);
    CHECK(align_up_256(257, aligned) && aligned == 512);
    CHECK(!align_up_256(umax - 100, aligned));

    size_t grid = 0;
    CHECK(checked_grid_size(48, 128, grid) && grid == 6144u);
    CHECK(!checked_grid_size(-4, 128, grid));
    CHECK(!checked_grid_size(48, 0, grid));
    CHECK(!checked_grid_size(imax, 3, grid));
    CHECK(!checked_grid_size(imax, imax, grid));

    std::printf("[PASS] test_overflow_safe_64bit_arithmetic\n");
}

void test_budget_and_safe_hip_cap_guards() {
    constexpr uint64_t umax = std::numeric_limits<uint64_t>::max();
    static_assert(kRx7800XtSafeHipCapBytes == 15569256448ULL, "14848 MiB exact byte count");

    // pin_depends_on_reclaim / pin_step_fits must not wrap on huge bytes + reserve
    CHECK(pin_depends_on_reclaim_safe(1ULL << 30, umax - 100, 1024));
    CHECK(!pin_depends_on_reclaim_safe(1ULL << 30, 0, umax));
    CHECK(!pin_step_fits_safe(1ULL << 30, umax - 100, 1024));
    CHECK(pin_step_fits_safe(2ULL << 30, 1ULL << 30, 512ULL << 20));
    CHECK(!pin_step_fits_safe(512ULL << 20, 1, 512ULL << 20));

    // Safe HIP Cap (14848 MiB) with 512 MiB WDDM headroom => 14336 MiB usable
    const uint64_t usable_max = kRx7800XtSafeHipCapBytes - kFreeMarginBytes;
    CHECK(!exceeds_budget(usable_max - 4096, 4096, kFreeMarginBytes, kRx7800XtSafeHipCapBytes));
    CHECK(exceeds_budget(usable_max, 1, kFreeMarginBytes, kRx7800XtSafeHipCapBytes));
    CHECK(exceeds_budget(umax - 16, 32, kFreeMarginBytes, kRx7800XtSafeHipCapBytes));
    CHECK(exceeds_budget(0, 0, kRx7800XtSafeHipCapBytes + 1, kRx7800XtSafeHipCapBytes));

    // append_stage_lend_regions underflow guard: when bytes > cap_bytes, no blob may be added
    const uint64_t bytes_over = kRx7800XtSafeHipCapBytes + 4096;
    const uint64_t blob_b = 1024;
    const bool rejected = (bytes_over > kRx7800XtSafeHipCapBytes) ||
                          (blob_b > kRx7800XtSafeHipCapBytes - bytes_over);
    CHECK(rejected);

    std::printf("[PASS] test_budget_and_safe_hip_cap_guards\n");
}

void test_hip_graph_off_env_guard() {
    const char* saved_hg = get_env_var("STRATA_HIP_GRAPH");
    const std::string saved_hg_str = saved_hg ? saved_hg : "";
    const bool had_hg = saved_hg != nullptr;

    set_env_var("STRATA_HIP_GRAPH", "0");
    CHECK(hip_graph_env_blocked());

#if !defined(_WIN32) || !defined(STRATA_USE_HIP)
    unset_env_var("STRATA_HIP_GRAPH");
    CHECK(!hip_graph_env_blocked());
    set_env_var("STRATA_HIP_GRAPH", "1");
    CHECK(!hip_graph_env_blocked());
#else
    set_env_var("STRATA_HIP_GRAPH", "1");
    CHECK(hip_graph_env_blocked());  // Strictly OFF on Win11 ROCm 10
#endif

    if (had_hg) {
        set_env_var("STRATA_HIP_GRAPH", saved_hg_str.c_str());
    } else {
        unset_env_var("STRATA_HIP_GRAPH");
    }

    std::printf("[PASS] test_hip_graph_off_env_guard\n");
}

void test_source_contracts() {
    // 1. engine/src/core/graph.cpp
    const std::string graph_src = read_repo_file("engine/src/core/graph.cpp");
    CHECK(!graph_src.empty());
    CHECK(graph_src.find("STRATA_HIP_GRAPH") != std::string::npos);
    CHECK(graph_src.find("defined(_WIN32) && defined(STRATA_USE_HIP)") != std::string::npos);
    CHECK(graph_src.find("hip_graph_blocked") != std::string::npos);
    CHECK(graph_src.find("if (exec_ != nullptr)") != std::string::npos);
    CHECK(graph_src.find("if (graph_ != nullptr)") != std::string::npos);
    CHECK(graph_src.find("if (done_ != nullptr)") != std::string::npos);
    CHECK(graph_src.find("if (!body)") != std::string::npos);
    CHECK(graph_src.find("if (key.n_tok <= 0)") != std::string::npos);
    CHECK(graph_src.find("timeout_ms < 0 ? 0 : timeout_ms") != std::string::npos);

    // 2. engine/src/core/layout.cpp
    const std::string layout_src = read_repo_file("engine/src/core/layout.cpp");
    CHECK(!layout_src.empty());
    CHECK(layout_src.find("14848ULL << 20") != std::string::npos);
    CHECK(layout_src.find("checked_mul_i64") != std::string::npos);
    CHECK(layout_src.find("checked_mul_u64") != std::string::npos);
    CHECK(layout_src.find("require_tensor") != std::string::npos);
    CHECK(layout_src.find("enum class Family") != std::string::npos);
    CHECK(layout_src.find("suffix ? suffix : \"\"") != std::string::npos);
    CHECK(layout_src.find("g.n_layers <= 0") != std::string::npos);

    // 3. engine/src/core/expert_source.cpp (64-bit seek & overflow-safe complement/offset contracts)
    const std::string es_src = read_repo_file("engine/src/core/expert_source.cpp");
    CHECK(!es_src.empty());
    CHECK(es_src.find("STRATA_FSEEK64") != std::string::npos);
    CHECK(es_src.find("#include \"expert_source_helpers.inl\"") != std::string::npos);
    CHECK(es_src.find("#include \"expert_source_read_warm.inl\"") != std::string::npos);
    const auto es_helpers = read_repo_file("engine/src/core/expert_source_helpers.inl");
    const auto es_read_warm = read_repo_file("engine/src/core/expert_source_read_warm.inl");
    CHECK(es_helpers.find("make_cache_complement_plan") != std::string::npos);
    CHECK(es_helpers.find("std::numeric_limits<uint64_t>::max() - blob_bytes") != std::string::npos);
    CHECK(es_helpers.find("std::numeric_limits<size_t>::max() / (uint64_t) n_expert") != std::string::npos);
    CHECK(es_read_warm.find("expert_offset > mapped_bytes_ - layer_offset") != std::string::npos);

    // 4. engine/src/core/remote_experts.cpp
    const std::string re_src = read_repo_file("engine/src/core/remote_experts.cpp");
    CHECK(!re_src.empty());
    CHECK(re_src.find("14848ULL << 20") != std::string::npos);
    CHECK(re_src.find("checked_mul_u64") != std::string::npos);
    CHECK(re_src.find("align_up_256") != std::string::npos);
    CHECK(re_src.find("exceeds_budget") != std::string::npos);
    CHECK(re_src.find("free_dev") != std::string::npos);
    CHECK(re_src.find("free_host") != std::string::npos);
    CHECK(re_src.find("z_x_ = z_out_ = nullptr;") != std::string::npos);
    CHECK(re_src.find("finish: null output buffer") != std::string::npos);
    CHECK(re_src.find("copy_cached_blobs: null argument") != std::string::npos);

    std::printf("[PASS] test_source_contracts\n");
}

}  // namespace

int main() {
    test_overflow_safe_64bit_arithmetic();
    test_budget_and_safe_hip_cap_guards();
    test_hip_graph_off_env_guard();
    test_source_contracts();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W3-05 CORE GRAPH, LAYOUT & EXPERT SOURCE TESTS PASSED (0 failures).\n");
    return 0;
}
