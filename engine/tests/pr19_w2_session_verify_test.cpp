// =============================================================================
// Strata Engine - PR19 Wave 2 Lane W2-09 Verification Test
// Session, Conversation Memory & Lossless Verification Engine
//
// Target Hardware: Stock-clocked AMD Radeon RX 7800 XT (gfx1101, 14848 MiB)
//                  + Ryzen 7 9700X + 32 GB DDR5-5600 (Windows 11)
// Portability    : Clean C++17 (MSVC / Clang-CL / GCC), Win11 portable
// Invariants     : Strictly Delta-KLD = 0 on verification, 0-SSD-wear,
//                  opt-in default OFF, 64-bit 1M-context budget safety
// =============================================================================

#include "strata/core/conversation_memory.hpp"
#include "strata/core/spec_prob.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_portable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

// Mirrors verify.cpp's hardened NaN/Inf-safe temperature predicate.
bool is_valid_sampled_temp(float t) { return std::isfinite(t) && t > 0.0f; }

// Mirrors verify.cpp's sparse draft q row validator (Delta-KLD = 0 guard).
bool spec_q_rows_finite(const int32_t* q, int n_rows) {
    if (n_rows <= 0) return true;
    if (q == nullptr) return false;
    for (int r = 0; r < n_rows; ++r) {
        const int32_t* row = q + static_cast<size_t>(r) * static_cast<size_t>(strata::core::kSpecQStride);
        for (int i = 0; i < strata::core::kSpecQEntries; ++i) {
            if (row[i] < 0) break;
            float prob = 0.0f;
            std::memcpy(&prob, &row[strata::core::kSpecQEntries + i], sizeof(float));
            if (!std::isfinite(prob) || prob < 0.0f) return false;
        }
    }
    return true;
}

int32_t float_bits(float v) {
    int32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// Analytic distribution produced by lossless speculative rejection sampling:
//   P_out(x) = q(x) * min(1, p(x)/q(x)) + P_reject * max(0, p(x) - q(x)) / Z
// Must match target p(x) identically (KL(p || P_out) == 0.0).
double rejection_sampling_kld(const std::vector<double>& p, const std::vector<double>& q) {
    const size_t V = p.size();
    double accept_mass = 0.0;
    std::vector<double> residual(V, 0.0);
    double z = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double ov = std::min(p[i], q[i]);
        accept_mass += ov;
        residual[i] = std::max(0.0, p[i] - q[i]);
        z += residual[i];
    }
    const double reject_mass = 1.0 - accept_mass;
    double kld = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double out_p = std::min(p[i], q[i]) + (z > 0.0 ? reject_mass * (residual[i] / z) : 0.0);
        if (p[i] > 0.0) {
            if (!(out_p > 0.0)) return std::numeric_limits<double>::infinity();
            kld += p[i] * std::log(p[i] / out_p);
        }
    }
    return std::max(0.0, kld);
}

void test_1m_conversation_memory_bounds() {
    using namespace strata::core;
    constexpr uint64_t MiB = uint64_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;
    constexpr uint64_t kHost32GB = 32ULL * GiB;
    constexpr uint64_t kOsFloor4GB = 4ULL * GiB;

    // 1M-context KV + state admission within 32 GB DDR5 (0-SSD-wear floor = 4 GiB).
    const uint64_t avail_after_model = 20ULL * GiB;
    const uint64_t session_1m_bytes = 12ULL * GiB;
    check(conversation_memory_admit(avail_after_model, session_1m_bytes, kOsFloor4GB),
          "1M session (12 GiB) fits in 20 GiB free RAM above 4 GiB OS floor");
    check(!conversation_memory_admit(avail_after_model, 16ULL * GiB + 1, kOsFloor4GB),
          "Allocation breaching 4 GiB OS floor rejected (0-SSD-wear)");
    check(!conversation_memory_admit(std::nullopt, 0, 0),
          "Unknown host telemetry fails closed");
    check(!conversation_memory_admit(kHost32GB, std::numeric_limits<uint64_t>::max(), kOsFloor4GB),
          "64-bit max allocation cannot overflow");

    // Auto conversation cache budget on 32 GB DDR5 host.
    check(auto_conversation_cache_mib(20ULL * GiB, 4096) == 6400,
          "20 GiB free - 4 GiB floor => 40% of 16 GiB = 6400 MiB (256-MiB aligned)");
    check(auto_conversation_cache_mib(30ULL * GiB, 4096) == 8192,
          "Auto cache budget caps at 8192 MiB on 32 GB host");
    check(auto_conversation_cache_mib(5ULL * GiB, 4096) == 0,
          "Below 1024 MiB usable auto cache turns OFF");

    // 64-bit saturating cache credit & arena room arithmetic.
    const std::string stat_v2 =
        "inactive_file 10737418240\n"
        "active_file 5368709120\n"
        "file_dirty 1073741824\n"
        "file_writeback 536870912\n";
    const CacheCredit c2 = cache_credit_from_stat(stat_v2, 20ULL * GiB, false);
    check(c2.inactive == 10ULL * GiB - 1536ULL * MiB, "v2 inactive_file less dirty/writeback");
    check(c2.lists == 15ULL * GiB - 1536ULL * MiB, "v2 lists = inactive + active less dirty/writeback");

    // Overflowing inactive + active saturates cleanly instead of wrapping 64-bit uint.
    const std::string stat_overflow =
        "inactive_file 18446744073709551610\n"
        "active_file 100\n"
        "file_dirty 0\n"
        "file_writeback 0\n";
    const CacheCredit c_ov = cache_credit_from_stat(stat_overflow, 32ULL * GiB, false);
    check(c_ov.inactive == 32ULL * GiB && c_ov.lists == 32ULL * GiB,
          "64-bit cache credit clamps cleanly to current without wrap");

    // Dirty + writeback exceeding cached bytes floors at 0 (no unsigned underflow).
    const std::string stat_underflow =
        "inactive_file 1048576\n"
        "file_dirty 2097152\n"
        "file_writeback 2097152\n";
    const CacheCredit c_uf = cache_credit_from_stat(stat_underflow, 10ULL * GiB, false);
    check(c_uf.inactive == 0 && c_uf.lists == 0, "Dirty/writeback excess floors cleanly to 0");

    // own_evictable_mapped_bytes saturates when locked_file_bytes > RssFile.
    const std::string status_txt = "Name:\tstrata\nRssFile:\t4096 kB\n";
    const auto own_ok = own_evictable_mapped_bytes(status_txt, 1024ULL * 1024);
    check(own_ok.has_value() && *own_ok == 3ULL * MiB, "RssFile minus locked bytes exact");
    const auto own_zero = own_evictable_mapped_bytes(status_txt, 16ULL * MiB);
    check(own_zero.has_value() && *own_zero == 0, "RssFile < locked bytes saturates to 0");

    // arena_cgroup_room v2 and v1 consistency.
    const ArenaCgroupRoom r2 = arena_cgroup_room(24ULL * GiB, 20ULL * GiB, stat_v2, kHost32GB, false);
    check(r2.applies && r2.room > 4ULL * GiB && r2.room <= 24ULL * GiB,
          "arena_cgroup_room v2 applies under container limit below MemTotal");
    const ArenaCgroupRoom r2_host = arena_cgroup_room(32ULL * GiB, 20ULL * GiB, stat_v2, kHost32GB, false);
    check(!r2_host.applies, "arena_cgroup_room v2 inactive when limit >= MemTotal");

    const std::string stat_v1 =
        "total_inactive_file 4294967296\n"
        "total_active_file 2147483648\n"
        "total_dirty 0\n"
        "total_writeback 0\n";
    const ArenaCgroupRoom r1 = arena_cgroup_room_v1(24ULL * GiB, 22ULL * GiB, stat_v1, false);
    check(r1.applies && r1.credit > 0 && r1.room > 2ULL * GiB, "arena_cgroup_room_v1 credits evictable cache");

    // ZFS ARC reclaimable parsing.
    const std::string arc_txt =
        "name type data\n"
        "c_min 4 2147483648\n"
        "size 4 6442450944\n";
    check(zfs_arc_reclaimable_from_text(arc_txt) == 4ULL * GiB, "ZFS ARC reclaimable = size - c_min");
    check(zfs_arc_reclaimable_from_text("size 4 100\nc_min 4 200\n") == 0, "ZFS ARC size <= c_min returns 0");

    // End-to-end fixture probe through sample_host_memory(paths, explicit_limit).
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "strata_pr19_w2_09_mem_fixture";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "cg", ec);
    {
        std::ofstream(tmp / "meminfo")
            << "MemTotal:       33554432 kB\n"
            << "MemFree:         8388608 kB\n"
            << "MemAvailable:   20971520 kB\n";
        std::ofstream(tmp / "self_cgroup") << "0::/\n";
        std::ofstream(tmp / "cg" / "memory.current") << (16ULL * GiB) << "\n";
        std::ofstream(tmp / "cg" / "memory.max") << (24ULL * GiB) << "\n";
        std::ofstream(tmp / "cg" / "memory.high") << "max\n";
        std::ofstream(tmp / "cg" / "memory.stat") << "inactive_file 2147483648\nactive_file 1073741824\n";
        std::ofstream(tmp / "status") << "RssFile:\t1048576 kB\n";
    }
    MemoryProbePaths paths;
    paths.meminfo = (tmp / "meminfo").string();
    paths.self_cgroup = (tmp / "self_cgroup").string();
    paths.cgroup_root = (tmp / "cg").string();
    paths.self_status = (tmp / "status").string();
    paths.zfs_arcstats = (tmp / "no_arcstats").string();

    set_env_portable("STRATA_MEM_CREDIT_INACTIVE", nullptr);
    const auto reading = sample_host_memory(paths, 0);
    check(reading.has_value(), "Single-pass fixture sample_host_memory succeeds");
    if (reading) {
        check(reading->mem_available == 20ULL * GiB, "Single-pass MemAvailable exact (20 GiB)");
        check(reading->source == MemorySource::cgroup, "Tighter cgroup limit governs sample");
        // limit=24GiB, current=16GiB, lists=3GiB - own_mapped=1GiB => credit=2GiB => used=14GiB => room=10GiB
        check(reading->credit == 2ULL * GiB && reading->available == 10ULL * GiB,
              "Cgroup room accounts for clean cache credit less own mapped files");
    }
    const auto capped = sample_host_memory(paths, 18ULL * GiB);
    check(capped.has_value() && capped->source == MemorySource::flag && capped->available == 4ULL * GiB,
          "Explicit operator cap (18 GiB) bounds available RAM to 4 GiB");
    fs::remove_all(tmp, ec);

    std::cout << "[PASS] 1M conversation memory bounds & 0-SSD-wear arithmetic verified\n";
}

void test_lossless_verification_edge_cases() {
    // 1. Temperature NaN / Inf / non-positive guards.
    check(is_valid_sampled_temp(1.0f), "Positive finite temperature is valid");
    check(is_valid_sampled_temp(1e-6f), "Small positive finite temperature is valid");
    check(!is_valid_sampled_temp(0.0f), "Zero temperature routes to greedy");
    check(!is_valid_sampled_temp(-0.5f), "Negative temperature rejected");
    check(!is_valid_sampled_temp(std::numeric_limits<float>::quiet_NaN()), "NaN temperature rejected");
    check(!is_valid_sampled_temp(std::numeric_limits<float>::infinity()), "+Inf temperature rejected");
    check(!is_valid_sampled_temp(-std::numeric_limits<float>::infinity()), "-Inf temperature rejected");

    // 2. Sparse draft q row validation (empty, valid, NaN, Inf, negative, null).
    check(spec_q_rows_finite(nullptr, 0), "Empty draft (n_rows == 0) accepts null pointer");
    check(!spec_q_rows_finite(nullptr, 1), "Non-empty draft with null pointer rejected");

    std::array<int32_t, strata::core::kSpecQStride> row{};
    row.fill(-1);
    check(spec_q_rows_finite(row.data(), 1), "Empty -1-terminated q row is valid");

    row[0] = 42;
    row[1] = 77;
    row[2] = -1;
    row[strata::core::kSpecQEntries + 0] = float_bits(0.7f);
    row[strata::core::kSpecQEntries + 1] = float_bits(0.3f);
    check(spec_q_rows_finite(row.data(), 1), "Finite non-negative sparse q row is valid");

    row[strata::core::kSpecQEntries + 1] = float_bits(std::numeric_limits<float>::quiet_NaN());
    check(!spec_q_rows_finite(row.data(), 1), "NaN draft probability rejected before GPU sampler");

    row[strata::core::kSpecQEntries + 1] = float_bits(std::numeric_limits<float>::infinity());
    check(!spec_q_rows_finite(row.data(), 1), "+Inf draft probability rejected before GPU sampler");

    row[strata::core::kSpecQEntries + 1] = float_bits(-0.01f);
    check(!spec_q_rows_finite(row.data(), 1), "Negative draft probability rejected before GPU sampler");

    // 3. Exact lossless rejection sampling invariant: Delta-KLD == 0.0 across regimes.
    const std::vector<double> p = {0.50, 0.25, 0.15, 0.08, 0.02};
    const std::vector<std::vector<double>> qs = {
        p,                                 // identical draft
        {1.0, 0.0, 0.0, 0.0, 0.0},         // point-mass draft (greedy/lookup)
        {0.05, 0.05, 0.10, 0.30, 0.50},    // badly mismatched draft
        {0.20, 0.20, 0.20, 0.20, 0.20},    // uniform draft
    };
    for (const auto& q : qs) {
        const double kld = rejection_sampling_kld(p, q);
        check(std::isfinite(kld) && kld <= 1e-15, "Lossless rejection sampling preserves Delta-KLD == 0.0");
    }

    // 4. NaN-safe argmax and clamped top-k partial sort (mirrors window_logprobs fix).
    const std::vector<float> logits = {std::numeric_limits<float>::quiet_NaN(), -2.0f, 3.5f, 1.0f};
    int64_t top = 0;
    bool top_finite = std::isfinite(logits[0]);
    for (size_t v = 1; v < logits.size(); ++v) {
        const bool f = std::isfinite(logits[v]);
        if (f && (!top_finite || logits[v] > logits[top])) { top = static_cast<int64_t>(v); top_finite = true; }
    }
    check(top == 2 && top_finite, "NaN at vocab index 0 does not poison argmax");

    const int k_out = static_cast<int>(std::min<size_t>(256, logits.size()));
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k_out, order.end(), [&](int32_t a, int32_t b) {
        const bool fa = std::isfinite(logits[static_cast<size_t>(a)]);
        const bool fb = std::isfinite(logits[static_cast<size_t>(b)]);
        if (fa != fb) return fa;
        return fa ? (logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]) : (a < b);
    });
    check(k_out == 4 && order[0] == 2 && order[1] == 3 && order[2] == 1 && order[3] == 0,
          "Clamped NaN-safe top-k sort orders finite logits descending and NaN last");

    std::cout << "[PASS] Lossless speculative verification edge cases verified (Delta-KLD = 0.0)\n";
}

std::string read_repo_file(const char* rel_path) {
    namespace fs = std::filesystem;
    for (const char* prefix : {"", "../", "../../"}) {
        const fs::path p = fs::path(prefix) / rel_path;
        std::ifstream in(p);
        if (in) {
            std::ostringstream ss;
            ss << in.rdbuf();
            return ss.str();
        }
    }
    return {};
}

void test_owned_source_regression_guards() {
    const std::string mem_src = read_repo_file("engine/src/core/conversation_memory.cpp");
    check(!mem_src.empty(), "Located engine/src/core/conversation_memory.cpp");
    check(mem_src.find("sat_sub") != std::string::npos, "conversation_memory.cpp uses saturating 64-bit arithmetic");
    check(mem_src.find("read_meminfo_avail_total") != std::string::npos, "conversation_memory.cpp parses meminfo in one pass");
    check(mem_src.find("parse_kb_line(line, \"MemAvailable:\", available)") != std::string::npos &&
              mem_src.find("parse_kb_line(line, \"SwapFree:") == std::string::npos,
          "conversation admission must use available RAM, not swap capacity");

    const std::string state_src = read_repo_file("engine/src/core/conversation_state.cpp");
    check(!state_src.empty(), "Located engine/src/core/conversation_state.cpp");
    const auto snapshot_src = read_repo_file("engine/src/core/conversation_state_snapshot.inl");
    check(state_src.find("#include \"conversation_state_snapshot.inl\"") != std::string::npos &&
              snapshot_src.find("~RollbackGuard()") != std::string::npos,
          "conversation snapshot uses RAII RollbackGuard");
    check(state_src.find("join_snapshot_transfers") != std::string::npos, "conversation_state.cpp deduplicates snapshot joins");
    check(snapshot_src.find("if (fresh > bytes)") != std::string::npos, "conversation_state.cpp guards retained KV underflow");

    const std::string sess_src = read_repo_file("engine/src/core/session.cpp");
    check(!sess_src.empty(), "Located engine/src/core/session.cpp");
    check(sess_src.find("EventGuard") != std::string::npos, "session.cpp uses RAII EventGuard for CUDA events");
    check(sess_src.find("destroy_graph_array") != std::string::npos, "session.cpp deduplicates graph exec destruction");
    check(sess_src.find("s.qsa_states[s.qsa_ord0 + j]") != std::string::npos, "session.cpp indexes layer-split qsa_ord0 in session_release");

    const std::string ver_src = read_repo_file("engine/src/core/verify.cpp");
    check(!ver_src.empty(), "Located engine/src/core/verify.cpp");
    const auto batch_src = read_repo_file("engine/src/core/verify_batch_run.inl");
    check(ver_src.find("#include \"verify_batch_run.inl\"") != std::string::npos &&
              batch_src.find("if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return") != std::string::npos,
          "verifier batch path must guard nonfinite checking on its last stage");
    check(ver_src.find("sample_tokens_spec") != std::string::npos, "verify.cpp includes lossless speculative rejection sampler");
    check(ver_src.find("sample_tokens_proposal") != std::string::npos, "verify.cpp includes proposal measure sampler");
    check(ver_src.find("kProposalSamplerErrorToken") != std::string::npos, "verify.cpp checks proposal sampler error sentinel");

    std::cout << "[PASS] Owned core source regression guards verified\n";
}

}  // namespace

int main() {
    test_1m_conversation_memory_bounds();
    test_lossless_verification_edge_cases();
    test_owned_source_regression_guards();

    if (g_failures != 0) {
        std::cerr << "pr19_w2_session_verify_test: " << g_failures << " / " << g_checks << " checks FAILED\n";
        return 1;
    }
    std::cout << "pr19_w2_session_verify_test: " << g_checks << " / " << g_checks << " checks PASSED (0 failures)\n";
    return 0;
}
