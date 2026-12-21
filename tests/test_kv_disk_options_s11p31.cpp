// tests/test_kv_disk_options_s11p31.cpp
// Host-side C++20 unit test for kv_disk option validation and memory-plan RAM savings (Track 6, s11p31).
// Ported from PR #2705 tests/models/qwen4exp/kv_disk_options_test.cpp.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iengine/include -Iengine/src
//       tests/test_kv_disk_options_s11p31.cpp -o test_kv_disk_options_s11p31

#include "core/kv_disk_options.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using strata::core::KvDiskOptionInput;
using strata::core::kv_disk_compute_memory_plan;
using strata::core::kv_disk_validate_options;

int g_failures = 0;

void check(bool ok, const char* label) {
    std::printf("kv_disk_options %-56s -> %s\n", label, ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

KvDiskOptionInput base_valid() {
    KvDiskOptionInput in{};
    in.kv_disk_dir = "/tmp/strata_kv_disk_test";
    in.kv_format = 1;  // INT8
    in.kv_resident_tokens = 32768;
    in.max_active_slots = 1;
    in.conv_park_enabled = false;
    in.split_mode = false;
    in.kv_fp8_enabled = false;
    in.hc_q8_enabled = false;
    return in;
}

void expect_accepted(const KvDiskOptionInput& in, const char* label) {
    std::string err;
    const bool ok = kv_disk_validate_options(in, err);
    if (!ok) std::fprintf(stderr, "  unexpected rejection for '%s': %s\n", label, err.c_str());
    check(ok && err.empty(), label);
}

void expect_rejected(const KvDiskOptionInput& in, const char* substr, const char* label) {
    std::string err;
    const bool ok = kv_disk_validate_options(in, err);
    const bool has_substr = (substr == nullptr) || (err.find(substr) != std::string::npos);
    if (ok || !has_substr) {
        std::fprintf(stderr, "  expected rejection containing '%s' for '%s', got ok=%d err='%s'\n",
                     substr ? substr : "", label, static_cast<int>(ok), err.c_str());
    }
    check(!ok && has_substr, label);
}

}  // namespace

int main() {
    // 1. --kv-disk empty passes regardless of other flags.
    {
        KvDiskOptionInput in{};
        in.kv_disk_dir = "";
        in.kv_format = 0;
        in.kv_resident_tokens = 0;
        in.max_active_slots = 4;
        in.conv_park_enabled = true;
        in.split_mode = true;
        in.kv_fp8_enabled = true;
        in.hc_q8_enabled = true;
        expect_accepted(in, "--kv-disk empty passes");
    }

    // 2. Valid INT8 single-slot config with kv_resident >= 20480 passes.
    expect_accepted(base_valid(), "valid INT8 kv_resident=32768 passes");
    {
        KvDiskOptionInput in = base_valid();
        in.kv_resident_tokens = 20480;
        expect_accepted(in, "valid INT8 kv_resident=20480 boundary passes");
    }

    // 3. STRATA_KV_FP8=1 rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.kv_fp8_enabled = true;
        expect_rejected(in, "FP8", "STRATA_KV_FP8=1 rejected");
    }

    // 4. STRATA_HC_Q8=1 rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.hc_q8_enabled = true;
        expect_rejected(in, "HC_Q8", "STRATA_HC_Q8=1 rejected");
    }

    // 5. Non-INT8 KV formats rejected.
    for (int fmt : {0, 2, 3}) {
        KvDiskOptionInput in = base_valid();
        in.kv_format = fmt;
        const std::string label = "non-INT8 format rejected: " + std::to_string(fmt);
        expect_rejected(in, "int8", label.c_str());
    }

    // 6. kv_resident < 20480 rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.kv_resident_tokens = 0;
        expect_rejected(in, "20480", "kv_resident=0 rejected");
        in.kv_resident_tokens = 16384;
        expect_rejected(in, "20480", "kv_resident=16384 rejected");
        in.kv_resident_tokens = 20479;
        expect_rejected(in, "20480", "kv_resident=20479 rejected");
    }

    // 7. max_active_slots > 1 rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.max_active_slots = 2;
        expect_rejected(in, "single active", "max_active_slots=2 rejected");
    }

    // 8. conv_park rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.conv_park_enabled = true;
        expect_rejected(in, "parking", "conv_park=true rejected");
    }

    // 9. split_mode rejected.
    {
        KvDiskOptionInput in = base_valid();
        in.split_mode = true;
        expect_rejected(in, "split", "split_mode=true rejected");
    }

    // 10. Memory-plan RAM savings assertions at 128k, 256k, 512k, 1M (n_qsa_layers=10).
    const int64_t contexts[] = {131072, 262144, 524288, 1048576};
    uint64_t prev_savings = 0;
    for (int64_t ctx : contexts) {
        const auto plan = kv_disk_compute_memory_plan(/*n_qsa_layers=*/10, ctx);
        const uint64_t disk_total = plan.disk_host_pinned_bytes + plan.disk_host_pageable_scales_bytes;
        const bool ok_positive = (plan.baseline_host_pinned_bytes > 0) &&
                                 (disk_total > 0) &&
                                 (disk_total < plan.baseline_host_pinned_bytes) &&
                                 (plan.saved_host_ram_bytes == plan.baseline_host_pinned_bytes - disk_total);
        const bool ok_monotonic = (plan.saved_host_ram_bytes > prev_savings);
        std::printf("  ctx=%7lld baseline=%.2f MiB disk=%.2f MiB saved=%.2f MiB\n",
                    static_cast<long long>(ctx),
                    static_cast<double>(plan.baseline_host_pinned_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(disk_total) / (1024.0 * 1024.0),
                    static_cast<double>(plan.saved_host_ram_bytes) / (1024.0 * 1024.0));
        check(ok_positive, "disk-backed plan uses strictly less host RAM than full resident");
        check(ok_monotonic, "RAM savings grow monotonically with context length");
        prev_savings = plan.saved_host_ram_bytes;
    }

    std::printf("test_kv_disk_options_s11p31: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
