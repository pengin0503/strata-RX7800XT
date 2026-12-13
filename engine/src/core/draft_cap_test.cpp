// src/core/draft_cap_test.cpp - the per-card window cap of --draft dflash2 and Swift dynamic spec depth caps (CPU only).
#include "strata/core/draft_cap.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::core;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static constexpr size_t GiB = (size_t) 1 << 30;

static void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

int main() {
    CHECK(dflash2_auto_cap(true, 0, 0, 0) == 8);               // Strix Halo (gfx1151)
    CHECK(dflash2_auto_cap(false, 12, 0, 72 * GiB) == 8);      // Blackwell cc 12.0, RTX PRO 5000 72 GB
    CHECK(dflash2_auto_cap(false, 12, 0, 96 * GiB) == 8);      // Blackwell cc 12.0, 96 GB
    CHECK(dflash2_auto_cap(false, 12, 0, 48000000000ull) == 8);// exactly 48 GB
    CHECK(dflash2_auto_cap(false, 12, 0, 51033931776ull) == 8);// a 48 GB card reports about 47.5 GiB
    CHECK(dflash2_auto_cap(false, 12, 0, 32 * GiB) == 8);      // RTX 5090 32 GB
    CHECK(dflash2_auto_cap(false, 12, 0, 16 * GiB) == 8);      // RTX 5080 16 GB
    CHECK(dflash2_auto_cap(false, 12, 0, 12 * GiB) == 6);      // RTX 5070 12 GB (< 15 GB keeps 6)
    CHECK(dflash2_auto_cap(false, 12, 0, 0) == 6);             // memory unknown keeps 6
    CHECK(dflash2_auto_cap(false, 12, 1, 128 * GiB) == 6);     // DGX Spark (cc 12.1): unchanged whatever the memory it reports
    CHECK(dflash2_auto_cap(false, 12, 1, 24 * GiB) == 6);
    CHECK(dflash2_auto_cap(false, 8, 0, 80 * GiB) == 0);       // Ampere / Hopper: --spec as given
    CHECK(dflash2_auto_cap(false, 8, 9, 48 * GiB) == 0);       // Ada
    CHECK(dflash2_auto_cap(false, 0, 0, 0) == 0);              // another AMD card
    CHECK(dflash2_big_blackwell(12, 0, 72 * GiB));
    CHECK(!dflash2_big_blackwell(12, 1, 72 * GiB));
    CHECK(!dflash2_big_blackwell(9, 0, 72 * GiB));
    CHECK(dflash2_small_nvidia(true, (size_t) 12 << 30));
    CHECK(!dflash2_small_nvidia(true, (size_t) 16 << 30));
    CHECK(!dflash2_small_nvidia(false, (size_t) 8 << 30));

    // Swift dynamic speculative depth clamping & RX 7800 XT partial-residency caps (K in 1..6)
    CHECK(kRx7800XtDisplayCapBytes == ((size_t) 15360ull << 20));
    CHECK(clamp_swift_spec_depth(0) == 1);
    CHECK(clamp_swift_spec_depth(-99) == 1);
    CHECK(clamp_swift_spec_depth(100) == 6);
    CHECK(clamp_swift_spec_depth(3, 4, 2) == 4);  // inverted bounds handled safely

    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", nullptr);
    // RX 7800 XT ~94-96% partial residency allows full K up to 6
    CHECK(swift_spec_depth_cap(true, 0.95, 6) == 6);
    CHECK(swift_spec_depth_cap(true, 0.94, 6) == 6);
    // Moderate spill (85-94%) caps at 4
    CHECK(swift_spec_depth_cap(true, 0.90, 6) == 4);
    CHECK(swift_spec_depth_cap(true, 0.85, 6) == 4);
    // Heavy spill (<85%) caps at 2
    CHECK(swift_spec_depth_cap(true, 0.75, 6) == 2);
    CHECK(swift_spec_depth_cap(true, 0.0, 6) == 2);
    // Non-finite residency ratio falls back cleanly without UB
    CHECK(swift_spec_depth_cap(true, std::numeric_limits<double>::quiet_NaN(), 6) == 6);
    CHECK(swift_spec_depth_cap(true, std::numeric_limits<double>::infinity(), 6) == 6);
    // sm_86 CUDA / full residency preserves requested cap in [1..6]
    CHECK(swift_spec_depth_cap(false, 0.50, 6) == 6);
    CHECK(swift_spec_depth_cap(false, 0.50, 4) == 4);

    // Dynamic STRATA_SWIFT_DYN_SPEC_MAX_K override
    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", "4");
    CHECK(swift_spec_depth_cap(true, 0.96, 6) == 4);
    CHECK(swift_spec_depth_cap(false, 1.0, 6) == 4);
    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", "99");
    CHECK(swift_spec_depth_cap(true, 0.96, 6) == 6);
    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", "0");
    CHECK(swift_spec_depth_cap(true, 0.96, 6) == 1);
    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", "not_a_number");
    CHECK(swift_spec_depth_cap(true, 0.96, 5) == 5);
    set_env_var("STRATA_SWIFT_DYN_SPEC_MAX_K", nullptr);

    if (fails == 0) std::printf("draft_cap_test: ok\n");
    return fails == 0 ? 0 : 1;
}
