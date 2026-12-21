#include "engine/src/kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    namespace sb = strata::swift_bridge;

    static_assert(sb::kW8ToW11ArmCount == 18u, "Expected exactly 18 Wave 8-11 arms");
    static_assert(sb::kW8ToW11AllActiveMask == 0x3FFFFu, "Expected 18-bit all-active mask");

    const sb::W8ToW11ArmDesc* table = sb::w8_to_w11_arm_table();

    // Ensure no env vars are disabling any arm during default-ON verification.
    for (uint32_t i = 0; i < sb::kW8ToW11ArmCount; ++i) {
        assert(table[i].bit == i);
        assert(table[i].name != nullptr);
        assert(table[i].env_var != nullptr);
        assert(table[i].is_enabled != nullptr);
        ::unsetenv(table[i].env_var);
    }

    const uint32_t mask = sb::w8_to_w11_active_mask();
    const uint32_t active = sb::w8_to_w11_active_count(mask);
    const std::string summary = sb::w8_to_w11_summary();

    std::printf("%s\n", summary.c_str());

    if (mask != sb::kW8ToW11AllActiveMask) {
        std::fprintf(stderr, "FAIL: expected mask 0x%05X, got 0x%05X\n",
                     sb::kW8ToW11AllActiveMask, mask);
        for (uint32_t i = 0; i < sb::kW8ToW11ArmCount; ++i) {
            if ((mask & (1u << i)) == 0u) {
                std::fprintf(stderr, "  DISABLED BY DEFAULT: %s (%s)\n",
                             table[i].name, table[i].env_var);
            }
        }
        return 1;
    }

    if (active != sb::kW8ToW11ArmCount) {
        std::fprintf(stderr, "FAIL: expected %u active arms, got %u\n",
                     sb::kW8ToW11ArmCount, active);
        return 1;
    }

    const std::size_t bracket = summary.find('[');
    if (summary.find("active=18/18") == std::string::npos ||
        summary.find("mask=0x3FFFF") == std::string::npos ||
        bracket == std::string::npos ||
        summary.find("=0", bracket) != std::string::npos) {
        std::fprintf(stderr, "FAIL: unexpected summary format: %s\n", summary.c_str());
        return 1;
    }

    // Verify per-arm env-var override ("0" disables an uncached arm).
    ::setenv("STRATA_W8_MMQ_Q8_REPACK", "0", 1);
    const uint32_t disabled_mask = sb::w8_to_w11_active_mask();
    ::unsetenv("STRATA_W8_MMQ_Q8_REPACK");
    if ((disabled_mask & (1u << sb::kW8MmqQ8Repack)) != 0u) {
        std::fprintf(stderr, "FAIL: STRATA_W8_MMQ_Q8_REPACK=0 did not clear bit 0\n");
        return 1;
    }

    // Re-check all 18 arms are back ON.
    if (sb::w8_to_w11_active_mask() != sb::kW8ToW11AllActiveMask) {
        std::fprintf(stderr, "FAIL: mask did not return to 0x%05X after unsetenv\n",
                     sb::kW8ToW11AllActiveMask);
        return 1;
    }

    std::printf("PASS: 18/18 Wave 8-11 Swift/RDNA3 headers compiled and default-ON\n");
    return 0;
}
