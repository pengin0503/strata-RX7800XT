#pragma once

#include "strata/core/geometry.hpp"

// Match the linked kernels. Flash-Next uses 48 value heads; Swift q4_lite
// uses 32, changing both the input stride and the live output/state extents.
namespace strata::prefill::test_gdn {
inline constexpr int S = core::kCompiledGeometry.ssm_state_size;
inline constexpr int HK = core::kCompiledGeometry.ssm_k_heads;
inline constexpr int HV = core::kCompiledGeometry.ssm_v_heads;
inline constexpr int C = core::kCompiledGeometry.ssm_conv_channels;
inline constexpr int ROW = HV * S;
static_assert(C == 2 * HK * S + ROW);
}  // namespace strata::prefill::test_gdn
