#include "strata/core/geometry.hpp"

#include <string_view>

static_assert(std::string_view(strata::core::kGeometryName) == "q4_lite");
static_assert(strata::core::kCompiledGeometry.n_embd == 2048);
static_assert(strata::core::kCompiledGeometry.n_layers == 40);
static_assert(strata::core::kCompiledGeometry.n_head == 16);
static_assert(strata::core::kCompiledGeometry.n_expert_used == 8);

#ifndef STRATA_KV_FP8
#error "The q4_lite HOST check must inherit the build's FP8 setting"
#endif
static_assert(STRATA_KV_FP8 == STRATA_EXPECT_KV_FP8);

int main() {}
