// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// s11p29 Track 2: Full Glimmer HIP + CPU wiring verification test.

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/src/glimmer/rdna3_vgpr_audit.hpp"
#include "engine/src/glimmer/hip/glimmer_df2_int4_dispatch_gfx1101.hpp"
#include "engine/src/glimmer/hip/glimmer_mall_tile_swizzle_gfx1101.hpp"

namespace {

std::string read_file(const std::string& path) {
  std::ifstream ifs(path);
  assert(ifs.is_open() && "Failed to open source file for wiring audit");
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void require_contains(const std::string& content,
                      const std::string& needle,
                      const char* file_label) {
  if (content.find(needle) == std::string::npos) {
    std::cerr << "FAIL [" << file_label << "]: missing expected token: " << needle << "\n";
    std::exit(1);
  }
}

void require_absent(const std::string& content,
                    const std::string& forbidden,
                    const char* file_label) {
  if (content.find(forbidden) != std::string::npos) {
    std::cerr << "FAIL [" << file_label << "]: found forbidden token: " << forbidden << "\n";
    std::exit(1);
  }
}

void test_rdna3_vgpr_audit() {
  using namespace strata::glimmer::roofline;
  static_assert(rdna_vgpr_granule("gfx1101") == 16);
  static_assert(rdna_vgpr_granule("gfx1201") == 24);
  static_assert(rdna_vgpr_granule("unknown") == -1);

  assert(rdna_vgpr_waves_per_simd("gfx1101", 64) == 16);
  assert(rdna_vgpr_waves_per_simd("gfx1101", 96) == 16);
  assert(rdna_vgpr_waves_per_simd("gfx1101", 112) == 13);
  assert(rdna_vgpr_waves_per_simd("gfx1101", 128) == 12);
  assert(rdna_vgpr_waves_per_simd("gfx1101", 0) == -1);

  const auto cliff = rdna_vgpr_audit("gfx1101", 100);
  assert(cliff.waves_per_simd == 13);
  assert(cliff.trim_vgprs == 4);
  assert(cliff.target_waves_per_simd == 16);
  assert(cliff.near_cliff);

  const auto clean = rdna_vgpr_audit("gfx1101", 64);
  assert(clean.waves_per_simd == 16);
  assert(clean.trim_vgprs == 0);
  assert(!clean.near_cliff);
}

void test_df2_int4_dispatch() {
  using namespace strata::glimmer::df2_hip;
  assert(df2_dispatch_int4_g16_scratch_bytes(4096, 8) == 48ULL * 1024ULL);

  alignas(256) uint8_t arena[48 * 1024]{};
  const auto scratch = Df2Int4G16Scratch::from_arena(arena, 4096, 8);
  assert(scratch.valid(4096, 8));
  assert(!scratch.valid(4096, 9));

  assert(!df2_int4_g16_parse_env(nullptr));
  assert(!df2_int4_g16_parse_env("0"));
  assert(df2_int4_g16_parse_env("1"));
  assert(df2_int4_g16_parse_env("true"));

  int chunk = 0;
  int kpt = 0;
  assert(df2_topk16_validate(128000, chunk, kpt) && kpt == 8 && chunk == 2000);
  assert(df2_topk16_validate(151936, chunk, kpt) && kpt == 13);
  assert(df2_topk16_validate(262144, chunk, kpt) && kpt == 16 && chunk == 4096);
  assert(!df2_topk16_validate(262145, chunk, kpt));

  const auto ok = df2_audit_gfx1101_occupancy(64, 8192, 0, 128);
  assert(ok.passes && ok.zero_scratch && ok.granule == 16 && ok.wgs_per_cu >= 7);
  const auto bad_scr = df2_audit_gfx1101_occupancy(64, 8192, 16, 128);
  assert(!bad_scr.passes && !bad_scr.zero_scratch);
  const auto bad_vgpr = df2_audit_gfx1101_occupancy(96, 8192, 0, 128);
  assert(!bad_vgpr.passes);
}

void test_mall_tile_swizzle() {
  using namespace strata::glimmer::mall_swizzle;
  // Exact bijection check on divisible and non-divisible grids.
  const uint32_t grids[][3] = {
      {8, 8, 4},
      {10, 7, 4},
      {5, 13, 2},
      {1, 9, 4},
  };
  for (const auto& g : grids) {
    const uint32_t tm = g[0], tn = g[1], gm = g[2];
    const uint32_t total = tm * tn;
    std::vector<uint8_t> seen(total, 0);
    for (uint32_t lid = 0; lid < total; ++lid) {
      const auto coord = swizzle_mall_tile_2d(lid, tm, tn, gm);
      assert(coord.tile_m < tm && coord.tile_n < tn);
      const uint32_t inv = unswizzle_mall_tile_2d(coord.tile_m, coord.tile_n, tm, tn, gm);
      assert(inv == lid);
      seen[lid] = 1;
    }
    for (uint8_t v : seen) {
      assert(v == 1);
    }
  }

  const uint32_t g_rec = recommend_mall_group_m(16, 64, 512ULL * 1024ULL);
  assert(g_rec == 1U || g_rec == 2U || g_rec == 4U || g_rec == 8U);
  assert(persistent_grid_size_gfx1101(100, 1) == 30U);
  assert(persistent_grid_size_gfx1101(100, 2) == 60U);
  assert(persistent_grid_size_gfx1101(12, 1) == 12U);
}

void test_source_wiring() {
  const std::string attn = read_file("engine/src/glimmer/hip/glimmer_attention_gfx1101.hip");
  require_contains(attn, "#include \"glimmer_mall_tile_swizzle_gfx1101.hpp\"", "glimmer_attention_gfx1101.hip");
  require_contains(attn, "#include \"glimmer_w7_hotpath_dispatch_gfx1101.hpp\"", "glimmer_attention_gfx1101.hip");
  require_contains(attn, "mall_swizzle::recommend_mall_group_m", "glimmer_attention_gfx1101.hip");
  require_contains(attn, "mall_swizzle::swizzle_mall_tile_2d", "glimmer_attention_gfx1101.hip");
  require_contains(attn, "w7_hotpath::route_enabled", "glimmer_attention_gfx1101.hip");
  require_absent(attn, "s_sign_mask[16]", "glimmer_attention_gfx1101.hip");
  require_absent(attn, "v_dot4_i32_i8", "glimmer_attention_gfx1101.hip");
  require_absent(attn, "static float* s_scratch", "glimmer_attention_gfx1101.hip");

  const std::string df2 = read_file("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip");
  require_contains(df2, "#include \"glimmer_df2_int4_dispatch_gfx1101.hpp\"", "glimmer_dflash2_gfx1101.hip");
  require_contains(df2, "#include \"glimmer_w7_hotpath_dispatch_gfx1101.hpp\"", "glimmer_dflash2_gfx1101.hip");
  require_contains(df2, "launch_df2_draft_head_int4_g16_if_enabled", "glimmer_dflash2_gfx1101.hip");
  require_contains(df2, "df2_audit_gfx1101_occupancy", "glimmer_dflash2_gfx1101.hip");
  require_contains(df2, "w7_hotpath::route_enabled", "glimmer_dflash2_gfx1101.hip");
  require_absent(df2, "s_sign_mask[16]", "glimmer_dflash2_gfx1101.hip");
  require_absent(df2, "v_dot4_i32_i8", "glimmer_dflash2_gfx1101.hip");
  require_absent(df2, "static float* s_scratch", "glimmer_dflash2_gfx1101.hip");

  const std::string e2e = read_file("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip");
  require_contains(e2e, "#include \"../rdna3_vgpr_audit.hpp\"", "glimmer_e2e_gfx1101.hip");
  require_contains(e2e, "#include \"glimmer_w7_hotpath_dispatch_gfx1101.hpp\"", "glimmer_e2e_gfx1101.hip");
  require_contains(e2e, "roofline::rdna_vgpr_audit(\"gfx1101\"", "glimmer_e2e_gfx1101.hip");
  require_contains(e2e, "w7_hotpath::probe_w8_w11_arm_status()", "glimmer_e2e_gfx1101.hip");
  require_absent(e2e, "s_sign_mask[16]", "glimmer_e2e_gfx1101.hip");
  require_absent(e2e, "v_dot4_i32_i8", "glimmer_e2e_gfx1101.hip");
  require_absent(e2e, "static float* s_scratch", "glimmer_e2e_gfx1101.hip");

  const std::string cpu = read_file("engine/src/glimmer/glimmer_cpu_backend.cpp");
  require_contains(cpu, "#include \"rdna3_vgpr_audit.hpp\"", "glimmer_cpu_backend.cpp");
  require_contains(cpu, "roofline::rdna_vgpr_audit(\"gfx1101\", 64)", "glimmer_cpu_backend.cpp");
  require_contains(cpu, "roofline::rdna_vgpr_granule(\"gfx1101\")", "glimmer_cpu_backend.cpp");
  require_absent(cpu, "s_sign_mask[16]", "glimmer_cpu_backend.cpp");
  require_absent(cpu, "v_dot4_i32_i8", "glimmer_cpu_backend.cpp");
  require_absent(cpu, "static float* s_scratch", "glimmer_cpu_backend.cpp");
}

}  // namespace

int main() {
  test_rdna3_vgpr_audit();
  test_df2_int4_dispatch();
  test_mall_tile_swizzle();
  test_source_wiring();
  std::cout << "PASS: test_glimmer_full_hip_wiring_s11p29 (all host checks + 4-TU wiring audit)\n";
  return 0;
}
