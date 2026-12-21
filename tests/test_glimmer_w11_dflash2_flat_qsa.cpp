// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Host unit test for Wave 11 Track 7:
//   glimmer_w11_dflash2_flat_qsa_gfx1101.hpp

#include "glimmer_w11_dflash2_flat_qsa_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w11 = strata::glimmer::w11_dflash2_flat_qsa;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* msg) {
  if (cond) {
    ++g_passed;
  } else {
    ++g_failed;
    std::printf("[FAIL] %s\n", msg);
  }
}

static void set_env_var(const char* name, const char* val) {
  if (val == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, val, 1);
  }
}

static void test_invariants_and_source_audit() {
  check(w11::kWaveSize == 32U, "wave size == 32");
  check(w11::kMaxDFlash2Slots == 4U, "max DFlash2 slots == 4");
  check(w11::kScratchBytes == 0ULL, "compile-time SCR == 0 B");
  check(w11::kUsesForbiddenDot4 == 0U, "forbidden dot4 flag == 0");
  check(w11::kUsesStaticScratchPtr == 0U, "static scratch ptr flag == 0");

  const std::string hdr_path =
      "engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp";
  std::ifstream ifs(hdr_path);
  check(ifs.good(), "header readable from repo root");
  if (ifs.good()) {
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    check(text.find("v_dot4_i32_i8") == std::string::npos,
          "no forbidden v_dot4_i32_i8 in header");
    check(text.find("s_sign_mask[16]") == std::string::npos,
          "no forbidden s_sign_mask[16] in header");
    check(text.find("static float* s_scratch") == std::string::npos,
          "no forbidden static float* s_scratch in header");
    check(text.find("#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)") !=
              std::string::npos,
          "device ASM strictly guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__");
    check(text.find("v_perm_b32") != std::string::npos,
          "header includes gfx1101 v_perm_b32 inline ASM");
    check(text.find("v_bfe_u32") != std::string::npos,
          "header includes gfx1101 v_bfe_u32 inline ASM");
  }
}

static void test_env_gate() {
  set_env_var(w11::kEnvVar, nullptr);
  check(w11::w11_dflash2_flat_qsa_enabled(), "env unset defaults ON");

  set_env_var(w11::kEnvVar, "");
  check(w11::w11_dflash2_flat_qsa_enabled(), "env empty defaults ON");

  set_env_var(w11::kEnvVar, "1");
  check(w11::w11_dflash2_flat_qsa_enabled(), "env=1 enables");

  set_env_var(w11::kEnvVar, "0");
  check(!w11::w11_dflash2_flat_qsa_enabled(), "env=0 disables");

  set_env_var(w11::kEnvVar, "false");
  check(!w11::w11_dflash2_flat_qsa_enabled(), "env=false disables");

  set_env_var(w11::kEnvVar, "OFF");
  check(!w11::w11_dflash2_flat_qsa_enabled(), "env=OFF disables");

  set_env_var(w11::kEnvVar, "no");
  check(!w11::w11_dflash2_flat_qsa_enabled(), "env=no disables");

  set_env_var(w11::kEnvVar, nullptr);
}

static void test_packed_bitfield_and_perm_decode() {
  // Test v_bfe_u32 host fallback pack/unpack round-trip across edge values.
  const std::array<uint32_t, 4> page_ids = {0U, 1U, 0x5A5A5U, w11::kPageIdMask};
  for (uint32_t s = 0U; s < w11::kMaxDFlash2Slots; ++s) {
    const uint32_t flags = static_cast<uint32_t>(w11::kPageFlagValid | ((s + 1U) << 2U));
    const uint32_t packed = w11::pack_page_entry(page_ids[s], s, flags);
    check(w11::unpack_page_id(packed) == page_ids[s], "unpack_page_id round-trip");
    check(w11::unpack_slot_id(packed) == s, "unpack_slot_id round-trip");
    check(w11::unpack_page_flags(packed) == flags, "unpack_page_flags round-trip");
  }

  // Test v_perm_b32 host fallback directly.
  const uint32_t permuted = w11::permute_bytes_b32(0x44332211U, 0xDDCCBBAAU, 0x07040300U);
  check(permuted == 0x4411DDAAU, "permute_bytes_b32 exact byte gather");

  // Test all 16 combinations of 4-slot active masks.
  for (uint32_t mask = 0U; mask < 16U; ++mask) {
    const std::array<uint8_t, 4> flags = {
        static_cast<uint8_t>((mask >> 0U) & 1U),
        static_cast<uint8_t>((mask >> 1U) & 1U),
        static_cast<uint8_t>((mask >> 2U) & 1U),
        static_cast<uint8_t>((mask >> 3U) & 1U),
    };
    check(w11::decode_slot_active_mask(flags) == mask,
          "decode_slot_active_mask exact for all 4-slot masks");
  }
}

static void test_dflash2_multislot_batcher_and_kv_isolation() {
  constexpr std::size_t kHidden = 8ULL;
  constexpr std::size_t kOutDim = 4ULL;
  constexpr std::size_t kKvDim = 4ULL;
  constexpr std::size_t kRingCap = 6ULL;

  // Deterministic projection matrix [kOutDim, kHidden].
  std::vector<float> proj_w(kOutDim * kHidden, 0.0f);
  for (std::size_t o = 0; o < kOutDim; ++o) {
    for (std::size_t i = 0; i < kHidden; ++i) {
      proj_w[o * kHidden + i] = static_cast<float>((o + 1U) * 0.25f + (i + 1U) * 0.1f);
    }
  }

  std::vector<w11::DFlash2ProposalRequest> reqs;
  const std::array<uint32_t, 5> p_lens = {3U, 4U, 2U, 5U, 2U};
  const std::array<uint32_t, 5> a_lens = {2U, 3U, 2U, 4U, 1U};

  for (std::size_t s = 0; s < 5; ++s) {
    w11::DFlash2ProposalRequest r{};
    r.request_id = static_cast<uint32_t>(100U + s);
    r.proposal_len = p_lens[s];
    r.accepted_len = a_lens[s];
    r.hidden_dim = kHidden;
    r.proposal_rows.resize(r.proposal_len * kHidden);
    for (std::size_t t = 0; t < r.proposal_len; ++t) {
      for (std::size_t d = 0; d < kHidden; ++d) {
        r.proposal_rows[t * kHidden + d] =
            static_cast<float>(s * 100U + t * 10U + d) * 0.01f;
      }
    }
    r.k_rows.resize(r.accepted_len * kKvDim);
    r.v_rows.resize(r.accepted_len * kKvDim);
    for (std::size_t t = 0; t < r.accepted_len; ++t) {
      for (std::size_t d = 0; d < kKvDim; ++d) {
        r.k_rows[t * kKvDim + d] = static_cast<float>(1000U * (s + 1U) + 10U * t + d);
        r.v_rows[t * kKvDim + d] = static_cast<float>(-1000.0 * (s + 1U) - 10.0 * t - d);
      }
    }
    reqs.push_back(std::move(r));
  }

  w11::DFlash2MultiSlotBatcher batcher(kRingCap, kKvDim);
  // First verify 4-slot packing & projection.
  const std::span<const w11::DFlash2ProposalRequest> first4(reqs.data(), 4U);
  const auto blk = batcher.pack_and_project(first4, kOutDim, proj_w, /*env_enabled=*/true);

  check(blk.used_shared_block, "4-slot batch activates shared block");
  check(blk.active_slot_count == 4U, "4 active slots packed");
  check(blk.slot_active_mask == 0xFU, "slot_active_mask == 0b1111");
  check(blk.rejected_request_count == 0U, "no rejections for 4 requests");
  check(blk.total_proposal_rows == (3U + 4U + 2U + 5U), "total proposal rows == 14");
  check(blk.total_accepted_rows == (2U + 3U + 2U + 4U), "total accepted rows == 11");
  check(blk.projection_calls == 1ULL, "contiguous accepted spans projected in 1 call");

  // Verify exact parity of projected accepted spans against per-slot reference.
  double max_err = 0.0;
  for (std::size_t s = 0; s < 4U; ++s) {
    for (std::size_t t = 0; t < a_lens[s]; ++t) {
      const float* x = reqs[s].proposal_rows.data() + t * kHidden;
      const std::size_t out_row = blk.accepted_offsets[s] + t;
      for (std::size_t o = 0; o < kOutDim; ++o) {
        float ref = 0.0f;
        for (std::size_t d = 0; d < kHidden; ++d) {
          ref += x[d] * proj_w[o * kHidden + d];
        }
        const float got = blk.projected_accepted[out_row * kOutDim + o];
        const double err = std::fabs(static_cast<double>(ref - got));
        if (err > max_err) {
          max_err = err;
        }
      }
    }
  }
  check(max_err < 1e-6, "batched projection matches per-slot ref within < 1e-6");

  // Verify separate per-slot KV rings (distinct pointers + isolated contents).
  for (uint32_t s1 = 0U; s1 < 4U; ++s1) {
    for (uint32_t s2 = s1 + 1U; s2 < 4U; ++s2) {
      check(batcher.ring(s1).k_base_ptr() != batcher.ring(s2).k_base_ptr(),
            "per-slot K ring pointers are distinct");
      check(batcher.ring(s1).v_base_ptr() != batcher.ring(s2).v_base_ptr(),
            "per-slot V ring pointers are distinct");
    }
  }
  bool kv_isolated = true;
  for (uint32_t s = 0U; s < 4U; ++s) {
    const auto& ring = batcher.ring(s);
    if (ring.count != a_lens[s]) {
      kv_isolated = false;
    }
    for (std::size_t t = 0; t < a_lens[s]; ++t) {
      std::array<float, kKvDim> k_out{};
      std::array<float, kKvDim> v_out{};
      if (!ring.read_logical(t, k_out, v_out)) {
        kv_isolated = false;
        continue;
      }
      for (std::size_t d = 0; d < kKvDim; ++d) {
        const float exp_k = static_cast<float>(1000U * (s + 1U) + 10U * t + d);
        const float exp_v = static_cast<float>(-1000.0 * (s + 1U) - 10.0 * t - d);
        if (k_out[d] != exp_k || v_out[d] != exp_v) {
          kv_isolated = false;
        }
      }
    }
  }
  check(kv_isolated, "per-slot KV rings retain isolated exact payloads");

  // Verify ring wrap-around isolation on slot 2 only (others untouched).
  std::array<float, kKvDim> wrap_k = {99.0f, 98.0f, 97.0f, 96.0f};
  std::array<float, kKvDim> wrap_v = {-99.0f, -98.0f, -97.0f, -96.0f};
  w11::DFlash2ProposalRequest wrap_req{};
  wrap_req.request_id = 202U;
  wrap_req.proposal_len = 6U;
  wrap_req.accepted_len = 6U;
  wrap_req.hidden_dim = kHidden;
  wrap_req.proposal_rows.assign(6U * kHidden, 0.5f);
  wrap_req.k_rows.resize(6U * kKvDim);
  wrap_req.v_rows.resize(6U * kKvDim);
  for (std::size_t t = 0; t < 6U; ++t) {
    for (std::size_t d = 0; d < kKvDim; ++d) {
      wrap_req.k_rows[t * kKvDim + d] = wrap_k[d] + static_cast<float>(t);
      wrap_req.v_rows[t * kKvDim + d] = wrap_v[d] - static_cast<float>(t);
    }
  }
  const std::array<w11::DFlash2ProposalRequest, 1> single_wrap = {wrap_req};
  (void)batcher.pack_and_project(single_wrap, kOutDim, proj_w, /*env_enabled=*/true);
  check(batcher.ring(0).count == kRingCap, "slot 0 ring reached capacity on wrap");
  check(batcher.ring(1).count == a_lens[1], "slot 1 ring untouched by slot 0 wrap");

  // Verify overflow handling with 5 requests.
  batcher.reset_rings();
  const auto blk5 = batcher.pack_and_project(reqs, kOutDim, proj_w, /*env_enabled=*/true);
  check(blk5.active_slot_count == 4U && blk5.rejected_request_count == 1U,
        "5 requests cap at 4 active slots and report 1 rejected");

  // Verify env-OFF fallback packs only 1 request per block.
  const auto blk_off = batcher.pack_and_project(first4, kOutDim, proj_w, /*env_enabled=*/false);
  check(!blk_off.used_shared_block, "env OFF disables shared block");
  check(blk_off.active_slot_count == 1U && blk_off.rejected_request_count == 3U,
        "env OFF packs single request only");

  // Verify grouped MTP stack in-place compaction.
  std::vector<w11::MtpStackRow> mtp_rows = {
      {0U, 0U, 11, 0.9f, true},
      {0U, 1U, 12, 0.1f, false},
      {1U, 0U, 21, 0.8f, true},
      {2U, 0U, 31, 0.2f, false},
      {2U, 1U, 32, 0.7f, true},
      {3U, 0U, 41, 0.95f, true},
      {3U, 1U, 42, 0.05f, false},
      {3U, 2U, 43, 0.85f, true},
  };
  const auto compact = w11::DFlash2MultiSlotBatcher::compact_mtp_stacks_inplace(mtp_rows);
  check(compact.input_rows == 8ULL, "MTP input rows == 8");
  check(compact.kept_rows == 5ULL, "MTP kept live rows == 5");
  check(compact.pruned_rows == 3ULL, "MTP pruned dead rows == 3");
  check(mtp_rows.size() == 5ULL, "MTP vector resized in place to 5");
  check(compact.kept_per_slot[0] == 1ULL && compact.kept_per_slot[1] == 1ULL &&
            compact.kept_per_slot[2] == 1ULL && compact.kept_per_slot[3] == 2ULL,
        "MTP kept_per_slot exact");
  check(mtp_rows[0].token_id == 11 && mtp_rows[1].token_id == 21 &&
            mtp_rows[2].token_id == 32 && mtp_rows[3].token_id == 41 &&
            mtp_rows[4].token_id == 43,
        "MTP live row order preserved");

  std::printf("[INFO] DFlash2 batcher: active_slots=%u prop_rows=%zu acc_rows=%zu proj_calls=%zu max_err=%.3e mtp_kept=%zu/%zu\n",
              blk.active_slot_count,
              blk.total_proposal_rows,
              blk.total_accepted_rows,
              blk.projection_calls,
              max_err,
              compact.kept_rows,
              compact.input_rows);
}

static void test_contiguous_flat_flash_view() {
  constexpr uint32_t kTokens = 1024U;
  constexpr uint32_t kStride = 512U;
  constexpr uintptr_t kBase = 0x10000000ULL;
  constexpr uint32_t kPageTokens = 256U;

  const std::array<uintptr_t, 4> page_bases = {
      kBase,
      kBase + 256ULL * kStride,
      kBase + 512ULL * kStride,
      kBase + 768ULL * kStride,
  };

  w11::ContiguousFlatFlashView view{};

  // 1. Valid one-segment contiguous FP16 prefix -> flat flash active.
  const std::array<w11::PrefixSegmentSpan, 1> good_seg = {{
      {kBase, static_cast<uint64_t>(kTokens) * kStride, 0U, kTokens, kStride, true},
  }};
  const auto d_good = view.configure(good_seg, kTokens, kStride, /*env_enabled=*/true);
  check(d_good.use_flat_flash, "one-segment FP16 prefix enables flat flash view");
  check(d_good.reason == w11::FlatViewFallbackReason::kNone, "good segment has no fallback reason");

  bool flat_parity = true;
  for (uint32_t tok = 0U; tok < kTokens; tok += 17U) {
    const uintptr_t flat_addr = view.resolve_token_addr(tok, kPageTokens, page_bases, 64U);
    const uintptr_t expected = kBase + static_cast<uint64_t>(tok) * kStride + 64U;
    if (flat_addr != expected) {
      flat_parity = false;
    }
  }
  check(flat_parity, "flat flash addresses are bit-exact");
  check(view.flat_lookups() > 0ULL && view.paged_fallback_lookups() == 0ULL,
        "flat path used exclusively when contiguous");

  // 2. Multi-segment / fragmented prefix -> safe paged fallback.
  view.reset_counters();
  const std::array<w11::PrefixSegmentSpan, 2> frag_segs = {{
      {kBase, 512ULL * kStride, 0U, 512U, kStride, true},
      {kBase + 0x2000000ULL, 512ULL * kStride, 512U, 512U, kStride, true},
  }};
  const auto d_frag = view.configure(frag_segs, kTokens, kStride, /*env_enabled=*/true);
  check(!d_frag.use_flat_flash, "multi-segment prefix falls back to paged lookup");
  check(d_frag.reason == w11::FlatViewFallbackReason::kMultiSegment,
        "multi-segment fallback reason exact");
  const uintptr_t paged_addr = view.resolve_token_addr(300U, kPageTokens, page_bases, 0U);
  check(paged_addr != 0ULL && view.paged_fallback_lookups() == 1ULL && view.flat_lookups() == 0ULL,
        "paged fallback executed cleanly");

  // 3. Non-FP16 prefix -> safe fallback.
  const std::array<w11::PrefixSegmentSpan, 1> bf16_seg = {{
      {kBase, static_cast<uint64_t>(kTokens) * kStride, 0U, kTokens, kStride, false},
  }};
  const auto d_bf16 = view.configure(bf16_seg, kTokens, kStride, /*env_enabled=*/true);
  check(!d_bf16.use_flat_flash && d_bf16.reason == w11::FlatViewFallbackReason::kNotFp16,
        "non-FP16 segment falls back safely");

  // 4. Non-contiguous token offset -> safe fallback.
  const std::array<w11::PrefixSegmentSpan, 1> gap_seg = {{
      {kBase, static_cast<uint64_t>(kTokens) * kStride, 16U, kTokens, kStride, true},
  }};
  const auto d_gap = view.configure(gap_seg, kTokens, kStride, /*env_enabled=*/true);
  check(!d_gap.use_flat_flash &&
            d_gap.reason == w11::FlatViewFallbackReason::kNonContiguousTokens,
        "non-zero token_offset falls back safely");

  // 5. Env OFF -> safe fallback.
  const auto d_off = view.configure(good_seg, kTokens, kStride, /*env_enabled=*/false);
  check(!d_off.use_flat_flash && d_off.reason == w11::FlatViewFallbackReason::kEnvDisabled,
        "env OFF disables flat flash view");
}

static void test_shared_qsa_page_lookup() {
  constexpr uintptr_t kKPool = 0x20000000ULL;
  constexpr uintptr_t kVPool = 0x40000000ULL;
  constexpr uint64_t kPageBytes = 16384ULL;
  constexpr std::size_t kNumPages = 64ULL;

  std::vector<uint32_t> page_table(kNumPages);
  std::vector<uint32_t> indices(kNumPages);
  for (std::size_t i = 0; i < kNumPages; ++i) {
    const uint32_t phys_page = static_cast<uint32_t>((i * 37ULL + 11ULL) & 0xFFFFFU);
    const uint32_t slot_id = static_cast<uint32_t>(i & 3ULL);
    page_table[i] = w11::pack_page_entry(phys_page, slot_id, w11::kPageFlagValid);
    indices[i] = static_cast<uint32_t>(i);
  }

  w11::SharedQsaPageLookup shared_lookup(kKPool, kVPool, kPageBytes);
  const auto res_on = shared_lookup.resolve_kv_blocks(page_table, indices, 128ULL, true);
  const auto stats_on = shared_lookup.stats();

  w11::SharedQsaPageLookup unshared_lookup(kKPool, kVPool, kPageBytes);
  const auto res_off = unshared_lookup.resolve_kv_blocks(page_table, indices, 128ULL, false);
  const auto stats_off = unshared_lookup.stats();

  check(res_on.size() == kNumPages && res_off.size() == kNumPages,
        "resolved all 64 logical pages");
  check(stats_on.page_table_lookups == kNumPages, "shared ON performs 1 lookup per block");
  check(stats_off.page_table_lookups == kNumPages * 2ULL,
        "unshared OFF performs 2 lookups per block");
  check(std::fabs(stats_on.lookup_reduction_factor() - 2.0) < 1e-12,
        "shared QSA lookup achieves exact 2.0x reduction");
  check(std::fabs(stats_off.lookup_reduction_factor() - 1.0) < 1e-12,
        "unshared QSA lookup reduction factor == 1.0x");

  bool addr_parity = true;
  for (std::size_t i = 0; i < kNumPages; ++i) {
    if (res_on[i].valid != res_off[i].valid ||
        res_on[i].page_id != res_off[i].page_id ||
        res_on[i].slot_id != res_off[i].slot_id ||
        res_on[i].k_phys_addr != res_off[i].k_phys_addr ||
        res_on[i].v_phys_addr != res_off[i].v_phys_addr) {
      addr_parity = false;
    }
  }
  check(addr_parity, "bit-exact K/V address parity between shared ON and unshared OFF");

  std::printf("[INFO] SharedQsaPageLookup: pages=%zu lookups_on=%llu lookups_off=%llu reduction=%.2fx\n",
              kNumPages,
              static_cast<unsigned long long>(stats_on.page_table_lookups),
              static_cast<unsigned long long>(stats_off.page_table_lookups),
              stats_on.lookup_reduction_factor());
}

int main() {
  test_invariants_and_source_audit();
  test_env_gate();
  test_packed_bitfield_and_perm_decode();
  test_dflash2_multislot_batcher_and_kv_isolation();
  test_contiguous_flat_flash_view();
  test_shared_qsa_page_lookup();

  std::printf("[SUMMARY] passed=%d failed=%d\n", g_passed, g_failed);
  return (g_failed == 0) ? 0 : 1;
}
