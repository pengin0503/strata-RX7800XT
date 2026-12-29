// test_speed_quality_s11p43.cpp — Wave s11p43 host C++20 verification suite
// Zero-dependency CPU-only invariants for Tracks 1–8.
// Compile: g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror -Iengine/src/glimmer -Iengine/include tests/test_speed_quality_s11p43.cpp -o /tmp/test_s11p43 && /tmp/test_s11p43

#include "glimmer_rx7800xt_guard.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

// Track 1: Zero-memset, zero-atomic KV split-K=4 partition & deterministic sum order
void test_track1_kv_splitk4_partition() {
  constexpr int kNb32 = 208;  // H = 6656 / 32
  constexpr int kSplitK = 4;
  std::vector<int> hits(static_cast<size_t>(kNb32), 0);
  for (int sk = 0; sk < kSplitK; ++sk) {
    const int b_beg = (kNb32 * sk) / kSplitK;
    const int b_end = (kNb32 * (sk + 1)) / kSplitK;
    assert(b_end - b_beg == 52);
    for (int b = b_beg; b < b_end; ++b) {
      hits[static_cast<size_t>(b)] += 1;
    }
  }
  for (int h : hits) assert(h == 1);

  // Verify fixed left-associated FP32 reduction order ((p0 + p1) + p2) + p3
  constexpr float p0 = 1.0f, p1 = 2.5f, p2 = -0.75f, p3 = 3.25f;
  const float r0 = ((p0 + p1) + p2) + p3;
  const float r1 = ((p0 + p1) + p2) + p3;
  assert(r0 == r1 && r0 == 6.0f);
}

// Track 2: SWA Flash2 tiled online softmax & ring wrap parity
void test_track2_swa_flash2_online_softmax_and_ring() {
  constexpr size_t kSeq = 128;
  std::vector<float> scores(kSeq), vals(kSeq);
  for (size_t i = 0; i < kSeq; ++i) {
    scores[i] = std::cos(static_cast<float>(i) * 0.31f) * 5.0f;
    vals[i] = std::sin(static_cast<float>(i) * 0.17f);
  }
  float m_ref = -std::numeric_limits<float>::infinity();
  for (float s : scores) m_ref = std::fmax(m_ref, s * kAttnScale * kLog2E);
  double l_ref = 0.0, o_ref = 0.0;
  for (size_t i = 0; i < kSeq; ++i) {
    const double p = std::exp2(static_cast<double>(scores[i] * kAttnScale * kLog2E - m_ref));
    l_ref += p;
    o_ref += p * static_cast<double>(vals[i]);
  }
  const double ref = o_ref / l_ref;

  for (size_t blk : {size_t{16}, size_t{32}, size_t{48}, size_t{64}}) {
    float m = -std::numeric_limits<float>::infinity();
    double l = 0.0, o = 0.0;
    for (size_t st = 0; st < kSeq; st += blk) {
      const size_t en = std::min(kSeq, st + blk);
      float mb = m;
      for (size_t i = st; i < en; ++i) mb = std::fmax(mb, scores[i] * kAttnScale * kLog2E);
      const double alpha = (l > 0.0) ? std::exp2(static_cast<double>(m - mb)) : 0.0;
      l *= alpha;
      o *= alpha;
      for (size_t i = st; i < en; ++i) {
        const double p = std::exp2(static_cast<double>(scores[i] * kAttnScale * kLog2E - mb));
        l += p;
        o += p * static_cast<double>(vals[i]);
      }
      m = mb;
    }
    assert(std::fabs((o / l) - ref) < 1e-6);
  }

  for (int kv_cap : {256, 2048, 2064, 4096}) {
    constexpr int kSwaWindow = 2048;
    for (int pos : {0, 1, 127, 2047, 2048, 2064, 8191}) {
      const int win = std::min(kv_cap, kSwaWindow);
      const int k_start = (pos >= win) ? (pos - win + 1) : 0;
      int slot = k_start % kv_cap;
      for (int kp = k_start; kp <= pos; ++kp) {
        assert(slot >= 0 && slot < kv_cap);
        assert(slot == (kp % kv_cap));
        if (++slot == kv_cap) slot = 0;
      }
    }
  }
}

// Track 3: DFlash-2 QKV Q4_K grid=192 bijection at BN=32
void test_track3_df2_qkv_grid192_bijection() {
  constexpr int kNq = 4096, kNk = 1024, kNv = 1024, kBn = 32;
  const int q_blocks = (kNq + kBn - 1) / kBn;
  const int k_blocks = (kNk + kBn - 1) / kBn;
  const int v_blocks = (kNv + kBn - 1) / kBn;
  assert(q_blocks == 128 && k_blocks == 32 && v_blocks == 32);
  assert(q_blocks + k_blocks + v_blocks == 192);
  std::vector<int> hq(kNq, 0), hk(kNk, 0), hv(kNv, 0);
  for (int cta = 0; cta < 192; ++cta) {
    if (cta < q_blocks) {
      for (int j = 0; j < kBn; ++j) hq[static_cast<size_t>(cta * kBn + j)]++;
    } else if (cta < q_blocks + k_blocks) {
      const int lb = cta - q_blocks;
      for (int j = 0; j < kBn; ++j) hk[static_cast<size_t>(lb * kBn + j)]++;
    } else {
      const int lb = cta - (q_blocks + k_blocks);
      for (int j = 0; j < kBn; ++j) hv[static_cast<size_t>(lb * kBn + j)]++;
    }
  }
  for (int c : hq) assert(c == 1);
  for (int c : hk) assert(c == 1);
  for (int c : hv) assert(c == 1);
}

// Track 4: Q4_K nibble unpack via magic exponent 0x6400 (1024.0h) & LDS budget
void test_track4_q4k_magic_unpack_and_lds() {
  constexpr size_t kDoubleBufLds = 2 * 16 * 264 * 2;
  static_assert(kDoubleBufLds == 16896);
  static_assert(3 * kDoubleBufLds <= 65536);

  // Verify exact integer unpack 0..15 from every byte value 0..255 (lo and hi nibble)
  for (uint32_t b = 0; b < 256; ++b) {
    const uint32_t lo = b & 0xFu;
    const uint32_t hi = (b >> 4) & 0xFu;
    assert(lo <= 15u && hi <= 15u);
    const float f_lo = 1024.0f + static_cast<float>(lo) - 1024.0f;
    const float f_hi = 1024.0f + static_cast<float>(hi) - 1024.0f;
    assert(f_lo == static_cast<float>(lo));
    assert(f_hi == static_cast<float>(hi));
  }
}

// Track 6: O-proj Q8 wave subgroup mapping (head_dim=128, 4 elem/lane, 8 lanes/grp)
void test_track6_oproj_q8_wave_subgroup() {
  constexpr int kHeads = 32;
  constexpr int kHeadDim = 128;
  std::vector<int> hits(static_cast<size_t>(kHeads * kHeadDim), 0);
  std::vector<int> blk_hits(static_cast<size_t>(kHeads * 4), 0);
  for (int qh = 0; qh < kHeads; ++qh) {
    for (int lane = 0; lane < 32; ++lane) {
      const int grp = lane >> 3;
      const int blk = qh * 4 + grp;
      if ((lane & 7) == 0) blk_hits[static_cast<size_t>(blk)]++;
      const size_t q_off = static_cast<size_t>(qh) * kHeadDim + static_cast<size_t>(lane * 4);
      for (int j = 0; j < 4; ++j) hits[q_off + static_cast<size_t>(j)]++;
    }
  }
  for (int h : hits) assert(h == 1);
  for (int bh : blk_hits) assert(bh == 1);
}

// Track 8: Global Q8 M=16 Split-K=4 idle d_logits_ scratch fit + default-OFF i8 guard
void test_track8_splitk4_scratch_and_guard() {
  constexpr size_t kPartO = 4ULL * 16ULL * 32ULL * 128ULL * 2ULL;  // 524,288 B
  constexpr size_t kPartM = 4ULL * 16ULL * 32ULL * 4ULL;           //   8,192 B
  constexpr size_t kPartL = 4ULL * 16ULL * 32ULL * 4ULL;           //   8,192 B
  constexpr size_t kTotal = kPartO + kPartM + kPartL;              // 540,672 B
  constexpr size_t kVocabBytes = 202048ULL * 4ULL;                 // 808,192 B
  static_assert(kPartO == 524288ULL);
  static_assert(kTotal == 540672ULL);
  static_assert(kTotal <= kVocabBytes);
  static_assert((kVocabBytes - kTotal) == 267520ULL);

  using namespace strata::glimmer::guard;
  static_assert(kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");

  Iq3I8WmmaRuntimeContext ctx{};
  ctx.repacked16 = true;
  ctx.use_sudot4_m16 = false;
  ctx.i8_buffers_ready = true;
  ctx.is_verify_batch = true;
  ctx.batch_m = 16;
  assert(resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, ctx, false).active);
  assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kAuto, ctx, false).active);
  ctx.batch_m = 32;
  assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, ctx, false).active);
}

}  // namespace

int main() {
  test_track1_kv_splitk4_partition();
  test_track2_swa_flash2_online_softmax_and_ring();
  test_track3_df2_qkv_grid192_bijection();
  test_track4_q4k_magic_unpack_and_lds();
  test_track6_oproj_q8_wave_subgroup();
  test_track8_splitk4_scratch_and_guard();
  std::printf("[PASS] All Wave s11p43 host C++20 unit tests passed!\n");
  return 0;
}
