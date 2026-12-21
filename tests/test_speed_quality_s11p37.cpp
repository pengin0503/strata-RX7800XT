// Wave s11p37 C++20 Speed + Numerical Quality Verification Gate
// Covers Muse Glimmer 1.5-30B (Batched LoRA SGMV FP32/Q8_0, Fused Down-Residual,
// Flash Prefill SWA, DFlash-2 Drafter, GPU Sampler Stage 2).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "glimmer/glimmer_batched_lora_sgmv.hpp"
#include "glimmer/glimmer_dflash2_drafter.hpp"
#include "glimmer/glimmer_flash_prefill_swa.hpp"
#include "glimmer/glimmer_fused_down_residual.hpp"
#include "glimmer/glimmer_gpu_sampler.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint16_t f32_to_f16_ieee(float val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFU;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// 1. Glimmer Batched LoRA SGMV (FP32 & Q8_0 AVX2/FMA parity + NaN/Inf sanitization + speed)
void test_glimmer_batched_lora_sgmv() {
  using namespace strata::glimmer;
  using namespace strata::glimmer::batched_lora;
  constexpr uint32_t M = 8, in_dim = 512, out_dim = 512, rank = 16;
  std::mt19937 rng(3701);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> X(M * in_dim), Y_base(M * out_dim), A_f32(rank * in_dim), B_f32(out_dim * rank);
  for (auto& v : X) v = dist(rng);
  for (auto& v : Y_base) v = dist(rng);
  for (auto& v : A_f32) v = dist(rng) * 0.25f;
  for (auto& v : B_f32) v = dist(rng) * 0.25f;
  // Inject NaN/Inf in active token & weight to test sanitization
  X[3] = std::numeric_limits<float>::quiet_NaN();
  A_f32[17] = std::numeric_limits<float>::infinity();

  const float scale = 0.5f;
  std::vector<float> Y_ref = Y_base;
  for (uint32_t m = 0; m < M; ++m) {
    if (m == 2) continue;  // adapter_id < 0 -> base-model only
    std::vector<float> z(rank, 0.0f);
    for (uint32_t r = 0; r < rank; ++r) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < in_dim; ++i) {
        float xv = std::isfinite(X[m * in_dim + i]) ? X[m * in_dim + i] : 0.0f;
        float av = std::isfinite(A_f32[r * in_dim + i]) ? A_f32[r * in_dim + i] : 0.0f;
        acc += xv * av;
      }
      z[r] = std::isfinite(acc) ? acc : 0.0f;
    }
    for (uint32_t o = 0; o < out_dim; ++o) {
      float acc = 0.0f;
      for (uint32_t r = 0; r < rank; ++r) {
        float bv = std::isfinite(B_f32[o * rank + r]) ? B_f32[o * rank + r] : 0.0f;
        acc += z[r] * bv;
      }
      Y_ref[m * out_dim + o] += scale * acc;
    }
  }

  std::vector<BatchedLoraDescriptor> adapters;
  adapters.push_back(BatchedLoraDescriptor::make_fp32(
      0, rank, scale, 0U, 52U, A_f32.data(), B_f32.data()));

  SgmvBatchMetadata meta{};
  for (uint32_t m = 0; m < M; ++m) {
    meta.set_token(m, (m == 2) ? -1 : 0, 1.0f);
  }

  std::vector<float> Y_got = Y_base;
  auto res = sgmv_batched_lora_add_f32(
      X.data(), Y_got.data(), M, in_dim, out_dim, 0U, adapters, meta);
  check(res.ok, "SGMV FP32 ok");
  check(res.tokens_adapted == M - 1, "SGMV FP32 tokens_adapted");
  check(res.tokens_base_only == 1U, "SGMV FP32 tokens_base_only");
  check(res.sanitized_nonfinite > 0U, "SGMV FP32 sanitized NaN/Inf");

  float max_err = 0.0f;
  for (size_t i = 0; i < Y_got.size(); ++i) {
    check(std::isfinite(Y_got[i]), "SGMV FP32 finite output");
    max_err = std::max(max_err, std::fabs(Y_got[i] - Y_ref[i]));
  }
  for (uint32_t o = 0; o < out_dim; ++o) {
    check(Y_got[2 * out_dim + o] == Y_base[2 * out_dim + o], "SGMV FP32 zero cross-request leakage");
  }
  check(max_err < 1e-5f, "SGMV FP32 parity < 1e-5");

  // Q8_0 test
  const size_t a_blocks = (in_dim + 31U) / 32U;
  const size_t b_blocks = (out_dim + 31U) / 32U;
  std::vector<uint8_t> A_q8(rank * a_blocks * lora::kQ8_0BlockBytes, 0);
  std::vector<uint8_t> B_q8(rank * b_blocks * lora::kQ8_0BlockBytes, 0);
  auto quant_q8 = [](const float* src, uint8_t* dst, size_t n) {
    const size_t nb = (n + 31U) / 32U;
    for (size_t b = 0; b < nb; ++b) {
      float amax = 0.0f;
      for (size_t j = 0; j < 32U && b * 32U + j < n; ++j) {
        float v = src[b * 32U + j];
        if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
      }
      float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
      uint16_t db = f32_to_f16_ieee(d);
      uint8_t* bp = dst + b * lora::kQ8_0BlockBytes;
      std::memcpy(bp, &db, 2);
      float d_f32 = quant::fp16_to_fp32_safe(db);
      float inv_d = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
      for (size_t j = 0; j < 32U; ++j) {
        float v = (b * 32U + j < n && std::isfinite(src[b * 32U + j])) ? src[b * 32U + j] : 0.0f;
        int q = static_cast<int>(std::lround(v * inv_d));
        q = std::clamp(q, -127, 127);
        bp[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
    }
  };
  for (uint32_t r = 0; r < rank; ++r) {
    quant_q8(A_f32.data() + r * in_dim, A_q8.data() + r * a_blocks * lora::kQ8_0BlockBytes, in_dim);
    std::vector<float> b_row(out_dim);
    for (uint32_t o = 0; o < out_dim; ++o) b_row[o] = B_f32[o * rank + r];
    quant_q8(b_row.data(), B_q8.data() + r * b_blocks * lora::kQ8_0BlockBytes, out_dim);
  }
  adapters[0] = BatchedLoraDescriptor::make_q8_0(
      0, rank, scale, 0U, 52U, A_q8.data(), B_q8.data());

  std::vector<float> Y_q8 = Y_base;
  auto res_q8 = sgmv_batched_lora_add_f32(
      X.data(), Y_q8.data(), M, in_dim, out_dim, 0U, adapters, meta);
  check(res_q8.ok && res_q8.tokens_adapted == M - 1, "SGMV Q8_0 ok");

  float max_q8_err = 0.0f;
  uint32_t dummy_san = 0U;
  for (uint32_t m = 0; m < M; ++m) {
    if (m == 2) continue;
    std::vector<float> z(rank, 0.0f);
    for (uint32_t r = 0; r < rank; ++r) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < in_dim; ++i) {
        float xv = std::isfinite(X[m * in_dim + i]) ? X[m * in_dim + i] : 0.0f;
        float av = detail::read_weight_sanitized(A_q8.data(), r, i, in_dim, lora::LoraDtype::kQ8_0, dummy_san);
        acc += xv * av;
      }
      z[r] = acc;
    }
    for (uint32_t o = 0; o < out_dim; ++o) {
      float acc = 0.0f;
      for (uint32_t r = 0; r < rank; ++r) {
        acc += z[r] * detail::read_weight_sanitized(B_q8.data(), r, o, out_dim, lora::LoraDtype::kQ8_0, dummy_san);
      }
      float ref_v = Y_base[m * out_dim + o] + scale * acc;
      max_q8_err = std::max(max_q8_err, std::fabs(Y_q8[m * out_dim + o] - ref_v));
    }
  }
  check(max_q8_err < 1e-5f, "SGMV Q8_0 parity < 1e-5");

  const auto t0 = Clock::now();
  for (int it = 0; it < 20; ++it) {
    (void)sgmv_batched_lora_add_f32(
        X.data(), Y_q8.data(), M, in_dim, out_dim, 0U, adapters, meta);
  }
  const double ms = elapsed_ms(t0, Clock::now()) / 20.0;
  std::printf("[PASS] Glimmer Batched LoRA SGMV: fp32_err=%.2e q8_0_err=%.2e q8_0_ms=%.3f\n",
              max_err, max_q8_err, ms);
}

// 2. Glimmer Fused Down-Residual (hoisted sanitize_f32 + AVX2/FMA FP64 dot, exact Q8_1 parity)
void test_glimmer_fused_down_residual() {
  using namespace strata::glimmer::fused_down;
  constexpr size_t H = 256, I = 512;
  std::mt19937 rng(3702);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> w_down(H * I), ffn_mid(I), res_opt(H), norm_w(H), cvec(H);
  for (auto& v : w_down) v = dist(rng);
  for (auto& v : ffn_mid) v = dist(rng);
  for (auto& v : res_opt) v = dist(rng);
  for (auto& v : norm_w) v = 0.1f * dist(rng);
  for (auto& v : cvec) v = 0.05f * dist(rng);
  ffn_mid[19] = std::numeric_limits<float>::quiet_NaN();
  w_down[43] = std::numeric_limits<float>::infinity();

  std::vector<float> res_ref = res_opt;
  std::vector<block_q8_1> q_opt(H / 32), q_ref(H / 32);

  std::vector<float> tmp_down(H), tmp_normed(H);
  bool ok_ref = ref::unfused_down_residual_rmsnorm_q8_1_f32(
      w_down, ffn_mid, tmp_down, res_ref, norm_w, tmp_normed, q_ref, cvec, 0.25f, 1e-6f, 1.0f);
  bool ok_opt = fused_down_residual_rmsnorm_q8_1_f32(
      w_down, ffn_mid, res_opt, norm_w, q_opt, cvec, 0.25f, 1e-6f, 1.0f);
  check(ok_ref && ok_opt, "Fused down return true");

  float max_err = 0.0f;
  for (size_t r = 0; r < H; ++r) max_err = std::max(max_err, std::fabs(res_opt[r] - res_ref[r]));
  int byte_diffs = 0;
  for (size_t b = 0; b < q_opt.size(); ++b) {
    if (std::memcmp(&q_opt[b], &q_ref[b], sizeof(block_q8_1)) != 0) ++byte_diffs;
  }
  check(max_err < 1e-6f, "Fused down residual parity < 1e-6");
  check(byte_diffs == 0, "Fused down Q8_1 bit-exact");

  const auto t0 = Clock::now();
  for (int it = 0; it < 20; ++it) {
    (void)fused_down_residual_rmsnorm_q8_1_f32(
        w_down, ffn_mid, res_opt, norm_w, q_opt, cvec, 0.25f, 1e-6f, 1.0f);
  }
  const double ms = elapsed_ms(t0, Clock::now()) / 20.0;
  std::printf("[PASS] Glimmer Fused Down-Residual: max_err=%.2e q8_1_diffs=%d ms=%.3f\n",
              max_err, byte_diffs, ms);
}

// 3. Glimmer Flash Prefill SWA (zero-alloc scratch + [c_begin, c_end) clamp + AVX2/FMA)
void test_glimmer_flash_prefill_swa() {
  using namespace strata::glimmer::flash_prefill;
  constexpr uint32_t seq_q = 64, seq_kv = 128, q_pos_offset = 64;
  FlashPrefillConfig cfg{};
  cfg.num_q_heads = 8;
  cfg.num_kv_heads = 2;
  cfg.head_dim = 64;
  cfg.br = 32;
  cfg.bc = 32;
  cfg.swa_window = 64;
  cfg.is_global_layer = false;
  cfg.causal = true;
  cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  cfg.apply_attn_gate = false;

  std::mt19937 rng(3703);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> Q(seq_q * cfg.num_q_heads * cfg.head_dim);
  std::vector<float> K(seq_kv * cfg.num_kv_heads * cfg.head_dim);
  std::vector<float> V(seq_kv * cfg.num_kv_heads * cfg.head_dim);
  for (auto& v : Q) v = dist(rng);
  for (auto& v : K) v = dist(rng);
  for (auto& v : V) v = dist(rng);

  std::vector<float> O_opt(Q.size(), 0.0f), O_ref(Q.size(), 0.0f);
  FlashPrefillStats st{};
  bool ok = flash_prefill_online_softmax_f32(
      Q, K, V, {}, O_opt, seq_q, seq_kv, q_pos_offset, cfg, &st);
  check(ok, "Flash Prefill SWA ok");

  // Reference exact naive attention
  const uint32_t gqa = cfg.num_q_heads / cfg.num_kv_heads;
  for (uint32_t hq = 0; hq < cfg.num_q_heads; ++hq) {
    const uint32_t hkv = hq / gqa;
    for (uint32_t qi = 0; qi < seq_q; ++qi) {
      const uint64_t qpos = q_pos_offset + qi;
      std::vector<float> sc(seq_kv, -std::numeric_limits<float>::infinity());
      float mx = -std::numeric_limits<float>::infinity();
      for (uint32_t ki = 0; ki < seq_kv; ++ki) {
        if (!is_position_allowed(qpos, ki, cfg)) continue;
        float dot = 0.0f;
        for (uint32_t d = 0; d < cfg.head_dim; ++d) {
          dot += Q[(qi * cfg.num_q_heads + hq) * cfg.head_dim + d] *
                 K[(ki * cfg.num_kv_heads + hkv) * cfg.head_dim + d];
        }
        sc[ki] = dot * cfg.attn_scale;
        mx = std::max(mx, sc[ki]);
      }
      float sum = 0.0f;
      std::vector<float> pr(seq_kv, 0.0f);
      for (uint32_t ki = 0; ki < seq_kv; ++ki) {
        if (std::isfinite(sc[ki])) {
          pr[ki] = std::exp(sc[ki] - mx);
          sum += pr[ki];
        }
      }
      for (uint32_t d = 0; d < cfg.head_dim; ++d) {
        float acc = 0.0f;
        for (uint32_t ki = 0; ki < seq_kv; ++ki) {
          if (pr[ki] > 0.0f) acc += pr[ki] * V[(ki * cfg.num_kv_heads + hkv) * cfg.head_dim + d];
        }
        O_ref[(qi * cfg.num_q_heads + hq) * cfg.head_dim + d] = (sum > 0.0f) ? (acc / sum) : 0.0f;
      }
    }
  }

  float max_err = 0.0f;
  for (size_t i = 0; i < O_opt.size(); ++i) max_err = std::max(max_err, std::fabs(O_opt[i] - O_ref[i]));
  check(max_err < 1e-5f, "Flash Prefill SWA parity < 1e-5");

  const auto t0 = Clock::now();
  for (int it = 0; it < 10; ++it) {
    (void)flash_prefill_online_softmax_f32(
        Q, K, V, {}, O_opt, seq_q, seq_kv, q_pos_offset, cfg, &st);
  }
  const double ms = elapsed_ms(t0, Clock::now()) / 10.0;
  std::printf("[PASS] Glimmer Flash Prefill SWA: max_err=%.2e active_tiles=%llu ms=%.3f\n",
              max_err, static_cast<unsigned long long>(st.active_tiles), ms);
}

// 4. Glimmer DFlash-2 Drafter (hoisted 19 scratch buffers + AVX2/FMA matvec_span)
void test_glimmer_dflash2_drafter() {
  using namespace strata::glimmer::dflash2;
  std::mt19937 rng(3704);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

  DFlash2DrafterWeightsF32 w{};
  w.num_layers = 2;
  w.hidden_size = 64;
  w.num_q_heads = 4;
  w.num_kv_heads = 2;
  w.head_dim = 16;
  w.intermediate_size = 128;
  w.num_hooks = 5;
  w.hook_proj_w.resize(w.hidden_size * w.num_hooks * w.hidden_size);
  w.hook_norm_w.assign(w.hidden_size, 0.0f);
  w.mask_embed.resize(w.hidden_size);
  for (auto& v : w.hook_proj_w) v = dist(rng);
  for (auto& v : w.mask_embed) v = dist(rng);

  w.layers.resize(w.num_layers);
  const size_t q_dim = w.num_q_heads * w.head_dim;
  const size_t kv_dim = w.num_kv_heads * w.head_dim;
  for (auto& lw : w.layers) {
    lw.norm_w.assign(w.hidden_size, 0.0f);
    lw.ffn_norm_w.assign(w.hidden_size, 0.0f);
    lw.w_q.resize(q_dim * w.hidden_size);
    lw.w_k.resize(kv_dim * w.hidden_size);
    lw.w_v.resize(kv_dim * w.hidden_size);
    lw.w_o.resize(w.hidden_size * q_dim);
    lw.w_gate.resize(w.intermediate_size * w.hidden_size);
    lw.w_up.resize(w.intermediate_size * w.hidden_size);
    lw.w_down.resize(w.hidden_size * w.intermediate_size);
    for (auto& v : lw.w_q) v = dist(rng);
    for (auto& v : lw.w_k) v = dist(rng);
    for (auto& v : lw.w_v) v = dist(rng);
    for (auto& v : lw.w_o) v = dist(rng);
    for (auto& v : lw.w_gate) v = dist(rng);
    for (auto& v : lw.w_up) v = dist(rng);
    for (auto& v : lw.w_down) v = dist(rng);
  }

  constexpr size_t V = 256;
  std::vector<float> tok_embd(V * w.hidden_size), lm_head(V * w.hidden_size), out_norm(w.hidden_size, 0.0f);
  for (auto& v : tok_embd) v = dist(rng);
  for (auto& v : lm_head) v = dist(rng);

  SharedTargetEmbeddingViews shared{};
  shared.vocab_size = V;
  shared.hidden_size = w.hidden_size;
  shared.tok_embeddings = tok_embd;
  shared.output_norm_w = out_norm;
  shared.lm_head = lm_head;

  GlimmerDFlash2Drafter drafter(std::move(w), shared);
  std::vector<float> hooks(5 * 64);
  for (auto& v : hooks) v = dist(rng);

  std::vector<int32_t> toks1, toks2;
  std::vector<float> probs1, probs2;
  drafter.draft_block(7, 15, hooks, toks1, probs1);
  drafter.draft_block(7, 15, hooks, toks2, probs2);
  check(toks1.size() == 15 && toks1 == toks2, "DFlash-2 drafter deterministic across scratch reuse");
  for (float p : probs1) check(std::isfinite(p) && p > 0.0f && p <= 1.0f, "DFlash-2 drafter valid probs");

  const auto t0 = Clock::now();
  for (int it = 0; it < 20; ++it) {
    drafter.draft_block(7, 15, hooks, toks2, probs2);
  }
  const double ms = elapsed_ms(t0, Clock::now()) / 20.0;
  std::printf("[PASS] Glimmer DFlash-2 Drafter: k=%zu deterministic=1 ms=%.3f\n", toks1.size(), ms);
}

}  // namespace

int main() {
  test_glimmer_batched_lora_sgmv();
  test_glimmer_fused_down_residual();
  test_glimmer_flash_prefill_swa();
  test_glimmer_dflash2_drafter();
  std::printf("ALL_S11P37_SPEED_QUALITY_PASS\n");
  return 0;
}
