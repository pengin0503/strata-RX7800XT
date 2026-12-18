// C++20 host verification tests for:
//   1. nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip (vllm#75390 4-stage GDP WMMA chunked prefill)
//   2. nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip:
//      - vllm#59628 + #61774: non-Po2 head layout (512+64=576 & 256) split-K decode past 512 tokens
//      - vllm#75400: 1M-context int64_t FP8 indexer row offset non-overflow + non-donating RMSNorm
//      - vllm#69176: stride1==1 vs stride1==2 top-k parity on width >= 200,000 (k=512, 1024, 2048)

#include "hip/nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip"
#include "hip/nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace strata::nemochonk::hip;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return (static_cast<float>(x & 0xffffu) / 32767.5f) - 1.0f;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return 1.0e9f;
  }
  float m = 0.0f;
  for (size_t i = 0u; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

// Reference sequential GDN/GDP recurrence for varlen packed sequences.
void gdp_sequential_reference(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    const float* initial_state,
    float* o_out,
    float* final_state_out,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    float q_scale) {
  const float scale = (q_scale > 0.0f) ? q_scale : (1.0f / std::sqrt(static_cast<float>(k_dim)));
  const size_t kv_elems = static_cast<size_t>(k_dim) * static_cast<size_t>(v_dim);
  std::vector<float> h_state(kv_elems, 0.0f);
  std::vector<float> v_hat(static_cast<size_t>(v_dim), 0.0f);

  for (int32_t s = 0; s < num_seqs; ++s) {
    const int64_t t_start = static_cast<int64_t>(cu_seqlens[s]);
    const int64_t t_end = static_cast<int64_t>(cu_seqlens[s + 1]);
    for (int32_t h = 0; h < num_heads; ++h) {
      const int64_t st_base = gdp_chunk_state_offset_i64(s, h, num_heads, k_dim, v_dim);
      if (initial_state != nullptr) {
        std::memcpy(h_state.data(), initial_state + st_base, kv_elems * sizeof(float));
      } else {
        std::fill(h_state.begin(), h_state.end(), 0.0f);
      }

      for (int64_t t = t_start; t < t_end; ++t) {
        const int64_t s_off = gdp_token_head_scalar_offset_i64(t, h, num_heads);
        const int64_t qk_off = gdp_token_head_offset_i64(t, h, num_heads, k_dim);
        const int64_t vo_off = gdp_token_head_offset_i64(t, h, num_heads, v_dim);
        const float alpha = std::exp(g_in[s_off]);
        const float beta = beta_in[s_off];

        // 1. Decay state
        for (size_t idx = 0u; idx < kv_elems; ++idx) {
          h_state[idx] *= alpha;
        }
        // 2. Delta update: v_hat = H^T k, delta = beta * (v - v_hat), H += k * delta^T
        for (int32_t dv = 0; dv < v_dim; ++dv) {
          float acc = 0.0f;
          for (int32_t d = 0; d < k_dim; ++d) {
            acc = std::fma(
                h_state[static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)],
                k_in[qk_off + d], acc);
          }
          v_hat[static_cast<size_t>(dv)] = acc;
        }
        for (int32_t d = 0; d < k_dim; ++d) {
          const float kd = k_in[qk_off + d];
          for (int32_t dv = 0; dv < v_dim; ++dv) {
            const float delta = beta * (v_in[vo_off + dv] - v_hat[static_cast<size_t>(dv)]);
            h_state[static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)] =
                std::fma(kd, delta,
                         h_state[static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)]);
          }
        }
        // 3. Output: o = scale * (H^T q)
        for (int32_t dv = 0; dv < v_dim; ++dv) {
          float acc = 0.0f;
          for (int32_t d = 0; d < k_dim; ++d) {
            acc = std::fma(
                h_state[static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)],
                q_in[qk_off + d], acc);
          }
          o_out[vo_off + dv] = scale * acc;
        }
      }

      if (final_state_out != nullptr) {
        std::memcpy(final_state_out + st_base, h_state.data(), kv_elems * sizeof(float));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Test 1: 4-Stage GDP Chunked Prefill vs Sequential Recurrence (Varlen + K=V=128 & V=64)
// ---------------------------------------------------------------------------
void test_gdp_4stage_chunk_prefill_parity() {
  // Check LDS budget and runtime flag parsing (no cached env lookups, uses std::strtol)
  const GdpWmmaLdsBudget lds_wmma = compute_gdp_wmma_lds_budget(64, 128, 128, false);
  const GdpWmmaLdsBudget lds_scalar = compute_gdp_wmma_lds_budget(64, 128, 128, true);
  check(lds_wmma.fits_gfx1101_64kib, "GDP WMMA LDS fits <= 64 KiB on gfx1101");
  check(lds_wmma.within_32kib_sweetspot, "GDP WMMA LDS fits within 32 KiB sweetspot");
  check(lds_scalar.fits_gfx1101_64kib, "GDP scalar fallback LDS fits <= 64 KiB on gfx1101");

  check(parse_gdp_force_scalar_str("1", false) == true, "parse_gdp_force_scalar_str('1') == true");
  check(parse_gdp_force_scalar_str("0", true) == false, "parse_gdp_force_scalar_str('0') == false");
  check(parse_gdp_force_scalar_str("true", false) == true, "parse_gdp_force_scalar_str('true') == true");
  check(parse_gdp_force_scalar_str("invalid", false) == false, "parse_gdp_force_scalar_str fallback");

  // Verify 1M-context int64_t offset arithmetic (no 32-bit overflow)
  const int64_t off_1m = gdp_token_head_offset_i64(1048576, 23, 24, 128);
  const int64_t expected_1m = (1048576LL * 24LL + 23LL) * 128LL;
  check(off_1m == expected_1m && off_1m > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "gdp_token_head_offset_i64 handles 1M-context offsets > INT32_MAX without overflow");

  // Varlen packed batch: 3 sequences with multi-chunk + partial-tail lengths (73, 135, 19)
  const int32_t cu_seqlens[4] = {0, 73, 208, 227};
  const int32_t num_seqs = 3;
  const int32_t total_tokens = cu_seqlens[num_seqs];
  const int32_t num_heads = 2;

  for (int32_t v_dim : {128, 64}) {
    const int32_t k_dim = 128;
    const size_t total_tok_h = static_cast<size_t>(total_tokens) * static_cast<size_t>(num_heads);
    std::vector<float> q(total_tok_h * static_cast<size_t>(k_dim));
    std::vector<float> k(total_tok_h * static_cast<size_t>(k_dim));
    std::vector<float> v(total_tok_h * static_cast<size_t>(v_dim));
    std::vector<float> g(total_tok_h);
    std::vector<float> beta(total_tok_h);
    std::vector<float> init_state(
        static_cast<size_t>(num_seqs) * static_cast<size_t>(num_heads) *
        static_cast<size_t>(k_dim) * static_cast<size_t>(v_dim));

    // Use well-conditioned unit-norm-scaled keys (like post-L2-norm GDP) so (I + M) is well-conditioned.
    const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(k_dim));
    for (size_t i = 0u; i < q.size(); ++i) {
      q[i] = 0.5f * inv_sqrt_k * det_val(1000u + static_cast<uint32_t>(i));
      k[i] = 0.5f * inv_sqrt_k * det_val(50000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < v.size(); ++i) {
      v[i] = 0.4f * det_val(90000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < total_tok_h; ++i) {
      // Negative log-decay in [-0.15, -0.01], beta in [0.05, 0.35]
      g[i] = -0.08f - 0.07f * det_val(120000u + static_cast<uint32_t>(i));
      beta[i] = 0.20f + 0.15f * det_val(130000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < init_state.size(); ++i) {
      init_state[i] = 0.05f * det_val(140000u + static_cast<uint32_t>(i));
    }

    std::vector<float> o_ref(v.size(), 0.0f);
    std::vector<float> final_ref(init_state.size(), 0.0f);
    gdp_sequential_reference(
        q.data(), k.data(), v.data(), g.data(), beta.data(),
        cu_seqlens, num_seqs, init_state.data(),
        o_ref.data(), final_ref.data(),
        num_heads, k_dim, v_dim, 0.0f);

    // 1a. Scalar F32 fallback mode (force_scalar = true) + checkpoint output
    {
      GdpChunkPrefillConfig cfg{};
      cfg.num_heads = num_heads;
      cfg.k_dim = k_dim;
      cfg.v_dim = v_dim;
      cfg.chunk_size = 64;
      cfg.force_scalar = true;
      cfg.checkpoint_interval = 1;

      std::vector<float> o_chunk(v.size(), 0.0f);
      std::vector<float> final_chunk(init_state.size(), 0.0f);
      std::vector<float> checkpoints;
      const bool ok = gdp_chunk_prefill_4stage_host(
          q.data(), k.data(), v.data(), g.data(), beta.data(),
          cu_seqlens, num_seqs, init_state.data(),
          o_chunk.data(), final_chunk.data(), &checkpoints, cfg);
      check(ok, "gdp_chunk_prefill_4stage_host (scalar F32) succeeded");
      const float o_err = max_abs_diff(o_chunk, o_ref);
      const float h_err = max_abs_diff(final_chunk, final_ref);
      check(o_err < 1.0e-4f, "GDP 4-stage scalar F32 output matches sequential recurrence (< 1e-4)");
      check(h_err < 1.0e-4f, "GDP 4-stage scalar F32 final state matches sequential recurrence (< 1e-4)");

      // Total chunks across seq lengths (73->2, 135->3, 19->1) = 6 chunks * 2 heads = 12 checkpoints
      const size_t expected_ckpt_elems =
          12u * static_cast<size_t>(k_dim) * static_cast<size_t>(v_dim);
      check(checkpoints.size() == expected_ckpt_elems,
            "GDP prefill checkpoint_h_out captured all chunk checkpoints");
    }

    // 1b. WMMA FP16 mode (force_scalar = false, FP16 input + F32 accumulation)
    {
      GdpChunkPrefillConfig cfg{};
      cfg.num_heads = num_heads;
      cfg.k_dim = k_dim;
      cfg.v_dim = v_dim;
      cfg.chunk_size = 64;
      cfg.force_scalar = false;
      cfg.wmma_dtype = GdpWmmaInputDtype::FP16;

      std::vector<float> o_wmma(v.size(), 0.0f);
      std::vector<float> final_wmma(init_state.size(), 0.0f);
      const bool ok = gdp_chunk_prefill_4stage_host(
          q.data(), k.data(), v.data(), g.data(), beta.data(),
          cu_seqlens, num_seqs, init_state.data(),
          o_wmma.data(), final_wmma.data(), nullptr, cfg);
      check(ok, "gdp_chunk_prefill_4stage_host (WMMA FP16) succeeded");
      check(max_abs_diff(o_wmma, o_ref) < 2.0e-3f,
            "GDP 4-stage WMMA FP16 output matches sequential recurrence (< 2e-3)");
      check(max_abs_diff(final_wmma, final_ref) < 2.0e-3f,
            "GDP 4-stage WMMA FP16 final state matches sequential recurrence (< 2e-3)");
    }

    // 1c. WMMA BF16 mode (force_scalar = false, BF16 input + F32 accumulation)
    {
      GdpChunkPrefillConfig cfg{};
      cfg.num_heads = num_heads;
      cfg.k_dim = k_dim;
      cfg.v_dim = v_dim;
      cfg.chunk_size = 64;
      cfg.force_scalar = false;
      cfg.wmma_dtype = GdpWmmaInputDtype::BF16;

      std::vector<float> o_bf16(v.size(), 0.0f);
      std::vector<float> final_bf16(init_state.size(), 0.0f);
      const bool ok = gdp_chunk_prefill_4stage_host(
          q.data(), k.data(), v.data(), g.data(), beta.data(),
          cu_seqlens, num_seqs, init_state.data(),
          o_bf16.data(), final_bf16.data(), nullptr, cfg);
      check(ok, "gdp_chunk_prefill_4stage_host (WMMA BF16) succeeded");
      check(max_abs_diff(o_bf16, o_ref) < 1.5e-2f,
            "GDP 4-stage WMMA BF16 output matches sequential recurrence (< 1.5e-2)");
      check(max_abs_diff(final_bf16, final_ref) < 1.5e-2f,
            "GDP 4-stage WMMA BF16 final state matches sequential recurrence (< 1.5e-2)");
    }
  }
}

// ---------------------------------------------------------------------------
// Test 2: vllm#59628 + #61774 Non-Po2 Head Layout Split-K Decode Past 512 Tokens
// ---------------------------------------------------------------------------
void test_gfx11_splitk_decode_non_po2_past_512() {
  struct Case {
    int32_t head_dim_qk;
    int32_t head_dim_v;
    int32_t num_selected_kv;
    int32_t num_splits;
  };
  const Case cases[3] = {
      {576, 512, 777, 7},    // DeepSeek-V3.2 / GLM-5.3 (512 + 64 = 576), non-divisible > 512
      {576, 512, 1024, 16},  // 576 head dim, 1024 selected KV tokens
      {256, 256, 2048, 8},   // NemoChonk sparse MQA (256), topk=2048
  };

  for (const Case& tc : cases) {
    DsaSplitKDecodeConfig cfg{};
    cfg.batch_size = 2;
    cfg.num_heads = 4;
    cfg.head_dim_qk = tc.head_dim_qk;
    cfg.head_dim_v = tc.head_dim_v;
    cfg.num_selected_kv = tc.num_selected_kv;
    cfg.num_splits = tc.num_splits;

    const int32_t kv_slots = tc.num_selected_kv + 64;
    std::vector<float> q(
        static_cast<size_t>(cfg.batch_size) * static_cast<size_t>(cfg.num_heads) *
        static_cast<size_t>(cfg.head_dim_qk));
    std::vector<float> k_cache(static_cast<size_t>(kv_slots) * static_cast<size_t>(cfg.head_dim_qk));
    std::vector<float> v_cache(static_cast<size_t>(kv_slots) * static_cast<size_t>(cfg.head_dim_v));
    std::vector<int32_t> topk_idx(
        static_cast<size_t>(cfg.batch_size) * static_cast<size_t>(cfg.num_selected_kv));

    for (size_t i = 0u; i < q.size(); ++i) {
      q[i] = 0.5f * det_val(200000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < k_cache.size(); ++i) {
      k_cache[i] = 0.5f * det_val(300000u + static_cast<uint32_t>(i));
    }
    for (size_t i = 0u; i < v_cache.size(); ++i) {
      v_cache[i] = det_val(400000u + static_cast<uint32_t>(i));
    }
    for (int32_t b = 0; b < cfg.batch_size; ++b) {
      for (int32_t t = 0; t < cfg.num_selected_kv; ++t) {
        topk_idx[static_cast<size_t>(b) * static_cast<size_t>(cfg.num_selected_kv) +
                 static_cast<size_t>(t)] = (t * 7 + b * 19) % kv_slots;
      }
    }

    const size_t out_elems =
        static_cast<size_t>(cfg.batch_size) * static_cast<size_t>(cfg.num_heads) *
        static_cast<size_t>(cfg.head_dim_v);
    std::vector<float> out_ref(out_elems, 0.0f);
    std::vector<float> out_splitk(out_elems, 0.0f);

    check(dsa_gfx11_single_pass_decode_ref(
              q.data(), k_cache.data(), v_cache.data(), topk_idx.data(), out_ref.data(), cfg),
          "dsa_gfx11_single_pass_decode_ref succeeded");
    check(dsa_gfx11_splitk_decode_host(
              q.data(), k_cache.data(), v_cache.data(), topk_idx.data(), out_splitk.data(), cfg),
          "dsa_gfx11_splitk_decode_host succeeded");
    check(max_abs_diff(out_splitk, out_ref) < 1.0e-5f,
          "gfx11 split-K decode matches single-pass reference past 512 tokens (< 1e-5)");
  }
}

// ---------------------------------------------------------------------------
// Test 3: vllm#75400 1M-Context int64_t Row Offset Non-Overflow
// ---------------------------------------------------------------------------
void test_1m_context_fp8_indexer_i64_offset() {
  // Exact boundary from vllm#75400: row=2048, stride=1,048,576 -> 2,147,483,648 (overflows int32_t)
  const int64_t off_2048 = dsa_fp8_indexer_row_offset_i64(2048, 1048576);
  check(off_2048 == 2147483648LL, "row=2048 * stride=1048576 == 2,147,483,648 (no int32 overflow)");
  check(off_2048 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "row=2048 * stride=1048576 strictly exceeds INT32_MAX");

  const int64_t off_4095 = dsa_fp8_indexer_row_offset_i64(4095, 1048576);
  check(off_4095 == 4293918720LL, "row=4095 * stride=1048576 == 4,293,918,720");

  // Run host FP8 indexer kernel across row_start=2048..2049 with stride=1,048,576
  const int32_t row_start = 2048;
  const int32_t num_rows = 2;
  const int32_t num_cols = 32;
  const int32_t row_stride = 1048576;
  const int32_t idx_heads = 4;
  const int32_t idx_dim = 128;

  std::vector<float> q_idx(static_cast<size_t>(num_rows * idx_heads * idx_dim));
  std::vector<float> head_w(static_cast<size_t>(num_rows * idx_heads));
  std::vector<uint8_t> k_fp8(static_cast<size_t>(num_cols * idx_dim));
  for (size_t i = 0u; i < q_idx.size(); ++i) {
    q_idx[i] = det_val(500000u + static_cast<uint32_t>(i));
  }
  for (size_t i = 0u; i < head_w.size(); ++i) {
    head_w[i] = 0.25f + 0.1f * static_cast<float>(i % 4u);
  }
  for (size_t i = 0u; i < k_fp8.size(); ++i) {
    // Valid non-NaN FP8 E4M3FN byte codes
    uint8_t code = static_cast<uint8_t>((i * 37u + 13u) & 0x7fu);
    if (code == 0x7fu) {
      code = 0x38u; // 1.0f
    }
    k_fp8[i] = code;
  }

  const int64_t win_base = dsa_fp8_indexer_row_offset_i64(row_start, row_stride);
  const int64_t win_len = static_cast<int64_t>(row_stride) + num_cols;
  std::vector<float> logits_win(static_cast<size_t>(win_len), -999.0f);
  int64_t max_off = -1;

  const bool ok = dsa_fp8_indexer_logits_i64_host(
      q_idx.data(), head_w.data(), k_fp8.data(),
      logits_win.data(), win_base, win_len,
      row_start, num_rows, num_cols, row_stride, idx_heads, idx_dim, 0.5f, &max_off);
  check(ok, "dsa_fp8_indexer_logits_i64_host succeeded at row=2048, stride=1,048,576");
  const int64_t expected_max_off = 2049LL * 1048576LL + 31LL;
  check(max_off == expected_max_off, "max computed int64_t element offset matches 2049*1048576+31");

  // Verify exact value at row 2049, col 17
  const int32_t check_local_row = 1;
  const int32_t check_col = 17;
  float expected_val = 0.0f;
  for (int32_t h = 0; h < idx_heads; ++h) {
    float dot = 0.0f;
    for (int32_t d = 0; d < idx_dim; ++d) {
      const float qv = q_idx[static_cast<size_t>((check_local_row * idx_heads + h) * idx_dim + d)];
      const float kv = dsa_safe_fp8_e4m3_to_f32(k_fp8[static_cast<size_t>(check_col * idx_dim + d)]) * 0.5f;
      dot = std::fma(qv, kv, dot);
    }
    expected_val = std::fma(
        head_w[static_cast<size_t>(check_local_row * idx_heads + h)],
        (dot > 0.0f ? dot : 0.0f), expected_val);
  }
  const int64_t rel =
      dsa_fp8_indexer_elem_offset_i64(row_start + check_local_row, row_stride, check_col) - win_base;
  check(std::fabs(logits_win[static_cast<size_t>(rel)] - expected_val) < 1.0e-5f,
        "FP8 indexer logit value at 1M-context int64_t offset matches reference");
}

// ---------------------------------------------------------------------------
// Test 4: vllm#75400 Non-Donating RMSNorm Residual Preservation (shortcut_moe_pos1)
// ---------------------------------------------------------------------------
void test_non_donating_rms_norm_residual_preservation() {
  const int32_t num_rows = 4;
  const int32_t dim = 128;
  const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(dim);

  std::vector<float> x_in(total);
  std::vector<float> residual_in(total);
  std::vector<float> weight(static_cast<size_t>(dim));
  for (size_t i = 0u; i < total; ++i) {
    x_in[i] = det_val(600000u + static_cast<uint32_t>(i));
    residual_in[i] = 1.5f * det_val(610000u + static_cast<uint32_t>(i));
  }
  for (size_t i = 0u; i < weight.size(); ++i) {
    weight[i] = 0.8f + 0.3f * det_val(620000u + static_cast<uint32_t>(i));
  }
  const std::vector<float> residual_snapshot = residual_in;

  std::vector<float> norm_out(total, 0.0f);
  std::vector<float> residual_sum_out(total, 0.0f);

  // Must REJECT donating alias (norm_out == residual_in or residual_sum_out == residual_in)
  check(!dsa_non_donating_rms_norm_host(
            x_in.data(), residual_in.data(), weight.data(),
            residual_in.data(), residual_sum_out.data(),
            num_rows, dim, 1.0e-6f, /*shortcut_moe_pos1=*/true),
        "non-donating RMSNorm rejects norm_out aliasing residual_in when shortcut_moe_pos1=true");
  check(!dsa_non_donating_rms_norm_host(
            x_in.data(), residual_in.data(), weight.data(),
            norm_out.data(), residual_in.data(),
            num_rows, dim, 1.0e-6f, /*shortcut_moe_pos1=*/true),
        "non-donating RMSNorm rejects residual_sum_out aliasing residual_in when shortcut_moe_pos1=true");

  // Valid non-donating execution
  check(dsa_non_donating_rms_norm_host(
            x_in.data(), residual_in.data(), weight.data(),
            norm_out.data(), residual_sum_out.data(),
            num_rows, dim, 1.0e-6f, /*shortcut_moe_pos1=*/true),
        "non-donating RMSNorm succeeds with separate output buffers");

  // Residual MUST be bit-for-bit untouched for Nano's latent shortcut_moe_pos1
  check(std::memcmp(residual_in.data(), residual_snapshot.data(), total * sizeof(float)) == 0,
        "residual_in is bit-for-bit untouched after non-donating RMSNorm");

  // Verify numerical accuracy of residual_sum_out and norm_out
  for (int32_t r = 0; r < num_rows; ++r) {
    float sq_sum = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
      const size_t idx = static_cast<size_t>(r * dim + i);
      const float expected_sum = x_in[idx] + residual_snapshot[idx];
      check(std::fabs(residual_sum_out[idx] - expected_sum) < 1.0e-6f,
            "residual_sum_out matches x_in + residual_in");
      sq_sum += expected_sum * expected_sum;
    }
    const float inv_rms = 1.0f / std::sqrt(sq_sum / static_cast<float>(dim) + 1.0e-6f);
    for (int32_t i = 0; i < dim; ++i) {
      const size_t idx = static_cast<size_t>(r * dim + i);
      const float expected_norm = (residual_sum_out[idx] * inv_rms) * weight[static_cast<size_t>(i)];
      check(std::fabs(norm_out[idx] - expected_norm) < 1.0e-5f,
            "norm_out matches RMSNorm(x_in + residual_in) * weight");
    }
  }
}

// ---------------------------------------------------------------------------
// Test 5: vllm#69176 stride1==1 vs stride1==2 Top-K Parity on Width >= 200,000
// ---------------------------------------------------------------------------
void test_strided_topk_per_row_decode_parity() {
  const int32_t num_rows = 2;
  const int64_t width = 262144; // NemoChonk vocab size (>= 200,000 split threshold)

  // Verify route dispatch policy
  check(select_topk_per_row_decode_route(width, 1) == TopKDecodeRoute::FastSplitContiguous,
        "stride1==1 on width>=200000 routes to FastSplitContiguous");
  check(select_topk_per_row_decode_route(width, 2) == TopKDecodeRoute::UnsplitSingleBlockStrided,
        "stride1==2 on width>=200000 routes to UnsplitSingleBlockStrided");
  check(select_topk_per_row_decode_route(100000, 1) == TopKDecodeRoute::UnsplitSingleBlockStrided,
        "stride1==1 on width<200000 routes to UnsplitSingleBlockStrided");

  // Build contiguous [num_rows, width] (stride1=1) and strided [num_rows, width] (stride1=2)
  // Fill odd interleaved slots of strided buffer with huge poison values (+1e9f) to catch
  // any rowStart double-addition or stride bug immediately.
  std::vector<float> contig(static_cast<size_t>(num_rows) * static_cast<size_t>(width));
  std::vector<float> strided(static_cast<size_t>(num_rows) * static_cast<size_t>(width) * 2u, 1.0e9f);

  for (int32_t r = 0; r < num_rows; ++r) {
    for (int64_t c = 0; c < width; ++c) {
      const float val = 10.0f * det_val(700000u + static_cast<uint32_t>(r) * 300000u +
                                        static_cast<uint32_t>(c));
      contig[static_cast<size_t>(r) * static_cast<size_t>(width) + static_cast<size_t>(c)] = val;
      strided[static_cast<size_t>(r) * static_cast<size_t>(width * 2) +
              static_cast<size_t>(c) * 2u] = val;
    }
  }

  for (int32_t k : {512, 1024, 2048}) {
    std::vector<int32_t> idx_contig(static_cast<size_t>(num_rows) * static_cast<size_t>(k), -1);
    std::vector<float> val_contig(static_cast<size_t>(num_rows) * static_cast<size_t>(k), 0.0f);
    std::vector<int32_t> idx_strided(static_cast<size_t>(num_rows) * static_cast<size_t>(k), -1);
    std::vector<float> val_strided(static_cast<size_t>(num_rows) * static_cast<size_t>(k), 0.0f);

    TopKDecodeRoute route_c = TopKDecodeRoute::UnsplitSingleBlockStrided;
    TopKDecodeRoute route_s = TopKDecodeRoute::FastSplitContiguous;

    check(top_k_per_row_decode_host(
              contig.data(), idx_contig.data(), val_contig.data(),
              num_rows, width, width, /*stride1=*/1, k, &route_c),
          "top_k_per_row_decode_host (stride1=1) succeeded");
    check(top_k_per_row_decode_host(
              strided.data(), idx_strided.data(), val_strided.data(),
              num_rows, width, width * 2, /*stride1=*/2, k, &route_s),
          "top_k_per_row_decode_host (stride1=2) succeeded");

    check(route_c == TopKDecodeRoute::FastSplitContiguous,
          "stride1=1 actually used FastSplitContiguous");
    check(route_s == TopKDecodeRoute::UnsplitSingleBlockStrided,
          "stride1=2 actually used UnsplitSingleBlockStrided");

    bool exact_match = true;
    bool no_poison = true;
    for (size_t i = 0u; i < idx_contig.size(); ++i) {
      if (idx_contig[i] != idx_strided[i] || val_contig[i] != val_strided[i]) {
        exact_match = false;
        break;
      }
      if (val_strided[i] > 1.0e5f) {
        no_poison = false;
        break;
      }
    }
    check(exact_match, "stride1==1 and stride1==2 produce bit-identical top-k indices and values");
    check(no_poison, "stride1==2 never reads interleaved poison slots (zero rowStart double-add)");
  }
}

} // namespace

int main() {
  test_gdp_4stage_chunk_prefill_parity();
  test_gfx11_splitk_decode_non_po2_past_512();
  test_1m_context_fp8_indexer_i64_offset();
  test_non_donating_rms_norm_residual_preservation();
  test_strided_topk_per_row_decode_parity();

  if (g_failures > 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return 1;
  }
  std::printf("[PASS] All GDP WMMA chunked prefill & gfx11 split-K / top-k safe tests passed.\n");
  return 0;
}
