#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

#include "engine/src/glimmer/glimmer_vision_pipeline.hpp"
#include "engine/src/glimmer/glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"
#include "engine/src/glimmer/glimmer_prefix_radix_cache.hpp"
#include "engine/src/glimmer/glimmer_hybrid_kv_cache.hpp"
#include "engine/src/glimmer/glimmer_q8_1_quant_fast.hpp"
#include "engine/src/glimmer/glimmer_quant_dequant.hpp"
#include "engine/src/glimmer/glimmer_json_grammar_masker.hpp"
#include "engine/src/glimmer/glimmer_serve_sse_utils.hpp"
#include "engine/src/glimmer/glimmer_chat_template.hpp"
#include "engine/src/glimmer/hip/glimmer_w8_wmma_mins_32row_gfx1101.hpp"
#include "engine/src/glimmer/hip/glimmer_w11_dflash2_flat_qsa_gfx1101.hpp"
#include "engine/src/kernels/hip/rdna3_gfx1101_common.hpp"

namespace {

class MockGpuVisionBackend final : public strata::glimmer::vision_pipeline::IVisionEncoderBackend {
 public:
  strata::glimmer::vision_pipeline::VisionBackendKind kind() const noexcept override {
    return strata::glimmer::vision_pipeline::VisionBackendKind::kGpuVram;
  }
  bool encode_and_project(const strata::glimmer::vision_pipeline::PreprocessedImage&,
                          const strata::glimmer::vision::PerceptionConfig&,
                          strata::core::VisionOut&,
                          strata::glimmer::vision_pipeline::VisionDispatchStats&,
                          std::string*,
                          const std::function<bool()>&) override {
    return true;
  }
  bool is_gpu_resident() const noexcept override { return resident; }
  uint64_t resident_vram_bytes() const noexcept override { return resident ? 1664299827ULL : 0ULL; }
  bool evict_to_host_ram(std::string*) noexcept override {
    if (!resident) return false;
    resident = false;
    return true;
  }
  bool reload_to_device(std::string*) noexcept override {
    if (resident) return false;
    resident = true;
    return true;
  }
  bool resident = true;
};

static uint64_t g_demote_calls = 0;
static uint64_t g_demote_bytes = 0;
static void on_demote(uint64_t /*id*/, uint64_t bytes, void* /*ctx*/) noexcept {
  ++g_demote_calls;
  g_demote_bytes += bytes;
}

void test_vision_dynamic_offload() {
  setenv("STRATA_GLIMMER_VISION_DYNAMIC_OFFLOAD", "1", 1);
  strata::glimmer::vision_pipeline::GlimmerVisionPipeline pipe{};
  MockGpuVisionBackend gpu{};
  assert(gpu.is_gpu_resident());
  const uint64_t freed = pipe.evict_if_idle(&gpu);
  assert(freed == 1664299827ULL);
  assert(!gpu.is_gpu_resident());
  assert(pipe.is_evicted_to_ram());
  assert(pipe.dynamic_evict_count() == 1ULL);
  strata::glimmer::mem::ResidencyPlan plan{};
  plan.resolved_vision = strata::glimmer::mem::Residency::kGpuVram;
  plan.vram_margin = 4ULL * 1024ULL * 1024ULL * 1024ULL;
  strata::glimmer::guard::GlimmerMall64MiBManager mall{};
  (void)pipe.resolve_with_plan(strata::glimmer::vision::VisionMode::kGpu, plan, mall);
  assert(pipe.ensure_loaded_for_image_turn(&gpu));
  assert(gpu.is_gpu_resident());
  assert(!pipe.is_evicted_to_ram());
  assert(pipe.dynamic_reload_count() == 1ULL);
  unsetenv("STRATA_GLIMMER_VISION_DYNAMIC_OFFLOAD");
  std::cout << "[PASS] test_vision_dynamic_offload\n";
}

void test_pcache_demote_and_overflow() {
  g_demote_calls = 0;
  g_demote_bytes = 0;
  strata::glimmer::w9_sse_pcache::PromptCacheBudget4GiB cache(true, 1024ULL);
  cache.set_demote_callback(&on_demote, nullptr);
  assert(cache.park_session(1, {1, 2}, 600ULL, 0));
  assert(cache.park_session(2, {3, 4}, 600ULL, 0));
  assert(g_demote_calls == 1ULL);
  assert(g_demote_bytes == 600ULL);
  std::cout << "[PASS] test_pcache_demote_and_overflow\n";
}

void test_q8_1_scalar_outlier_and_zero_rms() {
  std::vector<float> src(32, 0.0f);
  src[0] = 1.0e20f;
  src[1] = -1.0e20f;
  std::vector<uint8_t> dst(36, 0);
  strata::glimmer::q8_fast::detail::quantize_block_q8_1_scalar(src.data(), dst.data());
  const auto* qs = reinterpret_cast<const int8_t*>(dst.data() + 4);
  assert(qs[0] == 127);
  assert(qs[1] == -127);

  std::vector<float> zeros(32, 0.0f);
  std::vector<float> ones(32, 1.0f);
  std::vector<uint8_t> out(36, 0);
  assert(strata::glimmer::q8_fast::fused_centered_rmsnorm_q8_1_fast(zeros, ones, 0.0f, out));
  uint16_t d_f16 = 0;
  std::memcpy(&d_f16, out.data(), 2);
  const float d_val = strata::glimmer::quant::fp16_to_fp32_safe(d_f16);
  assert(std::isfinite(d_val) && d_val == 0.0f);
  std::cout << "[PASS] test_q8_1_scalar_outlier_and_zero_rms\n";
}

void test_grammar_partial_logits_guard() {
  strata::glimmer::grammar::VocabBitmask202k mask{};
  mask.allow(100000U);  // Only allowed bit is outside partial logits span
  std::vector<float> partial(16, 1.0f);
  const bool applied = mask.apply_to_logits(partial);
  assert(!applied);
  for (float v : partial) {
    assert(v == 1.0f);
  }
  std::cout << "[PASS] test_grammar_partial_logits_guard\n";
}

void test_rdna3_bf16_nan_preservation() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const uint16_t b = strata::rdna3::f32_to_bf16(qnan);
  assert((b & 0x7F80u) == 0x7F80u);
  assert((b & 0x007Fu) != 0u);
  std::cout << "[PASS] test_rdna3_bf16_nan_preservation\n";
}

void test_sse_total_tokens_saturation() {
  strata::glimmer::serve_sse::StreamMetrics u{};
  u.prompt_tokens = std::numeric_limits<size_t>::max() - 2;
  u.completion_tokens = 10;
  assert(u.total_tokens() == std::numeric_limits<size_t>::max());
  std::cout << "[PASS] test_sse_total_tokens_saturation\n";
}

void test_w11_fallback_stride_preserved() {
  strata::glimmer::w11_dflash2_flat_qsa::ContiguousFlatFlashView view{};
  const auto dec = view.configure({}, 128U, 512U, false);
  assert(!dec.use_flat_flash);
  assert(dec.stride_bytes == 512U);
  std::cout << "[PASS] test_w11_fallback_stride_preserved\n";
}

void test_quant_dequant_subnormal() {
  const float min_sub = strata::glimmer::quant::fp16_to_fp32_safe(0x0001u);
  assert(min_sub == std::ldexp(1.0f, -24));
  const float neg_sub = strata::glimmer::quant::fp16_to_fp32_safe(0x8001u);
  assert(neg_sub == -std::ldexp(1.0f, -24));
  std::cout << "[PASS] test_quant_dequant_subnormal\n";
}

}  // namespace

int main() {
  test_vision_dynamic_offload();
  test_pcache_demote_and_overflow();
  test_q8_1_scalar_outlier_and_zero_rms();
  test_grammar_partial_logits_guard();
  test_rdna3_bf16_nan_preservation();
  test_sse_total_tokens_saturation();
  test_w11_fallback_stride_preserved();
  test_quant_dequant_subnormal();
  std::cout << "All Wave s11p39 tests PASSED (8/8).\n";
  return 0;
}
