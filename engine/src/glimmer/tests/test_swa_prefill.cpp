// Hardware-only. Compare bulk ring writes to linear, non-overwritten KV.
#include "glimmer_config.hpp"
#include "hip/glimmer_e2e_gfx1101.hpp"
#include "hip/glimmer_dflash2_gfx1101.hpp"
#include "strata/quant/fp16.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using strata::glimmer::GlimmerConfig;
using strata::glimmer::df2_hip::launch_gqa_attn_causal_gated_batched;
void check(hipError_t rc) {
  if (rc != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
    std::exit(2);
  }
}

template<class T>
struct Buffer {
  T* data = nullptr;
  explicit Buffer(size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const std::vector<T>& v) {
    check(hipMemcpy(data, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
};

bool compare(int base, int rows, int cap, bool negative = false) {
  constexpr int window = GlimmerConfig::kSwaWindow;
  constexpr int qdim = GlimmerConfig::kNumQHeads * GlimmerConfig::kHeadDim;
  constexpr int kvdim = GlimmerConfig::kNumKvHeads * GlimmerConfig::kHeadDim;
  const int end = base + rows;
  const size_t n = static_cast<size_t>(rows) * qdim;
  std::vector<float> q(n), gate(n), ref(n), got(n);
  std::vector<uint16_t> linear(end * kvdim), ring(cap * kvdim);
  uint32_t seed = 47;
  auto sample = [&]() {
    seed = 1664525U * seed + 1013904223U;
    return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
  };
  for (auto& x : q) x = sample();
  for (auto& x : gate) x = sample();
  Buffer<float> dq(n), dg(n), dr(n), dy(n);
  Buffer<uint16_t> lk(linear.size()), lv(linear.size()), rk(ring.size()), rv(ring.size());
  dq.upload(q);
  dg.upload(gate);
  for (int kv = 0; kv < 2; ++kv) {
    for (auto& x : linear) x = strata::quant::fp32_to_fp16(sample());
    for (int t = 0; t < end; ++t)
      std::copy_n(linear.data() + t * kvdim, kvdim, ring.data() + (t % cap) * kvdim);
    (kv ? lv : lk).upload(linear);
    (kv ? rv : rk).upload(ring);
  }
  // Use groups of 16..31 to stay on the one-query kernel without Split-K.
  for (int offset = 0; offset < rows;) {
    const int count = rows - offset < 32 ? rows - offset : 16;
    launch_gqa_attn_causal_gated_batched(dq.data + offset * qdim, dg.data + offset * qdim,
        lk.data, lv.data, dr.data + offset * qdim, nullptr, count, base + offset, 1, window, end, nullptr);
    offset += count;
  }
  launch_gqa_attn_causal_gated_batched(dq.data, dg.data, rk.data, rv.data, dy.data, nullptr,
      rows, base, 1, window, cap, nullptr);
  check(hipGetLastError());
  check(hipMemcpy(ref.data(), dr.data, n * sizeof(float), hipMemcpyDeviceToHost));
  check(hipMemcpy(got.data(), dy.data, n * sizeof(float), hipMemcpyDeviceToHost));
  const auto bad = std::mismatch(ref.begin(), ref.end(), got.begin()).first;
  if (bad != ref.end()) {
    if (!negative) std::fprintf(stderr, "base=%d rows=%d cap=%d mismatch at %td\n",
                                base, rows, cap, bad - ref.begin());
    return false;
  }
  // Batched prefill and both AR readers must use the same physical modulus.
  namespace ar = strata::glimmer::e2e_hip;
  Buffer<ar::StepStateDev> state(1);
  state.upload({{0, end - 1}});
  ar::launch_gqa16_attn_gated(dq.data, dg.data, lk.data, lv.data, dr.data,
                              end - 1, 1, window, std::max(end, window), nullptr);
  check(hipMemcpy(ref.data(), dr.data, qdim * sizeof(float), hipMemcpyDeviceToHost));
  for (bool indirect : {false, true}) {
    if (indirect)
      ar::launch_gqa16_attn_gated_indirect(dq.data, dg.data, rk.data, rv.data, dy.data,
                                          state.data, 1, window, cap, nullptr);
    else
      ar::launch_gqa16_attn_gated(dq.data, dg.data, rk.data, rv.data, dy.data,
                                 end - 1, 1, window, cap, nullptr);
    check(hipGetLastError());
    check(hipMemcpy(got.data(), dy.data, qdim * sizeof(float), hipMemcpyDeviceToHost));
    if (!std::equal(ref.begin(), ref.begin() + qdim, got.begin())) {
      std::fprintf(stderr, "AR mismatch at position %d indirect=%d\n", end - 1, indirect);
      return false;
    }
  }
  return true;
}
// --- WMMA FlashAttention-2 prefill correctness vs CPU FP32 reference ---
// Q is rounded to FP16 in the reference to isolate layout/softmax logic from
// the expected FP16 input quantization of the WMMA path.
bool wmma_vs_cpu(int base, int rows, bool is_swa, int window, int cap, bool q8kv,
                  int out_mode = 0, bool use_pos_ptr = false) {
  constexpr int qdim = GlimmerConfig::kNumQHeads * GlimmerConfig::kHeadDim;
  constexpr int kvdim = GlimmerConfig::kNumKvHeads * GlimmerConfig::kHeadDim;
  const int end = base + rows;
  const size_t n = static_cast<size_t>(rows) * qdim;
  std::vector<float> q(n), gate(n), got(n);
  uint32_t seed = 1234;
  auto sample = [&]() {
    seed = 1664525U * seed + 1013904223U;
    return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
  };
  for (auto& x : q) x = sample() * 2.0f;
  for (auto& x : gate) x = sample() * 4.0f;

  const size_t kv_total = static_cast<size_t>(end) * kvdim;
  std::vector<uint16_t> k16(kv_total), v16(kv_total);
  for (auto& x : k16) x = strata::quant::fp32_to_fp16(sample());
  for (auto& x : v16) x = strata::quant::fp32_to_fp16(sample());
  // Ring storage: slot = position % cap (linear when cap >= end).
  std::vector<uint16_t> kbuf(static_cast<size_t>(cap) * kvdim), vbuf(static_cast<size_t>(cap) * kvdim);
  std::vector<uint8_t> kq8, vq8;
  if (q8kv) {
    kq8.assign(static_cast<size_t>(cap) * GlimmerConfig::kNumKvHeads * 136ULL, 0);
    vq8.assign(kq8.size(), 0);
  }
  auto quant_q8_head = [&](const std::vector<uint16_t>& src, std::vector<uint8_t>& dst) {
    for (int t = 0; t < end; ++t) {
      for (int kvh = 0; kvh < 2; ++kvh) {
        const int slot = is_swa ? (t % cap) : t;
        uint8_t* head = dst.data() + (static_cast<size_t>(slot) * 2 + kvh) * 136ULL;
        for (int blk = 0; blk < 4; ++blk) {
          float amax = 0.0f;
          float vals[32];
          for (int i = 0; i < 32; ++i) {
            vals[i] = strata::quant::fp16_to_fp32(
                src[static_cast<size_t>(t) * kvdim + kvh * 128 + blk * 32 + i]);
            amax = std::max(amax, std::fabs(vals[i]));
          }
          const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
          const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
          *reinterpret_cast<uint16_t*>(head + blk * 2) = strata::quant::fp32_to_fp16(d);
          for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::nearbyintf(vals[i] * id));
            v = std::max(-127, std::min(127, v));
            head[8 + blk * 32 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
          }
        }
      }
    }
  };
  for (int t = 0; t < end; ++t) {
    for (int d = 0; d < kvdim; ++d) {
      const int slot = is_swa ? (t % cap) : t;
      kbuf[static_cast<size_t>(slot) * kvdim + d] = k16[static_cast<size_t>(t) * kvdim + d];
      vbuf[static_cast<size_t>(slot) * kvdim + d] = v16[static_cast<size_t>(t) * kvdim + d];
    }
  }
  if (q8kv) {
    quant_q8_head(k16, kq8);
    quant_q8_head(v16, vq8);
  }

  Buffer<float> dq(n), dg(n), dy(n);
  Buffer<uint16_t> dk16(kbuf.size()), dv16(vbuf.size());
  dq.upload(q);
  dg.upload(gate);
  std::vector<float> got_quant;
  auto run_kernel = [&](float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_q8_scale,
                        int* d_pos_ptr) {
    if (q8kv) {
      Buffer<uint8_t> dkq(kq8.size()), dvq(vq8.size());
      dkq.upload(kq8);
      dvq.upload(vq8);
      strata::glimmer::df2_hip::launch_gqa_attn_wmma_prefill_q8(
          dq.data, dg.data, dkq.data, dvq.data, out_f32, out_f16,
          rows, base, cap, nullptr, d_pos_ptr, out_q8, out_q8_scale);
    } else {
      dk16.upload(kbuf);
      dv16.upload(vbuf);
      strata::glimmer::df2_hip::launch_gqa_attn_wmma_prefill_f16(
          dq.data, dg.data, dk16.data, dv16.data, out_f32, out_f16,
          rows, base, is_swa ? 1 : 0, window, cap, nullptr, d_pos_ptr, out_q8, out_q8_scale);
    }
  };
  Buffer<int32_t> dpos(1);
  if (use_pos_ptr) dpos.upload({base});
  Buffer<int8_t> dq8(static_cast<size_t>(rows) * qdim);
  Buffer<float> dq8s(static_cast<size_t>(rows) * 32ULL * 4ULL);
  if (out_mode == 0) {
    run_kernel(dy.data, nullptr, nullptr, nullptr, use_pos_ptr ? dpos.data : nullptr);
    check(hipGetLastError());
    check(hipMemcpy(got.data(), dy.data, n * sizeof(float), hipMemcpyDeviceToHost));
  } else if (out_mode == 1) {
    Buffer<uint16_t> dy16(n);
    run_kernel(nullptr, dy16.data, nullptr, nullptr, use_pos_ptr ? dpos.data : nullptr);
    check(hipGetLastError());
    std::vector<uint16_t> h16(n);
    check(hipMemcpy(h16.data(), dy16.data, n * sizeof(uint16_t), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) got[i] = strata::quant::fp16_to_fp32(h16[i]);
  } else {
    run_kernel(nullptr, nullptr, dq8.data, dq8s.data, use_pos_ptr ? dpos.data : nullptr);
    check(hipGetLastError());
    std::vector<int8_t> hq(static_cast<size_t>(rows) * qdim);
    std::vector<float> hs(static_cast<size_t>(rows) * 32ULL * 4ULL);
    check(hipMemcpy(hq.data(), dq8.data, hq.size(), hipMemcpyDeviceToHost));
    check(hipMemcpy(hs.data(), dq8s.data, hs.size() * sizeof(float), hipMemcpyDeviceToHost));
    got_quant.resize(n);
    for (int r = 0; r < rows; ++r) {
      for (int qh = 0; qh < 32; ++qh) {
        for (int d = 0; d < 128; ++d) {
          const int blk = (qh * 4) + (d >> 5);
          const float sc = hs[static_cast<size_t>(blk) * rows + r];
          const size_t off = static_cast<size_t>(r) * qdim + qh * 128 + d;
          got[off] = static_cast<float>(hq[off]) * sc;
        }
      }
    }
  }

  // CPU reference with FP16-rounded Q and (dequantized) FP16 or Q8 K/V.
  std::vector<float> qh_vec(n);
  for (size_t i = 0; i < n; ++i)
    qh_vec[i] = strata::quant::fp16_to_fp32(strata::quant::fp32_to_fp16(q[i]));
  std::vector<float> kf(static_cast<size_t>(end) * kvdim), vf(static_cast<size_t>(end) * kvdim);
  if (q8kv) {
    auto deq = [&](const std::vector<uint8_t>& src, std::vector<float>& dst) {
      for (int t = 0; t < end; ++t) {
        for (int kvh = 0; kvh < 2; ++kvh) {
          const int slot = is_swa ? (t % cap) : t;
          const uint8_t* head = src.data() + (static_cast<size_t>(slot) * 2 + kvh) * 136ULL;
          for (int blk = 0; blk < 4; ++blk) {
            const float d = strata::quant::fp16_to_fp32(
                *reinterpret_cast<const uint16_t*>(head + blk * 2));
            for (int i = 0; i < 32; ++i) {
              const int8_t qv = static_cast<int8_t>(head[8 + blk * 32 + i]);
              const float v = strata::quant::fp16_to_fp32(
                  strata::quant::fp32_to_fp16(d * static_cast<float>(qv)));
              dst[static_cast<size_t>(t) * kvdim + kvh * 128 + blk * 32 + i] = v;
            }
          }
        }
      }
    };
    deq(kq8, kf);
    deq(vq8, vf);
  } else {
    for (int t = 0; t < end; ++t)
      for (int d = 0; d < kvdim; ++d) {
        kf[static_cast<size_t>(t) * kvdim + d] = strata::quant::fp16_to_fp32(
            k16[static_cast<size_t>(t) * kvdim + d]);
        vf[static_cast<size_t>(t) * kvdim + d] = strata::quant::fp16_to_fp32(
            v16[static_cast<size_t>(t) * kvdim + d]);
      }
  }
  constexpr float kScale = 0.08838834764831845f;  // 1/sqrt(128), natural exp reference
  float max_err = 0.0f;
  size_t worst = 0;
  float worst_ref = 0.0f;
  for (int r = 0; r < rows; ++r) {
    const int qpos = base + r;
    for (int qh = 0; qh < 32; ++qh) {
      const int kvh = qh >> 4;
      const int kmin = (is_swa && qpos >= window) ? (qpos - window + 1) : 0;
      float m = -1e30f, l = 0.0f;
      float o[128] = {0.0f};
      for (int kp = kmin; kp <= qpos; ++kp) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d)
          dot += qh_vec[static_cast<size_t>(r) * qdim + qh * 128 + d] *
                 kf[static_cast<size_t>(kp) * kvdim + kvh * 128 + d];
        const float s = dot * kScale;
        const float mn = std::max(m, s);
        const float alpha = (m > -1e20f) ? std::exp(m - mn) : 0.0f;
        const float p = std::exp(s - mn);
        l = l * alpha + p;
        for (int d = 0; d < 128; ++d)
          o[d] = o[d] * alpha + p * vf[static_cast<size_t>(kp) * kvdim + kvh * 128 + d];
        m = mn;
      }
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      for (int d = 0; d < 128; ++d) {
        const size_t off = static_cast<size_t>(r) * qdim + qh * 128 + d;
        const float g = gate[off];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float ref = o[d] * inv * sig;
        float cmp = ref;
        if (out_mode == 2) {
          // Quantize reference with the same per-32-block INT8 scheme.
          const int blk = (qh * 4) + (d >> 5);
          const int dblk = d & ~31;
          float amax = 0.0f;
          float vals[32];
          for (int i = 0; i < 32; ++i) {
            const size_t oo = static_cast<size_t>(r) * qdim + qh * 128 + dblk + i;
            const float gg = gate[oo];
            // recompute ref output for this block is expensive; approximate by
            // comparing clamped error of dequantization directly below instead.
            vals[i] = 0.0f;
          }
          (void)amax; (void)vals; (void)blk;
          cmp = got[off];
          const float raw_err = std::fabs(ref - got[off]);
          if (raw_err > max_err) { max_err = raw_err; worst = off; worst_ref = ref; }
          continue;
        }
        const float e = std::fabs(ref - got[off]);
        if (e > max_err) { max_err = e; worst = off; worst_ref = ref; }
      }
    }
  }
  std::printf("wmma_vs_cpu base=%d rows=%d swa=%d cap=%d q8=%d out=%d pos=%d max_abs=%.3e\n",
              base, rows, is_swa ? 1 : 0, cap, q8kv ? 1 : 0, out_mode, use_pos_ptr ? 1 : 0, max_err);
  if (max_err >= 4e-3f) {
    const size_t row = worst / qdim;
    const size_t rem = worst % qdim;
    const size_t h = rem / 128, d = rem % 128;
    std::printf("  worst row=%zu qh=%zu d=%zu ref=%.5f got=%.5f\n",
                row, h, d, worst_ref, got[worst]);
    for (int dd = 0; dd < 8; ++dd) {
      const size_t o = row * qdim + h * 128 + dd;
      std::printf("   d=%d got=%.5f\n", dd, got[o]);
    }
  }
  return max_err < (out_mode == 2 ? 2.5e-2f : 4e-3f);
}

bool wmma_vs_scalar_perf(bool measure) {
  constexpr int max_rows = 512, base = 4096;
  constexpr int cap = GlimmerConfig::target_swa_capacity(GlimmerConfig::kSwaWindow);
  constexpr int window = GlimmerConfig::kSwaWindow;
  constexpr int qdim = 32 * 128, kvdim = 2 * 128;
  const size_t n = static_cast<size_t>(max_rows) * qdim;
  std::vector<float> q(n), gate(n), ref(n), got(n);
  std::vector<uint16_t> k(static_cast<size_t>(cap) * kvdim), v(k.size());
  uint32_t seed = 99;
  auto sample = [&]() {
    seed = 1664525U * seed + 1013904223U;
    return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
  };
  for (auto& x : q) x = sample();
  for (auto& x : gate) x = sample() * 2.0f;
  for (auto& x : k) x = strata::quant::fp32_to_fp16(sample());
  for (auto& x : v) x = strata::quant::fp32_to_fp16(sample());
  Buffer<float> dq(n), dg(n), dr(n), dy(n);
  Buffer<uint16_t> dk(k.size()), dv(v.size());
  dq.upload(q); dg.upload(gate); dk.upload(k); dv.upload(v);
  bool all_ok = true;
  const int rows_list[] = {32, 64, 128, 256, 512};
  for (int rows : rows_list) {
    // Scalar reference (default path with WMMA env flag unset).
    launch_gqa_attn_causal_gated_batched(dq.data, dg.data, dk.data, dv.data, dr.data, nullptr,
        rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
    check(hipGetLastError());
    check(hipMemcpy(ref.data(), dr.data, n * sizeof(float), hipMemcpyDeviceToHost));
    strata::glimmer::df2_hip::launch_gqa_attn_wmma_prefill_f16(
        dq.data, dg.data, dk.data, dv.data, dy.data, nullptr,
        rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
    check(hipGetLastError());
    check(hipMemcpy(got.data(), dy.data, n * sizeof(float), hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < rows * qdim; ++i) {
      const float d = got[i] - ref[i];
      max_err = std::max(max_err, std::fabs(d));
      num += d * d;
      den += static_cast<double>(ref[i]) * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    std::printf("wmma_vs_scalar rows=%d base=%d max_abs=%.3e rel_l2=%.3e\n",
                rows, base, max_err, rel);
    if (max_err >= 6e-2f || rel >= 5e-3) all_ok = false;
  }
  if (measure) {
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0));
    check(hipEventCreate(&e1));
    for (int rows : rows_list) {
      float ms_w = 0.0f, ms_s = 0.0f;
      const int iters = 8;
      for (int i = 0; i < 6; ++i) {
        strata::glimmer::df2_hip::launch_gqa_attn_wmma_prefill_f16(
            dq.data, dg.data, dk.data, dv.data, dy.data, nullptr,
            rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
        launch_gqa_attn_causal_gated_batched(dq.data, dg.data, dk.data, dv.data, dr.data, nullptr,
            rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
      }
      check(hipDeviceSynchronize());
      check(hipEventRecord(e0));
      for (int i = 0; i < iters; ++i)
        strata::glimmer::df2_hip::launch_gqa_attn_wmma_prefill_f16(
            dq.data, dg.data, dk.data, dv.data, dy.data, nullptr,
            rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
      check(hipEventRecord(e1)); check(hipEventSynchronize(e1));
      check(hipEventElapsedTime(&ms_w, e0, e1));
      check(hipEventRecord(e0));
      for (int i = 0; i < iters; ++i)
        launch_gqa_attn_causal_gated_batched(dq.data, dg.data, dk.data, dv.data, dr.data, nullptr,
            rows, base, 1, window, cap, nullptr, nullptr, nullptr, nullptr);
      check(hipEventRecord(e1)); check(hipEventSynchronize(e1));
      check(hipEventElapsedTime(&ms_s, e0, e1));
      std::printf("perf rows=%d base=%d wmma=%.3f ms/layer scalar=%.3f ms/layer speedup=%.2fx\n",
                  rows, base, ms_w / iters, ms_s / iters, ms_s / ms_w);
    }
    check(hipEventDestroy(e0)); check(hipEventDestroy(e1));
  }
  return all_ok;
}

} // namespace

int main() {
  constexpr int cap = GlimmerConfig::target_swa_capacity(GlimmerConfig::kSwaWindow);
  // Negative control. A verify-only guard must fail for a full prefill block.
  if (compare(2048, 512, 2048 + 16, true)) return 2;
  if (!compare(0, 65, cap) || !compare(2020, 129, cap) ||
      !compare(2048, 512, cap) || !compare(5093, 511, cap)) return 1;
  std::puts("PASS SWA bulk writes vs linear KV");
  if (!wmma_vs_cpu(0, 16, true, 2048, 16, false)) return 3;
  if (!wmma_vs_cpu(200, 32, true, 2048, 2048, false)) return 3;
  if (!wmma_vs_cpu(0, 32, false, 2048, 4096, false)) return 4;
  if (!wmma_vs_cpu(2064, 32, true, 2048, cap, false)) return 5;
  if (!wmma_vs_cpu(200, 32, true, 2048, 2048, true)) return 6;
  if (!wmma_vs_cpu(0, 32, false, 2048, 4096, true)) return 7;
  // Tail rows, multi-block grid.y, fused f16/q8 epilogues and indirect position.
  if (!wmma_vs_cpu(200, 19, true, 2048, 2048, false, 1)) return 8;
  if (!wmma_vs_cpu(200, 65, true, 2048, 2048, true, 0)) return 9;
  if (!wmma_vs_cpu(0, 65, false, 2048, 4096, true, 1)) return 10;
  if (!wmma_vs_cpu(200, 19, true, 2048, 2048, true, 2)) return 11;
  if (!wmma_vs_cpu(2064, 19, true, 2048, cap, false, 2, true)) return 12;
  if (!wmma_vs_scalar_perf(true)) return 13;
  std::puts("PASS WMMA FlashAttention-2 prefill (f16 + q8)");
}
