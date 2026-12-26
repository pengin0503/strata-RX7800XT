// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: S
// @strata-lane: L4
//
// engine/src/kernels/hip/gfx1101_spec_verify_smallbatch_sampler.cuh
// Included by gfx1101_spec_verify_smallbatch.cuh inside namespace strata::kernels::hip_gfx1101_verify::detail.
#pragma once

// ============================================================================
// 6. Wave32 Exact Rejection Sampler (Delta-KLD = 0.0, Greedy & Stochastic)
// ============================================================================

// RDNA3 (gfx1101) Wave32 fast prefix-compaction helper for Qwen4 speculative
// rejection & radix sampling. Uses native Wave32 __ballot + __builtin_amdgcn_mbcnt_lo
// (v_mbcnt_lo_u32_b32) on gfx1101 device with deterministic host fallback.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define STRATA_SPEC_VERIFY_W32_HD __host__ __device__ __forceinline__
#else
#define STRATA_SPEC_VERIFY_W32_HD inline
#endif

struct Wave32CompactionResult {
    uint32_t mask        = 0u;  // 32-bit Wave32 predicate ballot mask
    uint32_t prefix_idx  = 0u;  // Exclusive prefix count for this lane (v_mbcnt_lo_u32_b32)
    uint32_t total_count = 0u;  // Total active lanes in Wave32
};

STRATA_SPEC_VERIFY_W32_HD uint32_t w32_popcount_u32(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popc(x));
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#else
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
#endif
}

STRATA_SPEC_VERIFY_W32_HD Wave32CompactionResult
w32_radix_prefix_compact(bool predicate,
                         uint32_t host_wave_mask = 0u,
                         uint32_t host_lane_id = 0u) noexcept {
    Wave32CompactionResult out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    (void)host_wave_mask;
    (void)host_lane_id;
    const uint32_t ballot_lo = static_cast<uint32_t>(__ballot(predicate ? 1 : 0));
    out.mask        = ballot_lo;
    out.prefix_idx  = __builtin_amdgcn_mbcnt_lo(ballot_lo, 0u);
    out.total_count = static_cast<uint32_t>(__popc(ballot_lo));
#elif defined(__HIP_DEVICE_COMPILE__)
    (void)host_wave_mask;
    (void)host_lane_id;
    const uint32_t ballot_lo  = static_cast<uint32_t>(__ballot(predicate ? 1 : 0));
    const uint32_t lane       = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    out.mask        = ballot_lo;
    out.prefix_idx  = static_cast<uint32_t>(__popc(ballot_lo & lower_mask));
    out.total_count = static_cast<uint32_t>(__popc(ballot_lo));
#else
    const uint32_t lane = host_lane_id & 31u;
    const uint32_t mask = (host_wave_mask != 0u)
                              ? host_wave_mask
                              : (predicate ? (1u << lane) : 0u);
    const uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    out.mask        = mask;
    out.prefix_idx  = w32_popcount_u32(mask & lower_mask);
    out.total_count = w32_popcount_u32(mask);
#endif
    return out;
}

STRATA_SPEC_VERIFY_W32_HD uint32_t
w32_compact_active_candidates(bool keep,
                              int32_t candidate_id,
                              int32_t* __restrict__ out_ids,
                              uint32_t base_offset = 0u,
                              uint32_t host_wave_mask = 0u,
                              uint32_t host_lane_id = 0u) noexcept {
    const Wave32CompactionResult cr = w32_radix_prefix_compact(keep, host_wave_mask, host_lane_id);
    if (keep && out_ids != nullptr) {
        out_ids[base_offset + cr.prefix_idx] = candidate_id;
    }
    return cr.total_count;
}

#undef STRATA_SPEC_VERIFY_W32_HD

// Mode A: Fused Greedy Verify (temp <= 0) — 1 single-block launch for all N=2..5 rows.
// Bit-identical tie-breaking to q4_mtp.cu (lowest vocab id wins on equal logit).
__global__ void __launch_bounds__(512)
verify_greedy_fused_w32_kernel(const float* __restrict__ logits,
                               const int32_t* __restrict__ win_ids,
                               int N, int V, bool compute_top1_conf,
                               SpecVerifyResult* __restrict__ out) {
    __shared__ __align__(16) float   sh_val[16];
    __shared__ __align__(16) int32_t sh_idx[16];
    __shared__ __align__(16) double  sh_sum[16];
    __shared__ __align__(16) int32_t sh_am[kMaxSmallBatchN];
    __shared__ __align__(16) float   sh_conf[kMaxSmallBatchN];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (!logits || !win_ids || !out || V <= 0 || N <= 0 || N > kMaxSmallBatchN) return;
    const int V4   = V >> 2;

    for (int r = 0; r < N; ++r) {
        const float* row = logits + static_cast<std::size_t>(r) * V;
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        float   best_v = __int_as_float(0xff800000);
        int32_t best_i = 0x7FFFFFFF;

        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = tid; i4 < V4; i4 += 512) {
                const float4 v = row4[i4];
                const int32_t base = i4 << 2;
                if (v.x > best_v || (v.x == best_v && base + 0 < best_i)) { best_v = v.x; best_i = base + 0; }
                if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
                if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
                if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
            }
            for (int i = (V4 << 2) + tid; i < V; i += 512) {
                const float x = row[i];
                if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
            }
        } else {
            for (int i = tid; i < V; i += 512) {
                const float x = row[i];
                if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
            }
        }

        w32_argmax_reduce(best_v, best_i);
        if (lane == 0) { sh_val[warp] = best_v; sh_idx[warp] = best_i; }
        gfx11_lds_barrier();

        if (tid < 32) {
            float   v = (tid < 16) ? sh_val[tid] : __int_as_float(0xff800000);
            int32_t i = (tid < 16) ? sh_idx[tid] : 0x7FFFFFFF;
            w32_argmax_reduce(v, i);
            if (tid == 0) { sh_val[0] = v; sh_am[r] = (i < V) ? i : 0; }
        }
        gfx11_lds_barrier();

        if (compute_top1_conf && r < N - 1) {
            const double mx = static_cast<double>(sh_val[0]);
            double sum = 0.0;
            if (isfinite(mx)) {
                if (aligned16) {
                    const float4* row4 = reinterpret_cast<const float4*>(row);
                    for (int i4 = tid; i4 < V4; i4 += 512) {
                        const float4 v = row4[i4];
                        if (isfinite(v.x)) sum += exp(static_cast<double>(v.x) - mx);
                        if (isfinite(v.y)) sum += exp(static_cast<double>(v.y) - mx);
                        if (isfinite(v.z)) sum += exp(static_cast<double>(v.z) - mx);
                        if (isfinite(v.w)) sum += exp(static_cast<double>(v.w) - mx);
                    }
                    for (int i = (V4 << 2) + tid; i < V; i += 512) {
                        const float x = row[i];
                        if (isfinite(x)) sum += exp(static_cast<double>(x) - mx);
                    }
                } else {
                    for (int i = tid; i < V; i += 512) {
                        const float x = row[i];
                        if (isfinite(x)) sum += exp(static_cast<double>(x) - mx);
                    }
                }
            }
            sum = w32_sum_f64(sum);
            if (lane == 0) sh_sum[warp] = sum;
            gfx11_lds_barrier();
            if (tid < 32) {
                double t = (tid < 16) ? sh_sum[tid] : 0.0;
                t = w32_sum_f64(t);
                if (tid == 0) sh_conf[r] = (t > 0.0 && isfinite(t)) ? static_cast<float>(1.0 / t) : 0.0f;
            }
            gfx11_lds_barrier();
        }
    }

    if (tid == 0) {
        int keep = 1;
        int mask = 0;
        while (keep < N && sh_am[keep - 1] == win_ids[keep]) {
            mask |= (1 << (keep - 1));
            ++keep;
        }
        out->keep          = keep;
        out->next_tok      = sh_am[keep - 1];
        out->accepted_mask = mask;
        out->n_valid       = N;
        for (int i = 0; i < kMaxSmallBatchN; ++i) {
            out->argmax_ids[i]  = (i < N) ? sh_am[i] : 0;
            out->refresh_ids[i] = (i < keep - 1) ? win_ids[i + 1]
                                : ((i == keep - 1) ? sh_am[keep - 1] : 0);
        }
        for (int i = 0; i < 4; ++i) {
            out->top1_conf[i] = (compute_top1_conf && i < N - 1) ? sh_conf[i] : 1.0f;
        }
    }
}

// Mode B: Exact Stochastic Rejection Sampler (Delta-KLD = 0.0) in 1 single-block launch.
// Supports:
//   - Point-mass greedy drafts (draft_probs == nullptr => q_j(d_j) = 1.0, exact match to q4_mtp.cu)
//   - General draft distributions (draft_probs != nullptr => q_j(v) for v in [0..V), row-major)
//   - Full-vocab exact FP64 softmax (when top_k <= 0 && top_p >= 1 && min_p <= 0)
//   - Exact top-K (<= 64) + min-P + top-P FP64 truncation (identical tie rules to q4_mtp.cu::make_dist)
__global__ void __launch_bounds__(512)
verify_stochastic_exact_w32_kernel(const float* __restrict__ target_logits,
                                   const float* __restrict__ draft_probs,  // nullptr => point-mass
                                   const int32_t* __restrict__ win_ids,
                                   int N, int V, SpecSampleParams sp,
                                   SpecVerifyResult* __restrict__ out) {
    __shared__ __align__(16) float   sh_max[16];
    __shared__ __align__(16) int32_t sh_idx[16];
    __shared__ __align__(16) double  sh_sum[16];
    __shared__ __align__(16) int32_t sh_top_id[kMaxTopK];
    __shared__ __align__(16) float   sh_top_val[kMaxTopK];
    __shared__ __align__(16) double  sh_top_pr[kMaxTopK];
    __shared__ int32_t sh_cut;
    __shared__ int32_t sh_keep;
    __shared__ int32_t sh_next_tok;
    __shared__ int32_t sh_mask;
    __shared__ int32_t sh_done;

    if (!target_logits || !win_ids || !out || V <= 0 || N <= 0 || N > kMaxSmallBatchN) return;
    if (!isfinite(sp.temperature) || sp.temperature <= 0.0f) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    const bool use_filtered_topk = (sp.top_k > 0);
    const int K_cap = (sp.top_k > 0 && sp.top_k < kMaxTopK) ? sp.top_k : kMaxTopK;

    if (tid == 0) {
        sh_keep     = 1;
        sh_next_tok = -1;
        sh_mask     = 0;
        sh_done     = 0;
    }
    gfx11_lds_barrier();

    const int K_drafts = N - 1;

    // Helper: compute exact finite row max in sh_max[0] (float4 vectorized, NaN/+Inf safe)
    auto reduce_row_max = [&](const float* row) {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int V4 = V >> 2;
        float mx = __int_as_float(0xff800000);
        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = tid; i4 < V4; i4 += 512) {
                const float4 v = row4[i4];
                if (isfinite(v.x)) mx = fmaxf(mx, v.x);
                if (isfinite(v.y)) mx = fmaxf(mx, v.y);
                if (isfinite(v.z)) mx = fmaxf(mx, v.z);
                if (isfinite(v.w)) mx = fmaxf(mx, v.w);
            }
            for (int i = (V4 << 2) + tid; i < V; i += 512) {
                const float x = row[i];
                if (isfinite(x)) mx = fmaxf(mx, x);
            }
        } else {
            for (int i = tid; i < V; i += 512) {
                const float x = row[i];
                if (isfinite(x)) mx = fmaxf(mx, x);
            }
        }
        mx = w32_max_f32(mx);
        if (lane == 0) sh_max[warp] = mx;
        gfx11_lds_barrier();
        if (tid < 32) {
            float v = (tid < 16) ? sh_max[tid] : __int_as_float(0xff800000);
            v = w32_max_f32(v);
            if (tid == 0) sh_max[0] = v;
        }
        gfx11_lds_barrier();
    };

    // Helper: exact top-K (<=64) extraction + min_p/top_p normalization in FP64
    // Uses strict descending-value / ascending-id upper bound (O(1) register compare vs O(rank) LDS scan).
    auto build_exact_topk_dist = [&](const float* row) {
        int actual_k = (K_cap < V) ? K_cap : V;
        float   prev_v = __int_as_float(0x7f800000);  // +inf
        int32_t prev_i = -1;
        for (int rank = 0; rank < actual_k; ++rank) {
            float   best_v = __int_as_float(0xff800000);
            int32_t best_i = 0x7FFFFFFF;
            for (int i = tid; i < V; i += 512) {
                const float x = row[i];
                if (!isfinite(x)) continue;
                if (x < prev_v || (x == prev_v && i > prev_i)) {
                    if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
                }
            }
            w32_argmax_reduce(best_v, best_i);
            if (lane == 0) { sh_max[warp] = best_v; sh_idx[warp] = best_i; }
            gfx11_lds_barrier();
            if (tid < 32) {
                float   v = (tid < 16) ? sh_max[tid] : __int_as_float(0xff800000);
                int32_t i = (tid < 16) ? sh_idx[tid] : 0x7FFFFFFF;
                w32_argmax_reduce(v, i);
                if (tid == 0) { sh_top_val[rank] = v; sh_top_id[rank] = i; }
            }
            gfx11_lds_barrier();
            prev_v = sh_top_val[rank];
            prev_i = sh_top_id[rank];
            if (prev_i < 0 || prev_i >= V) {
                actual_k = rank;
                break;
            }
        }
        if (tid == 0) {
            if (actual_k <= 0) {
                sh_top_id[0]  = 0;
                sh_top_val[0] = 0.0f;
                sh_top_pr[0]  = 1.0;
                sh_cut        = 1;
            } else {
                double z = 0.0;
                const double v0 = static_cast<double>(sh_top_val[0]);
                for (int i = 0; i < actual_k; ++i) {
                    sh_top_pr[i] = exp((static_cast<double>(sh_top_val[i]) - v0) * inv_t);
                    z += sh_top_pr[i];
                }
                int cut = actual_k;
                if (sp.min_p > 0.0f) {
                    int c2 = 1;
                    while (c2 < actual_k && sh_top_pr[c2] >= static_cast<double>(sp.min_p)) ++c2;
                    if (c2 < cut) cut = c2;
                }
                if (sp.top_p < 1.0f && z > 0.0 && isfinite(z)) {
                    double acc = 0.0;
                    for (int i = 0; i < cut; ++i) {
                        acc += sh_top_pr[i] / z;
                        if (acc >= static_cast<double>(sp.top_p)) { cut = i + 1; break; }
                    }
                }
                double zc = 0.0;
                for (int i = 0; i < cut; ++i) zc += sh_top_pr[i];
                if (zc > 0.0 && isfinite(zc)) {
                    for (int i = 0; i < cut; ++i) sh_top_pr[i] /= zc;
                } else {
                    for (int i = 0; i < cut; ++i) sh_top_pr[i] = (i == 0) ? 1.0 : 0.0;
                }
                sh_cut = cut;
            }
        }
        gfx11_lds_barrier();
    };

    // Helper: full-vocab exact FP64 softmax partition sum Z in sh_sum[0] (float4 vectorized, NaN/+Inf safe)
    auto reduce_full_softmax_z = [&](const float* row, double mx) {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int V4 = V >> 2;
        double s = 0.0;
        if (isfinite(mx)) {
            if (aligned16) {
                const float4* row4 = reinterpret_cast<const float4*>(row);
                for (int i4 = tid; i4 < V4; i4 += 512) {
                    const float4 v = row4[i4];
                    if (isfinite(v.x)) s += exp((static_cast<double>(v.x) - mx) * inv_t);
                    if (isfinite(v.y)) s += exp((static_cast<double>(v.y) - mx) * inv_t);
                    if (isfinite(v.z)) s += exp((static_cast<double>(v.z) - mx) * inv_t);
                    if (isfinite(v.w)) s += exp((static_cast<double>(v.w) - mx) * inv_t);
                }
                for (int i = (V4 << 2) + tid; i < V; i += 512) {
                    const float x = row[i];
                    if (isfinite(x)) s += exp((static_cast<double>(x) - mx) * inv_t);
                }
            } else {
                for (int i = tid; i < V; i += 512) {
                    const float x = row[i];
                    if (isfinite(x)) s += exp((static_cast<double>(x) - mx) * inv_t);
                }
            }
        }
        s = w32_sum_f64(s);
        if (lane == 0) sh_sum[warp] = s;
        gfx11_lds_barrier();
        if (tid < 32) {
            double t = (tid < 16) ? sh_sum[tid] : 0.0;
            t = w32_sum_f64(t);
            if (tid == 0) sh_sum[0] = t;
        }
        gfx11_lds_barrier();
    };

    // Exact full-vocab residual/bonus draw on thread 0 (only executed ONCE per round: on first
    // rejection or on bonus row; zero extra launches, exact FP64 CDF, Delta-KLD = 0.0).
    auto draw_full_vocab_exact = [&](const float* row, double mx, double Z,
                                     const float* q_row, int32_t skip_id,
                                     double u_draw) -> int32_t {
        if (!(Z > 0.0) || !isfinite(Z) || !isfinite(mx)) return 0;
        double res_z = 0.0;
        for (int i = 0; i < V; ++i) {
            if (i == skip_id && q_row == nullptr) continue;
            const float x = row[i];
            if (!isfinite(x)) continue;
            const double pv = exp((static_cast<double>(x) - mx) * inv_t) / Z;
            const float raw_q = (q_row != nullptr) ? q_row[i] : 0.0f;
            const double qv = (isfinite(raw_q) && raw_q > 0.0f) ? static_cast<double>(raw_q) : 0.0;
            const double diff = pv - qv;
            if (diff > 0.0) res_z += diff;
        }
        if (!(res_z > 0.0) || !isfinite(res_z)) return (skip_id >= 0 && skip_id < V) ? skip_id : 0;
        double r = u_draw * res_z;
        int32_t last = 0;
        for (int i = 0; i < V; ++i) {
            if (i == skip_id && q_row == nullptr) continue;
            const float x = row[i];
            if (!isfinite(x)) continue;
            const double pv = exp((static_cast<double>(x) - mx) * inv_t) / Z;
            const float raw_q = (q_row != nullptr) ? q_row[i] : 0.0f;
            const double qv = (isfinite(raw_q) && raw_q > 0.0f) ? static_cast<double>(raw_q) : 0.0;
            const double diff = pv - qv;
            if (diff <= 0.0) continue;
            last = i;
            r -= diff;
            if (r <= 0.0) return i;
        }
        return last;
    };

    // Main rejection loop over K_drafts = N - 1 positions
    for (int j = 0; j < K_drafts; ++j) {
        if (sh_done) break;
        const float* row   = target_logits + static_cast<std::size_t>(j) * V;
        const float* q_row = draft_probs ? (draft_probs + static_cast<std::size_t>(j) * V) : nullptr;
        const int32_t d    = win_ids[1 + j];

        if (use_filtered_topk) {
            build_exact_topk_dist(row);
            if (tid == 0) {
                const int cut = sh_cut;
                double p_d = 0.0;
                for (int i = 0; i < cut; ++i) {
                    if (sh_top_id[i] == d) { p_d = sh_top_pr[i]; break; }
                }
                const bool d_ok = (d >= 0 && d < V);
                const double q_d = (q_row && d_ok) ? static_cast<double>(q_row[d]) : (d_ok ? 1.0 : 0.0);
                const double alpha = (d_ok && isfinite(p_d) && p_d > 0.0 && isfinite(q_d) && q_d > 0.0) ? ((p_d < q_d) ? (p_d / q_d) : 1.0) : 0.0;
                const double u_acc = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j));
                if (u_acc < alpha) {
                    sh_mask |= static_cast<int32_t>(1u << j);
                    sh_keep += 1;
                } else {
                    const double u_res = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j + 1));
                    double z_res = 0.0;
                    for (int i = 0; i < cut; ++i) {
                        const int32_t vid = sh_top_id[i];
                        if (vid < 0 || vid >= V) continue;
                        const float raw_q = q_row ? q_row[vid] : 0.0f;
                        const double qv = q_row ? ((isfinite(raw_q) && raw_q > 0.0f) ? static_cast<double>(raw_q) : 0.0)
                                                : ((vid == d) ? 1.0 : 0.0);
                        const double diff = sh_top_pr[i] - qv;
                        if (diff > 0.0) z_res += diff;
                    }
                    int32_t picked = (cut > 0 && sh_top_id[0] >= 0 && sh_top_id[0] < V) ? sh_top_id[0] : 0;
                    if (z_res > 0.0) {
                        double r = u_res * z_res;
                        for (int i = 0; i < cut; ++i) {
                            const int32_t vid = sh_top_id[i];
                            if (vid < 0 || vid >= V) continue;
                            const float raw_q = q_row ? q_row[vid] : 0.0f;
                        const double qv = q_row ? ((isfinite(raw_q) && raw_q > 0.0f) ? static_cast<double>(raw_q) : 0.0)
                                                : ((vid == d) ? 1.0 : 0.0);
                            const double diff = sh_top_pr[i] - qv;
                            if (diff <= 0.0) continue;
                            picked = vid;
                            r -= diff;
                            if (r <= 0.0) break;
                        }
                    }
                    sh_next_tok = picked;
                    sh_done     = 1;
                }
            }
            gfx11_lds_barrier();
        } else {
            reduce_row_max(row);
            const double mx = static_cast<double>(sh_max[0]);
            reduce_full_softmax_z(row, mx);
            if (tid == 0) {
                const double Z   = sh_sum[0];
                const bool d_ok = (d >= 0 && d < V);
                const double p_d = (d_ok && Z > 0.0 && isfinite(Z) && isfinite(row[d])) ? (exp((static_cast<double>(row[d]) - mx) * inv_t) / Z) : 0.0;
                const double q_d = (q_row && d_ok) ? static_cast<double>(q_row[d]) : (d_ok ? 1.0 : 0.0);
                const double alpha = (d_ok && isfinite(p_d) && p_d > 0.0 && isfinite(q_d) && q_d > 0.0) ? ((p_d < q_d) ? (p_d / q_d) : 1.0) : 0.0;
                const double u_acc = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j));
                if (u_acc < alpha) {
                    sh_mask |= static_cast<int32_t>(1u << j);
                    sh_keep += 1;
                } else {
                    const double u_res = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j + 1));
                    sh_next_tok = draw_full_vocab_exact(row, mx, Z, q_row, d, u_res);
                    sh_done     = 1;
                }
            }
            gfx11_lds_barrier();
        }
    }

    // All K drafts accepted -> sample exact bonus token from row N - 1
    if (!sh_done) {
        const float* bonus_row = target_logits + static_cast<std::size_t>(K_drafts) * V;
        if (use_filtered_topk) {
            build_exact_topk_dist(bonus_row);
            if (tid == 0) {
                const int cut = sh_cut;
                const double u_b = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * K_drafts));
                double r = u_b;
                int32_t picked = (cut > 0 && sh_top_id[0] >= 0 && sh_top_id[0] < V) ? sh_top_id[0] : 0;
                for (int i = 0; i < cut; ++i) {
                    const int32_t vid = sh_top_id[i];
                    if (vid < 0 || vid >= V) continue;
                    picked = vid;
                    r -= sh_top_pr[i];
                    if (r <= 0.0) break;
                }
                sh_next_tok = picked;
            }
        } else {
            reduce_row_max(bonus_row);
            const double mx = static_cast<double>(sh_max[0]);
            reduce_full_softmax_z(bonus_row, mx);
            if (tid == 0) {
                const double u_b = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * K_drafts));
                sh_next_tok = draw_full_vocab_exact(bonus_row, mx, sh_sum[0], nullptr, -1, u_b);
            }
        }
    }

    if (tid == 0) {
        const int keep = sh_keep;
        out->keep          = keep;
        out->next_tok      = sh_next_tok;
        out->accepted_mask = sh_mask;
        out->n_valid       = N;
        for (int i = 0; i < kMaxSmallBatchN; ++i) {
            out->argmax_ids[i]  = (i < keep - 1) ? win_ids[i + 1]
                                : ((i == keep - 1) ? sh_next_tok : 0);
            out->refresh_ids[i] = out->argmax_ids[i];
        }
        for (int i = 0; i < 4; ++i) out->top1_conf[i] = 1.0f;
    }
}
