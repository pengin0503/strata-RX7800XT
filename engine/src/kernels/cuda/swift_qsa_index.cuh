// One gfx1101 wave owns all four 32-wide strips of a completed Swift key.
// The four butterfly reductions and their lane-0 combination must match
// norm_scale_store exactly. In particular do not sum the strips per lane.
template <bool TAB>
__device__ __forceinline__ void swift_index_pool(float (&x)[4], const float (&weight)[4],
                                                float epsilon, int pos, bool spare, float theta_scale,
                                                float freq_scale, float corr_low, float corr_high,
                                                float ext_factor, float mscale, const int32_t* mtab, const RopeTab& rt) {
    float partial[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[i] = warp_sum(x[i] * x[i]);
    const float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    const float scale = rsqrtf(__shfl_sync(kWarpFullMask, total, 0, 32) / D + epsilon);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = scale * x[i] * weight[i];

    const int pair = threadIdx.x & 31;
    const int eff = spare ? 0 : mrope_pos(mtab, pos, pair);
    float c, s;
    if (!(TAB && rope_tab_cs(rt, eff, pair, c, s))) {
        const float theta = eff * powf(theta_scale, float(pair));
        rope_scaled_angle(theta, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
    }
    const float a = x[0], z = x[1];
    x[0] = a * c - z * s;
    x[1] = a * s + z * c;
}

template <bool TAB>
__global__ void __launch_bounds__(128, 4) append_swift_wave(
        const float* __restrict__ raw, int64_t p0, int pos_base, const float* __restrict__ gamma, float epsilon,
        float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
        int64_t first, int64_t last, float theta_scale, float freq_scale, float corr_low, float corr_high,
        float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt, QsaTailWritePlan plan) {
    static_assert(D == 128 && R == 4 && ROT == 64);
    // Four independent pooled blocks per CTA, with only whole waves retiring
    // on a short final CTA. No block-wide synchronization is permitted here.
    const int64_t b = first + int64_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (b > last) return;
    const int lane = threadIdx.x & 31;
    const bool fresh = p0 == 0 && b == 0;
    float key[4], spare[4], weight[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) weight[i] = __ldg(gamma + lane + i * 32);
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int64_t cell = b * R + j;
        const float* row = cell < p0 ? tail + j * D : raw + std::size_t(cell - p0) * D;
        float incoming[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            const float v = cell < p0 ? row[d] : __half2float(__float2half_rn(__ldg(row + d)));
            incoming[i] = v;
            if (j == 0) { key[i] = v; spare[i] = v; }
            else key[i] = __fadd_rn(key[i], v);
        }
        // If a chunk starts inside a block, only this first block can
        // read the old tail and it also owns all writes to that tail.
        if (j < R - 1 && b == plan.owner && plan.src[j] >= 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane + 32 * i;
                tail[j * D + d] = (plan.reuse_mask & (1u << j)) ? incoming[i]
                    : __half2float(__float2half_rn(__ldg(raw + std::size_t(plan.src[j]) * D + d)));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) key[i] = __fmaf_rn(0.25f, key[i], 0.0f);
    const int pos = int(int64_t(pos_base) + R * b);
    swift_index_pool<TAB>(key, weight, epsilon, pos, false, theta_scale, freq_scale, corr_low, corr_high,
                          ext_factor, mscale, mtab, rt);
#pragma unroll
    for (int i = 0; i < 4; ++i) pooled[std::size_t(b) * D + lane + 32 * i] = key[i];
    if (b == last && lane == 0) *block_pos = pos;

    // On a fresh prompt, block zero writes the spare DIRECTLY in its final
    // location. No other wave may read dead until this kernel has finished.
    if (fresh) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = spare[i];
            float sum = v;
#pragma unroll
            for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, v);
            spare[i] = __fmaf_rn(0.25f, sum, 0.0f);
        }
        swift_index_pool<TAB>(spare, weight, epsilon, 0, true, theta_scale, freq_scale, corr_low, corr_high,
                              ext_factor, mscale, mtab, rt);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            dead[d] = spare[i];
            pooled[std::size_t(last + 1) * D + d] = spare[i];
        }
    } else if (p0 != 0 && b == last) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            pooled[std::size_t(last + 1) * D + d] = __ldg(dead + d);
        }
    }
}
