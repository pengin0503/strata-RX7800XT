// Included in both kernels inside their bodies. Keep the stock expansion
// unchanged, including its original float multiplication/reduction order.
    const int b = blockIdx.x + Begin;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    __shared__ __align__(16) float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
#if !defined(STRATA_DF2_TERMINAL_RMS)
            h[(size_t) b * H + c] = v[j];
#endif
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    df2_lds_barrier();
    const float tot = df2_wave_sum(red[lane]);
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
#if defined(STRATA_DF2_TERMINAL_RMS)
            if constexpr (Planar)
#endif
                quant_block(y, blk, b, H, xq, xd);
        }
    }
