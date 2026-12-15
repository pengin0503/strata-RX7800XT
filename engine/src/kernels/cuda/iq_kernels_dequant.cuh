// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: dequant & S26 V2 kernels).
namespace {

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template<typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }

template<typename dst_t>
__device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t idx = get_u8_nt_t<true>(reinterpret_cast<const uint8_t*>(q2) + il);
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + idx);
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(q2, 1));
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint32_t v7 = (aux32 >> (7 * il)) & 127u;
    const uint32_t signs = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * ((signs & (1u << j)) ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t q2v = get_u16_nt_t<true>(x[ibs].qs + 4 * ib + il);
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2v & 511u));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint32_t v7 = static_cast<uint32_t>(q2v >> 9) & 127u;
    const uint32_t signs = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * ((signs & (1u << j)) ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint32_t qs_b = get_u8_nt_t<true>(x[ibs].qs + 4 * ib + il);
    const uint32_t qh_b = get_u8_nt_t<true>(x[ibs].qh + ib);
    const uint8_t* grid = (const uint8_t*) (iq2s_grid + (qs_b | ((qh_b << (8 - 2 * il)) & 0x300u)));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint32_t signs = get_u8_nt_t<true>(x[ibs].qs + QK_K / 8 + 4 * ib + il);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * ((signs & (1u << j)) ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t q3_pair = get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(x[ibs].qs + 8 * ib) + il);
    const uint8_t* grid1 = (const uint8_t*) (iq3xxs_grid + (q3_pair & 0xFFu));
    const uint8_t* grid2 = (const uint8_t*) (iq3xxs_grid + (q3_pair >> 8));
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ibs].qs + QK_K / 4, static_cast<int>(ib)));
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint32_t v7 = (aux32 >> (7 * il)) & 127u;
    const uint32_t signs = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t qs_pair = get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(x[ibs].qs + 8 * ib) + il);
    const uint32_t qh_b = get_u8_nt_t<true>(x[ibs].qh + ib);
    const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + ((qs_pair & 0xFFu) | ((qh_b << (8 - 2 * il)) & 256u)));
    const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + ((qs_pair >> 8) | ((qh_b << (7 - 2 * il)) & 256u)));
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint32_t signs = get_u8_nt_t<true>(x[ibs].signs + 4 * ib + il);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const uint32_t qh_b = get_u8_nt_t<true>(x[ibs].qh + 2 * ib + il / 2);
    const uint32_t qs_b = get_u8_nt_t<true>(x[ibs].qs + 4 * ib + il);
    const float delta = qh_b & (0x08u << (4 * (il % 2))) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[qs_b | (((qh_b >> (4 * (il % 2))) & 7u) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq4_nl(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint32_t q4w = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qs, static_cast<int>(il)));
    const float d = (float) x[ib].d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (q4w >> (8 * j)) & 0xFFu;
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[b & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[b >> 4]);
    }
}
// Q2_K (ggml type 10, 84 B / 256 values): 32 threads, each writes 8 values (n in 0..1, il in 0..15, j in 0..3).
template<typename dst_t>
__device__ void dq_q2_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q2_K* x = (const block_q2_K*) vx + ibs;
    const float d = __low2float(x->dm), dmin = __high2float(x->dm);
    const int n = tid >> 4, il = tid & 15;
    const uint8_t* q = x->qs + 32 * n;
    const uint32_t q0 = get_u8_nt_t<true>(q + il);
    const uint32_t q1 = get_u8_nt_t<true>(q + il + 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int shift = 2 * j;
        const uint8_t sc0 = x->scales[8 * n + 2 * j + 0];
        const uint8_t sc1 = x->scales[8 * n + 2 * j + 1];
        const float dl0 = d * (sc0 & 0xF), ml0 = dmin * (sc0 >> 4);
        const float dl1 = d * (sc1 & 0xF), ml1 = dmin * (sc1 >> 4);
        yy[128 * n + 32 * j + il + 0]  = cvt<dst_t>(dl0 * (float) ((q0 >> shift) & 3u) - ml0);
        yy[128 * n + 32 * j + il + 16] = cvt<dst_t>(dl1 * (float) ((q1 >> shift) & 3u) - ml1);
    }
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template<typename dst_t>
__device__ void dq_q3_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
        for (int l = l0; l < l0 + 4; ++l) y[l] = cvt<dst_t>(dl * ((int8_t) ((get_u8_nt_t<true>(q + l) >> shift) & 3) - ((get_u8_nt_t<true>(hm + l) & m) ? 0 : 4)));
    }
}
template<typename dst_t>
__device__ void dq_iq4_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint32_t q4w = static_cast<uint32_t>(get_int_b4_nt_t<true>(x->qs, 4 * ib + il));
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (q4w >> (8 * j)) & 0xFFu;
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[b & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[b >> 4]);
    }
}
template<typename dst_t>
__device__ void dq_q2_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    const uint32_t q16 = get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(x[b].qs) + part);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = static_cast<int>((q16 >> (2 * j)) & 3u);
#if defined(__HIPCC__)
        // HIP compilers fold the half path's negative scale times +0 to +0 (HIP 5.7 on gfx1012, gfx1151 on ROCm
        // 7.13 - PR #895, gfx1200/gfx1201 on ROCm 7.10 - #1474); the gating arch list only ever chased the newest
        // report (#1540).  Preserve the scale's sign, as the FP32/CPU paths do: value-identical where the fold never happens.
        if constexpr (std::is_same_v<dst_t, __half>) {
            if (code == 1) {
                yy[b * 64 + i] = __ushort_as_half(__half_as_ushort(x[b].d) & 0x8000u);
                continue;
            }
        }
#endif
        yy[b * 64 + i] = cvt<dst_t>(d * (float) (code - 1));
    }
}

// llama.cpp's dequantize_q4_K / dequantize_q5_K (dequantize.cuh; q5_K's 64 threads folded onto 32) and the 32-value
// blocks of Q5_1 / Q8_0, 8 of them per 256-value "superblock" (thread tid writes 8 values of block tid % 8).
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}
template<typename dst_t>
__device__ void dq_q4_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_K* x = (const block_q4_K*) vx;
    const int64_t il = tid / 8, ir = tid % 8, is = 2 * il;
    const int n = 4;
    dst_t* y = yy + 64 * il + n * ir;
    const float dall = __low2half(x[ibs].dm);
    const float dmin = __high2half(x[ibs].dm);
    const uint8_t* q = x[ibs].qs + 32 * il + n * ir;
    uint8_t sc, m;
    get_scale_min_k4((int) is + 0, x[ibs].scales, sc, m);
    const float d1 = dall * sc, m1 = dmin * m;
    get_scale_min_k4((int) is + 1, x[ibs].scales, sc, m);
    const float d2 = dall * sc, m2 = dmin * m;
    const uint32_t q4w = static_cast<uint32_t>(get_int_b4_nt_t<true>(q, 0));
#pragma unroll
    for (int l = 0; l < n; ++l) {
        const uint32_t b = (q4w >> (8 * l)) & 0xFFu;
        y[l + 0] = cvt<dst_t>(d1 * (b & 0xFu) - m1);
        y[l + 32] = cvt<dst_t>(d2 * (b >> 4) - m2);
    }
}
template<typename dst_t>
__device__ void dq_q5_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_K* x = (const block_q5_K*) vx;
    for (int tt = tid; tt < 64; tt += 32) {
        const int il = tt / 16, ir = tt % 16, is = 2 * il;
        dst_t* y = yy + 64 * il + 2 * ir;
        const float dall = __low2half(x[ibs].dm);
        const float dmin = __high2half(x[ibs].dm);
        const uint8_t* ql = x[ibs].qs + 32 * il + 2 * ir;
        const uint8_t* qh = x[ibs].qh + 2 * ir;
        uint8_t sc, m;
        get_scale_min_k4(is + 0, x[ibs].scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, x[ibs].scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
        const uint32_t ql16 = get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(ql));
        const uint32_t qh16 = get_u16_nt_t<true>(reinterpret_cast<const uint16_t*>(qh));
        const uint32_t ql0 = ql16 & 0xFFu, ql1 = ql16 >> 8;
        const uint32_t qh0 = qh16 & 0xFFu, qh1 = qh16 >> 8;
        uint8_t hm = (uint8_t) (1 << (2 * il));
        y[0] = cvt<dst_t>(d1 * ((ql0 & 0xFu) + (qh0 & hm ? 16 : 0)) - m1);
        y[1] = cvt<dst_t>(d1 * ((ql1 & 0xFu) + (qh1 & hm ? 16 : 0)) - m1);
        hm <<= 1;
        y[32] = cvt<dst_t>(d2 * ((ql0 >> 4) + (qh0 & hm ? 16 : 0)) - m2);
        y[33] = cvt<dst_t>(d2 * ((ql1 >> 4) + (qh1 & hm ? 16 : 0)) - m2);
    }
}
template<typename dst_t>
__device__ void dq_q5_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // symmetric: one delta (no min), the high bit folded in then centered by the format's fixed -16 offset
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = __half2float(x[ib].d);
    const uint32_t qh = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qh, 0));
    const uint32_t q5w = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qs, il));
    dst_t* y = yy + 32 * ib;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        const uint32_t b = (q5w >> (8 * j)) & 0xFFu;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>(((float) ((b & 0xfu) | xh_0) - 16.0f) * d);
        y[iqs + 16] = cvt<dst_t>(((float) ((b >> 4) | xh_1) - 16.0f) * d);
    }
}
template<typename dst_t>
__device__ void dq_q4_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_0* x = (const block_q4_0*) vx + ibs * (QK_K / QK4_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = __half2float(x[ib].d);
    const uint32_t q4w = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qs, il));
    dst_t* y = yy + 32 * ib;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q4_0 for value pairs iqs, iqs + 16
        const uint32_t b = (q4w >> (8 * j)) & 0xFFu;
        y[iqs] = cvt<dst_t>(((float) (b & 0xf) - 8.0f) * d);
        y[iqs + 16] = cvt<dst_t>(((float) (b >> 4) - 8.0f) * d);
    }
}
template<typename dst_t>
__device__ void dq_q4_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_1* x = (const block_q4_1*) vx + ibs * (QK_K / QK4_1);
    const int ib = tid % 8, il = tid / 8;
    const float2 dm = __half22float2(x[ib].dm);
    const uint32_t q4w = static_cast<uint32_t>(get_int_b4_nt_t<true>(x[ib].qs, il));
    dst_t* y = yy + 32 * ib;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q4_1 for value pairs iqs, iqs + 16
        const uint32_t b = (q4w >> (8 * j)) & 0xFFu;
        y[iqs] = cvt<dst_t>((float) (b & 0xf) * dm.x + dm.y);
        y[iqs + 16] = cvt<dst_t>((float) (b >> 4) * dm.x + dm.y);
    }
}
template<typename dst_t>
__device__ void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int ib = tid % 8, il = tid / 8;
    const float2 dm = __half22float2(x[ib].dm);
    const uint32_t qh = static_cast<uint32_t>(get_int_b4_nt_t<true>(x[ib].qh, 0));
    const uint32_t q5w = static_cast<uint32_t>(get_int_b4_nt_t<true>(x[ib].qs, il));
    dst_t* y = yy + 32 * ib;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q5_1 for value pairs iqs, iqs + 16
        const uint32_t b = (q5w >> (8 * j)) & 0xFFu;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>((float) ((b & 0xfu) | xh_0) * dm.x + dm.y);
        y[iqs + 16] = cvt<dst_t>((float) ((b >> 4) | xh_1) * dm.x + dm.y);
    }
}
template<typename dst_t>
__device__ void dq_q6_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // llama.cpp's dequantize_q6_K (dequantize.cuh, written for 64 threads) folded onto the kernel's 32: each of the
    // 64 thread roles runs at tid and tid + 32.
    const block_q6_K* x = (const block_q6_K*) vx;
    for (int tt = tid; tt < 64; tt += 32) {
        const int64_t ip = tt / 32;                 // 0 or 1
        const int64_t il = tt - 32 * ip;            // 0...31
        const int64_t is = 8 * ip + il / 16;
        dst_t* y = yy + 128 * ip + il;
        const float d = __half2float(x[ibs].d);
        const uint8_t* ql = x[ibs].ql + 64 * ip + il;
        const uint8_t ql0 = get_u8_nt_t<true>(ql);
        const uint8_t ql32 = get_u8_nt_t<true>(ql + 32);
        const uint8_t qh = get_u8_nt_t<true>(x[ibs].qh + 32 * ip + il);
        const int8_t* sc = x[ibs].scales + is;
        y[0]  = cvt<dst_t>(d * sc[0] * ((int8_t) ((ql0  & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
        y[32] = cvt<dst_t>(d * sc[2] * ((int8_t) ((ql32 & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
        y[64] = cvt<dst_t>(d * sc[4] * ((int8_t) ((ql0  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
        y[96] = cvt<dst_t>(d * sc[6] * ((int8_t) ((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32));
    }
}
template<typename dst_t>
__device__ void dq_q8_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q8_0* x = (const block_q8_0*) vx + ibs * (QK_K / QK8_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = __half2float(x[ib].d);
    const uint32_t q0 = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qs, 2 * il + 0));
    const uint32_t q1 = static_cast<uint32_t>(get_int_b2_nt_t<true>(x[ib].qs, 2 * il + 1));
    dst_t* y = yy + 32 * ib + 8 * il;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>((float) static_cast<int8_t>((q0 >> (8 * j)) & 0xFFu) * d);
        y[j + 4] = cvt<dst_t>((float) static_cast<int8_t>((q1 >> (8 * j)) & 0xFFu) * d);
    }
}

// BF16 (the token embedding as the checkpoint ships it, tools/embd_bf16_pack.py): 8 values per thread.
template<typename dst_t>
__device__ void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * 256 + tid * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = static_cast<uint32_t>(get_int_b2_nt_t<true>(x, j));
        yy[tid * 8 + 2 * j + 0] = cvt<dst_t>(__uint_as_float((w & 0xFFFFu) << 16));
        yy[tid * 8 + 2 * j + 1] = cvt<dst_t>(__uint_as_float(w & 0xFFFF0000u));
    }
}

// NVFP4: one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values of block tid / 8.
// Sub-block s (16 values) keeps its codes in qs[8 s .. 8 s + 7]: byte j = value j (low nibble) and j + 8 (high).
template<typename dst_t>
__device__ void dq_nvfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_nvfp4* x = (const block_nvfp4*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;
    const int s = part >> 1;
    const bool hi_nib = (part & 1) != 0;
    const float sc = ue4m3_to_f32_half(x[b].d[s]);
    const uint32_t w0 = static_cast<uint32_t>(ld_i32_b2_or_b4_nt_t<true>(x[b].qs, 2 * s + 0));
    const uint32_t w1 = static_cast<uint32_t>(ld_i32_b2_or_b4_nt_t<true>(x[b].qs, 2 * s + 1));
    dst_t* y = yy + b * 64 + part * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (w0 >> (8 * j)) & 0xFFu;
        const uint32_t b1 = (w1 >> (8 * j)) & 0xFFu;
        const int c0 = hi_nib ? static_cast<int>(b0 >> 4) : static_cast<int>(b0 & 0x0Fu);
        const int c1 = hi_nib ? static_cast<int>(b1 >> 4) : static_cast<int>(b1 & 0x0Fu);
        y[j + 0] = cvt<dst_t>((float) kvalues_fp4[c0] * sc);
        y[j + 4] = cvt<dst_t>((float) kvalues_fp4[c1] * sc);
    }
}

// APR trellis types: one 256-value call = two 128-blocks; thread tid decodes block tid/16, lane (tid/2)%8, steps
// 2(tid%2)..2(tid%2)+1 (8 values)
template<int TY, typename dst_t>
__device__ void dq_tq(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int blk = tid >> 4, l = (tid >> 1) & 7, half = tid & 1;
    const auto* b = (const typename TqInfo<TY>::block_t*) vx + 2 * ibs + blk;
    const float d = tq_h2f(b->d);
    uint32_t s[4];
    tq_states4<TY>(b->qs, l, s);
    dst_t* y = yy + blk * 128 + 16 * l + 8 * half;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 a, c;
        tq_step(s[2 * half + i], a, c);
        y[4 * i + 0] = cvt<dst_t>(d * a.x);
        y[4 * i + 1] = cvt<dst_t>(d * a.y);
        y[4 * i + 2] = cvt<dst_t>(d * c.x);
        y[4 * i + 3] = cvt<dst_t>(d * c.y);
    }
}

// TQP (Gyro-L): pair trellis; the step's 2 weights are the first pair of TQ2_T state s.
__device__ __forceinline__ float2 tqp_pair(uint32_t s) {
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = lut[x >> 21];
#if defined(__HIP_PLATFORM_AMD__)
    return __half22float2(__builtin_bit_cast(__half2, pa));
#else
    return make_float2(tq_h2f(pa & 0xFFFFu), tq_h2f(pa >> 16));
#endif
}
// one 256-value call = two 128-blocks; thread tid decodes block tid/16, lane (tid>>1)&7, steps
// 8*l + 4*half .. +3 (8 values, 2 per step)
template<int TY, typename dst_t>
__device__ void dq_tqp(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int blk = tid >> 4, l = (tid >> 1) & 7, half = tid & 1;
    const auto* b = (const typename TqInfo<TY>::block_t*) vx + 2 * ibs + blk;
    const float d = tq_h2f(b->d);
    uint32_t s[8];
    tqp_states8_cheap<TY>(b->qs, l, s);
    dst_t* y = yy + blk * 128 + 16 * l + 8 * half;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = tqp_pair(s[4 * half + i]);
        y[2 * i + 0] = cvt<dst_t>(d * a.x);
        y[2 * i + 1] = cvt<dst_t>(d * a.y);
    }
}

// Every type below must also be in is_iq() (BF16: embed_type_supported): the host entry points refuse the others,
// so the default is unreachable.
template<typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case 16: dq_iq2_xxs(vx, ibs, y, tid); break;
        case 17: dq_iq2_xs(vx, ibs, y, tid); break;
        case 18: dq_iq3_xxs(vx, ibs, y, tid); break;
        case 20: dq_iq4_nl(vx, ibs, y, tid); break;
        case 21: dq_iq3_s(vx, ibs, y, tid); break;
        case 22: dq_iq2_s(vx, ibs, y, tid); break;
        case 29: dq_iq1_m(vx, ibs, y, tid); break;
        case 23: dq_iq4_xs(vx, ibs, y, tid); break;
        case 10: dq_q2_k(vx, ibs, y, tid); break;
        case 11: dq_q3_k(vx, ibs, y, tid); break;
        case 42: dq_q2_0(vx, ibs, y, tid); break;
        case 12: dq_q4_k(vx, ibs, y, tid); break;
        case 13: dq_q5_k(vx, ibs, y, tid); break;
        case 14: dq_q6_k(vx, ibs, y, tid); break;   // the Q6K_EXPERTS kernels, and the token embedding (Gyro-S)
        case 7: dq_q5_1(vx, ibs, y, tid); break;
        case 6: dq_q5_0(vx, ibs, y, tid); break;
        case 2: dq_q4_0(vx, ibs, y, tid); break;
        case 3: dq_q4_1(vx, ibs, y, tid); break;
        case 40: dq_nvfp4(vx, ibs, y, tid); break;
        case 8: dq_q8_0(vx, ibs, y, tid); break;
        case 30: dq_bf16(vx, ibs, y, tid); break;
        case 144: dq_tq<144>(vx, ibs, y, tid); break;
        case 145: dq_tq<145>(vx, ibs, y, tid); break;
        case 146: dq_tq<146>(vx, ibs, y, tid); break;
        case 147: dq_tqp<147>(vx, ibs, y, tid); break;
        case 148: dq_tqp<148>(vx, ibs, y, tid); break;
        case 149: dq_tqp<149>(vx, ibs, y, tid); break;
        default: break;
    }
}

__device__ __forceinline__ void iq_syncwarp() {
#if defined(__HIP_PLATFORM_AMD__)
    __builtin_amdgcn_wave_barrier();
#else
    __syncwarp();
#endif
}


#if defined(__HIP_PLATFORM_AMD__)
// RX 7800 XT (gfx1101) Wave32: (32, 16) caps VGPRs at ~32/thread across the 27-type dq_dispatch switch;
// (32, 4) keeps high occupancy while preventing VGPR scratch spills.
#define STRATA_IQ_DQ_LAUNCH_BOUNDS __launch_bounds__(32, 4)
#else
#define STRATA_IQ_DQ_LAUNCH_BOUNDS __launch_bounds__(32, 16)
#endif
// flat: superblock i -> y + 256 i
template<typename dst_t>
__global__ void STRATA_IQ_DQ_LAUNCH_BOUNDS dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y,
                                    const float* __restrict__ scale) {
    const int64_t i = blockIdx.x;
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, threadIdx.x);
    if (scale != nullptr) {       // NVFP4 down: s_down (the weights stay in FP16's normal range)
        iq_syncwarp();
        const float sc = ld_f32_u((const uint8_t*) scale);
        for (int k = 0; k < 8; ++k) {
            const int j = threadIdx.x * 8 + k;
            y[i * QK_K + j] = cvt<dst_t>((float) y[i * QK_K + j] * sc);
        }
    }
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
__global__ void STRATA_IQ_DQ_LAUNCH_BOUNDS dequant_gu_kernel(int ty, const void* __restrict__ gate, const void* __restrict__ up, int64_t per_row,
                                  __half* __restrict__ y, const float* __restrict__ tail) {
    const int64_t i = blockIdx.x;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    __half* dst = y + ((2 * r + parity) * per_row + c) * QK_K;
    dq_dispatch<__half>(ty, parity ? up : gate, i, dst, threadIdx.x);
    if (tail != nullptr) {        // NVFP4: gate * s_gate, up * s_up (s_down on the down output: FP16 would underflow)
        iq_syncwarp();
        const float sc = ld_f32_u((const uint8_t*) tail + (parity ? 4u : 0u));
        for (int k = 0; k < 8; ++k) {
            const int j = threadIdx.x * 8 + k;
            dst[j] = __float2half(__half2float(dst[j]) * sc);
        }
    }
}

// the types dq_dispatch dequantizes
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
#ifdef STRATA_Q6K_EXPERTS
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40 || t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149;
#else
           t == 12 || t == 13 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40 || t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149;
#endif
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define STRATA_QK(T) case T: return Fmt<T>::qk;
        STRATA_GU_FMTS(STRATA_QK)
#undef STRATA_QK
        default: return 0;
    }
}
// the calls a gate/up row of n_embd values takes (Fmt<T>::ipb per qk values); 0 for a type outside the list
int gu_calls(int t, int64_t n_embd) {
    switch (t) {
#define STRATA_GC(T) case T: return (int) ((n_embd / Fmt<T>::qk) * Fmt<T>::ipb);
        STRATA_GU_FMTS(STRATA_GC)
#undef STRATA_GC
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define STRATA_QK(T) case T: return Fmt<T>::qk;
        STRATA_D_FMTS(STRATA_QK)
#undef STRATA_QK
        default: return 0;
    }
}
bool gu_split(int t) {
    switch (t) {
#define STRATA_SP(T) case T: return kSplit<T> && !split_off<T>();
        STRATA_GU_FMTS(STRATA_SP)
#undef STRATA_SP
        default: return false;
    }
}
bool d_split(int t) {
    switch (t) {
#define STRATA_DSP(T) case T: return kSplit<T> && !split_off<T>();
        STRATA_D_FMTS(STRATA_DSP)
#undef STRATA_DSP
        default: return false;
    }
}
int d_calls(int t, int64_t n_ff) {
    switch (t) {
#define STRATA_DC(T) case T: return (int) ((n_ff / Fmt<T>::qk) * Fmt<T>::ipb);
        STRATA_D_FMTS(STRATA_DC)
#undef STRATA_DC
        default: return 0;
    }
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
bool env_eq1(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}
// STRATA_OLD_IQ_MMVQ=1 keeps the per-column kernels (bitwise equal to the new ones; kept for A/B timing)
bool g_old_kernels = env_on("STRATA_OLD_IQ_MMVQ");
bool g_no_sub16_gu = env_on("STRATA_NO_SUB16_GU");
// PR #8517 runtime opt-in (default OFF, ΔKLD=0.0): bit-exact 16-lane gate/up (n_embd=2048) & 8-lane down (n_ff=512) sub-warp paths for Qwen4.
bool g_qwen4_subwarp = env_on("STRATA_QWEN4_SUBWARP");
// STRATA_IQ_STAGE_GRID=0 disables staging 64-bit i-quant codebook tables into shared memory
bool g_stage_grid = [] {
    const char* v = std::getenv("STRATA_IQ_STAGE_GRID");
    return v == nullptr || v[0] == '\0' || v[0] != '0';
}();
// The single-matrix mmvq (128-thread blocks, one per 4 rows) pays the 2-8 KB staging per block: on the RTX 5070 its
// IQ2_XS / IQ2_S / IQ1_M calls were 10-20% slower staged at 3-8 columns (iq_multi_parity --bench), while the grouped
// expert kernels gain.  So mmvq stages only with STRATA_IQ_STAGE_GRID_MMVQ=1 (bitwise the same either way).
bool g_stage_grid_mmvq = g_stage_grid && env_eq1("STRATA_IQ_STAGE_GRID_MMVQ");
// IQ3_XXS's and IQ3_S's codebooks and sign-mask tables staged in shared memory by the grouped expert kernels (the
// single-matrix mmvq does not): bitwise the same either way.  OPT-IN: STRATA_IQ_STAGE_TABLES=1.  The PR (#1424) made it
// the default on compute capability 6.0 (GP100: no __dp4a, these kernels decode-bound at 70-140 GB/s); on a Tesla P100
// (IQ3_XXS and IQ3_S packs, 5-6 interleaved pairs each) the decode was 0.97-1.03x of the unstaged kernels, noise, so
// it is not on by default.  On an RTX 3090 Ti, forced on, the IQ3_S layers took 3-13% longer.
bool stage_tables_on() {
    if (!g_stage_grid) return false;
    static std::atomic<int> cache{-1};
    int val = cache.load(std::memory_order_relaxed);
    if (val < 0) {
        val = env_on("STRATA_IQ_STAGE_TABLES") ? 1 : 0;
        cache.store(val, std::memory_order_relaxed);
    }
    return val != 0;
}

// The trellis types (Gyro: TQ2_T / TQK6 / TQK7) read a 4 KB int8 codebook with 8 random lookups per 16 weights.  The
// grouped expert kernels stage it in shared memory on compute capability 6.0 (Tesla P100: no dp4a, ~28 ALU ops per
// weight in the decode, the global lookups are replayed per distinct line) and leave it in global memory elsewhere
// (the newer cards' L1 absorbs it).  STRATA_TQ_STAGE=1 / 0 forces it either way; bitwise the same result both ways.
bool tq_stage_on() {
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const char* v = std::getenv("STRATA_TQ_STAGE");
        env = (v != nullptr && v[0] != '\0') ? (v[0] != '0' ? 1 : 0) : -1;
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env == 1 && g_stage_grid;
#if defined(__HIPCC__)
    return false;
#else
    if (!g_stage_grid) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    const IqDevProps* dp = iq_dev_props(dev);
    return dp != nullptr && dp->major * 10 + dp->minor < 61;
#endif
}
// Everywhere but cc 6.0 (tq_stage_on) the trellis kernels stage the codebook too, and the 160-dot gate/up rows are 8-lane rows (4 per
// warp, 32 per block, row_dot_160_sub8) while the down rows are the staged 8-lane rows above: on an RTX 3060 (Gyro-M, 24 groups of one
// token) gate/up 221 -> 140 us and down 182 -> 86 us.  Bitwise the same sums as before.  STRATA_TQ_STAGE=0 or STRATA_TQ_SUB8=0 turn it off
// (CUDA only: the AMD builds keep the old kernels), STRATA_IQ_STAGE_GRID=0 as for every staged table.
bool tq_sub8_on() {
#if defined(__HIPCC__)
    return false;
#else
    static std::atomic<int> env_cache{-1};
    int allow = env_cache.load(std::memory_order_relaxed);
    if (allow < 0) {
        const char* vs = std::getenv("STRATA_TQ_STAGE");
        const char* v8 = std::getenv("STRATA_TQ_SUB8");
        allow = (!(vs != nullptr && vs[0] == '0') && !(v8 != nullptr && v8[0] == '0')) ? 1 : 0;
        env_cache.store(allow, std::memory_order_relaxed);
    }
    return allow != 0 && g_stage_grid && !g_no_sub16_gu && !tq_stage_on();
#endif
}
// row chunks per block of the staged trellis gate/up and down kernels (STRATA_TQ_ROWCH, default 4)
int tq_row_chunks() {
    static std::atomic<int> cache{-1};
    int val = cache.load(std::memory_order_relaxed);
    if (val < 0) {
        const char* v = std::getenv("STRATA_TQ_ROWCH");
        int k = 4;
        if (v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end != v) k = static_cast<int>(parsed);
        }
        val = k < 1 ? 1 : k > 32 ? 32 : k;
        cache.store(val, std::memory_order_relaxed);
    }
    return val;
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
void launch_mmvq_multi_nc(dim3 grid, dim3 block, cudaStream_t s, const uint8_t* W, size_t rb, const block_q8_1* X,
                          float* y, int n_in, int n_out, int ncols) {
    switch (ncols) {
        case 1: mmvq_multi_kernel<TY, 1, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 1); break;
        case 2: mmvq_multi_kernel<TY, 2, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 2); break;
        case 3: mmvq_multi_kernel<TY, 3, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 3); break;
        case 4: mmvq_multi_kernel<TY, 4, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 4); break;
        case 5: mmvq_multi_kernel<TY, 5, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 5); break;
        case 6: mmvq_multi_kernel<TY, 6, STAGE_GRID, true><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, 6); break;
        default:
            if (ncols <= 1) mmvq_multi_kernel<TY, 1, STAGE_GRID, false><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
            else mmvq_multi_kernel<TY, 8, STAGE_GRID, false><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
            break;
    }
}

template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    if constexpr (!kSplit<TY>) mmvq_kernel<TY><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
    else if (g_old_kernels || split_off<TY>()) mmvq_kernel<TY><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
    else if constexpr (kStageIqGrid<TY>) {
        if (!g_stage_grid_mmvq) {
            launch_mmvq_multi_nc<TY, false>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
            return;
        }
        launch_mmvq_multi_nc<TY, true>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
    } else {
        launch_mmvq_multi_nc<TY, false>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
    }
}


// ---------------------------------------------------------------- S26 STRATA_EXPERT_V2=1 (opt-in): IQ3_S gate/up + IQ4_NL down
// Bitwise equal to native_gu_multi_kernel / native_down_multi_kernel (S26 harness, real UD-IQ4_XS expert blobs, T 1-3,
// memcmp of every output): each row's lane sums and warp_sum are the same; a warp interleaves RPW rows (more loads in
// flight) and reads the chunk's activation rows from LDS and, for IQ3_S, the grid table from LDS (the same values).
#if defined(__HIPCC__)
#define STRATA_NT_LOAD(p) __builtin_nontemporal_load(p)
#else   // (opt-in S26 kernels, AMD-tuned: a CUDA build compiles them with plain loads)
#define STRATA_NT_LOAD(p) (*(p))
#endif
template<bool NT> __device__ __forceinline__ int ld16i(const uint16_t* p) {
    if constexpr (NT) return (int) STRATA_NT_LOAD(p); else return (int) *p;
}
template<bool NT> __device__ __forceinline__ int ldb2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = ld16i<NT>(x16 + 2 * i32 + 0) << 0;
    x32 |= ld16i<NT>(x16 + 2 * i32 + 1) << 16;
    return x32;
}
template<bool NT> __device__ __forceinline__ int ld8i(const uint8_t* p) {
    if constexpr (NT) return (int) STRATA_NT_LOAD(p); else return (int) *p;
}
template<bool NT> __device__ __forceinline__ float ldhalf(const half* p) {
    return __half2float(__ushort_as_half((unsigned short) ld16i<NT>(reinterpret_cast<const uint16_t*>(p))));
}
template<int TY, bool NT> struct S26Split;
template<bool NT> struct S26Split<21, NT> {   // IQ3_S: Split<21>::load with the loads made explicit
    using W = Split<21>::W;
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(ldb2<NT>(bq3->qs, iqs + 0), ldb2<NT>(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = ld8i<NT>(bq3->qh + iqs / 2);
        const int signs_packed_32 = ldb2<NT>(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
#if defined(__HIP_PLATFORM_AMD__)
            const uint32_t s8 = signs_packed_8[l0 / 2];
            r.g[l0 + 0] = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.x), s8 & 0xFu);
            r.g[l0 + 1] = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.y), s8 >> 4);
#else
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        }
        r.ls = 1 + 2 * ((ld8i<NT>(bq3->scales + iqs / 4) >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = ldhalf<NT>(&bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ b, int iqs) { return Split<21>::apply(r, b, iqs); }
};
template<bool NT> struct S26Split<20, NT> {   // IQ4_NL
    using W = Split<20>::W;
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(ldb2<NT>(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = ldhalf<NT>(&bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ b, int iqs) { return Split<20>::apply(r, b, iqs); }
};

// S26 v13+: v6 (4 interleaved rows per warp) with the IQ3_S grid table (LT) and / or the chunk's activation rows (LX)
// read from LDS: the same table values and the same q8_1 bytes, so the same arithmetic and bits.
struct S26IQ3S {   // Split<21>::load with the grid from `grid` (LT) or iq3s_grid itself
    using W = Split<21>::W;
    template<bool LT = true>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const uint64_t qs64 = get_u64_nt_t<true>(bq3->qs + 4 * iqs);
        const uint32_t qs_0 = static_cast<uint32_t>(qs64);
        const uint32_t qs_1 = static_cast<uint32_t>(qs64 >> 32);
        const int qh = get_u8_nt_t<true>(bq3->qh + iqs / 2);
        const uint32_t signs_u32 = static_cast<uint32_t>(get_int_b2_nt_t<true>(bq3->signs, iqs / 2));
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_0 : qs_1;
            const int bshift = (l0 & 2) * 8;
            const int i0 = ((qw >> bshift) & 0xFFu) | ((qh << (8 - l0)) & 0x100);
            const int i1 = ((qw >> (bshift + 8)) & 0xFFu) | ((qh << (7 - l0)) & 0x100);
            const int2 grid_pos = LT ? make_int2(grid[i0], grid[i1]) : make_int2(iq3s_grid[i0], iq3s_grid[i1]);
            const uint32_t s8 = (signs_u32 >> (4 * l0)) & 0xFFu;
#if defined(__HIP_PLATFORM_AMD__)
            r.g[l0 + 0] = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.x), s8 & 0xFu);
            r.g[l0 + 1] = iq_sign_negate_4_odd(static_cast<uint32_t>(grid_pos.y), s8 >> 4);
#else
            const int signs0 = __vcmpne4(((s8 & 0x03) << 7) | ((s8 & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((s8 & 0x30) << 3) | ((s8 & 0xC0) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
};

constexpr int S26_XMAX = 2560 / 32;   // q8_1 blocks of one activation row (n_embd 2560)

// S26 BAL: step I of a warp's RPW x NI items (item p = 32 I + lane): rows QA / QB (lanes >= THR take QB)
template<int I, int NI, int RPW> struct S26Bal {
    static constexpr int P0 = 32 * I, QA = P0 / NI, QB0 = (P0 + 31) / NI, QB = QB0 < RPW ? QB0 : RPW - 1;
    static constexpr int THR = (QA + 1) * NI - P0;
    static_assert(NI >= 32, "a step spans at most two rows");
};

template<bool LT, bool LX, int RPW, bool SL = false, bool TS = false>
__global__ void __launch_bounds__(256, 2) s26_gu_l_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    __shared__ __align__(16) uint32_t s_grid[LT ? 512 : 1];
    __shared__ __align__(16) block_q8_1 s_x[LX ? GRP_NC * S26_XMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    if constexpr (LT)
        for (int i = threadIdx.x; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * GU_ROWS * RPW + warp;
    const bool live = row0 + GU_ROWS * (RPW - 1) < 2 * L.n_ff;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
    int rr[RPW];
    bool upq[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int row = row0 + q * GU_ROWS;
        upq[q] = row >= L.n_ff;
        rr[q] = upq[q] ? row - (int) L.n_ff : row;
        wr[q] = blob + (upq[q] ? L.up_off : 0) + (size_t) rr[q] * L.gu_row;
    }
    const uint32_t* grid = LT ? s_grid : reinterpret_cast<const uint32_t*>(iq3s_grid);
    const int nb = (int) (L.n_embd / 256), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* xbase = xq;
        int off[GRP_NC];
        if constexpr (LX) {
            if (e > e0) iq_sync_lds();   // the previous chunk is done with s_x
            for (int i = threadIdx.x; i < n * xb; i += 256) {
                const int c = i / xb, j = i - c * xb;
                memcpy(&s_x[c * S26_XMAX + j], &xq[(size_t) ent_tok[e + c] * xb + j], sizeof(s_x[0]));
            }
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_XMAX;
            xbase = s_x;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
        }
        if constexpr (LX) iq_sync_lds();   // s_grid / s_x ready
        else if constexpr (LT) { if (e == e0) iq_sync_lds(); }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * 8; k += 32) {
            const int kbx = k / 8, iqs = 2 * (k % 8);
            Split<21>::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) { if constexpr (SL && !LT) w[q] = S26Split<21, false>::load(wr[q], kbx, iqs); else w[q] = S26IQ3S::load<LT>(wr[q], kbx, iqs, grid); }
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += Split<21>::apply(w[q], xbase + off[c] + kbx * 8, iqs);
        }
        if constexpr (TS) {   // S26: all RPW x GRP_NC sums in one transposed butterfly (bitwise the same sums)
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC) {
                const int c = j % GRP_NC;
#pragma unroll
                for (int q = 0; q < RPW; ++q)
                    if (j / GRP_NC == q && c < n) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = sum;
            }
            continue;
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = s[q][c];
    }
}

constexpr int S26_HMAX = 640 / 32;    // q8_1 blocks of one SwiGLU row (n_ff 640)

template<bool LX, int RPW, bool SL = false, bool TS = false, int BAL = 0>
__global__ void __launch_bounds__(256, 2) s26_down_l_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                         float* __restrict__ out) {
    __shared__ __align__(16) block_q8_1 s_h[LX ? GRP_NC * S26_HMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 * RPW + warp;
    const bool live = r0 + 8 * (RPW - 1) < L.n_embd;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) wr[q] = blob + L.down_off + (size_t) (r0 + 8 * q) * L.d_row;
    const int nb = (int) (L.n_ff / 32), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* hbase = hq;
        int off[GRP_NC];
        if constexpr (LX) {
            if (e > e0) iq_sync_lds();
            for (int i = threadIdx.x; i < n * hb; i += 256) {
                const int c = i / hb, j = i - c * hb;
                memcpy(&s_h[c * S26_HMAX + j], &hq[(size_t) (e + c) * hb + j], sizeof(s_h[0]));
            }
            iq_sync_lds();
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_HMAX;
            hbase = s_h;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        if constexpr (BAL > 0) {   // S26: 5 items per lane instead of 8 / 4, in BAL groups (loads first)
            constexpr int NI = 2 * S26_HMAX, IT = RPW * NI / 32;
            static_assert(RPW * NI % 32 == 0, "whole steps");
            auto group = [&]<int G0, int... J>(std::integer_sequence<int, J...>) {
                Split<20>::W w[sizeof...(J)];
                int kk[sizeof...(J)];
                bool hh[sizeof...(J)];
                ([&] {
                    using B = S26Bal<G0 + J, NI, RPW>;
                    hh[J] = B::QB != B::QA && lane >= B::THR;
                    kk[J] = B::P0 + lane - (hh[J] ? B::QB : B::QA) * NI;
                    const uint8_t* rp = hh[J] ? wr[B::QB] : wr[B::QA];
                    if constexpr (SL) w[J] = S26Split<20, false>::load(rp, kk[J] / 2, 2 * (kk[J] % 2));
                    else w[J] = Split<20>::load(rp, kk[J] / 2, 2 * (kk[J] % 2));
                }(), ...);
                ([&] {
                    using B = S26Bal<G0 + J, NI, RPW>;
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n) {
                            const float v = Split<20>::apply(w[J], hbase + off[c] + kk[J] / 2, 2 * (kk[J] % 2));
                            if (hh[J]) s[B::QB][c] += v; else s[B::QA][c] += v;
                        }
                }(), ...);
            };
            constexpr int G = (IT + BAL - 1) / BAL;
            [&]<int... Q>(std::integer_sequence<int, Q...>) {
                (group.template operator()<Q * G>(std::make_integer_sequence<int, (IT - Q * G < G ? IT - Q * G : G)>{}), ...);
            }(std::make_integer_sequence<int, BAL>{});
        } else
        for (int k = lane; k < nb * 2; k += 32) {
            const int kbx = k / 2, iqs = 2 * (k % 2);
            Split<20>::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) { if constexpr (SL) w[q] = S26Split<20, false>::load(wr[q], kbx, iqs); else w[q] = Split<20>::load(wr[q], kbx, iqs); }
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += Split<20>::apply(w[q], hbase + off[c] + kbx, iqs);
        }
        if constexpr (TS) {   // S26: all RPW x GRP_NC sums in one transposed butterfly (bitwise the same sums)
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            const int q = j / GRP_NC, c = j % GRP_NC;
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC && c < n)
                out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = sum;
            continue;
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = s[q][c];
    }
}


// S26: swiglu_entries_kernel + quantize_q8_1_kernel in one launch (the same h expression, then the same block quantizer,
// contraction off so the product cannot fuse into the first sum); h is still written (it is the scratch the old pair used)
__global__ void __launch_bounds__(256, 4) s26_swiglu_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                       block_q8_1* __restrict__ y, long long n) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: whole warps only
    const float g = gate[i];
#if defined(__HIPCC__)
    const float xi = (g / (1.0f + __expf(-g))) * up[i];
#else
    const float xi = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);   // nvcc ignores the clang pragma: the product is rounded by hand, as swiglu_q8_1_entries_kernel does (#5100)
#endif
    h[i] = xi;
    float amax = fabsf(xi), sum = xi;
    amax = ::strata::core::wave32_reduce_max_f32(amax);
    sum = ::strata::core::wave32_reduce_sum_f32(sum);
    const float d = q8_1_finite(amax / 127.0f);   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);   // #606: clamped scale/sum (the S26 path bypassed the finite helper)
}
template<bool LT, bool LX, int RG, int RD, bool SL = false, bool FQ = false, bool TS = false, int BD = 0>
void s26_launch_l(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                  const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                  const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    if (cap_groups <= 0 || nh <= 0 || L.n_ff <= 0 || L.n_embd <= 0) return;
    const dim3 ggu((unsigned) ((2 * L.n_ff + GU_ROWS * RG - 1) / (GU_ROWS * RG)), (unsigned) cap_groups);
    s26_gu_l_kernel<LT, LX, RG, SL, TS><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    if (FQ) {
        s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
    } else {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    }
    const dim3 gd((unsigned) ((L.n_embd + 8 * RD - 1) / (8 * RD)), (unsigned) cap_groups);
    s26_down_l_kernel<LX, RD, SL, TS, BD><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
}  // namespace
