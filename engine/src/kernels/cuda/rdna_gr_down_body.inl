// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Shared Swift Down projection, preserving both legacy entry points and the
// same dot/reduction order after either form of input staging.
    __shared__ __align__(16) float xs[T][H];
    __shared__ __align__(16) float sq[WV][T];
    static_assert(sizeof(xs) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    static_assert(LR % RW == 0 && HC % RW == 0); // no wave straddles an active row boundary
    const int first_row = (Pair ? hc_down_pair::first_row(rg, wv, RW, hc_down_pair::wave_count(true))
                                   : (rg * WV + wv) * RW);
    const int active_rows = m.a[0].w_inject ? PR : LR;
    const bool active = first_row < active_rows;
    static_assert(!Q8Down || (T == 1 && Staged && !Pair && D == 8192 && H == 1024 && LR == 256));
    // A wave's two rows are entirely within Down or entirely within
    // injection (256 and 4 both divide by RW). Injection stays BF16.
    const bool compressed = Q8Down && first_row < LR;
    uint4 wv4[RW][HQ];
    uint2 code[RW][HQ];
    float scale[RW][HQ];
    if (active) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = first_row + r;
            if constexpr (Q8Down) {
                if (compressed) {
                    const auto* sc = reinterpret_cast<const uint16_t*>(exact_down + LR * D);
#pragma unroll
                    for (int q = 0; q < HQ; ++q) {
                        const size_t off = hc_exact_q8::down_offset(row, slice, q, lane);
                        code[r][q] = ntload2(reinterpret_cast<const uint2*>(exact_down + off));
                        // One reader per quad; the broadcast stays within
                        // the original wave, which owns one whole row.
                        const uint32_t own = (lane & 3) == 0 ? __ldg(sc + off / 32) : 0u;
                        const uint16_t bits = uint16_t(__builtin_amdgcn_update_dpp(0, own, 0x00, 0xf, 0xf, false));
                        scale[r][q] = __half2float(__ushort_as_half(bits));
                    }
                    continue;
                }
            }
            const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D
                                              : m.a[0].w_inject + (size_t) (row - LR) * D;
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    if constexpr (Staged) {
        static_assert(T <= 3 && RW == 2 && (!Pair || T == 1) && H == TH * 4);
        if (!Pair || hc_down_pair::stage_lane(true, t)) {
#pragma unroll
            for (int k = 0; k < T; ++k)
                reinterpret_cast<float4*>(xs[k])[t] = __ldg(reinterpret_cast<const float4*>(m.a[k].R + slice * H) + t);
        }
        STRATA_HIP_LDS_BARRIER();
    } else {
        stage_down_xs<T, Pair>(m, xs, sq, rg, slice);
    }
    // All threads must participate in the staging barrier. Only after it
    // may an entire inactive wave (no weights initialized) leave the grid.
    if (!active) return;
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) {
                b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]);
                b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]);
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if constexpr (Q8Down) {
                    if (compressed) {
                        acc0[r] = dot8_exact_q8(code[r][q], scale[r][q], a0, a1, acc0[r]);
                        continue;
                    }
                }
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                if (two) acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (Pair ? hc_down_pair::first_row(rg, wv, RW, hc_down_pair::wave_count(true))
                                   : (rg * WV + wv) * RW) + r;
            const float v0 = wsum(acc0[r]);
            if (lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (two) {
                const float v1 = wsum(acc1[r]);
                if (lane == 1) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
            }
        }
    }
