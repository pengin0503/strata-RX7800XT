// The reference chunk arithmetic, included verbatim by both schedules.
// The query and cell-row arrays have been staged; both schedules keep
// the exact same cell order and destination partial slot.
    STRATA_HIP_LDS_BARRIER();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            // Bit-exact 5-level online butterfly stack (15 VGPRs instead of a[HPT][32]=96 VGPRs, -81 VGPRs/thread):
            // Iterating m=0..31 in 5-bit-reversed order visits leaves in exact butterfly reduction order
            // (pairs (l, l+16), then (l, l+8), ..., (0, 1)) with identical left-to-right FP32 addition order.
            const long long row_c = srow[c];
            float k_sc[4];
            const int8_t* k_q_row = nullptr;
            if constexpr (KV_MODE == 1 || KV_MODE == 3 || KV_MODE == 4) {
                static_assert(HD / KV_Q8_GROUP == 4, "LANE_CELL hoisted Q8 k_scale assumes 4 groups per head");
                const uint2 raw_sc = kv_load_u2<NT_KV>(reinterpret_cast<const uint2*>(p.k_scale + row_c * (HD / KV_Q8_GROUP)));
                const uint16_t* sb = reinterpret_cast<const uint16_t*>(&raw_sc);
                k_sc[0] = __half2float(__ushort_as_half(sb[0]));
                k_sc[1] = __half2float(__ushort_as_half(sb[1]));
                k_sc[2] = __half2float(__ushort_as_half(sb[2]));
                k_sc[3] = __half2float(__ushort_as_half(sb[3]));
                k_q_row = p.k_q + row_c * HD;
            }
            float st[HPT][5];
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                const int l = ((m & 1) << 4) | ((m & 2) << 2) | (m & 4) | ((m & 8) >> 2) | ((m & 16) >> 4);
                float k8[8];
                if constexpr (KV_MODE == 1 || KV_MODE == 3 || KV_MODE == 4) {
                    load8_q8_prescaled<false, NT_KV>(k_q_row, l * 8, k_sc[(l * 8) / KV_Q8_GROUP], k8);
                } else {
                    load8<KV_MODE, NT_KV>(p, false, row_c, l * 8, k8);
                }
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float v = dot8_q4(k8, qa, qb);
                    if ((m & 1) != 0) v = st[j][0] + v;
                    if ((m & 3) == 3) v = st[j][1] + v;
                    if ((m & 7) == 7) v = st[j][2] + v;
                    if ((m & 15) == 15) v = st[j][3] + v;
                    if (m == 31) {
                        sp[h0 + j][c] = (st[j][4] + v) * scale;
                    } else if ((m & 1) == 0) {
                        st[j][0] = v;
                    } else if ((m & 3) == 1) {
                        st[j][1] = v;
                    } else if ((m & 7) == 3) {
                        st[j][2] = v;
                    } else if ((m & 15) == 7) {
                        st[j][3] = v;
                    } else {
                        st[j][4] = v;
                    }
                }
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE, NT_KV>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = kSqSwizzle ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            part[h] = dot8_q4(k8, qa, qb);
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12<false>(part, lane);
        const int head = head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE, NT_KV>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = kSqSwizzle ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            const float s = warp_sum(dot8_q4(k8, qa, qb));
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    STRATA_HIP_LDS_BARRIER();
#if !defined(STRATA_MTP_PRESERVE_QUERY_TILE)
    // R28: Alias cell-major spt[CHUNK][G] and hoisted V-scales sv_scale into dead sq[G][HD] (zero extra LDS/barriers).
    constexpr int kVScGroups = (KV_MODE == 1 || KV_MODE == kKvModeFp8) ? (HD / KV_Q8_GROUP) : ((KV_MODE >= 2) ? (HD / QK4_0) : 0);
    static_assert(CHUNK * G + kVScGroups * CHUNK <= G * HD, "spt + sv_scale exceeds dead sq LDS");
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    float (*const sv_scale)[CHUNK] = reinterpret_cast<float (*)[CHUNK]>(&sq[0][0] + CHUNK * G);
#else
    // The tiled schedule supplies physically separate value-phase arrays.
    float (*const spt)[G] = tiles.score_rows();
    float (*const sv_scale)[CHUNK] = tiles.scale_groups();
#endif
    if constexpr (KV_MODE >= 1) stage_v_scales_lds<KV_MODE, NT_KV>(p, srow, n_here, t, sv_scale);
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    const bool valid_a = (lane < n_here && srow[lane] >= 0);
    const bool valid_b = (lane + 32 < n_here && srow[lane + 32] >= 0);
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = valid_a ? safe_expf_fast(a - m) : 0.0f;
        const float eb = valid_b ? safe_expf_fast(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[(size_t) slot * G + h] = isfinite(m) ? m : -FLT_MAX; part_l[(size_t) slot * G + h] = isfinite(l) ? l : 0.0f; }
    }
    STRATA_HIP_LDS_BARRIER();
    // values: thread t owns dimension t for all G heads (4-cell batched V loads, broadcast float4 spt fold, prescaled V).
    const int vsc_idx = (KV_MODE == 1 || KV_MODE == kKvModeFp8) ? (t / KV_Q8_GROUP) : (t / QK4_0);
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) {
            for (int k = 0; k < 4; ++k) {
                const long long rk = srow[c + k];
                if (rk < 0) continue;
                const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c + k] : 0.0f;
                const float vk = load_v1_prescaled<KV_MODE, NT_KV>(p, rk, t, sc);
                fold_cell<G>(acc, spt[c + k], vk);
            }
            continue;
        }
        const float4 ds = (KV_MODE >= 1) ? *reinterpret_cast<const float4*>(&sv_scale[vsc_idx][c]) : make_float4(0.f, 0.f, 0.f, 0.f);
        float v0, v1, v2, v3;
        load_v4_prescaled<KV_MODE, NT_KV>(p, r0, r1, r2, r3, t, ds, v0, v1, v2, v3);
        fold_cell<G>(acc, spt[c + 0], v0);
        fold_cell<G>(acc, spt[c + 1], v1);
        fold_cell<G>(acc, spt[c + 2], v2);
        fold_cell<G>(acc, spt[c + 3], v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c] : 0.0f;
        const float v = load_v1_prescaled<KV_MODE, NT_KV>(p, srow[c], t, sc);
        fold_cell<G>(acc, spt[c], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
