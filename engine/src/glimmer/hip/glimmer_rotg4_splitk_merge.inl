// Shared ascending per-query split merge (one inverse WHT).
    const float sgn_v0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltVO);
    const float sgn_v1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltVO);
    const float sgn_v2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltVO);
    const float sgn_v3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltVO);
#pragma unroll
    for (uint32_t qi = 0u; qi < kMergeQueries; ++qi) {
      float mr = -1e30f;
      float lr = 0.0f;
      float ar[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const size_t base_idx = (static_cast<size_t>(row+qi/4u) * KV2B_NUM_Q_HEADS + (qh_base + qi%4u)) * num_splits;
      for (uint32_t s = 0u; s < num_splits; ++s) {
        const size_t idx = base_idx + s;
        const float ls = part_l[idx];
        if (!(ls > 0.0f) || !isfinite(ls)) continue;
        const float ms = part_m[idx];
        const size_t a_off = idx * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
        const float pa0 = part_a[a_off + 0];
        const float pa1 = part_a[a_off + 1];
        const float pa2 = part_a[a_off + 2];
        const float pa3 = part_a[a_off + 3];
        if (lr <= 0.0f) {
          mr = ms; lr = ls;
          ar[0] = pa0; ar[1] = pa1; ar[2] = pa2; ar[3] = pa3;
        } else {
          const float mn = fmaxf(mr, ms);
          const float w0 = exp2f(mr - mn);
          const float w1 = exp2f(ms - mn);
          lr = lr * w0 + ls * w1;
          ar[0] = fmaf(pa0, w1, ar[0] * w0);
          ar[1] = fmaf(pa1, w1, ar[1] * w0);
          ar[2] = fmaf(pa2, w1, ar[2] * w0);
          ar[3] = fmaf(pa3, w1, ar[3] * w0);
          mr = mn;
        }
      }
      if (lr > 0.0f) {
        rotg4::wht128_warp(ar, lane);
        ar[0] *= sgn_v0; ar[1] *= sgn_v1; ar[2] *= sgn_v2; ar[3] *= sgn_v3;
        const float m_new = fmaxf(m_max[qi], mr);
        const float a_hot = exp2f(m_max[qi] - m_new);
        const float a_cld = exp2f(mr - m_new);
        l_sum[qi] = l_sum[qi] * a_hot + lr * a_cld;
        o[qi][0] = fmaf(ar[0], a_cld, o[qi][0] * a_hot);
        o[qi][1] = fmaf(ar[1], a_cld, o[qi][1] * a_hot);
        o[qi][2] = fmaf(ar[2], a_cld, o[qi][2] * a_hot);
        o[qi][3] = fmaf(ar[3], a_cld, o[qi][3] * a_hot);
        m_max[qi] = m_new;
      }
    }
