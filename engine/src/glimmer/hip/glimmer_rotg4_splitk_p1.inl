// Shared kernel body; included inside the original and prepared-Q entrypoints.
  if (q_in == nullptr || part_a == nullptr || part_m == nullptr || part_l == nullptr ||
      base_pos == nullptr || *base_pos < 0 || num_splits == 0u) return;

  const uint32_t kvh  = static_cast<uint32_t>(blockIdx.x);
  const uint32_t by   = static_cast<uint32_t>(blockIdx.y);
  const uint32_t s    = static_cast<uint32_t>(blockIdx.z);
  const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  if (kvh >= KV2B_NUM_KV_HEADS || s >= num_splits || wave >= 8u) return;

  const uint32_t r_in_blk = wave >> 2u;  // 0 or 1
  const uint32_t q_grp    = wave & 3u;   // 0..3
  const uint32_t qh_base  = kvh * 16u + q_grp * 4u;
  const uint32_t rows     = (total_rows != 0u) ? total_rows : (static_cast<uint32_t>(gridDim.y) * 2u);
  const uint32_t row      = by * 2u + r_in_blk;
  const bool row_valid    = (row < rows);

  constexpr uint32_t kRotG4MaxColdBlks = (458752u - KV2B_SINK_TOKENS - KV2B_RECENT_TOKENS) / KV2B_GROUP_SIZE;
  const uint32_t base = static_cast<uint32_t>(*base_pos);
  const uint32_t stored = base + (masks ? 0u : rows);
  constexpr uint32_t hot = KV2B_SINK_TOKENS + KV2B_RECENT_TOKENS;
  const uint32_t cold_blocks = min(stored > hot ? (stored - hot + 63u) / 64u : 0u, kRotG4MaxColdBlks);

  const uint32_t beg_blk = (s * cold_blocks) / num_splits;
  const uint32_t end_blk = ((s + 1u) * cold_blocks) / num_splits;

  if (beg_blk >= end_blk || k_cold_q == nullptr || v_cold_q == nullptr) {
    if (row_valid && lane == 0u) {
#pragma unroll
      for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const size_t idx = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * num_splits + s;
        part_m[idx] = -1e30f;
        part_l[idx] = 0.0f;
      }
    }
    return;
  }

  constexpr float kRcpLn2 = 1.44269504088896340736f;
  const float scale_log2 = attn_scale * kRcpLn2;

  float q[4][4];
  float m_rot[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a_rot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  if (row_valid) {
#if defined(STRATA_ROTG4_PREPARED_QUERY)
    // Scale and rotation were produced once, with the same Wave32 arithmetic.
    // Read this completely before P2 reclaims the output workspace.
#pragma unroll
    for(uint32_t qi=0;qi<4;++qi) {
      const size_t off=(static_cast<size_t>(row)*KV2B_NUM_Q_HEADS+qh_base+qi)
          *KV2B_HEAD_DIM+static_cast<size_t>(lane)*4;
#pragma unroll
      for(uint32_t d=0;d<4;++d) q[qi][d]=q_in[off+d];
    }
#else
    rotg4::load_q_scaled<4u>(q_in, row, qh_base, lane, scale_log2, q);
    const float sgn_k0 = rotg4::sign_of(lane * 4u + 0u, rotg4::kSaltKQ);
    const float sgn_k1 = rotg4::sign_of(lane * 4u + 1u, rotg4::kSaltKQ);
    const float sgn_k2 = rotg4::sign_of(lane * 4u + 2u, rotg4::kSaltKQ);
    const float sgn_k3 = rotg4::sign_of(lane * 4u + 3u, rotg4::kSaltKQ);
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
      q[qi][0] *= sgn_k0; q[qi][1] *= sgn_k1; q[qi][2] *= sgn_k2; q[qi][3] *= sgn_k3;
      rotg4::wht128_warp(q[qi], lane);
    }
#endif
  }

  __shared__ float s_k[8][4][32];
  __shared__ float s_v[8][4][32];

  const float lut_g5 = rotg4::kG5F32[lane];
  const float lut_g4 = rotg4::kG4F32[lane & 15u];
  const uint8_t* k_u8 = reinterpret_cast<const uint8_t*>(k_cold_q);
  const uint8_t* v_u8 = reinterpret_cast<const uint8_t*>(v_cold_q);

  const uint32_t beg_tok = beg_blk * KV2B_GROUP_SIZE;
  const uint32_t end_tok = end_blk * KV2B_GROUP_SIZE;

  for (uint32_t t0 = beg_tok; t0 < end_tok; t0 += 8u) {
    const uint64_t vidx = static_cast<uint64_t>(t0 + wave) * KV2B_NUM_KV_HEADS + kvh;
    float kr[4], vr[4];
    rotg4::decode_128_rot4_fast<5u>(k_u8 + vidx * 88ULL, lane, lut_g5, lut_g4, kr);
    rotg4::decode_128_rot4_fast<4u>(v_u8 + vidx * 72ULL, lane, lut_g5, lut_g4, vr);
    s_k[wave][0][lane] = kr[0]; s_k[wave][1][lane] = kr[1];
    s_k[wave][2][lane] = kr[2]; s_k[wave][3][lane] = kr[3];
    s_v[wave][0][lane] = vr[0]; s_v[wave][1][lane] = vr[1];
    s_v[wave][2][lane] = vr[2]; s_v[wave][3][lane] = vr[3];
    strata::gfx1101::isa::lds_barrier();

    if (row_valid) {
#pragma unroll
      for (uint32_t qi = 0u; qi < 4u; ++qi) {
        float d[8];
        float m_blk = -1e30f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
          float dot = q[qi][0] * s_k[ti][0][lane] + q[qi][1] * s_k[ti][1][lane] +
                      q[qi][2] * s_k[ti][2][lane] + q[qi][3] * s_k[ti][3][lane];
          dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
          d[ti] = dot;
          m_blk = fmaxf(m_blk, dot);
        }
        const float m_new = fmaxf(m_rot[qi], m_blk);
        const float alpha = exp2f(m_rot[qi] - m_new);
        l_rot[qi] *= alpha;
        a_rot[qi][0] *= alpha;
        a_rot[qi][1] *= alpha;
        a_rot[qi][2] *= alpha;
        a_rot[qi][3] *= alpha;
        m_rot[qi] = m_new;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
          const float p = exp2f(d[ti] - m_new);
          l_rot[qi] += p;
          a_rot[qi][0] = fmaf(p, s_v[ti][0][lane], a_rot[qi][0]);
          a_rot[qi][1] = fmaf(p, s_v[ti][1][lane], a_rot[qi][1]);
          a_rot[qi][2] = fmaf(p, s_v[ti][2][lane], a_rot[qi][2]);
          a_rot[qi][3] = fmaf(p, s_v[ti][3][lane], a_rot[qi][3]);
        }
      }
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (!row_valid) return;
#pragma unroll
  for (uint32_t qi = 0u; qi < 4u; ++qi) {
    const size_t idx = (static_cast<size_t>(row) * KV2B_NUM_Q_HEADS + (qh_base + qi)) * num_splits + s;
    const size_t a_off = idx * KV2B_HEAD_DIM + static_cast<size_t>(lane) * 4ULL;
    part_a[a_off + 0] = a_rot[qi][0];
    part_a[a_off + 1] = a_rot[qi][1];
    part_a[a_off + 2] = a_rot[qi][2];
    part_a[a_off + 3] = a_rot[qi][3];
    if (lane == 0u) {
      part_m[idx] = m_rot[qi];
      part_l[idx] = l_rot[qi];
    }
  }
