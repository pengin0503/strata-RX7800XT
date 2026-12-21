// Modular fragment of src/prefill/moe_fused_iq.cu: public API (native_supported, quantize_act_native, experts_native).
// Launches that took the unstaged kernel because the staging check failed (see staged_blobs_ok); 0 in a HIP build, which has no staging kernels.
int staged_blob_fallbacks() {
#if !defined(__HIPCC__)
    std::lock_guard<std::mutex> lk(g_staged_mu);
    return g_staged_fallbacks;
#else
    return 0;
#endif
}

// ERANGE-safe integer env parser for prefill MoE dispatch (zero raw atoi, strict whole-string validation).
static long long pf_iq_parse_env_ll(const char* name, long long def_val, long long lo, long long hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE || parsed < lo || parsed > hi) return def_val;
    return parsed;
}

// Lock-free atomic env caches for prefill MoE dispatch (zero hot-path std::getenv, zero static-init locks).
static int pf_iq_env_fused_tri() {
    static std::atomic<int> cached{-2};   // -2 uninit, -1 unset/empty, 0 '0', 1 '1', 2 other
    int c = cached.load(std::memory_order_relaxed);
    if (c == -2) {
        const char* v = std::getenv("STRATA_PF_FUSED");
        if (v == nullptr || v[0] == '\0') c = -1;
        else if (v[0] == '0') c = 0;
        else if (v[0] == '1') c = 1;
        else c = 2;
        cached.store(c, std::memory_order_relaxed);
    }
    return c;
}

static bool pf_iq_env_native_off() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        c = (v != nullptr && v[0] == '0') ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static int pf_iq_env_nvfp4_mode() {
    static std::atomic<int> cached{-1};   // -1 uninit, 0 unset/empty/"w4a8", 1 "w4a4", 2 other
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PREFILL_NVFP4");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "w4a8") == 0) c = 0;
        else if (std::strcmp(v, "w4a4") == 0) c = 1;
        else c = 2;
        cached.store(c, std::memory_order_relaxed);
    }
    return c;
}

#if !defined(__HIPCC__)
static int pf_iq_env_sm40() {
    static std::atomic<int> cached{-2};   // -2 uninit, -1 unset, 0 '0', 1 other
    int c = cached.load(std::memory_order_relaxed);
    if (c == -2) {
        const char* v = std::getenv("STRATA_PF_FUSED_SM40");
        c = v == nullptr ? -1 : (v[0] == '0' ? 0 : 1);
        cached.store(c, std::memory_order_relaxed);
    }
    return c;
}
#endif

#if defined(__HIPCC__)
static bool pf_iq_env_moe_fused_dequant() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
        c = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static bool pf_iq_env_p1a() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_P1A");
        c = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static bool pf_iq_env_p1a_l2() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_P1A_L2");
        c = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static bool pf_iq_env_f16_mode2() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = (pf_iq_parse_env_ll("STRATA_PF_F16", 0, 0, 16) == 2) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static bool pf_iq_env_h11p_b_short() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = (pf_iq_parse_env_ll("STRATA_PF_H11P_B_SHORT", 0, 0, 1) == 1) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

static bool pf_iq_env_h11p_iq3_wide() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = (pf_iq_parse_env_ll("STRATA_PF_H11P_IQ3_WIDE", 0, 0, 1) == 1) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

#ifndef STRATA_W_NO_OCC
static bool pf_iq_env_kq_occ() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_KQ_OCC");
        c = (v != nullptr && v[0] == '1') ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}
#endif
#endif

bool gfx12_iq2s_default() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2S");
        // ON by default on gfx12 (owner decision 11-01, amd-q RESULTS.md section 12; the quick quality suite lost 2 of 19 tasks with it on, the full suite
        // decided).  STRATA_PF_FUSED_IQ2S=0 turns it off, as does STRATA_PF_FUSED=0.
        c = (strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && pf_iq_env_fused_tri() != 0) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

#if defined(__HIPCC__)
// IQ2_XXS / IQ2_XS gate/up on gfx12 (the IQ3_XXS pack's 19 layers that kept MMQ, and the IQ2_XS sets): ON by default under Linux since 0.2.15 (owner 11-10;
// R9700, IQ3_XXS: prompt x1.17 / x1.14 / x1.13 at 4K / 8K / 20K, first-token KL against the FP16 path level with the default's, the neutral-writer forced-token
// gate PASS, first-8K reads PASS).  STRATA_PF_FUSED_IQ2X=0 keeps these layers on MMQ (the earlier route, kept two releases), as does STRATA_PF_FUSED=0.
// Windows gfx12: opt-in (STRATA_PF_FUSED=1), as before.  Like gfx12_iq2s_default, native_supported applies it to gfx12 cards only (d.w12).
static bool gfx12_iq2x_default() {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2X");
        c = (strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && pf_iq_env_fused_tri() != 0) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}
#endif

bool native_supported(int gu_type, int d_type) {
    const bool off = pf_iq_env_native_off();   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S, IQ3_XXS and (148-amd) Q2_0 gate/up (R9700: prompt +13..+20%, first-token KL against the FP16
    // prompt path equal to MMQ's within noise, 96 prompts each; Q2_0: prompt 4K +16.7%, 20K +19.0%, teacher-forced KL 0.0004 / 0.0016,
    // tasks equal to MMQ's); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    const int fused_tri = pf_iq_env_fused_tri();
    const int env_set = fused_tri < 0 ? -1 : (fused_tri == 1 ? 1 : 0);
    // the small-card prompt path (pf_fused_override.hpp) reads an unset STRATA_PF_FUSED as 1
    const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
    if (off || env == 0 || !gu_covered(gu_type)) return false;
    if (strata::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path (pf_fused_override.hpp)
#if !defined(__HIPCC__)
    // CUDA, a K-quant gate/up: a Q4_K / Q5_K gate/up with a Q5_1 (or, with the Q8_0 down kernels set up, Q8_0) down takes the fused
    // kernels on any sm_80+ card whose K-quant kernels were set up: by default on the cards of fused_tile::kq_takes (dev_info), with
    // STRATA_PF_FUSED_KQ=1 on every card, never with STRATA_PF_FUSED_KQ=0; other downs keep MMQ for now.  A Q5_1
    // down needs the code sums only the K-quant gate/up epilogue writes, so it is never taken behind another gate/up.  Not with the
    // NT = 256 / warp-specialized opt-ins (no K-quant form): MMQ.
    // CUDA, a Q8_0 down behind an i-quant gate/up (phase 4, opt-in): with STRATA_PF_FUSED_Q8D=1 such a layer takes the fused kernels on
    // any sm_80+ card whose Q8_0 down kernels were set up, whatever the 80-SM rule says (the pinned UD-IQ4_XS's five Q8_0-down layers;
    // its other 43 layers follow their own rule).  Not behind the Q2_0 gate/up of STRATA_PF_FUSED_Q2N, not with the NT = 256 /
    // warp-specialized opt-ins (no Q8_0 form): MMQ.
    // A Q8_0 gate/up (phase 4, opt-in STRATA_PF_FUSED_Q8GU=1; gu_covered checked q8gu above): with a Q8_0 down only, same conditions.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.q8gu && d.occ_nt <= 0 && !d.ws;
    }
    // A Q6_K gate/up (phase 4, opt-in STRATA_PF_FUSED_Q6K=1; gu_covered checked q6k above): with a Q8_0 down only, same conditions.
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.q6k && d.occ_nt <= 0 && !d.ws;
    }
    // The trellis pairs (phase 4; default on sm_86 with 80+ SMs, STRATA_PF_FUSED_TQ=1 on any sm_80+ card; d.tq): Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T only, same conditions.  (A trellis
    // down behind any other gate/up, or the reverse: MMQ.)
    if (is_tq(gu_type) || is_tq(d_type)) {
        // the compiled geometry must suit the trellis path: whole 128-value blocks along both K, and (a folded down) the FP32 H of a row,
        // n_ff floats, inside the row's own n_embd-float down-output row (set_down_rotation's invariant); the geometry checks allow n_ff up to
        // 1,100 and n_embd down to 1,024, so a geometry that breaks it declines the trellis fused path (MMQ) instead of overrunning the row
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        // Gyro-S's pair follows the default rule (d.tq); Gyro-M's TQ2_T / TQ2_T has no gate series yet: only with STRATA_PF_FUSED_TQ=1 (fused_tq::gyro_m_on)
        const bool pair = (gu_type == T_TQK6 && d_type == T_TQK7) || (gu_type == T_TQ2_T && d_type == T_TQ2_T && strata::prefill::fused_tq::gyro_m_on(tq_env()));
        return geo_ok && pair && d.ok && d.tq && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    // NVFP4 (ModelOpt packs), the NVFP4 / NVFP4 pair only (a mixed pair keeps MMQ or the FP16 path): taken when STRATA_PF_FUSED is 1 AS SET (by the user, or by a build without MMQ, whose
    // start-up sets it) - so a build with MMQ keeps its MMQ w4a8 default unless the switch is given - and STRATA_PREFILL_NVFP4 is unset or w4a8 (fp16 asks for the exact reference
    // path, w4a4 for Blackwell's FP4 MMA: both stay as they are).  The kernels' arithmetic is MMQ's w4a8 class (int8 products, FP32 scales, the weight_scale_2 values on the FP32 products).
    // Not with the NT = 256 / warp-specialized opt-ins (no NVFP4 form of theirs).
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
#if !defined(STRATA_FUSED_GEO_N_EMBD)
        const bool fp4_avail = strata::prefill::fp4_tc::available();
#else
        constexpr bool fp4_avail = false;
#endif
        bool degraded = false;
        const int nvfp4_mode = pf_iq_env_nvfp4_mode();
        const char* const nvfp4_env = nvfp4_mode == 0 ? "w4a8" : (nvfp4_mode == 1 ? "w4a4" : "fp16");
        const bool mode_ok = strata::prefill::nvfp4_fused_covers(nvfp4_env, fp4_avail,
                                                                 strata::prefill::mmq::built(), &degraded);
        if (degraded) {
            static std::atomic<bool> said_deg{false};
            if (!said_deg.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: STRATA_PREFILL_NVFP4=w4a4 requested, but native Blackwell FP4 tensor-core "
                                     "prompt kernels are not active on this device/build; staying on fused W4A8 tensor "
                                     "cores instead of falling back to FP16 cuBLAS\n");
            }
        }
        const DevInfo& d = dev_info();
        const bool dev_covers = fp4_avail || (d.ok && d.nvfp4);
        return gu_type == T_NVFP4 && d_type == T_NVFP4 && env_set == 1 && mode_ok && dev_covers && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    if (d_type == T_Q8_0 && gu_type != T_Q4_K && gu_type != T_Q5_K) {
        const DevInfo& d = dev_info();
        return gu_type != T_Q2_0 && d.ok && d.q8d && (!d.t75 || (d.t75_set & t75_bit(gu_type, true)) != 0) && d.occ_nt <= 0 && !d.ws;
    }
    if (gu_type == T_Q4_K || gu_type == T_Q5_K || d_type == T_Q5_1 || d_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return (gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8)) && d.ok && d.kq &&
               d.occ_nt <= 0 && !d.ws;
    }
    // CUDA, a Q5_0 down (phase 4 step 1, opt-in): with STRATA_PF_FUSED_Q50=1 such a layer takes the fused kernels on any sm_80+ card
    // whose Q5_0 kernels were set up, whatever the 80-SM rule below says (STRATA_PF_FUSED=0 still turns every fused kernel off, above).
    // Not with the NT = 256 / warp-specialized opt-ins (their kernels have no Q5_0 form): those layers keep the FP16 path.
    if (d_type == T_Q5_0) {
        const DevInfo& d = dev_info();
        return d.ok && d.q50 && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    // CUDA: unset, on by default on a compute capability 12.0 card with 80+ SMs (sm120_series.hpp, STRATA_SM120_PERF=0 off) for the gate/up
    // formats measured there - the IQ3_S pack's IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS layers with IQ4_NL / Q2_0 down (RTX PRO 5000:
    // prompt +7.0% 4K, +5.2% 20K, +3.4% 98K; teacher-forced KL against MMQ 0.0002 over 5998 positions, 0.0010 over 1760 long
    // ones; first-token KL against the FP16 prompt path 0.01181 vs MMQ's 0.01236 over 48 prompts; HumanEval, reasoning,
    // agent, needles, CJK and tool calls the same).  The same on a compute capability 8.6 card with 80+ SMs (RTX A6000, 84 SMs, IQ3_S pack, 11-11: prompt +6.7% 4K, +3.6% 8K,
    // +1.0% 20K, 5/5 each; first-token KL against the FP16 prompt path at or below MMQ's at 2,048 / 4K / 8K / 20K; neutral-writer
    // forced-token gate PASS over 48 prompts; small chunks, agent, first 8K read, backstop as MMQ; STRATA_PF_FUSED_SM86=0 off).
    // IQ2_XXS / IQ2_XS gate/up (the IQ3_XXS and IQ2_XS packs) joined on 11-12 on the owner's word (RTX A6000, IQ3_XXS pack: prompt time fused / MMQ-mixed 0.874-0.976 from 300 to 8,193
    // tokens on the integration head, 5 rounds; teacher-forced KL vs the FP16 prompt path 0.965 / 1.062 / 1.072 / 1.008 at 512 / 1,000 / 2,048 / 8,192 ids; the rule: fused_tile_rule.hpp).
    // Every other CUDA card (and the 40-79 SM cards for every launch outside the staged class): opt-in as before.
    if (env < 0) {
        // the native Q2_0 pack's Q2_0 / Q2_0 layers: only with STRATA_PF_FUSED_Q2N=1 (d.q2n), on any sm_80+ card
        if (gu_type == T_Q2_0) { const DevInfo& d = dev_info(); return d.ok && d.q2n && d_type == T_Q2_0 && d_covered_on(d_type, d); }
        if (!strata::prefill::fused_tile::default_gate_format(gu_type)) return false;   // IQ2_XXS / IQ2_XS joined 11-12 (owner), see fused_tile_rule.hpp
        const DevInfo& d = dev_info();
        // 12.0 and 8.6 cards with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090; RTX A6000 / A40, RTX 3090 / 3090 Ti / 3080 Ti), and since 11-12 8.0 and 8.9 cards (A100; RTX 4090 / 4080 Super, RTX 6000 Ada: the same code, no card run) take every format of the default list;
        // on an RTX 5070 (48 SMs, IQ2_XS pack, experts partly in RAM) the fused kernels were 4.7% slower on 20K prompts (0/6 pairs), so the 40-79 SM cards take only the staged launches below
        // (the unstaged formats keep MMQ there unless STRATA_PF_FUSED=1)
        // The sm_86 / sm_120 cards with 40-79 SMs (RTX A4000, RTX 5070 class) also take the launches with a staged gate/up kernel (IQ3_XXS / IQ3_S / IQ4_XS) and an IQ4_NL / Q2_0 down, by default since
        // the owner's word of 11-12 (RTX A4000, IQ3_XXS set, end to end: prompt time MMQ / fused 1.000 / 1.003 / 1.028 / 1.012 at 2K / 4K / 8K / 20K, forced-token KL against the FP16 prompt path
        // 0.930 [0.881, 0.988] at 2,048 and 0.973 [0.898, 1.057] at 8,192 ids); STRATA_PF_FUSED_SM40=0 takes them back to MMQ (a diagnostic like STRATA_PF_FUSED_SM86=0).  The rule itself is
        // fused_tile::default_takes_env (unit-tested over every card flag, SM count, switch state and launch kind).  This whole branch is CUDA-only (the #if !defined(__HIPCC__) above): a HIP build never reads it.
        const int sm40_env = pf_iq_env_sm40();
        return d.ok && strata::prefill::fused_tile::default_takes_env(env, {d.s120, d.s121, d.sms, d.s86}, sm40_env, sw_on(gu_type, true), d_type == T_IQ4_NL || d_type == T_Q2_0, gu_type) && !d.t75 &&
               d_covered_on(d_type, d);
    }
    if (gu_type == T_Q2_0 && d_type != T_Q2_0) return false;   // the opt-in (STRATA_PF_FUSED=1 as well) takes the Q2_0 / Q2_0 pair only
#endif
#if defined(__HIPCC__)
    // The trellis pairs on gfx12 (opt-in STRATA_PF_FUSED_TQ=1; gu_covered checked it above) and on gfx1151 (tq_hip_pair): Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T only, with
    // CUDA's geometry rule (whole 128-value blocks along both K; a folded down's FP32 H row inside the row's own n_embd-float output row).  Any other
    // pairing with a trellis format: MMQ.
    if (is_tq(gu_type) || is_tq(d_type)) {
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        // gfx1151 (fused_tq_hip.hpp): Gyro-S's pair by STRATA_PF_TQ_G1151 and its default, Gyro-M's only with STRATA_PF_TQ_G1151=1
        return geo_ok && d.ok && tq_hip_pair(d, gu_type == T_TQK6 && d_type == T_TQK7, gu_type == T_TQ2_T && d_type == T_TQ2_T);
    }
    // A Q8_0 gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q8GU=1; gu_covered checked it above): with a Q8_0 down only.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.w12 && q8gu_hip_requested();
    }
    // A Q6_K gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q6K=1; gu_covered checked it above): with a Q8_0 down only.
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.w12 && q6k_hip_requested();
    }
    // STRATA_PF_MOE_FUSED_DEQUANT=1 (opt-in, default OFF, gfx11 WMMA): fused on-the-fly dequant+WMMA GEMM
    // (native_h11p_kernel) for both gate/up and 256-value super-block down formats when D_ROWS_K % 256 == 0.
    if constexpr (D_ROWS_K % 256 == 0) {
        if (pf_iq_env_moe_fused_dequant()) {
            const DevInfo& d = dev_info();
            if (d.ok && d.g11_wmma && !d.w12 && h11p_takes_pair(gu_type, d_type)) return true;
        }
    }
    // NVFP4 / NVFP4 pair on gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4> (applies per-expert s_gate/s_up/s_down tail in FP32 epilogue).
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
        const bool mode_ok = pf_iq_env_nvfp4_mode() == 0;
        const DevInfo& d = dev_info();
        return gu_type == T_NVFP4 && d_type == T_NVFP4 && mode_ok && d.ok && d.g11_wmma && !d.w12 && h11p_wanted();
    }
#endif
    // default: only these three; the Q2_0 one (148-amd) is on Linux only: on Windows it is opt-in (STRATA_PF_FUSED=1) until tested there.
    // AMD-Q (owner decision 10-31): the IQ2_S and IQ4_XS gate/up layers too (the IQ3_S pack's 21 layers that kept MMQ), Linux only like the Q2_0 entry.
    // R9700 (p620, IQ3_S, serve, 3 interleaved pairs): prompt 2K +9.7%, 8K +12.2%, 32K +8.8%; first-token KL against the MMQ default 0.017 (29 prompts of
    // 1,025 tokens, top-1 28 of 29), the answers are not the MMQ bytes.  STRATA_PF_FUSED_IQ2S=0 turns it off; STRATA_PF_FUSED=0 turns all fused kernels off.
    const DevInfo& d = dev_info();
#if defined(__HIPCC__)
    if (env < 0 && !d.w12) return false;
#endif
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && strata::core::kGfx12PromptDefaultsOn) &&
        !(gfx12_iq2s_default() && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS))
#if defined(__HIPCC__)
        && !(gfx12_iq2x_default() && (gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS))   // (0.2.15, Linux gfx12: above)
#endif
        ) return false;
#if defined(__HIPCC__)
    // STRATA_PF_FUSED_Q8D=1 on gfx12 covers the Q8_0 down behind an i-quant gate/up only (as on CUDA): a Q2_0 gate/up with a Q8_0 down keeps MMQ there
    // unless STRATA_PF_FUSED_KQ=1 (the K-quant route's wider rule, unchanged; gfx11's rules unchanged)
    if (d.w12 && gu_type == T_Q2_0 && d_type == T_Q8_0 && !kq_on()) return false;
    // d_covered_on takes a Q8_0 down on gfx12 for STRATA_PF_FUSED_Q8GU=1 too (behind a Q8_0 gate/up, returned above): an i-quant / K-quant gate/up
    // keeps its own rule (STRATA_PF_FUSED_Q8D=1 or the K-quant route's)
    if (d.w12 && d_type == T_Q8_0 && !kq_on() && !q8d_hip_requested()) return false;
#endif
    if (!d.ok || !d_covered_on(d_type, d)) return false;
#if !defined(__HIPCC__)
    if (d.t75 && !t75_pair_ok(d, gu_type, d_type)) return false;
#endif
    if (env < 0) return d.w12;
    return requested() || d.w12;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0 || cols < 64 || !x || !xa) return;
    const int64_t nblk = rows * (cols / 64);
    if (nblk <= 0) return;
    const unsigned grid = blocks(nblk, 8);
    if (grid == 0u) return;
    quant_act_nat_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

// The down rows as FP16 (opt-in per call: the prompt path asks, STRATA_PF_DM16): dm_f16_used() tells which form the last call wrote.
// Per host thread, like g_rot_* below: on a layer split each stage reads its chunks on a thread of its own, at the same time as the
// others (prefill.cpp run_impl hands the next stage its chunk and goes on), and asks, launches and reads back on that thread.
static thread_local bool g_dm16_want = false, g_dm16_used = false;
void want_dm_f16(bool on) { g_dm16_want = on; }
bool dm_f16_used() { return g_dm16_used; }

// STRATA_PF_P1A=1 (gfx1151, HIP; a default on Windows gfx1151, arch_defaults.cpp): the Q4_K gate/up + Q5_1 down layers on moe_p1a.cu's kernels (F16 activations from the
// layer's FP16 input rows, F16 H, FP16 down rows); STRATA_PF_P1A_L2=1 adds the Q5_K gate/up and Q8_0 down layers.  Taken per call only
// when the prompt path handed over the FP16 input (p1a_input), the down rows go out as FP16 (want_dm_f16) and H has room for FP16 rows;
// every other call, and every call with the switch off, runs as before.
#if defined(__HIPCC__)
static thread_local const void* g_p1a_x16 = nullptr;   // (per host thread: a stage's own device's FP16 rows, see g_dm16_want)
static thread_local size_t g_p1a_h_bytes = 0;
#endif
static thread_local bool g_p1a_used = false;
bool p1a_wanted() {
#if defined(__HIPCC__)
    return pf_iq_env_p1a() && dev_info().g11_wmma;
#else
    return false;
#endif
}
[[maybe_unused]] static bool p1a_l2() {
#if defined(__HIPCC__)
    return pf_iq_env_p1a_l2();
#else
    return false;   // (the P1A kernels run on gfx1151 only: p1a_wanted)
#endif
}
bool h11p_wanted() {
#if defined(__HIPCC__)
    const bool f16_2 = pf_iq_env_f16_mode2();
    const bool fd_on = (D_ROWS_K % 256 == 0) && pf_iq_env_moe_fused_dequant();
    return (f16_2 || fd_on) && dev_info().g11_wmma && !dev_info().w12;
#else
    return false;
#endif
}
bool h11p_takes_pair(int gu_type, int d_type) {
#if defined(__HIPCC__)
    if (!h11p_wanted()) return false;
    if (gu_type == T_NVFP4 && d_type == T_NVFP4) return true;
    const bool gu_ok = gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS || gu_type == T_IQ2_S ||
                       gu_type == T_IQ3_XXS || gu_type == T_IQ3_S || gu_type == T_IQ4_XS ||
                       gu_type == T_Q2_0 || gu_type == T_Q4_K || gu_type == T_Q5_K;
    bool d_ok = d_type == T_Q2_0 || d_type == T_IQ4_NL || d_type == T_Q5_0 || d_type == T_Q5_1 || d_type == T_Q8_0;
    if constexpr (D_ROWS_K % 256 == 0) {
        if (pf_iq_env_moe_fused_dequant()) {
            d_ok = d_ok || d_type == T_IQ2_XXS || d_type == T_IQ2_XS || d_type == T_IQ2_S ||
                   d_type == T_IQ3_XXS || d_type == T_IQ3_S || d_type == T_IQ4_XS ||
                   d_type == T_Q4_K || d_type == T_Q5_K;
        }
    }
    return gu_ok && d_ok;
#else
    (void) gu_type; (void) d_type;
    return false;
#endif
}
void p1a_input(const void* x16, size_t h_bytes) {
#if defined(__HIPCC__)
    g_p1a_x16 = (p1a_wanted() || h11p_wanted()) ? x16 : nullptr;
    g_p1a_h_bytes = g_p1a_x16 != nullptr ? h_bytes : 0;
#else
    (void) x16; (void) h_bytes;
#endif
}
bool p1a_used() { return g_p1a_used; }
#if defined(__HIPCC__)
bool p1a_takes_pair(int gu_type, int d_type) { return p1a_wanted() && p1a::takes(gu_type, d_type, p1a_l2()); }
#else
bool p1a_takes_pair(int, int) { return false; }   // (namespace p1a, moe_p1a.hpp, exists in HIP builds only)
#endif

// (CUDA, STRATA_PF_FUSED_TQ=1) a Hadamard-folded down (set_down_rotation): on, and the down input's sign vector.
// Per host thread: the sign vector lives on the device of the stage that set it (hadamard_device_signs), and on a layer split the
// stages' threads set and clear it per layer at the same time; one process-wide copy let CUDA0's kernels read CUDA1's vector
// (an illegal address without peer access, another layer's signs with it).  prefill.cpp sets, launches and clears on one thread.
static thread_local const float* g_rot_signs = nullptr;
static thread_local bool g_rot_on = false;
void set_down_rotation(bool on, const float* signs) { g_rot_on = on; g_rot_signs = on ? signs : nullptr; }
void hadamard128_rows(float* x, int64_t rows, int64_t cols, const float* signs, void* stream) {
    if (rows <= 0 || cols <= 0 || !x) return;
    if (cols % 128 != 0) { std::fprintf(stderr, "hadamard128_rows: %lld columns are not whole 128-value blocks\n", (long long) cols); std::exit(1); }
    const int64_t nblk = rows * (cols / 128);
    if (nblk <= 0) return;
    const unsigned grid = blocks(nblk, 8);
    if (grid == 0u) return;
    hadamard128_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, nblk, (int) cols, signs);
    ck(cudaGetLastError(), "hadamard128_rows");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
static thread_local H11pProductRoute g_h11p_product_route;
H11pProductRoute h11p_product_route() { return g_h11p_product_route; }
#endif

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    g_p1a_used = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    g_h11p_product_route = {};
#endif
    if (b.e0 < 0 || b.e1 <= b.e0 || b.e1 > n_expert || (b.e1 - b.e0) > kMaxBatch || n <= 0 || n_expert <= 0 || !scratch || !src || !ha || !dm) return;
    const DevInfo& d = dev_info();
#if !defined(__HIPCC__)
    const bool t75_missing = d.t75 && !t75_pair_ok(d, g.gu_type, g.d_type);   // (Turing: an instance that was not set up would fail to launch)
#else
    constexpr bool t75_missing = false;
#endif
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d) || t75_missing) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // STRATA_PF_P1A=1 (gfx11 WMMA; p1a_input set only then): gate/up and down on moe_p1a.cu's kernels, H as FP16 in `ha`, the down rows as FP16 in `dm`
        if (g_p1a_x16 != nullptr && g_dm16_want && !g_rot_on && d.g11_wmma && p1a::takes(g.gu_type, g.d_type, p1a_l2()) && tiles <= 65535 &&
            (size_t) n <= g_p1a_h_bytes / ((size_t) kMoeFF * 2u)) {
            p1a::gate_up(b, g, tb.ts, tb.tiles, tb.off, tiles, g_p1a_x16, src, ha, s);
            p1a::down(b, g, tb.ts, tb.tiles, tb.off, tiles, ha, dm, s);
            g_dm16_used = true;
            g_p1a_used = true;
            ck(cudaGetLastError(), "experts_native (P1A)");
            return;
        }
        // STRATA_PF_F16=2 (gfx11 WMMA): 128-token pair FP16 WMMA kernel (native_h11p_kernel) on FP16 layer input (m.mixed_h)
        // with empty-column skip, 128B nibble sign LUT (3 blocks/WGP), and optional FP16 down output (moe_combine16).
        if (h11p_wanted() && g_p1a_x16 != nullptr && !g_rot_on && d.g11_wmma && h11p_takes_pair(g.gu_type, g.d_type) &&
            (size_t) n <= g_p1a_h_bytes / ((size_t) kMoeFF * 2u)) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const _Float16* x16 = (const _Float16*) g_p1a_x16;
            _Float16* h16 = (_Float16*) ha;
            const bool d16_h = g_dm16_want;
            g_dm16_used = d16_h;
#if !defined(STRATA_FUSED_GEO_N_EMBD)  // the Q36 copy never supplies h11p inputs
            const bool short_b = pf_iq_env_h11p_b_short();
            const bool b_try_any = short_b && d.g1101 && n >= 32768;
            const bool b_try = b_try_any && !d16_h;
            const bool wide_iq3 = pf_iq_env_h11p_iq3_wide();
            unsigned wide_products = 0, short_products = 0, fold_products = 0, tail_products = 0, prefix_products = 0;
            unsigned scale_products = 0;
            int fold = -1, b_tail_zero = -1, reuse_scale = -1;
#if defined(__linux__)
            if (b_try_any && wide_iq3 && kMoeEmbd == 2048 && kMoeFF == 512 &&
                (g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S) &&
                (g.d_type == T_IQ3_XXS || g.d_type == T_IQ3_S)) {
                reuse_scale = (int) pf_iq_parse_env_ll("STRATA_PF_H11P_IQ3_SCALE_REUSE", -1, 0, 1);
            }
            if (b_try && !wide_iq3 && kMoeEmbd == 2048 && kMoeFF == 512 && dm &&
                !(reinterpret_cast<uintptr_t>(dm) & 15) && !(reinterpret_cast<uintptr_t>(h16) & 15) &&
                (g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S) &&
                (g.d_type == T_IQ3_XXS || g.d_type == T_IQ3_S)) {
                // 0: stock, 1: both, 2: gate/up only, 3: down only.
                fold = (int) pf_iq_parse_env_ll("STRATA_PF_H11P_FOLD", -1, 0, 3);
                if (fold <= 0) {
                    b_tail_zero = (int) pf_iq_parse_env_ll("STRATA_PF_H11P_B_TAIL_ZERO", -1, 0, 1);
                }
            }
#endif
#if defined(__linux__)
            // Grouping already installs inclusive pair offsets when requested.
            // Consume them on BOTH short-B products or neither. Don't displace
            // a requested fold/tail experiment or assume a mixed-format pair.
            const bool short_iq3 = b_try && fold <= 0 && b_tail_zero <= 0 &&
                                   (g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S) &&
                                   (g.d_type == T_IQ3_XXS || g.d_type == T_IQ3_S);
            const int pair_prefix = !b_try && !d16_h && d.g1101 ? h11p_pair_group_mode(n_expert) : -1;
            const int short_prefix = short_iq3 ? h11p_pair_group_mode(n_expert) : -1;
#else
            constexpr int pair_prefix = -1, short_prefix = -1;
#endif
#endif
            auto launch_h11p = [&](auto qtype, auto is_gu) {
                constexpr int T = decltype(qtype)::value;
                constexpr bool GU = decltype(is_gu)::value;
                const int64_t items = GU ? gp_gu_items : gp_d_items;
                if (items <= 0 || d.sms <= 0) return;
#if !defined(STRATA_FUSED_GEO_N_EMBD)
                // Constrain the experiment to the i-quant formats for
                // which the direct B stage removes or avoids private scratch.
                if constexpr (T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S ||
                              T == T_IQ3_XXS || T == T_IQ3_S) {
                    if (b_try || (GU && b_try_any && (T != T_IQ2_XXS))) {
                        // Keep the short-B gate intact, including gfx1101, row
                        // count and FP32-down; change only the IQ3 payload reader.
                        if constexpr (T == T_IQ3_XXS || T == T_IQ3_S) {
                            if (b_tail_zero == 1) {
                                const unsigned grid = (unsigned) std::min<int64_t>(
                                    items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true, false, false, true>());
                                native_h11p_kernel<T, GU, false, true, false, false, false, true><<<grid, NW_THREADS, 0, s>>>(
                                    b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                                short_products |= GU ? 1u : 2u;
                                tail_products |= GU ? 1u : 2u;
                                return;
                            }
                            if (fold == 1 || fold == (GU ? 2 : 3)) {
                                const unsigned grid = (unsigned) std::min<int64_t>(
                                    items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true, false, true>());
                                native_h11p_kernel<T, GU, false, true, false, false, true><<<grid, NW_THREADS, 0, s>>>(
                                    b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                                short_products |= GU ? 1u : 2u;
                                fold_products |= GU ? 1u : 2u;
                                return;
                            }
                            if (short_prefix == 1) {
                                auto launch_prefix = [&](auto wide, auto reuse) {
                                    constexpr bool W = decltype(wide)::value, R = decltype(reuse)::value;
                                    const unsigned grid = (unsigned) std::min<int64_t>(
                                        items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true, W, false, false, R, true>());
                                    native_h11p_kernel<T, GU, false, true, W, true, false, false, R><<<grid, NW_THREADS, 0, s>>>(
                                        b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                                    constexpr unsigned bit = GU ? 1u : 2u;
                                    prefix_products |= bit;
                                    short_products |= bit;
                                    if constexpr (W) wide_products |= bit;
                                    if constexpr (R) scale_products |= bit;
                                };
                                if (reuse_scale == 1) launch_prefix(std::true_type{}, std::true_type{});
                                else if (wide_iq3) launch_prefix(std::true_type{}, std::false_type{});
                                else launch_prefix(std::false_type{}, std::false_type{});
                                return;
                            }
                            if (reuse_scale == 1) {
                                const unsigned grid = (unsigned) std::min<int64_t>(
                                    items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true, true, false, false, true>());
                                native_h11p_kernel<T, GU, false, true, true, false, false, false, true><<<grid, NW_THREADS, 0, s>>>(
                                    b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                                scale_products |= GU ? 1u : 2u;
                                short_products |= GU ? 1u : 2u;
                                wide_products |= GU ? 1u : 2u;
                                return;
                            }
                            if (wide_iq3) {
                                const unsigned grid = (unsigned) std::min<int64_t>(
                                    items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true, true>());
                                native_h11p_kernel<T, GU, false, true, true><<<grid, NW_THREADS, 0, s>>>(
                                    b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                                short_products |= GU ? 1u : 2u;
                                wide_products |= GU ? 1u : 2u;
                                return;
                            }
                        }
                        const unsigned grid = (unsigned) std::min<int64_t>(
                            items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, true>());
                        native_h11p_kernel<T, GU, false, true><<<grid, NW_THREADS, 0, s>>>(
                            b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                        short_products |= GU ? 1u : 2u;
                        return;
                    }
                    if constexpr (!GU) {
                        if (d16_h && b_try_any) {
                            if constexpr (T == T_IQ3_XXS || T == T_IQ3_S) {
                                if (reuse_scale == 1) {
                                    const unsigned grid = (unsigned) std::min<int64_t>(
                                        items, (int64_t) d.sms * nh_blocks_wgp<T, false, true, true, true, false, false, true>());
                                    native_h11p_kernel<T, false, true, true, true, false, false, false, true><<<grid, NW_THREADS, 0, s>>>(
                                        b, g, tb, h16, src, nullptr, dm);
                                    scale_products |= 2u; short_products |= 2u; wide_products |= 2u;
                                    return;
                                }
                                if (wide_iq3) {
                                    const unsigned grid = (unsigned) std::min<int64_t>(
                                        items, (int64_t) d.sms * nh_blocks_wgp<T, false, true, true, true>());
                                    native_h11p_kernel<T, false, true, true, true><<<grid, NW_THREADS, 0, s>>>(
                                        b, g, tb, h16, src, nullptr, dm);
                                    short_products |= 2u; wide_products |= 2u;
                                    return;
                                }
                            }
                            const unsigned grid = (unsigned) std::min<int64_t>(
                                items, (int64_t) d.sms * nh_blocks_wgp<T, false, true, true>());
                            native_h11p_kernel<T, false, true, true><<<grid, NW_THREADS, 0, s>>>(
                                b, g, tb, h16, src, nullptr, dm);
                            short_products |= 2u;
                            return;
                        }
                    }
                }
#endif
                if constexpr (!GU) {
                    if (d16_h) {
                        const unsigned grid = (unsigned) std::min<int64_t>(
                            items, (int64_t) d.sms * nh_blocks_wgp<T, false, true>());
                        native_h11p_kernel<T, false, true><<<grid, NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm);
                        return;
                    }
                }
                const unsigned grid = (unsigned) std::min<int64_t>(
                    items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false>());
#if !defined(STRATA_FUSED_GEO_N_EMBD)
                if (pair_prefix == 1) {
                    prefix_products |= GU ? 1u : 2u;
                    native_h11p_kernel<T, GU, false, false, false, true><<<grid, NW_THREADS, 0, s>>>(
                        b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                    return;
                }
#endif
                if constexpr (T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS || T == T_IQ3_S) {
                    if (h11p_w2_on()) {
                        const unsigned grid_w2 = (unsigned) std::min<int64_t>(
                            items, (int64_t) d.sms * nh_blocks_wgp<T, GU, false, false, false, false, false, false, false, true>());
                        native_h11p_kernel<T, GU, false, false, false, false, false, false, false, true><<<grid_w2, NW_THREADS, 0, s>>>(
                            b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
                        return;
                    }
                }
                native_h11p_kernel<T, GU, false><<<grid, NW_THREADS, 0, s>>>(
                    b, g, tb, GU ? x16 : h16, src, GU ? h16 : nullptr, GU ? nullptr : dm);
            };
#define STRATA_NH_GU(T) launch_h11p(std::integral_constant<int, T>{}, std::true_type{})
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_NH_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_NH_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_NH_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_NH_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_NH_GU(T_IQ3_S); break;
                case T_Q2_0: STRATA_NH_GU(T_Q2_0); break;
                case T_Q4_K: STRATA_NH_GU(T_Q4_K); break;
                case T_Q5_K: STRATA_NH_GU(T_Q5_K); break;
                case T_NVFP4: STRATA_NH_GU(T_NVFP4); break;
                default: STRATA_NH_GU(T_IQ4_XS); break;
            }
#undef STRATA_NH_GU
            ck(cudaGetLastError(), "experts_native (h11p gu)");
#define STRATA_NH_D(T) launch_h11p(std::integral_constant<int, T>{}, std::false_type{})
            if (g.d_type == T_Q2_0) STRATA_NH_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NH_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NH_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NH_D(T_Q8_0);
            else if (g.d_type == T_NVFP4) STRATA_NH_D(T_NVFP4);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ2_XXS) STRATA_NH_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NH_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NH_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NH_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NH_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NH_D(T_IQ4_XS);
                else if (g.d_type == T_Q4_K) STRATA_NH_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NH_D(T_Q5_K);
                else STRATA_NH_D(T_IQ4_NL);
            } else STRATA_NH_D(T_IQ4_NL);
#undef STRATA_NH_D
            ck(cudaGetLastError(), "experts_native (h11p)");
#if !defined(STRATA_FUSED_GEO_N_EMBD)
#if defined(STRATA_USE_HIP) && defined(__linux__)
            g_h11p_product_route = {short_products, fold_products, tail_products, wide_products, prefix_products, scale_products};
#else
            (void) fold_products; (void) tail_products; (void) prefix_products; (void) scale_products;
#endif
            const bool kv_ab_probe =
                (short_prefix >= 0 || pair_prefix >= 0 || reuse_scale >= 0 || b_tail_zero >= 0 || fold >= 0) &&
                (pf_iq_parse_env_ll("STRATA_PF_KV_AB_PROBE", 0, 0, 1) == 1);
            if (kv_ab_probe) {
                if (short_prefix >= 0) {
                    const bool complete = short_products == 3u && !fold_products && !tail_products &&
                                          wide_products == (wide_iq3 ? 3u : 0u) &&
                                          scale_products == (reuse_scale == 1 ? 3u : 0u) &&
                                          prefix_products == (short_prefix ? 3u : 0u);
                    const char* reader = !complete ? "partial" : scale_products ? "scale" : wide_products ? "wide" : "narrow";
                    std::fprintf(stderr, "strata prefill: h11p short prefix %s mode=%d rows=%lld begin=%d end=%d gu=%d down=%d\n",
                                 reader, int(prefix_products == 3u), (long long)n, b.e0, b.e1, g.gu_type, g.d_type);
                }
                if (pair_prefix >= 0)
                    std::fprintf(stderr, "strata prefill: h11p pair prefix mode=%d rows=%lld begin=%d end=%d gu=%d down=%d\n",
                                 pair_prefix, (long long) n, b.e0, b.e1, g.gu_type, g.d_type);
                if (reuse_scale >= 0)
                    std::fprintf(stderr, "strata prefill: h11p IQ3 scale reuse mode=%d rows=%lld begin=%d end=%d gu=%d down=%d\n",
                                 reuse_scale, (long long)n, b.e0, b.e1, g.gu_type, g.d_type);
                if (b_tail_zero >= 0)
                    std::fprintf(stderr, "strata prefill: h11p B tail zero mode=%d rows=%lld begin=%d end=%d gu=%d down=%d\n",
                                 b_tail_zero, (long long)n, b.e0, b.e1, g.gu_type, g.d_type);
                if (fold >= 0)
                    std::fprintf(stderr, "strata prefill: h11p fold mode=%d rows=%lld begin=%d end=%d gu=%d down=%d\n",
                                 fold, (long long)n, b.e0, b.e1, g.gu_type, g.d_type);
            }
            static std::atomic<unsigned> told_wide{0};
            if (wide_products && (told_wide.load(std::memory_order_relaxed) & wide_products) != wide_products &&
                (told_wide.fetch_or(wide_products, std::memory_order_relaxed) & wide_products) != wide_products)
                std::fprintf(stderr, "strata prefill: h11p IQ3 wide (%lld routed rows, gate/up %d, down %d)\n",
                             (long long) n, (wide_products & 1u) ? g.gu_type : -1, (wide_products & 2u) ? g.d_type : -1);
            static std::atomic<bool> told_short_b{false};
            if (short_products && !told_short_b.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "strata prefill: h11p short B staging (%lld routed rows, gate/up %d, down %d)\n",
                             (long long) n, g.gu_type, g.d_type);
#endif
            return;
        }
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        // STRATA_PF_KQ_OCC=1 (a trial switch, off by default, HIP only): the K-quant kernels too (Q4_K / Q5_K gate/up, Q5_1 down) take the
        // occupancy launch above (the H tile on the weight buffers, occ_blocks per WGP; the VGPR cap only where nw_capped says so).
        const bool kq_occ = pf_iq_env_kq_occ();
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0 ||
                            (kq_occ && (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.gu_type == T_Q6_K));
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL || (kq_occ && (g.d_type == T_Q5_1 || g.d_type == T_Q5_K || g.d_type == T_Q6_K || g.d_type == T_Q4_K));
#endif
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        if (!xa || d.sms <= 0 || g_gu == 0u || g_d == 0u) return;
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels)
        const bool f16 = !d.w12 && f16::requested();
        const bool f16_q8d = !f16 && g.d_type == T_Q8_0 && q8d_f16_default(d);   // (the Q8_0 down only)
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
        // STRATA_PF_DM16 (the prompt path asks per call): when this layer's down runs on an F16 kernel its rows go to `dm` as FP16 (moe_combine16 reads them)
        const bool d16 = g_dm16_want && ((f16 && (f16kq::covers_down(g.d_type) || f16_d(g.d_type))) || f16_q8d);
        g_dm16_used = d16;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (d16 && !(GU)) { \
        if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
        else native_f16_kernel<T, GU, kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    } else if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q2_0: STRATA_NW_GU(T_Q2_0); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            // (STRATA_PF_FUSED_TQ=1, gfx12) the trellis gate/up: the plain launch; a folded down (set_down_rotation) takes H as FP32 rows in dm
            // (STRATA_PF_FUSED_Q8GU=1, gfx12) the Q8_0 gate/up (a Q8_0 down behind it): the plain launch
            case T_Q8_0: native_w11_kernel<T_Q8_0, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
            // (STRATA_PF_FUSED_Q6K=1, gfx12) the Q6_K gate/up (a Q8_0 down behind it): the plain launch
            case T_Q6_K: native_w11_kernel<T_Q6_K, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
            case T_TQK6: native_w11_kernel<T_TQK6, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
            case T_TQ2_T: native_w11_kernel<T_TQ2_T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s, d16);
        else if ((f16 && f16_d(g.d_type)) || f16_q8d) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q5_0) STRATA_F16_LAUNCH(T_Q5_0, false, f16::D_NFB, ha8, nullptr, dm);
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {   // (STRATA_PF_FUSED_TQ=1, gfx12; d_covered_on checked it above)
            if (g_rot_on) {   // a folded down: the FP32 H rows of this call's experts (in dm), rotated and quantized into ha, as on CUDA
                const int64_t nw = n * (D_ROWS_K / 128);
                rot_quant_h_kernel<<<blocks(nw, 8), 256, 0, s>>>(dm, tb.off, b.e0, b.e1, n, g_rot_signs, ha8);
            }
            if (g.d_type == T_TQK7) native_w11_kernel<T_TQK7, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else native_w11_kernel<T_TQ2_T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_0) STRATA_NW_D(T_Q5_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else if (g.d_type == T_IQ4_NL) STRATA_NW_D(T_IQ4_NL);
        else {
            std::fprintf(stderr, "prefill fused experts (native): unsupported down type %d on fallback path (refusing silent IQ4_NL decode)\n", g.d_type);
            std::exit(1);
        }
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    if (d.occ_nt > 0 || d.ws) {   // STRATA_PF_FUSED_NT=256 / _F16 / _WS: the kernels that take a WideBatch
        WideBatch w;
        w.e0 = b.e0;
        w.e1 = b.e1;
        std::copy(b.blob, b.blob + (b.e1 - b.e0), w.blob);
        experts_native(w, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    // the launch's gate/up kernel is a staging instance: the tile rule then takes 128 rows (the gate/up is about two thirds of the layer; a down that is not staged, Q2_0 or Q8_0 or Q5_0,
    // still ran faster in the 128-row tile with it: IQ3_S / Q2_0 on the RTX A4000, RESULTS-P4-SM.md S1).  Either kernel staged: the blob check.
    const bool staged = sw_on(g.gu_type, true), wide = g.gu_type == T_Q6_K || g.gu_type == T_Q8_0;   // wide: the Q6_K / Q8_0 gate/up class of the sm_86 tile line (40+ SMs)
    const int ww = launch_ww(b, g, n, n_expert, staged, wide, strata::prefill::fused_tile::kq_flash_kind(g.gu_type, g.d_type));   // (the staging check inside: a launch that fails it takes the unstaged 64-row kernel; the last argument: Flash-Next's K-quant pairs)
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    if (!xa || d.sms <= 0 || g_gu == 0u || g_d == 0u) return;
#if !defined(__HIPCC__)   // (a HIP build returns above; no K-quant instance of native_kernel in its code objects)
    if (g.gu_type == T_NVFP4) {   // the NVFP4 / NVFP4 pair (native_supported); its own occupancy; the per-expert scales are applied inside the kernels
        if (g.d_type != T_NVFP4) {
            std::fprintf(stderr, "prefill fused experts (native): NVFP4 gate/up with down type %d is not covered here\n", g.d_type);
            std::exit(1);
        }
        const unsigned n_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_nvfp4_gu);
        const unsigned n_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_nvfp4_d);
        launch<T_NVFP4, true>(ww, n_gu, b, g, tb, xa, src, ha, nullptr, s);
        launch<T_NVFP4, false>(ww, n_d, b, g, tb, ha, src, nullptr, dm, s);
        ck(cudaGetLastError(), "experts_native");
        return;
    }
    if (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K) {   // STRATA_PF_FUSED_KQ=1 (gu_covered / d_covered_on checked d.kq above); their own occupancy
        const unsigned k_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq);
        const unsigned k_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq);
        if (g.d_type != T_Q5_1 && !(g.d_type == T_Q8_0 && d.kq8)) {
            std::fprintf(stderr, "prefill fused experts (native): K-quant gate/up with down type %d is not covered here\n", g.d_type);
            std::exit(1);
        }
        if (g.gu_type == T_Q4_K) launch<T_Q4_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
        else launch<T_Q5_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
        dbg_sync(s, "gate/up", b, g.gu_type, g.d_type, n, n_expert, ww, k_gu);
        if (g.d_type == T_Q8_0) {   // (A2) its own occupancy
            const unsigned k8 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq8);
            launch<T_Q8_0, false>(ww, k8, b, g, tb, ha, src, nullptr, dm, s);
            dbg_sync(s, "down", b, g.gu_type, g.d_type, n, n_expert, ww, k8);
        } else {
            launch<T_Q5_1, false>(ww, k_d, b, g, tb, ha, src, nullptr, dm, s);
            dbg_sync(s, "down", b, g.gu_type, g.d_type, n, n_expert, ww, k_d);
        }
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
#if !defined(__HIPCC__)   // (STRATA_PF_FUSED_Q8GU=1, gu_covered checked d.q8gu above; a HIP build returns above and has no such instance)
        case T_Q8_0:
            launch<T_Q8_0, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q8gu), b, g, tb,
                                 xa, src, ha, nullptr, s);
            break;
        case T_Q6_K:   // (STRATA_PF_FUSED_Q6K=1, gu_covered checked d.q6k above)
            launch<T_Q6_K, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q6k), b, g, tb,
                                 xa, src, ha, nullptr, s);
            break;
        case T_TQK6:   // (STRATA_PF_FUSED_TQ=1, gu_covered checked d.tq above; native_supported pairs it with a TQK7 down)
            launch<T_TQK6, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_gu), b, g, tb,
                                 xa, src, ha, g_rot_on ? dm : nullptr, s);   // (a folded down: the FP32 H rows into dm; else H as int8, as every format)
            break;
        case T_TQ2_T:   // (the same; with a TQ2_T down)
            launch<T_TQ2_T, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_gu), b, g, tb,
                                  xa, src, ha, g_rot_on ? dm : nullptr, s);
            break;
#endif
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
#if !defined(__HIPCC__)   // (a HIP build returns above; no Q5_0 instance of native_kernel in its code objects)
    else if (g.d_type == T_Q5_0) {   // STRATA_PF_FUSED_Q50=1 (d_covered_on checked d.q50 above); its own occupancy
        const unsigned g_q = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q50);
        launch<T_Q5_0, false>(ww, g_q, b, g, tb, ha, src, nullptr, dm, s);
    } else if (g.d_type == T_Q8_0) {   // STRATA_PF_FUSED_Q8D=1 (d_covered_on checked d.q8d above); A2's instances and occupancy
        const unsigned g8 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq8);
        launch<T_Q8_0, false>(ww, g8, b, g, tb, ha, src, nullptr, dm, s);
    } else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {   // STRATA_PF_FUSED_TQ=1 (d_covered_on checked d.tq above); their own occupancy
        if (g_rot_on) {   // a folded down (set_down_rotation): the FP32 H rows of this call's experts (in dm), rotated and quantized into ha
            const int64_t nw = n * (D_ROWS_K / 128);
            rot_quant_h_kernel<<<blocks(nw, 8), 256, 0, s>>>(dm, tb.off, b.e0, b.e1, n, g_rot_signs, (uint8_t*) ha);
        }
        const unsigned gt = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_d);
        if (g.d_type == T_TQK7) launch<T_TQK7, false>(ww, gt, b, g, tb, ha, src, nullptr, dm, s);
        else launch<T_TQ2_T, false>(ww, gt, b, g, tb, ha, src, nullptr, dm, s);
    }
#endif
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    dbg_sync(s, "gate/up + down", b, g.gu_type, g.d_type, n, n_expert, ww, g_d);
    ck(cudaGetLastError(), "experts_native");
}

bool native_wide() { const DevInfo& d = dev_info(); return d.occ_nt > 0 || d.ws; }

void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    g_h11p_product_route = {};
#endif
    if (b.e0 < 0 || b.e1 <= b.e0 || b.e1 > n_expert || (b.e1 - b.e0) > kBatchRoom || n <= 0 || n_expert <= 0 || !scratch || !xa || !src || !ha || !dm) return;
    const DevInfo& d = dev_info();
#if !defined(__HIPCC__)
    // (no Q5_0 / K-quant / Q5_1 form of the NT = 256 kernels: native_supported keeps those layers off this path)
    const bool q50 = g.d_type == T_Q5_0 || g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.d_type == T_Q5_1 || g.d_type == T_Q8_0 ||
                     is_tq(g.gu_type) || is_tq(g.d_type) || g.gu_type == T_NVFP4;
#else
    constexpr bool q50 = false;
#endif
    if ((d.occ_nt <= 0 && !d.ws) || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d) || q50) {
        std::fprintf(stderr, "prefill fused experts (native, NT = 256): types %d / %d are not covered here\n", g.gu_type,
                     g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    // WW 2 (128 x 64 items), as many blocks as are resident (the WS kernel: one a multiprocessor); the tiles as in
    // experts_native(const Batch&)
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const bool ws = d.ws;
    const int occ = ws ? 1 : d.occ_nt;
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ);
    if (d.sms <= 0 || g_gu == 0u || g_d == 0u) return;
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native (NT = 256)");
}
