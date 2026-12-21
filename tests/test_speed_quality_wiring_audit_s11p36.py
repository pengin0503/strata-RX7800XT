#!/usr/bin/env python3
"""Wave s11p36 wiring & invariant audit for Qwen4-35B-A3B and Muse Glimmer 1.5-30B."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_text(rel: str) -> str:
    return (ROOT / rel).read_text()


def main() -> int:
    # 1. P0 ds_swizzle_b32 XOR-mode fix (must NOT have buggy 0x8000U | (kXorMask << 10))
    w10 = read_text("engine/src/glimmer/hip/glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp")
    assert "0x8000U | (kXorMask << 10)" not in w10, "Buggy ds_swizzle QD offset still present"
    for off in ("0x401f", "0x201f", "0x101f", "0x081f", "0x041f"):
        assert off in w10, f"Missing ds_swizzle XOR offset {off}"
    assert "valid_m = (m > 0.0f) && isfinite(m)" in w10, "Missing isfinite(m) guard in w10"

    # 2. Glimmer HIP kernels & headers: FP64 elimination, DPP, isfinite guards
    mckp = read_text("engine/src/glimmer/hip/glimmer_mckp_q3k_iq3s_gfx1101.hip")
    assert "double local_sq" not in mckp and "double sq = 0.0;" not in mckp and "double next_sq = 0.0;" not in mckp, \
        "FP64 RMSNorm still present in glimmer_mckp_q3k_iq3s_gfx1101.hip"

    attn = read_text("engine/src/glimmer/hip/glimmer_attention_gfx1101.hip")
    assert "kNegLog2ThetaOverHalfD" in attn and "pow(double(ROPE_THETA_LOCAL)" not in attn, \
        "FP64 pow() still present in glimmer_attention_gfx1101.hip"

    df2 = read_text("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip")
    assert "__builtin_amdgcn_permlanex16" in df2, "Missing permlanex16 in shfl_xor16_half16"
    assert "(l_sum > 0.0f && isfinite(l_sum))" in df2, "Missing guarded inv_l in glimmer_dflash2_gfx1101.hip"

    q8_w3 = read_text("engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp")
    assert "v_add_f32_dpp" in q8_w3 and "kQ8Log2E" in q8_w3 and "isfinite(part_m[ml_idx])" in q8_w3, \
        "Missing DPP/exp2f/isfinite upgrades in glimmer_global_q8_w3_gfx1101.hpp"

    p15 = read_text("engine/src/glimmer/hip/glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp")
    assert "v_exp_f32" in p15 and "__builtin_isfinite(s)" in p15, \
        "Missing v_exp_f32/isfinite guard in glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp"

    w6 = read_text("engine/src/glimmer/hip/glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp")
    assert "quad_perm:[1,0,3,2]" in w6, "Missing DPP quad_perm XOR-1 in glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp"

    # 3. Glimmer AVX2/FMA TurboQuant, Cascade Attention, CPU Backend
    tq = read_text("engine/src/glimmer/glimmer_turboquant_kv.hpp")
    assert "detail_q_avx2" in tq and "_mm256_permutevar8x32_ps" in tq, "Missing TurboQuant AVX2 quantize/dequantize"

    ca = read_text("engine/src/glimmer/glimmer_cascade_attention.hpp")
    assert "load4_finite_pd" in ca and "_mm256_fmadd_pd" in ca, "Missing Cascade Attention AVX2"

    cb = read_text("engine/src/glimmer/glimmer_cpu_backend.cpp")
    assert "fast_exp_avx2" in cb and "struct RopeCache" in cb and "struct SamplerScratch" in cb, \
        "Missing Glimmer CPU Backend AVX2 + RopeCache + SamplerScratch"

    # 4. Qwen4 Clang 24 __AMDGCN_WAVEFRONT_SIZE trap: ZERO unguarded __gfx1101__ omissions in cuda/ & prefill/
    for folder in ("engine/src/kernels/cuda", "engine/src/prefill"):
        for p in sorted((ROOT / folder).glob("*")):
            if p.suffix not in (".cu", ".cuh", ".hpp", ".cpp"):
                continue
            for lineno, ln in enumerate(p.read_text().splitlines(), 1):
                if "__AMDGCN_WAVEFRONT_SIZE" in ln and "== 32" in ln and ln.lstrip().startswith(("#if", "#elif")):
                    assert "defined(__gfx1101__)" in ln, \
                        f"Clang 24 Wave32 trap at {p.relative_to(ROOT)}:{lineno}: {ln.strip()}"

    # 5. Qwen4 GPU FP64 elimination, contractive GDN WMMA decay, Q4Lite env caching, Core/Spec/CPU SIMD
    qsa = read_text("engine/src/kernels/cuda/qsa.cu")
    assert "const double sig = 1.0 / (1.0 + exp(-g));" not in qsa, "FP64 exp still in qsa.cu"
    assert "(ps & (ps - 1u)) == 0u" in qsa, "Missing pow2 page_size fast path in qsa.cu"

    qa = read_text("engine/src/kernels/cuda/quantize_act.cu")
    assert "rint((double)" not in qa, "FP64 rint((double)...) still in quantize_act.cu"

    gw = read_text("engine/src/prefill/kernels_gdn_hip_wmma.cuh")
    assert "gw_safe_exp(" in gw and gw.count("gw_safe_exp(") >= 10, "Missing gw_safe_exp decay guards"

    q4g = read_text("engine/src/q4lite/q4_glue.cu")
    assert "glue_env_cached" in q4g and "s_logged.exchange(true" in q4g, "Missing Q4Lite env caching"

    alesha = read_text("engine/src/core/alesha_v3_loop.cpp")
    assert "thread_local std::vector<float> a_prelude;" in alesha, "Missing alesha thread_local scratch"

    kq = read_text("engine/src/kernels/cpu/kq_avx2.cpp")
    assert "(u & 0x7C00u) == 0x7C00u" in kq, "Missing FP16 NaN/Inf scale guard in kq_avx2.cpp"

    # 6. Ironclad constraints: zero engine/ deletions, zero engine/include/strata/ or engine/src/mix/ edits
    st = subprocess.check_output(
        ["git", "diff", "--name-status", "s11p25_8464dac_baseline"], cwd=ROOT, text=True
    )
    for ln in st.splitlines():
        parts = ln.split("\t")
        if len(parts) < 2:
            continue
        code, path = parts[0], parts[1]
        if code.startswith("D") and path.startswith("engine/"):
            raise AssertionError(f"FORBIDDEN engine/ deletion: {path}")
        if path.startswith("engine/include/strata/"):
            raise AssertionError(f"FORBIDDEN public header edit: {path}")
        if path.startswith("engine/src/mix/"):
            raise AssertionError(f"FORBIDDEN mix/ edit: {path}")

    print("PASS: Wave s11p36 wiring & invariant audit (Qwen4-35B-A3B + Muse Glimmer 1.5-30B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
