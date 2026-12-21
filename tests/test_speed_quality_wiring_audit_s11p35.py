#!/usr/bin/env python3
"""Wave s11p35 Speed + Numerical Quality Wiring & Static Audit."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    # 1. gdn.cu: pure-FP32 Neumaier DD, zero warp_sum_f64 / shfl_xor_f64, Clang 24 __gfx1101__ guard, contractive decay
    gdn = (ROOT / "engine/src/kernels/cuda/gdn.cu").read_text(encoding="utf-8")
    check("warp_sum_f64" not in gdn and "shfl_xor_f64" not in gdn, "gdn.cu still has FP64 warp reduction")
    check("GdnFp32Dd" in gdn and "warp_sum_dd_f32" in gdn, "gdn.cu missing GdnFp32Dd Neumaier reduction")
    check("defined(__gfx1101__)" in gdn, "gdn.cu missing Clang 24 __gfx1101__ DPP guard")
    check("gdn_safe_decay_exp" in gdn and "gdn_safe_rsqrt" in gdn, "gdn.cu missing safe decay/rsqrt guards")

    # 2. dflash2_kernels.cuh: pure-FP32 Cody-Waite TwoProd FMA
    df2 = (ROOT / "engine/src/kernels/cuda/dflash2_kernels.cuh").read_text(encoding="utf-8")
    check("df2_rope_write_cos_sin_f32" in df2 and "kTwoPiHi" in df2 and "kTwoPiLo" in df2,
          "dflash2_kernels.cuh missing pure-FP32 Cody-Waite RoPE")
    check("pow((double) theta" not in df2, "dflash2_kernels.cuh still calls FP64 pow((double) theta)")

    # 3. head_screen_2bit.cu: RDNA3 DPP with identity self-fill (old=x, bound_ctrl=false)
    hs = (ROOT / "engine/src/kernels/cuda/head_screen_2bit.cu").read_text(encoding="utf-8")
    check("screen_xor_i32" in hs and "__builtin_amdgcn_permlanex16" in hs,
          "head_screen_2bit.cu missing permlanex16")
    check("__builtin_amdgcn_update_dpp(x, x, 0x160 | Delta, 0xF, 0xF, false)" in hs,
          "head_screen_2bit.cu must use identity self-fill (old=x, bound_ctrl=false)")

    # 4. Clang 24 __gfx1101__ DPP macro guards + elementwise.cu zero FP64 SiLU
    ew = (ROOT / "engine/src/kernels/cuda/elementwise.cu").read_text(encoding="utf-8")
    check("defined(__gfx1101__)" in ew, "elementwise.cu missing __gfx1101__ DPP guard")
    check("exp(-d)" not in ew, "elementwise.cu still has FP64 exp(-d) in silu_op")

    cvec = (ROOT / "engine/src/kernels/cuda/cvec.cu").read_text(encoding="utf-8")
    check("defined(__gfx1101__)" in cvec, "cvec.cu missing __gfx1101__ DPP guard")

    iqrd = (ROOT / "engine/src/kernels/cuda/iq_kernels_rowdot.cuh").read_text(encoding="utf-8")
    check("defined(__gfx1101__)" in iqrd, "iq_kernels_rowdot.cuh missing __gfx1101__ DPP guard")

    # 5. q4_gdn.cu & q4_gemv.cu safety guards
    q4g = (ROOT / "engine/src/q4lite/q4_gdn.cu").read_text(encoding="utf-8")
    check("q4_safe_decay_exp" in q4g and "q4_safe_rsqrt" in q4g and "q4_safe_silu" in q4g,
          "q4_gdn.cu missing finite/contractive guards")
    q4m = (ROOT / "engine/src/q4lite/q4_gemv.cu").read_text(encoding="utf-8")
    check("if (x >= 88.0f) return x;" in q4m, "q4_gemv.cu missing siluf_sw clamp guard")

    # 6. prefill/moe_helpers.cu zero 64-bit div in vec4 SwiGLU & moe_fused.cu DPP row_shr
    mh = (ROOT / "engine/src/prefill/moe_helpers.cu").read_text(encoding="utf-8")
    check("i / n_ff4" not in mh, "moe_helpers.cu still has 64-bit div i / n_ff4")
    mf = (ROOT / "engine/src/prefill/moe_fused.cu").read_text(encoding="utf-8")
    check("0x111" in mf and "0x112" in mf and "0x114" in mf, "moe_fused.cu missing DPP row_shr:1/2/4")

    # 7. CPU SIMD: kv_disk_quality.hpp pure-register pack/unpack, glimmer_turboquant_kv.hpp AVX2, iq_avx2.cpp cache & h2f
    kvq = (ROOT / "engine/src/core/kv_disk_quality.hpp").read_text(encoding="utf-8")
    check("_mm256_maddubs_epi16" in kvq and "hsum4_avx2" in kvq and "_mm_unpacklo_epi8" in kvq,
          "kv_disk_quality.hpp missing pure-register AVX2 nibble pack/unpack")
    tq = (ROOT / "engine/src/glimmer/glimmer_turboquant_kv.hpp").read_text(encoding="utf-8")
    check("_mm256_srlv_epi32" in tq and "qjl_sign_dot_avx2" in tq,
          "glimmer_turboquant_kv.hpp missing AVX2 Turbo3/4 dot kernels")
    iqc = (ROOT / "engine/src/kernels/cpu/iq_avx2.cpp").read_text(encoding="utf-8")
    check("static const int kCached" in iqc and "0x7C00u" in iqc,
          "iq_avx2.cpp missing cached prefetch_distance or FP16 NaN guard")

    # 8. Lean 4 Wave s11p35 proof file has 0 sorry
    lean = (ROOT / "proofs/lean/StrataSpeedQualityS11P35Proofs.lean").read_text(encoding="utf-8")
    check("sorry" not in lean, "StrataSpeedQualityS11P35Proofs.lean contains sorry")

    # 9. Git isolation invariants (if inside git worktree with baseline tag)
    chk = subprocess.run(
        ["git", "diff", "--name-status", "s11p25_8464dac_baseline"],
        cwd=ROOT, capture_output=True, text=True, check=False
    )
    if chk.returncode == 0:
        for line in chk.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            status, path = parts[0], parts[-1]
            check(not (status.startswith("D") and path.startswith("engine/")),
                  f"Forbidden deletion in engine/: {path}")
            check(not path.startswith("engine/include/strata/"),
                  f"Forbidden edit in engine/include/strata/: {path}")
            check(not path.startswith("engine/src/mix/"),
                  f"Forbidden edit in engine/src/mix/: {path}")

    print("ALL_S11P35_WIRING_AUDIT_PASS")


if __name__ == "__main__":
    main()
