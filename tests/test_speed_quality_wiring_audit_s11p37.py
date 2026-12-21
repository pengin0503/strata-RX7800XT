#!/usr/bin/env python3
"""Wave s11p37 Wiring, Preprocessor Integrity, and RX 7800 XT Invariant Audit."""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel: str) -> str:
    with open(os.path.join(REPO, rel), "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    # 1. P0 Preprocessor integrity: ZERO #if lines with trailing C++ statements after Wave32 guard
    marker = "(__AMDGCN_WAVEFRONT_SIZE == 32)))"
    bad_pp = []
    for root, _, files in os.walk(os.path.join(REPO, "engine/src")):
        for fn in sorted(files):
            if not fn.endswith((".cu", ".cuh", ".hip", ".hpp", ".h", ".cpp", ".inl", ".inc")):
                continue
            p = os.path.join(root, fn)
            with open(p, "r", errors="ignore") as f:
                for i, line in enumerate(f, 1):
                    if marker in line and line.lstrip().startswith("#if"):
                        tail = line.split(marker, 1)[1].strip()
                        if tail and not tail.startswith(("&&", "||", "//", "/*")):
                            bad_pp.append(f"{os.path.relpath(p, REPO)}:{i} -> {tail[:40]}")
    check(len(bad_pp) == 0, f"Malformed #if lines found: {bad_pp}")

    # 2. Qwen4-35B-A3B CUDA / Prefill / Q4Lite / CPU / Core s11p37 invariants
    check("q4k_dot_2row_nt1" in read("engine/src/kernels/cpu/kq_avx2.cpp"), "kq_avx2 q4k_dot_2row_nt1")
    check("q6k_dot_2row_nt1" in read("engine/src/kernels/cpu/kq_avx2.cpp"), "kq_avx2 q6k_dot_2row_nt1")
    check("if constexpr (NT == 1)" in read("engine/src/kernels/cpu/iq_avx2_rows.inl"), "iq_avx2_rows NT==1 zero-spill")
    check("std::atomic<int8_t> cached" in read("engine/src/kernels/cpu/expert.cpp"), "expert.cpp atomic use_zmm")
    check("local_crc_checks" in read("engine/src/core/kv_disk_backing.cpp"), "kv_disk_backing lock coalescing")
    check("static const bool skip_timing" in read("engine/src/core/session.cpp"), "session.cpp cached skip_timing")
    check("gdn_base_safe_silu" in read("engine/src/prefill/kernels_gdn_base.cuh"), "kernels_gdn_base safe helpers")
    check("pf_env_gr_upmix_4s" in read("engine/src/prefill/kernels.cu"), "prefill kernels.cu cached env")
    check("gw_safe_decay_exp" in read("engine/src/q4lite/q4_gdn_wmma.cu"), "q4_gdn_wmma safe helpers")
    check("wave32_reduce_sum_f32" in read("engine/src/q4lite/q4_gdn_wmma_g12.inc"), "q4_gdn_wmma_g12 wave32 primitives")
    check("i8_silu_safe" in read("engine/src/kernels/cuda/i8_expert_kernels.cuh"), "i8_expert_kernels safe SiLU")
    check("fminf(fmaxf(diff, -103.972077f), 0.0f)" in read("engine/src/kernels/cuda/native_flash_attn.cu"), "native_flash_attn clamped safe_expf")

    # 3. Muse Glimmer 1.5-30B s11p37 invariants
    check("dot_q8_0_avx2" in read("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp"), "Glimmer LoRA SGMV Q8_0 AVX2")
    check("dot_fp32_avx2" in read("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp"), "Glimmer LoRA SGMV FP32 AVX2")
    check("struct ScratchBuffers" in read("engine/src/glimmer/glimmer_dflash2_drafter.hpp"), "Glimmer DFlash-2 hoisted scratch")
    check("thread_local std::vector<float> mid_san" in read("engine/src/glimmer/glimmer_fused_down_residual.hpp"), "Glimmer Fused Down hoisted mid_san")
    check("struct FlashPrefillScratch" in read("engine/src/glimmer/glimmer_flash_prefill_swa.hpp"), "Glimmer Flash Prefill scratch")
    check("__shfl_up(prefix, offset, 32)" in read("engine/src/glimmer/glimmer_gpu_sampler.hpp"), "Glimmer GPU Sampler Wave32 scan")
    check("permlanex16_f32_w9" in read("engine/src/glimmer/hip/glimmer_w9_dual_head_attn8_gfx1101.hpp"), "Glimmer w9 dual head permlanex16")
    check("s_sudot4_m16_env" in read("engine/src/glimmer/glimmer_e2e_runner.cpp"), "Glimmer e2e runner cached envs")

    # 4. Ironclad repo guards vs s11p25_8464dac_baseline
    res = subprocess.run(
        ["git", "diff", "--name-status", "s11p25_8464dac_baseline"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    eng_del = [l for l in res.stdout.splitlines() if l.startswith("D\tengine/")]
    pub_ed = [l for l in res.stdout.splitlines() if "\tengine/include/strata/" in l]
    mix_ed = [l for l in res.stdout.splitlines() if "\tengine/src/mix/" in l]
    check(len(eng_del) == 0, f"Forbidden engine/ deletions: {eng_del}")
    check(len(pub_ed) == 0, f"Forbidden engine/include/strata/ edits: {pub_ed}")
    check(len(mix_ed) == 0, f"Forbidden engine/src/mix/ edits: {mix_ed}")

    print("ALL_S11P37_WIRING_AUDIT_PASS")


if __name__ == "__main__":
    main()
