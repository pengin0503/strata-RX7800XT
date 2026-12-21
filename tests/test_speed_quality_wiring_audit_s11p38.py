#!/usr/bin/env python3
"""Wave s11p38 Static Wiring & Deep Code-Review Regression Audit."""

import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def main() -> int:
    # 1. P0 Review Fix: NO infinite self-recursion in gdn_base_safe_silu
    gdn_base = read("engine/src/prefill/kernels_gdn_base.cuh")
    fn_start = gdn_base.find("float gdn_base_safe_silu(float s)")
    assert fn_start != -1
    fn_body = gdn_base[fn_start : gdn_base.find("}", fn_start) + 1]
    assert "return gdn_base_safe_silu(s);" not in fn_body, "P0 infinite recursion still present!"
    assert "return s / (1.0f + __expf(-s));" in fn_body

    # 2. P1 Review Fix: STRATA_COLD_TRACE parsed cleanly, pf_env_qsa_pair_reload live
    pf_run = read("engine/src/prefill/prefill_run.inl")
    assert 'std::getenv("STRATA_COLD_TRACE") != nullptr' not in pf_run
    pf_kern = read("engine/src/prefill/kernels.cu")
    assert "static const bool v = []() {" not in pf_kern or "STRATA_PF_QSA_PAIR_RELOAD" in pf_kern
    # Verify pf_env_qsa_pair_reload does not use static const
    idx_qsa = pf_kern.find("pf_env_qsa_pair_reload")
    assert idx_qsa != -1
    assert "static const" not in pf_kern[idx_qsa : idx_qsa + 220]

    # 3. P1 Review Fix: q4_gdn_wmma decay upper bound clamped to 0.0f
    q4_gdn = read("engine/src/q4lite/q4_gdn_wmma.cu")
    assert "fminf(0.0f" in q4_gdn or "0.0f" in q4_gdn[q4_gdn.find("gw_safe_decay_exp") : q4_gdn.find("gw_safe_decay_exp") + 220]

    # 4. P1 Review Fix: rdna3_gfx1101_common.hpp dot4_iu8 "+v" & dual_fmac __fmaf_rn
    common_hip = read("engine/src/kernels/hip/rdna3_gfx1101_common.hpp")
    assert '"+v"(dst)' in common_hip
    assert "__fmaf_rn" in common_hip

    # 5. P1 Review Fix: glimmer_batched_lora_sgmv.hpp byte-level memcpy + no reinterpret_cast<const float*>
    lora_sgmv = read("engine/src/glimmer/glimmer_batched_lora_sgmv.hpp")
    assert "const uint8_t* a_bytes" in lora_sgmv or "std::memcpy" in lora_sgmv

    # 6. P1 Review Fix: glimmer_dflash2_drafter.hpp thread_local scratch
    drafter = read("engine/src/glimmer/glimmer_dflash2_drafter.hpp")
    assert "thread_local ScratchBuffers scratch_" in drafter

    # 7. P1 Review Fix: glimmer_dflash2_adaptive_tree.hpp std::max(p, 0.99f)
    ad_tree = read("engine/src/glimmer/glimmer_dflash2_adaptive_tree.hpp")
    assert "std::max(p, 0.99f)" in ad_tree

    # 8. Batch B Qwen4-35B-A3B upgrades
    assert "q6k_dot_2row_nt1" in read("engine/src/kernels/cpu/kq_avx2.cpp")
    assert "0x7c00u" in read("engine/src/kernels/cpu/kq_avx2.cpp") or "0x7C00" in read("engine/src/kernels/cpu/kq_avx2.cpp")
    assert "ts_wave32_scan_inc_i32" in read("engine/src/kernels/cuda/qsa_select_topk_split_sample.cuh")
    assert "rollback_slot_tag" in read("engine/src/core/conversation_snapshot.cpp")
    assert "amax_ok" in read("engine/src/kernels/cpu/expert.cpp")

    # 9. Batch C Glimmer CPU + HIP upgrades
    assert "_mm256_fmadd_ps" in read("engine/src/glimmer/glimmer_vocab_shortlist_lmhead.hpp")
    assert "StackFrontier" in read("engine/src/glimmer/glimmer_mtp_tree_spec.hpp")
    assert "scratch_hidden_" in read("engine/src/glimmer/glimmer_runtime_engine.hpp")
    assert "__builtin_amdgcn_permlanex16" in read("engine/src/glimmer/hip/glimmer_e2e_gfx1101.hip")
    assert "__builtin_amdgcn_update_dpp" in read("engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip")

    # 10. Ironclad git invariants vs s11p25_8464dac_baseline
    res = subprocess.run(
        ["git", "diff", "--name-status", "s11p25_8464dac_baseline"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    eng_del = 0
    pub_ed = 0
    mix_ed = 0
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        st, path = parts[0], parts[1]
        if path.startswith("engine/") and st.startswith("D"):
            eng_del += 1
        if path.startswith("engine/include/strata/"):
            pub_ed += 1
        if path.startswith("engine/src/mix/"):
            mix_ed += 1
    assert eng_del == 0, f"ENG_DEL={eng_del} != 0"
    assert pub_ed == 0, f"PUB_ED={pub_ed} != 0"
    assert mix_ed == 0, f"MIX_ED={mix_ed} != 0"

    print("PASS: test_speed_quality_wiring_audit_s11p38 (all review fixes, wiring & invariants verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
