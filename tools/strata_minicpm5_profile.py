#!/usr/bin/env python3
"""
MiniCPM5-15B-A2.5B + DSpark RX 7800 XT (16 GB VRAM) + 32 GB DDR5-5600
Zero-SSD Budget Planner & Dual-OS Launcher Generator (Linux ROCm 10.2.0 + Windows 11).

Primary targets (256K-512K 0-SSD):
  - Q5_K_M (10.8355 GiB, 6.20 bpw, imatrix, Q8_0 attn/shared):
      * 256K 100% VRAM on Linux (q4_0 / octave3) & Win11 (octave3)
      * 512K 100% VRAM on Linux (octave3) / <2 GiB RAM-hybrid (0-SSD) on Win11 (octave3)
  - Q4_K_M / IQ4_NL (9.1046 GiB, 5.21 bpw):
      * 512K 100% VRAM on BOTH Linux & Win11 (octave3)
  - Draft: openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (0.8032 GiB BF16 or ~0.30 GiB Q4_K_M, 5L, block_size=7)
  - Combined KV: 33 layers (28 target + 5 DSpark) x 2 KV heads x 128 head_dim
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

B_TO_GIB = 1.0 / float(1024 ** 3)

PLATFORM_CAPS: Dict[str, Tuple[float, float, float]] = {
    "linux-rocm10.2": (15.50, 14.42, 27.50),  # (safe_vram_gib, partial_pin_gib, usable_ram_gib)
    "win11":          (14.50, 13.42, 25.50),  # 14,848 MiB WDDM safe cap
}

TARGET_LAYERS = 28
MOE_LAYERS = 27
EXPERTS_PER_LAYER = 160
TOTAL_ROUTED_EXPERTS = MOE_LAYERS * EXPERTS_PER_LAYER  # 4,320 routed experts
NON_ROUTED_PARAMS = 1_410_000_000  # embd + lm_head + L0 dense + 27 shared + 28 attn (~1.41B)
DSPARK_LAYERS = 5
KV_HEADS = 2
HEAD_DIM = 128
DSPARK_BF16_BYTES = 862_445_472    # 0.8032 GiB exact
DSPARK_Q4_K_M_BYTES = 322_122_547  # ~0.3000 GiB (saves ~0.5032 GiB VRAM)

DSPARK_QUANTS: Dict[str, Tuple[int, str]] = {
    "bf16":   (DSPARK_BF16_BYTES,   "MiniCPM5-15B-A2.5B-DSpark.gguf"),
    "q4_k_m": (DSPARK_Q4_K_M_BYTES, "MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf"),
}

STRATA_MINICPM5_OPT_FLAGS: Tuple[Tuple[str, str], ...] = (
    ("STRATA_MINICPM5_RDNA3_FA",         "strata::minicpm5::rdna3_fa"),
    ("STRATA_MINICPM5_MOE_RDNA3",        "strata::minicpm5::moe_rdna3"),
    ("STRATA_MINICPM5_DUAL_STREAM",      "strata::minicpm5::dual_stream"),
    ("STRATA_MINICPM5_NT_MALL",          "strata::minicpm5::nt_mall"),
    ("STRATA_MINICPM5_PREFETCH_ROUTE",   "strata::minicpm5::prefetch_route"),
    ("STRATA_MINICPM5_DSPARK",           "strata::minicpm5::dspark"),
    ("STRATA_MINICPM5_OCTAVE_KV",        "strata::minicpm5::octave_kv"),
    ("STRATA_MINICPM5_HOTSET_REBALANCE", "strata::minicpm5::hotset_rebalance"),
    ("STRATA_MINICPM5_ZEN5_COLD_EXPERT", "strata::minicpm5::zen5_cold_expert"),
    ("STRATA_MINICPM5_TRUSTKL_TOPK",     "strata::minicpm5::trustkl_topk"),
    ("STRATA_MINICPM5_MONOMOE",          "strata::minicpm5::monomoe"),
    ("STRATA_MINICPM5_OS_TUNE",          "strata::minicpm5::os_tune"),
)


@dataclass(frozen=True)
class QuantSpec:
    key: str
    repo: str
    filename: str
    exact_bytes: int
    bpw: float

    @property
    def gib(self) -> float:
        return self.exact_bytes * B_TO_GIB


QUANTS: Dict[str, QuantSpec] = {
    "q5_k_m": QuantSpec("q5_k_m", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q5_K_M.gguf", 11_634_537_760, 6.20),
    "q4_k_m": QuantSpec("q4_k_m", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",  9_775_936_800, 5.21),
    "iq4_nl": QuantSpec("iq4_nl", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-IQ4_NL.gguf",  9_775_936_800, 5.21),
    "q4_k_s": QuantSpec("q4_k_s", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_S.gguf",  9_120_000_000, 4.86),
    "iq4_xs": QuantSpec("iq4_xs", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-IQ4_XS.gguf",  8_550_000_000, 4.56),
    "q4_k_l": QuantSpec("q4_k_l", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_L.gguf", 10_590_000_000, 5.64),
    "q5_k_s": QuantSpec("q5_k_s", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q5_K_S.gguf", 10_875_630_880, 5.80),
    "q6_k_s": QuantSpec("q6_k_s", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q6_K_S.gguf", 12_721_124_640, 6.78),
    "q6_k":   QuantSpec("q6_k",   "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q6_K.gguf",   13_330_609_440, 7.11),
    "q8_0":   QuantSpec("q8_0",   "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q8_0.gguf",   15_971_710_240, 8.52),
}

# Bytes per element for (K, V).
# octave3: OctaveKV 3-bit K3V3 compact + F16/Q8_0 sink & recent protected window
# (~3.2 bpw nominal / 0.3697 B/elem effective per K or V -> ~1.525 GiB @ 256K 33L, ~3.05 GiB @ 512K 33L).
KV_BYTES_PER_ELEM: Dict[str, Tuple[float, float]] = {
    "f16":     (2.0, 2.0),
    "q8_0":    (34.0 / 32.0, 34.0 / 32.0),
    "k8v4":    (34.0 / 32.0, 18.0 / 32.0),
    "q4_0":    (18.0 / 32.0, 18.0 / 32.0),
    "octave3": (0.3697, 0.3697),
}


def compute_kv_gib(ctx_tokens: int, kv_fmt: str, use_dspark: bool) -> Dict[str, float]:
    bk, bv = KV_BYTES_PER_ELEM[kv_fmt]
    per_layer_per_tok = KV_HEADS * HEAD_DIM * (bk + bv)
    target_kv = TARGET_LAYERS * ctx_tokens * per_layer_per_tok * B_TO_GIB
    draft_kv = (DSPARK_LAYERS * ctx_tokens * per_layer_per_tok * B_TO_GIB) if use_dspark else 0.0
    return {
        "target_28l_kv_gib": round(target_kv, 4),
        "dspark_5l_kv_gib": round(draft_kv, 4),
        "total_kv_gib": round(target_kv + draft_kv, 4),
    }


def compute_expert_residency(qspec: QuantSpec, ram_spill_gib: float) -> Dict[str, object]:
    """Compute exact hot-expert count in VRAM vs cold-expert DDR5 RAM spill (strict 0-SSD)."""
    # Non-routed tensors (embd, lm_head, L0 dense, 27 shared experts, 28 attn layers) stay Q8_0 in VRAM.
    non_routed_gib = min(qspec.gib * 0.20, NON_ROUTED_PARAMS * (34.0 / 32.0) * B_TO_GIB)
    routed_total_gib = max(1e-6, qspec.gib - non_routed_gib)
    per_expert_gib = routed_total_gib / float(TOTAL_ROUTED_EXPERTS)

    if ram_spill_gib <= 0.0:
        cold_experts = 0
        hot_experts = TOTAL_ROUTED_EXPERTS
        actual_ram_spill_gib = 0.0
    else:
        cold_experts = min(TOTAL_ROUTED_EXPERTS, int(math.ceil(ram_spill_gib / per_expert_gib)))
        hot_experts = TOTAL_ROUTED_EXPERTS - cold_experts
        actual_ram_spill_gib = cold_experts * per_expert_gib

    return {
        "total_routed_experts": TOTAL_ROUTED_EXPERTS,
        "moe_layers": MOE_LAYERS,
        "experts_per_layer": EXPERTS_PER_LAYER,
        "non_routed_pinned_gib": round(non_routed_gib, 4),
        "routed_experts_total_gib": round(routed_total_gib, 4),
        "per_expert_mib": round(per_expert_gib * 1024.0, 3),
        "hot_experts_vram": hot_experts,
        "cold_experts_ram": cold_experts,
        "hot_experts_per_layer_avg": round(hot_experts / float(MOE_LAYERS), 2),
        "cold_experts_per_layer_avg": round(cold_experts / float(MOE_LAYERS), 2),
        "vram_hot_pct": round(100.0 * hot_experts / float(TOTAL_ROUTED_EXPERTS), 2),
        "cold_ram_spill_gib": round(actual_ram_spill_gib, 4),
        "ssd_spill_gib": 0.0,
    }


def plan_minicpm5(
    quant: str = "q5_k_m",
    ctx_tokens: int = 262144,
    kv_fmt: Optional[str] = None,
    platform: str = "linux-rocm10.2",
    use_dspark: bool = True,
    dspark_quant: str = "bf16",
) -> Dict[str, object]:
    qspec = QUANTS[quant]
    safe_cap, partial_pin, usable_ram = PLATFORM_CAPS[platform]
    if kv_fmt is None:
        if ctx_tokens <= 131072:
            kv_fmt = "q8_0" if platform == "linux-rocm10.2" else "k8v4"
        elif ctx_tokens <= 262144:
            kv_fmt = "q4_0" if platform == "linux-rocm10.2" else "octave3"
        else:
            kv_fmt = "octave3"

    kv = compute_kv_gib(ctx_tokens, kv_fmt, use_dspark)
    dspark_bytes, dspark_filename = DSPARK_QUANTS[dspark_quant]
    dspark_gib = (dspark_bytes * B_TO_GIB) if use_dspark else 0.0
    scratch_gib = 0.70
    total_need = qspec.gib + dspark_gib + kv["total_kv_gib"] + scratch_gib

    if total_need <= safe_cap:
        mode = "100%_VRAM_ALL_RESIDENT"
        vram_used = total_need
        ram_used = 0.0
        dspark_block = 7
    else:
        mode = "MOE_HYBRID_ZERO_SSD"
        vram_used = partial_pin
        ram_used = max(0.0, total_need - partial_pin)
        dspark_block = 5 if (ram_used / qspec.gib) <= 0.25 else 4

    zero_ssd_ok = ram_used <= usable_ram
    expert_residency = compute_expert_residency(qspec, ram_used)

    ctk, ctv = {
        "f16":     ("f16", "f16"),
        "q8_0":    ("q8_0", "q8_0"),
        "k8v4":    ("q8_0", "q4_0"),
        "q4_0":    ("q4_0", "q4_0"),
        "octave3": ("q4_0", "q4_0"),
    }[kv_fmt]

    env_map: Dict[str, str] = {
        "ROCBLAS_USE_HIPBLASLT": "1",
    }
    if kv_fmt == "octave3":
        env_map["STRATA_MINICPM5_OCTAVE_KV"] = "1"
    if use_dspark and dspark_quant == "q4_k_m":
        env_map["STRATA_MINICPM5_DSPARK_QUANT"] = "q4_k_m"
    if mode == "MOE_HYBRID_ZERO_SSD":
        env_map["GGML_CUDA_DISABLE_GRAPHS"] = "1"

    args = [
        "llama-server",
        f"-m {qspec.filename}",
        f"-c {ctx_tokens}", "-np 1", "-b 2048", "-ub 512", "-fa on", "--jinja",
        f"-ctk {ctk}", f"-ctv {ctv}", "--no-mmap", "-ngl 99",
        "--temp 0.7", "--top-p 0.95", "--min-p 0",
    ]
    if use_dspark:
        args.append(
            f"-md {dspark_filename} --spec-type draft-dspark "
            f"--spec-draft-n-max {dspark_block} --n-gpu-layers-draft 99 "
            f"--spec-draft-type-k {ctk} --spec-draft-type-v {ctv}"
        )
    if mode == "MOE_HYBRID_ZERO_SSD":
        args.append("--fit off")

    core = " ".join(args)
    lin_env = "env -u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES " + " ".join(f"{k}={v}" for k, v in env_map.items())
    ps1_env = "; ".join(f'$env:{k}="{v}"' for k, v in env_map.items())

    return {
        "model": "MiniCPM5-15B-A2.5B (28L, 160E top-16 + 1 shared, Gated GQA 32Q/2KV D=128)",
        "repo": qspec.repo,
        "filename": qspec.filename,
        "quant": quant,
        "weights_gib": round(qspec.gib, 4),
        "dspark_quant": dspark_quant if use_dspark else "none",
        "dspark_gib": round(dspark_gib, 4),
        "platform": platform,
        "safe_vram_cap_gib": safe_cap,
        "ctx_tokens": ctx_tokens,
        "kv_fmt": kv_fmt,
        "use_dspark": use_dspark,
        "dspark_block_size": dspark_block if use_dspark else 0,
        "mode": mode,
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "headroom_gib": round(safe_cap - vram_used, 3),
        "zero_ssd_ok": zero_ssd_ok,
        "kv_breakdown": kv,
        "expert_residency": expert_residency,
        "launch_cmd": f"{lin_env} {core}",
        "launch_ps1": f"{ps1_env}; & {core}",
    }


def audit_wiring(strata_llama_dir: Optional[Path] = None) -> Dict[str, object]:
    """Verify all 12 STRATA_MINICPM5_* flags are wired into engine/third_party/strata-llama/."""
    if strata_llama_dir is None:
        repo_root = Path(__file__).resolve().parent.parent
        strata_llama_dir = repo_root / "engine" / "third_party" / "strata-llama"

    source_exts = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh"}
    wired_flags: Dict[str, List[str]] = {flag: [] for flag, _ in STRATA_MINICPM5_OPT_FLAGS}

    if strata_llama_dir.is_dir():
        for path in sorted(strata_llama_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in source_exts:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(path.relative_to(strata_llama_dir))
            for flag, helper in STRATA_MINICPM5_OPT_FLAGS:
                if flag in text or f"{helper}(" in text:
                    wired_flags[flag].append(rel)

    missing_flags = [flag for flag, files in wired_flags.items() if not files]
    wired_count = len(STRATA_MINICPM5_OPT_FLAGS) - len(missing_flags)
    return {
        "strata_llama_dir": str(strata_llama_dir),
        "total_flags": len(STRATA_MINICPM5_OPT_FLAGS),
        "wired_count": wired_count,
        "all_wired": len(missing_flags) == 0,
        "missing_flags": missing_flags,
        "wired_flags": {k: v for k, v in wired_flags.items() if v},
    }


def self_test() -> None:
    # 0. Verify all added quants and octave3 KV footprints (~1.525 GiB @ 256K, ~3.05 GiB @ 512K)
    assert abs(QUANTS["q4_k_l"].gib - 9.8627) < 0.005, QUANTS["q4_k_l"]
    assert abs(QUANTS["iq4_nl"].gib - 9.1046) < 0.001, QUANTS["iq4_nl"]
    assert abs(QUANTS["q4_k_s"].gib - 8.4937) < 0.005, QUANTS["q4_k_s"]
    assert abs(QUANTS["iq4_xs"].gib - 7.9628) < 0.005, QUANTS["iq4_xs"]
    kv_256 = compute_kv_gib(262144, "octave3", True)["total_kv_gib"]
    kv_512 = compute_kv_gib(524288, "octave3", True)["total_kv_gib"]
    assert abs(kv_256 - 1.525) < 0.01, kv_256
    assert abs(kv_512 - 3.050) < 0.02, kv_512

    # 1. Q5_K_M + DSpark @ 128K fits 100% VRAM on Linux (q8_0) & Win11 (k8v4)
    r_lin_128 = plan_minicpm5("q5_k_m", 131072, "q8_0", "linux-rocm10.2", True)
    assert r_lin_128["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_128["dspark_block_size"] == 7, r_lin_128
    r_win_128 = plan_minicpm5("q5_k_m", 131072, "k8v4", "win11", True)
    assert r_win_128["mode"] == "100%_VRAM_ALL_RESIDENT" and r_win_128["dspark_block_size"] == 7, r_win_128

    # 2. Q5_K_M + DSpark @ 256K (q4_0 Linux, octave3 Linux & Win11) -> 100% VRAM
    r_lin_256_q4 = plan_minicpm5("q5_k_m", 262144, "q4_0", "linux-rocm10.2", True)
    assert r_lin_256_q4["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_256_q4["vram_used_gib"] <= 15.50, r_lin_256_q4
    assert r_lin_256_q4["expert_residency"]["hot_experts_vram"] == TOTAL_ROUTED_EXPERTS
    assert r_lin_256_q4["expert_residency"]["cold_experts_ram"] == 0

    r_lin_256_oct = plan_minicpm5("q5_k_m", 262144, "octave3", "linux-rocm10.2", True)
    assert r_lin_256_oct["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_256_oct["vram_used_gib"] <= 15.50, r_lin_256_oct

    r_win_256_oct = plan_minicpm5("q5_k_m", 262144, "octave3", "win11", True)
    assert r_win_256_oct["mode"] == "100%_VRAM_ALL_RESIDENT" and r_win_256_oct["vram_used_gib"] <= 14.50, r_win_256_oct

    # 3. Q5_K_M + DSpark @ 512K: Linux (octave3) -> 100% VRAM; Win11 (octave3) -> MOE_HYBRID_ZERO_SSD with <2 GiB RAM spill
    r_lin_512_q5 = plan_minicpm5("q5_k_m", 524288, "octave3", "linux-rocm10.2", True)
    assert r_lin_512_q5["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_512_q5["vram_used_gib"] <= 15.50, r_lin_512_q5
    assert r_lin_512_q5["expert_residency"]["cold_experts_ram"] == 0

    r_win_512_q5 = plan_minicpm5("q5_k_m", 524288, "octave3", "win11", True)
    assert r_win_512_q5["mode"] == "MOE_HYBRID_ZERO_SSD" and r_win_512_q5["zero_ssd_ok"], r_win_512_q5
    assert 0.0 < r_win_512_q5["ram_used_gib"] < 2.0, r_win_512_q5
    res_w512 = r_win_512_q5["expert_residency"]
    assert res_w512["cold_experts_ram"] > 0 and res_w512["hot_experts_vram"] + res_w512["cold_experts_ram"] == TOTAL_ROUTED_EXPERTS
    assert res_w512["cold_ram_spill_gib"] < 2.0 and res_w512["ssd_spill_gib"] == 0.0, res_w512

    # 4. Q4_K_M & IQ4_NL + DSpark @ 512K (octave3) -> 100% VRAM on BOTH Linux & Win11
    for qname in ("q4_k_m", "iq4_nl"):
        for plat, cap in (("linux-rocm10.2", 15.50), ("win11", 14.50)):
            r = plan_minicpm5(qname, 524288, "octave3", plat, True)
            assert r["mode"] == "100%_VRAM_ALL_RESIDENT" and r["vram_used_gib"] <= cap, (qname, plat, r)
            assert r["expert_residency"]["hot_experts_vram"] == TOTAL_ROUTED_EXPERTS
            assert r["expert_residency"]["cold_experts_ram"] == 0

    # 5. Q4_K_M + DSpark @ 512K Linux (q4_0 KV) fits 100% VRAM
    r_lin_512_q4 = plan_minicpm5("q4_k_m", 524288, "q4_0", "linux-rocm10.2", True)
    assert r_lin_512_q4["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_512_q4["vram_used_gib"] <= 15.50, r_lin_512_q4

    # 6. Q8_0 @ 256K falls back cleanly to 0-SSD Hybrid with exact hot/cold expert split
    r_q8_hyb = plan_minicpm5("q8_0", 262144, "k8v4", "linux-rocm10.2", True)
    assert r_q8_hyb["mode"] == "MOE_HYBRID_ZERO_SSD" and r_q8_hyb["zero_ssd_ok"] and r_q8_hyb["dspark_block_size"] in (4, 5), r_q8_hyb
    assert r_q8_hyb["expert_residency"]["cold_experts_ram"] > 0

    # 7. DSpark quant bf16 (0.8032 GiB) vs q4_k_m (~0.30 GiB) VRAM savings
    r_dsp_bf16 = plan_minicpm5("q5_k_m", 262144, "q4_0", "linux-rocm10.2", True, "bf16")
    r_dsp_q4km = plan_minicpm5("q5_k_m", 262144, "q4_0", "linux-rocm10.2", True, "q4_k_m")
    assert r_dsp_bf16["dspark_quant"] == "bf16" and abs(r_dsp_bf16["dspark_gib"] - 0.8032) < 0.001, r_dsp_bf16
    assert r_dsp_q4km["dspark_quant"] == "q4_k_m" and abs(r_dsp_q4km["dspark_gib"] - 0.3000) < 0.005, r_dsp_q4km
    assert (r_dsp_bf16["vram_used_gib"] - r_dsp_q4km["vram_used_gib"]) > 0.49
    assert "STRATA_MINICPM5_DSPARK_QUANT=q4_k_m" in r_dsp_q4km["launch_cmd"]

    # 8. --audit-wiring detector contract (empty vs all-12 wired)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        empty_res = audit_wiring(tmp_path)
        assert not empty_res["all_wired"] and empty_res["wired_count"] == 0, empty_res
        (tmp_path / "minicpm5-moe.cpp").write_text(
            "\n".join(flag for flag, _ in STRATA_MINICPM5_OPT_FLAGS), encoding="utf-8"
        )
        full_res = audit_wiring(tmp_path)
        assert full_res["all_wired"] and full_res["wired_count"] == 12, full_res

    print("strata_minicpm5_profile.py --self-test: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniCPM5-15B-A2.5B + DSpark RX 7800 XT 0-SSD Budget Planner")
    ap.add_argument("--quant", choices=list(QUANTS.keys()), default="q5_k_m")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--kv", choices=list(KV_BYTES_PER_ELEM.keys()), default=None)
    ap.add_argument("--platform", choices=list(PLATFORM_CAPS.keys()), default="linux-rocm10.2")
    ap.add_argument("--dspark-quant", choices=list(DSPARK_QUANTS.keys()), default="bf16")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--audit-wiring", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.audit_wiring:
        report = audit_wiring()
        print(json.dumps(report, indent=2))
        return 0 if report["all_wired"] else 1
    print(
        json.dumps(
            plan_minicpm5(
                args.quant,
                args.ctx,
                args.kv,
                args.platform,
                not args.no_dspark,
                args.dspark_quant,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
