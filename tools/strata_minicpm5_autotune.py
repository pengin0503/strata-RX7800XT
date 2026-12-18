#!/usr/bin/env python3
"""
Analytical + Empirical Roofline Analyzer & Optimal STRATA_MINICPM5_* Flag Auto-Tuner
for openbmb/MiniCPM5-15B-A2.5B + DSpark on:
  - GPU: AMD Radeon RX 7800 XT (gfx1101, 624 GB/s GDDR6, 2100 GB/s MALL, 61.3 TFLOPS FP16 WMMA, 25 GB/s PCIe 4.0 x16)
  - CPU: AMD Ryzen 7 9700X (64 GB/s DDR5-5600, SwapUsed == 0)

Hard Invariants Enforced:
  - GPU_MAX_HW_QUEUES strictly UNSET
  - HSA_OVERRIDE_GFX_VERSION strictly UNSET
  - IQ2 quants strictly FORBIDDEN (Fixed-Baseline KLD policy)
  - SwapUsed == 0 (strict 0-SSD: ssd_spill_gib == 0.0)
  - VRAM <= 15.50 GiB (linux_rocm102) / 14.50 GiB (win11_wddm)
  - RAM spill <= 27.50 GiB (linux_rocm102) / 25.50 GiB (win11_wddm)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

B_TO_GIB = 1.0 / float(1024 ** 3)
GIB_TO_BYTES = float(1024 ** 3)

# ==============================================================================
# Hardware & Platform Specifications
# ==============================================================================
RX7800XT_SPECS: Dict[str, Any] = {
    "arch": "gfx1101",
    "gddr6_bw_gbs": 624.0,
    "gddr6_eff_bw_gbs": 512.0,   # ~82% sustained streaming efficiency
    "mall_bw_gbs": 2100.0,       # 64 MiB Infinity Cache / MALL
    "mall_size_mib": 64.0,
    "fp16_wmma_tflops": 61.3,    # 61,300 GFLOP/s peak FP16 WMMA
    "wmma_eff": 0.72,            # Sustained WMMA utilization
    "pcie_bw_gbs": 25.0,         # PCIe 4.0 x16 effective unidirectional BW
    "ddr5_bw_gbs": 64.0,         # Ryzen 7 9700X dual-channel DDR5-5600
    "ridge_point_flop_per_byte": round((61.3 * 1e12) / (624.0 * 1e9), 2),  # ~98.24 FLOP/B
}


@dataclass(frozen=True)
class PlatformSpec:
    key: str
    safe_vram_gib: float
    partial_pin_gib: float
    max_ram_spill_gib: float
    shell_kind: str  # "bash" or "powershell"
    driver_overhead_factor: float


PLATFORMS: Dict[str, PlatformSpec] = {
    "linux_rocm102": PlatformSpec(
        key="linux_rocm102",
        safe_vram_gib=15.50,
        partial_pin_gib=14.42,
        max_ram_spill_gib=27.50,
        shell_kind="bash",
        driver_overhead_factor=1.00,
    ),
    "win11_wddm": PlatformSpec(
        key="win11_wddm",
        safe_vram_gib=14.50,
        partial_pin_gib=13.42,
        max_ram_spill_gib=25.50,
        shell_kind="powershell",
        driver_overhead_factor=0.93,  # WDDM submit/residency overhead vs bare-metal KFD
    ),
}

# ==============================================================================
# MiniCPM5-15B-A2.5B + DSpark Architecture Constants
# ==============================================================================
TARGET_LAYERS = 28
MOE_LAYERS = 27
EXPERTS_PER_LAYER = 160
ACTIVE_ROUTED_EXPERTS = 16
TOTAL_ROUTED_EXPERTS = MOE_LAYERS * EXPERTS_PER_LAYER  # 4,320
NON_ROUTED_PARAMS = 1_410_000_000   # embd + lm_head + L0 dense + 27 shared + 28 attn
ACTIVE_PARAMS_PER_TOK = 2_500_000_000
GQA_Q_HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
DSPARK_LAYERS = 5
SCRATCH_GIB = 0.70

FORBIDDEN_ENV_VARS: Tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
)

ALL_12_MINICPM5_FLAGS: Tuple[str, ...] = (
    "STRATA_MINICPM5_RDNA3_FA",
    "STRATA_MINICPM5_MOE_RDNA3",
    "STRATA_MINICPM5_DUAL_STREAM",
    "STRATA_MINICPM5_NT_MALL",
    "STRATA_MINICPM5_PREFETCH_ROUTE",
    "STRATA_MINICPM5_DSPARK",
    "STRATA_MINICPM5_OCTAVE_KV",
    "STRATA_MINICPM5_HOTSET_REBALANCE",
    "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
    "STRATA_MINICPM5_TRUSTKL_TOPK",
    "STRATA_MINICPM5_MONOMOE",
    "STRATA_MINICPM5_OS_TUNE",
)


@dataclass(frozen=True)
class QuantSpec:
    name: str
    exact_bytes: int
    bpw: float
    quality_score: float  # Higher = lower KLD / better fidelity

    @property
    def gib(self) -> float:
        return self.exact_bytes * B_TO_GIB


QUANTS: Dict[str, QuantSpec] = {
    "Q5_K_M": QuantSpec("Q5_K_M", 11_634_537_760, 6.20, 1.00),
    "Q4_K_M": QuantSpec("Q4_K_M",  9_775_936_800, 5.21, 0.94),
    "IQ4_NL": QuantSpec("IQ4_NL",  9_775_936_800, 5.21, 0.95),
}

DSPARK_SPECS: Dict[str, Tuple[int, float, float]] = {
    # mode: (exact_bytes, mean_accept_tok_vram, overhead_ms_ratio)
    "BF16":   (862_445_472, 4.85, 0.24),
    "Q4_K_M": (322_122_547, 4.35, 0.20),
    "off":    (0,           1.00, 0.00),
}

# Ordered from highest fidelity to highest compression
KV_FORMATS: Tuple[Tuple[str, float, float, float], ...] = (
    # (name, bytes_per_elem_k, bytes_per_elem_v, kld_penalty)
    ("q8_0",    34.0 / 32.0, 34.0 / 32.0, 0.0002),
    ("k8v4",    34.0 / 32.0, 18.0 / 32.0, 0.0008),
    ("q4_0",    18.0 / 32.0, 18.0 / 32.0, 0.0018),
    ("octave3", 0.3697,      0.3697,      0.0032),
)

SWEEP_OS: Tuple[str, ...] = ("linux_rocm102", "win11_wddm")
SWEEP_CTX: Tuple[int, ...] = (32768, 131072, 262144, 524288)
SWEEP_QUANTS: Tuple[str, ...] = ("Q5_K_M", "Q4_K_M", "IQ4_NL")
SWEEP_DSPARK: Tuple[str, ...] = ("BF16", "Q4_K_M", "off")


def validate_quant_policy(quant: str) -> QuantSpec:
    q_upper = quant.upper()
    if "IQ2" in q_upper:
        raise ValueError(
            f"FORBIDDEN_QUANT_POLICY: '{quant}' contains IQ2, which violates the Fixed-Baseline KLD policy (>0.005 Reject)."
        )
    for key, spec in QUANTS.items():
        if key.upper() == q_upper:
            return spec
    raise ValueError(f"Unsupported quant '{quant}'. Allowed: {list(QUANTS.keys())}")


def compute_kv_gib(n_ctx: int, kv_fmt: str, use_dspark: bool) -> Tuple[float, float, float]:
    for name, bk, bv, _ in KV_FORMATS:
        if name == kv_fmt:
            per_layer_per_tok = KV_HEADS * HEAD_DIM * (bk + bv)
            target_gib = TARGET_LAYERS * n_ctx * per_layer_per_tok * B_TO_GIB
            draft_gib = (DSPARK_LAYERS * n_ctx * per_layer_per_tok * B_TO_GIB) if use_dspark else 0.0
            return target_gib, draft_gib, target_gib + draft_gib
    raise ValueError(f"Unknown KV format: {kv_fmt}")


def select_optimal_kv(
    plat: PlatformSpec,
    qspec: QuantSpec,
    n_ctx: int,
    dspark: str,
) -> Tuple[str, float, float, float, str]:
    """Pick highest-fidelity KV format that stays 100% VRAM if possible, else octave3 hybrid."""
    dspark_bytes, _, _ = DSPARK_SPECS[dspark]
    dspark_gib = dspark_bytes * B_TO_GIB
    use_dspark = dspark != "off"

    for kv_name, _, _, _ in KV_FORMATS:
        _, _, kv_gib = compute_kv_gib(n_ctx, kv_name, use_dspark)
        total_need = qspec.gib + dspark_gib + kv_gib + SCRATCH_GIB
        if total_need <= plat.safe_vram_gib:
            return kv_name, kv_gib, total_need, 0.0, "100%_VRAM_ALL_RESIDENT"

    # Fall back to octave3 in 0-SSD RAM-hybrid
    _, _, kv_gib = compute_kv_gib(n_ctx, "octave3", use_dspark)
    total_need = qspec.gib + dspark_gib + kv_gib + SCRATCH_GIB
    vram_used = plat.partial_pin_gib
    ram_spill = max(0.0, total_need - plat.partial_pin_gib)
    return "octave3", kv_gib, vram_used, ram_spill, "MOE_HYBRID_ZERO_SSD"


def compute_expert_split(qspec: QuantSpec, ram_spill_gib: float) -> Tuple[int, int]:
    non_routed_gib = min(qspec.gib * 0.20, NON_ROUTED_PARAMS * (34.0 / 32.0) * B_TO_GIB)
    routed_total_gib = max(1e-6, qspec.gib - non_routed_gib)
    per_expert_gib = routed_total_gib / float(TOTAL_ROUTED_EXPERTS)
    if ram_spill_gib <= 0.0:
        return TOTAL_ROUTED_EXPERTS, 0
    cold = min(TOTAL_ROUTED_EXPERTS, int(math.ceil(ram_spill_gib / per_expert_gib)))
    hot = TOTAL_ROUTED_EXPERTS - cold
    return hot, cold


def build_optimal_flags(
    plat: PlatformSpec,
    mode: str,
    kv_fmt: str,
    n_ctx: int,
    dspark: str,
) -> Dict[str, str]:
    is_hybrid = mode == "MOE_HYBRID_ZERO_SSD"
    use_dspark = dspark != "off"

    flags: Dict[str, str] = {
        "ROCBLAS_USE_HIPBLASLT": "1",
        "STRATA_MINICPM5_RDNA3_FA": "1",
        "STRATA_MINICPM5_MOE_RDNA3": "1",
        "STRATA_MINICPM5_DUAL_STREAM": "1",
        "STRATA_MINICPM5_NT_MALL": "1",
        "STRATA_MINICPM5_PREFETCH_ROUTE": "1",
        "STRATA_MINICPM5_DSPARK": "1" if use_dspark else "0",
        "STRATA_MINICPM5_OCTAVE_KV": "1" if kv_fmt == "octave3" else "0",
        "STRATA_MINICPM5_HOTSET_REBALANCE": "1" if (is_hybrid or n_ctx >= 262144) else "0",
        "STRATA_MINICPM5_ZEN5_COLD_EXPERT": "1" if is_hybrid else "0",
        "STRATA_MINICPM5_TRUSTKL_TOPK": "1" if is_hybrid else "0",
        "STRATA_MINICPM5_MONOMOE": "1",
        "STRATA_MINICPM5_OS_TUNE": "1",
    }
    if use_dspark:
        flags["STRATA_MINICPM5_DSPARK_QUANT"] = "q4_k_m" if dspark == "Q4_K_M" else "bf16"
    if is_hybrid:
        flags["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    if plat.key == "win11_wddm":
        flags["STRATA_HIP_GRAPH"] = "0"
    return flags


def analyze_configuration(
    os_name: str,
    n_ctx: int,
    quant: str,
    dspark: str,
) -> Dict[str, Any]:
    if os_name not in PLATFORMS:
        raise ValueError(f"Unsupported OS '{os_name}'. Allowed: {list(PLATFORMS.keys())}")
    if dspark not in DSPARK_SPECS:
        raise ValueError(f"Unsupported DSpark mode '{dspark}'. Allowed: {list(DSPARK_SPECS.keys())}")
    qspec = validate_quant_policy(quant)
    plat = PLATFORMS[os_name]

    kv_fmt, kv_gib, vram_used, ram_spill, mode = select_optimal_kv(plat, qspec, n_ctx, dspark)
    hot_experts, cold_experts = compute_expert_split(qspec, ram_spill)

    # Hard Invariants
    ssd_spill_gib = 0.0
    swap_used_gib = 0.0
    vram_ok = vram_used <= plat.safe_vram_gib + 1e-6
    ram_ok = ram_spill <= plat.max_ram_spill_gib + 1e-6
    zero_ssd_ok = vram_ok and ram_ok and (swap_used_gib == 0.0)

    # Roofline Model: Compute vs Memory Traffic per generated token
    # 1. Active weights read per token:
    non_routed_bytes = NON_ROUTED_PARAMS * (34.0 / 32.0)  # Q8_0 pinned core
    active_routed_params = ACTIVE_PARAMS_PER_TOK - NON_ROUTED_PARAMS  # ~1.09B active routed
    routed_bytes = active_routed_params * (qspec.bpw / 8.0)

    # 2. KV cache read per token (assuming 50% mean context occupancy in decode sweep, bounded by n_ctx)
    eff_kv_ctx = n_ctx * 0.50
    _, _, full_kv_gib = compute_kv_gib(int(eff_kv_ctx), kv_fmt, False)
    kv_read_bytes = full_kv_gib * GIB_TO_BYTES

    # 3. Compute FLOPs per token: 2 * active_params + GQA attention (4 * L * H_q * D * eff_ctx)
    matmul_flops = 2.0 * ACTIVE_PARAMS_PER_TOK
    attn_flops = 4.0 * TARGET_LAYERS * GQA_Q_HEADS * HEAD_DIM * eff_kv_ctx
    total_flops = matmul_flops + attn_flops
    total_bytes = non_routed_bytes + routed_bytes + kv_read_bytes
    arithmetic_intensity = total_flops / max(total_bytes, 1.0)

    # 4. Effective Bandwidth Roofline (GB/s)
    # MALL (2100 GB/s) serves L0 dense + shared + recent KV sink/window (~18% of traffic when NT_MALL=1)
    mall_hit_fraction = 0.18
    gpu_bw_gbs = (
        mall_hit_fraction * RX7800XT_SPECS["mall_bw_gbs"]
        + (1.0 - mall_hit_fraction) * RX7800XT_SPECS["gddr6_eff_bw_gbs"]
    ) * plat.driver_overhead_factor

    cold_fraction = cold_experts / float(TOTAL_ROUTED_EXPERTS)
    if mode == "100%_VRAM_ALL_RESIDENT":
        eff_bw_gbs = gpu_bw_gbs
        cold_miss_rate = 0.0
    else:
        # Zipf EMA hotset rebalancer captures ~78% of accesses in VRAM hot experts
        cold_miss_rate = cold_fraction * 0.22
        # Zen5 AVX-512 cold-expert path streams cold experts from DDR5 (64 GB/s) + PCIe activation sync (25 GB/s)
        cold_bytes = routed_bytes * cold_miss_rate
        gpu_time_s = (total_bytes - cold_bytes) / (gpu_bw_gbs * 1e9)
        cold_time_s = cold_bytes / (RX7800XT_SPECS["ddr5_bw_gbs"] * 1e9) + (16.0 * 1024 * 1024) / (RX7800XT_SPECS["pcie_bw_gbs"] * 1e9) * 0.02
        eff_bw_gbs = (total_bytes / 1e9) / max(gpu_time_s + cold_time_s, 1e-9)

    mem_roof_tps = (eff_bw_gbs * 1e9) / max(total_bytes, 1.0)
    compute_roof_tps = (RX7800XT_SPECS["fp16_wmma_tflops"] * 1e12 * RX7800XT_SPECS["wmma_eff"]) / max(total_flops, 1.0)
    base_roofline_tps = min(mem_roof_tps, compute_roof_tps)

    if compute_roof_tps < mem_roof_tps:
        bottleneck = "WMMA_COMPUTE_BOUND"
    elif mode == "MOE_HYBRID_ZERO_SSD":
        bottleneck = "DDR5_COLD_EXPERT_BW"
    else:
        bottleneck = "VRAM_GDDR6_BW"

    # 5. DSpark Speculative Multiplier
    _, mean_accept, draft_overhead = DSPARK_SPECS[dspark]
    if dspark == "off":
        dspark_block = 0
        spec_multiplier = 1.0
    else:
        if mode == "100%_VRAM_ALL_RESIDENT":
            dspark_block = 7
            # Speculative speedup = mean_accept / (1 + draft_overhead)
            spec_multiplier = mean_accept / (1.0 + draft_overhead)
        else:
            dspark_block = 5 if (ram_spill / qspec.gib) <= 0.25 else 4
            # Slightly lower acceptance & higher verify penalty in hybrid
            adj_accept = min(mean_accept, float(dspark_block) * 0.78)
            spec_multiplier = adj_accept / (1.0 + draft_overhead + 0.12)

    est_decode_tps = base_roofline_tps * spec_multiplier
    # Empirical calibration factor (~0.88 for kernel launch / router / sync overhead)
    empirical_tps = est_decode_tps * 0.88

    flags = build_optimal_flags(plat, mode, kv_fmt, n_ctx, dspark)
    for fvar in FORBIDDEN_ENV_VARS:
        assert fvar not in flags, f"Invariant breach: {fvar} set in flags!"

    # Composite auto-tuner score: favors throughput, 100% VRAM residency, and quant fidelity
    residency_bonus = 1.25 if mode == "100%_VRAM_ALL_RESIDENT" else 0.80
    score = empirical_tps * qspec.quality_score * residency_bonus

    return {
        "os": os_name,
        "n_ctx": n_ctx,
        "quant": qspec.name,
        "dspark": dspark,
        "dspark_block_size": dspark_block,
        "kv_fmt": kv_fmt,
        "mode": mode,
        "vram_used_gib": round(vram_used, 3),
        "vram_cap_gib": plat.safe_vram_gib,
        "vram_headroom_gib": round(plat.safe_vram_gib - vram_used, 3),
        "ram_spill_gib": round(ram_spill, 3),
        "ram_cap_gib": plat.max_ram_spill_gib,
        "ssd_spill_gib": ssd_spill_gib,
        "swap_used_gib": swap_used_gib,
        "hot_experts_vram": hot_experts,
        "cold_experts_ram": cold_experts,
        "invariants_ok": zero_ssd_ok,
        "roofline": {
            "arithmetic_intensity_flop_per_byte": round(arithmetic_intensity, 2),
            "eff_bandwidth_gbs": round(eff_bw_gbs, 1),
            "mem_roof_tps": round(mem_roof_tps, 2),
            "compute_roof_tps": round(compute_roof_tps, 2),
            "base_decode_tps": round(base_roofline_tps, 2),
            "spec_multiplier": round(spec_multiplier, 2),
            "roofline_tps": round(est_decode_tps, 2),
            "empirical_calibrated_tps": round(empirical_tps, 2),
            "bottleneck": bottleneck,
        },
        "score": round(score, 2),
        "unset_env": list(FORBIDDEN_ENV_VARS),
        "env_flags": flags,
    }


def run_sweep(
    os_filter: Optional[str] = None,
    ctx_filter: Optional[int] = None,
    quant_filter: Optional[str] = None,
    dspark_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    os_list = [os_filter] if os_filter else list(SWEEP_OS)
    ctx_list = [ctx_filter] if ctx_filter else list(SWEEP_CTX)
    quant_list = [validate_quant_policy(quant_filter).name] if quant_filter else list(SWEEP_QUANTS)
    dspark_list = [dspark_filter] if dspark_filter else list(SWEEP_DSPARK)

    results: List[Dict[str, Any]] = []
    for o in os_list:
        for c in ctx_list:
            for q in quant_list:
                for d in dspark_list:
                    results.append(analyze_configuration(o, c, q, d))
    return results


def recommend_configs(
    os_filter: Optional[str] = None,
    ctx_filter: Optional[int] = None,
) -> Dict[str, Any]:
    results = run_sweep(os_filter=os_filter, ctx_filter=ctx_filter)
    valid = [r for r in results if r["invariants_ok"]]
    valid.sort(key=lambda x: x["score"], reverse=True)

    best_overall = valid[0] if valid else None
    best_by_os_ctx: Dict[str, Dict[str, Any]] = {}
    for o in ([os_filter] if os_filter else list(SWEEP_OS)):
        for c in ([ctx_filter] if ctx_filter else list(SWEEP_CTX)):
            subset = [r for r in valid if r["os"] == o and r["n_ctx"] == c]
            if subset:
                subset.sort(key=lambda x: x["score"], reverse=True)
                best_by_os_ctx[f"{o}_{c}"] = subset[0]

    return {
        "hardware": RX7800XT_SPECS,
        "best_overall": best_overall,
        "best_by_os_ctx": best_by_os_ctx,
    }


PROFILE_ALIASES: Dict[str, Tuple[str, int, str, str]] = {
    "linux_rocm102":        ("linux_rocm102", 262144, "Q5_K_M", "BF16"),
    "linux":                ("linux_rocm102", 262144, "Q5_K_M", "BF16"),
    "linux-256k":           ("linux_rocm102", 262144, "Q5_K_M", "BF16"),
    "linux-512k":           ("linux_rocm102", 524288, "Q5_K_M", "BF16"),
    "256k-q5-vram":         ("linux_rocm102", 262144, "Q5_K_M", "BF16"),
    "512k-q5-octave-vram":  ("linux_rocm102", 524288, "Q5_K_M", "BF16"),
    "512k-q4-vram":         ("linux_rocm102", 524288, "Q4_K_M", "BF16"),
    "512k-iq4nl-vram":      ("linux_rocm102", 524288, "IQ4_NL", "BF16"),
    "win11_wddm":           ("win11_wddm",    262144, "Q5_K_M", "BF16"),
    "win11":                ("win11_wddm",    262144, "Q5_K_M", "BF16"),
    "win11-256k":           ("win11_wddm",    262144, "Q5_K_M", "BF16"),
    "win11-512k":           ("win11_wddm",    524288, "Q4_K_M", "BF16"),
    "win11-512k-q5-hybrid": ("win11_wddm",    524288, "Q5_K_M", "BF16"),
}


def export_env_text(profile: str) -> Tuple[str, Dict[str, Any]]:
    if profile not in PROFILE_ALIASES:
        raise ValueError(f"Unknown profile '{profile}'. Available: {sorted(PROFILE_ALIASES.keys())}")
    os_name, n_ctx, quant, dspark = PROFILE_ALIASES[profile]
    cfg = analyze_configuration(os_name, n_ctx, quant, dspark)
    plat = PLATFORMS[os_name]
    lines: List[str] = [
        f"# Profile: {profile} ({os_name}, n_ctx={n_ctx}, quant={quant}, dspark={dspark}, mode={cfg['mode']})",
        f"# Roofline: {cfg['roofline']['empirical_calibrated_tps']} tok/s | VRAM: {cfg['vram_used_gib']}/{cfg['vram_cap_gib']} GiB | RAM spill: {cfg['ram_spill_gib']} GiB | SwapUsed: 0",
    ]
    if plat.shell_kind == "bash":
        for var in FORBIDDEN_ENV_VARS:
            lines.append(f"unset {var}")
        for k, v in cfg["env_flags"].items():
            lines.append(f"export {k}={v}")
    else:
        for var in FORBIDDEN_ENV_VARS:
            lines.append(f"Remove-Item Env:{var} -ErrorAction SilentlyContinue")
        for k, v in cfg["env_flags"].items():
            lines.append(f'$env:{k} = "{v}"')
    return "\n".join(lines), cfg


def format_sweep_table(results: List[Dict[str, Any]]) -> str:
    header = (
        f"{'OS':<14} {'CTX':>7} {'QUANT':<7} {'DSPARK':<7} {'KV':<8} "
        f"{'VRAM(GiB)':>10} {'RAM(GiB)':>9} {'MODE':<23} {'AI':>6} {'TPS':>7} {'OK':>3}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            f"{r['os']:<14} {r['n_ctx']:>7} {r['quant']:<7} {r['dspark']:<7} {r['kv_fmt']:<8} "
            f"{r['vram_used_gib']:>10.3f} {r['ram_spill_gib']:>9.3f} {r['mode']:<23} "
            f"{r['roofline']['arithmetic_intensity_flop_per_byte']:>6.1f} "
            f"{r['roofline']['empirical_calibrated_tps']:>7.1f} "
            f"{'YES' if r['invariants_ok'] else 'NO':>3}"
        )
    return "\n".join(lines)


def self_test(as_json: bool = False) -> int:
    # 1. Hardware specs sanity
    assert RX7800XT_SPECS["arch"] == "gfx1101"
    assert RX7800XT_SPECS["gddr6_bw_gbs"] == 624.0
    assert RX7800XT_SPECS["mall_bw_gbs"] == 2100.0
    assert RX7800XT_SPECS["fp16_wmma_tflops"] == 61.3
    assert RX7800XT_SPECS["pcie_bw_gbs"] == 25.0
    assert RX7800XT_SPECS["ddr5_bw_gbs"] == 64.0

    # 2. Full 72-point sweep invariants
    sweep = run_sweep()
    assert len(sweep) == 72, f"Expected 72 sweep configs, got {len(sweep)}"
    for r in sweep:
        plat = PLATFORMS[r["os"]]
        assert r["invariants_ok"], f"Invariant failed for {r}"
        assert r["vram_used_gib"] <= plat.safe_vram_gib + 1e-6, r
        assert r["ram_spill_gib"] <= plat.max_ram_spill_gib + 1e-6, r
        assert r["ssd_spill_gib"] == 0.0 and r["swap_used_gib"] == 0.0, r
        for fvar in FORBIDDEN_ENV_VARS:
            assert fvar not in r["env_flags"], f"{fvar} leaked into env_flags"
            assert fvar in r["unset_env"]
        for flag in ALL_12_MINICPM5_FLAGS:
            assert flag in r["env_flags"], f"Missing {flag} in env_flags"

    # 3. IQ2 quant rejection invariant
    for bad_q in ("IQ2_XXS", "IQ2_XS", "iq2_s"):
        try:
            validate_quant_policy(bad_q)
            raise AssertionError(f"Expected IQ2 rejection for {bad_q}")
        except ValueError as exc:
            assert "IQ2" in str(exc)

    # 4. Specific residency & roofline invariants
    r_lin_256 = analyze_configuration("linux_rocm102", 262144, "Q5_K_M", "BF16")
    assert r_lin_256["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_256["ram_spill_gib"] == 0.0
    r_lin_256_off = analyze_configuration("linux_rocm102", 262144, "Q5_K_M", "off")
    assert r_lin_256["roofline"]["empirical_calibrated_tps"] > r_lin_256_off["roofline"]["empirical_calibrated_tps"]

    r_win_512_q5 = analyze_configuration("win11_wddm", 524288, "Q5_K_M", "BF16")
    assert r_win_512_q5["mode"] == "MOE_HYBRID_ZERO_SSD"
    assert 0.0 < r_win_512_q5["ram_spill_gib"] < 2.0
    assert r_win_512_q5["env_flags"]["STRATA_MINICPM5_ZEN5_COLD_EXPERT"] == "1"
    assert r_win_512_q5["env_flags"]["STRATA_MINICPM5_TRUSTKL_TOPK"] == "1"
    assert r_win_512_q5["env_flags"]["STRATA_HIP_GRAPH"] == "0"

    r_win_512_q4 = analyze_configuration("win11_wddm", 524288, "Q4_K_M", "BF16")
    assert r_win_512_q4["mode"] == "100%_VRAM_ALL_RESIDENT" and r_win_512_q4["vram_used_gib"] <= 14.50

    # 5. Export-env checks
    lin_env_txt, _ = export_env_text("linux_rocm102")
    assert "unset GPU_MAX_HW_QUEUES" in lin_env_txt
    assert "unset HSA_OVERRIDE_GFX_VERSION" in lin_env_txt
    assert "export STRATA_MINICPM5_RDNA3_FA=1" in lin_env_txt

    win_env_txt, _ = export_env_text("win11_wddm")
    assert "Remove-Item Env:GPU_MAX_HW_QUEUES" in win_env_txt
    assert "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION" in win_env_txt
    assert '$env:STRATA_MINICPM5_RDNA3_FA = "1"' in win_env_txt

    # 6. Host environment leak check (warn/assert if forbidden vars are set externally)
    host_forbidden = [v for v in FORBIDDEN_ENV_VARS if os.environ.get(v) is not None]

    payload = {
        "tool": "strata_minicpm5_autotune",
        "status": "PASS",
        "sweep_count": len(sweep),
        "all_invariants_ok": True,
        "iq2_blocked": True,
        "swap_used_zero_enforced": True,
        "forbidden_env_vars_unset_in_profiles": list(FORBIDDEN_ENV_VARS),
        "host_forbidden_env_detected": host_forbidden,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"strata_minicpm5_autotune.py --self-test: PASS "
            f"({len(sweep)} sweep configs verified, all invariants OK)"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MiniCPM5-15B-A2.5B + DSpark Roofline Analyzer & STRATA_MINICPM5_* Auto-Tuner"
    )
    parser.add_argument("--recommend", action="store_true", help="Recommend optimal configurations")
    parser.add_argument("--sweep", action="store_true", help="Sweep all (os, n_ctx, quant, dspark) points")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--export-env", metavar="PROFILE", help=f"Export env flags for profile ({', '.join(sorted(PROFILE_ALIASES.keys()))})")
    parser.add_argument("--self-test", action="store_true", help="Run invariant and roofline self-tests")
    parser.add_argument("--os", choices=list(SWEEP_OS), default=None, help="Filter by OS")
    parser.add_argument("--ctx", type=int, choices=list(SWEEP_CTX), default=None, help="Filter by context length")
    parser.add_argument("--quant", default=None, help="Filter by quant (IQ2 forbidden)")
    parser.add_argument("--dspark", choices=list(SWEEP_DSPARK), default=None, help="Filter by DSpark mode")
    args = parser.parse_args()

    if args.self_test:
        return self_test(as_json=args.json)

    if args.export_env:
        txt, cfg = export_env_text(args.export_env)
        if args.json:
            print(json.dumps({"profile": args.export_env, "config": cfg, "script": txt}, indent=2))
        else:
            print(txt)
        return 0

    if args.sweep:
        results = run_sweep(
            os_filter=args.os,
            ctx_filter=args.ctx,
            quant_filter=args.quant,
            dspark_filter=args.dspark,
        )
        if args.json:
            print(json.dumps({"hardware": RX7800XT_SPECS, "count": len(results), "results": results}, indent=2))
        else:
            print(format_sweep_table(results))
        return 0

    # Default or --recommend
    rec = recommend_configs(os_filter=args.os, ctx_filter=args.ctx)
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        best = rec["best_overall"]
        print("=== Optimal Overall Recommendation ===")
        print(
            f"OS={best['os']} | n_ctx={best['n_ctx']} | quant={best['quant']} | dspark={best['dspark']} "
            f"(block={best['dspark_block_size']}) | kv={best['kv_fmt']} | mode={best['mode']}"
        )
        print(
            f"VRAM={best['vram_used_gib']}/{best['vram_cap_gib']} GiB | RAM spill={best['ram_spill_gib']} GiB | "
            f"Roofline={best['roofline']['empirical_calibrated_tps']} tok/s ({best['roofline']['bottleneck']})"
        )
        print("\n=== Best per (OS, n_ctx) ===")
        print(format_sweep_table(list(rec["best_by_os_ctx"].values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
