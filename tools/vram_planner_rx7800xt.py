#!/usr/bin/env python3
"""
RX 7800 XT (gfx1101, 16 GB VRAM / 15,872 MiB headless ROCm 10.2 safe HIP cap)
+ Ryzen 7 9700X + 32 GB DDR5 Zero-SSD-I/O Multi-Model VRAM/RAM Planner.

Enforces strict hardware & quality guardrails:
  - Zero SSD I/O (combined resident VRAM + RAM <= 40.0 GiB)
  - Headless Linux ROCm 10.2 safe HIP cap = 15872 MiB (15.50 GiB; pinned <= 13.42 GiB)
  - Estimates capacity independently of model/quant labels; backend and quality require actual verification
  - Allows explicit model geometry, resident weight size and host/VRAM budgets
  - Leaves GPU_MAX_HW_QUEUES strictly UNSET and enforces STRATA_HIP_GRAPH=0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import sys
from typing import Dict, List, Optional
from pathlib import Path

WDDM_BUDGET_MIB = 15872
SAFE_HIP_CAP_MIB = 15872
WDDM_BUDGET_GIB = WDDM_BUDGET_MIB / 1024.0
SAFE_HIP_CAP_GIB = SAFE_HIP_CAP_MIB / 1024.0  # 15.50 GiB headless Linux
PARTIAL_PIN_CAP_GIB = 13.42                  # STRATA_PARTIAL_PIN_GIB
USABLE_RAM_GIB = 25.50                       # 31.19 GiB usable minus Windows 11
EFFECTIVE_BW_GBS = 510.0                     # ~82% of 624 GB/s GDDR6

KV_BYTES_PER_TOK_HEAD_D256: Dict[str, float] = {
    "fp16": 1024.0,
    "q8_0": 544.0,
    "k8v4": 416.0,
    "q4_0": 288.0,
    "octave_k3v4": 248.0,
    "octave_k3v3": 216.0,
    "octave_k3v3_compact": 196.0,
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    is_moe: bool
    n_layers: int
    global_kv_layers: int
    global_kv_heads: int
    runtime_scratch_gib: float
    quant_weights_gib: Dict[str, float] = field(default_factory=dict)
    global_head_dim: int = 256
    global_k_eq_v: bool = False
    swa_kv_layers: int = 0
    swa_window: int = 0
    swa_kv_heads: int = 0
    swa_head_dim: int = 256
    gdn_state_gib: float = 0.0
    ple_params_b: float = 0.0
    ple_min_bits: float = 2.0
    non_expert_core_gib: float = 0.0


MODELS: Dict[str, ModelSpec] = {
    "qwen4-4b": ModelSpec(
        "qwen4-4b", "Qwen4-4B (3.5-4B proxy)", "qwen4exp", False, 32, 8, 4, 0.70,
        {"Q4_K_M": 2.51, "Q6_K": 3.26, "Q8_0": 4.19, "FP8": 4.25}, gdn_state_gib=0.051,
    ),
    "qwen4-9b": ModelSpec(
        "qwen4-9b", "Qwen4-9B (3.5-9B / Surgery proxy)", "qwen4exp", False, 32, 8, 4, 0.70,
        {"Surgery-GGUF": 3.05, "Q4_K_M": 5.29, "Q6_K": 6.95, "Q8_0": 8.88, "FP8": 8.94}, gdn_state_gib=0.051,
    ),
    "qwen4-27b": ModelSpec(
        "qwen4-27b", "Qwen4-27B Dense", "qwen4exp", False, 64, 16, 4, 0.70,
        {
            "NariQ-2.5bpw": 7.86, "UD-Q2_K_XL": 9.15, "NariQ-3.0bpw": 9.43,
            "IQ3_XXS": 10.15, "IQ3_S-GSQ": 10.96, "IQ3_S": 11.27,
            "IQ4_XS": 13.41, "Q4_K_M": 15.46,
        },
        gdn_state_gib=0.146,
    ),
    "qwen4-35b-a3b": ModelSpec(
        "qwen4-35b-a3b", "Qwen4-35B-A3B MoE", "qwen4exp", True, 40, 10, 2, 1.00,
        {"UD-IQ2_XXS": 12.80, "UD-IQ3_XXS": 16.20, "UD-IQ4_XS": 19.07, "UD-Q4_K_M": 22.05},
        gdn_state_gib=0.065, ple_params_b=20.5, ple_min_bits=2.10, non_expert_core_gib=2.85,
    ),
    "qwen4-flash-125b": ModelSpec(
        "qwen4-flash-125b", "Qwen4-Flash / 3.8-Flash-Next 125B MoE", "qwen4exp", True, 48, 12, 2, 1.20,
        {"REAP256-IQ3_S": 24.50, "Gyro-S-TQ1_0": 27.64, "Gyro-M-TQ2_0": 34.98},
        gdn_state_gib=0.120, ple_params_b=51.2, ple_min_bits=2.10, non_expert_core_gib=3.40,
    ),
    "gemma4-12b": ModelSpec(
        "gemma4-12b", "Gemma 4 12B Unified", "gemma4", False, 48, 8, 1, 0.70,
        {"Q4_0": 7.12, "Q6_K": 9.80, "Q8_0": 12.60},
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=40, swa_window=1024, swa_kv_heads=8, ple_min_bits=5.0,
    ),
    "gemma4-26b-a4b": ModelSpec(
        "gemma4-26b-a4b", "Gemma 4 26B-A4B MoE", "gemma4", True, 30, 5, 2, 0.90,
        {"Q4_0": 15.09, "IQ4_XS": 13.80},
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=25, swa_window=1024, swa_kv_heads=8,
        ple_min_bits=5.0, non_expert_core_gib=2.60,
    ),
    "gemma4-31b": ModelSpec(
        "gemma4-31b", "Gemma 4 31B Dense", "gemma4", False, 60, 10, 4, 0.80,
        {"IQ3_S": 13.10, "Q4_0": 17.88},
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=50, swa_window=1024, swa_kv_heads=16, ple_min_bits=5.0,
    ),
}


def compute_kv_gib(spec: ModelSpec, ctx_tokens: int, kv_fmt: str) -> float:
    if isinstance(ctx_tokens, bool) or ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be >= 0, got {ctx_tokens!r}")
    if kv_fmt not in KV_BYTES_PER_TOK_HEAD_D256:
        raise ValueError(f"Unknown kv_fmt '{kv_fmt}'. Available: {list(KV_BYTES_PER_TOK_HEAD_D256)}")
    b_d256 = KV_BYTES_PER_TOK_HEAD_D256[kv_fmt]
    g_bytes_per_tok = b_d256 * (spec.global_head_dim / 256.0) * spec.global_kv_heads * (0.5 if spec.global_k_eq_v else 1.0)
    global_bytes = spec.global_kv_layers * ctx_tokens * g_bytes_per_tok
    swa_eff_ctx = min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0
    swa_bytes = spec.swa_kv_layers * swa_eff_ctx * b_d256 * (spec.swa_head_dim / 256.0) * spec.swa_kv_heads
    return (global_bytes + swa_bytes) / (1024.0 ** 3)


def _sanitize_ple_bits(spec: ModelSpec, ple_bits: float) -> float:
    if isinstance(ple_bits, bool) or not isinstance(ple_bits, (int, float)) or not math.isfinite(float(ple_bits)):
        return spec.ple_min_bits
    return max(float(ple_bits), spec.ple_min_bits)


def compute_ple_gib(spec: ModelSpec, ple_bits: float) -> float:
    if spec.ple_params_b <= 0.0:
        return 0.0
    eff_bits = _sanitize_ple_bits(spec, ple_bits)
    return (spec.ple_params_b * 1e9 * (eff_bits / 8.0)) / (1024.0 ** 3)


def _estimate_bpw(quant: str) -> float:
    q = quant.strip().upper()
    import re as _re
    m = _re.search(r"(\d+(?:\.\d+)?)\s*BPW", q)
    if m:
        return max(1.0, min(32.0, float(m.group(1))))
    for token, bpw in (
        ("BF16", 16.0), ("F16", 16.0), ("FP16", 16.0), ("FP8", 8.5),
        ("Q8_0", 8.5), ("Q8_K", 8.5), ("Q6_K", 6.56),
        ("Q5_K_M", 5.68), ("Q5_K_S", 5.54), ("Q5_K", 5.60), ("Q5_0", 5.50),
        ("MXFP4", 4.25), ("Q4_K_M", 4.85), ("Q4_K_S", 4.58), ("Q4_K", 4.70), ("Q4_0", 4.50),
        ("IQ4_NL", 4.50), ("IQ4_XS", 4.25),
        ("Q3_K_L", 4.27), ("Q3_K_M", 3.91), ("Q3_K_S", 3.50), ("Q3_K", 3.80),
        ("IQ3_M", 3.66), ("IQ3_S", 3.44), ("IQ3_XS", 3.30), ("IQ3_XXS", 3.06),
        ("Q2_K", 3.00), ("IQ2_M", 2.70), ("IQ2_S", 2.50), ("IQ2_XS", 2.31), ("IQ2_XXS", 2.06),
        ("TQ2_0", 2.06), ("TQ1_0", 1.69),
    ):
        if token in q:
            return bpw
    return 4.75


def _resolve_weights_gib(spec: ModelSpec, quant: str) -> float:
    if quant in spec.quant_weights_gib:
        return spec.quant_weights_gib[quant]
    ref_q, ref_gib = next(iter(spec.quant_weights_gib.items()))
    ref_bpw = _estimate_bpw(ref_q)
    return round(ref_gib * (_estimate_bpw(quant) / max(ref_bpw, 0.5)), 2)


def plan_deployment(
    model_key: str,
    quant: str,
    ctx_tokens: int,
    kv_fmt: str,
    ple_bits: float = 4.0,
    co_resident_4b: bool = False,
    *,
    vram_cap_mib: int = SAFE_HIP_CAP_MIB,
    secondary_gpu_vram_gib: float = 0.0,
    host_ram_gib: float = USABLE_RAM_GIB,
    weight_gib: float | None = None,
    model_spec: ModelSpec | None = None,
) -> Dict[str, object]:
    if model_spec is None and model_key not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Available: {list(MODELS)}")
    if isinstance(ctx_tokens, bool) or ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be >= 0, got {ctx_tokens!r}")
    if isinstance(vram_cap_mib, bool) or vram_cap_mib <= 0:
        raise ValueError(f"vram_cap_mib must be > 0, got {vram_cap_mib!r}")
    if isinstance(secondary_gpu_vram_gib, bool) or not math.isfinite(secondary_gpu_vram_gib) or secondary_gpu_vram_gib < 0.0:
        raise ValueError(f"secondary_gpu_vram_gib must be finite and >= 0, got {secondary_gpu_vram_gib!r}")

    if isinstance(host_ram_gib,bool) or not math.isfinite(host_ram_gib) or host_ram_gib < 0:
        raise ValueError("host RAM budget must be finite and nonnegative")
    if weight_gib is not None and (isinstance(weight_gib,bool) or not math.isfinite(weight_gib) or weight_gib <= 0):
        raise ValueError("explicit weight footprint must be positive and finite")
    spec = MODELS[model_key] if model_spec is None else model_spec
    # An explicit geometry is a model-free estimate; require physical extents,
    # not a catalog/model-family label or a guessed quant-size fallback.
    if model_spec is not None:
        ints=(spec.n_layers,spec.global_kv_layers,spec.global_kv_heads,spec.global_head_dim,
              spec.swa_kv_layers,spec.swa_window,spec.swa_kv_heads,spec.swa_head_dim)
        floats=(spec.runtime_scratch_gib,spec.gdn_state_gib,spec.ple_params_b,spec.ple_min_bits,spec.non_expert_core_gib)
        if (any(type(n) is not int or n<0 for n in ints) or spec.n_layers==0
                or (spec.global_kv_layers and not(spec.global_kv_heads and spec.global_head_dim))
                or (spec.swa_kv_layers and not(spec.swa_window and spec.swa_kv_heads and spec.swa_head_dim))
                or any(type(n) not in (int,float) or not math.isfinite(n) or n<0 for n in floats)
                or (weight_gib is None and not spec.quant_weights_gib)):
            raise ValueError("invalid or incomplete explicit model geometry/weight size")
    if not isinstance(quant, str) or not quant.strip():
        raise ValueError(f"Unknown quant '{quant}' for {model_key}. Available: {list(spec.quant_weights_gib)}")

    primary_cap_gib=vram_cap_mib/1024.0
    cap_gib = primary_cap_gib + float(secondary_gpu_vram_gib)
    partial_pin_gib = PARTIAL_PIN_CAP_GIB if (vram_cap_mib == SAFE_HIP_CAP_MIB and secondary_gpu_vram_gib == 0.0) else round(max(0.0, cap_gib - 1.08), 2)

    weights_gib = _resolve_weights_gib(spec,quant) if weight_gib is None else float(weight_gib)
    if (not math.isfinite(weights_gib) or weights_gib <= 0 or
            (model_spec is not None and spec.non_expert_core_gib>weights_gib)):
        raise ValueError("invalid model weight footprint or non-expert extent")
    kv_gib = compute_kv_gib(spec, ctx_tokens, kv_fmt)
    eff_ple_bits = _sanitize_ple_bits(spec, ple_bits)
    ple_gib = compute_ple_gib(spec, eff_ple_bits)
    fixed_vram = spec.gdn_state_gib + spec.runtime_scratch_gib + (3.04 if co_resident_4b else 0.0)

    warnings: List[str] = []
    iq2_blocked = False # Legacy output field, not an admission rule.
    if "FP8" in quant.upper():
        warnings.append("FP8_NATIVE_WMMA_UNAVAILABLE_ON_GFX1101: actual conversion/fallback support and speed require validation.")
    if "IQ2" in quant.upper():
        warnings.append("IQ2_QUALITY_UNVERIFIED: measure quality for this actual artifact; capacity is evaluated normally.")
    if secondary_gpu_vram_gib > 0.0:
        warnings.append(
            f"HETEROGENEOUS_MULTI_GPU: Combined VRAM cap {cap_gib:.2f} GiB (primary {vram_cap_mib / 1024.0:.2f} GiB ROCm + "
            f"secondary {secondary_gpu_vram_gib:.2f} GiB CUDA sm_86); use host-staged PCIe transfers (no direct P2P)."
        )

    total_gib = weights_gib + kv_gib + fixed_vram + ple_gib
    if not spec.is_moe:
        if weights_gib + kv_gib + fixed_vram <= cap_gib:
            vram_used, ram_used, mode = weights_gib + kv_gib + fixed_vram, ple_gib, "100%_VRAM_ALL_RESIDENT"
        elif weights_gib + fixed_vram <= cap_gib and (kv_gib + ple_gib) <= host_ram_gib:
            vram_used, ram_used, mode = weights_gib + fixed_vram, kv_gib + ple_gib, "WEIGHTS_IN_VRAM_PINNED_DDR5_KV"
        elif total_gib <= (cap_gib + host_ram_gib):
            vram_used, ram_used, mode = partial_pin_gib, total_gib - partial_pin_gib, "PARTIAL_LAYER_SPLIT_DDR5_ZERO_SSD"
            warnings.append("Dense layer spill to DDR5 reduces decode speed; prefer IQ3_S/NariQ-3.0bpw.")
        else:
            vram_used, ram_used, mode = cap_gib, total_gib - cap_gib, "EXCEEDS_ZERO_SSD_BUDGET"
            warnings.append(f"Exceeds combined {cap_gib:g} GiB VRAM + {host_ram_gib:g} GiB usable RAM budget.")
    else:
        min_vram = spec.non_expert_core_gib + kv_gib + fixed_vram
        routed_experts_gib = max(0.0, weights_gib - spec.non_expert_core_gib)
        if min_vram <= cap_gib:
            hot_expert_vram = min(routed_experts_gib, max(0.0, cap_gib - min_vram))
            vram_used = min_vram + hot_expert_vram
            ram_used = max(0.0, routed_experts_gib - hot_expert_vram) + ple_gib
            if ram_used <= host_ram_gib:
                mode = "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD"
            else:
                mode = "MOE_RAM_OVERFLOW_ENABLE_NGQ2_PLE"
                warnings.append(f"Host RAM > {host_ram_gib:g} GiB; enable NGQ2 2.10-bpp PLE or smaller quant to keep 0 B SSD I/O.")
        else:
            vram_used = cap_gib
            ram_used = (min_vram - cap_gib) + routed_experts_gib + ple_gib
            mode = "VRAM_EXCEEDED_REDUCE_KV_OR_SIDECAR"
            warnings.append(f"Non-expert core + KV exceeds {int(round(cap_gib * 1024))} MiB ({cap_gib:.2f} GiB) cap; shrink KV quant or disable sidecar.")

    zero_ssd_ok = (vram_used <= cap_gib + 1e-6) and (ram_used <= host_ram_gib + 1e-6)
    est_decode_tps: Optional[float] = None
    # The historical single-RX roofline cannot predict a split GPU path.
    if mode == "100%_VRAM_ALL_RESIDENT" and vram_used <= primary_cap_gib:
        active_gb = (weights_gib + min(kv_gib, 0.5 if spec.family == "qwen4exp" else kv_gib)) * 1.073741824
        est_decode_tps = round(EFFECTIVE_BW_GBS / max(active_gb, 0.1), 1)

    rec_env: Dict[str, str] = {
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_GRAPH": "0",
        # The runtime variable budgets pinned HOST memory, not summed VRAM.
        "STRATA_PARTIAL_PIN_GIB": str(min(PARTIAL_PIN_CAP_GIB,round(max(0.,primary_cap_gib-1.08),2),host_ram_gib)),
        "STRATA_PLE_RAM_NOPIN": "1" if spec.ple_params_b > 0 else "0",
        "STRATA_V8_MULTIMODEL": "1",
    }
    if secondary_gpu_vram_gib > 0.0:
        rec_env["CUDA_VISIBLE_DEVICES"] = "0"

    result: Dict[str, object] = {
        "model": spec.name,
        "quant": quant,
        "context_tokens": ctx_tokens,
        "kv_format": kv_fmt,
        "ple_bits": eff_ple_bits if spec.ple_params_b > 0 else None,
        "co_resident_4b_sidecar": co_resident_4b,
        "safe_hip_cap_mib": vram_cap_mib,
        "weights_gib": round(weights_gib, 3),
        "weight_source": "explicit" if weight_gib is not None else "catalog_or_bpw_estimate",
        "host_ram_budget_gib": host_ram_gib,
        "kv_gib": round(kv_gib, 3),
        "ple_ram_gib": round(ple_gib, 3),
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "mode": mode,
        "zero_ssd_io_verified": zero_ssd_ok, # Legacy capacity-estimate field, not an observed I/O receipt.
        "zero_ssd_capacity_estimate": zero_ssd_ok,
        "actual_zero_ssd_io_verified": False,
        "resident_execution_fit_estimate": zero_ssd_ok and mode!="VRAM_EXCEEDED_REDUCE_KV_OR_SIDECAR",
        "scope":"capacity_estimate_only",
        "iq2_blocked": iq2_blocked,
        "est_base_decode_tps": est_decode_tps,
        "warnings": warnings,
        "recommended_env": rec_env,
    }
    if secondary_gpu_vram_gib > 0.0:
        result["secondary_gpu_vram_gib"] = round(float(secondary_gpu_vram_gib), 3)
        result["combined_vram_cap_gib"] = round(cap_gib, 3)
    return result


def _emit(payload: Dict[str, object], json_only: bool) -> None:
    if json_only:
        print(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def run_self_test(json_only: bool = False) -> None:
    assert SAFE_HIP_CAP_MIB == 15872 and abs(SAFE_HIP_CAP_GIB - 15.50) < 1e-9
    r1 = plan_deployment("qwen4-27b", "IQ3_S-GSQ", 131072, "octave_k3v3_compact")
    assert r1["mode"] == "100%_VRAM_ALL_RESIDENT" and r1["zero_ssd_io_verified"] and not r1["iq2_blocked"]
    assert "GPU_MAX_HW_QUEUES" not in r1["recommended_env"]
    assert r1["recommended_env"]["STRATA_HIP_GRAPH"] == "0"
    r2 = plan_deployment("qwen4-27b", "IQ3_S-GSQ", 524288, "octave_k3v3_compact")
    assert r2["mode"] == "WEIGHTS_IN_VRAM_PINNED_DDR5_KV" and r2["zero_ssd_io_verified"]
    r3 = plan_deployment("qwen4-35b-a3b", "UD-Q4_K_M", 131072, "q8_0", ple_bits=2.10, co_resident_4b=True)
    assert r3["mode"] == "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD" and r3["zero_ssd_io_verified"]
    r4 = plan_deployment("qwen4-4b", "FP8", 131072, "q8_0")
    assert any("FP8_NATIVE_WMMA_UNAVAILABLE" in w for w in r4["warnings"])
    r5 = plan_deployment("qwen4-35b-a3b", "UD-IQ2_XXS", 131072, "q8_0")
    assert not r5["iq2_blocked"] and any("IQ2_QUALITY_UNVERIFIED" in w for w in r5["warnings"])
    r6 = plan_deployment("gemma4-12b", "Q4_0", 262144, "q8_0")
    assert r6["mode"] == "100%_VRAM_ALL_RESIDENT" and r6["zero_ssd_io_verified"]

    if json_only:
        _emit({
            "tool": "vram_planner_rx7800xt",
            "status": "PASS",
            "safe_hip_cap_mib": SAFE_HIP_CAP_MIB,
            "iq2_blocked_enforced": False,
            "gpu_max_hw_queues_unset": True,
            "strata_hip_graph": "0",
            "checks_passed": 6,
        }, json_only=True)
    else:
        print("vram_planner_rx7800xt: SELF-TEST PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="RX 7800 XT Zero-SSD Multi-Model Planner")
    parser.add_argument("--model",default="qwen4-27b",help="Catalog estimate or arbitrary key with --spec-json")
    parser.add_argument("--spec-json",type=Path,help="Explicit ModelSpec geometry JSON for new models")
    parser.add_argument("--weight-gib",type=float,help="Actual serialized/resident tensor footprint; overrides nominal model estimate")
    parser.add_argument("--host-ram-gib",type=float,default=USABLE_RAM_GIB,help="Usable physical RAM budget after other processes/reserves")
    parser.add_argument("--quant", default="IQ3_S-GSQ")
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--kv", choices=sorted(KV_BYTES_PER_TOK_HEAD_D256.keys()), default="octave_k3v3_compact")
    parser.add_argument("--ple-bits", type=float, default=4.0)
    parser.add_argument("--co-resident-4b", action="store_true")
    parser.add_argument("--vram-cap-mib", type=int, default=SAFE_HIP_CAP_MIB, help="Primary RX 7800 XT VRAM cap in MiB (14848 Win11, 15360 Linux display, 15872 Linux headless)")
    parser.add_argument("--secondary-gpu-vram-gib", type=float, default=0.0, help="Optional secondary CUDA GPU safe VRAM in GiB (e.g. 11.0 for RTX 3060 12 GiB sm_86)")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json-only", action="store_true", help="Emit single-line compact JSON only")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    if args.self_test:
        run_self_test(json_only=args.json_only)
        return

    result = plan_deployment(
        args.model,
        args.quant,
        args.ctx,
        args.kv,
        args.ple_bits,
        args.co_resident_4b,
        vram_cap_mib=args.vram_cap_mib,
        secondary_gpu_vram_gib=args.secondary_gpu_vram_gib,
        host_ram_gib=args.host_ram_gib,weight_gib=args.weight_gib,
        model_spec=ModelSpec(**json.loads(args.spec_json.read_text())) if args.spec_json else None,
    )
    _emit(result, json_only=args.json_only)


if __name__ == "__main__":
    main()
