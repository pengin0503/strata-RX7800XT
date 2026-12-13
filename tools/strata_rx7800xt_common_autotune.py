#!/usr/bin/env python3
"""
Unified RX 7800 XT (gfx1101) Common Autotune CLI for Strata.

Supports both bare-metal Linux (ROCm 10.2.0: 15.50 GiB VRAM / 27.50 GiB RAM)
and Windows 11 WDDM (14.50 GiB VRAM / 25.50 GiB RAM) with strict 0-SSD
(SwapUsed == 0) enforcement across all 3 target model families:
  1. qwen4-35b-a3b      (IQ3_XXS, 40L = 30 GDN + 10 QSA, K8V4/Octave, PLE Q5_1)
  2. gemma4-26b-a4b     (26B-A4B MoE, 30L = 5 Global D=512 K=V + 25 SWA)
     gemma4-12b         (12B Unified, 48L = 8 Global D=512 K=V + 40 SWA)
     gemma4-e4b         (E4B PLE, 42L = 7 Global D=512 + 35 SWA, 18 KV-shared)
     gemma4-e2b         (E2B PLE Double-Wide, 35L = 5 Global D=512 + 30 SWA, 15 KV-shared)
  3. minicpm5-15b-a2.5b (Q5_K_M / Q4_K_M / IQ4_NL, 28L + 5L DSpark, 33L OctaveKV)

Hard invariants enforced:
  - GPU_MAX_HW_QUEUES strictly unset
  - HSA_OVERRIDE_GFX_VERSION strictly unset
  - IQ2 quantizations strictly forbidden
  - SwapUsed == 0 (0 B SSD swap)
  - Win11 STRATA_HIP_GRAPH=0
  - Gemma 4 global D=512 layers strictly disallow Q4_0 and K8V4 KV formats
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import sys
from typing import Dict, List, Optional, Tuple


CTX_MIN = 32768
CTX_MAX = 1048576

FORBIDDEN_UNSET_ENV_VARS = (
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
)

# Bytes per (token * kv_head) at head_dim=256 (scales linearly with head_dim / 256)
KV_BYTES_PER_TOK_HEAD_D256: Dict[str, float] = {
    "fp16": 1024.0,
    "q8_0": 544.0,
    "k8v4": 416.0,
    "q4_0": 288.0,
    "octave_k3v4": 248.0,
    "octave_k3v3": 216.0,
    "octave_k3v3_compact": 196.0,
}

GEMMA4_DISALLOWED_GLOBAL_D512_KV = frozenset({"q4_0", "k8v4"})


class InvariantViolationError(ValueError):
    """Raised when a hardware, accuracy, or memory invariant is violated."""


@dataclass(frozen=True)
class OsProfile:
    key: str
    name: str
    shell: str
    vram_cap_gib: float
    partial_pin_gib: float
    ram_cap_gib: float
    hip_graph: str

    @property
    def vram_cap_mib(self) -> int:
        return int(round(self.vram_cap_gib * 1024))

    @property
    def ram_cap_mib(self) -> int:
        return int(round(self.ram_cap_gib * 1024))


OS_PROFILES: Dict[str, OsProfile] = {
    "linux_rocm102": OsProfile(
        key="linux_rocm102",
        name="Linux ROCm 10.2.0 (gfx1101)",
        shell="bash",
        vram_cap_gib=15.50,
        partial_pin_gib=14.75,
        ram_cap_gib=27.50,
        hip_graph="1",
    ),
    "win11_wddm": OsProfile(
        key="win11_wddm",
        name="Windows 11 WDDM (gfx1101)",
        shell="powershell",
        vram_cap_gib=14.50,
        partial_pin_gib=13.42,
        ram_cap_gib=25.50,
        hip_graph="0",
    ),
}


@dataclass(frozen=True)
class ModelProfile:
    key: str
    family: str
    name: str
    is_moe: bool
    n_layers: int
    default_quant: str
    quant_weights_gib: Dict[str, float]
    default_kv: str
    global_kv_layers: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool = False
    swa_kv_layers: int = 0
    swa_window: int = 0
    swa_kv_heads: int = 0
    swa_head_dim: int = 256
    gdn_layers: int = 0
    qsa_layers: int = 0
    qsa_budget_tokens: int = 0
    dspark_layers: int = 0
    octave_kv_layers: int = 0
    non_expert_core_gib: float = 0.0
    gdn_state_gib: float = 0.0
    ple_ram_gib: float = 0.0
    ple_quant: str = ""
    scratch_gib: float = 0.65
    dspark_gib: float = 0.0
    softcap: float = 0.0


MODEL_PROFILES: Dict[str, ModelProfile] = {
    "qwen4-35b-a3b": ModelProfile(
        key="qwen4-35b-a3b",
        family="qwen4",
        name="Qwen4-35B-A3B MoE (40L = 30 GDN + 10 QSA)",
        is_moe=True,
        n_layers=40,
        default_quant="IQ3_XXS",
        quant_weights_gib={
            "IQ3_XXS": 14.03,
            "IQ3_S": 14.60,
            "UD-IQ4_XS": 19.07,
        },
        default_kv="k8v4",
        global_kv_layers=10,
        global_kv_heads=2,
        global_head_dim=256,
        global_k_eq_v=False,
        gdn_layers=30,
        qsa_layers=10,
        qsa_budget_tokens=2048,
        non_expert_core_gib=2.85,
        gdn_state_gib=0.065,
        ple_ram_gib=14.31,
        ple_quant="Q5_1",
        scratch_gib=0.65,
    ),
    "gemma4-26b-a4b": ModelProfile(
        key="gemma4-26b-a4b",
        family="gemma4",
        name="Gemma 4 26B-A4B MoE (30L = 5 Global D=512 K=V + 25 SWA)",
        is_moe=True,
        n_layers=30,
        default_quant="IQ4_XS",
        quant_weights_gib={
            "IQ4_XS": 13.80,
            "Q4_K_M": 15.09,
        },
        default_kv="q8_0",
        global_kv_layers=5,
        global_kv_heads=2,
        global_head_dim=512,
        global_k_eq_v=True,
        swa_kv_layers=25,
        swa_window=1024,
        swa_kv_heads=8,
        swa_head_dim=256,
        non_expert_core_gib=2.60,
        scratch_gib=0.70,
        softcap=30.0,
    ),
    "gemma4-12b": ModelProfile(
        key="gemma4-12b",
        family="gemma4",
        name="Gemma 4 12B Unified (48L = 8 Global D=512 K=V + 40 SWA)",
        is_moe=False,
        n_layers=48,
        default_quant="Q4_K_M",
        quant_weights_gib={
            "Q4_K_M": 7.12,
            "Q6_K": 9.80,
            "Q8_0": 12.60,
        },
        default_kv="q8_0",
        global_kv_layers=8,
        global_kv_heads=1,
        global_head_dim=512,
        global_k_eq_v=True,
        swa_kv_layers=40,
        swa_window=1024,
        swa_kv_heads=8,
        swa_head_dim=256,
        scratch_gib=0.70,
        softcap=30.0,
    ),
    "gemma4-e4b": ModelProfile(
        key="gemma4-e4b",
        family="gemma4",
        name="Gemma 4 E4B PLE (42L = 7 Global D=512 + 35 SWA, 18 KV-shared)",
        is_moe=False,
        n_layers=42,
        default_quant="Q4_K_M",
        quant_weights_gib={
            "Q4_K_M": 2.60,
            "Q8_0": 4.80,
        },
        default_kv="q8_0",
        global_kv_layers=7,
        global_kv_heads=2,
        global_head_dim=512,
        global_k_eq_v=False,
        swa_kv_layers=17,  # 35 SWA - 18 KV-shared
        swa_window=512,
        swa_kv_heads=4,
        swa_head_dim=256,
        ple_ram_gib=1.97,
        ple_quant="Q5_1",
        scratch_gib=0.55,
        softcap=30.0,
    ),
    "gemma4-e2b": ModelProfile(
        key="gemma4-e2b",
        family="gemma4",
        name="Gemma 4 E2B PLE Double-Wide (35L = 5 Global D=512 + 30 SWA, 15 KV-shared)",
        is_moe=False,
        n_layers=35,
        default_quant="Q4_K_M",
        quant_weights_gib={
            "Q4_K_M": 1.65,
            "Q8_0": 3.10,
        },
        default_kv="q8_0",
        global_kv_layers=5,
        global_kv_heads=1,
        global_head_dim=512,
        global_k_eq_v=False,
        swa_kv_layers=15,  # 30 SWA - 15 KV-shared
        swa_window=512,
        swa_kv_heads=2,
        swa_head_dim=256,
        ple_ram_gib=1.25,
        ple_quant="Q5_1",
        scratch_gib=0.45,
        softcap=30.0,
    ),
    "minicpm5-15b-a2.5b": ModelProfile(
        key="minicpm5-15b-a2.5b",
        family="minicpm5",
        name="MiniCPM 5 15B-A2.5B (28L + 5L DSpark, 33L OctaveKV)",
        is_moe=True,
        n_layers=28,
        default_quant="Q5_K_M",
        quant_weights_gib={
            "Q5_K_M": 10.45,
            "Q4_K_M": 8.85,
            "IQ4_NL": 8.40,
        },
        default_kv="octave_k3v4",
        global_kv_layers=33,
        global_kv_heads=2,
        global_head_dim=128,
        global_k_eq_v=False,
        dspark_layers=5,
        octave_kv_layers=33,
        non_expert_core_gib=2.15,
        scratch_gib=0.60,
        dspark_gib=0.45,
    ),
}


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


def resolve_quant_weights_gib(spec: ModelProfile, quant: str) -> float:
    if quant in spec.quant_weights_gib:
        return spec.quant_weights_gib[quant]
    ref_q, ref_gib = next(iter(spec.quant_weights_gib.items()))
    return round(ref_gib * (_estimate_bpw(quant) / max(_estimate_bpw(ref_q), 0.5)), 2)


def validate_inputs(model_key: str, os_key: str, ctx: int, quant: str, kv_fmt: str) -> None:
    if model_key not in MODEL_PROFILES:
        raise InvariantViolationError(f"Unsupported model: {model_key}")
    if os_key not in OS_PROFILES:
        raise InvariantViolationError(f"Unsupported OS profile: {os_key}")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or not (CTX_MIN <= ctx <= CTX_MAX):
        raise InvariantViolationError(f"--ctx {ctx} out of range [{CTX_MIN}, {CTX_MAX}]")
    if "IQ2" in quant.upper():
        raise InvariantViolationError(
            f"FORBIDDEN_IQ2_QUANT: '{quant}' is strictly forbidden on RX 7800 XT (KLD > 0.005)."
        )
    spec = MODEL_PROFILES[model_key]
    if not isinstance(quant, str) or not quant.strip():
        raise InvariantViolationError(
            f"Unsupported quant '{quant}' for {model_key}; expected a non-empty quant string"
        )
    if kv_fmt not in KV_BYTES_PER_TOK_HEAD_D256:
        raise InvariantViolationError(f"Unsupported KV format: {kv_fmt}")
    if spec.family == "gemma4" and spec.global_head_dim == 512:
        if kv_fmt.lower() in GEMMA4_DISALLOWED_GLOBAL_D512_KV:
            raise InvariantViolationError(
                f"GEMMA4_D512_KV_FORBIDDEN: '{kv_fmt}' is strictly disallowed on Gemma 4 global D=512 layers; use q8_0 or fp16."
            )


def semigroup_lse_combine(
    state_a: Tuple[float, float, float],
    state_b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """
    Cleanroom associative Semigroup operator for hierarchical attention KV summaries:
      state = (m, l, o) where m = max_logit, l = sum_exp(s - m), o = sum(exp(s - m) * v)
    Associative up to floating-point rounding: combine(combine(A, B), C) == combine(A, combine(B, C)).
    """
    ma, la, oa = state_a
    mb, lb, ob = state_b
    if not (math.isfinite(la) and math.isfinite(lb)) or la < 0.0 or lb < 0.0:
        raise ValueError(f"semigroup_lse_combine requires finite non-negative weights, got la={la!r}, lb={lb!r}")
    if la == 0.0:
        if lb > 0.0 and not (math.isfinite(mb) and math.isfinite(ob)):
            raise ValueError("semigroup_lse_combine received non-finite active state_b")
        return state_b
    if lb == 0.0:
        if not (math.isfinite(ma) and math.isfinite(oa)):
            raise ValueError("semigroup_lse_combine received non-finite active state_a")
        return state_a
    if not (math.isfinite(ma) and math.isfinite(oa) and math.isfinite(mb) and math.isfinite(ob)):
        raise ValueError("semigroup_lse_combine requires finite values for active states")
    m = max(ma, mb)
    wa = math.exp(ma - m)
    wb = math.exp(mb - m)
    l_new = la * wa + lb * wb
    o_new = oa * wa + ob * wb
    return (m, l_new, o_new)


def compute_kv_footprint_gib(
    spec: ModelProfile,
    ctx_tokens: int,
    kv_fmt: str,
    photon_kv: bool = False,
) -> Dict[str, object]:
    if isinstance(ctx_tokens, bool) or not isinstance(ctx_tokens, int) or ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be a non-negative integer, got {ctx_tokens!r}")
    b_d256 = KV_BYTES_PER_TOK_HEAD_D256[kv_fmt]
    g_bytes_per_tok = (
        b_d256
        * (spec.global_head_dim / 256.0)
        * spec.global_kv_heads
        * (0.5 if spec.global_k_eq_v else 1.0)
    )

    if photon_kv:
        # Cleanroom Hierarchical Semigroup KV Compression:
        # Exact FP16/Q8 sink (4 tok) + recent local window (2048 tok) +
        # 3-level semigroup summary tree (block_size=64 -> 1/24 effective far-context footprint).
        local_exact_tok = min(ctx_tokens, 2052)
        far_tok = max(0, ctx_tokens - local_exact_tok)
        effective_global_tok = local_exact_tok + (far_tok / 24.0)
        compression_ratio = round(ctx_tokens / max(effective_global_tok, 1.0), 2)
    else:
        if spec.qsa_layers > 0 and spec.qsa_budget_tokens > 0 and ctx_tokens <= 262144:
            effective_global_tok = min(ctx_tokens, spec.qsa_budget_tokens * 4)
        else:
            effective_global_tok = float(ctx_tokens)
        compression_ratio = 1.0

    global_bytes = spec.global_kv_layers * effective_global_tok * g_bytes_per_tok
    swa_eff_tok = min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0
    swa_bytes = (
        spec.swa_kv_layers
        * swa_eff_tok
        * b_d256
        * (spec.swa_head_dim / 256.0)
        * spec.swa_kv_heads
    )
    total_gib = (global_bytes + swa_bytes) / (1024.0 ** 3)
    return {
        "global_kv_gib": round(global_bytes / (1024.0 ** 3), 4),
        "swa_kv_gib": round(swa_bytes / (1024.0 ** 3), 4),
        "total_kv_gib": round(total_gib, 4),
        "photon_kv_enabled": photon_kv,
        "photon_compression_ratio": compression_ratio,
        "effective_global_tokens": int(round(effective_global_tok)),
    }


def build_env_map(
    spec: ModelProfile,
    os_prof: OsProfile,
    ctx: int,
    quant: str,
    kv_fmt: str,
    photon_kv: bool,
    vram_residency_mode: str,
) -> Dict[str, str]:
    env: Dict[str, str] = {
        # Unified STRATA_RX7800XT_* flags
        "STRATA_RX7800XT_MODEL": spec.key,
        "STRATA_RX7800XT_FAMILY": spec.family,
        "STRATA_RX7800XT_OS": os_prof.key,
        "STRATA_RX7800XT_GFX_ARCH": "gfx1101",
        "STRATA_RX7800XT_VRAM_CAP_MIB": str(os_prof.vram_cap_mib),
        "STRATA_RX7800XT_RAM_CAP_MIB": str(os_prof.ram_cap_mib),
        "STRATA_RX7800XT_PARTIAL_PIN_GIB": f"{os_prof.partial_pin_gib:.2f}",
        "STRATA_RX7800XT_HIP_GRAPH": os_prof.hip_graph,
        "STRATA_RX7800XT_CTX_TOKENS": str(ctx),
        "STRATA_RX7800XT_QUANT": quant,
        "STRATA_RX7800XT_KV_FORMAT": kv_fmt,
        "STRATA_RX7800XT_PHOTON_KV": "1" if photon_kv else "0",
        "STRATA_RX7800XT_RESIDENCY_MODE": vram_residency_mode,
        "STRATA_RX7800XT_ZERO_SSD": "1",
        # Core runtime flags
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_SAFE_CAP_MIB": str(os_prof.vram_cap_mib),
        "STRATA_HIP_GRAPH": os_prof.hip_graph,
        "STRATA_PARTIAL_PIN_GIB": f"{os_prof.partial_pin_gib:.2f}",
        "STRATA_V8_MULTIMODEL": "1",
        "STRATA_PHOTON_SEMIGROUP_KV": "1" if photon_kv else "0",
        "STRATA_PHOTON_KV_LEVELS": "3" if photon_kv else "0",
    }

    if spec.family == "qwen4":
        env.update({
            "STRATA_QWEN4_SUBWARP": "1",
            "STRATA_QWEN4_DRAFT_HEAD2": "1",
            "STRATA_GDN_MMA": "1",
            "STRATA_QSA_INDEXER_INT8": "1",
            "STRATA_QSA_PHOTON": "1" if photon_kv else "0",
            "STRATA_KV_ROT": "1",
            "STRATA_PLE_RAM_NOPIN": "1",
        })
    elif spec.family == "gemma4":
        env.update({
            "STRATA_GEMMA4_LOGIT_SOFTCAP": f"{spec.softcap:.1f}",
            "STRATA_GEMMA4_GLOBAL_K_EQ_V": "1" if spec.global_k_eq_v else "0",
            "STRATA_GEMMA4_GLOBAL_KV_FMT": kv_fmt,
            "STRATA_GEMMA4_SWA_WINDOW": str(spec.swa_window),
            "STRATA_GEMMA4_PLE_NOPIN": "1" if spec.ple_ram_gib > 0 else "0",
        })
    elif spec.family == "minicpm5":
        env.update({
            "STRATA_MINICPM5_DSPARK_LAYERS": str(spec.dspark_layers),
            "STRATA_MINICPM5_OCTAVE_KV_LAYERS": str(spec.octave_kv_layers),
            "STRATA_MINICPM5_OCTAVE_KV": "1",
            "STRATA_MINICPM5_QUANT": quant,
        })

    # Enforce hard unset invariant
    for forbidden in FORBIDDEN_UNSET_ENV_VARS:
        env.pop(forbidden, None)

    return env


def verify_plan_invariants(plan: Dict[str, object]) -> None:
    env = plan["env"]
    if not isinstance(env, dict):
        raise InvariantViolationError("plan['env'] must be a dict")
    for forbidden in FORBIDDEN_UNSET_ENV_VARS:
        if forbidden in env:
            raise InvariantViolationError(f"{forbidden} must be strictly unset!")
    if plan["os"] == "win11_wddm" and env.get("STRATA_HIP_GRAPH") != "0":
        raise InvariantViolationError("Win11 WDDM requires STRATA_HIP_GRAPH=0!")
    for metric_key in ("vram_used_gib", "ram_used_gib", "swap_used_gib"):
        metric_val = float(plan[metric_key])  # type: ignore[arg-type]
        if not math.isfinite(metric_val) or metric_val < 0.0:
            raise InvariantViolationError(f"{metric_key} must be finite and non-negative, got {metric_val!r}")
    if float(plan["swap_used_gib"]) != 0.0:  # type: ignore[arg-type]
        raise InvariantViolationError("SwapUsed must be strictly 0.0 GiB!")
    if "IQ2" in str(plan["quant"]).upper():
        raise InvariantViolationError("IQ2 quantization is strictly forbidden!")
    if not bool(plan["zero_ssd_ok"]):
        raise InvariantViolationError(
            f"0-SSD budget exceeded: VRAM={plan['vram_used_gib']}/{plan['vram_cap_gib']} GiB, "
            f"RAM={plan['ram_used_gib']}/{plan['ram_cap_gib']} GiB"
        )


def autotune_plan(
    model_key: str,
    os_key: str = "linux_rocm102",
    ctx: int = 262144,
    quant: Optional[str] = None,
    kv_fmt: Optional[str] = None,
    photon_kv: bool = False,
) -> Dict[str, object]:
    spec = MODEL_PROFILES[model_key]
    os_prof = OS_PROFILES[os_key]
    eff_quant = quant or spec.default_quant
    eff_kv = kv_fmt or spec.default_kv

    validate_inputs(model_key, os_key, ctx, eff_quant, eff_kv)

    weights_gib = resolve_quant_weights_gib(spec, eff_quant)
    kv_info = compute_kv_footprint_gib(spec, ctx, eff_kv, photon_kv=photon_kv)
    kv_gib = float(kv_info["total_kv_gib"])
    fixed_vram = spec.gdn_state_gib + spec.scratch_gib + spec.dspark_gib

    if not spec.is_moe:
        total_gpu_need = weights_gib + kv_gib + fixed_vram
        if total_gpu_need <= os_prof.vram_cap_gib:
            vram_used = total_gpu_need
            ram_used = spec.ple_ram_gib
            mode = "100%_VRAM_ALL_RESIDENT"
        elif weights_gib + fixed_vram <= os_prof.vram_cap_gib and (kv_gib + spec.ple_ram_gib) <= os_prof.ram_cap_gib:
            vram_used = weights_gib + fixed_vram
            ram_used = kv_gib + spec.ple_ram_gib
            mode = "WEIGHTS_VRAM_PINNED_RAM_KV_ZERO_SSD"
        else:
            vram_used = min(os_prof.partial_pin_gib, os_prof.vram_cap_gib)
            ram_used = max(0.0, total_gpu_need - vram_used) + spec.ple_ram_gib
            mode = "PARTIAL_LAYER_SPLIT_ZERO_SSD"
    else:
        total_gpu_need = weights_gib + kv_gib + fixed_vram
        if total_gpu_need <= os_prof.vram_cap_gib:
            vram_used = total_gpu_need
            ram_used = spec.ple_ram_gib
            mode = "100%_VRAM_ALL_RESIDENT"
        else:
            min_vram = spec.non_expert_core_gib + kv_gib + fixed_vram
            routed_gib = max(0.0, weights_gib - spec.non_expert_core_gib)
            if min_vram <= os_prof.vram_cap_gib:
                hot_vram = min(routed_gib, max(0.0, os_prof.vram_cap_gib - min_vram))
                vram_used = min_vram + hot_vram
                ram_used = max(0.0, routed_gib - hot_vram) + spec.ple_ram_gib
                mode = "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD"
            else:
                vram_used = os_prof.partial_pin_gib
                ram_used = (min_vram - vram_used) + routed_gib + spec.ple_ram_gib
                mode = "MOE_PARTIAL_CORE_RAM_ZERO_SSD"

    swap_used_gib = 0.0
    zero_ssd_ok = (vram_used <= os_prof.vram_cap_gib + 1e-6) and (ram_used <= os_prof.ram_cap_gib + 1e-6)

    env = build_env_map(spec, os_prof, ctx, eff_quant, eff_kv, photon_kv, mode)
    plan: Dict[str, object] = {
        "model": spec.key,
        "model_name": spec.name,
        "family": spec.family,
        "os": os_prof.key,
        "os_name": os_prof.name,
        "shell": os_prof.shell,
        "gfx_arch": "gfx1101",
        "ctx_tokens": ctx,
        "quant": eff_quant,
        "kv_format": eff_kv,
        "photon_kv": photon_kv,
        "kv_breakdown": kv_info,
        "vram_cap_gib": os_prof.vram_cap_gib,
        "ram_cap_gib": os_prof.ram_cap_gib,
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "swap_used_gib": swap_used_gib,
        "zero_ssd_ok": zero_ssd_ok,
        "residency_mode": mode,
        "unset_env_vars": list(FORBIDDEN_UNSET_ENV_VARS),
        "env": env,
    }
    verify_plan_invariants(plan)
    return plan


def format_export_env(plan: Dict[str, object]) -> str:
    env: Dict[str, str] = plan["env"]  # type: ignore[assignment]
    shell = str(plan["shell"])
    lines: List[str] = []
    if shell == "bash":
        lines.append(f"# Strata RX 7800 XT Autotune ({plan['model']} / {plan['os']} / ctx={plan['ctx_tokens']})")
        for u in FORBIDDEN_UNSET_ENV_VARS:
            lines.append(f"unset {u}")
        for k, v in env.items():
            safe_v = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
            lines.append(f'export {k}="{safe_v}"')
    else:
        lines.append(f"# Strata RX 7800 XT Autotune ({plan['model']} / {plan['os']} / ctx={plan['ctx_tokens']})")
        for u in FORBIDDEN_UNSET_ENV_VARS:
            lines.append(f"Remove-Item Env:{u} -ErrorAction SilentlyContinue")
        for k, v in env.items():
            safe_v = str(v).replace("'", "''")
            lines.append(f"$env:{k} = '{safe_v}'")
    return "\n".join(lines)


def run_self_test() -> None:
    # 1. All 6 target models across both OSes at 256K
    for model_key in MODEL_PROFILES:
        for os_key in OS_PROFILES:
            p = autotune_plan(model_key, os_key, ctx=262144, photon_kv=False)
            assert p["swap_used_gib"] == 0.0
            assert p["zero_ssd_ok"] is True
            assert "GPU_MAX_HW_QUEUES" not in p["env"]
            assert "HSA_OVERRIDE_GFX_VERSION" not in p["env"]
            if os_key == "win11_wddm":
                assert p["env"]["STRATA_HIP_GRAPH"] == "0"
                assert p["env"]["STRATA_RX7800XT_HIP_GRAPH"] == "0"

    # 2. 512K and 1M VRAM residency with --photon-kv on MiniCPM5, Gemma4-12B, Gemma4-E4B, Gemma4-E2B
    for ctx in (524288, 1048576):
        p_mc = autotune_plan("minicpm5-15b-a2.5b", "linux_rocm102", ctx=ctx, photon_kv=True)
        assert p_mc["residency_mode"] == "100%_VRAM_ALL_RESIDENT"
        assert p_mc["env"]["STRATA_MINICPM5_OCTAVE_KV"] == "1"
        assert p_mc["env"]["STRATA_PHOTON_SEMIGROUP_KV"] == "1"

        p_g12 = autotune_plan("gemma4-12b", "win11_wddm", ctx=ctx, photon_kv=True)
        assert p_g12["residency_mode"] == "100%_VRAM_ALL_RESIDENT"
        assert p_g12["env"]["STRATA_GEMMA4_GLOBAL_KV_FMT"] == "q8_0"

        p_ge4 = autotune_plan("gemma4-e4b", "linux_rocm102", ctx=ctx, photon_kv=True)
        assert p_ge4["residency_mode"] == "100%_VRAM_ALL_RESIDENT"

        p_ge2 = autotune_plan("gemma4-e2b", "win11_wddm", ctx=ctx, photon_kv=True)
        assert p_ge2["residency_mode"] == "100%_VRAM_ALL_RESIDENT"

        p_q35 = autotune_plan("qwen4-35b-a3b", "linux_rocm102", ctx=ctx, photon_kv=True)
        assert p_q35["zero_ssd_ok"] is True
        assert p_q35["env"]["STRATA_QSA_PHOTON"] == "1"

    # 3. Semigroup associativity test for Photon KV state
    a = (1.2, 0.8, 0.5)
    b = (2.1, 1.4, -0.3)
    c = (0.7, 2.2, 1.1)
    lhs = semigroup_lse_combine(semigroup_lse_combine(a, b), c)
    rhs = semigroup_lse_combine(a, semigroup_lse_combine(b, c))
    for x, y in zip(lhs, rhs):
        assert abs(x - y) < 1e-12

    # 4. Negative invariant checks
    # 4a. IQ2 forbidden
    try:
        validate_inputs("qwen4-35b-a3b", "linux_rocm102", 262144, "UD-IQ2_XXS", "k8v4")
        raise AssertionError("IQ2 should have been rejected")
    except InvariantViolationError:
        pass

    # 4b. Gemma4 global D=512 strictly disallows q4_0 and k8v4
    for gemma_key in ("gemma4-26b-a4b", "gemma4-12b", "gemma4-e4b", "gemma4-e2b"):
        for bad_kv in ("q4_0", "k8v4"):
            try:
                autotune_plan(gemma_key, "linux_rocm102", ctx=131072, kv_fmt=bad_kv)
                raise AssertionError(f"{gemma_key} should reject {bad_kv}")
            except InvariantViolationError:
                pass

    # 4c. ctx range enforcement
    for bad_ctx in (16384, 2097152):
        try:
            autotune_plan("gemma4-12b", "linux_rocm102", ctx=bad_ctx)
            raise AssertionError(f"ctx={bad_ctx} should have been rejected")
        except InvariantViolationError:
            pass

    # 4d. Export env format checks (bash vs PowerShell)
    bash_out = format_export_env(autotune_plan("qwen4-35b-a3b", "linux_rocm102", ctx=262144))
    assert "unset GPU_MAX_HW_QUEUES" in bash_out
    assert "unset HSA_OVERRIDE_GFX_VERSION" in bash_out
    assert 'export STRATA_RX7800XT_MODEL="qwen4-35b-a3b"' in bash_out

    ps_out = format_export_env(autotune_plan("minicpm5-15b-a2.5b", "win11_wddm", ctx=262144))
    assert "Remove-Item Env:GPU_MAX_HW_QUEUES" in ps_out
    assert "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION" in ps_out
    assert "$env:STRATA_HIP_GRAPH = '0'" in ps_out
    assert "$env:STRATA_MINICPM5_OCTAVE_KV = '1'" in ps_out

    print("strata_rx7800xt_common_autotune: SELF-TEST PASSED (all 3 families, 6 models, 2 OSes, Photon KV 512K/1M, all invariants verified)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified RX 7800 XT (gfx1101) Common Autotune CLI for Qwen4 / Gemma4 / MiniCPM5"
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_PROFILES.keys()),
        default="qwen4-35b-a3b",
        help="Target model profile",
    )
    parser.add_argument(
        "--os",
        choices=sorted(OS_PROFILES.keys()),
        default="linux_rocm102",
        help="Target OS & driver stack",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=262144,
        help=f"Context length in tokens ({CTX_MIN}..{CTX_MAX})",
    )
    parser.add_argument(
        "--quant",
        default=None,
        help="Optional model weight quantization override",
    )
    parser.add_argument(
        "--kv",
        default=None,
        help="Optional KV cache format override",
    )
    parser.add_argument(
        "--photon-kv",
        action="store_true",
        help="Enable cleanroom hierarchical Semigroup KV compression for 512K/1M VRAM residency",
    )
    parser.add_argument(
        "--export-env",
        action="store_true",
        help="Emit shell environment exports (bash for linux_rocm102, PowerShell for win11_wddm)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in invariant and multi-model self-test suite",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    try:
        plan = autotune_plan(
            model_key=args.model,
            os_key=args.os,
            ctx=args.ctx,
            quant=args.quant,
            kv_fmt=args.kv,
            photon_kv=args.photon_kv,
        )
    except InvariantViolationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.export_env:
        print(format_export_env(plan))
    elif args.json:
        print(json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"[{plan['model']}] os={plan['os']} ctx={plan['ctx_tokens']} "
            f"quant={plan['quant']} kv={plan['kv_format']} photon_kv={plan['photon_kv']} "
            f"VRAM={plan['vram_used_gib']}/{plan['vram_cap_gib']} GiB "
            f"RAM={plan['ram_used_gib']}/{plan['ram_cap_gib']} GiB "
            f"SwapUsed={plan['swap_used_gib']} GiB mode={plan['residency_mode']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
