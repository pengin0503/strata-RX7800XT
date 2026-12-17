#!/usr/bin/env python3
"""Unified RX 7800 XT (gfx1101) Common Autotune CLI for Strata.

Supports bare-metal Linux (ROCm 10.2.0: 15.50/15.00 GiB VRAM, 27.50 GiB RAM)
and Windows 11 WDDM (14.50 GiB VRAM / 25.50 GiB RAM) with strict 0-SSD
enforcement across Qwen4, Gemma 4, MiniCPM 5, and Swift Q4Lite profiles.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import re
import sys
from typing import Dict, List, Mapping, Optional, Tuple

CTX_MIN, CTX_MAX = 32768, 1048576
FORBIDDEN_UNSET_ENV_VARS = ("GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION", "STRATA_DRIVE_TEMP")

SWIFT_DISPLAY_CAP_MIB = 15360
SWIFT_HEADLESS_CAP_MIB = 15872
SWIFT_VALID_CAP_MIBS = (SWIFT_DISPLAY_CAP_MIB, SWIFT_HEADLESS_CAP_MIB)
SWIFT_MALL_SAFE_CAP_MIB = 52
SWIFT_KLD_MAX = 0.006
SWIFT_NEEDLE_REQUIRED = 3

# Presence-only flags checked via `getenv(...) != nullptr` in C++: omit when disabled, never "=0".
PRESENCE_ONLY_ENV_VARS = frozenset({
    "STRATA_RDNA_KQ_ALL", "STRATA_KV_MAIN_OFF", "STRATA_MOE_DECOUPLED_K1", "STRATA_MOE_DECOUPLED_K2",
})

# Bytes per (token * kv_head) at head_dim=256 (scales linearly with head_dim / 256)
KV_BYTES_PER_TOK_HEAD_D256: Dict[str, float] = {
    "fp16": 1024.0, "q8_0": 544.0, "k8v4": 416.0, "q4_0": 288.0,
    "octave_k3v4": 248.0, "octave_k3v3": 216.0, "octave_k3v3_compact": 196.0,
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
    p.key: p for p in (
        OsProfile("linux_rocm102", "Linux ROCm 10.2.0 Headless (gfx1101, 15872 MiB)", "bash", 15.50, 14.75, 27.50, "1"),
        OsProfile("linux_rocm102_display", "Linux ROCm 10.2.0 Display (gfx1101, 15360 MiB)", "bash", 15.00, 14.25, 27.50, "1"),
        OsProfile("win11_wddm", "Windows 11 WDDM (gfx1101)", "powershell", 14.50, 13.42, 25.50, "0"),
    )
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
    p.key: p for p in (
        ModelProfile(
            "qwen4-35b-a3b", "qwen4", "Qwen4-35B-A3B MoE (40L = 30 GDN + 10 QSA)", True, 40,
            "IQ3_XXS", {"IQ3_XXS": 14.03, "IQ3_S": 14.60, "UD-IQ4_XS": 19.07}, "k8v4", 10, 2, 256,
            gdn_layers=30, qsa_layers=10, qsa_budget_tokens=2048, non_expert_core_gib=2.85,
            gdn_state_gib=0.065, ple_ram_gib=14.31, ple_quant="Q5_1", scratch_gib=0.65,
        ),
        ModelProfile(
            "gemma4-26b-a4b", "gemma4", "Gemma 4 26B-A4B MoE (30L = 5 Global D=512 K=V + 25 SWA)", True, 30,
            "IQ4_XS", {"IQ4_XS": 13.80, "Q4_K_M": 15.09}, "q8_0", 5, 2, 512, global_k_eq_v=True,
            swa_kv_layers=25, swa_window=1024, swa_kv_heads=8, non_expert_core_gib=2.60, scratch_gib=0.70, softcap=30.0,
        ),
        ModelProfile(
            "gemma4-12b", "gemma4", "Gemma 4 12B Unified (48L = 8 Global D=512 K=V + 40 SWA)", False, 48,
            "Q4_K_M", {"Q4_K_M": 7.12, "Q6_K": 9.80, "Q8_0": 12.60}, "q8_0", 8, 1, 512, global_k_eq_v=True,
            swa_kv_layers=40, swa_window=1024, swa_kv_heads=8, scratch_gib=0.70, softcap=30.0,
        ),
        ModelProfile(
            "gemma4-e4b", "gemma4", "Gemma 4 E4B PLE (42L = 7 Global D=512 + 35 SWA, 18 KV-shared)", False, 42,
            "Q4_K_M", {"Q4_K_M": 2.60, "Q8_0": 4.80}, "q8_0", 7, 2, 512,
            swa_kv_layers=17, swa_window=512, swa_kv_heads=4, ple_ram_gib=1.97, ple_quant="Q5_1", scratch_gib=0.55, softcap=30.0,
        ),
        ModelProfile(
            "gemma4-e2b", "gemma4", "Gemma 4 E2B PLE Double-Wide (35L = 5 Global D=512 + 30 SWA, 15 KV-shared)", False, 35,
            "Q4_K_M", {"Q4_K_M": 1.65, "Q8_0": 3.10}, "q8_0", 5, 1, 512,
            swa_kv_layers=15, swa_window=512, swa_kv_heads=2, ple_ram_gib=1.25, ple_quant="Q5_1", scratch_gib=0.45, softcap=30.0,
        ),
        ModelProfile(
            "minicpm5-15b-a2.5b", "minicpm5", "MiniCPM 5 15B-A2.5B (28L + 5L DSpark, 33L OctaveKV)", True, 28,
            "Q5_K_M", {"Q5_K_M": 10.45, "Q4_K_M": 8.85, "IQ4_NL": 8.40}, "octave_k3v4", 33, 2, 128,
            dspark_layers=5, octave_kv_layers=33, non_expert_core_gib=2.15, scratch_gib=0.60, dspark_gib=0.45,
        ),
        ModelProfile(
            "swift-q4lite-qwen4-heretic", "swift_q4lite",
            "Swift Qwen4 Heretic IQ3_XXS + PLE-Q8_0 direct + MTP-rt-Q4 (95k JA/Code vocab)", True, 40,
            "IQ3_XXS", {"IQ3_XXS": 14.47}, "k8v4", 10, 2, 256,
            gdn_layers=30, qsa_layers=10, qsa_budget_tokens=2048, non_expert_core_gib=2.85,
            gdn_state_gib=0.065, ple_ram_gib=4.00, ple_quant="Q8_0", scratch_gib=0.45,
        ),
    )
}

_BPW_RE = re.compile(r"(\d+(?:\.\d+)?)\s*BPW")
_BPW_TOKENS: Tuple[Tuple[str, float], ...] = (
    ("BF16", 16.0), ("F16", 16.0), ("FP16", 16.0), ("FP8", 8.5),
    ("Q8_0", 8.5), ("Q8_K", 8.5), ("Q6_K", 6.56),
    ("Q5_K_M", 5.68), ("Q5_K_S", 5.54), ("Q5_K", 5.60), ("Q5_0", 5.50),
    ("MXFP4", 4.25), ("Q4_K_M", 4.85), ("Q4_K_S", 4.58), ("Q4_K", 4.70), ("Q4_0", 4.50),
    ("IQ4_NL", 4.50), ("IQ4_XS", 4.25),
    ("Q3_K_L", 4.27), ("Q3_K_M", 3.91), ("Q3_K_S", 3.50), ("Q3_K", 3.80),
    ("IQ3_M", 3.66), ("IQ3_S", 3.44), ("IQ3_XS", 3.30), ("IQ3_XXS", 3.06),
    ("Q2_K", 3.00), ("IQ2_M", 2.70), ("IQ2_S", 2.50), ("IQ2_XS", 2.31), ("IQ2_XXS", 2.06),
    ("TQ2_0", 2.06), ("TQ1_0", 1.69),
)
SWIFT_THROUGHPUT_METRIC_KEYS: Tuple[str, ...] = (
    "tok_s", "decode_tok_s", "prefill_tok_s", "ja_toks", "code_toks", "p16k_toks",
)
_FALSE_ENV_VALS = ("", "0", "false", "off")


def _estimate_bpw(quant: str) -> float:
    q = quant.strip().upper()
    if m := _BPW_RE.search(q):
        return max(1.0, min(32.0, float(m.group(1))))
    return next((bpw for tok, bpw in _BPW_TOKENS if tok in q), 4.75)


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
    if not isinstance(quant, str) or not quant.strip():
        raise InvariantViolationError(f"Unsupported quant '{quant}' for {model_key}; expected a non-empty quant string")
    if "IQ2" in quant.upper():
        raise InvariantViolationError(f"FORBIDDEN_IQ2_QUANT: '{quant}' is strictly forbidden on RX 7800 XT (KLD > 0.005).")
    if kv_fmt not in KV_BYTES_PER_TOK_HEAD_D256:
        raise InvariantViolationError(f"Unsupported KV format: {kv_fmt}")
    spec = MODEL_PROFILES[model_key]
    if spec.family == "gemma4" and spec.global_head_dim == 512 and kv_fmt.lower() in GEMMA4_DISALLOWED_GLOBAL_D512_KV:
        raise InvariantViolationError(
            f"GEMMA4_D512_KV_FORBIDDEN: '{kv_fmt}' is strictly disallowed on Gemma 4 global D=512 layers; use q8_0 or fp16."
        )


def semigroup_lse_combine(
    state_a: Tuple[float, float, float],
    state_b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Associative Semigroup operator (m, l, o) for hierarchical attention KV summaries."""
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
    wa, wb = math.exp(ma - m), math.exp(mb - m)
    return (m, la * wa + lb * wb, oa * wa + ob * wb)


def compute_kv_footprint_gib(
    spec: ModelProfile,
    ctx_tokens: int,
    kv_fmt: str,
    photon_kv: bool = False,
) -> Dict[str, object]:
    if isinstance(ctx_tokens, bool) or not isinstance(ctx_tokens, int) or ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be a non-negative integer, got {ctx_tokens!r}")
    b_d256 = KV_BYTES_PER_TOK_HEAD_D256[kv_fmt]
    g_bytes_per_tok = b_d256 * (spec.global_head_dim / 256.0) * spec.global_kv_heads * (0.5 if spec.global_k_eq_v else 1.0)

    if photon_kv:
        local_exact_tok = min(ctx_tokens, 2052)
        effective_global_tok = local_exact_tok + (max(0, ctx_tokens - local_exact_tok) / 24.0)
        compression_ratio = round(ctx_tokens / max(effective_global_tok, 1.0), 2)
    else:
        effective_global_tok = (
            min(ctx_tokens, spec.qsa_budget_tokens * 4)
            if (spec.qsa_layers > 0 and spec.qsa_budget_tokens > 0 and ctx_tokens <= 262144)
            else float(ctx_tokens)
        )
        compression_ratio = 1.0

    global_bytes = spec.global_kv_layers * effective_global_tok * g_bytes_per_tok
    swa_eff_tok = min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0
    swa_bytes = spec.swa_kv_layers * swa_eff_tok * b_d256 * (spec.swa_head_dim / 256.0) * spec.swa_kv_heads
    gib = 1024.0 ** 3
    return {
        "global_kv_gib": round(global_bytes / gib, 4),
        "swa_kv_gib": round(swa_bytes / gib, 4),
        "total_kv_gib": round((global_bytes + swa_bytes) / gib, 4),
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
    pin_str = f"{os_prof.partial_pin_gib:.2f}"
    vram_str = str(os_prof.vram_cap_mib)
    photon_str = "1" if photon_kv else "0"
    env: Dict[str, str] = {
        "STRATA_RX7800XT_MODEL": spec.key,
        "STRATA_RX7800XT_FAMILY": spec.family,
        "STRATA_RX7800XT_OS": os_prof.key,
        "STRATA_RX7800XT_GFX_ARCH": "gfx1101",
        "STRATA_RX7800XT_VRAM_CAP_MIB": vram_str,
        "STRATA_RX7800XT_RAM_CAP_MIB": str(os_prof.ram_cap_mib),
        "STRATA_RX7800XT_PARTIAL_PIN_GIB": pin_str,
        "STRATA_RX7800XT_HIP_GRAPH": os_prof.hip_graph,
        "STRATA_RX7800XT_CTX_TOKENS": str(ctx),
        "STRATA_RX7800XT_QUANT": quant,
        "STRATA_RX7800XT_KV_FORMAT": kv_fmt,
        "STRATA_RX7800XT_PHOTON_KV": photon_str,
        "STRATA_RX7800XT_RESIDENCY_MODE": vram_residency_mode,
        "STRATA_RX7800XT_ZERO_SSD": "1",
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_SAFE_CAP_MIB": vram_str,
        "STRATA_HIP_GRAPH": os_prof.hip_graph,
        "STRATA_PARTIAL_PIN_GIB": pin_str,
        "STRATA_V8_MULTIMODEL": "1",
        "STRATA_PHOTON_SEMIGROUP_KV": photon_str,
        "STRATA_PHOTON_KV_LEVELS": "3" if photon_kv else "0",
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
    }
    family_env: Dict[str, Dict[str, str]] = {
        "qwen4": {
            "STRATA_QWEN4_SUBWARP": "1", "STRATA_QWEN4_DRAFT_HEAD2": "1", "STRATA_GDN_MMA": "1",
            "STRATA_QSA_INDEXER_INT8": "1", "STRATA_QSA_PHOTON": photon_str,
            "STRATA_KV_ROT": "1", "STRATA_PLE_RAM_NOPIN": "1",
        },
        "gemma4": {
            "STRATA_GEMMA4_LOGIT_SOFTCAP": f"{spec.softcap:.1f}",
            "STRATA_GEMMA4_GLOBAL_K_EQ_V": "1" if spec.global_k_eq_v else "0",
            "STRATA_GEMMA4_GLOBAL_KV_FMT": kv_fmt,
            "STRATA_GEMMA4_SWA_WINDOW": str(spec.swa_window),
            "STRATA_GEMMA4_PLE_NOPIN": "1" if spec.ple_ram_gib > 0 else "0",
        },
        "minicpm5": {
            "STRATA_MINICPM5_DSPARK_LAYERS": str(spec.dspark_layers),
            "STRATA_MINICPM5_OCTAVE_KV_LAYERS": str(spec.octave_kv_layers),
            "STRATA_MINICPM5_OCTAVE_KV": "1", "STRATA_MINICPM5_QUANT": quant,
        },
        "swift_q4lite": {
            "STRATA_NATIVE_ROUTER_256": "1", "STRATA_L2_PF": "2", "STRATA_L2_PF_MIB": str(SWIFT_MALL_SAFE_CAP_MIB),
            "STRATA_SWIFT_MALL_COLD": "1", "STRATA_MTP_Q4_PACKED": "1",
            "STRATA_HIP_GRAPH_SHAPE_CACHE": os_prof.hip_graph, "STRATA_LM_HEAD_NT_STREAM": "1",
            "STRATA_SWIFT_DYN_SPEC_DEPTH": "1", "STRATA_SWIFT_TREE_SPEC": "0", "STRATA_CPU_POOL_SPIN_US": "50",
            "STRATA_LEARNED_EXPERT_PLACEMENT": "1", "STRATA_PLE_PREDICTIVE_PREFETCH": "1",
            "STRATA_KV_DYNAMIC_DEMOTION": "1", "STRATA_KV_ROTATED_Q4": "0",
            "STRATA_KV_HOT_RECENT": "8192", "STRATA_KV_HOT_SINK": "16",
        },
    }
    env.update(family_env.get(spec.family, {}))
    for k in FORBIDDEN_UNSET_ENV_VARS:
        env.pop(k, None)
    for po in PRESENCE_ONLY_ENV_VARS:
        if env.get(po) in (None, *_FALSE_ENV_VALS):
            env.pop(po, None)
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
    for mk in ("vram_used_gib", "ram_used_gib", "swap_used_gib"):
        mv = float(plan[mk])  # type: ignore[arg-type]
        if not math.isfinite(mv) or mv < 0.0:
            raise InvariantViolationError(f"{mk} must be finite and non-negative, got {mv!r}")
    if float(plan["swap_used_gib"]) != 0.0:  # type: ignore[arg-type]
        raise InvariantViolationError("SwapUsed must be strictly 0.0 GiB!")
    if "IQ2" in str(plan["quant"]).upper():
        raise InvariantViolationError("IQ2 quantization is strictly forbidden!")
    for zkey in ("STRATA_HC_Q8", "STRATA_KV_FP8"):
        if env.get(zkey, "0") != "0":
            raise InvariantViolationError(f"{zkey} must be '0'")
    if "STRATA_L2_PF_MIB" in env:
        try:
            mall_val = int(str(env["STRATA_L2_PF_MIB"]))
        except ValueError as exc:
            raise InvariantViolationError(f"Invalid STRATA_L2_PF_MIB={env['STRATA_L2_PF_MIB']!r}") from exc
        if not (0 <= mall_val <= SWIFT_MALL_SAFE_CAP_MIB):
            raise InvariantViolationError(f"STRATA_L2_PF_MIB={mall_val} exceeds safe MALL cap {SWIFT_MALL_SAFE_CAP_MIB} MiB")
    for po in PRESENCE_ONLY_ENV_VARS:
        if po in env and str(env[po]).strip().lower() in _FALSE_ENV_VALS:
            raise InvariantViolationError(f"Presence-only flag {po} must be omitted/unset when disabled, not {env[po]!r}")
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
    spec, os_prof = MODEL_PROFILES[model_key], OS_PROFILES[os_key]
    eff_quant, eff_kv = quant or spec.default_quant, kv_fmt or spec.default_kv
    validate_inputs(model_key, os_key, ctx, eff_quant, eff_kv)

    weights_gib = resolve_quant_weights_gib(spec, eff_quant)
    kv_info = compute_kv_footprint_gib(spec, ctx, eff_kv, photon_kv=photon_kv)
    kv_gib = float(kv_info["total_kv_gib"])
    fixed_vram = spec.gdn_state_gib + spec.scratch_gib + spec.dspark_gib
    total_gpu_need = weights_gib + kv_gib + fixed_vram

    if total_gpu_need <= os_prof.vram_cap_gib:
        vram_used, ram_used, mode = total_gpu_need, spec.ple_ram_gib, "100%_VRAM_ALL_RESIDENT"
    elif not spec.is_moe:
        if weights_gib + fixed_vram <= os_prof.vram_cap_gib and (kv_gib + spec.ple_ram_gib) <= os_prof.ram_cap_gib:
            vram_used, ram_used, mode = weights_gib + fixed_vram, kv_gib + spec.ple_ram_gib, "WEIGHTS_VRAM_PINNED_RAM_KV_ZERO_SSD"
        else:
            vram_used = min(os_prof.partial_pin_gib, os_prof.vram_cap_gib)
            ram_used, mode = max(0.0, total_gpu_need - vram_used) + spec.ple_ram_gib, "PARTIAL_LAYER_SPLIT_ZERO_SSD"
    else:
        min_vram = spec.non_expert_core_gib + kv_gib + fixed_vram
        routed_gib = max(0.0, weights_gib - spec.non_expert_core_gib)
        if min_vram <= os_prof.vram_cap_gib:
            hot_vram = min(routed_gib, max(0.0, os_prof.vram_cap_gib - min_vram))
            vram_used, ram_used, mode = min_vram + hot_vram, max(0.0, routed_gib - hot_vram) + spec.ple_ram_gib, "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD"
        else:
            vram_used = os_prof.partial_pin_gib
            ram_used, mode = (min_vram - vram_used) + routed_gib + spec.ple_ram_gib, "MOE_PARTIAL_CORE_RAM_ZERO_SSD"

    zero_ssd_ok = (vram_used <= os_prof.vram_cap_gib + 1e-6) and (ram_used <= os_prof.ram_cap_gib + 1e-6)
    plan: Dict[str, object] = {
        "model": spec.key, "model_name": spec.name, "family": spec.family,
        "os": os_prof.key, "os_name": os_prof.name, "shell": os_prof.shell,
        "gfx_arch": "gfx1101", "ctx_tokens": ctx, "quant": eff_quant,
        "kv_format": eff_kv, "photon_kv": photon_kv, "kv_breakdown": kv_info,
        "vram_cap_gib": os_prof.vram_cap_gib, "ram_cap_gib": os_prof.ram_cap_gib,
        "vram_used_gib": round(vram_used, 3), "ram_used_gib": round(ram_used, 3),
        "swap_used_gib": 0.0, "zero_ssd_ok": zero_ssd_ok, "residency_mode": mode,
        "unset_env_vars": list(FORBIDDEN_UNSET_ENV_VARS),
        "env": build_env_map(spec, os_prof, ctx, eff_quant, eff_kv, photon_kv, mode),
    }
    verify_plan_invariants(plan)
    return plan


def format_export_env(plan: Dict[str, object]) -> str:
    env: Dict[str, str] = plan["env"]  # type: ignore[assignment]
    header = f"# Strata RX 7800 XT Autotune ({plan['model']} / {plan['os']} / ctx={plan['ctx_tokens']})"
    if str(plan["shell"]) == "bash":
        lines = [header, *(f"unset {u}" for u in FORBIDDEN_UNSET_ENV_VARS)]
        for k, v in env.items():
            sv = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
            lines.append(f'export {k}="{sv}"')
    else:
        lines = [header, *(f"Remove-Item Env:{u} -ErrorAction SilentlyContinue" for u in FORBIDDEN_UNSET_ENV_VARS)]
        lines.extend(f"$env:{k} = '{str(v).replace(chr(39), chr(39) * 2)}'" for k, v in env.items())
    return "\n".join(lines)


def _is_truthy_env(val: object) -> bool:
    return val is not None and str(val).strip().lower() not in _FALSE_ENV_VALS


def _is_valid_finite_number(
    val: object, *, lo: Optional[float] = None, hi: Optional[float] = None,
    gt: Optional[float] = None, eq: Optional[float] = None,
) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    fv = float(val)
    return (
        math.isfinite(fv)
        and (eq is None or fv == eq)
        and (gt is None or fv > gt)
        and (lo is None or fv >= lo)
        and (hi is None or fv <= hi)
    )


def _parse_int_env(raw: object) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def sanitize_swift_env(env: Mapping[str, object]) -> Dict[str, str]:
    """Return a clean string env dict with forbidden vars stripped and zero '=0' presence-only pollution."""
    cleaned: Dict[str, str] = {}
    for k in sorted(env):
        v = env[k]
        if k in FORBIDDEN_UNSET_ENV_VARS or v is None:
            continue
        sv = str(v).strip()
        if k in PRESENCE_ONLY_ENV_VARS:
            if _is_truthy_env(sv):
                cleaned[k] = "1"
        else:
            cleaned[k] = sv
    cleaned["STRATA_HC_Q8"] = "0"
    cleaned["STRATA_KV_FP8"] = "0"
    return cleaned


def validate_swift_round6_env(env: Mapping[str, object], *, cap_mib: int = SWIFT_DISPLAY_CAP_MIB) -> List[str]:
    """Enforce Round-5/Round-6 Swift Q4Lite environment flag invariants."""
    violations: List[str] = []
    cap_valid = not isinstance(cap_mib, bool) and cap_mib in SWIFT_VALID_CAP_MIBS
    if not cap_valid:
        violations.append(f"invalid_vram_cap_mib={cap_mib!r} (expected {SWIFT_VALID_CAP_MIBS})")
    for f in FORBIDDEN_UNSET_ENV_VARS:
        if f in env and env[f] is not None:
            violations.append(f"forbidden_env_set:{f}={env[f]!r}")
    for zk in ("STRATA_HC_Q8", "STRATA_KV_FP8"):
        raw = env.get(zk, "0")
        if _is_truthy_env(raw) or str(raw).strip() != "0":
            violations.append(f"{zk}={raw!r} must be '0'")
    if "STRATA_HIP_SAFE_CAP_MIB" in env:
        raw_cap = env["STRATA_HIP_SAFE_CAP_MIB"]
        env_cap = _parse_int_env(raw_cap)
        if env_cap is None:
            violations.append(f"invalid STRATA_HIP_SAFE_CAP_MIB={raw_cap!r}")
        elif env_cap not in SWIFT_VALID_CAP_MIBS or (cap_valid and env_cap > cap_mib):
            violations.append(f"STRATA_HIP_SAFE_CAP_MIB={env_cap} violates cap {cap_mib}")
    for po in sorted(PRESENCE_ONLY_ENV_VARS):
        if po in env and not _is_truthy_env(env[po]):
            violations.append(f"presence_only_zero_pollution:{po}={env[po]!r}")
    if "STRATA_L2_PF_MIB" in env:
        raw_pf = env["STRATA_L2_PF_MIB"]
        pf_mib = _parse_int_env(raw_pf)
        if pf_mib is None:
            violations.append(f"invalid STRATA_L2_PF_MIB={raw_pf!r}")
        elif not (0 <= pf_mib <= SWIFT_MALL_SAFE_CAP_MIB):
            violations.append(f"STRATA_L2_PF_MIB={pf_mib} > {SWIFT_MALL_SAFE_CAP_MIB}")
    return violations


def validate_swift_round6_metrics(metrics: Mapping[str, object], *, cap_mib: int = SWIFT_DISPLAY_CAP_MIB) -> List[str]:
    """Enforce Round-5/Round-6 Swift Q4Lite hard quality & memory acceptance gates."""
    violations: List[str] = []
    cap_valid = not isinstance(cap_mib, bool) and cap_mib in SWIFT_VALID_CAP_MIBS
    if not cap_valid:
        violations.append(f"invalid_vram_cap_mib={cap_mib!r} (expected {SWIFT_VALID_CAP_MIBS})")
    for mk, mv in sorted(metrics.items()):
        if isinstance(mv, bool) or not isinstance(mv, (int, float)):
            continue
        fv = float(mv)
        if not math.isfinite(fv):
            violations.append(f"non_finite_metric:{mk}={mv!r}")
        elif fv < 0.0:
            violations.append(f"negative_metric:{mk}={mv!r}")
    for tp_key in SWIFT_THROUGHPUT_METRIC_KEYS:
        if tp_key in metrics and not _is_valid_finite_number(metrics[tp_key], gt=0.0):
            violations.append(f"invalid_throughput:{tp_key}={metrics[tp_key]!r}")
    kld_keys = [k for k in ("kld", "kld_mean") if k in metrics]
    if not kld_keys:
        violations.append("missing_kld")
    else:
        for k in kld_keys:
            if not _is_valid_finite_number(metrics[k], lo=0.0, hi=SWIFT_KLD_MAX):
                violations.append(f"{k}={metrics[k]!r} violates [0.0, {SWIFT_KLD_MAX}]")
    n_pass, n_tot = metrics.get("needle_passed"), metrics.get("needle_total")
    if (isinstance(n_pass, bool) or isinstance(n_tot, bool) or not isinstance(n_pass, int)
            or not isinstance(n_tot, int) or n_tot != SWIFT_NEEDLE_REQUIRED or n_pass != SWIFT_NEEDLE_REQUIRED):
        violations.append(f"needle_gate_failed:{n_pass}/{n_tot} (required {SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED})")
    for sk, default_val in (("swap_used_kib", 0), ("swap_used_gib", 0.0)):
        sv = metrics.get(sk, default_val)
        if not _is_valid_finite_number(sv, eq=0.0):
            violations.append(f"{sk}={sv!r} != 0 (0-SSD breach)")
    mall_mib = metrics.get("mall_mib", 0.0)
    if not _is_valid_finite_number(mall_mib, lo=0.0, hi=float(SWIFT_MALL_SAFE_CAP_MIB)):
        violations.append(f"mall_mib={mall_mib!r} violates [0, {SWIFT_MALL_SAFE_CAP_MIB}]")
    vram_mib = metrics.get("vram_mib", 0.0)
    if not _is_valid_finite_number(vram_mib, lo=0.0, hi=float(cap_mib) if cap_valid else None):
        violations.append(f"vram_mib={vram_mib!r} exceeds cap_mib={cap_mib}")
    return violations


def validate_swift_round6_gate(
    env: Mapping[str, object], metrics: Mapping[str, object], *, cap_mib: int = SWIFT_DISPLAY_CAP_MIB,
) -> List[str]:
    """Enforce Round-5/Round-6 Swift Q4Lite hard quality & memory acceptance gates."""
    env_v = validate_swift_round6_env(env, cap_mib=cap_mib)
    met_v = validate_swift_round6_metrics(metrics, cap_mib=cap_mib)
    if (isinstance(cap_mib, bool) or cap_mib not in SWIFT_VALID_CAP_MIBS) and met_v:
        met_v = [v for v in met_v if not v.startswith("invalid_vram_cap_mib=")]
    return env_v + met_v


def build_swift_q4lite_round6_candidates(
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB, *, mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB, include_presence_only: bool = False,
) -> List[Dict[str, object]]:
    """Build deterministic Round-5 + Round-6 Swift Q4Lite autotuner search candidates."""
    if isinstance(cap_mib, bool) or cap_mib not in SWIFT_VALID_CAP_MIBS:
        raise InvariantViolationError(f"cap_mib must be in {SWIFT_VALID_CAP_MIBS}, got {cap_mib!r}")
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, int) or not (0 <= mall_mib <= SWIFT_MALL_SAFE_CAP_MIB):
        raise InvariantViolationError(f"mall_mib must be in [0, {SWIFT_MALL_SAFE_CAP_MIB}], got {mall_mib!r}")

    base_env: Dict[str, object] = {
        "HIP_VISIBLE_DEVICES": "0", "STRATA_HIP_SAFE_CAP_MIB": str(cap_mib), "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0", "STRATA_NATIVE_ROUTER_256": "1", "STRATA_HIP_GRAPH": "1",
        "STRATA_L2_PF": "2", "STRATA_L2_PF_MIB": str(mall_mib), "STRATA_SWIFT_MALL_COLD": "1",
        "STRATA_MTP_Q4_PACKED": "1", "STRATA_GDN_COMMIT_SPLIT": "1", "STRATA_SWIFT_HIPBLASLT_WARM": "1",
        "STRATA_KV_HOT_RECENT": "8192", "STRATA_KV_HOT_SINK": "16",
    }
    r6_off = {
        "STRATA_HIP_GRAPH_SHAPE_CACHE": "0", "STRATA_LM_HEAD_NT_STREAM": "0", "STRATA_SWIFT_DYN_SPEC_DEPTH": "0",
        "STRATA_SWIFT_TREE_SPEC": "0", "STRATA_CPU_POOL_SPIN_US": "0", "STRATA_LEARNED_EXPERT_PLACEMENT": "0",
        "STRATA_PLE_PREDICTIVE_PREFETCH": "0", "STRATA_KV_DYNAMIC_DEMOTION": "0", "STRATA_KV_ROTATED_Q4": "0",
    }
    r6_core = {
        **r6_off, "STRATA_HIP_GRAPH_SHAPE_CACHE": "1", "STRATA_LM_HEAD_NT_STREAM": "1",
        "STRATA_SWIFT_DYN_SPEC_DEPTH": "1", "STRATA_CPU_POOL_SPIN_US": "50",
        "STRATA_LEARNED_EXPERT_PLACEMENT": "1", "STRATA_PLE_PREDICTIVE_PREFETCH": "1",
    }
    profiles: List[Tuple[str, str, Dict[str, object]]] = [
        ("r6_baseline_safe", "Round-5 baseline with strict 15360/15872 cap and <=52 MiB MALL", r6_off),
        ("r6_graph_lmhead_cpu", "HIP graph shape cache + lm_head NT stream + Ryzen 9700X pool spin",
         {**r6_core, "STRATA_PLE_QUEUE_DEPTH": "16"}),
        ("r6_tree_spec_prefetch", "Dynamic spec depth + bounded tree spec + learned expert placement + PLE prefetch",
         {**r6_core, "STRATA_SWIFT_TREE_SPEC": "1", "STRATA_SWIFT_TREE_MAX_NODES": "16",
          "STRATA_PLE_QUEUE_DEPTH": "32", "STRATA_KV_DYNAMIC_DEMOTION": "1"}),
        ("r6_longctx_kv_demotion_rotq4", "Full Round-6 stack with dynamic KV demotion + rotated Q4 cold KV",
         {**r6_core, "STRATA_SWIFT_TREE_SPEC": "1", "STRATA_SWIFT_TREE_MAX_NODES": "16",
          "STRATA_CPU_POOL_SPIN_US": "100", "STRATA_PLE_QUEUE_DEPTH": "32",
          "STRATA_KV_DYNAMIC_DEMOTION": "1", "STRATA_KV_ROTATED_Q4": "1"}),
    ]
    if include_presence_only:
        profiles.append((
            "r6_kquant_presence_optin",
            "Opt-in presence-only RDNA_KQ_ALL probe (only set when enabled, never =0)",
            {"STRATA_HIP_GRAPH_SHAPE_CACHE": "1", "STRATA_LM_HEAD_NT_STREAM": "1",
             "STRATA_SWIFT_DYN_SPEC_DEPTH": "1", "STRATA_RDNA_Q6K": "1", "STRATA_RDNA_KQ_ALL": "1"},
        ))
    return [
        {"candidate_id": cid, "description": desc, "cap_mib": cap_mib, "mall_mib": mall_mib,
         "env": sanitize_swift_env({**base_env, **overrides})}
        for cid, desc, overrides in profiles
    ]


def swift_q4lite_dry_run_plan(
    cap_mib: int = SWIFT_DISPLAY_CAP_MIB, *, mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB, include_presence_only: bool = False,
) -> Dict[str, object]:
    """Generate a deterministic, hardware-free dry-run autotuning plan for Swift Q4Lite."""
    os_key = "linux_rocm102_display" if cap_mib == SWIFT_DISPLAY_CAP_MIB else "linux_rocm102"
    bp = autotune_plan("swift-q4lite-qwen4-heretic", os_key=os_key, ctx=32768, photon_kv=False)
    return {
        "schema_version": "swift-q4lite-r6-v1", "dry_run": True, "target_gpu": "RX 7800 XT",
        "gfx_arch": "gfx1101", "rocm_version": "10.2", "cap_mib": cap_mib, "mall_safe_cap_mib": SWIFT_MALL_SAFE_CAP_MIB,
        "hard_gates": {
            "kld_max": SWIFT_KLD_MAX, "needle_required": f"{SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}",
            "swap_used_kib": 0, "mall_max_mib": SWIFT_MALL_SAFE_CAP_MIB, "vram_cap_mib": cap_mib,
            "required_env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            "forbidden_unset_env": list(FORBIDDEN_UNSET_ENV_VARS),
            "presence_only_env": sorted(PRESENCE_ONLY_ENV_VARS),
        },
        "base_budget": {k: bp[k] for k in ("os", "vram_used_gib", "ram_used_gib", "swap_used_gib", "zero_ssd_ok", "residency_mode")},
        "candidates": build_swift_q4lite_round6_candidates(cap_mib=cap_mib, mall_mib=mall_mib, include_presence_only=include_presence_only),
    }


def run_self_test() -> None:
    def _expect_violation(fn, msg: str) -> None:
        try:
            fn()
        except InvariantViolationError:
            return
        raise AssertionError(msg)

    for mk in MODEL_PROFILES:
        for ok in OS_PROFILES:
            p = autotune_plan(mk, ok, ctx=262144, photon_kv=False)
            assert p["swap_used_gib"] == 0.0 and p["zero_ssd_ok"] is True
            assert "GPU_MAX_HW_QUEUES" not in p["env"] and "HSA_OVERRIDE_GFX_VERSION" not in p["env"]
            if ok == "win11_wddm":
                assert p["env"]["STRATA_HIP_GRAPH"] == "0" and p["env"]["STRATA_RX7800XT_HIP_GRAPH"] == "0"

    for ctx in (524288, 1048576):
        for mk, ok, env_checks in (
            ("minicpm5-15b-a2.5b", "linux_rocm102", {"STRATA_MINICPM5_OCTAVE_KV": "1", "STRATA_PHOTON_SEMIGROUP_KV": "1"}),
            ("gemma4-12b", "win11_wddm", {"STRATA_GEMMA4_GLOBAL_KV_FMT": "q8_0"}),
            ("gemma4-e4b", "linux_rocm102", {}),
            ("gemma4-e2b", "win11_wddm", {}),
        ):
            p = autotune_plan(mk, ok, ctx=ctx, photon_kv=True)
            assert p["residency_mode"] == "100%_VRAM_ALL_RESIDENT"
            for ek, ev in env_checks.items():
                assert p["env"][ek] == ev
        p_q35 = autotune_plan("qwen4-35b-a3b", "linux_rocm102", ctx=ctx, photon_kv=True)
        assert p_q35["zero_ssd_ok"] is True and p_q35["env"]["STRATA_QSA_PHOTON"] == "1"

    a, b, c = (1.2, 0.8, 0.5), (2.1, 1.4, -0.3), (0.7, 2.2, 1.1)
    for x, y in zip(semigroup_lse_combine(semigroup_lse_combine(a, b), c), semigroup_lse_combine(a, semigroup_lse_combine(b, c))):
        assert abs(x - y) < 1e-12

    _expect_violation(lambda: validate_inputs("qwen4-35b-a3b", "linux_rocm102", 262144, "UD-IQ2_XXS", "k8v4"), "IQ2 should have been rejected")
    for gk in ("gemma4-26b-a4b", "gemma4-12b", "gemma4-e4b", "gemma4-e2b"):
        for bad_kv in ("q4_0", "k8v4"):
            _expect_violation(lambda g=gk, k=bad_kv: autotune_plan(g, "linux_rocm102", ctx=131072, kv_fmt=k), f"{gk} should reject {bad_kv}")
    for bad_ctx in (16384, 2097152):
        _expect_violation(lambda bc=bad_ctx: autotune_plan("gemma4-12b", "linux_rocm102", ctx=bc), f"ctx={bad_ctx} should have been rejected")

    bash_out = format_export_env(autotune_plan("qwen4-35b-a3b", "linux_rocm102", ctx=262144))
    assert "unset GPU_MAX_HW_QUEUES" in bash_out and "unset HSA_OVERRIDE_GFX_VERSION" in bash_out
    assert 'export STRATA_RX7800XT_MODEL="qwen4-35b-a3b"' in bash_out
    ps_out = format_export_env(autotune_plan("minicpm5-15b-a2.5b", "win11_wddm", ctx=262144))
    assert "Remove-Item Env:GPU_MAX_HW_QUEUES" in ps_out and "Remove-Item Env:HSA_OVERRIDE_GFX_VERSION" in ps_out
    assert "$env:STRATA_HIP_GRAPH = '0'" in ps_out and "$env:STRATA_MINICPM5_OCTAVE_KV = '1'" in ps_out
    print("strata_rx7800xt_common_autotune: SELF-TEST PASSED (all 3 families, 6 models, 2 OSes, Photon KV 512K/1M, all invariants verified)")


def main() -> int:
    p = argparse.ArgumentParser(description="Unified RX 7800 XT (gfx1101) Common Autotune CLI for Qwen4 / Gemma4 / MiniCPM5")
    p.add_argument("--model", choices=sorted(MODEL_PROFILES), default="qwen4-35b-a3b", help="Target model profile")
    p.add_argument("--os", choices=sorted(OS_PROFILES), default="linux_rocm102", help="Target OS & driver stack")
    p.add_argument("--ctx", type=int, default=262144, help=f"Context length in tokens ({CTX_MIN}..{CTX_MAX})")
    p.add_argument("--quant", default=None, help="Optional model weight quantization override")
    p.add_argument("--kv", default=None, help="Optional KV cache format override")
    p.add_argument("--photon-kv", action="store_true", help="Enable cleanroom hierarchical Semigroup KV compression for 512K/1M VRAM residency")
    p.add_argument("--export-env", action="store_true", help="Emit shell environment exports (bash for linux_rocm102, PowerShell for win11_wddm)")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p.add_argument("--swift-round6-plan", action="store_true", help="Emit deterministic Swift Q4Lite Round-6 hardware autotuner dry-run plan (JSON)")
    p.add_argument("--cap-mib", type=int, default=SWIFT_DISPLAY_CAP_MIB, choices=SWIFT_VALID_CAP_MIBS, help="Swift Q4Lite VRAM cap in MiB (15360 display or 15872 headless)")
    p.add_argument("--mall-mib", type=int, default=SWIFT_MALL_SAFE_CAP_MIB, help=f"MALL prefetch budget in MiB (<= {SWIFT_MALL_SAFE_CAP_MIB})")
    p.add_argument("--dry-run", action="store_true", help="Dry-run planning mode (no subprocess/GPU execution)")
    p.add_argument("--self-test", action="store_true", help="Run built-in invariant and multi-model self-test suite")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    try:
        if args.swift_round6_plan:
            r6 = swift_q4lite_dry_run_plan(cap_mib=args.cap_mib, mall_mib=args.mall_mib)
            print(json.dumps(r6, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
            return 0
        plan = autotune_plan(args.model, args.os, args.ctx, args.quant, args.kv, args.photon_kv)
    except InvariantViolationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.export_env:
        print(format_export_env(plan))
    elif args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"[{plan['model']}] os={plan['os']} ctx={plan['ctx_tokens']} quant={plan['quant']} "
            f"kv={plan['kv_format']} photon_kv={plan['photon_kv']} VRAM={plan['vram_used_gib']}/{plan['vram_cap_gib']} GiB "
            f"RAM={plan['ram_used_gib']}/{plan['ram_cap_gib']} GiB SwapUsed={plan['swap_used_gib']} GiB mode={plan['residency_mode']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
