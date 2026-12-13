#!/usr/bin/env python3
"""Strata Zero-Config Auto-Tuner ("おまかせ / Auto" Inference Engine Advisor).

Automatically computes optimal, 0-SSD-safe inference parameters so everyday users
never need to tune low-level sampling or runtime knobs manually:
  1. Content-Adaptive Temperature (code/math, QA, translation, reasoning, creative, chat)
  2. Dynamic Context Size Auto-Growth (8K -> 32K -> 64K -> 96K -> 192K -> 256K, capped by OS VRAM)
  3. Prompt-Length-Adaptive Batch / Micro-Batch Size (n_batch, n_ubatch)
  4. Acceptance-Rate-Adaptive Drafter n (MTP / speculative draft_n = 0..6 from EWMA alpha)
  5. Content-Adaptive Min-P / Top-P / Repeat-Penalty (zero-jargon sampling presets)

Strictly preserves Strata's Dual-OS VRAM caps (15872 Linux headless / 15360 Linux display /
14848 Win11 WDDM) and hard invariants (0-SSD, STRATA_HC_Q8=0, STRATA_KV_FP8=0).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

OS_VRAM_CAPS_MIB: dict[str, int] = {
    "linux-headless": 15872,
    "linux-display": 15360,
    "win11-wddm": 14848,
}

SWIFT_DISPLAY_CAP_MIB = 15360
SWIFT_HEADLESS_CAP_MIB = 15872
SWIFT_VALID_OS_PROFILES = ("linux-display", "linux-headless")
SWIFT_MALL_SAFE_CAP_MIB = 52
SWIFT_KLD_MAX = 0.006
SWIFT_NEEDLE_REQUIRED = 3

PRESENCE_ONLY_ENV_FLAGS = frozenset({
    "STRATA_RDNA_KQ_ALL",
    "STRATA_KV_MAIN_OFF",
    "STRATA_MOE_DECOUPLED_K1",
    "STRATA_MOE_DECOUPLED_K2",
})
FORBIDDEN_UNSET_ENV_FLAGS = frozenset({
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "STRATA_DRIVE_TEMP",
})

CONTEXT_TIERS = (8192, 32768, 65536, 98304, 196608, 262144)
MAX_CONTEXT_BY_OS: dict[str, int] = {
    "linux-headless": 262144,
    "linux-display": 196608,
    "win11-wddm": 196608,
}

TASK_SAMPLING_PROFILES: dict[str, dict[str, Any]] = {
    "code_math": {
        "temperature": 0.15,
        "min_p": 0.05,
        "top_p": 0.90,
        "repeat_penalty": 1.02,
        "reason": "Low temperature & tight min_p prevent syntax/arithmetic drift.",
    },
    "translation": {
        "temperature": 0.25,
        "min_p": 0.06,
        "top_p": 0.92,
        "repeat_penalty": 1.04,
        "reason": "Faithful phrasing with mild fluency diversity.",
    },
    "factual_qa": {
        "temperature": 0.30,
        "min_p": 0.06,
        "top_p": 0.90,
        "repeat_penalty": 1.03,
        "reason": "Grounded factual recall with minimal hallucination.",
    },
    "reasoning_analysis": {
        "temperature": 0.55,
        "min_p": 0.06,
        "top_p": 0.93,
        "repeat_penalty": 1.04,
        "reason": "Balanced exploration for multi-step analysis.",
    },
    "creative_roleplay": {
        "temperature": 0.85,
        "min_p": 0.08,
        "top_p": 0.95,
        "repeat_penalty": 1.08,
        "reason": "Expressive vocabulary with stronger anti-repetition guard.",
    },
    "general_chat": {
        "temperature": 0.65,
        "min_p": 0.06,
        "top_p": 0.92,
        "repeat_penalty": 1.05,
        "reason": "Natural Japanese/English conversational balance.",
    },
}

_CODE_MATH_RE = re.compile(
    r"(```|def\s+\w+|class\s+\w+|SELECT\s+|#include|import\s+\w+|function\s*\(|"
    r"コード|バグ|リファクタ|実装|数式|証明|計算|SQL|Python|C\+\+|Rust|TypeScript|HIP)",
    re.IGNORECASE,
)
_TRANSLATION_RE = re.compile(r"(翻訳|英訳|和訳|日本語にして|translate\s+to|in\s+english|in\s+japanese)", re.IGNORECASE)
_CREATIVE_RE = re.compile(r"(小説|物語|ストーリー|詩|ロールプレイ|キャラ|脚本|ブレインストーミング|story|poem|creative|roleplay)", re.IGNORECASE)
_REASONING_RE = re.compile(r"(比較|設計|アーキテクチャ|分析|なぜ|理由|トレードオフ|最適化|compare|design|analyze|trade-off)", re.IGNORECASE)
_FACTUAL_RE = re.compile(r"(とは何|意味|定義|いつ|誰|どこ|手順|コマンド|what\s+is|who\s+is|when\s+did|how\s+to)", re.IGNORECASE)


def _run_probe_cmd(cmd: list[str], timeout_s: float = 5.0) -> str | None:
    """Run a read-only GPU probe command with timeout and UTF-8 decoding."""
    if not cmd or shutil.which(cmd[0]) is None:
        return None
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def probe_gpu_devices(timeout_s: float = 5.0) -> dict[str, Any]:
    """Probe AMD ROCm and optional NVIDIA CUDA GPUs safely for heterogeneous coexistence."""
    rocm_devices: list[dict[str, Any]] = []
    cuda_devices: list[dict[str, Any]] = []

    # 1. AMD ROCm probe: prefer rocm-smi JSON, fall back to Linux DRM sysfs
    rocm_out = _run_probe_cmd(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"], timeout_s=timeout_s)
    if rocm_out:
        try:
            payload = json.loads(rocm_out)
            if isinstance(payload, dict):
                for card_key, info in sorted(payload.items()):
                    if not isinstance(info, dict):
                        continue
                    name = (
                        info.get("Card Series")
                        or info.get("Card Model")
                        or info.get("Product Name")
                        or card_key
                    )
                    total_bytes = info.get("VRAM Total Memory (B)")
                    vram_mib: int | None = None
                    if total_bytes is not None:
                        try:
                            vram_mib = int(int(str(total_bytes).strip()) // (1024 * 1024))
                        except ValueError:
                            vram_mib = None
                    rocm_devices.append({"id": card_key, "backend": "rocm", "name": str(name), "vram_mib": vram_mib})
        except json.JSONDecodeError:
            pass

    if not rocm_devices:
        amd_out = _run_probe_cmd(["amd-smi", "static", "--asic", "--vram", "--json"], timeout_s=timeout_s)
        if amd_out:
            try:
                payload = json.loads(amd_out)
                gpu_list = payload.get("gpu_data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else None)
                if isinstance(gpu_list, list):
                    for idx, item in enumerate(gpu_list):
                        if not isinstance(item, dict):
                            continue
                        asic = item.get("asic") if isinstance(item.get("asic"), dict) else {}
                        vram = item.get("vram") if isinstance(item.get("vram"), dict) else {}
                        name = asic.get("market_name") or asic.get("asic_name") or f"AMD GPU ({idx})"
                        vram_mib: int | None = None
                        raw_size = vram.get("size")
                        if isinstance(raw_size, dict):
                            raw_val = raw_size.get("value")
                            unit = str(raw_size.get("unit") or "").upper()
                            try:
                                num = float(raw_val)
                                if math.isfinite(num) and num >= 0:
                                    vram_mib = int(num // (1024 * 1024)) if unit == "B" else (int(num * 1024) if unit in ("GB", "GIB") else int(num))
                            except (TypeError, ValueError):
                                vram_mib = None
                        gpu_id = item.get("gpu", idx)
                        rocm_devices.append({"id": f"card{gpu_id}", "backend": "rocm", "name": str(name), "vram_mib": vram_mib})
            except json.JSONDecodeError:
                pass

    if not rocm_devices and sys.platform.startswith("linux"):
        drm_root = Path("/sys/class/drm")
        if drm_root.is_dir():
            for card in sorted(drm_root.glob("card[0-9]*")):
                if not re.fullmatch(r"card\d+", card.name):
                    continue
                dev_dir = card / "device"
                vendor_file = dev_dir / "vendor"
                vram_file = dev_dir / "mem_info_vram_total"
                try:
                    if not vendor_file.is_file() or vendor_file.read_text(encoding="utf-8").strip().lower() != "0x1002":
                        continue
                    vram_mib = None
                    if vram_file.is_file():
                        vram_mib = int(vram_file.read_text(encoding="utf-8").strip()) // (1024 * 1024)
                    rocm_devices.append({"id": card.name, "backend": "rocm", "name": f"AMD GPU ({card.name})", "vram_mib": vram_mib})
                except (OSError, ValueError):
                    continue

    # 2. Optional NVIDIA CUDA coexistence probe (e.g. RTX 3060 sm_86 alongside RX 7800 XT)
    cuda_out = _run_probe_cmd(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
        timeout_s=timeout_s,
    )
    if cuda_out:
        for line in cuda_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                vram_mib = int(float(parts[2]))
            except ValueError:
                vram_mib = None
            cuda_devices.append({"id": f"cuda:{parts[0]}", "backend": "cuda", "name": parts[1], "vram_mib": vram_mib})

    return {
        "rocm_devices": rocm_devices,
        "cuda_devices": cuda_devices,
        "coexistence": bool(rocm_devices and cuda_devices),
    }


def classify_prompt_intent(prompt: str) -> str:
    text = (prompt or "").strip()
    if not text:
        return "general_chat"
    if _CODE_MATH_RE.search(text):
        return "code_math"
    if _TRANSLATION_RE.search(text):
        return "translation"
    if _CREATIVE_RE.search(text):
        return "creative_roleplay"
    if _REASONING_RE.search(text):
        return "reasoning_analysis"
    if _FACTUAL_RE.search(text):
        return "factual_qa"
    return "general_chat"


def select_context_size(
    conversation_tokens: int,
    expected_output_tokens: int = 1024,
    os_profile: str = "linux-headless",
    headroom_ratio: float = 0.75,
) -> dict[str, Any]:
    """Automatically grow context window in 0-SSD-safe tiers as conversation lengthens."""
    if not isinstance(headroom_ratio, (int, float)) or isinstance(headroom_ratio, bool) or not math.isfinite(headroom_ratio) or not (0.0 < headroom_ratio <= 1.0):
        raise ValueError(f"headroom_ratio must be finite and in (0, 1], got {headroom_ratio!r}")
    max_ctx = MAX_CONTEXT_BY_OS.get(os_profile, 196608)
    required = max(max(int(conversation_tokens), 0) + max(int(expected_output_tokens), 0), 1)
    chosen = max_ctx
    for tier in CONTEXT_TIERS:
        if tier > max_ctx:
            break
        if required <= int(tier * headroom_ratio):
            chosen = tier
            break
    return {
        "n_ctx": chosen,
        "max_ctx_for_os": max_ctx,
        "required_tokens": required,
        "auto_expanded": chosen > CONTEXT_TIERS[0],
        "zero_ssd_safe": chosen <= max_ctx,
    }


def select_batch_sizes(prompt_tokens: int) -> dict[str, int]:
    """Scale n_batch & n_ubatch with prompt length for RX 7800 XT 64 MiB MALL efficiency."""
    pt = max(int(prompt_tokens), 1)
    if pt <= 512:
        return {"n_batch": 512, "n_ubatch": 256}
    if pt <= 4096:
        return {"n_batch": 1024, "n_ubatch": 512}
    if pt <= 16384:
        return {"n_batch": 2048, "n_ubatch": 512}
    return {"n_batch": 4096, "n_ubatch": 1024}


def select_drafter_n(acceptance_rate: float | None, current_n: int = 3) -> dict[str, Any]:
    """Dynamically adjust speculative/MTP draft length n (0..6) from EWMA acceptance rate."""
    if acceptance_rate is None:
        return {"draft_n": max(1, min(int(current_n), 4)), "enabled": True, "mode": "cold-start-default"}
    val = float(acceptance_rate)
    if not math.isfinite(val):
        return {"draft_n": max(1, min(int(current_n), 4)), "enabled": True, "mode": "cold-start-default"}
    alpha = max(0.0, min(1.0, val))
    if alpha < 0.25:
        return {"draft_n": 0, "enabled": False, "mode": "auto-paused-low-accept"}
    if alpha < 0.45:
        return {"draft_n": 1, "enabled": True, "mode": "conservative"}
    if alpha < 0.62:
        return {"draft_n": 2, "enabled": True, "mode": "balanced"}
    if alpha < 0.76:
        return {"draft_n": 3, "enabled": True, "mode": "standard-mtp"}
    if alpha < 0.86:
        return {"draft_n": 4, "enabled": True, "mode": "fast"}
    if alpha < 0.93:
        return {"draft_n": 5, "enabled": True, "mode": "high-accept"}
    return {"draft_n": 6, "enabled": True, "mode": "max-burst"}


def recommend_config(
    prompt: str,
    prompt_tokens: int,
    conversation_tokens: int,
    acceptance_rate: float | None = None,
    os_profile: str = "linux-headless",
    probe_hardware: bool = False,
) -> dict[str, Any]:
    if os_profile not in OS_VRAM_CAPS_MIB:
        raise ValueError(f"Unsupported os_profile: {os_profile}")
    intent = classify_prompt_intent(prompt)
    sampling = TASK_SAMPLING_PROFILES[intent]
    ctx = select_context_size(conversation_tokens=max(conversation_tokens, prompt_tokens), os_profile=os_profile)
    batch = select_batch_sizes(prompt_tokens=prompt_tokens)
    drafter = select_drafter_n(acceptance_rate=acceptance_rate)

    cfg: dict[str, Any] = {
        "os_profile": os_profile,
        "vram_cap_mib": OS_VRAM_CAPS_MIB[os_profile],
        "invariants": {"zero_ssd": True, "STRATA_HC_Q8": 0, "STRATA_KV_FP8": 0},
        "detected_intent": intent,
        "sampling": {
            "temperature": sampling["temperature"],
            "min_p": sampling["min_p"],
            "top_p": sampling["top_p"],
            "repeat_penalty": sampling["repeat_penalty"],
            "reason": sampling["reason"],
        },
        "context": ctx,
        "batch": batch,
        "drafter": drafter,
    }
    if probe_hardware:
        cfg["hardware"] = probe_gpu_devices()
    return cfg



def sanitize_env_flags(env: Mapping[str, Any]) -> dict[str, str]:
    """Strip forbidden unset flags, omit disabled presence-only flags (zero '=0' pollution), enforce HC_Q8=0/KV_FP8=0."""
    cleaned: dict[str, str] = {}
    for k in sorted(env.keys()):
        v = env[k]
        if k in FORBIDDEN_UNSET_ENV_FLAGS or v is None:
            continue
        sv = str(v).strip()
        if k in PRESENCE_ONLY_ENV_FLAGS:
            if sv.lower() in ("", "0", "false", "off"):
                continue
            cleaned[k] = "1"
            continue
        cleaned[k] = sv
    cleaned["STRATA_HC_Q8"] = "0"
    cleaned["STRATA_KV_FP8"] = "0"
    return cleaned


def build_swift_q4lite_env(
    os_profile: str = "linux-display",
    *,
    acceptance_rate: float | None = None,
    context_tokens: int = 32768,
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    enable_tree_spec: bool = False,
    enable_rotated_kv_q4: bool = False,
) -> dict[str, str]:
    """Build Round-5 + Round-6 dynamic env switch map for Swift Q4Lite on RX 7800 XT."""
    if os_profile not in SWIFT_VALID_OS_PROFILES:
        raise ValueError(f"Swift Q4Lite requires os_profile in {SWIFT_VALID_OS_PROFILES}, got {os_profile!r}")
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, int) or not (0 <= mall_mib <= SWIFT_MALL_SAFE_CAP_MIB):
        raise ValueError(f"mall_mib must be an int in [0, {SWIFT_MALL_SAFE_CAP_MIB}], got {mall_mib!r}")
    cap_mib = OS_VRAM_CAPS_MIB[os_profile]
    drafter = select_drafter_n(acceptance_rate=acceptance_rate)
    dyn_kv_demotion = "1" if int(context_tokens) >= 16384 else "0"
    raw_env: dict[str, Any] = {
        "HIP_VISIBLE_DEVICES": "0",
        "STRATA_HIP_SAFE_CAP_MIB": str(cap_mib),
        "STRATA_HC_Q8": "0",
        "STRATA_KV_FP8": "0",
        "STRATA_NATIVE_ROUTER_256": "1",
        "STRATA_HIP_GRAPH": "1",
        "STRATA_L2_PF": "2",
        "STRATA_L2_PF_MIB": str(mall_mib),
        "STRATA_SWIFT_MALL_COLD": "1",
        "STRATA_MTP_Q4_PACKED": "1",
        "STRATA_SWIFT_HIP_GRAPH_SHAPE_CACHE": "1",
        "STRATA_SWIFT_LM_HEAD_NT_STREAM": "1",
        "STRATA_SWIFT_DYNAMIC_SPEC_DEPTH": "1" if drafter["enabled"] else "0",
        "STRATA_SWIFT_SPEC_DEPTH_MAX": str(drafter["draft_n"]),
        "STRATA_SWIFT_TREE_SPEC": "1" if (enable_tree_spec and drafter["enabled"]) else "0",
        "STRATA_SWIFT_RYZEN9700X_POOL_SPIN": "1",
        "STRATA_SWIFT_LEARNED_EXPERT_PLACEMENT": "1",
        "STRATA_SWIFT_PLE_PREDICTIVE_PREFETCH": "1",
        "STRATA_SWIFT_DYNAMIC_KV_DEMOTION": dyn_kv_demotion,
        "STRATA_SWIFT_KV_ROTATED_Q4": "1" if enable_rotated_kv_q4 else "0",
        "STRATA_KV_HOT_RECENT": "8192",
        "STRATA_KV_HOT_SINK": "16",
    }
    return sanitize_env_flags(raw_env)


def validate_swift_q4lite_gates(
    env: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    os_profile: str = "linux-display",
) -> list[str]:
    """Validate Swift Q4Lite Round-6 hard quality, memory, MALL, and env invariants."""
    violations: list[str] = []
    if os_profile not in SWIFT_VALID_OS_PROFILES:
        violations.append(f"invalid_os_profile={os_profile!r}")
        cap_mib = SWIFT_DISPLAY_CAP_MIB
    else:
        cap_mib = OS_VRAM_CAPS_MIB[os_profile]

    for forbidden in sorted(FORBIDDEN_UNSET_ENV_FLAGS):
        val = env.get(forbidden)
        if val is not None and str(val).strip() != "":
            violations.append(f"forbidden_env_set:{forbidden}={val!r}")

    if str(env.get("STRATA_HC_Q8", "0")).strip() != "0":
        violations.append(f"STRATA_HC_Q8={env.get('STRATA_HC_Q8')!r} must be '0'")
    if str(env.get("STRATA_KV_FP8", "0")).strip() != "0":
        violations.append(f"STRATA_KV_FP8={env.get('STRATA_KV_FP8')!r} must be '0'")

    if "STRATA_HIP_SAFE_CAP_MIB" in env:
        try:
            env_cap = int(str(env["STRATA_HIP_SAFE_CAP_MIB"]))
            if env_cap > cap_mib or env_cap not in (SWIFT_DISPLAY_CAP_MIB, SWIFT_HEADLESS_CAP_MIB):
                violations.append(f"STRATA_HIP_SAFE_CAP_MIB={env_cap} violates cap {cap_mib}")
        except ValueError:
            violations.append(f"invalid_STRATA_HIP_SAFE_CAP_MIB={env['STRATA_HIP_SAFE_CAP_MIB']!r}")

    for po_flag in sorted(PRESENCE_ONLY_ENV_FLAGS):
        if po_flag in env:
            raw = env[po_flag]
            if raw is None or str(raw).strip().lower() in ("", "0", "false", "off"):
                violations.append(f"presence_only_zero_pollution:{po_flag}={raw!r}")

    if "STRATA_L2_PF_MIB" in env:
        try:
            pf_mib = int(str(env["STRATA_L2_PF_MIB"]))
            if pf_mib < 0 or pf_mib > SWIFT_MALL_SAFE_CAP_MIB:
                violations.append(f"STRATA_L2_PF_MIB={pf_mib} > {SWIFT_MALL_SAFE_CAP_MIB}")
        except ValueError:
            violations.append(f"invalid_STRATA_L2_PF_MIB={env['STRATA_L2_PF_MIB']!r}")

    for key, val in sorted(metrics.items()):
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            violations.append(f"non_finite_metric:{key}={val!r}")

    kld = metrics.get("kld")
    if isinstance(kld, bool) or not isinstance(kld, (int, float)) or not math.isfinite(float(kld)) or not (0.0 <= float(kld) <= SWIFT_KLD_MAX):
        violations.append(f"kld={kld!r} violates [0.0, {SWIFT_KLD_MAX}]")

    n_pass = metrics.get("needle_passed")
    n_tot = metrics.get("needle_total")
    if (
        isinstance(n_pass, bool) or isinstance(n_tot, bool)
        or not isinstance(n_pass, int) or not isinstance(n_tot, int)
        or n_pass != SWIFT_NEEDLE_REQUIRED or n_tot != SWIFT_NEEDLE_REQUIRED
    ):
        violations.append(f"needle={n_pass}/{n_tot} != {SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}")

    swap_kib = metrics.get("swap_used_kib", 0)
    if isinstance(swap_kib, bool) or not isinstance(swap_kib, (int, float)) or not math.isfinite(float(swap_kib)) or float(swap_kib) != 0.0:
        violations.append(f"swap_used_kib={swap_kib!r} != 0")

    mall_mib = metrics.get("mall_mib", 0.0)
    if isinstance(mall_mib, bool) or not isinstance(mall_mib, (int, float)) or not math.isfinite(float(mall_mib)) or not (0.0 <= float(mall_mib) <= SWIFT_MALL_SAFE_CAP_MIB):
        violations.append(f"mall_mib={mall_mib!r} exceeds {SWIFT_MALL_SAFE_CAP_MIB}")

    vram_mib = metrics.get("vram_mib", 0.0)
    if isinstance(vram_mib, bool) or not isinstance(vram_mib, (int, float)) or not math.isfinite(float(vram_mib)) or float(vram_mib) < 0.0 or float(vram_mib) > float(cap_mib):
        violations.append(f"vram_mib={vram_mib!r} exceeds cap_mib={cap_mib}")

    return violations


def recommend_swift_q4lite_plan(
    prompt: str = "",
    prompt_tokens: int = 256,
    conversation_tokens: int = 256,
    acceptance_rate: float | None = None,
    os_profile: str = "linux-display",
    mall_mib: int = SWIFT_MALL_SAFE_CAP_MIB,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Deterministic Swift Q4Lite Round-6 dry-run recommendation & search plan."""
    if os_profile not in SWIFT_VALID_OS_PROFILES:
        raise ValueError(f"Swift Q4Lite requires os_profile in {SWIFT_VALID_OS_PROFILES}, got {os_profile!r}")
    base = recommend_config(
        prompt=prompt,
        prompt_tokens=prompt_tokens,
        conversation_tokens=conversation_tokens,
        acceptance_rate=acceptance_rate,
        os_profile=os_profile,
        probe_hardware=False,
    )
    ctx_tokens = int(base["context"]["n_ctx"])
    recommended_env = build_swift_q4lite_env(
        os_profile=os_profile,
        acceptance_rate=acceptance_rate,
        context_tokens=ctx_tokens,
        mall_mib=mall_mib,
        enable_tree_spec=bool(base["drafter"]["draft_n"] >= 3),
        enable_rotated_kv_q4=bool(ctx_tokens >= 65536),
    )
    return {
        **base,
        "profile": "swift_q4lite_round6",
        "dry_run": bool(dry_run),
        "mall_safe_cap_mib": SWIFT_MALL_SAFE_CAP_MIB,
        "mall_mib": mall_mib,
        "gates": {
            "kld_max": SWIFT_KLD_MAX,
            "needle_required": f"{SWIFT_NEEDLE_REQUIRED}/{SWIFT_NEEDLE_REQUIRED}",
            "swap_used_kib": 0,
            "mall_max_mib": SWIFT_MALL_SAFE_CAP_MIB,
            "vram_cap_mib": OS_VRAM_CAPS_MIB[os_profile],
            "forbidden_unset_env": sorted(FORBIDDEN_UNSET_ENV_FLAGS),
            "presence_only_env": sorted(PRESENCE_ONLY_ENV_FLAGS),
        },
        "env": recommended_env,
    }

def render_markdown(cfg: dict[str, Any]) -> str:
    s = cfg["sampling"]
    c = cfg["context"]
    b = cfg["batch"]
    d = cfg["drafter"]
    lines = [
        f"# Strata Zero-Config Auto-Tuner Recommendation (`{cfg['os_profile']}` / `{cfg['vram_cap_mib']} MiB`)",
        "",
        f"- **Detected Intent**: `{cfg['detected_intent']}` — {s['reason']}",
        f"- **Sampling (Auto)**: `temperature={s['temperature']}`, `min_p={s['min_p']}`, `top_p={s['top_p']}`, `repeat_penalty={s['repeat_penalty']}`",
        f"- **Context Size (Auto-Grow)**: `n_ctx={c['n_ctx']}` (max safe for OS: `{c['max_ctx_for_os']}`, `0-SSD={c['zero_ssd_safe']}`)",
        f"- **Batch Size (Auto)**: `n_batch={b['n_batch']}`, `n_ubatch={b['n_ubatch']}`",
        f"- **Drafter n (Auto)**: `draft_n={d['draft_n']}` (`enabled={d['enabled']}`, mode=`{d['mode']}`)",
    ]
    hw = cfg.get("hardware")
    if isinstance(hw, dict):
        rocm_n = len(hw.get("rocm_devices", []))
        cuda_n = len(hw.get("cuda_devices", []))
        lines.append(f"- **Detected GPUs**: `ROCm={rocm_n}`, `CUDA={cuda_n}`, `coexistence={hw.get('coexistence', False)}`")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Strata Zero-Config Auto-Tuner (5-pillar automatic inference tuning).")
    p.add_argument("--prompt", default="", help="Current user prompt text for intent classification")
    p.add_argument("--prompt-tokens", type=int, default=256, help="Current prompt token count")
    p.add_argument("--conversation-tokens", type=int, default=256, help="Total conversation tokens so far")
    p.add_argument("--accept-rate", type=float, default=None, help="EWMA speculative/MTP acceptance rate (0.0-1.0)")
    p.add_argument("--os-profile", choices=tuple(OS_VRAM_CAPS_MIB.keys()), default="linux-headless")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p.add_argument("--probe-gpu", action="store_true", help="Probe local ROCm and optional CUDA GPU devices")
    p.add_argument("--swift-q4lite", action="store_true", help="Emit Swift Q4Lite Round-6 autotuner plan")
    p.add_argument("--mall-mib", type=int, default=SWIFT_MALL_SAFE_CAP_MIB, help=f"MALL budget MiB (<= {SWIFT_MALL_SAFE_CAP_MIB})")
    p.add_argument("--dry-run", action="store_true", help="Dry-run planning mode without hardware probing")
    args = p.parse_args(argv)

    if args.swift_q4lite:
        os_prof = args.os_profile if args.os_profile in SWIFT_VALID_OS_PROFILES else "linux-display"
        cfg = recommend_swift_q4lite_plan(
            prompt=args.prompt,
            prompt_tokens=args.prompt_tokens,
            conversation_tokens=args.conversation_tokens,
            acceptance_rate=args.accept_rate,
            os_profile=os_prof,
            mall_mib=args.mall_mib,
            dry_run=True if args.dry_run else True,
        )
    else:
        cfg = recommend_config(
            prompt=args.prompt,
            prompt_tokens=args.prompt_tokens,
            conversation_tokens=args.conversation_tokens,
            acceptance_rate=args.accept_rate,
            os_profile=args.os_profile,
            probe_hardware=(False if args.dry_run else args.probe_gpu),
        )
    if args.format == "json":
        sys.stdout.write(json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        sys.stdout.write(render_markdown(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
