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
from typing import Any

OS_VRAM_CAPS_MIB: dict[str, int] = {
    "linux-headless": 15872,
    "linux-display": 15360,
    "win11-wddm": 14848,
}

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
    args = p.parse_args(argv)

    cfg = recommend_config(
        prompt=args.prompt,
        prompt_tokens=args.prompt_tokens,
        conversation_tokens=args.conversation_tokens,
        acceptance_rate=args.accept_rate,
        os_profile=args.os_profile,
        probe_hardware=args.probe_gpu,
    )
    if args.format == "json":
        sys.stdout.write(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(render_markdown(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
