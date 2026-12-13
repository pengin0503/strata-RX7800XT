#!/usr/bin/env python3
"""
Qwen4-35B-A3B (Balanced.strata + JA Head + Dynamic Loop) & Gemma 4 (26B-A4B / 12B)
Sampling Presets, JA-Head Guard, Per-Request Loop Router & Coding Agent Config Generator.

Grounded in Wave 11 verified findings (2026-12-05):
  - mattyatea output-head-ja.gguf (28,428 zeroed rows -> 0/24 Zh/Hangul leakage, exact ΔKLD=0.0000)
    requires top_k <= 40 (rec 20) OR min_p >= 0.01 (rec 0.05).
  - Jason Titus sliderforthewin/Looped-Qwen4-35B-A3B (ckpt_best_alesha_v3.safetensors, 104.6 MB)
    gives +5.71 pp macro avg (75.37% -> 81.08%) and +18.33 pp LiveCodeBench v6 at T=3, with
    zero-restart per-request "loop_passes": 1 vs 2/3 toggling in Strata server.py.
  - PLaMo 3 Translate 2B CPU-only (-ngl 0 -t 8): raw PFML3 on /v1/completions with
    stop=["<|plamo:tag|>", "<|plamo:bos|>"] and temp=0, top_p=1.0, min_p=0.0, top_k=0
    (avoids 107,520-vocab CPU sort penalty: 100 vs 68 tok/s).
  - OpenCode id_slot pinning (slot 0 main, slot 1 subagents) preserves Qwen4 DeltaNet / Gemma 4 SWA KV cache.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class SamplingPreset:
    name: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repeat_penalty: float
    extra_body: Dict[str, Any]
    notes: str


PRESETS: Dict[str, SamplingPreset] = {
    "qwen4_thinking": SamplingPreset(
        name="qwen4_thinking",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": True}},
        notes="Official Qwen4 thinking default (low/high/xhigh).",
    ),
    "qwen4_non_thinking": SamplingPreset(
        name="qwen4_non_thinking",
        temperature=0.7,
        top_p=0.80,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repeat_penalty=1.0,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "off", "preserve_thinking": False}},
        notes="Official Qwen4 non-thinking default.",
    ),
    "qwen4_ja_nozhleak": SamplingPreset(
        name="qwen4_ja_nozhleak",
        temperature=0.7,
        top_p=0.80,
        top_k=20,
        min_p=0.05,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": True}},
        notes="mattyatea zeroed output-head-ja.gguf safe profile (top_k<=40, min_p>=0.01, low presence_penalty).",
    ),
    "gemma4_official": SamplingPreset(
        name="gemma4_official",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        min_p=0.0,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="Google DeepMind standardized Gemma 4 baseline (26B-A4B & 12B Unified).",
    ),
    "gemma4_ja_chat": SamplingPreset(
        name="gemma4_ja_chat",
        temperature=0.7,
        top_p=0.95,
        top_k=64,
        min_p=0.01,
        presence_penalty=0.0,
        repeat_penalty=1.05,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        notes="Gemma 4 QAT Japanese chat profile; strip prior thoughts except on tool-call turns.",
    ),
    "plamo3_translate_cpu": SamplingPreset(
        name="plamo3_translate_cpu",
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        extra_body={
            "cache_prompt": True,
            "id_slot": 0,
            "stop": ["<|plamo:tag|>", "<|plamo:bos|>"],
        },
        notes="PFN benchmark-verified greedy CPU profile (disables 107,520-vocab sort overhead).",
    ),
}


def validate_ja_head_sampler(top_k: int, min_p: float, temperature: float) -> List[str]:
    """Validate sampler invariants for mattyatea zeroed output-head-ja.gguf (28,428 zeroed rows)."""
    warnings: List[str] = []
    min_p_ok = math.isfinite(min_p) and (0.01 <= min_p <= 1.0)
    if top_k < 0:
        warnings.append(f"CRITICAL: top_k must be >= 0, got {top_k}.")
    if not math.isfinite(min_p) or min_p < 0.0 or min_p > 1.0:
        warnings.append(f"CRITICAL: min_p must be finite and in [0.0, 1.0], got {min_p}.")
    if not ((0 < top_k <= 40) or min_p_ok):
        warnings.append(
            "CRITICAL: Zeroed JA head requires (0 < top_k <= 40) OR (min_p >= 0.01) "
            "so 28,428 zeroed rows do not soak softmax probability mass."
        )
    if not math.isfinite(temperature) or temperature < 0.0:
        warnings.append(f"CRITICAL: temperature must be finite and >= 0.0, got {temperature}.")
    elif temperature >= 1.0:
        warnings.append(
            "ADVISORY: temperature >= 1.0 can increase rare JIS-overlapping Chinese phrasing; "
            "0.7 is recommended for Japanese prose."
        )
    return warnings


def estimate_ja_head_vram_mib(quant: str = "Q8_0", vocab_size: int = 248320, hidden_dim: int = 2048) -> float:
    """Estimate Qwen4-35B-A3B output-head-ja.gguf size in MiB for Q6_K vs Q8_0."""
    if vocab_size <= 0 or hidden_dim <= 0:
        raise ValueError(f"vocab_size and hidden_dim must be > 0, got ({vocab_size}, {hidden_dim})")
    n_elems = vocab_size * hidden_dim
    bpw_map = {"Q6_K": 6.5625, "Q8_0": 8.5, "BF16": 16.0}
    if quant not in bpw_map:
        raise ValueError(f"Unsupported quant: {quant}")
    return round((n_elems * bpw_map[quant]) / 8.0 / (1024.0 * 1024.0), 1)


def select_loop_passes(
    task_kind: str,
    reasoning_effort: str = "high",
    use_alesha_v3: bool = True,
) -> Dict[str, Any]:
    """
    Zero-restart per-request Loop routing for Strata server.py:
      - reasoning_effort='off' or fast chat -> loop_passes=1 (stock speed, byte-identical)
      - coding / math / debugging with Titus alesha-v3 -> loop_passes=3 (+5.71 pp macro, +18.33 pp LCB v6)
      - general reasoning with alesha-v3 -> loop_passes=2
    """
    if reasoning_effort == "off" or task_kind in {"chat", "quick_edit", "translate"}:
        return {"loop_passes": 1, "loop_direct_t1": True, "adapter": "bypass"}
    if not use_alesha_v3:
        return {"loop_passes": 1, "loop_direct_t1": True, "adapter": "official_loop_bypassed_flat_quality"}
    if task_kind in {"hard_code", "math", "architecture", "debug"} or reasoning_effort == "xhigh":
        return {
            "loop_passes": 3,
            "loop_direct_t1": True,
            "adapter": "sliderforthewin/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors",
        }
    return {
        "loop_passes": 2,
        "loop_direct_t1": True,
        "adapter": "sliderforthewin/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors",
    }


def generate_opencode_config(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "qwen4-35b-a3b-balanced-ja",
) -> Dict[str, Any]:
    """Generate opencode.json isolating main session (id_slot=0) from subagents (id_slot=1)."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "local-strata": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": base_url, "apiKey": "local"},
                "models": {
                    f"{model_id}-main": {
                        "name": f"{model_id} (Main Slot 0)",
                        "tool_call": True,
                        "reasoning": True,
                        "options": {"id_slot": 0},
                    },
                    f"{model_id}-subagent": {
                        "name": f"{model_id} (Subagent Slot 1)",
                        "tool_call": True,
                        "reasoning": True,
                        "options": {"id_slot": 1},
                    },
                },
            }
        },
        "model": f"local-strata/{model_id}-main",
        "small_model": f"local-strata/{model_id}-subagent",
    }


def run_self_test() -> None:
    # 1. JA head sampler guard
    assert validate_ja_head_sampler(top_k=20, min_p=0.05, temperature=0.7) == []
    bad = validate_ja_head_sampler(top_k=0, min_p=0.0, temperature=1.0)
    assert len(bad) == 2 and "CRITICAL" in bad[0]

    # 2. Q6_K vs Q8_0 JA head size check
    q6 = estimate_ja_head_vram_mib("Q6_K")
    q8 = estimate_ja_head_vram_mib("Q8_0")
    assert 390.0 <= q6 <= 425.0, f"Unexpected Q6_K size: {q6}"
    assert 500.0 <= q8 <= 550.0, f"Unexpected Q8_0 size: {q8}"

    # 3. Dynamic Loop router
    assert select_loop_passes("chat", "high")["loop_passes"] == 1
    assert select_loop_passes("hard_code", "high")["loop_passes"] == 3
    assert select_loop_passes("general", "high")["loop_passes"] == 2
    assert select_loop_passes("hard_code", "off")["loop_passes"] == 1

    # 4. PLaMo 3 CPU greedy preset
    p3 = PRESETS["plamo3_translate_cpu"]
    assert p3.temperature == 0.0 and p3.top_p == 1.0 and p3.min_p == 0.0 and p3.top_k == 0
    assert "<|plamo:tag|>" in p3.extra_body["stop"]

    # 5. OpenCode id_slot isolation
    oc = generate_opencode_config()
    models = oc["provider"]["local-strata"]["models"]
    assert models["qwen4-35b-a3b-balanced-ja-main"]["options"]["id_slot"] == 0
    assert models["qwen4-35b-a3b-balanced-ja-subagent"]["options"]["id_slot"] == 1

    print("qwen4_ja_head_and_loop_config.py: SELF-TEST PASSED")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Wave 11 Qwen4 JA-Head, Loop & Agent Config Tool")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Print a sampling preset as JSON")
    parser.add_argument("--opencode", action="store_true", help="Print OpenCode id_slot-isolated config JSON")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.preset:
        print(json.dumps(asdict(PRESETS[args.preset]), indent=2, ensure_ascii=False))
        return
    if args.opencode:
        print(json.dumps(generate_opencode_config(), indent=2, ensure_ascii=False))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
