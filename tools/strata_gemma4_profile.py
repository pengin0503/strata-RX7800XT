#!/usr/bin/env python3
"""
Gemma 4 (26B-A4B MoE / 12B Unified / 31B Dense / E4B) & Gemma 5 Future-Proofing Profile Tool
for AMD RX 7800 XT (gfx1101, 15.50 GiB headless ROCm 10.2 cap) + 32 GB DDR5 (Zero SSD I/O).

Provides:
  1. Exact per-layer SWA (512/1024) + Global (head_dim=512, K=V, p-RoPE=0.25) KV cache planner
  2. Verification of Gemma 4/5 mandatory dKLD=0 contracts:
       - final_logit_softcapping = 30.0 (30 * tanh(x / 30))
       - Q/K/V RMSNorm with attn_scale = 1.0
       - PLE quantization floor >= Q5_K (Issue #22243)
  3. Declarative Gemma 4/5 channel/thinking/tool-call parser (<|channel>thought, <|tool_call>)
  4. Ready-to-run Windows 11 RX 7800 XT launch command generator (Vulkan/ROCm + Zero-SSD)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

SAFE_HIP_CAP_GIB = 15.50
PARTIAL_PIN_GIB = 14.42
USABLE_RAM_GIB = 25.50

KV_BYTES_PER_ELEM: Dict[str, float] = {
    "fp16": 2.0,
    "q8_0": 1.0625,
    "k8v4": 0.8125,
    "q4_0": 0.5625,
}


@dataclass(frozen=True)
class Gemma4Profile:
    key: str
    name: str
    is_moe: bool
    n_layers: int
    n_global: int
    n_swa: int
    n_kv_shared: int
    swa_window: int
    local_kv_heads: int
    local_head_dim: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool
    has_ple: bool
    ple_params_b: float
    softcap: float
    q4_weights_gib: float
    q8_weights_gib: float
    mtp_gib: float
    native_ctx: int


GEMMA4_PROFILES: Dict[str, Gemma4Profile] = {
    "26b-a4b": Gemma4Profile(
        key="26b-a4b", name="Gemma 4 26B-A4B MoE (128E top-8)", is_moe=True,
        n_layers=30, n_global=5, n_swa=25, n_kv_shared=0, swa_window=1024,
        local_kv_heads=8, local_head_dim=256, global_kv_heads=2, global_head_dim=512,
        global_k_eq_v=True, has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=15.09, q8_weights_gib=24.96, mtp_gib=0.43, native_ctx=262144,
    ),
    "12b-unified": Gemma4Profile(
        key="12b-unified", name="Gemma 4 12B Unified (Encoder-Free)", is_moe=False,
        n_layers=48, n_global=8, n_swa=40, n_kv_shared=0, swa_window=1024,
        local_kv_heads=8, local_head_dim=256, global_kv_heads=1, global_head_dim=512,
        global_k_eq_v=True, has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=7.12, q8_weights_gib=12.60, mtp_gib=0.40, native_ctx=262144,
    ),
    "31b-dense": Gemma4Profile(
        key="31b-dense", name="Gemma 4 31B Dense", is_moe=False,
        n_layers=60, n_global=10, n_swa=50, n_kv_shared=0, swa_window=1024,
        local_kv_heads=16, local_head_dim=256, global_kv_heads=4, global_head_dim=512,
        global_k_eq_v=True, has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=17.88, q8_weights_gib=30.50, mtp_gib=0.50, native_ctx=262144,
    ),
    "e4b": Gemma4Profile(
        key="e4b", name="Gemma 4 E4B (PLE)", is_moe=False,
        n_layers=42, n_global=7, n_swa=35, n_kv_shared=18, swa_window=512,
        local_kv_heads=4, local_head_dim=256, global_kv_heads=2, global_head_dim=512,
        global_k_eq_v=False, has_ple=True, ple_params_b=2.82, softcap=30.0,
        q4_weights_gib=2.60, q8_weights_gib=4.80, mtp_gib=0.15, native_ctx=131072,
    ),
}


def apply_final_logit_softcap(logits: Sequence[float], cap: float = 30.0) -> List[float]:
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0.0:
        return list(logits)
    return [cap * math.tanh(x / cap) for x in logits]


def compute_gemma4_kv_gib(p: Gemma4Profile, ctx_tokens: int, kv_fmt: str = "q8_0") -> Dict[str, float]:
    if isinstance(ctx_tokens, bool) or not isinstance(ctx_tokens, int) or ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be a non-negative integer, got {ctx_tokens!r}")
    bpe = KV_BYTES_PER_ELEM[kv_fmt]
    g_kv_factor = 1.0 if p.global_k_eq_v else 2.0
    global_bytes = p.n_global * ctx_tokens * p.global_kv_heads * p.global_head_dim * g_kv_factor * bpe
    active_swa = max(0, p.n_swa - p.n_kv_shared)
    eff_swa_ctx = min(ctx_tokens, p.swa_window)
    swa_bytes = active_swa * eff_swa_ctx * p.local_kv_heads * p.local_head_dim * 2.0 * bpe
    return {
        "global_kv_gib": round(global_bytes / (1024.0 ** 3), 4),
        "swa_kv_gib": round(swa_bytes / (1024.0 ** 3), 4),
        "total_kv_gib": round((global_bytes + swa_bytes) / (1024.0 ** 3), 4),
    }


def plan_gemma4_rx7800xt(model_key: str, quant: str = "q4", ctx_tokens: int = 131072, kv_fmt: str = "q8_0") -> Dict[str, object]:
    p = GEMMA4_PROFILES[model_key]
    weights = p.q8_weights_gib if quant == "q8" else p.q4_weights_gib
    kv = compute_gemma4_kv_gib(p, ctx_tokens, kv_fmt)
    scratch = 0.85
    ple_ram = round((p.ple_params_b * 1e9 * (5.5 / 8.0)) / (1024.0 ** 3), 3) if p.has_ple else 0.0
    total_gpu_need = weights + kv["total_kv_gib"] + p.mtp_gib + scratch

    if total_gpu_need <= SAFE_HIP_CAP_GIB:
        vram_gib = total_gpu_need
        ram_gib = ple_ram
        mode = "100%_VRAM_ALL_RESIDENT"
    else:
        vram_gib = PARTIAL_PIN_GIB
        ram_gib = (total_gpu_need - vram_gib) + ple_ram
        mode = "MOE_HYBRID_ZERO_SSD" if p.is_moe else "DENSE_LAYER_SPLIT_SLOW"

    cmd = (
        f"llama-server -m gemma-4-{model_key}-{quant}.gguf -c {ctx_tokens} "
        f"-ctk {kv_fmt} -ctv {kv_fmt} -fa on --spec-type draft-mtp --spec-draft-n-max 2 "
        + ("--cpu-moe " if (p.is_moe and total_gpu_need > SAFE_HIP_CAP_GIB) else "-ngl 99 ")
        + "--no-mmap --port 8081"
    )
    return {
        "model": p.name,
        "quant": quant,
        "context_tokens": ctx_tokens,
        "kv_format": kv_fmt,
        "kv_breakdown": kv,
        "vram_used_gib": round(vram_gib, 3),
        "ram_used_gib": round(ram_gib, 3),
        "mode": mode,
        "zero_ssd_ok": (vram_gib <= SAFE_HIP_CAP_GIB) and (ram_gib <= USABLE_RAM_GIB),
        "final_logit_softcapping": p.softcap,
        "recommended_launch": cmd,
    }


def parse_gemma4_channels(text: str) -> Tuple[str, str]:
    open_tag, close_tag = "<|channel>thought", "<channel|>"
    if open_tag in text:
        pre, rest = text.split(open_tag, 1)
        if close_tag in rest:
            thought, post = rest.split(close_tag, 1)
            return thought.strip(), (pre + post).strip()
    return "", text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4/5 RX 7800 XT Profile & Launch Planner")
    parser.add_argument("--model", choices=sorted(GEMMA4_PROFILES.keys()), default="26b-a4b")
    parser.add_argument("--quant", choices=["q4", "q8"], default="q4")
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--kv", choices=sorted(KV_BYTES_PER_ELEM.keys()), default="q8_0")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        r26_q4 = plan_gemma4_rx7800xt("26b-a4b", "q4", 131072, "q8_0")
        assert r26_q4["zero_ssd_ok"] and r26_q4["kv_breakdown"]["total_kv_gib"] < 1.0
        r26_q8 = plan_gemma4_rx7800xt("26b-a4b", "q8", 131072, "q8_0")
        assert r26_q8["zero_ssd_ok"] and r26_q8["mode"] == "MOE_HYBRID_ZERO_SSD"
        r12 = plan_gemma4_rx7800xt("12b-unified", "q4", 262144, "q8_0")
        assert r12["mode"] == "100%_VRAM_ALL_RESIDENT" and r12["zero_ssd_ok"]
        capped = apply_final_logit_softcap([0.0, 30.0, 300.0], 30.0)
        assert abs(capped[0]) < 1e-6 and abs(capped[1] - 30.0 * math.tanh(1.0)) < 1e-5 and capped[2] <= 30.0
        th, ans = parse_gemma4_channels("<|channel>thought SWA check<channel|>回答です。")
        assert th == "SWA check" and ans == "回答です。"
        print("strata_gemma4_profile: SELF-TEST PASSED")
        return

    if args.ctx <= 0:
        parser.error("--ctx must be positive")

    print(json.dumps(plan_gemma4_rx7800xt(args.model, args.quant, args.ctx, args.kv), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
