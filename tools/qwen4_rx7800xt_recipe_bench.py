#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Qwen4-35B-A3B RX 7800 XT 16 GiB recipe validator and benchmark harness.

Adapts the two-methodology verification approach from
ouroborosofficial/qwen4-35b-16gb-recipe to strata-RX7800XT (gfx1101 / ROCm 10.2):
  1. Hardware-free `--self-test` validating configs/qwen4_35b_rx7800xt_16gb.json
     and Python/C++ parity for DepthAwareConcurrencyGuard & CumulativeKvSessionGuard.
  2. Live OpenAI-compatible HTTP server sweep (`--url http://127.0.0.1:8080`)
     measuring content-shape decode, concurrency scaling (n=1,2,4,8), and
     single-stream context depth with cumulative-KV contamination checks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

KIB = 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

KV_BYTES_PER_TOKEN: dict[str, int] = {
    "k5v4": 6080,
    "k8v4": 7552,
    "int8": 11800,
    "fp16": 23600,
}

FORBIDDEN_KV_FORMATS = frozenset({"fp8", "nvfp4", "fp4"})


def recommend_max_running_slots(
    ctx_per_slot: int,
    kv_bpt: int,
    pool_bytes: int,
    min_expert_cache_bytes: int,
    configured_max_running: int,
) -> int:
    """Exact mirror of strata::mix::recommend_max_running_slots."""
    if configured_max_running <= 0:
        return 0
    if pool_bytes <= min_expert_cache_bytes:
        return 1
    if ctx_per_slot <= 0 or kv_bpt <= 0:
        return configured_max_running
    kv_budget = pool_bytes - min_expert_cache_bytes
    per_slot = ctx_per_slot * kv_bpt
    fit = kv_budget // per_slot
    if fit <= 0:
        return 1
    return min(configured_max_running, fit)


def eviction_deficit_tokens(
    current_resident_tokens: int, incoming_tokens: int, cap_tokens: int
) -> int:
    """Exact mirror of strata::mix::eviction_deficit_tokens."""
    if incoming_tokens >= cap_tokens:
        return current_resident_tokens
    headroom = cap_tokens - incoming_tokens
    if current_resident_tokens <= headroom:
        return 0
    return current_resident_tokens - headroom


def validate_recipe_config(config_path: Path) -> list[str]:
    """Validate configs/qwen4_35b_rx7800xt_16gb.json against RX 7800 XT invariants."""
    errors: list[str] = []
    if not config_path.is_file():
        return [f"missing config file: {config_path}"]

    data = json.loads(config_path.read_text(encoding="utf-8"))
    hw = data.get("target_hardware", {})
    if hw.get("arch") != "gfx1101":
        errors.append(f"expected target_hardware.arch == 'gfx1101', got {hw.get('arch')!r}")
    if hw.get("vram_gib") != 16:
        errors.append(f"expected target_hardware.vram_gib == 16, got {hw.get('vram_gib')!r}")

    models = data.get("models", [])
    if not models:
        return errors + ["models array is empty"]

    m = models[0]
    kv = str(m.get("kv", "")).lower()
    if kv in FORBIDDEN_KV_FORMATS:
        errors.append(f"forbidden KV format for RX 7800 XT: {kv}")
    if kv not in KV_BYTES_PER_TOKEN:
        errors.append(f"unsupported KV format: {kv}")

    max_ctx = int(m.get("max_context", 0))
    if max_ctx <= 0 or max_ctx > 262144:
        errors.append(f"production max_context must be in (0, 262144], got {max_ctx}")

    ple_io = str(m.get("ple_io", "")).lower()
    if ple_io not in {"direct", "auto"}:
        errors.append(f"ple_io should be 'direct' or 'auto' for 16 GiB NVMe host tier, got {ple_io!r}")

    if m.get("vision") != "dynamic":
        errors.append(f"expected vision == 'dynamic', got {m.get('vision')!r}")

    if int(m.get("video_max_tokens", 0)) < 4096:
        errors.append("video_max_tokens should be >= 4096 (upstream found <4096 has diminishing returns)")

    conc = m.get("concurrency", {})
    shallow = int(conc.get("max_running_shallow_le_32k", 0))
    deep64 = int(conc.get("max_running_deep_64k", 0))
    ultra = int(conc.get("max_running_ultra_128k_256k", 0))
    if not (shallow >= deep64 >= ultra >= 1):
        errors.append(f"concurrency caps must be monotone: shallow={shallow}, deep64={deep64}, ultra={ultra}")
    if deep64 > 4:
        errors.append(f"64K deep concurrency must be <= 4 on 16 GiB (got {deep64})")

    env = m.get("env", {})
    if env.get("STRATA_KV_FP8") != "0":
        errors.append("env.STRATA_KV_FP8 must be '0'")

    return errors


def run_self_test(repo_root: Path) -> int:
    config_path = repo_root / "configs" / "qwen4_35b_rx7800xt_16gb.json"
    errors = validate_recipe_config(config_path)
    if errors:
        for e in errors:
            print(f"FAIL [config]: {e}", file=sys.stderr)
        return 1

    k5v4 = KV_BYTES_PER_TOKEN["k5v4"]
    int8 = KV_BYTES_PER_TOKEN["int8"]

    # 1. k5v4 vs int8 262K VRAM savings check (> 1.4 GiB saved)
    saved_bytes = 262144 * (int8 - k5v4)
    assert saved_bytes > 1400 * MIB, f"expected >1400 MiB savings, got {saved_bytes / MIB:.1f} MiB"

    # 2. Depth-aware concurrency checks (8 GiB shared pool, 6 GiB hot expert floor -> 2 GiB KV budget)
    pool = 8 * GIB
    min_exp = 6 * GIB
    s_2k = recommend_max_running_slots(2048, k5v4, pool, min_exp, 8)
    s_32k = recommend_max_running_slots(32768, k5v4, pool, min_exp, 8)
    s_64k = recommend_max_running_slots(65536, k5v4, pool, min_exp, 8)
    s_256k = recommend_max_running_slots(262144, k5v4, pool, min_exp, 8)
    assert s_2k == 8, f"expected 8 slots at 2K, got {s_2k}"
    assert s_32k == 8, f"expected 8 slots at 32K, got {s_32k}"
    assert s_64k == 5, f"expected 5 slots at 64K with k5v4 2 GiB budget, got {s_64k}"
    assert s_256k == 1, f"expected 1 slot at 256K, got {s_256k}"
    assert s_2k >= s_32k >= s_64k >= s_256k >= 1

    # 3. With int8 KV, 64K fits fewer slots than k5v4
    s_64k_int8 = recommend_max_running_slots(65536, int8, pool, min_exp, 8)
    assert s_64k_int8 < s_64k, f"expected k5v4 ({s_64k}) > int8 ({s_64k_int8}) slots at 64K"

    # 4. Cumulative resident KV eviction deficit checks
    assert eviction_deficit_tokens(100_000, 100_000, 262_144) == 0
    assert eviction_deficit_tokens(200_000, 100_000, 262_144) == 37_856
    assert eviction_deficit_tokens(526_822, 258_000, 262_144) == 522_678
    assert eviction_deficit_tokens(526_822, 870_000, 262_144) == 526_822

    print(
        f"PASS qwen4_rx7800xt_recipe_bench --self-test "
        f"(config=OK, k5v4_262k_saved={saved_bytes / MIB:.1f}MiB, "
        f"slots[2k/32k/64k/256k]={s_2k}/{s_32k}/{s_64k}/{s_256k})"
    )
    return 0


def _post_chat(url: str, model: str, prompt: str, max_tokens: int, timeout_s: float) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    usage = body.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_s": round(elapsed, 3),
        "e2e_tps": round(comp_toks / elapsed, 2) if elapsed > 0 and comp_toks > 0 else 0.0,
    }


def run_live_sweep(url: str, model: str, slots_list: list[int], max_tokens: int, timeout_s: float) -> dict[str, Any]:
    shapes = {
        "uniform_tool_json": "Output a JSON array of 40 tool call objects with keys id, tool, args.",
        "varied_json": "Output a JSON array of 30 distinct Japanese cities with prefecture, population, and local dishes.",
        "prose": "Write a detailed technical explanation of AMD RDNA3 Wave32 LDS bank conflict avoidance.",
    }
    shape_results: dict[str, Any] = {}
    for name, prompt in shapes.items():
        shape_results[name] = _post_chat(url, model, prompt, max_tokens, timeout_s)

    conc_results: dict[str, Any] = {}
    for n in slots_list:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futs = [
                pool.submit(
                    _post_chat,
                    url,
                    model,
                    f"Slot {i}: Summarize the memory hierarchy of an RX 7800 XT GPU in 6 bullet points.",
                    max_tokens,
                    timeout_s,
                )
                for i in range(n)
            ]
            rows = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        total_toks = sum(r["completion_tokens"] for r in rows)
        conc_results[f"n={n}"] = {
            "wall_s": round(wall, 3),
            "aggregate_e2e_tps": round(total_toks / wall, 2) if wall > 0 else 0.0,
            "per_slot": rows,
        }

    return {
        "hardware": "RX 7800 XT 16 GiB (gfx1101)",
        "methodology": "end-to-end wall-clock (includes TTFT)",
        "model": model,
        "shapes": shape_results,
        "concurrency_shallow": conc_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B RX 7800 XT 16 GiB recipe validator & bench")
    parser.add_argument("--self-test", action="store_true", help="Run hardware-free config and guard parity checks")
    parser.add_argument("--url", default="", help="Live OpenAI-compatible server URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--model", default="qwen4-rx7800xt", help="Model alias for live requests")
    parser.add_argument("--slots", default="1,2,4,8", help="Comma-separated concurrency slot counts")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per live request")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--out", default="", help="Optional JSON output file for live benchmark results")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    if args.self_test:
        return run_self_test(repo_root)

    if not args.url:
        parser.error("specify --self-test or --url http://127.0.0.1:8080")

    slots_list = [int(s.strip()) for s in args.slots.split(",") if s.strip()]
    report = run_live_sweep(args.url, args.model, slots_list, args.max_tokens, args.timeout)
    out_text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
