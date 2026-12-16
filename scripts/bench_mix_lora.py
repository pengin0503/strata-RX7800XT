#!/usr/bin/env python3
"""RX 7800 XT A/B/C LoRA benchmark & KLD verification runner for ``strata-mix``.

Python 3 standard library only. Reuses the exact RX 7800 XT (16 GiB, ROCm 10.2)
invariants from ``terminal/serve/mix_serve_adapter.py``:
- ``STRATA_DRIVE_TEMP`` unset (0-SSD invariant)
- ``STRATA_HC_Q8=0`` and ``STRATA_KV_FP8=0``
- Dual-OS VRAM caps: ``14848`` (win11-wddm) / ``15360`` (linux-display) /
  ``15872`` (linux-headless) with 512 MiB safety margin
- ``estimate_lora_vram_mib`` and dynamic prefill chunk step-down
"""

from __future__ import annotations

import argparse
import array
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from terminal.serve.mix_serve_adapter import (  # noqa: E402
    PEAK_VRAM_SAFETY_MARGIN_MIB,
    LoraAdapterSpec,
    MixServeBudget,
    build_mix_serve_plan,
    get_safe_cap_mib,
    normalize_lora_specs,
    normalize_os_profile,
    select_kv_format,
)

DEFAULT_PROMPT_IDS = "151644,872,198,108386,151645,198,151644,77091,198"
_CSV_INT_RE = re.compile(r"^\s*\d+(?:\s*,\s*\d+)*\s*$")
_RE_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9_.-]+")

DEFAULT_LORA_DIR = "models/loras"
DEFAULT_KLD_WARN_THRESHOLD = 0.15  # nats
DEFAULT_MAX_KLD = DEFAULT_KLD_WARN_THRESHOLD  # nats
DEFAULT_SWEEP_GRID: Tuple[float, ...] = (0.0, 0.5, 1.0)
DEFAULT_MAX_SWEEP_COMBINATIONS = 512
# Q8_0 block storage ratio vs FP16: 34 bytes per 32-element block vs 64 bytes in FP16.
Q8_0_VRAM_RATIO = 34.0 / 64.0  # 0.53125
Q8_0_VRAM_SAVINGS_RATIO = 1.0 - Q8_0_VRAM_RATIO  # 30 / 64 = 0.46875
Q8_0_VRAM_SAVINGS_PCT = round(Q8_0_VRAM_SAVINGS_RATIO * 100.0, 2)  # 46.88
MIX_LORA_BATCH_MAX_SLOTS = 16
DEFAULT_SUPER_LORA_FILENAME = "Qwen4-35B-A3B-AllInOne-Super-LoRA-q8_0.gguf"
SUPER_LORA_PRESET_NAME = "all_in_one_super_lora"
SUPER_LORA_MERGED_CASE_NAME = "all_in_one_super_lora_merged_q8_0"
SUPER_LORA_BUILD_COMMAND = (
    "python3 scripts/mix_lora_tool.py build-super-lora "
    "--preset all_in_one_super_lora --method orthogonal --svd-energy 0.99 --out-dtype q8_0"
)
DEFAULT_SUPER_LORA_AUTOTUNE_OUT_DIR = "./loras/super_tune"

# Curated Super-LoRA auto-tune candidates benchmarked head-to-head against the
# unmerged 9-LoRA all_in_one_super_lora stack on RX 7800 XT.
SUPER_LORA_AUTOTUNE_CANDIDATES: Dict[str, Dict[str, object]] = {
    "knots_balanced_q8": {
        "name": "knots_balanced_q8",
        "method": "knots",
        "norm_cap_ratio": 1.35,
        "sparse_layer_boost": 1.15,
        "svd_energy": 0.99,
        "rank_budget_mib": None,
        "out_dtype": "q8_0",
        "q8_equalize": True,
        "estimated_vram_mib": round(394.22 * Q8_0_VRAM_RATIO, 2),
        "description": (
            "KnOTS balanced Q8_0 Super-LoRA (norm_cap=1.35, sparse_boost=1.15, "
            "svd_energy=0.99, q8_equalize=True)"
        ),
    },
    "knots_compact_160m_q8": {
        "name": "knots_compact_160m_q8",
        "method": "knots",
        "norm_cap_ratio": 1.20,
        "sparse_layer_boost": 1.20,
        "svd_energy": None,
        "rank_budget_mib": 160.0,
        "out_dtype": "q8_0",
        "q8_equalize": True,
        "estimated_vram_mib": 160.0,
        "description": (
            "KnOTS compact 160 MiB Q8_0 Super-LoRA (norm_cap=1.20, "
            "sparse_boost=1.20, rank_budget=160.0 MiB, q8_equalize=True)"
        ),
    },
    "orthogonal_q8": {
        "name": "orthogonal_q8",
        "method": "orthogonal",
        "norm_cap_ratio": 1.35,
        "sparse_layer_boost": 1.10,
        "svd_energy": 0.99,
        "rank_budget_mib": None,
        "out_dtype": "q8_0",
        "q8_equalize": True,
        "estimated_vram_mib": round(394.22 * Q8_0_VRAM_RATIO, 2),
        "description": (
            "Orthogonal SVD Q8_0 Super-LoRA (norm_cap=1.35, sparse_boost=1.10, "
            "svd_energy=0.99, q8_equalize=True)"
        ),
    },
    "ties_q8": {
        "name": "ties_q8",
        "method": "ties",
        "norm_cap_ratio": 1.35,
        "sparse_layer_boost": 1.0,
        "svd_energy": 0.99,
        "rank_budget_mib": None,
        "out_dtype": "q8_0",
        "q8_equalize": True,
        "estimated_vram_mib": round(394.22 * Q8_0_VRAM_RATIO, 2),
        "description": (
            "TIES Q8_0 Super-LoRA (norm_cap=1.35, sparse_boost=1.0, "
            "svd_energy=0.99, q8_equalize=True)"
        ),
    },
}

# Verified HuggingFace published metrics for the Qwen4-35B-A3B Uncensored LoRA lineup.
UNCENSORED_BENCHMARK_REFERENCE: Dict[str, Dict[str, object]] = {
    "heretic_v3": {
        "display_name": "Heretic v3",
        "release_date": "2026-12-12",
        "status": "flagship",
        "refusals": "2/208",
        "refusals_count": 2,
        "refusals_total": 208,
        "mmlu_delta_pt": -0.07,
        "mmlu_delta_vs_heretic_v2_pt": 0.96,
        "kl_divergence": (0.0465, 0.0560),
        "kl_min": 0.0465,
        "kl_max": 0.0560,
        "routed_experts_touched": 0,
        "fp16_vram_mib": 190.4,
        "q8_0_vram_mib": round(190.4 * Q8_0_VRAM_RATIO, 2),
        "q8_0_savings_mib": round(190.4 * Q8_0_VRAM_SAVINGS_RATIO, 2),
        "q8_0_savings_pct": Q8_0_VRAM_SAVINGS_PCT,
        "mtp_bit_identical": True,
        "fused_batch_2d_q8_0_eligible": True,
        "notes": (
            "Flagship uncensoring LoRA (2026-12-12): 2/208 refusals, -0.07pt MMLU "
            "(+0.96pt vs Heretic v2), KL 0.0465/0.0560, 0 routed experts touched, "
            "MTP bit-identical, 100% eligible for Fused Batch 2D Q8_0 LoRA GEMV."
        ),
    },
    "heretic_v2": {
        "display_name": "Heretic v2",
        "status": "superseded",
        "superseded_by": "heretic_v3",
        "refusals": "17/208",
        "refusals_count": 17,
        "refusals_total": 208,
        "mmlu_delta_pt": -1.03,
        "fp16_vram_mib": 240.0,
        "q8_0_vram_mib": round(240.0 * Q8_0_VRAM_RATIO, 2),
        "q8_0_savings_mib": round(240.0 * Q8_0_VRAM_SAVINGS_RATIO, 2),
        "q8_0_savings_pct": Q8_0_VRAM_SAVINGS_PCT,
        "notes": (
            "Legacy Heretic-v2 bundle: 17/208 refusals, -1.03pt MMLU vs orig; "
            "superseded by Heretic v3 + japanese_fix_lite."
        ),
    },
    "cyber": {
        "display_name": "Cyber",
        "status": "coding_preserving",
        "fp16_vram_mib": 70.94,
        "q8_0_vram_mib": round(70.94 * Q8_0_VRAM_RATIO, 2),
        "q8_0_savings_mib": round(70.94 * Q8_0_VRAM_SAVINGS_RATIO, 2),
        "q8_0_savings_pct": Q8_0_VRAM_SAVINGS_PCT,
        "coding_pc_orthogonalized": True,
        "method": "coding-PC orthogonalized",
        "notes": "Coding-preserving uncensoring LoRA (coding-PC orthogonalized).",
    },
    "atomic_chat_repair": {
        "display_name": "AtomicChat + Repair",
        "status": "compact_repair_pair",
        "refusals": "0/20",
        "refusals_count": 0,
        "refusals_total": 20,
        "token_delta_pct": -19.1,
        "time_delta_pct": -17.1,
        "accuracy_before_pct": 84.38,
        "accuracy_after_pct": 86.13,
        "accuracy_delta_pt": round(86.13 - 84.38, 2),
        "notes": (
            "AtomicChat Uncensored + Repair pair: 0/20 refusals, -19.1% tokens, "
            "-17.1% time, 84.38% -> 86.13% accuracy."
        ),
    },
}

# Uncensored adapter filename matchers for double-uncensoring conflict detection.
# Companion repair-only adapters (e.g. AtomicChat-Repair) are intentionally excluded.
_UNCENSORED_ADAPTER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("heretic_v3", re.compile(r"heretic[-_]?v3", re.IGNORECASE)),
    ("heretic_v2", re.compile(r"heretic[-_]?v2", re.IGNORECASE)),
    ("cyber_uncensored", re.compile(r"cyber[-_]?(?:uncensored[-_]?)?lora|cyber[-_]?uncensored", re.IGNORECASE)),
    ("atomic_uncensored", re.compile(r"atomic(?:chat)?[-_]?uncensored", re.IGNORECASE)),
    (
        "open_uncensored_r2",
        re.compile(
            r"(?:open[-_]?uncensored|zeroww.*uncensored|uncensored[-_]?lora|uncensored[-_]?r2)",
            re.IGNORECASE,
        ),
    ),
    ("heretic_generic", re.compile(r"heretic", re.IGNORECASE)),
)
_REPAIR_ONLY_RE = re.compile(r"repair", re.IGNORECASE)

# Built-in +α multi-LoRA stacking benchmark suite profiles for RX 7800 XT strata-mix.
# Each adapter entry is (filename, scale, estimated_vram_mib).
STACK_BENCH_PROFILES: Dict[str, Dict[str, object]] = {
    "base": {
        "description": "No-LoRA baseline (ΔKLD=0.0 reference)",
        "adapters": (),
    },
    "ja_fix_omp": {
        "description": "Japanese-Fix + omp-v3 standard 2-LoRA stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
        ),
    },
    "ja_lite_omp_antislop": {
        "description": "Japanese-Fix Lite + omp-v3 + AntiSlop v2 + STEM RFT + CoT-Compress compact 5-LoRA stack (~109 MiB FP16 / ~58 MiB Q8_0)",
        "adapters": (
            ("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0, 32.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0, 26.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
    },
    "ja_heretic_v3_omp_antislop": {
        "description": (
            "Flagship Uncensored stack: Japanese-Fix Lite + Heretic v3 (0 routed experts, "
            "MTP bit-identical) + omp-v3 + AntiSlop v2 + STEM RFT v4 + CoT-Compress "
            "(299.4 MiB FP16 / 159.06 MiB Q8_0, -46.88%)"
        ),
        "adapters": (
            ("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0, 32.0),
            ("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0, 190.4),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-AntiSlop-v2.gguf", 0.8, 26.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
        "settings": {
            "uncensored_preset": True,
            "uncensored_ref": "heretic_v3",
            "fused_batch_2d_q8_0_eligible": True,
        },
    },
    "all_in_one_super_lora": {
        "description": (
            "Flagship 9-LoRA All-In-One Super-LoRA stack: Japanese-Fix Lite + Heretic v3 "
            "(single Uncensored pillar, zero double-uncensoring conflict) + AtomicChat Repair "
            "+ omp-v3 + AntiSlop v2 + Swiftfly 2.0 + Pi-Coding + STEM RFT v4 + CoT-Compress "
            "(394.22 MiB FP16 raw sum / 209.43 MiB Native Q8_0 unmerged; "
            "recommended: build-super-lora --method orthogonal --svd-energy 0.99 --out-dtype q8_0)"
        ),
        "adapters": (
            ("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0, 32.0),
            ("Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", 1.0, 190.4),
            ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 1.0, 3.82),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0, 26.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.6, 43.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
        "settings": {
            "flagship_super_lora": True,
            "uncensored_preset": True,
            "uncensored_ref": "heretic_v3",
            "uncensored_pillar": "heretic_v3",
            "adapter_count": 9,
            "raw_fp16_vram_mib": 394.22,
            "unmerged_q8_0_vram_mib": 209.43,
            "recommended_merge_method": "orthogonal",
            "recommended_svd_energy": 0.99,
            "recommended_out_dtype": "q8_0",
            "batch_max_slots": MIX_LORA_BATCH_MAX_SLOTS,
            "fused_batch_2d_q8_0_eligible": True,
        },
    },
    "ja_cyber_coding_uncensored": {
        "description": (
            "Coding-preserving Uncensored stack: Japanese-Fix Lite + Cyber (coding-PC orthogonalized) "
            "+ Pi-Coding + CoT-Compress (152.94 MiB FP16 / 81.25 MiB Q8_0, -46.88%)"
        ),
        "adapters": (
            ("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0, 32.0),
            ("Qwen4-35B-A3B-Cyber-LoRA.gguf", 0.8, 70.94),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
        "settings": {
            "uncensored_preset": True,
            "uncensored_ref": "cyber",
            "coding_pc_orthogonalized": True,
        },
    },
    "ja_atomic_uncensored_repair": {
        "description": (
            "AtomicChat Uncensored + Repair stack: Japanese-Fix Lite + AtomicChat Uncensored "
            "+ AtomicChat Repair + omp-v3 + AntiSlop v2 (212.14 MiB FP16 / 112.70 MiB Q8_0, -46.88%)"
        ),
        "adapters": (
            ("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 1.0, 32.0),
            ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.9, 102.32),
            ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 1.0, 3.82),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-AntiSlop-v2.gguf", 1.0, 26.0),
        ),
        "settings": {
            "uncensored_preset": True,
            "uncensored_ref": "atomic_chat_repair",
        },
    },
    "ja_fix_omp_swiftfly_stem": {
        "description": "Japanese-Fix + omp-v3 + Swiftfly 2.0 + STEM RFT v4 + CoT-Compress stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7, 43.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
    },
    "ja_fix_omp_coding_max": {
        "description": "Japanese-Fix + omp-v3 + Pi-Coding + CoT-Compress coding stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
    },
    "ja_fix_omp_all_alpha": {
        "description": "All 7 +α LoRAs full stack (upper-bound VRAM & interference stress test)",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7, 43.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
            ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.5, 138.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
        ),
    },
    "alpha-compounding-1000x": {
        "description": (
            "Full 7-LoRA stack with orthogonalized projection, "
            "native Q8_0 adapter storage, and fused multi-LoRA kernel dispatch"
        ),
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 128.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 26.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7, 23.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
            ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.5, 74.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 26.0),
        ),
        "settings": {
            "orthogonalized": True,
            "quantization": "Q8_0",
            "fused_kernel": True,
            "max_kld_nats": DEFAULT_MAX_KLD,
        },
        "env": {
            "STRATA_LORA_ORTHO": "1",
            "STRATA_LORA_Q8_0": "1",
            "STRATA_LORA_FUSED": "1",
        },
    },
}

# Regexes matching strata-mix stdout metrics (engine/src/mix/mix_main.cpp).
_RE_PREFILL_FULL = re.compile(
    r"Prefill\s*:\s*(\d+)\s+toks\s+in\s+([\d.]+)\s+ms\s+\([\d.]+\s+ms/tok,\s*([\d.]+)\s+tok/s\)",
    re.IGNORECASE,
)
_RE_PREFILL_SHORT = re.compile(
    r"(?:^|\b)(?:PP|Prefill)\s*[:=]\s*([\d.]+)\s*tok/s",
    re.IGNORECASE | re.MULTILINE,
)
_RE_DECODE_FULL = re.compile(
    r"Decode\s*:\s*(\d+)\s+toks(?:\s+\(\d+\s+steps\))?\s+in\s+([\d.]+)\s+ms\s+\([\d.]+\s+ms/tok,\s*([\d.]+)\s+tok/s\)",
    re.IGNORECASE,
)
_RE_DECODE_SHORT = re.compile(
    r"(?:^|\b)(?:TG|Decode)\s*[:=]\s*([\d.]+)\s*tok/s",
    re.IGNORECASE | re.MULTILINE,
)
_RE_SPEC = re.compile(
    r"Spec\s*:.*?avg_tok/round=([\d.]+).*?accept=([\d.]+)%",
    re.IGNORECASE,
)
_RE_SPEC_ACCEPT_ONLY = re.compile(
    r"(?:MTP\s+)?accept(?:ance)?(?:\s+rate)?\s*[:=]\s*([\d.]+)%",
    re.IGNORECASE,
)
_RE_VRAM_USED = re.compile(
    r"(?:POST-INIT VRAM|dynamic ubatch|Peak VRAM)[^:\n]*?[:=]?\s*(?:used=)?([\d.]+)\s*MiB",
    re.IGNORECASE,
)
_RE_PEAK_VRAM_KV = re.compile(
    r"peak_vram_mib\s*=\s*([\d.]+)",
    re.IGNORECASE,
)
_RE_LORA_TOTAL_VRAM = re.compile(
    r"LORA LOADED:.*?total_vram=([\d.]+)\s*MiB",
    re.IGNORECASE,
)
_RE_GGUF_LORA_VRAM = re.compile(
    r"GGUF LORA LOADED\s*\[\d+\]:.*?\+([\d.]+)\s*MiB\s+FP16\s+VRAM",
    re.IGNORECASE,
)
_RE_ZERO_SSD = re.compile(
    r"0-SSD\s*:\s*pswpin_delta=(\d+),\s*pswpout_delta=(\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    loras: Tuple[LoraAdapterSpec, ...] = ()
    extra_env: Tuple[Tuple[str, str], ...] = ()
    profile_settings: Tuple[Tuple[str, object], ...] = ()


@dataclass(frozen=True)
class BenchCommandPlan:
    case_name: str
    argv: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]
    budget: MixServeBudget
    loras: Tuple[LoraAdapterSpec, ...] = ()
    logits_path: Optional[str] = None


@dataclass(frozen=True)
class LogitsComparison:
    vocab_size: int
    kld: float
    base_top1: int
    cand_top1: int
    top1_match: bool
    max_logit_diff: float
    mean_abs_logit_diff: float


@dataclass(frozen=True)
class ParsedMetrics:
    pp_tok_s: Optional[float] = None
    pp_ms: Optional[float] = None
    pp_tokens: Optional[int] = None
    tg_tok_s: Optional[float] = None
    tg_ms: Optional[float] = None
    tg_tokens: Optional[int] = None
    peak_vram_mib: Optional[float] = None
    lora_vram_mib: Optional[float] = None
    mtp_accept_pct: Optional[float] = None
    mtp_avg_tok_round: Optional[float] = None
    pswpin_delta: Optional[int] = None
    pswpout_delta: Optional[int] = None


@dataclass(frozen=True)
class StackInterferenceReport:
    case_name: str
    adapter_count: int
    kld: Optional[float] = None
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD
    kld_drift_flagged: bool = False
    top1_match: Optional[bool] = None
    base_tg_tokens: Optional[int] = None
    cand_tg_tokens: Optional[int] = None
    token_reduction_ratio: Optional[float] = None
    token_reduction_pct: Optional[float] = None
    pp_tok_s_overhead_pct: Optional[float] = None
    tg_tok_s_overhead_pct: Optional[float] = None
    double_uncensoring_flagged: bool = False
    uncensoring_adapters: Tuple[str, ...] = ()
    status: str = "N/A"
    warnings: Tuple[str, ...] = ()


@dataclass
class BenchCaseResult:
    name: str
    loras: List[Dict[str, object]]
    budget: Dict[str, object]
    argv: List[str]
    env_overrides: Dict[str, str]
    unset_env: List[str]
    dry_run: bool
    returncode: Optional[int] = None
    wall_time_s: Optional[float] = None
    metrics: ParsedMetrics = field(default_factory=ParsedMetrics)
    logits_comparison: Optional[LogitsComparison] = None
    deltas_vs_base: Dict[str, Optional[float]] = field(default_factory=dict)
    interference: Optional[StackInterferenceReport] = None
    vram_fp16_vs_q8_0: Dict[str, object] = field(default_factory=dict)
    profile_settings: Dict[str, object] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass(frozen=True)
class ScaleSweepPoint:
    scales: Tuple[float, ...]
    kld: float
    capability_score: float
    feasible: bool = True
    pareto_optimal: bool = False
    case_name: str = ""
    vram_mib: Optional[float] = None
    tg_tok_s: Optional[float] = None


@dataclass(frozen=True)
class ParetoFrontierResult:
    max_kld: float
    adapter_names: Tuple[str, ...]
    evaluated_count: int
    feasible_count: int
    frontier: Tuple[ScaleSweepPoint, ...]
    optimal: Optional[ScaleSweepPoint]
    all_points: Tuple[ScaleSweepPoint, ...]


def parse_case_spec(raw: str) -> BenchCase:
    """Parse ``name=path@scale;path2@scale2`` into a ``BenchCase``."""
    text = (raw or "").strip()
    if "=" not in text:
        raise ValueError(
            f"Invalid --case spec {raw!r}: expected 'name=path@scale;path2@scale2'."
        )
    name, rhs = text.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid --case spec {raw!r}: case name must be non-empty.")
    specs = normalize_lora_specs(rhs.strip()) if rhs.strip() else ()
    return BenchCase(name=name, loras=specs)


def build_cases_from_stack_profiles(
    profile_names: Optional[Sequence[str]] = None,
    *,
    lora_dir: str = DEFAULT_LORA_DIR,
) -> List[BenchCase]:
    """Expand built-in ``STACK_BENCH_PROFILES`` names into ordered ``BenchCase`` objects.

    Always ensures ``base`` is first. Passing ``None`` or ``["all"]`` expands all
    registered profiles in canonical order.
    """
    requested: List[str] = []
    if profile_names is None:
        requested = list(STACK_BENCH_PROFILES.keys())
    else:
        for item in profile_names:
            for token in str(item).split(","):
                name = token.strip()
                if not name:
                    continue
                if name.lower() == "all":
                    requested.extend(STACK_BENCH_PROFILES.keys())
                else:
                    requested.append(name)
        if not requested:
            requested = list(STACK_BENCH_PROFILES.keys())

    ordered_names: List[str] = ["base"]
    seen = {"base"}
    for name in requested:
        if name not in STACK_BENCH_PROFILES:
            valid = ", ".join(STACK_BENCH_PROFILES.keys())
            raise ValueError(
                f"Unknown stack benchmark profile {name!r}. Valid profiles: {valid}, all"
            )
        if name not in seen:
            seen.add(name)
            ordered_names.append(name)

    base_dir = Path(lora_dir) if lora_dir else Path(DEFAULT_LORA_DIR)
    cases: List[BenchCase] = []
    for name in ordered_names:
        profile = STACK_BENCH_PROFILES[name]
        raw_adapters = profile.get("adapters", ())
        specs: List[LoraAdapterSpec] = []
        for entry in raw_adapters:  # type: ignore[union-attr]
            fname, scale, vram_mib = entry
            specs.append(
                LoraAdapterSpec(
                    path=str(base_dir / str(fname)),
                    scale=float(scale),
                    vram_mib=float(vram_mib),
                )
            )
        raw_env = profile.get("env")
        extra_env: Tuple[Tuple[str, str], ...] = (
            tuple((str(k), str(v)) for k, v in raw_env.items())
            if isinstance(raw_env, Mapping)
            else ()
        )
        raw_settings = profile.get("settings")
        profile_settings: Tuple[Tuple[str, object], ...] = (
            tuple((str(k), v) for k, v in raw_settings.items())
            if isinstance(raw_settings, Mapping)
            else ()
        )
        cases.append(
            BenchCase(
                name=name,
                loras=tuple(specs),
                extra_env=extra_env,
                profile_settings=profile_settings,
            )
        )
    return cases


def build_case_list(
    raw_cases: Optional[Sequence[str]],
    *,
    stack_profiles: Optional[Sequence[str]] = None,
    lora_dir: str = DEFAULT_LORA_DIR,
) -> List[BenchCase]:
    """Build ordered benchmark cases always starting with ``base`` (no LoRA)."""
    if stack_profiles:
        cases = build_cases_from_stack_profiles(stack_profiles, lora_dir=lora_dir)
        seen = {c.name for c in cases}
    else:
        cases = [BenchCase(name="base", loras=())]
        seen = {"base"}

    for raw in raw_cases or ():
        parsed = parse_case_spec(raw)
        if parsed.name == "base":
            if parsed.loras:
                raise ValueError(
                    "Case name 'base' is reserved for the no-LoRA baseline (ΔKLD=0.0)."
                )
            continue
        if parsed.name in seen:
            raise ValueError(f"Duplicate benchmark case name: {parsed.name!r}")
        seen.add(parsed.name)
        cases.append(parsed)
    return cases


def build_super_lora_merged_case(
    super_lora_path: Optional[str] = None,
    *,
    lora_dir: str = DEFAULT_LORA_DIR,
    case_name: str = SUPER_LORA_MERGED_CASE_NAME,
    scale: float = 1.0,
    vram_mib: Optional[float] = None,
) -> BenchCase:
    """Build a single-file merged Native Q8_0 Super-LoRA ``BenchCase`` for head-to-head comparison."""
    base_dir = Path(lora_dir) if lora_dir else Path(DEFAULT_LORA_DIR)
    raw_path = (super_lora_path or "").strip()
    if not raw_path or raw_path.lower() == "auto":
        resolved_path = str(base_dir / DEFAULT_SUPER_LORA_FILENAME)
    else:
        resolved_path = raw_path

    if vram_mib is not None:
        resolved_vram = float(vram_mib)
        if not math.isfinite(resolved_vram) or resolved_vram < 0.0:
            raise ValueError(f"vram_mib must be finite and >= 0.0, got {vram_mib!r}")
    elif os.path.isfile(resolved_path):
        resolved_vram = round(os.path.getsize(resolved_path) / (1024.0 * 1024.0), 2)
    else:
        # Conservative Native Q8_0 upper-bound from 394.22 MiB FP16 raw sum (34/64 = 209.43 MiB).
        resolved_vram = round(394.22 * Q8_0_VRAM_RATIO, 2)

    return BenchCase(
        name=case_name,
        loras=(
            LoraAdapterSpec(
                path=resolved_path,
                scale=float(scale),
                vram_mib=resolved_vram,
            ),
        ),
        profile_settings=(
            ("flagship_super_lora", True),
            ("super_lora_merged", True),
            ("merged_from_preset", SUPER_LORA_PRESET_NAME),
            ("source_adapter_count", 9),
            ("merge_method", "orthogonal"),
            ("svd_energy", 0.99),
            ("quantization", "Q8_0"),
            ("uncensored_preset", True),
            ("uncensored_ref", "heretic_v3"),
            ("uncensored_pillar", "heretic_v3"),
            ("zero_multi_adapter_launch_overhead", True),
        ),
    )


def build_super_lora_comparison_cases(
    super_lora_path: Optional[str] = None,
    *,
    lora_dir: str = DEFAULT_LORA_DIR,
    super_lora_vram_mib: Optional[float] = None,
    super_lora_scale: float = 1.0,
    include_base: bool = True,
) -> List[BenchCase]:
    """Build ordered comparison cases: ``base``, unmerged 9-LoRA ``all_in_one_super_lora``, and merged 1-file Q8_0."""
    cases = build_cases_from_stack_profiles([SUPER_LORA_PRESET_NAME], lora_dir=lora_dir)
    if not include_base:
        cases = [c for c in cases if c.name != "base"]
    cases.append(
        build_super_lora_merged_case(
            super_lora_path,
            lora_dir=lora_dir,
            scale=super_lora_scale,
            vram_mib=super_lora_vram_mib,
        )
    )
    return cases


def extract_strata_env_overrides(env: Mapping[str, str]) -> Dict[str, str]:
    """Return sorted ``STRATA_*`` environment variables for display/reporting."""
    # Inherited serve credentials are not benchmark parameters.
    return {
        k: env[k] for k in sorted(env)
        if k.startswith("STRATA_") and not k.endswith(("_KEY", "_TOKEN", "_PASSWORD", "_SECRET"))
    }


def _prompt_args(prompt: str) -> Tuple[str, str]:
    # mix_main.cpp has no text tokenizer: it only consumes --ids / --ids-file.
    value = (prompt or DEFAULT_PROMPT_IDS).strip()
    if _CSV_INT_RE.fullmatch(value):
        return "--ids", ",".join(tok.strip() for tok in value.split(","))
    if os.path.isfile(value):
        return "--ids-file", value
    raise ValueError("--prompt requires comma-separated token IDs or an existing IDs file; raw text is unsupported")


def build_bench_command(
    case: BenchCase,
    *,
    binary_path: str,
    model_path: str,
    ple_path: str = "",
    mtp_path: str = "",
    spec_mode: str = "auto",
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    n_gen: int = 64,
    prompt: str = DEFAULT_PROMPT_IDS,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    dump_logits_path: Optional[str] = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> BenchCommandPlan:
    """Build sanitized ``strata-mix`` CLI command and env enforcing RX 7800 XT invariants."""
    if n_gen <= 0:
        raise ValueError(f"n_gen must be positive, got {n_gen!r}")

    # Reuse mix_serve_adapter.build_mix_serve_plan as the single source of truth
    # for RX 7800 XT invariants, LoRA VRAM estimation, and Dual-OS budget math.
    serve_plan = build_mix_serve_plan(
        binary_path=binary_path,
        model_path=model_path,
        ple_path=ple_path,
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        temperature=0.0,
        enable_mtp_rejection_sampling=False,
        requested_prefill_chunk=requested_prefill_chunk,
        use_hip_graph=use_hip_graph,
        loras=case.loras,
        base_env=base_env,
    )

    argv: List[str] = [
        binary_path,
        "--model",
        model_path,
    ]
    if ple_path:
        argv.extend(["--ple", ple_path])

    argv.extend(
        [
            "--ctx",
            str(n_ctx),
            "--kv",
            serve_plan.budget.kv_format,
            "--graph",
            "1" if use_hip_graph else "0",
            "--max-tokens",
            str(n_gen),
        ]
    )

    if mtp_path:
        argv.extend(["--mtp", mtp_path, "--spec", spec_mode])
    elif "--mtp" in serve_plan.argv:
        idx = serve_plan.argv.index("--mtp")
        if idx + 1 < len(serve_plan.argv):
            argv.extend(["--mtp", serve_plan.argv[idx + 1], "--spec", spec_mode])

    argv.extend(_prompt_args(prompt))

    for spec in serve_plan.loras:
        if abs(spec.scale - 1.0) < 1e-6:
            argv.extend(["--lora", spec.path])
        else:
            argv.extend(["--lora-scaled", spec.path, f"{spec.scale:g}"])

    if dump_logits_path:
        argv.extend(["--dump-logits", dump_logits_path])

    env = dict(serve_plan.env)
    for key, val in case.extra_env:
        env[str(key)] = str(val)
    # A profile must not undo the budget step-down or override device identity.
    unset_env = tuple(dict.fromkeys((*serve_plan.unset_env, "STRATA_DRIVE_TEMP",
                                     "GPU_MAX_HW_QUEUES", "HSA_OVERRIDE_GFX_VERSION")))
    for key in unset_env:
        env.pop(key, None)
    env["STRATA_MIX_PREFILL_CHUNK"] = str(serve_plan.budget.prefill_chunk)
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(serve_plan.budget.safe_cap_mib)
    env["STRATA_HC_Q8"] = "0"
    env["STRATA_KV_FP8"] = "0"

    return BenchCommandPlan(
        case_name=case.name,
        argv=argv,
        env=env,
        unset_env=unset_env,
        budget=serve_plan.budget,
        loras=serve_plan.loras,
        logits_path=dump_logits_path,
    )


def load_fp32_logits(path: str) -> array.array:
    """Load raw little-endian FP32 logits dumped by ``strata-mix --dump-logits``."""
    with open(path, "rb") as fp:
        size = os.fstat(fp.fileno()).st_size
        if not size:
            raise ValueError(f"Logits file is empty: {path}")
        if size % 4:
            raise ValueError(f"Logits file size ({size} bytes) is not a multiple of 4 (FP32): {path}")
        # Read straight into the final array: no second vocabulary-sized bytes object.
        vals = array.array("f", [0]) * (size // 4)
        if fp.readinto(vals) != size or fp.read(1):
            raise ValueError(f"Logits file size changed during read: {path}")
    if sys.byteorder != "little":
        vals.byteswap()
    return vals


def compute_logits_kld(
    base_logits: Sequence[float],
    cand_logits: Sequence[float],
) -> LogitsComparison:
    """Compute exact numerically-stable KL-divergence ``sum p * log(p / q)``.

    Uses log-softmax over ``base_logits`` (``p``) and ``cand_logits`` (``q``),
    plus top-1 token agreement and max/mean absolute logit differences.
    """
    n = len(base_logits)
    if n == 0:
        raise ValueError("Logits sequences must be non-empty.")
    if len(cand_logits) != n:
        raise ValueError(
            f"Logits length mismatch: base={n}, cand={len(cand_logits)}"
        )

    max_b = float("-inf")
    max_c = float("-inf")
    base_top1 = 0
    cand_top1 = 0
    max_diff = 0.0
    abs_diff_sum = 0.0
    abs_diff_comp = 0.0  # Kahan/Neumaier compensation for O(1) memory

    for i, (rb, rc) in enumerate(zip(base_logits, cand_logits)):
        b = float(rb)
        c = float(rc)
        if not (math.isfinite(b) and math.isfinite(c)):
            raise ValueError(f"Non-finite logit encountered at index {i}: base={b!r}, cand={c!r}")
        if b > max_b:
            max_b = b
            base_top1 = i
        if c > max_c:
            max_c = c
            cand_top1 = i
        d = abs(b - c)
        t = abs_diff_sum + d
        abs_diff_comp += (abs_diff_sum - t) + d if abs_diff_sum >= d else (d - t) + abs_diff_sum
        abs_diff_sum = t
        if d > max_diff:
            max_diff = d

    mean_abs_diff = (abs_diff_sum + abs_diff_comp) / float(n)

    if max_diff == 0.0:
        return LogitsComparison(
            vocab_size=n,
            kld=0.0,
            base_top1=base_top1,
            cand_top1=cand_top1,
            top1_match=(base_top1 == cand_top1),
            max_logit_diff=0.0,
            mean_abs_logit_diff=0.0,
        )

    exp = math.exp
    sum_exp_b = math.fsum(exp(float(b) - max_b) for b in base_logits)
    sum_exp_c = math.fsum(exp(float(c) - max_c) for c in cand_logits)
    # Keep the log normalizers shifted. Adding the maximum back first loses
    # log(n) for tied large FP32 logits, even when both distributions agree.
    lse_b = math.log(sum_exp_b)
    lse_c = math.log(sum_exp_c)

    def _kld_gen():
        for rb, rc in zip(base_logits, cand_logits):
            log_p = (float(rb) - max_b) - lse_b
            p = exp(log_p)
            if p > 0.0:
                yield p * (log_p - ((float(rc) - max_c) - lse_c))

    kld = math.fsum(_kld_gen())
    if kld < 0.0 and kld > -1e-12:
        kld = 0.0

    return LogitsComparison(
        vocab_size=n,
        kld=kld,
        base_top1=base_top1,
        cand_top1=cand_top1,
        top1_match=(base_top1 == cand_top1),
        max_logit_diff=max_diff,
        mean_abs_logit_diff=mean_abs_diff,
    )


def compare_logits_files(base_path: str, cand_path: str) -> LogitsComparison:
    """Load two raw FP32 logit dumps and compute ΔKLD + top-1 agreement."""
    base_logits = load_fp32_logits(base_path)
    cand_logits = load_fp32_logits(cand_path)
    return compute_logits_kld(base_logits, cand_logits)


def parse_strata_mix_stdout(output: str) -> ParsedMetrics:
    """Parse PP tok/s, TG tok/s, peak VRAM MiB, and MTP acceptance from stdout/stderr."""
    pp_tok_s: Optional[float] = None
    pp_ms: Optional[float] = None
    pp_tokens: Optional[int] = None
    tg_tok_s: Optional[float] = None
    tg_ms: Optional[float] = None
    tg_tokens: Optional[int] = None
    mtp_accept_pct: Optional[float] = None
    mtp_avg_tok_round: Optional[float] = None
    pswpin_delta: Optional[int] = None
    pswpout_delta: Optional[int] = None

    m_pp = _RE_PREFILL_FULL.search(output)
    if m_pp:
        pp_tokens = int(m_pp.group(1))
        pp_ms = float(m_pp.group(2))
        pp_tok_s = float(m_pp.group(3))
    else:
        m_pp_short = _RE_PREFILL_SHORT.search(output)
        if m_pp_short:
            pp_tok_s = float(m_pp_short.group(1))

    # One child, one decode receipt. Do not splice one run's throughput
    # into a later run's memory or swap observations.
    m_tg = _RE_DECODE_FULL.search(output)
    m_tg_short = _RE_DECODE_SHORT.search(output)
    if m_tg and not m_tg_short and not _RE_DECODE_FULL.search(output, m_tg.end()):
        tg_tokens = int(m_tg.group(1))
        tg_ms = float(m_tg.group(2))
        tg_tok_s = float(m_tg.group(3))
    elif m_tg_short and not m_tg and not _RE_DECODE_SHORT.search(output, m_tg_short.end()):
        tg_tok_s = float(m_tg_short.group(1))

    m_spec = _RE_SPEC.search(output)
    if m_spec:
        mtp_avg_tok_round = float(m_spec.group(1))
        mtp_accept_pct = float(m_spec.group(2))
    else:
        m_acc = _RE_SPEC_ACCEPT_ONLY.search(output)
        if m_acc:
            mtp_accept_pct = float(m_acc.group(1))

    vram_samples: List[float] = [float(m.group(1)) for m in _RE_VRAM_USED.finditer(output)]
    vram_samples.extend(float(m.group(1)) for m in _RE_PEAK_VRAM_KV.finditer(output))
    peak_vram_mib = max(vram_samples) if vram_samples else None

    lora_vram_mib: Optional[float] = None
    total_lora_matches = list(_RE_LORA_TOTAL_VRAM.finditer(output))
    if total_lora_matches:
        lora_vram_mib = float(total_lora_matches[-1].group(1))
    else:
        gguf_matches = [float(m.group(1)) for m in _RE_GGUF_LORA_VRAM.finditer(output)]
        if gguf_matches:
            lora_vram_mib = round(math.fsum(gguf_matches), 2)

    m_ssd = _RE_ZERO_SSD.search(output)
    if m_ssd and not _RE_ZERO_SSD.search(output, m_ssd.end()):
        pswpin_delta = int(m_ssd.group(1))
        pswpout_delta = int(m_ssd.group(2))

    return ParsedMetrics(
        pp_tok_s=pp_tok_s,
        pp_ms=pp_ms,
        pp_tokens=pp_tokens,
        tg_tok_s=tg_tok_s,
        tg_ms=tg_ms,
        tg_tokens=tg_tokens,
        peak_vram_mib=peak_vram_mib,
        lora_vram_mib=lora_vram_mib,
        mtp_accept_pct=mtp_accept_pct,
        mtp_avg_tok_round=mtp_avg_tok_round,
        pswpin_delta=pswpin_delta,
        pswpout_delta=pswpout_delta,
    )


def _is_finite_number(val: object) -> bool:
    if type(val) not in (int, float):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _coerce_finite_float(val: object, label: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be a finite number, not bool ({val!r})")
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return fval


def _pct_delta(base_val: Optional[float], cand_val: Optional[float]) -> Optional[float]:
    if not (_is_finite_number(base_val) and _is_finite_number(cand_val)) or base_val == 0.0:
        return None
    return round(((float(cand_val) - float(base_val)) / float(base_val)) * 100.0, 2)


def compute_deltas_vs_base(
    base: BenchCaseResult,
    cand: BenchCaseResult,
) -> Dict[str, Optional[float]]:
    """Compute percentage deltas vs ``base`` for key throughput/VRAM/MTP metrics."""
    peak_delta_mib: Optional[float] = None
    if _is_finite_number(base.metrics.peak_vram_mib) and _is_finite_number(cand.metrics.peak_vram_mib):
        peak_delta_mib = round(float(cand.metrics.peak_vram_mib) - float(base.metrics.peak_vram_mib), 2)

    return {
        "pp_tok_s_pct": _pct_delta(base.metrics.pp_tok_s, cand.metrics.pp_tok_s),
        "tg_tok_s_pct": _pct_delta(base.metrics.tg_tok_s, cand.metrics.tg_tok_s),
        "peak_vram_mib_pct": _pct_delta(base.metrics.peak_vram_mib, cand.metrics.peak_vram_mib),
        "peak_vram_delta_mib": peak_delta_mib,
        "mtp_accept_pct_delta": (
            round(cand.metrics.mtp_accept_pct - base.metrics.mtp_accept_pct, 2)
            if (base.metrics.mtp_accept_pct is not None and cand.metrics.mtp_accept_pct is not None)
            else None
        ),
        "mtp_accept_rel_pct": _pct_delta(base.metrics.mtp_accept_pct, cand.metrics.mtp_accept_pct),
    }


def compute_fp16_vs_q8_0_vram(
    vram_mib: float,
    *,
    q8_active: bool = False,
) -> Dict[str, object]:
    """Compute exact FP16 vs Native Q8_0 VRAM using the 34/64 block-size ratio (46.88% savings).

    When ``q8_active`` is True, ``vram_mib`` is treated as already-quantized Q8_0 MiB
    and converted back to its FP16 equivalent via ``vram_mib / (34 / 64)``.
    """
    val = float(vram_mib)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"VRAM MiB must be finite and >= 0.0, got {vram_mib!r}")
    if val == 0.0:
        return {
            "fp16_vram_mib": 0.0,
            "q8_0_vram_mib": 0.0,
            "savings_mib": 0.0,
            "savings_pct": 0.0,
            "q8_0_ratio": Q8_0_VRAM_RATIO,
            "q8_active": q8_active,
        }
    if q8_active:
        q8_mib = val
        fp16_mib = val / Q8_0_VRAM_RATIO
    else:
        fp16_mib = val
        q8_mib = val * Q8_0_VRAM_RATIO
    savings_mib = fp16_mib - q8_mib
    savings_pct = (savings_mib / fp16_mib) * 100.0
    return {
        "fp16_vram_mib": round(fp16_mib, 2),
        "q8_0_vram_mib": round(q8_mib, 2),
        "savings_mib": round(savings_mib, 2),
        "savings_pct": round(savings_pct, 2),
        "q8_0_ratio": Q8_0_VRAM_RATIO,
        "q8_active": q8_active,
    }


def classify_uncensored_adapter(path: str) -> Optional[str]:
    """Classify a LoRA path as an uncensoring adapter tag, or ``None`` if not uncensoring.

    Companion repair-only adapters (e.g. ``AtomicChat-Repair``) return ``None`` so they
    are not flagged as conflicting when paired with ``AtomicChat-Uncensored``.
    """
    basename = os.path.basename(str(path or "")).strip()
    if not basename:
        return None
    if _REPAIR_ONLY_RE.search(basename):
        return None
    for tag, pattern in _UNCENSORED_ADAPTER_PATTERNS:
        if pattern.search(basename):
            return tag
    return None


def detect_double_uncensoring_conflicts(loras: Sequence[object]) -> Dict[str, object]:
    """Detect when 2+ active (scale > 0) uncensoring LoRAs are stacked simultaneously."""
    matches: List[Tuple[str, str]] = []
    for item in loras or ():
        path = ""
        scale = 1.0
        if isinstance(item, LoraAdapterSpec):
            path = item.path
            scale = float(item.scale)
        elif isinstance(item, Mapping):
            path = str(item.get("path", ""))
            raw_scale = item.get("scale", 1.0)
            scale = float(raw_scale) if raw_scale is not None else 1.0  # type: ignore[arg-type]
        elif isinstance(item, str):
            path = item
        if scale <= 0.0:
            continue
        tag = classify_uncensored_adapter(path)
        if tag is not None:
            matches.append((os.path.basename(path), tag))

    conflict = len(matches) >= 2
    warning: Optional[str] = None
    if conflict:
        names = ", ".join(m[0] for m in matches)
        warning = (
            f"Double-uncensoring conflict: {len(matches)} uncensoring adapters active "
            f"simultaneously ({names}). Keep a single uncensoring LoRA "
            f"(recommended: Heretic v3 + japanese_fix_lite)."
        )
    return {
        "conflict": conflict,
        "uncensoring_adapters": tuple(m[0] for m in matches),
        "uncensoring_tags": tuple(m[1] for m in matches),
        "warning": warning,
    }


def _extract_case_loras(entry: object) -> Sequence[object]:
    if isinstance(entry, BenchCaseResult):
        return entry.loras
    if isinstance(entry, Mapping):
        raw = entry.get("loras") or []
        return raw if isinstance(raw, Sequence) else ()
    return ()


def _extract_case_fields(
    entry: object,
) -> Tuple[str, int, Dict[str, object], Optional[Dict[str, object]]]:
    """Extract (name, adapter_count, metrics_dict, logits_comparison_dict) from BenchCaseResult or dict."""
    if isinstance(entry, BenchCaseResult):
        return (
            entry.name,
            len(entry.loras),
            asdict(entry.metrics),
            asdict(entry.logits_comparison) if entry.logits_comparison is not None else None,
        )
    if isinstance(entry, Mapping):
        name = str(entry.get("name", ""))
        loras = entry.get("loras") or []
        adapter_count = len(loras) if isinstance(loras, Sequence) else 0
        raw_metrics = entry.get("metrics")
        if isinstance(raw_metrics, ParsedMetrics):
            metrics_dict = asdict(raw_metrics)
        elif isinstance(raw_metrics, Mapping):
            metrics_dict = dict(raw_metrics)
        else:
            metrics_dict = {}
        raw_lc = entry.get("logits_comparison")
        if isinstance(raw_lc, LogitsComparison):
            lc_dict: Optional[Dict[str, object]] = asdict(raw_lc)
        elif isinstance(raw_lc, Mapping):
            lc_dict = dict(raw_lc)
        else:
            lc_dict = None
        return name, adapter_count, metrics_dict, lc_dict
    raise TypeError(f"Expected BenchCaseResult or Mapping, got {type(entry).__name__}")


def evaluate_stack_interference(
    base: object,
    cand: object,
    *,
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD,
) -> StackInterferenceReport:
    """Evaluate multi-LoRA stacking interference, ΔKLD drift, token reduction, and tok/s overhead.

    - Flags ``kld_drift_flagged=True`` when ``ΔKLD > kld_warn_threshold`` (default 0.15 nats).
    - Computes ``token_reduction_ratio = (base_tg_tokens - cand_tg_tokens) / base_tg_tokens``
      (positive means CoT/output token compression; negative means longer output).
    - Computes ``pp_tok_s_overhead_pct`` and ``tg_tok_s_overhead_pct`` as percentage throughput
      drop vs ``base`` (positive means slower / overhead; negative means faster).
    """
    if not math.isfinite(kld_warn_threshold) or kld_warn_threshold < 0.0:
        raise ValueError(
            f"kld_warn_threshold must be finite and non-negative, got {kld_warn_threshold!r}"
        )

    _base_name, _base_cnt, base_m, _base_lc = _extract_case_fields(base)
    cand_name, cand_cnt, cand_m, cand_lc = _extract_case_fields(cand)

    kld: Optional[float] = None
    top1_match: Optional[bool] = None
    if cand_lc is not None:
        if cand_lc.get("kld") is not None:
            kld = float(cand_lc["kld"])  # type: ignore[arg-type]
        if cand_lc.get("top1_match") is not None:
            top1_match = bool(cand_lc["top1_match"])

    kld_drift_flagged = kld is not None and kld > kld_warn_threshold

    base_tg_tokens = (
        int(base_m["tg_tokens"]) if base_m.get("tg_tokens") is not None else None  # type: ignore[arg-type]
    )
    cand_tg_tokens = (
        int(cand_m["tg_tokens"]) if cand_m.get("tg_tokens") is not None else None  # type: ignore[arg-type]
    )
    token_reduction_ratio: Optional[float] = None
    token_reduction_pct: Optional[float] = None
    if base_tg_tokens is not None and cand_tg_tokens is not None and base_tg_tokens > 0:
        raw_ratio = (base_tg_tokens - cand_tg_tokens) / float(base_tg_tokens)
        token_reduction_ratio = round(raw_ratio, 4)
        token_reduction_pct = round(raw_ratio * 100.0, 2)

    base_pp = float(base_m["pp_tok_s"]) if base_m.get("pp_tok_s") is not None else None  # type: ignore[arg-type]
    cand_pp = float(cand_m["pp_tok_s"]) if cand_m.get("pp_tok_s") is not None else None  # type: ignore[arg-type]
    pp_overhead_pct: Optional[float] = None
    if base_pp is not None and cand_pp is not None and base_pp > 0.0:
        pp_overhead_pct = round(((base_pp - cand_pp) / base_pp) * 100.0, 2)

    base_tg = float(base_m["tg_tok_s"]) if base_m.get("tg_tok_s") is not None else None  # type: ignore[arg-type]
    cand_tg = float(cand_m["tg_tok_s"]) if cand_m.get("tg_tok_s") is not None else None  # type: ignore[arg-type]
    tg_overhead_pct: Optional[float] = None
    if base_tg is not None and cand_tg is not None and base_tg > 0.0:
        tg_overhead_pct = round(((base_tg - cand_tg) / base_tg) * 100.0, 2)

    uncensored_check = detect_double_uncensoring_conflicts(_extract_case_loras(cand))
    double_uncensoring_flagged = bool(uncensored_check["conflict"])
    uncensoring_adapters: Tuple[str, ...] = tuple(uncensored_check["uncensoring_adapters"])  # type: ignore[arg-type]

    warnings: List[str] = []
    if kld_drift_flagged and kld is not None:
        warnings.append(
            f"Excessive ΔKLD drift: {kld:.6f} nats > threshold {kld_warn_threshold:.4f} nats"
        )
    if double_uncensoring_flagged and uncensored_check["warning"]:
        warnings.append(str(uncensored_check["warning"]))

    if warnings:
        status = "WARN"
    elif (
        kld is not None
        or token_reduction_ratio is not None
        or pp_overhead_pct is not None
        or tg_overhead_pct is not None
    ):
        status = "PASS"
    else:
        status = "N/A"

    return StackInterferenceReport(
        case_name=cand_name,
        adapter_count=cand_cnt,
        kld=kld,
        kld_warn_threshold=kld_warn_threshold,
        kld_drift_flagged=kld_drift_flagged,
        top1_match=top1_match,
        base_tg_tokens=base_tg_tokens,
        cand_tg_tokens=cand_tg_tokens,
        token_reduction_ratio=token_reduction_ratio,
        token_reduction_pct=token_reduction_pct,
        pp_tok_s_overhead_pct=pp_overhead_pct,
        tg_tok_s_overhead_pct=tg_overhead_pct,
        double_uncensoring_flagged=double_uncensoring_flagged,
        uncensoring_adapters=uncensoring_adapters,
        status=status,
        warnings=tuple(warnings),
    )


def _fmt_metric_with_delta(
    val: Optional[float],
    delta_pct: Optional[float],
    *,
    decimals: int = 1,
    suffix: str = "",
    is_base: bool = False,
) -> str:
    if val is None:
        return "-"
    base_str = f"{val:.{decimals}f}{suffix}"
    if is_base or delta_pct is None:
        return base_str
    return f"{base_str} ({delta_pct:+.2f}%)"



def generate_scale_grid(
    num_adapters: int,
    scale_values: Sequence[float] = DEFAULT_SWEEP_GRID,
    *,
    per_adapter_grids: Optional[Sequence[Sequence[float]]] = None,
    max_combinations: int = DEFAULT_MAX_SWEEP_COMBINATIONS,
) -> List[Tuple[float, ...]]:
    """Generate a deterministic grid of non-negative LoRA scale combinations."""
    if num_adapters <= 0:
        raise ValueError(f"num_adapters must be positive, got {num_adapters!r}")
    if max_combinations <= 0:
        raise ValueError(f"max_combinations must be positive, got {max_combinations!r}")

    if per_adapter_grids is not None:
        if len(per_adapter_grids) != num_adapters:
            raise ValueError(
                f"per_adapter_grids length ({len(per_adapter_grids)}) must match "
                f"num_adapters ({num_adapters})"
            )
        axes: List[Tuple[float, ...]] = []
        for idx, axis in enumerate(per_adapter_grids):
            cleaned = _validate_scale_axis(axis, axis_name=f"adapter[{idx}]")
            axes.append(cleaned)
    else:
        cleaned_axis = _validate_scale_axis(scale_values, axis_name="scale_values")
        axes = [cleaned_axis for _ in range(num_adapters)]

    total = 1
    for axis in axes:
        total *= len(axis)
        if total > max_combinations:
            raise ValueError(
                f"Scale sweep grid has > {max_combinations} combinations "
                f"(num_adapters={num_adapters}). Use per-adapter grids "
                f"('a1,a2;b1,b2'), uniform multipliers ('uniform:0.5,0.75,1.0'), "
                f"or fewer values per adapter."
            )

    return [tuple(float(x) for x in combo) for combo in itertools.product(*axes)]


def _validate_scale_axis(values: Sequence[float], *, axis_name: str) -> Tuple[float, ...]:
    if not values:
        raise ValueError(f"Scale grid axis {axis_name!r} must be non-empty.")
    cleaned: List[float] = []
    seen: set[float] = set()
    for raw in values:
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"Scale values in {axis_name!r} must be finite and >= 0.0, got {raw!r}"
            )
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    return tuple(cleaned)


def parse_sweep_scales_spec(
    raw: str,
    base_scales: Sequence[float],
    *,
    max_combinations: int = DEFAULT_MAX_SWEEP_COMBINATIONS,
) -> List[Tuple[float, ...]]:
    """Parse CLI ``--sweep-scales`` spec into concrete scale vectors.

    Supported formats:
    - ``"default"`` -> uniform grid ``(0.0, 0.5, 1.0)`` (or uniform multipliers if
      ``3**N > max_combinations``).
    - ``"uniform:0.5,0.75,1.0"`` -> multiplies ``base_scales`` element-wise by each factor.
    - ``"0.5,0.8,1.0"`` -> Cartesian product across all adapters (falls back to uniform
      multipliers if ``len(vals)**N > max_combinations`` and ``N > 4``).
    - ``"0.8,1.0;0.4,0.8"`` -> per-adapter semicolon-separated grids.
    """
    num_adapters = len(base_scales)
    if num_adapters <= 0:
        raise ValueError("Cannot sweep scales on an empty LoRA stack (0 adapters).")

    text = (raw or "").strip()
    if not text or text.lower() == "default":
        if len(DEFAULT_SWEEP_GRID) ** num_adapters <= max_combinations:
            return generate_scale_grid(
                num_adapters, DEFAULT_SWEEP_GRID, max_combinations=max_combinations
            )
        factors = (0.0, 0.25, 0.5, 0.75, 1.0)
        return [
            tuple(round(float(s) * f, 4) for s in base_scales)
            for f in factors
        ]

    if text.lower().startswith("uniform:"):
        rhs = text.split(":", 1)[1].strip()
        factors_list = _validate_scale_axis(
            [float(tok.strip()) for tok in rhs.split(",") if tok.strip()],
            axis_name="uniform",
        )
        return [
            tuple(round(float(s) * f, 4) for s in base_scales)
            for f in factors_list
        ]

    if ";" in text:
        parts = [p.strip() for p in text.split(";")]
        per_adapter = [
            [float(tok.strip()) for tok in p.split(",") if tok.strip()]
            for p in parts
        ]
        return generate_scale_grid(
            num_adapters,
            per_adapter_grids=per_adapter,
            max_combinations=max_combinations,
        )

    axis_vals = [float(tok.strip()) for tok in text.split(",") if tok.strip()]
    cleaned_axis = _validate_scale_axis(axis_vals, axis_name="sweep_scales")
    if len(cleaned_axis) ** num_adapters <= max_combinations:
        return generate_scale_grid(
            num_adapters, cleaned_axis, max_combinations=max_combinations
        )
    return [
        tuple(round(float(s) * f, 4) for s in base_scales)
        for f in cleaned_axis
    ]


def _coerce_sweep_point(raw: object) -> ScaleSweepPoint:
    if isinstance(raw, ScaleSweepPoint):
        scales = tuple(float(s) for s in raw.scales)
        kld = float(raw.kld)
        cap = float(raw.capability_score)
        case_name = raw.case_name
        vram_mib = raw.vram_mib
        tg_tok_s = raw.tg_tok_s
    elif isinstance(raw, Mapping):
        raw_scales = raw.get("scales")
        if not isinstance(raw_scales, Sequence) or isinstance(raw_scales, (str, bytes)):
            raise ValueError(f"Sweep point 'scales' must be a sequence of floats, got {raw_scales!r}")
        scales = tuple(float(s) for s in raw_scales)
        kld = float(raw["kld"])  # type: ignore[arg-type]
        cap = float(raw["capability_score"])  # type: ignore[arg-type]
        case_name = str(raw.get("case_name", ""))
        vram_mib = float(raw["vram_mib"]) if raw.get("vram_mib") is not None else None  # type: ignore[arg-type]
        tg_tok_s = float(raw["tg_tok_s"]) if raw.get("tg_tok_s") is not None else None  # type: ignore[arg-type]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 3:
        raw_scales, raw_kld, raw_cap = raw
        if not isinstance(raw_scales, Sequence) or isinstance(raw_scales, (str, bytes)):
            raise ValueError(f"Sweep tuple first element must be a scale sequence, got {raw_scales!r}")
        scales = tuple(float(s) for s in raw_scales)
        kld = float(raw_kld)
        cap = float(raw_cap)
        case_name = ""
        vram_mib = None
        tg_tok_s = None
    else:
        raise TypeError(
            f"Unsupported sweep candidate type {type(raw).__name__}; "
            "expected ScaleSweepPoint, Mapping, or (scales, kld, capability_score) tuple."
        )

    if not math.isfinite(kld) or kld < 0.0:
        raise ValueError(f"ΔKLD must be finite and >= 0.0, got {kld!r}")
    if not math.isfinite(cap):
        raise ValueError(f"capability_score must be finite, got {cap!r}")
    if vram_mib is not None and not _is_finite_number(vram_mib):
        raise ValueError(f"vram_mib must be finite, got {vram_mib!r}")
    if tg_tok_s is not None and not _is_finite_number(tg_tok_s):
        raise ValueError(f"tg_tok_s must be finite, got {tg_tok_s!r}")
    for s in scales:
        if not math.isfinite(s) or s < 0.0:
            raise ValueError(f"Scale values must be finite and >= 0.0, got {s!r}")

    return ScaleSweepPoint(
        scales=scales,
        kld=kld,
        capability_score=cap,
        case_name=case_name,
        vram_mib=vram_mib,
        tg_tok_s=tg_tok_s,
    )


def compute_kld_pareto_frontier(
    candidates: Optional[Sequence[object]] = None,
    *,
    scale_grid: Optional[Sequence[Sequence[float]]] = None,
    evaluator: Optional[Callable[[Tuple[float, ...]], object]] = None,
    max_kld: float = DEFAULT_MAX_KLD,
    adapter_names: Sequence[str] = (),
) -> ParetoFrontierResult:
    """Compute the KLD-Pareto frontier over LoRA scale combinations under ``max_kld``.

    Minimizes ``ΔKLD`` (nats) while maximizing ``capability_score`` across all
    feasible candidates satisfying ``kld <= max_kld`` (default ``0.15`` nats).

    Accepts either:
    - ``candidates``: pre-evaluated ``ScaleSweepPoint`` / dict / ``(scales, kld, capability_score)`` items, OR
    - ``scale_grid`` + ``evaluator``: evaluates each scale vector via ``evaluator(scales)``
      returning ``(kld, capability_score)``, a dict, or a ``ScaleSweepPoint``.
    """
    if not _is_finite_number(max_kld) or max_kld < 0.0:
        raise ValueError(f"max_kld must be finite and >= 0.0, got {max_kld!r}")

    raw_points: List[ScaleSweepPoint] = []
    if candidates is not None:
        for item in candidates:
            raw_points.append(_coerce_sweep_point(item))
    elif scale_grid is not None and evaluator is not None:
        for vec in scale_grid:
            scales = tuple(float(s) for s in vec)
            eval_out = evaluator(scales)
            if isinstance(eval_out, ScaleSweepPoint):
                raw_points.append(_coerce_sweep_point(eval_out))
            elif isinstance(eval_out, Mapping):
                merged = dict(eval_out)
                merged.setdefault("scales", scales)
                raw_points.append(_coerce_sweep_point(merged))
            elif isinstance(eval_out, Sequence) and not isinstance(eval_out, (str, bytes)) and len(eval_out) == 2:
                raw_points.append(_coerce_sweep_point((scales, eval_out[0], eval_out[1])))
            else:
                raise TypeError(
                    "evaluator(scales) must return (kld, capability_score), a Mapping, or ScaleSweepPoint."
                )
    else:
        raise ValueError(
            "Provide either 'candidates' or both 'scale_grid' and 'evaluator'."
        )

    feasible_indices = [i for i, p in enumerate(raw_points) if p.kld <= max_kld]

    # Non-dominated set over feasible points: minimize kld, maximize capability_score.
    pareto_indices: set[int] = set()
    for i in feasible_indices:
        pi = raw_points[i]
        dominated = False
        for j in feasible_indices:
            if i == j:
                continue
            pj = raw_points[j]
            if (
                pj.kld <= pi.kld
                and pj.capability_score >= pi.capability_score
                and (pj.kld < pi.kld or pj.capability_score > pi.capability_score)
            ):
                dominated = True
                break
        if not dominated:
            pareto_indices.add(i)

    annotated: List[ScaleSweepPoint] = []
    for idx, p in enumerate(raw_points):
        is_feas = p.kld <= max_kld
        is_pareto = idx in pareto_indices
        annotated.append(
            ScaleSweepPoint(
                scales=p.scales,
                kld=p.kld,
                capability_score=p.capability_score,
                feasible=is_feas,
                pareto_optimal=is_pareto,
                case_name=p.case_name,
                vram_mib=p.vram_mib,
                tg_tok_s=p.tg_tok_s,
            )
        )

    frontier = sorted(
        (p for p in annotated if p.pareto_optimal),
        key=lambda p: (p.kld, -p.capability_score, sum(s * s for s in p.scales)),
    )

    optimal: Optional[ScaleSweepPoint] = None
    if frontier:
        # Select highest capability_score under max_kld; tie-break by lowest KLD then lowest L2 scale norm.
        optimal = max(
            frontier,
            key=lambda p: (p.capability_score, -p.kld, -sum(s * s for s in p.scales)),
        )

    return ParetoFrontierResult(
        max_kld=max_kld,
        adapter_names=tuple(str(n) for n in adapter_names),
        evaluated_count=len(annotated),
        feasible_count=len(feasible_indices),
        frontier=tuple(frontier),
        optimal=optimal,
        all_points=tuple(annotated),
    )


def build_sweep_cases(
    template_case: BenchCase,
    scale_vectors: Sequence[Sequence[float]],
) -> List[BenchCase]:
    """Expand a template LoRA stack into ordered sweep ``BenchCase`` objects starting with ``base``."""
    cases: List[BenchCase] = [BenchCase(name="base", loras=())]
    n_adapters = len(template_case.loras)
    for idx, vec in enumerate(scale_vectors):
        if len(vec) != n_adapters:
            raise ValueError(
                f"Scale vector length ({len(vec)}) does not match adapter count ({n_adapters})"
            )
        active_loras: List[LoraAdapterSpec] = []
        for spec, scale in zip(template_case.loras, vec):
            s = float(scale)
            if s > 0.0:
                active_loras.append(
                    LoraAdapterSpec(
                        path=spec.path,
                        scale=s,
                        vram_mib=spec.vram_mib,
                    )
                )
        scale_tag = "_".join(f"{float(s):g}" for s in vec)
        cases.append(
            BenchCase(
                name=f"sweep_{idx:03d}_{scale_tag}",
                loras=tuple(active_loras),
                extra_env=template_case.extra_env,
                profile_settings=template_case.profile_settings,
            )
        )
    return cases


def estimate_case_capability_score(
    entry: Mapping[str, object],
    *,
    base_entry: Optional[Mapping[str, object]] = None,
) -> float:
    """Compute a deterministic capability score proxy in ``[0, 1+]`` from benchmark metrics."""
    score = 0.0
    lc = entry.get("logits_comparison")
    if isinstance(lc, Mapping):
        if lc.get("top1_match"):
            score += 0.5
        kld_val = lc.get("kld")
        if kld_val is not None:
            score += max(0.0, 0.25 * (1.0 - min(float(kld_val), 1.0)))  # type: ignore[arg-type]

    inf = entry.get("interference")
    if isinstance(inf, Mapping):
        tr = inf.get("token_reduction_ratio")
        if tr is not None:
            score += max(-0.25, min(0.25, float(tr)))  # type: ignore[arg-type]

    metrics = entry.get("metrics")
    base_metrics = base_entry.get("metrics") if isinstance(base_entry, Mapping) else None
    if isinstance(metrics, Mapping) and isinstance(base_metrics, Mapping):
        base_tg = base_metrics.get("tg_tok_s")
        cand_tg = metrics.get("tg_tok_s")
        if base_tg is not None and cand_tg is not None and float(base_tg) > 0.0:  # type: ignore[arg-type]
            score += 0.25 * min(1.5, float(cand_tg) / float(base_tg))  # type: ignore[arg-type]

    return round(score, 6)


def _pareto_result_to_dict(pareto: ParetoFrontierResult) -> Dict[str, object]:
    return {
        "max_kld": pareto.max_kld,
        "adapter_names": list(pareto.adapter_names),
        "evaluated_count": pareto.evaluated_count,
        "feasible_count": pareto.feasible_count,
        "optimal": asdict(pareto.optimal) if pareto.optimal is not None else None,
        "frontier": [asdict(p) for p in pareto.frontier],
        "all_points": [asdict(p) for p in pareto.all_points],
    }


def _format_q8_savings_cell(entry: Mapping[str, object]) -> str:
    """Format native Q8_0 VRAM savings (MiB) for a benchmark case."""
    budget = entry.get("budget")
    metrics = entry.get("metrics")
    lora_mib: Optional[float] = None
    if isinstance(metrics, Mapping) and metrics.get("lora_vram_mib") is not None:
        lora_mib = float(metrics["lora_vram_mib"])  # type: ignore[arg-type]
    elif isinstance(budget, Mapping) and budget.get("lora_vram_mib") is not None:
        lora_mib = float(budget["lora_vram_mib"])  # type: ignore[arg-type]
    else:
        loras = entry.get("loras") or []
        if isinstance(loras, Sequence) and loras:
            vram_vals = [
                float(item["vram_mib"])  # type: ignore[arg-type]
                for item in loras
                if isinstance(item, Mapping) and item.get("vram_mib") is not None
            ]
            if vram_vals:
                lora_mib = sum(vram_vals)

    if lora_mib is None or lora_mib <= 0.0:
        return "0.0"

    ps = entry.get("profile_settings")
    env_ov = entry.get("env_overrides")
    is_q8_active = (
        isinstance(ps, Mapping) and str(ps.get("quantization", "")).upper() == "Q8_0"
    ) or (
        isinstance(env_ov, Mapping) and str(env_ov.get("STRATA_LORA_Q8_0", "")) == "1"
    )
    if is_q8_active:
        fp16_equiv = lora_mib / Q8_0_VRAM_RATIO
        saved = fp16_equiv - lora_mib
        return f"-{saved:.1f} (active)"
    saved = lora_mib * (1.0 - Q8_0_VRAM_RATIO)
    return f"-{saved:.1f} (proj.)"


def _format_zero_ssd_cell(entry: Mapping[str, object]) -> str:
    """Format 0-SSD invariant status from measured swap deltas or env enforcement."""
    metrics = entry.get("metrics")
    if isinstance(metrics, Mapping):
        pin = metrics.get("pswpin_delta")
        pout = metrics.get("pswpout_delta")
        if pin is not None and pout is not None:
            pin_i = int(pin)  # type: ignore[arg-type]
            pout_i = int(pout)  # type: ignore[arg-type]
            if pin_i == 0 and pout_i == 0:
                return "PASS (0/0)"
            return f"WARN ({pin_i}/{pout_i})"
    unset_vars = entry.get("unset_env") or []
    env_ov = entry.get("env_overrides") or {}
    if (
        isinstance(unset_vars, Sequence)
        and "STRATA_DRIVE_TEMP" in unset_vars
        and (not isinstance(env_ov, Mapping) or "STRATA_DRIVE_TEMP" not in env_ov)
    ):
        return "ENFORCED"
    return "N/A"


def render_compounding_report(
    report: Mapping[str, object],
    *,
    pareto: Optional[ParetoFrontierResult] = None,
) -> str:
    """Render a grounded multi-LoRA Markdown report highlighting tok/s, peak VRAM, Q8_0 savings, ΔKLD, and 0-SSD status."""
    meta = report.get("meta", {})
    assert isinstance(meta, Mapping)
    cases = report.get("cases", [])
    assert isinstance(cases, Sequence)

    safe_cap = float(meta.get("safe_cap_mib", 0.0))  # type: ignore[arg-type]
    safety_margin = float(meta.get("safety_margin_mib", PEAK_VRAM_SAFETY_MARGIN_MIB))  # type: ignore[arg-type]
    kld_limit = float(meta.get("kld_warn_threshold", DEFAULT_MAX_KLD))  # type: ignore[arg-type]

    lines: List[str] = [
        "# RX 7800 XT Multi-LoRA Stack Benchmark Report",
        "",
        (
            f"- **OS Profile**: `{meta.get('os_profile')}` "
            f"(Dual-OS safe cap `{safe_cap:.0f} MiB`, safety margin `{safety_margin:.0f} MiB`)"
        ),
        (
            f"- **Config**: `ctx={meta.get('ctx')}`, `kv={meta.get('kv')}`, "
            f"`n_gen={meta.get('n_gen')}`, `dry_run={meta.get('dry_run')}`, "
            f"`max_kld={kld_limit:.3f} nats`"
        ),
        "- **Hard Invariants**: `0-SSD (unset STRATA_DRIVE_TEMP)`, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`",
    ]

    # Surface stack profile settings if present in any case
    for entry in cases:
        if not isinstance(entry, Mapping):
            continue
        ps = entry.get("profile_settings")
        if isinstance(ps, Mapping) and ps:
            settings_desc = ", ".join(f"`{k}={v}`" for k, v in ps.items())
            lines.append(f"- **Stack Profile (`{entry.get('name')}`)**: {settings_desc}")

    lines.extend(
        [
            "",
            "## Measured Throughput, Peak VRAM, Q8_0 Savings, ΔKLD & 0-SSD Summary",
            "",
            (
                "| Case | Adapters | PP tok/s (Δ%) | TG tok/s (Δ%) | "
                "Peak VRAM (MiB) | VRAM Headroom (MiB) | Q8_0 Savings (MiB) | Margin | ΔKLD (nats) | KLD Status | 0-SSD |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|:---:|",
        ]
    )

    for entry in cases:
        assert isinstance(entry, Mapping)
        name = str(entry["name"])
        is_base = name == "base"
        loras = entry.get("loras") or []
        adapter_cnt = len(loras) if isinstance(loras, Sequence) else 0

        metrics = entry.get("metrics") or {}
        deltas = entry.get("deltas_vs_base") or {}
        budget = entry.get("budget") or {}
        assert isinstance(metrics, Mapping)
        assert isinstance(deltas, Mapping)
        assert isinstance(budget, Mapping)

        pp_cell = _fmt_metric_with_delta(
            metrics.get("pp_tok_s"), deltas.get("pp_tok_s_pct"), decimals=1, is_base=is_base  # type: ignore[arg-type]
        )
        tg_cell = _fmt_metric_with_delta(
            metrics.get("tg_tok_s"), deltas.get("tg_tok_s_pct"), decimals=2, is_base=is_base  # type: ignore[arg-type]
        )

        measured_peak = metrics.get("peak_vram_mib")
        est_peak = budget.get("estimated_peak_mib")
        if measured_peak is not None:
            peak_val = float(measured_peak)  # type: ignore[arg-type]
            peak_cell = f"{peak_val:.1f}"
        elif est_peak is not None:
            peak_val = float(est_peak)  # type: ignore[arg-type]
            peak_cell = f"{peak_val:.1f} (est.)"
        else:
            peak_val = None
            peak_cell = "-"

        if peak_val is not None and safe_cap > 0.0:
            headroom = safe_cap - peak_val
            headroom_cell = f"{headroom:+.1f}"
            margin_cell = "PASS" if headroom >= safety_margin else "WARN"
        else:
            headroom_cell = "-"
            margin_cell = "N/A"

        q8_savings_cell = _format_q8_savings_cell(entry)
        zero_ssd_cell = _format_zero_ssd_cell(entry)

        lc = entry.get("logits_comparison")
        if isinstance(lc, Mapping) and lc.get("kld") is not None:
            kld_val = float(lc["kld"])  # type: ignore[arg-type]
            kld_cell = f"{kld_val:.6f}"
            kld_status = "PASS" if kld_val <= kld_limit else "WARN"
        elif is_base:
            kld_cell = "0.000000"
            kld_status = "PASS"
        else:
            kld_cell = "-"
            kld_status = "N/A"

        lines.append(
            f"| `{name}` | {adapter_cnt} | {pp_cell} | {tg_cell} | "
            f"{peak_cell} | {headroom_cell} | {q8_savings_cell} | {margin_cell} | "
            f"{kld_cell} | {kld_status} | {zero_ssd_cell} |"
        )

    _append_report_footer_sections(lines, report, cases, pareto=pareto)
    return "\n".join(lines).rstrip() + "\n"


def _append_report_footer_sections(
    lines: List[str],
    report: Mapping[str, object],
    cases: Sequence[object],
    *,
    pareto: Optional[ParetoFrontierResult] = None,
) -> None:
    """Append optional Pareto sweep, Super-LoRA comparison, and uncensored reference sections."""
    pareto_dict: Optional[Mapping[str, object]] = None
    if pareto is not None:
        pareto_dict = _pareto_result_to_dict(pareto)
    elif isinstance(report.get("pareto_sweep"), Mapping):
        pareto_dict = report["pareto_sweep"]  # type: ignore[assignment]
    if pareto_dict is not None:
        lines.extend(_render_pareto_section_lines(pareto_dict))

    super_lora_comp = report.get("super_lora_comparison")
    if not isinstance(super_lora_comp, Mapping):
        super_lora_comp = compare_super_lora_vs_unmerged(report)
    if isinstance(super_lora_comp, Mapping):
        lines.extend(_render_super_lora_comparison_lines(super_lora_comp))

    has_uncensored_preset = any(
        isinstance(entry, Mapping)
        and isinstance(entry.get("profile_settings"), Mapping)
        and entry["profile_settings"].get("uncensored_preset")
        for entry in cases
    )
    if has_uncensored_preset:
        lines.append("")
        lines.append(render_uncensored_reference_markdown().rstrip())


def _render_pareto_section_lines(pareto_dict: Mapping[str, object]) -> List[str]:
    max_kld_val = float(pareto_dict.get("max_kld", DEFAULT_MAX_KLD))  # type: ignore[arg-type]
    evaluated = int(pareto_dict.get("evaluated_count", 0))  # type: ignore[arg-type]
    feasible = int(pareto_dict.get("feasible_count", 0))  # type: ignore[arg-type]
    optimal = pareto_dict.get("optimal")
    frontier = pareto_dict.get("frontier") or []

    lines: List[str] = [
        "",
        f"## KLD-Pareto Scale Sweep Frontier (max ΔKLD <= {max_kld_val:.3f} nats)",
        "",
        f"- **Evaluated**: `{evaluated}` combinations (`{feasible}` feasible under `{max_kld_val:.3f} nats`)",
    ]
    if isinstance(optimal, Mapping):
        opt_scales = ", ".join(f"{float(s):g}" for s in (optimal.get("scales") or []))
        lines.append(
            f"- **Pareto-Optimal Scale Vector**: `[{opt_scales}]` "
            f"(ΔKLD=`{float(optimal['kld']):.6f} nats`, capability=`{float(optimal['capability_score']):.4f}`)"
        )
    else:
        lines.append("- **Pareto-Optimal Scale Vector**: `(none feasible under max_kld)`")

    if isinstance(frontier, Sequence) and frontier:
        lines.extend(
            [
                "",
                "| Scales | ΔKLD (nats) | Capability Score | Selected |",
                "|---|---:|---:|:---:|",
            ]
        )
        opt_scales_tuple = (
            tuple(float(s) for s in optimal["scales"])
            if isinstance(optimal, Mapping) and optimal.get("scales") is not None
            else None
        )
        for pt in frontier:
            if not isinstance(pt, Mapping):
                continue
            pt_scales = tuple(float(s) for s in (pt.get("scales") or []))
            scales_str = "[" + ", ".join(f"{s:g}" for s in pt_scales) + "]"
            is_sel = opt_scales_tuple is not None and pt_scales == opt_scales_tuple
            lines.append(
                f"| `{scales_str}` | {float(pt['kld']):.6f} | "
                f"{float(pt['capability_score']):.4f} | {'OPTIMAL' if is_sel else '-'} |"
            )

    return lines


def compare_super_lora_vs_unmerged(
    report: Mapping[str, object],
    *,
    unmerged_case_name: str = SUPER_LORA_PRESET_NAME,
    merged_case_name: str = SUPER_LORA_MERGED_CASE_NAME,
) -> Optional[Dict[str, object]]:
    """Compare the unmerged 9-LoRA ``all_in_one_super_lora`` stack vs a merged 1-file Q8_0 Super-LoRA."""
    cases = report.get("cases")
    if not isinstance(cases, Sequence):
        return None
    by_name: Dict[str, Mapping[str, object]] = {}
    for entry in cases:
        if isinstance(entry, Mapping) and entry.get("name"):
            by_name[str(entry["name"])] = entry
    unmerged = by_name.get(unmerged_case_name)
    merged = by_name.get(merged_case_name)
    if unmerged is None or merged is None:
        return None

    def _get_lora_vram(entry: Mapping[str, object]) -> Optional[float]:
        metrics = entry.get("metrics")
        if isinstance(metrics, Mapping) and metrics.get("lora_vram_mib") is not None:
            return float(metrics["lora_vram_mib"])  # type: ignore[arg-type]
        budget = entry.get("budget")
        if isinstance(budget, Mapping) and budget.get("lora_vram_mib") is not None:
            return float(budget["lora_vram_mib"])  # type: ignore[arg-type]
        return None

    def _get_peak_vram(entry: Mapping[str, object]) -> Optional[float]:
        metrics = entry.get("metrics")
        if isinstance(metrics, Mapping) and metrics.get("peak_vram_mib") is not None:
            return float(metrics["peak_vram_mib"])  # type: ignore[arg-type]
        budget = entry.get("budget")
        if isinstance(budget, Mapping) and budget.get("estimated_peak_mib") is not None:
            return float(budget["estimated_peak_mib"])  # type: ignore[arg-type]
        return None

    def _get_metric(entry: Mapping[str, object], key: str) -> Optional[float]:
        metrics = entry.get("metrics")
        if isinstance(metrics, Mapping) and metrics.get(key) is not None:
            return float(metrics[key])  # type: ignore[arg-type]
        return None

    def _get_kld(entry: Mapping[str, object]) -> Optional[float]:
        lc = entry.get("logits_comparison")
        if isinstance(lc, Mapping) and lc.get("kld") is not None:
            return float(lc["kld"])  # type: ignore[arg-type]
        return None

    unmerged_loras = unmerged.get("loras") or []
    merged_loras = merged.get("loras") or []
    unmerged_cnt = len(unmerged_loras) if isinstance(unmerged_loras, Sequence) else 0
    merged_cnt = len(merged_loras) if isinstance(merged_loras, Sequence) else 0

    u_lora_vram = _get_lora_vram(unmerged)
    m_lora_vram = _get_lora_vram(merged)
    lora_vram_delta = (
        round(m_lora_vram - u_lora_vram, 2)
        if (u_lora_vram is not None and m_lora_vram is not None)
        else None
    )
    lora_vram_savings_pct = (
        round(((u_lora_vram - m_lora_vram) / u_lora_vram) * 100.0, 2)
        if (u_lora_vram is not None and m_lora_vram is not None and u_lora_vram > 0.0)
        else None
    )

    u_peak = _get_peak_vram(unmerged)
    m_peak = _get_peak_vram(merged)
    peak_delta = round(m_peak - u_peak, 2) if (u_peak is not None and m_peak is not None) else None

    u_pp = _get_metric(unmerged, "pp_tok_s")
    m_pp = _get_metric(merged, "pp_tok_s")
    pp_speedup_pct = _pct_delta(u_pp, m_pp)

    u_tg = _get_metric(unmerged, "tg_tok_s")
    m_tg = _get_metric(merged, "tg_tok_s")
    tg_speedup_pct = _pct_delta(u_tg, m_tg)

    u_kld = _get_kld(unmerged)
    m_kld = _get_kld(merged)
    kld_delta = round(m_kld - u_kld, 6) if (u_kld is not None and m_kld is not None) else None

    u_inf = unmerged.get("interference") if isinstance(unmerged.get("interference"), Mapping) else {}
    m_inf = merged.get("interference") if isinstance(merged.get("interference"), Mapping) else {}
    double_uncensored = bool(u_inf.get("double_uncensoring_flagged")) or bool(
        m_inf.get("double_uncensoring_flagged")
    )

    return {
        "unmerged_case": unmerged_case_name,
        "merged_case": merged_case_name,
        "unmerged_adapter_count": unmerged_cnt,
        "merged_adapter_count": merged_cnt,
        "adapter_slot_reduction": max(0, unmerged_cnt - merged_cnt),
        "batch_max_slots": MIX_LORA_BATCH_MAX_SLOTS,
        "unmerged_lora_vram_mib": u_lora_vram,
        "merged_lora_vram_mib": m_lora_vram,
        "lora_vram_delta_mib": lora_vram_delta,
        "lora_vram_savings_pct": lora_vram_savings_pct,
        "unmerged_peak_vram_mib": u_peak,
        "merged_peak_vram_mib": m_peak,
        "peak_vram_delta_mib": peak_delta,
        "unmerged_pp_tok_s": u_pp,
        "merged_pp_tok_s": m_pp,
        "pp_speedup_pct": pp_speedup_pct,
        "unmerged_tg_tok_s": u_tg,
        "merged_tg_tok_s": m_tg,
        "tg_speedup_pct": tg_speedup_pct,
        "unmerged_kld": u_kld,
        "merged_kld": m_kld,
        "kld_delta": kld_delta,
        "double_uncensoring_flagged": double_uncensored,
        "uncensored_pillar": "heretic_v3",
        "build_command": SUPER_LORA_BUILD_COMMAND,
    }


def _render_super_lora_comparison_lines(comp: Mapping[str, object]) -> List[str]:
    def _fmt_opt(val: object, decimals: int = 2, suffix: str = "") -> str:
        if val is None:
            return "-"
        return f"{float(val):.{decimals}f}{suffix}"  # type: ignore[arg-type]

    def _fmt_signed(val: object, decimals: int = 2, suffix: str = "") -> str:
        if val is None:
            return "-"
        return f"{float(val):+.{decimals}f}{suffix}"  # type: ignore[arg-type]

    lines: List[str] = [
        "",
        "## All-In-One Super-LoRA Comparison (Unmerged 9-LoRA Stack vs Merged 1-File Q8_0)",
        "",
        (
            f"- **Flagship Build Workflow**: `{comp.get('build_command', SUPER_LORA_BUILD_COMMAND)}`"
        ),
        (
            f"- **Uncensored Pillar**: `{comp.get('uncensored_pillar', 'heretic_v3')}` "
            f"(double-uncensoring conflict: `{comp.get('double_uncensoring_flagged', False)}`, "
            f"live stacking `kMixLoraBatchMaxSlots={comp.get('batch_max_slots', MIX_LORA_BATCH_MAX_SLOTS)}`)"
        ),
        "",
        "| Metric | Unmerged 9-LoRA Stack | Merged 1-File Super-LoRA (Q8_0) | Delta (Merged vs Unmerged) |",
        "|---|---:|---:|---:|",
        (
            f"| Active Adapter Slots | {comp.get('unmerged_adapter_count')} | "
            f"{comp.get('merged_adapter_count')} | "
            f"-{comp.get('adapter_slot_reduction')} slots (zero multi-adapter launch overhead) |"
        ),
        (
            f"| LoRA VRAM (MiB) | {_fmt_opt(comp.get('unmerged_lora_vram_mib'), 2)} | "
            f"{_fmt_opt(comp.get('merged_lora_vram_mib'), 2)} | "
            f"{_fmt_signed(comp.get('lora_vram_delta_mib'), 2, ' MiB')} "
            f"({_fmt_opt(comp.get('lora_vram_savings_pct'), 2, '%')} saved) |"
        ),
        (
            f"| Peak VRAM (MiB) | {_fmt_opt(comp.get('unmerged_peak_vram_mib'), 1)} | "
            f"{_fmt_opt(comp.get('merged_peak_vram_mib'), 1)} | "
            f"{_fmt_signed(comp.get('peak_vram_delta_mib'), 1, ' MiB')} |"
        ),
        (
            f"| Prefill (PP tok/s) | {_fmt_opt(comp.get('unmerged_pp_tok_s'), 1)} | "
            f"{_fmt_opt(comp.get('merged_pp_tok_s'), 1)} | "
            f"{_fmt_signed(comp.get('pp_speedup_pct'), 2, '%')} |"
        ),
        (
            f"| Decode (TG tok/s) | {_fmt_opt(comp.get('unmerged_tg_tok_s'), 2)} | "
            f"{_fmt_opt(comp.get('merged_tg_tok_s'), 2)} | "
            f"{_fmt_signed(comp.get('tg_speedup_pct'), 2, '%')} |"
        ),
        (
            f"| ΔKLD vs Base (nats) | {_fmt_opt(comp.get('unmerged_kld'), 6)} | "
            f"{_fmt_opt(comp.get('merged_kld'), 6)} | "
            f"{_fmt_signed(comp.get('kld_delta'), 6)} |"
        ),
    ]
    return lines


def _format_sanitized_bench_command(plan: BenchCommandPlan) -> str:
    """Format a copy-pasteable shell command preserving RX 7800 XT invariants."""
    env_ov = extract_strata_env_overrides(plan.env)
    unset_prefix = " ".join(f"-u {u}" for u in plan.unset_env)
    key_env_str = " ".join(
        f"{k}={shlex.quote(str(env_ov[k]))}"
        for k in (
            "STRATA_HC_Q8",
            "STRATA_KV_FP8",
            "STRATA_HIP_SAFE_CAP_MIB",
            "STRATA_MIX_PREFILL_CHUNK",
            "STRATA_LORA_ORTHO",
            "STRATA_LORA_Q8_0",
            "STRATA_LORA_FUSED",
        )
        if k in env_ov
    )
    parts = ["env"]
    if unset_prefix:
        parts.append(unset_prefix)
    if key_env_str:
        parts.append(key_env_str)
    parts.append(shlex.join(plan.argv))
    return " ".join(parts)


def _serialize_bench_plan(plan: BenchCommandPlan) -> Dict[str, object]:
    """Serialize a ``BenchCommandPlan`` into a JSON-ready dictionary."""
    return {
        "case_name": plan.case_name,
        "argv": list(plan.argv),
        "command": _format_sanitized_bench_command(plan),
        "env_overrides": extract_strata_env_overrides(plan.env),
        "unset_env": list(plan.unset_env),
        "budget": asdict(plan.budget),
        "loras": [
            {"path": sp.path, "scale": sp.scale, "vram_mib": sp.vram_mib}
            for sp in plan.loras
        ],
        "logits_path": plan.logits_path,
    }


def _build_super_lora_candidate_build_argv(
    preset_id: str,
    cfg: Mapping[str, object],
    output_path: str,
    *,
    lora_dir: str = DEFAULT_LORA_DIR,
) -> List[str]:
    """Build exact ``scripts/mix_lora_tool.py build-super-lora`` argv for one candidate."""
    argv: List[str] = [
        "python3",
        "scripts/mix_lora_tool.py",
        "build-super-lora",
        "--preset",
        str(preset_id),
    ]
    if lora_dir:
        argv.extend(["--dir", str(lora_dir)])
    argv.extend(["--method", str(cfg["method"])])
    if cfg.get("norm_cap_ratio") is not None:
        argv.extend(["--norm-cap-ratio", f"{float(cfg['norm_cap_ratio']):g}"])  # type: ignore[arg-type]
    if cfg.get("sparse_layer_boost") is not None:
        argv.extend(["--sparse-layer-boost", f"{float(cfg['sparse_layer_boost']):g}"])  # type: ignore[arg-type]
    if cfg.get("svd_energy") is not None:
        argv.extend(["--svd-energy", f"{float(cfg['svd_energy']):g}"])  # type: ignore[arg-type]
    if cfg.get("rank_budget_mib") is not None:
        argv.extend(["--rank-budget-mib", f"{float(cfg['rank_budget_mib']):g}"])  # type: ignore[arg-type]
    out_dtype = str(cfg.get("out_dtype", "q8_0"))
    argv.extend(["--out-dtype", out_dtype])
    if cfg.get("q8_equalize"):
        argv.append("--q8-equalize")
    argv.extend(["-o", str(output_path)])
    return argv


def build_auto_tune_super_lora_plan(
    preset_id: str = SUPER_LORA_PRESET_NAME,
    os_profile: str = "ubuntu_2404_display",
    out_dir: str = DEFAULT_SUPER_LORA_AUTOTUNE_OUT_DIR,
    *,
    binary_path: str = "./build/strata-mix",
    model_path: str = "models/Qwen4-35B-A3B-mix-s.strata",
    ple_path: str = "",
    mtp_path: str = "",
    spec_mode: str = "auto",
    n_ctx: int = 32768,
    kv_format: str = "auto",
    n_gen: int = 64,
    prompt: str = DEFAULT_PROMPT_IDS,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    dump_logits: bool = True,
    logits_dir: Optional[str] = None,
    lora_dir: str = DEFAULT_LORA_DIR,
    candidates: Optional[Mapping[str, Mapping[str, object]]] = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Build exact ``build-super-lora`` + ``strata-mix`` auto-tune comparison plan.

    Enforces RX 7800 XT invariants across every command:
    - ``0-SSD`` (``STRATA_DRIVE_TEMP`` unset)
    - ``STRATA_HC_Q8=0`` and ``STRATA_KV_FP8=0``
    - Dual-OS VRAM cap (``14848`` / ``15360`` / ``15872`` MiB) with 512 MiB margin
    """
    if preset_id not in STACK_BENCH_PROFILES:
        valid = ", ".join(STACK_BENCH_PROFILES.keys())
        raise ValueError(
            f"Unknown preset_id {preset_id!r}. Valid presets: {valid}"
        )

    canonical_profile = normalize_os_profile(os_profile)
    resolved_kv = select_kv_format(n_ctx, kv_format)
    safe_cap = get_safe_cap_mib(canonical_profile)
    resolved_out_dir = Path(out_dir or DEFAULT_SUPER_LORA_AUTOTUNE_OUT_DIR)
    active_logits_dir = Path(logits_dir) if logits_dir else resolved_out_dir / "logits"
    cand_catalog = candidates if candidates is not None else SUPER_LORA_AUTOTUNE_CANDIDATES
    env_source = base_env if base_env is not None else os.environ

    def _logits_for(case_name: str) -> Optional[str]:
        if not dump_logits:
            return None
        safe_name = _RE_SAFE_FILENAME.sub("_", case_name)
        return str(active_logits_dir / f"{safe_name}.logits.bin")

    def _make_bench(case: BenchCase) -> BenchCommandPlan:
        return build_bench_command(
            case,
            binary_path=binary_path,
            model_path=model_path,
            ple_path=ple_path,
            mtp_path=mtp_path,
            spec_mode=spec_mode,
            n_ctx=n_ctx,
            kv_format=resolved_kv,
            os_profile=canonical_profile,
            n_gen=n_gen,
            prompt=prompt,
            requested_prefill_chunk=requested_prefill_chunk,
            use_hip_graph=use_hip_graph,
            dump_logits_path=_logits_for(case.name),
            base_env=env_source,
        )

    stack_cases = build_cases_from_stack_profiles([preset_id], lora_dir=lora_dir)
    base_case = stack_cases[0]
    unmerged_case = stack_cases[1] if len(stack_cases) > 1 else stack_cases[0]

    base_plan = _serialize_bench_plan(_make_bench(base_case))
    unmerged_plan = _serialize_bench_plan(_make_bench(unmerged_case))

    candidate_entries: List[Dict[str, object]] = []
    build_commands: Dict[str, str] = {}
    bench_commands: Dict[str, Dict[str, object]] = {
        base_case.name: base_plan,
        unmerged_case.name: unmerged_plan,
    }

    unmerged_fp16_mib = sum(float(sp.vram_mib or 0.0) for sp in unmerged_case.loras)
    default_q8_vram = (
        round(unmerged_fp16_mib * Q8_0_VRAM_RATIO, 2)
        if unmerged_fp16_mib > 0.0
        else round(394.22 * Q8_0_VRAM_RATIO, 2)
    )

    for cand_id, raw_cfg in cand_catalog.items():
        cfg = dict(raw_cfg)
        cfg.setdefault("name", cand_id)
        out_dtype = str(cfg.get("out_dtype", "q8_0"))
        output_path = str(
            resolved_out_dir / f"Qwen4-35B-A3B-SuperLoRA-{cand_id}-{out_dtype}.gguf"
        )
        build_argv = _build_super_lora_candidate_build_argv(
            preset_id, cfg, output_path, lora_dir=lora_dir
        )
        build_cmd = shlex.join(build_argv)

        est_vram = cfg.get("estimated_vram_mib")
        if est_vram is None:
            if cfg.get("rank_budget_mib") is not None:
                est_vram = float(cfg["rank_budget_mib"])  # type: ignore[arg-type]
            else:
                est_vram = default_q8_vram

        cand_case = BenchCase(
            name=str(cand_id),
            loras=(
                LoraAdapterSpec(
                    path=output_path,
                    scale=1.0,
                    vram_mib=float(est_vram),  # type: ignore[arg-type]
                ),
            ),
            profile_settings=(
                ("flagship_super_lora", True),
                ("super_lora_merged", True),
                ("merged_from_preset", preset_id),
                ("merge_method", str(cfg["method"])),
                ("quantization", out_dtype.upper()),
                ("q8_equalize", bool(cfg.get("q8_equalize", False))),
            ),
        )
        cand_bench = _serialize_bench_plan(_make_bench(cand_case))

        candidate_entries.append(
            {
                "name": str(cand_id),
                "config": cfg,
                "output_path": output_path,
                "build_argv": build_argv,
                "build_command": build_cmd,
                "bench": cand_bench,
            }
        )
        build_commands[str(cand_id)] = build_cmd
        bench_commands[str(cand_id)] = cand_bench

    return {
        "preset_id": preset_id,
        "os_profile": canonical_profile,
        "requested_os_profile": os_profile,
        "safe_cap_mib": safe_cap,
        "safety_margin_mib": PEAK_VRAM_SAFETY_MARGIN_MIB,
        "out_dir": str(resolved_out_dir),
        "lora_dir": lora_dir,
        "ctx": n_ctx,
        "kv": resolved_kv,
        "n_gen": n_gen,
        "invariants": {
            "zero_ssd": True,
            "unset_env": base_plan["unset_env"],
            "STRATA_HC_Q8": "0",
            "STRATA_KV_FP8": "0",
            "STRATA_HIP_SAFE_CAP_MIB": str(safe_cap),
        },
        "base": base_plan,
        "unmerged": unmerged_plan,
        "candidates": candidate_entries,
        "build_commands": build_commands,
        "bench_commands": bench_commands,
    }


def _normalize_autotune_measurement(
    raw: Mapping[str, object],
    *,
    default_name: str,
) -> Dict[str, object]:
    """Validate and normalize a measured auto-tune record."""
    name = str(raw.get("name") or default_name)
    for req_key in ("decode_tok_s", "vram_mib", "delta_kld", "top1_match_pct", "vram_headroom_mib"):
        if raw.get(req_key) is None:
            raise ValueError(
                f"Measurement for {name!r} is missing required numeric field {req_key!r}."
            )
    decode_tok_s = _coerce_finite_float(raw["decode_tok_s"], f"{name!r}.decode_tok_s")
    vram_mib = _coerce_finite_float(raw["vram_mib"], f"{name!r}.vram_mib")
    delta_kld = _coerce_finite_float(raw["delta_kld"], f"{name!r}.delta_kld")
    top1_match_pct = _coerce_finite_float(raw["top1_match_pct"], f"{name!r}.top1_match_pct")
    vram_headroom_mib = _coerce_finite_float(raw["vram_headroom_mib"], f"{name!r}.vram_headroom_mib")
    if decode_tok_s <= 0.0 or vram_mib <= 0.0 or delta_kld < 0.0 or not 0.0 <= top1_match_pct <= 100.0:
        raise ValueError(
            f"{name!r} has invalid measurement: decode_tok_s={decode_tok_s}, "
            f"vram_mib={vram_mib}, delta_kld={delta_kld}, top1_match_pct={top1_match_pct}"
        )

    out: Dict[str, object] = {
        "name": name,
        "decode_tok_s": decode_tok_s,
        "vram_mib": vram_mib,
        "delta_kld": delta_kld,
        "top1_match_pct": top1_match_pct,
        "vram_headroom_mib": vram_headroom_mib,
    }
    if "method" in raw:
        out["method"] = raw["method"]
    if "config" in raw and isinstance(raw["config"], Mapping):
        out["config"] = dict(raw["config"])
    return out


def select_super_lora_pareto_winner(
    baseline_unmerged: Mapping[str, object],
    candidates: object,
    *,
    min_vram_headroom_mib: float = PEAK_VRAM_SAFETY_MARGIN_MIB,
    max_kld: float = DEFAULT_MAX_KLD,
    min_top1_match_pct: float = 0.0,
) -> Dict[str, object]:
    """Select the top Pareto-optimal Super-LoRA candidate vs the 9-LoRA unmerged baseline.

    Objectives maximized/minimized over feasible candidates (``vram_headroom_mib >= 512 MiB``,
    ``delta_kld <= max_kld``, ``top1_match_pct >= min_top1_match_pct``):
    - Maximize ``decode_tok_s``
    - Minimize ``vram_mib``
    - Minimize ``delta_kld``
    - Maximize ``top1_match_pct``
    """
    if not _is_finite_number(min_vram_headroom_mib) or min_vram_headroom_mib < 0.0:
        raise ValueError(
            f"min_vram_headroom_mib must be finite and >= 0.0, got {min_vram_headroom_mib!r}"
        )
    if not _is_finite_number(max_kld) or max_kld <= 0.0:
        raise ValueError(f"max_kld must be finite and > 0.0, got {max_kld!r}")

    if not _is_finite_number(min_top1_match_pct) or not 0 <= min_top1_match_pct <= 100:
        raise ValueError("min_top1_match_pct must be a finite percentage")

    base = _normalize_autotune_measurement(
        baseline_unmerged, default_name=SUPER_LORA_PRESET_NAME
    )
    base_tok_s = float(base["decode_tok_s"])  # type: ignore[arg-type]
    base_vram = float(base["vram_mib"])  # type: ignore[arg-type]
    base_kld = float(base["delta_kld"])  # type: ignore[arg-type]
    base_top1 = float(base["top1_match_pct"])  # type: ignore[arg-type]

    norm_candidates: List[Dict[str, object]] = []
    if isinstance(candidates, Mapping):
        for cand_name, cand_val in candidates.items():
            if not isinstance(cand_val, Mapping):
                raise ValueError(f"Candidate {cand_name!r} must be a mapping.")
            norm_candidates.append(
                _normalize_autotune_measurement(cand_val, default_name=str(cand_name))
            )
    elif isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        for idx, cand_val in enumerate(candidates):
            if not isinstance(cand_val, Mapping):
                raise ValueError(f"Candidate at index {idx} must be a mapping.")
            norm_candidates.append(
                _normalize_autotune_measurement(cand_val, default_name=f"candidate_{idx}")
            )
    else:
        raise ValueError("candidates must be a sequence or mapping of candidate result dicts.")

    names = [base["name"], *(item["name"] for item in norm_candidates)]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate baseline or candidate name")

    evaluated: List[Dict[str, object]] = []
    feasible_indices: List[int] = []

    for idx, cand in enumerate(norm_candidates):
        tok_s = float(cand["decode_tok_s"])  # type: ignore[arg-type]
        vram = float(cand["vram_mib"])  # type: ignore[arg-type]
        kld = float(cand["delta_kld"])  # type: ignore[arg-type]
        top1 = float(cand["top1_match_pct"])  # type: ignore[arg-type]
        headroom = cand.get("vram_headroom_mib")

        vram_safe = float(headroom) >= min_vram_headroom_mib - 1e-9  # type: ignore[arg-type]
        kld_safe = kld <= max_kld + 1e-12
        top1_safe = top1 >= min_top1_match_pct - 1e-9
        feasible = vram_safe and kld_safe and top1_safe

        speedup_ratio = round(tok_s / base_tok_s, 4) if base_tok_s > 0.0 else None
        speedup_pct = (
            round(((tok_s - base_tok_s) / base_tok_s) * 100.0, 2)
            if base_tok_s > 0.0
            else None
        )
        vram_saved_mib = round(base_vram - vram, 2)
        delta_kld_diff = round(kld - base_kld, 6)
        top1_diff_pct = round(top1 - base_top1, 2)

        # Composite score balancing throughput, quality retention (KLD + Top-1), and VRAM savings.
        eff_speedup = (tok_s / base_tok_s) if base_tok_s > 0.0 else tok_s
        kld_retention = max(0.0, 1.0 - (kld / max_kld))
        top1_retention = max(0.0, min(1.0, top1 / 100.0))
        vram_efficiency = (
            max(-0.5, min(0.5, (base_vram - vram) / base_vram))
            if base_vram > 0.0
            else 0.0
        )
        pareto_score = round(
            0.45 * eff_speedup
            + 0.30 * kld_retention
            + 0.15 * top1_retention
            + 0.10 * (1.0 + vram_efficiency),
            6,
        )

        entry = dict(cand)
        entry["vram_safe"] = vram_safe
        entry["kld_safe"] = kld_safe
        entry["top1_safe"] = top1_safe
        entry["feasible"] = feasible
        entry["pareto_optimal"] = False
        entry["pareto_score"] = pareto_score
        entry["vs_unmerged_9_lora"] = {
            "tok_s_speedup_ratio": speedup_ratio,
            "tok_s_speedup_pct": speedup_pct,
            "vram_saved_mib": vram_saved_mib,
            "delta_kld_diff": delta_kld_diff,
            "top1_match_diff_pct": top1_diff_pct,
        }
        evaluated.append(entry)
        if feasible:
            feasible_indices.append(idx)

    eps = 1e-12

    def _dominates(a: Mapping[str, object], b: Mapping[str, object]) -> bool:
        a_tok = float(a["decode_tok_s"])  # type: ignore[arg-type]
        b_tok = float(b["decode_tok_s"])  # type: ignore[arg-type]
        a_vram = float(a["vram_mib"])  # type: ignore[arg-type]
        b_vram = float(b["vram_mib"])  # type: ignore[arg-type]
        a_kld = float(a["delta_kld"])  # type: ignore[arg-type]
        b_kld = float(b["delta_kld"])  # type: ignore[arg-type]
        a_top1 = float(a["top1_match_pct"])  # type: ignore[arg-type]
        b_top1 = float(b["top1_match_pct"])  # type: ignore[arg-type]

        ge_all = (
            a_tok >= b_tok - eps
            and a_vram <= b_vram + eps
            and a_kld <= b_kld + eps
            and a_top1 >= b_top1 - eps
        )
        strict_any = (
            a_tok > b_tok + eps
            or a_vram < b_vram - eps
            or a_kld < b_kld - eps
            or a_top1 > b_top1 + eps
        )
        return ge_all and strict_any

    pareto_frontier: List[Dict[str, object]] = []
    for i in feasible_indices:
        dominated = any(
            j != i and _dominates(evaluated[j], evaluated[i]) for j in feasible_indices
        )
        if not dominated:
            evaluated[i]["pareto_optimal"] = True
            pareto_frontier.append(evaluated[i])

    pareto_frontier.sort(
        key=lambda c: (
            -float(c["pareto_score"]),  # type: ignore[arg-type]
            float(c["delta_kld"]),  # type: ignore[arg-type]
            -float(c["decode_tok_s"]),  # type: ignore[arg-type]
            -float(c["top1_match_pct"]),  # type: ignore[arg-type]
            float(c["vram_mib"]),  # type: ignore[arg-type]
        )
    )

    winner: Optional[Dict[str, object]] = pareto_frontier[0] if pareto_frontier else None
    vs_unmerged = (
        dict(winner["vs_unmerged_9_lora"])  # type: ignore[arg-type]
        if winner is not None
        else None
    )

    return {
        "baseline_unmerged": base,
        "winner": winner,
        "vs_unmerged_9_lora": vs_unmerged,
        "pareto_frontier": pareto_frontier,
        "evaluated_candidates": evaluated,
        "constraints": {
            "min_vram_headroom_mib": min_vram_headroom_mib,
            "max_kld": max_kld,
            "min_top1_match_pct": min_top1_match_pct,
        },
    }


def render_auto_tune_report(
    plan: Optional[Mapping[str, object]] = None,
    pareto_result: Optional[Mapping[str, object]] = None,
) -> str:
    """Render Markdown comparison report for ``auto-tune-super-lora`` plans and Pareto results."""
    # Allow calling render_auto_tune_report(pareto_result) directly.
    if (
        pareto_result is None
        and isinstance(plan, Mapping)
        and "pareto_frontier" in plan
        and "candidates" not in plan
    ):
        pareto_result = plan
        plan = None
    elif (
        pareto_result is None
        and isinstance(plan, Mapping)
        and isinstance(plan.get("pareto"), Mapping)
    ):
        pareto_result = plan["pareto"]  # type: ignore[assignment]

    lines: List[str] = [
        "# RX 7800 XT Super-LoRA Auto-Tune & Pareto Comparison Report",
        "",
    ]

    if isinstance(plan, Mapping):
        lines.extend(
            [
                f"- **Preset**: `{plan.get('preset_id', SUPER_LORA_PRESET_NAME)}` (1-Super-LoRA vs 9-LoRA unmerged stack)",
                (
                    f"- **OS Profile**: `{plan.get('os_profile')}` "
                    f"(safe cap `{plan.get('safe_cap_mib')} MiB`, "
                    f"safety margin `{float(plan.get('safety_margin_mib', PEAK_VRAM_SAFETY_MARGIN_MIB)):.0f} MiB`)"
                ),
                (
                    f"- **Config**: `ctx={plan.get('ctx')}`, `kv={plan.get('kv')}`, "
                    f"`n_gen={plan.get('n_gen')}`, `out_dir={plan.get('out_dir')}`"
                ),
                "- **Invariants**: `0-SSD (unset STRATA_DRIVE_TEMP)`, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`",
                "",
            ]
        )

    if isinstance(pareto_result, Mapping):
        base = pareto_result.get("baseline_unmerged")
        winner = pareto_result.get("winner")
        vs_u = pareto_result.get("vs_unmerged_9_lora")
        evaluated = pareto_result.get("evaluated_candidates") or []
        frontier = pareto_result.get("pareto_frontier") or []

        lines.append("## Pareto Winner vs Unmerged 9-LoRA Stack")
        lines.append("")
        if isinstance(winner, Mapping) and isinstance(vs_u, Mapping):
            speedup_ratio = vs_u.get("tok_s_speedup_ratio")
            speedup_str = f"{float(speedup_ratio):.4f}x" if speedup_ratio is not None else "-"
            lines.append(
                f"- **Winner**: `{winner.get('name')}` "
                f"(score=`{float(winner.get('pareto_score', 0.0)):.4f}`, "
                f"speedup=`{speedup_str}`, "
                f"VRAM saved=`{float(vs_u.get('vram_saved_mib', 0.0)):+.2f} MiB`, "
                f"ΔKLD diff=`{float(vs_u.get('delta_kld_diff', 0.0)):+.6f} nats`)"
            )
            frontier_names = ", ".join(
                f"`{c['name']}`" for c in frontier if isinstance(c, Mapping) and c.get("name")
            )
            lines.append(f"- **Pareto Frontier ({len(frontier)})**: {frontier_names or '(none)'}")
        else:
            lines.append("- **Winner**: `(none feasible within VRAM safety margin, max ΔKLD and Top-1 constraints)`")
        lines.append("")
        lines.extend(
            [
                "| Candidate | Decode tok/s | Speedup vs 9-LoRA | VRAM (MiB) | VRAM Saved (MiB) | Headroom (MiB) | ΔKLD (nats) | Top-1 Match | Status |",
                "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        def _top1_text(item):
            pct = item.get("top1_match_pct")
            return f"{pct:.2f}%" if _is_finite_number(pct) else "-"

        if isinstance(base, Mapping):
            base_hr = base.get("vram_headroom_mib")
            base_hr_str = f"{float(base_hr):.1f}" if base_hr is not None else "-"
            lines.append(
                f"| `{base.get('name', SUPER_LORA_PRESET_NAME)}` (9-LoRA unmerged) | "
                f"{float(base.get('decode_tok_s', 0.0)):.2f} | 1.0000x | "
                f"{float(base.get('vram_mib', 0.0)):.1f} | +0.00 | {base_hr_str} | "
                f"{float(base.get('delta_kld', 0.0)):.6f} | "
                f"{_top1_text(base)} | BASELINE |"
            )

        winner_name = str(winner.get("name")) if isinstance(winner, Mapping) else ""
        for cand in evaluated:
            if not isinstance(cand, Mapping):
                continue
            cname = str(cand.get("name", ""))
            cvs = cand.get("vs_unmerged_9_lora")
            if not isinstance(cvs, Mapping):
                cvs = {}
            sr = cvs.get("tok_s_speedup_ratio")
            sr_str = f"{float(sr):.4f}x" if sr is not None else "-"
            vsaved = cvs.get("vram_saved_mib")
            vsaved_str = f"{float(vsaved):+.2f}" if vsaved is not None else "-"
            hr = cand.get("vram_headroom_mib")
            hr_str = f"{float(hr):.1f}" if hr is not None else "-"
            if cname and cname == winner_name:
                status = "WINNER"
            elif cand.get("pareto_optimal"):
                status = "PARETO"
            elif not cand.get("vram_safe"):
                status = "VRAM_UNSAFE"
            elif not cand.get("kld_safe"):
                status = "KLD_EXCEEDED"
            elif cand.get("top1_safe") is False:
                status = "TOP1_BELOW_MIN"
            else:
                status = "DOMINATED"
            lines.append(
                f"| `{cname}` | {float(cand.get('decode_tok_s', 0.0)):.2f} | {sr_str} | "
                f"{float(cand.get('vram_mib', 0.0)):.1f} | {vsaved_str} | {hr_str} | "
                f"{float(cand.get('delta_kld', 0.0)):.6f} | "
                f"{_top1_text(cand)} | {status} |"
            )
        lines.append("")

    if isinstance(plan, Mapping):
        cand_list = plan.get("candidates") or []
        lines.extend(
            [
                "## Curated Super-LoRA Auto-Tune Candidates",
                "",
                "| Candidate | Method | Norm Cap | Sparse Boost | SVD Energy | Rank Budget (MiB) | Dtype | Q8 Equalize | Est. Peak VRAM (MiB) | Fits |",
                "|---|---|---:|---:|---:|---:|:---:|:---:|---:|:---:|",
            ]
        )
        for item in cand_list:
            if not isinstance(item, Mapping):
                continue
            cfg = item.get("config") if isinstance(item.get("config"), Mapping) else {}
            bench = item.get("bench") if isinstance(item.get("bench"), Mapping) else {}
            budget = bench.get("budget") if isinstance(bench.get("budget"), Mapping) else {}
            svd_e = cfg.get("svd_energy")
            svd_str = f"{float(svd_e):.2f}" if svd_e is not None else "-"
            rb = cfg.get("rank_budget_mib")
            rb_str = f"{float(rb):.1f}" if rb is not None else "-"
            est_peak = budget.get("estimated_peak_mib")
            peak_str = f"{float(est_peak):.1f}" if est_peak is not None else "-"
            fits_str = "PASS" if budget.get("fits_with_margin") else "WARN"
            lines.append(
                f"| `{item.get('name')}` | `{cfg.get('method')}` | "
                f"{float(cfg.get('norm_cap_ratio', 0.0)):.2f} | "
                f"{float(cfg.get('sparse_layer_boost', 1.0)):.2f} | "
                f"{svd_str} | {rb_str} | `{cfg.get('out_dtype', 'q8_0')}` | "
                f"`{bool(cfg.get('q8_equalize', False))}` | {peak_str} | {fits_str} |"
            )

        lines.extend(["", "## Exact `build-super-lora` & `strata-mix` Commands", ""])
        for item in cand_list:
            if not isinstance(item, Mapping):
                continue
            lines.append(f"### Build `{item.get('name')}`")
            lines.append("```bash")
            lines.append(str(item.get("build_command", "")))
            lines.append("```")
            lines.append("")

        bench_entries: List[Tuple[str, object]] = [
            ("base", plan.get("base")),
            (str(plan.get("preset_id", SUPER_LORA_PRESET_NAME)), plan.get("unmerged")),
        ]
        for item in cand_list:
            if isinstance(item, Mapping):
                bench_entries.append((str(item.get("name", "")), item.get("bench")))

        for label, bplan in bench_entries:
            if not isinstance(bplan, Mapping):
                continue
            lines.append(f"### Benchmark `{label}`")
            lines.append("```bash")
            lines.append(str(bplan.get("command", "")))
            lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_uncensored_reference_markdown() -> str:
    """Render ``UNCENSORED_BENCHMARK_REFERENCE`` as a grounded Markdown table."""
    h3 = UNCENSORED_BENCHMARK_REFERENCE["heretic_v3"]
    h2 = UNCENSORED_BENCHMARK_REFERENCE["heretic_v2"]
    cy = UNCENSORED_BENCHMARK_REFERENCE["cyber"]
    at = UNCENSORED_BENCHMARK_REFERENCE["atomic_chat_repair"]
    lines = [
        "## Uncensored LoRA Published Reference Metrics (HuggingFace)",
        "",
        "| Adapter | Refusals | MMLU Δ / Accuracy | KL / Efficiency | FP16 VRAM | Native Q8_0 (34/64, -46.88%) | Key Notes |",
        "|---|---:|---|---|---:|---:|---|",
        (
            f"| **{h3['display_name']}** ({h3['release_date']}) | `{h3['refusals']}` | "
            f"`{h3['mmlu_delta_pt']:+.2f}pt` (+0.96pt vs v2) | "
            f"KL `{h3['kl_min']:.4f}/{h3['kl_max']:.4f}` | "
            f"`{h3['fp16_vram_mib']:.1f} MiB` | `{h3['q8_0_vram_mib']:.2f} MiB` | "
            f"0 routed experts, MTP bit-identical, Fused Batch 2D Q8_0 eligible |"
        ),
        (
            f"| {h2['display_name']} (legacy) | `{h2['refusals']}` | "
            f"`{h2['mmlu_delta_pt']:+.2f}pt` vs orig | - | "
            f"`{h2['fp16_vram_mib']:.1f} MiB` | `{h2['q8_0_vram_mib']:.2f} MiB` | "
            f"Superseded by Heretic v3 + japanese_fix_lite |"
        ),
        (
            f"| **{cy['display_name']}** | - | coding-PC orthogonalized | - | "
            f"`{cy['fp16_vram_mib']:.2f} MiB` | `{cy['q8_0_vram_mib']:.2f} MiB` | "
            f"Coding-preserving uncensoring |"
        ),
        (
            f"| **{at['display_name']}** | `{at['refusals']}` | "
            f"`{at['accuracy_before_pct']:.2f}% -> {at['accuracy_after_pct']:.2f}%` | "
            f"`{at['token_delta_pct']:+.1f}%` tokens, `{at['time_delta_pct']:+.1f}%` time | "
            f"- | - | Compact uncensored + repair pair |"
        ),
    ]
    return "\n".join(lines) + "\n"


def render_markdown_report(report: Mapping[str, object]) -> str:
    """Render a clean Markdown comparison table and optional dry-run command sheet."""
    meta = report.get("meta", {})
    assert isinstance(meta, Mapping)
    cases = report.get("cases", [])
    assert isinstance(cases, Sequence)

    lines: List[str] = [
        "# RX 7800 XT `strata-mix` LoRA A/B/C Benchmark Report",
        "",
        (
            f"- **OS Profile**: `{meta.get('os_profile')}` "
            f"(safe cap `{meta.get('safe_cap_mib')} MiB`, "
            f"safety margin `{meta.get('safety_margin_mib', PEAK_VRAM_SAFETY_MARGIN_MIB):.0f} MiB`)"
        ),
        (
            f"- **Config**: `ctx={meta.get('ctx')}`, `kv={meta.get('kv')}`, "
            f"`n_gen={meta.get('n_gen')}`, `dry_run={meta.get('dry_run')}`"
        ),
        (
            "- **Invariants**: `0-SSD (unset STRATA_DRIVE_TEMP)`, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`"
        ),
        "",
        (
            "| Case | LoRAs | Est. Peak VRAM (MiB) | Q8_0 Savings (MiB) | Fits | "
            "PP tok/s (Δ%) | TG tok/s (Δ%) | Peak VRAM MiB (Δ%) | "
            "MTP Accept (Δ%) | ΔKLD | Top-1 | Max |Δlogit| | 0-SSD |"
        ),
        "|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|:---:|",
    ]

    for entry in cases:
        assert isinstance(entry, Mapping)
        name = str(entry["name"])
        is_base = name == "base"
        loras = entry.get("loras") or []
        if loras:
            lora_desc = "; ".join(
                f"{os.path.basename(str(item['path']))}@{float(item['scale']):g}"
                for item in loras
            )
        else:
            lora_desc = "(none)"

        budget = entry.get("budget") or {}
        est_peak = f"{float(budget.get('estimated_peak_mib', 0.0)):.1f}"
        fits = "PASS" if budget.get("fits_with_margin") else "WARN"

        metrics = entry.get("metrics") or {}
        deltas = entry.get("deltas_vs_base") or {}
        pp_cell = _fmt_metric_with_delta(
            metrics.get("pp_tok_s"), deltas.get("pp_tok_s_pct"), decimals=1, is_base=is_base
        )
        tg_cell = _fmt_metric_with_delta(
            metrics.get("tg_tok_s"), deltas.get("tg_tok_s_pct"), decimals=2, is_base=is_base
        )
        vram_cell = _fmt_metric_with_delta(
            metrics.get("peak_vram_mib"),
            deltas.get("peak_vram_mib_pct"),
            decimals=1,
            is_base=is_base,
        )
        mtp_cell = _fmt_metric_with_delta(
            metrics.get("mtp_accept_pct"),
            deltas.get("mtp_accept_rel_pct"),
            decimals=1,
            suffix="%",
            is_base=is_base,
        )

        lc = entry.get("logits_comparison")
        if lc is not None:
            kld_cell = f"{float(lc['kld']):.6f}"
            top1_cell = "MATCH" if lc.get("top1_match") else f"DIFF ({lc.get('base_top1')}->{lc.get('cand_top1')})"
            max_diff_cell = f"{float(lc['max_logit_diff']):.5f}"
        elif is_base:
            kld_cell = "0.000000"
            top1_cell = "MATCH"
            max_diff_cell = "0.00000"
        else:
            kld_cell = "-"
            top1_cell = "-"
            max_diff_cell = "-"

        q8_savings_cell = _format_q8_savings_cell(entry)
        zero_ssd_cell = _format_zero_ssd_cell(entry)
        lines.append(
            f"| `{name}` | `{lora_desc}` | {est_peak} | {q8_savings_cell} | {fits} | "
            f"{pp_cell} | {tg_cell} | {vram_cell} | {mtp_cell} | "
            f"{kld_cell} | {top1_cell} | {max_diff_cell} | {zero_ssd_cell} |"
        )

    has_interference = any(
        isinstance(entry, Mapping) and entry.get("interference") is not None
        for entry in cases
    )
    if has_interference:
        threshold = meta.get("kld_warn_threshold", DEFAULT_KLD_WARN_THRESHOLD)
        lines.extend(
            [
                "",
                f"## Multi-LoRA Stack Interference & Overhead (ΔKLD warn > {float(threshold):.2f} nats)",
                "",
                "| Case | Adapters | Status | ΔKLD (nats) | Token Reduction | PP Overhead | TG Overhead | Warnings |",
                "|---|---:|:---:|---:|---:|---:|---:|---|",
            ]
        )
        for entry in cases:
            assert isinstance(entry, Mapping)
            inf = entry.get("interference")
            if not isinstance(inf, Mapping):
                continue
            kld_val = inf.get("kld")
            kld_str = f"{float(kld_val):.6f}" if kld_val is not None else "-"
            tr_ratio = inf.get("token_reduction_ratio")
            tr_pct = inf.get("token_reduction_pct")
            tr_str = (
                f"{float(tr_ratio):.4f} ({float(tr_pct):+.2f}%)"
                if (tr_ratio is not None and tr_pct is not None)
                else "-"
            )
            pp_ov = inf.get("pp_tok_s_overhead_pct")
            pp_ov_str = f"{float(pp_ov):+.2f}%" if pp_ov is not None else "-"
            tg_ov = inf.get("tg_tok_s_overhead_pct")
            tg_ov_str = f"{float(tg_ov):+.2f}%" if tg_ov is not None else "-"
            warns = inf.get("warnings") or []
            warn_str = "; ".join(str(w) for w in warns) if warns else "-"
            lines.append(
                f"| `{inf.get('case_name', entry.get('name'))}` | {int(inf.get('adapter_count', 0))} | "
                f"{inf.get('status', 'N/A')} | {kld_str} | {tr_str} | {pp_ov_str} | {tg_ov_str} | {warn_str} |"
            )

    if meta.get("dry_run"):
        lines.extend(["", "## Dry-Run Sanitized Commands & Environment", ""])
        for entry in cases:
            assert isinstance(entry, Mapping)
            name = str(entry["name"])
            argv = [str(a) for a in entry.get("argv", [])]
            unset_vars = [str(u) for u in entry.get("unset_env", [])]
            env_ov = entry.get("env_overrides") or {}
            budget = entry.get("budget") or {}
            lines.append(f"### Case `{name}`")
            lines.append(
                f"- **VRAM Budget**: resident=`{budget.get('resident_mib')} MiB` "
                f"(LoRA=`+{budget.get('lora_vram_mib')} MiB`), "
                f"chunk=`{budget.get('prefill_chunk')}`, "
                f"est_peak=`{budget.get('estimated_peak_mib')} MiB` / "
                f"cap=`{budget.get('safe_cap_mib')} MiB` "
                f"(fits_with_512m_margin=`{budget.get('fits_with_margin')}`)"
            )
            unset_prefix = " ".join(f"-u {u}" for u in unset_vars)
            key_env_str = " ".join(
                f"{k}={shlex.quote(str(env_ov[k]))}"
                for k in (
                    "STRATA_HC_Q8",
                    "STRATA_KV_FP8",
                    "STRATA_HIP_SAFE_CAP_MIB",
                    "STRATA_MIX_PREFILL_CHUNK",
                    "STRATA_LORA_ORTHO",
                    "STRATA_LORA_Q8_0",
                    "STRATA_LORA_FUSED",
                )
                if k in env_ov
            )
            lines.append("```bash")
            lines.append(f"env {unset_prefix} {key_env_str} {shlex.join(argv)}".strip())
            lines.append("```")
            lines.append("")

    _append_report_footer_sections(lines, report, cases)
    return "\n".join(lines).rstrip() + "\n"


@contextmanager
def _fresh_dump(output: Optional[str], keep: bool) -> Iterator[Tuple[Optional[str], Tuple[int, ...]]]:
    """A fresh destination for this process only; never read an older run's file."""
    if not output:
        yield None, ()
        return
    if not keep and hasattr(os, "memfd_create") and os.path.isdir("/proc/self/fd"):
        # mix_main writes one row and closes the file. Keep that row anonymous
        # on Linux instead of accumulating a file per sweep point on disk.
        try:
            fd = os.memfd_create("strata-mix-logits")
        except OSError:
            pass  # restricted runner; use an isolated per-case file instead
        else:
            try:
                yield f"/proc/self/fd/{fd}", (fd,)
            finally:
                os.close(fd)
            return
    # Same filesystem as a requested output, so publishing is atomic.
    parent = Path(output).parent if keep else None
    with tempfile.TemporaryDirectory(prefix=".strata-lora-", dir=parent) as folder:
        yield str(Path(folder) / Path(output).name), ()


def _run_case(
    plan: BenchCommandPlan,
    result: BenchCaseResult,
    baseline: Optional[array.array],
    *,
    keep: bool,
    timeout_s: int,
) -> Optional[array.array]:
    """Populate a real case and retain only a validated no-LoRA baseline."""
    start = time.monotonic()
    try:
        with _fresh_dump(plan.logits_path, keep) as (dump, fds):
            # The report retains the logical output name, not an inherited fd.
            argv = list(plan.argv)
            if dump:
                argv[argv.index("--dump-logits") + 1] = dump
            start = time.monotonic()
            proc = subprocess.run(
                argv, env=plan.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=timeout_s, check=False, pass_fds=fds,
            )
            result.wall_time_s = round(time.monotonic() - start, 3)
            result.returncode = proc.returncode
            result.metrics = parse_strata_mix_stdout(proc.stdout or "")
            if proc.returncode:
                tail = (proc.stdout or "").strip().splitlines()[-5:]
                result.error = f"strata-mix exited with code {proc.returncode}: {' | '.join(tail)}"
            elif dump:
                if plan.case_name != "base" and baseline is None:
                    raise ValueError("No valid base logits for this run")
                values = load_fp32_logits(dump)
                reference = values if plan.case_name == "base" else baseline
                comparison = compute_logits_kld(reference, values)
                if keep:
                    os.replace(dump, plan.logits_path)
                result.logits_comparison = comparison
                if plan.case_name == "base":
                    return values
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode(errors="replace")
        result.metrics = parse_strata_mix_stdout(partial)
        result.error = f"strata-mix timed out after {timeout_s}s"
    except (OSError, ValueError) as exc:
        result.error = f"strata-mix benchmark failed: {exc}"
    if result.returncode is None:
        result.returncode = -1
        result.wall_time_s = round(time.monotonic() - start, 3)
    return None if plan.case_name == "base" else baseline


def run_benchmark_suite(
    cases: Sequence[BenchCase],
    *,
    binary_path: str,
    model_path: str,
    ple_path: str = "",
    mtp_path: str = "",
    spec_mode: str = "auto",
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    n_gen: int = 64,
    prompt: str = DEFAULT_PROMPT_IDS,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    dry_run: bool = False,
    dump_logits: bool = True,
    logits_dir: Optional[str] = None,
    timeout_s: int = 600,
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD,
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Execute (or dry-run) all A/B/C benchmark cases and return structured report."""
    canonical_profile = normalize_os_profile(os_profile)
    resolved_kv = select_kv_format(n_ctx, kv_format)
    safe_cap = get_safe_cap_mib(canonical_profile)

    active_logits_dir = Path(logits_dir or "<logits_dir>") if dump_logits else None
    if active_logits_dir is not None and logits_dir:
        names = {_RE_SAFE_FILENAME.sub("_", case.name) for case in cases}
        if len(names) != len(cases):
            raise ValueError("Benchmark case names collide in --logits-dir after sanitization")
        if not dry_run:
            active_logits_dir.mkdir(parents=True, exist_ok=True)

    results: List[BenchCaseResult] = []
    base_logits_cache: Optional[array.array] = None
    for case in cases:
        logits_path: Optional[str] = None
        if dump_logits and active_logits_dir is not None:
            safe_name = _RE_SAFE_FILENAME.sub("_", case.name)
            logits_path = str(active_logits_dir / f"{safe_name}.logits.bin")

        plan = build_bench_command(
            case,
            binary_path=binary_path,
            model_path=model_path,
            ple_path=ple_path,
            mtp_path=mtp_path,
            spec_mode=spec_mode,
            n_ctx=n_ctx,
            kv_format=resolved_kv,
            os_profile=canonical_profile,
            n_gen=n_gen,
            prompt=prompt,
            requested_prefill_chunk=requested_prefill_chunk,
            use_hip_graph=use_hip_graph,
            dump_logits_path=logits_path,
            base_env=base_env if base_env is not None else os.environ,
        )

        ps_dict = dict(case.profile_settings)
        env_ov = extract_strata_env_overrides(plan.env)
        is_q8_active = (
            str(ps_dict.get("quantization", "")).upper() == "Q8_0"
            or str(env_ov.get("STRATA_LORA_Q8_0", "")) == "1"
        )
        vram_q8_info = compute_fp16_vs_q8_0_vram(
            plan.budget.lora_vram_mib,
            q8_active=is_q8_active,
        )
        entry = BenchCaseResult(
            name=case.name,
            loras=[
                {"path": sp.path, "scale": sp.scale, "vram_mib": sp.vram_mib}
                for sp in plan.loras
            ],
            budget=asdict(plan.budget),
            argv=plan.argv,
            env_overrides=env_ov,
            unset_env=list(plan.unset_env),
            dry_run=dry_run,
            vram_fp16_vs_q8_0=vram_q8_info,
            profile_settings=ps_dict,
        )

        if dry_run:
            if case.name == "base":
                entry.logits_comparison = LogitsComparison(
                    vocab_size=0,
                    kld=0.0,
                    base_top1=0,
                    cand_top1=0,
                    top1_match=True,
                    max_logit_diff=0.0,
                    mean_abs_logit_diff=0.0,
                )
            results.append(entry)
            continue

        base_logits_cache = _run_case(
            plan, entry, base_logits_cache, keep=bool(logits_dir), timeout_s=timeout_s
        )
        results.append(entry)

    if results:
        base_res = results[0]
        for res in results:
            res.deltas_vs_base = compute_deltas_vs_base(base_res, res)
            res.interference = evaluate_stack_interference(
                base_res, res, kld_warn_threshold=kld_warn_threshold
            )

    report_dict: Dict[str, object] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "os_profile": canonical_profile,
            "safe_cap_mib": safe_cap,
            "safety_margin_mib": PEAK_VRAM_SAFETY_MARGIN_MIB,
            "ctx": n_ctx,
            "kv": resolved_kv,
            "n_gen": n_gen,
            "dry_run": dry_run,
            "kld_warn_threshold": kld_warn_threshold,
            "binary": binary_path,
            "model": model_path,
        },
        "cases": [
            {
                "name": r.name,
                "loras": r.loras,
                "budget": r.budget,
                "argv": r.argv,
                "env_overrides": r.env_overrides,
                "unset_env": r.unset_env,
                "dry_run": r.dry_run,
                "returncode": r.returncode,
                "wall_time_s": r.wall_time_s,
                "metrics": asdict(r.metrics),
                "logits_comparison": asdict(r.logits_comparison) if r.logits_comparison else None,
                "deltas_vs_base": r.deltas_vs_base,
                "interference": asdict(r.interference) if r.interference else None,
                "vram_fp16_vs_q8_0": r.vram_fp16_vs_q8_0,
                "profile_settings": r.profile_settings,
                "error": r.error,
            }
            for r in results
        ],
    }
    super_comp = compare_super_lora_vs_unmerged(report_dict)
    if super_comp is not None:
        report_dict["super_lora_comparison"] = super_comp
    return report_dict


def _case_errors(report: Mapping[str, object], *, rank: bool) -> List[str]:
    """Never turn missing evidence into zero KLD, a 100% match or a VRAM estimate."""
    errors: List[str] = []
    for case in report["cases"]:
        if case["dry_run"]:
            continue
        reason = case["error"]
        metrics, logits = case["metrics"], case["logits_comparison"]
        if not reason and case["returncode"] != 0:
            reason = "engine did not complete"
        if rank and not reason:
            if (not logits or type(logits.get("vocab_size")) is not int or logits["vocab_size"] <= 0
                    or not _is_finite_number(logits.get("kld")) or logits["kld"] < 0
                    or type(logits.get("top1_match")) is not bool):
                reason = "missing valid logits comparison"
            elif any(not _is_finite_number(metrics.get(k)) or metrics[k] <= 0
                     for k in ("tg_tok_s", "tg_ms", "peak_vram_mib")):
                reason = "missing positive decode timing, speed or observed VRAM"
            elif any(type(metrics.get(k)) is not int or metrics[k] != 0
                     for k in ("pswpin_delta", "pswpout_delta")):
                reason = "missing, ambiguous or nonzero swap counters"
            elif (type(metrics.get("tg_tokens")) is not int or metrics["tg_tokens"] < 2
                  or metrics["tg_tokens"] != report["meta"]["n_gen"]):
                reason = "incomplete decode budget; unpaired throughput"
            else:
                # mix_main times N-1 steps, then rounds ms to .1 and tok/s to .01.
                work = 1000 * (metrics["tg_tokens"] - 1)
                ms, rate = metrics["tg_ms"], metrics["tg_tok_s"]
                if ((ms - .05) * (rate - .005) > work + 1e-6 or
                        (ms + .05) * (rate + .005) < work - 1e-6):
                    reason = "decode speed inconsistent with measured steps and elapsed time"
        if reason:
            errors.append(f"{case['name']}: {reason}")
    return errors


def _error_summary(errors: Sequence[str]) -> str:
    if not errors:
        return ""
    return "## Benchmark incomplete (no ranking)\n\n" + "".join(f"- {reason}\n" for reason in errors) + "\n"


def _write_text_file(path_str: str, content: str) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RX 7800 XT (16 GiB, ROCm 10.2) A/B/C LoRA benchmark & KLD verifier for strata-mix."
        )
    )
    parser.add_argument(
        "--binary",
        default="./build/strata-mix",
        help="Path to strata-mix binary (default: ./build/strata-mix).",
    )
    parser.add_argument(
        "--model",
        default="models/Qwen4-35B-A3B-mix-s.strata",
        help="Path to base .strata model file.",
    )
    parser.add_argument(
        "--ple",
        default="",
        help="Optional path to PLE file.",
    )
    parser.add_argument(
        "--mtp",
        default="",
        help="Optional path to MTP drafter .strata file.",
    )
    parser.add_argument(
        "--spec",
        default="auto",
        help="MTP speculative mode when --mtp is active (default: auto).",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help=(
            "LoRA benchmark case in 'name=path@scale;path2@scale2' format. "
            "Repeatable; 'base' (no LoRA) is always included automatically."
        ),
    )
    parser.add_argument(
        "--stack-profile",
        action="append",
        default=[],
        metavar="PROFILE",
        help=(
            "Built-in +α stack benchmark profile(s) from STACK_BENCH_PROFILES "
            f"({', '.join(STACK_BENCH_PROFILES.keys())}, or 'all'). "
            "Repeatable or comma-separated."
        ),
    )
    parser.add_argument(
        "--lora-dir",
        default=DEFAULT_LORA_DIR,
        help=f"Base directory for built-in --stack-profile LoRA files (default: {DEFAULT_LORA_DIR}).",
    )
    parser.add_argument(
        "--super-lora-q8",
        default="",
        metavar="PATH",
        help=(
            "Path to a merged single-file Native Q8_0 Super-LoRA GGUF (or 'auto' in --dry-run) "
            "to benchmark head-to-head against the unmerged 9-LoRA all_in_one_super_lora stack."
        ),
    )
    parser.add_argument(
        "--super-lora-vram-mib",
        type=float,
        default=None,
        help=(
            "Optional VRAM MiB override for --super-lora-q8 when estimating in --dry-run "
            "(defaults to file size on disk or 209.43 MiB Q8_0 estimate)."
        ),
    )
    parser.add_argument(
        "--auto-tune-super-lora",
        action="store_true",
        help=(
            "Generate (or execute) automated Super-LoRA Pareto comparison across "
            "SUPER_LORA_AUTOTUNE_CANDIDATES vs the unmerged 9-LoRA stack."
        ),
    )
    parser.add_argument(
        "--auto-tune-out-dir",
        default=DEFAULT_SUPER_LORA_AUTOTUNE_OUT_DIR,
        help=(
            "Output directory for --auto-tune-super-lora candidate GGUFs "
            f"(default: {DEFAULT_SUPER_LORA_AUTOTUNE_OUT_DIR})."
        ),
    )
    parser.add_argument(
        "--auto-tune-preset",
        default=SUPER_LORA_PRESET_NAME,
        help=f"Preset stack ID for --auto-tune-super-lora (default: {SUPER_LORA_PRESET_NAME}).",
    )
    parser.add_argument(
        "--kld-warn-threshold",
        type=float,
        default=DEFAULT_KLD_WARN_THRESHOLD,
        help=(
            f"ΔKLD drift warning threshold in nats for stack interference checks "
            f"(default: {DEFAULT_KLD_WARN_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--sweep-scales",
        default="",
        help=(
            "Evaluate a grid of LoRA scale combinations and compute the KLD-Pareto frontier "
            "(e.g. '0.5,0.8,1.0', 'uniform:0.5,0.75,1.0', '0.8,1.0;0.4,0.8', or 'default')."
        ),
    )
    parser.add_argument(
        "--max-kld",
        type=float,
        default=DEFAULT_MAX_KLD,
        help=(
            f"Maximum allowed ΔKLD in nats for --sweep-scales Pareto frontier selection "
            f"(default: {DEFAULT_MAX_KLD})."
        ),
    )
    parser.add_argument(
        "--compounding-report",
        action="store_true",
        help="Render Markdown output using render_compounding_report() (tok/s, peak VRAM, Q8_0 savings, ΔKLD, 0-SSD status).",
    )
    parser.add_argument(
        "--os-profile",
        default="linux-display",
        help=(
            "Dual-OS VRAM cap profile: win11-wddm (14848), linux-display (15360), "
            "linux-headless (15872), or Desktop aliases."
        ),
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=32768,
        help="Context length (default: 32768).",
    )
    parser.add_argument(
        "--kv",
        default="auto",
        help="KV cache format: auto, fp16, int8, or k8v4 (fp8 is forbidden).",
    )
    parser.add_argument(
        "--n-gen",
        type=int,
        default=64,
        help="Number of generated tokens per benchmark case (default: 64).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT_IDS,
        help="Comma-separated token IDs or a path to an IDs file. Raw text is not tokenized.",
    )
    parser.add_argument(
        "--prefill-chunk",
        type=int,
        default=2048,
        help="Requested prefill chunk upper bound before 512 MiB safety step-down (default: 2048).",
    )
    parser.add_argument(
        "--no-graph",
        action="store_true",
        help="Disable HIP Graph capture (--graph 0).",
    )
    parser.add_argument(
        "--no-dump-logits",
        action="store_true",
        help="Skip --dump-logits during benchmark runs.",
    )
    parser.add_argument(
        "--logits-dir",
        default="",
        help="Keep validated FP32 dumps. Default: anonymous Linux memory or a temporary file per case.",
    )
    parser.add_argument(
        "--compare-logits",
        nargs=2,
        metavar=("BASE_LOGITS", "CAND_LOGITS"),
        help="Standalone mode: compare two raw FP32 logit dumps and print ΔKLD + top-1 agreement.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print sanitized commands, env vars, and VRAM budget predictions without executing strata-mix.",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional output path for JSON benchmark report.",
    )
    parser.add_argument(
        "--md-out",
        default="",
        help="Optional output path for Markdown benchmark report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON report directly to stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit Markdown report directly to stdout (default).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-case subprocess timeout in seconds (default: 600).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    destinations = [Path(x).resolve() for x in (args.json_out, args.md_out) if x]
    if len(destinations) != len(set(destinations)):
        parser.error("--json-out and --md-out must be distinct")
    if args.compare_logits:
        base_path, cand_path = args.compare_logits
        if any(Path(x).resolve() in destinations for x in args.compare_logits):
            parser.error("Report output must not overwrite a logits input")
        comp = compare_logits_files(base_path, cand_path)
        payload = {
            "base_logits": base_path,
            "cand_logits": cand_path,
            **asdict(comp),
        }
        if args.json_out:
            _write_text_file(args.json_out, json.dumps(payload, indent=2) + "\n")
        md_lines = [
            "# Logits Comparison",
            "",
            f"- **Base**: `{base_path}`",
            f"- **Candidate**: `{cand_path}`",
            f"- **Vocab Size**: `{comp.vocab_size}`",
            f"- **ΔKLD**: `{comp.kld:.8f}`",
            f"- **Top-1 Agreement**: `{'MATCH' if comp.top1_match else 'DIFF'}` (`base={comp.base_top1}`, `cand={comp.cand_top1}`)",
            f"- **Max |Δlogit|**: `{comp.max_logit_diff:.6f}`",
            f"- **Mean |Δlogit|**: `{comp.mean_abs_logit_diff:.6f}`",
            "",
        ]
        md_text = "\n".join(md_lines)
        if args.md_out:
            _write_text_file(args.md_out, md_text)
        print(md_text, end="")
        return 0

    if args.timeout <= 0 or args.n_gen <= 0:
        parser.error("--timeout and --n-gen must be positive")
    if not math.isfinite(args.kld_warn_threshold) or args.kld_warn_threshold < 0:
        parser.error("--kld-warn-threshold must be finite and nonnegative")
    if not math.isfinite(args.max_kld) or args.max_kld < 0 or (args.auto_tune_super_lora and args.max_kld == 0):
        parser.error("--max-kld must be finite and nonnegative (positive for auto-tune)")
    try:
        _prompt_args(args.prompt)  # fail before building candidate adapters
    except ValueError as exc:
        parser.error(str(exc))

    if not args.dry_run and args.no_dump_logits and (args.auto_tune_super_lora or args.sweep_scales):
        parser.error("Pareto comparison requires logits; remove --no-dump-logits")

    if args.auto_tune_super_lora:
        plan = build_auto_tune_super_lora_plan(
            preset_id=args.auto_tune_preset,
            os_profile=args.os_profile,
            out_dir=args.auto_tune_out_dir,
            binary_path=args.binary,
            model_path=args.model,
            ple_path=args.ple,
            mtp_path=args.mtp,
            spec_mode=args.spec,
            n_ctx=args.ctx,
            kv_format=args.kv,
            n_gen=args.n_gen,
            prompt=args.prompt,
            requested_prefill_chunk=args.prefill_chunk,
            use_hip_graph=not args.no_graph,
            dump_logits=not args.no_dump_logits,
            logits_dir=args.logits_dir or None,
            lora_dir=args.lora_dir,
        )
        payload: Dict[str, object] = {
            "mode": "auto_tune_super_lora",
            "dry_run": bool(args.dry_run),
            **plan,
        }
        pareto_res: Optional[Dict[str, object]] = None
        if not args.dry_run:
            for cand in plan["candidates"]:  # type: ignore[index]
                subprocess.run(cand["build_argv"], check=True)
            tune_cases = build_cases_from_stack_profiles(
                [args.auto_tune_preset], lora_dir=args.lora_dir
            )
            for cand in plan["candidates"]:  # type: ignore[index]
                cfg = cand["config"]
                tune_cases.append(
                    BenchCase(
                        name=str(cand["name"]),
                        loras=(
                            LoraAdapterSpec(
                                path=str(cand["output_path"]),
                                scale=1.0,
                                vram_mib=float(cfg.get("estimated_vram_mib", 0.0)),
                            ),
                        ),
                    )
                )
            bench_report = run_benchmark_suite(
                tune_cases,
                binary_path=args.binary,
                model_path=args.model,
                ple_path=args.ple,
                mtp_path=args.mtp,
                spec_mode=args.spec,
                n_ctx=args.ctx,
                kv_format=args.kv,
                os_profile=args.os_profile,
                n_gen=args.n_gen,
                prompt=args.prompt,
                requested_prefill_chunk=args.prefill_chunk,
                use_hip_graph=not args.no_graph,
                dry_run=False,
                dump_logits=not args.no_dump_logits,
                logits_dir=args.logits_dir or None,
                timeout_s=args.timeout,
                kld_warn_threshold=args.kld_warn_threshold,
            )
            payload["benchmark_report"] = bench_report
            safe_cap = float(plan["safe_cap_mib"])  # type: ignore[arg-type]
            by_name = {
                str(c["name"]): c
                for c in bench_report.get("cases", [])  # type: ignore[union-attr]
                if isinstance(c, Mapping)
            }

            def _to_measured(entry):
                m, lc = entry["metrics"], entry["logits_comparison"]
                vram = m["peak_vram_mib"]
                return {
                    "name": entry["name"],
                    "decode_tok_s": m["tg_tok_s"],
                    "vram_mib": vram,
                    "delta_kld": lc["kld"],
                    "top1_match_pct": 100.0 if lc["top1_match"] else 0.0,
                    "vram_headroom_mib": safe_cap - vram,
                }

            errors = _case_errors(bench_report, rank=True)
            errors.extend(f"{case.name}: no benchmark result" for case in tune_cases if case.name not in by_name)
            if errors:
                payload["errors"] = errors
            else:
                unmerged_measured = _to_measured(by_name[args.auto_tune_preset])
                cand_measured = [
                    _to_measured(by_name[str(c["name"])])
                    for c in plan["candidates"]  # type: ignore[index]
                ]
                pareto_res = select_super_lora_pareto_winner(
                    unmerged_measured,
                    cand_measured,
                    max_kld=args.max_kld,
                )
                payload["pareto"] = pareto_res

        md_text = _error_summary(payload.get("errors", [])) + render_auto_tune_report(payload, pareto_res)
        json_text = json.dumps(payload, indent=2) + "\n"
        if args.json_out:
            _write_text_file(args.json_out, json_text)
        if args.md_out:
            _write_text_file(args.md_out, md_text)
        if args.json and not args.markdown:
            print(json_text, end="")
        else:
            print(md_text, end="")
        return int(bool(payload.get("errors")))

    cases = build_case_list(
        args.case,
        stack_profiles=args.stack_profile or None,
        lora_dir=args.lora_dir,
    )

    if args.super_lora_q8:
        existing_names = {c.name for c in cases}
        if SUPER_LORA_PRESET_NAME not in existing_names:
            unmerged_cases = build_cases_from_stack_profiles(
                [SUPER_LORA_PRESET_NAME], lora_dir=args.lora_dir
            )
            for uc in unmerged_cases:
                if uc.name not in existing_names:
                    cases.append(uc)
                    existing_names.add(uc.name)
        if SUPER_LORA_MERGED_CASE_NAME not in existing_names:
            cases.append(
                build_super_lora_merged_case(
                    args.super_lora_q8,
                    lora_dir=args.lora_dir,
                    vram_mib=args.super_lora_vram_mib,
                )
            )

    sweep_scale_vectors: Optional[List[Tuple[float, ...]]] = None
    sweep_adapter_names: Tuple[str, ...] = ()
    if args.sweep_scales:
        non_base = [c for c in cases if c.name != "base" and c.loras]
        if not non_base:
            default_cases = build_cases_from_stack_profiles(["ja_fix_omp"], lora_dir=args.lora_dir)
            template_case = default_cases[1]
        else:
            template_case = non_base[-1]
        base_scales = [sp.scale for sp in template_case.loras]
        sweep_adapter_names = tuple(os.path.basename(sp.path) for sp in template_case.loras)
        sweep_scale_vectors = parse_sweep_scales_spec(args.sweep_scales, base_scales)
        cases = build_sweep_cases(template_case, sweep_scale_vectors)

    report = run_benchmark_suite(
        cases,
        binary_path=args.binary,
        model_path=args.model,
        ple_path=args.ple,
        mtp_path=args.mtp,
        spec_mode=args.spec,
        n_ctx=args.ctx,
        kv_format=args.kv,
        os_profile=args.os_profile,
        n_gen=args.n_gen,
        prompt=args.prompt,
        requested_prefill_chunk=args.prefill_chunk,
        use_hip_graph=not args.no_graph,
        dry_run=args.dry_run,
        dump_logits=not args.no_dump_logits,
        logits_dir=args.logits_dir or None,
        timeout_s=args.timeout,
        kld_warn_threshold=args.kld_warn_threshold,
    )

    pareto_result: Optional[ParetoFrontierResult] = None
    errors = _case_errors(report, rank=sweep_scale_vectors is not None)
    if errors:
        report["errors"] = errors
    elif sweep_scale_vectors is not None:
        report_cases = report.get("cases", [])
        assert isinstance(report_cases, Sequence)
        base_entry = report_cases[0] if report_cases else None
        sweep_points: List[ScaleSweepPoint] = []
        for vec, entry in zip(sweep_scale_vectors, report_cases[1:]):
            if not isinstance(entry, Mapping):
                continue
            lc = entry.get("logits_comparison")
            if isinstance(lc, Mapping) and lc.get("kld") is not None:
                kld_val = float(lc["kld"])  # type: ignore[arg-type]
                cap_score = estimate_case_capability_score(
                    entry, base_entry=base_entry if isinstance(base_entry, Mapping) else None
                )
                metrics = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
                vram_val = metrics.get("peak_vram_mib") if isinstance(metrics, Mapping) else None
                tg_val = metrics.get("tg_tok_s") if isinstance(metrics, Mapping) else None
                sweep_points.append(
                    ScaleSweepPoint(
                        scales=vec,
                        kld=kld_val,
                        capability_score=cap_score,
                        case_name=str(entry.get("name", "")),
                        vram_mib=float(vram_val) if vram_val is not None else None,  # type: ignore[arg-type]
                        tg_tok_s=float(tg_val) if tg_val is not None else None,  # type: ignore[arg-type]
                    )
                )
        pareto_result = compute_kld_pareto_frontier(
            sweep_points,
            max_kld=args.max_kld,
            adapter_names=sweep_adapter_names,
        )
        report["pareto_sweep"] = _pareto_result_to_dict(pareto_result)

    if args.compounding_report:
        md_text = render_compounding_report(report, pareto=pareto_result)
    else:
        md_text = render_markdown_report(report)
    md_text = _error_summary(errors) + md_text
    json_text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        _write_text_file(args.json_out, json_text)
    if args.md_out:
        _write_text_file(args.md_out, md_text)

    if args.json and not args.markdown:
        print(json_text, end="")
    else:
        print(md_text, end="")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
