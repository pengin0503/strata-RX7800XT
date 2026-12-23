#!/usr/bin/env python3
"""RX 7800 XT Muse Glimmer 1.5-30B IQ3_XXS INT8-WMMA Quality & Speed Gate.

Zero-dependency Python 3 (stdlib-only) benchmark & verification harness for
deciding whether to promote `STRATA_GLIMMER_IQ3_I8_WMMA` from opt-in default OFF
(`kDefaultEnableIq3I8Wmma = false`) to default ON (`kDefaultEnableIq3I8Wmma = true`)
in `engine/src/glimmer/glimmer_rx7800xt_guard.hpp`.

Evaluates four mandatory gates on real RX 7800 XT (gfx1101) hardware:
  1. Multi-prompt KLD gate (4 diverse prompts x multi-round verify logits):
       - Headered float32 logit dumps via STRATA_GLIMMER_DUMP_LOGITS_PATH
       - KL(P_base || P_i8) mean / median / p95 / max, TV distance, top-1 / top-5 agreement
       - Thresholds (default): kl_mean <= 0.001 (GOLD), kl_p95 <= 0.005,
         kl_max <= 0.010, top1_agreement >= 0.98
  2. Needle-in-a-Haystack 3/3 exact recall gate (short / mid / long ctx)
  3. 3-run median speed gate (64 tok and 128 tok, default vs i8-WMMA)
  4. /proc/vmstat swap-free invariant gate: SWAP=(0, 0) (delta pswpin=0, pswpout=0)

Verdict:
  - PASS_DEFAULT_ON_READY : all 4 gates pass -> safe to flip kDefaultEnableIq3I8Wmma = true
  - PASS_SCREENING_ONLY   : a non-default profile or extra flags pass this short screen
  - KEEP_OPT_IN           : any gate fails or missing -> keep default OFF

Usage:
  python3 tools/rx7800xt_glimmer_i8_quality_gate.py --self-test
  python3 tools/rx7800xt_glimmer_i8_quality_gate.py --dry-run \\
      --binary ./build/strata-glimmer --model /path/to/glimmer.gguf \\
      --dflash-model /path/to/dflash2.gguf

W12 short screening (reuse current local model and drafter; no new weights):
  python3 tools/rx7800xt_glimmer_i8_quality_gate.py --profile w12 --repeats 1 \
      --binary ./build-glimmer-ninja/strata-glimmer --model /path/to/current.gguf \
      --dflash-model /path/to/dflash2.gguf --out-dir w12_screen
  Use --dry-run first. Both arms inherit the same unrelated environment,
  including ring and KV layout settings. The pair toggles only the two W12 flags.
  The short Needle fixtures are not 32K/256K qualification, regardless of --ctx.
  One repeat is screening, not a robust performance measurement.
"""

from __future__ import annotations

import argparse
import array
import datetime as dt
import heapq
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.1.0"

DEFAULT_KL_MEAN_MAX = 0.001
DEFAULT_KL_P95_MAX = 0.005
DEFAULT_KL_MAX_MAX = 0.010
DEFAULT_TOP1_MIN = 0.98
DEFAULT_NEEDLE_REQUIRED = 3

VERDICT_PASS = "PASS_DEFAULT_ON_READY"
VERDICT_KEEP = "KEEP_OPT_IN"
VERDICT_SCREEN = "PASS_SCREENING_ONLY"

PROFILE_CHOICES: Tuple[str, ...] = ("s11p41", "s11p42", "s11p43", "s11p44", "s11p45", "s11p46", "s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "w12", "all")

PROFILE_CANDIDATE_ENV: Dict[str, Dict[str, str]] = {
    "s11p41": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p42": {
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p43": {
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p44": {
        "STRATA_GLIMMER_Q4K_DB_H2": "1",
        "STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE": "1",
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p45": {
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_NORM_I8_VEC4": "1",
        "STRATA_GLIMMER_DF2_ATTN_FLASH2": "1",
        "STRATA_GLIMMER_Q4K_DB_H2": "1",
        "STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE": "1",
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p46": {
        "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_DF2_TOPK_VEC4": "1",
        "STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH": "1",
        "STRATA_GLIMMER_DF2_CTX_KV_BATCH5": "1",
        "STRATA_GLIMMER_IQ3_I8_GRID_CONST": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_NORM_I8_VEC4": "1",
        "STRATA_GLIMMER_DF2_ATTN_FLASH2": "1",
        "STRATA_GLIMMER_Q4K_DB_H2": "1",
        "STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE": "1",
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p47": {
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_ATTN_V3": "1",
        "STRATA_Q4_ASYNC_ELASTIC": "1",
        "STRATA_COALESCE_COLD_DF2": "1",
        "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_DF2_TOPK_VEC4": "1",
        "STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH": "1",
        "STRATA_GLIMMER_DF2_CTX_KV_BATCH5": "1",
        "STRATA_GLIMMER_IQ3_I8_GRID_CONST": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_NORM_I8_VEC4": "1",
        "STRATA_GLIMMER_DF2_ATTN_FLASH2": "1",
        "STRATA_GLIMMER_Q4K_DB_H2": "1",
        "STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE": "1",
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p48": {
        "STRATA_GLIMMER_IQ3_NT_STAGGER": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_ATTN_V3": "1",
        "STRATA_Q4_ASYNC_ELASTIC": "1",
        "STRATA_COALESCE_COLD_DF2": "1",
        "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_DF2_TOPK_VEC4": "1",
        "STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH": "1",
        "STRATA_GLIMMER_DF2_CTX_KV_BATCH5": "1",
        "STRATA_GLIMMER_IQ3_I8_GRID_CONST": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_NORM_I8_VEC4": "1",
        "STRATA_GLIMMER_DF2_ATTN_FLASH2": "1",
        "STRATA_GLIMMER_Q4K_DB_H2": "1",
        "STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE": "1",
        "STRATA_GLIMMER_LORA_PACKED": "1",
        "STRATA_GLIMMER_DF2_LMHEAD_FUSED": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
    },
    "s11p49": {
        "STRATA_GLIMMER_IQ3_NT_STAGGER": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p50": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p51": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p52": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p53": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p54": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p55": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p56": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
    },
    "s11p57": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_GSQ_RCO_MIXED": "1",
    },
    "s11p58": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_GSQ_RCO_MIXED": "1",
        "STRATA_GLIMMER_EMBD_CPU": "1",
    },
    "s11p59": {
        "STRATA_GLIMMER_IQ3_I8_WMMA": "1",
        "STRATA_GLIMMER_Q4K_NT_STAGGER": "1",
        "STRATA_GLIMMER_LMHEAD_W3_NT": "1",
        "STRATA_GLIMMER_PF64_W2": "1",
        "STRATA_GLIMMER_DF2_GU_DIRECT_A": "1",
        "STRATA_GLIMMER_PF64_KV_FUSE": "1",
        "STRATA_GLIMMER_SWA_FLASH2": "1",
        "STRATA_GLIMMER_GLOBAL_KV_Q4": "1",
        "STRATA_GLIMMER_GSQ_RCO_MIXED": "1",
        "STRATA_GLIMMER_EMBD_CPU": "1",
        "STRATA_GLIMMER_LMHEAD_W3": "1",
    },
    "w12": {
        "STRATA_GLIMMER_SWA_WMMA_PREFILL": "1",
        "STRATA_GLIMMER_GLOBAL_Q8_WMMA": "1",
    },
}

DEFAULT_HOST_TESTS: Tuple[str, ...] = (
    "tests/test_speed_quality_s11p41.cpp",
    "tests/test_speed_quality_s11p42.cpp",
)
OPTIONAL_HOST_TEST_S11P43 = "tests/test_speed_quality_s11p43.cpp"
OPTIONAL_HOST_TEST_S11P44 = "tests/test_speed_quality_s11p44.cpp"
OPTIONAL_HOST_TEST_S11P45 = "tests/test_speed_quality_s11p45.cpp"
OPTIONAL_HOST_TEST_S11P46 = "tests/test_speed_quality_s11p46.cpp"
OPTIONAL_HOST_TEST_S11P47 = "tests/test_speed_quality_s11p47.cpp"
OPTIONAL_HOST_TEST_S11P48 = "tests/test_speed_quality_s11p48.cpp"
OPTIONAL_HOST_TEST_S11P49 = "tests/test_speed_quality_s11p49.cpp"
OPTIONAL_HOST_TEST_S11P50 = "tests/test_speed_quality_s11p50.cpp"
OPTIONAL_HOST_TEST_S11P51 = "tests/test_speed_quality_s11p51.cpp"
OPTIONAL_HOST_TEST_S11P52 = "tests/test_speed_quality_s11p52.cpp"
OPTIONAL_HOST_TEST_S11P53 = "tests/test_speed_quality_s11p53.cpp"
OPTIONAL_HOST_TEST_S11P54 = "tests/test_speed_quality_s11p54.cpp"
OPTIONAL_HOST_TEST_S11P55 = "tests/test_speed_quality_s11p55.cpp"
OPTIONAL_HOST_TEST_S11P56 = "tests/test_speed_quality_s11p56.cpp"
OPTIONAL_HOST_TEST_S11P57 = "tests/test_speed_quality_s11p57.cpp"
OPTIONAL_HOST_TEST_S11P58 = "tests/test_speed_quality_s11p58.cpp"
OPTIONAL_HOST_TEST_S11P59 = "tests/test_speed_quality_s11p59.cpp"


def parse_extra_env(items: Sequence[str]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --extra-env {item!r}: expected KEY=VAL")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --extra-env {item!r}: empty key")
        if not re.fullmatch(r"STRATA_[A-Z0-9_]+", key) or key in {
            "STRATA_GLIMMER_DUMP_LOGITS_PATH",
            "STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS",
            "STRATA_GLIMMER_DIAG",
        }:
            raise ValueError(f"Unsupported comparison flag {key!r}")
        parsed[key] = val
    return parsed


def resolve_profile_env(
    profile: str,
    extra_env: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    if profile not in PROFILE_CANDIDATE_ENV:
        raise ValueError(f"Unknown profile: {profile!r}")
    cand_env = dict(PROFILE_CANDIDATE_ENV[profile])
    cand_env.update(extra_env)
    base_env = {k: "0" for k in cand_env}
    return base_env, cand_env


def run_host_preflight_tests(
    repo_root: Path,
    include_s11p43: bool = False,
    include_s11p44: bool = False,
    include_s11p45: bool = False,
    include_s11p46: bool = False,
    include_s11p47: bool = False,
    include_s11p48: bool = False,
    include_s11p49: bool = False,
    include_s11p50: bool = False,
    include_s11p51: bool = False,
    include_s11p52: bool = False,
    include_s11p53: bool = False,
    include_s11p54: bool = False,
    include_s11p55: bool = False,
    include_s11p56: bool = False,
    include_s11p57: bool = False,
    include_s11p58: bool = False,
    include_s11p59: bool = False,
) -> None:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++ compiler (g++ or clang++) found for --run-host-tests")
    sources: List[Path] = [repo_root / rel for rel in DEFAULT_HOST_TESTS]
    s11p43_path = repo_root / OPTIONAL_HOST_TEST_S11P43
    if include_s11p43 and s11p43_path.is_file():
        sources.append(s11p43_path)
    s11p44_path = repo_root / OPTIONAL_HOST_TEST_S11P44
    if include_s11p44 and s11p44_path.is_file():
        sources.append(s11p44_path)
    s11p45_path = repo_root / OPTIONAL_HOST_TEST_S11P45
    if include_s11p45 and s11p45_path.is_file():
        sources.append(s11p45_path)
    s11p46_path = repo_root / OPTIONAL_HOST_TEST_S11P46
    if include_s11p46 and s11p46_path.is_file():
        sources.append(s11p46_path)
    s11p47_path = repo_root / OPTIONAL_HOST_TEST_S11P47
    if include_s11p47 and s11p47_path.is_file():
        sources.append(s11p47_path)
    s11p48_path = repo_root / OPTIONAL_HOST_TEST_S11P48
    if include_s11p48 and s11p48_path.is_file():
        sources.append(s11p48_path)
    s11p49_path = repo_root / OPTIONAL_HOST_TEST_S11P49
    if include_s11p49 and s11p49_path.is_file():
        sources.append(s11p49_path)
    s11p50_path = repo_root / OPTIONAL_HOST_TEST_S11P50
    s11p51_path = repo_root / OPTIONAL_HOST_TEST_S11P51
    if include_s11p51 and s11p51_path.is_file():
        sources.append(s11p51_path)
    s11p52_path = repo_root / OPTIONAL_HOST_TEST_S11P52
    if include_s11p52 and s11p52_path.is_file():
        sources.append(s11p52_path)
    s11p53_path = repo_root / OPTIONAL_HOST_TEST_S11P53
    if include_s11p53 and s11p53_path.is_file():
        sources.append(s11p53_path)
    s11p54_path = repo_root / OPTIONAL_HOST_TEST_S11P54
    if include_s11p54 and s11p54_path.is_file():
        sources.append(s11p54_path)
    s11p55_path = repo_root / OPTIONAL_HOST_TEST_S11P55
    if include_s11p55 and s11p55_path.is_file():
        sources.append(s11p55_path)
    s11p56_path = repo_root / OPTIONAL_HOST_TEST_S11P56
    if include_s11p56 and s11p56_path.is_file():
        sources.append(s11p56_path)
    s11p57_path = repo_root / OPTIONAL_HOST_TEST_S11P57
    if include_s11p57 and s11p57_path.is_file():
        sources.append(s11p57_path)
    s11p58_path = repo_root / OPTIONAL_HOST_TEST_S11P58
    if include_s11p58 and s11p58_path.is_file():
        sources.append(s11p58_path)
    s11p59_path = repo_root / OPTIONAL_HOST_TEST_S11P59
    if include_s11p59 and s11p59_path.is_file():
        sources.append(s11p59_path)
    if include_s11p50 and s11p50_path.is_file():
        sources.append(s11p50_path)
    missing = [str(s) for s in sources if not s.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing host test source(s): {', '.join(missing)}")
    with tempfile.TemporaryDirectory(prefix="glimmer_host_tests_") as td:
        tdir = Path(td)
        for src in sources:
            out_bin = tdir / src.stem
            compile_cmd = [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wconversion", "-Werror",
                f"-I{repo_root / 'engine' / 'src' / 'glimmer'}",
                f"-I{repo_root / 'engine' / 'include'}",
                str(src), "-o", str(out_bin),
            ]
            print(f"[HOST-TEST] Compiling {src.name}...")
            subprocess.run(compile_cmd, check=True)
            print(f"[HOST-TEST] Running {src.name}...")
            subprocess.run([str(out_bin)], check=True)

KLD_PROMPTS: List[Tuple[str, str]] = [
    (
        "ja_tech",
        "RDNA3アーキテクチャのWave32実行モデルとInfinity CacheがLLM推論のスループットに与える影響を技術的に説明してください。",
    ),
    (
        "en_code",
        "Write a concise C++20 lock-free ring buffer for single-producer single-consumer telemetry and explain the memory_order choices.",
    ),
    (
        "math_reason",
        "A cache has 64 MiB capacity and 256-byte lines. Compute the exact number of cache lines, then explain why power-of-two alignment avoids split transactions.",
    ),
    (
        "creative_ja",
        "秋の宮崎の海岸線で、夕暮れ時に静かに波の音を聞きながら新しいアイデアを思いつく短いエッセイを書いてください。",
    ),
]

NEEDLE_CASES: List[Tuple[str, str, str]] = [
    (
        "needle_early",
        "ALPHA-7392-MIYAZAKI",
        "The secret verification code for Archive One is ALPHA-7392-MIYAZAKI. "
        + ("Standard operational telemetry recorded nominal status across all subsystems. " * 28)
        + "Question: What is the exact secret verification code for Archive One? Answer with the code only:",
    ),
    (
        "needle_middle",
        "DELTA-4819-RDNA3",
        ("Routine sensor log entry confirmed stable thermal headroom and zero swap activity. " * 22)
        + "The secret verification code for Archive Two is DELTA-4819-RDNA3. "
        + ("Routine sensor log entry confirmed stable thermal headroom and zero swap activity. " * 22)
        + "Question: What is the exact secret verification code for Archive Two? Answer with the code only:",
    ),
    (
        "needle_late",
        "OMEGA-9054-GLIMMER",
        ("Background diagnostic packet verified memory bandwidth within expected nominal bounds. " * 40)
        + "The secret verification code for Archive Three is OMEGA-9054-GLIMMER. "
        + ("Background diagnostic packet verified memory bandwidth within expected nominal bounds. " * 4)
        + "Question: What is the exact secret verification code for Archive Three? Answer with the code only:",
    ),
]

_TOKS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", re.IGNORECASE)
_VERIFY_MS_RE = re.compile(r"verify[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_DRAFT_MS_RE = re.compile(r"draft[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
_ACC_RE = re.compile(r"acc(?:ept(?:ed)?)?[=:\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass(frozen=True)
class LogitMetrics:
    case_id: str
    rows: int
    vocab_size: int
    kl_mean: float
    kl_median: float
    kl_p95: float
    kl_max: float
    tv_mean: float
    top1_matches: int
    top1_agreement: float
    top5_agreement: float
    max_abs_logit_diff: float
    passed: bool


@dataclass(frozen=True)
class NeedleResult:
    case_id: str
    expected: str
    found: bool
    output_excerpt: str


@dataclass(frozen=True)
class SpeedArmMetrics:
    tokens: int
    arm: str
    tok_s_runs: List[float]
    tok_s_median: float
    verify_ms_median: Optional[float]
    draft_ms_median: Optional[float]
    acc_median: Optional[float]


@dataclass(frozen=True)
class SwapSnapshot:
    pswpin: int
    pswpout: int


def read_vmstat_swap(vmstat_path: Path = Path("/proc/vmstat")) -> Optional[SwapSnapshot]:
    if not vmstat_path.is_file():
        return None
    pswpin = 0
    pswpout = 0
    found_in = False
    found_out = False
    try:
        for line in vmstat_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            if parts[0] == "pswpin":
                pswpin = int(parts[1])
                found_in = True
            elif parts[0] == "pswpout":
                pswpout = int(parts[1])
                found_out = True
    except OSError:
        return None
    if not (found_in and found_out):
        return None
    return SwapSnapshot(pswpin=pswpin, pswpout=pswpout)


def load_headered_logits(path: Path) -> Tuple[int, int, memoryview]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: file too small ({len(raw)} bytes)")
    vocab_size, rows = struct.unpack_from("<ii", raw, 0)
    expected = 8 + 4 * vocab_size * rows
    if vocab_size <= 0 or rows <= 0 or len(raw) != expected:
        raise ValueError(
            f"{path}: invalid headered logit dump (vocab={vocab_size}, rows={rows}, bytes={len(raw)}, expected={expected})"
        )
    payload = memoryview(raw)[8:]
    if sys.byteorder == "little":
        vals = payload.cast("f")
    else:
        arr = array.array("f")
        arr.frombytes(payload)
        arr.byteswap()
        vals = memoryview(arr).toreadonly()
    return vocab_size, rows, vals


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _row_kl_tv_top(
    base_row: Sequence[float], cand_row: Sequence[float]
) -> Tuple[float, float, bool, float, float]:
    n = len(base_row)
    b_max = max(base_row)
    c_max = max(cand_row)

    b_sum = 0.0
    c_sum = 0.0
    max_diff = 0.0
    for i in range(n):
        bv = base_row[i]
        cv = cand_row[i]
        d = abs(bv - cv)
        if d > max_diff:
            max_diff = d
        b_sum += math.exp(bv - b_max)
        c_sum += math.exp(cv - c_max)

    log_zb = b_max + math.log(b_sum)
    log_zc = c_max + math.log(c_sum)

    kl = 0.0
    tv_acc = 0.0
    for i in range(n):
        log_pb = base_row[i] - log_zb
        log_pc = cand_row[i] - log_zc
        pb = math.exp(log_pb)
        pc = math.exp(log_pc)
        if pb > 0.0:
            kl += pb * (log_pb - log_pc)
        tv_acc += abs(pb - pc)

    kl = max(0.0, kl)
    tv = 0.5 * tv_acc

    k = min(5, n)
    b_top = heapq.nlargest(k, range(n), key=base_row.__getitem__)
    c_top = heapq.nlargest(k, range(n), key=cand_row.__getitem__)
    top1_match = b_top[0] == c_top[0]
    top5_overlap = len(set(b_top).intersection(c_top)) / float(k)
    return kl, tv, top1_match, top5_overlap, max_diff


def compare_logit_files(
    case_id: str,
    base_path: Path,
    cand_path: Path,
    kl_mean_max: float = DEFAULT_KL_MEAN_MAX,
    kl_p95_max: float = DEFAULT_KL_P95_MAX,
    kl_max_max: float = DEFAULT_KL_MAX_MAX,
    top1_min: float = DEFAULT_TOP1_MIN,
) -> LogitMetrics:
    b_v, b_r, b_vals = load_headered_logits(base_path)
    c_v, c_r, c_vals = load_headered_logits(cand_path)
    if b_v != c_v:
        raise ValueError(f"{case_id}: vocab mismatch ({b_v} vs {c_v})")
    rows = min(b_r, c_r)
    if rows <= 0:
        raise ValueError(f"{case_id}: zero rows")

    kls: List[float] = []
    tvs: List[float] = []
    top1_hits = 0
    top5_sum = 0.0
    max_diff = 0.0
    for r in range(rows):
        off = r * b_v
        kl, tv, t1, t5, md = _row_kl_tv_top(b_vals[off : off + b_v], c_vals[off : off + b_v])
        kls.append(kl)
        tvs.append(tv)
        if t1:
            top1_hits += 1
        top5_sum += t5
        if md > max_diff:
            max_diff = md

    kls_sorted = sorted(kls)
    kl_mean = statistics.fmean(kls)
    kl_med = statistics.median(kls_sorted)
    kl_p95 = _percentile(kls_sorted, 0.95)
    kl_mx = kls_sorted[-1]
    tv_mean = statistics.fmean(tvs)
    top1_ag = top1_hits / float(rows)
    top5_ag = top5_sum / float(rows)
    passed = (
        kl_mean <= kl_mean_max
        and kl_p95 <= kl_p95_max
        and kl_mx <= kl_max_max
        and top1_ag >= top1_min
    )
    return LogitMetrics(
        case_id=case_id,
        rows=rows,
        vocab_size=b_v,
        kl_mean=kl_mean,
        kl_median=kl_med,
        kl_p95=kl_p95,
        kl_max=kl_mx,
        tv_mean=tv_mean,
        top1_matches=top1_hits,
        top1_agreement=top1_ag,
        top5_agreement=top5_ag,
        max_abs_logit_diff=max_diff,
        passed=passed,
    )


def evaluate_gate_verdict(
    kld_results: Sequence[LogitMetrics],
    needle_results: Sequence[NeedleResult],
    speed_results: Sequence[SpeedArmMetrics],
    swap_delta: Optional[Tuple[int, int]],
) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if not kld_results:
        reasons.append("missing_kld_results")
    else:
        for kr in kld_results:
            if not kr.passed:
                reasons.append(
                    f"kld_fail:{kr.case_id}(mean={kr.kl_mean:.6f},p95={kr.kl_p95:.6f},max={kr.kl_max:.6f},top1={kr.top1_agreement:.4f})"
                )

    needle_hits = sum(1 for n in needle_results if n.found)
    if len(needle_results) < DEFAULT_NEEDLE_REQUIRED or needle_hits < len(needle_results):
        reasons.append(f"needle_fail:{needle_hits}/{len(needle_results)}")

    if swap_delta is None:
        reasons.append("swap_vmstat_unavailable")
    elif swap_delta != (0, 0):
        reasons.append(f"swap_nonzero:{swap_delta}")

    by_tok_arm = {(s.tokens, s.arm): s for s in speed_results}
    for tokens in (64, 128):
        for arm in ("default", "i8_wmma"):
            metric = by_tok_arm.get((tokens, arm))
            if (metric is None or not metric.tok_s_runs or
                not all(math.isfinite(v) and v > 0 for v in
                        [*metric.tok_s_runs, metric.tok_s_median])):
                reasons.append(f"invalid_speed:{tokens}:{arm}")
    if (128, "default") in by_tok_arm and (128, "i8_wmma") in by_tok_arm:
        base_spd = by_tok_arm[(128, "default")].tok_s_median
        i8_spd = by_tok_arm[(128, "i8_wmma")].tok_s_median
        if base_spd > 0.0 and i8_spd < base_spd:
            reasons.append(f"speed_regression_128tok:{i8_spd:.2f}<{base_spd:.2f}")

    return (VERDICT_PASS if not reasons else VERDICT_KEEP), reasons


def build_runner_cmd(
    binary: str,
    model: str,
    dflash_model: str,
    prompt: str,
    max_tokens: int,
    ctx: int,
) -> List[str]:
    cmd = [
        binary,
        "--run-gpu",
        "--model",
        model,
        "--ctx",
        str(ctx),
        "--temp",
        "0",
        "--max-tokens",
        str(max_tokens),
        "--prompt",
        prompt,
    ]
    if dflash_model:
        cmd.extend(["--dflash-model", dflash_model])
    return cmd


def parse_speed_output(stdout_text: str) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    tok_s_vals = [float(m.group(1)) for m in _TOKS_RE.finditer(stdout_text)]
    tok_s = tok_s_vals[-1] if tok_s_vals else 0.0
    v_m = _VERIFY_MS_RE.findall(stdout_text)
    d_m = _DRAFT_MS_RE.findall(stdout_text)
    a_m = _ACC_RE.findall(stdout_text)
    return (
        tok_s,
        float(v_m[-1]) if v_m else None,
        float(d_m[-1]) if d_m else None,
        float(a_m[-1]) if a_m else None,
    )


# The actual --run-gpu summary distinguishes prefill from decode and reports
# generated token count. Do not accept prefill or diagnostics as decode.
_DECODE_RE = re.compile(
    r"^  Decode : (\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s, [0-9.]+ ms/tok\)$",
    re.MULTILINE,
)


def parse_live_speed(stdout: str, tokens: int) -> float:
    matches = list(_DECODE_RE.finditer(stdout))
    if len(matches) != 1:
        return 0.0
    count, ms, tok_s = matches[0].groups()
    try:
        elapsed, speed = float(ms), float(tok_s)
    except ValueError:
        return 0.0
    if int(count) != tokens or not all(math.isfinite(v) and v > 0 for v in (elapsed, speed)):
        return 0.0
    return speed


def generated_answer(stdout: str) -> str:
    parts = stdout.splitlines()
    markers = [i for i, line in enumerate(parts) if line.startswith("  Output : ")]
    if len(markers) != 1:
        return ""
    i = markers[0]
    return "\n".join([parts[i][len("  Output : "):], *parts[i+1:]]).strip()


def render_markdown_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# RX 7800 XT Glimmer 1.5-30B Quality & Speed Gate")
    lines.append("")
    lines.append(f"- Timestamp: `{report['timestamp_utc']}`")
    lines.append(f"- Verdict: **`{report['verdict']}`**")
    if "profile" in report:
        lines.append(f"- Profile: `{report['profile']}`")
        lines.append(f"- Pair overrides: `{json.dumps(report['profile_envs'], sort_keys=True)}`")
    if report["verdict"] == VERDICT_SCREEN:
        lines.append("- Screening only: no default promotion. Full long-context/held-out qualification remains required.")
    lines.append(f"- Swap Delta `(pswpin, pswpout)`: `{report['swap_delta']}`")
    if report["failure_reasons"]:
        lines.append(f"- Failure Reasons: `{', '.join(report['failure_reasons'])}`")
    lines.append("")
    lines.append("## KLD Gate (Baseline vs candidate)")
    lines.append("")
    lines.append("| Case | Rows | KL Mean | KL p95 | KL Max | TV Mean | Top-1 | Top-5 | Pass |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in report["kld"]:
        lines.append(
            f"| {k['case_id']} | {k['rows']} | {k['kl_mean']:.6f} | {k['kl_p95']:.6f} | "
            f"{k['kl_max']:.6f} | {k['tv_mean']:.6f} | {k['top1_agreement']*100:.2f}% | "
            f"{k['top5_agreement']*100:.2f}% | {'PASS' if k['passed'] else 'FAIL'} |"
        )
    lines.append("")
    lines.append("## Needle 3/3 Gate (candidate)")
    lines.append("")
    lines.append("| Case | Expected | Found |")
    lines.append("|---|---|---|")
    for n in report["needle"]:
        lines.append(f"| {n['case_id']} | `{n['expected']}` | {'PASS' if n['found'] else 'FAIL'} |")
    lines.append("")
    if report["speed"]:
        lines.append("## 3-Run Median Speed")
        lines.append("")
        lines.append("| Tokens | Arm | Median tok/s | Verify ms/r | Draft ms/r | Acc |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for s in report["speed"]:
            vm = f"{s['verify_ms_median']:.2f}" if s["verify_ms_median"] is not None else "-"
            dm = f"{s['draft_ms_median']:.2f}" if s["draft_ms_median"] is not None else "-"
            am = f"{s['acc_median']:.2f}" if s["acc_median"] is not None else "-"
            lines.append(
                f"| {s['tokens']} | {s['arm']} | {s['tok_s_median']:.2f} | {vm} | {dm} | {am} |"
            )
        lines.append("")
    if report["verdict"] == VERDICT_PASS:
        lines.append("## Default-ON Promotion Instruction")
        lines.append("")
        lines.append(
            "All gates passed. To promote IQ3_XXS INT8-WMMA verify to default-ON, flip the single constant in "
            "`engine/src/glimmer/glimmer_rx7800xt_guard.hpp`:"
        )
        lines.append("```cpp")
        lines.append("inline constexpr bool kDefaultEnableIq3I8Wmma = true;")
        lines.append("```")
    return "\n".join(lines) + "\n"


def _write_synthetic_logits(path: Path, rows: Sequence[Sequence[float]]) -> None:
    vocab = len(rows[0])
    with path.open("wb") as fp:
        fp.write(struct.pack("<ii", vocab, len(rows)))
        for row in rows:
            fp.write(struct.pack(f"<{vocab}f", *row))


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="glimmer_i8_gate_selftest_") as td:
        tdir = Path(td)
        # 1. Passing case (small perturbation -> GOLD KL << 0.001, 100% top-1)
        base_rows = [[5.0, 2.0, 1.0, 0.5, -1.0, -2.0] for _ in range(16)]
        good_rows = [[5.002, 2.001, 0.998, 0.501, -1.002, -1.999] for _ in range(16)]
        bad_rows = [[1.0, 5.5, 1.0, 0.5, -1.0, -2.0] for _ in range(16)]

        b_path = tdir / "base.logits"
        g_path = tdir / "good.logits"
        x_path = tdir / "bad.logits"
        _write_synthetic_logits(b_path, base_rows)
        _write_synthetic_logits(g_path, good_rows)
        _write_synthetic_logits(x_path, bad_rows)

        good_m = compare_logit_files("synth_good", b_path, g_path)
        bad_m = compare_logit_files("synth_bad", b_path, x_path)
        assert good_m.passed, f"Expected good_m PASS, got {good_m}"
        assert good_m.kl_mean < 1e-5, f"Unexpected KL: {good_m.kl_mean}"
        assert good_m.top1_agreement == 1.0
        assert not bad_m.passed, f"Expected bad_m FAIL, got {bad_m}"
        assert bad_m.top1_agreement == 0.0

        needles_ok = [
            NeedleResult(cid, exp, True, exp) for cid, exp, _ in NEEDLE_CASES
        ]
        needles_bad = [
            NeedleResult(NEEDLE_CASES[0][0], NEEDLE_CASES[0][1], True, NEEDLE_CASES[0][1]),
            NeedleResult(NEEDLE_CASES[1][0], NEEDLE_CASES[1][1], False, "WRONG"),
            NeedleResult(NEEDLE_CASES[2][0], NEEDLE_CASES[2][1], True, NEEDLE_CASES[2][1]),
        ]
        speed_ok = [
            SpeedArmMetrics(64, "default", [86.0], 86.0, None, None, None),
            SpeedArmMetrics(64, "i8_wmma", [90.0], 90.0, None, None, None),
            SpeedArmMetrics(128, "default", [86.1, 86.24, 86.4], 86.24, 51.17, 7.73, 5.08),
            SpeedArmMetrics(128, "i8_wmma", [98.5, 99.8, 100.2], 99.8, 40.5, 7.2, 5.08),
        ]

        v_pass, r_pass = evaluate_gate_verdict([good_m], needles_ok, speed_ok, (0, 0))
        assert v_pass == VERDICT_PASS and not r_pass, f"Expected PASS, got {v_pass} {r_pass}"

        v_fail_kld, _ = evaluate_gate_verdict([bad_m], needles_ok, speed_ok, (0, 0))
        assert v_fail_kld == VERDICT_KEEP

        v_fail_needle, _ = evaluate_gate_verdict([good_m], needles_bad, speed_ok, (0, 0))
        assert v_fail_needle == VERDICT_KEEP

        v_fail_swap, _ = evaluate_gate_verdict([good_m], needles_ok, speed_ok, (1, 0))
        assert v_fail_swap == VERDICT_KEEP

        # Speed parser check
        tok_s, v_ms, d_ms, acc = parse_speed_output(
            "verify=46.14 ms/r draft=7.69 ms/r acc=5.08 throughput=94.38 tok/s"
        )
        assert abs(tok_s - 94.38) < 1e-6
        assert v_ms is not None and abs(v_ms - 46.14) < 1e-6
        assert d_ms is not None and abs(d_ms - 7.69) < 1e-6
        assert acc is not None and abs(acc - 5.08) < 1e-6

        # Markdown rendering check
        rep = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": "2026-12-21T00:00:00Z",
            "verdict": v_pass,
            "swap_delta": [0, 0],
            "failure_reasons": [],
            "kld": [asdict(good_m)],
            "needle": [asdict(n) for n in needles_ok],
            "speed": [asdict(s) for s in speed_ok],
        }
        md = render_markdown_report(rep)
        assert "PASS_DEFAULT_ON_READY" in md and "kDefaultEnableIq3I8Wmma = true;" in md

        ex = parse_extra_env(["STRATA_GLIMMER_LORA_PACKED=1", "STRATA_GLIMMER_PF64_W2=0"])
        assert ex == {"STRATA_GLIMMER_LORA_PACKED": "1", "STRATA_GLIMMER_PF64_W2": "0"}
        b_env, c_env = resolve_profile_env("s11p43", ex)
        assert c_env["STRATA_GLIMMER_PF64_W2"] == "0"
        assert c_env["STRATA_GLIMMER_LORA_PACKED"] == "1"
        assert all(v == "0" for v in b_env.values())
        try:
            parse_extra_env(["NO_EQUALS"])
            raise AssertionError("Expected ValueError for malformed --extra-env")
        except ValueError:
            pass

    print("[SELF-TEST] rx7800xt_glimmer_i8_quality_gate.py: ALL CHECKS PASSED")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RX 7800 XT Glimmer 1.5-30B i8-WMMA Quality & Speed Gate")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test and exit")
    ap.add_argument("--dry-run", action="store_true", help="Print hardware command plan without executing")
    ap.add_argument("--binary", default="./build/strata-glimmer", help="Path to strata-glimmer binary")
    ap.add_argument("--model", default="", help="Path to the selected local Muse Glimmer GGUF")
    ap.add_argument("--dflash-model", default="", help="Path to DFlash-2 INT4 Q4_K GGUF")
    ap.add_argument("--ctx", type=int, default=4096, help="Context length (default: 4096)")
    ap.add_argument("--kld-rounds", type=int, default=4, help="Verify rounds to dump per KLD prompt (default: 4)")
    ap.add_argument("--repeats", type=int, default=3, help="Runs per speed arm for median (default: 3)")
    ap.add_argument("--out-dir", default="glimmer_i8_gate_out", help="Output directory for logits & reports")
    ap.add_argument("--profile", choices=PROFILE_CHOICES, default="s11p41", help="One named flag pair (default: s11p41; all is dry-run only)")
    ap.add_argument("--extra-env", action="append", default=[], metavar="KEY=VAL", help="Repeatable KEY=VAL env override for candidate runs")
    ap.add_argument("--run-host-tests", action="store_true", help="Compile and run host C++20 pre-flight tests before GPU runs")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        extra_env = parse_extra_env(args.extra_env)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    profiles_to_run: List[str] = (
        list(PROFILE_CANDIDATE_ENV.keys()) if args.profile == "all" else [args.profile]
    )
    repo_root = Path(__file__).resolve().parent.parent

    out_dir = Path(args.out_dir)
    if args.dry_run:
        profile_envs = {
            prof: {
                "baseline_env": resolve_profile_env(prof, extra_env)[0],
                "candidate_env": resolve_profile_env(prof, extra_env)[1],
            }
            for prof in profiles_to_run
        }
        plan = {
            "mode": "dry_run",
            "profile": args.profile,
            "profiles_to_run": profiles_to_run,
            "extra_env": extra_env,
            "run_host_tests": args.run_host_tests,
            "profile_envs": profile_envs,
            "binary": args.binary,
            "model": args.model or "<MODEL_GGUF>",
            "dflash_model": args.dflash_model or "<DFLASH2_GGUF>",
            "ctx": args.ctx,
            "kld_cases": len(KLD_PROMPTS),
            "kld_rounds_per_case": args.kld_rounds,
            "needle_cases": len(NEEDLE_CASES),
            "speed_arms": ["default (baseline_env)", "i8_wmma (candidate_env)"],
            "speed_tokens": [64, 128],
            "repeats": args.repeats,
            "sample_kld_cmd": build_runner_cmd(
                args.binary, args.model or "<MODEL_GGUF>", args.dflash_model or "<DFLASH2_GGUF>",
                KLD_PROMPTS[0][1], 64, args.ctx,
            ),
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if args.profile == "all":
        ap.error("--profile all is a dry-run inventory; run one named profile per live invocation")
    if args.repeats <= 0 or args.kld_rounds <= 0 or args.ctx <= 0:
        ap.error("repeats, kld-rounds and ctx must be positive")
    base_overrides, candidate_overrides = resolve_profile_env(args.profile, extra_env)
    if base_overrides == candidate_overrides:
        ap.error("baseline and candidate overrides are identical")
    common_env = os.environ.copy()
    for key in ("GPU_MAX_HW_QUEUES", "STRATA_GLIMMER_DUMP_LOGITS_PATH",
                "STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS", "STRATA_GLIMMER_DIAG"):
        common_env.pop(key, None)
    arm_env = {
        "0": {**common_env, **base_overrides},
        "1": {**common_env, **candidate_overrides},
    }

    if not args.model:
        print("Error: --model is required unless --self-test or --dry-run is set", file=sys.stderr)
        return 2

    if args.run_host_tests:
        run_host_preflight_tests(
            repo_root,
            include_s11p43=(args.profile in ("s11p43", "s11p44", "s11p45", "s11p46", "s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p44=(args.profile in ("s11p44", "s11p45", "s11p46", "s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p45=(args.profile in ("s11p45", "s11p46", "s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p46=(args.profile in ("s11p46", "s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p47=(args.profile in ("s11p47", "s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p48=(args.profile in ("s11p48", "s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p49=(args.profile in ("s11p49", "s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p50=(args.profile in ("s11p50", "s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p51=(args.profile in ("s11p51", "s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p52=(args.profile in ("s11p52", "s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p53=(args.profile in ("s11p53", "s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p54=(args.profile in ("s11p54", "s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p55=(args.profile in ("s11p55", "s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p56=(args.profile in ("s11p56", "s11p57", "s11p58", "s11p59", "all")),
            include_s11p57=(args.profile in ("s11p57", "s11p58", "s11p59", "all")),
            include_s11p58=(args.profile in ("s11p58", "s11p59", "all")),
            include_s11p59=(args.profile in ("s11p59", "all")),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    swap_before = read_vmstat_swap()

    # 1. KLD Gate
    kld_results: List[LogitMetrics] = []
    for cid, prompt in KLD_PROMPTS:
        base_file = out_dir / f"kld_{cid}_base.logits"
        i8_file = out_dir / f"kld_{cid}_i8.logits"
        for arm_val, dump_path in (("0", base_file), ("1", i8_file)):
            if dump_path.exists():
                dump_path.unlink()
            env = arm_env[arm_val].copy()
            env["STRATA_GLIMMER_DUMP_LOGITS_PATH"] = str(dump_path)
            env["STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS"] = str(args.kld_rounds)
            cmd = build_runner_cmd(args.binary, args.model, args.dflash_model, prompt, max(64, args.kld_rounds * 16), args.ctx)
            subprocess.run(cmd, env=env, check=True)
        kld_results.append(compare_logit_files(cid, base_file, i8_file))

    # 2. Needle 3/3 Gate (candidate)
    needle_results: List[NeedleResult] = []
    for cid, expected, prompt in NEEDLE_CASES:
        env = arm_env["1"].copy()
        cmd = build_runner_cmd(args.binary, args.model, args.dflash_model, prompt, 32, args.ctx)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        answer = generated_answer(proc.stdout)
        needle_results.append(
            NeedleResult(cid, expected, expected == answer, answer[-240:].replace("\n", " "))
        )

    # 3. 3-run median speed (64 tok and 128 tok)
    speed_results: List[SpeedArmMetrics] = []
    for toks in (64, 128):
        for arm_name, arm_val in (("default", "0"), ("i8_wmma", "1")):
            tok_runs: List[float] = []
            v_runs: List[float] = []
            d_runs: List[float] = []
            a_runs: List[float] = []
            for _ in range(args.repeats):
                env = arm_env[arm_val].copy()
                cmd = build_runner_cmd(args.binary, args.model, args.dflash_model, KLD_PROMPTS[0][1], toks, args.ctx)
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                _, vm, dm, ac = parse_speed_output(proc.stdout + "\n" + proc.stderr)
                tok_runs.append(parse_live_speed(proc.stdout, toks))
                if vm is not None:
                    v_runs.append(vm)
                if dm is not None:
                    d_runs.append(dm)
                if ac is not None:
                    a_runs.append(ac)
            speed_results.append(
                SpeedArmMetrics(
                    tokens=toks,
                    arm=arm_name,
                    tok_s_runs=tok_runs,
                    tok_s_median=statistics.median(tok_runs) if tok_runs else 0.0,
                    verify_ms_median=statistics.median(v_runs) if v_runs else None,
                    draft_ms_median=statistics.median(d_runs) if d_runs else None,
                    acc_median=statistics.median(a_runs) if a_runs else None,
                )
            )

    swap_after = read_vmstat_swap()
    swap_delta: Optional[Tuple[int, int]] = None
    if swap_before is not None and swap_after is not None:
        swap_delta = (swap_after.pswpin - swap_before.pswpin, swap_after.pswpout - swap_before.pswpout)

    verdict, reasons = evaluate_gate_verdict(kld_results, needle_results, speed_results, swap_delta)
    if verdict == VERDICT_PASS and (args.profile != "s11p41" or extra_env or
                                    args.repeats < 3 or args.kld_rounds < 4):
        verdict = VERDICT_SCREEN
    report = {
        "schema_version": SCHEMA_VERSION,
        "profile": args.profile,
        "profile_envs": {"baseline_env": base_overrides, "candidate_env": candidate_overrides},
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "swap_delta": list(swap_delta) if swap_delta is not None else None,
        "failure_reasons": reasons,
        "kld": [asdict(k) for k in kld_results],
        "needle": [asdict(n) for n in needle_results],
        "speed": [asdict(s) for s in speed_results],
    }

    (out_dir / "glimmer_i8_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "glimmer_i8_gate_report.md").write_text(
        render_markdown_report(report), encoding="utf-8"
    )
    print(f"[VERDICT] {verdict} (swap_delta={swap_delta}, report={out_dir / 'glimmer_i8_gate_report.md'})")
    return 0 if verdict in (VERDICT_PASS, VERDICT_SCREEN) else 1


if __name__ == "__main__":
    raise SystemExit(main())
