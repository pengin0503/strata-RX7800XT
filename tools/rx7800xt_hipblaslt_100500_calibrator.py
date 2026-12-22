#!/usr/bin/env python3
"""
RX 7800 XT (gfx1101, ROCm 10.2 / hipBLASLt 1.5.0 = 100500) Calibration & Validation Tool.

Addresses dai8647/RedStrata#1:
- Official gfx1101-hipblaslt-100500.txt shipped only 6 rows at T=8192, causing fallbacks
  on Qwen4-35B-A3B (q4_lite), Flash-Next, and Muse Glimmer 1.5-30B shapes.
- Provides a deterministic shape registry, V1/V2 (`STRATA_HIPBLASLT_TUNING_V2`) table
  emission from `tune_hipblaslt` `best_json=` output, strict `TuningTable::load`-parity
  validation, env hygiene (unsetting `HSA_OVERRIDE_GFX_VERSION`, `GPU_MAX_HW_QUEUES`,
  `STRATA_RDNA23_NO_PLE_MMAP`, `STRATA_RDNA23_SPEC`), plus hardware-free `--dry-run`
  and `--self-test` modes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ARCH_GFX1101 = "gfx1101"
HIPBLASLT_ROCM102_VERSION = 100500
DEFAULT_WORKSPACE_MIB = 32
MALL_WARN_WORKSPACE_MIB = 64
MAX_SAFE_WORKSPACE_MIB = 128

ENV_STRIP_KEYS = (
    "HSA_OVERRIDE_GFX_VERSION",
    "GPU_MAX_HW_QUEUES",
    "STRATA_RDNA23_NO_PLE_MMAP",
    "STRATA_RDNA23_SPEC",
)


@dataclass(frozen=True)
class GemmShape:
    dtype: str  # "f16" or "bf16"
    n: int
    k: int
    ldy: int
    profile: str
    label: str = ""

    def key(self, t_bucket: int) -> Tuple[str, int, int, int, int]:
        return (self.dtype, self.n, self.k, self.ldy, t_bucket)

    def flops_proxy(self, t_bucket: int) -> int:
        return t_bucket * self.n * self.k


# 1. Flash-Next (2560-dim, matching gfx1100/gfx1151-hipblaslt-100500.txt)
FLASH_NEXT_SHAPES: Tuple[GemmShape, ...] = (
    GemmShape("bf16", 10240, 2560, 10240, "flash-next", "fn_ffn_up_bf16"),
    GemmShape("bf16", 10240, 320, 10240, "flash-next", "fn_gate_bf16"),
    GemmShape("bf16", 2560, 2560, 2560, "flash-next", "fn_proj_bf16"),
    GemmShape("bf16", 512, 2560, 512, "flash-next", "fn_kv_bf16"),
    GemmShape("bf16", 320, 10240, 320, "flash-next", "fn_down_bf16"),
    GemmShape("bf16", 128, 2560, 128, "flash-next", "fn_router_bf16"),
    GemmShape("bf16", 48, 2560, 96, "flash-next", "fn_strided_bf16"),
    GemmShape("bf16", 4, 10240, 4, "flash-next", "fn_small_4_bf16"),
    GemmShape("bf16", 1, 2560, 1, "flash-next", "fn_scalar_bf16"),
    GemmShape("f16", 12288, 2560, 12288, "flash-next", "fn_qkv_12k_f16"),
    GemmShape("f16", 10240, 2560, 10240, "flash-next", "fn_ffn_up_f16"),
    GemmShape("f16", 6144, 2560, 6144, "flash-next", "fn_qkv_6k_f16"),
    GemmShape("f16", 2560, 6144, 2560, "flash-next", "fn_o_6k_f16"),
    GemmShape("f16", 2560, 640, 2560, "flash-next", "fn_o_640_f16"),
    GemmShape("f16", 640, 2560, 640, "flash-next", "fn_kv_640_f16"),
    GemmShape("f16", 512, 2560, 512, "flash-next", "fn_kv_512_f16"),
)

# 2. Qwen4-35B-A3B (q4_lite swift_shapes[] + router/gate shapes)
QWEN4_SHAPES: Tuple[GemmShape, ...] = (
    GemmShape("f16", 8192, 2048, 8192, "qwen4", "q4_qkv_8k_f16"),
    GemmShape("f16", 4096, 2048, 4096, "qwen4", "q4_q_4k_f16"),
    GemmShape("f16", 2048, 4096, 2048, "qwen4", "q4_o_4k_f16"),
    GemmShape("f16", 2048, 2048, 2048, "qwen4", "q4_sq_f16"),
    GemmShape("f16", 1024, 2048, 1024, "qwen4", "q4_kv_1k_f16"),
    GemmShape("f16", 512, 2048, 512, "qwen4", "q4_kv_512_f16"),
    GemmShape("f16", 2048, 512, 2048, "qwen4", "q4_down_512_f16"),
    GemmShape("f16", 256, 2048, 256, "qwen4", "q4_router_256_f16"),
    GemmShape("bf16", 8192, 2048, 8192, "qwen4", "q4_qkv_8k_bf16"),
    GemmShape("bf16", 4096, 2048, 4096, "qwen4", "q4_q_4k_bf16"),
    GemmShape("bf16", 2048, 4096, 2048, "qwen4", "q4_o_4k_bf16"),
    GemmShape("bf16", 2048, 2048, 2048, "qwen4", "q4_sq_bf16"),
    GemmShape("bf16", 1024, 2048, 1024, "qwen4", "q4_kv_1k_bf16"),
    GemmShape("bf16", 512, 2048, 512, "qwen4", "q4_kv_512_bf16"),
    GemmShape("bf16", 2048, 512, 2048, "qwen4", "q4_down_512_bf16"),
    GemmShape("bf16", 256, 2048, 256, "qwen4", "q4_router_256_bf16"),
    GemmShape("bf16", 32, 2048, 64, "qwen4", "q4_strided_32_bf16"),
    GemmShape("bf16", 4, 8192, 4, "qwen4", "q4_small_4_bf16"),
    GemmShape("bf16", 1, 2048, 1, "qwen4", "q4_scalar_bf16"),
)

# 3. Muse Glimmer 1.5-30B (hidden=6656, q_dim=4096, kv_dim={256,1024}, ffn_inter=19968)
GLIMMER_SHAPES: Tuple[GemmShape, ...] = (
    GemmShape("f16", 19968, 6656, 19968, "glimmer", "glimmer_ffn_up_f16"),
    GemmShape("f16", 6656, 19968, 6656, "glimmer", "glimmer_ffn_down_f16"),
    GemmShape("f16", 4096, 6656, 4096, "glimmer", "glimmer_q_proj_f16"),
    GemmShape("f16", 6656, 4096, 6656, "glimmer", "glimmer_o_proj_f16"),
    GemmShape("f16", 1024, 6656, 1024, "glimmer", "glimmer_kv_1024_f16"),
    GemmShape("f16", 256, 6656, 256, "glimmer", "glimmer_kv_256_f16"),
    GemmShape("bf16", 19968, 6656, 19968, "glimmer", "glimmer_ffn_up_bf16"),
    GemmShape("bf16", 6656, 19968, 6656, "glimmer", "glimmer_ffn_down_bf16"),
    GemmShape("bf16", 4096, 6656, 4096, "glimmer", "glimmer_q_proj_bf16"),
    GemmShape("bf16", 6656, 4096, 6656, "glimmer", "glimmer_o_proj_bf16"),
    GemmShape("bf16", 1024, 6656, 1024, "glimmer", "glimmer_kv_1024_bf16"),
    GemmShape("bf16", 256, 6656, 256, "glimmer", "glimmer_kv_256_bf16"),
)

SMOKE_SHAPES: Tuple[GemmShape, ...] = (
    GemmShape("f16", 10240, 2560, 10240, "smoke", "smoke_f16"),
    GemmShape("bf16", 10240, 2560, 10240, "smoke", "smoke_bf16"),
)

PROFILE_MAP: Dict[str, Tuple[GemmShape, ...]] = {
    "flash-next": FLASH_NEXT_SHAPES,
    "qwen4": QWEN4_SHAPES,
    "glimmer": GLIMMER_SHAPES,
    "smoke": SMOKE_SHAPES,
}


def select_shapes(profiles: Sequence[str], tokens: Sequence[int]) -> List[Tuple[GemmShape, int]]:
    chosen: List[GemmShape] = []
    seen_shapes = set()
    expanded: List[str] = []
    for p in profiles:
        p = p.strip().lower()
        if not p:
            continue
        if p == "all":
            expanded.extend(["flash-next", "qwen4", "glimmer"])
        else:
            if p not in PROFILE_MAP:
                raise ValueError(f"Unknown profile: {p!r} (valid: all, {', '.join(PROFILE_MAP)})")
            expanded.append(p)
    for p in expanded:
        for s in PROFILE_MAP[p]:
            k = (s.dtype, s.n, s.k, s.ldy)
            if k not in seen_shapes:
                seen_shapes.add(k)
                chosen.append(s)

    jobs: List[Tuple[GemmShape, int]] = []
    for t in tokens:
        if t <= 0:
            raise ValueError(f"Token bucket must be positive, got {t}")
        for s in chosen:
            jobs.append((s, t))
    # Heaviest-first order warms GPU clocks early and stabilizes timing.
    jobs.sort(key=lambda item: (-item[0].flops_proxy(item[1]), item[0].dtype, item[0].n, item[0].k, item[1]))
    return jobs


def sanitized_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    for k in ENV_STRIP_KEYS:
        env.pop(k, None)
    return env


def validate_workspace_mib(workspace_mib: int) -> List[str]:
    if workspace_mib <= 0 or workspace_mib > MAX_SAFE_WORKSPACE_MIB:
        raise ValueError(
            f"workspace_mib={workspace_mib} out of safe range [1, {MAX_SAFE_WORKSPACE_MIB}] for 16 GiB gfx1101"
        )
    warnings: List[str] = []
    if workspace_mib > MALL_WARN_WORKSPACE_MIB:
        warnings.append(
            f"workspace_mib={workspace_mib} exceeds gfx1101 64 MiB MALL; consider --workspace-mib 32"
        )
    return warnings


def validate_table_text(
    text: str,
    *,
    expected_arch: str = ARCH_GFX1101,
    min_version: int = HIPBLASLT_ROCM102_VERSION,
) -> Dict[str, object]:
    """Strict validator mirroring engine/src/prefill/hipblaslt_tuning.hpp:TuningTable::load."""
    errors: List[str] = []
    rows: Dict[Tuple[str, int, int, int, int], Tuple[int, str]] = {}
    fmt_version: Optional[int] = None
    arch = ""
    ver = 0

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if fmt_version is None:
            if len(parts) != 3 or parts[0] not in ("STRATA_HIPBLASLT_TUNING_V1", "STRATA_HIPBLASLT_TUNING_V2"):
                errors.append(f"line {lineno}: invalid header {raw!r}")
                break
            fmt_version = 1 if parts[0].endswith("_V1") else 2
            arch = parts[1]
            try:
                ver = int(parts[2])
            except ValueError:
                errors.append(f"line {lineno}: non-integer version {parts[2]!r}")
                break
            if expected_arch and arch != expected_arch:
                errors.append(f"line {lineno}: arch {arch!r} != expected {expected_arch!r}")
            if ver < min_version:
                errors.append(f"line {lineno}: version {ver} < min_version {min_version}")
            continue

        expected_cols = 6 if fmt_version == 1 else 7
        if len(parts) != expected_cols:
            errors.append(f"line {lineno}: expected {expected_cols} columns, got {len(parts)}")
            continue
        dtype = parts[0]
        if dtype not in ("f16", "bf16"):
            errors.append(f"line {lineno}: unsupported dtype {dtype!r}")
            continue
        try:
            n, k, ldy, t_bucket, sol_id = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]))
        except ValueError:
            errors.append(f"line {lineno}: non-integer numeric field")
            continue
        if n <= 0 or k <= 0 or t_bucket <= 0 or ldy < n or sol_id < 0:
            errors.append(f"line {lineno}: invalid bounds (N={n}, K={k}, ldy={ldy}, T={t_bucket}, sol={sol_id})")
            continue
        kname = parts[6] if fmt_version == 2 else ""
        if fmt_version == 2 and not kname:
            errors.append(f"line {lineno}: empty V2 kernel_name")
            continue
        key = (dtype, n, k, ldy, t_bucket)
        if key in rows:
            errors.append(f"line {lineno}: duplicate key {key}")
            continue
        rows[key] = (sol_id, kname)

    if fmt_version is None and not errors:
        errors.append("empty table: missing STRATA_HIPBLASLT_TUNING_V1/V2 header")

    return {
        "valid": len(errors) == 0,
        "format_version": fmt_version,
        "arch": arch,
        "version": ver,
        "row_count": len(rows),
        "rows": rows,
        "errors": errors,
    }


def parse_best_json_lines(stdout_text: str) -> List[Dict[str, object]]:
    """Extracts `best_json={...}` records emitted by terminal/tools/hip/tune_hipblaslt.cpp."""
    records: List[Dict[str, object]] = []
    for line in stdout_text.splitlines():
        m = re.search(r"best_json=(\{.*\})", line)
        if not m:
            continue
        obj = json.loads(m.group(1))
        records.append(obj)
    return records


def format_tuning_table(
    entries: Sequence[Tuple[str, int, int, int, int, int, str]],
    *,
    fmt: str = "v2",
    arch: str = ARCH_GFX1101,
    version: int = HIPBLASLT_ROCM102_VERSION,
) -> str:
    if fmt not in ("v1", "v2"):
        raise ValueError(f"Unsupported format: {fmt!r}")
    magic = "STRATA_HIPBLASLT_TUNING_V2" if fmt == "v2" else "STRATA_HIPBLASLT_TUNING_V1"
    lines = [
        f"# Generated by tools/rx7800xt_hipblaslt_100500_calibrator.py ({magic})",
        f"{magic} {arch} {version}",
    ]
    seen = set()
    for dtype, n, k, ldy, t_bucket, sol_id, kname in sorted(entries):
        key = (dtype, n, k, ldy, t_bucket)
        if key in seen:
            continue
        seen.add(key)
        if fmt == "v2":
            safe_kname = (kname or "unknown_kernel").replace(" ", "_")
            lines.append(f"{dtype} {n} {k} {ldy} {t_bucket} {sol_id} {safe_kname}")
        else:
            lines.append(f"{dtype} {n} {k} {ldy} {t_bucket} {sol_id}")
    return "\n".join(lines) + "\n"


def check_coverage(
    table_info: Dict[str, object],
    jobs: Sequence[Tuple[GemmShape, int]],
) -> List[Tuple[str, int, int, int, int]]:
    rows = table_info["rows"]
    assert isinstance(rows, dict)
    missing: List[Tuple[str, int, int, int, int]] = []
    for shape, t_bucket in jobs:
        k = shape.key(t_bucket)
        if k not in rows:
            missing.append(k)
    return missing


def build_tune_command(
    tune_bin: str,
    shape: GemmShape,
    t_bucket: int,
    workspace_mib: int,
) -> List[str]:
    return [
        tune_bin,
        "--workspace-mib",
        str(workspace_mib),
        "--tokens",
        str(t_bucket),
        "--shape",
        f"{shape.dtype}:{shape.n}:{shape.k}:{shape.ldy}",
    ]


def run_self_test() -> int:
    # 1. Shape selection & deduplication
    jobs = select_shapes(["flash-next", "qwen4", "glimmer"], [4096, 8192])
    assert len(jobs) >= 80, f"expected >=80 shape*bucket jobs, got {len(jobs)}"
    for s, t in jobs:
        assert s.n > 0 and s.k > 0 and s.ldy >= s.n and t > 0

    # 2. Workspace bounds
    assert validate_workspace_mib(32) == []
    assert len(validate_workspace_mib(96)) == 1
    try:
        validate_workspace_mib(256)
        raise AssertionError("expected ValueError for workspace_mib=256")
    except ValueError:
        pass

    # 3. Env hygiene
    clean = sanitized_env({
        "PATH": "/usr/bin",
        "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
        "GPU_MAX_HW_QUEUES": "1",
        "STRATA_RDNA23_NO_PLE_MMAP": "1",
        "STRATA_RDNA23_SPEC": "1",
    })
    for k in ENV_STRIP_KEYS:
        assert k not in clean
    assert clean["PATH"] == "/usr/bin"

    # 4. V1/V2 formatting + strict validation
    synth_stdout = (
        'best_json={"dtype":"f16","N":19968,"K":6656,"ldy":19968,"T":4096,'
        '"solution_id":4242,"kernel_name":"Cijk_Alik_Bljk_SB_MT128x128"}\n'
    )
    recs = parse_best_json_lines(synth_stdout)
    assert len(recs) == 1
    r = recs[0]
    v2_txt = format_tuning_table(
        [(str(r["dtype"]), int(r["N"]), int(r["K"]), int(r["ldy"]), int(r["T"]), int(r["solution_id"]), str(r["kernel_name"]))],
        fmt="v2",
    )
    res_v2 = validate_table_text(v2_txt)
    assert res_v2["valid"] is True and res_v2["format_version"] == 2 and res_v2["row_count"] == 1

    # 5. Rejection of duplicate keys and ldy < N
    bad_dup = (
        "STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\n"
        "f16 256 256 256 4096 10\n"
        "f16 256 256 256 4096 11\n"
    )
    assert validate_table_text(bad_dup)["valid"] is False
    bad_ldy = "STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\nf16 512 256 256 4096 10\n"
    assert validate_table_text(bad_ldy)["valid"] is False

    # 6. Audit existing repo gfx1101-hipblaslt-100500.txt if present (confirming missing Glimmer/Qwen4 coverage is detected)
    repo_table = Path(__file__).resolve().parents[1] / "terminal" / "tools" / "hip" / "gfx1101-hipblaslt-100500.txt"
    if repo_table.is_file():
        info = validate_table_text(repo_table.read_text(encoding="utf-8"))
        assert info["valid"] is True
        missing = check_coverage(info, select_shapes(["glimmer"], [4096]))
        assert len(missing) == len(GLIMMER_SHAPES), f"expected all Glimmer shapes missing from baseline table, got {len(missing)}"

    print("[SELF-TEST] rx7800xt_hipblaslt_100500_calibrator.py: ALL CHECKS PASSED")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RX 7800 XT (gfx1101) hipBLASLt 100500 calibrator & validator")
    ap.add_argument("--profile", default="all", help="Comma-separated profiles: all,flash-next,qwen4,glimmer,smoke")
    ap.add_argument("--tokens", default="4096,8192", help="Comma-separated token buckets (default: 4096,8192)")
    ap.add_argument("--format", choices=("v1", "v2"), default="v2", help="Tuning table format (default: v2)")
    ap.add_argument("--workspace-mib", type=int, default=DEFAULT_WORKSPACE_MIB, help="Workspace cap in MiB (default: 32)")
    ap.add_argument("--tune-bin", default="./build/tune_hipblaslt", help="Path to tune_hipblaslt binary")
    ap.add_argument("--out-file", default="", help="Destination tuning table path")
    ap.add_argument("--check-file", default="", help="Validate an existing table and report missing profile shapes")
    ap.add_argument("--dry-run", action="store_true", help="Print JSON shape manifest & sample commands without GPU execution")
    ap.add_argument("--execute", action="store_true", help="Run tune_hipblaslt in isolated per-shape subprocesses on gfx1101")
    ap.add_argument("--self-test", action="store_true", help="Run hardware-free unit self-tests")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    warnings = validate_workspace_mib(args.workspace_mib)
    profiles = [p.strip() for p in args.profile.split(",") if p.strip()]
    tokens = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    jobs = select_shapes(profiles, tokens)

    if args.check_file:
        p = Path(args.check_file)
        info = validate_table_text(p.read_text(encoding="utf-8"))
        missing = check_coverage(info, jobs)
        out = {
            "file": str(p),
            "valid": info["valid"],
            "format_version": info["format_version"],
            "arch": info["arch"],
            "version": info["version"],
            "row_count": info["row_count"],
            "required_jobs": len(jobs),
            "missing_count": len(missing),
            "errors": info["errors"],
            "warnings": warnings,
        }
        print(json.dumps(out, indent=2))
        return 0 if (info["valid"] and len(missing) == 0) else 2

    if args.dry_run or not args.execute:
        sample_cmds = [build_tune_command(args.tune_bin, s, t, args.workspace_mib) for s, t in jobs[:4]]
        manifest = {
            "mode": "dry_run",
            "arch": ARCH_GFX1101,
            "hipblaslt_version": HIPBLASLT_ROCM102_VERSION,
            "format": args.format,
            "profiles": profiles,
            "tokens": tokens,
            "workspace_mib": args.workspace_mib,
            "total_jobs": len(jobs),
            "env_stripped": list(ENV_STRIP_KEYS),
            "warnings": warnings,
            "sample_commands": sample_cmds,
        }
        print(json.dumps(manifest, indent=2))
        return 0

    # Live --execute mode (runs on bare-metal RX 7800 XT ROCm 10.2)
    env = sanitized_env()
    entries: List[Tuple[str, int, int, int, int, int, str]] = []
    for idx, (shape, t_bucket) in enumerate(jobs, start=1):
        cmd = build_tune_command(args.tune_bin, shape, t_bucket, args.workspace_mib)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[calibrator] WARN ({idx}/{len(jobs)}): {shape.label} T={t_bucket} rc={proc.returncode}", file=sys.stderr)
            continue
        for rec in parse_best_json_lines(proc.stdout):
            entries.append((
                str(rec.get("dtype", shape.dtype)),
                int(rec.get("N", shape.n)),
                int(rec.get("K", shape.k)),
                int(rec.get("ldy", shape.ldy)),
                int(rec.get("T", t_bucket)),
                int(rec["solution_id"]),
                str(rec.get("kernel_name", "")),
            ))

    table_text = format_tuning_table(entries, fmt=args.format)
    check = validate_table_text(table_text)
    if not check["valid"]:
        print(f"[calibrator] ERROR: generated table failed validation: {check['errors']}", file=sys.stderr)
        return 1
    if args.out_file:
        out_p = Path(args.out_file)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(out_p.parent), delete=False) as tf:
            tf.write(table_text)
            tmp_name = tf.name
        os.replace(tmp_name, out_p)
        print(f"[calibrator] wrote {check['row_count']} rows ({args.format}) to {out_p}")
    else:
        sys.stdout.write(table_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
