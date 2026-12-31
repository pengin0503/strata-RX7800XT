#!/usr/bin/env python3
"""Fast zero-idle dev-loop gate for RX 7800 XT (gfx1101) + RTX 3060 (sm_86) on Ubuntu 24.04.5 LTS.

Eliminates the 60-240s GPU-wait bottleneck during kernel iteration via 3 tiered gates:
  1. `elf`   (< 2s, ZERO GPU run): incremental Ninja build of a single target (`strata_kernels` /
             `strata_prefill`) + `llvm-readelf --notes` audit checking `SCR == 0 B`, VGPR/SGPR/LDS
             and RDNA3 (gfx1101) occupancy estimate BEFORE linking `strata` or running the GPU.
  2. `micro` (< 3s, ZERO 20 GB PLE reload): compiles and runs a standalone `.hip`/`.cu` parity +
             microsecond benchmark harness directly on gfx1101 (`hipcc --offload-arch=gfx1101`).
  3. `serve` (< 5s per prompt, ZERO model/PLE reload): queries an already-loaded `strata --serve`
             HTTP instance for instant latency/output regression checks.

Example:
  python3 tools/agy_fast_dev_gate.py elf --target strata_prefill --obj wmma_gemm.cu.o --pattern kernel_bk64
  python3 tools/agy_fast_dev_gate.py micro --src /tmp/test_kernel.hip
  python3 tools/agy_fast_dev_gate.py serve --url http://127.0.0.1:8080/v1/completions --prompt "Hello"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD_DIR = ROOT / "build-linux-gfx1101-q4lite"
ROCM_LLVM_BIN = Path("/opt/rocm/llvm/bin")


def _estimate_rdna3_waves_per_simd(vgpr: int, lds: int, threads: int = 256) -> str:
    """Quick RDNA3 (gfx1101) occupancy sanity estimate (1536 VGPRs/SIMD, 64 KiB LDS/CU, 2 SIMDs/CU? No: 4 SIMDs/WGP, 2 SIMDs/CU)."""
    # RDNA3 CU: 2 SIMD32s (1536 VGPRs/SIMD, max 16 waves/SIMD), 64 KiB LDS/CU.
    waves_per_wg = max(1, (threads + 31) // 32)
    waves_per_simd_per_wg = max(1, (waves_per_wg + 1) // 2)
    wg_vgpr = 1536 // max(1, vgpr * waves_per_simd_per_wg) if vgpr > 0 else 16
    wg_lds = (65536 // lds) if lds > 0 else 16
    wg_cu = max(0, min(wg_vgpr, wg_lds, 16))
    return f"~{wg_cu} WG/CU ({wg_cu * waves_per_wg}w/CU @ {threads}t)"


def cmd_elf(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir)
    if args.target and not args.no_build:
        t0 = time.monotonic()
        cmd = ["cmake", "--build", str(build_dir), "--target", args.target, f"-j{os.cpu_count() or 8}"]
        print(f"[elf] building target={args.target} ...")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            return r.returncode
        print(f"[elf] build finished in {time.monotonic() - t0:.1f}s")

    matches = sorted(build_dir.rglob(args.obj))
    if not matches:
        print(f"[elf] ERROR: object '{args.obj}' not found under {build_dir}", file=sys.stderr)
        return 2

    objcopy = str(ROCM_LLVM_BIN / "llvm-objcopy")
    bundler = str(ROCM_LLVM_BIN / "clang-offload-bundler")
    readelf = str(ROCM_LLVM_BIN / "llvm-readelf")
    pat = re.compile(args.pattern)
    spill_fail = False
    found = 0

    with tempfile.TemporaryDirectory(prefix="agy_elf_") as td:
        fb = os.path.join(td, "code.fb")
        hsaco = os.path.join(td, "code.hsaco")
        for obj in matches:
            subprocess.run([objcopy, "--dump-section=.hip_fatbin=" + fb, str(obj)], check=True)
            tgts = subprocess.check_output([bundler, "-type=o", "-input=" + fb, "-list"], text=True).splitlines()
            gfx_tgts = [t for t in tgts if args.arch in t]
            if not gfx_tgts:
                print(f"[elf] WARN: {args.arch} bundle not found in {obj}")
                continue
            subprocess.run([bundler, "-type=o", f"-targets={gfx_tgts[0]}", "-input=" + fb, "-output=" + hsaco, "-unbundle"], check=True)
            notes = subprocess.check_output([readelf, "--notes", hsaco], text=True)
            for blk in notes.split(".name:"):
                first_line = blk.splitlines()[0].strip() if blk.splitlines() else ""
                if not pat.search(first_line):
                    continue
                found += 1
                vgpr = int(m.group(1)) if (m := re.search(r"\.vgpr_count:\s*(\d+)", blk)) else -1
                sgpr = int(m.group(1)) if (m := re.search(r"\.sgpr_count:\s*(\d+)", blk)) else -1
                lds = int(m.group(1)) if (m := re.search(r"\.group_segment_fixed_size:\s*(\d+)", blk)) else 0
                scr = int(m.group(1)) if (m := re.search(r"\.private_segment_fixed_size:\s*(\d+)", blk)) else -1
                occ = _estimate_rdna3_waves_per_simd(vgpr, lds, args.threads)
                flag = " [FAIL SCR>0!]" if scr > 0 else " [OK]"
                if scr > 0:
                    spill_fail = True
                print(f"  {first_line[:64]:64s} VGPR={vgpr:3d} SGPR={sgpr:3d} LDS={lds:5d} SCR={scr:4d} {occ}{flag}")

    if found == 0:
        print(f"[elf] WARN: no kernels matched pattern /{args.pattern}/ in {args.obj}")
        return 1
    if spill_fail:
        print("[elf] FAIL: flat-scratch spill (SCR > 0 B) detected! Fix before running GPU.", file=sys.stderr)
        return 1
    print(f"[elf] PASS: {found} kernel(s) audited, all SCR == 0 B.")
    return 0


def cmd_micro(args: argparse.Namespace) -> int:
    src = Path(args.src)
    if not src.exists():
        print(f"[micro] ERROR: source file not found: {src}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="agy_micro_") as td:
        exe = os.path.join(td, "micro_test")
        t0 = time.monotonic()
        compile_cmd = [
            "/opt/rocm/bin/hipcc", "-O3", f"--offload-arch={args.arch}",
            f"-I{ROOT / 'engine/include'}", f"-I{ROOT / 'engine/src'}",
            str(src), "-o", exe,
        ] + (args.extra_flags or [])
        print(f"[micro] compiling {src.name} ...")
        r = subprocess.run(compile_cmd)
        if r.returncode != 0:
            return r.returncode
        print(f"[micro] compiled in {time.monotonic() - t0:.2f}s; running on {args.arch} ...")
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("STRATA_DRIVE_TEMP", None)
        t1 = time.monotonic()
        r2 = subprocess.run([exe] + (args.run_args or []), env=env)
        print(f"[micro] finished in {time.monotonic() - t1:.2f}s (rc={r2.returncode})")
        return r2.returncode


def cmd_serve(args: argparse.Namespace) -> int:
    payload = json.dumps({
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        args.url, data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    txt = ""
    if "choices" in body and body["choices"]:
        txt = body["choices"][0].get("text", "")
    elif "content" in body:
        txt = body["content"]
    print(f"[serve] wall={dt*1000:.1f} ms | output={txt[:160]!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fast zero-idle dev-loop gate for RX 7800 XT (gfx1101).")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("elf", help="Incremental target build + instant ELF VGPR/LDS/SCR=0B audit (0s GPU)")
    pe.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR))
    pe.add_argument("--target", default="strata_prefill", help="CMake target (e.g. strata_kernels, strata_prefill)")
    pe.add_argument("--no-build", action="store_true", help="Audit existing .o without invoking cmake")
    pe.add_argument("--obj", required=True, help="Object filename (e.g. wmma_gemm.cu.o)")
    pe.add_argument("--pattern", default=".", help="Regex matching kernel symbol names")
    pe.add_argument("--arch", default="gfx1101")
    pe.add_argument("--threads", type=int, default=256)
    pe.set_defaults(func=cmd_elf)

    pm = sub.add_parser("micro", help="Compile & run standalone HIP microbench/parity test (<3s, 0 PLE reload)")
    pm.add_argument("--src", required=True, help="Path to standalone .hip/.cu test")
    pm.add_argument("--arch", default="gfx1101")
    pm.add_argument("--extra-flags", nargs="*", default=[])
    pm.add_argument("--run-args", nargs="*", default=[])
    pm.set_defaults(func=cmd_micro)

    ps = sub.add_parser("serve", help="Query a persistent `strata --serve` daemon (0s model/PLE reload)")
    ps.add_argument("--url", default="http://127.0.0.1:8080/v1/completions")
    ps.add_argument("--prompt", default="Write a 1-line summary of AMD RDNA3 Wave32.")
    ps.add_argument("--max-tokens", type=int, default=64)
    ps.add_argument("--timeout", type=float, default=120.0)
    ps.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
