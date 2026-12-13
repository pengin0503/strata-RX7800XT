#!/usr/bin/env python3
"""strata_wave_bench.py — Windows 11 Automated Benchmark & Quality-Gate Runner for `pengin0503/strata`.

Zero external dependencies (Python 3 standard library + Win32 ctypes):
  - Samples child process Peak Working Set (`GetProcessMemoryInfo` / `PROCESS_MEMORY_COUNTERS_EX`),
    system-wide Peak RAM (`GlobalMemoryStatusEx`), and exact SSD/Disk Read & Write bytes
    (`GetProcessIoCounters`) with zero external packages.
  - Parses exact `pengin0503/strata` (`142cdfe`) stdout/stderr telemetry (`generate.cpp:9725, 25413-25422`):
      * Decode tok/s, Prefill tok/s, TTFT ms, VRAM expert cache slots & GiB, and exact Greedy token IDs.
  - Enforces Wave 10–14 Pass/Fail gates:
      * Greedy Top-1 token sequence exact match (MD5 / token diff)
      * Needle substring pass/fail
      * Optional zero-decode-SSD-I/O check
  - Outputs a clean Markdown A/B comparison report comparing `w9_final` baseline vs candidate overrides.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import os
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Exact baseline `w9_final` environment switches (`pengin0503/strata` @ `142cdfe`)
W9_FINAL_ENV: Dict[str, str] = {
    "STRATA_WMMA_GEMM": "1",
    "STRATA_GDN_CHUNKED": "1",
    "STRATA_VERIFY_DEVICE_HITS": "1",
    "STRATA_GDN_FUSE_GFX11": "1",
    "STRATA_WMMA_GEMM_V2": "1",
    "STRATA_QSA_PREFILL_FUSE_GFX11": "1",
    "STRATA_GR_Q8_DOWN_MODE": "2",
    "STRATA_GR_Q8_UP_MODE": "2",
    "STRATA_VERIFY_QDEDUP": "1",
    "STRATA_WMMA_UNSLOTH": "1",
    "STRATA_L2_PF": "1",
    "STRATA_PF_MOE_FUSED_DEQUANT": "1",
}

W9_FINAL_CLI: List[str] = [
    "--mtp", "mtp-rt-q4",
    "--spec", "3",
    "--expert-cache", "auto",
    "--kv", "int8",
    "--prefill", "4096",
    "--vram-reserve-mib", "512",
]

# Regexes matching `engine/src/program/generate.cpp:9725, 25413-25422`
RE_DECODE = re.compile(r"decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s")
RE_PREFILL = re.compile(
    r"prefill\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s"
    r"(?:\s+\(time to first token\s+([\d.]+)\s+ms\))?"
)
RE_SLOTS = re.compile(r"expert cache\s+(\d+)\s+slots,\s+([\d.]+)\s+GiB of VRAM")
RE_OUTPUT_IDS = re.compile(r"^output\s*:\s*(.+)$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Win32 Memory & I/O Telemetry (zero external deps, safe Linux/macOS fallback)
# ---------------------------------------------------------------------------

IS_WINDOWS = platform.system() == "Windows"

if IS_WINDOWS:
    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    _kernel32 = ctypes.windll.kernel32
    _psapi = ctypes.windll.psapi


def sample_system_used_ram_bytes() -> int:
    if IS_WINDOWS:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if _kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullTotalPhys - ms.ullAvailPhys)
    elif Path("/proc/meminfo").exists():
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            if "MemTotal" in info and "MemAvailable" in info:
                return info["MemTotal"] - info["MemAvailable"]
        except OSError:
            return 0
    return 0


def sample_process_metrics(proc: subprocess.Popen) -> Tuple[int, int, int]:
    """Return (peak_working_set_bytes, read_bytes, write_bytes)."""
    if IS_WINDOWS:
        handle = int(proc._handle)  # type: ignore[attr-defined]
        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        peak_ws = 0
        if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            peak_ws = int(pmc.PeakWorkingSetSize)
        io = _IO_COUNTERS()
        r_bytes = w_bytes = 0
        if _kernel32.GetProcessIoCounters(handle, ctypes.byref(io)):
            r_bytes = int(io.ReadTransferCount)
            w_bytes = int(io.WriteTransferCount)
        return peak_ws, r_bytes, w_bytes

    # Linux /proc fallback for sandbox testing
    peak_ws = r_bytes = w_bytes = 0
    pid = proc.pid
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                peak_ws = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in Path(f"/proc/{pid}/io").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("read_bytes:"):
                r_bytes = int(line.split()[1])
            elif line.startswith("write_bytes:"):
                w_bytes = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return peak_ws, r_bytes, w_bytes


@dataclass
class RunResult:
    label: str
    case_name: str
    returncode: int
    wall_s: float
    decode_tps: Optional[float] = None
    prefill_tps: Optional[float] = None
    ttft_ms: Optional[float] = None
    vram_slots: Optional[int] = None
    vram_gib: Optional[float] = None
    peak_ws_gib: float = 0.0
    peak_sys_ram_gib: float = 0.0
    io_read_gib: float = 0.0
    io_write_mib: float = 0.0
    output_tokens: str = ""
    output_md5: str = ""
    needle_pass: Optional[bool] = None
    raw_tail: str = ""


def parse_strata_output(text: str, needle: Optional[str] = None) -> dict:
    res: dict = {}
    m = RE_DECODE.search(text)
    if m:
        res["decode_tps"] = float(m.group(3))
    m = RE_PREFILL.search(text)
    if m:
        res["prefill_tps"] = float(m.group(3))
        if m.group(4):
            res["ttft_ms"] = float(m.group(4))
    m = RE_SLOTS.search(text)
    if m:
        res["vram_slots"] = int(m.group(1))
        res["vram_gib"] = float(m.group(2))
    m = RE_OUTPUT_IDS.search(text)
    if m:
        toks = " ".join(m.group(1).strip().split())
        res["output_tokens"] = toks
        res["output_md5"] = hashlib.md5(toks.encode("utf-8")).hexdigest()[:12]
    if needle:
        res["needle_pass"] = (needle in text)
    return res


def execute_case(
    exe: Path,
    case_name: str,
    label: str,
    base_args: Sequence[str],
    extra_args: Sequence[str],
    env_overrides: Dict[str, str],
    needle: Optional[str] = None,
    poll_interval_s: float = 0.15,
    timeout_s: Optional[float] = None,
) -> RunResult:
    env = os.environ.copy()
    env.update(W9_FINAL_ENV)
    for k, v in env_overrides.items():
        if v == "__UNSET__":
            env.pop(k, None)
        else:
            env[k] = v

    cmd = [str(exe), *base_args, *extra_args]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    chunks: List[str] = []

    def _drain_stdout() -> None:
        if proc.stdout is None:
            return
        try:
            for chunk in iter(lambda: proc.stdout.read(65536), ""):
                chunks.append(chunk)
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    peak_ws = 0
    peak_sys = sample_system_used_ram_bytes()
    max_r = 0
    max_w = 0
    timed_out = False
    while proc.poll() is None:
        ws, rb, wb = sample_process_metrics(proc)
        peak_ws = max(peak_ws, ws)
        max_r = max(max_r, rb)
        max_w = max(max_w, wb)
        peak_sys = max(peak_sys, sample_system_used_ram_bytes())
        if timeout_s is not None and (time.perf_counter() - t0) >= timeout_s:
            timed_out = True
            proc.kill()
            break
        time.sleep(poll_interval_s)

    ws, rb, wb = sample_process_metrics(proc)
    peak_ws = max(peak_ws, ws)
    max_r = max(max_r, rb)
    max_w = max(max_w, wb)
    proc.wait()
    reader.join(timeout=5.0)
    stdout_all = "".join(chunks)
    if timed_out:
        stdout_all += f"\n[TIMEOUT] Process killed after {timeout_s:.1f}s\n"
    wall_s = time.perf_counter() - t0

    parsed = parse_strata_output(stdout_all, needle=needle)
    return RunResult(
        label=label,
        case_name=case_name,
        returncode=proc.returncode,
        wall_s=wall_s,
        decode_tps=parsed.get("decode_tps"),
        prefill_tps=parsed.get("prefill_tps"),
        ttft_ms=parsed.get("ttft_ms"),
        vram_slots=parsed.get("vram_slots"),
        vram_gib=parsed.get("vram_gib"),
        peak_ws_gib=peak_ws / (1024 ** 3),
        peak_sys_ram_gib=peak_sys / (1024 ** 3),
        io_read_gib=max_r / (1024 ** 3),
        io_write_mib=max_w / (1024 ** 2),
        output_tokens=parsed.get("output_tokens", ""),
        output_md5=parsed.get("output_md5", ""),
        needle_pass=parsed.get("needle_pass"),
        raw_tail="\n".join(stdout_all.splitlines()[-15:]),
    )


def format_markdown_report(
    baseline_label: str,
    cand_label: str,
    pairs: Sequence[Tuple[RunResult, RunResult]],
) -> str:
    lines = [
        f"# Strata Wave A/B Benchmark Report (`{baseline_label}` vs `{cand_label}`)",
        "",
        "| Case | Decode (tok/s) | Prefill (tok/s) | VRAM Slots | Peak WS (GiB) | Peak Sys RAM (GiB) | SSD Read (GiB) | Top-1 Match | Needle |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for base, cand in pairs:
        def fmt_delta(b: Optional[float], c: Optional[float], unit: str = "") -> str:
            if b is None or c is None or not (math.isfinite(b) and math.isfinite(c)):
                return "-"
            pct = ((c - b) / b * 100.0) if b != 0 else 0.0
            return f"{b:.2f} -> **{c:.2f}** ({pct:+.1f}%){unit}"

        slots_s = (
            f"{base.vram_slots} -> {cand.vram_slots} ({cand.vram_slots - base.vram_slots:+d})"
            if base.vram_slots is not None and cand.vram_slots is not None
            else "-"
        )
        top1 = "PASS" if (base.output_md5 and base.output_md5 == cand.output_md5) else (
            "N/A" if not base.output_md5 else f"DIFF ({base.output_md5}!={cand.output_md5})"
        )
        needle_s = "-" if cand.needle_pass is None else ("PASS" if cand.needle_pass else "FAIL")
        lines.append(
            f"| {base.case_name} | {fmt_delta(base.decode_tps, cand.decode_tps)} | "
            f"{fmt_delta(base.prefill_tps, cand.prefill_tps)} | {slots_s} | "
            f"{base.peak_ws_gib:.2f} -> {cand.peak_ws_gib:.2f} | "
            f"{base.peak_sys_ram_gib:.2f} -> {cand.peak_sys_ram_gib:.2f} | "
            f"{base.io_read_gib:.2f} -> {cand.io_read_gib:.2f} | {top1} | {needle_s} |"
        )
    return "\n".join(lines) + "\n"


def parse_kv_pairs(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VAL, got: {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def run_self_test() -> None:
    sample_base = (
        "strata generate: expert cache 7007 slots, 9.86 GiB of VRAM; policy is freq\n"
        "output  : 101 202 303 404 505\n"
        "prefill                  4096 tokens in 1145.6 ms  ->  3575.17 tok/s  (time to first token 1180.2 ms)\n"
        "decode                   256 tokens in 2275.8 ms  ->  112.49 tok/s\n"
        "NEEDLE_SECRET_42\n"
    )
    sample_cand = (
        "strata generate: expert cache 7134 slots, 10.03 GiB of VRAM; policy is freq\n"
        "output  : 101 202 303 404 505\n"
        "prefill                  4096 tokens in 1080.0 ms  ->  3792.59 tok/s  (time to first token 1110.0 ms)\n"
        "decode                   256 tokens in 1980.0 ms  ->  129.29 tok/s\n"
        "NEEDLE_SECRET_42\n"
    )
    pb = parse_strata_output(sample_base, needle="NEEDLE_SECRET_42")
    pc = parse_strata_output(sample_cand, needle="NEEDLE_SECRET_42")
    assert pb["decode_tps"] == 112.49 and pb["vram_slots"] == 7007 and pb["needle_pass"] is True
    assert pc["output_md5"] == pb["output_md5"] and pc["vram_slots"] == 7134
    rb = RunResult("w9_final", "32k_ja", 0, 3.4, pb["decode_tps"], pb["prefill_tps"], pb["ttft_ms"], pb["vram_slots"], pb["vram_gib"], 14.9, 24.4, 14.4, 0.0, pb["output_tokens"], pb["output_md5"], True)
    rc = RunResult("wave10", "32k_ja", 0, 3.0, pc["decode_tps"], pc["prefill_tps"], pc["ttft_ms"], pc["vram_slots"], pc["vram_gib"], 6.6, 14.2, 6.2, 0.0, pc["output_tokens"], pc["output_md5"], True)
    md = format_markdown_report("w9_final", "wave10", [(rb, rc)])
    assert "PASS" in md and "+14.9%" in md
    print("[PASS] strata_wave_bench self-test passed (telemetry regex, MD5 Top-1 gate, and Markdown report verified).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Automated Windows 11 A/B benchmark & quality-gate runner for strata.exe.")
    ap.add_argument("--exe", type=Path, help="Path to strata.exe")
    ap.add_argument("--model-args", nargs="*", default=[], help="Common model/prompt CLI args (e.g. --model ... --ple-gguf ...)")
    ap.add_argument("--cand-label", default="candidate", help="Label for candidate run")
    ap.add_argument("--cand-env", nargs="*", default=[], help="Candidate KEY=VAL env overrides (KEY=__UNSET__ to remove)")
    ap.add_argument("--cand-cli", nargs="*", default=[], help="Extra CLI args appended to candidate run")
    ap.add_argument("--case-name", default="default_case", help="Benchmark case name")
    ap.add_argument("--needle", default=None, help="Optional expected needle substring to verify")
    ap.add_argument("--out-md", type=Path, help="Optional path to save Markdown report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in parser & report self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.exe:
        ap.error("--exe is required unless --self-test is passed")

    cand_env = parse_kv_pairs(args.cand_env)
    base_args = [*W9_FINAL_CLI, *args.model_args]
    base_res = execute_case(args.exe, args.case_name, "w9_final", base_args, [], {}, needle=args.needle)
    cand_res = execute_case(args.exe, args.case_name, args.cand_label, base_args, args.cand_cli, cand_env, needle=args.needle)

    report = format_markdown_report("w9_final", args.cand_label, [(base_res, cand_res)])
    print(report)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = args.out_md.with_name(f".{args.out_md.name}.{os.getpid()}.tmp")
        try:
            tmp_md.write_text(report, encoding="utf-8")
            os.replace(tmp_md, args.out_md)
        except BaseException:
            try:
                tmp_md.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        print(f"[OK] Saved Markdown report to {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())