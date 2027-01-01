#!/usr/bin/env python3
"""Unified Codex + AGY KFD Benchmark & Gate Runner (gfx1101 + optional RTX 3060 2-GPU).

Enforces identical conditions across Codex and AGY so benchmark numbers never diverge:
  - Target + draft GGUF SHA-256 verification with stable file-identity cache
  - Binary + HSACO SHA-256 recording
  - One model load for 13 prompts (14 with --include-wrap), or one per prompt with --isolated
  - Native load+repack+IB seconds per process, separate from generation
  - Identical fixed-length + chat + short Needle (+ optional SWA-wrap) prompts
  - Both individual-prompt and summed-stage tok/s reporting
  - Output text SHA-256 parity check against baseline JSON
  - Optional full-vocab KL check via tools/verify_kld_gate.py:compute_row_kl
  - 50 ms AMD VRAM/GTT and process RSS sampling, separate board-power sampling and swap delta
  - Timestamp-integrated whole-process GPU energy estimate; decode-only tok/J is unavailable
  - `--serve-bench`: multi-turn OpenAI SSE Prefix KV Reuse (TTFT, ITL p50/p95, prefix hit rate)
  - `--compare-ab BASE.json CAND.json`: paired A/B diff + Markdown ledger table generator
"""
from __future__ import annotations

import argparse
import array
from contextlib import closing
import hashlib
import http.client
import json
import math
import os
import pathlib
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from _rx7800xt_common import atomic_write_json
from artifact_fingerprint import (DEFAULT_CACHE, fingerprint, fingerprint_many, gguf_artifact_paths,
                                  group_from_verified_parts, open_regular, stat_identity)
import kfd_placement_screen as placement
import kfd_flag_screen as flag_screen
from gen3_cuda_link_probe import CudaDriver, ProbeError, profile_env as gen3_profile_env
from kfd_quick_search import screen_cases, long_cases

try:
    from rx7800xt_glimmer_i8_quality_gate import NEEDLE_CASES  # noqa: E402
except ImportError:
    NEEDLE_CASES = []

try:
    from verify_kld_gate import compute_row_kl  # noqa: E402
except ImportError:
    compute_row_kl = None

EXPECTED_TARGET_SHA256 = "ba47aae11691b819069a15b79110d75e0d8444dddf0fa4d62d2155dbea3a4e50"
EXPECTED_DRAFT_SHA256 = "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
VOCAB_SIZE = 202048
DEFAULT_SHA_CACHE_PATH = DEFAULT_CACHE
RUN_SUITES = ("fixed", "chat", "needle", "wrap")
SWAP_COUNTERS = ("pswpin", "pswpout")

PREFILL_RE = re.compile(r"Prefill:\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)")
DECODE_RE = re.compile(r"Decode\s*:\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s")
DFLASH_RE = re.compile(
    r"avg_accept=([\d.]+)\s+tok/r\s*\|\s*([\d.]+)\s+ms/r\s*\(draft=([\d.]+)\s+verify=([\d.]+)"
)

WRAP_ID = "swa_wrap_2132"
WRAP_ANSWER = "STONE-4057"
SWA_WINDOW = 2048
WRAP_PROMPT = (
    f"The passphrase is {WRAP_ANSWER}. Retain it.\n"
    + "idle " * 2060
    + "\nWhat was the passphrase? Reply only with the passphrase."
)


def sha256_file(path: pathlib.Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open_regular(path) as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_cached(
    path: pathlib.Path,
    *,
    cache_path: pathlib.Path | None = DEFAULT_SHA_CACHE_PATH,
    use_cache: bool = True,
) -> str:
    """Shared exact digest; --no-sha-cache always reads the complete file."""
    return fingerprint(path, cache_path=cache_path if use_cache else None).sha256


def resolve_expected_sha256(path: pathlib.Path, requested: str, default_iq3_sha: str, iq3_hint: str) -> str:
    """Generic auto records the actual digest, irrespective of the filename.
    Historical recipes can explicitly request their pinned artifact.
    """
    if requested in ("auto", ""):
        return ""
    if requested == "pinned":
        return default_iq3_sha
    if re.fullmatch(r"[0-9a-fA-F]{64}",requested):
        return requested.lower()
    raise ValueError("expected SHA-256 must be auto, pinned, or 64 hexadecimal characters")


def prepare_artifacts(binary, hsaco_dir, model, draft, *, expected_model="auto",
                      expected_draft="auto", probe_dir=None, use_cache=True):
    """Validate/hash immutable inputs without opening a GPU. Used by both
    offline preparation and real measurements; the latter revalidates identity.
    """
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"missing executable: {binary}")
    exp_model = resolve_expected_sha256(model, expected_model, EXPECTED_TARGET_SHA256, "iq3_s")
    exp_draft = resolve_expected_sha256(draft, expected_draft, EXPECTED_DRAFT_SHA256, "int4-q4_k")
    model_paths = gguf_artifact_paths(model)
    draft_paths = gguf_artifact_paths(draft)
    hsaco_paths = tuple(sorted(hsaco_dir.glob("*.hsaco")))
    probe_paths = tuple(sorted(probe_dir.glob("*.hsaco"))) if probe_dir else ()
    if not hsaco_paths or (probe_dir and not probe_paths):
        raise ValueError("missing HSACO artifact set")
    probe_artifacts = ((probe_dir / "runner", *probe_paths) if probe_dir else ())
    paths = tuple(dict.fromkeys((*model_paths, *draft_paths, binary, *hsaco_paths, *probe_artifacts)))
    artifacts = dict(zip(paths, fingerprint_many(paths, cache_path=DEFAULT_CACHE if use_cache else None)))
    group_model = group_from_verified_parts((p, artifacts[p]) for p in model_paths)
    group_draft = group_from_verified_parts((p, artifacts[p]) for p in draft_paths)
    if exp_model and group_model.sha256 != exp_model:
        raise ValueError(f"TARGET SHA-256 MISMATCH: {group_model.sha256} != {exp_model}")
    if exp_draft and group_draft.sha256 != exp_draft:
        raise ValueError(f"DRAFT SHA-256 MISMATCH: {group_draft.sha256} != {exp_draft}")
    hashes = {"model": group_model.sha256, "draft_model": group_draft.sha256,
              "binary": artifacts[binary].sha256,
              "hsaco": {p.name: artifacts[p].sha256 for p in hsaco_paths}}
    manifests = {"model":group_model.manifest(), "draft_model":group_draft.manifest()}
    if (not all(fp.still_current(path) for path, fp in artifacts.items())
            or tuple(sorted(hsaco_dir.glob("*.hsaco"))) != hsaco_paths
            or (probe_dir and tuple(sorted(probe_dir.glob("*.hsaco"))) != probe_paths)):
        raise ValueError("artifact set changed during preparation")
    return dict(hashes=hashes, artifacts=artifacts, artifact_manifests=manifests,
                probe_paths=probe_paths, model_paths=model_paths, draft_paths=draft_paths)


def read_pswp() -> dict[str, int]:
    out: dict[str, int] = {}
    seen = set()
    try:
        for line in pathlib.Path("/proc/vmstat").read_text().splitlines():
            parts = line.split()
            if parts and parts[0] in SWAP_COUNTERS:
                key=parts[0]
                if key in seen:
                    out.pop(key,None);continue
                seen.add(key)
                if len(parts)==2 and parts[1].isascii() and parts[1].isdecimal():
                    out[key]=int(parts[1])
    except OSError:
        pass
    return out


def resolve_card(
    requested: str,
    nodes: pathlib.Path = pathlib.Path("/sys/devices/virtual/kfd/kfd/topology/nodes"),
    drm: pathlib.Path = pathlib.Path("/sys/class/drm"),
) -> str:
    """Follow the gfx1101 KFD render node to its DRM card, independent of display order."""
    cards: set[str] = set()
    for node in nodes.glob("[0-9]*"):
        try:
            if int((node / "gpu_id").read_text()) == 0:
                continue
            props = dict(line.split() for line in (node / "properties").read_text().splitlines()
                         if len(line.split()) == 2)
            if props.get("gfx_target_version") != "110001":
                continue
            minor = int(props["drm_render_minor"])
            entries = drm / f"renderD{minor}" / "device" / "drm"
            cards.update(p.name for p in entries.glob("card*") if re.fullmatch(r"card[0-9]+", p.name))
        except (OSError, ValueError, KeyError):
            continue
    if requested == "auto":
        if len(cards) != 1:
            raise ValueError(f"Cannot select a unique gfx1101 DRM card from {sorted(cards)}. Specify --card cardN")
        return next(iter(cards))
    if not re.fullmatch(r"card[0-9]+", requested) or (cards and requested not in cards):
        raise ValueError(f"Invalid gfx1101 --card {requested!r}. Detected cards: {sorted(cards)}")
    return requested


def resolve_vram_cap(
    card: str,
    env: dict[str, str],
    requested: int,
    drm: pathlib.Path = pathlib.Path("/sys/class/drm"),
) -> int:
    """Use one integer MiB limit for the selected board, child and report."""
    if not 1 <= requested <= 15872:
        raise ValueError("--max-vram-mib must be an integer in [1, 15872]")
    cap = requested
    for key in ("STRATA_HIP_SAFE_CAP_MIB", "STRATA_VRAM_CAP_MIB", "STRATA_SAFE_HIP_CAP_MIB"):
        if key not in env:
            continue
        raw = env[key]
        if not re.fullmatch(r"[0-9]+", raw) or not 1 <= int(raw) <= 15872:
            raise ValueError(f"{key} must be an integer in [1, 15872]")
        cap = min(cap, int(raw))

    if (env.get("STRATA_OS_PROFILE") == "linux_rocm_display"
            or env.get("STRATA_DGPU_DISPLAY", "").lower() in {"1", "true", "yes", "on"}):
        cap = min(cap, 15360)
    # Inspect only this card. DISPLAY may belong to the Ryzen iGPU.
    for connector in drm.glob(f"{card}-*"):
        # Match the native KFD driver: Writeback is a virtual output whose
        # "unknown" status says nothing about a monitor on this card.
        if connector.name.startswith(f"{card}-Writeback"):
            continue
        try:
            if (connector / "status").read_text().strip() == "disconnected":
                continue
        except OSError:
            pass
        return min(cap, 15360)
    return cap


def read_drm_bytes(card: str, filename: str) -> int:
    """Negative means unavailable, distinct from a real zero-byte reading."""
    try:
        n = int((pathlib.Path("/sys/class/drm") / card / "device" / filename).read_text().strip())
        return n if n >= 0 else -1
    except (OSError, ValueError):
        return -1


def read_amd_power_w(card: str) -> float | None:
    """Read instant AMD GPU board power in Watts from Linux hwmon sysfs (power1_average uW)."""
    for fname in ("power1_average", "power1_input"):
        for p in sorted(pathlib.Path("/sys/class/drm").glob(f"{card}/device/hwmon/hwmon*/{fname}")):
            try:
                uw = int(p.read_text().strip())
                if uw > 0:
                    return uw / 1_000_000.0
            except (OSError, ValueError):
                continue
    return None


def read_nv_telemetry() -> tuple[float | None, float | None] | None:
    """Read telemetry only when exactly one NVIDIA board is unambiguous."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=0.4,
            check=False,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return None
        lines = p.stdout.strip().splitlines()
        if len(lines) != 1:
            return None
        parts = [x.strip() for x in lines[0].split(",")]
        if len(parts) == 2:
            def column(value, *, allow_zero):
                try:
                    n = float(value)
                except ValueError:
                    return None
                return n if math.isfinite(n) and (n >= 0 if allow_zero else n > 0) else None
            vram, watts = column(parts[0], allow_zero=True), column(parts[1], allow_zero=False)
            if vram is not None or watts is not None:
                return vram, watts
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def read_proc_rss_bytes(pid: int) -> int | None:
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def integrate_power_window(
    samples: list[tuple[float, float | None]], start: float, end: float,
    max_gap_s: float = 1.0,
) -> float | None:
    """Trapezoidal GPU-only energy estimate; no extrapolation or missing readings."""
    if not (math.isfinite(start) and math.isfinite(end) and end > start and positive_finite(max_gap_s)):
        return None
    left=right=None
    previous=None
    for i,(t,_) in enumerate(samples):
        if not math.isfinite(t) or (previous is not None and t<=previous):return None
        previous=t
        if t<=start:left=i
        if right is None and t>=end:right=i
    if left is None or right is None or right<=left:return None
    def terms():
        for i in range(left,right):
            ta,wa=samples[i];tb,wb=samples[i+1]
            if tb-ta>max_gap_s or not positive_finite(wa) or not positive_finite(wb):
                raise ValueError("incomplete board power window")
            lo,hi=max(ta,start),min(tb,end)
            if hi<=lo:continue
            w0=float(wa)+(float(wb)-float(wa))*((lo-ta)/(tb-ta))
            w1=float(wa)+(float(wb)-float(wa))*((hi-ta)/(tb-ta))
            yield (w0+w1)*0.5*(hi-lo)
    try:energy=math.fsum(terms())
    except ValueError:return None
    return energy if positive_finite(energy) else None


def process_energy_record(peak: dict[str, Any], output_tokens: int | None, label: str) -> dict[str, Any]:
    return {
        "id": label,
        "output_tokens": output_tokens,
        "wall_s": peak.get("process_wall_s"),
        "amd_energy_j_estimate": peak.get("process_amd_energy_j_estimate"),
        "nv_energy_j_estimate": peak.get("process_nv_energy_j_estimate"),
        "gpu_energy_j_estimate": peak.get("process_gpu_energy_j_estimate"),
        "nv_required": peak.get("nv_required"),
    }


PROCESS_ENERGY_SCOPE = "selected_gpu_boards_whole_process_including_load_prefill_decode"


def summarize_process_energy(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [r.get("output_tokens") for r in records]
    tokens = sum(counts) if counts and all(type(n) is int and n >= 0 for n in counts) else None
    joules = (math.fsum(r["gpu_energy_j_estimate"] for r in records)
              if records and all(positive_finite(r.get("gpu_energy_j_estimate")) for r in records)
              else None)
    return {
        "scope": PROCESS_ENERGY_SCOPE,
        "token_basis": "all_generated_ids_including_first",
        "method": "timestamped_board_power_trapezoid_estimate; not wall-plug or decode-only",
        "processes": records,
        "output_tokens": tokens,
        "gpu_energy_j_estimate": joules,
        "output_tokens_per_gpu_joule_estimate": (tokens / joules if joules is not None and tokens is not None and tokens > 0 else None),
    }


def run_with_telemetry(
    cmd: list[str],
    env: dict[str, str],
    card: str,
    poll_s: float = 0.05,
    sample_nv: bool = False,
    guard: BatchEarlyGuard | None = None,
    max_vram_mib: float | None = None,
) -> tuple[str, str, dict[str, Any]]:
    pswp_before = read_pswp()
    if max_vram_mib is not None:
        if not placement.zero_swap_used() or set(pswp_before) != set(SWAP_COUNTERS):
            raise RuntimeError("Cannot screen: swap active or swap counters unavailable")
        total = read_drm_bytes(card, "mem_info_vram_total")
        used = read_drm_bytes(card, "mem_info_vram_used")
        gtt = read_drm_bytes(card, "mem_info_gtt_used")
        if total <= 0 or not 0 <= used <= total or gtt < 0:
            raise RuntimeError("Cannot screen: selected card VRAM telemetry unavailable")
        if used > max_vram_mib * 1024**2:
            raise RuntimeError("Cannot screen: pre-existing VRAM exceeds cap")
    abort_reason = []
    peak: dict[str, Any] = {
        "vram_bytes": None,
        "gtt_bytes": None,
        "rss_bytes": None,
        "nv_vram_mib": None,
    }
    amd_samples: list[tuple[float, float | None]] = []
    nv_samples: list[tuple[float, float | None]] = []
    stop = threading.Event()

    def read_nv_power() -> float | None:
        nv = read_nv_telemetry()
        if nv is None:
            return None
        if nv[0] is not None:
            peak["nv_vram_mib"] = max(peak["nv_vram_mib"] or 0.0, nv[0])
        return nv[1]

    def sample_power(read, samples, ready) -> None:
        def take() -> None:
            before = time.monotonic()
            try:
                watts = read()
            except (OSError, ValueError, subprocess.SubprocessError):
                watts = None
            after = time.monotonic()
            samples.append(((before + after) * 0.5, watts))
        # Bracket child wall time. Keep NVIDIA subprocess off the memory sampler.
        take()
        ready.set()
        while not stop.wait(max(poll_s, 0.2)):
            take()
        take()

    channels = [(lambda: read_amd_power_w(card), amd_samples)]
    if sample_nv:
        channels.append((read_nv_power, nv_samples))
    power_threads = []
    for read, samples in channels:
        ready = threading.Event()
        worker = threading.Thread(target=sample_power, args=(read, samples, ready), daemon=True)
        worker.start()
        power_threads.append((worker, ready))
    for _, ready in power_threads:
        ready.wait(timeout=1.0)

    process_start = time.monotonic()
    proc = None
    t = None
    def kill_owned_group(sig=signal.SIGKILL):
        if proc is not None:
            try: os.killpg(proc.pid,sig)
            except ProcessLookupError: pass
    try:
        # Text mode would normalize generated CR and CRLF before the isolated output hash.
        # A benchmark owns its process group: failed/aborted evidence must not
        # leave subprocesses doing further GPU work while the next arm starts.
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)

        def sampler() -> None:
            while not stop.is_set():
                vram = read_drm_bytes(card, "mem_info_vram_used")
                gtt = read_drm_bytes(card, "mem_info_gtt_used")
                rss = read_proc_rss_bytes(proc.pid)
                for key,value in (("vram_bytes",vram),("gtt_bytes",gtt),("rss_bytes",rss)):
                    if value is not None and value>=0:
                        previous=peak[key]
                        peak[key]=value if previous is None else max(previous,value)
                if max_vram_mib is not None or guard is not None:
                    try:
                        if max_vram_mib is not None:
                            if vram < 0 or gtt < 0:
                                raise ValueError("VRAM telemetry unavailable during run")
                            if peak["vram_bytes"] is None or peak["vram_bytes"] > max_vram_mib * 1024**2:
                                raise ValueError("VRAM cap exceeded")
                            if read_pswp() != pswp_before or not placement.zero_swap_used():
                                raise ValueError("swap activity or unavailable counter")
                        if guard is not None:
                            guard.check()
                    except (OSError, ValueError, TypeError, KeyError) as exc:
                        abort_reason.append(str(exc))
                        # The parent can exit first while a descendant still
                        # holds a pipe or compute context. Kill the group even
                        # when the leader has already exited.
                        kill_owned_group()
                        return
                stop.wait(poll_s)

        t = threading.Thread(target=sampler, daemon=True)
        t.start()
        stdout, stderr_bytes = proc.communicate()
        process_end = time.monotonic()
    except BaseException:
        kill_owned_group()
        if proc is not None:
            proc.wait()
        raise
    finally:
        stop.set()
        if t is not None:t.join(timeout=1.0)
        for worker, _ in power_threads:
            worker.join(timeout=1.0)
    if t is not None and t.is_alive() and (guard is not None or max_vram_mib is not None):
        raise RuntimeError("Early stop: memory/receipt sampler did not finish")
    pswp_after = read_pswp()


    stderr = stderr_bytes.decode("utf-8", errors="replace")
    if abort_reason:
        raise RuntimeError("Early stop: " + abort_reason[0])
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr[-2000:]}")

    if max_vram_mib is not None:
        final_total=read_drm_bytes(card,"mem_info_vram_total")
        final_used=read_drm_bytes(card,"mem_info_vram_used")
        final_gtt=read_drm_bytes(card,"mem_info_gtt_used")
        if (pswp_after != pswp_before or not placement.zero_swap_used()
                or final_total<=0 or not 0<=final_used<=final_total or final_gtt<0
                or peak["vram_bytes"] is None or not 0<peak["vram_bytes"]<=max_vram_mib*1024**2
                or final_used>max_vram_mib*1024**2):
            raise RuntimeError("Early stop: failed final VRAM/swap receipt")
        peak["vram_bytes"]=max(peak["vram_bytes"],final_used)
        peak["gtt_bytes"]=max(peak["gtt_bytes"] if peak["gtt_bytes"] is not None else 0,final_gtt)
    if guard is not None:
        guard.check(final=True)
    for counter in SWAP_COUNTERS:
        if counter in pswp_before and counter in pswp_after:
            peak[f"{counter}_delta"] = pswp_after[counter] - pswp_before[counter]
    elapsed = process_end - process_start
    amd_j = integrate_power_window(amd_samples, process_start, process_end) if not power_threads[0][0].is_alive() else None
    nv_j = (integrate_power_window(nv_samples, process_start, process_end)
            if sample_nv and not power_threads[1][0].is_alive() else None)
    total_j = (amd_j + (nv_j if sample_nv else 0.0)
               if amd_j is not None and (not sample_nv or nv_j is not None) else None)
    peak.update(
        process_wall_s=elapsed,
        process_amd_energy_j_estimate=amd_j,
        process_nv_energy_j_estimate=nv_j,
        process_gpu_energy_j_estimate=total_j,
        nv_required=sample_nv,
        avg_amd_power_w=amd_j / elapsed if amd_j is not None else None,
        avg_nv_power_w=nv_j / elapsed if nv_j is not None else None,
        avg_total_gpu_power_w=total_j / elapsed if total_j is not None else None,
    )
    return stdout.decode("utf-8"), stderr, peak


def positive_finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def complete_timings(row: dict[str, Any]) -> bool:
    """Require actual numeric observations. EOS after token one may have zero decode steps."""
    pt, dt = row.get("prefill_tok"), row.get("decode_tok")
    ms, rate = row.get("decode_ms"), row.get("decode_tok_s")
    return (type(pt) is int and pt > 0 and positive_finite(row.get("prefill_ms"))
            and positive_finite(row.get("prefill_tok_s")) and type(dt) is int and dt >= 0
            and (positive_finite(ms) and positive_finite(rate) if dt else
                 type(ms) in (int, float) and math.isfinite(ms) and ms >= 0
                 and type(rate) in (int, float) and rate == 0))


def hash_output_text(text: str) -> str:
    """Exact UTF-8 output digest without context-sized encoded temporary."""
    if len(text)<=65536:return hashlib.sha256(text.encode("utf-8")).hexdigest()
    digest=hashlib.sha256()
    for i in range(0,len(text),65536):digest.update(text[i:i+65536].encode("utf-8"))
    return digest.hexdigest()


def workload_digest(case_suites,answers):
    """Same canonical UTF-8 JSON bytes as before; no workload-sized bytes object retained."""
    digest=hashlib.sha256()
    encoder=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(",",":"))
    for chunk in encoder.iterencode({"suites":case_suites,"needle_answers":answers}):
        for i in range(0,len(chunk),65536):
            digest.update(chunk[i:i+65536].encode("utf-8"))
    return digest.hexdigest()


def check_wrap(prefill_tok: int, text: str) -> bool:
    # Compare only the final answer; never duplicate the entire thought prefix.
    boundary=text.rfind("</think>")
    return prefill_tok>SWA_WINDOW and text[boundary+8 if boundary>=0 else 0:].strip()==WRAP_ANSWER


def parse_load_repack_ib_s(log: str) -> float | None:
    match = re.search(r"(?m)^\[KFD NATIVE\] .*?load\+repack\+IB=(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)s\b", log)
    seconds = float(match[1]) if match else None
    return seconds if positive_finite(seconds) else None


def confirm_batch_kv(
    stdout: str, items: list[dict[str, Any]], records: dict[str, dict[str, Any]], dflash2: str, ctx: int,
) -> dict[str, int]:
    """Cross-check the native FP16 reservation against tokenized case lengths."""
    plans = re.findall(r"(?m)^\[KFD BATCH KV\] live_rows=(\d+) fp16_rows=(\d+)\r?$", stdout)
    if len(plans) != 1:
        raise ValueError("Expected one --fit-batch-kv reservation. Rebuild the KFD binary")
    live = 0
    for item in items:
        prompt = records[item["id"]]["prefill_tok"]
        if prompt <= 0:
            raise ValueError("Cannot verify batch KV without prompt lengths including BOS")
        decode = item["max_tokens"] - 1
        reserve = 15 if dflash2 == "on" and decode else 0
        live = max(live, prompt + decode + reserve)
    padded = min(ctx, (live + 15) & ~15)
    if live > ctx or tuple(map(int, plans[0])) != (live, padded):
        raise ValueError(f"Unexpected batch KV reservation {plans[0]}, expected {live} live and {padded} FP16 rows")
    return {"live_rows": live, "fp16_rows": padded}


def parse_gpu2_plan(stdout: str) -> str | None:
    """Return the observed FFN split and verify return precision for one process."""
    marker=re.search(r"(?m)^[ \t]*Output[ \t]*:",stdout)
    end=marker.start() if marker else len(stdout)
    # Search only plan markers in the trusted log; never copy/split the generated body.
    for m in re.compile(r"^\[HETERO 2GPU\] [^\n]*",re.M).finditer(stdout,0,end):
        line=m[0]
        if not line.startswith("[HETERO 2GPU] "):
            continue
        if "falling back to 1-GPU" in line:
            return "off"
        match = re.search(r"FFN split: .*?(\d+/\d+) blks\) \| verify_d2h=(fp16|fp32)\b", line)
        if match:
            return f"cuda {match[1]} {match[2].upper()}"
    return None


RELAY_RECEIPT_RE = re.compile(
    r"^\[HETERO 2GPU RECEIPT\] scope=(batch|single|serve)"
    r" completed_steps=([0-9]{1,20})"
    r" completed_nv_h2d_bytes=([0-9]{1,20}) completed_nv_d2h_bytes=([0-9]{1,20})"
    r" omitted_tail_layers=([0-9]{1,20}) omitted_relay_bytes=([0-9]{1,20})$", re.M
)


def parse_relay_receipt(stderr: str, scope: str, output_tokens: int | None) -> dict[str, Any] | None:
    """One successful post-fence receipt per process. Never infer wire bytes from stdout."""
    markers = re.finditer(r"^\[HETERO 2GPU RECEIPT\][^\n]*", stderr, re.M)
    marker=next(markers,None)
    if marker is None or next(markers,None) is not None:
        return None
    match = RELAY_RECEIPT_RE.fullmatch(marker[0].removesuffix("\r"))
    if not match or match[1] != scope:
        return None
    counts = list(map(int, match.groups()[1:]))
    if not counts[0] or any(n >= 1 << 64 for n in counts):
        return None
    steps, tx, rx, omitted, saved = counts
    if tx + rx == 0 or (omitted == 0 and saved != 0):
        return None
    result = dict(scope=scope, completed_steps=steps, completed_nv_h2d_bytes=tx,
                  completed_nv_d2h_bytes=rx, omitted_tail_layers=omitted,
                  omitted_relay_bytes=saved, measurement="logical_completed_payload_not_physical_link",
                  output_tokens=output_tokens if type(output_tokens) is int and output_tokens > 0 else None)
    result["logical_relay_bytes_per_output_token_whole_process"] = (
        (tx + rx) / output_tokens if type(output_tokens) is int and output_tokens > 0 else None)
    return result


TOKEN_IDS_FORMAT = "sha256:uint32-le:all-generated-including-special-v1"

def token_receipt(ids, decode_tokens):
    """Hash full IDs only, independently of text detokenization. No retained token copy."""
    if ids is None:
        return {}
    if (type(decode_tokens) is not int or not isinstance(ids, list)
            or len(ids) != decode_tokens + 1 or not ids
            or any(type(i) is not int or not 0 <= i <= 0xffffffff for i in ids)):
        raise ValueError("incomplete or invalid generated token ID receipt")
    digest = hashlib.sha256()
    for offset in range(0, len(ids), 4096):
        block = array.array("I", ids[offset:offset+4096])
        if block.itemsize != 4:
            raise RuntimeError("uint32 unavailable")
        if sys.byteorder != "little":
            block.byteswap()
        digest.update(block)
    return dict(token_ids_sha256=digest.hexdigest(), token_ids_count=len(ids),
                token_ids_format=TOKEN_IDS_FORMAT)


def round_bin_receipt(bins, decode, rounds):
    if bins is None: return {}
    if (type(decode) is not int or decode < 0 or not isinstance(bins,list)
            or len(bins) != decode//1024+1):
        raise ValueError("round trace length does not match actual output")
    totals=dict.fromkeys(("emitted","first","ordinary","forced","accepted","correction",
                          "rounds","proposed","verified","crossing_rounds"),0)
    elapsed=[]
    for i,row in enumerate(bins):
        if not isinstance(row,dict) or any(type(row.get(k)) is not int or row[k]<0 for k in totals):
            raise ValueError("invalid round trace counters")
        if (row["emitted"]!=min(1024,decode+1-i*1024) or row["first"]!=int(i==0)
                or row["crossing_rounds"]>row["rounds"] or
                sum(row[k] for k in ("first","ordinary","forced","accepted","correction"))!=row["emitted"]):
            raise ValueError("round trace bins do not partition output")
        ms=row.get("round_wall_ms")
        if type(ms) not in (int,float) or not math.isfinite(ms) or ms<0 or (not row["rounds"] and ms!=0):
            raise ValueError("invalid round trace interval")
        elapsed.append(ms)
        for k in totals: totals[k]+=row[k]
    if ((rounds is not None and (type(rounds) is not int or totals["rounds"]!=rounds)) or
            totals["accepted"]>totals["proposed"] or totals["proposed"]>totals["verified"]):
        raise ValueError("round trace disagrees with generation counters")
    totals["round_wall_ms"]=math.fsum(elapsed)
    totals["accepted_proposals_per_round"]=totals["accepted"]/totals["rounds"] if totals["rounds"] else None
    totals["target_emitted_per_round"]=(totals["accepted"]+totals["correction"])/totals["rounds"] if totals["rounds"] else None
    return dict(round_bins=bins,round_trace=totals,round_bin_width=1024)


def compare_token_receipts(base, cand, suites):
    def index(report):
        out = {}
        for suite in suites:
            for row in report.get(suite, []):
                key = (suite, row["id"])
                if key in out:
                    return None
                out[key] = row
        return out
    a,b = index(base),index(cand)
    if not a or not b or a.keys()!=b.keys():
        return None
    known=True
    for key, left in a.items():
        right=b[key]
        if any(row.get("token_ids_format") != TOKEN_IDS_FORMAT or
               type(row.get("token_ids_count")) is not int or
               type(row.get("decode_tok")) is not int or row["token_ids_count"]!=row["decode_tok"]+1
               for row in (left,right)):
            known=False
            continue
        match=compare_digests(left.get("token_ids_sha256"),right.get("token_ids_sha256"))
        if match is False or left["token_ids_count"]!=right["token_ids_count"]:
            return False
        known &= match is True
    return True if known else None


def validate_case(case, row):
    """Check physical reception order and first-token accounting before reindexing."""
    cid = case["id"]
    if row.get("id") != cid:
        raise ValueError(f"batch receipt out of order: expected {cid!r}, got {row.get('id')!r}")
    if not complete_timings(row) or row.get("timings_ok") is False:
        raise ValueError(f"invalid timing or token count: {cid}")
    n, limit = row["decode_tok"] + 1, case["max_tokens"]
    reason = row.get("finish_reason")
    if n > limit or (case.get("chat") is False and (n != limit or reason == "stop")):
        raise ValueError(f"invalid fixed length or output token count: {cid}")
    if reason == "length" and n != limit:
        raise ValueError(f"incomplete length-terminated case: {cid}")
    # Raw CLI historically omitted Finish. Only a completed fixed request proves it.
    if reason is None and case.get("chat") is False and n == limit:
        return "length"
    return reason if isinstance(reason, str) and reason else None


PHASE_FIELDS=("jobs","ffn_nv_h2d","ffn_nv_d2h","lm_nv_h2d","lm_nv_d2h")
PHASE_LINE=re.compile(r"^\[KFD RELAY PHASE\] phase=(prefill|decode) "+
                      " ".join(f"{name}=([0-9]{{1,20}})" for name in PHASE_FIELDS)+
                      r" scope=completed_logical_bytes$")

def bind_relay_phases(stderr, rows):
    """Per-request completed logical work, never add this to whole-process bytes."""
    lines=re.finditer(r"^\[KFD RELAY PHASE\][^\n]*",stderr,re.M)
    receipts=[]
    for row in rows:
        phases={}
        for stage in ("prefill","decode"):
            marker=next(lines,None)
            m=PHASE_LINE.fullmatch(marker[0].rstrip("\r")) if marker else None
            if not m or m[1]!=stage: return False
            counts=tuple(map(int,m.groups()[1:]))
            if any(n >= 1<<64 for n in counts): return False
            phases[stage]=dict(zip(PHASE_FIELDS,counts))
        receipts.append(phases)
    if next(lines,None) is not None or not rows:return False
    for row, receipt in zip(rows,receipts):
        row["relay_phase_bytes"]=receipt
    return True


# Ownership snapshots are disjoint allocation domains, not sampled RSS/board
# usage. CUDA HostAlloc bytes exclude KFD GTT and borrowed device buffers.
OWNER_SETUP = ("setup_embedding", "ffn_owners", "lm_binding", "target_lm_upload", "workspace_draft_repack", "kv", "ib_and_draft")
OWNER_REQUEST = ("before_request", "prefill", "decode")
OWNER_KFD_FIELDS = ("rx_live", "rx_peak", "gtt_live", "gtt_peak")
OWNER_CUDA_FIELDS = tuple(f"{owner}_{counter}" for owner in ("nv", "pin", "relay_host")
                          for counter in ("live", "peak", "acquired", "retired")) + ("relay_gtt_live",)
OWNER_PLAN_FIELDS = ("nv_budget", "cuda_pin_budget", "relay_gtt_bytes")


def _owner_line(prefix, fields, scope, *, phase=True):
    return re.compile(re.escape(prefix) + (r" phase=([a-z_]+)" if phase else "") +
                      "".join(f" {key}=([0-9]{{1,20}})" for key in fields) +
                      " scope=" + re.escape(scope))


OWNER_KFD_LINE = _owner_line("[KFD OWNER PHASE]", OWNER_KFD_FIELDS, "kfd_owned_BO_bytes")
OWNER_CUDA_LINE = _owner_line("[CUDA OWNER PHASE]", OWNER_CUDA_FIELDS,
                             "cuda_owned_payload_and_layer_table")
OWNER_PLAN_LINE = _owner_line("[KFD OWNER PLAN]", OWNER_PLAN_FIELDS,
                             "placement_estimate_not_allocation", phase=False)
OWNER_MARKER = re.compile(r"^\[(?:KFD OWNER PHASE|CUDA OWNER PHASE|KFD OWNER PLAN)\][^\n]*", re.M)


def bind_owner_phases(stderr, rows, expect_cuda):
    """Attach only a complete process receipt, preserving allocation scopes.
    A failed/missing/unknown snapshot remains unavailable, not zero bytes.
    Per-phase peaks are maxima, never summed across time or domains.
    """
    if not rows:
        return None
    stream = iter(OWNER_MARKER.finditer(stderr))
    previous_cuda = dict.fromkeys(("nv", "pin", "relay_host"),0)
    previous_kfd = dict.fromkeys(("rx", "gtt"),0)

    def read(pattern, fields, phase=None):
        item = next(stream, None)
        m = pattern.fullmatch(item[0].rstrip("\r")) if item else None
        if not m or (phase is not None and m[1] != phase):
            raise ValueError("missing/out-of-order owner receipt")
        counts = tuple(map(int, m.groups()[1 if phase is not None else 0:]))
        if any(n >= 1 << 64 for n in counts):
            raise ValueError("owner receipt exceeds uint64")
        return dict(zip(fields, counts))

    def phase_snapshot(phase, with_cuda):
        kfd = read(OWNER_KFD_LINE, OWNER_KFD_FIELDS, phase)
        for owner, previous in previous_kfd.items():
            if max(previous,kfd[f"{owner}_live"]) > kfd[f"{owner}_peak"]:
                raise ValueError("invalid KFD high-water mark")
            previous_kfd[owner] = kfd[f"{owner}_live"]
        result = {"kfd": kfd}
        if with_cuda:
            cuda = read(OWNER_CUDA_LINE, OWNER_CUDA_FIELDS, phase)
            if cuda["relay_gtt_live"] > kfd["gtt_live"]:
                raise ValueError("relay BO not present in total KFD GTT ownership")
            for owner, previous in previous_cuda.items():
                live, peak, acquired, retired = (cuda[f"{owner}_{k}"] for k in
                                                 ("live", "peak", "acquired", "retired"))
                if (previous+acquired-retired != live or
                        not max(previous,live)<=peak<=previous+acquired):
                    raise ValueError("CUDA acquisition/retirement mismatch")
                previous_cuda[owner]=live
            result["cuda"] = cuda
        return result

    try:
        setup = {OWNER_SETUP[0]: phase_snapshot(OWNER_SETUP[0], False)}
        plan = read(OWNER_PLAN_LINE, OWNER_PLAN_FIELDS) if expect_cuda else None
        for phase in OWNER_SETUP[1:]:
            setup[phase] = phase_snapshot(phase, expect_cuda)
        requests = [{phase: phase_snapshot(phase, expect_cuda) for phase in OWNER_REQUEST} for _ in rows]
        cleanup = phase_snapshot("cleanup", expect_cuda)
        if next(stream, None) is not None:
            return None
    except ValueError:
        return None
    plan_delta = None
    if plan is not None:
        # Budget incorporates reserved headroom; a positive delta is slack,
        # not evidence of actual usable VRAM or driver overhead.
        load = [setup[name]["cuda"] for name in ("ffn_owners","lm_binding","target_lm_upload")]
        init = load[-1]
        plan_delta = {"nv_budget_minus_peak": plan["nv_budget"] - max(m["nv_peak"] for m in load),
                      "cuda_pin_budget_minus_peak": plan["cuda_pin_budget"] - max(m["pin_peak"] for m in load),
                      "relay_gtt_bytes_minus_live": plan["relay_gtt_bytes"] - init["relay_gtt_live"]}
    for row, phases in zip(rows, requests):
        row["memory_owner_phases"] = phases
    return {"scope": "explicit_owned_allocation_bytes_not_board_usage_or_rss",
            "setup": setup, "cleanup": cleanup, "plan": plan, "plan_delta": plan_delta}


def owner_phase_peaks(rows, phase):
    """Project complete receipts onto comparable phase peaks without summing."""
    maxima = {}
    has_cuda = None
    for row in rows:
        phases = row.get("memory_owner_phases")
        snapshot = phases.get(phase) if isinstance(phases, dict) else None
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("kfd"), dict):
            return {}
        if has_cuda is not None and has_cuda != ("cuda" in snapshot):
            return {}
        has_cuda = "cuda" in snapshot
        for domain, fields in (("kfd", ("rx", "gtt")), ("cuda", ("nv", "pin", "relay_host"))):
            observed = snapshot.get(domain)
            if observed is None and domain == "cuda":
                continue
            if not isinstance(observed, dict):
                return {}
            for k in fields:
                value = observed.get(k+"_peak")
                live = observed.get(k+"_live")
                if type(value) is not int or type(live) is not int or not 0<=live<=value<1<<64:
                    return {}
                maxima[k] = max(maxima.get(k,0),value)
    return maxima


TREE_YIELD_LINE=re.compile(r"^\[KFD tree yield\] fanout=(4|2) adaptive=([01]) verify_rows=(32) "
                          r"observed_rounds=([0-9]{1,20}) committed=([0-9]{1,20}) compute_wall_ms=(\S+)$")


def bind_tree_yield(stderr, rows, adaptive):
    """Attach only completed, uncensored Tree32 NeuralOnly observations.
    This changes fanout, not physical verify rows. Compute time excludes streaming.
    """
    receipts=[]
    lines=re.finditer(r"^\[KFD tree yield\][^\n]*",stderr,re.M)
    for row in rows:
        arms={}
        for fanout in ("4","2"):
            marker=next(lines,None)
            m=TREE_YIELD_LINE.fullmatch(marker[0].rstrip("\r")) if marker else None
            if not m or m[1]!=fanout or int(m[2])!=int(adaptive):
                return False
            rounds,tokens=map(int,m.groups()[3:5])
            try: ms=float(m[6])
            except ValueError: return False
            if (not 0<=rounds<1<<64 or not rounds<=tokens<=rounds*16 or tokens>=1<<64
                    or not math.isfinite(ms) or (ms<=0 if rounds else ms!=0)
                    or (fanout=="2" and not adaptive and rounds)):
                return False
            arms[fanout]={"rounds":rounds,"committed":tokens,"compute_wall_ms":ms,
                          "committed_per_compute_s":tokens*1000/ms if rounds else None}
        if (type(row.get("decode_tok")) is not int or type(row.get("spec_rounds")) is not int
                or sum(a["committed"] for a in arms.values())>row["decode_tok"]
                or sum(a["rounds"] for a in arms.values())>row["spec_rounds"]):
            return False
        receipts.append({"adaptive":adaptive,"verify_rows":32,"arms":arms})
    if not rows or next(lines,None) is not None: return False
    for row,receipt in zip(rows,receipts): row["tree_yield"]=receipt
    return True


def phase_rates(rows,stage):
    n=0
    sums=dict.fromkeys(PHASE_FIELDS[1:],0)
    for r in rows:
        denom=r.get(stage+"_tok")
        receipt=r.get("relay_phase_bytes")
        v=receipt.get(stage) if isinstance(receipt,dict) else None
        if (type(denom) is not int or denom<0 or not isinstance(v,dict) or
                any(type(v.get(k)) is not int or not 0<=v[k]<1<<64 for k in PHASE_FIELDS)):
            return {}
        n+=denom
        for k in sums:sums[k]+=v[k]
    return {k:value/n for k,value in sums.items()} if n else {}


def parse_stats(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    marker = re.search(r"(?m)^[ \t]*Output[ \t]*: ?", stdout)
    if not marker:
        raise ValueError("Missing KFD output marker")
    log = stdout[: marker.start()]
    out["load_repack_ib_s"] = parse_load_repack_ib_s(log)
    ids = bins = None
    for line in log.splitlines():
        if m := re.fullmatch(r"\s*Finish\s*:\s*(\S+)\s*", line):
            out["finish_reason"] = m[1]
        elif m := re.match(r"\s*\[KFD DFLASH2\] rounds=(\d+)\b", line):
            out["spec_rounds"] = int(m[1])
        elif line.startswith("[BENCH ROUND BINS] "):
            if bins is not None: raise ValueError("duplicate round trace")
            bins=json.loads(line.removeprefix("[BENCH ROUND BINS] "))
        elif line.startswith("[BENCH GENERATED IDS] "):
            if ids is not None:
                raise ValueError("duplicate token ID receipt")
            ids = json.loads(line.removeprefix("[BENCH GENERATED IDS] "))
        if m := re.search(r"Global KV budget=(\d+) fp16_rows=(\d+) compressed=([01])", line):
            out.update(global_budget_bytes=int(m[1]), fp16_rows=int(m[2]), compressed=bool(int(m[3])))
        if m := PREFILL_RE.search(line):
            out.update(prefill_tok=int(m.group(1)), prefill_ms=float(m.group(2)), prefill_tok_s=float(m.group(3)))
        elif m := DECODE_RE.search(line):
            out.update(decode_tok=int(m.group(1)), decode_ms=float(m.group(2)), decode_tok_s=float(m.group(3)))
        elif m := DFLASH_RE.search(line):
            out.update(
                avg_accept=float(m.group(1)),
                round_ms=float(m.group(2)),
                draft_ms=float(m.group(3)),
                verify_ms=float(m.group(4)),
            )
        elif m := re.search(r"amd_vram=([\d.]+)\s+MiB\s*\|\s*nv_vram=([\d.]+)\s+MiB", line):
            out.update(
                hetero_amd_vram_mib=float(m.group(1)),
                hetero_nv_vram_mib=float(m.group(2)),
            )
    out.update(token_receipt(ids, out.get("decode_tok")))
    out.update(round_bin_receipt(bins,out.get("decode_tok"),out.get("spec_rounds")))
    body = stdout[marker.end() :].removesuffix("\n")
    out["output_sha256"] = hash_output_text(body)
    out["output_text"] = body
    return out


def sampled_bytes_mib(peak,key):
    value=peak.get(key)
    if type(value) not in (int,float) or not math.isfinite(value) or value<0:
        return None
    return value/1024**2


def sampled_mib_rounded(peak,key):
    value=sampled_bytes_mib(peak,key)
    return round(value,2) if value is not None else None


def summarize_memory(peak: dict[str, Any], max_vram_mib: float) -> dict[str, Any]:
    vram_mib = sampled_bytes_mib(peak,"vram_bytes")
    swap_in, swap_out = (peak.get(f"{counter}_delta") for counter in SWAP_COUNTERS)
    swap_delta = (
        swap_in + swap_out
        if swap_in is not None and swap_out is not None and swap_in >= 0 and swap_out >= 0
        else None
    )
    return {
        "peak_vram_mib": vram_mib if positive_finite(vram_mib) else None,
        "swap_delta": swap_delta,
        "vram_ok": vram_mib is not None and 0 < vram_mib <= max_vram_mib,
        "swap_ok": swap_delta == 0,
    }


def _lf_lines(text):
    # Only LF delimits JSONL, not Unicode line/paragraph separators in text.
    begin=0
    while begin<len(text):
        end=text.find("\n",begin)
        if end<0:end=len(text)
        yield text[begin:end]
        begin=end+1


def parse_batch_jsonl_records(jsonl_text: str, **kwargs) -> list[dict[str,Any]]:
    """Parse existing in-memory JSONL without a second full split copy."""
    return _parse_batch_lines(_lf_lines(jsonl_text),**kwargs)


def parse_batch_jsonl_file(path, *, expected_digest=None, **kwargs):
    """Read completed, stable JSONL once; bind to early-guard exact bytes."""
    path=pathlib.Path(path)
    digest=hashlib.sha256() if expected_digest is not None else None
    with open_regular(path) as fd:
        identity=stat_identity(os.fstat(fd.fileno()))
        def lines():
            for raw in fd:
                if digest is not None:digest.update(raw)
                yield raw.decode("utf-8")
        records=_parse_batch_lines(lines(),**kwargs)
        if identity!=stat_identity(os.fstat(fd.fileno())) or identity!=stat_identity(path.stat()):
            raise ValueError("batch result changed while parsing")
    if digest is not None and digest.hexdigest()!=expected_digest:
        raise ValueError("batch result digest differs from early receipt")
    return records


def _parse_batch_lines(
    lines,
    *,
    peak: dict[str, Any],
    max_vram_mib: float,
    expect_substr_by_id: dict[str, str],
    expected_cases=None,
) -> list[dict[str, Any]]:
    memory = summarize_memory(peak, max_vram_mib)
    gtt_mib = sampled_mib_rounded(peak,"gtt_bytes")
    rss_mib = sampled_mib_rounded(peak,"rss_bytes")
    records: list[dict[str, Any]] = []
    # JSON strings can contain Unicode line separators. Only LF delimits records.
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row,dict) or not isinstance(row.get("id"),str):
            raise ValueError("batch result must carry a string case ID")
        cid = row["id"]
        if expected_cases is not None:
            if len(records) >= len(expected_cases):
                raise ValueError("extra batch receipt")
            row["finish_reason"] = validate_case(expected_cases[len(records)], row)
        text = row.get("output_text")
        if not isinstance(text, str):
            raise ValueError(f"Batch case {cid!r} is missing output_text")
        dec_tok = int(row.get("decode_tok", 0))
        dec_ms = float(row.get("decode_ms", 0.0))
        rec: dict[str, Any] = {
            "id": cid,
            "prefill_tok": int(row.get("prefill_tok", 0)),
            "prefill_ms": float(row.get("prefill_ms", 0.0)),
            "prefill_tok_s": float(row.get("prefill_tok_s", 0.0)),
            "decode_tok": dec_tok,
            "decode_ms": dec_ms,
            "decode_tok_s": float(row.get("decode_tok_s", 0.0)),
            "avg_accept": float(row.get("avg_accept", 0.0)),
            "round_ms": float(row.get("round_ms", 0.0)),
            "hetero_amd_vram_mib": float(row.get("hetero_amd_vram_mib", 0.0)),
            "hetero_nv_vram_mib": float(row.get("hetero_nv_vram_mib", 0.0)),
            "output_sha256": hash_output_text(text),
            **memory,
            "peak_nv_vram_mib": (round(peak["nv_vram_mib"], 2) if peak.get("nv_vram_mib") is not None else None),
            "peak_gtt_mib": gtt_mib,
            "peak_rss_mib": rss_mib,
            # One shared process; do not attribute its energy to individual rows.
            "avg_total_gpu_power_w": None,
            "decode_tok_per_joule": None,
        }
        rec.update(token_receipt(row.get("generated_ids"), row.get("decode_tok")))
        rec.update(round_bin_receipt(row.get("round_bins"),row.get("decode_tok"),row.get("rounds")))
        rec["timings_ok"] = complete_timings(row)
        rec["spec_rounds"] = row.get("rounds") if type(row.get("rounds")) is int and row["rounds"] >= 0 else None
        rec["finish_reason"] = row.get("finish_reason") if isinstance(row.get("finish_reason"), str) else None
        if cid == WRAP_ID:
            rec["wrap_ok"] = check_wrap(rec["prefill_tok"], text)
        if cid in expect_substr_by_id:
            rec["needle_ok"] = expect_substr_by_id[cid] in text
        records.append(rec)
    if expected_cases is not None and len(records) != len(expected_cases):
        raise ValueError(f"incomplete batch: received {len(records)}/{len(expected_cases)} cases")
    return records


class BatchEarlyGuard:
    """Incrementally consume the engine's flushed JSONL before another case completes.

    This is a negative gate, not a success receipt. The final normal parser and
    report gates still run over the complete output and telemetry.
    """
    def __init__(self, output, cases, needle_answers, baseline_hashes, *, max_record_bytes=None):
        if max_record_bytes is not None and (type(max_record_bytes) is not int or max_record_bytes<=0):
            raise ValueError("record budget must be a positive integer")
        self.output = pathlib.Path(output)
        self.cases = cases
        self.needle_answers = needle_answers
        self.baseline_hashes = baseline_hashes
        self.max_record_bytes=max_record_bytes
        self.offset = 0
        self.pending = bytearray()
        self.seen = 0
        self.file_id=None
        self.digest=hashlib.sha256()
        self.final_digest=None

    def _check_size(self, n):
        if self.max_record_bytes is not None and n>self.max_record_bytes:
            raise ValueError("oversized batch record under explicit operator budget")

    def check(self, final=False):
        try:
            with open_regular(self.output) as fd:
                st=os.fstat(fd.fileno())
                identity=(st.st_dev,st.st_ino)
                if self.file_id is not None and self.file_id!=identity:
                    raise ValueError("batch result replaced during run")
                if st.st_size<self.offset:
                    raise ValueError("batch result truncated during run")
                self.file_id=identity
                fd.seek(self.offset)
                while chunk := fd.read(64 * 1024):
                    self.offset += len(chunk)
                    self.digest.update(chunk)
                    begin=0
                    # Append only unseen fragments and do not concatenate the
                    # entire growing record at each poll (quadratic on long replies).
                    while begin<len(chunk):
                        end=chunk.find(b"\n",begin)
                        if end<0:
                            self._check_size(len(self.pending)+len(chunk)-begin)
                            self.pending.extend(memoryview(chunk)[begin:]);break
                        self._check_size(len(self.pending)+end-begin)
                        if self.pending:
                            self.pending.extend(memoryview(chunk)[begin:end])
                            line=self.pending
                            self.pending=bytearray()
                        else:
                            line=chunk[begin:end]
                        if line and not line.isspace():self._record(line)
                        begin=end+1
                current=self.output.stat()
                if (current.st_dev,current.st_ino)!=identity:
                    raise ValueError("batch result replaced during run")
                if current.st_size<self.offset:
                    raise ValueError("batch result truncated during run")
                if final and current.st_size!=self.offset:
                    raise ValueError("batch result still changing after process")
        except FileNotFoundError:
            if final or self.file_id is not None:
                raise ValueError("batch result is missing")
            return
        if final:
            if self.pending or self.seen!=len(self.cases):raise ValueError("incomplete batch result")
            self.final_digest=self.digest.hexdigest()

    def _record(self, line):
        if self.seen >= len(self.cases):
            raise ValueError("extra batch receipt")
        case = self.cases[self.seen]
        # Negative gate only: no duplicate report/VRAM/power calculations while
        # the GPU is working. Final file parse independently checks the output.
        row=json.loads(line.decode("utf-8"))
        cid=str(row["id"])
        validate_case(case, row)
        text=row.get("output_text")
        if not isinstance(text,str):raise ValueError(f"Batch case {cid!r} is missing output_text")
        if ((cid==WRAP_ID and not check_wrap(row["prefill_tok"],text)) or
            (cid in self.needle_answers and self.needle_answers[cid] not in text)):
            raise ValueError(f"failed Needle/wrap: {cid}")
        if self.baseline_hashes is not None and compare_digests(
                self.baseline_hashes.get(cid),hash_output_text(text)) is not True:
            raise ValueError(f"output hash mismatch: {cid}")
        self.seen += 1


def aggregate_reported_round_work(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Decompose wall throughput using the *reported* round count.

    This is not draft acceptance: regular decode/tail work may also be in
    the timed region, and a returned round count is not a hardware receipt.
    Never synthesize counts from rounded ms/r or avg_accept.
    """
    if not records:
        return None
    rounds = tokens = 0
    wall_ms = 0.0
    for row in records:
        r, t, ms = row.get("spec_rounds"), row.get("decode_tok"), row.get("decode_ms")
        if (type(r) is not int or r <= 0 or type(t) is not int or t < 0
                or not complete_timings(row) or not positive_finite(ms)):
            return None
        rounds += r
        tokens += t
        wall_ms += ms
    if not tokens or not positive_finite(wall_ms):
        return None
    return dict(reported_rounds=rounds, decode_tokens=tokens, decode_wall_ms=wall_ms,
                decode_tokens_per_reported_round=tokens/rounds,
                decode_wall_ms_per_reported_round=wall_ms/rounds)


def aggregate_rates(records: list[dict[str, Any]]) -> dict[str, Any]:
    p_tok = sum(r.get("prefill_tok", 0) for r in records)
    p_ms = sum(r.get("prefill_ms", 0.0) for r in records)
    d_tok = sum(r.get("decode_tok", 0) for r in records)
    d_ms = sum(r.get("decode_ms", 0.0) for r in records)
    acc_vals = [float(r["avg_accept"]) for r in records if float(r.get("avg_accept", 0.0)) > 0.0]
    dec_tps = round(d_tok / (d_ms / 1000.0), 3) if d_ms > 0 else 0.0
    return {
        "prefill_tok": p_tok,
        "prefill_ms": round(p_ms, 3),
        "prefill_summed_tok_s": round(p_tok / (p_ms / 1000.0), 3) if p_ms > 0 else 0.0,
        "decode_tok": d_tok,
        "decode_ms": round(d_ms, 3),
        "decode_summed_tok_s": dec_tps,
        "avg_accept_mean": round(sum(acc_vals) / len(acc_vals), 3) if acc_vals else 0.0,
        "avg_total_gpu_power_w": None,
        "decode_tok_per_joule": None,
        "total_stage_ms": round(p_ms + d_ms, 3),
    }


def _percentile_sorted(values: list[float], pct: float) -> float:
    if not values:return 0.0
    idx=min(len(values)-1,max(0,int(round((pct/100.0)*(len(values)-1)))))
    return round(values[idx],3)


def _percentile(values: list[float], pct: float) -> float:
    return _percentile_sorted(sorted(values),pct)


def _observed_count(value):
    return value if type(value) is int and value>=0 else None


def _serve_token_counts(usage, timings):
    """Cache-hit telemetry is evidence only when native counts agree and fit."""
    details=usage.get("prompt_tokens_details")
    details=details if isinstance(details,dict) else {}
    prompt_values=[source["prompt_tokens"] for source in (usage,timings) if "prompt_tokens" in source]
    cache_values=[source["cached_tokens"] for source in (details,timings) if "cached_tokens" in source]
    def agree(values):
        if not values or any(_observed_count(v) is None for v in values) or len(set(values))!=1:
            return None
        return values[0]
    prompt=agree(prompt_values);cached=agree(cache_values)
    if prompt is None or cached is None or cached>prompt:cached=None
    return prompt,_observed_count(usage.get("completion_tokens")),cached


def run_serve_prefix_bench(
    base_url: str,
    *,
    model: str = "muse-glimmer-1.5-30b",
    turns: list[str] | None = None,
    max_tokens: int = 48,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Benchmark multi-turn OpenAI SSE streaming + Prefix KV Reuse against `strata-glimmer-kfd --serve`."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Expected an HTTP(S) server URL")
    connection = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    user_turns = turns or [
        "Context: " + ("RDNA3 Wave32 60CU 64MiB MALL RX7800XT + RTX3060 28GB Dual-GPU. " * 24)
        + "\nSummarize the two GPUs in one short sentence.",
        "Now list their combined VRAM capacity in one sentence.",
        "Finally state why prefix KV reuse helps multi-turn latency in one sentence.",
    ]

    # Each immutable history message is escaped/UTF-8 encoded once. HTTP
    # still receives the full unchanged conversation; no silent truncation.
    messages: list[bytes] = []
    def append_message(role,content):
        if messages:messages.append(b", ")
        messages.append(json.dumps({"role":role,"content":content}).encode("utf-8"))
    prefix=b'{"model": '+json.dumps(model).encode("utf-8")+b', "messages": ['
    suffix=b'], '+json.dumps({"max_tokens":max_tokens,"stream":True,"stream_options":{"include_usage":True}}).encode("utf-8")[1:]
    turn_results: list[dict[str, Any]] = []
    for idx, user_msg in enumerate(user_turns):
        append_message("user",user_msg)
        payload = b"".join((prefix,*messages,suffix))

        with closing(connection(host, port, timeout=timeout_s)) as conn:
            t_start = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                body_err = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"POST /v1/chat/completions failed ({resp.status}): {body_err[:400]}")

            ttft_ms = 0.0
            last_chunk_time=None
            itls_ms=[]
            reply_parts: list[str] = []
            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    raise RuntimeError(f"Turn {idx + 1} ended before [DONE]")
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("error"):
                    raise RuntimeError(f"Turn {idx + 1} SSE error: {obj['error']}")
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        now = time.perf_counter()
                        if not isinstance(piece,str):raise ValueError("non-string SSE content")
                        if last_chunk_time is None:
                            ttft_ms = (now - t_start) * 1000.0
                        else:
                            itls_ms.append((now-last_chunk_time)*1000.0)
                        last_chunk_time=now
                        reply_parts.append(piece)
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]

            total_ms = (time.perf_counter() - t_start) * 1000.0
        if last_chunk_time is None:
            raise RuntimeError(f"Turn {idx + 1} returned no content for TTFT")
        itls_ms.sort()
        reply = "".join(reply_parts)
        append_message("assistant",reply)

        prompt_tokens,completion_tokens,cached_tokens=_serve_token_counts(usage,timings)
        turn_results.append(
            {
                "turn": idx + 1,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "ttft_ms": round(ttft_ms, 3),
                "total_ms": round(total_ms, 3),
                "itl_p50_ms": _percentile_sorted(itls_ms, 50.0),
                "itl_p95_ms": _percentile_sorted(itls_ms, 95.0),
                "tok_per_s": float(timings.get("tok_per_s", 0.0)),
                "df2_avg_accept": float(timings.get("df2_avg_accept", 0.0)),
                "reply_chars": len(reply),
            }
        )

    # Fetch live /v1/status snapshot after multi-turn sequence
    status_snap: dict[str, Any] = {}
    try:
        with closing(connection(host, port, timeout=5.0)) as conn:
            conn.request("GET", "/v1/status")
            resp = conn.getresponse()
            if resp.status == 200:
                status_snap = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        pass

    cold_ttft = turn_results[0]["ttft_ms"] if turn_results else 0.0
    warm_ttfts = [t["ttft_ms"] for t in turn_results[1:] if t["ttft_ms"] > 0.0]
    warm_mean = (sum(warm_ttfts) / len(warm_ttfts)) if warm_ttfts else 0.0
    warm_counts=[t["cached_tokens"] for t in turn_results[1:]]
    warm_reused=sum(warm_counts) if all(v is not None for v in warm_counts) else None
    return {
        "itl_scope":"sse_content_chunk_interarrival_not_token_latency",
        "turns": turn_results,
        "cold_turn1_ttft_ms": round(cold_ttft, 3),
        "warm_mean_ttft_ms": round(warm_mean, 3),
        "ttft_speedup_x": round(cold_ttft / warm_mean, 3) if (cold_ttft > 0.0 and warm_mean > 0.0) else 0.0,
        "warm_cached_tokens_total": warm_reused,
        "prefix_reuse_verified": warm_reused is not None and warm_reused > 0,
        "status": status_snap,
    }


def compare_digests(base: Any, cand: Any) -> bool | None:
    if not all(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) for digest in (base, cand)):
        return None
    return base.lower() == cand.lower()


def compare_model_hashes(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, bool | None]:
    return {
        key: compare_digests(base.get(key), cand.get(key))
        for key in ("model", "draft_model")
    }


def compare_case_hashes(base: dict[str, Any], cand: dict[str, Any]) -> tuple[int, list[str]]:
    def index_cases(report: dict[str, Any]) -> tuple[dict[str, tuple[str, Any]], set[str]]:
        cases: dict[str, tuple[str, Any]] = {}
        duplicates: set[str] = set()
        for suite in RUN_SUITES:
            for row in report.get(suite, []):
                cid = row["id"]
                if cid in cases:
                    duplicates.add(cid)
                cases[cid] = (suite, row.get("output_sha256"))
        return cases, duplicates

    base_cases, base_duplicates = index_cases(base)
    cand_cases, cand_duplicates = index_cases(cand)
    matches = 0
    mismatches = []
    for cid in base_cases.keys() | cand_cases.keys():
        base_suite, base_hash = base_cases.get(cid, (None, None))
        cand_suite, cand_hash = cand_cases.get(cid, (None, None))
        if (
            cid not in base_duplicates and cid not in cand_duplicates
            and base_suite == cand_suite and compare_digests(base_hash, cand_hash) is True
        ):
            matches += 1
        else:
            mismatches.append(cid)
    return matches, sorted(mismatches)


def median_load_repack_ib_s(report: dict[str, Any]) -> float | None:
    samples = report.get("load_repack_ib_s")
    if not isinstance(samples, dict) or not samples or not all(map(positive_finite, samples.values())):
        return None
    return statistics.median(samples.values())


def sampled_peak_mib(records: list[dict[str, Any]], field: str) -> float | None:
    peaks = [r.get(field) for r in records]
    if not peaks or not all(positive_finite(peak) for peak in peaks):
        return None
    return round(max(peaks), 2)


def compare_ab_reports(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compute paired A/B speedups, acceptance/VRAM/power deltas, and gate checks."""
    def pct(b, c):
        if not positive_finite(b) or type(c) not in (int, float) or not math.isfinite(c) or c < 0:
            return None
        change=(c / b - 1.0)*100.0
        return round(change,2) if math.isfinite(change) else None

    def label(report: dict[str, Any], default: str) -> str:
        gpu2 = report.get("gpu2", "off")
        plans = report.get("gpu2_plans")
        if plans:
            observed = sorted({plan or "unknown" for plan in plans.values()})
            gpu2 += f" ({', '.join(observed)})"
        kv = report.get("batch_kv")
        suffix = f" / fitted FP16 rows={kv['fp16_rows']}" if kv else ""
        return f"{report.get('variant', default)} / gpu2={gpu2} / df2={report.get('dflash2', 'tree')}{suffix}"

    mode = base.get("execution_mode")

    hash_matches, hash_mismatches = compare_case_hashes(base, cand)
    workload_match = compare_digests(base.get("workload_sha256"), cand.get("workload_sha256"))
    model_matches = compare_model_hashes(base.get("hashes") or {}, cand.get("hashes") or {})
    if False in model_matches.values():
        model_hashes_match = False
    elif None in model_matches.values():
        model_hashes_match = None
    else:
        model_hashes_match = True

    base_runs = [r for suite in RUN_SUITES for r in base.get(suite, [])]
    cand_runs = [r for suite in RUN_SUITES for r in cand.get(suite, [])]
    cand_nv_vram = max(
        (r[key] for r in cand_runs for key in ("peak_nv_vram_mib", "hetero_nv_vram_mib")
         if positive_finite(r.get(key))),
        default=0.0,
    )
    same_mode = mode in ("single_load", "isolated") and mode == cand.get("execution_mode")
    parity = bool(hash_matches) and not hash_mismatches and workload_match is True and model_hashes_match is True

    ids_match = compare_token_receipts(base,cand,RUN_SUITES)
    def scope_errors(suites):
        reasons=[]
        if not same_mode: reasons.append("unknown/different execution mode")
        if workload_match is not True: reasons.append("unknown/different workload")
        if model_hashes_match is not True: reasons.append("unknown/different model or draft")
        if any(report.get("artifact_set_stable") is False for report in (base,cand)):
            reasons.append("artifact changed during run")
        if len(suites)==len(RUN_SUITES):
            text_ok=parity
            token_match=ids_match
        else:
            subset=lambda report: {k:report.get(k,[]) for k in suites}
            matches,bad=compare_case_hashes(subset(base),subset(cand))
            text_ok=bool(matches) and not bad
            token_match=compare_token_receipts(base,cand,suites)
        if not text_ok: reasons.append("output identity unknown/different")
        if token_match is False: reasons.append("full generated IDs differ")
        for name in suites:
            ar,br=base.get(name,[]),cand.get(name,[])
            left=placement.termination_signature(ar,mode)
            right=placement.termination_signature(br,mode)
            if left is None or left!=right:
                reasons.append(f"{name}: order, token counts or termination unknown/different")
        return reasons

    # Cached per-scope: single-load processes inherit all preceding cases' state.
    # Isolated suites may be compared by ID even when unrelated suites diverge.
    process_errors=scope_errors(RUN_SUITES)
    suite_errors={name:(process_errors if mode=="single_load" else scope_errors((name,)))
                  for name in ("fixed","chat")}
    def metric(b,c,reasons):
        delta = None if reasons else pct(b,c)
        out=dict(base=b,cand=c,delta_pct=delta)
        if delta is None:
            out["reasons"]=reasons or ["missing/non-finite measurement or zero baseline"]
        return out

    def counts(report):
        rows=[r for suite in RUN_SUITES for r in report.get(suite,[])]
        if not rows or not all(complete_timings(r) and r.get("timings_ok") is not False for r in rows):
            return {}
        if report.get("execution_mode")=="single_load":
            return {"batch":sum(r["decode_tok"]+1 for r in rows)}
        if report.get("execution_mode")=="isolated":
            indexed={r["id"]:r["decode_tok"]+1 for r in rows}
            return indexed if len(indexed)==len(rows) else {}
        return {}
    process_counts=(counts(base),counts(cand))

    def energy_metric(key):
        def value(report,expected):
            energy=report.get("process_energy") or {}
            records=energy.get("processes") or []
            if not expected or energy.get("scope") != PROCESS_ENERGY_SCOPE or not isinstance(records,list):
                return None
            if any(not isinstance(r,dict) or not positive_finite(r.get("gpu_energy_j_estimate")) for r in records):
                return None
            if (len(records)!=len(expected) or {r.get("id") for r in records}!=expected.keys()):
                return None
            total=math.fsum(r["gpu_energy_j_estimate"] for r in records)
            if not positive_finite(total): return None
            if key=="gpu_energy_j_estimate": return total
            if energy.get("token_basis")!="all_generated_ids_including_first" or any(
                type(r.get("output_tokens")) is not int or expected[r["id"]]!=r["output_tokens"]
                for r in records): return None
            return sum(expected.values())/total
        return metric(value(base,process_counts[0]),value(cand,process_counts[1]),process_errors)

    def relay_values(report,expected):
        receipts=report.get("relay_receipts")
        if not expected or not isinstance(receipts,dict) or receipts.keys()!=expected.keys():
            return None,None
        scope="batch" if report.get("execution_mode")=="single_load" else "single"
        totals=[0,0]
        for name,r in receipts.items():
            if (not isinstance(r,dict) or r.get("measurement")!="logical_completed_payload_not_physical_link"
                    or r.get("scope")!=scope or type(r.get("output_tokens")) is not int
                    or r["output_tokens"]!=expected[name]): return None,None
            for j,key in enumerate(("completed_nv_h2d_bytes","completed_nv_d2h_bytes")):
                value=r.get(key)
                if type(value) is not int or not 0<=value<(1<<64): totals[j]=None
                elif totals[j] is not None: totals[j]+=value
        n=sum(expected.values())
        return tuple(t/n if t is not None else None for t in totals)
    relay_base,relay_cand=relay_values(base,process_counts[0]),relay_values(cand,process_counts[1])

    def rate(report,suite,stage):
        rows=report.get(suite,[])
        if not rows or any(type(r.get(stage+"_tok")) is not int or r[stage+"_tok"]<0
                           or type(r.get(stage+"_ms")) not in (int,float) or not math.isfinite(r[stage+"_ms"])
                           or r[stage+"_ms"]<0 or (r[stage+"_tok"]>0 and r[stage+"_ms"]==0)
                           for r in rows): return None
        tokens=sum(r[stage+"_tok"] for r in rows)
        ms=math.fsum(r[stage+"_ms"] for r in rows)
        return tokens*1000/ms if positive_finite(ms) else None

    def round_work(suite):
        b=aggregate_reported_round_work(base.get(suite,[]))
        c=aggregate_reported_round_work(cand.get(suite,[]))
        return {"base":b,"cand":c,"comparable": b is not None and c is not None and not suite_errors[suite]}

    phases={}
    for stage in ("prefill","decode"):
        a,b=phase_rates(base_runs,stage),phase_rates(cand_runs,stage)
        if a or b:
            phases[stage]={k:metric(a.get(k),b.get(k),process_errors) for k in PHASE_FIELDS[1:]}
    owner_peaks={}
    for stage in ("prefill","decode"):
        a,b=owner_phase_peaks(base_runs,stage),owner_phase_peaks(cand_runs,stage)
        if a or b:
            owner_peaks[stage]={k:metric(a.get(k),b.get(k),process_errors) for k in sorted(a.keys()|b.keys())}
    return {
        "owner_phase_peak_bytes":owner_peaks,
        "logical_relay_bytes_per_phase_token":phases,
        "fixed_round_work": round_work("fixed"),
        "chat_round_work": round_work("chat"),
        "base_label": label(base, "base"),
        "cand_label": label(cand, "cand"),
        "execution_mode_match": same_mode,
        "process_gpu_j": energy_metric("gpu_energy_j_estimate"),
        "process_output_tok_per_gpu_j": energy_metric("output_tokens_per_gpu_joule_estimate"),
        "logical_nv_h2d_bytes_per_output_token": metric(relay_base[0],relay_cand[0],process_errors),
        "logical_nv_d2h_bytes_per_output_token": metric(relay_base[1],relay_cand[1],process_errors),
        "median_load_repack_ib_s": {"base": median_load_repack_ib_s(base), "cand": median_load_repack_ib_s(cand)},
        **{f"{suite}_{stage}_tok_s":metric(rate(base,suite,stage),rate(cand,suite,stage),suite_errors[suite])
           for suite in ("fixed","chat") for stage in ("prefill","decode")},
        "process_scope_errors":process_errors,
        "token_ids_match":ids_match,
        "peak_amd_vram_mib": {"base": sampled_peak_mib(base_runs, "peak_vram_mib"),
                              "cand": sampled_peak_mib(cand_runs, "peak_vram_mib")},
        "sampled_nv_vram_mib": {"base": sampled_peak_mib(base_runs, "peak_nv_vram_mib"),
                                "cand": sampled_peak_mib(cand_runs, "peak_nv_vram_mib")},
        # Legacy candidate-only metric can include engine allocations. Do not
        # compare it against a whole-board telemetry sample.
        "peak_nv_vram_mib": round(cand_nv_vram, 2),
        "hash_parity": f"{hash_matches}/{hash_matches + len(hash_mismatches)}",
        "hash_mismatches": hash_mismatches,
        "hash_parity_ok": parity,
        "workload_match": workload_match,
        "model_hashes_match": model_hashes_match,
        "cand_gates": cand.get("gates", {}),
    }


def matched_placement_screen(base, cand):
    return placement.evaluate(base, cand, complete_timings=complete_timings,
                              compare_case_hashes=compare_case_hashes, aggregate_rates=aggregate_rates,
                              suites=RUN_SUITES, compare_token_receipts=compare_token_receipts)


def matched_flag_screen(base,cand,name):
    return flag_screen.evaluate(base,cand,name,matched_placement_screen,RUN_SUITES)


def format_ab_markdown(diff: dict[str, Any]) -> str:
    base_load = diff["median_load_repack_ib_s"]["base"]
    cand_load = diff["median_load_repack_ib_s"]["cand"]
    base_load_label = f"{base_load:.3f}" if base_load is not None else "-"
    cand_load_label = f"{cand_load:.3f}" if cand_load is not None else "-"
    load_delta = "-"
    if not diff.get("process_scope_errors") and diff["execution_mode_match"] and base_load is not None and cand_load is not None:
        load_delta = f"{cand_load - base_load:+.3f} s"

    def vram_row(gpu: str, samples: dict[str, float | None]) -> str:
        base, cand = samples["base"], samples["cand"]
        b = f"{base:.1f}" if base is not None else "-"
        c = f"{cand:.1f}" if cand is not None else "-"
        delta = f"{cand - base:+.1f} MiB" if not diff.get("process_scope_errors") and base is not None and cand is not None else "-"
        return f"| Peak {gpu} VRAM (MiB) | {b} | {c} | {delta} |"

    def energy_row(name: str, metric: dict[str, float | None], digits=3) -> str:
        b, c, delta = metric["base"], metric["cand"], metric["delta_pct"]
        before = f"{b:.{digits}f}" if b is not None else "-"
        after = f"{c:.{digits}f}" if c is not None else "-"
        change = f"{delta:+.2f}%" if delta is not None else "-"
        return f"| {name} | {before} | {after} | {change} |"

    parity_status = "verified" if diff["hash_parity_ok"] else "unverified"
    match_status = {True: "match", False: "differ", None: "unverified"}
    lines = [
        f"### KFD A/B Summary: `{diff['base_label']}` -> `{diff['cand_label']}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
        f"| Median load+repack+IB (s) | {base_load_label} | {cand_load_label} | {load_delta} |",
        *(energy_row(f"{suite.title()} {stage.title()} (tok/s)",diff[f"{suite}_{stage}_tok_s"],2)
          for suite in ("fixed","chat") for stage in ("prefill","decode")),
        vram_row("AMD", diff["peak_amd_vram_mib"]),
        vram_row("NV", diff["sampled_nv_vram_mib"]),
        energy_row("Whole-process GPU energy estimate (J)", diff["process_gpu_j"]),
        energy_row("Output tokens per GPU joule (whole process)", diff["process_output_tok_per_gpu_j"]),
        energy_row("Logical NV H2D bytes/output token (whole timed workload)", diff["logical_nv_h2d_bytes_per_output_token"]),
        energy_row("Logical NV D2H bytes/output token (whole timed workload)", diff["logical_nv_d2h_bytes_per_output_token"]),
        f"| Matching Output Hashes | - | `{diff['hash_parity']}` | {parity_status} |",
        "",
        f"Workloads {match_status[diff['workload_match']]}. Model hashes {match_status[diff['model_hashes_match']]}.",
        "Full generated token IDs: "+{True:"match",False:"differ",None:"unverified"}[diff["token_ids_match"]]+".",
        f"Gates recorded in the candidate report `{diff['cand_gates']}`",
    ]
    phase_metrics=diff.get("logical_relay_bytes_per_phase_token",{})
    if phase_metrics:
        lines.extend(["","Completed logical relay payload (not physical PCIe traffic):",
                      "| Phase and path (B/phase token) | Baseline | Candidate | Delta |","|---|---:|---:|---:|"])
        for stage,metrics in phase_metrics.items():
            for key,value in metrics.items():
                lines.append(energy_row(f"{stage.title()} {key}",value))
    owner_metrics=diff.get("owner_phase_peak_bytes",{})
    if owner_metrics:
        lines.extend(["","Explicit owner phase peaks (allocation bytes; not RSS or physical board usage):",
                      "| Phase and owner (B) | Baseline | Candidate | Delta |","|---|---:|---:|---:|"])
        for stage,metrics in owner_metrics.items():
            for key,value in metrics.items():
                lines.append(energy_row(f"{stage.title()} {key}",value,0))
    if diff.get("process_scope_errors"):
        lines.append("Whole-process comparison unavailable: "+"; ".join(diff["process_scope_errors"])+".")
    for name in ("fixed", "chat"):
        metrics = diff.get(f"{name}_round_work", {})
        b, c = metrics.get("base"), metrics.get("cand")
        if b is None and c is None:
            continue
        lines.extend(["", f"{name.title()} decode decomposition "
                      "(wall time and tokens per *reported round*, not draft acceptance):",
                      "| Metric | Baseline | Candidate | Comparable delta |",
                      "|---|---:|---:|---:|"])
        for key, title in (("decode_wall_ms_per_reported_round", "Wall ms / reported round"),
                           ("decode_tokens_per_reported_round", "Decoded tokens / reported round")):
            bv = b[key] if b is not None else None
            cv = c[key] if c is not None else None
            delta = ((cv / bv - 1.0) * 100.0) if metrics.get("comparable") and bv else None
            lines.append(f"| {title} | " + (f"{bv:.3f}" if bv is not None else "-") +
                         " | " + (f"{cv:.3f}" if cv is not None else "-") +
                         " | " + (f"{delta:+.2f}%" if delta is not None else "-") + " |")
        if not metrics.get("comparable"):
            lines.append("Different or unverified workload/termination; do not attribute a speed change to kernels.")
    return "\n".join(lines)


def load_stable_json(path):
    """A file argument is not allowed to block on a FIFO or change mid-read."""
    with open_regular(path) as fd:
        stamp=stat_identity(os.fstat(fd.fileno()))
        raw=fd.read()
        if stamp!=stat_identity(os.fstat(fd.fileno())) or stamp!=stat_identity(path.stat()):
            raise ValueError(f"JSON input changed during read: {path}")
    return json.loads(raw)


def same_screen_artifacts(baseline, hashes):
    """Matched screens cannot use exploratory cross-binary parity."""
    old=baseline.get("hashes")
    if (not isinstance(old,dict) or baseline.get("artifact_set_stable") is not True
            or baseline.get("zero_swap_at_bounds") is not True
            or any(baseline.get("gates",{}).get(k) is not True for k in
                   ("timings_ok","vram_ok","swap_ok","needle_ok"))):
        return False
    mods=old.get("hsaco")
    return (isinstance(mods,dict) and bool(mods)
            and set(mods)==set(hashes["hsaco"])
            and compare_digests(old.get("binary"),hashes["binary"]) is True
            and all(compare_digests(h,hashes["hsaco"][n]) is True for n,h in mods.items()))


def _chat_prompt_index(chat, wanted):
    prompts={};duplicates=set()
    for row in chat:
        name=row["run"]
        if name not in wanted:continue
        if name in prompts:duplicates.add(name)
        else:prompts[name]=row["prompt"]
    return prompts,duplicates


def load_prompt_suites(depth_json: pathlib.Path, *, data=None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if data is None:data=load_stable_json(depth_json)
    fixed = [{"id": f"r{i}", "prompt": data["depth"][4 * i]["prompt"]} for i in range(4)]
    names=[f"chat-tree-{i}" for i in range(6)]
    prompts,_=_chat_prompt_index(data["chat"],set(names))
    missing=set(names)-prompts.keys()
    if missing:raise ValueError(f"missing chat workload rows: {sorted(missing)}")
    return fixed,[{"id":f"c{i}","prompt":prompts[name]} for i,name in enumerate(names)]


def prepare_kl_cases(probe_dir: pathlib.Path, depth_json: pathlib.Path, *, data=None, vocab_size=None) -> list[tuple[str, str, list[int]]]:
    """Validate the fixed-shape probe before the (potentially long) timing suite."""
    if compute_row_kl is None:
        raise ValueError("verify_kld_gate.compute_row_kl unavailable")
    import numpy  # noqa: F401 -- require the optional dependency before taking board time
    runner = probe_dir / "runner"
    if not runner.is_file() or not os.access(runner, os.X_OK) or not any(probe_dir.glob("*.hsaco")):
        raise ValueError("--probe-dir needs an executable runner and probe HSACO files")
    if data is None:data=load_stable_json(depth_json)
    cases = []
    vocab_size=VOCAB_SIZE if vocab_size is None else vocab_size
    seen = set()
    selected=[case for case in data["quality"] if "forced" in case]
    prompts,duplicates=_chat_prompt_index(data["chat"],{f"chat-tree-{case['case']}" for case in selected})
    for case in selected:
        name, ids = str(case["case"]), case["forced"]
        key=f"chat-tree-{name}"
        prompt=prompts.get(key)
        if (name in seen or key in duplicates or not isinstance(prompt,str) or not prompt
                or not isinstance(ids, list) or len(ids) != 16
                or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
            raise ValueError(f"Invalid or duplicate KL case {name!r}: expected one prompt and 16 vocabulary IDs")
        cases.append((name, prompt, ids))
        seen.add(name)
    if not cases:
        raise ValueError("--probe-dir requested, but no forced KL cases were provided")
    return cases


def run_kl_probe(
    probe_dir: pathlib.Path,
    cases: list[tuple[str, str, list[int]]],
    common_args: list[str],
    run_env: dict[str, str],
    cand_flags: list[str],
    kl_tol: float,
    require_exact_zero: bool,
    *, guard=lambda:None, timeout=600., vocab_size=None,
) -> list[dict[str, Any]]:
    if compute_row_kl is None:
        raise RuntimeError("verify_kld_gate.compute_row_kl unavailable")
    import numpy as np  # local import so timing-only mode has zero numpy dependency

    vocab_size=VOCAB_SIZE if vocab_size is None else vocab_size
    results: list[dict[str, Any]] = []
    for name, prompt, ids in cases:
        seq = np.asarray(ids, dtype="<i4")

        def run_one(flags: list[str], full_head: bool) -> Any:
            env = run_env.copy()
            env.pop("FULL_HEAD", None)
            if full_head:
                env["FULL_HEAD"] = "1"
            cmd = [
                str(probe_dir / "runner"),
                "--hsaco-dir",
                str(probe_dir),
                *common_args,
                "--chat",
                "--dflash2",
                "tree",
                "--max-tokens",
                "1",
                "--prompt",
                prompt,
                *flags,
            ]
            guard()
            # Probe protocol sends binary logits on stderr; diagnostic stdout
            # is not evidence and need not occupy host memory.
            p = subprocess.run(cmd, env=env, input=seq.tobytes(), stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, check=True, timeout=timeout)
            guard()
            return np.frombuffer(p.stderr, dtype="<f4").reshape(17, vocab_size)

        try:
            ref = run_one(["--prefill1"], full_head=True)
            # Check reference immediately (one row of scratch), avoiding a
            # second model load for a broken reference.
            if not all(np.isfinite(row).all() for row in ref):
                raise ValueError(f"Non-finite reference logits on case {name}")
            cand = run_one(cand_flags, full_head=False)
            # Avoid a full 17*vocab temporary and two argmax sweeps for
            # identical rows: equality to a finite reference proves finiteness.
            same=[bool(np.array_equal(a,b)) for a,b in zip(ref,cand)]
            if not all(equal or np.isfinite(row).all() for equal,row in zip(same,cand)):
                raise ValueError(f"Non-finite candidate logits on case {name}")
            kls=[0.0 if equal else compute_row_kl(memoryview(a),memoryview(b))
                 for equal,a,b in zip(same,ref,cand)]
            max_kl=max(kls)
            identical=sum(same)
            argmax_match=sum(equal or bool(a.argmax()==b.argmax())
                             for equal,a,b in zip(same,ref,cand))
            passed=(max_kl == 0.0 and identical == 17) if require_exact_zero else (max_kl <= kl_tol)
            passed=bool(passed and all(math.isfinite(v) and v>=0.0 for v in kls))
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            results.append({"case":name,"pass":False,"reason":type(exc).__name__})
            break
        results.append(
            {
                "case": name,
                "max_kl": max_kl,
                "identical_rows": identical,
                "argmax_match": argmax_match,
                "pass": passed,
            }
        )
        if not passed:break
    return results


def verify_sha256(path: pathlib.Path, expected_hex: str) -> tuple[bool, str]:
    actual = sha256_file(path)
    if not expected_hex:
        return True, actual
    return actual.lower() == expected_hex.lower(), actual


def evaluate_run_gates(
    runs: list[dict[str, Any]],
    *,
    max_vram_mib: float = 15872.0,
) -> dict[str, bool]:
    vram_ok = bool(runs) and all(
        positive_finite(r.get("peak_vram_mib"))
        and r["peak_vram_mib"] <= max_vram_mib
        and r.get("vram_ok", True) is True
        for r in runs
    )
    swap_ok = bool(runs) and all(
        type(r.get("swap_delta")) is int and r["swap_delta"] == 0 and r.get("swap_ok", True) is True
        for r in runs
    )
    return {"vram_ok": vram_ok, "swap_ok": swap_ok}


def evaluate_report_gates(
    all_runs: list[dict[str, Any]],
    *,
    baseline_mismatches: list[str],
    kl_results: list[dict[str, Any]],
    max_vram_mib: float = 15872.0,
) -> dict[str, bool | None]:
    base = evaluate_run_gates(all_runs, max_vram_mib=max_vram_mib)
    return {
        **base,
        "hash_parity_ok": len(baseline_mismatches) == 0,
        "kl_ok": all(bool(r.get("pass", False)) for r in kl_results) if kl_results else None,
        "needle_ok": all(r["needle_ok"] for r in all_runs if "needle_ok" in r)
        if any("needle_ok" in r for r in all_runs)
        else None,
    }


def build_report(
    *,
    variant: str,
    dflash2: str,
    ctx: int,
    shortlist: int,
    hashes: dict[str, Any],
    kv_2bit: bool = False,
    gpu2: str = "off",
    ffn_split_nv: int = 0,
    execution_mode: str = "single_load",
    fixed_runs: list[dict[str, Any]],
    chat_runs: list[dict[str, Any]],
    needle_runs: list[dict[str, Any]],
    wrap_runs: list[dict[str, Any]],
    kl_results: list[dict[str, Any]],
    baseline_mismatches: list[str],
    max_vram_mib: float = 15872.0,
    serve_bench: dict[str, Any] | None = None,
    workload_sha256: str | None = None,
) -> dict[str, Any]:
    all_runs = [*fixed_runs, *chat_runs, *needle_runs, *wrap_runs]
    rep: dict[str, Any] = {
        "schema_version": 2,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "variant": variant,
        "dflash2": dflash2,
        "ctx": ctx,
        "shortlist": shortlist,
        "kv_2bit": kv_2bit,
        "gpu2": gpu2,
        "ffn_split_nv": ffn_split_nv,
        "execution_mode": execution_mode,
        "hashes": hashes,
        "fixed": fixed_runs,
        "fixed_aggregate": aggregate_rates(fixed_runs),
        "chat": chat_runs,
        "chat_aggregate": aggregate_rates(chat_runs),
        "needle": needle_runs,
        "wrap": wrap_runs,
        "kl_probe": kl_results,
        "baseline_hash_mismatches": baseline_mismatches,
        "gates": evaluate_report_gates(
            all_runs,
            baseline_mismatches=baseline_mismatches,
            kl_results=kl_results,
            max_vram_mib=max_vram_mib,
        ),
    }
    rep["gates"]["timings_ok"] = bool(all_runs) and all(
        r.get("timings_ok", complete_timings(r)) is True for r in all_runs)
    rep["gates"]["wrap_ok"] = all(r.get("wrap_ok") is True for r in wrap_runs) if wrap_runs else None
    if workload_sha256 is not None:
        rep["workload_sha256"] = workload_sha256
    if serve_bench is not None:
        rep["serve_bench"] = serve_bench
        rep["gates"]["prefix_reuse_ok"] = serve_bench.get("prefix_reuse_verified") is True
    return rep


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_self_test() -> int:
    """Hardware-free self-test exercising SHA cache, batch JSONL, serve SSE bench, A/B diff, KL & gates."""
    with tempfile.TemporaryDirectory(prefix="kfd_unified_bench_selftest_") as td:
        td_path = pathlib.Path(td)
        f = td_path / "sample.bin"
        cache_f = td_path / "sha_cache.json"
        f.write_bytes(b"strata-rx7800xt-gfx1101")
        ok, digest = verify_sha256(f, "")
        assert ok and len(digest) == 64
        ok2, _ = verify_sha256(f, digest)
        ok3, _ = verify_sha256(f, "0" * 64)
        assert ok2 and not ok3

        # Stat-keyed SHA-256 cache hit + automatic invalidation on file update
        d_c1 = sha256_file_cached(f, cache_path=cache_f)
        d_c2 = sha256_file_cached(f, cache_path=cache_f)
        assert d_c1 == digest and d_c2 == digest and cache_f.is_file()
        f.write_bytes(b"strata-rx7800xt-gfx1101-updated")
        d_c3 = sha256_file_cached(f, cache_path=cache_f)
        assert d_c3 != digest

        # Auto is filename-independent; historical identity is explicit.
        assert resolve_expected_sha256(pathlib.Path("Muse-Glimmer-IQ3_S.gguf"), "auto", EXPECTED_TARGET_SHA256, "iq3_s") == ""
        assert resolve_expected_sha256(pathlib.Path("Muse-Glimmer-IQ3_S.gguf"), "pinned", EXPECTED_TARGET_SHA256, "iq3_s") == EXPECTED_TARGET_SHA256
        assert resolve_expected_sha256(pathlib.Path("Muse-Glimmer-Q4_K_M.gguf"), "auto", EXPECTED_TARGET_SHA256, "iq3_s") == ""

    # Exact-zero KL on identical logits, positive KL on shifted logits
    import array
    a = array.array("f", [1.0, 2.5, -0.5, 0.25])
    b = array.array("f", [1.0, 2.5, -0.5, 0.25])
    c = array.array("f", [0.1, 0.2, 3.0, -1.0])
    assert compute_row_kl(memoryview(a), memoryview(b)) == 0.0
    assert compute_row_kl(memoryview(a), memoryview(c)) > 0.1

    # Batch JSONL parser & tok/J power telemetry
    batch_lines = "\n".join([
        json.dumps({"id": "r0", "prefill_tok": 128, "prefill_ms": 200.0, "prefill_tok_s": 640.0, "decode_tok": 128, "decode_ms": 800.0, "decode_tok_s": 160.0, "avg_accept": 4.2, "round_ms": 25.0, "hetero_amd_vram_mib": 15480.0, "hetero_nv_vram_mib": 3336.0, "output_text": "hello"}),
        json.dumps({"id": "needle_0", "prefill_tok": 64, "prefill_ms": 100.0, "prefill_tok_s": 640.0, "decode_tok": 16, "decode_ms": 100.0, "decode_tok_s": 160.0, "avg_accept": 3.8, "round_ms": 25.0, "hetero_amd_vram_mib": 15480.0, "hetero_nv_vram_mib": 3336.0, "output_text": "PASSKEY-42"}),
    ])
    parsed_batch = parse_batch_jsonl_records(
        batch_lines,
        peak={"vram_bytes": 15480 * 1024 * 1024, "gtt_bytes": 256 * 1024 * 1024, "rss_bytes": 512 * 1024 * 1024, "nv_vram_mib": 3336.0, "avg_total_gpu_power_w": 200.0, "pswpin_delta": 0, "pswpout_delta": 0},
        max_vram_mib=15872.0,
        expect_substr_by_id={"needle_0": "PASSKEY-42"},
    )
    assert len(parsed_batch) == 2 and parsed_batch[1]["needle_ok"] is True
    assert parsed_batch[0]["decode_tok_per_joule"] is None

    # Aggregate rates & gate evaluation (pass + fail cases)
    assert parse_stats("time 10\n  Output : a\nb\n")["output_text"] == "a\nb"
    assert parse_stats("Output: a\nb\n")["output_sha256"] == parse_stats("  Output : a\nb\n")["output_sha256"]
    failed = evaluate_report_gates([{"needle_ok": False}], baseline_mismatches=[], kl_results=[])
    assert failed["needle_ok"] is False and failed["kl_ok"] is None
    good_runs = [
        {"id": "p0", "finish_reason":"length", "prefill_tok": 128, "prefill_ms": 500.0, "prefill_tok_s": 256.0, "decode_tok": 128, "decode_ms": 1600.0, "decode_tok_s": 80.0, "avg_accept": 3.5, "output_sha256": "a" * 64, "peak_vram_mib": 15837.04, "swap_delta": 0, "vram_ok": True, "swap_ok": True},
        {"id": "p1", "finish_reason":"length", "prefill_tok": 128, "prefill_ms": 500.0, "prefill_tok_s": 256.0, "decode_tok": 128, "decode_ms": 1600.0, "decode_tok_s": 80.0, "avg_accept": 3.9, "output_sha256": "b" * 64, "peak_vram_mib": 15100.0, "swap_delta": 0, "vram_ok": True, "swap_ok": True},
    ]
    faster_runs = [
        {**good_runs[0], "prefill_ms": 250.0, "decode_ms": 1000.0, "peak_nv_vram_mib": 3336.0},
        {**good_runs[1], "prefill_ms": 250.0, "decode_ms": 1000.0, "peak_nv_vram_mib": 3336.0},
    ]
    needle_runs = [{**good_runs[0], "id": "n0", "needle_ok": True, "output_sha256": "c" * 64, "peak_vram_mib": 15100.0, "swap_delta": 0}]
    rep = build_report(
        variant="default", dflash2="tree", ctx=4096, shortlist=49152,
        hashes={"model": EXPECTED_TARGET_SHA256, "draft_model": EXPECTED_DRAFT_SHA256},
        workload_sha256="d" * 64, fixed_runs=good_runs, chat_runs=[], needle_runs=needle_runs,
        wrap_runs=[], kl_results=[{"case": "c0", "max_kl": 0.0, "pass": True}], baseline_mismatches=[],
    )
    rep_fast = build_report(
        variant="prefill512", dflash2="tree", ctx=4096, shortlist=49152,
        hashes={"model": EXPECTED_TARGET_SHA256, "draft_model": EXPECTED_DRAFT_SHA256},
        gpu2="cuda", ffn_split_nv=22,
        workload_sha256="d" * 64, fixed_runs=faster_runs, chat_runs=[], needle_runs=needle_runs,
        wrap_runs=[], kl_results=[], baseline_mismatches=[],
    )
    assert all(ok for ok in rep["gates"].values() if ok is not None), f"Expected all gates pass: {rep['gates']}"
    ab = compare_ab_reports(rep, rep_fast)
    assert ab["fixed_decode_tok_s"]["delta_pct"] == 60.0 and ab["hash_parity"] == "3/3"
    assert ab["hash_parity_ok"]
    md = format_ab_markdown(ab)
    assert "| Fixed Decode (tok/s) |" in md and "+60.00%" in md

    # Real loopback mock OpenAI SSE server test for run_serve_prefix_bench
    from http.server import BaseHTTPRequestHandler, HTTPServer

    turn_counter = {"n": 0}

    class _MockSseHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/status":
                body = json.dumps({"status": "ok", "prefix_hit_rate": 0.6667, "gpu2": {"enabled": True, "ffn_split_blocks": 22}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            turn_counter["n"] += 1
            n = turn_counter["n"]
            cached = 0 if n == 1 else 120 * (n - 1)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("RX 7800 XT ", "+ RTX 3060."):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
                self.wfile.flush()
            final = {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120 * n, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": cached}},
                "timings": {"cached_tokens": cached, "tok_per_s": 145.0, "df2_avg_accept": 3.9},
            }
            self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()

    srv = HTTPServer(("127.0.0.1", 0), _MockSseHandler)
    srv_port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        sb = run_serve_prefix_bench(f"http://127.0.0.1:{srv_port}", turns=["t1", "t2", "t3"], max_tokens=16)
        assert sb["prefix_reuse_verified"] is True
        assert sb["warm_cached_tokens_total"] == 360
        assert len(sb["turns"]) == 3 and sb["turns"][0]["cached_tokens"] == 0
        assert sb["status"]["gpu2"]["ffn_split_blocks"] == 22
    finally:
        srv.shutdown()
        srv.server_close()

    bad_vram = [{**good_runs[0], "peak_vram_mib": 15900.0, "vram_ok": False}]
    bad_swap = [{**good_runs[0], "swap_delta": 4, "swap_ok": False}]
    assert not evaluate_run_gates(bad_vram)["vram_ok"]
    assert not evaluate_run_gates(bad_swap)["swap_ok"]
    assert not evaluate_report_gates(good_runs, baseline_mismatches=["p0"], kl_results=[])["hash_parity_ok"]
    assert not evaluate_report_gates(good_runs, baseline_mismatches=[], kl_results=[{"pass": False}])["kl_ok"]
    print("[PASS] kfd_unified_bench.py --self-test (SHA cache, batch-jsonl, serve-bench SSE, A/B diff, KL, VRAM/swap/2GPU gates)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=pathlib.Path, default=REPO_ROOT / "build-kfd-native/strata-glimmer-kfd")
    ap.add_argument("--hsaco-dir", type=pathlib.Path, default=REPO_ROOT / "build-kfd-native-hsaco/hsaco")
    ap.add_argument("--self-test", action="store_true", help="Run hardware-free unit self-test and exit")
    ap.add_argument("--compare-ab", nargs=2, metavar=("BASE_JSON", "CAND_JSON"), type=pathlib.Path, default=None,
                    help="Compare two benchmark JSON reports and print Markdown A/B diff")
    ap.add_argument("--observe-flags", help="Comma-separated receipts for shared-baseline screening; at most one observed flag ON")
    ap.add_argument("--observe-flag", choices=flag_screen.FLAGS,
                    help="Record actual adoption receipt and identity of all other env vars in a single-load run")
    ap.add_argument("--require-flag-speed", choices=flag_screen.FLAGS,
                    help="With --compare-ab, require only this runtime flag to differ and actually be selected")
    ap.add_argument("--require-matched-speed", action="store_true",
                    help="With --compare-ab, compare placement only; emit no speed ratios on incomplete/mismatched evidence")
    ap.add_argument("--model", type=pathlib.Path, default=None)
    ap.add_argument("--draft-model", type=pathlib.Path, default=None)
    ap.add_argument("--expected-model-sha256", default="auto",
                    help="Expected target digest ('auto' records actual, 'pinned' requires historical IQ3_S)")
    ap.add_argument("--expected-draft-sha256", default="auto",
                    help="Expected draft digest ('auto' records actual, 'pinned' requires historical INT4-Q4_K)")
    ap.add_argument("--no-sha-cache", action="store_true", help="Read every artifact in full instead of reusing stable local file digests")
    ap.add_argument(
        "--depth-json",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/bench-results/kfd-depth-20261224/results.json",
    )
    ap.add_argument(
        "--variant",
        default="default",
        choices=["default", "prefill1", "prefill16", "prefill32", "prefill64", "prefill128", "prefill256", "prefill512"],
    )
    ap.add_argument("--dflash2", default="tree", choices=["off", "on", "tree", "tree-chain", "tree32"])
    ap.add_argument("--fit-batch-kv", action="store_true",
                    help="reserve only the largest live FP16 KV prefix in a fixed JSONL batch")
    ap.add_argument("--wmma-tail", action="store_true",
                    help="test single-RX WMMA tails for Tree16 FP16 KV prefill")
    ap.add_argument("--kv-2bit", action="store_true", help="Enable Wave D 2-bit global KV cache mode")
    ap.add_argument("--gpu2", default="off", choices=["off", "cuda", "auto"], help="Heterogeneous 2nd GPU mode (RTX 3060 sm_86)")
    ap.add_argument("--ffn-split-nv", type=int, default=0, help="FFN intermediate 256-blocks to offload to RTX 3060 (0=auto)")
    ap.add_argument("--gpu2-fp32-d2h", action="store_true", help="Use exact FP32 D2H instead of FP16 D2H on --gpu2")
    ap.add_argument("--gpu2-no-graph", action="store_true", help="Disable CUDA Graph replay for a direct-launch baseline")
    ap.add_argument("--gen3-profile",type=pathlib.Path,default=None,
                    help="Explicitly use a verified model-free CUDA H2D/D2H link calibration for placement cost")
    ap.add_argument("--relay-phases",action="store_true",
                    help="Observe per-request completed FFN/LM H2D and D2H payload for prefill and decode")
    ap.add_argument("--memory-phases", action="store_true",
                    help="Record complete KFD/CUDA allocation ownership phase peaks, separate from whole-board/RSS samples")
    ap.add_argument("--round-bins", action="store_true",
                    help="Record true accepted proposals/forced IDs and completion-scoped round work per 1024 generated IDs")
    ap.add_argument("--require-token-ids", action="store_true",
                    help="Require complete matching generated IDs for this A/B comparison; text alone is insufficient")
    ap.add_argument("--isolated", action="store_true", help="Run each prompt in a separate process")
    ap.add_argument("--serve-bench", action="store_true", help="Also benchmark multi-turn --serve Prefix KV Reuse & SSE latency")
    ap.add_argument("--serve-url", default=None, help="Connect --serve-bench to an already-running server URL instead of spawning")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--shortlist", type=int, default=49152)
    ap.add_argument("--card", default="auto", help="DRM card for telemetry (default: detect gfx1101 from KFD)")
    ap.add_argument("--fail-fast", action="store_true", help="Stop single-load benchmark on failed flushed case or VRAM/swap observation")
    ap.add_argument("--screen", action="store_true", help="Short placement screen: two fixed and two chat extremes plus all Needle cases; never qualification")
    ap.add_argument("--include-wrap", action="store_true")
    ap.add_argument("--long-prompt-file", action="append", type=pathlib.Path, default=[])
    ap.add_argument("--long-max-new", type=int, default=129)
    ap.add_argument("--max-vram-mib", type=int, default=15872,
                    help="upper bound in MiB for KFD and peak VRAM, also limited by display and environment")
    ap.add_argument("--baseline-json", type=pathlib.Path, default=None,
                    help="Require output parity with a report from this runner using matching prompts and models")
    ap.add_argument("--probe-dir", type=pathlib.Path, default=None)
    ap.add_argument("--probe-vocab-size",type=int,default=None,
                    help="Actual vocabulary columns for a compatible 17-row forced-token probe (default: historical probe geometry)")
    ap.add_argument("--kl-tol", type=float, default=0.0)
    ap.add_argument("--probe-timeout",type=float,default=600.,help="seconds per forced KL process including model load")
    ap.add_argument("--output", type=pathlib.Path, default=None)
    args = ap.parse_args()

    try:
        observed_flags=(flag_screen.parse_observed_flags(args.observe_flags) if args.observe_flags is not None
                        else [args.observe_flag] if args.observe_flag else [])
    except ValueError as exc:
        ap.error(str(exc))
    if args.observe_flag and args.observe_flags is not None:
        ap.error("choose --observe-flag or --observe-flags, not both")
    if args.observe_flags is not None and not args.screen:
        ap.error("shared flag observation is screening only; use --screen")
    if args.fail_fast and (args.isolated or args.serve_bench or args.probe_dir):
        ap.error("--fail-fast applies to a single-load batch, not isolated/serve/probe")
    if args.screen and (args.fit_batch_kv or args.isolated or args.serve_bench or args.probe_dir):
        ap.error("--screen requires single-load fixed allocation and no separate quality/serve test")
    if args.require_flag_speed and (not args.compare_ab or args.require_matched_speed or observed_flags):
        ap.error("--require-flag-speed needs --compare-ab and is separate from placement comparison/observation")
    if flag_screen.PF_TAIL in observed_flags and args.variant in ("prefill1","prefill16","prefill32","prefill64"):
        ap.error("PF CU tail screening requires a >=128-row prefill variant")
    if any(f not in flag_screen.OBSERVABLE_FLAGS for f in observed_flags):
        ap.error("this flag has no runtime execution receipt yet; no board time taken")
    if observed_flags and (args.compare_ab or args.isolated or args.serve_bench or args.probe_dir):
        ap.error("--observe-flag is supported on a single-load batch only")
    if args.require_matched_speed and not args.compare_ab:
        ap.error("--require-matched-speed needs --compare-ab BASE CAND")
    if args.fit_batch_kv and (args.isolated or args.serve_bench or args.kv_2bit):
        ap.error("--fit-batch-kv requires a single-load batch with FP16 KV and no server")
    if args.self_test:
        return run_self_test()
    if args.require_token_ids and not (args.compare_ab or args.baseline_json):
        ap.error("--require-token-ids needs --compare-ab or --baseline-json")
    if args.compare_ab is not None:
        base_doc = load_stable_json(args.compare_ab[0])
        cand_doc = load_stable_json(args.compare_ab[1])
        if args.require_token_ids and compare_token_receipts(base_doc,cand_doc,RUN_SUITES) is not True:
            print(json.dumps({"comparable":False,"reasons":["full token ID parity unverified or different"]}))
            return 1
        if args.require_flag_speed:
            screen = matched_flag_screen(base_doc,cand_doc,args.require_flag_speed)
            print(json.dumps(screen,indent=2))
            return 0 if screen["comparable"] else 1
        if args.require_matched_speed:
            screen = matched_placement_screen(base_doc, cand_doc)
            print(json.dumps(screen, indent=2))
            return 0 if screen["comparable"] else 1
        diff = compare_ab_reports(base_doc, cand_doc)
        print(format_ab_markdown(diff))
        print("\n" + json.dumps(diff, indent=2))
        return 0
    if args.serve_bench and args.serve_url and args.model is None:
        res = run_serve_prefix_bench(args.serve_url)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(args.output,res)
        print(json.dumps(res, indent=2))
        return 0 if res.get("prefix_reuse_verified") else 1
    if args.model is None or args.draft_model is None or args.output is None:
        ap.error("--model, --draft-model, and --output are required unless --self-test or --compare-ab is passed")

    if args.wmma_tail and (args.dflash2 not in ("tree", "tree-chain") or args.gpu2 != "off"
                           or args.ffn_split_nv > 0 or args.kv_2bit
                           or args.variant in ("prefill1", "prefill16", "prefill32")):
        ap.error("--wmma-tail requires a single RX, Tree16, FP16 KV and PF64+")
    if "GPU_MAX_HW_QUEUES" in os.environ:
        raise SystemExit(
            f"FORBIDDEN ENV: GPU_MAX_HW_QUEUES={os.environ['GPU_MAX_HW_QUEUES']} must be unset (see SSOT ledger)"
        )

    if not math.isfinite(args.probe_timeout) or args.probe_timeout<=0:
        ap.error("--probe-timeout must be finite and positive")
    if not math.isfinite(args.kl_tol) or args.kl_tol < 0:
        ap.error("--kl-tol must be finite and nonnegative")
    if args.kl_tol and not args.probe_dir:
        ap.error("--kl-tol requires --probe-dir")
    if args.probe_vocab_size is not None and (not args.probe_dir or not 0 < args.probe_vocab_size <= 0x80000000):
        ap.error("--probe-vocab-size requires a probe and positive signed-token-ID extent")
    probe_vocab=VOCAB_SIZE if args.probe_vocab_size is None else args.probe_vocab_size
    if args.probe_dir and args.dflash2 != "tree":
        ap.error("This forced 17-row KL probe qualifies --dflash2 tree only")
    try:
        depth_data=load_stable_json(args.depth_json)
        probe_cases = prepare_kl_cases(args.probe_dir, args.depth_json,data=depth_data,vocab_size=probe_vocab) if args.probe_dir else []
    except (OSError, ImportError, KeyError, TypeError, ValueError) as exc:
        ap.error(f"KL preflight: {exc}")
    try:
        args.card = resolve_card(args.card)
        args.max_vram_mib = resolve_vram_cap(args.card, os.environ, args.max_vram_mib)
    except ValueError as exc:
        ap.error(str(exc))
    variant_flags = [] if args.variant == "default" else [f"--{args.variant}"]
    if args.wmma_tail:
        variant_flags.append("--wmma-tail")
    if args.kv_2bit:
        variant_flags.append("--kv-2bit")
    if args.gpu2 != "off":
        variant_flags.extend(["--gpu2", args.gpu2])
    if args.ffn_split_nv > 0:
        variant_flags.extend(["--ffn-split-nv", str(args.ffn_split_nv)])
    if args.gpu2_fp32_d2h:
        variant_flags.append("--gpu2-fp32-d2h")
    if args.gpu2_no_graph:
        variant_flags.append("--gpu2-no-graph")
    fixed_prompts, chat_prompts = load_prompt_suites(args.depth_json,data=depth_data)
    env = os.environ.copy()
    env["STRATA_BENCH_GENERATED_IDS"] = "1"
    if args.round_bins: env["STRATA_BENCH_ROUND_BINS"] = "1"
    if args.relay_phases: env["STRATA_KFD_RELAY_PHASES"] = "1"
    if args.memory_phases: env["STRATA_KFD_MEMORY_PHASES"] = "1"
    from qualification_environment import validate_execution_environment
    try:
        validate_execution_environment(env,timed=True)
    except ValueError as exc:
        ap.error(str(exc))
    env["STRATA_HIP_SAFE_CAP_MIB"] = env["STRATA_VRAM_CAP_MIB"] = str(args.max_vram_mib)
    env.pop("STRATA_BENCH_FLAG_RECEIPT",None)
    env.pop("STRATA_CUDA_SM86_RECEIPTS",None)
    gen3_calibration=None
    if args.gen3_profile is not None:
        if args.gpu2=="off":
            ap.error("--gen3-profile is a CUDA placement cost option; use --gpu2 cuda or auto")
        try:
            measured=load_stable_json(args.gen3_profile)
            # Driver enumeration honors CUDA_VISIBLE_DEVICES and avoids applying
            # an external-link profile to a different physical GPU.
            device_ids=[d["pci_bdf"] for d in CudaDriver().devices()]
            opts=gen3_profile_env(measured,device_ids)
            # Avoid combining an explicit measured profile with stale
            # manually exported directional constants.
            conflicts=[k for k,v in opts.items() if k in env and env[k]!=v]
            if conflicts:
                raise ValueError("conflicting directional options: "+", ".join(conflicts))
            env.update(opts)
            gen3_calibration={"sha256":hashlib.sha256(json.dumps(measured,sort_keys=True,allow_nan=False).encode()).hexdigest(),
                              "identity":measured["identity"],"profile":measured["profile"],
                              "transport":"pinned_host_cuda", "scope":"cost estimate, not model throughput"}
        except (OSError,ValueError,TypeError,OverflowError,ProbeError) as exc:
            ap.error(f"Gen3 calibration: {exc}")
    flag_trials={}
    active_trial=None
    if observed_flags:
        env["STRATA_BENCH_FLAG_RECEIPT"]="all" if args.observe_flags is not None else observed_flags[0]
        if any(f in flag_screen.COUNTER_FLAGS for f in observed_flags):
            env["STRATA_CUDA_SM86_RECEIPTS"]="1"
        try:
            flag_trials={f:flag_screen.request_info(f,env) for f in observed_flags}
        except ValueError as exc:
            ap.error(str(exc))
        active=[f for f,t in flag_trials.items() if t["requested"]==1]
        if len(active)>1:
            ap.error("single-flag comparison allows at most one observed flag ON")
        active_trial=active[0] if active else None
        if flag_screen.SORTED in observed_flags and args.dflash2=="off":
            ap.error("sorted merge needs DFlash2 enabled")
        if any(f.startswith("STRATA_CUDA_") for f in observed_flags) and args.gpu2=="off":
            ap.error("selected CUDA flag requires CUDA placement")
    sample_nv = args.gpu2 != "off"
    # Only placement settings may differ for the optional matched comparison.
    common_options = [args.dflash2, args.ctx, args.shortlist, args.variant, args.wmma_tail,
                      args.kv_2bit, args.fit_batch_kv, args.max_vram_mib]
    zero_swap_start = placement.zero_swap_used()
    run_pswp_start=read_pswp()
    host_context = placement.placement_context(args.card, common_options, env)


    if len(NEEDLE_CASES) != 3:
        raise RuntimeError("Expected all three Needle cases")

    needle_specs = [
        (
            f"needle_{i}",
            c["prompt"] if isinstance(c, dict) else c[2],
            c.get("expected") if isinstance(c, dict) else c[1],
        )
        for i, c in enumerate(NEEDLE_CASES)
    ]

    case_suites = {
        "fixed": [{**p, "chat": False, "max_tokens": 129} for p in fixed_prompts],
        "chat": [{**p, "chat": True, "max_tokens": 96} for p in chat_prompts],
        "needle": [{"id": nid, "prompt": prm, "chat": True, "max_tokens": 64} for nid, prm, _ in needle_specs],
        "wrap": [{"id": WRAP_ID, "prompt": WRAP_PROMPT, "chat": True, "max_tokens": 32}] if args.include_wrap else [],
    }
    try:
        extra_long=long_cases(args.long_prompt_file,args.long_max_new)
        if extra_long and args.long_max_new>args.ctx:
            raise ValueError("long generation limit must fit context")
    except (OSError,ValueError) as exc:
        ap.error(str(exc))
    case_suites["fixed"].extend(extra_long)
    if args.screen:
        case_suites = screen_cases(case_suites)
    batch_items = [case for suite in RUN_SUITES for case in case_suites[suite]]
    expected_ids = {case["id"] for case in batch_items}
    if len(expected_ids) != len(batch_items):
        raise ValueError("Benchmark workloads must have unique case IDs")
    expect_by_id = {nid: exp for nid, _, exp in needle_specs}
    workload_sha256 = workload_digest(case_suites,expect_by_id)
    baseline = None
    if args.baseline_json is not None:
        baseline = load_stable_json(args.baseline_json)
        if baseline.get("schema_version") != 2:
            ap.error("Regenerate the baseline with this benchmark runner to record schema-2 output hashes")
        workload_match = compare_digests(baseline.get("workload_sha256"), workload_sha256)
        if workload_match is None:
            ap.error("Regenerate the baseline with this benchmark runner to record the workload fingerprint")
        if not workload_match:
            ap.error("Baseline workload differs. Use matching prompts and --include-wrap settings or regenerate the baseline")
    if flag_trials and baseline is not None:
        previous=flag_screen.recorded_trial(baseline,active_trial)
        prev_hw=baseline.get("placement_context") or {}
        try:
            opportunity=active_trial is not None and flag_screen.baseline_opportunity(baseline,active_trial,RUN_SUITES)
        except (ValueError,TypeError,AttributeError) as exc:
            ap.error(str(exc))
        if (not opportunity or previous.get("name")!=active_trial or previous.get("requested")!=0
                or previous.get("other_env_sha256")!=flag_trials[active_trial]["other_env_sha256"]
                or not (previous.get("observed_processes") or {}).get("batch")
                or baseline.get("observed_flags")!=(observed_flags if args.observe_flags is not None else None)
                or {k:v for k,v in prev_hw.items() if k!="env_sha256"} !=
                   {k:v for k,v in host_context.items() if k!="env_sha256"}
                or baseline.get("gpu2")!=args.gpu2
                or baseline.get("ffn_split_nv")!=args.ffn_split_nv
                or baseline.get("gpu2_graph_disabled",False)!=args.gpu2_no_graph
                or any(v is False for v in baseline.get("gates",{}).values())):
            ap.error("flag baseline does not match requested OFF trial, environment or static placement")
    baseline_hashes = None
    if args.fail_fast and baseline is not None:
        rows = [r for suite in RUN_SUITES for r in baseline.get(suite,[])]
        baseline_hashes = {r["id"]: r.get("output_sha256") for r in rows}
        if (len(rows) != len(baseline_hashes) or set(baseline_hashes) != expected_ids
                or not all(compare_digests(h,h) is True for h in baseline_hashes.values())):
            ap.error("baseline case identity/output hash missing or inconsistent")

    if args.fail_fast:
        if not zero_swap_start or set(run_pswp_start) != set(SWAP_COUNTERS):
            ap.error("swap active or counters unavailable")
        total = read_drm_bytes(args.card,"mem_info_vram_total")
        used = read_drm_bytes(args.card,"mem_info_vram_used")
        if (total <= 0 or not 0 <= used <= min(total,args.max_vram_mib * 1024**2)
                or read_drm_bytes(args.card,"mem_info_gtt_used") < 0):
            ap.error("selected VRAM telemetry unavailable or already over cap")
        if not (args.binary.is_file() and os.access(args.binary,os.X_OK)
                and args.model.is_file() and args.draft_model.is_file()
                and any(args.hsaco_dir.glob("*.hsaco"))):
            ap.error("missing executable, model, draft or HSACO input")
    try:
        prepared = prepare_artifacts(args.binary, args.hsaco_dir, args.model, args.draft_model,
                                     expected_model=args.expected_model_sha256,
                                     expected_draft=args.expected_draft_sha256,
                                     probe_dir=args.probe_dir, use_cache=not args.no_sha_cache)
    except (OSError,ValueError) as exc:
        ap.error(f"artifact fingerprint: {exc}")
    artifacts = prepared["artifacts"]
    # Do not replace a model shard, reference report or input fixture when a path
    # was accidentally reused as --output. Hard links matter as well as spelling.
    protected=tuple(artifacts)+tuple(p for p in (args.baseline_json,args.gen3_profile,args.depth_json,
                                                  *args.long_prompt_file) if p is not None)
    try:
        if args.output.exists() and any(args.output.samefile(p) for p in protected):
            ap.error("--output aliases a benchmark input; choose a separate result path")
    except OSError as exc:
        ap.error(f"cannot verify result destination: {exc}")
    hashes = prepared["hashes"]
    model_sha, draft_sha = hashes["model"], hashes["draft_model"]
    artifact_manifests = prepared["artifact_manifests"]
    probe_paths = prepared["probe_paths"]
    digest_schema = {k:"sha256" if len(v)==1 else "strata-gguf-shards-v1" for k,v in artifact_manifests.items()}

    quality_probe=None
    if args.probe_dir:
        quality_probe=dict(runner_sha256=artifacts[args.probe_dir/"runner"].sha256,
                           hsaco={p.name:artifacts[p].sha256 for p in probe_paths},
                           workload_sha256=hashlib.sha256(json.dumps(probe_cases,sort_keys=True).encode()).hexdigest(),
                           case_count=len(probe_cases),tolerance=args.kl_tol,vocab_size=probe_vocab,rows_per_case=17)

    if baseline is not None:
        model_matches = compare_model_hashes(baseline.get("hashes") or {}, hashes)
        for key, match in model_matches.items():
            if match is None:
                ap.error(f"Regenerate the baseline with this benchmark runner to record the {key} SHA-256")
            if not match:
                ap.error(f"Baseline {key} SHA-256 differs. Use the same models for parity or --compare-ab for exploratory results")

    if baseline is not None and (args.screen or flag_trials):
        if not same_screen_artifacts(baseline,hashes):
            ap.error("matched screen baseline binary, HSACO set, or safety evidence differs; no GPU work started")

    def artifacts_current():
        return (all(fp.still_current(path) for path,fp in artifacts.items())
                and {p.name for p in args.hsaco_dir.glob("*.hsaco")}==set(hashes["hsaco"])
                and (quality_probe is None or
                     {p.name for p in args.probe_dir.glob("*.hsaco")}==set(quality_probe["hsaco"])))

    def swap_current():
        return (zero_swap_start and set(run_pswp_start)==set(SWAP_COUNTERS)
                and read_pswp()==run_pswp_start and placement.zero_swap_used())

    def before_gpu():
        if not artifacts_current():
            raise ValueError("benchmark artifact set changed before GPU launch")
        if args.fail_fast and not swap_current():
            raise ValueError("swap changed before GPU launch")

    load_repack_ib_s: dict[str, float | None] = {}
    gpu2_plans: dict[str, str | None] = {}
    relay_receipts: dict[str, dict[str, Any] | None] = {}
    process_energy_records: list[dict[str, Any]] = []
    owner_phase_receipts: dict[str, Any] = {}
    def partial(reason, records, mode):
        payload=dict(schema_version=2, scope="incomplete-benchmark", partial=True, execution_mode=mode,
                     workload_sha256=workload_sha256, hashes=hashes, release_gate_eligible=False,
                     reason=str(reason), observed_cases=records, expected_case_ids=[x["id"] for x in batch_items],
                     gates={"timings_ok":False,"case_sequence_ok":False})
        args.output.parent.mkdir(parents=True,exist_ok=True)
        atomic_write_json(args.output,payload)
        print(f"Incomplete benchmark: {reason}",file=sys.stderr)
        return 1
    if not args.isolated:
        # Load and repack once for the entire suite.
        with tempfile.TemporaryDirectory(prefix="kfd_batch_") as bdir:
            in_jsonl = pathlib.Path(bdir) / "prompts.jsonl"
            out_jsonl = pathlib.Path(bdir) / "results.jsonl"
            with in_jsonl.open("w",encoding="utf-8",newline="\n") as output:
                for item in batch_items:
                    output.write(json.dumps(item,ensure_ascii=False)+"\n")
            cmd = [
                str(args.binary),
                "--model", str(args.model),
                "--dflash2-model", str(args.draft_model),
                "--hsaco-dir", str(args.hsaco_dir),
                "--dflash2", args.dflash2,
                "--ctx", str(args.ctx),
                "--df2-shortlist", str(args.shortlist),
                "--batch-jsonl", str(in_jsonl),
                "--batch-out", str(out_jsonl),
                *(["--fit-batch-kv"] if args.fit_batch_kv else []),
                *variant_flags,
            ]
            early = ({"guard": BatchEarlyGuard(out_jsonl,batch_items,expect_by_id,baseline_hashes),
                      "max_vram_mib":args.max_vram_mib} if args.fail_fast else {})
            before_gpu()
            all_parsed=[]
            try:
                stdout, stderr, peak = run_with_telemetry(cmd, env=env, card=args.card, sample_nv=sample_nv, **early)
                load_repack_ib_s["batch"] = parse_load_repack_ib_s(stdout)
                if sample_nv:
                    gpu2_plans["batch"] = parse_gpu2_plan(stdout)
                all_parsed = parse_batch_jsonl_file(
                    out_jsonl,expected_digest=early["guard"].final_digest if early else None,
                    peak=peak,
                    max_vram_mib=args.max_vram_mib,
                    expect_substr_by_id=expect_by_id,
                )
                for case,rec in zip(batch_items,all_parsed):
                    rec["finish_reason"]=validate_case(case,rec)
                if len(all_parsed)!=len(batch_items):
                    raise ValueError(f"batch returned {len(all_parsed)}/{len(batch_items)} cases")
            except (ValueError,RuntimeError) as exc:
                # Preserve syntactically complete flushed rows even if an early
                # guard killed the child or the final receipt was truncated.
                if not all_parsed and out_jsonl.exists():
                    try:
                        with open_regular(out_jsonl) as fd:
                            for line in fd:
                                if not line.endswith(b"\n"): break
                                all_parsed.extend(_parse_batch_lines([line.decode("utf-8")],peak={},
                                     max_vram_mib=args.max_vram_mib,expect_substr_by_id=expect_by_id))
                    except (OSError,ValueError,TypeError,KeyError):
                        pass
                return partial(exc,all_parsed,"single_load")
            if sample_nv:
                bind_relay_phases(stderr,all_parsed)
            if args.round_bins and args.dflash2=="tree32":
                bind_tree_yield(stderr,all_parsed,env.get("STRATA_KFD_DF2_ROUND_YIELD")=="1")
            if args.memory_phases:
                owner_phase_receipts["batch"]=bind_owner_phases(stderr,all_parsed,
                    expect_cuda=str(gpu2_plans.get("batch")).startswith("cuda "))
            for name, trial in flag_trials.items():
                receipt=flag_screen.observe(name,trial["requested"],stdout+"\n"+stderr,all_parsed)
                trial["observed_processes"]={"batch":receipt} if receipt is not None else {}
            # The native engine emits its first token from prefill; decode_tok is
            # gen_ids.size() - 1 in both JSONL and isolated mode. Do not change
            # decode throughput: this adjustment is for whole-process energy only.
            output_n = (sum(r["decode_tok"] + 1 for r in all_parsed)
                        if all_parsed and all(r["timings_ok"] for r in all_parsed) else None)
            process_energy_records.append(process_energy_record(peak, output_n, "batch"))
            if sample_nv:
                relay_receipts["batch"] = parse_relay_receipt(stderr, "batch", output_n)
        by_id = {r["id"]: r for r in all_parsed}
        if len(by_id) != len(all_parsed):
            raise ValueError("Batch output contains duplicate case IDs")
        if by_id.keys() != expected_ids:
            raise ValueError(f"Batch output case IDs differ from the workload: {sorted(expected_ids ^ by_id.keys())}")
        if args.fit_batch_kv:
            batch_kv = confirm_batch_kv(stdout, batch_items, by_id, args.dflash2, args.ctx)
        exec_mode = "single_load"
    else:
        def run_case(case: dict[str, Any]) -> dict[str, Any]:
            cid = case["id"]
            cmd = [
                str(args.binary),
                "--model", str(args.model),
                "--dflash2-model", str(args.draft_model),
                "--hsaco-dir", str(args.hsaco_dir),
                "--prompt", case["prompt"],
                "--dflash2", args.dflash2,
                "--ctx", str(args.ctx),
                "--df2-shortlist", str(args.shortlist),
                "--max-tokens", str(case["max_tokens"]),
                *variant_flags,
            ]
            if case["chat"]:
                cmd.append("--chat")
            before_gpu()
            stdout, stderr, peak = run_with_telemetry(cmd, env=env, card=args.card, sample_nv=sample_nv)
            stats = parse_stats(stdout)
            load_repack_ib_s[cid] = stats.pop("load_repack_ib_s")
            if sample_nv:
                gpu2_plans[cid] = parse_gpu2_plan(stdout)
            output_n = stats["decode_tok"] + 1 if complete_timings(stats) else None
            process_energy_records.append(process_energy_record(peak, output_n, cid))
            if sample_nv:
                relay_receipts[cid] = parse_relay_receipt(stderr, "single", output_n)
            rec: dict[str, Any] = {
                "id": cid,
                **{k: v for k, v in stats.items() if k != "output_text"},
                **summarize_memory(peak, args.max_vram_mib),
                "peak_nv_vram_mib": (round(peak["nv_vram_mib"], 2) if peak.get("nv_vram_mib") is not None else None),
                "peak_gtt_mib": sampled_mib_rounded(peak,"gtt_bytes"),
                "peak_rss_mib": sampled_mib_rounded(peak,"rss_bytes"),
                "avg_total_gpu_power_w": peak.get("avg_total_gpu_power_w"),
                "gpu_power_scope": "whole_process_including_load_prefill_decode",
                "decode_tok_per_joule": None,
            }
            rec["timings_ok"] = complete_timings(rec)
            if sample_nv: bind_relay_phases(stderr,[rec])
            if args.round_bins and args.dflash2=="tree32":
                bind_tree_yield(stderr,[rec],env.get("STRATA_KFD_DF2_ROUND_YIELD")=="1")
            if args.memory_phases:
                owner_phase_receipts[cid]=bind_owner_phases(stderr,[rec],expect_cuda=str(gpu2_plans.get(cid)).startswith("cuda "))
            if cid == WRAP_ID:
                rec["wrap_ok"] = check_wrap(rec.get("prefill_tok", 0), stats["output_text"])
            if cid in expect_by_id:
                rec["needle_ok"] = expect_by_id[cid] in stats["output_text"]
            return rec

        by_id={}
        for case in batch_items:
            try:
                rec=run_case(case)
                by_id[case["id"]]=rec
                rec["finish_reason"]=validate_case(case,rec)
            except (ValueError,RuntimeError) as exc:
                return partial(exc,list(by_id.values()),"isolated")
        exec_mode = "isolated"
    run_suites = {suite: [by_id[case["id"]] for case in case_suites[suite]] for suite in RUN_SUITES}

    serve_bench_res: dict[str, Any] | None = None
    if args.serve_bench:
        before_gpu()
        if args.serve_url:
            serve_bench_res = run_serve_prefix_bench(args.serve_url)
        else:
            port = _find_free_port()
            scmd = [
                str(args.binary),
                "--serve", "--host", "127.0.0.1", "--port", str(port),
                "--model", str(args.model),
                "--dflash2-model", str(args.draft_model),
                "--hsaco-dir", str(args.hsaco_dir),
                "--dflash2", args.dflash2,
                "--ctx", str(args.ctx),
                "--df2-shortlist", str(args.shortlist),
                *variant_flags,
            ]
            # No reader drains the server's stdout while the benchmark runs.
            sproc = subprocess.Popen(scmd, env=env, stdout=subprocess.DEVNULL)
            try:
                deadline = time.time() + 90.0
                ready = False
                while time.time() < deadline and sproc.poll() is None:
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                        conn.request("GET", "/v1/status")
                        r = conn.getresponse()
                        r.read()
                        conn.close()
                        if r.status == 200:
                            ready = True
                            break
                    except OSError:
                        time.sleep(0.25)
                if not ready:
                    raise RuntimeError("strata-glimmer-kfd --serve did not become ready within 90s")
                serve_bench_res = run_serve_prefix_bench(f"http://127.0.0.1:{port}")
            finally:
                sproc.terminate()
                try:
                    sproc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    sproc.kill()
                    sproc.wait()

    baseline_mismatches: list[str] = []
    if baseline is not None:
        _, baseline_mismatches = compare_case_hashes(baseline, run_suites)

    def probe_guard():
        before_gpu()
        if not swap_current():raise ValueError("swap changed before/after KL process")

    kl_results = (
        run_kl_probe(args.probe_dir, probe_cases,
                     ["--model", str(args.model), "--dflash2-model", str(args.draft_model),
                      "--ctx", str(args.ctx), "--df2-shortlist", str(args.shortlist)],
                     env, variant_flags, args.kl_tol, args.kl_tol == 0.0,
                      guard=probe_guard,timeout=args.probe_timeout,vocab_size=probe_vocab)
        if args.probe_dir
        else []
    )

    report = build_report(
        variant=args.variant, dflash2=args.dflash2, ctx=args.ctx, shortlist=args.shortlist,
        kv_2bit=args.kv_2bit, gpu2=args.gpu2, ffn_split_nv=args.ffn_split_nv,
        execution_mode=exec_mode,
        hashes=hashes, fixed_runs=run_suites["fixed"], chat_runs=run_suites["chat"],
        needle_runs=run_suites["needle"], wrap_runs=run_suites["wrap"], kl_results=kl_results,
        baseline_mismatches=baseline_mismatches, max_vram_mib=args.max_vram_mib,
        serve_bench=serve_bench_res, workload_sha256=workload_sha256,
    )
    if quality_probe is not None:
        report["quality_probe"]={**quality_probe,"completed_cases":sum("max_kl" in r for r in kl_results),"passed_cases":sum(r["pass"] for r in kl_results)}
        report["gates"]["kl_ok"]=bool(report["gates"]["kl_ok"] and len(kl_results)==len(probe_cases))
    if baseline is not None:
        token_match=compare_token_receipts(baseline,run_suites,RUN_SUITES)
        report["gates"]["token_ids_ok"]=token_match is True if args.require_token_ids else token_match
    if args.relay_phases:
        report["relay_phases_observed"]=all("relay_phase_bytes" in r for rows in run_suites.values() for r in rows)
    if args.memory_phases:
        report["memory_owner_receipts"]=owner_phase_receipts
        report["memory_owner_phases_observed"]=bool(owner_phase_receipts) and all(
            receipt is not None for receipt in owner_phase_receipts.values())
    if args.round_bins:
        report["gates"]["round_bins_observed"]=all("round_trace" in row for rows in run_suites.values() for row in rows)
        if args.dflash2=="tree32":
            report["tree_yield_observed"]=all("tree_yield" in row for rows in run_suites.values() for row in rows)
            report["tree_yield_fanout2_used"]=(any(
                row["tree_yield"]["arms"]["2"]["rounds"]>0
                for rows in run_suites.values() for row in rows)
                if report["tree_yield_observed"] else None)
    report["scope"] = "short-placement-screen" if args.screen else "standard-benchmark"
    report["release_gate_eligible"] = False  # qualification is separate
    report["zero_swap_at_bounds"] = swap_current()
    report["gates"]["swap_ok"] = bool(report["gates"]["swap_ok"] and report["zero_swap_at_bounds"])
    if args.observe_flags is not None:
        report["observed_flags"]=observed_flags
        report["flag_trials"]=flag_trials
        report["active_trial"]=active_trial
        # An all-OFF baseline screens opportunities; unavailable flags are
        # deliberately not failures of the underlying workload.
        if active_trial is not None:
            report["gates"]["flag_adoption_ok"]=bool(flag_trials[active_trial]["observed_processes"])
    elif args.observe_flag:
        report["flag_trial"]=flag_trials[args.observe_flag]
        report["gates"]["flag_adoption_ok"]=bool(flag_trials[args.observe_flag]["observed_processes"])
    report["placement_context"] = host_context
    if gen3_calibration is not None:
        report["gen3_calibration"]=gen3_calibration
    report["artifact_manifests"] = artifact_manifests
    report["artifact_digest_schema"] = digest_schema
    report["artifact_set_stable"] = artifacts_current()
    report["gates"]["artifact_set_stable"] = report["artifact_set_stable"]
    report["process_energy"] = summarize_process_energy(process_energy_records)
    report["card"] = args.card
    report["wmma_tail"] = args.wmma_tail
    if args.fit_batch_kv:
        report["batch_kv"] = batch_kv
    report["load_repack_ib_s"] = load_repack_ib_s
    if relay_receipts:
        report["relay_receipts"] = relay_receipts
    if gpu2_plans:
        report["gpu2_plans"] = gpu2_plans
        report["gpu2_graph_disabled"] = args.gpu2_no_graph
    report["max_vram_mib"] = args.max_vram_mib
    if not args.baseline_json:
        report["gates"]["hash_parity_ok"] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output,report)
    summary: dict[str, Any] = {
        "execution_mode": exec_mode,
        "process_energy": report["process_energy"],
        "load_repack_ib_s": load_repack_ib_s,
        "fixed_aggregate": report["fixed_aggregate"],
        "chat_aggregate": report["chat_aggregate"],
        "gates": report["gates"],
    }
    if args.fit_batch_kv:
        summary["batch_kv"] = batch_kv
    if serve_bench_res is not None:
        summary["serve_bench"] = {
            "cold_turn1_ttft_ms": serve_bench_res["cold_turn1_ttft_ms"],
            "warm_mean_ttft_ms": serve_bench_res["warm_mean_ttft_ms"],
            "ttft_speedup_x": serve_bench_res["ttft_speedup_x"],
            "prefix_reuse_verified": serve_bench_res["prefix_reuse_verified"],
        }
    print(json.dumps(summary, indent=2))
    return 0 if False not in report["gates"].values() else 1


if __name__ == "__main__":
    # Direct supervisor cancellation must reach run_with_telemetry's cleanup
    # instead of terminating this owner while its GPU session is still alive.
    from kfd_quick_search import interrupt_on_term
    signal.signal(signal.SIGTERM, interrupt_on_term)
    raise SystemExit(main())
