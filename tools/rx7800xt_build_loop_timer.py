#!/usr/bin/env python3
"""RX 7800 XT (gfx1101, ROCm 10.2) Fast Incremental Build Loop & Timing Ledger.

Shortens the edit-to-binary iteration loop on Ubuntu 24.04.5 LTS / ROCm 10.2 while
preserving correctness and clean-build release gates:
  - Reuses a persistent build directory (default: build-rx7800xt-fast) unless --clean.
  - Auto-detects Ninja + fast linker (mold / lld) with graceful fallback.
  - Validates a strict ROCm/HIP compiler-cache key before enabling ccache/sccache.
  - Supports target-scoped rebuilds (--target <name>, repeatable) and --clean-check.
  - Optional --precheck host-side gate (Nemochonk host CTest + Lean 4 check if installed).
  - Records default-ON zero-overhead telemetry: ccache_delta, object_files_recompiled,
    target_binary_sizes_bytes, host_peak_rss_mib, and swap_delta_kb.
  - Emits <build_dir>/.strata_last_build_meta.json on successful non-dry-run builds
    for automatic build-to-board handoff (edit_to_first_valid_result_s).
  - Supports --dry-run for hardware-free verification.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import dataclasses
import datetime as dt
import hashlib
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import shutil
import stat
import subprocess
import sys
import time
import tempfile
from typing import Any, Callable, Sequence

from artifact_fingerprint import stat_identity
from cmake_target_loop import (build_guard, cache_snapshot,configure_inputs,ensure_file_api_query,
                               generated_targets,generator_stamps,stable_bytes,same_initial_env,CONFIG_ENV,INITIAL_ENV)


DEFAULT_BUILD_DIR_NAME = "build-rx7800xt-fast"
DEFAULT_GPU_TARGETS = "gfx1101"
DEFAULT_BUILD_TYPE = "Release"
DEFAULT_TARGETS = ("strata",)
CACHE_STAMP_FILENAME = ".strata_cache_key.json"
LAST_BUILD_META_FILENAME = ".strata_last_build_meta.json"
DEFAULT_LEDGER_FILENAME = "timing_ledger.jsonl"

_RE_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RE_BUILD_OBJECT = re.compile(
    r"^\s*(?:\[\s*\d+\s*/\s*\d+\s*\]|\[\s*\d+%\s*\])\s+Building\s+(?:C|CXX|HIP|CUDA|ASM)\s+object\s+\S+"
)

WhichFn = Callable[[str], str | None]
RunFn = Callable[..., subprocess.CompletedProcess[str]]


@dataclasses.dataclass(frozen=True)
class CacheKeyReport:
    launcher: str | None
    launcher_path: str | None
    hipcc_version: str
    rocm_path: str
    gpu_targets: str
    build_type: str
    extra_flags: tuple[str, ...]
    fingerprint_sha256: str
    verified: bool
    reason: str
    cache_mode: str
    sdk_revision: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "launcher": self.launcher,
            "launcher_path": self.launcher_path,
            "hipcc_version": self.hipcc_version,
            "rocm_path": self.rocm_path,
            "gpu_targets": self.gpu_targets,
            "build_type": self.build_type,
            "extra_flags": list(self.extra_flags),
            "fingerprint_sha256": self.fingerprint_sha256,
            "verified": self.verified,
            "reason": self.reason,
            "cache_mode": self.cache_mode,
            "sdk_revision":self.sdk_revision,
        }


def detect_generator(which: WhichFn = shutil.which, requested: str | None = None) -> str:
    if requested:
        return requested
    return "Ninja" if which("ninja") else "Unix Makefiles"


def detect_fast_linker(
    which: WhichFn = shutil.which,
    rocm_path: str = "/opt/rocm",
    requested: str | None = None,
) -> tuple[str, str | None]:
    """Return (linker_name, linker_flag) preferring mold -> lld -> default."""
    if requested:
        if requested == "default":
            return ("default", None)
        return (requested, f"-fuse-ld={requested}")
    if which("mold"):
        return ("mold", "-fuse-ld=mold")
    rocm_lld = Path(rocm_path) / "llvm" / "bin" / "ld.lld"
    if which("ld.lld") or rocm_lld.is_file():
        return ("lld", "-fuse-ld=lld")
    return ("default", None)


def detect_compiler_launcher(
    which: WhichFn = shutil.which,
    preferred: str | None = None,
) -> tuple[str | None, str | None]:
    """Detect ccache or sccache, returning (name, resolved_path)."""
    candidates = [preferred] if preferred else ["ccache", "sccache"]
    for name in candidates:
        path = which(name)
        if path:
            return (name, path)
    return (None, None)


def probe_hipcc_version(
    rocm_path: str,
    which: WhichFn = shutil.which,
    run_cmd: RunFn = subprocess.run,
) -> str:
    """Probe hipcc (or ROCm amdclang++) version string for cache-key fingerprinting."""
    candidates: list[str] = []
    hipcc_in_rocm = Path(rocm_path) / "bin" / "hipcc"
    if hipcc_in_rocm.is_file():
        candidates.append(str(hipcc_in_rocm))
    hipcc_path = which("hipcc")
    if hipcc_path and hipcc_path not in candidates:
        candidates.append(hipcc_path)
    clang_in_rocm = Path(rocm_path) / "llvm" / "bin" / "amdclang++"
    if clang_in_rocm.is_file():
        candidates.append(str(clang_in_rocm))

    for exe in candidates:
        try:
            proc = run_cmd(
                [exe, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                return " | ".join(lines[:3])
        except (OSError, subprocess.SubprocessError):
            continue
    return "unavailable"


def sdk_evidence(rocm_path,hip_clang_path,which):
    """Cheap actual SDK identity, including device bitcode implicitly loaded by clang."""
    root=Path(rocm_path)
    tools=[root/"bin/hipcc",root/"llvm/bin/amdclang++",root/"llvm/bin/clang++",root/"llvm/bin/ld.lld"]
    if hip_clang_path:
        tools.extend(Path(hip_clang_path)/x for x in ("clang","clang++","amdclang++","ld.lld"))
    for name in ("hipcc","amdclang++"):
        if p:=which(name):tools.append(Path(p))
    dirs={root/"amdgcn/bitcode",root/"llvm/amdgcn/bitcode",root/"lib/amdgcn/bitcode"}
    dirs.update(root.glob("llvm/lib/clang/*/lib/amdgcn"))
    for name in ("HIP_DEVICE_LIB_PATH","ROCM_DEVICE_LIB_PATH"):
        if p:=os.environ.get(name):dirs.add(Path(p))
    bitcode={p for d in dirs if d.is_dir() for p in d.glob("*.bc")}
    def stamp(p):
        st=p.stat()
        if not stat.S_ISREG(st.st_mode):raise ValueError(f"non-regular SDK input {p}")
        return [str(p),str(p.resolve(strict=True)),*stat_identity(st)]
    tool_stamps=[stamp(p) for p in sorted(set(tools)) if p.exists()]
    libs=[stamp(p) for p in sorted(bitcode)]
    payload=dict(tools=tool_stamps,device_libraries=libs)
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),bool(tool_stamps and libs)


def compute_and_verify_cache_key(
    *,
    rocm_path: str,
    gpu_targets: str,
    build_type: str,
    extra_flags: Sequence[str],
    disable_cache: bool = False,
    preferred_launcher: str | None = None,
    hipcc_version_override: str | None = None,
    hip_clang_path: str | None = None,
    which: WhichFn = shutil.which,
    run_cmd: RunFn = subprocess.run,
    strict_local:bool=False,
) -> CacheKeyReport:
    """Compute a strict ROCm/HIP cache-key fingerprint and verify cache safety."""
    norm_rocm = os.path.normpath(rocm_path) if rocm_path else ""
    raw_hip_clang = os.environ.get("HIP_CLANG_PATH", "") if hip_clang_path is None else hip_clang_path
    norm_hip_clang = os.path.normpath(raw_hip_clang) if raw_hip_clang else ""
    norm_targets = gpu_targets.strip()
    norm_flags = tuple(extra_flags)  # CMake -D/-U order and whitespace are significant.

    hipcc_ver = (
        hipcc_version_override
        if hipcc_version_override is not None
        else probe_hipcc_version(norm_rocm, which=which, run_cmd=run_cmd)
    )

    launcher_name: str | None = None
    launcher_path: str | None = None
    if not disable_cache:
        launcher_name, launcher_path = detect_compiler_launcher(
            which=which, preferred=preferred_launcher
        )

    sdk_revision,sdk_complete=sdk_evidence(norm_rocm,norm_hip_clang,which)
    payload = {
        "sdk_revision":sdk_revision,
        "compiler_env":{k:os.environ.get(k) for k in INITIAL_ENV},
        "hipcc_version": hipcc_ver,
        "rocm_path": norm_rocm,
        "hip_clang_path": norm_hip_clang,
        "gpu_targets": norm_targets,
        "build_type": build_type,
        "extra_flags": list(norm_flags),
        "launcher": launcher_name or "none",
        "launcher_path": launcher_path,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if disable_cache:
        return CacheKeyReport(
            launcher=None,
            launcher_path=None,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason="disabled by --no-ccache",
            cache_mode="disabled:no-ccache",
        )

    if launcher_name is None or launcher_path is None:
        return CacheKeyReport(
            launcher=None,
            launcher_path=None,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason="neither ccache nor sccache found on PATH",
            cache_mode="disabled:no-launcher",
        )

    if not re.fullmatch(r"gfx[0-9][0-9a-f]{2,4}(?::(?:xnack|sramecc)[+-])*(?:;gfx[0-9][0-9a-f]{2,4}(?::(?:xnack|sramecc)[+-])*)*",norm_targets):
        return CacheKeyReport(
            launcher=launcher_name,
            launcher_path=launcher_path,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason=f"invalid GPU_TARGETS={norm_targets!r} (must be explicit, e.g. gfx1101)",
            cache_mode="disabled:unverified-key",
        )

    if not norm_rocm:
        return CacheKeyReport(
            launcher=launcher_name,
            launcher_path=launcher_path,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason="ROCM_PATH is empty",
            cache_mode="disabled:unverified-key",
        )

    if not hipcc_ver or hipcc_ver == "unavailable":
        return CacheKeyReport(
            launcher=launcher_name,
            launcher_path=launcher_path,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason="hipcc/amdclang++ version unavailable; refusing unverified HIP cache",
            cache_mode="disabled:unverified-key",
        )

    if strict_local and (not sdk_complete or not Path(launcher_path).is_file() or hipcc_version_override is not None):
        return CacheKeyReport(launcher=launcher_name,launcher_path=launcher_path,hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,gpu_targets=norm_targets,build_type=build_type,extra_flags=norm_flags,
            fingerprint_sha256=digest,sdk_revision=sdk_revision,verified=False,
            reason="actual compiler/device bitcode/cache executable or live version evidence incomplete",
            cache_mode="disabled:unverified-key")

    if any("-fgpu-rdc" in f for f in norm_flags) or "-fgpu-rdc" in os.environ.get("HIPFLAGS", ""):
        return CacheKeyReport(
            launcher=launcher_name,
            launcher_path=launcher_path,
            hipcc_version=hipcc_ver,
            rocm_path=norm_rocm,
            gpu_targets=norm_targets,
            build_type=build_type,
            extra_flags=norm_flags,
            fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
            verified=False,
            reason="-fgpu-rdc is incompatible with HIP compiler caching",
            cache_mode="disabled:unverified-key",
        )

    return CacheKeyReport(
        launcher=launcher_name,
        launcher_path=launcher_path,
        hipcc_version=hipcc_ver,
        rocm_path=norm_rocm,
        gpu_targets=norm_targets,
        build_type=build_type,
        extra_flags=norm_flags,
        fingerprint_sha256=digest,
            sdk_revision=sdk_revision,
        verified=True,
        reason="ok",
        cache_mode=f"verified:{launcher_name}",
    )


def collect_cache_stats(
    launcher: str | None,
    launcher_path: str | None,
    run_cmd: RunFn = subprocess.run,
) -> dict[str, Any] | None:
    """Capture compiler cache statistics for ccache or sccache."""
    if not launcher or not launcher_path:
        return None
    try:
        if launcher == "ccache":
            proc = run_cmd(
                [launcher_path, "--print-stats"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                return None
            stats: dict[str, Any] = {"tool": "ccache"}
            for line in proc.stdout.splitlines():
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    key, val = parts
                    try:
                        stats[key] = int(val)
                    except ValueError:
                        stats[key] = val
            hits = int(stats.get("direct_cache_hit", 0)) + int(
                stats.get("preprocessed_cache_hit", 0)
            )
            misses = int(stats.get("cache_miss", 0))
            stats["hits"] = hits
            stats["misses"] = misses
            stats["hit_rate"] = round(hits / (hits + misses), 4) if (hits + misses) > 0 else 0.0
            return stats
        if launcher == "sccache":
            proc = run_cmd(
                [launcher_path, "--show-stats", "--stats-format=json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                return None
            raw = json.loads(proc.stdout)
            s = raw.get("stats", raw)
            hits = int(s.get("cache_hits", {}).get("counts", {}).get("C/C++", 0))
            misses = int(s.get("cache_misses", {}).get("counts", {}).get("C/C++", 0))
            return {
                "tool": "sccache",
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / (hits + misses), 4) if (hits + misses) > 0 else 0.0,
            }
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return None
    return None


def compute_ccache_delta(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compute hits_delta, misses_delta, and hit_rate_pct between pre- and post-build stats."""
    if not before or not after or before.get("tool") != after.get("tool"):
        return None
    counters = [stats.get(key) for stats in (before, after) for key in ("hits", "misses")]
    if any(type(v) is not int or v < 0 for v in counters):
        return None
    hits_delta = counters[2] - counters[0]
    misses_delta = counters[3] - counters[1]
    # A stats reset or concurrent cache replacement is not a 0-miss build.
    if hits_delta < 0 or misses_delta < 0:
        return None
    total = hits_delta + misses_delta
    hit_rate_pct = round((100.0 * hits_delta) / total, 2) if total > 0 else None
    return {
        "tool": after.get("tool", before.get("tool", "unknown")),
        "hits_delta": hits_delta,
        "misses_delta": misses_delta,
        "hit_rate_pct": hit_rate_pct,
    }


def count_recompiled_objects(build_output: str) -> int:
    """Count compiled translation units from Ninja or Unix Makefiles build output."""
    if not build_output:
        return 0
    cleaned = _RE_ANSI_ESCAPE.sub("", build_output)
    return sum(
        1
        for ln in re.split(r"[\r\n]+", cleaned)
        if _RE_BUILD_OBJECT.search(ln)
    )


def stream_build_output(cmd, *, env, output=None):
    """Stream command diagnostics and count actual compile lines in one pass.

    Build logs may be hundreds of MiB; do not retain stdout/stderr or create
    a second split copy. Keep diagnostics visible while a large TU compiles.
    Own the child process group so Ctrl-C or a broken output pipe cannot
    leave compiler workers running after our guarded build lock is released.
    """
    output = sys.stdout if output is None else output
    with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf-8",errors="replace",bufsize=1,
                          start_new_session=True) as proc:
        count = 0
        last_flush = 0.0
        try:
            for line in proc.stdout:
                output.write(line)
                clean = _RE_ANSI_ESCAPE.sub("",line) if "\x1b" in line else line
                count += bool(_RE_BUILD_OBJECT.search(clean))
                now = time.monotonic()
                if now - last_flush >= 0.1:
                    output.flush()
                    last_flush = now
            output.flush()
            return proc.wait(), count
        except BaseException:
            # The command and descendants are exclusively our build group.
            # Terminating the parent alone could release our build-directory
            # lock while a compiler child is still writing its object file.
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
            raise


def collect_target_binary_artifacts(build_dir: Path, targets: Sequence[str]) -> dict[str,dict[str,Any]]:
    """Inspect each known output once; no recursive scan or payload hashing."""
    names = list(dict.fromkeys(targets)) if targets else ["strata", "strata-nemochonk"]
    build_dir=build_dir.resolve()
    artifacts={}
    for name in names:
        for candidate in (build_dir/name,build_dir/"bin"/name,build_dir/"src"/name,build_dir/"Release"/name):
            try:
                resolved=candidate.resolve(strict=True)
                st=resolved.stat()
                if not stat.S_ISREG(st.st_mode) or not resolved.is_relative_to(build_dir):
                    continue
                artifacts[name]=dict(path=str(resolved.relative_to(build_dir)),identity=list(stat_identity(st)))
                break
            except (OSError,RuntimeError):
                continue
    return artifacts


def collect_target_binary_sizes(build_dir: Path, targets: Sequence[str]) -> dict[str, int]:
    return {k:v["identity"][2] for k,v in collect_target_binary_artifacts(build_dir,targets).items()}


def get_children_peak_rss_mib() -> float:
    """Return peak resident set size of child processes in MiB (zero overhead)."""
    rss_raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # On Linux ru_maxrss is in KiB; on macOS it is in bytes.
    if sys.platform == "darwin":
        return round(rss_raw / (1024.0 * 1024.0), 2)
    return round(rss_raw / 1024.0, 2)


def read_swap_used_kb(meminfo_path: Path = Path("/proc/meminfo")) -> int | None:
    """Malformed or inconsistent telemetry is not evidence of zero swap."""
    try:
        if not meminfo_path.is_file():return None
        rows=re.findall(r"(?m)^(SwapTotal|SwapFree):[ \t]+([0-9]+) kB$",meminfo_path.read_text())
        if len(rows)!=2 or {k for k,_ in rows}!={"SwapTotal","SwapFree"}:return None
        values={k:int(v) for k,v in rows}
        total,free=values["SwapTotal"],values["SwapFree"]
        return total-free if 0<=free<=total else None
    except (OSError,ValueError):return None


def read_swap_pages(vmstat_path:Path=Path("/proc/vmstat")):
    try:
        if not vmstat_path.is_file():return None
        rows=re.findall(r"(?m)^(pswpin|pswpout) ([0-9]+)$",vmstat_path.read_text())
        if len(rows)!=2 or {k for k,_ in rows}!={"pswpin","pswpout"}:return None
        return {k:int(v) for k,v in rows}
    except (OSError,ValueError):return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    # Board handoff and cache stamps may be read while a build completes.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as f:
            tmp = Path(f.name)
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_last_build_meta(
    build_dir: Path,
    *,
    build_started_epoch: float,
    build_finished_epoch: float,
    git_commit: str,
    targets: Sequence[str],
    total_s: float,
    warm_build: bool,
    object_files_recompiled: int,
    target_binary_sizes_bytes: dict[str, int],
    target_binary_artifacts: dict[str, Any],
) -> Path:
    """Write .strata_last_build_meta.json for automatic build-to-board handoff."""
    build_dir.mkdir(parents=True, exist_ok=True)
    meta_path = build_dir / LAST_BUILD_META_FILENAME
    payload = {
        "build_started_epoch": round(build_started_epoch, 6),
        "build_finished_epoch": round(build_finished_epoch, 6),
        "git_commit": git_commit,
        "targets": list(targets),
        "total_s": total_s,
        "warm_build": warm_build,
        "build_dir": str(build_dir),
        "object_files_recompiled": object_files_recompiled,
        "target_binary_sizes_bytes": target_binary_sizes_bytes,
        "target_binary_artifacts":target_binary_artifacts,
    }
    _write_json_atomic(meta_path, payload)
    return meta_path


def get_git_commit(repo_root: Path, run_cmd: RunFn = subprocess.run) -> str:
    try:
        proc = run_cmd(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _managed_defines(args: Sequence[str]) -> set[str]:
    """Exact cache keys under -D control; never hand a user pattern to -U."""
    keys = set()
    tokens = iter(args)
    for token in tokens:
        expression = next(tokens, "") if token == "-D" else token[2:] if token.startswith("-D") else ""
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?::[^=]+)?=", expression)
        if match:
            keys.add(match[1])
    return keys


def validate_extra_defines(args):
    it=iter(args)
    for token in it:
        if token in ("-D","-U"):
            option=token;value=next(it,"")
        else:
            option=token[:2];value=token[2:]
        if option=="-D":
            valid=re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?=.*",value,re.S)
        elif option=="-U":
            valid=re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",value)
        else:valid=False
        if not valid:raise ValueError("extra CMake args must be explicit -DKEY=VALUE or -UKEY")


def build_configure_command(
    *,
    repo_root: Path,
    build_dir: Path,
    generator: str,
    linker_flag: str | None,
    cache_report: CacheKeyReport,
    rocm_path: str,
    gpu_targets: str,
    build_type: str,
    fast_hip_build: bool,
    znver5: bool,
    build_tests: bool,
    extra_cmake_args: Sequence[str],
    previous_extra_defines: Sequence[str] = (),
) -> list[str]:
    cmd = [
        "cmake",
        "-S",
        str(repo_root / "engine"),
        "-B",
        str(build_dir),
        "-G",
        generator,
        *(f"-U{k}" for k in sorted({k for k in previous_extra_defines if isinstance(k, str)
                                    and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)}
                                   - _managed_defines(extra_cmake_args))),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_PORTABLE=OFF",
        f"-DSTRATA_BUILD_TESTS={'ON' if build_tests else 'OFF'}",
        f"-DCMAKE_HIP_ARCHITECTURES={gpu_targets}",
        f"-DAMDGPU_TARGETS={gpu_targets}",
        f"-DGPU_TARGETS={gpu_targets}",
        f"-DCMAKE_PREFIX_PATH={rocm_path}",
        f"-DSTRATA_HIP_FAST_BUILD={'ON' if fast_hip_build else 'OFF'}",
        f"-DSTRATA_HOST_ZEN5={'ON' if znver5 else 'OFF'}",
    ]
    if cache_report.verified and cache_report.launcher_path:
        cmd.extend(
            [
                f"-DCMAKE_C_COMPILER_LAUNCHER={cache_report.launcher_path}",
                f"-DCMAKE_CXX_COMPILER_LAUNCHER={cache_report.launcher_path}",
                f"-DCMAKE_HIP_COMPILER_LAUNCHER={cache_report.launcher_path}",
            ]
        )
    else:
        # Empty values override both stale CMakeCache entries and launcher env defaults.
        cmd.extend(f"-DCMAKE_{lang}_COMPILER_LAUNCHER=" for lang in ("C", "CXX", "HIP"))
    if linker_flag:
        cmd.extend(
            [
                f"-DCMAKE_EXE_LINKER_FLAGS={linker_flag}",
                f"-DCMAKE_SHARED_LINKER_FLAGS={linker_flag}",
            ]
        )
    else:
        # Do not discard unrelated linker options from a pre-existing cache.
        cache_path = build_dir / "CMakeCache.txt"
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.fullmatch(r"(CMAKE_(?:EXE|SHARED)_LINKER_FLAGS):[^=]+=-fuse-ld=(?:mold|lld)", line)
                if m:
                    cmd.append("-U" + m[1])
    cmd.extend(extra_cmake_args)
    return cmd


def build_compile_command(
    *,
    build_dir: Path,
    jobs: int,
    targets: Sequence[str],
) -> list[str]:
    cmd = ["cmake", "--build", str(build_dir), "-j", str(jobs)]
    if targets:
        cmd.extend(["--target", *dict.fromkeys(targets)])
    return cmd


def build_precheck_commands(
    *,
    repo_root: Path,
    precheck_build_dir: Path,
    generator: str,
    jobs: int,
    which: WhichFn = shutil.which,
) -> tuple[list[list[str]], str]:
    """Construct fast host-only pre-gate commands (Nemochonk host CTest + Lean 4 if installed)."""
    cmds: list[list[str]] = []
    nemochonk_src = repo_root / "engine" / "src" / "nemochonk"
    if nemochonk_src.is_dir():
        snap=cache_snapshot(precheck_build_dir.resolve(),nemochonk_src.resolve())
        expected={"CMAKE_BUILD_TYPE":"Release", "NEMOCHONK_ENABLE_HIP":"OFF", "NEMOCHONK_BUILD_CLI":"OFF", "NEMOCHONK_BUILD_TESTS":"ON"}
        values=snap["values"] if snap else {}
        if any(values.get(key)!=value for key,value in expected.items()):
            # Keep the precheck's own generator, not the GPU directory's.
            pre_generator=values.get("CMAKE_GENERATOR",generator)
            cmds.append(
                [
                    "cmake",
                    "-S",
                    str(nemochonk_src),
                    "-B",
                    str(precheck_build_dir),
                    "-G",
                    pre_generator,
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DNEMOCHONK_ENABLE_HIP=OFF",
                    "-DNEMOCHONK_BUILD_CLI=OFF",
                    "-DNEMOCHONK_BUILD_TESTS=ON",
                ]
            )
        cmds.append(
            [
                "cmake",
                "--build",
                str(precheck_build_dir),
                "-j",
                str(jobs),
                "--target",
                "nemochonk_test_avx512_expert_dispatch",
                "nemochonk_test_zen5_threadpool",
                "nemochonk_test_quant_engine_bridge",
                "nemochonk_test_cpu_backend",
            ]
        )
        cmds.append(
            [
                "ctest",
                "--no-tests=error",
                "--test-dir",
                str(precheck_build_dir),
                "-R",
                "avx512_expert_dispatch|zen5_threadpool|quant_engine_bridge|cpu_backend",
                "--output-on-failure",
            ]
        )

    lean_status = "skipped:no-lake-or-lean"
    lean_proof = repo_root / "proofs" / "lean" / "StrataOptProofs.lean"
    lake_exe = which("lake")
    lean_exe = which("lean") or (
        str(Path.home() / ".elan" / "bin" / "lean")
        if (Path.home() / ".elan" / "bin" / "lean").is_file()
        else None
    )
    if lean_proof.is_file():
        if lake_exe and (repo_root / "proofs" / "lean" / "lakefile.lean").is_file():
            cmds.append([lake_exe, "build", "--dir", str(repo_root / "proofs" / "lean")])
            lean_status = "lake"
        elif lean_exe:
            cmds.append([lean_exe, str(lean_proof)])
            lean_status = "lean"
    return cmds, lean_status


def sanitized_build_env(cache_report: CacheKeyReport) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    env.pop("GPU_MAX_HW_QUEUES", None)
    env["STRATA_CACHE_KEY_SHA256"] = cache_report.fingerprint_sha256
    if cache_report.verified and cache_report.launcher == "ccache":
        # Namespace isolates our ROCm profile without replacing the actual
        # compiler identity or the user's auxiliary dependency hashes.
        prefix = env.get("CCACHE_NAMESPACE", "")
        env["CCACHE_NAMESPACE"] = f"{prefix}:strata:{cache_report.fingerprint_sha256}"
        env["CCACHE_COMPILERCHECK"] = "content"
        # https://ccache.dev/manual/latest.html: these relax compiler/header hash checks.
        # Explicit empty values also override a user's permissive config file.
        for key in ("CCACHE_SLOPPINESS","CCACHE_IGNOREHEADERS","CCACHE_IGNOREOPTIONS"):
            env[key]=""
        env.pop("CCACHE_NOHASHDIR",None)
        env["CCACHE_HASHDIR"]="1"
        if not env.get("CCACHE_EXTRAFILES"):
            env.pop("CCACHE_EXTRAFILES", None)
    elif cache_report.verified and cache_report.launcher=="sccache":
        # https://github.com/mozilla/sccache#separating-caches-between-invocations
        # Unlike STRATA_CACHE_KEY_SHA256, this participates in sccache's C/C++ key.
        prefix=env.get("SCCACHE_C_CUSTOM_CACHE_BUSTER","")
        env["SCCACHE_C_CUSTOM_CACHE_BUSTER"]=f"{prefix}:strata:{cache_report.fingerprint_sha256}"
    return env


def validate_clean_target(target_dir: Path, repo_root: Path) -> str | None:
    """Return an error reason if target_dir is unsafe to delete with --clean, else None."""
    resolved = target_dir.resolve()
    repo_resolved = repo_root.resolve()
    home_resolved = Path.home().resolve()
    if resolved == resolved.parent:
        return f"refusing to delete filesystem root: {resolved}"
    if resolved == home_resolved:
        return f"refusing to delete home directory: {resolved}"
    if resolved == repo_resolved or resolved in repo_resolved.parents:
        return f"refusing to delete repository root or ancestor: {resolved}"
    try:
        if target_dir.is_symlink():
            return f"refusing to clean a symlink: {target_dir}"
        if not resolved.exists() or (resolved.is_dir() and not any(resolved.iterdir())):
            return None
        cache = resolved / "CMakeCache.txt"
        if cache.is_file() and not cache.is_symlink():
            metadata = set(cache.read_text(encoding="utf-8").splitlines())
            ownership = {f"CMAKE_HOME_DIRECTORY:INTERNAL={repo_resolved / 'engine'}",
                         f"CMAKE_CACHEFILE_DIR:INTERNAL={resolved}"}
            if ownership <= metadata and resolved != repo_resolved / "engine":
                return None
    except (OSError, UnicodeError) as exc:
        return f"cannot verify build directory {resolved}: {exc}"
    return f"refusing to clean nonempty directory not owned by this CMake project: {resolved}"


def read_cache_stamp(build_dir: Path) -> dict[str, Any] | None:
    stamp_path = build_dir / CACHE_STAMP_FILENAME
    if not stamp_path.is_file():
        return None
    try:
        value = json.loads(stable_bytes(stamp_path))
        return value if isinstance(value, dict) else None
    except (OSError, UnicodeError, ValueError):
        return None


def write_cache_stamp(build_dir: Path, cache_report: CacheKeyReport, generator: str, linker: str, evidence=None,built_targets=()) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    stamp = {
        "fingerprint_sha256": cache_report.fingerprint_sha256,
        "cache_mode": cache_report.cache_mode,
        "sdk_revision":cache_report.sdk_revision,
        "generator": generator,
        "linker": linker,
        "extra_defines": sorted(_managed_defines(cache_report.extra_flags)),
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "configure_evidence":evidence,
        "built_targets":sorted(set(built_targets)),
    }
    _write_json_atomic(build_dir / CACHE_STAMP_FILENAME, stamp)


def append_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    fd=os.open(ledger_path,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NONBLOCK|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    with os.fdopen(fd,"a",encoding="utf-8") as fh:
        if not stat.S_ISREG(os.fstat(fd).st_mode):raise ValueError("build ledger must be regular")
        fcntl.flock(fd,fcntl.LOCK_EX)
        fh.write(json.dumps(entry,sort_keys=True)+"\n")
        fh.flush()


def format_summary(entry: dict[str, Any], ledger_path: Path | None) -> str:
    mode_tag = "WARM" if entry["warm_build"] else "COLD"
    if entry.get("clean_check"):
        mode_tag = "CLEAN-CHECK"
    if entry.get("dry_run"):
        mode_tag = f"{mode_tag}/DRY-RUN"

    delta = entry.get("ccache_delta")
    if isinstance(delta, dict) and delta.get("hit_rate_pct") is not None:
        hit_rate_str = f"{delta['hit_rate_pct']:.1f}% (+{delta['hits_delta']}h/{delta['misses_delta']}m)"
    else:
        hit_rate_str = "n/a"

    recompiled = entry.get("object_files_recompiled", 0)
    peak_rss = entry.get("host_peak_rss_mib", 0.0)
    swap_delta = entry.get("swap_delta_kb")
    swap_str = f"{swap_delta}kB" if swap_delta is not None else "n/a"

    lines = [
        f"[RX7800XT-FAST-BUILD] status={entry['status']} mode={mode_tag} commit={entry['git_commit']}",
        f"  toolchain : generator={entry['generator']} linker={entry['linker']} cache={entry['cache_mode']} key={entry['cache_key_sha256'][:12]}",
        f"  targets   : {', '.join(entry['targets']) if entry['targets'] else '<all>'}",
        f"  timings   : precheck={entry['precheck_s']:.3f}s configure={entry['configure_s']:.3f}s build={entry['build_s']:.3f}s total={entry['total_s']:.3f}s",
        f"  telemetry : recompiled={recompiled} ccache_hit_rate={hit_rate_str} peak_rss_mib={peak_rss:.2f} swap_delta={swap_str}",
    ]
    if ledger_path is not None:
        lines.append(f"  ledger    : {ledger_path}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rx7800xt_build_loop_timer.py",
        description="RX 7800 XT (gfx1101, ROCm 10.2) fast incremental build loop & timing ledger.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to Strata repository root.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help=f"Persistent build directory (default: <repo>/{DEFAULT_BUILD_DIR_NAME}).",
    )
    parser.add_argument(
        "--rocm-path",
        default=os.environ.get("ROCM_PATH", "/opt/rocm"),
        help="ROCm installation root (default: $ROCM_PATH or /opt/rocm).",
    )
    parser.add_argument(
        "--gpu-targets",
        default=DEFAULT_GPU_TARGETS,
        help=f"HIP/AMDGPU target architectures (default: {DEFAULT_GPU_TARGETS}).",
    )
    parser.add_argument(
        "--build-type",
        default=DEFAULT_BUILD_TYPE,
        choices=("Release", "RelWithDebInfo", "Debug"),
        help=f"CMake build type (default: {DEFAULT_BUILD_TYPE}).",
    )
    parser.add_argument(
        "--target",
        dest="targets",
        action="append",
        default=[],
        help="Repeatable CMake build target (default: strata). Pass --all-targets to build all.",
    )
    parser.add_argument(
        "--all-targets",
        action="store_true",
        help="Build all default CMake targets instead of target-scoped rebuilds.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 8,
        help="Parallel build jobs (default: nproc).",
    )
    parser.add_argument(
        "--generator",
        default=None,
        help="Override CMake generator (default: auto-detect Ninja -> Unix Makefiles).",
    )
    parser.add_argument(
        "--linker",
        default=None,
        choices=("mold", "lld", "default"),
        help="Override linker selection (default: auto-detect mold -> lld -> default).",
    )
    parser.add_argument(
        "--launcher",
        default=None,
        choices=("ccache", "sccache"),
        help="Prefer a specific compiler cache launcher.",
    )
    parser.add_argument(
        "--no-ccache",
        action="store_true",
        help="Disable compiler caching (ccache/sccache).",
    )
    parser.add_argument(
        "--verify-cache-key",
        action="store_true",
        help="Compute and print the ROCm/HIP cache-key verification report and exit.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove the build directory before configuring.",
    )
    parser.add_argument(
        "--clean-check",
        action="store_true",
        help="Run a clean-build verification in an isolated <build-dir>-clean-check directory.",
    )
    parser.add_argument(
        "--reconfigure",
        action="store_true",
        help="Force CMake reconfigure even when CMakeCache.txt and cache key match.",
    )
    parser.add_argument(
        "--precheck",
        action="store_true",
        help="Run fast host-only CTest (Nemochonk) and Lean 4 proof check before GPU build.",
    )
    parser.add_argument(
        "--precheck-dir",
        type=Path,
        default=None,
        help="Host precheck build directory (default: <build-dir>-host-precheck).",
    )
    parser.add_argument(
        "--znver5",
        action="store_true",
        help="Enable Zen 5 host tuning (STRATA_HOST_ZEN5=ON).",
    )
    parser.add_argument(
        "--no-fast-hip-build",
        action="store_true",
        help="Disable STRATA_HIP_FAST_BUILD=ON (use for release-mode comparisons).",
    )
    parser.add_argument(
        "--build-tests",
        action="store_true",
        help="Enable STRATA_BUILD_TESTS=ON (needed for targets like hip_pf_cover_test).",
    )
    parser.add_argument(
        "--cmake-arg",
        dest="extra_cmake_args",
        action="append",
        default=[],
        help="Extra -D... argument passed verbatim to CMake configure (repeatable).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help=f"Path to JSONL timing ledger (default: <build-dir>/{DEFAULT_LEDGER_FILENAME}).",
    )
    parser.add_argument(
        "--no-ledger",
        action="store_true",
        help="Do not append a record to the JSONL timing ledger.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands and write dry-run timing entry without running compilers.",
    )
    parser.add_argument(
        "--hipcc-version-override",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def fast_config_evidence(build,source,which,env,*,snap=None):
    snap=cache_snapshot(build,source) if snap is None else snap
    if snap is None:return None
    inputs=configure_inputs(build,source)
    if inputs is None:return None
    return dict(cache_sha256=snap["cache_sha256"],inputs=inputs,toolchain=snap["toolchain"],
                generator_tools=generator_stamps(snap["values"],which("cmake")),
                config_env={k:env.get(k) for k in CONFIG_ENV},
                initial_env={k:env.get(k) for k in INITIAL_ENV},
                targets=sorted(generated_targets(build)))


def run_build_loop(args,*,which=shutil.which,run_cmd=subprocess.run,meminfo_path=Path("/proc/meminfo"),
                   vmstat_path=Path("/proc/vmstat")):
    repo=args.repo_root.resolve()
    base=args.build_dir.resolve() if args.build_dir else repo/DEFAULT_BUILD_DIR_NAME
    build=Path(f"{base}-clean-check") if args.clean_check else base
    kw=dict(which=which,run_cmd=run_cmd,meminfo_path=meminfo_path,vmstat_path=vmstat_path)
    if args.dry_run or args.verify_cache_key:
        return _run_build_loop(args,**kw)
    if args.clean or args.clean_check:
        original=args.build_dir if args.clean and args.build_dir and not args.clean_check else build
        if validate_clean_target(original,repo) is not None:
            return _run_build_loop(args,**kw)
    elif build==repo or build in repo.parents or build==repo/"engine":
        raise ValueError("refusing in-source or repository ancestor build directory")
    with ExitStack() as stack:
        dirs=[build]
        if args.precheck:
            pre=args.precheck_dir.resolve() if args.precheck_dir else Path(f"{base}-host-precheck")
            if pre.resolve()==build.resolve():raise ValueError("host precheck and GPU build directories must differ")
            if pre.resolve()==repo or pre.resolve() in repo.parents or pre.resolve()==repo/"engine":
                raise ValueError("host precheck must use an out-of-source directory")
            dirs.append(pre)
        for directory in sorted(dirs):stack.enter_context(build_guard(directory))
        return _run_build_loop(args,**kw)


def _run_build_loop(
    args: argparse.Namespace,
    *,
    which: WhichFn = shutil.which,
    run_cmd: RunFn = subprocess.run,
    meminfo_path: Path = Path("/proc/meminfo"),
    vmstat_path: Path = Path("/proc/vmstat"),
) -> tuple[int, dict[str, Any]]:
    build_started_epoch = time.time()
    t_total_start = time.monotonic()
    repo_root = args.repo_root.resolve()
    base_build_dir = (
        args.build_dir.resolve() if args.build_dir else (repo_root / DEFAULT_BUILD_DIR_NAME)
    )
    active_build_dir = (
        Path(f"{base_build_dir}-clean-check") if args.clean_check else base_build_dir
    )
    precheck_dir = (
        args.precheck_dir.resolve()
        if args.precheck_dir
        else Path(f"{base_build_dir}-host-precheck")
    )
    ledger_path = (
        None
        if args.no_ledger
        else (args.ledger.resolve() if args.ledger else (base_build_dir / DEFAULT_LEDGER_FILENAME))
    )

    source=(repo_root/"engine").resolve()
    do_clean=bool(args.clean or args.clean_check)
    initial_snap=cache_snapshot(active_build_dir,source) if not do_clean else None
    configured_generator=initial_snap["values"].get("CMAKE_GENERATOR") if initial_snap else None
    if configured_generator and args.generator and configured_generator!=args.generator:
        raise ValueError("configured generator differs; use another build directory or explicit --clean")
    generator = configured_generator or detect_generator(which=which, requested=args.generator)
    linker_name, linker_flag = detect_fast_linker(
        which=which, rocm_path=args.rocm_path, requested=args.linker
    )

    targets: list[str]
    if args.all_targets:
        targets = []
    elif args.targets:
        targets = list(dict.fromkeys(args.targets))
    else:
        targets = list(DEFAULT_TARGETS)

    fast_hip_build = not args.no_fast_hip_build
    build_tests = args.build_tests or any("test" in t.lower() for t in targets)

    if args.jobs < 1:
        raise ValueError(f"--jobs must be >= 1 (got {args.jobs})")
    if any(not re.fullmatch(r"[A-Za-z0-9_.+-]+",t) or t.startswith("-") for t in targets):
        raise ValueError("explicit CMake target names required")

    validate_extra_defines(args.extra_cmake_args)
    extra_flags_for_key = list(args.extra_cmake_args)
    extra_flags_for_key.append(f"FAST_HIP_BUILD={int(fast_hip_build)}")
    extra_flags_for_key.append(f"ZNVER5={int(args.znver5)}")
    extra_flags_for_key.append(f"BUILD_TESTS={int(build_tests)}")
    extra_flags_for_key.append(f"LINKER={linker_name}")

    cache_report = compute_and_verify_cache_key(
        rocm_path=args.rocm_path,
        gpu_targets=args.gpu_targets,
        build_type=args.build_type,
        extra_flags=extra_flags_for_key,
        disable_cache=args.no_ccache,
        preferred_launcher=args.launcher,
        hipcc_version_override=args.hipcc_version_override,
        which=which,
        run_cmd=run_cmd,
        strict_local=(not args.dry_run and run_cmd is subprocess.run),
    )

    if args.verify_cache_key:
        print(json.dumps(cache_report.to_dict(), indent=2, sort_keys=True))
        return (0 if cache_report.verified else 1), cache_report.to_dict()

    git_commit = get_git_commit(repo_root, run_cmd=run_cmd)
    existing_cache = (active_build_dir / "CMakeCache.txt").is_file()
    existing_stamp = read_cache_stamp(active_build_dir)
    env = sanitized_build_env(cache_report)
    query=active_build_dir/".cmake/api/v1/query/cmakeFiles-v1"
    query_ok=query.is_file() and not query.is_symlink()
    evidence=fast_config_evidence(active_build_dir,source,which,env,snap=initial_snap) if existing_cache and not do_clean and query_ok else None
    recorded=existing_stamp.get("configure_evidence") if existing_stamp else None
    if not do_clean and evidence and recorded:
        if not same_initial_env(recorded.get("initial_env"),evidence["initial_env"]) or any(
                evidence["toolchain"].get(k)!=v for k,v in recorded.get("toolchain",{}).items()):
            raise ValueError("compiler selection or executable changed; use a fresh build directory")
    if (not do_clean and existing_cache and existing_stamp and existing_stamp.get("sdk_revision")
            and existing_stamp["sdk_revision"]!=cache_report.sdk_revision):
        raise ValueError("ROCm compiler or device library revision changed; use a fresh build directory")
    stamp_matches = (
        existing_stamp is not None
        and existing_stamp.get("fingerprint_sha256") == cache_report.fingerprint_sha256
        and existing_stamp.get("generator") == generator
        and existing_stamp.get("linker") == linker_name
        and evidence is not None and evidence==recorded
        and set(targets)<=(set(evidence["targets"])|set(existing_stamp.get("built_targets",[])))
    )
    warm_build = bool(existing_cache and not do_clean)
    need_configure = bool(do_clean or args.reconfigure or not existing_cache or not stamp_matches)

    planned_commands: list[list[str]] = []

    precheck_s = 0.0
    configure_s = 0.0
    build_s = 0.0
    object_files_recompiled = 0
    status = "dry_run" if args.dry_run else "ok"
    lean_status = "disabled"

    swap_before_kb = None if args.dry_run else read_swap_used_kb(meminfo_path)
    swap_pages_before=None if args.dry_run else read_swap_pages(vmstat_path)
    if not args.dry_run and (swap_before_kb!=0 or swap_pages_before is None):
        status="swap_active_or_unobservable"
    def zero_swap_current():
        return (swap_pages_before is not None and read_swap_pages(vmstat_path)==swap_pages_before
                and read_swap_used_kb(meminfo_path)==0)
    ccache_stats_before = (
        None
        if (args.dry_run or not cache_report.verified)
        else collect_cache_stats(cache_report.launcher, cache_report.launcher_path, run_cmd=run_cmd)
    )

    if do_clean:
        target = args.build_dir if args.clean and args.build_dir and not args.clean_check else active_build_dir
        clean_err = validate_clean_target(target, repo_root)
        if clean_err is not None:
            print(f"[ERROR] {clean_err}", file=sys.stderr)
            status = "invalid_clean_target"

    if not args.dry_run and status=="ok":
        stale=active_build_dir/LAST_BUILD_META_FILENAME
        stale.unlink(missing_ok=True)

    # Phase 1: Optional host-side pre-gate (before GPU/board build time).
    if args.precheck and status in ("ok","dry_run"):
        pre_cmds, lean_status = build_precheck_commands(
            repo_root=repo_root,
            precheck_build_dir=precheck_dir,
            generator=generator,
            jobs=args.jobs,
            which=which,
        )
        planned_commands.extend(pre_cmds)
        if not args.dry_run:
            t0 = time.monotonic()
            for cmd in pre_cmds:
                proc = run_cmd(cmd, env=env, check=False)
                if proc.returncode != 0:
                    precheck_s = round(time.monotonic() - t0, 4)
                    status = "precheck_failed"
                    break
                if not zero_swap_current():
                    precheck_s=round(time.monotonic()-t0,4)
                    status="swap_activity_during_precheck"
                    break
            else:
                precheck_s = round(time.monotonic() - t0, 4)

    # Phase 2: Clean (if requested) + CMake configure (skipped on matching warm builds).
    if status in ("ok", "dry_run"):
        if do_clean:
            clean_err = validate_clean_target(active_build_dir, repo_root)
            if clean_err is not None:
                print(f"[ERROR] {clean_err}", file=sys.stderr)
                status = "invalid_clean_target"
            else:
                planned_commands.append(["rm", "-rf", str(active_build_dir)])
                if not args.dry_run and active_build_dir.exists():
                    shutil.rmtree(active_build_dir)

    if status in ("ok", "dry_run"):

        if need_configure:
            cfg_cmd = build_configure_command(
                repo_root=repo_root,
                build_dir=active_build_dir,
                generator=generator,
                linker_flag=linker_flag,
                cache_report=cache_report,
                rocm_path=args.rocm_path,
                gpu_targets=args.gpu_targets,
                build_type=args.build_type,
                fast_hip_build=fast_hip_build,
                znver5=args.znver5,
                build_tests=build_tests,
                extra_cmake_args=args.extra_cmake_args,
                previous_extra_defines=(existing_stamp["extra_defines"] if existing_stamp and
                                        isinstance(existing_stamp.get("extra_defines"), list) else ()),
            )
            planned_commands.append(cfg_cmd)
            if not args.dry_run:
                ensure_file_api_query(active_build_dir)
                t0 = time.monotonic()
                proc = run_cmd(cfg_cmd, env=env, check=False)
                configure_s = round(time.monotonic() - t0, 4)
                if proc.returncode != 0:
                    status = "configure_failed"
                else:
                    evidence=fast_config_evidence(active_build_dir,source,which,env)
                    if evidence is None:
                        status="configure_evidence_missing"
                    elif not zero_swap_current():
                        status="swap_activity_during_configure"

    # Phase 3: Target-scoped build (capturing output to count recompiled translation units).
    if status in ("ok", "dry_run"):
        bld_cmd = build_compile_command(
            build_dir=active_build_dir,
            jobs=args.jobs,
            targets=targets,
        )
        planned_commands.append(bld_cmd)
        if not args.dry_run:
            t0 = time.monotonic()
            if run_cmd is subprocess.run:
                build_rc, object_files_recompiled = stream_build_output(bld_cmd,env=env)
            else:
                # Keep the injectable runner interface for hardware-free tests.
                proc = run_cmd(bld_cmd,env=env,capture_output=True,text=True,encoding="utf-8",errors="replace",check=False)
                if proc.stdout: sys.stdout.write(proc.stdout)
                if proc.stderr: sys.stderr.write(proc.stderr)
                object_files_recompiled = count_recompiled_objects(f"{proc.stdout or ''}\n{proc.stderr or ''}")
                build_rc = proc.returncode
            build_s = round(time.monotonic() - t0, 4)
            if build_rc != 0:
                status = "build_failed"
            elif (evidence is None or fast_config_evidence(active_build_dir,source,which,env)!=evidence
                    or sdk_evidence(cache_report.rocm_path,os.environ.get("HIP_CLANG_PATH",""),which)[0]!=cache_report.sdk_revision):
                status="configuration_changed_during_build"
            else:
                prior_targets=(existing_stamp.get("built_targets",[]) if stamp_matches else [])
                write_cache_stamp(active_build_dir,cache_report,generator,linker_name,evidence,[*prior_targets,*targets])

    ccache_stats_after = (
        None
        if (args.dry_run or not cache_report.verified)
        else collect_cache_stats(cache_report.launcher, cache_report.launcher_path, run_cmd=run_cmd)
    )
    ccache_delta = compute_ccache_delta(ccache_stats_before, ccache_stats_after)

    swap_after_kb = None if args.dry_run else read_swap_used_kb(meminfo_path)
    swap_pages_after=None if args.dry_run else read_swap_pages(vmstat_path)
    swap_page_deltas=({k:swap_pages_after[k]-v for k,v in swap_pages_before.items()}
                       if swap_pages_before is not None and swap_pages_after is not None else None)
    swap_boundary_ok=(swap_before_kb==swap_after_kb==0 and swap_page_deltas=={"pswpin":0,"pswpout":0})
    if status=="ok" and not swap_boundary_ok:status="swap_activity_during_build"
    swap_delta_kb = (
        (swap_after_kb - swap_before_kb)
        if (swap_before_kb is not None and swap_after_kb is not None)
        else None
    )
    host_peak_rss_mib = get_children_peak_rss_mib()
    target_artifacts={} if args.dry_run else collect_target_binary_artifacts(active_build_dir,targets)
    target_binary_sizes_bytes={k:v["identity"][2] for k,v in target_artifacts.items()}

    build_finished_epoch = time.time()
    total_s = round(time.monotonic() - t_total_start, 4)

    last_build_meta_path: str | None = None
    if status == "ok" and not args.dry_run:
        meta_path = write_last_build_meta(
            active_build_dir,
            build_started_epoch=build_started_epoch,
            build_finished_epoch=build_finished_epoch,
            git_commit=git_commit,
            targets=targets,
            total_s=total_s,
            warm_build=warm_build,
            object_files_recompiled=object_files_recompiled,
            target_binary_sizes_bytes=target_binary_sizes_bytes,
            target_binary_artifacts=target_artifacts,
        )
        last_build_meta_path = str(meta_path)
    elif not args.dry_run and status not in ("ok", "invalid_clean_target"):
        # Remove any stale handoff metadata so downstream board runners never consume
        # timestamps from an older successful build after a failed build.
        stale_meta = active_build_dir / LAST_BUILD_META_FILENAME
        try:
            if stale_meta.is_file():
                stale_meta.unlink()
        except OSError:
            pass

    entry: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dry_run": bool(args.dry_run),
        "warm_build": warm_build,
        "clean_check": bool(args.clean_check),
        "build_dir": str(active_build_dir),
        "generator": generator,
        "linker": linker_name,
        "cache_mode": cache_report.cache_mode,
        "cache_key_sha256": cache_report.fingerprint_sha256,
        "cache_key_verified": cache_report.verified,
        "cache_key_reason": cache_report.reason,
        "lean_precheck": lean_status,
        "targets": targets,
        "precheck_s": precheck_s,
        "configure_s": configure_s,
        "build_s": build_s,
        "total_s": total_s,
        "object_files_recompiled": object_files_recompiled,
        "target_binary_sizes_bytes": target_binary_sizes_bytes,
        "target_binary_artifacts":target_artifacts,
        "host_peak_rss_mib": host_peak_rss_mib,
        "swap_delta_kb": swap_delta_kb,
        "swap_page_deltas":swap_page_deltas,
        "swap_boundary_ok":None if args.dry_run else swap_boundary_ok,
        "ccache_stats_before": ccache_stats_before,
        "ccache_stats_after": ccache_stats_after,
        "ccache_delta": ccache_delta,
        "last_build_meta": last_build_meta_path,
        "status": status,
        "commands": planned_commands,
    }

    if ledger_path is not None and status != "invalid_clean_target":
        append_ledger_entry(ledger_path, entry)

    if args.dry_run:
        for cmd in planned_commands:
            print("[DRY-RUN]", shlex.join(cmd))
    print(format_summary(entry, ledger_path))

    rc = 0 if status in ("ok", "dry_run") else 1
    return rc, entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    rc, _ = run_build_loop(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
