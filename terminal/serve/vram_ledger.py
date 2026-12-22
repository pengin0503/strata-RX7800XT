# SPDX-FileCopyrightText: 2026 MistVVK and the Strata / XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""terminal/serve/vram_ledger.py - cross-process VRAM ledger with RX 7800 XT Dual-OS presets.

Tracks VRAM held or reserved by GPU engines across independent processes on the same GPU
using a per-user private directory and short advisory file locks.

Includes RX 7800 XT 16 GiB Dual-OS VRAM ceiling presets (512 MiB hard safety margin):
- ``ubuntu_2404_display`` (``linux-display``): 15360 MiB cap / 14848 MiB usable ceiling
- ``ubuntu_2404_headless`` (``linux-headless``): 15872 MiB cap / 15360 MiB usable ceiling
- ``windows_11_wddm`` (``win11-wddm``): 14848 MiB cap / 14336 MiB usable ceiling

Enforces zero forbidden flags on resolved environments:
- ``STRATA_HC_Q8=0``
- ``STRATA_KV_FP8=0``
- ``STRATA_DRIVE_TEMP`` unset
"""
from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time

try:
    from strata_control.atomic import replace as _atomic_replace
except ImportError:
    _atomic_replace = os.replace
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

RESERVED, ALLOCATED, RELEASING = "reserved", "allocated", "releasing"

# Settling window after a release before trusting a new base free-memory reading.
SETTLE_S = 10.0

# RX 7800 XT Dual-OS VRAM ceiling presets (safe_cap_mib / usable_ceiling_mib with 512 MiB margin).
RX7800XT_VRAM_SAFETY_MARGIN_MIB: int = 512


@dataclass(frozen=True)
class VramCeilingPreset:
    """Dual-OS RX 7800 XT VRAM cap and usable ceiling after safety margin."""

    profile: str
    alias: str
    safe_cap_mib: int
    usable_ceiling_mib: int
    margin_mib: int = RX7800XT_VRAM_SAFETY_MARGIN_MIB


RX7800XT_VRAM_PRESETS: dict[str, VramCeilingPreset] = {
    "ubuntu_2404_display": VramCeilingPreset(
        profile="ubuntu_2404_display",
        alias="linux-display",
        safe_cap_mib=15360,
        usable_ceiling_mib=14848,
        margin_mib=RX7800XT_VRAM_SAFETY_MARGIN_MIB,
    ),
    "ubuntu_2404_headless": VramCeilingPreset(
        profile="ubuntu_2404_headless",
        alias="linux-headless",
        safe_cap_mib=15872,
        usable_ceiling_mib=15360,
        margin_mib=RX7800XT_VRAM_SAFETY_MARGIN_MIB,
    ),
    "windows_11_wddm": VramCeilingPreset(
        profile="windows_11_wddm",
        alias="win11-wddm",
        safe_cap_mib=14848,
        usable_ceiling_mib=14336,
        margin_mib=RX7800XT_VRAM_SAFETY_MARGIN_MIB,
    ),
}

RX7800XT_PROFILE_ALIASES: dict[str, str] = {
    "linux-display": "ubuntu_2404_display",
    "linux-headless": "ubuntu_2404_headless",
    "win11-wddm": "windows_11_wddm",
    "ubuntu_2404_display": "ubuntu_2404_display",
    "ubuntu_2404_headless": "ubuntu_2404_headless",
    "windows_11_wddm": "windows_11_wddm",
}

# Optional NVIDIA RTX 3060 (12 GiB CUDA sm_86) presets for heterogeneous multi-GPU setups.
RTX3060_VRAM_SAFETY_MARGIN_MIB: int = 512

RTX3060_VRAM_PRESETS: dict[str, VramCeilingPreset] = {
    "ubuntu_2404_display": VramCeilingPreset(
        profile="ubuntu_2404_display",
        alias="linux-display",
        safe_cap_mib=11776,
        usable_ceiling_mib=11264,
        margin_mib=RTX3060_VRAM_SAFETY_MARGIN_MIB,
    ),
    "ubuntu_2404_headless": VramCeilingPreset(
        profile="ubuntu_2404_headless",
        alias="linux-headless",
        safe_cap_mib=12032,
        usable_ceiling_mib=11520,
        margin_mib=RTX3060_VRAM_SAFETY_MARGIN_MIB,
    ),
    "windows_11_wddm": VramCeilingPreset(
        profile="windows_11_wddm",
        alias="win11-wddm",
        safe_cap_mib=11264,
        usable_ceiling_mib=10752,
        margin_mib=RTX3060_VRAM_SAFETY_MARGIN_MIB,
    ),
}

FORBIDDEN_ENV_DEFAULTS: dict[str, str] = {
    "STRATA_HC_Q8": "0",
    "STRATA_KV_FP8": "0",
}
FORBIDDEN_UNSET_ENV: tuple[str, ...] = ("STRATA_DRIVE_TEMP",)

_WIN = os.name == "nt"
if _WIN:
    import msvcrt as _msvcrt
    _fcntl = None
else:
    import fcntl as _fcntl
    _msvcrt = None
_NON_WORD_RE = re.compile(r"\W")
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]")
_DRM_UNIT_MULT: dict[str, int] = {"B": 1, "KiB": 1024, "MiB": 1048576, "GiB": 1073741824}
_DRM_UNIT_MULT_BYTES: dict[bytes, int] = {b"B": 1, b"KiB": 1024, b"MiB": 1048576, b"GiB": 1073741824}
_DRM_DRIVERS: frozenset[bytes] = frozenset((b"xe", b"amdgpu"))


def _finite_float(val, default: float | None = None) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return default


def normalize_rx7800xt_profile(os_profile: str) -> str:
    """Normalize an OS profile name or alias to a canonical RX 7800 XT preset key.

    Unknown profiles fail safe to the strictest preset (``windows_11_wddm``).
    """
    return RX7800XT_PROFILE_ALIASES.get((os_profile or "").strip(), "windows_11_wddm")


def get_rx7800xt_preset(os_profile: str = "ubuntu_2404_display") -> VramCeilingPreset:
    """Return the RX 7800 XT Dual-OS VRAM ceiling preset for ``os_profile``."""
    return RX7800XT_VRAM_PRESETS[normalize_rx7800xt_profile(os_profile)]


def get_rtx3060_preset(os_profile: str = "ubuntu_2404_display") -> VramCeilingPreset:
    """Return the RTX 3060 (12 GiB) Dual-OS VRAM ceiling preset for ``os_profile``."""
    return RTX3060_VRAM_PRESETS[normalize_rx7800xt_profile(os_profile)]


def sanitize_rx7800xt_env(
    env: Mapping[str, str] | None = None,
    os_profile: str = "ubuntu_2404_display",
) -> dict[str, str]:
    """Return a sanitized environment dict with RX 7800 XT VRAM caps and zero forbidden flags."""
    preset = get_rx7800xt_preset(os_profile)
    out = dict(env) if env is not None else {}
    for key in FORBIDDEN_UNSET_ENV:
        out.pop(key, None)
    for key, val in FORBIDDEN_ENV_DEFAULTS.items():
        out[key] = val
    existing_cap = _finite_float(out.get("STRATA_HIP_SAFE_CAP_MIB"))
    if existing_cap is not None and 0 < int(existing_cap) < preset.safe_cap_mib:
        out["STRATA_HIP_SAFE_CAP_MIB"] = str(int(existing_cap))
    else:
        out["STRATA_HIP_SAFE_CAP_MIB"] = str(preset.safe_cap_mib)
    out["STRATA_VRAM_CEILING_MIB"] = str(preset.usable_ceiling_mib)
    return out


def assert_no_forbidden_flags(env: Mapping[str, str]) -> None:
    """Validate that ``env`` satisfies all RX 7800 XT safety & 0-SSD invariants."""
    for key, expected in FORBIDDEN_ENV_DEFAULTS.items():
        actual = env.get(key)
        if actual != expected:
            raise ValueError(f"Forbidden flag invariant violated: {key}={actual!r} (expected {expected!r})")
    for key in FORBIDDEN_UNSET_ENV:
        if key in env:
            detail = f" (got {env[key]!r})" if env[key] != "" else ""
            raise ValueError(f"Forbidden flag invariant violated: {key} must be unset{detail}")


# ------------------------------------------------------------------ advisory file locks (POSIX & Windows)
def _lock_acquire(f, blocking: bool = False) -> None:
    if os.name == "nt":
        msvcrt = _msvcrt
        if msvcrt is None:
            import msvcrt

        locking = getattr(msvcrt, "locking")
        lk_nblck = getattr(msvcrt, "LK_NBLCK")
        fd = f.fileno()
        while True:
            f.seek(0)
            try:
                locking(fd, lk_nblck, 1)
                return
            except OSError as exc:
                is_contention = (
                    exc.errno in (errno.EACCES, errno.EDEADLK, errno.EAGAIN)
                    or getattr(exc, "winerror", None) == 33
                )
                if not blocking or not is_contention:
                    raise
                time.sleep(0.01)
    else:
        fcntl = _fcntl
        if fcntl is None:
            import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _lock_release(f) -> None:
    if os.name == "nt":
        msvcrt = _msvcrt
        if msvcrt is None:
            import msvcrt

        f.seek(0)
        getattr(msvcrt, "locking")(f.fileno(), getattr(msvcrt, "LK_UNLCK"), 1)
    else:
        fcntl = _fcntl
        if fcntl is None:
            import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------ private per-user folder
def private_user() -> str:
    """User identifier embedded in the private ledger directory name."""
    return str(os.getuid()) if hasattr(os, "getuid") else _NON_WORD_RE.sub("", os.environ.get("USERNAME", "user"))


def _win_account() -> str:
    name = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    return f"{domain}\\{name}" if name and domain else name


def _win_grant(path: Path) -> bool:
    who = _win_account()
    if not who:
        return False
    try:
        got = subprocess.run(
            ["icacls", str(path), "/grant:r", f"{who}:(OI)(CI)F"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return got.returncode == 0


def _dir_writable(path: Path) -> bool:
    probe = path / f".probe-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(probe)
        return False


def _private_base() -> Path:
    if not _WIN:
        return Path(tempfile.gettempdir())
    local = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    root = (Path(local) if local else Path.home() / "AppData" / "Local") / "Strata" / "state"
    for p in (root.parent, root):
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
            _win_grant(p)
    return root


def private_folder(name: str, base: str | None = None) -> Path:
    """Create and verify a user-private folder ``strata-<name>-<user>``."""
    root = Path(base or _private_base()) / f"strata-{name}-{private_user()}"
    made = not root.exists()
    root.mkdir(mode=0o700, exist_ok=True)
    if _WIN:
        if made:
            _win_grant(root)
        if not _dir_writable(root) and not (_win_grant(root) and _dir_writable(root)):
            if base is not None:
                raise PermissionError(f"{root} is not a folder this user can write")
            temp = Path(tempfile.gettempdir()) / root.name
            fresh = not temp.exists()
            temp.mkdir(mode=0o700, exist_ok=True)
            if fresh:
                _win_grant(temp)
            if not _dir_writable(temp):
                raise PermissionError(f"{root} is not a folder this user can write, and neither is {temp}")
            root = temp
    own = root.lstat()
    if not stat.S_ISDIR(own.st_mode) or (hasattr(os, "getuid") and own.st_uid != os.getuid()):
        raise PermissionError(f"{root} is not this user's directory")
    if not _WIN and (own.st_mode & 0o077):
        raise PermissionError(f"{root} has unsafe permissions ({oct(own.st_mode & 0o777)})")
    return root


# ------------------------------------------------------------------ margin & process helpers
def device_margin_mib(total_mib: int) -> int:
    """The margin the ledger keeps below a device's report, from its total memory."""
    return min(768, max(256, int(total_mib) // 32))


def _win_process_start(pid: int) -> float | None:
    if pid <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return None
        try:
            creation = wintypes.FILETIME()
            exit_t = wintypes.FILETIME()
            kernel_t = wintypes.FILETIME()
            user_t = wintypes.FILETIME()
            if not kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_t),
                ctypes.byref(kernel_t),
                ctypes.byref(user_t),
            ):
                return None
            if exit_t.dwHighDateTime or exit_t.dwLowDateTime:
                return None
            ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
            return float(ticks) / 1e7
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def process_start(pid: int) -> float | None:
    """When process ``pid`` started (stable per process), or None when no such process exists."""
    if pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                proc_stat = fh.read()
            return float(proc_stat.rsplit(b")", 1)[1].split()[19])  # field 22: clock ticks since boot
        except (OSError, IndexError, ValueError):
            return None
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except ImportError:
        if os.name == "nt":
            return _win_process_start(pid)
        return None
    except Exception:  # NoSuchProcess, AccessDenied
        return None


def drm_process_memory_mib(pid: int, pci: str, proc: Path = Path("/proc")) -> int | None:
    """The process's DRM VRAM on one PCI device, with each DRM client counted once."""
    if not pci:
        return None
    fdinfo_dir = proc / str(pid) / "fdinfo"
    try:
        scanner = os.scandir(fdinfo_dir)
    except OSError:
        return None
    pci_lower = pci.lower().encode("ascii", errors="replace")
    clients: dict[bytes, int] = {}
    with scanner:
        for entry in scanner:
            try:
                with open(entry.path, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            # Fast-skip >95% of non-DRM file descriptors without line splitting.
            if b"drm-pdev:" not in raw:
                continue
            driver = device = client = b""
            xe = amd = 0
            found_xe = found_amd = False
            for line in raw.splitlines():
                if not line.startswith(b"drm-"):
                    continue
                key, sep, value = line.partition(b":")
                if not sep:
                    continue
                fields = value.split()
                if not fields:
                    continue
                if key == b"drm-driver":
                    driver = fields[0]
                elif key == b"drm-pdev":
                    device = fields[0]
                elif key == b"drm-client-id":
                    client = fields[0]
                elif key.startswith(b"drm-total-vram") or key == b"drm-memory-vram":
                    nfields = len(fields)
                    if nfields > 2:
                        continue
                    if nfields == 2:
                        mult = _DRM_UNIT_MULT_BYTES.get(fields[1])
                        if mult is None:
                            continue
                    else:
                        mult = 1
                    try:
                        value_bytes = int(fields[0]) * mult
                    except ValueError:
                        continue
                    if value_bytes < 0:
                        continue
                    if key.startswith(b"drm-total-vram"):
                        xe += value_bytes
                        found_xe = True
                    else:
                        amd += value_bytes
                        found_amd = True
            if (
                device.lower() != pci_lower
                or driver not in _DRM_DRIVERS
                or (driver == b"xe" and not found_xe)
                or (driver == b"amdgpu" and not found_amd)
            ):
                continue
            name = client or os.fsencode(entry.name)
            val = xe if driver == b"xe" else amd
            prev = clients.get(name, 0)
            if val > prev:
                clients[name] = val
    return sum(clients.values()) >> 20 if clients else None


def process_memory_mib(pid: int, pci: str, source: str | None) -> tuple[int, str] | None:
    """Read a process's VRAM on this card now, or None when unavailable."""
    if not sys.platform.startswith("linux"):
        return None
    if source in (None, "fdinfo"):
        used = drm_process_memory_mib(pid, pci)
        if used is not None:
            return used, "fdinfo"
    if source in (None, "nvml"):
        try:
            from serve import telemetry
        except ImportError:
            try:
                from terminal.serve import telemetry  # type: ignore[no-redef]
            except ImportError:
                telemetry = None
        nvml_fn = getattr(telemetry, "nvml_process_memory_mib", None) if telemetry is not None else None
        if callable(nvml_fn):
            used = nvml_fn(pid, pci)
            if used is not None:
                return int(used), "nvml"
    return None


class Ledger:
    """Cross-process VRAM reservation and accounting ledger for a single GPU."""

    def __init__(
        self,
        key: str,
        margin_mib: int | None = None,
        settle_s: float = SETTLE_S,
        folder: str | None = None,
        total_mib: int = 0,
        engine_total: bool = False,
        cap_mib: int | None = None,
    ):
        root = private_folder("vram", folder)
        base = root / _SAFE_KEY_RE.sub("_", key)
        self.path, self.lock_path = Path(str(base) + ".json"), Path(str(base) + ".lock")
        clean_margin = _finite_float(margin_mib)
        self.margin_mib = max(0, int(clean_margin)) if clean_margin is not None else None
        self.total_mib = max(0, int(total_mib)) if (isinstance(total_mib, (int, float)) and not isinstance(total_mib, bool) and math.isfinite(total_mib)) else 0
        self.engine_total = engine_total
        clean_settle = _finite_float(settle_s)
        self.settle_s = max(0.0, clean_settle) if clean_settle is not None else SETTLE_S
        self.cap_mib = (
            max(0, int(cap_mib))
            if (cap_mib is not None and isinstance(cap_mib, (int, float)) and not isinstance(cap_mib, bool) and math.isfinite(cap_mib))
            else None
        )

    @classmethod
    def for_rx7800xt(
        cls,
        key: str,
        os_profile: str = "ubuntu_2404_display",
        *,
        settle_s: float = SETTLE_S,
        folder: str | None = None,
    ) -> Ledger:
        """Create a ``Ledger`` bound to an RX 7800 XT Dual-OS VRAM ceiling preset."""
        preset = get_rx7800xt_preset(os_profile)
        return cls(
            key=key,
            margin_mib=preset.margin_mib,
            settle_s=settle_s,
            folder=folder,
            total_mib=preset.safe_cap_mib,
            engine_total=True,
            cap_mib=preset.safe_cap_mib,
        )

    @classmethod
    def for_rtx3060(
        cls,
        key: str,
        os_profile: str = "ubuntu_2404_display",
        *,
        settle_s: float = SETTLE_S,
        folder: str | None = None,
    ) -> Ledger:
        """Create a ``Ledger`` bound to an RTX 3060 (12 GiB) Dual-OS VRAM ceiling preset."""
        preset = get_rtx3060_preset(os_profile)
        return cls(
            key=key,
            margin_mib=preset.margin_mib,
            settle_s=settle_s,
            folder=folder,
            total_mib=preset.safe_cap_mib,
            engine_total=True,
            cap_mib=preset.safe_cap_mib,
        )

    # ---------------------------------------------------------------- the file, under the short lock
    @staticmethod
    def _owned(fd: int) -> bool:
        st = os.fstat(fd)
        return stat.S_ISREG(st.st_mode) and (not hasattr(os, "getuid") or st.st_uid == os.getuid())

    @contextlib.contextmanager
    def _locked(self, *, write_on_clean: bool = True):
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if not self._owned(fd):
                raise PermissionError(f"{self.lock_path} is not this user's file")
            f = os.fdopen(fd, "a+b")  # fdopen owns fd from here; no double close on error paths above
        except BaseException:
            os.close(fd)
            raise
        try:
            _lock_acquire(f, blocking=True)
            state = self._read()
            dirty = False
            # Telemetry may lead the first engine; engine_total replaces telemetry and stays authoritative.
            if self.total_mib > 0 and (self.engine_total or state.get("total_source") != "engine"):
                new_source = "engine" if self.engine_total else "telemetry"
                if state.get("total_mib") != self.total_mib or state.get("total_source") != new_source:
                    state["total_mib"] = self.total_mib
                    state["total_source"] = new_source
                    dirty = True
            self._tx_dirty = dirty
            yield state
            if write_on_clean or self._tx_dirty:
                self._write(state)
        finally:
            with contextlib.suppress(OSError):
                _lock_release(f)
            f.close()

    def _read(self) -> dict:
        empty: dict = {"entries": [], "base_mib": None, "last_removed": 0.0}
        try:
            st = self.path.lstat()
            if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
                return empty
            got = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(got, dict) and isinstance(got.get("entries"), list):
                return got
        except (OSError, ValueError):
            pass
        return empty

    def _write(self, state: dict) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
        try:
            with f:
                f.write(json.dumps(state, allow_nan=False, separators=(",", ":")))
                f.flush()
                os.fsync(f.fileno())
            _atomic_replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    @staticmethod
    def _alive(e: dict, start_cache: dict[int, float | None] | None = None) -> bool:
        if not isinstance(e, dict):
            return False
        try:
            pid = int(e.get("pid", -1))
            recorded = float(e.get("start", -1.0))
        except (TypeError, ValueError):
            return False
        if not math.isfinite(recorded):
            return False
        if start_cache is not None:
            if pid in start_cache:
                start = start_cache[pid]
            else:
                start = process_start(pid)
                start_cache[pid] = start
        else:
            start = process_start(pid)
        return start is not None and math.isfinite(start) and abs(start - recorded) < 1e-3

    def _drop(self, state: dict, gone: list, now: float) -> None:
        if gone:
            state["last_removed"] = now
            self._tx_dirty = True
        for e in gone:
            if int(e.get("base", 0)) > 0 and state.get("base_mib") is not None:
                if e.get("whole"):
                    state["base_mib"] = int(state["base_mib"]) + int(e["base"])
                else:
                    state["base_mib"] = None
                    state["base_ready"] = now + self.settle_s

    def _purge(self, state: dict, now: float) -> None:
        entries = state["entries"]
        if not entries:
            return
        kept: list[dict] = []
        gone: list[dict] = []
        start_cache: dict[int, float | None] = {}
        alive_fn = self._alive
        for e in entries:
            (kept if alive_fn(e, start_cache) else gone).append(e)
        if gone:
            self._drop(state, gone, now)
            state["entries"] = kept
            self._tx_dirty = True

    def _effective_free(self, device_free_mib: int | None) -> int | None:
        clean = _finite_float(device_free_mib)
        if clean is None:
            return None
        val = max(0, int(clean))
        if self.cap_mib is not None:
            val = min(val, self.cap_mib)
        return val

    def _room(self, state: dict, device_free_mib: int | None, now: float) -> int | None:
        entries = state["entries"]
        eff_free = self._effective_free(device_free_mib)
        ready = now >= float(state.get("base_ready", 0.0))
        prev_base = state.get("base_mib")
        reset_base = False
        if eff_free is not None and ready:
            if prev_base is None:
                reset_base = True
            elif now - float(state.get("last_removed", 0.0)) >= self.settle_s:
                settle_s = self.settle_s
                reset_base = True
                for e in entries:
                    if not (e.get("exact") and e["state"] == ALLOCATED and now - float(e.get("time", 0.0)) >= settle_s):
                        reset_base = False
                        break
        reserved = 0
        held = 0
        if reset_base:
            if prev_base != eff_free:
                self._tx_dirty = True
            state["base_mib"] = eff_free
            for e in entries:
                mib_val = int(e["mib"])
                e_state = e["state"]
                new_base = mib_val if e.get("exact") and e_state == ALLOCATED else 0
                if e.get("base") != new_base:
                    e["base"] = new_base
                    self._tx_dirty = True
                if e_state == RESERVED:
                    reserved += mib_val
                held += mib_val - new_base
        else:
            for e in entries:
                mib_val = int(e["mib"])
                if e["state"] == RESERVED:
                    reserved += mib_val
                held += mib_val - int(e.get("base", 0))
        base = state.get("base_mib")
        margin = self.margin_mib if self.margin_mib is not None else device_margin_mib(state.get("total_mib") or 0)
        best: int | None = None
        if eff_free is not None:
            best = eff_free - reserved - margin
        if base is not None:
            base_val = int(base)
            if self.cap_mib is not None and base_val > self.cap_mib:
                base_val = self.cap_mib
            cand = base_val - held - margin
            best = cand if best is None or cand < best else best
        return max(0, best) if best is not None else None

    # ---------------------------------------------------------------- the calls
    def room(self, device_free_mib: int | None) -> int | None:
        """Return MiB a new entry can take now, or None while no device report or base is known."""
        now = time.time()
        with self._locked(write_on_clean=False) as state:
            self._purge(state, now)
            return self._room(state, device_free_mib, now)

    def reserve(
        self,
        mib: int,
        purpose: str,
        device_free_mib: int | None,
        pid: int | None = None,
        until: float | None = None,
    ) -> str | None:
        """Reserve ``mib`` for process ``pid`` (this process by default); returns entry id or None."""
        now = time.time()
        pid = os.getpid() if pid is None else pid
        start = process_start(pid)
        if start is None:
            return None
        mib_f = _finite_float(mib)
        if mib_f is None:
            return None
        mib_i = max(0, int(mib_f))
        clean_until = _finite_float(until)
        with self._locked(write_on_clean=False) as state:
            self._purge(state, now)
            room = self._room(state, device_free_mib, now)
            if room is not None and mib_i > room:
                return None
            eid = uuid.uuid4().hex
            state["entries"].append(
                {
                    "id": eid,
                    "pid": pid,
                    "start": start,
                    "mib": mib_i,
                    "purpose": purpose,
                    "state": RESERVED,
                    "time": now,
                    "until": clean_until,
                    "exact": False,
                    "base": 0,
                }
            )
            self._tx_dirty = True
            return eid

    def hold(
        self,
        purpose: str,
        mib: int,
        pid: int,
        exact: bool = True,
        in_base: bool = False,
        until: float | None = None,
        whole: bool = False,
    ) -> str | None:
        """Set or create process ``pid``'s allocated entry for ``purpose``; returns entry id or None."""
        now = time.time()
        start = process_start(pid)
        if start is None:
            return None
        mib_f = _finite_float(mib)
        if mib_f is None:
            return None
        mib_i = max(0, int(mib_f))
        clean_until = _finite_float(until)
        with self._locked(write_on_clean=False) as state:
            self._purge(state, now)
            for e in state["entries"]:
                if e.get("purpose") == purpose and int(e["pid"]) == pid:
                    changes = {
                        "mib": mib_i,
                        "state": ALLOCATED,
                        "exact": bool(exact),
                        "until": clean_until,
                        "whole": bool(whole),
                    }
                    if any(e.get(k) != v for k, v in changes.items()):
                        e.update(changes, time=now)
                        self._tx_dirty = True
                    return str(e["id"])
            eid = uuid.uuid4().hex
            self._tx_dirty = True
            state["entries"].append(
                {
                    "id": eid,
                    "pid": pid,
                    "start": start,
                    "mib": mib_i,
                    "purpose": purpose,
                    "state": ALLOCATED,
                    "time": 0.0 if exact else now,
                    "until": clean_until,
                    "exact": bool(exact),
                    "base": mib_i if in_base else 0,
                    "whole": bool(whole),
                }
            )
            if in_base:
                state["base_mib"], state["base_ready"] = None, 0.0
            return eid

    def find(self, purpose: str, pid: int) -> str | None:
        """Return process ``pid``'s entry id for ``purpose``, or None."""
        now = time.time()
        with self._locked(write_on_clean=False) as state:
            self._purge(state, now)
            for e in state["entries"]:
                if e.get("purpose") == purpose and int(e["pid"]) == pid:
                    return str(e["id"])
        return None

    def _set(self, eid: str, **changes) -> bool:
        now = time.time()
        with self._locked() as state:
            self._purge(state, now)
            for e in state["entries"]:
                if e["id"] == eid:
                    e.update(changes)
                    e["time"] = now
                    return True
        return False

    def allocated(self, eid: str, pid: int | None = None) -> bool:
        """Mark reservation ``eid`` as allocated (optionally transferring ownership to ``pid``)."""
        changes: dict = {"state": ALLOCATED}
        if pid is not None:
            start = process_start(pid)
            if start is None:
                return False
            changes.update(pid=pid, start=start)
        return self._set(eid, **changes)

    def releasing(self, eid: str) -> bool:
        """Mark entry ``eid`` as releasing (remains charged until ``remove()``)."""
        return self._set(eid, state=RELEASING)

    def remove(self, eid: str) -> None:
        """Remove entry ``eid`` and record release timestamp for base settling."""
        now = time.time()
        with self._locked() as state:
            gone, kept = [], []
            for e in state["entries"]:
                (gone if e["id"] == eid else kept).append(e)
            self._drop(state, gone, now)
            state["entries"] = kept

    def entries(self) -> list[dict]:
        """Return all live ledger entries after purging dead owners."""
        now = time.time()
        with self._locked(write_on_clean=False) as state:
            self._purge(state, now)
            return [dict(e) for e in state["entries"]]


def other_holders(key: str, folder: str | None = None) -> str:
    """Format a diagnostic clause naming other live engines holding VRAM on this GPU."""
    try:
        got = Ledger(key, folder=folder).entries()
    except (OSError, ValueError):
        return ""
    if not got:
        return ""
    parts = ", ".join(
        f"{e.get('purpose') or '?'} {int(e.get('mib') or 0)} MiB (pid {e.get('pid')})"
        for e in sorted(got, key=lambda e: -int(e.get("mib") or 0))
    )
    return f"; another engine holds the GPU's VRAM: {parts}"


class MultiGpuLedgerPool:
    """Per-GPU isolated VRAM ledger pool for heterogeneous multi-GPU setups (e.g., RX 7800 XT + RTX 3060).

    Each GPU keeps its own lock file, ceiling preset, and reservation accounting so ROCm and CUDA
    devices never share or cross-contaminate caps. Single-GPU callers continue using ``Ledger`` directly.
    """

    def __init__(self, ledgers: Mapping[str, Ledger]) -> None:
        self._ledgers: dict[str, Ledger] = dict(ledgers)

    @classmethod
    def for_dream_team(
        cls,
        *,
        rx7800xt_key: str = "rocm-rx7800xt",
        rtx3060_key: str = "cuda-rtx3060",
        os_profile: str = "ubuntu_2404_display",
        settle_s: float = SETTLE_S,
        folder: str | None = None,
    ) -> MultiGpuLedgerPool:
        """Create an isolated 2-GPU pool for AMD RX 7800 XT (16 GiB ROCm) + NVIDIA RTX 3060 (12 GiB CUDA)."""
        rx_norm = _SAFE_KEY_RE.sub("_", rx7800xt_key)
        rtx_norm = _SAFE_KEY_RE.sub("_", rtx3060_key)
        if rx7800xt_key == rtx3060_key or rx_norm == rtx_norm:
            raise ValueError(
                f"MultiGpuLedgerPool requires distinct ledger keys for ROCm and CUDA GPUs (got {rx7800xt_key!r} and {rtx3060_key!r})"
            )
        return cls(
            {
                rx7800xt_key: Ledger.for_rx7800xt(rx7800xt_key, os_profile=os_profile, settle_s=settle_s, folder=folder),
                rtx3060_key: Ledger.for_rtx3060(rtx3060_key, os_profile=os_profile, settle_s=settle_s, folder=folder),
            }
        )

    def keys(self) -> tuple[str, ...]:
        return tuple(self._ledgers.keys())

    def get(self, key: str) -> Ledger:
        return self._ledgers[key]

    def rooms(self, device_free_by_key: Mapping[str, int | None]) -> dict[str, int | None]:
        return {k: ledger.room(device_free_by_key.get(k)) for k, ledger in self._ledgers.items()}

    def total_room_mib(self, device_free_by_key: Mapping[str, int | None]) -> int:
        return sum(r for r in self.rooms(device_free_by_key).values() if r is not None)


from strata_control.rx7800xt_budget import (
    DEFAULT_HOST_RUNTIME_MIB,
    DEFAULT_OS_RESERVE_MIB,
    DEFAULT_PCACHE_MIB,
    DEFAULT_TOTAL_RAM_MIB,
)


@dataclass(frozen=True)
class Ddr5RamBudget:
    """Wave s11p64: advisory 0-SSD DDR5 RAM pool breakdown (separate from GPU VRAM ledger)."""

    total_ram_mib: int = DEFAULT_TOTAL_RAM_MIB
    os_reserve_mib: int = DEFAULT_OS_RESERVE_MIB
    host_runtime_mib: int = DEFAULT_HOST_RUNTIME_MIB
    kv_tier_mib: int = 0
    pcache_mib: int = DEFAULT_PCACHE_MIB
    vision_loan_mib: int = 0
    df2_loan_mib: int = 0
    pinned_weights_mib: int = 0

    @property
    def reserved_mib(self) -> int:
        return (
            self.os_reserve_mib
            + self.host_runtime_mib
            + self.kv_tier_mib
            + self.pcache_mib
            + self.vision_loan_mib
            + self.df2_loan_mib
            + self.pinned_weights_mib
        )

    @property
    def free_mib(self) -> int:
        return max(0, self.total_ram_mib - self.reserved_mib)

    @property
    def fits(self) -> bool:
        return self.reserved_mib <= self.total_ram_mib
