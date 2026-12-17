# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""terminal/serve/disk_watch.py - opt-in, read-only disk free-space & health watcher.

Ported from MistVVK/XeStrata (xe0.2.23-3 @ 4fab388) serve/disk_watch.py for
strata-RX7800XT with strict RX 7800 XT 0-SSD invariants:

1. Strictly opt-in (default OFF): disabled unless explicitly enabled via
   ``enabled=True`` or ``STRATA_DISK_WATCH=1``.
2. Read-only monitoring by default: never creates directories, never writes
   state/lock files to SSD, and never enables or sets ``STRATA_DRIVE_TEMP``.
3. Excludes upstream image-generation/DiT/VAE paths (out of scope for
   strata-RX7800XT).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

try:
    from strata_control.atomic import replace as _atomic_replace
except ImportError:
    _atomic_replace = os.replace

G = 1 << 30
SAMPLE_S = 15.0
FIRST_REPEAT_S = 60.0
MAX_REPEAT_S = 300.0
HYSTERESIS_MIN = 5 * G
HYSTERESIS_FRAC = 0.02
CHANGE_G = 2 * G

OK, WARN, DANGER, UNMEASURED = "ok", "warn", "danger", "unmeasured"
LEVELS = (OK, WARN, DANGER)
_LEVELS_SET = frozenset(LEVELS)
_ALERT_LEVELS = frozenset((WARN, DANGER))
_MEASURED_KINDS = frozenset(("disk", "memory"))
_MEMORY_FSTYPES = frozenset(("tmpfs", "ramfs"))

ENV_ENABLE_DISK_WATCH = "STRATA_DISK_WATCH"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_MOUNT_ESCAPE_RE = re.compile(r"\\(040|011|012|134)")
_MOUNT_ESCAPE_MAP: dict[str, str] = {"040": " ", "011": "\t", "012": "\n", "134": "\\"}
_INTERNAL_SNAP_KEYS: frozenset[str] = frozenset({"free", "total", "warn", "danger", "his"})
_STATE_JSON_ENCODE = json.JSONEncoder(allow_nan=False).encode

# Patched in unit tests; no test reads or writes a real data volume.
disk_usage = shutil.disk_usage

_watcher_lock = threading.Lock()
_watcher: Watcher | None = None
_EMPTY: dict[str, object] = {
    "enabled": False,
    "at": 0,
    "event_at": 0,
    "level": OK,
    "measured": False,
    "free_gib": None,
    "total_gib": None,
    "warn_gib": None,
    "danger_gib": None,
    "volume": None,
    "kind": None,
    "message": None,
}


def is_enabled(enabled: bool | None = None, env: Mapping[str, str] | None = None) -> bool:
    """Return True only when disk watching is explicitly opted in (default OFF)."""
    if enabled is not None:
        return bool(enabled)
    source = os.environ if env is None else env
    raw = source.get(ENV_ENABLE_DISK_WATCH)
    if not raw:
        return False
    return str(raw).strip().lower() in _TRUTHY_ENV_VALUES


def thresholds(total: int) -> tuple[int, int]:
    """Free-byte thresholds for warn and danger levels (absolute floors + scaled ceilings)."""
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total):
        total = 0
    total = max(0, int(total))
    warn = min(int(0.25 * total), max(20 * G, int(0.10 * total)))
    danger = min(int(0.10 * total), max(8 * G, int(0.03 * total)))
    return warn, danger


def severity(line: str) -> str:
    """Console severity label matching server WARNING/ERROR/INFO lines."""
    if line.startswith("disk is critically full"):
        return "ERROR"
    if line.startswith(("disk space recovered", "disk is no longer critically full", "disk:")):
        return "INFO"
    return "WARNING"


def _mount_escape_repl(match: re.Match[str]) -> str:
    return _MOUNT_ESCAPE_MAP[match.group(1)]


def _unescape_mount(mount: str) -> str:
    if "\\" not in mount:
        return mount
    return _MOUNT_ESCAPE_RE.sub(_mount_escape_repl, mount)


def _read_proc_mounts() -> list[tuple[str, str, int, str]] | None:
    """Parse /proc/mounts once into (mount, prefix, mount_len, kind) entries."""
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as fh:
            entries: list[tuple[str, str, int, str]] = []
            for line in fh:
                fields = line.split(None, 3)
                if len(fields) < 3:
                    continue
                source, raw_mount, fstype = fields[0], fields[1], fields[2]
                mount = _unescape_mount(raw_mount)
                prefix = "/" if mount == "/" else mount.rstrip("/") + "/"
                kind = "memory" if fstype in _MEMORY_FSTYPES else "loop" if source.startswith("/dev/loop") else "disk"
                entries.append((mount, prefix, len(mount), kind))
            return entries
    except OSError:
        return None


def _mount_kind_from_entries(path: Path, entries: list[tuple[str, str, int, str]]) -> str:
    try:
        target = str(path.resolve())
    except OSError:
        target = str(path)
    best, kind = -1, "unknown"
    for mount, prefix, mlen, entry_kind in entries:
        if mlen <= best:
            continue
        if target == mount or target.startswith(prefix):
            best = mlen
            kind = entry_kind
    return kind


def _mount_kind(path: Path) -> str:
    """Return 'disk', 'loop', 'memory' (tmpfs), or 'unknown' (read-only)."""
    if sys.platform == "win32":
        try:
            drive = path.resolve().drive
        except OSError:
            drive = path.drive
        if not drive:
            return "unknown"
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
            kernel32.GetDriveTypeW.restype = wintypes.UINT
            drive_type = kernel32.GetDriveTypeW(drive + "\\")
            return "disk" if drive_type == 3 else "unknown"  # 3 == DRIVE_FIXED
        except Exception:  # noqa: BLE001
            return "unknown"
    entries = _read_proc_mounts()
    if entries is None:
        return "unknown"
    return _mount_kind_from_entries(path, entries)


_DEFAULT_MOUNT_KIND = _mount_kind


def _dir(raw) -> Path | None:
    """Resolve an existing directory for a path without creating any directories."""
    if not isinstance(raw, (str, Path)) or not str(raw):
        return None
    p = Path(raw)
    try:
        if p.is_dir():
            return p
        if p.parent.is_dir():
            return p.parent
    except OSError:
        return None
    return None


def _dir_and_device(raw) -> tuple[Path, int] | None:
    """Resolve existing directory and its st_dev in a single stat() syscall when possible."""
    if not isinstance(raw, (str, Path)) or not str(raw):
        return None
    p = Path(raw)
    try:
        st = os.stat(p)
        if stat.S_ISDIR(st.st_mode):
            return p, st.st_dev
    except OSError:
        pass
    parent = p.parent
    try:
        st = os.stat(parent)
        if stat.S_ISDIR(st.st_mode):
            return parent, st.st_dev
    except OSError:
        return None
    return None


def _add(out: list[tuple[str, Path]], label: str, raw) -> None:
    p = _dir(raw)
    if p is not None:
        out.append((label, p))


def _in_config(cfg: dict, key: str, base: Path) -> Path | None:
    raw = cfg.get(key)
    if not isinstance(raw, str) or not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else base / p


def process_paths(config_path=None) -> list[tuple[str, Path]]:
    """Read-only list of existing process-level directories (never creates folders)."""
    out: list[tuple[str, Path]] = []
    if config_path:
        _add(out, "config", Path(config_path).parent)
    _add(out, "temp", Path(tempfile.gettempdir()))
    if sys.platform.startswith("linux"):
        try:
            fd = os.readlink("/proc/self/fd/1")
            if not fd.endswith(" (deleted)") and os.path.isfile(fd):
                _add(out, "console log", fd)
        except OSError:
            pass
    return out


def paths(cfg: dict | None, config_path=None) -> list[tuple[str, Path]]:
    """Collect existing directories referenced by server config without creating any."""
    cfg = cfg if isinstance(cfg, dict) else {}
    try:
        base = Path(cfg.get("cwd") or ".").resolve()
    except OSError:
        base = Path(cfg.get("cwd") or ".")
    out = process_paths(config_path)
    for key in ("log", "conversation_save"):
        _add(out, key, _in_config(cfg, key, base))
    for arg in cfg.get("args") or ():
        if isinstance(arg, str) and Path(arg).is_absolute():
            _add(out, "model data", arg)
    for key in ("data_dir", "models_dir"):
        _add(out, key, _in_config(cfg, key, base))
    seen: set[str] = set()
    unique: list[tuple[str, Path]] = []
    for label, p in out:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append((label, p))
    return unique


def _device(path: Path):
    return os.stat(path).st_dev


_DEFAULT_DEVICE = _device


def collect(watch_paths: list[tuple[str, Path]]) -> list[dict]:
    """Sample one read-only usage reading per filesystem device."""
    groups: dict[object, dict] = {}
    use_cached_mounts = sys.platform != "win32" and _mount_kind is _DEFAULT_MOUNT_KIND
    use_single_stat = _device is _DEFAULT_DEVICE
    mounts_loaded = False
    mount_entries: list[tuple[str, str, int, str]] | None = None
    for label, raw in watch_paths:
        if use_single_stat:
            resolved = _dir_and_device(raw)
            if resolved is None:
                continue
            p, dev = resolved
        else:
            p = _dir(raw)
            if p is None:
                continue
            try:
                dev = _device(p)
            except OSError:
                continue
        row = groups.get(dev)
        if row is not None:
            if label not in row["labels"]:
                row["labels"].append(label)
            continue
        try:
            usage = disk_usage(p)
        except OSError:
            continue
        if use_cached_mounts:
            if not mounts_loaded:
                mount_entries = _read_proc_mounts()
                mounts_loaded = True
            kind = "unknown" if mount_entries is None else _mount_kind_from_entries(p, mount_entries)
        else:
            kind = _mount_kind(p)
        groups[dev] = {
            "volume": label,
            "path": p,
            "total": int(usage.total),
            "free": int(usage.free),
            "kind": kind,
            "labels": [],
        }
    return list(groups.values())


def _snapshot(volumes: list[dict], clock, previous: str | None = None) -> dict:
    measured = [v for v in volumes if v["kind"] in _MEASURED_KINDS]
    if not measured:
        return {
            **_EMPTY,
            "enabled": True,
            "at": int(clock.time()),
            "level": UNMEASURED,
            "kind": "loop" if volumes else None,
            "volume": "loop file" if volumes else None,
        }
    primary = next((v for v in measured if v["kind"] == "disk"), measured[0])
    total, free = max(0, int(primary["total"])), max(0, int(primary["free"]))
    warn, danger = thresholds(total)
    his = max(HYSTERESIS_MIN, int(HYSTERESIS_FRAC * total))
    if previous == DANGER:
        level = DANGER if free < danger + his else WARN if free < warn else OK
    elif previous == WARN:
        level = DANGER if free < danger else WARN if free < warn + his else OK
    else:
        level = DANGER if free < danger else WARN if free < warn else OK
    return {
        "enabled": True,
        "at": int(clock.time()),
        "level": level,
        "measured": True,
        "free": free,
        "total": total,
        "warn": warn,
        "danger": danger,
        "his": his,
        "free_gib": round(free / G, 1),
        "total_gib": round(total / G, 1),
        "warn_gib": round(warn / G, 1),
        "danger_gib": round(danger / G, 1),
        "volume": primary["volume"],
        "kind": primary["kind"],
        "message": None,
    }


def _line(kind: str, s: dict, repeat: int = 0) -> str:
    where = f"{s['volume']} ({s['total_gib']:.1f} GiB)"
    count = f" (repeat {repeat})" if repeat else ""
    if kind == DANGER:
        return (
            f"disk is critically full: {where} has {s['free_gib']:.1f} GiB free "
            f"(danger at {s['danger_gib']:.1f} GiB). Stop downloads or free space; "
            f"the text engine can fail to start.{count}"
        )
    if kind == WARN:
        return (
            f"disk is nearly full: {where} has {s['free_gib']:.1f} GiB free "
            f"(warn at {s['warn_gib']:.1f} GiB). Free space before the next download.{count}"
        )
    if kind == "out":
        tail = " (still under the warning level)" if s["level"] == WARN else ""
        return f"disk is no longer critically full: {where} has {s['free_gib']:.1f} GiB free{tail}"
    return f"disk space recovered: {where} has {s['free_gib']:.1f} GiB free"


def _noop_save(_snap: dict) -> None:
    """Default 0-SSD sink: keeps monitoring strictly read-only with zero file writes."""


def _try_schedule_idle_watch(interval_s: float, callback: Callable[[], bool]) -> bool:
    """Register periodic callback with serve.idle_watch when available."""
    try:
        from serve import idle_watch  # type: ignore[import-not-found]

        watch = getattr(idle_watch, "watch", None)
        if watch is not None and hasattr(watch, "add"):
            watch.add(interval_s, callback, repeat=True)
            return True
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        pass
    return False


class Watcher:
    """Opt-in, read-only disk-space state machine with hysteresis and repeat backoff."""

    __slots__ = (
        "paths",
        "say",
        "clock",
        "state_path",
        "enabled",
        "persist_state",
        "save",
        "_lock",
        "level",
        "free",
        "next_repeat",
        "repeat_delay",
        "repeats",
        "said_loop",
        "view_data",
    )

    def __init__(
        self,
        watch_paths: list[tuple[str, Path]],
        say: Callable[[str], None] | None = None,
        clock=None,
        state_path: Path | None = None,
        save: Callable[[dict], None] | None = None,
        *,
        enabled: bool | None = None,
        persist_state: bool = False,
        env: Mapping[str, str] | None = None,
    ):
        self.paths = list(watch_paths)
        self.say = say
        self.clock = clock if clock is not None else time
        self.state_path = state_path
        self.enabled = is_enabled(enabled, env=env)
        self.persist_state = bool(persist_state)
        if save is not None:
            self.save = save
        elif self.persist_state:
            self.save = self._write
        else:
            self.save = _noop_save
        self._lock = threading.Lock()
        self.level: str | None = None
        self.free: int | None = None
        self.next_repeat = 0.0
        self.repeat_delay = FIRST_REPEAT_S
        self.repeats = 0
        self.said_loop = False
        self.view_data: dict[str, object] = {**_EMPTY, "enabled": self.enabled}

    def _emit(self, text: str) -> None:
        if self.say is not None:
            try:
                self.say(text)
            except Exception:  # noqa: BLE001 - a notification must never take the server down
                pass

    def _persist(self, snap: dict) -> None:
        try:
            self.save(snap)
        except Exception:  # noqa: BLE001 - never stop watching on sink failure
            pass

    def _write(self, snap: dict) -> None:
        """Explicit opt-in state writer; never invoked unless persist_state=True."""
        if not self.persist_state or self.state_path is None:
            return
        state = Path(self.state_path)
        tmp_name: str | None = None
        fd: int | None = None
        fd_owned = False
        try:
            payload = _STATE_JSON_ENCODE(snap).encode("utf-8")
            fd, tmp_name = tempfile.mkstemp(dir=state.parent, prefix=f".{state.name}.", suffix=".tmp")
            fd_owned = True
            with os.fdopen(fd, "wb") as stream:
                fd_owned = False
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            _atomic_replace(tmp_name, state)
            tmp_name = None
        except (OSError, ValueError, TypeError):
            pass
        finally:
            if fd_owned and fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)

    def check(self) -> bool:
        """Sample once when enabled. Returns False without touching disk when disabled."""
        if not self.enabled:
            return False
        emits: list[str] = []
        with self._lock:
            try:
                volumes = collect(self.paths)
                snap = _snapshot(volumes, self.clock, self.level)
                if not self.said_loop and any(v["kind"] == "loop" for v in volumes):
                    self.said_loop = True
                    emits.append("disk: this root is a loop file; its own free space is not the host's")
            except Exception:  # noqa: BLE001 - show no number when a reading is not trustworthy
                snap = {**_EMPTY, "enabled": True, "at": int(self.clock.time()), "level": UNMEASURED}
            level, free = snap["level"], snap.get("free")
            events: list[str] = []
            if self.level is None:
                if level in _ALERT_LEVELS:
                    events.append(level)
            elif level != self.level:
                if level == DANGER or (self.level != DANGER and level == WARN):
                    events.append(level)
                elif self.level == DANGER and level in _LEVELS_SET:
                    events.append("out")
                if level == OK and self.level in _ALERT_LEVELS:
                    events.append("recovered")
            now = self.clock.monotonic()
            if free is not None and (self.free is None or abs(free - self.free) >= CHANGE_G):
                self.next_repeat = now + FIRST_REPEAT_S if level == DANGER else 0.0
                self.repeat_delay, self.repeats = FIRST_REPEAT_S, 0
            elif level == DANGER and self.level == DANGER and self.next_repeat and now >= self.next_repeat:
                self.repeats += 1
                events.append("repeat")
                self.repeat_delay = min(MAX_REPEAT_S, self.repeat_delay * 2)
                self.next_repeat = now + self.repeat_delay
            if level == DANGER and not self.next_repeat:
                self.next_repeat = now + FIRST_REPEAT_S
            for event in events:
                text = _line("danger" if event == "repeat" else event, snap, self.repeats)
                if self.level is None and event in _LEVELS_SET:
                    text += " (already at this level when this process started)"
                snap["message"] = text
                snap["event_at"] = int(self.clock.time())
                emits.append(text)
            self.level, self.free = level, free
            view_obj = {k: v for k, v in snap.items() if k not in _INTERNAL_SNAP_KEYS}
            view_obj["event_at"] = snap.get("event_at", self.view_data.get("event_at", 0))
            self.view_data = view_obj
            view_copy = None if self.save is _noop_save else dict(self.view_data)
        for text in emits:
            self._emit(text)
        if view_copy is not None:
            self._persist(view_copy)
        return True


def reset() -> None:
    """Clear the process-global watcher (primarily for tests)."""
    global _watcher
    with _watcher_lock:
        _watcher = None


def read_state(state_path: Path | None = None) -> dict[str, object]:
    """Read an explicit state file if provided; default returns an empty view with zero disk I/O."""
    if state_path is None:
        return dict(_EMPTY)
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return dict(_EMPTY)
        return dict(_EMPTY, **{k: v for k, v in data.items() if k in _EMPTY})
    except (OSError, ValueError, TypeError):
        return dict(_EMPTY)


def start(
    watch_paths: list[tuple[str, Path]] | None = None,
    say: Callable[[str], None] | None = None,
    *,
    enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
    clock=None,
    schedule: bool = True,
) -> Watcher | None:
    """Start the read-only disk watcher only when explicitly enabled (default OFF)."""
    global _watcher
    if not is_enabled(enabled, env=env):
        return None
    created: Watcher | None = None
    with _watcher_lock:
        if _watcher is None:
            combined = [*(watch_paths or ()), *process_paths()]
            _watcher = Watcher(combined, say=say, clock=clock, enabled=True, persist_state=False)
            created = _watcher
        w = _watcher
    if created is not None:
        if schedule:
            _try_schedule_idle_watch(SAMPLE_S, created.check)
        created.check()
    return w


def view() -> dict[str, object]:
    """Read-only API view; never performs disk I/O."""
    with _watcher_lock:
        w = _watcher
    if w is not None and w.enabled:
        with w._lock:
            if w.view_data.get("at"):
                return dict(w.view_data)
    return dict(_EMPTY)


_DEFAULT_VIEW = view


def warning_line() -> str | None:
    """Short public health line for /health; no volume path leaves the server."""
    if view is _DEFAULT_VIEW:
        with _watcher_lock:
            w = _watcher
        if w is None or not w.enabled:
            return None
        with w._lock:
            vd = w.view_data
            if not vd.get("at") or not vd.get("enabled"):
                return None
            level = vd["level"]
            free_gib = vd["free_gib"]
    else:
        v = view()
        if not v.get("enabled"):
            return None
        level = v["level"]
        free_gib = v["free_gib"]
    if level not in _ALERT_LEVELS or free_gib is None:
        return None
    words = "critically full" if level == DANGER else "nearly full"
    return f"Disk is {words}: {free_gib:.1f} GiB free"
