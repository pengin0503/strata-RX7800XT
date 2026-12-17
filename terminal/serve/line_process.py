# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Starting and ending the engines that communicate over lines."""
from __future__ import annotations

import io
import subprocess
import sys

try:
    from serve import lifeline
except ImportError:
    lifeline = None  # type: ignore[assignment]

_IS_LINUX = sys.platform.startswith("linux")
_F_SETPIPE_SZ = 1031
_TARGET_PIPE_SZ = 1024 * 1024  # 1 MiB to avoid stalls on long-context GEN frames
_CACHED_PIPE_SZ: int | None = None


def _linux_pipe_target_bytes() -> int:
    """Return the Linux pipe buffer target clamped to /proc/sys/fs/pipe-max-size."""
    global _CACHED_PIPE_SZ
    if _CACHED_PIPE_SZ is not None:
        return _CACHED_PIPE_SZ
    target = _TARGET_PIPE_SZ
    try:
        with open("/proc/sys/fs/pipe-max-size", "r", encoding="ascii") as fh:
            max_sz = int(fh.read().strip())
        if max_sz > 0:
            target = min(target, max_sz)
    except (OSError, ValueError):
        pass
    _CACHED_PIPE_SZ = target
    return target


def _tune_pipe_buffers(proc, kw: dict) -> None:
    """Best-effort Linux pipe resize for real stdin/stdout pipes to cut IPC syscalls."""
    if not _IS_LINUX or proc is None:
        return
    if kw.get("stdin") != subprocess.PIPE and kw.get("stdout") != subprocess.PIPE:
        return
    try:
        import fcntl
    except ImportError:
        return
    target = _linux_pipe_target_bytes()
    for key, attr in (("stdin", "stdin"), ("stdout", "stdout")):
        if kw.get(key) != subprocess.PIPE:
            continue
        pipe = getattr(proc, attr, None)
        if not isinstance(pipe, io.IOBase):
            continue
        try:
            fd = pipe.fileno()
            if isinstance(fd, int) and fd >= 0:
                fcntl.fcntl(fd, _F_SETPIPE_SZ, target)
        except (OSError, ValueError, AttributeError):
            pass


def _spawn(args: list, **kw):
    """Spawn via serve.lifeline when available, falling back safely to subprocess.Popen."""
    if lifeline is not None:
        return lifeline.popen(args, **kw)
    kw.pop("role", None)
    return subprocess.Popen(args, **kw)


def popen(what: str, args: list, **kw):
    """Explain Windows' application-control refusal instead of a bare OSError."""
    try:
        proc = _spawn(args, **kw)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, "
                          "does not let a program that is not signed run. Turn Smart App Control off (Windows "
                          "Security > App & browser control > Smart App Control settings), or - for the image encoder "
                          "only - run setup with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise
    _tune_pipe_buffers(proc, kw)
    return proc


def pump_lines(proc, out, *, strip: bool = False, ready_only: bool = False) -> None:
    """Read lines to a queue; in ready-only mode leave the rest to the engine's normal reader."""
    ready = False
    put = out.put
    try:
        stdout = None if proc is None else proc.stdout
        if stdout is None:
            return
        if ready_only:
            if strip:
                for line in stdout:
                    put(line.rstrip("\r\n"))
                    if line.startswith("READY"):
                        ready = True
                        return
            else:
                for line in stdout:
                    put(line)
                    if line.startswith("READY"):
                        ready = True
                        return
        elif strip:
            for line in stdout:
                put(line.rstrip("\r\n"))
        else:
            for line in stdout:
                put(line)
    except (OSError, ValueError):
        pass
    finally:
        if not ready:
            put(None)


def _terminate(proc, grace: float, kill_wait: float | None = None) -> bool:
    # SIGTERM lets the engine drain GPU queues; SIGKILL alone can leave copies using unmapped memory.
    try:
        proc.terminate()
        proc.wait(timeout=grace)
        return True
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=kill_wait if kill_wait is not None else 5.0)
            return True
        except subprocess.TimeoutExpired:
            return kill_wait is None
        except OSError:
            return True
    except OSError:
        return True


def end_gpu_process(proc, grace: float = 10.0) -> None:
    """Stop a process immediately when a protocol failure makes QUIT unsafe."""
    try:
        if proc is not None and proc.poll() is None:
            _terminate(proc, grace)
    except OSError:
        pass


def shutdown(proc, quit_wait: float, term_wait: float, kill_wait: float | None = None,
             close_stdin: bool = False) -> bool:
    """QUIT, then SIGTERM, then SIGKILL; false only when the final wait times out."""
    if proc is None or proc.poll() is not None:
        return True
    try:
        if proc.stdin is not None:
            try:
                try:
                    proc.stdin.write("QUIT\n")
                except TypeError:
                    proc.stdin.write(b"QUIT\n")
                proc.stdin.flush()
            finally:
                if close_stdin:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
        proc.wait(timeout=quit_wait)
        return True
    except (OSError, ValueError, AttributeError, TypeError, subprocess.TimeoutExpired):
        pass
    return _terminate(proc, term_wait, kill_wait)
