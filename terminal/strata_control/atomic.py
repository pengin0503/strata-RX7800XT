"""Replace a file that another program may be reading, on Windows as well as everywhere else.

A job record (a Time-skip `run.json`, a tuning `job.json`) is rewritten at every phase and READ by the app's host every couple of seconds.
On Windows, `os.replace` onto a file that is open in another process fails with PermissionError ("Access is denied") for as long as the
reader holds it. That is a split second, but a job saves many times, so a Time-skip or a tune died at random with that error. The fix is
to wait that split second and try again; any other error, and a PermissionError that does not go away, is raised as before.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Union

PathLike = Union[str, "os.PathLike[str]"]

#: how long a held file is waited for, in total (seconds) and between tries
PATIENCE_S = 5.0
STEP_S = 0.02


def replace(src: PathLike, dst: PathLike, *, patience: float = PATIENCE_S, sleep=time.sleep, clock=time.monotonic) -> None:
    deadline = clock() + patience
    step = STEP_S
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or clock() >= deadline:
                raise
            sleep(step)
            step = min(step * 1.5, 0.25)


def write_text(
    path: PathLike,
    text: str,
    *,
    encoding: str = "utf-8",
    mkdir: bool = False,
    fsync: bool = False,
    prefix: str | None = None,
    mode: int | None = None,
) -> None:
    """Write `text` to `path` through a neighbouring temporary file, so a reader never sees half a record."""
    target = Path(path)
    if mkdir:
        target.parent.mkdir(parents=True, exist_ok=True)
    tmp_prefix = f".{target.name}." if prefix is None else prefix
    fd, tmp_name = tempfile.mkstemp(prefix=tmp_prefix, suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    fd_owned = True
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fd_owned = False
            fh.write(text)
            if fsync:
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        if mode is not None and os.name != "nt":
            os.chmod(tmp, mode)
        replace(tmp, target)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_bytes(
    path: PathLike,
    data: bytes,
    *,
    mkdir: bool = False,
    fsync: bool = False,
    prefix: str | None = None,
    mode: int | None = None,
) -> None:
    """Write `data` to `path` through a neighbouring temporary file, so a reader never sees half a file."""
    target = Path(path)
    if mkdir:
        target.parent.mkdir(parents=True, exist_ok=True)
    tmp_prefix = f".{target.name}." if prefix is None else prefix
    fd, tmp_name = tempfile.mkstemp(prefix=tmp_prefix, suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(data)
            if fsync:
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        if mode is not None and os.name != "nt":
            os.chmod(tmp, mode)
        replace(tmp, target)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_json(
    path: PathLike,
    payload: Any,
    *,
    indent: int | None = None,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    default: Callable[[Any], Any] | None = None,
    allow_nan: bool = False,
    mkdir: bool = False,
    fsync: bool = True,
    prefix: str | None = None,
    trailing_newline: bool = False,
) -> None:
    """Serialize `payload` to strict RFC 8259 JSON (`allow_nan=False` default) and write atomically."""
    text = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        default=default,
        allow_nan=allow_nan,
    )
    if trailing_newline:
        text += "\n"
    write_text(path, text, mkdir=mkdir, fsync=fsync, prefix=prefix)
