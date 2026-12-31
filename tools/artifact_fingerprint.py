"""Share exact local artifact digests, never cached timings or promotion decisions."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile

HEAD_BYTES = 4 * 1024 * 1024
# Private to the current user. No model weights or output tokens are persisted.
DEFAULT_CACHE = Path(tempfile.gettempdir()) / f"strata-artifacts-{getattr(os, 'getuid', lambda: 0)()}" / "digests-v1.sqlite"
_DIGEST = re.compile(r"[a-f0-9]{64}")


def stat_identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@dataclass(frozen=True)
class Fingerprint:
    sha256: str
    head_sha256: str
    identity: tuple[int, ...]
    cache_hit: bool

    def still_current(self, path: Path) -> bool:
        try:
            return self.identity == stat_identity(path.stat())
        except OSError:
            return False


def _hash_stream(fd):
    full, head = hashlib.sha256(), hashlib.sha256()
    remaining = HEAD_BYTES
    while chunk := fd.read(8 * 1024 * 1024):
        full.update(chunk)
        if remaining:
            take = min(remaining, len(chunk))
            head.update(memoryview(chunk)[:take])
            remaining -= take
    return full.hexdigest(), head.hexdigest()


def _connection(path: Path):
    if path == DEFAULT_CACHE:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        st = path.parent.lstat()
        # Neither read nor write an existing shared cache controlled by another user.
        if (not stat.S_ISDIR(st.st_mode) or st.st_mode & 0o077
                or (hasattr(os, "getuid") and st.st_uid != os.getuid())):
            raise OSError("untrusted artifact cache directory")
    return sqlite3.connect(str(path), timeout=0.15)


def fingerprint(path: Path, *, cache_path: Path | None = DEFAULT_CACHE) -> Fingerprint:
    """One streaming pass on a cold read, no payload reads for a stable local file.

    The FD and original path must still describe the same revision after lookup
    or hashing (including symlink retarget). A broken/locked cache only costs a
    cold read. Callers on filesystems without reliable change times should set
    cache_path=None. Returning a digest does not prove a GPU run or graph match.
    """
    path = Path(path)
    with path.open("rb") as fd:
        first = os.fstat(fd.fileno())
        if not stat.S_ISREG(first.st_mode):
            raise OSError(f"not a regular artifact: {path}")
        ident = stat_identity(first)
        key = ":".join(map(str, ident))
        vals = None
        if cache_path is not None:
            try:
                with closing(_connection(cache_path)) as db:
                    row = db.execute("SELECT full,head FROM hashes WHERE stamp=?", (key,)).fetchone()
                    if row and all(isinstance(v, str) and _DIGEST.fullmatch(v) for v in row):
                        vals = row
            except (sqlite3.Error, OSError):
                pass
        hit = vals is not None
        full, head = vals if hit else _hash_stream(fd)
        if ident != stat_identity(os.fstat(fd.fileno())) or ident != stat_identity(path.stat()):
            raise OSError(f"artifact changed while verifying: {path}")
        if not hit and cache_path is not None:
            try:
                with closing(_connection(cache_path)) as db, db:
                    db.execute("CREATE TABLE IF NOT EXISTS hashes (stamp TEXT PRIMARY KEY, full TEXT, head TEXT)")
                    db.execute("INSERT OR REPLACE INTO hashes VALUES (?,?,?)", (key, full, head))
            except (sqlite3.Error, OSError):
                pass
    return Fingerprint(full, head, ident, hit)
