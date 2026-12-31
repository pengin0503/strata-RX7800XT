"""Share exact local artifact digests, never cached timings or promotion decisions."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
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


def open_regular(path):
    """Do not block or consume a FIFO/device even if a path is retargeted."""
    path=Path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise OSError(f"not a regular artifact: {path}")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_NONBLOCK",0)|getattr(os,"O_CLOEXEC",0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular artifact: {path}")
        return os.fdopen(fd,"rb")
    except BaseException:
        os.close(fd)
        raise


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
    owner=getattr(os,"getuid",lambda:None)()
    st=path.parent.lstat()
    # A digest cache is trusted input, unlike a mere performance hint.
    # Both default and custom paths must be private; reject links/sidecars
    # that could point into a DB writable from elsewhere.
    if (not stat.S_ISDIR(st.st_mode) or st.st_mode&0o077 or
            (owner is not None and st.st_uid!=owner)):
        raise OSError("untrusted artifact cache directory")
    for candidate in (path,Path(str(path)+"-journal"),Path(str(path)+"-wal"),Path(str(path)+"-shm")):
        try:info=candidate.lstat()
        except FileNotFoundError:continue
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or
                (owner is not None and info.st_uid!=owner)):
            raise OSError("untrusted artifact cache file")
    return sqlite3.connect(str(path), timeout=0.15)


def fingerprint(path: Path, *, cache_path: Path | None = DEFAULT_CACHE) -> Fingerprint:
    """One streaming pass on a cold read, no payload reads for a stable local file.

    The FD and original path must still describe the same revision after lookup
    or hashing (including symlink retarget). A broken/locked cache only costs a
    cold read. Callers on filesystems without reliable change times should set
    cache_path=None. Returning a digest does not prove a GPU run or graph match.
    """
    path = Path(path)
    with open_regular(path) as fd:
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

# Match native gguf_split_paths, preserving symlink spelling and extension case.
_SPLIT_GGUF = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})(\.[gG][gG][uU][fF])")


def gguf_artifact_paths(path: Path) -> tuple[Path, ...]:
    match = _SPLIT_GGUF.fullmatch(path.name)
    if match:
        stem, ordinal, total, suffix = match.groups()
        if 1 <= int(ordinal) <= int(total):
            return tuple(path.with_name(f"{stem}-{i:05d}-of-{total}{suffix}")
                         for i in range(1, int(total) + 1))
    return (path,)


@dataclass(frozen=True)
class ArtifactGroup:
    sha256: str
    parts: tuple[tuple[Path, Fingerprint], ...]

    @property
    def head_sha256(self) -> str:
        return self.parts[0][1].head_sha256

    @property
    def cache_hit(self) -> bool:
        return all(fp.cache_hit for _, fp in self.parts)

    def still_current(self) -> bool:
        return all(fp.still_current(path) for path, fp in self.parts)

    def manifest(self) -> list[dict]:
        return [{"path": str(path), "sha256": fp.sha256, "bytes": fp.identity[2]}
                for path, fp in self.parts]


def fingerprint_group(path: Path, *, split_gguf: bool = False,
                      cache_path: Path | None = DEFAULT_CACHE,
                      memo: dict | None = None) -> ArtifactGroup:
    """Fingerprint the complete ordered model, not only its metadata shard.

    Preflight every member before touching multi-GB weights. The aggregate is
    domain-separated and path-independent, while single-file hashes retain
    their previous meaning. Record original paths to catch symlink retargets.
    """
    paths = gguf_artifact_paths(Path(path)) if split_gguf else (Path(path),)
    stamps = []
    for member in paths:
        st = member.stat()
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"not a regular artifact: {member}")
        stamps.append(stat_identity(st))
    if memo is None:
        memo = {}
    parts = []
    for member, stamp in zip(paths, stamps):
        fp = memo.get(stamp)
        if fp is None:
            fp = fingerprint(member, cache_path=cache_path)
            memo[stamp] = fp
        if fp.identity != stamp or not fp.still_current(member):
            raise OSError(f"artifact changed while verifying: {member}")
        parts.append((member, fp))
    digest = parts[0][1].sha256
    if len(parts) > 1:
        ordered = [[fp.identity[2], fp.sha256] for _, fp in parts]
        digest = hashlib.sha256(b"strata-gguf-shards-v1\0" +
                                json.dumps(ordered, separators=(",", ":")).encode("ascii")).hexdigest()
    group = ArtifactGroup(digest, tuple(parts))
    if not group.still_current():
        raise OSError(f"artifact set changed while verifying: {path}")
    return group
