"""Share exact local artifact digests, never cached timings or promotion decisions."""
from __future__ import annotations

from contextlib import ExitStack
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
    size = os.fstat(fd.fileno()).st_size
    full = hashlib.sha256()
    # HSACOs and other small artifacts have identical full and head hashes.
    # The caller revalidates the descriptor revision before publication.
    head = hashlib.sha256() if size > HEAD_BYTES else None
    remaining = HEAD_BYTES if head is not None else 0
    storage = bytearray(max(1,min(size,8 * 1024 * 1024)))
    view = memoryview(storage)
    while n := fd.readinto(storage):
        chunk = view[:n]
        full.update(chunk)
        if remaining:
            take = min(remaining, n)
            head.update(chunk[:take])
            remaining -= take
    digest = full.hexdigest()
    return digest, head.hexdigest() if head is not None else digest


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
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_mode&0o022 or
                (owner is not None and info.st_uid!=owner)):
            raise OSError("untrusted artifact cache file")
    return sqlite3.connect(str(path), timeout=0.15)


def fingerprint_many(paths, *, cache_path: Path | None = DEFAULT_CACHE,
                     memo: dict | None = None) -> tuple[Fingerprint, ...]:
    """One trusted DB connection/transaction for a complete artifact set.

    Stat every member before reading large weights. Recheck the entire set
    after the last hash, and never hold a write lock during a payload read.
    Missing/locked/untrusted DB only loses cache reuse, not correctness.
    """
    paths = tuple(map(Path, paths))
    stamps = []
    for path in paths:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"not a regular artifact: {path}")
        stamps.append(stat_identity(st))
    # Point lookup into caller's previously verified memo; publish only the
    # new records once all paths have been revalidated. No O(memo) copy.
    known = {}
    pending = {}
    out = []
    with ExitStack() as stack:
        db = None
        if cache_path is not None and paths:
            try:
                db = _connection(cache_path)
                stack.callback(db.close)
                # Create once, commit before any potentially long file read.
                db.execute("CREATE TABLE IF NOT EXISTS hashes (stamp TEXT PRIMARY KEY, full TEXT, head TEXT)")
                db.commit()
            except (sqlite3.Error, OSError):
                db = None
        cached = {}
        if db is not None:
            try:
                # SQLite parameter batching is an I/O optimization, not an
                # artifact count cap. Avoid querying the same inode twice.
                keys = [":".join(map(str, ident)) for ident in dict.fromkeys(stamps)
                        if memo is None or memo.get(ident) is None]
                for offset in range(0, len(keys), 256):
                    chunk = keys[offset:offset+256]
                    query = "SELECT stamp,full,head FROM hashes WHERE stamp IN (" + ",".join("?" for _ in chunk) + ")"
                    for key,full,head in db.execute(query,chunk):
                        if all(isinstance(v,str) and _DIGEST.fullmatch(v) for v in (full,head)):
                            cached[key] = (full,head)
            except sqlite3.Error:
                db = None
                cached.clear()
        for path, ident in zip(paths, stamps):
            fp = known.get(ident)
            if fp is None and memo is not None:
                fp = memo.get(ident)
            if fp is None:
                with open_regular(path) as fd:
                    if ident != stat_identity(os.fstat(fd.fileno())):
                        raise OSError(f"artifact changed before verifying: {path}")
                    key = ":".join(map(str, ident))
                    vals = cached.get(key)
                    hit = vals is not None
                    full, head = vals if hit else _hash_stream(fd)
                    if ident != stat_identity(os.fstat(fd.fileno())):
                        raise OSError(f"artifact changed while verifying: {path}")
                    fp = Fingerprint(full, head, ident, hit)
                    known[ident] = fp
                    if not hit:
                        pending[key] = (key,full,head)
            if fp.identity != ident or not fp.still_current(path):
                raise OSError(f"artifact changed while verifying: {path}")
            out.append(fp)
        if not all(fp.still_current(path) for path,fp in zip(paths,out)):
            raise OSError("artifact set changed while verifying")
        if db is not None and pending:
            try:
                with db:
                    db.executemany("INSERT OR REPLACE INTO hashes VALUES (?,?,?)",pending.values())
            except sqlite3.Error:
                pass
    if memo is not None:
        memo.update(known)
    return tuple(out)


def fingerprint(path: Path, *, cache_path: Path | None = DEFAULT_CACHE) -> Fingerprint:
    """Stable full digest or cache hit. No model contents or tokens persisted."""
    return fingerprint_many((path,),cache_path=cache_path)[0]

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


def group_from_verified_parts(parts) -> ArtifactGroup:
    """Build a path-independent ordered manifest from a batch fingerprint."""
    parts=tuple(parts)
    if not parts:
        raise ValueError("empty artifact group")
    digest=parts[0][1].sha256
    if len(parts)>1:
        ordered=[[fp.identity[2],fp.sha256] for _,fp in parts]
        digest=hashlib.sha256(b"strata-gguf-shards-v1\0"+
                              json.dumps(ordered,separators=(",",":")).encode("ascii")).hexdigest()
    group=ArtifactGroup(digest,parts)
    if not group.still_current():
        raise OSError("artifact set changed while verifying")
    return group


def fingerprint_group(path: Path, *, split_gguf: bool = False,
                      cache_path: Path | None = DEFAULT_CACHE,
                      memo: dict | None = None) -> ArtifactGroup:
    """Fingerprint the complete ordered model, not only its metadata shard.

    Preflight every member before touching multi-GB weights. The aggregate is
    domain-separated and path-independent, while single-file hashes retain
    their previous meaning. Record original paths to catch symlink retargets.
    """
    paths = gguf_artifact_paths(Path(path)) if split_gguf else (Path(path),)
    return group_from_verified_parts(zip(paths,fingerprint_many(paths,cache_path=cache_path,memo=memo)))
