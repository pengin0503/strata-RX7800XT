#!/usr/bin/env python3
"""
tools/strata_startup_cache.py - Cross-platform (Windows 11 + Linux) startup metadata cache for Strata.

Caches (standard-library only, Python 3.8+):
  1. GGUF v2/v3 header metadata keyed by (canonical path, device, inode, size, mtime_ns, ctime_ns).
  2. Streaming SHA-256 verification digests keyed by (canonical path, device, inode, size, mtime_ns, ctime_ns).
  3. TTL-based GPU probe (rocminfo / hipInfo) results.

Hardware reference: RX 7800 XT (gfx1101) Safe HIP Cap = 15872 MiB (headless ROCm 10.2). This cache does not admit or reject models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from artifact_fingerprint import open_regular, stat_identity

CACHE_SCHEMA_VERSION = 2
DEFAULT_GPU_PROBE_TTL_S = 3600.0
SAFE_HIP_CAP_MIB = 15872

# GGUF value type enum
GGUF_TYPE_UINT8, GGUF_TYPE_INT8 = 0, 1
GGUF_TYPE_UINT16, GGUF_TYPE_INT16 = 2, 3
GGUF_TYPE_UINT32, GGUF_TYPE_INT32 = 4, 5
GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL = 6, 7
GGUF_TYPE_STRING, GGUF_TYPE_ARRAY = 8, 9
GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64 = 10, 11, 12

_SCALAR_STRUCT_FMT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B", GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H", GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I", GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f", GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q", GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}
_SCALAR_BYTE_SIZE: Dict[int, int] = {k: struct.calcsize(v) for k, v in _SCALAR_STRUCT_FMT.items()}


def is_iq2_blocked(name: str) -> bool:
    """Deprecated compatibility field; metadata inspection never gates by filename."""
    return False


def default_cache_path() -> Path:
    env_override = os.environ.get("STRATA_STARTUP_CACHE")
    if env_override:
        return Path(env_override).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / "Strata" / "startup_cache.json"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "strata" / "startup_cache.json"


def _canonical_path(path: os.PathLike[str] | str) -> str:
    return str(Path(path).expanduser().resolve())


def _file_stat_key(path: os.PathLike[str] | str) -> Tuple[str, int, int]:
    canon = _canonical_path(path)
    st = os.stat(canon)
    return canon, int(st.st_size), int(st.st_mtime_ns)


def _file_revision(path):
    canon=_canonical_path(path)
    st=Path(canon).stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"not a regular model artifact: {canon}")
    return canon,stat_identity(st)


class _BoundedHeader:
    """Checked metadata cursor; skips cannot seek beyond the physical file."""
    def __init__(self,fd,size):
        self.fd=fd
        self.limit=size
        self.pos=0

    def tell(self): return self.pos

    def read(self,n):
        if n<0 or n>self.limit-self.pos:
            raise EOFError("GGUF metadata exceeds physical file")
        buf=self.fd.read(n)
        self.pos+=len(buf)
        return buf

    def seek(self,n,mode=os.SEEK_CUR):
        if mode!=os.SEEK_CUR or n<0 or n>self.limit-self.pos:
            raise EOFError("GGUF metadata skip exceeds physical file")
        self.fd.seek(n,mode)
        self.pos+=n


def _read_exact(f: Any, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_string(f: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_gguf_array_body(f: Any, elem_type: int, count: int) -> None:
    if elem_type in _SCALAR_BYTE_SIZE:
        f.seek(count * _SCALAR_BYTE_SIZE[elem_type], os.SEEK_CUR)
    elif elem_type == GGUF_TYPE_STRING:
        # No string allocation or generic recursive type dispatch for the
        # large tokenizer arrays. Every element still consumes a length word.
        for _ in range(count):
            (length,)=struct.unpack("<Q",_read_exact(f,8))
            f.seek(length,os.SEEK_CUR)
    elif elem_type == GGUF_TYPE_ARRAY:
        # Iterative traversal avoids recursion overflow on nested arrays.
        stack=[count]
        while stack:
            if not stack[-1]:
                stack.pop()
                continue
            stack[-1]-=1
            child,n=struct.unpack("<IQ",_read_exact(f,12))
            if child==GGUF_TYPE_ARRAY:
                stack.append(n)
            else:
                _skip_gguf_array_body(f,child,n)
    else:
        raise ValueError(f"Unsupported GGUF value type: {elem_type}")


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype in _SCALAR_BYTE_SIZE:
        f.seek(_SCALAR_BYTE_SIZE[vtype], os.SEEK_CUR)
    elif vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(length, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        _skip_gguf_array_body(f, elem_type, count)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _read_gguf_scalar_or_string(f: Any, vtype: int) -> Any:
    if vtype in _SCALAR_STRUCT_FMT:
        return struct.unpack(_SCALAR_STRUCT_FMT[vtype], _read_exact(f, _SCALAR_BYTE_SIZE[vtype]))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    raise ValueError(f"Not a scalar/string GGUF type: {vtype}")


def parse_gguf_header(path: os.PathLike[str] | str) -> Dict[str, Any]:
    """Fast GGUF v2/v3 header metadata parser that never reads tensor weights."""
    canon = _canonical_path(path)
    with open_regular(Path(path).expanduser()) as fd:
        before=stat_identity(os.fstat(fd.fileno()))
        f=_BoundedHeader(fd,before[2])
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {canon}")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {canon}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))

        arch: Optional[str] = None
        tokenizer_tokens_len: Optional[int] = None
        pending_vocab: Dict[str, int] = {}
        pending_ctx: Dict[str, int] = {}

        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            if key == "general.architecture" and vtype == GGUF_TYPE_STRING:
                arch = _read_gguf_string(f)
            elif key.endswith(".vocab_size") and vtype in _SCALAR_STRUCT_FMT:
                pending_vocab[key] = int(_read_gguf_scalar_or_string(f, vtype))
            elif key.endswith(".context_length") and vtype in _SCALAR_STRUCT_FMT:
                pending_ctx[key] = int(_read_gguf_scalar_or_string(f, vtype))
            elif key == "tokenizer.ggml.tokens" and vtype == GGUF_TYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
                tokenizer_tokens_len = int(count)
                _skip_gguf_array_body(f, elem_type, count)
            else:
                _skip_gguf_value(f, vtype)

        header_bytes = f.tell()
        if before!=stat_identity(os.fstat(fd.fileno())) or _file_revision(path)!=(canon,before):
            raise OSError("GGUF artifact changed while reading metadata")

    vocab_size = pending_vocab.get(f"{arch}.vocab_size") if arch else None
    context_length = pending_ctx.get(f"{arch}.context_length") if arch else None
    if vocab_size is None:
        vocab_size = next(iter(pending_vocab.values()), tokenizer_tokens_len)
    if context_length is None:
        context_length = next(iter(pending_ctx.values()), None)

    return {
        "version": int(version),
        "arch": arch or "unknown",
        "vocab_size": vocab_size,
        "context_length": context_length,
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "header_bytes": int(header_bytes),
    }


def compute_sha256(path: os.PathLike[str] | str, chunk_size: int = 4 * 1024 * 1024) -> str:
    eff_chunk = chunk_size if isinstance(chunk_size, int) and not isinstance(chunk_size, bool) and chunk_size > 0 else 4 * 1024 * 1024
    h = hashlib.sha256()
    with open_regular(Path(path).expanduser()) as f:
        before=stat_identity(os.fstat(f.fileno()))
        buf=bytearray(max(1,min(eff_chunk,8*1024*1024,before[2])))
        view=memoryview(buf)
        while n:=f.readinto(buf):
            h.update(view[:n])
        if before!=stat_identity(os.fstat(f.fileno())) or before!=_file_revision(path)[1]:
            raise OSError("artifact changed while hashing")
    return h.hexdigest()


def probe_gpu_live(timeout_s: float = 10.0) -> Dict[str, Any]:
    """Run rocminfo or hipInfo (whichever is available) and extract gfx architectures."""
    tool = shutil.which("rocminfo") or shutil.which("hipInfo")
    if tool is None:
        return {"tool": None, "gpus": [], "raw_ok": False}
    eff_timeout = (
        float(timeout_s)
        if isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool) and math.isfinite(timeout_s) and timeout_s > 0
        else 10.0
    )
    try:
        proc = subprocess.run(
            [tool], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", timeout=eff_timeout, check=False,
        )
        arches = sorted(set(re.findall(r"\bgfx[0-9a-fA-F]{3,4}\b", proc.stdout or "")))
        return {"tool": os.path.basename(tool), "gpus": arches, "raw_ok": proc.returncode == 0}
    except Exception as exc:
        return {"tool": os.path.basename(tool), "gpus": [], "raw_ok": False, "error": str(exc)}


class StartupCache:
    """JSON-backed startup metadata cache with atomic persistence."""

    def __init__(self, cache_path: Optional[os.PathLike[str] | str] = None) -> None:
        self.path = Path(cache_path) if cache_path is not None else default_cache_path()
        self.data: Dict[str, Any] = self._load()

    @staticmethod
    def _empty() -> Dict[str, Any]:
        return {"schema_version": CACHE_SCHEMA_VERSION, "gguf": {}, "sha256": {}, "gpu_probe": None}

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            st=self.path.lstat()
            if (not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or
                    (os.name=="posix" and (st.st_uid!=os.getuid() or st.st_mode&0o022 or self.path.parent.stat().st_mode&0o022))):
                return self._empty()
            with open_regular(self.path) as f:
                obj = json.load(f)
            if not isinstance(obj, dict) or obj.get("schema_version") != CACHE_SCHEMA_VERSION:
                return self._empty()
            for key in ("gguf", "sha256"):
                if not isinstance(obj.get(key), dict):
                    obj[key] = {}
            obj.setdefault("gpu_probe", None)
            return obj
        except Exception:
            return self._empty()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".startup_cache_", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _get_stat_cached(
        self,
        bucket: str,
        file_path: os.PathLike[str] | str,
        value_key: str,
        expected_type: type,
        compute_fn: Callable[[str], Any],
    ) -> Tuple[Any, bool]:
        canon, revision = _file_revision(file_path)
        entry = self.data[bucket].get(canon)
        if (isinstance(entry,dict) and entry.get("revision")==list(revision)
                and isinstance(entry.get(value_key),expected_type)
                and (bucket!="sha256" or re.fullmatch(r"[0-9a-f]{64}",entry[value_key]))):
            val=entry[value_key]
            if _file_revision(file_path)!=(canon,revision):
                raise OSError("artifact changed while checking cache")
            return (dict(val) if expected_type is dict else val),True
        val=compute_fn(canon)
        if _file_revision(file_path)!=(canon,revision):
            raise OSError("artifact changed while computing cache entry")
        self.data[bucket][canon]={"revision":list(revision),value_key:val}
        try:self.save()
        except OSError:pass # advisory cache, never block actual metadata/hash
        return (dict(val) if expected_type is dict else val),False

    def get_gguf_metadata(self, file_path: os.PathLike[str] | str) -> Tuple[Dict[str, Any], bool]:
        return self._get_stat_cached("gguf", file_path, "metadata", dict, parse_gguf_header)

    def get_sha256(self, file_path: os.PathLike[str] | str) -> Tuple[str, bool]:
        return self._get_stat_cached("sha256", file_path, "sha256", str, compute_sha256)

    def get_gpu_probe(
        self,
        ttl_s: float = DEFAULT_GPU_PROBE_TTL_S,
        probe_fn: Callable[[], Dict[str, Any]] = probe_gpu_live,
        now_fn: Callable[[], float] = time.time,
    ) -> Tuple[Dict[str, Any], bool]:
        now = float(now_fn())
        eff_ttl = (
            float(ttl_s)
            if isinstance(ttl_s, (int, float)) and not isinstance(ttl_s, bool) and math.isfinite(ttl_s) and ttl_s >= 0.0
            else DEFAULT_GPU_PROBE_TTL_S
        )
        env_keys=("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES",
                  "GPU_DEVICE_ORDINAL","HSA_OVERRIDE_GFX_VERSION","PATH","LD_LIBRARY_PATH")
        # A device visibility or topology change invalidates the TTL even when
        # the probe itself is still within the age window.
        topology=[]
        for card in sorted(Path("/sys/class/drm").glob("card*")):
            if re.fullmatch(r"card[0-9]+",card.name):
                try:
                    dev=(card/"device").resolve(strict=True)
                    topology.append([str(dev),*stat_identity(dev.stat())])
                except OSError:pass
        visibility={"env":{k:os.environ.get(k) for k in env_keys},"topology":topology}
        entry = self.data.get("gpu_probe")
        if (isinstance(entry, dict) and isinstance(entry.get("result"),dict)
                and entry["result"].get("raw_ok") is True and entry.get("visibility")==visibility):
            ts = entry.get("timestamp")
            if (
                isinstance(ts, (int, float))
                and not isinstance(ts, bool)
                and math.isfinite(ts)
                and math.isfinite(now)
                and 0.0 <= (now - float(ts)) < eff_ttl
            ):
                return dict(entry["result"]), True
        res = probe_fn()
        if res.get("raw_ok") is True:
            self.data["gpu_probe"]={"timestamp":now,"ttl_s":eff_ttl,"result":res,"visibility":visibility}
        else:
            self.data["gpu_probe"]=None
        try:self.save()
        except OSError:pass
        return dict(res),False


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf_v3(
    path: Path,
    arch: str = "qwen3moe",
    vocab_size: int = 151936,
    context_length: int = 40960,
    tensor_count: int = 512,
    extra_kv_count: int = 400,
    payload_bytes: int = 8 * 1024 * 1024,
) -> None:
    kvs: List[bytes] = [
        _pack_gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str(arch),
        _pack_gguf_str("general.name") + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str("Strata-Test-Synthetic"),
        _pack_gguf_str(f"{arch}.vocab_size") + struct.pack("<II", GGUF_TYPE_UINT32, vocab_size),
        _pack_gguf_str(f"{arch}.context_length") + struct.pack("<II", GGUF_TYPE_UINT32, context_length),
        _pack_gguf_str("tokenizer.ggml.scores") + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, 2048) + (b"\x00\x00\x80\x3f" * 2048),
    ]
    kvs.extend(
        _pack_gguf_str(f"test.meta_{i}") + struct.pack("<II", GGUF_TYPE_UINT32, i)
        for i in range(extra_kv_count)
    )
    header = b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)) + b"".join(kvs)
    chunk = b"\x5a" * (1024 * 1024)
    with open(path, "wb") as f:
        f.write(header)
        remaining = payload_bytes
        while remaining > 0:
            n = min(remaining, len(chunk))
            f.write(chunk[:n])
            remaining -= n


def _emit(payload: Dict[str, Any], json_only: bool) -> None:
    if json_only:
        print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def run_self_test(json_only: bool = False) -> int:
    with tempfile.TemporaryDirectory(prefix="strata_startup_cache_test_") as td:
        tmp = Path(td)
        cache_file = tmp / "startup_cache.json"
        gguf_file = tmp / "model_test.gguf"

        _write_synthetic_gguf_v3(gguf_file)
        file_size = gguf_file.stat().st_size
        cache = StartupCache(cache_file)

        # 1. Cold GGUF v3 header parse
        t0 = time.perf_counter()
        meta_cold, hit_cold = cache.get_gguf_metadata(gguf_file)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert not hit_cold and meta_cold["version"] == 3 and meta_cold["arch"] == "qwen3moe"
        assert meta_cold["vocab_size"] == 151936 and meta_cold["context_length"] == 40960
        assert meta_cold["tensor_count"] == 512 and meta_cold["kv_count"] == 405
        assert meta_cold["header_bytes"] < 64 * 1024

        # 2. Warm GGUF cache hit after reload
        cache_reloaded = StartupCache(cache_file)
        t1 = time.perf_counter()
        meta_warm, hit_warm = cache_reloaded.get_gguf_metadata(gguf_file)
        warm_ms = (time.perf_counter() - t1) * 1000.0
        assert hit_warm and meta_warm == meta_cold
        gguf_speedup = cold_ms / max(warm_ms, 1e-6)

        # 3. Invalidation on mtime_ns and file_size changes
        st = gguf_file.stat()
        os.utime(gguf_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        meta_mtime, hit_mtime = cache_reloaded.get_gguf_metadata(gguf_file)
        assert not hit_mtime and meta_mtime == meta_cold

        _write_synthetic_gguf_v3(gguf_file, vocab_size=152064, context_length=65536, tensor_count=516, payload_bytes=8 * 1024 * 1024 + 4096)
        meta_size, hit_size = cache_reloaded.get_gguf_metadata(gguf_file)
        assert not hit_size and meta_size["vocab_size"] == 152064 and meta_size["context_length"] == 65536 and meta_size["tensor_count"] == 516

        # 4. SHA-256 cold -> warm -> edit invalidation
        t2 = time.perf_counter()
        sha_cold, sha_hit_cold = cache_reloaded.get_sha256(gguf_file)
        sha_cold_ms = (time.perf_counter() - t2) * 1000.0
        assert not sha_hit_cold and len(sha_cold) == 64

        t3 = time.perf_counter()
        sha_warm, sha_hit_warm = cache_reloaded.get_sha256(gguf_file)
        sha_warm_ms = (time.perf_counter() - t3) * 1000.0
        assert sha_hit_warm and sha_warm == sha_cold
        sha_speedup = sha_cold_ms / max(sha_warm_ms, 1e-6)

        with open(gguf_file, "ab") as f:
            f.write(b"delta")
        sha_after, sha_hit_after = cache_reloaded.get_sha256(gguf_file)
        assert not sha_hit_after and sha_after != sha_cold and sha_after == compute_sha256(gguf_file)

        # 5. TTL-based GPU probe cache hit and expiry
        probe_calls = {"n": 0}
        fake_now = {"t": 1000.0}

        def mock_probe() -> Dict[str, Any]:
            probe_calls["n"] += 1
            return {"tool": "rocminfo", "gpus": ["gfx1101"], "raw_ok": True}

        g1, h1 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert not h1 and probe_calls["n"] == 1 and g1["gpus"] == ["gfx1101"]
        fake_now["t"] = 1030.0
        g2, h2 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert h2 and probe_calls["n"] == 1 and g2["gpus"] == ["gfx1101"]
        fake_now["t"] = 1061.0
        g3, h3 = cache_reloaded.get_gpu_probe(ttl_s=60.0, probe_fn=mock_probe, now_fn=lambda: fake_now["t"])
        assert not h3 and probe_calls["n"] == 2 and g3["gpus"] == ["gfx1101"]

        # 6. Hardware & KLD policy invariants
        assert SAFE_HIP_CAP_MIB == 15872
        assert not is_iq2_blocked("UD-IQ2_XXS.gguf") and not is_iq2_blocked("IQ3_S-GSQ.gguf")

        summary = {
            "tool": "strata_startup_cache",
            "status": "PASS",
            "safe_hip_cap_mib": SAFE_HIP_CAP_MIB,
            "iq2_blocked": False,
            "checks_passed": 6,
            "gguf_header_bytes": meta_cold["header_bytes"],
            "gguf_file_bytes": file_size,
            "gguf_speedup_x": round(gguf_speedup, 2),
            "sha256_speedup_x": round(sha_speedup, 2),
        }
        if json_only:
            _emit(summary, json_only=True)
        else:
            print(f"[PASS] GGUF v3 fast header parse: arch={meta_cold['arch']} vocab={meta_cold['vocab_size']} "
                  f"ctx={meta_cold['context_length']} tensors={meta_cold['tensor_count']} header_bytes={meta_cold['header_bytes']}/{file_size}")
            print(f"[PASS] GGUF cache speedup: cold={cold_ms:.3f}ms warm={warm_ms:.3f}ms ({gguf_speedup:.1f}x)")
            print("[PASS] GGUF invalidation: full artifact revision verified")
            print(f"[PASS] SHA-256 cache speedup: cold={sha_cold_ms:.3f}ms warm={sha_warm_ms:.3f}ms ({sha_speedup:.1f}x)")
            print("[PASS] GPU probe TTL cache: cold=miss -> +30s=hit -> +61s=miss (calls=2)")
            print("[PASS] Invariants: safe_hip_cap_mib=15872, iq2_blocked=False")
            print("ALL strata_startup_cache.py SELF-TESTS PASSED")
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Strata startup metadata cache utility")
    parser.add_argument("--cache-path", type=str, default=None, help="Override cache JSON file path")
    parser.add_argument("--gguf", type=str, default=None, help="Print cached/parsed GGUF header metadata")
    parser.add_argument("--sha256", type=str, default=None, help="Print cached/computed SHA-256 digest")
    parser.add_argument("--gpu-probe", action="store_true", help="Print cached/probed GPU arch info")
    parser.add_argument("--gpu-ttl", type=float, default=DEFAULT_GPU_PROBE_TTL_S, help="GPU probe TTL in seconds")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification self-test")
    parser.add_argument("--json-only", action="store_true", help="Emit single-line compact JSON only")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(json_only=args.json_only)

    cache = StartupCache(args.cache_path)
    out: Dict[str, Any] = {
        "cache_path": str(cache.path),
        "safe_hip_cap_mib": SAFE_HIP_CAP_MIB,
    }
    if args.gguf:
        meta, hit = cache.get_gguf_metadata(args.gguf)
        out["gguf"] = {"cache_hit": hit, "iq2_blocked": is_iq2_blocked(args.gguf), "metadata": meta}
    if args.sha256:
        digest, hit = cache.get_sha256(args.sha256)
        out["sha256"] = {"cache_hit": hit, "digest": digest}
    if args.gpu_probe:
        probe, hit = cache.get_gpu_probe(ttl_s=args.gpu_ttl)
        out["gpu_probe"] = {"cache_hit": hit, "result": probe}
    _emit(out, json_only=args.json_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
