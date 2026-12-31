#!/usr/bin/env python3
"""Direct unit tests for tools/strata_startup_cache.py (startup metadata cache).

Pins GGUF v2/v3 header parsing and skip boundaries, streaming SHA-256 caching,
(canonical path, size, mtime_ns) invalidation, and GPU probe TTL boundary rules.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strata_startup_cache as sc  # noqa: E402

STR = sc.GGUF_TYPE_STRING
ARR = sc.GGUF_TYPE_ARRAY
U32 = sc.GGUF_TYPE_UINT32
F32 = sc.GGUF_TYPE_FLOAT32


def pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv(key: str, vtype: int, payload: bytes) -> bytes:
    return pack_str(key) + struct.pack("<I", vtype) + payload


def make_gguf(
    path: Path,
    *,
    version: int = 3,
    arch: str = "qwen3moe",
    vocab_size: int = 151936,
    context_length: int = 40960,
    tensor_count: int = 7,
    tokens: tuple[str, ...] | None = None,
    arch_kvs: tuple[tuple[str, int, int], ...] = (),
    extra_kvs: tuple[bytes, ...] = (),
    payload: bytes = b"WEIGHTS_NOT_PART_OF_HEADER",
) -> Path:
    """Build a small GGUF file with a deterministic, self-described header."""
    kvs: list[bytes] = []
    if arch is not None:
        kvs.append(kv("general.architecture", STR, pack_str(arch)))
    if vocab_size is not None:
        kvs.append(kv(f"{arch}.vocab_size", U32, struct.pack("<I", vocab_size)))
    if context_length is not None:
        kvs.append(kv(f"{arch}.context_length", U32, struct.pack("<I", context_length)))
    for key, vt, val in arch_kvs:
        kvs.append(kv(key, vt, struct.pack("<I", val)))
    if tokens is not None:
        body = b"".join(pack_str(t) for t in tokens)
        kvs.append(kv("tokenizer.ggml.tokens", ARR, struct.pack("<IQ", STR, len(tokens)) + body))
    kvs.extend(extra_kvs)
    header = b"GGUF" + struct.pack("<IQQ", version, tensor_count, len(kvs)) + b"".join(kvs)
    path.write_bytes(header + payload)
    return path


class PolicyAndPathTests(unittest.TestCase):
    def test_metadata_cache_never_blocks_quantization_by_filename(self) -> None:
        for name in ("UD-IQ2_XXS.gguf","iq2_m","model-IQ2_K.gguf","IQ3_S","Q4_K_M",""):
            with self.subTest(name=name):
                self.assertFalse(sc.is_iq2_blocked(name))

    def test_default_cache_path_env_precedence(self) -> None:
        with mock.patch.dict(os.environ, {"STRATA_STARTUP_CACHE": "~/custom/cache.json"}, clear=False):
            self.assertEqual(sc.default_cache_path(), Path.home() / "custom" / "cache.json")
        env = {k: v for k, v in os.environ.items()
               if k not in ("STRATA_STARTUP_CACHE", "XDG_CACHE_HOME")}
        env["XDG_CACHE_HOME"] = "/tmp/xdg-startup"
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(sc.default_cache_path(), Path("/tmp/xdg-startup/strata/startup_cache.json"))
        env.pop("XDG_CACHE_HOME")
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(sc.default_cache_path(), Path.home() / ".cache" / "strata" / "startup_cache.json")

    def test_stat_key_canonicalizes_relative_and_symlink_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real = root / "real.gguf"
            real.write_bytes(b"GGUF" + b"\0" * 100)
            link = root / "alias.gguf"
            link.symlink_to(real)
            canon1, size1, mt1 = sc._file_stat_key(real)
            canon2, size2, mt2 = sc._file_stat_key(link)
            self.assertEqual((canon1, size1, mt1), (canon2, size2, mt2))
            self.assertEqual(canon1, str(real.resolve()))


class HeaderParseTests(unittest.TestCase):
    def test_v2_and_v3_minimal_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for version in (2, 3):
                path = make_gguf(Path(td) / f"v{version}.gguf", version=version)
                meta = sc.parse_gguf_header(path)
                self.assertEqual(meta["version"], version)
                self.assertEqual(meta["arch"], "qwen3moe")
                self.assertEqual(meta["vocab_size"], 151936)
                self.assertEqual(meta["context_length"], 40960)
                self.assertEqual(meta["tensor_count"], 7)
                self.assertEqual(meta["kv_count"], 3)
                self.assertEqual(meta["header_bytes"], path.stat().st_size - len(b"WEIGHTS_NOT_PART_OF_HEADER"))

    def test_invalid_magic_version_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_magic = Path(td) / "bad_magic.gguf"
            bad_magic.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
            with self.assertRaisesRegex(ValueError, "Invalid GGUF magic"):
                sc.parse_gguf_header(bad_magic)

            for version in (1, 4):
                bad_ver = Path(td) / f"v{version}.gguf"
                bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", version, 0, 0))
                with self.subTest(version=version):
                    with self.assertRaisesRegex(ValueError, "Unsupported GGUF version"):
                        sc.parse_gguf_header(bad_ver)

            truncated = Path(td) / "short.gguf"
            truncated.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + pack_str("general.architecture"))
            with self.assertRaises(EOFError):
                sc.parse_gguf_header(truncated)

            bad_type = Path(td) / "bad_type.gguf"
            bad_type.write_bytes(
                b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
                + kv("misc.unknown", 99, b"")
            )
            with self.assertRaisesRegex(ValueError, "Unsupported GGUF value type"):
                sc.parse_gguf_header(bad_type)

    def test_truncated_skipped_final_metadata_never_claims_header(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"broken.gguf"
            for payload in (
                kv("misc.last",STR,struct.pack("<Q",2**63)),
                kv("misc.last",ARR,struct.pack("<IQ",U32,2**62)),
                kv("misc.last",ARR,struct.pack("<IQ",STR,2)+pack_str("only-one")),
            ):
                path.write_bytes(b"GGUF"+struct.pack("<IQQ",3,1,1)+payload)
                with self.assertRaises(EOFError):sc.parse_gguf_header(path)

    def test_string_array_skip_and_fallback_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # No arch-scoped vocab_size/context_length: fall back to tokenizer array length
            # and the first *.context_length key seen.
            path = make_gguf(
                Path(td) / "tokens.gguf",
                vocab_size=None,
                context_length=None,
                tokens=("<|pad|>", "<|eos|>", "<|im_start|>"),
                arch_kvs=(("llama.context_length", U32, 8192),),
                extra_kvs=(
                    kv("tokenizer.ggml.scores", ARR, struct.pack("<IQ", F32, 3) + struct.pack("<fff", 1.0, 2.0, 3.0)),
                    kv("general.file_type", U32, struct.pack("<I", 17)),
                ),
            )
            meta = sc.parse_gguf_header(path)
            self.assertEqual(meta["vocab_size"], 3)
            self.assertEqual(meta["context_length"], 8192)
            self.assertEqual(meta["kv_count"], 5)
            # Parsing must stop before the payload (i.e. array bodies were skipped, not scanned).
            self.assertEqual(meta["header_bytes"], path.stat().st_size - len(b"WEIGHTS_NOT_PART_OF_HEADER"))

    def test_arch_specific_keys_win_over_other_arch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = make_gguf(
                Path(td) / "arch.gguf",
                arch="qwen3moe",
                vocab_size=151936,
                context_length=40960,
                arch_kvs=(
                    ("llama.vocab_size", U32, 128256),
                    ("llama.context_length", U32, 131072),
                ),
            )
            meta = sc.parse_gguf_header(path)
            self.assertEqual(meta["vocab_size"], 151936)
            self.assertEqual(meta["context_length"], 40960)

    def test_unknown_arch_reports_unknown_and_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = make_gguf(Path(td) / "noarch.gguf", arch=None, vocab_size=None, context_length=None)
            meta = sc.parse_gguf_header(path)
            self.assertEqual(meta["arch"], "unknown")
            self.assertIsNone(meta["vocab_size"])
            self.assertIsNone(meta["context_length"])


class Sha256Tests(unittest.TestCase):
    def test_known_digest_and_chunk_size_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "blob.bin"
            data = bytes(range(256)) * 40
            path.write_bytes(data)
            want = hashlib.sha256(data).hexdigest()
            self.assertEqual(sc.compute_sha256(path), want)
            self.assertEqual(sc.compute_sha256(path, chunk_size=7), want)
            for bad_chunk in (0, -4, 1.5, True, False, None, "1024"):
                with self.subTest(chunk_size=bad_chunk):
                    self.assertEqual(sc.compute_sha256(path, chunk_size=bad_chunk), want)


class StartupCacheTests(unittest.TestCase):
    def test_load_recovers_from_corrupt_or_wrong_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cache.json"
            self.assertEqual(sc.StartupCache(path).data, sc.StartupCache._empty())

            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(sc.StartupCache(path).data, sc.StartupCache._empty())

            path.write_text(json.dumps({"schema_version": 999, "gguf": {"x": 1}}), encoding="utf-8")
            self.assertEqual(sc.StartupCache(path).data, sc.StartupCache._empty())

            path.write_text(json.dumps({"schema_version": sc.CACHE_SCHEMA_VERSION, "gguf": [], "sha256": 5, "note": "keep"}), encoding="utf-8")
            data = sc.StartupCache(path).data
            self.assertEqual(data["gguf"], {})
            self.assertEqual(data["sha256"], {})
            self.assertIsNone(data["gpu_probe"])
            self.assertEqual(data["note"], "keep")

    def test_save_is_atomic_and_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "cache.json"
            cache = sc.StartupCache(path)
            cache.data["extra"] = 1
            cache.save()
            self.assertEqual(list(Path(td).glob("**/.startup_cache_*.tmp")), [])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cache.data)
            self.assertEqual(path.read_text(encoding="utf-8").index('"extra"')
                             < path.read_text(encoding="utf-8").index('"gguf"'), True)

    def test_gguf_and_sha_cold_warm_and_stat_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = make_gguf(root / "model.gguf")
            cache_file = root / "cache.json"
            cache = sc.StartupCache(cache_file)

            meta, hit = cache.get_gguf_metadata(model)
            self.assertFalse(hit)
            self.assertEqual(meta["vocab_size"], 151936)
            self.assertEqual(cache_file.exists(), True)

            reloaded = sc.StartupCache(cache_file)
            meta2, hit2 = reloaded.get_gguf_metadata(model)
            self.assertTrue(hit2)
            self.assertEqual(meta2, meta)

            digest, sha_hit = reloaded.get_sha256(model)
            self.assertFalse(sha_hit)
            self.assertEqual(digest, hashlib.sha256(model.read_bytes()).hexdigest())
            digest2, sha_hit2 = sc.StartupCache(cache_file).get_sha256(model)
            self.assertTrue(sha_hit2)
            self.assertEqual(digest2, digest)

            # mtime_ns invalidation alone (same size).
            st = model.stat()
            os.utime(model, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
            m3, h3 = reloaded.get_gguf_metadata(model)
            self.assertFalse(h3)
            self.assertEqual(m3, meta)
            d3, sh3 = reloaded.get_sha256(model)
            self.assertFalse(sh3)
            self.assertEqual(d3, digest)

            # Size invalidation with new content.
            model.write_bytes(model.read_bytes() + b"delta")
            m4, h4 = reloaded.get_gguf_metadata(model)
            self.assertFalse(h4)
            d4, sh4 = reloaded.get_sha256(model)
            self.assertFalse(sh4)
            self.assertNotEqual(d4, digest)
            self.assertEqual(d4, hashlib.sha256(model.read_bytes()).hexdigest())

    def test_same_size_and_restored_mtime_cannot_reuse_stale_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=make_gguf(root/"model.gguf",vocab_size=111)
            cache=sc.StartupCache(root/"cache.json")
            old,_=cache.get_sha256(p);cache.get_gguf_metadata(p)
            st=p.stat()
            make_gguf(p,vocab_size=222)
            os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
            meta,hit=cache.get_gguf_metadata(p);fresh,sha_hit=cache.get_sha256(p)
            self.assertFalse(hit);self.assertFalse(sha_hit)
            self.assertEqual(meta["vocab_size"],222);self.assertNotEqual(old,fresh)

    def test_mutation_during_metadata_read_is_not_published(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=make_gguf(root/"model.gguf")
            cache=sc.StartupCache(root/"cache.json");real=sc.parse_gguf_header
            def mutate(path):
                result=real(path);make_gguf(p,vocab_size=222)
                return result
            with mock.patch.object(sc,"parse_gguf_header",side_effect=mutate),self.assertRaises(OSError):
                cache.get_gguf_metadata(p)
            self.assertEqual(cache.get_gguf_metadata(p)[0]["vocab_size"],222)

    def test_gpu_probe_failure_and_visibility_change_are_not_cache_hits(self):
        with tempfile.TemporaryDirectory() as td:
            cache=sc.StartupCache(Path(td)/"cache.json")
            with mock.patch.dict(os.environ,{"ROCR_VISIBLE_DEVICES":"0"}):
                bad={"raw_ok":False,"gpus":[]}
                self.assertFalse(cache.get_gpu_probe(probe_fn=lambda:bad)[1])
                good={"raw_ok":True,"gpus":["gfx1101"]}
                self.assertFalse(cache.get_gpu_probe(probe_fn=lambda:good)[1])
                self.assertTrue(cache.get_gpu_probe(probe_fn=lambda:good)[1])
            with mock.patch.dict(os.environ,{"ROCR_VISIBLE_DEVICES":"1"}):
                self.assertFalse(cache.get_gpu_probe(probe_fn=lambda:good)[1])

    def test_symlink_target_swap_invalidates_canonical_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = make_gguf(root / "a.gguf", vocab_size=111)
            b = make_gguf(root / "b.gguf", vocab_size=222)
            link = root / "current.gguf"
            link.symlink_to(a)
            cache = sc.StartupCache(root / "cache.json")
            meta_a, hit_a = cache.get_gguf_metadata(link)
            self.assertFalse(hit_a)
            self.assertEqual(meta_a["vocab_size"], 111)

            link.unlink()
            link.symlink_to(b)
            meta_b, hit_b = cache.get_gguf_metadata(link)
            self.assertFalse(hit_b)
            self.assertEqual(meta_b["vocab_size"], 222)

    def test_gpu_probe_ttl_boundaries_and_entry_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = sc.StartupCache(Path(td) / "cache.json")
            calls = {"n": 0}
            now = {"t": 1000.0}

            def probe() -> dict[str, object]:
                calls["n"] += 1
                return {"tool": "rocminfo", "gpus": ["gfx1101"], "raw_ok": True}

            clock = lambda: now["t"]
            res, hit = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(hit)
            self.assertEqual(res["gpus"], ["gfx1101"])
            self.assertEqual(calls["n"], 1)
            self.assertEqual(cache.data["gpu_probe"]["ttl_s"], 60.0)

            now["t"] = 1059.999999
            res2, hit2 = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertTrue(hit2)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(res2, res)

            # Exact TTL expiry: `(now - ts) < eff_ttl` is strict.
            now["t"] = 1060.0
            res3, hit3 = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(hit3)
            self.assertEqual(calls["n"], 2)

            # Zero TTL never hits.
            res4, hit4 = cache.get_gpu_probe(ttl_s=0.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(hit4)
            self.assertEqual(calls["n"], 3)
            res5, hit5 = cache.get_gpu_probe(ttl_s=0.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(hit5)
            self.assertEqual(calls["n"], 4)

            # Invalid TTLs fall back to DEFAULT_GPU_PROBE_TTL_S: a fresh cached entry
            # still hits, while an entry past the default TTL is replaced.
            for bad_ttl in (-1.0, True, False, float("nan"), float("inf"), "60", None):
                with self.subTest(ttl=bad_ttl):
                    now["t"] += sc.DEFAULT_GPU_PROBE_TTL_S + 1.0
                    _, h = cache.get_gpu_probe(ttl_s=bad_ttl, probe_fn=probe, now_fn=clock)
                    self.assertFalse(h)
                    self.assertEqual(cache.data["gpu_probe"]["ttl_s"], sc.DEFAULT_GPU_PROBE_TTL_S)
                    now["t"] += sc.DEFAULT_GPU_PROBE_TTL_S - 1.0
                    _, h2 = cache.get_gpu_probe(ttl_s=bad_ttl, probe_fn=probe, now_fn=clock)
                    self.assertTrue(h2)

            # Corrupt cached result or timestamp forces a fresh probe.
            cache.data["gpu_probe"] = {"timestamp": now["t"], "ttl_s": 60.0, "result": "bad"}
            _, h = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(h)
            cache.data["gpu_probe"] = {"timestamp": True, "ttl_s": 60.0, "result": {"gpus": []}}
            _, h = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(h)
            cache.data["gpu_probe"] = {"timestamp": float("nan"), "ttl_s": 60.0, "result": {"gpus": []}}
            _, h = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=clock)
            self.assertFalse(h)
            # Non-finite clock also forces re-probe.
            cache.data["gpu_probe"] = {"timestamp": now["t"], "ttl_s": 60.0, "result": {"gpus": ["gfx1101"]}}
            _, h = cache.get_gpu_probe(ttl_s=60.0, probe_fn=probe, now_fn=lambda: float("inf"))
            self.assertFalse(h)


if __name__ == "__main__":
    unittest.main()
