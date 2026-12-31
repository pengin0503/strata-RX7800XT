"""Model-free Linux qualification controls, including stat-preserving replacements."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kfd_unified_bench as kfd
import rx7800xt_fast_board_loop as board


class Fingerprints(unittest.TestCase):
    def test_same_size_restored_mtime_never_reuses_stale_quant(self):
        with tempfile.TemporaryDirectory() as d:
            f, cache = Path(d)/"weights", Path(d)/"cache"
            for replace in (False, True):
                with self.subTest(replace=replace):
                    f.write_bytes(b"AAAA")
                    old = f.stat()
                    original = kfd.sha256_file_cached(f, cache_path=cache)
                    target = f.with_suffix(".new") if replace else f
                    target.write_bytes(b"BBBB")
                    os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns))
                    if replace:
                        target.replace(f)
                    fresh = kfd.sha256_file_cached(f, cache_path=cache)
                    self.assertNotEqual(original, fresh)
                    self.assertEqual(fresh, hashlib.sha256(b"BBBB").hexdigest())

    def test_board_reports_full_identity_not_just_equal_header(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a, b = d/"new.gguf", d/"draft.gguf"
            head = b"h" * board.MODEL_HEAD_HASH_BYTES
            a.write_bytes(head + b"a")
            b.write_bytes(head + b"b")
            r = board.run_board_loop(board.LoopConfig(mock_runner=True, mode="smoke",
                    model=str(a), drafter=str(b), out_dir=str(d)), os_env={},
                    gpu_probe=board.GpuSnapshot, swap_probe=board.SwapSnapshot)
            p = r["provenance"]
            self.assertEqual(p["model_sha256_head"], p["drafter_sha256_head"])
            self.assertEqual(p["model_sha256"], hashlib.sha256(head+b"a").hexdigest())
            self.assertEqual(p["drafter_sha256"], hashlib.sha256(head+b"b").hexdigest())
            self.assertFalse(r["release_gate_eligible"])

    def test_cache_hits_skip_payload_and_bad_cache_falls_back(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            f, cache = Path(d)/"model", Path(d)/"cache"
            f.write_bytes(b"abcd")
            one = af.fingerprint(f, cache_path=cache)
            with patch.object(af, "_hash_stream", side_effect=AssertionError("unnecessary re-read")):
                two = af.fingerprint(f, cache_path=cache)
            self.assertFalse(one.cache_hit)
            self.assertTrue(two.cache_hit)
            self.assertEqual(one.sha256, two.sha256)
            cache.write_bytes(b"invalid former cache")
            three = af.fingerprint(f, cache_path=cache)
            self.assertFalse(three.cache_hit)
            self.assertEqual(one.sha256, three.sha256)

    def test_replacement_during_hash_is_rejected_not_cached(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            f, cache = Path(d)/"model", Path(d)/"cache"
            f.write_bytes(b"before")
            real = af._hash_stream
            def race(fd):
                res = real(fd)
                tmp = f.with_suffix(".new")
                tmp.write_bytes(b"after!")
                tmp.replace(f)
                return res
            with patch.object(af, "_hash_stream", side_effect=race), self.assertRaises(OSError):
                af.fingerprint(f, cache_path=cache)
            self.assertEqual(af.fingerprint(f, cache_path=cache).sha256,
                             hashlib.sha256(b"after!").hexdigest())

if __name__ == "__main__":
    unittest.main()
