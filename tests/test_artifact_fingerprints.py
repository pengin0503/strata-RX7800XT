"""Model-free Linux qualification controls, including stat-preserving replacements."""
import hashlib
import os
import sqlite3
import subprocess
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

    def test_split_model_all_shards_ordered_and_missing_checked_before_hash(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            a, b = (Path(d)/f"model-{i:05d}-of-00002.GGUF" for i in (1, 2))
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            x = af.fingerprint_group(a, split_gguf=True, cache_path=None)
            y = af.fingerprint_group(b, split_gguf=True, cache_path=None)
            self.assertEqual(x.sha256, y.sha256)
            self.assertEqual(x.head_sha256, hashlib.sha256(b"first").hexdigest())
            self.assertEqual(len(x.parts), 2)
            b.write_bytes(b"changed")
            self.assertFalse(x.still_current())
            self.assertNotEqual(x.sha256, af.fingerprint_group(a, split_gguf=True,
                                                               cache_path=None).sha256)
            b.unlink()
            with patch.object(af, "_hash_stream", side_effect=AssertionError("too early")), self.assertRaises(OSError):
                af.fingerprint_group(a, split_gguf=True, cache_path=None)

    def test_group_memo_reuses_same_inode_but_validates_alias(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/"blob"
            source.write_bytes(b"same")
            a, b = (Path(d)/f"snapshot-{i:05d}-of-00002.gguf" for i in (1, 2))
            a.symlink_to(source)
            b.symlink_to(source)
            memo = {}
            with patch.object(af, "_hash_stream", wraps=af._hash_stream) as stream:
                group = af.fingerprint_group(a, split_gguf=True, cache_path=None, memo=memo)
                self.assertEqual(stream.call_count, 1)
            replacement = Path(d)/"other"
            replacement.write_bytes(b"other")
            b.unlink()
            b.symlink_to(replacement)
            self.assertFalse(group.still_current())

    def test_board_changed_nonfirst_shard_stops_before_ab_load(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a, b = (d/f"model-{i:05d}-of-00002.gguf" for i in (1, 2))
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            class MutatingRunner(board.MockRunner):
                def run_step(self, **kwargs):
                    result = super().run_step(**kwargs)
                    if kwargs["label"] == "smoke":
                        b.write_bytes(b"modified")
                    else:
                        raise AssertionError("must not load subsequent arms")
                    return result
            r = board.run_board_loop(board.LoopConfig(mock_runner=True, mode="ab",
                    model=str(a), out_dir=str(d)), runner=MutatingRunner(), os_env={},
                    gpu_probe=board.GpuSnapshot, swap_probe=board.SwapSnapshot)
            self.assertEqual(r["status"], "EARLY_STOP")
            self.assertEqual(r["early_stop_reason"], "artifact_changed_during_run:model")
            self.assertEqual(len(r["provenance"]["model_shards"]), 2)

    def test_fifo_artifact_and_ledger_rejected_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fifo";os.mkfifo(p)
            code="""from pathlib import Path
from tools.artifact_fingerprint import fingerprint
from tools.model_kernel_plan import read_operator_ledger
import sys
for action in (lambda: fingerprint(Path(sys.argv[1]),cache_path=None),
               lambda: read_operator_ledger(Path(sys.argv[1]))):
    try: action()
    except (OSError,ValueError): pass
    else: raise SystemExit(1)
"""
            subprocess.run([sys.executable,"-c",code,str(p)],cwd=ROOT,timeout=4,check=True)

    def test_symlinked_digest_db_cannot_supply_forged_hash(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);f=root/"weights";f.write_bytes(b"trusted")
            db=root/"outside-cache";link=root/"cache";link.symlink_to(db)
            key=":".join(map(str,af.stat_identity(f.stat())))
            with sqlite3.connect(db) as conn:
                conn.execute("CREATE TABLE hashes (stamp TEXT, full TEXT, head TEXT)")
                conn.execute("INSERT INTO hashes VALUES (?,?,?)",(key,"f"*64,"f"*64))
            result=af.fingerprint(f,cache_path=link)
            self.assertEqual(result.sha256,hashlib.sha256(b"trusted").hexdigest())
            self.assertFalse(result.cache_hit)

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

    def test_many_artifacts_one_connection_and_preflight_all(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=root/"cache"
            paths=[root/f"module-{i}.hsaco" for i in range(16)]
            for i,p in enumerate(paths):p.write_bytes(bytes([i])*17)
            with patch.object(af,"_connection",wraps=af._connection) as conn:
                first=af.fingerprint_many(paths,cache_path=cache)
                self.assertEqual(conn.call_count,1)
            self.assertEqual([x.sha256 for x in first],
                             [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
            with patch.object(af,"_connection",wraps=af._connection) as conn, \
                 patch.object(af,"_hash_stream",side_effect=AssertionError("unnecessary read")):
                warm=af.fingerprint_many(paths,cache_path=cache)
                self.assertEqual(conn.call_count,1)
            self.assertTrue(all(f.cache_hit for f in warm))
            with patch.object(af,"_hash_stream",side_effect=AssertionError("preflight too late")),self.assertRaises(OSError):
                af.fingerprint_many([*paths,root/"missing"],cache_path=None)

    def test_batch_cache_lookup_and_no_copy_of_large_memo(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cache=root/"cache"
            paths=[root/f"asset-{i}" for i in range(600)]
            for i,p in enumerate(paths): p.write_bytes(str(i).encode())
            cold=af.fingerprint_many(paths,cache_path=cache)
            sql=[]
            original=af._connection
            def traced(path):
                db=original(path);db.set_trace_callback(sql.append);return db
            with patch.object(af,"_connection",side_effect=traced),patch.object(af,"_hash_stream",side_effect=AssertionError("cache miss")):
                warm=af.fingerprint_many(paths,cache_path=cache)
            self.assertLess(len([q for q in sql if q.startswith("SELECT")]), 10)
            self.assertEqual([x.sha256 for x in cold],[x.sha256 for x in warm])
            # Use a mapping with only point lookup and update support. No
            # sweep of unrelated artifact identities is needed on this path.
            class LookupOnly:
                def __init__(self): self.inner={warm[0].identity:warm[0]}
                def get(self,k,default=None):return self.inner.get(k,default)
                def update(self,values):self.inner.update(values)
            m=LookupOnly()
            self.assertEqual(af.fingerprint_many(paths[:1],cache_path=None,memo=m)[0],warm[0])

    def test_small_artifact_single_hash_context_head_is_full(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"module";path.write_bytes(b"abc")
            real=hashlib.sha256
            with patch.object(af.hashlib,"sha256",wraps=real) as sha:
                result=af.fingerprint(path,cache_path=None)
                self.assertEqual(sha.call_count,1)
            self.assertEqual(result.head_sha256,result.sha256)
            self.assertEqual(result.sha256,real(b"abc").hexdigest())

    def test_many_rejects_earlier_artifact_replaced_during_later_hash(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a",Path(d)/"b";a.write_bytes(b"A");b.write_bytes(b"B")
            real=af._hash_stream
            def mutate(fd):
                r=real(fd)
                if os.fstat(fd.fileno()).st_ino==b.stat().st_ino:
                    a.write_bytes(b"changed")
                return r
            with patch.object(af,"_hash_stream",side_effect=mutate),self.assertRaises(OSError):
                af.fingerprint_many([a,b],cache_path=None)

    def test_public_writable_digest_db_cannot_supply_forged_hash(self):
        import artifact_fingerprint as af
        with tempfile.TemporaryDirectory() as d:
            f,db=Path(d)/"weights",Path(d)/"cache";f.write_bytes(b"truth")
            key=":".join(map(str,af.stat_identity(f.stat())))
            with sqlite3.connect(db) as conn:
                conn.execute("CREATE TABLE hashes (stamp TEXT, full TEXT, head TEXT)")
                conn.execute("INSERT INTO hashes VALUES (?,?,?)",(key,"f"*64,"f"*64))
            db.chmod(0o666)
            result=af.fingerprint(f,cache_path=db)
            self.assertFalse(result.cache_hit)
            self.assertEqual(result.sha256,hashlib.sha256(b"truth").hexdigest())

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
