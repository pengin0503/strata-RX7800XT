"""quant_formats.py --hf reads each shard's header over HTTP range requests with gguf_reader's bounds checks (#5075): the
header knows the file's size from the Hugging Face tree, so a complete header parses and a cut one is refused with a
ValueError that names the file.  Over a minimal GGUF v3 header written here (no network, no model).

    python -m unittest tools.test_quant_formats_hf
"""
from __future__ import annotations

import io
import json
import re
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_formats as Q  # noqa: E402


def gstr(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s


def shard() -> bytes:
    """One Q8_0 [32, 4] tensor `blk.0.ffn_down_exps.weight` (type 8), data at offset 0 after a 32-byte alignment."""
    head = struct.pack("<IIQQ", 0x46554747, 3, 1, 0) + gstr(b"blk.0.ffn_down_exps.weight") + struct.pack("<I", 2)
    head += struct.pack("<QQ", 32, 4) + struct.pack("<IQ", 8, 0)
    head += bytes(-len(head) % 32)
    return head + bytes(4 * 34)


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def serve(files: dict[str, bytes]):
    def urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if "/revision/" in url:
            r=Response(json.dumps({"sha":"ab"*20}).encode());r.headers={};return r
        if "/api/models/" in url:
            r=Response(json.dumps([{"type": "file", "path": "dir/"+p, "size": len(b)} for p, b in files.items()]).encode());r.headers={};return r
        name = url.rsplit("/", 1)[1]
        lo, hi = map(int, re.match(r"bytes=([0-9]+)-([0-9]+)", req.get_header("Range")).groups())
        r=Response(files[name][lo:hi+1]);r.status=206;r.headers={"Content-Range":f"bytes {lo}-{hi}/{len(files[name])}"};return r
    return mock.patch.object(Q.urllib.request, "urlopen", urlopen)


class HfHeaders(unittest.TestCase):
    def test_a_shard_header_is_read_over_range_requests(self):
        with serve({"m-00001-of-00001.gguf": shard()}):
            heads = Q.hf_headers("org/repo", "rev", "dir")
        self.assertEqual([t.name for t in heads[0].tensors], ["blk.0.ffn_down_exps.weight"])

    def test_a_cut_header_is_refused_with_the_file_name(self):
        with serve({"m-00001-of-00001.gguf": shard()[:40]}):
            with self.assertRaises(ValueError) as cm:
                Q.hf_headers("org/repo", "rev", "dir")
        self.assertIn("m-00001-of-00001.gguf", str(cm.exception))

    def test_a_huge_name_length_is_refused_not_allocated(self):
        head = struct.pack("<IIQQ", 0x46554747, 3, 1, 0) + struct.pack("<Q", 2 ** 64 - 16) + bytes(32)
        with serve({"m.gguf": head}):
            with self.assertRaises(ValueError) as cm:
                Q.hf_headers("org/repo", "rev", "dir")
        self.assertIn("m.gguf", str(cm.exception))


if __name__ == "__main__":
    unittest.main()

class RangeAdmission(unittest.TestCase):
    def test_refuses_200_before_reading_a_whole_model(self):
        class Forbidden(Response):
            status=200; headers={}
            def read(self, *a): raise AssertionError('must not read an ignored-range response')
        with mock.patch.object(Q.urllib.request,'urlopen',return_value=Forbidden()):
            with self.assertRaisesRegex(ValueError,'range'):
                Q.RangeFile('https://huggingface.co/file',100000000).read(24)

    def test_exact_ranges_bounded_retention_and_seek_without_download(self):
        size=24*1024*1024;calls=[]
        def urlopen(req,timeout=None):
            lo,hi=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',req.get_header('Range')).groups());calls.append((lo,hi))
            r=Response(bytes([lo%251])*(hi-lo+1));r.status=206;r.headers={'Content-Range':f'bytes {lo}-{hi}/{size}'};return r
        with mock.patch.object(Q.urllib.request,'urlopen',side_effect=urlopen):
            f=Q.RangeFile('https://huggingface.co/file',size)
            self.assertEqual(len(f.read(24)),24)
            self.assertLessEqual(sum(hi-lo+1 for lo,hi in calls),Q.RangeFile.FIRST_CHUNK)
            f.seek(20*1024*1024)
            self.assertEqual(len(f.read(24)),24)
            self.assertEqual(calls[-1][0],20*1024*1024)
            self.assertLessEqual(len(f.buf),f.CHUNK)
            self.assertEqual(len(calls),2)

    def test_pinned_range_cache_reuses_only_verified_windows_and_respects_budget(self):
        import tempfile
        data=shard()
        with tempfile.TemporaryDirectory() as tmp:
            cache=Q.HeaderRangeCache(Path(tmp),max_bytes=1024)
            with serve({"m.gguf":data}):
                first=Q.hf_headers("org/repo","rev","dir",range_cache=cache)[0]
            self.assertGreater(first.downloaded_header_bytes,0)
            with serve({"m.gguf":data}),mock.patch.object(Q.RangeFile,"_network_range",side_effect=AssertionError("cache miss")):
                second=Q.hf_headers("org/repo","rev","dir",range_cache=cache)[0]
            self.assertEqual(second.downloaded_header_bytes,0)
            self.assertEqual(second.cached_header_bytes,first.downloaded_header_bytes)
            stored=next(Path(tmp).glob("*.range"))
            raw=bytearray(stored.read_bytes());raw[-1]^=1;stored.write_bytes(raw)
            with serve({"m.gguf":data}):
                repaired=Q.hf_headers("org/repo","rev","dir",range_cache=cache)[0]
            self.assertGreater(repaired.downloaded_header_bytes,0)
            self.assertEqual(repaired.cached_header_bytes,0)
            for i in range(20):
                cache.put("https://huggingface.co/org/r/resolve/"+("ab"*20)+f"/{i}.gguf",200,0,bytes(200))
            self.assertLessEqual(sum(p.stat().st_size for p in Path(tmp).glob("*.range")),1024)
            self.assertIsNone(cache.get("https://huggingface.co/org/r/resolve/"+("cd"*20)+"/19.gguf",200,0,200))

    def test_range_digest_is_bound_to_exact_cache_key(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cache = Q.HeaderRangeCache(Path(d))
            url = "https://huggingface.co/org/repo/resolve/" + "ab" * 20 + "/m.gguf"
            cache.put(url, 128, 0, b"a" * 64)
            cache.put(url, 128, 64, b"b" * 64)
            first = cache._path(url, 128, 0, 64)
            second = cache._path(url, 128, 64, 64)
            second.write_bytes(first.read_bytes())
            self.assertIsNone(cache.get(url, 128, 64, 64))
            self.assertEqual(cache.get(url, 128, 0, 64), b"a" * 64)

    def test_optional_cache_write_does_not_wait_for_other_process_lock(self):
        import tempfile,threading
        with tempfile.TemporaryDirectory() as d:
            cache=Q.HeaderRangeCache(Path(d))
            url="https://huggingface.co/org/r/resolve/"+("ab"*20)+"/m.gguf"
            done=threading.Event()
            def put():
                try: cache.put(url,64,0,b"x"*64)
                finally: done.set()
            with cache._locked():
                t=threading.Thread(target=put,daemon=True)
                t.start()
                completed=done.wait(.25)
            t.join(2)
            self.assertTrue(completed,"optional range cache blocked on an unrelated writer")
            cache.put(url,64,0,b"x"*64)
            self.assertEqual(cache.get(url,64,0,64),b"x"*64)

    def test_broken_optional_cache_lock_does_not_block_header_inspection(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cache = Q.HeaderRangeCache(Path(d))
            os.mkfifo(Path(d) / ".header-range-cache.lock")
            with serve({"m.gguf": shard()}):
                self.assertEqual(len(Q.hf_headers("org/repo", "rev", "dir", range_cache=cache)), 1)

    def test_rejects_wrong_content_range_and_oversize_body(self):
        size=100
        for header,body in [('bytes 1-99/100',bytes(100)),('bytes 0-99/100',bytes(101)),('bytes 0-99/101',bytes(100))]:
            r=Response(body);r.status=206;r.headers={'Content-Range':header}
            with mock.patch.object(Q.urllib.request,'urlopen',return_value=r):
                with self.assertRaisesRegex(ValueError,'range|body'):
                    Q.RangeFile('https://huggingface.co/file',size).read(1)

class PinnedHeaderGroups(unittest.TestCase):
    def test_pagination_pinned_revision_and_complete_set(self):
        data=shard();calls=[];sha='cd'*20
        def urlopen(req,timeout=None):
            url=req if isinstance(req,str) else req.full_url;calls.append(url)
            if '/revision/' in url:
                r=Response(json.dumps({'sha':sha}).encode());r.headers={};return r
            if '/tree/' in url:
                self.assertIn('/'+sha+'/',url)
                second='cursor=2' in url
                name=f'dir/m-{2 if second else 1:05}-of-00002.gguf'
                r=Response(json.dumps([{'type':'file','path':name,'size':len(data)}]).encode())
                r.headers={} if second else {'Link':f'<https://huggingface.co/api/models/org/repo/tree/{sha}/dir?cursor=2>; rel="next"'}
                return r
            self.assertIn('/resolve/'+sha+'/',url)
            lo,hi=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',req.get_header('Range')).groups())
            r=Response(data[lo:hi+1]);r.status=206;r.headers={'Content-Range':f'bytes {lo}-{hi}/{len(data)}'};return r
        with mock.patch.object(Q.urllib.request,'urlopen',side_effect=urlopen):
            heads=Q.hf_headers('org/repo','main','dir')
        self.assertEqual(len(heads),2);self.assertTrue(all(h.resolved_revision==sha for h in heads));self.assertEqual(len(calls),5)
        # Two fixture copies share a tensor name, which must not turn into a double-counted model.
        with self.assertRaisesRegex(ValueError,'duplicate tensor'):Q.summarize(heads)

    def test_tree_response_cannot_change_pinned_origin_or_path(self):
        class Redirected(Response):
            headers = {}
            def geturl(self): return "https://example.invalid/unpinned"
            def read(self, *a): raise AssertionError("must reject before reading redirected metadata")
        with mock.patch.object(Q.urllib.request, "urlopen", return_value=Redirected()):
            with self.assertRaisesRegex(ValueError, "redirect"):
                Q.hf_inventory("org/repo", "ab" * 20, "dir")

    def test_non_model_tree_entries_still_consume_inventory_budget(self):
        entries = ({"type": "directory", "path": f"dir/{i}"} for i in range(5))
        with mock.patch.object(Q, "_MAX_TREE_ROWS", 4, create=True), mock.patch.object(Q, "_tree_pages", return_value=entries):
            with self.assertRaisesRegex(ValueError, "tree.*limit"):
                Q.hf_inventory("org/repo", "ab" * 20, "dir")

    def test_metadata_page_rejects_duplicate_fields_and_numeric_overflow(self):
        for raw in (b'{"sha":"a","sha":"b"}', b'{"size":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                Q._bounded_json(Response(raw))

    def test_incomplete_name_set_stops_before_header_range(self):
        data=shard()
        with serve({'m-00001-of-00002.gguf':data}):
            with self.assertRaisesRegex(ValueError,'incomplete'):
                Q.hf_headers('org/repo','rev','dir')

    def test_inventory_zero_ranges_and_selected_variant_ignores_incomplete_other_set(self):
        data=shard()
        files={"m-Q4.gguf":data,"m-Q8.gguf":data,"partial-00001-of-00002.gguf":data}
        with serve(files), mock.patch.object(Q.RangeFile,"_fill",side_effect=AssertionError("inventory fetched header")):
            inv=Q.hf_inventory("org/repo","rev","dir")
        self.assertEqual(inv["resolved_revision"],"ab"*20)
        self.assertFalse(inv["header_inspected"])
        groups={g["model_set"]:g for g in inv["model_sets"]}
        self.assertEqual(groups["dir/m-Q4.gguf"]["present_bytes"],len(data))
        self.assertTrue(groups["dir/m-Q8.gguf"]["complete_named_set"])
        self.assertEqual(groups["dir/partial-00001-of-00002.gguf"]["missing_ordinals"],[2])
        with serve(files):
            heads=Q.hf_headers("org/repo","rev","dir",model_set="dir/m-Q8.gguf")
            self.assertEqual(len(heads),1)
            self.assertEqual(heads[0].path.name,"m-Q8.gguf")
            with self.assertRaisesRegex(ValueError,"incomplete"):Q.hf_headers("org/repo","rev","dir",model_set="dir/partial-00001-of-00002.gguf")
            with self.assertRaisesRegex(ValueError,"not present"):Q.hf_headers("org/repo","rev","dir",model_set="dir/absent.gguf")

    def test_local_glob_inventory_is_bounded_before_opening_headers(self):
        with mock.patch.object(Q,"_MAX_LOCAL_FILES",3,create=True),             mock.patch.object(Q.glob,"iglob",return_value=(f"/fake/{i}.gguf" for i in range(4))),             mock.patch.object(Q.glob,"glob",return_value=[f"/fake/{i}.gguf" for i in range(4)]):
            with self.assertRaisesRegex(ValueError,"limit|too many"):
                Q.local_headers(["/fake/*.gguf"])

    def test_local_selects_siblings_and_routing_actual_shapes(self):
        import tempfile
        def build(name, layer):
            meta=[(b'general.architecture',8,b'new'),(b'new.expert_used_count',4,2)]
            b=struct.pack('<IIQQ',0x46554747,3,3,len(meta))
            for k,t,v in meta:b+=gstr(k)+struct.pack('<I',t)+(gstr(v) if t==8 else struct.pack('<I',v))
            for idx,role in enumerate(('gate','up','down')):
                b+=gstr(f'blk.{layer}.ffn_{role}_exps.weight'.encode())+struct.pack('<IQQQIQ',3,32,2,4,8,idx*288)
            b+=bytes(-len(b)%32)+bytes(2*288+8*34);return b
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m-00001-of-00002.gguf';q=Path(tmp)/'m-00002-of-00002.gguf';p.write_bytes(build(p.name,0));q.write_bytes(build(q.name,1))
            heads=Q.local_headers([str(q)]);self.assertEqual(len(heads),2)
            result=Q.summarize(heads,operator_ledger=True);self.assertTrue(result['wire_exact']);self.assertEqual(result['model_groups'],1)
            self.assertTrue(result["operator_ledger_complete"]);self.assertEqual(len(result["operator_shapes"]),3)
            gate=next(r for r in result["operator_shapes"] if r["role"]=="ffn_gate_exps")
            self.assertEqual((gate["shape"],gate["type_id"],gate["count"],gate["layers"],gate["wire_bytes"]),([32,2,4],8,2,[0,1],544))
            with mock.patch.object(Q,"_MAX_OPERATOR_GROUPS",1):
                self.assertFalse(Q.summarize(heads,operator_ledger=True)["operator_ledger_complete"])
            self.assertTrue(result['routing_layers'][0]['complete']);self.assertEqual(result['routing_layers'][0]['expert_count'],4);self.assertEqual(result['routing_layers'][0]['experts_used'],2)
            p.unlink()
            with self.assertRaisesRegex(ValueError,'missing'):Q.local_headers([str(q)])
