"""v0.2.48 setup/control ports, with small real GGUFs, no GPU or external network."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import setup
from strata_cli.launch import cmd, runner, settings
from strata_control import discovery, drafting, gguf_preflight, readiness
import apply_model_delta as apply
import delta_manifest as dm
import local_delta as ld


def gguf(align=32, label=b"x", n=65536, *, pad=False, extra=False):
    def string(x):
        return struct.pack("<Q",len(x))+x
    h = b"GGUF"+struct.pack("<IQQ",3,2 if extra else 1,2)
    h += string(b"general.alignment")+struct.pack("<II",4,align)
    h += string(b"general.name")+struct.pack("<I",8)+string(label)
    h += string(b"token_embd.weight")+struct.pack("<IQIQ",1,n,0,0)
    data = bytes(range(256))*(n*4//256)+bytes(range(n*4%256))
    if extra:
        h += string(b"new_head")+struct.pack("<IQIQ",1,2,0,len(data))
        data += b"new head"
    return h+b"\0"*(-len(h)%align)+data+(b"\0"*(-len(data)%align) if pad else b"")


class Port(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.src, self.dst, self.man, self.out = (self.d/x for x in ["a","b","m","new"])
        self.url = "https://example.invalid/new"

    def test_published_block_and_tensor_and_local_plans_reconstruct(self):
        for fmt in (1,2,"local"):
            with self.subTest(fmt=fmt):
                a = gguf()
                b = (a[:-1]+b"z") if fmt == 1 else gguf(label=b"changed"*64)
                self.src.write_bytes(a)
                self.dst.write_bytes(b)
                sha = hashlib.sha256(b).hexdigest()
                if fmt == "local":
                    m = ld.plan(self.src,lambda s,e:b[s:e],self.url,len(b),sha)
                    self.assertTrue(m["provisional"])
                else:
                    self.assertEqual(dm.main(["--from",str(self.src),"--to",str(self.dst),"--url",self.url,"--out",str(self.man)]),0)
                    m = json.loads(self.man.read_bytes())
                    self.assertEqual(m["format"],fmt)
                self.man.write_text(json.dumps(m))
                args = ["--manifest",str(self.man),"--source",str(self.src),"--out",str(self.out),"--url",self.url,"--sha256",sha]
                with mock.patch.object(apply,"http_range",side_effect=AssertionError("dry-run network")):
                    self.assertEqual(apply.main(args),0)
                with mock.patch.object(apply,"http_range",return_value=lambda s,e:b[s:e]):
                    self.assertEqual(apply.main(args+["--apply"]),0)
                self.assertEqual(self.out.read_bytes(),b)
                self.assertEqual(self.src.read_bytes(),a)
                self.out.unlink()

    def test_added_and_removed_tensor_reuse_common_payload_without_force(self):
        for growing in (True,False):
            a,b=gguf(extra=not growing),gguf(extra=growing)
            self.src.write_bytes(a); self.dst.write_bytes(b)
            sha=hashlib.sha256(b).hexdigest()
            for man in (dm.build_tensor_manifest(self.src,self.dst,self.url),
                        ld.plan(self.src,lambda s,e:b[s:e],self.url,len(b),sha)):
                self.assertLess(man["fetched_bytes"],1024)
                apply.apply_manifest(man,self.src,self.out,self.url,sha,apply=True,fetch=lambda s,e:b[s:e])
                self.assertEqual(self.out.read_bytes(),b)
                self.out.unlink()

    def test_delta_bad_input_does_not_replace_or_leak_partial(self):
        a,b=b"abc",b"aBc"
        self.src.write_bytes(a); self.dst.write_bytes(b)
        m=dm.build_manifest(self.src,self.dst,self.url,piece=3,sub=1)
        sha=m["to_sha256"]
        for wrong in [lambda s,e:b"!", lambda s,e:b""]:
            with self.assertRaises((ValueError,OSError)):
                apply.apply_manifest(m,self.src,self.out,self.url,sha,apply=True,fetch=wrong)
            self.assertFalse(self.out.exists())
            self.assertEqual(set(self.d.iterdir()), {self.src,self.dst})
        self.out.write_bytes(b"keep me")
        with self.assertRaises(ValueError):
            apply.apply_manifest(m,self.src,self.out,self.url,sha,apply=True)
        self.assertEqual(self.out.read_bytes(),b"keep me")

    def test_large_alignment_and_filename(self):
        self.src = self.d/"Different-UD-IQ1_S.gguf"
        self.src.write_bytes(gguf(16384,n=8,pad=True))
        self.assertTrue(setup.gguf_unsupported(self.src.name))
        self.assertEqual(gguf_preflight.inspect_metadata(self.src)["tensor_types"], {"F32":1})
        self.assertIsNone(setup.gguf_dir_problem(self.d,self.src,setup.FAMILIES["qwen"],"IQ1_M"))
        self.src.write_bytes(self.src.read_bytes()+b"x"*100)
        with self.assertRaisesRegex(gguf_preflight.ProfileError, "trailing bytes"):
            gguf_preflight.inspect_metadata(self.src)

    def test_secret_roundtrip_rotation_disable_and_source_preservation(self):
        s = settings.LaunchSettings(api_key_env="T_SECRET", api_key="red")
        self.assertNotIn("red",json.dumps(s.to_dict()))
        s = settings.LaunchSettings.from_dict(s.to_dict())
        cfg=runner.derive_config({"api_key":"old"},s,bool_flags=frozenset())
        self.assertNotIn("api_key",cfg)
        self.assertEqual(cfg["api_key_env"],"T_SECRET")
        with mock.patch.dict(os.environ,{"STRATA_API_KEY":"","T_SECRET":"blue"}):
            self.assertEqual(readiness._credential(json.dumps(cfg).encode()),"blue")
        with mock.patch.dict(os.environ,{"STRATA_API_KEY":"","T_SECRET":"none"}):
            with self.assertRaises(ValueError):
                readiness._credential(json.dumps(cfg).encode())
        cfg2=runner.derive_config({"api_key":["a","b"]},settings.LaunchSettings(),bool_flags=frozenset())
        self.assertEqual(cfg2["api_key"],["a","b"])
        cfg3=runner.derive_config(cfg2,settings.LaunchSettings(no_key=True,access="lan"),bool_flags=frozenset())
        self.assertEqual(cfg3["api_key"],"none")
        cfg4={"api_key":""}
        setup.carry_over(cfg2,cfg4)
        self.assertEqual(cfg4["api_key"],["a","b"])

    def test_root_is_not_inferred_from_mounted_models(self):
        self.assertIsNone(discovery.data_dir_of(discovery.Footprint(weights=[Path("/models/name.gguf")])))
        self.assertIsNone(drafting.data_dir_of(["--model","/models/name.gguf"]))
        self.assertEqual(drafting.data_dir_of(["--model",str(self.d/"models/name.gguf")]),self.d)
