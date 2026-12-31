"""Generated-wire inspection contract; opt in to the real native helper binary.

STRATA_TEST_REAL_GGUF_PREFLIGHT=/absolute/path/to/strata-gguf-preflight
runs the identical fixtures through the compiled Rust helper (never a mock).
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock
from strata_control import gguf_preflight as preflight
from strata_control.profiles import ProfileError
from tools.gguf_reader import GGUFFile, WIRE_GEOMETRY_BY_ID


def string(s):
    b=s.encode();return struct.pack('<Q',len(b))+b


def fixture(tensors, *, version=3, alignment=32, extra=(), pad_payload=True):
    entries=[('general.architecture',8,'future'),('general.alignment',4,alignment),*extra]
    head=struct.pack('<IIQQ',0x46554747,version,len(tensors),len(entries))
    for k,t,v in entries:head+=string(k)+struct.pack('<I',t)+(string(v) if t==8 else struct.pack('<I',v))
    size=0
    for name,shape,tid,offset,length in tensors:
        head+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',tid,offset)
        size=max(size,offset+length)
    return head+bytes(-len(head)%alignment)+bytes(size if pad_payload else 0)

class WireParity(unittest.TestCase):
    def check(self,data,*,valid=True):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.gguf';path.write_bytes(data)
            with mock.patch.dict(os.environ,{'STRATA_NATIVE_HELPERS':'off'}):
                if valid:
                    py=preflight.inspect_metadata(path);g=GGUFFile(path);extent,exact=g.minimum_payload_extent()
                    self.assertEqual(py['payload_bytes_required'],extent-g.data_start if g.tensors else 0)
                    self.assertLessEqual(extent,path.stat().st_size)
                else:
                    with self.assertRaises(ProfileError):preflight.inspect_metadata(path)
            helper=os.environ.get('STRATA_TEST_REAL_GGUF_PREFLIGHT')
            if helper:
                r=subprocess.run([helper,'--strata-protocol','1','inspect',str(path)],text=True,capture_output=True,check=False,timeout=10)
                obj=json.loads(r.stdout)
                self.assertEqual(obj['ok'],valid,(r.stdout,r.stderr))
                if valid:self.assertEqual(obj['result'],py)
    def test_all_physical_codes_and_nonstandard_alignment(self):
        for tid,(_,elems,bps) in WIRE_GEOMETRY_BY_ID.items():
            with self.subTest(tid=tid):
                for version,align in ((2,24),(3,32),(3,64)):
                    self.check(fixture([('blk.0.ffn_gate_exps.weight',[elems,2],tid,0,bps*2)],version=version,alignment=align))
    def test_unknown_is_only_a_minimum_extent(self):
        self.check(fixture([('new',[64],999,0,128)],alignment=24))
        self.check(fixture([('new',[64],999,0,1)],pad_payload=False),valid=False)
        self.check(fixture([('known',[16],0,0,64),('unknown',[64],999,32,1)],alignment=32),valid=False)
    def test_duplicate_keys_and_bad_rows(self):
        self.check(fixture([],extra=[('ignored',4,1),('ignored',4,2)]),valid=False)
        self.check(fixture([('bad',[16,2],2,0,18)]),valid=False)
    def test_metadata_only(self):self.check(fixture([],version=2,alignment=24))
