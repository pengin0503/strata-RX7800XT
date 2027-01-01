"""Native sampler capability receipts and wire contracts (no model weights)."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
from serve import server,runconfig
from serve.server_parts.http_sampling import clean_shared_defaults,sampling_defaults_from_config,check_request_sampling

class SamplingCapability(unittest.TestCase):
    def test_actual_capability_value_not_model_name(self):
        self.assertEqual(server.StrataEngine._sampling_capabilities(["topk_full1=257","penalty_full1","seed_u641"]),(257,True,True))
        for bad in (["topk_full1=0"],["topk_full1=257","topk_full1=257"],["topk_full1=x"],
                    ["topk_full1=2147483648"],["topk_full1="+"9"*5000],["topk_full1=１２"]):
            self.assertIsNone(server.StrataEngine._sampling_capabilities(bad)[0])
        self.assertEqual(server.StrataEngine._sampling_capabilities(["penalty_full1","penalty_full1","seed_u641","seed_u641"]),(None,False,False))

    def test_explicit_full_vocab_and_penalty_window(self):
        keys=server.StrataEngine.sampling_keys
        for k,want in [(0,0),(1,1),(128,128),(129,129),(100000,257)]:
            result=keys({"temperature":1,"top_k":k,"repetition_penalty":1.2,"penalty_last_n":-1,"seed":2**64-1},
                        top_k_vocab=257,full_penalty=True,unsigned_seed=True)
            self.assertIn(f" top_k={want}",result)
            self.assertIn("penalty_last_n=-1",result)
            self.assertIn("seed=18446744073709551615",result)
        self.assertIn("penalty_last_n=0",keys({"repetition_penalty":1.2,"penalty_last_n":0},full_penalty=True))
        self.assertIn("top_k=64",keys({"top_k":100000}))
        self.assertNotIn("seed=",keys({"seed":2**64-1}))

    def test_config_can_request_wide_without_model_identity(self):
        for k in (0,129,200000):
            self.assertEqual(clean_shared_defaults({"top_k":k})["top_k"],k)
            self.assertEqual(sampling_defaults_from_config({"sampling":{"top_k":k,"penalty_last_n":-1,"seed":2**64-1}}),
                             {"top_k":k,"penalty_last_n":-1,"seed":2**64-1})
            cfg,_=runconfig.apply({},{"sampling.top_k":k})
            self.assertEqual(cfg["sampling"]["top_k"],k)
        self.assertEqual(clean_shared_defaults({"seed":2**64-1})["seed"],2**64-1)
        for v in (-1,2**31,True,3.5):
            with self.assertRaises(ValueError):clean_shared_defaults({"top_k":v})

    def test_http_seed_preserves_uint64_exactly(self):
        for seed in (2**63, 2**64-1):
            for raw in (seed, str(seed)):
                request={"seed":raw}
                check_request_sampling(request)
                self.assertEqual(request["seed"],seed)
                self.assertIn(f" seed={seed}",server.StrataEngine.sampling_keys(request,unsigned_seed=True))
                self.assertNotIn(" seed=",server.StrataEngine.sampling_keys(request))
        for raw in (2**64,str(2**64),True):
            with self.assertRaises(ValueError):check_request_sampling({"seed":raw})
        with self.assertRaises(ValueError):check_request_sampling({"penalty_last_n":2**63})

    def test_real_subprocess_ready_receipt_drives_native_gen(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            script=root/"engine.py"
            seen=root/"frames"
            script.write_text("""import sys
print('READY 8192 stop topk_full1=257 penalty_full1 seed_u641',flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'): break
    if not line.startswith('GEN'): continue
    with open(sys.argv[1],'a') as f:f.write(line)
    print('T 7')
    print('DONE 1 3 1 1 stop 0 0 0',flush=True)
""",encoding="utf-8")
            popen=server.subprocess.Popen
            with mock.patch.object(server.subprocess,"Popen",lambda cmd,**kw:popen([sys.executable,str(script),str(seen)],**kw)):
                e=server.StrataEngine("generic-new-engine",[])
            try:
                self.assertEqual(e.top_k_vocab,257)
                self.assertTrue(e.full_penalty_window and e.unsigned_sampling_seed)
                for k in (0,256,500):
                    self.assertEqual(list(e.generate([1,2,3],4,{"temperature":1,"top_k":k,"repetition_penalty":1.1,
                        "penalty_last_n":-1,"seed":2**64-1},threading.Event())),[7])
            finally:e.close()
            frames=seen.read_text().splitlines()
            self.assertEqual(len(frames),3)
            for line,k in zip(frames,(0,256,257)):
                self.assertIn(f" top_k={k}",line)
                self.assertIn(" penalty_last_n=-1",line)
                self.assertIn(" seed=18446744073709551615",line)

    def test_legacy_capability_is_explicit_once(self):
        e=server.StrataEngine.__new__(server.StrataEngine)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            for _ in range(2):
                got=e._negotiated_sampling_keys({"top_k":1000})
                self.assertIn("top_k=64",got)
        self.assertEqual(out.getvalue().count("effective top_k=64"),1)
