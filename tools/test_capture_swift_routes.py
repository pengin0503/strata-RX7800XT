import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import capture_swift_routes as collect
    from . import bench_swift_q4lite as bench
else:
    import capture_swift_routes as collect
    import bench_swift_q4lite as bench

ENGINE = r"""#!/usr/bin/env python3
import os, struct, sys
def get(name):
    return sys.argv[sys.argv.index(name)+1]
assert os.environ.get("STRATA_VERIFY_ALL_RESIDENT") == "0"
assert os.environ.get("STRATA_VERIFY_DEVICE_HITS") == "0"
assert "STRATA_DRIVE_TEMP" not in os.environ
assert "--mtp" not in sys.argv and get("--mtp-max-t") == "1"
prompt = list(map(int,open(get("--tokens-file")).read().split()))
n = int(get("--max-new"))
print("strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)", file=sys.stderr)
print("strata generate: expert cache 40 slots, 0.4 GiB of VRAM; policy is", file=sys.stderr)
print("strata generate: pre-filled 40 of 40 slots from the profile in 0.1 s (1 MB/s); slot 0 verified", file=sys.stderr)
print("strata generate: resident RAM mode: 7.0 GiB of experts in RAM (page-locked), 40 in the GPU cache; adaptive swaps off", file=sys.stderr)
print("prompt :", *prompt)
print("output :", *([7]*n))
print("resident RAM 1.00 GiB of experts in RAM, 0 exchanged with the VRAM tier, 0 blob reads from the file")
print("expert tiers decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files")
print("prefill expert file bytes: 0")
print(f"decode {n} tokens in 1.0 ms -> {1000*n}.00 tok/s")
print(f"prefill {len(prompt)-1} tokens in 1.0 ms -> {1000*(len(prompt)-1)}.00 tok/s (time to first token 1.1 ms)")
print(f"speculation {n} rounds of 5, drafts accepted 0 of 0 (0.000), 1.00 tokens per round")
print(f"accepted per round 0:{n} 1:0 2:0 3:0 4:0")
p = get("--dump-routing")
rows = n - (1 if os.environ.get("FAKE_SHORT") == "yes" else 0)
with open(p, "wb") as f:
    for _ in range(rows):
        for l in range(40):
            f.write(struct.pack("<10i32x",l,8,*range(prompt[0],prompt[0]+8)))
print(f"routing dumped {p} ({rows*40} records of layer, k, ids, weights)")
"""


class CaptureRoutes(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        assets = {k: self.root / k for k in ("binary", "native", "pack", "ple", "profile", "mtp", "vocab")}
        for p in assets.values():
            p.write_text("pinned fixture\n")
        assets["binary"].write_text(ENGINE)
        assets["binary"].chmod(0o700)
        self.args = SimpleNamespace(**assets, corpus=self.root / "corpus.json", out=self.root / "out",
                                    max_new=8, max_context=4096, expert_cache_slots=40, timeout=5,
                                    display_cap=15360, dry_run=False, inplace_receipt=self.root / "receipt",
                                    receipt_root=self.root)
        for i in (1, 2, 3):
            (self.root / f"p{i}").write_text(f"{i},4,5")
        self.args.corpus.write_text(json.dumps({"ja": {"train": ["p1","p2"], "holdout": ["p3"]}}))

    def capture(self):
        def validate(a, prompts):
            return {s: bench.input_stamp(s) for s in [a.binary, *prompts]}, 248320, 4, {a.native: "a" * 64}
        with (patch.object(bench, "validate_assets", side_effect=validate),
              patch.object(bench, "swap", return_value=(0, 0, 0)),
              patch.object(bench, "swap_used_kib", return_value=0)):
            return collect.run(self.args)

    def test_successful_real_process_emits_search_ready_manifest(self):
        with patch.dict(os.environ, {"STRATA_DRIVE_TEMP": "/not-allowed"}):
            self.capture()
        path = self.args.out / "routes.json"
        manifest = json.loads(path.read_text())
        self.assertEqual(manifest["model_sha256"], "a" * 64)
        entry = manifest["domains"]["ja"]["holdout"][0]
        self.assertEqual(entry["rows_per_layer"], 8)
        import hashlib
        self.assertEqual(entry["trace_sha256"], hashlib.sha256((path.parent / entry["path"]).read_bytes()).hexdigest())
        self.assertTrue((path.parent / entry["path"]).is_file())
        self.assertEqual((path.parent / entry["prompt_ids"]).read_text(), "3 4 5\n")

    def test_whole_layer_truncation_cannot_publish_manifest(self):
        with patch.dict(os.environ, {"FAKE_SHORT":"yes"}):
            with self.assertRaisesRegex(ValueError, "exact T1 route coverage"):
                self.capture()
        self.assertFalse((self.args.out / "routes.json").exists())

    def test_duplicate_ids_stop_at_preflight_before_creating_output(self):
        (self.root / "p3").write_text("1 4 \n5")
        with patch.object(bench, "validate_assets", side_effect=AssertionError("unnecessary model scan")):
            with self.assertRaisesRegex(ValueError, "duplicate token sequence"):
                collect.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_real_pinned_asset_preflight_rejects_a_swapped_model(self):
        if __package__:
            from .test_bench_swift_q4lite import SwiftBench
        else:
            from test_bench_swift_q4lite import SwiftBench
        fixture = SwiftBench("runTest")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        opts, _ = fixture.setup_inplace(95324)
        for name in ("pack", "profile", "mtp", "vocab", "ple", "binary"):
            setattr(self.args, name, fixture.paths[name])
        options = dict(zip(opts[::2], opts[1::2], strict=True))
        for name in ("native", "inplace_receipt", "receipt_root"):
            setattr(self.args, name, Path(options["--" + name.replace("_", "-")]))
        self.args.mtp_expert_layout = options["--mtp-expert-layout"]
        self.args.dry_run = True
        result = collect.run(self.args)
        self.assertEqual(len(result["model_sha256"]), 64)
        self.assertFalse(self.args.out.exists())
        with self.args.native.open("ab") as f:
            f.write(b"stale-native")
        with self.assertRaisesRegex(ValueError, "stale|mismatch"):
            collect.run(self.args)

    def test_dry_run_never_executes_engine_or_creates_output(self):
        self.args.dry_run = True
        report = self.capture()
        self.assertEqual(len(report["jobs"]), 3)
        self.assertFalse(self.args.out.exists())
