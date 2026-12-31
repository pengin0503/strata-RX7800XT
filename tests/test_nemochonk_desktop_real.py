"""Executable dispatch and non-production native serving guard for Nano Desktop."""
import json
import os
from pathlib import Path
import subprocess
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REAL = SCRIPTS / "nemochonk_desktop_real.py"
OLD = SCRIPTS / "nemochonk_95b_strata_desktop_launch.sh"
BENCH = SCRIPTS / "nemochonk_95b_gguf_fetch_and_bench.sh"


def split_image(index, count, names, total, arch=None):
    def string(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw
    meta = [(k, struct.pack("<IH", 2, val)) for k, val in
            (("split.no", index), ("split.count", count))]
    meta.append(("split.tensors.count", struct.pack("<Ii", 5, total)))
    if arch:
        meta.append(("general.architecture", struct.pack("<I", 8) + string(arch)))
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(names), len(meta))
    data += b"".join(string(k) + v for k, v in meta)
    data += b"".join(string(n) + struct.pack("<IQIQ", 1, 8, 0, i*32)
                     for i, n in enumerate(names))
    return data + bytes((-len(data) % 32) + len(names)*32)


class DesktopLaunch(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="nano desktop ")
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.model = self.dir / "local model.gguf"
        self.model.write_bytes(b"GGUF")
        self.server = self.dir / "llama server"
        self.server.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "print(json.dumps([sys.argv[1:], 'LLAMA_ARG_HOST' in os.environ]))\n"
        )
        self.server.chmod(0o700)

    def launch(self, model=None, *args):
        return subprocess.run(
            ["python3", REAL, "--llama-server", self.server,
             "--model", model or self.model, *args],
            capture_output=True, text=True, timeout=15,
            env={**os.environ, "LLAMA_ARG_HOST": "0.0.0.0"},
        )

    @unittest.skipIf(not Path("/proc/swaps").is_file() or
                     len(Path("/proc/swaps").read_text().splitlines()) != 1,
                     "launcher intentionally refuses active Linux swap")
    def test_execs_only_requested_local_model_on_loopback(self):
        p = self.launch(None, "--port", "18088", "--ctx", "4096",
                        "--gpu-layers", "20", "--cpu-moe-layers", "18")
        self.assertEqual(p.returncode, 0, p.stderr)
        args, inherited_host = json.loads(p.stdout)
        self.assertFalse(inherited_host)
        self.assertEqual(args, [
            "--host", "127.0.0.1", "--port", "18088", "--model", str(self.model),
            "--alias", "nemochonk-nano-95b", "--ctx-size", "4096", "--parallel", "1",
            "--threads", "8", "--n-gpu-layers", "20", "--n-cpu-moe", "18", "--jinja",
        ])

    @unittest.skipIf(not Path("/proc/swaps").is_file() or
                     len(Path("/proc/swaps").read_text().splitlines()) != 1,
                     "launcher intentionally refuses active Linux swap")
    def test_split_symlinks_keep_the_names_used_for_shard_discovery(self):
        for i in (1, 2):
            blob = self.dir / f"blob-{i}"
            blob.write_bytes(split_image(i-1, 2, [f"blk.{i}.w"], 2, "nemochonk" if i == 1 else None))
            (self.dir / f"nano-{i:05d}-of-00002.gguf").symlink_to(blob)
        first = self.dir / "nano-00001-of-00002.gguf"
        p = self.launch(first)
        self.assertEqual(p.returncode, 0, p.stderr)
        args, _ = json.loads(p.stdout)
        self.assertEqual(Path(args[args.index("--model") + 1]), first)
        self.assertTrue(first.with_name("nano-00002-of-00002.gguf").is_file())

    def test_split_headers_must_describe_one_complete_pack(self):
        first, second = [self.dir / f"nano-{i:05d}-of-00002.gguf" for i in (1, 2)]
        first.write_bytes(split_image(0, 2, ["a"], 2, "nemochonk"))
        for bad in [split_image(0, 2, ["b"], 2), split_image(1, 3, ["b"], 2),
                    split_image(1, 2, ["a"], 2), split_image(1, 2, ["b"], 3),
                    split_image(1, 2, ["b"], 2, "llama"),
                    split_image(1, 2, [], 2)]:
            second.write_bytes(bad)
            p = self.launch(first)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertEqual(p.stdout, "")

    def test_kv_and_prompt_caps_are_only_forwarded_when_requested(self):
        for params in (("--prefill-ubatch","32"), ("--prefill-batch","32","--prefill-ubatch","64"),
                       ("--ctx","32","--prefill-batch","64"), ("--kv-type","INT8-KV-ish")):
            self.assertEqual(self.launch(None,*params).returncode,2)
        if not Path("/proc/swaps").exists() or len(Path("/proc/swaps").read_text().splitlines())!=1:
            self.skipTest("launcher intentionally refuses active Linux swap")
        p=self.launch(None,"--kv-type","q8_0","--prefill-batch","512","--prefill-ubatch","64")
        self.assertEqual(p.returncode,0,p.stderr)
        args,_=json.loads(p.stdout)
        for opt,val in (("--cache-type-k","q8_0"),("--cache-type-v","q8_0"),
                        ("--batch-size","512"),("--ubatch-size","64")):
            self.assertEqual(args[args.index(opt)+1],val)

    def test_device_listing_does_not_require_weights(self):
        p = subprocess.run(["python3", REAL, "--llama-server", self.server, "--list-devices"],
                           capture_output=True, text=True, timeout=15)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), [["--list-devices"], False])

    @unittest.skipIf(not Path("/proc/swaps").is_file() or
                     len(Path("/proc/swaps").read_text().splitlines()) != 1,
                     "launcher intentionally refuses active Linux swap")
    def test_device_split_and_builtin_mtp_are_explicit(self):
        def string(value):
            raw = value.encode()
            return struct.pack("<Q", len(raw)) + raw

        names = ["blk.0.test.weight"] + [
            f"blk.40.nextn.{k}.weight" for k in ("eh_proj", "enorm", "hnorm", "shared_head_norm")
        ]
        meta = string("general.architecture") + struct.pack("<I", 8) + string("nemochonk")
        for key, value in (("nemochonk.block_count", 41), ("nemochonk.nextn_predict_layers", 1)):
            meta += string(key) + struct.pack("<II", 4, value)
        directory = b"".join(string(n) + struct.pack("<IQIQ", 1, 8, 0, i * 32)
                             for i, n in enumerate(names))
        data = struct.pack("<4sIQQ", b"GGUF", 3, len(names), 3) + meta + directory
        self.model.write_bytes(data + bytes((-len(data) % 32) + len(names) * 32))
        p = self.launch(None, "--device", "Vulkan1", "--device", "Vulkan2",
                        "--tensor-split", "16,12", "--builtin-mtp")
        self.assertEqual(p.returncode, 0, p.stderr)
        args, _ = json.loads(p.stdout)
        self.assertEqual(args[-9:], [
            "--device", "Vulkan1,Vulkan2", "--split-mode", "layer",
            "--tensor-split", "16,12", "--spec-type", "draft-mtp", "--jinja",
        ])

    def test_split_and_device_input_fail_closed(self):
        head = self.dir / "local-00001-of-00003.gguf"
        head.write_bytes(b"GGUF")
        for args, error in [
            (("--device", "Vulkan1", "--device", "Vulkan1"), "unique"),
            (("--device", "Vulkan1", "--gpu-layers", "0"), "incompatible"),
            (("--tensor-split", "0,1"), "positive"),
            (("--device", "Vulkan1", "--tensor-split", "1,1"), "one weight"),
        ]:
            p = self.launch(None, *args)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(error, p.stderr)
        p = self.launch(head)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("local-00002-of-00003.gguf", p.stderr)

        p = self.launch(None, "--builtin-mtp")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("built-in MTP", p.stderr)

    def test_invalid_model_and_unsafe_options_never_start_server(self):
        other = self.dir / "invalid.gguf"
        other.write_bytes(b"MIX1")
        late_shard = self.dir / "local-00002-of-00003.gguf"
        late_shard.write_bytes(b"GGUF")
        for path, args, error in [
            (other, (), "GGUF"),
            (late_shard, (), "first shard"),
            (None, ("--port", "0"), "1..65535"),
            (None, ("--ctx", "1048577"), "1..1048576"),
            (None, ("--host", "0.0.0.0"), "unrecognized"),
        ]:
            with self.subTest(path=path, args=args):
                p = self.launch(path, *args)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(error, p.stderr)
                self.assertEqual(p.stdout, "")

    def test_old_desktop_launcher_refuses_synthetic_live_mode(self):
        p = subprocess.run(["bash", OLD, "--model", self.model, "--bin", self.server],
                           capture_output=True, text=True, timeout=15)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(REAL.name, p.stderr)
        self.assertNotIn("Strata Desktop Connection URL", p.stdout)

    def test_old_benchmark_refuses_live_claim_before_download(self):
        p = subprocess.run(["bash", BENCH, "--skip-download", "--skip-build", "--model-dir", self.dir], capture_output=True, text=True, timeout=15)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("synthetic", p.stderr)
        self.assertNotIn("Downloading", p.stdout)
