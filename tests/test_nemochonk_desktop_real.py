"""Executable dispatch and non-production native serving guard for Nano Desktop."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REAL = SCRIPTS / "nemochonk_desktop_real.py"
OLD = SCRIPTS / "nemochonk_95b_strata_desktop_launch.sh"
BENCH = SCRIPTS / "nemochonk_95b_gguf_fetch_and_bench.sh"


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
