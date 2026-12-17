import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools import strata_hetero_vulkan as v

LIST = """ggml_vulkan: Found 3 Vulkan devices:
Available devices:
  Vulkan1: NVIDIA GeForce RTX 3060 (12288 MiB, 11264 MiB free)
  Vulkan2: AMD Radeon RX 7800 XT (RADV NAVI32) (16384 MiB, 15000 MiB free)
  Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) (4096 MiB, 3800 MiB free)
  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11264 MiB free)
  ROCm3: AMD Radeon RX 7800 XT (16384 MiB, 15000 MiB free)
  ROCm0: AMD Radeon 780M Graphics (4096 MiB, 3800 MiB free)
"""


def gguf(path, tensors, **meta):
    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    d = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for k, val in meta.items():
        d.extend(string(k))
        if isinstance(val, int):
            d.extend(struct.pack("<II", 4, val))
        else:
            d.extend(struct.pack("<I", 8) + string(val))
    for i, t in enumerate(tensors):
        d.extend(string(t) + struct.pack("<IQIQ", 1, 1, 0, i * 32))
    d.extend(bytes((-len(d)) % 32))
    d.extend(bytes(len(tensors) * 32))
    path.write_bytes(d)
    return path


class HeteroVulkanTests(unittest.TestCase):
    def test_selection_order_and_non_vulkan_duplicates(self):
        names = v.parse_devices(LIST)
        amd, nvidia = v.select_pair(names, "Vulkan2", "Vulkan1")
        self.assertEqual((amd.id, nvidia.id), ("Vulkan2", "Vulkan1"))
        self.assertNotIn("CUDA0", names)

    def test_rejects_unverified_or_ambiguous_devices(self):
        for bad, a, n in (
            (LIST, "Vulkan1", "Vulkan2"),
            (LIST, "Vulkan0", "Vulkan1"),
            (LIST, "Vulkan2", "CUDA0"),
            (LIST, "Vulkan2", "Vulkan2"),
            (LIST.replace("NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 3060 Ti"), "Vulkan2", "Vulkan1"),
            (LIST.replace("RADV NAVI32", "NVIDIA RADV"), "Vulkan2", "Vulkan1"),
            (LIST.replace("11264 MiB free", "0 MiB free"), "Vulkan2", "Vulkan1"),
            (LIST.replace("11264 MiB free", "14000 MiB free"), "Vulkan2", "Vulkan1"),
            (LIST + "  Vulkan2: NVIDIA fake (16384 MiB, 12000 MiB free)\n", "Vulkan2", "Vulkan1"),
            (LIST.replace("Available devices:", "Unknown output:"), "Vulkan2", "Vulkan1"),
        ):
            with self.subTest(a=a, n=n, output=bad), self.assertRaises(ValueError):
                v.select_pair(v.parse_devices(bad), a, n)

    def test_backend_pairs_use_only_explicit_backend_ids_in_amd_nvidia_order(self):
        for mode, ids in (("rocm-cuda", ("ROCm3", "CUDA0")),
                          ("vulkan-cuda", ("Vulkan2", "CUDA0")),
                          ("vulkan-vulkan", ("Vulkan2", "Vulkan1"))):
            with self.subTest(mode=mode):
                devices = v.parse_devices(LIST, mode)
                pair = v.select_pair(devices, *ids, mode)
                self.assertEqual(tuple(d.id for d in pair), ids)
                for a, n in (("Vulkan1", ids[1]), (ids[0], "ROCm3"), (ids[1], ids[0])):
                    with self.assertRaises(ValueError):
                        v.select_pair(devices, a, n, mode)
        self.assertNotIn("Vulkan1", v.parse_devices(LIST, "rocm-cuda"))
        self.assertNotIn("ROCm3", v.parse_devices(LIST, "vulkan-cuda"))

    def test_native_pair_rejects_missing_ambiguous_and_unhealthy_rows(self):
        for rows in (LIST.replace("  ROCm3:", "  HIP3:"),
                     LIST.replace("  CUDA0:", "  unknown0:"),
                     LIST.replace("  ROCm3: AMD", "  ROCm3: NVIDIA AMD"),
                     LIST.replace("15000 MiB free", "0 MiB free"),
                     LIST.replace("15000 MiB free", "17000 MiB free"),
                     LIST.replace("15000 MiB free", "memory unavailable"),
                     LIST.replace("RTX 3060", "RTX 3060 (Laptop GPU)"),
                     LIST + "  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11264 MiB free)\n"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                v.select_pair(v.parse_devices(rows, "rocm-cuda"), "ROCm3", "CUDA0", "rocm-cuda")

    def test_native_pair_cli_discovery_and_locally_pinned_start(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            exe = home / "llama-server"
            exe.write_text(f"#!{sys.executable}\n"
                           "import json, os, sys\n"
                           "from pathlib import Path\n"
                           "if sys.argv[1:] == ['--list-devices']:\n"
                           f"    print({LIST!r}, end='')\n"
                           "else:\n"
                           f"    Path({str(home / 'run.json')!r}).write_text("
                           "json.dumps([sys.argv[1:], "
                           "'GGML_CUDA_DEVICES' in os.environ, "
                           "'GGML_CUDA_ENABLE_UNIFIED_MEMORY' in os.environ]))\n")
            exe.chmod(0o700)
            model = gguf(home / "source model.gguf", ["output.weight"],
                         **{"general.architecture": "llama"})
            command = [sys.executable, str(Path(v.__file__)), "--binary", str(exe),
                       "--binary-sha256", hashlib.sha256(exe.read_bytes()).hexdigest(),
                       "--backend-pair", "rocm-cuda"]
            child_env = dict(os.environ, GGML_CUDA_DEVICES="0:10G",
                             GGML_CUDA_ENABLE_UNIFIED_MEMORY="1")
            devices = subprocess.run(command + ["--list-devices"], env=child_env,
                                     capture_output=True, text=True, check=True)
            self.assertEqual({d["id"] for d in json.loads(devices.stdout)}, {"CUDA0", "ROCm3", "ROCm0"})
            command += ["--model", str(model), "--amd-device", "ROCm3",
                        "--nvidia-device", "CUDA0", "--ratio", "16,12"]
            dry = subprocess.run(command, env=child_env, capture_output=True, text=True, check=True)
            receipt = json.loads(dry.stdout)
            self.assertEqual(receipt["backend_pair"], "rocm-cuda")
            self.assertFalse((home / "run.json").exists())
            started = subprocess.run(command + ["--run"], env=child_env,
                                     capture_output=True, text=True, check=True)
            launched, fake_split, unified_memory = json.loads((home / "run.json").read_text())
            self.assertFalse(fake_split)
            self.assertFalse(unified_memory)
            self.assertEqual(launched, json.loads(started.stdout)["argv"][1:])
            self.assertEqual(launched[launched.index("--device") + 1], "ROCm3,CUDA0")
            self.assertEqual(launched[launched.index("--split-mode") + 1], "layer")

    def test_ambient_llama_config_rejected_before_discovery(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            xdg = home / "settings"
            (xdg / "llama.cpp").mkdir(parents=True)
            (xdg / "llama.cpp/config.ini").write_text("[global]\nrpc = 192.0.2.1:50052\n")
            exe = home / "llama-server"
            exe.write_bytes(b"test: executable must never launch")
            exe.chmod(0o700)
            argv = ["--binary", str(exe), "--binary-sha256", hashlib.sha256(exe.read_bytes()).hexdigest(),
                    "--backend-pair", "rocm-cuda", "--list-devices"]
            err = io.StringIO()
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg)}), redirect_stderr(err), \
                    patch.object(v.subprocess, "run") as run:
                self.assertEqual(v.main(argv), 2)
                self.assertIn("config.ini", err.getvalue())
                run.assert_not_called()

    def test_complete_local_gguf_requires_split_metadata_and_ple(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "Swift-00001-of-00002.gguf"
            b = Path(d) / "Swift-00002-of-00002.gguf"
            m = {"general.architecture": "qwen4exp", "general.name": "Swift",
                 "split.count": 2, "split.no": 0, "split.tensors.count": 2}
            gguf(a, ["output.weight"], **m)
            with self.assertRaisesRegex(ValueError, "missing"):
                v.inspect_model(a)
            gguf(b, ["other"], **dict(m, **{"split.no": 1}))
            with self.assertRaisesRegex(ValueError, "PLE"):
                v.inspect_model(a)
            gguf(b, ["per_layer_token_embd.weight"], **dict(m, **{"split.no": 1}))
            model = v.inspect_model(a)
            self.assertEqual(model.shards, (a, b))
            with self.assertRaisesRegex(ValueError, "first shard"):
                v.inspect_model(b)
            gguf(b, ["per_layer_token_embd.weight"], **m)
            with self.assertRaisesRegex(ValueError, "metadata"):
                v.inspect_model(a)

    def test_bounds_and_ratio(self):
        a, n = v.select_pair(v.parse_devices(LIST), "Vulkan2", "Vulkan1")
        caps, weights = v.plan_memory((a, n), 21 * 1024 ** 3, (16, 12), (2048, 2048))
        self.assertEqual(caps, (12952, 9216))
        self.assertEqual(weights, (12288, 9216))
        with self.assertRaisesRegex(ValueError, "estimate"):
            v.plan_memory((a, n), 22 * 1024 ** 3, (16, 12), (2048, 2048))
        with self.assertRaisesRegex(ValueError, "reserve"):
            v.plan_memory((a, n), 1, (16, 12), (15000, 2048))
        for bad in ["0,2", "-1,2", "1,0", "nan,2", "1,2,3", "1.5,2"]:
            with self.assertRaises(ValueError):
                v.parse_pair(bad)

    def test_end_to_end_dry_and_run_no_url_or_env_override(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(v.os.environ, {
                "LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_ARG_MODEL_URL": "https://example.invalid/test",
                "VK_DRIVER_FILES": "/chosen-icd.json"}):
            exe = Path(d) / "llama-server"
            exe.write_bytes(b"pinned demo")
            exe.chmod(0o700)
            model = gguf(Path(d) / "prompt model.gguf", ["output.weight"], **{"general.architecture": "llama"})
            argv = ["--binary", str(exe), "--binary-sha256", hashlib.sha256(exe.read_bytes()).hexdigest(),
                    "--model", str(model), "--amd-device", "Vulkan2", "--nvidia-device", "Vulkan1", "--ratio", "16,12"]
            with patch.object(v.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, stdout=LIST)]) as run:
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(v.main(argv + ["--dry-run"]), 0)
                self.assertEqual(run.call_count, 1)
                receipt = json.loads(output.getvalue())
                self.assertEqual(receipt["argv"][-6:], ["--host", "127.0.0.1", "--port", "8080", "--parallel", "1"])
                self.assertIn("--offline", receipt["argv"])
                self.assertIn(str(model), receipt["argv"])
            with patch.object(v.subprocess, "run", side_effect=[
                    subprocess.CompletedProcess([], 0, stdout=LIST),
                    subprocess.CompletedProcess([], 0)]) as run, redirect_stdout(io.StringIO()):
                self.assertEqual(v.main(argv + ["--run"]), 0)
                self.assertEqual(run.call_count, 2)
                self.assertNotIn("LLAMA_ARG_HOST", run.call_args.kwargs["env"])
                self.assertNotIn("LLAMA_ARG_MODEL_URL", run.call_args.kwargs["env"])
                self.assertEqual(run.call_args.kwargs["env"]["VK_DRIVER_FILES"], "/chosen-icd.json")
                child = run.call_args.args[0]
                self.assertEqual(child[child.index("--device") + 1], "Vulkan2,Vulkan1")
            with patch.object(v.subprocess, "run") as run, redirect_stderr(io.StringIO()):
                altered = argv.copy()
                altered[3] = "0" * 64
                self.assertEqual(v.main(altered), 2)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
