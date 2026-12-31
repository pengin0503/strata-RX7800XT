"""Hardware-free config-generation and validation tests."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import strata_mixed_native_config as mod
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES

AMD = "GPU-1234abcd1234abcd"
NV = "GPU-abcd1234-1234-1234-1234-1234abcd1234"
AMD_PROBE = f"""Agent 1
  Name: gfx1036
  Uuid: GPU-1234abcd1234abce
  Marketing Name: AMD Radeon Graphics
  Device Type: GPU
Agent 2
  Name: gfx1101
  Uuid: {AMD}
  Marketing Name: AMD Radeon RX 7800 XT
  Device Type: GPU
      Name: amdgcn-amd-amdhsa--gfx1101
"""
NV_PROBE = f"{NV}, NVIDIA GeForce RTX 3060, 8.6, 12288, 00000000:0B:00.0\n"


def gs(value):
    s = value.encode()
    return struct.pack("<Q", len(s)) + s


def gguf(path, meta, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for name, value in meta.items():
        header.extend(gs(name))
        header.extend(struct.pack("<II", 4, value) if isinstance(value, int) else struct.pack("<I", 8) + gs(value))
    at = 0
    for name, dim, dtype in tensors:
        header.extend(gs(name) + struct.pack("<I", len(dim)))
        count = 1
        for d in dim:
            header.extend(struct.pack("<Q", d))
            count *= d
        header.extend(struct.pack("<IQ", dtype, at))
        block, n = BLOCK_GEOMETRY[GGML_TYPES[dtype]]
        at += (count // block * n + 31) // 32 * 32
    header.extend(bytes(-len(header) % 32))
    with path.open("wb") as f:
        f.write(header)
        f.truncate(len(header) + at)  # sparse tensor extents: no model payload writes


class Config(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "base config.json"
        self.pack = self.root / "pack"
        self.pack.mkdir()
        for name in ("index.txt", "dense.bin", "native_experts.txt"):
            (self.pack / name).write_text("fixture")
        self.shards = [self.root / f"swift-{i:05d}-of-00002.gguf" for i in (1, 2)]
        self.md = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41,
                   "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": 2048,
                   "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8, "split.count": 2}
        self.layers = [[], []]
        for types, layers in mod.read_json(mod.ROSTER)["gate_up_down_type_to_layers"].items():
            for layer in layers:
                for role, dtype in zip(("gate", "up", "down"), map(int, types.split("/"))):
                    dim = [512, 2048, 256] if role == "down" else [2048, 512, 256]
                    self.layers[layer >= 20].append((f"blk.{layer}.ffn_{role}_exps.weight", dim, dtype))
        gguf(self.shards[0], {**self.md, "split.no": 0}, self.layers[0])
        gguf(self.shards[1], {"split.count": 2, "split.no": 1}, self.layers[1])
        self.ple = self.root / "ple.gguf"
        gguf(self.ple, {}, [("per_layer_token_embd.weight", [128, 32], 8)])
        self.base = {"backend": "hip", "model_name": "swift fixture", "cwd": ".",
                     "args": ["--pack", "pack", "--native", self.shards[0].name, "--ple-gguf", self.ple.name,
                              "--max-context", "65536", "--spec", "4", "--mtp", "draft", "--vision",
                              "--control-vector-layer-range", "4", "39", "--batch", "8", "--pipeline-windows", "2",
                              "--native-dense-gguf", self.shards[0].name, "--native-dense-gguf", self.shards[1].name],
                     "vision": {"exe": "vision-test"}, "user_args": ["--layer-split", "21"], "gpu": 1,
                     "log": "base.log", "before_load": "never-run", "api_key": "do-not-copy",
                     "env": {"HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "0", "HSA_ENABLE_SDMA": "1"}}
        self.write_base()
        self.hip = self.build("hip")
        self.cuda = self.build("cuda")
        self.argv = [str(self.src), "--hip-exe", str(self.hip), "--front-exe", str(self.cuda),
                     "--front-layers", "13", "--rocm-uuid", AMD, "--cuda-uuid", NV]

    def write_base(self):
        self.src.write_text(json.dumps(self.base), encoding="utf-8")

    def build(self, backend):
        d = self.root / backend
        d.mkdir()
        exe = d / "strata"
        exe.write_text("#!/bin/sh\nexit 91\n")
        exe.chmod(0o700)
        (d / "CMakeCache.txt").write_text("STRATA_MIXED_SPLIT:BOOL=ON\nSTRATA_NATIVE_EXPERTS:BOOL=ON\n"
            "STRATA_GEOMETRY:STRING=q4_lite\n"
            f"STRATA_ENABLE_HIP:BOOL={'ON' if backend == 'hip' else 'OFF'}\n"
            f"STRATA_ENABLE_CUDA:BOOL={'ON' if backend == 'cuda' else 'OFF'}\n"
            "CMAKE_HIP_ARCHITECTURES:STRING=gfx1101\nCMAKE_CUDA_ARCHITECTURES:STRING=86-real\n")
        return exe

    def run_main(self, args=None, rocm=AMD_PROBE, nv=NV_PROBE):
        out, err = StringIO(), StringIO()
        with patch.object(mod, "probe", side_effect=(rocm, nv)), redirect_stdout(out), redirect_stderr(err):
            rc = mod.main(self.argv if args is None else args)
        return rc, out.getvalue(), err.getvalue()

    def test_stable_gpu_ids_front_cut_and_source_untouched(self):
        before = self.src.read_bytes()
        rc, stdout, stderr = self.run_main()
        self.assertEqual(rc, 0, stderr)
        out = json.loads(stdout)
        self.assertEqual(self.src.read_bytes(), before)
        self.assertEqual(set(p.name for p in self.root.iterdir()),
                         {"base config.json", "pack", "hip", "cuda", "ple.gguf", *(p.name for p in self.shards)})
        self.assertEqual(out["exe"], str(self.hip))
        self.assertEqual(out["host"], "127.0.0.1")
        self.assertEqual(out["port"], 8096)
        self.assertEqual(out["parallel"], 1)
        self.assertFalse(out["mtp"])
        self.assertEqual(out["drafting"], "off")
        self.assertEqual(out["args"][-4:], ["--front-exe", str(self.cuda), "--front-layers", "13"])
        self.assertEqual(out["args"][out["args"].index("--spec")+1], "1")
        self.assertEqual(out["args"][out["args"].index("--max-context")+1], "65536")
        self.assertEqual(out["env"]["ROCR_VISIBLE_DEVICES"], AMD)
        self.assertEqual(out["env"]["STRATA_MIXED_ROCM_UUID"], AMD)
        self.assertEqual(out["env"]["STRATA_MIXED_CUDA_UUID"], NV)
        self.assertEqual(out["env"]["HSA_ENABLE_SDMA"], "0")
        self.assertEqual(out["args"].count("--native-dense-gguf"), 2)
        for k in ("gpu", "log", "before_load", "api_key", "user_args", "vision", "split_serve"):
            self.assertNotIn(k, out)
        for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            self.assertNotIn(k, out["env"])
        for k in ("--batch", "--mtp", "--vision", "--control-vector-layer-range", "--front-stage"):
            self.assertNotIn(k, out["args"])
        self.assertIn("Base engine flags omitted", stderr)

    def test_output_opt_in_never_overwrites_and_is_private(self):
        output = self.root / "new.json"
        args = self.argv + ["--output", str(output)]
        self.assertEqual(self.run_main(args)[0], 0)
        before = output.read_bytes()
        self.assertEqual(output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.run_main(args)[0], 2)
        self.assertEqual(output.read_bytes(), before)
        self.assertEqual(self.run_main(self.argv + ["--output", str(self.src)])[0], 2)
        symlink = self.root / "broken.json"
        symlink.symlink_to(self.root / "not-created.json")
        self.assertEqual(self.run_main(self.argv + ["--output", str(symlink)])[0], 2)
        self.assertFalse(symlink.exists())
        self.assertTrue(symlink.is_symlink())

    def test_gpu_staleness_duplication_and_wrong_card_rejected(self):
        for rocm, nv in ((AMD_PROBE.replace("gfx1101", "gfx1036"), NV_PROBE),
                         (AMD_PROBE.replace(AMD, "GPU-XX"), NV_PROBE),
                         ((AMD_PROBE+AMD_PROBE), NV_PROBE),
                         (AMD_PROBE, NV_PROBE+NV_PROBE),
                         (AMD_PROBE, NV_PROBE.replace("8.6", "7.5"))):
            with self.subTest(rocm=rocm, nv=nv):
                rc, out, _ = self.run_main(rocm=rocm, nv=nv)
                self.assertEqual(rc, 2)
                self.assertEqual(out, "")

    def test_invalid_cut_or_unverified_build_does_not_write(self):
        for index, value in [(6, "1"), (6, "40"), (4, "relative-path"), (4, str(self.hip))]:
            args = self.argv.copy()
            args[index] = value
            self.assertEqual(self.run_main(args)[0], 2, args)
        output = self.root / "not-written.json"
        cache = self.hip.parent / "CMakeCache.txt"
        cache.write_text(cache.read_text().replace("STRATA_MIXED_SPLIT:BOOL=ON", "STRATA_MIXED_SPLIT:BOOL=OFF"))
        self.assertEqual(self.run_main(self.argv + ["--output", str(output)])[0], 2)
        self.assertFalse(output.exists())

    def test_missing_model_roster_type_and_truncated_ple_rejected(self):
        what = self.layers[1].pop()
        gguf(self.shards[1], {"split.no": 1, "split.count": 2}, self.layers[1])
        self.assertIn("roster tensor missing", self.run_main()[2])
        self.layers[1].append((what[0], what[1], 8))
        gguf(self.shards[1], {"split.no": 1, "split.count": 2}, self.layers[1])
        self.assertIn("roster mismatch", self.run_main()[2])
        self.layers[1][-1] = what
        gguf(self.shards[1], {"split.no": 1, "split.count": 2}, self.layers[1])
        with self.ple.open("ab") as f:
            f.truncate(self.ple.stat().st_size - 8)
        self.assertIn("truncated GGUF tensor", self.run_main()[2])

    def test_pack_override_and_existing_front_rejected(self):
        (self.pack / "experts.bin").symlink_to("dangling")
        self.assertIn("would override", self.run_main()[2])
        (self.pack / "experts.bin").unlink()
        self.base["args"].extend(["--front-arg", "--batch"])
        self.write_base()
        self.assertIn("unsplit", self.run_main()[2])

    def test_sm86_memory_and_marketing_name_are_advisory_not_admission(self):
        rc, stdout, stderr = self.run_main(nv=NV_PROBE.replace("12288", "8192"))
        self.assertEqual(rc, 0)
        self.assertTrue(stdout)
        self.assertIn("no fit guarantee", stderr)
        self.assertEqual(self.run_main(rocm=AMD_PROBE.replace("RX 7800 XT","RX 7700 XT"),
                                      nv=NV_PROBE.replace("RTX 3060","RTX 3060 Ti"))[0],0)

    def test_optional_pcie_report_exact_cards_and_bridge_chain(self):
        pci = self.root / "bus" / "devices"
        pci.mkdir(parents=True)
        root = self.root / "linux" / "pci0000:00"
        bridge = root / "0000:00:02.1"
        nvidia = bridge / "0000:0b:00.0"
        amd = root / "0000:23:00.0"
        u, w = "current_link_width", "max_link_width"
        g, m = "current_link_speed", "max_link_speed"
        for dev, attrs in [
            (bridge, {u: "4", w: "4", g: "8.0 GT/s PCIe", m: "16.0 GT/s PCIe"}),
            (nvidia, {"vendor": "0x10de", u: "4", w: "16", g: "8.0 GT/s PCIe", m: "16.0 GT/s PCIe"}),
            (amd, {"vendor": "0x1002", "unique_id": AMD[4:].upper(), u: "16", w: "16",
                   g: "2.5 GT/s PCIe", m: "16.0 GT/s PCIe"}),
        ]:
            dev.mkdir(parents=True, exist_ok=True)
            (pci / dev.name).symlink_to(dev)
            for name, value in attrs.items():
                (dev / name).write_text(value + "\n")
        with patch.object(mod, "PCI_DEVICES", pci):
            rc, stdout, stderr = self.run_main(self.argv + ["--pcie-report"])
            self.assertEqual(rc, 0, stderr)
            self.assertEqual(stdout, self.run_main()[1])
            self.assertIn("AMD 0000:23:00.0 current=2.5 GT/s x16 max=16.0 GT/s x16", stderr)
            self.assertIn("NVIDIA 0000:0b:00.0 current=8.0 GT/s x4 max=16.0 GT/s x16", stderr)
            self.assertIn("upstream 0000:00:02.1 current=8.0 GT/s x4 max=16.0 GT/s x4", stderr)
            self.assertIn("not a throughput measurement", stderr)
            self.assertIn("NVIDIA path encoding-only ceilings, directional: current=3.938 GB/s max=7.877 GB/s",stderr)
            (bridge / m).unlink()
            self.assertIn("current=3.938 GB/s max=unknown",self.run_main(self.argv+["--pcie-report"])[2])
            # Missing or ambiguous on AMD must not switch to an ordinal.
            (amd / "unique_id").unlink()
            rc, _, stderr = self.run_main(self.argv + ["--pcie-report"])
            self.assertEqual(rc, 0)
            self.assertIn("AMD PCIe address unavailable", stderr)
            # A same-address directory with the wrong vendor is not trusted.
            (nvidia / "vendor").write_text("0x1002")
            rc, _, stderr = self.run_main(self.argv + ["--pcie-report"])
            self.assertEqual(rc, 0)
            self.assertIn("NVIDIA PCIe address unavailable", stderr)

    def test_serial_prefill_profile_is_explicit_and_excludes_ahead(self):
        rc, stdout, stderr = self.run_main(self.argv + ["--serial-prefill"])
        self.assertEqual(rc, 0, stderr)
        enabled = json.loads(stdout)
        self.assertEqual(enabled["env"].pop("STRATA_MIXED_PF_SERIAL"), "1")
        self.assertEqual(enabled["env"].pop("STRATA_MIXED_PF_AHEAD"), "0")
        self.assertEqual(enabled, json.loads(self.run_main()[1]))

    def test_probe_never_inherits_visibility_filters(self):
        inherited = {k: "stale" for k in mod.FILTERS}
        with patch.dict(os.environ, inherited), patch("subprocess.run") as run:
            run.return_value.returncode, run.return_value.stdout = 0, "fixture"
            self.assertEqual(mod.probe(["fixture"]), "fixture")
            self.assertEqual(run.call_args.kwargs["timeout"], 8)
            self.assertFalse(set(mod.FILTERS) & run.call_args.kwargs["env"].keys())


if __name__ == "__main__":
    unittest.main()
