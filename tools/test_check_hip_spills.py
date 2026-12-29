"""Offline tests for tools/check_hip_spills.py (no ROCm or GPU needed): note parsing, ELF scanning, baseline/list/exit codes."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import check_hip_spills as CHS  # noqa: E402

FAKE_NOTES = """Notes:
amdhsa.version: [1, 0]
amdhsa.kernels:
  - .name: _Z3hotv
    .symbol: _Z3hotv.kd
    .vgpr_count: 80
    .sgpr_count: 40
    .vgpr_spill_count: 4
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 16
    .group_segment_fixed_size: 2048
...
"""


def _fake_elf(arch=b"gfx1101"):
    data = bytearray(192)
    data[0:7] = b"\x7fELF\x02\x01\x01"
    data[18:20] = (0xE0).to_bytes(2, "little")
    data[40:48] = (128).to_bytes(8, "little")
    data[58:60] = (64).to_bytes(2, "little")
    data[60:62] = (1).to_bytes(2, "little")
    marker = b"amdgcn-amd-amdhsa--" + arch
    data[72:72 + len(marker)] = marker
    return bytes(data)


class CheckHipSpillsTests(unittest.TestCase):
    def _run(self, argv, rows):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(CHS, "extract_bundles", return_value=[("gfx1101", Path("/tmp/fake.hsaco"))]):
            with mock.patch.object(CHS, "parse_amdgpu_notes", return_value=rows):
                with mock.patch.object(CHS, "demangle_names", side_effect=lambda names, cxx=None: {n: n for n in names}):
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        rc = CHS.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_strip_params_keeps_template_arguments(self):
        self.assertEqual(CHS.strip_params("void strata::hot<int, float>(int, float)"), "void strata::hot<int, float>")
        self.assertEqual(CHS.strip_params("_Z3hotv"), "_Z3hotv")

    def test_parse_amdgpu_notes_reads_v3_yaml_entries(self):
        proc = subprocess.CompletedProcess(["llvm-readelf"], 0, stdout=FAKE_NOTES, stderr="")
        with mock.patch.object(CHS.subprocess, "run", return_value=proc) as run:
            rows = CHS.parse_amdgpu_notes("llvm-readelf", Path("fake.hsaco"))
        self.assertEqual(run.call_args[0][0], ["llvm-readelf", "--notes", "fake.hsaco"])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["name"], r["vgpr"], r["vgpr_spill"], r["private_bytes"], r["lds_bytes"]),
                         ("_Z3hotv", 80, 4, 16, 2048))

    def test_scan_embedded_amdgpu_elfs_extracts_arch_and_blob(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            binary = td / "libfake.so"
            blob = _fake_elf()
            binary.write_bytes(b"junk" + blob + b"tail")
            results = CHS.scan_embedded_amdgpu_elfs(binary, td)
            self.assertEqual(len(results), 1)
            arch, co = results[0]
            self.assertEqual(arch, "gfx1101")
            self.assertEqual(co.read_bytes(), blob)

    def test_main_reports_known_vs_new_spills_and_exit_codes(self):
        hot = {"name": "void hot", "vgpr": 80, "sgpr": 40, "vgpr_spill": 4, "sgpr_spill": 0,
               "private_bytes": 16, "lds_bytes": 2048}
        clean = {"name": "void clean", "vgpr": 32, "sgpr": 20, "vgpr_spill": 0, "sgpr_spill": 0,
                 "private_bytes": 0, "lds_bytes": 0}
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "strata"
            inp.write_bytes(b"x")
            good = td / "base.json"
            good.write_text(json.dumps({"vgpr_spill": {"gfx1101": {"void hot": 4}}}), encoding="utf-8")
            base_args = [str(inp), "--objdump", sys.executable, "--readelf", sys.executable, "--cxxfilt", sys.executable]
            # baseline allows the inherited spill
            rc, out, err = self._run(base_args + ["--baseline", str(good)], [hot, clean])
            self.assertEqual(rc, 0, err)
            self.assertIn("inspected 2 unique kernels", out)
            self.assertIn("known=1, violations=0", out)
            # no baseline: the same spill is a violation
            rc, out, err = self._run(base_args, [hot, clean])
            self.assertEqual(rc, 1)
            self.assertIn("VIOLATION [gfx1101]", err)
            self.assertIn("void hot", err)
            # --list emits CSV including the spilling kernel
            rc, out, err = self._run(base_args + ["--list", "--only-spills"], [hot, clean])
            self.assertEqual(rc, 0)
            self.assertIn("gfx1101,80,40,4,0,16,2048,void hot", out)
            # --print-baseline prints JSON snippet and exits 0
            rc, out, err = self._run(base_args + ["--print-baseline"], [hot, clean])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out), {"vgpr_spill": {"gfx1101": {"void hot": 4}}})
            # missing input and bad baseline exit codes
            rc, out, err = self._run(["missing-file"], [hot])
            self.assertEqual(rc, 77)
            bad = td / "bad.json"
            bad.write_text("{", encoding="utf-8")
            rc, out, err = self._run(base_args + ["--baseline", str(bad)], [hot])
            self.assertEqual(rc, 2)

    def test_no_amdgpu_kernels_returns_skip_code(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "strata"
            inp.write_bytes(b"not a hip binary")
            inp.write_bytes(b"not a hip binary")
            rc, out, err = self._run([str(inp), "--objdump", sys.executable, "--readelf", sys.executable,
                                      "--cxxfilt", sys.executable], [])
            self.assertEqual(rc, 77)
            self.assertIn("no AMDGPU code objects", err)

    def test_committed_baseline_is_valid_json_with_vgpr_spill_map(self):
        data = json.loads((ROOT / "tools" / "hip_spill_baseline.json").read_text(encoding="utf-8"))
        self.assertIsInstance(data.get("vgpr_spill"), dict)
        self.assertIn("gfx1100", data["vgpr_spill"])
        self.assertTrue(all(isinstance(v, dict) for v in data["vgpr_spill"].values()))


if __name__ == "__main__":
    unittest.main()
