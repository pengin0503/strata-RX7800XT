"""The optional SYCL codebook generator: output equal to the data files and to
strata_quant_tables, and usable as the two C symbols (compiled and run when a C++ compiler is on PATH).

    python -m unittest tools.test_iq2xs_host_tables -v
"""
import contextlib
import io
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gen_iq2xs_host_tables as G  # noqa: E402
import gen_strata_quant_tables as GQT  # noqa: E402
import strata_quant_tables as T  # noqa: E402


class HostTables(unittest.TestCase):
    def test_generate_check_and_detect_drift(self):
        # The fork no longer vendors the SYCL backend. Exercise the generator,
        # not an absent checkout, including missing, up-to-date and stale files.
        with tempfile.TemporaryDirectory() as td, patch.object(G, "OUT", pathlib.Path(td) / "tables.inc"), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", ["gen", "--check"]):
                self.assertEqual(G.main(), 1)
            with patch.object(sys, "argv", ["gen"]):
                self.assertEqual(G.main(), 0)
            with patch.object(sys, "argv", ["gen", "--check"]):
                self.assertEqual(G.main(), 0)
                G.OUT.write_text("stale", encoding="utf-8")
                self.assertEqual(G.main(), 1)

    def test_the_values_are_the_data_files(self):
        text = G.render()
        grid = [int(v, 16) for v in re.findall(r"0x([0-9a-f]{16})ull", text)]
        signs = [int(v, 16) for v in re.findall(r"\b0x([0-9a-f]{2}),", text)]
        self.assertEqual(len(grid), 512)
        self.assertEqual(len(signs), 128)
        self.assertEqual(b"".join(v.to_bytes(8, "little") for v in grid), T.IQ2XS_GRID)
        self.assertEqual(bytes(signs), T.KSIGNS_IQ2XS)
        for i, row in enumerate(GQT.load("iq2xs_grid")):
            self.assertEqual([(grid[i] >> (8 * j)) & 255 for j in range(8)], row, i)
        self.assertEqual(signs, GQT.load("ksigns_iq2xs")[0])

    @unittest.skipUnless(shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"), "no C++ compiler")
    def test_it_compiles_with_the_two_symbols(self):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        src = ("#include <cstdint>\n#include \"tables.inc\"\nint main() { return (host_iq2xs_grid[1] >> 56 == 8 ? 0 : 1) + (host_ksigns_iq2xs[1] == 129 ? 0 : 2)"
               " + (sizeof(host_iq2xs_grid) == 4096 ? 0 : 4) + (sizeof(host_ksigns_iq2xs) == 128 ? 0 : 8); }\n")
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "tables.inc").write_text(G.render(), encoding="utf-8")
            (pathlib.Path(d) / "t.cpp").write_text(src, encoding="utf-8")
            exe = pathlib.Path(d) / "t"
            done = subprocess.run([cxx, "-std=c++17", "-Wall", str(pathlib.Path(d) / "t.cpp"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr[-1500:])
            self.assertEqual(subprocess.run([str(exe)]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
