"""Linux packaging regressions; no model, GPU or network needed."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_tuning as st


class Packaging(unittest.TestCase):
    def test_copies_only_selected_arch_and_refuses_mislabelled_build(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, dest = root / "tables", root / "engine"
            src.mkdir()
            for arch in ("gfx1101", "gfx1201"):
                (src / f"{arch}-rocblas-5.4.a.txt").write_text(f"# measured\nSTRATA_ROCBLAS_TUNING_V1 {arch} 5.4.a\n")
            names = st.stage(dest, ["gfx1101"], 100500, src, [])
            self.assertEqual(names, ["gfx1101-rocblas-5.4.a.txt"])
            self.assertEqual(sorted(p.name for p in (dest / "tuning").iterdir()), names)
            self.assertFalse((dest / "qwen4_strp_ranks.bin").exists())
            (src / names[0]).write_text("STRATA_ROCBLAS_TUNING_V1 gfx1101 5.4.b\n")
            with self.assertRaises(SystemExit):
                st.stage(dest, ["gfx1101"], 100500, src, [])

    def test_stages_only_valid_explicit_profile_and_preserves_last_good(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            profile, dest = root / "manual.bin", root / "stage"
            data = b"STRP" + struct.pack("<5IHH", 1, 40, 256, 1, 1, 0, 0)
            data += struct.pack("<i", 0) + struct.pack("<i", -1) * (40*256-1)
            profile.write_bytes(data)
            self.assertEqual(st.stage_strp(dest, profile), "qwen4_strp_ranks.bin")
            profile.write_bytes(data[:-4])
            with self.assertRaises(ValueError):
                st.stage_strp(dest, profile)
            self.assertEqual((dest / "qwen4_strp_ranks.bin").read_bytes(), data)
            self.assertEqual(len(list(dest.iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
