"""#12131 (upstream v0.2.45): resume disk-space accounting counts completed shards AND `.part` files,
deduped and clamped to each file's expected size. Offline: temp folders + sparse files only, no network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import catalog as catalog_mod
from strata_cli.launch.catalog import Catalog, ModelRow
from strata_control import hy4_family, inkling_family


def _sparse(path: Path, size: int) -> None:
    with path.open("wb") as f:
        f.truncate(size)


class ResumeDiskAccounting(unittest.TestCase):
    def test_known_family_counts_part_and_clamps_to_expected_size(self):
        name = hy4_family.VISION_FILE
        expected = hy4_family.FILES[name][0]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            _sparse(folder / (name + ".part"), 1000)
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "hy4-flash"), 1000 / 1e9)

            # An oversized stale .part must never claim bytes beyond the pinned size.
            _sparse(folder / (name + ".part"), expected + 4096)
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "hy4-flash"), expected / 1e9)

            # A completed file next to a stale .part is counted once, at its expected size.
            _sparse(folder / name, expected)
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "hy4-flash"), expected / 1e9)

            # Other family files are also counted (completed or .part), clamped individually.
            engram = hy4_family.ENGRAM_FILE
            _sparse(folder / (engram + ".part"), 2048)
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "hy4-flash"), (expected + 2048) / 1e9)

    def test_inkling_family_uses_its_own_expected_sizes(self):
        name = inkling_family.SQ20_FILE
        expected = inkling_family.ALL_FILES[name][0]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            _sparse(folder / (name + ".part"), expected + 10)
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "inkling-2-mini"), expected / 1e9)

    def test_gguf_folder_counts_completed_and_part_without_double_counting(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            _sparse(folder / "model-00001-of-00002.gguf", 300)
            _sparse(folder / "model-00001-of-00002.gguf.part", 1000)   # stale leftover
            _sparse(folder / "model-00002-of-00002.gguf.part", 700)
            _sparse(folder / "mmproj-model-f16.gguf", 500)              # excluded
            _sparse(folder / "mmproj-model-f16.gguf.part", 500)         # excluded
            _sparse(folder / "README.md", 900)                          # excluded
            self.assertAlmostEqual(Catalog._downloaded_gb(folder, "qwen"), (300 + 700) / 1e9)

    def test_apply_disk_subtracts_resume_bytes_from_missing_space(self):
        name = hy4_family.VISION_FILE
        expected = hy4_family.FILES[name][0]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            _sparse(folder / (name + ".part"), 500_000_000)   # 0.5 GB already fetched
            row = ModelRow("hy4-flash", "SQ-64", "SQ-64", "SQ-64", "", 1000.0, 0, 0, 0,
                           "fits", "fits", False, False, False)
            cat = Catalog.__new__(Catalog)
            with mock.patch.object(cat, "data_dir", return_value=Path(td)), \
                 mock.patch.object(cat, "model_folder", return_value=folder):
                cat.apply_disk([row], {"disk_free_gb": 1007.75})
            self.assertEqual(row.verdict, "fits")
            self.assertEqual(row.disk_need_gb, 0.0)
            # Without the .part, the same free space is not enough.
            (folder / (name + ".part")).unlink()
            with mock.patch.object(cat, "data_dir", return_value=Path(td)), \
                 mock.patch.object(cat, "model_folder", return_value=folder):
                cat.apply_disk([row], {"disk_free_gb": 1007.75})
            self.assertEqual(row.verdict, "disk")
            self.assertAlmostEqual(row.disk_need_gb, 1000.0 + catalog_mod.DISK_ROOM_GB)


if __name__ == "__main__":
    unittest.main()
