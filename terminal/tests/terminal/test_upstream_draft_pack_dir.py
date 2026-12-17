from pathlib import Path
import unittest
from strata_control.drafting import data_dir_of

class DraftPackDataDir(unittest.TestCase):
    def test_swift_and_converted_pack_layouts(self):
        root = Path("work/model-data")
        for pack in (root / "packs/swift", root / "models/qwen4-35b-a3b/main/compact/pack",
                     root / "models/qwen4-35b-a3b/metal/compact/pack"):
            with self.subTest(pack=pack):
                self.assertEqual(data_dir_of(["--pack", str(pack)]), root)
        self.assertEqual(data_dir_of(["--mtp", str(root / "mtp/rt")]), root)

    def test_missing_pack_does_not_shadow_mtp(self):
        self.assertEqual(data_dir_of(["--pack", "--mtp", "store/mtp/rt"]), Path("store"))

    def test_suffix_is_structural_not_a_search_for_ancestor(self):
        pack = Path("work/Models/data/models/qwen4/main/compact/pack")
        self.assertEqual(data_dir_of(["--pack", str(pack)]), Path("work/Models/data"))
        unrelated = Path("work/models/unrelated/main/pack")
        self.assertEqual(data_dir_of(["--pack", str(unrelated)]), unrelated.parents[1])
