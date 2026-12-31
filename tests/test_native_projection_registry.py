"""Discovery registry follows the actual C++ manifests, not directory guesses."""
import runpy
import unittest
from tools import sync_native_projection_registry as sync

class NativeProjectionRegistry(unittest.TestCase):
    def setUp(self):
        self.manifest=sync.MANIFEST.read_text()
        self.contract=sync.CONTRACT.read_text()
        self.layouts=runpy.run_path(str(sync.ROOT/"terminal/tools/gguf_reader.py"))["WIRE_GEOMETRY_BY_ID"]

    def test_generated_files_are_current(self):
        self.assertEqual(sync.parse_manifest(self.manifest,self.contract,self.layouts)[0]["wire"],2)
        for path,body in sync.generated_files().items():
            self.assertEqual(path.read_text(),body,str(path))

    def test_bad_wire_name_and_module_traversal_and_duplicate_declaration_are_rejected(self):
        for altered in [
            self.manifest.replace('ffn_quant::kGgmlQ4_0,"Q4_0"','ffn_quant::kGgmlQ4_0,"Q8_0"',1),
            self.manifest.replace('glimmer_q4_0_projection_gfx1101.gfx1101.hsaco','../bad.hsaco',1),
            self.manifest+self.manifest,
        ]:
            with self.subTest(altered=altered[:50]):
                with self.assertRaises(ValueError):
                    sync.parse_manifest(altered,self.contract,self.layouts)
