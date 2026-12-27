"""Use llvm-readobj's COv5 layout without requiring an installed ROCm SDK."""

from pathlib import Path
import unittest
from unittest.mock import patch

from engine.src.kfd_native.tools import gen_hsaco_metadata as meta


NOTE = """        AMDGPU Metadata: ---
amdhsa.kernels:
  - .args:
      - .actual_access: read_only
        .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .offset: 8
        .size: 4
        .value_kind: hidden_block_count_x
    .group_segment_fixed_size: 128
    .kernarg_segment_align: 8
    .kernarg_segment_size: 264
    .private_segment_fixed_size: 0
    .symbol: a.kd
    .wavefront_size: 32
amdhsa.target: amdgcn-amd-amdhsa--gfx1101
amdhsa.version:
  - 1
  - 2
...
"""


class TestHsacoMetadata(unittest.TestCase):
    def extract(self, text):
        with patch.object(meta.subprocess, "check_output", return_value=text):
            return meta.extract_kernels("llvm-readobj", Path("fixture.hsaco"))

    def test_first_key_is_the_argument_list(self):
        kernel, = meta.parse_simple_yaml_kernels(NOTE)
        self.assertEqual(len(kernel["explicit_args"]), 1)
        self.assertEqual(kernel["explicit_args"][0][".size"], "8")
        self.assertTrue(self.extract(NOTE)[0]["has_hidden_args"])
        self.assertFalse(self.extract(NOTE.replace("hidden_block_count_x", "by_value"))[0]["has_hidden_args"])

    def test_missing_notes_or_resources_cannot_pass_strict_checks(self):
        self.assertTrue(meta.validate_strict_gfx1101([]))
        for line in (".symbol: a.kd", ".private_segment_fixed_size: 0",
                     ".group_segment_fixed_size: 128", ".wavefront_size: 32"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "fixture.hsaco"):
                self.extract(NOTE.replace(line, ""))
        for bad in ("no metadata", NOTE.replace("gfx1101", "gfx1100"), NOTE.replace("...", "")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "fixture.hsaco"):
                self.extract(bad)
        rocm102 = NOTE.replace("amdgcn-amd-amdhsa--gfx1101", "amdgpu11.01-amd-amdhsa-unknown-gfx1101")
        self.assertEqual(self.extract(rocm102)[0]["symbol"], "a.kd")

    def test_keeps_per_kernel_resource_values(self):
        first = NOTE.split("amdhsa.target")[0]
        second = NOTE.split("amdhsa.kernels:\n")[1].replace("a.kd", "b.kd").replace("size: 0", "size: 4")
        kernels = self.extract(first + second)
        self.assertEqual([k["symbol"] for k in kernels], ["a.kd", "b.kd"])
        errors = meta.validate_strict_gfx1101(kernels)
        self.assertEqual(len(errors), 1)
        self.assertIn("b.kd", errors[0])
