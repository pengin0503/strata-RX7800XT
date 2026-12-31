"""The compact GPU LUT and the canonical generated GGML table share one source."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_quant_header as GEN
import strata_quant_tables as T


class CompactIQ4NLCodebook(unittest.TestCase):
    def test_generated_macro_matches_canonical_bytes(self):
        header = GEN.OUT_IQ4NL.read_text(encoding="utf-8")
        self.assertEqual(header, GEN.render_iq4nl_codebook())
        line = next(x for x in header.splitlines()
                    if x.startswith("#define STRATA_IQ4NL_CODEBOOK_VALUES "))
        raw = bytes(int(x.strip()) & 255 for x in line.split("VALUES ", 1)[1].split(","))
        self.assertEqual(raw, T.KVALUES_IQ4NL)
        self.assertEqual(len(raw), 16)


if __name__ == "__main__":
    unittest.main()
