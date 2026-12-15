import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from swift_spec_depth import spec_settings, read_speculation


class SpecDepthTest(unittest.TestCase):
    def test_native_width_contrasts_disable_suffix_on_both_sides(self):
        self.assertEqual(spec_settings('spec-2', 'A'), (3, 0))
        self.assertEqual(spec_settings('spec-2', 'B'), (2, 0))
        self.assertEqual(spec_settings('spec-4', 'A'), (3, 0))
        self.assertEqual(spec_settings('spec-4', 'B'), (4, 0))
        self.assertEqual(spec_settings('guard', 'B'), (3, 3))
        self.assertEqual(spec_settings('autosam', 'B'), (3, 4))
        with self.assertRaises(ValueError):
            spec_settings('spec-1', 'B')

    def test_measured_counts(self):
        text = 'speculation              100 rounds of 3, drafts accepted 75 of 150 (0.500), 1.75 tokens per round\n'
        self.assertEqual(read_speculation(text, 3), {'width':3, 'rounds':100, 'accepted':75,
                         'offered':150, 'acceptance':0.5, 'tokens_per_round':1.75})

    def test_bad_dispatch_evidence(self):
        line = 'speculation 100 rounds of 3, drafts accepted 75 of 150 (0.500), 1.75 tokens per round\n'
        for text in ('', line+line, line.replace('of 3,','of 4,'), line.replace('75 of 150','151 of 150'),
                     line.replace('0.500','0.900'), line.replace('1.75','2.75'),
                     'speculation 100 rounds of 3, drafts accepted 0 of 0 (0.000), 1.00 tokens per round\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_speculation(text, 3)

    def test_first_window_and_emission_accounting(self):
        # Dispatch text can be internally consistent yet impossible: the first
        # verification window is a single TTFT row, with no drafts.
        bad = 'speculation 2 rounds of 3, drafts accepted 2 of 3 (0.667), 2.00 tokens per round'
        with self.assertRaises(ValueError):
            read_speculation(bad, 3)
        line = 'speculation 2 rounds of 3, drafts accepted 2 of 2 (1.000), 2.00 tokens per round'
        self.assertEqual(read_speculation(line, 3, count=2)['accepted'], 2)  # accepted tail cropped
        for count in (1, 5, 256):
            with self.subTest(count=count), self.assertRaises(ValueError):
                read_speculation(line, 3, count=count)
        with self.assertRaises(ValueError):
            read_speculation(line + '\nspeculation  malformed', 3)

if __name__ == '__main__': unittest.main()
