"""Exact DP-path/count parity, even with small reusable ring and long unsegmented inputs."""
import random
import unittest
import strata_tokenizer as st


class PlamoLongDP(unittest.TestCase):
    def test_randomized_path_matches_original_small_algorithm(self):
        rng = random.Random(823717)
        for _ in range(20):
            tok = ['<0x%02X>' % i for i in range(256)] + sorted({'a', 'b', '中'} | {
                ''.join(rng.choices('ab中', k=rng.randrange(1, 10))) for _ in range(100)})
            t = st.Plamo3Tokenizer(tok, [rng.randrange(-15, 16) / 10000 for _ in tok])
            for _ in range(30):
                x = ''.join(rng.choices('ab中🙂', k=rng.randrange(1024)))
                baseline = t._encode_small_chunk(x)
                self.assertEqual(t._dp_chunk(x), baseline)
                self.assertEqual(t._dp_chunk(x, count_only=True), len(baseline))

    def test_large_run_and_count_use_only_ring(self):
        words = ['ab', 'a', 'b中', 'b', '中', 'hello', 'ello', 'll']
        tokens = ['<0x%02X>' % i for i in range(256)] + words
        t = st.Plamo3Tokenizer(tokens, [0] * 256 + [0.4,.2,.4,.35,.2,.8,.8,.1])
        x = "ab中hello🙂" * 10000
        expected = t._encode_small_chunk(x)
        self.assertEqual(t.encode(x), expected)
        self.assertEqual(t.encode_count(x), len(expected))
        self.assertEqual(t.decode(expected), x)

    def test_only_selected_invalid_utf8_edges_raise(self):
        t = st.Plamo3Tokenizer(['<0x%02X>' % i for i in range(256)] + ['x\ud800'])
        x = 'x\ud800'
        self.assertEqual(t._dp_chunk(x, True), 1)
        self.assertEqual(t._dp_chunk(x), [256])
        for count in (False, True):
            with self.assertRaises(UnicodeEncodeError):
                t._dp_chunk('\ud800', count)

    def test_streamed_multi_stage_regex_splits_match_eager(self):
        p = st._get_pre_compiled("deepseek3")
        text = "long 日本語𐐀 emoji🙂 1234\r\n" * 13000
        self.assertEqual(list(st._sequence_pieces(p, text)), st._sequence_findall(p, text))
