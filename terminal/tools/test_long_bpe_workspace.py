"""Use the ordinary leftmost-ranked reference to check long/compact heap paths."""
import random
from unittest import TestCase
import strata_tokenizer as st


class LongBpeWorkspace(TestCase):
    def test_random_merge_rank_ties_and_stale_candidates(self):
        rng = random.Random(11282)
        for _ in range(20):
            vocab = {"a", "b", "c"}
            merges = []
            for _ in range(40):
                a, b = rng.choices(sorted(vocab), k=2)
                if len(a+b) <= 12:
                    merges.append(a+" "+b)
                    vocab.add(a+b)
            tokens = list(st.BYTE_TO_UNICODE.values()) + sorted(vocab - {"a","b","c"})
            tok = st.Tokenizer(tokens, merges, pre="qwen35")
            for _ in range(20):
                text = "".join(rng.choices("abc", k=rng.randrange(100, 250)))
                expected = tok._bpe_heap(text)
                with self.subTest(text=text[:12]):
                    tok.HEAP_MIN = len(text) + 1
                    self.assertEqual(tok._bpe(text), expected)
                    self.assertEqual(tok._bpe_heap(text, count_only=True), len(expected))

    def test_long_chunk_and_large_split_count_have_same_ids(self):
        tokens = list(st.BYTE_TO_UNICODE.values()) + ["aa", "aaa", "ab", "aab"]
        t = st.Tokenizer(tokens, ["a a", "aa a", "a b", "aa b"], pre="qwen35")
        x = "aaab" * 90000
        self.assertEqual(t.encode_count(x), len(t.encode(x)))
        self.assertEqual(t.decode(t.encode(x)), x)
        mixed = ("abc 中🙂\t\n" * 32000) + "aaab"
        self.assertEqual(t.encode_count(mixed), len(t.encode(mixed)))
        self.assertEqual(t.decode(t.encode(mixed)), mixed)
        self.assertEqual(t._bpe_heap(""), [])
        self.assertEqual(t._bpe_heap("", count_only=True), 0)
