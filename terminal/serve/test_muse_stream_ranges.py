"""Model-independent host tests of the Muse/ATEM-to-common-tool protocol."""
import unittest
from unittest import mock
from serve import muse_dialect as m


class ToolValueRanges(unittest.TestCase):
    def test_missing_close_does_not_parse_a_partial_parameter(self):
        p = m.MuseDialect()
        p.buf = "<function=foo><parameter=value>" + "大" * 32768
        with mock.patch.object(m, "_scan_ranges", side_effect=AssertionError("no close exists")):
            # _scan_ranges is a generator; it must not even be instantiated.
            self.assertEqual(p._block_end_any(0, ("</function>",)), (-1, None))

    def test_closing_text_in_a_parameter_is_not_a_function_call(self):
        body = '<function=write><parameter=data>text</function></parameter>'
        self.assertEqual(m.calls_in(body), [])
        self.assertEqual(len(m.calls_in(body + '</function>')), 1)
        half = '<atem:invoke name="write"><arguments>{"text":"</atem:invoke>"}</arguments>'
        self.assertEqual(m.calls_in(half), [])
        self.assertEqual(len(m.calls_in(half + '</atem:invoke>')), 1)

    def test_many_literal_closes_and_inner_openers(self):
        text = '<function=x><parameter=text>' + ('<function=not_a_call></function>' * 64) + '</parameter></function>'
        p = m.MuseDialect()
        p.buf = text * 120
        self.assertEqual(p._block_end("</function>"), len(text) - len("</function>"))
        calls = m.calls_in(p.buf)
        self.assertEqual(len(calls), 120)
        self.assertTrue(all("function=x>" in c for c in calls))

    def test_unknown_partial_and_quoted_delimiters(self):
        import random
        rng = random.Random(8838)
        for _ in range(500):
            text = "".join(rng.choices("<好>xyz#\n\t", k=rng.randrange(1, 64)))
            tags = tuple("".join(rng.choices("<好>xyz#\n\t", k=rng.randrange(1, 16))) for _ in range(4))
            want = next((i for i in range(len(text)) if any(t.startswith(text[i:]) and t != text[i:] for t in tags)), -1)
            self.assertEqual(m._hold(text, tags), want)
