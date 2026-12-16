"""Partial-tag parity, including overlapping prefixes and arbitrary chunk boundaries."""
import itertools
import random
import unittest
from unittest import mock

from serve.frontend import OutputParser


def reference_hold(text, tags):
    return max((n for tag in tags for n in range(1, len(tag)) if text.endswith(tag[:n])), default=0)


class ReferenceParser(OutputParser):
    def _hold(self, text, tags):
        return reference_hold(text, tags)


class HoldTests(unittest.TestCase):
    def test_ordinary_text_bypasses_tag_scanning_but_keeps_track_state(self):
        for thinking in (False, True):
            parser = OutputParser(thinking=thinking, tools=[{"name": "lookup"}], recover=True)
            parser.lead = not thinking
            before = parser._snap()
            with mock.patch.object(parser, "_feed", side_effect=AssertionError("ordinary text re-entered the parser")):
                out = parser.feed("日本語 `🙂")
            self.assertEqual([(e.kind, e.text) for e in out],
                             [("reasoning" if thinking else "content", "日本語 `🙂")])
            self.assertEqual(parser.line, before[1] + "日本語 `🙂")
            self.assertEqual(parser.buf, "")
            self.assertFalse(parser.lead)

    def test_unrelated_fresh_raw_suffix_is_not_copied_for_alias_rewrite(self):
        class Unsliceable(str):
            def __getitem__(self, item):
                raise AssertionError("lookback copied despite no eligible opener")

        parser = OutputParser(tools=[{"name": "lookup"}], recover=True)
        parser.buf = Unsliceable("値" * 64000)
        self.assertEqual(parser._prefixed(4), "")
        self.assertIs(type(parser.buf), Unsliceable)

    def test_overlapping_and_empty_tags(self):
        parser = OutputParser()
        tags = ("", "a", "aaa", "abab", "baab", "<tool_call>", "</think>")
        for size in range(8):
            for chars in itertools.product("ab<", repeat=size):
                text = "".join(chars)
                self.assertEqual(parser._hold(text, tags), reference_hold(text, tags), text)

    def test_every_real_tag_split(self):
        tags = ("<tool_call>", "</think>", "</parameter>")
        parser = OutputParser()
        for tag in tags:
            for n in range(len(tag) + 1):
                for prefix in ("", "prose\n", "<", "<<<", "🙂日本語"):
                    text = prefix + tag[:n]
                    self.assertEqual(parser._hold(text, tags), reference_hold(text, tags), text)

    def test_streamed_events_match_reference(self):
        texts = ["Reasoning.\n</think>\nAnswer café 🙂\n",
                 "Quoted `</think>` text and <tool_call> prose.",
                 "\n```xml\n<tool_call>\n```\nAnswer\n<tool_",
                 "<tool_call><function=lookup><parameter=q>abc</parameter></function></tool_call>\nDone",
                 "<tool_call><function=lookup><parameter=q>abc</parameter></function></tool_call></think>Done"]
        rng = random.Random(1028)
        for text, thinking, recover, stream_tools in itertools.product(texts, (False, True), (False, True), (False, True)):
            for _ in range(5):
                args = dict(thinking=thinking, tools=[{"name": "lookup"}], recover=recover, stream_tools=stream_tools)
                actual, expected = OutputParser(**args), ReferenceParser(**args)
                def normalized(events):
                    # Tool call IDs are deliberately random; compare their semantic contents.
                    return [(e.kind, e.text, (e.call.name, e.call.arguments) if e.call else None) for e in events]
                pos = 0
                while pos < len(text):
                    end = pos + rng.randint(1, 9)
                    delta = text[pos:end]
                    self.assertEqual(normalized(actual.feed(delta)), normalized(expected.feed(delta)))
                    pos = end
                self.assertEqual(normalized(actual.finish()), normalized(expected.finish()))


if __name__ == "__main__":
    unittest.main()
