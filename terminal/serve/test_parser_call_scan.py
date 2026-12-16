"""Wrapped-call precheck parity against the original structural walk."""
import itertools
import random
import unittest
from unittest.mock import patch

from serve import frontend


class ReferenceParser(frontend.OutputParser):
    def _wrapped_call_end(self):
        return frontend.call_end(self.buf, self._final)


def events_without_ids(events):
    return [(e.kind, e.text, (e.call.name, e.call.arguments) if e.call else None) for e in events]


class CallScanTests(unittest.TestCase):
    def test_chunk_boundaries_literal_tags_multiple_calls_and_recovery(self):
        def call(value):
            return "<tool_call><function=write><parameter=text>" + value + "</parameter></function></tool_call>"
        bodies = [call("ordinary"), call("literal </tool_call> text </function> here"),
                  call("literal </parameter> prose"), call("a") + call("b"),
                  call("unfinished")[:-5], call("incomplete </tool_call> prose")[:-30],
                  "<tool_call><function=write></function></tool_call>",
                  "<function=write><parameter=text>bare</parameter></function>",
                  "<tool_call><function=write><parameter=text>a</parameter></function>"
                  "<parameter=write><parameter=text>b</parameter></function></tool_call>"]
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        rng = random.Random(1030)
        for text, stream, recover in itertools.product(bodies, (False, True), (False, True)):
            # Every fixed chunk width, plus random partitions; compare after EACH feed.
            for width in range(1, 16):
                a = frontend.OutputParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                b = ReferenceParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                pos = 0
                while pos < len(text):
                    end = pos + (rng.randint(1, 20) if width == 15 else width)
                    delta = text[pos:end]
                    self.assertEqual(events_without_ids(a.feed(delta)), events_without_ids(b.feed(delta)))
                    pos = end
                self.assertEqual(events_without_ids(a.finish()), events_without_ids(b.finish()))

    def test_no_structural_rescans_until_closer_and_reset_for_next_call(self):
        parser = frontend.OutputParser(thinking=False)
        with patch.object(frontend, "call_end", wraps=frontend.call_end) as walk:
            for _ in range(2):
                parser.feed("<tool_call><function=write><parameter=text>")
                before = walk.call_count
                for _ in range(100):
                    parser.feed("abcdefgh")
                self.assertEqual(walk.call_count, before)
                for char in "</parameter></function></tool_call>":
                    parser.feed(char)
                # A closer may need one extra final-state probe to distinguish #4701 lookahead from a literal tag.
                self.assertGreaterEqual(walk.call_count - before, 1)
                self.assertLessEqual(walk.call_count - before, 2)
                parser.finish()                    # #4701: a closed call waits for what might follow it; the end of the turn settles it
                self.assertEqual(parser._call_end_checked, 0)


class HeldBodyTests(unittest.TestCase):
    TOOLS = [{"name": "write", "parameters": {"properties": {
        "text": {"type": "string"}, "data": {"type": "array"}}}}]
    HEAD = "<function=write><parameter=text>"
    END = "</parameter></function></tool_call>"

    def test_plain_body_is_held_without_rewalking_or_recopied_prefix(self):
        # Each of these states must wait for markup, not emit an argument delta.
        examples = [
            (True, True, "<tool_call>" + self.HEAD, self.END),
            (True, False, self.HEAD, "</parameter></function>"),
            (False, True, '<tool_call>{"name":"write","arguments":{"text":"', '"}}</tool_call>'),
            (False, False, '<tool_call>\n<invoke name="write">\n<parameter name="text">',
             '</parameter>\n</invoke>\n</tool_call>'),
            (False, False, "<tool_call>" + self.HEAD, self.END),
            (False, True, "<tool_call><function=write><parameter=data>[\"", '\"]' + self.END),
        ]
        value = "日本語🙂" * 240
        for thinking, stream, head, tail in examples:
            with self.subTest(head=head, thinking=thinking, stream=stream):
                p = frontend.OutputParser(thinking=thinking, tools=self.TOOLS, stream_tools=stream, recover=True)
                events = p.feed(head + value)
                prefix = p.buf
                with patch.object(p, "_feed", side_effect=AssertionError("reparsed a plain held body")):
                    for _ in range(500):
                        self.assertEqual(p.feed("a🙂"), [])
                        self.assertFalse(p.clean)
                self.assertIs(p.buf, prefix)
                for char in tail:
                    events.extend(p.feed(char))
                events.extend(p.finish())
                value_all = value + "a🙂" * 500
                args = {"data": [value_all]} if "<parameter=data>" in head else {"text": value_all}
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [args])

    def test_a_cut_flushes_all_text_and_reasoning_limit_crosses_on_the_same_delta(self):
        for head in ("<tool_call>" + self.HEAD, self.HEAD):
            p = frontend.OutputParser(thinking=True, tools=self.TOOLS, recover=True)
            self.assertFalse(p.feed(head + "x" * 600))
            self.assertFalse(p.feed("abc🙂"))
            self.assertEqual(events_without_ids(p.finish("cancel")), [("reasoning", head + "x" * 600 + "abc🙂", None)])
            p = frontend.OutputParser(thinking=True, tools=self.TOOLS, recover=True)
            self.assertFalse(p.feed(head + "x" * 600))
            n = frontend.RCALL_MAX - len(self.HEAD) - 600
            self.assertFalse(p.feed("🙂" * n))
            self.assertEqual(events_without_ids(p.feed("overflow")), [
                ("reasoning", head + "x" * 600 + "🙂" * n + "overflow", None)])

    def test_streamed_strings_and_pending_closers_are_not_deferred(self):
        p = frontend.OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, recover=True)
        p.feed("<tool_call>" + self.HEAD + "x" * 620)
        self.assertEqual([(e.kind, e.text) for e in p.feed("plain")], [("tool_args", "plain")])
        p = frontend.OutputParser(thinking=True, tools=self.TOOLS, recover=True)
        p.feed("<tool_call>" + self.HEAD + "x" * 620 + "</thi")
        self.assertEqual(p.feed("nk>answer")[-1].text, "answer")


if __name__ == "__main__":
    unittest.main()
