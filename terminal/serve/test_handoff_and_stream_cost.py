"""GPU-free, real protocol and stream tests, including slot/solo transitions."""
import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.server import (ByteTokenizer, ChatTemplate, MockEngine, Service, StopMatcher, StrataEngine, ToolMarkupHold,
                          add_carry, answer_speed, carry_leg, prompt_tokens_seen, request_stats, request_timings)


class NativeAccounting(unittest.TestCase):
    def test_handoffs_keep_all_draft_and_expert_work_once(self):
        stub = SimpleNamespace()
        carry = {}
        StrataEngine._parse_done(stub, "DONE 20 500 105 240 cancel 6 10 100 90 100 5 4 1.2 400 20 chunk=128 experts_streamed=8")
        carry_leg(carry, stub.last)
        StrataEngine._parse_done(stub, "DONE 1 520 5 11 stop 1 2 519 3 8 1 1 0.2 1 2 chunk=1 experts_streamed=0")
        StrataEngine._apply_bdone(stub, "BDONE 2 5 cancel 52 drafts=7:3".split())
        carry_leg(carry, stub.last)
        StrataEngine._parse_done(stub, "DONE 9 525 3 99 stop 3 7 524 12 13 2 0 0 1 5 chunk=1 experts_streamed=0")
        last = add_carry(carry, stub.last)
        self.assertEqual((last["generated"], last["decode_ms"]), (34, 402))
        self.assertEqual((last["drafts_offered"], last["drafts_accepted"]), (26, 13))
        self.assertEqual((last["lookups"], last["hits"], last["offloaded"]), (121, 105, 27))
        self.assertEqual((last["ram_blobs"], last["file_blobs"], last["experts_streamed"]), (8, 5, 8))
        self.assertAlmostEqual(last["file_mb"], 1.4)
        self.assertEqual((last["chunk"], last["prompt_read"], last["reused"]), (128, 400, 100))
        timings = request_timings(500, 34, last)
        self.assertEqual((timings["cache_n"], timings["prompt_n"]), (100, 400))
        self.assertEqual((timings["draft_n"], timings["draft_n_accepted"]), (26, 13))

    def test_older_engine_does_not_invent_or_erase_optional_fields(self):
        leg = {"generated": 8, "decode_ms": 90, "prompt_ms": 42}
        carry = {}
        carry_leg(carry, leg)
        self.assertNotIn("drafts_offered", add_carry(carry, leg))
        carry_leg(carry, dict(leg, drafts_offered=8, drafts_accepted=5))
        total = add_carry(carry, leg)
        self.assertEqual(total["drafts_offered"], 8)
        self.assertEqual(total["drafts_accepted"], 5)

    def test_invalid_leg_never_gives_a_partial_native_rate(self):
        good = {"generated": 25, "decode_ms": 250, "prompt_ms": 10}
        for key in ("generated", "decode_ms"):
            for bad in (float("nan"), float("inf"), -1, 10**400, False):
                with self.subTest(key=key, bad=bad):
                    result = request_stats([{**good, key: bad}, good])
                    self.assertIsNone(result[key])
                    timed = request_timings(30, 50, result)
                    self.assertIsNone(timed["predicted_per_second"])
                    self.assertIsNone(timed["decode_tok_s"])
                    json.dumps(timed, allow_nan=False)

    def test_overflowed_duration_is_unknown_not_infinity(self):
        leg = {"generated": 4, "decode_ms": 1e308, "prompt_ms": 100}
        carry = {}
        carry_leg(carry, leg)
        self.assertIsNone(add_carry(carry, leg)["decode_ms"])
        self.assertIsNone(request_stats([leg, leg])["decode_ms"])

    def test_cache_and_cancelled_input_are_bounded(self):
        for read, reused, expected in ((1, 200, 100), (500, -1, 0), (-12, -5, 0)):
            last = dict(prompt_read=read, reused=reused, prompt_ms=30, generated=2, decode_ms=20)
            tim = request_timings(100, 2, last)
            self.assertEqual((tim["cache_n"], tim["prompt_n"]), (expected, 100 - expected))
        self.assertEqual(prompt_tokens_seen(100, dict(prompt_read=-12, reused=5, finish="cancel")), 5)

    def test_missing_or_inconsistent_draft_pair_is_not_advertised(self):
        for counters in ({"drafts_offered": 30}, {"drafts_offered": 10, "drafts_accepted": 12}):
            timings = request_timings(3, 3, dict(prompt_ms=10, generated=3, decode_ms=30, **counters))
            self.assertNotIn("draft_n", timings)
            self.assertNotIn("draft_n_accepted", timings)

    def test_no_speed_for_one_token_or_unrepresentable_span(self):
        single = dict(prompt_ms=1, generated=1, decode_ms=0.8)
        self.assertIsNone(answer_speed(single, 1, 2))
        self.assertIsNone(request_timings(3, 1, single)["predicted_per_second"])
        for span in (5e-324, 1e-309):
            rates = request_timings(3, 4, dict(prompt_ms=span, generated=4, decode_ms=span))
            self.assertIsNone(rates["prompt_per_second"])
            self.assertIsNone(rates["predicted_per_second"])
            json.dumps(rates, allow_nan=False)

    def test_slot_and_whole_request_averages_have_a_real_span(self):
        live = dict(busy=True, state="decoding", prompt_tokens=100, generated=1, started=1, first_token=50)
        engine = SimpleNamespace(batch=1, slot_live=[live])
        svc = SimpleNamespace(status_lock=threading.Lock(), live_reqs={}, status=live)
        with mock.patch("serve.server.time.time", return_value=50):
            self.assertIsNone(StrataEngine.slots_view(engine)[0]["tok_s"])
            self.assertEqual(Service._tok_s_mean(svc), 0)
        live["generated"] = 160
        with mock.patch("serve.server.time.time", return_value=52):
            self.assertEqual(StrataEngine.slots_view(engine)[0]["tok_s"], 80)
            self.assertEqual(Service._tok_s_mean(svc), 80)


class StreamCost(unittest.TestCase):
    def test_tool_free_stream_does_not_keep_a_second_copy_of_its_answer(self):
        tok = ByteTokenizer()
        text = "日本語 abc " * 128 + "<st"
        svc = Service(MockEngine(tok, text, max_context=4096), tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        with mock.patch.object(ToolMarkupHold, "push", side_effect=AssertionError("unneeded markup tracking")):
            events = list(svc.run([3], False, [], 4096, {"stop": "<stop>"}, threading.Event()))
        self.assertEqual("".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content"), text)
        self.assertEqual(events[-1][0], "done")

    def test_stop_sequences_overlap_and_split_across_chunks(self):
        for split in range(9):
            matcher = StopMatcher(["abcx", "bc", "終", "bc"])
            text = "aababc終z"
            sent = matcher.push(text[:split]) + matcher.push(text[split:]) + matcher.flush()
            self.assertEqual((sent, matcher.hit), ("aaba", "bc"))
        matcher = StopMatcher(["<stop>", "あい"])
        self.assertEqual("".join(matcher.push(t) for t in "abc<stxあ") + matcher.flush(), "abc<stxあ")
