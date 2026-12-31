"""GPU-free, real protocol and stream tests, including slot/solo transitions."""
import json
import random
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.server import (ByteTokenizer, ChatTemplate, MockEngine, Service, StopMatcher, StrataEngine, ToolMarkupHold,
                          add_carry, answer_speed, carry_leg, prompt_tokens_seen, request_stats, request_timings)


class FinalReplyCost(unittest.TestCase):
    def invoke(self, events, anthropic=False, final_only=False, req=None):
        svc = SimpleNamespace(model_for=lambda _: "m", engine=SimpleNamespace(),
                              run=lambda *a, **k: iter(events), tok=object(), stop_ids=set())
        make = server.anthropic_events if anthropic else server.openai_chunks
        collect = server.anthropic_collect if anthropic else server.openai_collect
        items = list(make(svc, req or {}, [1, 2], True, [], 4096, threading.Event(), final_only=final_only))
        result = collect(items)
        result.pop("id")
        result.pop("created", None)
        return items, result

    def test_final_only_coalesces_text_and_tool_pieces_without_changing_calls_or_usage(self):
        from serve.frontend import Event, ToolCall
        a, b = ToolCall("a", {}), ToolCall("b", {})
        events = [("ping", None)] + [("event", Event("reasoning", "考"))] * 1000
        events += [("event", Event("content", "日"))] * 1000
        events += [("event", Event("tool_start", call=a))]
        events += [("event", Event("tool_args", s, a)) for s in '{"a": "長い"}']
        events += [("event", Event("tool_call", call=a)),
                   ("event", Event("tool_start", call=b)),
                   ("event", Event("tool_args", "{", b)),  # truncated
                   ("done", {"finish": "length", "completion_tokens": 2014, "reasoning_tokens": 1000,
                             "reused": 1, "timings": {"x": 42}, "rejected_tool_calls": 1})]
        for anthropic in (False, True):
            before, expected = self.invoke(events, anthropic)
            after, got = self.invoke(events, anthropic, True)
            self.assertEqual(got, expected)
            self.assertGreater(len(before), 2000)
            self.assertLess(len(after), 25)
            self.assertIn("考" * 1000, json.dumps(got, ensure_ascii=False))
            self.assertIn("日" * 1000, json.dumps(got, ensure_ascii=False))

    def test_final_only_keeps_distinct_tool_ids_and_logprob_boundaries(self):
        from serve.frontend import Event, ToolCall
        a, b = ToolCall("a", {}), ToolCall("b", {})
        events = [("event", Event("tool_start", call=c)) for c in (a, b)]
        events += [("event", Event("tool_args", s, c)) for s in "{}" for c in (a, b)]
        events += [("event", Event("tool_call", call=c)) for c in (a, b)]
        done = ("done", {"finish": "stop", "completion_tokens": 4})
        got = self.invoke(events + [done], final_only=True)[1]
        self.assertEqual(got, self.invoke(events + [done])[1])
        self.assertEqual(len(got["choices"][0]["message"]["tool_calls"]), 2)
        with mock.patch.object(server.LogprobEntries, "spell", side_effect=lambda _, text: [{"token": text}]) as spell:
            _, result = self.invoke([("event", Event("content", c)) for c in "日本語"] + [done],
                                    final_only=True, req={"logprobs": True})
            self.assertEqual(spell.call_count, 3)
            self.assertEqual(result["choices"][0]["logprobs"]["content"], [{"token": c} for c in "日本語"])

    def test_final_only_releases_pieces_incrementally_and_does_not_restart_a_new_engine(self):
        from serve.frontend import Event
        def events():
            for _ in range(8192):
                yield "event", Event("content", "あ")
            yield "done", {"finish": "stop", "completion_tokens": 8192}
        pieces = [len(ev.text) for kind, ev in server._final_reply_runs(events()) if kind == "event"]
        self.assertEqual(sum(pieces), 8192)
        self.assertLessEqual(max(pieces), 1024)
        svc = SimpleNamespace(model_for=lambda _: "m", engine=SimpleNamespace(gen=7),
                              end_engine_if_unchanged=mock.Mock(return_value=False))
        def interrupted():
            yield "event", Event("content", "oops")
            svc.engine.gen = 8   # the turn is released; another request restarted the engine
        with self.assertRaises(server.EngineDied):
            list(server.openai_chunks(svc, {}, [1], True, [], 4, threading.Event(),
                                      run=interrupted(), final_only=True))
        svc.end_engine_if_unchanged.assert_called_once_with(7)

    def test_http_coalescing_is_only_for_unobserved_json_and_incomplete_messages_fail(self):
        import urllib.error
        import urllib.request
        from serve.frontend import Event

        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=8192), tok,
                      ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(path, stream):
            body = {"model": "m", "max_tokens": 32, "stream": stream,
                    "messages": [{"role": "user", "content": "hi"}]}
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                response = urllib.request.urlopen(req, timeout=5)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                return response.status, response.read().decode()

        def reply(*a, **k):
            yield "event", Event("content", "ok")
            yield "event", Event("content", "123")
            yield "done", {"finish": "stop", "completion_tokens": 2}

        with mock.patch.object(svc, "run", reply), mock.patch.object(
                server, "_final_reply_runs", wraps=server._final_reply_runs) as coalesce:
            for path in ("chat/completions", "messages"):
                for monitor, stream in ((False, False), (True, False), (True, True), (False, True)):
                    svc.api_monitor = monitor
                    coalesce.reset_mock()
                    status, data = post(path, stream)
                    self.assertEqual(status, 200, data)
                    self.assertEqual(coalesce.call_count, int(not monitor and not stream))
                    if stream:
                        self.assertIn('"ok"', data)
                        self.assertIn('"123"', data)
                    else:
                        self.assertIn('"ok123"', data)
        with mock.patch.object(svc, "run", lambda *a, **k: iter([("event", Event("content", "partial"))])):
            self.assertEqual(post("messages", False)[0], 503)
            status, data = post("messages", True)
            self.assertEqual(status, 200)
            self.assertIn("event: error", data)
            self.assertNotIn("event: message_stop", data)

    def test_cancel_without_done_is_not_a_json_reply_or_a_restart(self):
        svc = SimpleNamespace(model_for=lambda _: "m", engine=SimpleNamespace(gen=7),
                              run=lambda *a, **k: iter(()), end_engine_if_unchanged=mock.Mock())
        gone = threading.Event()
        gone.set()
        for make in (server.openai_chunks, server.anthropic_events):
            with self.assertRaises(server.ClientGone):
                list(make(svc, {}, [1], False, [], 32, gone, final_only=True))
        svc.end_engine_if_unchanged.assert_not_called()

    def test_anthropic_missing_done_must_not_return_partial_success(self):
        from serve.frontend import Event
        svc = SimpleNamespace(model_for=lambda _: "m", run=lambda *a, **k: iter([("event", Event("content", "half"))]))
        for options in ({}, {"final_only": True}):
            with self.assertRaises(server.EngineDied):
                server.anthropic_collect(server.anthropic_events(svc, {}, [1], False, [], 32, threading.Event(), **options))


class StreamAssembly(unittest.TestCase):
    class Piece(str):
        def __radd__(self, other):
            raise AssertionError("collector recopied the accumulated prefix")

    def test_responses_partial_snapshots_and_failure(self):
        from serve.responses import Assembler
        from serve.frontend import Event, ToolCall
        asm = Assembler({}, "m", 8, {}, True)
        for kind in ("reasoning", "content"):
            asm.feed(Event(kind, self.Piece("前")))
            before = asm.in_progress()["response"]
            asm.feed(Event(kind, self.Piece("後")))
            self.assertEqual(before["output"][-1]["content"][0]["text"], "前")
            self.assertEqual(asm.snapshot()["output"][-1]["content"][0]["text"], "前後")
        call = ToolCall("lookup", {})
        asm.feed(Event("tool_start", call=call))
        for s in ('{"x":', '"値"'):
            asm.feed(Event("tool_args", self.Piece(s), call))
        failed = asm.failed("test")["response"]
        self.assertEqual(failed["output"][-1]["arguments"], '{"x":"値"')
        self.assertEqual(failed["output"][-1]["status"], "incomplete")
        self.assertEqual(failed["output"][1]["content"][0]["text"], "前後")

    def test_chat_collectors_preserve_blocks_and_indices(self):
        def events():
            yield "message_start", {"message": {}}
            for key, parts in (("thinking", ["A", "B"]), ("text", ["C", "D"]),
                               ("partial_json", ['{"x":', '1}']), ("partial_json", ["{"])):
                yield "content_block_start", {"content_block": (
                    {"type": "tool_use", "input": {}} if key == "partial_json" else {"type": key, key: ""})}
                for s in parts:
                    yield None
                    dtype = "input_json_delta" if key == "partial_json" else key + "_delta"
                    yield "content_block_delta", {"delta": {"type": dtype, key: self.Piece(s)}}
                yield "content_block_stop", {}
        self.assertEqual(server.anthropic_collect(events())["content"], [
            {"type": "thinking", "thinking": "AB"}, {"type": "text", "text": "CD"},
            {"type": "tool_use", "input": {"x": 1}}])

    def test_chat_interleaved_calls_and_missing_close(self):
        def chunks():
            for i, name, part in ((1, "L", "{"), (0, "B", "{"), (1, "S", "}")):
                d = {"reasoning_content": " R ", "content": " R ", "tool_calls": [
                    {"index": i, "function": {"name": self.Piece(name), "arguments": self.Piece(part)}}]}
                yield {"id": "", "model": "m", "created": 0, "usage": {},
                       "choices": [{"delta": d, "finish_reason": "length"}]}
        msg = server.openai_collect(chunks())["choices"][0]["message"]
        self.assertNotIn("reasoning_content", msg)
        self.assertEqual(msg["content"], " R " * 3)
        self.assertEqual(msg["tool_calls"], [{"id": None, "type": "function",
                                              "function": {"name": "LS", "arguments": "{}"}}])

    def test_lp_held_prefix_replays_without_rescanning_the_backlog(self):
        class Entry(dict):
            visits = 0

            def __getitem__(self, name):
                if name == "token":
                    Entry.visits += 1
                return super().__getitem__(name)

        sample = [Entry(token=token) for _ in range(512) for token in ("", "日", "本")]
        lp = server.LogprobEntries(SimpleNamespace(tok=object(), stop_ids=set()))
        with mock.patch.object(lp, "take", side_effect=[sample] + [[]] * 1023):
            for k in range(1024):
                got = lp.spell(None, "日" if k % 2 == 0 else "本")
                self.assertEqual(got, sample[k // 2 * 3 + (0 if k % 2 == 0 else 2):
                                             k // 2 * 3 + (2 if k % 2 == 0 else 3)])
        self.assertLessEqual(Entry.visits, len(sample) * 2)
        self.assertFalse(lp.pending)

    def test_logprobs_use_each_raw_entry_once(self):
        tok = SimpleNamespace(token_bytes=mock.Mock(side_effect=lambda t: bytes([t])))
        engine = SimpleNamespace(lp_lines=server.LPLines())
        engine.lp_lines.extend([(65, "LP -1 66:-1 67:-3"), (68, "LP -1 69:nan")])
        lp = server.LogprobEntries(SimpleNamespace(tok=tok, stop_ids=set()), [65, 66, 65])
        entry, = lp.spell(engine, "A")
        self.assertEqual([x["token"] for x in entry["top_logprobs"]], ["A", "B"])
        self.assertEqual(tok.token_bytes.call_count, 2)
        self.assertIsNot(entry["bytes"], entry["top_logprobs"][0]["bytes"])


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
    def service(self, engine, tok):
        return Service(engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))

    def test_plain_pass_drops_consumed_token_ids(self):
        import weakref

        class Token:
            pass

        refs = weakref.WeakSet()

        class Engine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                for _ in range(80):
                    token = Token()
                    refs.add(token)
                    yield token

        tok = ByteTokenizer()
        tok.token_bytes = lambda t: b"a"
        service = self.service(Engine(tok, "ok"), tok)
        with mock.patch.dict(server.os.environ, {"STRATA_DEBUG": ""}):
            for kind, value in service.run([1], False, [], 80, {}, threading.Event()):
                self.assertLessEqual(len(refs), 3)
        self.assertEqual((kind, value["completion_tokens"]), ("done", 80))

    def test_long_monitor_piece_only_copies_visible_tail(self):
        tok = ByteTokenizer()
        service = self.service(MockEngine(tok, "ok"), tok)
        service.status.update(busy=True, first_token=None, tail="prior")
        text = StreamAssembly.Piece("漢" * 10000)
        service._note(1, [server.Event("content", text)])
        self.assertEqual(service.status["tail"], "漢" * 600)

    def test_prefix_bounds_and_no_marker_scan_after_first_id_divergence(self):
        class Bounded(list):
            def __getitem__(self, key):
                if isinstance(key, slice) and len(range(*key.indices(len(self)))) > 4096:
                    raise AssertionError("copied the whole RESUME prefix")
                return super().__getitem__(key)

        engine = StrataEngine("missing-executable", [], lazy=True)
        engine.slot_held = [Bounded(range(32768))]
        with mock.patch.object(engine, "_last_turn", side_effect=AssertionError("impossible checkpoint")):
            self.assertEqual(engine._slot_prefix(0, [9], {}), 0)
        # The checkpoint cannot fit when another turn begins just
        # after early divergence; do not slice back through a long reply.
        engine.slot_held[0] = [1, 2, engine.TURN_ID] + [5] * 64000
        with mock.patch.object(engine, "_last_turn", side_effect=AssertionError("unrelated tail")):
            self.assertEqual(engine._slot_prefix(0, [1, 9], {}), 0)
        engine.slot_held[0] = Bounded(range(32768))
        resume = server.validate_resume_prefix_extension
        self.assertEqual(resume(engine.slot_held[0], tuple(range(32769)), 32768), 32768)
        self.assertEqual(resume(engine.slot_held[0], tuple(range(32767)) + (-1,), 32768), 0)

    def test_pick_slot_skips_scanning_after_maximal_exact_prefix(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        engine.batch, engine.slot_order = 3, [1, 0, 2]
        engine.slot_busy = [False] * 3
        turn = engine.TURN_ID
        prompt = [1] * 32767 + [turn]
        engine.slot_held = [prompt[:32767], prompt[:32767], prompt[:32767]]
        with mock.patch.object(engine, "_slot_prefix", wraps=engine._slot_prefix) as scan:
            self.assertEqual(engine.pick_slot(prompt), 1)
        self.assertEqual(scan.call_count, 1)

    def test_pipelined_slot_selection_never_reindexes_spreading_order(self):
        class NoIndex(list):
            def index(self, *args):
                raise AssertionError("quadratic reindex of slot order")

        engine = StrataEngine("missing-executable", [], lazy=True)
        engine.batch, engine.slot_gs = 12, 4
        engine.slot_order = NoIndex(g * 4 + i for i in range(4) for g in range(3))
        for mask in range(1 << engine.batch):
            engine.slot_busy = [bool(mask & (1 << b)) for b in range(engine.batch)]
            free = [b for b in engine.slot_order if not engine.slot_busy[b]]
            want = next((b for b in free if any(engine.slot_busy[b + 1:b - b % 4 + 4])),
                        free[0] if free else None)
            self.assertEqual(engine.pick_slot([1, 2, 3]), want, mask)

    def test_standin_uses_whole_plain_runs_and_preserves_spans(self):
        class Text(str):
            def __getitem__(self, key):
                if not isinstance(key, slice):
                    raise AssertionError("per-character UTF-8 encoding")
                return super().__getitem__(key)

        tok = ByteTokenizer()
        part = "東京" * 4096 + "<|im_end|>"
        text = Text(part + "<|im_end|>")
        ids, marks = tok.encode_marked(text, True, [(len(part) - 10, len(part))])
        self.assertEqual(ids, list(part.encode()) + [257])
        self.assertEqual(marks, [(len(text), len(ids))])
        self.assertEqual(tok.decode(ids), text)

    def test_fast_live_window_and_stall_are_not_the_whole_request_mean(self):
        tok = ByteTokenizer()
        svc = self.service(MockEngine(tok, "abc"), tok)
        svc.status.update(busy=True, started=99, first_token=None)
        with mock.patch("serve.server.time.time", return_value=100) as clock:
            for n in range(1, 1651):
                clock.return_value = 100 + n / 100 if n <= 1200 else 112 + (n - 1200) / 150
                svc._note(n, [])
            live = svc.metrics()["live"]
            self.assertAlmostEqual(live["tok_s"], 150, delta=1)
            self.assertAlmostEqual(live["tok_s_mean"], 110, delta=1)
            self.assertLessEqual(len(svc.rate), 32)
            # Another request can be reading while this one is still decoding.
            svc.live_reqs = {1: (dict(svc.status), svc.rate), 2: (dict(svc.status, first_token=None), [])}
            self.assertAlmostEqual(svc.metrics()["live"]["tok_s"], 150, delta=1)
            clock.return_value += 3
            self.assertEqual(svc._tok_s(), 0)

    def test_cancelled_before_admission_does_not_count_a_prompt_read(self):
        tok, cancel = ByteTokenizer(), threading.Event()
        engine = StrataEngine("strata", [], lazy=True)
        engine.unloaded = False
        engine.alive = lambda: True
        engine.gen = engine.batch = 2
        engine.slot_cv = threading.Condition()
        engine.waiting, engine.wait_lens, engine.arrivals = 0, [], []
        engine.ctl = mock.Mock()
        engine.ctl.acquire.side_effect = lambda timeout: cancel.set() or False
        engine._send = mock.Mock()
        svc = self.service(engine, tok)
        with mock.patch("serve.server.ADMIT_SHORT_FIRST", 0):
            done = list(svc.run([2] * 32768, False, [], 1024, {}, cancel))[-1][1]
        self.assertEqual(done["finish"], "cancel")
        engine._send.assert_not_called()
        self.assertEqual((svc.totals["prompt_tokens"], svc.totals["requests"]), (0, 0))
        self.assertEqual((svc.history[-1]["prompt_total"], svc.history[-1]["prompt_tokens"]), (32768, 0))

    def timed(self, script, cap=256, thinking=True, sampling=None):
        tok = ByteTokenizer()

        class Engine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                n = 0
                try:
                    for n, token in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings), 1):
                        clock.return_value = 100 + 0.04 + n * 0.01
                        yield token
                finally:
                    self.last = dict(prompt_tokens=len(ids), prompt_read=len(ids), generated=n,
                                     reused=0, prompt_ms=40., decode_ms=n * 10., finish="length")

        svc = self.service(Engine(tok, script), tok)
        with mock.patch("serve.server.time.perf_counter", return_value=100) as clock:
            done = list(svc.run([1], thinking, [], cap, sampling or {}, threading.Event()))[-1][1]
        self.assertEqual(svc.last_timings["ttfa_ms"], done["timings"]["ttfa_ms"])
        return done["timings"]

    def test_only_hidden_thinking_has_no_answer_clock(self):
        timings = self.timed("abcde" * 200, 1000)
        self.assertEqual(timings["decode_tok_s"], 100.)
        self.assertEqual(timings["think_tok_s"], 100.)
        self.assertIsNone(timings["ttfa_ms"])
        self.assertIsNone(timings["answer_tok_s"])
        self.assertEqual(timings["effective_answer_tok_s"], 0.)

    def test_visible_clock_excludes_thinking_separator_stop_and_eos(self):
        hidden = "abcde" * 20 + "</think>\n\n"
        for suffix, sampling in (("", {}), ("<stop>more", {"stop": "<stop>"})):
            timings = self.timed(hidden + "answer" * 10 + suffix, sampling=sampling)
            self.assertEqual(timings["ttfa_ms"], 40 + (len(hidden) + 1) * 10)
            self.assertEqual(timings["answer_tok_s"], 100.)
            self.assertEqual(timings["effective_answer_tok_s"], round(60000 / timings["predicted_ms"], 1))

    def test_partial_stop_is_visible_only_when_flushed(self):
        timings = self.timed("<s", thinking=False, sampling={"stop": "<stop>"})
        self.assertEqual(timings["ttfa_ms"], 70.)
        self.assertIsNone(timings["answer_tok_s"])
        self.assertAlmostEqual(timings["effective_answer_tok_s"], 66.7)

    def test_utf8_visible_tokens_are_not_unicode_character_counts(self):
        timings = self.timed("abc</think>\n\n東京")
        self.assertEqual(timings["ttfa_ms"], 200.)  # first whole UTF-8 character
        self.assertEqual(timings["effective_answer_tok_s"], 30.)  # six byte-token IDs, 200 ms of decode

    def test_mixed_token_marks_the_first_visible_answer_once(self):
        from serve.server import Event, StreamTimings
        clock = StreamTimings(10.)
        with mock.patch("serve.server.time.perf_counter", return_value=11.):
            clock.token([Event("reasoning", "hidden"), Event("content", "visible")],
                        "hidden</think>visible", SimpleNamespace(state="content"))
        self.assertEqual(clock.fields({"decode_ms": 500})["ttfa_ms"], 1000.)
        self.assertEqual(clock.answer.count, 1)

    def test_coalesced_waiter_releases_its_reservation_on_timeout_or_close(self):
        from serve.server import QueueWaitExpired
        for mode in ("timeout", "close", "restart"):
            engine = StrataEngine("strata", [], lazy=True)
            engine.gen, engine.batch = 7, 2
            engine.slot_busy, engine.slot_claims = [True, False], {0}
            engine.slot_cv, engine.alive = threading.Condition(), lambda: True
            cancel = threading.Event()

            def waiting(*args, **kwargs):
                cancel._strata_preslot = 0
                cancel._strata_preslot_gen = engine.gen
                if mode == "timeout":
                    raise QueueWaitExpired("expired")
                if mode == "restart":
                    engine.gen += 1  # slot zero now belongs to someone else
                yield None

            engine._take_control = waiting
            gen = engine.generate_batched([2] * 64, 100, {}, cancel)
            if mode == "timeout":
                with self.assertRaises(QueueWaitExpired):
                    next(gen)
            else:
                self.assertIsNone(next(gen))
                gen.close()
            self.assertIsNone(cancel._strata_preslot)
            self.assertEqual(engine.slot_busy[0], mode == "restart")
            self.assertEqual(0 in engine.slot_claims, mode == "restart")

    def test_tool_free_stream_does_not_keep_a_second_copy_of_its_answer(self):
        tok = ByteTokenizer()
        text = "日本語 abc " * 128 + "<st"
        svc = Service(MockEngine(tok, text, max_context=4096), tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        with mock.patch.object(ToolMarkupHold, "push", side_effect=AssertionError("unneeded markup tracking")):
            events = list(svc.run([3], False, [], 4096, {"stop": "<stop>"}, threading.Event()))
        self.assertEqual("".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content"), text)
        self.assertEqual(events[-1][0], "done")

    def test_tool_history_is_read_once_and_declares_previously_called_tool(self):
        tok = ByteTokenizer()
        text = '<tool_call>\n{"name":"historical","arguments":{}}\n</tool_call>'
        svc = self.service(MockEngine(tok, text, max_context=4096), tok)
        tools = [{"name": "current", "parameters": {"type": "object", "properties": {}}}]
        sampling = {"messages": [
            {"role": "assistant", "tool_calls": [{"id": str(i), "function": {"name": "historical"}}]}
            for i in range(1024)
        ]}
        with mock.patch.object(server, "with_history_tools", wraps=server.with_history_tools) as scan:
            events = list(svc.run([3], False, tools, 256, sampling, threading.Event(), declared_only=True))
        self.assertEqual([ev.call.name for kind, ev in events if kind == "event" and ev.kind == "tool_call"],
                         ["historical"])
        self.assertEqual(events[-1][1]["finish"], "stop")
        self.assertEqual(scan.call_count, 1)

    def test_stop_sequences_overlap_and_split_across_chunks(self):
        for split in range(9):
            matcher = StopMatcher(["abcx", "bc", "終", "bc"])
            text = "aababc終z"
            sent = matcher.push(text[:split]) + matcher.push(text[split:]) + matcher.flush()
            self.assertEqual((sent, matcher.hit), ("aaba", "bc"))
        matcher = StopMatcher(["<stop>", "あい"])
        self.assertEqual("".join(matcher.push(t) for t in "abc<stxあ") + matcher.flush(), "abc<stxあ")


class CoalesceWait(unittest.TestCase):
    """S08: coalesce waits wake on arrivals, full capacity and cancellation."""

    def engine(self):
        e = StrataEngine("strata", [], lazy=True)
        e.gen, e.batch = 5, 3
        e.slot_busy, e.slot_claims = [True, False, False], {0}       # the leader owns slot 0
        e.slot_held, e.sent = [[], [], []], []
        e.slot_cv, e.arrivals, e.wait_lens, e.waiting = threading.Condition(), [], [], 0
        e._send = lambda text,**kwargs: e.sent.append(text)
        e.pick_slot = lambda prompt: next((b for b in range(e.batch) if not e.slot_busy[b]), None)
        return e

    @staticmethod
    def waiter(prompt, cancel, at):
        return [len(prompt), at, True, prompt, cancel]

    def test_full_follower_capacity_ends_the_wait_before_its_deadline(self):
        e = self.engine()
        now = time.monotonic()
        e.arrivals = [now, now]
        e.wait_lens = [self.waiter([2] * 64, threading.Event(), now),
                       self.waiter([3] * 64, threading.Event(), now)]
        with mock.patch.multiple(server, COALESCE_PREFILL=3, COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=500,
                                 COALESCE_BURST_MS=1000, COALESCE_TOKENS=16384):
            started = time.monotonic()
            e._coalesce(threading.Event(), [1] * 40)
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.10)
        self.assertEqual(len(e.sent), 2)

    def test_arrival_wakes_the_wait_early(self):
        e = self.engine()
        now = time.monotonic()
        e.arrivals = [now]
        e.wait_lens = [self.waiter([2] * 64, threading.Event(), now)]

        def arrive():
            with e.slot_cv:
                e.arrivals.append(time.monotonic())
                e.wait_lens.append(self.waiter([3] * 64, threading.Event(), time.monotonic()))
                e.slot_cv.notify_all()

        timer = threading.Timer(0.02, arrive)
        timer.start()
        try:
            with mock.patch.multiple(server, COALESCE_PREFILL=3, COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=500,
                                     COALESCE_BURST_MS=1000, COALESCE_TOKENS=16384):
                started = time.monotonic()
                e._coalesce(threading.Event(), [1] * 40)
                elapsed = time.monotonic() - started
        finally:
            timer.join()
        self.assertLess(elapsed, 0.15)
        self.assertEqual(len(e.sent), 2)

    def test_cancellation_ends_the_wait_without_reserving_slots(self):
        e = self.engine()
        now = time.monotonic()
        e.arrivals = [now]
        e.wait_lens = [self.waiter([2] * 64, threading.Event(), now)]
        cancel = threading.Event()
        timer = threading.Timer(0.02, cancel.set)
        timer.start()
        try:
            with mock.patch.multiple(server, COALESCE_PREFILL=3, COALESCE_MIN_REQS=2, COALESCE_WAIT_MS=500,
                                     COALESCE_BURST_MS=1000, COALESCE_TOKENS=16384):
                started = time.monotonic()
                e._coalesce(cancel, [1] * 40)
                elapsed = time.monotonic() - started
        finally:
            timer.join()
        self.assertLess(elapsed, 0.12)
        self.assertEqual(e.sent, [])
        self.assertEqual(e.slot_busy, [True, False, False])


class LongStopList(unittest.TestCase):
    def test_single_long_stop_does_not_rebuild_the_buffer_at_each_delta(self):
        class CountedStop(str):
            slices = 0

            def __getitem__(self, key):
                if isinstance(key, slice):
                    self.slices += 1
                return super().__getitem__(key)

        stop = CountedStop("あ" * 2047 + "終")
        matcher = StopMatcher([stop])
        for _ in range(2047):
            self.assertEqual(matcher.push("あ"), "")
        # The candidate retains an integer match length, not a rebuilt copy.
        self.assertEqual(matcher._long_stop_matched, 2047)
        self.assertEqual(stop.slices, 0)
        self.assertEqual(matcher.push("あ"), "あ")  # overlapping suffix still live
        self.assertEqual(matcher.held, "あ" * 2047)
        self.assertEqual(matcher.push("終余り"), "")
        self.assertEqual(matcher.hit, stop)
        self.assertEqual(matcher.flush(), "")

    def test_single_long_stop_does_not_prepare_unused_failure_links(self):
        stop = "a" + "b" * 8191
        matcher = StopMatcher([stop])
        self.assertEqual(matcher.push(" a"), " ")
        self.assertIsNone(matcher._long_stop_fail)
        self.assertEqual(matcher.push("c"), "ac")
        self.assertIsNone(matcher._long_stop_fail)
        self.assertEqual(matcher.push("ab"), "")
        self.assertEqual(matcher.push("c"), "abc")
        self.assertEqual(len(matcher._long_stop_fail), 2)
        self.assertEqual(matcher.flush(), "")

    def test_single_long_stop_matches_native_search_and_holdback_per_chunk(self):
        rng = random.Random(32211)
        for stop in ("ab" * 31 + "🌏x", "あ" * 255 + "終", "abcdefgh" * 8 + "重"):
            for _ in range(160):
                dirty = "".join(rng.choice((stop, stop[:-1], "終", "a", "あ", "\n", "🌏"))
                                for _ in range(10))
                matcher = StopMatcher([stop])
                held, hit, offset = "", None, 0
                while offset < len(dirty):
                    step = rng.randrange(1, 79)
                    part = dirty[offset:offset + step]
                    offset += step
                    if hit is not None:
                        self.assertEqual(matcher.push(part), "")
                        continue
                    buf = held + part
                    found = buf.find(stop)
                    if found >= 0:
                        expected, held, hit = buf[:found], "", stop
                    else:
                        k = next((i for i in range(min(len(buf), len(stop) - 1), 0, -1)
                                  if buf.endswith(stop[:i])), 0)
                        expected, held = buf[:len(buf) - k], buf[len(buf) - k:]
                    self.assertEqual(matcher.push(part), expected)
                    self.assertEqual((matcher.held, matcher.hit), (held, hit))
                self.assertEqual(matcher.flush(), held)
                self.assertEqual(matcher.flush(), "")

    def test_marker_free_deltas_need_no_stop_scans(self):
        for stops in (["</s>"], ["<a>", "⭐️", "終わり", "END", "<b>"],
                      ["<stop-%d>" % i for i in range(65)]):
            matcher = StopMatcher(stops)
            with mock.patch.object(matcher, "_search") as search:
                for text in ("日本語", "hello", " café🙂"):
                    self.assertEqual(matcher.push(text), text)
                search.search.assert_not_called()
            self.assertEqual(matcher.push("prefix<"), "prefix")
            self.assertEqual(matcher.push(stops[0][1:]), "")
            self.assertEqual(matcher.hit, stops[0])

    def test_regex_search_matches_the_ordered_reference_at_every_split(self):
        stops = ["</think>", "</think", "<stop>", "終", "abc", "bc", "<stop> end", "x"]
        unique = tuple(dict.fromkeys(stops))
        self.assertIsNotNone(StopMatcher(stops)._search)

        def reference(parts):
            held, hit, out = "", None, ""
            for text in parts:
                if hit is not None:
                    continue
                buf = held + text
                first = None
                for s in unique:
                    i = buf.find(s)
                    if i >= 0 and (first is None or i < first[0]):
                        first = (i, s)
                if first is not None:
                    out += buf[:first[0]]
                    held, hit = "", first[1]
                    continue
                keep = 0
                for s in unique:
                    for k in range(min(len(s) - 1, len(buf)), keep, -1):
                        if buf.endswith(s[:k]):
                            keep = k
                            break
                held = buf[len(buf) - keep:] if keep else ""
                out += buf[:len(buf) - keep]
            return out, held, hit

        for text in ("hello </think", "x abc bc 終 <stop> end", "a <stop> b", "</think"):
            expected = reference([text])
            for cut in range(len(text) + 1):
                matcher = StopMatcher(stops)
                out = matcher.push(text[:cut]) + matcher.push(text[cut:])
                self.assertEqual((out, matcher.held, matcher.hit), expected, cut)
            matcher = StopMatcher(stops)
            out = "".join(matcher.push(ch) for ch in text)
            self.assertEqual((out, matcher.held, matcher.hit), expected, "one character at a time")

    def test_long_stop_does_not_slice_prefixes_at_impossible_starts(self):
        class CountedString(str):
            cuts = 0

            def __getitem__(self, key):
                if isinstance(key, slice):
                    self.cuts += 1
                return super().__getitem__(key)

        delimiter = CountedString("止" + "あ" * 1023 + "END")
        matcher = StopMatcher([delimiter])
        plain = "い" * 2048
        self.assertEqual(matcher.push(plain), plain)
        self.assertEqual(matcher.held, "")
        self.assertEqual(delimiter.cuts, 0)
        prefix = str(delimiter)[:-3]
        self.assertEqual(matcher.push("head:" + prefix[:123]), "head:")
        self.assertEqual(matcher.push(prefix[123:]), "")
        self.assertEqual(matcher.held, prefix)
        self.assertEqual(matcher.push("END tail"), "")
        self.assertEqual(matcher.hit, delimiter)
        self.assertEqual(matcher.flush(), "")

    def test_long_stop_keeps_longest_live_suffix_without_early_tie_change(self):
        long = "ab" * 40
        for stops in ([long + "x", long + "xy"], [long + "xy", long + "x"]):
            for split in range(len(long) + 1):
                matcher = StopMatcher(stops)
                self.assertEqual(matcher.push("head:" + long[:split]), "head:")
                self.assertEqual(matcher.push(long[split:]), "")
                self.assertEqual(matcher.held, long)
                self.assertEqual(matcher.push("xy tail"), "")
                self.assertEqual(matcher.hit, stops[0])

    def test_oversized_stop_lists_skip_regex_without_changing_matches(self):
        shared = ["終了", "abc", "ab"]
        for stops in (shared + [f"never-{i}" for i in range(62)],
                      shared + ["never", "z" * 4096]):
            with self.subTest(count=len(stops), chars=sum(map(len, stops))):
                for parts in (("ok a", "bc trailing"), ("ok 終", "了abc"), ("ok x",)):
                    matcher = StopMatcher(stops)
                    self.assertIsNone(matcher._search)
                    control = StopMatcher(shared)  # same effective stops in this output
                    self.assertEqual([matcher.push(p) for p in parts], [control.push(p) for p in parts])
                    self.assertEqual((matcher.held, matcher.hit), (control.held, control.hit))
