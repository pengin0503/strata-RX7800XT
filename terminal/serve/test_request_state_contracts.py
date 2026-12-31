"""CPU-only cross-request, cache, stream and usage invariants."""
import io
import math
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from serve import responses, server
from serve.server_parts import http_api as api, http_sampling as sampling
from serve.server_parts.engines_mix import matching_tokens, validate_resume_prefix_extension
from strata_tokenizer import PromptEncoder


class Sampling(unittest.TestCase):
    def test_integer_strings_never_pass_through_float(self):
        for raw in ("9007199254740993.0", "90071992547409930e-1"):
            req = {"seed": raw}
            sampling.check_request_sampling(req)
            self.assertEqual(req["seed"], 9007199254740993)
        for raw in ("40.0000000000000001", "1e-500", "1e500", "Infinity", "nan"):
            with self.assertRaisesRegex(ValueError, "top_k"):
                sampling.check_request_sampling({"top_k": raw})

    def test_alias_checks_and_window(self):
        req = dict(repeat_last_n="128.0")
        sampling.check_request_sampling(req)
        self.assertEqual(req.get("penalty_last_n"), 128)
        for val in (-1, 0, "0", None):
            req = dict(repeat_last_n=val)
            sampling.check_request_sampling(req)
            self.assertNotIn("penalty_last_n", req)
        for val in ("foo", True, 1.5):
            with self.assertRaisesRegex(ValueError, "repeat_last_n"):
                sampling.check_request_sampling({"repeat_last_n": val})
        sampling.check_request_sampling({"repeat_last_n": False, "penalty_last_n": 9})

    def test_tuning_invalid_magnitudes(self):
        req = {"strata_tune": {"spec_min_p": 10**400, "pcie_frac": 0.25}}
        self.assertEqual(server.StrataEngine.sampling_keys(req).strip(), "pcie_frac=0.25")

    def test_autotune_null_is_omitted(self):
        req = dict(temperature=None, sampler_preset=None,
                   rx7800xtAutoTune={"temperature": .2, "samplerPreset": "ja_chat"})
        out = sampling.apply_rx7800xt_autotune_request_overrides(req, req)
        self.assertEqual((out["temperature"], out["sampler_preset"]), (.2, "ja_chat"))
        self.assertIsNone(req["temperature"])

    def test_unsafe_resume_is_disabled(self):
        for value in (1.0, 1.5, True, None, "1"):
            self.assertEqual(validate_resume_prefix_extension([1], [1, 2], value), 0)
        self.assertEqual(matching_tokens([1], [1], -2), 0)
        with self.assertRaises(ValueError):
            matching_tokens([1, 2], [1, 3], 2, block=-1)


class PromptOwnership(unittest.TestCase):
    def test_mutable_spans_do_not_corrupt_exact_hit(self):
        tok = server.ByteTokenizer()
        enc = PromptEncoder(tok)
        text = "<|im_end|>"
        spans = [[0, len(text)]]
        enc.encode(text, spans)
        spans[0][0] = 1
        self.assertEqual(enc.count(text, spans), 1)
        self.assertEqual(enc.encode(text, spans), tok.encode(text, True, spans))

    def test_concurrent_cold_misses_do_not_evict_other_prompts(self):
        tok = server.ByteTokenizer()
        enc = PromptEncoder(tok, keep=2)
        enc.encode("neighbour")
        original, gate = tok.encode_marked, threading.Barrier(4)
        def rendezvous(*a, **kw):
            gate.wait(timeout=5)
            return original(*a, **kw)
        tok.encode_marked = rendezvous
        with ThreadPoolExecutor(max_workers=4) as pool:
            out = list(pool.map(enc.encode, ["same new prompt"] * 4))
        self.assertEqual([e[0] for e in enc.entries], ["same new prompt", "neighbour"])
        out[0].clear()
        self.assertEqual(enc.encode("same new prompt"), out[1])


class Logprobs(unittest.TestCase):
    def test_delayed_first_read_after_queue_release(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        eng.lines, eng.can_stop, eng.max_context, eng.silence_s = queue.Queue(), False, 262144, 0
        owner = threading.Event()
        lp = server.LogprobEntries(SimpleNamespace(tok=server.ByteTokenizer(), stop_ids=set()), owner=owner)
        for token, req in ((72, owner), (65, threading.Event())):
            for line in (f"T {token}", "LP -0.25", "DONE 1 1 0 1 stop 0 0 0"):
                eng.lines.put(line)
            list(eng.generate([1], 1, {"logprobs": True}, req))
        self.assertEqual([e["token"] for e in lp.spell(eng, "H")], ["H"])
        self.assertEqual(list(eng.lp_lines), [(65, "LP -0.25")])

    def test_allowed_distribution_uses_each_id_once_even_at_large_offsets(self):
        lines = server.LPLines()
        lines.append((65, "LP -1e18 65:-1e18 66:-1e18 66:-1e18"))
        lp = server.LogprobEntries(SimpleNamespace(tok=server.ByteTokenizer(), stop_ids=set()), [65, 66])
        entry, = lp.take(SimpleNamespace(lp_lines=lines))
        self.assertEqual([e["token"] for e in entry["top_logprobs"]], ["A", "B"])
        self.assertAlmostEqual(entry["logprob"], -math.log(2))

    def test_invalid_token_line_does_not_advance_utf8_state(self):
        lines = server.LPLines()
        lines.extend([(227, "LP -1 999:-2"), (65, "LP -2"), (66, "not_lp -2")])
        tok = SimpleNamespace(token_bytes=lambda t: bytes([t]))
        lp = server.LogprobEntries(SimpleNamespace(tok=tok, stop_ids=set()))
        self.assertEqual([e["token"] for e in lp.take(SimpleNamespace(lp_lines=lines))], ["A"])


class Usage(unittest.TestCase):
    def run_chat(self, done, anthropic=False):
        svc = SimpleNamespace(model_for=lambda _: "m", engine=SimpleNamespace(),
                              run=lambda *a, **k: iter([("done", done)]), tok=object(), stop_ids=set())
        make = server.anthropic_events if anthropic else server.openai_chunks
        collect = server.anthropic_collect if anthropic else server.openai_collect
        return collect(make(svc, {}, [1, 2], True, [], 9, threading.Event()))["usage"]

    def test_chat_bounds(self):
        usage = self.run_chat(dict(finish="stop", prompt_tokens=6, completion_tokens=2,
                                   reasoning_tokens=3, reused=7))
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 6)
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 2)

    def test_anthropic_invalid_counts_fall_back(self):
        usage = self.run_chat(dict(finish="stop", completion_tokens=-1, prompt_tokens=float("inf"),
                                   reused=True), True)
        self.assertEqual(usage, dict(input_tokens=1, cache_creation_input_tokens=1, cache_read_input_tokens=0,
                                     output_tokens=0))

    def test_responses_bounds(self):
        for raw in (-5, 10**400, True, float("nan"), 2.5):
            asm = responses.Assembler({}, "m", 3, {}, False, False)
            asm.finish(dict(finish="stop", prompt_tokens=raw, completion_tokens=2, reasoning_tokens=4))
            usage = asm.response["usage"]
            self.assertEqual(usage["input_tokens"], 3)
            self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], 2)


class EventStream(unittest.TestCase):
    def test_short_writes_and_frame_size(self):
        class Short(io.BytesIO):
            def write(self, b):
                return super().write(b[:3])
        raw = Short()
        writer = api._CoalescingSseWfile(raw, .25)
        view = memoryview(b"abcdefgh").cast("H")
        self.assertEqual(writer.write(view), 8)
        writer.flush(force=True)
        self.assertEqual(raw.getvalue(), b"abcdefgh")

    def test_partial_write_exception_preserves_only_unsent_suffix(self):
        class Short(io.BytesIO):
            failed = False
            writes = 0
            def write(self, b):
                self.writes += 1
                if self.writes == 2:
                    raise BlockingIOError("stalled")
                return super().write(b[:3])
        raw = Short()
        writer = api._CoalescingSseWfile(raw, .25)
        with self.assertRaises(BlockingIOError):
            writer.write(b"abcdefgh")
        self.assertEqual(raw.getvalue(), b"abc")
        writer.flush(force=True)
        self.assertEqual(raw.getvalue(), b"abcdefgh")

    def test_zero_origin_first_frame_not_held_and_empty_flush_does_not_move_window(self):
        raw = io.BytesIO()
        writer = api._CoalescingSseWfile(raw, .25)
        with patch.object(api.time, "monotonic", return_value=0.) as clock:
            writer.write(b"A")
            self.assertEqual(raw.getvalue(), b"A")
            clock.return_value = .2
            writer.flush()
            clock.return_value = .26
            writer.write(b"B")
            self.assertEqual(raw.getvalue(), b"AB")
            writer.write(b"data: [DO")
            writer.write(b"NE]\n\n")
            self.assertEqual(raw.getvalue(), b"ABdata: [DONE]\n\n")


class TokenizerInputs(unittest.TestCase):
    def test_hf_duplicate_or_malformed_id_is_not_an_override(self):
        import json
        import tempfile
        from pathlib import Path
        from strata_tokenizer import Tokenizer

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "tokenizer.json"
            def load(vocab, extra=()):
                cfg.write_text(json.dumps(dict(model=dict(vocab=vocab, merges=[], type="BPE"), added_tokens=extra)))
                return Tokenizer.from_hf(cfg)
            for vocab in ({"a": True, "b": 0}, {"a": 0, "b": 0}, {"a": 0.0}, {"a": 0, "b": 2}):
                with self.subTest(vocab=vocab), self.assertRaises(ValueError):
                    load(vocab)
            with self.assertRaises(ValueError):
                load({"a": 0, "b": 1}, [{"content": "b", "id": 0, "special": True}])
            tok = load({"a": 0, "b": 1}, [{"content": "b", "id": 1, "special": True}])
            self.assertEqual(tok.special_tokens, {"b": 1})

    def test_zero_width_special_does_not_become_a_token_between_every_character(self):
        from strata_tokenizer import Tokenizer
        tok = Tokenizer(["a", ""], [], [1, 4])
        self.assertEqual(tok.encode("aa", True), [0, 0])
        self.assertEqual(tok.encode_count("aa"), 2)
        self.assertEqual(tok.decode([0, 1, 0]), "aa")

    def test_parallel_pack_files_are_published_atomically(self):
        import tempfile
        from pathlib import Path
        import strata_tokenizer as st
        with tempfile.TemporaryDirectory() as tmp:
            gate = threading.Barrier(2)
            dest = Path(tmp) / "shared"
            original = st._atomic_replace
            def synchronized(src, dst):
                gate.wait(timeout=5)
                original(src, dst)
            with patch.object(st, "_atomic_replace", synchronized), ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda text: st._atomic_write_text(dest, text), ["first", "second"]))
            self.assertIn(dest.read_text(), ("first", "second"))
            self.assertEqual(list(Path(tmp).iterdir()), [dest])
