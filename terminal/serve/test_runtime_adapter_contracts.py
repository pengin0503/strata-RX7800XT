"""Runtime LoRA: native wire forms, state ownership and compatibility with older engines."""
import io
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.server_parts import engines as eng
from serve.server_parts import http_api as api
from serve.mix_serve_adapter import LoraAdapterSpec, MockMixServeSession


def initial():
    return [{"path": "stem-rft.gguf", "scale": 1.0, "estimated_vram_mib": 1.0}]


def echo(cmd, timeout):
    return "OK " + cmd


class NativeWire(unittest.TestCase):
    def test_real_scale_format_and_legacy(self):
        for line in ("OK LORA_SCALE idx=1 scale=-0.123456", "OK LORA_SCALE 1 -0.123456",
                     "OK LORA_SCALE scale=-0.123456 idx=1"):
            self.assertEqual(eng.parse_lora_scale_response(line), (1, -0.123456))
        for bad in ("idx=1 idx=0 scale=1", "idx=1 scale=nan", "idx=0 start=2", "1 scale=0.8"):
            with self.assertRaises(RuntimeError):
                eng.parse_lora_scale_response("OK LORA_SCALE " + bad)

    def test_mock_and_server_agree(self):
        adapter = MockMixServeSession(loras=[LoraAdapterSpec(path="stem-rft.gguf")])
        session = eng.MixServeLoraSession(initial(), send_command=lambda c, t: adapter.handle_command(c)[0])
        code, reply = api.handle_post_lora_scale(session, {"index": 0, "scale": 0.125})
        self.assertEqual((code, reply.get("scale")), (200, adapter.loras[0].scale))

    def test_native_index_error(self):
        def error(*_):
            return "ERR invalid_lora_index"
        session = eng.MixServeLoraSession(initial(), send_command=error)
        self.assertEqual(api.handle_post_lora_scale(session, {"index": 0, "scale": 1})[0], 404)
        self.assertEqual(api.handle_post_lora_route(session, {"task_intent": "vision"})[0], 404)

    def test_invalid_scale_never_reaches_runtime(self):
        sent = []
        session = eng.MixServeLoraSession(initial(), send_command=lambda c, t: sent.append(c) or echo(c, t))
        for n in (10**400, -1e60):
            self.assertEqual(api.handle_post_lora_scale(session, {"index": 0, "scale": n})[0], 400)
        self.assertEqual(sent, [])

    def test_layer_range_roundtrip(self):
        session = eng.MixServeLoraSession(initial(), send_command=lambda *_: "OK LORA_LAYER_MASK idx=0 start=4 end=6 scale=1")
        with self.assertRaisesRegex(RuntimeError, "range"):
            session.apply_layer_mask(0, 4, 5, 1)
        self.assertEqual(session.get_lora_telemetry()["layer_masks"], {})
        with self.assertRaises(ValueError):
            session.apply_layer_mask(0, 4, 1 << 32, 1)

    def test_scale_keeps_fp32_significant_digits(self):
        session = eng.MixServeLoraSession(initial(), send_command=echo)
        self.assertEqual(session.set_lora_scale(0, 0.12345678)["scale"], 0.12345678)
        self.assertEqual(session.apply_layer_mask(0, 3, 8, 0.12345678)["scale"], 0.12345678)
        self.assertEqual(session.get_lora_telemetry()["total_scale_commands_sent"], 1)

    def test_queue_binary_reply(self):
        lines = queue.Queue()
        lines.put(b"\n")
        lines.put(b"OK LORA_SCALE idx=0 scale=0.125000\n")
        session = eng.MixServeLoraSession(initial(), proc=SimpleNamespace(stdin=io.StringIO()), lines=lines)
        self.assertEqual(session.set_lora_scale(0, .125)["scale"], .125)


class Sessions(unittest.TestCase):
    def test_one_session_per_process_generation(self):
        engine = SimpleNamespace(spawn=("strata-mix", []), proc=object(), lines=queue.Queue(), loras=initial())
        session = eng.get_mix_serve_lora_session(engine)
        session._send_command = echo
        session.apply_task_route("vision")
        self.assertIs(session, eng.get_mix_serve_lora_session(engine))
        engine.proc, engine.lines = object(), queue.Queue()
        new = eng.get_mix_serve_lora_session(engine)
        self.assertIsNot(new, session)
        self.assertEqual(new.loras, [dict(initial()[0], index=0)])
        self.assertEqual(new.route_counts, {})
        self.assertIsNot(new.lines, session.lines)

    def test_concurrent_first_lookup(self):
        engine = SimpleNamespace(spawn=("strata-mix", []), proc=object(), loras=initial())
        entered, release = threading.Event(), threading.Event()
        orig = eng.MixServeLoraSession._normalize_initial_loras
        sessions = []

        def hold(items):
            entered.set()
            release.wait(2)
            return orig(items)

        def lookup():
            sessions.append(eng.get_mix_serve_lora_session(engine))

        with patch.object(eng.MixServeLoraSession, "_normalize_initial_loras", staticmethod(hold)):
            a, b = threading.Thread(target=lookup), threading.Thread(target=lookup)
            a.start()
            self.assertTrue(entered.wait(2))
            b.start()
            release.set()
            a.join(3)
            b.join(3)
        self.assertEqual(len(sessions), 2)
        self.assertIs(sessions[0], sessions[1])

    def test_telemetry_is_snapshot(self):
        session = eng.MixServeLoraSession(initial(), send_command=echo)
        result = session.apply_task_route("vision")
        for obj in (result, session.last_route, session.get_lora_telemetry()["last_route"]):
            obj["changed_indices"].clear()
            obj["scales"][0] = -3
            self.assertEqual(session.last_route["changed_indices"], [0])
            self.assertEqual(session.last_route["scales"], [0])

    def test_partial_route_records_acknowledged_work(self):
        items = initial() * 2
        session = eng.MixServeLoraSession(items, send_command=lambda c, t:
            "ERR invalid_lora_index" if c.startswith("LORA_SCALE 1 ") else echo(c, t))
        with self.assertRaises(IndexError):
            session.apply_task_route("vision")
        telemetry = session.get_lora_telemetry()
        self.assertEqual(telemetry["total_scale_commands_sent"], 1)
        self.assertEqual([item["scale"] for item in telemetry["loras"]], [0, 1])
        self.assertEqual(telemetry["total_route_calls"], 0)

    def test_dispatch_does_not_retry_internal_type_error(self):
        calls = []
        def fail(*args, **kw):
            calls.append(kw)
            raise TypeError("adapter failed")
        engine = SimpleNamespace(set_lora_scale=fail, apply_task_route=fail)
        with self.assertRaises(TypeError):
            eng.engine_set_lora_scale(engine, 1, 1, timeout=1)
        with self.assertRaises(TypeError):
            eng.engine_route_loras(engine, "vision")
        self.assertEqual(len(calls), 2)

    def test_legacy_signatures_keep_supported_options(self):
        engine = SimpleNamespace(apply_task_route=lambda name, has_images=False, messages=None: messages,
                                 apply_layer_mask=lambda *args: args, set_lora_scale=lambda i, scale: scale)
        self.assertEqual(eng.engine_route_loras(engine, None, messages=["hello"]), ["hello"])
        self.assertEqual(eng.engine_set_lora_layer_mask(engine, 0, 1, 2, 1), (0, 1, 2, 1))
        self.assertEqual(eng.engine_set_lora_scale(engine, 0, 1, timeout=1), 1)

    def test_auto_route_string_input_and_types(self):
        session = eng.MixServeLoraSession(initial(), send_command=echo)
        req = dict(auto_route_loras=True, input="微分をお願いします")
        self.assertEqual(api._maybe_auto_route_request(session, req)["task_intent"], "stem")
        for bad in ({"has_images": "false"}, {"task_intent": []}, {"messages": "bad"}):
            with self.assertRaises(ValueError):
                api._maybe_auto_route_request(session, {**req, **bad})


class LaunchParity(unittest.TestCase):
    def test_track_overrides_and_library_search_reach_launcher(self):
        from serve.server_parts import engines_mix
        cfg = dict(model="test.mix", ple="p.gguf", track1_4={"enable_quality_guards": True,
                   "enable_composite_drafter": False, "yarn_target_ctx": 524288, "sampler_preset": "JA_CHAT"},
                   adaptive_spec_len=False, loras=["a.gguf@0.75"])
        base = {"STRATA_MIX_ENABLE_COMPOSITE_DRAFTER": "1", "ROCM_PATH": "/opt/fixture-rocm",
                "LD_LIBRARY_PATH": "/lib/existing"}
        with patch("sys.platform", "linux"):
            args, env = eng.prepare_mix_serve_launch(cfg, "strata-mix", base)
            self.assertEqual(env.get("STRATA_MIX_ENABLE_QUALITY_GUARDS"), "1")
            self.assertEqual(env.get("STRATA_MIX_ENABLE_COMPOSITE_DRAFTER"), "0")
            self.assertEqual(env.get("STRATA_MIX_YARN_TARGET_CTX"), "524288")
            self.assertEqual(env.get("STRATA_MIX_SAMPLER_PRESET"), "ja_chat")
            self.assertEqual(env["STRATA_ADAPTIVE_SPEC_LEN"], "0")
            self.assertIn("/opt/fixture-rocm/lib", env["LD_LIBRARY_PATH"].split(":"))
            self.assertIn("--lora-scaled", args)
            self.assertEqual(engines_mix.prepare_mix_serve_launch(cfg, "strata-mix", base), (args, env))
        self.assertEqual(base["LD_LIBRARY_PATH"], "/lib/existing")
        self.assertEqual(base["STRATA_MIX_ENABLE_COMPOSITE_DRAFTER"], "1")

    def test_flags_and_context_do_not_coerce_strings_and_bools_to_true(self):
        cfg = dict(model="test.mix", ple="p.gguf", use_hip_graph="false", n_ctx=True,
                   prefill_chunk=True, mtp_rejection_sampling="0")
        args, env = eng.prepare_mix_serve_launch(cfg, "strata-mix")
        self.assertEqual(args[args.index("--graph") + 1], "0")
        self.assertEqual(args[args.index("--ctx") + 1], "32768")
        self.assertEqual(env["STRATA_SPEC_PROB"], "0")
        self.assertGreater(int(env["STRATA_MIX_PREFILL_CHUNK"]), 1)
        self.assertEqual(eng.validate_resume_prefix_extension([1], [1], True), 0)

    def test_scale_not_silently_rounded_at_launch(self):
        from serve.mix_serve_adapter import format_lora_env_specs, normalize_lora_specs
        adapters = [{"path": "a", "scale": 0.12345678}, {"path": "b", "scale": 1.0000005}]
        specs = normalize_lora_specs(adapters)
        self.assertEqual(normalize_lora_specs(format_lora_env_specs(specs)), specs)
        args, _ = eng.prepare_mix_serve_launch(dict(model="test.mix", ple="p.gguf", loras=adapters), "strata-mix")
        self.assertEqual(args[-6:], ["--lora-scaled", "a", "0.12345678", "--lora-scaled", "b", "1.0000005"])

    def test_invalid_or_disabled_config(self):
        from serve.mix_serve_adapter import normalize_lora_specs
        for enabled in (False, "false", "0", 0):
            self.assertEqual(normalize_lora_specs([dict(path="a", enabled=enabled, scale="unused")]), ())
        for bad in (dict(enabled="bad"), dict(scale=True), dict(vram_mib=False), dict(scale=10**400)):
            with self.assertRaises(ValueError):
                normalize_lora_specs([dict(path="a", **bad)])

    def test_image_inputs_follow_shared_detector(self):
        for message in (dict(images=["x"]), dict(content=[{"image_url": "x"}])):
            self.assertEqual(eng.classify_lora_task_intent(messages=[message]), ("vision", True))


class NativeFrames(unittest.TestCase):
    def test_last_path_field_is_literal(self):
        from serve.mix_serve_adapter import parse_mix_serve_line
        path = "/mnt/AI Models/日本語 scale=0.gguf"
        fields = parse_mix_serve_line("LORA 1 scale=1.000000 rank=8 tensors=10 path=" + path)["fields"]
        self.assertEqual(fields, dict(scale="1.000000", rank="8", tensors="10", path=path))

    def test_native_done_and_legacy(self):
        from serve.mix_serve_adapter import parse_mix_serve_line
        self.assertEqual(parse_mix_serve_line("DONE 4 29 12.5 15.9 length 0 0 14 0 0")["fields"],
                         dict(generated="4", prompt_tokens="29", prompt_ms="12.5", decode_ms="15.9",
                              reason="length", drafts_accepted="0", drafts_offered="0", reused="14",
                              hits="0", lookups="0"))
        self.assertEqual(parse_mix_serve_line("DONE reason=eos"), {"kind": "DONE", "fields": {"reason": "eos"}})
        for invalid in ("DONE 1 1", "DONE 1 1 bad 1.0 stop 0 0 0 0 0", "DONE 1 1 nan 1.0 stop 0 0 0 0 0"):
            self.assertEqual(parse_mix_serve_line(invalid)["kind"], "UNKNOWN")

    def test_mock_requires_strict_extension_and_rejects_stale_weights(self):
        session = MockMixServeSession(loras=[LoraAdapterSpec(path="a")])
        session.handle_command("GEN 0 7,8")
        self.assertNotIn("RESUME 2", session.handle_command("GEN 0 7,8"))
        self.assertTrue(session.handle_command("LORA_SCALE 1 0.5")[0].startswith("ERR"))
        resumed = session.handle_command("GEN 0 7,8,9")
        self.assertIn("RESUME 2", resumed)
        self.assertTrue(any(s.startswith("PP 1 1 ") for s in resumed))
        session.handle_command("LORA_SCALE 0 0.5")
        self.assertNotIn("RESUME 3", session.handle_command("GEN 0 7,8,9,10"))
        self.assertIn("RESUME 4", session.handle_command("GEN 0 7,8,9,10,11"))


class SerializedHttpRouting(unittest.TestCase):
    """Force a second request between preparing a prompt and entering its FIFO turn."""

    def setUp(self):
        from pathlib import Path
        from serve import server
        self.started, self.resume = threading.Event(), threading.Event()
        self.routes, self.observed = [], []
        self.addCleanup(self.resume.set)
        outer = self

        class Routed(server.MockEngine):
            profile = None

            def apply_task_route(self, task_intent, **kwargs):
                outer.routes.append(task_intent)
                self.profile = task_intent
                if task_intent == "fail":
                    raise RuntimeError("native adapter refused")
                return {"status": "ok"}

            def generate(self, ids, max_new, sampling, cancel, **kwargs):
                outer.observed.append((sampling.get("task_intent"), self.profile))
                yield from super().generate(ids, max_new, sampling, cancel, **kwargs)

        tok = server.ByteTokenizer()
        self.engine = Routed(tok, "ok")
        self.svc = server.Service(self.engine, tok, server.ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, intent, path="chat/completions", **extra):
        import json
        from http.client import HTTPConnection

        req = dict(model="m", auto_route_loras=True, task_intent=intent)
        req.update(extra)
        if path == "responses":
            req["input"] = "hi"
        else:
            req["messages"] = [{"role": "user", "content": "hi"}]
        client = HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=10)
        try:
            client.request("POST", "/v1/" + path, json.dumps(req), {"Content-Type": "application/json"})
            response = client.getresponse()
            return response.status, response.read()
        finally:
            client.close()

    def test_generation_owns_route(self):
        from concurrent.futures import ThreadPoolExecutor
        original = self.svc.prepare

        def interleave(*args, **kwargs):
            if kwargs["req"]["task_intent"] == "coding":
                self.started.set()
                self.assertTrue(self.resume.wait(8))
            return original(*args, **kwargs)

        with patch.object(self.svc, "prepare", interleave), ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.post, "coding")
            try:
                self.assertTrue(self.started.wait(5))
                self.assertEqual(self.post("stem")[0], 200)
            finally:
                self.resume.set()
            self.assertEqual(first.result()[0], 200)
        self.assertEqual(self.observed, [("stem", "stem"), ("coding", "coding")])
        self.assertEqual(self.routes, ["stem", "coding"])

    def test_invalid_or_unsupported_turn_does_not_mutate_state(self):
        self.assertEqual(self.post("creative", max_tokens=1.5)[0], 400)
        self.assertEqual(self.post("creative", has_images="false", stream=True)[0], 400)
        self.engine.batch = 2
        self.assertEqual(self.post("creative")[0], 400)
        self.assertEqual(self.routes, [])
        self.assertEqual(self.observed, [])

    def test_failure_releases_queue(self):
        self.assertEqual(self.post("fail")[0], 503)
        self.assertEqual(self.post("stem")[0], 200)
        self.assertEqual(self.observed, [("stem", "stem")])

    def test_other_routes_and_opt_out(self):
        for path in ("messages", "responses"):
            status, data = self.post("coding", path, stream=True)
            self.assertEqual(status, 200)
            self.assertNotIn(b"event: error", data)
        self.assertEqual(self.routes, ["coding", "coding"])
        self.assertEqual(self.observed, [("coding", "coding")] * 2)
        self.assertEqual(self.post("stem", auto_route_loras=False)[0], 200)
        self.assertEqual(self.routes, ["coding", "coding"])

    def test_invalid_constants_never_escape_json_decode(self):
        from serve.server import _load_request_json
        for data in (b'{"other":[NaN]}', b'{"top_p":Infinity,"top_p":0.5}', b'{"s":-Infinity}'):
            with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                _load_request_json(data)
        self.assertEqual(_load_request_json(b'{"text":"NaN"}'), {"text": "NaN"})
