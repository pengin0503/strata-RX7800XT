"""Hardware-free unit tests for strata-mix --serve LoRA wire protocol."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TERMINAL_DIR = REPO_ROOT / "terminal"
SERVE_DIR = TERMINAL_DIR / "serve"
for _p in (str(TERMINAL_DIR), str(SERVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve.server_parts.engines import (  # noqa: E402
    MixServeLoraSession,
    parse_lora_layer_mask_response,
)
from serve.server_parts.http_api import (  # noqa: E402
    Server,
    handle_get_lora_telemetry,
    handle_post_lora_route,
)

from mix_serve_adapter import (  # noqa: E402
    LoraAdapterSpec,
    MockMixServeSession,
    parse_mix_serve_line,
)


class MixServeLoraProtocolParseTests(unittest.TestCase):
    def test_parse_info_with_loras_field(self) -> None:
        ev = parse_mix_serve_line(
            "INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip kv=k8v4 loras=2"
        )
        self.assertEqual(ev["kind"], "INFO")
        fields = ev["fields"]
        self.assertEqual(fields["engine"], "strata-mix-serve-0")
        self.assertEqual(fields["arch"], "qwen4exp_mix1")
        self.assertEqual(fields["backend"], "hip")
        self.assertEqual(fields["kv"], "k8v4")
        self.assertEqual(fields["loras"], "2")

    def test_parse_ok_lora_scale_and_generic_ok(self) -> None:
        ev_scale = parse_mix_serve_line("OK LORA_SCALE idx=1 scale=0.75")
        self.assertEqual(
            ev_scale,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": "1", "scale": "0.75"},
            },
        )

        ev_list = parse_mix_serve_line("OK LORA_LIST count=2")
        self.assertEqual(
            ev_list,
            {
                "kind": "OK",
                "command": "LORA_LIST",
                "fields": {"count": "2"},
            },
        )

        ev_bare_cmd = parse_mix_serve_line("OK PING")
        self.assertEqual(
            ev_bare_cmd,
            {
                "kind": "OK",
                "command": "PING",
                "fields": {},
            },
        )

    def test_parse_lora_line(self) -> None:
        ev = parse_mix_serve_line("LORA 0 scale=1 path=/models/os-ja.gguf")
        self.assertEqual(
            ev,
            {
                "kind": "LORA",
                "index": 0,
                "fields": {"scale": "1", "path": "/models/os-ja.gguf"},
            },
        )

        ev_bad_idx = parse_mix_serve_line("LORA notanint scale=1")
        self.assertEqual(ev_bad_idx["kind"], "UNKNOWN")

    def test_parse_err_line(self) -> None:
        ev = parse_mix_serve_line("ERR lora index out of range: 5 (count=2)")
        self.assertEqual(
            ev,
            {
                "kind": "ERR",
                "message": "lora index out of range: 5 (count=2)",
            },
        )

        ev_empty = parse_mix_serve_line("ERR")
        self.assertEqual(ev_empty, {"kind": "ERR", "message": ""})


class MockMixServeLoraSessionTests(unittest.TestCase):
    def _two_lora_session(self) -> MockMixServeSession:
        return MockMixServeSession(
            max_ctx=196608,
            kv_format="k8v4",
            loras=[
                LoraAdapterSpec(path="/models/os-ja.gguf", scale=1.0, vram_mib=240.0),
                LoraAdapterSpec(path="/models/omp-v3.gguf", scale=0.85, vram_mib=48.0),
            ],
        )

    def test_startup_info_with_zero_and_two_loras(self) -> None:
        s0 = MockMixServeSession()
        info0 = parse_mix_serve_line(s0.startup_lines()[0])
        self.assertEqual(info0["kind"], "INFO")
        self.assertEqual(info0["fields"]["engine"], "strata-mix-serve-0")
        self.assertEqual(info0["fields"]["arch"], "qwen4exp_mix1")
        self.assertEqual(info0["fields"]["backend"], "hip")
        self.assertEqual(info0["fields"]["kv"], "k8v4")
        self.assertEqual(info0["fields"]["loras"], "0")

        s2 = self._two_lora_session()
        info2 = parse_mix_serve_line(s2.startup_lines()[0])
        self.assertEqual(info2["kind"], "INFO")
        self.assertEqual(info2["fields"]["kv"], "k8v4")
        self.assertEqual(info2["fields"]["loras"], "2")

    def test_lora_list_empty_and_populated(self) -> None:
        s0 = MockMixServeSession()
        out0 = [parse_mix_serve_line(line) for line in s0.handle_command("LORA_LIST")]
        self.assertEqual(
            out0,
            [{"kind": "OK", "command": "LORA_LIST", "fields": {"count": "0"}}],
        )

        s2 = self._two_lora_session()
        out2 = [parse_mix_serve_line(line) for line in s2.handle_command("LORA_LIST")]
        self.assertEqual(
            out2,
            [
                {
                    "kind": "LORA",
                    "index": 0,
                    "fields": {"scale": "1", "path": "/models/os-ja.gguf"},
                },
                {
                    "kind": "LORA",
                    "index": 1,
                    "fields": {"scale": "0.85", "path": "/models/omp-v3.gguf"},
                },
                {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "2"}},
            ],
        )

    def test_lora_scale_updates_and_persists_in_lora_list(self) -> None:
        session = self._two_lora_session()

        res1 = [parse_mix_serve_line(line) for line in session.handle_command("LORA_SCALE 1 0.5")]
        self.assertEqual(
            res1,
            [
                {
                    "kind": "OK",
                    "command": "LORA_SCALE",
                    "fields": {"idx": "1", "scale": "0.5"},
                }
            ],
        )
        self.assertEqual(session.loras[1].scale, 0.5)
        self.assertEqual(session.loras[1].vram_mib, 48.0)

        res2 = [parse_mix_serve_line(line) for line in session.handle_command("LORA_SCALE 0 0")]
        self.assertEqual(
            res2,
            [
                {
                    "kind": "OK",
                    "command": "LORA_SCALE",
                    "fields": {"idx": "0", "scale": "0"},
                }
            ],
        )

        listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed[0]["fields"]["scale"], "0")
        self.assertEqual(listed[1]["fields"]["scale"], "0.5")
        self.assertEqual(listed[2], {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "2"}})

    def test_lora_scale_validation_errors_do_not_crash(self) -> None:
        session = self._two_lora_session()
        bad_cmds = [
            "LORA_SCALE -1 0.5",
            "LORA_SCALE 2 0.5",
            "LORA_SCALE 99 1.0",
            "LORA_SCALE 0 nan",
            "LORA_SCALE 0 NaN",
            "LORA_SCALE 0 inf",
            "LORA_SCALE 0 -inf",
            "LORA_SCALE 0 +inf",
            "LORA_SCALE",
            "LORA_SCALE 0",
            "LORA_SCALE 0 0.5 extra",
            "LORA_SCALE abc 0.5",
            "LORA_SCALE 0 notfloat",
            "LORA_LIST extra",
        ]
        for cmd in bad_cmds:
            with self.subTest(cmd=cmd):
                out = session.handle_command(cmd)
                self.assertEqual(len(out), 1)
                parsed = parse_mix_serve_line(out[0])
                self.assertEqual(parsed["kind"], "ERR")
                self.assertTrue(bool(parsed["message"]))

        # Original scales remain untouched after rejected commands
        self.assertEqual(session.loras[0].scale, 1.0)
        self.assertEqual(session.loras[1].scale, 0.85)

        # Empty session rejects index 0
        empty_session = MockMixServeSession()
        err = parse_mix_serve_line(empty_session.handle_command("LORA_SCALE 0 1.0")[0])
        self.assertEqual(err["kind"], "ERR")

    def test_multiturn_gen_resets_resident_on_lora_scale(self) -> None:
        session = self._two_lora_session()

        # Turn 1: initial GEN
        t1 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")
        ]
        self.assertFalse(any(ev["kind"] == "RESUME" for ev in t1))
        tokens_t1 = [ev["token_id"] for ev in t1 if ev["kind"] == "T"]
        self.assertEqual(tokens_t1, [1001, 1002, 1003, 1004])

        # Adjust LoRA scale mid-session
        scale_ev = parse_mix_serve_line(session.handle_command("LORA_SCALE 1 1.25")[0])
        self.assertEqual(scale_ev["kind"], "OK")
        self.assertEqual(scale_ev["command"], "LORA_SCALE")
        self.assertEqual(scale_ev["fields"], {"idx": "1", "scale": "1.25"})

        # A successful update clears resident in mix_main_serve.inl, even on a strict extension.
        t2_cmd = "GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50"
        t2 = [parse_mix_serve_line(line) for line in session.handle_command(t2_cmd)]
        resume_events = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(resume_events, [])
        self.assertEqual(next(ev["done"] for ev in t2 if ev["kind"] == "PP"), 9)
        # Reuse resumes normally once the prefix belongs to the new weights.
        third = session.handle_command("GEN 0 10,20,30,1001,1002,1003,1004,40,50,1001,1002,60")
        self.assertIn("RESUME 11", third)

        # Verify LORA_LIST reflects updated scale after multi-turn GEN
        listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed[1]["fields"]["scale"], "1.25")


class MockMixServeAlphaStackLoraTests(unittest.TestCase):
    """Protocol tests for dynamic multi-LoRA scaling workflows on the +alpha stack."""

    ALPHA_STACK_SPECS = (
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
            scale=1.0,
            vram_mib=240.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
            scale=0.8,
            vram_mib=48.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
            scale=0.7,
            vram_mib=43.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/qwen4_stem_rft_v4.gguf",
            scale=0.5,
            vram_mib=1.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/qwen4_cot_compress_rft.gguf",
            scale=0.8,
            vram_mib=2.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf",
            scale=0.5,
            vram_mib=138.0,
        ),
        LoraAdapterSpec(
            path="/models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
            scale=0.5,
            vram_mib=48.0,
        ),
    )
    STEM_RFT_V4_IDX = 3

    def _alpha_stack_session(self, count: int = 7) -> MockMixServeSession:
        return MockMixServeSession(
            max_ctx=196608,
            kv_format="k8v4",
            loras=list(self.ALPHA_STACK_SPECS[:count]),
        )

    def test_lora_list_alpha_stack_4_to_7_adapters(self) -> None:
        for count in (4, 5, 6, 7):
            with self.subTest(count=count):
                session = self._alpha_stack_session(count)
                info = parse_mix_serve_line(session.startup_lines()[0])
                self.assertEqual(info["kind"], "INFO")
                self.assertEqual(info["fields"]["loras"], str(count))

                listed = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
                self.assertEqual(len(listed), count + 1)

                lora_events = listed[:-1]
                for idx, ev in enumerate(lora_events):
                    expected = self.ALPHA_STACK_SPECS[idx]
                    self.assertEqual(ev["kind"], "LORA")
                    self.assertEqual(ev["index"], idx)
                    self.assertEqual(ev["fields"]["path"], expected.path)
                    self.assertEqual(ev["fields"]["scale"], f"{expected.scale:g}")

                paths = [ev["fields"]["path"] for ev in lora_events]
                self.assertTrue(any(p.endswith("qwen4_stem_rft_v4.gguf") for p in paths))
                self.assertTrue(
                    any(p.endswith("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf") for p in paths)
                )

                self.assertEqual(
                    listed[-1],
                    {"kind": "OK", "command": "LORA_LIST", "fields": {"count": str(count)}},
                )

    def test_dynamic_vision_safe_stem_rft_v4_toggle_without_restart(self) -> None:
        session = self._alpha_stack_session(7)
        stem_idx = self.STEM_RFT_V4_IDX
        self.assertTrue(session.loras[stem_idx].path.endswith("qwen4_stem_rft_v4.gguf"))
        self.assertEqual(session.loras[stem_idx].scale, 0.5)

        # Turn 1: text/code request with stem_rft_v4 active at 0.5
        t1 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 4 temperature=0.6 10,20,30")
        ]
        self.assertEqual([ev["token_id"] for ev in t1 if ev["kind"] == "T"], [1001, 1002, 1003, 1004])

        # Disable stem_rft_v4 for multimodal/vision request without restarting
        off_ev = parse_mix_serve_line(session.handle_command(f"LORA_SCALE {stem_idx} 0.0")[0])
        self.assertEqual(
            off_ev,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": str(stem_idx), "scale": "0"},
            },
        )
        self.assertFalse(session.closed)
        self.assertEqual(session.loras[stem_idx].scale, 0.0)
        self.assertEqual(session.loras[stem_idx].vram_mib, 1.0)

        listed_off = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed_off[stem_idx]["fields"]["scale"], "0")
        for idx, spec in enumerate(self.ALPHA_STACK_SPECS):
            if idx != stem_idx:
                self.assertEqual(listed_off[idx]["fields"]["scale"], f"{spec.scale:g}")

        # Turn 2: multimodal request continues on the same live session after a scale change
        t2 = [
            parse_mix_serve_line(line)
            for line in session.handle_command("GEN 2 temperature=0.0 10,20,30,1001,1002,1003,1004,40,50")
        ]
        resume_t2 = [ev for ev in t2 if ev["kind"] == "RESUME"]
        self.assertEqual(resume_t2, [])
        self.assertEqual(next(ev["done"] for ev in t2 if ev["kind"] == "PP"), 9)

        # Re-enable stem_rft_v4 back to 0.5 for subsequent text/code request without restarting
        on_ev = parse_mix_serve_line(session.handle_command(f"LORA_SCALE {stem_idx} 0.5")[0])
        self.assertEqual(
            on_ev,
            {
                "kind": "OK",
                "command": "LORA_SCALE",
                "fields": {"idx": str(stem_idx), "scale": "0.5"},
            },
        )
        self.assertFalse(session.closed)
        self.assertEqual(session.loras[stem_idx].scale, 0.5)

        listed_on = [parse_mix_serve_line(line) for line in session.handle_command("LORA_LIST")]
        self.assertEqual(listed_on[stem_idx]["fields"]["scale"], "0.5")
        self.assertEqual(
            listed_on[-1],
            {"kind": "OK", "command": "LORA_LIST", "fields": {"count": "7"}},
        )

        # Turn 3: text/code request uses fresh KV after re-enabling the adapter
        t3 = [
            parse_mix_serve_line(line)
            for line in session.handle_command(
                "GEN 2 temperature=0.6 10,20,30,1001,1002,1003,1004,40,50,1001,1002,60"
            )
        ]
        resume_t3 = [ev for ev in t3 if ev["kind"] == "RESUME"]
        self.assertEqual(resume_t3, [])
        self.assertEqual(next(ev["done"] for ev in t3 if ev["kind"] == "PP"), 12)

    def test_seven_lora_stack_out_of_range_index_errors(self) -> None:
        session = self._alpha_stack_session(7)

        # Boundary valid indices (0 and 6) succeed
        ok_first = parse_mix_serve_line(session.handle_command("LORA_SCALE 0 0.9")[0])
        self.assertEqual(
            ok_first,
            {"kind": "OK", "command": "LORA_SCALE", "fields": {"idx": "0", "scale": "0.9"}},
        )
        ok_last = parse_mix_serve_line(session.handle_command("LORA_SCALE 6 0.6")[0])
        self.assertEqual(
            ok_last,
            {"kind": "OK", "command": "LORA_SCALE", "fields": {"idx": "6", "scale": "0.6"}},
        )

        # Out-of-range indices on a 7-LoRA stack return structured ERR without mutating state
        for bad_idx in (-1, 7, 8, 99):
            with self.subTest(bad_idx=bad_idx):
                out = session.handle_command(f"LORA_SCALE {bad_idx} 0.5")
                self.assertEqual(len(out), 1)
                parsed = parse_mix_serve_line(out[0])
                self.assertEqual(parsed["kind"], "ERR")
                self.assertEqual(
                    parsed["message"],
                    f"lora index out of range: {bad_idx} (count=7)",
                )

        # Scales remain intact after rejected out-of-range requests
        expected_scales = [0.9, 0.8, 0.7, 0.5, 0.8, 0.5, 0.6]
        self.assertEqual([spec.scale for spec in session.loras], expected_scales)


class MixServeDynamicRoutingAndHttpTests(unittest.TestCase):
    ALPHA_METADATA = [
        {
            "path": "/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
            "scale": 1.0,
            "estimated_vram_mib": 240.0,
        },
        {
            "path": "/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
            "scale": 0.8,
            "estimated_vram_mib": 48.0,
        },
        {
            "path": "/models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
            "scale": 0.7,
            "estimated_vram_mib": 43.0,
        },
        {
            "path": "/models/loras/qwen4_stem_rft_v4.gguf",
            "scale": 0.5,
            "estimated_vram_mib": 1.0,
        },
        {
            "path": "/models/loras/qwen4_cot_compress_rft.gguf",
            "scale": 0.8,
            "estimated_vram_mib": 2.0,
        },
        {
            "path": "/models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf",
            "scale": 0.5,
            "estimated_vram_mib": 138.0,
        },
        {
            "path": "/models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
            "scale": 0.5,
            "estimated_vram_mib": 48.0,
        },
    ]

    def _make_session(self):
        sent_cmds: list[str] = []

        def fake_send(cmd: str, _timeout: float) -> str:
            sent_cmds.append(cmd)
            parts = cmd.split()
            if parts[0] == "LORA_SCALE":
                return f"OK LORA_SCALE {parts[1]} {parts[2]}"
            if parts[0] == "LORA_LAYER_MASK":
                return f"OK LORA_LAYER_MASK {parts[1]} {parts[2]} {parts[3]} {parts[4]}"
            return f"ERR unknown command: {cmd}"

        session = MixServeLoraSession(
            list(self.ALPHA_METADATA),
            send_command=fake_send,
        )
        return session, sent_cmds

    def test_apply_task_route_scale_caching_and_vision_bypass(self) -> None:
        session, sent_cmds = self._make_session()

        # 1) Coding route: updates only changed adapters
        r1 = session.apply_task_route("coding", has_images=False)
        self.assertEqual(r1["task_intent"], "coding")
        self.assertGreater(r1["commands_sent"], 0)
        self.assertEqual(r1["loras"][6]["scale"], 0.8)  # pi_coding_070 boosted
        cmds_after_r1 = len(sent_cmds)

        # 2) Repeat coding route: scale cache hits for all 7 adapters -> ZERO LORA_SCALE commands!
        r2 = session.apply_task_route("coding", has_images=False)
        self.assertEqual(r2["commands_sent"], 0)
        self.assertEqual(r2["cache_hits"], 7)
        self.assertEqual(len(sent_cmds), cmds_after_r1)

        # 3) Vision / multimodal route: stem_rft_v4 (idx 3) forced to 0.0
        r3 = session.apply_task_route("stem", has_images=True)
        self.assertTrue(r3["has_images"])
        self.assertEqual(r3["loras"][3]["scale"], 0.0)
        self.assertGreater(r3["commands_sent"], 0)

        # 4) STEM text route: restores stem_rft_v4 to 0.75
        r4 = session.apply_task_route("stem", has_images=False)
        self.assertEqual(r4["task_intent"], "stem")
        self.assertEqual(r4["loras"][3]["scale"], 0.75)

        # Telemetry checks
        self.assertEqual(session.route_counts, {"coding": 2, "stem": 2})
        self.assertIsNotNone(session.last_route)
        self.assertEqual(session.last_route["task_intent"], "stem")
        tel = session.get_lora_telemetry()
        self.assertEqual(tel["total_route_calls"], 4)
        self.assertEqual(tel["total_cache_hits"], r1["cache_hits"] + 7 + r3["cache_hits"] + r4["cache_hits"])
        self.assertEqual(tel["route_counts"], {"coding": 2, "stem": 2})

    def test_apply_layer_mask_and_parser(self) -> None:
        self.assertEqual(parse_lora_layer_mask_response("OK LORA_LAYER_MASK 3 11 19 0.5"), (3, 11, 19, 0.5))
        self.assertEqual(
            parse_lora_layer_mask_response("OK LORA_LAYER_MASK idx=3 start=11 end=19 scale=0.5"),
            (3, 11, 19, 0.5),
        )

        session, sent_cmds = self._make_session()
        res = session.apply_layer_mask(3, 11, 19, 0.25)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["index"], 3)
        self.assertEqual(res["start_layer"], 11)
        self.assertEqual(res["end_layer"], 19)
        self.assertEqual(res["scale"], 0.25)
        self.assertEqual(sent_cmds[-1], "LORA_LAYER_MASK 3 11 19 0.25")

        tel = session.get_lora_telemetry()
        self.assertEqual(tel["layer_mask_commands_sent"], 1)
        self.assertEqual(tel["layer_masks"]["3"], [{"start_layer": 11, "end_layer": 19, "scale": 0.25}])

        with self.assertRaises(ValueError):
            session.apply_layer_mask(3, 20, 10, 0.5)
        with self.assertRaises(IndexError):
            session.apply_layer_mask(99, 0, 10, 0.5)

    def test_http_telemetry_route_and_auto_route_opt_in(self) -> None:
        session, sent_cmds = self._make_session()
        received_chat_bodies: list[dict] = []

        class _DummySvc:
            def __init__(self, eng):
                self.engine = eng
                self.fifo = None

        class _DummyHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                received_chat_bodies.append(payload)
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = Server(("127.0.0.1", 0), _DummyHandler)
        srv.svc = _DummySvc(session)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def req(method: str, path: str, body: dict | None = None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {}
                raw = None
                if body is not None:
                    raw = json.dumps(body).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                    headers["Content-Length"] = str(len(raw))
                conn.request(method, path, body=raw, headers=headers)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                conn.close()
                return resp.status, data

            # 1) Chat request WITHOUT auto_route_loras (default OFF) -> zero routing calls
            code, data = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "def foo(): pass"}]})
            self.assertEqual(code, 200)
            self.assertTrue(data["ok"])
            self.assertEqual(len(sent_cmds), 0)
            self.assertEqual(session.get_lora_telemetry()["total_route_calls"], 0)

            # 2) Chat request WITH auto_route_loras=True -> routes to coding & preserves body
            code, data = req(
                "POST",
                "/v1/chat/completions",
                {"auto_route_loras": True, "messages": [{"role": "user", "content": "def foo(): refactor this python"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(session.last_route["task_intent"], "coding")
            self.assertEqual(received_chat_bodies[-1]["auto_route_loras"], True)

            # 3) /v1/messages WITH auto_route_loras=True and image content -> vision bypasses stem_rft_v4
            code, data = req(
                "POST",
                "/v1/messages",
                {
                    "auto_route_loras": True,
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(session.last_route["task_intent"], "vision")
            self.assertEqual(session.loras[3]["scale"], 0.0)

            # 4) POST /v1/loras/route explicit endpoint
            code, route_res = req("POST", "/v1/loras/route", {"task_intent": "stem", "has_images": False})
            self.assertEqual(code, 200)
            self.assertEqual(route_res["task_intent"], "stem")
            self.assertEqual(route_res["loras"][3]["scale"], 0.75)

            # 5) POST /v1/loras/route validation error
            code, err_res = req("POST", "/v1/loras/route", {})
            self.assertEqual(code, 400)
            self.assertIn("error", err_res)

            # 6) GET /v1/loras/telemetry
            code, tel = req("GET", "/v1/loras/telemetry")
            self.assertEqual(code, 200)
            self.assertEqual(tel["total_route_calls"], 3)
            self.assertEqual(tel["route_counts"], {"coding": 1, "vision": 1, "stem": 1})
            self.assertEqual(tel["adapter_count"], 7)

            # Direct handler checks on unsupported engine
            c503, b503 = handle_post_lora_route(None, {"task_intent": "coding"})
            self.assertEqual(c503, 503)
            c200, b200 = handle_get_lora_telemetry(None)
            self.assertEqual(c200, 200)
            self.assertEqual(b200["adapter_count"], 0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
