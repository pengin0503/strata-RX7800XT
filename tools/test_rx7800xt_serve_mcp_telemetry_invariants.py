#!/usr/bin/env python3
"""Hardware-free invariants & parity tests for R58 Stream 9:
terminal/serve/{mcp,telemetry,responses,thinking_budget_v2}.py.
"""
from __future__ import annotations

import base64
import ctypes
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from rx7800xt_test_helpers import REPO_ROOT, read_repo_text  # noqa: E402

_TERMINAL_DIR = REPO_ROOT / "terminal"
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve import mcp, responses, telemetry, thinking_budget_v2 as tb2  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402


class TestSourceInvariants(unittest.TestCase):
    """Static invariants ensuring hoisted constants/encoders and slotted hot structs."""

    def test_mcp_hoisted_encoders_and_slots(self) -> None:
        src = read_repo_text("terminal/serve/mcp.py")
        self.assertIn("_JSON_COMPACT_ENCODE = json.JSONEncoder(", src)
        self.assertIn("_JSON_ENCODE = json.JSONEncoder(", src)
        self.assertIn("_SESSION_GONE_CODES = frozenset(", src)
        self.assertIn("_ALLOWED_HTTP_SCHEMES = frozenset(", src)
        self.assertTrue(hasattr(mcp._Slot, "__slots__"))

    def test_telemetry_hoisted_constants(self) -> None:
        src = read_repo_text("terminal/serve/telemetry.py")
        self.assertIn("_GPU_KEY_MAP =", src)
        self.assertIn("_NVML_TEMP_GPU = ctypes.c_uint(0)", src)
        self.assertIn("_INV_MIB =", src)

    def test_responses_hoisted_decoder_and_slots(self) -> None:
        src = read_repo_text("terminal/serve/responses.py")
        self.assertIn("_JSON_STRICT_DECODE = json.JSONDecoder(", src)
        self.assertIn("_DECLARED_TOOL_TYPES = frozenset(", src)
        self.assertTrue(hasattr(responses.Assembler, "__slots__"))

    def test_thinking_budget_v2_slotted_dataclasses(self) -> None:
        for cls in (
            tb2.RegimeProfile,
            tb2.DECSState,
            tb2.EATState,
            tb2.ReasoningSkill,
            tb2.RetrievedSkill,
            tb2.TurnPlan,
            tb2.StepDecision,
            tb2.TraceChunk,
            tb2.SimulationReport,
        ):
            self.assertTrue(hasattr(cls, "__slots__"), f"{cls.__name__} must use slots=True")


class TestMcpInvariants(unittest.TestCase):
    """Behavioral parity for serve/mcp.py optimizations."""

    def test_slot_has_no_instance_dict(self) -> None:
        slot = mcp._Slot()
        self.assertFalse(hasattr(slot, "__dict__"))
        self.assertFalse(slot.submitted)
        self.assertIsNone(slot.msg)
        self.assertIsNone(slot.error)

    def test_result_text_fast_and_general_paths(self) -> None:
        self.assertEqual(mcp.result_text({"content": [{"type": "text", "text": "hello"}]}), "hello")
        self.assertEqual(
            mcp.result_text({
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "resource_link", "name": "doc", "uri": "file:///x"},
                    {"type": "custom", "k": "日本語"},
                ]
            }),
            'a\n[resource link: doc file:///x]\n{"type": "custom", "k": "日本語"}',
        )
        self.assertEqual(
            mcp.result_text({"structuredContent": {"ok": True}}),
            '{"ok": true}',
        )

    def test_http_from_events_and_match_event_data(self) -> None:
        lines = [
            b"data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n",
            b"\n",
            b"data: {\"jsonrpc\":\"2.0\",\n",
            b"data: \"id\":7,\"result\":{\"ok\":1}}\n",
            b"\n",
        ]
        found = mcp.HttpTransport._from_events(lines, 7)
        self.assertEqual(found, {"jsonrpc": "2.0", "id": 7, "result": {"ok": 1}})
        self.assertEqual(
            mcp.HttpTransport._match_event_data(['{"id": 3, "result": {}}'], 3),
            {"id": 3, "result": {}},
        )

    def test_cache_images_caps_at_four(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"payload"
        b64 = base64.b64encode(png_bytes).decode("ascii")
        blocks = [{"type": "image", "mimeType": "image/png", "data": b64} for _ in range(6)]
        with tempfile.TemporaryDirectory() as td:
            cached = mcp.cache_images({"content": blocks}, td)
            self.assertEqual(len(cached), 4)
            self.assertTrue(all(im["url"].startswith("tool-media/") for im in cached))

    def test_hub_call_truncation_and_missing_tool(self) -> None:
        hub = mcp.McpHub({}, {"max_result_chars": 10})
        res = hub.call("missing__tool", {})
        self.assertFalse(res["ok"])
        self.assertTrue(res["truncated"])
        self.assertEqual(res["chars"], len("error: there is no tool named 'missing__tool'"))


class TestTelemetryInvariants(unittest.TestCase):
    """Behavioral parity for serve/telemetry.py optimizations."""

    def test_nvml_fn_cache_and_rebind(self) -> None:
        nv = telemetry._Nvml.__new__(telemetry._Nvml)
        nv.lib = None
        nv.dev = ctypes.c_void_p(1)
        nv._fns = {}
        nv._fns_lib = None

        class FakeLib:
            def __init__(self, temp_val: int) -> None:
                self.temp_val = temp_val
                self.calls = 0

            def nvmlDeviceGetTemperature(self, dev, sensor, out_ptr):
                self.calls += 1
                out_ptr._obj.value = self.temp_val
                return 0

        lib1 = FakeLib(61)
        nv.lib = lib1
        self.assertEqual(nv._uint("nvmlDeviceGetTemperature", telemetry._NVML_TEMP_GPU), 61)
        self.assertEqual(nv._uint("nvmlDeviceGetTemperature", telemetry._NVML_TEMP_GPU), 61)
        self.assertEqual(lib1.calls, 2)
        self.assertIn("nvmlDeviceGetTemperature", nv._fns)

        lib2 = FakeLib(72)
        nv.lib = lib2
        self.assertEqual(nv._uint("nvmlDeviceGetTemperature", telemetry._NVML_TEMP_GPU), 72)
        self.assertEqual(lib2.calls, 1)

    def test_amd_gen_and_sysfs_read(self) -> None:
        self.assertEqual(telemetry._Amd._gen(b"16.0 GT/s PCIe\n"), 4)
        self.assertEqual(telemetry._Amd._gen("8.0 GT/s PCIe"), 3)
        self.assertIsNone(telemetry._Amd._gen(b"Unknown"))

        with tempfile.TemporaryDirectory() as td:
            dev = Path(td) / "0000:03:00.0"
            hw = dev / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (dev / "gpu_busy_percent").write_text("42\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(4 << 30), encoding="utf-8")
            (dev / "mem_info_vram_total").write_text(str(16 << 30), encoding="utf-8")
            (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (dev / "current_link_width").write_text("16\n", encoding="utf-8")
            (dev / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (dev / "max_link_width").write_text("16\n", encoding="utf-8")
            (hw / "temp1_input").write_text("55000\n", encoding="utf-8")
            (hw / "power1_average").write_text("120000000\n", encoding="utf-8")
            (hw / "power1_cap").write_text("263000000\n", encoding="utf-8")

            amd = telemetry._Amd.__new__(telemetry._Amd)
            amd.dev = str(dev)
            amd.hwmon = str(hw)
            amd._cached_hops_dev = None
            amd._cached_hops = None
            amd._cached_hop_paths = None
            amd._cached_paths_key = None
            amd._cached_paths = None
            r = amd.read()
            self.assertEqual(r["util"], 42)
            self.assertEqual(r["mem_total"], 16 << 30)
            self.assertAlmostEqual(r["temp"], 55.0)
            self.assertAlmostEqual(r["power"], 120.0)
            self.assertAlmostEqual(r["power_limit"], 263.0)
            self.assertEqual(r["pcie_gen"], 4)
            self.assertEqual(r["pcie_width"], 16)
            self.assertEqual(r["pcie_path"], "1/1")

    def test_telemetry_sample_single_and_multi_gpu(self) -> None:
        class FakeGpu:
            def __init__(self, idx: int, data: dict) -> None:
                self.idx = idx
                self.data = data

            def ok(self) -> bool:
                return True

            def name(self) -> str:
                return f"GPU-{self.idx}"

            def read(self) -> dict:
                return dict(self.data)

        t = telemetry.Telemetry.__new__(telemetry.Telemetry)
        g0 = FakeGpu(0, {"util": 50, "mem_used": 100, "mem_total": 400, "temp": 60.0,
                         "power": 100.0, "power_limit": 200.0, "pcie_gen": 4, "pcie_gen_max": 4,
                         "pcie_width": 16, "pcie_width_max": 16, "pcie_rx_mb": 10.0, "pcie_tx_mb": 5.0})
        g1 = FakeGpu(1, {"util": 70, "mem_used": 200, "mem_total": 400, "temp": 68.0,
                         "power": 150.0, "power_limit": 250.0, "pcie_gen": 3, "pcie_gen_max": 3,
                         "pcie_width": 8, "pcie_width_max": 16, "pcie_rx_mb": 20.0, "pcie_tx_mb": 15.0})
        t.ps = None
        t.fallback = telemetry._CpuRamFallback()
        t.extra = None

        # Single-GPU path
        t.gpus = [(0, g0)]
        t.gpu = g0
        t._gpu_names = ["GPU-0"]
        s1 = t.sample()
        self.assertEqual(s1["gpu_util"], 50)
        self.assertEqual(s1["gpu_mem_used"], 100)
        self.assertNotIn("gpus", s1)
        self.assertEqual(s1["gpu_pcie_bottleneck"]["card"], 0)

        # Multi-GPU path
        t.gpus = [(0, g0), (1, g1)]
        t.gpu = g0
        t._gpu_names = ["GPU-0", "GPU-1"]
        s2 = t.sample()
        self.assertEqual(s2["gpu_util"], 60.0)
        self.assertEqual(s2["gpu_mem_used"], 300)
        self.assertEqual(s2["gpu_temp"], 68.0)
        self.assertEqual(s2["gpu_power"], 250.0)
        self.assertEqual(len(s2["gpus"]), 2)
        self.assertEqual(s2["gpu_pcie_bottleneck"]["card"], 1)


class TestResponsesInvariants(unittest.TestCase):
    """Behavioral parity for serve/responses.py optimizations."""

    def test_strict_json_decoder_rejects_nan_and_inf(self) -> None:
        self.assertEqual(responses._json_loads('  {"a": 1}  '), {"a": 1})
        for bad in ("NaN", "Infinity", "-Infinity", '{"x": NaN}'):
            with self.assertRaises(ValueError):
                responses._json_loads(bad)

    def test_prompt_made_parses_turn_metadata_once(self) -> None:
        req = {
            "client_metadata": {
                "x-codex-turn-metadata": json.dumps({
                    "session_id": "s1",
                    "thread_id": "t1",
                    "request_kind": "user",
                })
            }
        }
        tools = [{"name": "shell", "description": "run", "parameters": {"type": "object"}}]
        with mock.patch.object(responses, "_turn_body", wraps=responses._turn_body) as spy:
            responses.prompt_made(req, tools)
            self.assertEqual(spy.call_count, 1)

        compact_req = {
            "tools": [],
            "client_metadata": {
                "x-codex-turn-metadata": json.dumps({
                    "session_id": "s1",
                    "thread_id": "t1",
                    "request_kind": "compaction",
                })
            },
        }
        self.assertEqual(responses.prompt_tools(compact_req, None), tools)

    def test_input_messages_and_assembler_parity(self) -> None:
        req = {
            "instructions": "Be concise.",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "function_call", "call_id": "c1", "name": "echo", "arguments": '{"x": 1}'},
                {"type": "function_call_output", "call_id": "c1", "output": {"ok": True}},
            ],
            "tools": [{"type": "function", "name": "echo", "parameters": {"type": "object"}}],
        }
        msgs = responses.input_messages(req)
        self.assertEqual(msgs[0], {"role": "system", "content": "Be concise."})
        self.assertEqual(msgs[1], {"role": "user", "content": "hi"})
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"], {"x": 1})
        self.assertEqual(msgs[3]["content"], '{"ok": true}')

        tools, names, skipped = responses.request_tools(req)
        self.assertEqual(len(tools), 1)
        self.assertEqual(skipped, [])

        for emit in (True, False):
            asm = responses.Assembler(req, "demo", 10, names, encrypted=True, emit_intermediate=emit)
            self.assertFalse(hasattr(asm, "__dict__"))
            evs = asm.start()
            evs += asm.feed(Event("reasoning", text="thinking"))
            evs += asm.feed(Event("content", text="hello "))
            evs += asm.feed(Event("content", text="world"))
            evs += asm.feed(Event("tool_start", call=ToolCall(id="c2", name="echo", arguments={})))
            evs += asm.feed(Event("tool_args", text='{"x":2}', call=ToolCall(id="c2", name="echo", arguments={})))
            evs += asm.feed(Event("tool_call", call=ToolCall(id="c2", name="echo", arguments={"x": 2})))
            evs += asm.finish({"finish": "stop", "tokens": 12})
            final = responses.collect(evs)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(len(final["output"]), 3)
            self.assertEqual(final["output"][1]["content"][0]["text"], "hello world")
            self.assertEqual(final["output"][2]["arguments"], '{"x":2}')


class TestThinkingBudgetV2Invariants(unittest.TestCase):
    """Behavioral parity for serve/thinking_budget_v2.py optimizations."""

    def test_entropy_from_logprobs_numeric_types(self) -> None:
        h = tb2.entropy_from_logprobs([-0.1, -2.5, float("nan"), float("inf"), True, -3.0])
        self.assertTrue(math.isfinite(h) and h > 0.0)
        self.assertEqual(tb2.entropy_from_logprobs([]), 0.0)

    def test_decs_eat_and_controller_guards(self) -> None:
        ctrl = tb2.ThinkingBudgetControllerV2()
        plan = ctrl.prepare_turn(
            prompt="Fix AssertionError traceback in parser",
            is_agent_turn=True,
            last_tool_name="read_file",
            last_tool_exit_code=0,
        )
        self.assertEqual(plan.regime, tb2.ThinkingRegime.AGENT_DEBUG_HARD)
        self.assertGreater(len(plan.retrieved_skills), 0)

        # Unclosed <tool_call> must never close even past max_tokens
        d_guard = ctrl.step(
            chunk_text="Therefore the fix is ready. <tool_call>{\"name\":\"edit\"",
            think_tokens_used=plan.max_tokens + 100,
            entropy=0.05,
        )
        self.assertEqual(d_guard.action, tb2.CloseAction.CONTINUE)
        self.assertEqual(d_guard.reason, "protected_unclosed_structure")

        # Closing </tool_call> restores normal budget enforcement
        d_closed = ctrl.step(
            chunk_text="}</tool_call>",
            think_tokens_used=plan.max_tokens + 100,
            entropy=0.05,
        )
        self.assertEqual(d_closed.action, tb2.CloseAction.FORCE_CLOSE)
        self.assertEqual(d_closed.reason, "hard_max_tokens")

    def test_decs_post_nrp_redundant_exit_and_simulation(self) -> None:
        ctrl = tb2.ThinkingBudgetControllerV2()
        chunks = [
            tb2.TraceChunk("Let me check the file first. Wait, let me inspect line 10.", tokens=30, entropy=0.9, is_critical_step=True),
            tb2.TraceChunk("Therefore the root cause is an off-by-one error.", tokens=40, entropy=0.2, is_critical_step=True),
            tb2.TraceChunk("Wait, let me double check that again just to be sure.", tokens=50, entropy=0.15, is_critical_step=False),
            tb2.TraceChunk("Alternatively let me verify again.", tokens=60, entropy=0.12, is_critical_step=False),
        ]
        report = tb2.simulate_reasoning_trace(
            ctrl,
            prompt="inspect file next step",
            chunks=chunks,
            is_agent_turn=True,
            last_tool_name="read_file",
            last_tool_exit_code=0,
        )
        self.assertEqual(report.regime, tb2.ThinkingRegime.AGENT_TOOL_ROUTINE)
        self.assertTrue(report.exited_early)
        self.assertEqual(report.critical_recall, 1.0)
        self.assertGreater(report.token_reduction_ratio, 0.25)


if __name__ == "__main__":
    unittest.main()
