#!/usr/bin/env python3
"""R55 Stream 5 invariants: model-agnostic & quant-agnostic optimization of
terminal/serve/{frontend,telemetry,runconfig,prometheus}.py.
"""
from __future__ import annotations

import json
import math
import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = ROOT / "terminal" / "serve"
for p in (str(ROOT / "terminal"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import frontend, prometheus, runconfig, telemetry  # noqa: E402


class TestPyCompileAndStaticInvariants(unittest.TestCase):
    OWNED = (
        SERVE_DIR / "frontend.py",
        SERVE_DIR / "telemetry.py",
        SERVE_DIR / "runconfig.py",
        SERVE_DIR / "prometheus.py",
    )

    def test_py_compile_all_owned_and_self(self):
        for path in (*self.OWNED, Path(__file__).resolve()):
            self.assertTrue(path.is_file(), f"missing file: {path}")
            py_compile.compile(str(path), doraise=True)

    def test_prometheus_static_invariants(self):
        src = (SERVE_DIR / "prometheus.py").read_text(encoding="utf-8")
        for token in (
            "import bisect",
            "_BUCKET_LE_SUFFIXES",
            "_BUSY_STATES = frozenset",
            "_LIVE_STATE_LABELS",
            "_SLOT_STATE_LABELS",
            "_HIST_SPECS",
            "_GPU_METRICS",
            "_MODEL_ESCAPE_TABLE",
            "_bisect_left(BUCKETS, v)",
            ".translate(_MODEL_ESCAPE_TABLE)",
            "slot_counts = ",
        ):
            self.assertIn(token, src, f"prometheus.py missing expected optimization token: {token}")
        self.assertIsInstance(prometheus._BUSY_STATES, frozenset)

    def test_runconfig_static_invariants(self):
        src = (SERVE_DIR / "runconfig.py").read_text(encoding="utf-8")
        for token in (
            "_NUMBER_KINDS = frozenset",
            "_SAMPLING_SUBKEYS",
            "_ENUM_SETS",
            "_VIEW_META",
            "_SAVE_ENCODER = json.JSONEncoder",
            "def _clone_json(",
            "a.index(flag, 0, len(a) - 1)",
        ):
            self.assertIn(token, src, f"runconfig.py missing expected optimization token: {token}")
        self.assertNotIn("json.loads(json.dumps(cfg))", src)
        self.assertNotIn("flag in a[:-1]", src)
        self.assertIsInstance(runconfig._NUMBER_KINDS, frozenset)

    def test_telemetry_static_invariants(self):
        src = (SERVE_DIR / "telemetry.py").read_text(encoding="utf-8")
        for token in (
            "_BDF_RE = re.compile",
            "_VENDOR_KEYS =",
            "_AMD_BACKENDS = frozenset",
            "_SUM_GPU_KEYS =",
            "_HIST_KEYS =",
            "def _sysfs_paths(self):",
            'with open(path, "rb") as f:',
            "class _MS(ctypes.Structure):",
            'line.startswith("MemTotal:")',
            'line.startswith("MemAvailable:")',
        ):
            self.assertIn(token, src, f"telemetry.py missing expected optimization token: {token}")
        self.assertIsInstance(telemetry._AMD_BACKENDS, frozenset)

    def test_frontend_static_invariants(self):
        src = (SERVE_DIR / "frontend.py").read_text(encoding="utf-8")
        for token in (
            "_JSON_UTF8_ENCODER = json.JSONEncoder(ensure_ascii=False)",
            "_TEXT_PARTS_SET = frozenset(TEXT_PARTS)",
            "_IMAGE_PARTS_SET = frozenset(IMAGE_PARTS)",
            "_ANTHROPIC_BLOCKS_SET = frozenset(ANTHROPIC_BLOCKS)",
            "_NOT_PARAMS_SET = frozenset(NOT_PARAMS)",
            "_DEFAULT_LITERAL_MARKER = _LiteralMarker(LITERAL_TAGS)",
            "def _cached_literal_marker(",
            "def _cached_unmark_spec(",
            "_WS_RE = re.compile(",
            "_STR_DQ_RE = re.compile(",
            "_STR_SQ_RE = re.compile(",
            "self._schema_names = tuple(schema_names)",
            "self._callable_names = self._schema_names + tuple(self.aliases)",
            "q_iter = _QUOTED_OPEN.finditer(text)",
            "self._dialect_mod = None",
        ):
            self.assertIn(token, src, f"frontend.py missing expected optimization token: {token}")
        self.assertNotIn("len(_QUOTED_OPEN.findall(text, 0, at))", src)
        self.assertNotIn("list(self.schemas) + list(self.aliases)", src)


class TestPrometheusParity(unittest.TestCase):
    def test_histogram_bisect_exact_buckets(self):
        h = prometheus.Histogram()
        for v in (0.0, 0.001, 0.002, 0.1, 1.0, 2560.0, 9999.0):
            h.observe(v)
        # Ignored invalid inputs
        for bad in (None, True, False, -0.1, float("nan"), float("inf"), "1.0"):
            h.observe(bad)
        h.observe(0.5, times=0)
        h.observe(0.5, times=3)

        self.assertEqual(h.n, 10)
        self.assertAlmostEqual(h.sum, 0.0 + 0.001 + 0.002 + 0.1 + 1.0 + 2560.0 + 9999.0 + 1.5, places=6)
        # Verify cumulative bucket counts against naive reference
        samples = [0.0, 0.001, 0.002, 0.1, 1.0, 2560.0, 9999.0, 0.5, 0.5, 0.5]
        expected = [sum(1 for x in samples if x <= b) for b in prometheus.BUCKETS]
        self.assertEqual(h.counts, expected)

    def test_render_escaping_and_single_pass_slots(self):
        lat = prometheus.Latencies()
        lat.observe(0.05, 5, 0.2, 0.25)
        m = {
            "engine": {"model": 'qwen\\"test\nline\r', "max_context": 8192},
            "live": {
                "state": "generating",
                "prompt_tokens": 100,
                "generated": 50,
                "queued": 1,
                "waiting": 2,
                "tok_s": 42.5,
                "slots": [
                    {"state": "idle"},
                    {"state": "reading"},
                    {"state": "generating"},
                    {"state": "generating"},
                    {"state": "other"},
                    "bad",
                ],
            },
            "totals": {"prompt_tokens": 1000, "output_tokens": 500, "requests": 4, "reused": 200},
            "hardware": {"gpu_util": 88, "gpu_mem_used": 1024, "gpu_mem_total": 16384, "cpu": 25.0},
            "requests": [{"hit_rate": 0.91, "decode_tok_s": 55.2}],
        }
        text = prometheus.render(m, lat.snapshot())
        self.assertIn(r'model_name="qwen\\\"test\nline"', text)
        self.assertIn('state="idle"} 1', text)
        self.assertIn('state="reading"} 1', text)
        self.assertIn('state="generating"} 2', text)
        self.assertIn("vllm:num_requests_waiting{", text)
        self.assertTrue(prometheus.wants_prometheus("text/plain", ""))
        self.assertTrue(prometheus.wants_prometheus("", "format=prometheus"))
        self.assertFalse(prometheus.wants_prometheus("application/json", ""))


class TestRunConfigParity(unittest.TestCase):
    def test_view_apply_clone_and_save_load(self):
        cfg = {
            "model": "demo",
            "sampling": {"temperature": 0.7, "top_p": 0.9},
            "args": ["--ctx", "8192", "--vram-reserve-mib", "700", "--flag-only"],
            "aliases": ["a1"],
        }
        cfg_before = json.loads(json.dumps(cfg))
        v = runconfig.view(cfg, "/tmp/strata-demo.json")
        self.assertEqual(v["file"], "strata-demo.json")
        by_key = {item["key"]: item for item in v["keys"]}
        self.assertEqual(by_key["sampling.temperature"]["value"], 0.7)
        self.assertEqual(by_key["vram_reserve_mib"]["value"], 700)
        self.assertEqual(by_key["anthropic_thinking"]["choices"], ["model", "on_request"])
        self.assertIsNone(runconfig._arg({"args": ["--vram-reserve-mib"]}, "--vram-reserve-mib"))

        new_cfg, changed = runconfig.apply(
            cfg,
            {
                "sampling.temperature": 0.2,
                "sampling.top_p": None,
                "vram_reserve_mib": 1024,
                "anthropic_thinking": "on_request",
                "aliases": "m1, m2",
            },
        )
        # Original dict untouched
        self.assertEqual(cfg, cfg_before)
        self.assertEqual(
            set(changed),
            {"sampling.temperature", "sampling.top_p", "vram_reserve_mib", "anthropic_thinking", "aliases"},
        )
        self.assertEqual(new_cfg["sampling"], {"temperature": 0.2})
        self.assertEqual(runconfig.value_of(new_cfg, "vram_reserve_mib"), 1024)
        self.assertEqual(new_cfg["aliases"], ["m1", "m2"])

        # Remove arg
        new_cfg2, changed2 = runconfig.apply(new_cfg, {"vram_reserve_mib": None})
        self.assertEqual(changed2, ["vram_reserve_mib"])
        self.assertIsNone(runconfig.value_of(new_cfg2, "vram_reserve_mib"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "strata-demo.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            bak = runconfig.save(p, new_cfg2)
            self.assertTrue(bak.is_file())
            self.assertEqual(runconfig.load(p), new_cfg2)


class TestTelemetryParity(unittest.TestCase):
    def test_bdf_and_amd_sysfs_read_and_invalidation(self):
        self.assertTrue(telemetry._Amd._bdf("0000:03:00.0"))
        self.assertTrue(telemetry._Amd._bdf("0000:ff:1a.7"))
        self.assertFalse(telemetry._Amd._bdf("0000:03:00.8"))
        self.assertFalse(telemetry._Amd._bdf("0000:03:00.00"))
        self.assertFalse(telemetry._Amd._bdf("0000:03:0G.0"))

        with tempfile.TemporaryDirectory() as td:
            dev = Path(td) / "0000:03:00.0"
            hw = dev / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (dev / "gpu_busy_percent").write_text("73\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text("4294967296\n", encoding="utf-8")
            (dev / "mem_info_vram_total").write_text("17179869184\n", encoding="utf-8")
            (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (dev / "current_link_width").write_text("16\n", encoding="utf-8")
            (dev / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (dev / "max_link_width").write_text("16\n", encoding="utf-8")
            (hw / "temp1_input").write_text("58000\n", encoding="utf-8")
            (hw / "power1_average").write_text("185000000\n", encoding="utf-8")
            (hw / "power1_cap").write_text("263000000\n", encoding="utf-8")

            g = telemetry._Amd.__new__(telemetry._Amd)
            g.dev = str(dev)
            g.hwmon = str(hw)
            g._cached_hops_dev = None
            g._cached_hops = None
            g._cached_hop_paths = None
            g._cached_paths_key = None
            g._cached_paths = None

            r = g.read()
            self.assertEqual(r["util"], 73)
            self.assertEqual(r["mem_used"], 4294967296)
            self.assertEqual(r["mem_total"], 17179869184)
            self.assertAlmostEqual(r["temp"], 58.0)
            self.assertAlmostEqual(r["power"], 185.0)
            self.assertAlmostEqual(r["power_limit"], 263.0)
            self.assertEqual(r["pcie_gen"], 4)
            self.assertEqual(r["pcie_width"], 16)
            self.assertEqual(r["pcie_path"], "1/1")

            # Mutating dev invalidates cached paths cleanly
            dev2 = Path(td) / "0000:04:00.0"
            dev2.mkdir()
            (dev2 / "gpu_busy_percent").write_text("12\n", encoding="utf-8")
            g.dev = str(dev2)
            g.hwmon = None
            r2 = g.read()
            self.assertEqual(r2["util"], 12)
            self.assertNotIn("temp", r2)

    def test_pcie_bottleneck_and_ram_fallback(self):
        reads = [
            (0, {"pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 16, "pcie_width_max": 16}),
            (1, {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 8, "pcie_width_max": 16}),
            (2, {"pcie_gen": None, "pcie_width": 16}),
        ]
        b = telemetry.pcie_bottleneck(reads)
        self.assertEqual(b["card"], 1)
        self.assertEqual(b["gen"], 3)
        self.assertEqual(b["width"], 8)

        if os.name != "nt" and os.path.exists("/proc/meminfo"):
            used, total = telemetry._CpuRamFallback.ram()
            self.assertIsInstance(total, int)
            self.assertGreater(total, 0)
            self.assertGreaterEqual(used, 0)
            self.assertLessEqual(used, total)


class TestFrontendParity(unittest.TestCase):
    def test_literal_marker_and_unmark_cache_roundtrip(self):
        custom = frontend.literal_tags(["<|im_start|>", "<|im_end|>"])
        msgs = [
            {"role": "user", "content": "quote <think> and <|im_start|> here"},
            {"role": "assistant", "content": "<think>real</think> answer </tool_call>"},
        ]
        marked, tools_out, changed = frontend.mark_think_literals(msgs, None, custom)
        self.assertTrue(changed)
        self.assertIsNone(tools_out)
        # Second call exercises cached marker & unmark spec
        prompt = marked[0]["content"] + " " + marked[1]["content"]
        restored, spans = frontend.unmark_think_literals(prompt, custom)
        self.assertIn("<think>", restored)
        self.assertIn("<|im_start|>", restored)
        self.assertEqual(len(spans), 2)
        for s, e in spans:
            self.assertIn(restored[s:e], custom)

    def test_name_tool_results_linear_and_ambiguous(self):
        old_fam = frontend._FAMILY
        try:
            frontend.use_family("inkling2")
            msgs = [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {}}, "_call_id": "c1"},
                        {"function": {"name": "write_file", "arguments": {}}, "_call_id": "c2"},
                        {"function": {"name": "dup_a", "arguments": {}}, "_call_id": "dup"},
                        {"function": {"name": "dup_b", "arguments": {}}, "_call_id": "dup"},
                    ],
                },
                {"role": "tool", "content": "ok1", "_call_id": "c1"},
                {"role": "tool", "content": "ok2", "_call_id": "c2"},
                {"role": "tool", "content": "ambig", "_call_id": "dup"},
                {"role": "user", "content": "next"},
                {"role": "tool", "content": "orphan", "_call_id": "c1"},
            ]
            frontend._name_tool_results(msgs)
            self.assertEqual(msgs[1].get("name"), "read_file")
            self.assertEqual(msgs[2].get("name"), "write_file")
            self.assertNotIn("name", msgs[3])
            self.assertNotIn("name", msgs[5])
        finally:
            frontend.use_family(old_fam)

    def test_param_end_many_nested_and_quoted_tags(self):
        # Stress incremental counters with 200 nested/quoted </parameter> occurrences
        chunk = '<function=demo><parameter=x>1</parameter></function>\n<parameter=y>2</parameter>\n'
        body = chunk * 200 + "final_val\n</parameter>\n</function>\n</tool_call>"
        idx = frontend.param_end(body, final=True, name="content")
        self.assertEqual(body[idx:idx + len("</parameter>")], "</parameter>")
        self.assertTrue(body[:idx].endswith("final_val\n"))

    def test_lenient_json_and_cut_arguments_regex_fastpath(self):
        big = "a" * 4096 + '\\"quoted\\"\\n\\u0041' + "b" * 4096
        raw = "  { 'k1': \"" + big + "\", 'k2': [1, 2, True, None,], }  "
        parsed = frontend.lenient_json(raw)
        self.assertEqual(parsed["k1"], "a" * 4096 + '"quoted"\nA' + "b" * 4096)
        self.assertEqual(parsed["k2"], [1, 2, True, None])

        cut = frontend.cut_arguments('{"path": "/tmp/x", "content": "hello\\nwor')
        self.assertEqual(cut, {"path": "/tmp/x", "content": "hello\nwor"})

    def test_output_parser_aliases_streaming_and_stray_think(self):
        tools = [
            {
                "name": "mcp__fs__read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]},
            },
            {
                "name": "web.search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
        ]
        p = frontend.OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
        self.assertEqual(p.aliases.get("read_file"), "mcp__fs__read_file")
        self.assertEqual(p.aliases.get("mcp_fs_read_file"), "mcp__fs__read_file")
        self.assertEqual(p.aliases.get("fs__read_file"), "mcp__fs__read_file")
        self.assertEqual(p.aliases.get("web__search"), "web.search")
        self.assertEqual(p.aliases.get("tools.web.search"), "web.search")

        stream = (
            "thinking...\n</think>\n"
            "\n</think>\n"
            "<tool_call>\n<function=read_file>\n"
            "<parameter=path>\n/etc/hosts\n</parameter>\n"
            "<parameter=limit>\n10\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        events = []
        for ch in (stream[i:i + 7] for i in range(0, len(stream), 7)):
            events.extend(p.feed(ch))
        events.extend(p.finish())

        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "mcp__fs__read_file")
        self.assertEqual(calls[0].arguments, {"path": "/etc/hosts", "limit": 10})
        self.assertEqual(p.stray_think, 1)


if __name__ == "__main__":
    unittest.main()
