#!/usr/bin/env python3
"""R54 Stream 5 invariant & functional-parity tests for Strata serve tool/harness modules.

Covers:
  - terminal/serve/tool_parallel.py
  - terminal/serve/agent_harness.py
  - terminal/serve/documents.py
  - terminal/serve/thinking_budget_v2.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import py_compile
import sys
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "terminal" / "serve"

OWNED_MODULES = (
    "tool_parallel",
    "agent_harness",
    "documents",
    "thinking_budget_v2",
)


def _load_serve_module(name: str):
    path = SERVE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_r54_s5_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


TP = _load_serve_module("tool_parallel")
AH = _load_serve_module("agent_harness")
DOC = _load_serve_module("documents")
TB2 = _load_serve_module("thinking_budget_v2")


def _make_zip(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
    return buf.getvalue()


class TestStaticAndCompileInvariants(unittest.TestCase):
    def test_py_compile_all_owned_modules(self) -> None:
        for name in OWNED_MODULES:
            path = SERVE_DIR / f"{name}.py"
            self.assertTrue(path.is_file(), f"Missing {path}")
            py_compile.compile(str(path), doraise=True)

    def test_tool_parallel_static_invariants(self) -> None:
        src = (SERVE_DIR / "tool_parallel.py").read_text(encoding="utf-8")
        self.assertIn("_MERGE_IGNORED_KEYS = frozenset(", src)
        self.assertIn("_MERGE_JSON_ENCODE = json.JSONEncoder(", src)
        self.assertNotIn("[_args(x).get(\"seed\") for _, x in t.calls]", src)
        self.assertIn("model_lend: dict[str, bool]", src)

    def test_agent_harness_static_invariants(self) -> None:
        src = (SERVE_DIR / "agent_harness.py").read_text(encoding="utf-8")
        self.assertIn("_CANONICAL_JSON_ENCODE = json.JSONEncoder(", src)
        self.assertIn("_BOOL_STRINGS = frozenset(", src)
        self.assertIn("_file_hash_pos", src)
        self.assertIn("keep = bytearray(n_lines)", src)
        self.assertIn("def _parse_json_arguments(", src)

    def test_documents_static_invariants(self) -> None:
        src = (SERVE_DIR / "documents.py").read_text(encoding="utf-8")
        self.assertIn("_TEXT_TYPES_SET = frozenset(TEXT_TYPES)", src)
        self.assertIn("_PIL_DIRECT_MODES = frozenset(", src)
        self.assertIn("z.NameToInfo", src)
        self.assertIn("def _docx_para(", src)
        self.assertNotIn("[*pages[1:], None]", src)

    def test_thinking_budget_v2_static_invariants(self) -> None:
        src = (SERVE_DIR / "thinking_budget_v2.py").read_text(encoding="utf-8")
        self.assertIn("_BUILTIN_SKILL_TOKEN_CACHE", src)
        self.assertIn("chunk_fp.isdisjoint(prev_fp)", src)
        self.assertIn("self._has_struct_marker", src)
        self.assertIn("if text.isascii():", src)


class TestToolParallelParity(unittest.TestCase):
    def test_cancel_fast_wait_and_parent_propagation(self) -> None:
        parent = TP.Cancel()
        child = TP.Cancel(parent)
        self.assertFalse(child.is_set())

        # Direct own.set() wakes wait() immediately (no 50ms sleep floor)
        solo = TP.Cancel()
        t0 = time.monotonic()
        threading.Timer(0.005, solo.set).start()
        self.assertTrue(solo.wait(timeout=0.5))
        self.assertLess(time.monotonic() - t0, 0.25)

        parent.set()
        self.assertTrue(child.is_set())
        self.assertTrue(child.wait(timeout=0.01))

    def test_plan_merge_seeds_and_lend_balancing(self) -> None:
        class FakeHub:
            def lane(self, name, args):
                if name == "resize":
                    return "now", "", False
                return "gpu0", args.get("model", "m1"), bool(args.get("may_lend", True))

        calls = [
            (0, SimpleNamespace(name="generate_image", arguments=json.dumps({"prompt": "cat", "seed": 10, "model": "m1"}))),
            (1, SimpleNamespace(name="generate_image", arguments=json.dumps({"prompt": "cat", "seed": 11, "model": "m1"}))),
            (2, SimpleNamespace(name="generate_image", arguments=json.dumps({"prompt": "cat", "seed": 12, "model": "m1"}))),
            # Gap in seed -> new task
            (3, SimpleNamespace(name="generate_image", arguments=json.dumps({"prompt": "cat", "seed": 20, "model": "m1"}))),
            # Different model, eligible for LENT GPU balancing
            (4, SimpleNamespace(name="generate_image", arguments={"prompt": "dog", "model": "m2"})),
            (5, SimpleNamespace(name="generate_image", arguments={"prompt": "dog", "model": "m2"})),
            # Non-int seed should never merge
            (6, SimpleNamespace(name="generate_image", arguments={"prompt": "bird", "seed": "bad", "model": "m3"})),
            (7, SimpleNamespace(name="generate_image", arguments={"prompt": "bird", "seed": "bad", "model": "m3"})),
            # "now" lane
            (8, SimpleNamespace(name="resize", arguments={"w": 512})),
        ]
        tasks = TP.plan(calls, FakeHub())
        # Task 0 merged calls 0,1,2
        self.assertEqual([i for i, _ in tasks[0].calls], [0, 1, 2])
        # Task 1 is call 3
        self.assertEqual([i for i, _ in tasks[1].calls], [3])
        # Task 2 merged calls 4,5 (both seed=None) and balanced to LENT
        self.assertEqual([i for i, _ in tasks[2].calls], [4, 5])
        self.assertEqual(tasks[2].lane, TP.LENT)
        # Non-int seeds did not merge
        self.assertEqual([i for i, _ in tasks[3].calls], [6])
        self.assertEqual([i for i, _ in tasks[4].calls], [7])
        # "now" task untouched
        self.assertEqual(tasks[5].lane, "now")

    def test_lanes_groups_by_model_in_first_seen_order(self) -> None:
        t1 = TP.Task([(0, None)], "g", {}, "gpu0", "A")
        t2 = TP.Task([(1, None)], "g", {}, "gpu0", "B")
        t3 = TP.Task([(2, None)], "g", {}, "gpu0", "A")
        t4 = TP.Task([(3, None)], "g", {}, "gpu0", "C")
        t5 = TP.Task([(4, None)], "g", {}, "gpu0", "B")
        grouped = TP.lanes([t1, t2, t3, t4, t5])
        self.assertEqual([t.calls[0][0] for t in grouped["gpu0"]], [0, 2, 1, 4, 3])

    def test_runner_split_and_group_failure_skip(self) -> None:
        class FakeHub:
            def lane(self, name, args):
                return "gpu0", "m1", False

            def call(self, name, args, cancel):
                if args.get("fail"):
                    return {"ok": False, "text": "boom", "chars": 4, "truncated": False, "ms": 1, "server": None, "tool": name, "images": []}
                n = args.get("_n", 1)
                if n > 1:
                    return {"ok": True, "split": [{"ok": True, "text": f"img{k}"} for k in range(n)]}
                return {"ok": True, "text": "ok"}

        calls = [
            (0, SimpleNamespace(name="generate_image", arguments={"prompt": "x", "group": "g1", "fail": True})),
            (1, SimpleNamespace(name="generate_image", arguments={"prompt": "y", "group": "g1"})),
            (2, SimpleNamespace(name="generate_image", arguments={"prompt": "z", "seed": 1})),
            (3, SimpleNamespace(name="generate_image", arguments={"prompt": "z", "seed": 2})),
        ]
        runner = TP.Runner(FakeHub(), calls, TP.Cancel())
        runner.start()
        runner.join(2.0)
        self.assertFalse(runner.alive())
        self.assertFalse(runner.results[0]["ok"])
        self.assertTrue(runner.results[1]["skipped"])
        self.assertEqual(runner.results[2]["text"], "img0")
        self.assertEqual(runner.results[3]["text"], "img1")
        evs = runner.take()
        done_indices = {ev[1] for ev in evs if ev[0] == "done"}
        self.assertEqual(done_indices, {0, 1, 2, 3})


class TestAgentHarnessParity(unittest.TestCase):
    def test_canonical_json_fast_and_nan_fallback(self) -> None:
        self.assertEqual(AH.canonical_json({"b": 1, "a": [2, 3]}), '{"a":[2,3],"b":1}')
        sanitized = AH.canonical_json({"x": float("nan"), "y": [float("inf"), 1.5]})
        self.assertEqual(sanitized, '{"x":null,"y":[null,1.5]}')

    def test_sanitize_tool_schema_does_not_mutate_input(self) -> None:
        orig = {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "oneOf": [{"required": ["a"]}],
                    "properties": {
                        "a": {"type": "string"},
                        "nested": {
                            "type": "object",
                            "anyOf": [{"required": ["x"]}],
                            "properties": {"x": {"type": "integer"}},
                        },
                    },
                },
            },
        }
        cleaned = AH.sanitize_tool_schema(orig)
        self.assertIn("oneOf", orig["function"]["parameters"])
        self.assertNotIn("oneOf", cleaned["function"]["parameters"])
        self.assertNotIn("anyOf", cleaned["function"]["parameters"]["properties"]["nested"])
        cleaned["function"]["parameters"]["properties"]["a"]["type"] = "number"
        self.assertEqual(orig["function"]["parameters"]["properties"]["a"]["type"], "string")

    def test_guard_tool_calls_and_non_mutation(self) -> None:
        raw_calls = [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"limit":"10","flag":"true","z":1,}'}}
        ]
        schema = {"read": {"properties": {"limit": {"type": "integer"}, "flag": {"type": ["boolean", "null"]}}}}
        res = AH.guard_tool_calls(finish_reason="tool_calls", tool_calls=raw_calls, schemas_by_name=schema)
        self.assertFalse(res.rejected)
        self.assertEqual(res.tool_calls[0]["parsed_arguments"], {"limit": 10, "flag": True, "z": 1})
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"flag":true,"limit":10,"z":1}')
        # Caller's dict must not be mutated
        self.assertNotIn("parsed_arguments", raw_calls[0])
        self.assertIn("}", raw_calls[0]["function"]["arguments"])

    def test_stuck_detector_o1_circular_edit_and_eviction(self) -> None:
        det = AH.StuckDetector(max_tracked_files=2, max_hashes_per_file=3)
        self.assertEqual(det.record_file_state("a.py", "v1").action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_file_state("a.py", "v2").action, AH.GuardAction.ALLOW)
        cyc = det.record_file_state("a.py", "v1")
        self.assertEqual(cyc.action, AH.GuardAction.HALT)
        self.assertEqual(cyc.cycle_length, 2)
        # Push v3, v4, v5 so earlier hashes evict cleanly from maxlen=3 window
        self.assertEqual(det.record_file_state("a.py", "v3").action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_file_state("a.py", "v4").action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_file_state("a.py", "v5").action, AH.GuardAction.ALLOW)
        # v1 was evicted -> ALLOW again
        self.assertEqual(det.record_file_state("a.py", "v1").action, AH.GuardAction.ALLOW)
        self.assertEqual(len(det._file_hashes["a.py"]), 3)
        # File LRU eviction keeps _file_hashes and _file_hash_pos in sync
        det.record_file_state("b.py", "x")
        det.record_file_state("c.py", "y")
        self.assertEqual(set(det._file_hashes.keys()), {"b.py", "c.py"})
        self.assertEqual(set(det._file_hash_pos.keys()), {"b.py", "c.py"})

    def test_compact_tool_output_bitmap_parity(self) -> None:
        lines = [f"info line {i}" for i in range(200)]
        lines[80] = "Traceback (most recent call last):"
        lines[81] = '  File "app.py", line 42, in run'
        lines[82] = "ValueError: bad state"
        text = "\n".join(lines)
        out = AH.compact_tool_output(text, max_tokens=200, chars_per_token=4, spool_path="/tmp/log.txt")
        self.assertIn("info line 0", out)
        self.assertIn("info line 79", out)  # i-1 context before line 80
        self.assertIn("Traceback (most recent call last):", out)
        self.assertIn("ValueError: bad state", out)
        self.assertIn("info line 83", out)  # i+1 context after line 82
        self.assertIn("full_log=/tmp/log.txt", out)


class TestDocumentsParity(unittest.TestCase):
    def test_clean_text_and_parse_page_spec(self) -> None:
        self.assertEqual(DOC.clean_text("a \r\nb\0\n\n\n\nc  "), "a\nb\n\nc")
        self.assertEqual(DOC.clean_text("clean\ntext"), "clean\ntext")
        pages, rng = DOC.parse_page_spec("5, 1-3, 2, 7-8", 10, "Doc")
        self.assertEqual(pages, [0, 1, 2, 4, 6, 7])
        self.assertEqual(rng, "1-3,5,7-8")
        with self.assertRaises(ValueError):
            DOC.parse_page_spec("1-11", 10, "Doc")

    def test_office_docx_pptx_xlsx_and_entity_guard(self) -> None:
        docx_bytes = _make_zip({
            "word/document.xml": (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body>"
                "<w:p><w:r><w:t>Hello</w:t><w:tab/><w:t>World</w:t><w:br/><w:t>Line2</w:t></w:r></w:p>"
                "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>C1</w:t></w:r></w:p></w:tc>"
                "<w:tc><w:p><w:r><w:t>C2</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
                "</w:body></w:document>"
            )
        })
        self.assertEqual(DOC.office_kind(docx_bytes), "docx")
        items = DOC.read_file(docx_bytes, "", "sample.docx", vision=False)
        self.assertIn("Hello\tWorld\nLine2", items[0]["text"])
        self.assertIn("C1 | C2", items[0]["text"])

        xlsx_bytes = _make_zip({
            "xl/workbook.xml": (
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
            ),
            "xl/sharedStrings.xml": (
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<si><t>SharedVal</t></si></sst>"
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row r="1">'
                '<c r="A1" t="s"><v>0</v></c>'
                '<c r="B1" t="inlineStr"><is><t>InlineVal</t></is></c>'
                '<c r="C1" t="b"><v>1</v></c>'
                '<c r="D1"><v>42</v></c>'
                "</row></sheetData></worksheet>"
            ),
        })
        self.assertEqual(DOC.office_kind(xlsx_bytes), "xlsx")
        x_items = DOC.read_file(xlsx_bytes, None, "book.xlsx", vision=False)
        self.assertIn("[sheet Data]", x_items[0]["text"])
        self.assertIn("SharedVal | InlineVal | TRUE | 42", x_items[0]["text"])

        # DTD entity rejection
        evil_docx = _make_zip({"word/document.xml": "<!DOCTYPE a [<!ENTITY x 'boom'>]><a/>"})
        with self.assertRaises(ValueError):
            DOC.read_office(evil_docx, "evil.docx", "docx")

        # UTF-8 text with BOM
        txt_items = DOC.read_file("\ufeffhello json".encode("utf-8"), "application/json; charset=utf-8", "a.json", vision=False)
        self.assertIn("hello json", txt_items[0]["text"])


class TestThinkingBudgetV2Parity(unittest.TestCase):
    def test_tokenize_bilingual_ascii_and_ja(self) -> None:
        self.assertEqual(TB2._tokenize_bilingual("Hello_World 123"), ["hello_world", "123"])
        ja_toks = TB2._tokenize_bilingual("原因調査")
        self.assertIn("原因調査", ja_toks)
        self.assertIn("原因", ja_toks)

    def test_builtin_skill_cache_isolates_mutable_counters(self) -> None:
        m1 = TB2.ReasoningSkillMemory(load_builtins=True)
        m2 = TB2.ReasoningSkillMemory(load_builtins=True)
        m1.record_feedback(["trs_debug_traceback_rootcause"], succeeded=True)
        self.assertEqual(m1._skills["trs_debug_traceback_rootcause"].use_count, 1)
        self.assertEqual(m2._skills["trs_debug_traceback_rootcause"].use_count, 0)

    def test_split_tool_call_and_code_fence_protection_across_chunks(self) -> None:
        ctrl = TB2.ThinkingBudgetControllerV2()
        ctrl.prepare_turn(prompt="Implement a parser in Python", regime_override=TB2.ThinkingRegime.CODE_SINGLE)
        # Plain text chunks (fast path)
        d0 = ctrl.step(chunk_text="Step 1: analyze requirements.", think_tokens_used=200, entropy=0.6)
        self.assertEqual(d0.action, TB2.CloseAction.CONTINUE)
        # Split <tool_call> across two chunks -> must protect even past soft budget
        d1 = ctrl.step(chunk_text="Now calling <tool_", think_tokens_used=9000, entropy=0.1)
        self.assertEqual(d1.action, TB2.CloseAction.SOFT_CLOSE)  # "<tool_" alone is not yet "<tool_call>"
        # Start fresh turn and split before budget
        ctrl.prepare_turn(prompt="Implement a parser in Python", regime_override=TB2.ThinkingRegime.CODE_SINGLE)
        ctrl.step(chunk_text="Prefix <tool_", think_tokens_used=100, entropy=0.5)
        d2 = ctrl.step(chunk_text="call>{\"name\":\"read\"}", think_tokens_used=9000, entropy=0.1)
        self.assertEqual(d2.action, TB2.CloseAction.CONTINUE)
        self.assertEqual(d2.reason, "protected_unclosed_structure")
        # Once closed, soft budget triggers cleanly
        d3 = ctrl.step(chunk_text="</tool_call>", think_tokens_used=9001, entropy=0.1)
        self.assertEqual(d3.action, TB2.CloseAction.SOFT_CLOSE)

    def test_decs_semantic_repeat_and_eat_convergence(self) -> None:
        prof = TB2.DEFAULT_REGIME_PROFILES[TB2.ThinkingRegime.CODE_SINGLE]
        det = TB2.DECSRedundancyDetector(prof)
        ex, _ = det.update("Therefore the fix is to clamp the index to bounds.", 150)
        self.assertFalse(ex)
        # Repeating semantically identical post-NRP chunks triggers redundancy score
        det.update("Clamp the array index to valid bounds before indexing buffer.", 180)
        det.update("Clamp the array index to valid bounds before indexing buffer.", 210)
        det.update("Clamp the array index to valid bounds before indexing buffer.", 240)
        ex_last, reason = det.update("Clamp the array index to valid bounds before indexing buffer.", 270)
        self.assertTrue(ex_last)
        self.assertEqual(reason, "decs_nrp_redundancy_score")

        # EAT entropy helpers & plateau convergence
        h_lp = TB2.entropy_from_logprobs([-0.05, -3.5, -5.0])
        self.assertGreater(h_lp, 0.0)
        self.assertTrue(math.isfinite(h_lp))
        eat = TB2.EATConvergenceMonitor(prof)
        for _ in range(8):
            st = eat.update(entropy=0.12)
        self.assertTrue(st.converged)


if __name__ == "__main__":
    unittest.main()
