#!/usr/bin/env python3
"""R59 Stream 9 invariant & functional-parity tests for Strata serve modules.

Covers:
  - terminal/serve/agent_harness.py
  - terminal/serve/documents.py
  - terminal/serve/disk_watch.py
  - terminal/serve/lifeline.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import py_compile
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from rx7800xt_test_helpers import REPO_ROOT, read_repo_text  # noqa: E402

TERMINAL_DIR = REPO_ROOT / "terminal"
SERVE_DIR = TERMINAL_DIR / "serve"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

OWNED_FILES = (
    "terminal/serve/agent_harness.py",
    "terminal/serve/documents.py",
    "terminal/serve/disk_watch.py",
    "terminal/serve/lifeline.py",
)


def _load_serve_module(name: str):
    path = SERVE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_r59_s9_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


AH = _load_serve_module("agent_harness")
DOC = _load_serve_module("documents")
DW = _load_serve_module("disk_watch")
from serve import lifeline as LL  # noqa: E402


def _make_zip(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
    return buf.getvalue()


class TestStaticAndCompileInvariants(unittest.TestCase):
    def test_py_compile_all_owned_files(self) -> None:
        for rel in OWNED_FILES:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), f"Missing {path}")
            py_compile.compile(str(path), doraise=True)

    def test_agent_harness_r59_invariants(self) -> None:
        src = read_repo_text("terminal/serve/agent_harness.py")
        self.assertIn("@dataclass(frozen=True, slots=True)", src)
        self.assertIn("@dataclass(slots=True)", src)
        self.assertIn("_COERCIBLE_TYPES = frozenset(", src)
        self.assertIn("_STUCK_ALLOW_UNSET = StuckCheckResult(", src)
        self.assertIn("_STUCK_ALLOW_UNCHANGED = StuckCheckResult(", src)
        self.assertIn("find_keep = keep.find", src)

    def test_documents_r59_invariants(self) -> None:
        src = read_repo_text("terminal/serve/documents.py")
        self.assertIn("def _detect_office_kind_zip(", src)
        self.assertIn("def _read_office_zip(", src)
        self.assertIn('if b"<!" in raw and _RE_XML_ENTITY.search(raw):', src)
        self.assertIn("out.getbuffer()", src)
        self.assertIn("_PYPDF_LOG_CONFIGURED", src)

    def test_disk_watch_r59_invariants(self) -> None:
        src = read_repo_text("terminal/serve/disk_watch.py")
        self.assertIn("_STATE_JSON_ENCODE = json.JSONEncoder(allow_nan=False).encode", src)
        self.assertIn("def _dir_and_device(", src)
        self.assertIn("def _mount_escape_repl(", src)
        self.assertIn("_DEFAULT_VIEW = view", src)

    def test_lifeline_r59_invariants(self) -> None:
        src = read_repo_text("terminal/serve/lifeline.py")
        self.assertIn('__slots__ = ("_jobs", "_thread")', src)
        self.assertIn(".split(None, 20)", src)
        self.assertIn("_ISOLATED_ROLES_SET = frozenset(ISOLATED_ROLES)", src)
        self.assertNotIn("from pathlib import Path", src)


class TestAgentHarnessOptimizations(unittest.TestCase):
    def test_slots_enforced_no_instance_dict(self) -> None:
        instances = (
            AH.AgentHarnessConfig(),
            AH.ToolCallGuardResult(tool_calls=[]),
            AH.StuckCheckResult(AH.GuardAction.ALLOW, "ok"),
            AH.BudgetDecision(AH.ThinkingRegime.CODE_SINGLE, 4096, 32768, 32768, "default"),
            AH.StuckDetector(),
            AH.ThinkingBudgetController(),
        )
        for obj in instances:
            self.assertFalse(hasattr(obj, "__dict__"), f"{type(obj).__name__} should use __slots__")

    def test_sanitize_tool_schema_single_clone_parity(self) -> None:
        schema = {
            "type": "function",
            "metadata": {"source": "desktop"},
            "function": {
                "name": "edit",
                "description": "Edit file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "oneOf": [{"required": ["path"]}],
                    "anyOf": [{"required": ["path"]}],
                },
            },
        }
        cleaned = AH.sanitize_tool_schema(schema)
        self.assertNotIn("oneOf", cleaned["function"]["parameters"])
        self.assertNotIn("anyOf", cleaned["function"]["parameters"])
        self.assertIn("oneOf", schema["function"]["parameters"])
        self.assertEqual(cleaned["metadata"], {"source": "desktop"})
        self.assertIsNot(cleaned["metadata"], schema["metadata"])

    def test_coerce_arguments_preserves_strings_and_coerces_scalars(self) -> None:
        schema = {
            "properties": {
                "text": {"type": "string"},
                "count": {"type": "integer"},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean"},
                "flex": {"type": ["null", "integer"]},
            }
        }
        args = {"text": "  keep spaces  ", "count": " 42 ", "ratio": "3.5", "flag": "TRUE", "flex": "7"}
        coerced = AH.coerce_arguments(args, schema)
        self.assertEqual(coerced, {"text": "  keep spaces  ", "count": 42, "ratio": 3.5, "flag": True, "flex": 7})

    def test_repair_swallowed_arguments_fast_and_recovery_paths(self) -> None:
        clean = {"path": "a.py", "line": 10}
        out, reparsed, err = AH.repair_swallowed_arguments(clean)
        self.assertEqual(out, clean)
        self.assertIsNot(out, clean)
        self.assertFalse(reparsed)
        self.assertIsNone(err)

        swallowed = {"a": "\n</parameter>\n<parameter=b>\nhello\n</parameter>"}
        fixed, reparsed2, err2 = AH.repair_swallowed_arguments(swallowed)
        self.assertTrue(reparsed2)
        self.assertIsNone(err2)
        self.assertEqual(fixed, {"a": "", "b": "hello"})

    def test_stuck_detector_singletons_and_zero_copy_file_hash(self) -> None:
        det = AH.StuckDetector(warn_threshold=2, halt_threshold=3, max_tracked_calls=2, max_tracked_files=2, max_hashes_per_file=2)
        self.assertIs(det.check_reasoning_effort(None), AH._STUCK_ALLOW_UNSET)
        self.assertEqual(det.check_reasoning_effort("high").action, AH.GuardAction.ALLOW)
        self.assertIs(det.check_reasoning_effort("HIGH"), AH._STUCK_ALLOW_UNCHANGED)
        self.assertEqual(det.check_reasoning_effort("low").action, AH.GuardAction.BLOCK)

        self.assertEqual(det.record_file_state("a.py", bytearray(b"v1")).action, AH.GuardAction.ALLOW)
        self.assertEqual(det.record_file_state("a.py", memoryview(b"v2")).action, AH.GuardAction.ALLOW)
        cyc = det.record_file_state("a.py", b"v1")
        self.assertEqual(cyc.action, AH.GuardAction.HALT)
        self.assertEqual(cyc.cycle_length, 2)

        det.record_tool_call("t1", {"k": 1})
        det.record_tool_call("t2", {"k": 2})
        det.record_tool_call("t3", {"k": 3})
        self.assertEqual(len(det._call_counts), 2)

    def test_compact_tool_output_find_parity(self) -> None:
        lines = [f"line {i:03d} " + ("x" * 60) for i in range(120)]
        lines[55] = "RuntimeError: boom at terminal/serve/agent_harness.py:42"
        text = "\n".join(lines)
        out = AH.compact_tool_output(text, max_tokens=1000, spool_path="/tmp/log.txt")
        self.assertIn("line 000", out)
        self.assertIn("line 119", out)
        self.assertIn("RuntimeError: boom", out)
        self.assertIn("lines compacted deterministically", out)
        self.assertIn("full_log=/tmp/log.txt", out)


class TestDocumentsOptimizations(unittest.TestCase):
    def test_read_file_ooxml_opens_zip_once(self) -> None:
        docx_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello Desktop</w:t></w:r></w:p></w:body></w:document>"
        )
        docx_bytes = _make_zip({"word/document.xml": docx_xml})
        open_calls = 0
        real_zip = zipfile.ZipFile

        def counting_zip(*args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return real_zip(*args, **kwargs)

        with mock.patch.object(DOC.zipfile, "ZipFile", side_effect=counting_zip):
            items = DOC.read_file(
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "sample.docx",
                vision=False,
            )
        self.assertEqual(open_calls, 1)
        self.assertEqual(len(items), 1)
        self.assertIn("Hello Desktop", items[0]["text"])

    def test_xml_entity_guard_and_unicode_digit_sheet_safety(self) -> None:
        evil_docx = _make_zip({
            "word/document.xml": '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY xxe "bad">]><a/>',
        })
        with self.assertRaisesRegex(ValueError, "forbidden DTD entity"):
            DOC.read_file(evil_docx, None, "evil.docx", vision=False)

        xlsx_bytes = _make_zip({
            "xl/workbook.xml": (
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
            ),
            "xl/sharedStrings.xml": (
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<si><t>alpha</t></si></sst>"
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row><c t="s"><v>0</v></c><c t="s"><v>\u00b2</v></c><c t="b"><v>1</v></c></row>'
                "</sheetData></worksheet>"
            ),
        })
        body, meta = DOC.read_office(xlsx_bytes, "t.xlsx", "xlsx")
        self.assertEqual(meta, "1 sheets")
        self.assertIn("alpha | \u00b2 | TRUE", body)

    def test_clean_text_and_parse_page_spec(self) -> None:
        self.assertEqual(DOC.clean_text(""), "")
        self.assertEqual(DOC.clean_text("a  \r\n\r\n\r\nb\0\r"), "a\n\nb")
        pages, spec = DOC.parse_page_spec("3,1-2,2", 5, "doc.pdf")
        self.assertEqual(pages, [0, 1, 2])
        self.assertEqual(spec, "1-3")
        with self.assertRaises(ValueError):
            DOC.parse_page_spec("0", 5, "doc.pdf")

    def test_extract_page_image_png_and_jpeg(self) -> None:
        class FakePil:
            def __init__(self, fmt: str, mode: str = "RGB"):
                self.width = 64
                self.height = 64
                self.format = fmt
                self.mode = mode

            def convert(self, mode: str):
                return FakePil(self.format, mode)

            def save(self, buf, format: str = "PNG"):
                buf.write(b"\x89PNG\r\n\x1a\nFAKE")

        jpg_img = SimpleNamespace(image=FakePil("JPEG"), data=b"\xff\xd8\xff\xe0JPG")
        page_jpg = SimpleNamespace(images=[jpg_img])
        url_jpg = DOC.extract_page_image(page_jpg, 64 * 64)
        self.assertIsNotNone(url_jpg)
        assert url_jpg is not None
        self.assertTrue(url_jpg.startswith("data:image/jpeg;base64,"))

        png_img = SimpleNamespace(image=FakePil("PNG", "CMYK"), data=b"raw")
        page_png = SimpleNamespace(images=[png_img])
        url_png = DOC.extract_page_image(page_png, 64 * 64)
        self.assertIsNotNone(url_png)
        assert url_png is not None
        self.assertTrue(url_png.startswith("data:image/png;base64,"))


class TestDiskWatchOptimizations(unittest.TestCase):
    def tearDown(self) -> None:
        DW.reset()

    def test_watcher_slots_and_default_off(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = DW.Watcher([("root", Path(td))], env={})
            self.assertFalse(hasattr(w, "__dict__"))
            self.assertFalse(w.enabled)
            self.assertFalse(w.check())
            self.assertIs(w.save, DW._noop_save)

    def test_collect_single_stat_per_existing_dir(self) -> None:
        real_stat = os.stat
        stat_calls = 0

        def counting_stat(path, *args, **kwargs):
            nonlocal stat_calls
            stat_calls += 1
            return real_stat(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "a"
            d2 = Path(td) / "b"
            d1.mkdir()
            d2.mkdir()
            usage = SimpleNamespace(total=500 * DW.G, used=100 * DW.G, free=400 * DW.G)
            with mock.patch.object(DW.os, "stat", side_effect=counting_stat), \
                 mock.patch.object(DW, "disk_usage", return_value=usage), \
                 mock.patch.object(DW, "_mount_kind", return_value="disk"):
                vols = DW.collect([("a", d1), ("b", d2)])
        self.assertEqual(len(vols), 1)
        self.assertEqual(vols[0]["labels"], ["b"])
        self.assertEqual(stat_calls, 2)

    def test_warning_line_fast_path_and_unescape_and_persist(self) -> None:
        self.assertEqual(DW._unescape_mount("/mnt/a\\040b\\011c\\012d\\134e"), "/mnt/a b\tc\nd\\e")
        self.assertIsNone(DW.warning_line())

        clock = SimpleNamespace(time=lambda: 1000.0, monotonic=lambda: 10.0)
        usage_danger = SimpleNamespace(total=1000 * DW.G, used=995 * DW.G, free=5 * DW.G)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(DW, "disk_usage", return_value=usage_danger), \
                 mock.patch.object(DW, "_mount_kind", return_value="disk"):
                DW.start([("root", Path(td))], enabled=True, clock=clock, schedule=False)
            line = DW.warning_line()
            self.assertIsNotNone(line)
            assert line is not None
            self.assertIn("critically full", line)
            self.assertIn("5.0 GiB free", line)

            state_file = Path(td) / "disk_state.json"
            w = DW.Watcher([("root", Path(td))], clock=clock, state_path=state_file, enabled=True, persist_state=True)
            with mock.patch.object(DW, "disk_usage", return_value=usage_danger), \
                 mock.patch.object(DW, "_mount_kind", return_value="disk"):
                w.check()
            loaded = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["level"], DW.DANGER)


class TestLifelineOptimizations(unittest.TestCase):
    def test_anchor_slots_and_start_token_and_safe_teardown(self) -> None:
        anchor = LL._the_anchor()
        self.assertFalse(hasattr(anchor, "__dict__"))
        self.assertIn(LL.mechanism(), ("pdeathsig", "watcher", "job"))
        self.assertEqual(LL._ISOLATED_ROLES_SET, frozenset(LL.ISOLATED_ROLES))

        tok = LL._start_token(os.getpid())
        self.assertTrue(tok.startswith(("l:", "p:")))
        self.assertEqual(LL._start_token(999_999_999), "")

        # Verify _after_exit swallows OSError from procs.drop_record and cleans up _children
        class _FakeChild:
            pid = 123456
            def wait(self): return 0
            def poll(self): return 0
        fake_child = _FakeChild()
        with LL._children_lock:
            LL._children.add(fake_child)
        with mock.patch.object(LL.procs, "drop_record", side_effect=OSError("gone")):
            LL._after_exit(fake_child, "tok-1")
        with LL._children_lock:
            self.assertNotIn(fake_child, LL._children)

        # Invalid/NaN grace values are safely clamped to 0.0
        self.assertEqual(LL.reap(grace=math.nan), 0)
        self.assertEqual(LL.reap(grace=-1.0), 0)


if __name__ == "__main__":
    unittest.main()
