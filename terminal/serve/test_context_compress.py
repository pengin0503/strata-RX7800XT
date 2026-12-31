# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for opt-in BETA API-entry context compression (serve/context_compress.py).

    python -m unittest serve.test_context_compress -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import context_compress  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer  # noqa: E402


def _make_build_log(total_lines: int = 160, error_line: int = 80) -> str:
    lines = []
    for i in range(total_lines):
        if i == error_line:
            lines.append("error[E0425]: cannot find value `missing_symbol` in this scope")
        else:
            lines.append(f"[{i + 1}/{total_lines}] Compiling module_{i}.cpp -> module_{i}.o")
    return "\n".join(lines)


def _make_git_diff(changed_lines: int = 140) -> str:
    lines = [
        "diff --git a/src/example.py b/src/example.py",
        "index 1111111..2222222 100644",
        "--- a/src/example.py",
        "+++ a/src/example.py",
        f"@@ -1,{changed_lines} +1,{changed_lines} @@",
    ]
    for i in range(changed_lines):
        lines.append(f"-old_line_{i} = {i}")
        lines.append(f"+new_line_{i} = {i + 1}")
    return "\n".join(lines)


class ContextCompressUnitTests(unittest.TestCase):
    def test_parse_and_setting_precedence(self):
        self.assertIsNone(context_compress.parse(None))
        self.assertIsNone(context_compress.parse(""))
        self.assertEqual(context_compress.parse(False), "off")
        self.assertEqual(context_compress.parse(True), {"mode": "tool"})
        self.assertEqual(context_compress.parse("OFF"), "off")
        self.assertEqual(context_compress.parse("auto"), {"mode": "auto"})
        self.assertEqual(context_compress.parse({"mode": "AUTO"}), {"mode": "auto"})
        self.assertEqual(context_compress.parse("lossless"), {"mode": "lossless"})
        self.assertEqual(context_compress.parse("Tool"), {"mode": "tool"})
        self.assertEqual(context_compress.parse({"mode": "lossless"}), {"mode": "lossless"})
        self.assertEqual(context_compress.parse({"mode": "off"}), "off")
        with self.assertRaises(ValueError):
            context_compress.parse("aggressive")
        with self.assertRaises(ValueError):
            context_compress.parse({"mode": "tool", "extra": 1})

        # Default OFF when neither env nor config is set
        self.assertIsNone(context_compress.setting(None, {}))
        self.assertIsNone(context_compress.setting({}, {}))

        # Env overrides config (STRATA_ primary, XESTRATA_ compatibility alias); fallback to config when env empty
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"STRATA_CONTEXT_COMPRESS": "auto"}),
            {"mode": "auto"},
        )
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"XESTRATA_CONTEXT_COMPRESS": "tool"}),
            {"mode": "tool"},
        )
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"STRATA_CONTEXT_COMPRESS": ""}),
            {"mode": "lossless"},
        )
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"XESTRATA_CONTEXT_COMPRESS": ""}),
            {"mode": "lossless"},
        )
        self.assertEqual(context_compress.name({"mode": "lossless"}), "lossless")
        self.assertEqual(context_compress.name({"mode": "auto"}), "auto")
        self.assertEqual(context_compress.name("off"), "off")
        self.assertEqual(context_compress.name(None), "off")

    def test_lossless_ansi_cr_repeats_and_json(self):
        # ANSI + \r progress overwrite + repeated lines
        lines = ["\x1b[32mok\x1b[0m\r10%\r100% done"] * 12
        lines.extend(["", "", "", "", "tail line " + ("x" * 600)])
        raw = "\n".join(lines)
        out = context_compress.compress_text(raw, "lossless")
        self.assertNotIn("\x1b", out)
        self.assertNotIn("10%", out)
        self.assertIn("100% done", out)
        self.assertIn("[... repeated 11 more times]", out)
        self.assertNotIn("\n\n\n", out)
        self.assertLess(len(out), len(raw))

        # Uniform JSON array -> TSV compaction
        items = [{"id": i, "name": f"pkg_{i}", "status": "installed", "arch": "x86_64"} for i in range(25)]
        raw_json = json.dumps(items, indent=2)
        out_json = context_compress.compress_text(raw_json, "lossless")
        self.assertTrue(out_json.startswith("[25 items: id\tname\tstatus\tarch]\n"), out_json[:120])
        self.assertLess(len(out_json), len(raw_json) // 2)

        # Nested JSON -> minification
        nested = json.dumps({"records": [{"k": i, "tags": ["a", "b", "c"]} for i in range(25)]}, indent=4)
        out_nested = context_compress.compress_text(nested, "lossless")
        self.assertNotIn("\n", out_nested)
        self.assertLess(len(out_nested), len(nested))

        # Inflation guard keeps short or non-compressible text verbatim
        short = "hello world " * 45
        self.assertEqual(context_compress.compress_text(short, "lossless"), short)

    def test_search_does_not_materialize_omitted_payloads(self):
        raw = "\n".join(
            [f"p{p}.txt:{i}:row {p}/{i}" for p in range(45) for i in range(30)]
            + [f"trailing {i}" for i in range(8)]
        )
        original = context_compress._SEARCH_LINE_RE
        payloads = []

        class Match:
            def __init__(self, match):
                self.match = match

            def group(self, *indices):
                if 3 in indices:
                    payloads.append(self.match.group(3))
                return self.match.group(*indices)

        def match(line):
            got = original.match(line)
            return Match(got) if got else None

        with mock.patch.object(context_compress, "_SEARCH_LINE_RE") as matcher:
            matcher.match.side_effect = match
            out = context_compress._compress_search(raw.splitlines())
        expected = []
        for p in range(40):
            expected.extend([f"## p{p}.txt", *(f"{i}:row {p}/{i}" for i in range(15)),
                             f"[... 15 more matches in p{p}.txt]"])
        expected.extend(["[... 5 more files omitted (context_compress BETA)]",
                         *(f"trailing {i}" for i in range(5))])
        self.assertEqual(out, "\n".join(expected))
        self.assertEqual(len(payloads), 40 * 15)

    def test_lossy_stages_split_line_data_once(self):
        class Counted(str):
            splits = 0

            def splitlines(self):
                self.splits += 1
                return super().splitlines()

        for text in (_make_build_log(350), _make_git_diff(350)):
            counted = Counted(text)
            with mock.patch.object(context_compress, "_lossless", return_value=counted):
                context_compress.compress_text(text + "different cache key", "tool", "r40-test")
            self.assertEqual(counted.splits, 1)

    def test_positional_pairs_skip_unusable_assistant_calls(self):
        class Shape(dict):
            reads = 0

            def get(self, key, default=None):
                if key == "function":
                    self.reads += 1
                return super().get(key, default)

        calls = [Shape(function={"name": f"f{i}"}) for i in range(20)]
        assistants = [{"role": "assistant", "tool_calls": calls[:10]},
                      {"role": "assistant", "tool_calls": calls[10:]}]
        one = {"role": "tool", "content": "output"}
        self.assertEqual(context_compress._resolve_tool_names(assistants + [one]), [None] * 3)
        # Declaration IDs are still read globally, but none of these have
        # IDs and this run cannot pair positionally. Do not read schemas.
        self.assertEqual(sum(call.reads for call in calls), 0)
        expected = [None, None] + [f"f{i}" for i in range(20)]
        self.assertEqual(context_compress._resolve_tool_names(assistants + [one] * 20), expected)

    def test_named_short_tool_results_skip_history_resolution(self):
        messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "read"}}]}] * 100
        messages += [{"role": "tool", "name": "read", "content": "short"}]
        with mock.patch.object(context_compress, "_resolve_tool_names",
                               wraps=context_compress._resolve_tool_names) as resolve:
            out, stats = context_compress.compress_messages(messages, {"mode": "tool"})
        self.assertEqual(out, messages)
        self.assertEqual(stats, {"applied": True, "compressed": 0, "chars_before": 0, "chars_after": 0})
        resolve.assert_not_called()

    def test_tool_mode_transforms_and_error_protection(self):
        # Build log preserves head, tail, and middle error + context
        log = _make_build_log(160, error_line=80)
        comp_log = context_compress.compress_text(log, "tool", "bash")
        self.assertIn("error[E0425]: cannot find value", comp_log)
        self.assertIn("lines omitted (context_compress BETA)", comp_log)
        self.assertIn("[1/160]", comp_log)
        self.assertIn("[160/160]", comp_log)
        self.assertLess(len(comp_log), len(log))

        # Short error outputs (<= 12000 chars), including mainplane non-zero exit lines, stay verbatim
        short_err_big = "error: failed step\n" + "\n".join(
            f"[{i}/170] Compiling very_long_filename_module_{i:03d}.cpp" for i in range(170)
        )
        self.assertGreater(len(short_err_big), 4000)
        self.assertLessEqual(len(short_err_big), 12000)
        self.assertEqual(context_compress.compress_text(short_err_big, "tool", "bash"), short_err_big)

        exit_err = "exit 2\n" + "\n".join(
            f"[{i}/120] Compiling mainplane_worker_module_{i:03d}.cpp" for i in range(120)
        )
        self.assertGreater(len(exit_err), 4000)
        self.assertLessEqual(len(exit_err), 12000)
        self.assertEqual(context_compress.compress_text(exit_err, "tool", "run"), exit_err)

        # Git diff trimming
        diff = _make_git_diff(140)
        comp_diff = context_compress.compress_text(diff, "tool", "git")
        self.assertIn("diff --git a/src/example.py b/src/example.py", comp_diff)
        self.assertIn("diff lines omitted (+140/-140) (context_compress BETA)", comp_diff)
        self.assertLess(len(comp_diff), len(diff))

        # Grep grouping
        grep_lines = [f"src/mod_{i // 20}.py:{i + 1}:matched_symbol_usage_line_{i} = True" for i in range(80)]
        grep_raw = "\n".join(grep_lines)
        comp_grep = context_compress.compress_text(grep_raw, "tool", "ripgrep")
        self.assertIn("## src/mod_0.py", comp_grep)
        self.assertIn("more matches in src/mod_0.py", comp_grep)
        self.assertLess(len(comp_grep), len(grep_raw))

        # HTML text extraction
        html = (
            "<!DOCTYPE html><html><head><style>.x{color:red}</style>"
            "<script>var huge='" + ("a" * 4500) + "';</script></head>"
            "<body><h1>Documentation</h1><p>Useful paragraph " + ("word " * 120) + "</p></body></html>"
        )
        comp_html = context_compress.compress_text(html, "tool", "fetch")
        self.assertTrue(comp_html.startswith("[HTML text extracted (context_compress BETA)]\n"))
        self.assertIn("Documentation", comp_html)
        self.assertNotIn("color:red", comp_html)
        self.assertNotIn("var huge", comp_html)
        self.assertLess(len(comp_html), len(html))

        # Long plain text fallback
        plain = "\n".join(
            f"Paragraph {i}: ordinary narrative line without special format markers." for i in range(220)
        )
        comp_plain = context_compress.compress_text(plain, "tool", "fetch")
        self.assertIn("chars omitted (context_compress BETA)", comp_plain)
        self.assertLess(len(comp_plain), len(plain))

    def test_excluded_tools_untouched_in_both_modes(self):
        payload = "\n".join(f"\x1b[31m{i}: same line\x1b[0m" for i in range(80))
        excluded = (
            "Read", "read_file", "Edit", "Write", "patch", "apply_patch", "multiedit",
            "skill", "artifact_read", "read_mcp_resource", "lsp", "todowrite",
            "board", "team", "copy", "session.read", "mcp__fs__read_file", "worker__patch",
        )
        for tool in excluded:
            for mode in ("lossless", "tool"):
                self.assertEqual(context_compress.compress_text(payload, mode, tool), payload, tool)

    def test_prefix_stability_across_turns_and_fail_open(self):
        log1 = _make_build_log(160, error_line=80)
        log2 = _make_build_log(140, error_line=70)
        turn2 = [
            {"role": "user", "content": "build"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"_call_id": "c1", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log1, "_call_id": "c1"},
        ]
        turn3 = turn2 + [
            {"role": "assistant", "content": "next", "tool_calls": [
                {"_call_id": "c2", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log2, "_call_id": "c2"},
        ]
        out2, st2 = context_compress.compress_messages(turn2, {"mode": "tool"})
        out3, st3 = context_compress.compress_messages(turn3, {"mode": "tool"})
        self.assertEqual(out2[2]["content"], out3[2]["content"])
        self.assertGreater(st2["chars_before"] - st2["chars_after"], 0)
        self.assertEqual(st3["compressed"], 2)
        # Original dicts were not mutated
        self.assertEqual(turn2[2]["content"], log1)

        # Prompt tokens share exact prefix between turn2 and turn3
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        tok = ByteTokenizer()
        ids2 = tok.encode(tpl.render(out2, add_generation_prompt=False))
        ids3 = tok.encode(tpl.render(out3, add_generation_prompt=False))
        self.assertEqual(ids3[:len(ids2)], ids2)

        # Fail-open on internal exception
        with mock.patch.object(context_compress, "compress_text", side_effect=RuntimeError("boom")):
            bad_out, bad_st = context_compress.compress_messages(turn2, {"mode": "tool"})
        self.assertIs(bad_out, turn2)
        self.assertTrue(bad_st.get("error"))

    def test_auto_monotonic_watermark_preserves_prefix_across_turns(self):
        tok = ByteTokenizer()

        def count_fn(s: str) -> int:
            return len(tok.encode(s))

        log1 = _make_build_log(80, error_line=40)    # ~4.8k bytes (< 75% of 8000 = 6000)
        log2 = _make_build_log(120, error_line=60)   # crosses 6000 watermark
        log3 = _make_build_log(120, error_line=55)   # subsequent turn past watermark

        turn1 = [
            {"role": "user", "content": "step 1"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"_call_id": "c1", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log1, "_call_id": "c1"},
        ]
        out1, st1 = context_compress.compress_messages(
            turn1, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        self.assertEqual(st1["compressed"], 0)
        self.assertEqual(out1[2]["content"], log1)

        turn2 = turn1 + [
            {"role": "assistant", "content": "step 2", "tool_calls": [
                {"_call_id": "c2", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log2, "_call_id": "c2"},
        ]
        out2, st2 = context_compress.compress_messages(
            turn2, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        # Early turn (0..75%) stays verbatim; turn crossing 75% is compressed with "tool"
        self.assertEqual(out2[2]["content"], log1)
        self.assertIn("lines omitted (context_compress BETA)", out2[4]["content"])
        self.assertEqual(st2["compressed"], 1)

        turn3 = turn2 + [
            {"role": "assistant", "content": "step 3", "tool_calls": [
                {"_call_id": "c3", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log3, "_call_id": "c3"},
        ]
        out3, st3 = context_compress.compress_messages(
            turn3, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        self.assertEqual(st3["compressed"], 2)
        self.assertEqual(out3[:len(out2)], out2)

        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        ids1 = tok.encode(tpl.render(out1, add_generation_prompt=False))
        ids2 = tok.encode(tpl.render(out2, add_generation_prompt=False))
        ids3 = tok.encode(tpl.render(out3, add_generation_prompt=False))
        self.assertEqual(ids2[:len(ids1)], ids1)
        self.assertEqual(ids3[:len(ids2)], ids2)

    def test_default_off_opt_in_and_invalid_cfg_safe(self):
        log = _make_build_log(160, error_line=80)
        msgs = [
            {"role": "user", "content": "build"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"_call_id": "c1", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log, "_call_id": "c1"},
        ]
        for cfg in (None, "off", {"mode": "off"}, {"mode": "unknown"}):
            out, st = context_compress.compress_messages(msgs, cfg, max_context=4096)
            self.assertIs(out, msgs)
            self.assertFalse(st["applied"])
            self.assertEqual(st["compressed"], 0)

        # Auto mode with max_context <= 0 is a safe no-op
        out_zero, st_zero = context_compress.compress_messages(msgs, {"mode": "auto"}, max_context=0)
        self.assertIs(out_zero, msgs)
        self.assertTrue(st_zero["applied"])
        self.assertEqual(st_zero["compressed"], 0)
        self.assertEqual(st_zero["watermark_index"], len(msgs))

    def test_auto_default_estimator_multipart_and_positional_exclusion(self):
        log1 = _make_build_log(80, error_line=40)
        log2 = _make_build_log(120, error_line=60)
        # Positional tool resolution (without _call_id) + multipart list content
        msgs = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "bash", "arguments": "{}"}},
            ]},
            {"role": "tool", "content": log1},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "bash", "arguments": "{}"}},
                {"function": {"name": "read_file", "arguments": "{}"}},
            ]},
            {"role": "tool", "content": [
                {"type": "text", "text": log2},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]},
            {"role": "tool", "content": log2},
        ]
        # Default UTF-8 byte/3 estimator: log1 is ~1600 tokens (< 75% of 3000 = 2250), log2 pushes past 2250
        out, st = context_compress.compress_messages(msgs, {"mode": "auto"}, max_context=3000)
        self.assertTrue(st["applied"])
        self.assertEqual(out[2]["content"], log1)
        self.assertIn("lines omitted (context_compress BETA)", out[4]["content"][0]["text"])
        self.assertEqual(out[4]["content"][1], msgs[4]["content"][1])
        # Excluded tool (read_file) past watermark stays untouched
        self.assertEqual(out[5]["content"], log2)
        self.assertEqual(st["compressed"], 1)

    def test_no_forbidden_flags_referenced(self):
        src = Path(context_compress.__file__).read_text(encoding="utf-8")
        for forbidden in ("STRATA_HC_Q8", "STRATA_KV_FP8", "STRATA_DRIVE_TEMP"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main()

class CommonCompressionStorageTests(unittest.TestCase):
    def test_shared_nonexcluded_transform_and_unicode_budget(self):
        from collections import OrderedDict
        c = context_compress
        content = "🙂abc" * 384
        with mock.patch.object(c, "_CACHE", OrderedDict()), mock.patch.object(c, "_CACHE_BYTES", 0), \
             mock.patch.object(c, "_CACHE_MAX_BYTES", 8 * sys.getsizeof(content)), \
             mock.patch.object(c, "_lossless", wraps=c._lossless) as transform:
            self.assertEqual(c.compress_text(content, c.LOSSLESS, "shell1"), content)
            self.assertEqual(c.compress_text(content, c.LOSSLESS, "shell2"), content)
            self.assertEqual(c.compress_text(content, c.LOSSLESS, "read_file"), content)
            self.assertEqual(transform.call_count, 1)
            for i in range(24):
                c.compress_text(content + str(i), c.LOSSLESS, "x")
            self.assertEqual(c._CACHE_BYTES, sum(v[1] for v in c._CACHE.values()))
            self.assertLessEqual(c._CACHE_BYTES, c._CACHE_MAX_BYTES)
            self.assertLess(len(c._CACHE), 10)
            c.compress_text(content * 32, c.LOSSLESS, "x")
            self.assertNotIn((c.LOSSLESS, content * 32), c._CACHE)

    def test_sparse_log_ranges_match_line_mask(self):
        import random
        rng = random.Random(101)
        for n in (60, 61, 79, 128, 256):
            for _ in range(32):
                lines = ["error: x" if rng.random() < 0.07 else "info ok" for _ in range(n)]
                keep = [i < 25 or i >= n - 35 or "error: x" in lines[max(0, i-3):i+4] for i in range(n)]
                out, i = [], 0
                while i < n:
                    j = i + 1
                    while j < n and keep[j] == keep[i]:
                        j += 1
                    if keep[i] or j - i < 5:
                        out.extend(lines[i:j])
                    else:
                        out.append(f"[... {j-i} lines omitted (context_compress BETA)]")
                    i = j
                self.assertEqual(context_compress._compress_log(lines), "\n".join(out))

    def test_no_copy_when_nothing_changes_and_no_mutation_on_change(self):
        c = context_compress
        unchanged_parts = [{"type": "image"}, {"type": "text", "text": "small"}]
        u = {"role": "tool", "content": unchanged_parts}
        context = [u] * 100
        self.assertIs(c.compress_messages(context, {"mode": c.LOSSLESS})[0], context)
        long_part = {"type": "text", "text": ("repeat this sentence\n" * 240)}
        context.append({"role": "tool", "content": [unchanged_parts[0], long_part]})
        out, stats = c.compress_messages(context, {"mode": c.LOSSLESS})
        self.assertEqual(stats["compressed"], 1)
        self.assertIs(out[0], u)
        self.assertIs(out[-1]["content"][0], unchanged_parts[0])
        self.assertIs(context[-1]["content"][1], long_part)
        self.assertNotEqual(out[-1]["content"][1]["text"], long_part["text"])
