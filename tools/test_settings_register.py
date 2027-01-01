"""The settings register must list exactly the STRATA_* settings the engine reads (tools/settings_register.py, terminal/data/settings-register.json).

Fails when
  * the engine reads a setting that is not in the register (add it: python tools/settings_register.py, then set its status);
  * the register lists a setting that no engine code reads, unless its status is "retired" and it names the version in "retired_in";
  * an entry has no status, an unknown status, or a retire-candidate / unsure entry without a note that cites its evidence.

Run:  python -m unittest tools.test_settings_register   (or pytest tools/test_settings_register.py)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402


def _register():
    return json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]


class SettingsRegister(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sr.engine_names()
        cls.entries = _register()
        cls.registered = {e["name"] for e in cls.entries}

    def test_engine_reads_nothing_unregistered(self):
        missing = sorted(self.engine - self.registered)
        self.assertEqual(missing, [], "the engine reads settings that are not in terminal/data/settings-register.json "
                                      "(run python tools/settings_register.py and give each a status): " + ", ".join(missing[:20]))

    def test_register_has_no_orphans(self):
        retired = {e["name"] for e in self.entries if e.get("status") == "retired" and e.get("retired_in")}
        orphans = sorted(self.registered - self.engine - retired)
        self.assertEqual(orphans, [], "listed in the register but read by no engine code (remove them, or mark them "
                                      "status=retired with retired_in=<version>): " + ", ".join(orphans[:20]))

    def test_names_are_unique_and_sorted(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(names, sorted(set(names)))

    def test_every_entry_has_a_valid_status(self):
        bad = [e["name"] for e in self.entries if e.get("status") not in sr.STATUSES]
        self.assertEqual(bad, [], "entries without a valid status: " + ", ".join(bad[:20]))

    def test_judgement_entries_cite_evidence(self):
        bad = [e["name"] for e in self.entries
               if e.get("status") in ("retire-candidate", "unsure", "rollback") and not str(e.get("note", "")).strip()]
        self.assertEqual(bad, [], "retire-candidate, unsure and rollback entries need a note with the evidence: " + ", ".join(bad[:20]))

    def test_retire_candidates_cite_a_file_and_line(self):
        import re
        bad = [e["name"] for e in self.entries
               if e.get("status") == "retire-candidate" and not re.search(r"[\w./\\-]+\.\w+:\d+", str(e.get("note", "")))]
        self.assertEqual(bad, [], "retire-candidate notes must cite file:line: " + ", ".join(bad[:20]))

    def test_retired_entries_name_a_version(self):
        bad = [e["name"] for e in self.entries if e.get("status") == "retired" and not e.get("retired_in")]
        self.assertEqual(bad, [], "retired entries need retired_in: " + ", ".join(bad))

    def test_migrated_handoff_citations_are_real_and_not_live_priorities(self):
        from functools import lru_cache
        @lru_cache(maxsize=None)
        def lines(rel):
            return (sr.ROOT / rel).read_text(encoding="utf-8").splitlines()
        for entry in self.entries:
            for mention in entry.get("doc_mentions", []):
                rel, line = mention.rsplit(":", 1)
                self.assertNotIn(rel, sr.HANDOFF_PAGES)
                if rel.startswith("docs/NEXT_ACTION_ARCHIVE_"):
                    source = lines(rel)
                    self.assertLessEqual(int(line), len(source))
                    self.assertIn(entry["name"], sr.NAME_RE.findall(source[int(line) - 1]))
        page = (sr.ROOT / sr.SETTINGS_PAGE).read_text(encoding="utf-8")
        for rel in sr.HANDOFF_PAGES:
            self.assertNotIn("(" + rel.split("/")[-1] + ")", page)

    def test_scan_sees_the_known_shapes(self):
        # guards the scanner itself: a plain getenv, a helper, and an off-switch
        self.assertIn("STRATA_HIPBLASLT_TUNING", self.engine)
        self.assertIn("STRATA_KVA", self.engine)
        self.assertGreater(len(self.engine), 900)

    def test_scan_sees_the_extended_shapes(self):
        # §A read shapes/directories recovered by the canonical scanner (engine helpers, macros, launcher reads).
        for name in ("STRATA_DBG_FEAT", "STRATA_PREFILL_GROUP_GATHER", "STRATA_KV_STAGE_OWN",
                     "STRATA_GDN_HEAD", "STRATA_PF_PEER_HOST", "STRATA_Q36_CKPT_N",
                     "STRATA_FUSE_CONVAB", "STRATA_ADAPT_MID", "STRATA_PREFILL_MMQ",
                     "STRATA_HY4_FLASH_ASYNC_MOE", "STRATA_DETERMINISTIC",
                     "STRATA_HY4_FLASH_PREFILL_LM_R", "STRATA_QI_GFX12_ATTN"):
            self.assertIn(name, self.engine, name)
        # a name with no read anywhere is still not seen as a read
        self.assertNotIn("STRATA_NO_SUCH_READ_SENTINEL_20261229", self.engine)
        self.assertEqual(self.engine, sr.engine_names())


class RegisterRefresh(unittest.TestCase):
    def test_documentation_prefers_live_reference_and_labels_history(self):
        row = {"doc_mentions": ["docs/history/past.md:10", "docs/KFD_RX7800XT.md:22",
                                "docs/NEXT_ACTION_ARCHIVE_2027_01_01.md:4"]}
        links = sr._doc_links(row, limit=2)
        self.assertTrue(links.startswith("[KFD_RX7800XT.md](KFD_RX7800XT.md)"))
        self.assertIn("historical", links)
        self.assertEqual(links.count("]("), 2)

    def test_walk_order_is_stable_regardless_of_filesystem_order(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def walk(_):
                dirs = ["y", "b"]
                yield root / "docs", dirs, ["z.md", "a.md"]
                for d in dirs:
                    yield root / "docs" / d, [], ["z.md"]
            with patch.object(sr, "ROOT", root), patch.object(sr.os, "walk", walk):
                self.assertEqual([sr._rel(p) for p in sr._files(("docs",), (".md",))],
                                 ["docs/a.md", "docs/z.md", "docs/b/z.md", "docs/y/z.md"])

    def test_scan_launch_reads_current_terminal_subdirectories(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = ["terminal/strata_control/example.py", "terminal/strata_cli/example.py",
                     "terminal/serve/example.py"]
            for rel in paths:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('env["STRATA_FIXTURE_SETTING"] = "1"\n')
            with patch.object(sr, "ROOT", root):
                sets, _, names = sr.scan_launch({"STRATA_FIXTURE_SETTING"})
            self.assertEqual(names["STRATA_FIXTURE_SETTING"], set(paths))
            self.assertEqual({x["file"] for x in sets["STRATA_FIXTURE_SETTING"]}, set(paths))

    def test_refresh_keeps_unclassified_orphan_evidence_for_review(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "engine/src/current.cpp"
            source.parent.mkdir(parents=True)
            source.write_text('bool current() { return flag_default_off("STRATA_FIXTURE_CURRENT"); }\n')
            register = root / "terminal/data/settings-register.json"
            register.parent.mkdir(parents=True)
            previous = {"name": "STRATA_FIXTURE_OLD", "status": "unsure", "note": "old evidence"}
            register.write_text(json.dumps({"settings": [previous]}))
            with patch.object(sr, "ROOT", root), patch.object(sr, "REGISTER", register):
                result = {e["name"]: e for e in sr.build(with_git=False)["settings"]}
            self.assertEqual(result["STRATA_FIXTURE_OLD"], previous)
            self.assertIn("STRATA_FIXTURE_CURRENT", result)


class ExtendedReadShapes(unittest.TestCase):
    """Positive and negative unit evidence for each extended scanner pattern (no file I/O)."""

    def extra(self, line):
        return [n for n, _fn, _col in sr.extra_engine_names(sr._mask_non_code(line))]

    def launcher(self, line):
        return sr.launcher_read_names(sr._mask_non_code(line))

    def test_flag_and_raw_helpers(self):
        self.assertEqual(self.extra('return flag_default_off("STRATA_DBG_SHAPE_OFF");'), ["STRATA_DBG_SHAPE_OFF"])
        self.assertEqual(self.extra('return env_cfg::flag_default_on("STRATA_DBG_SHAPE_ON");'), ["STRATA_DBG_SHAPE_ON"])
        self.assertEqual(self.extra('return raw("STRATA_DBG_SHAPE_RAW");'), ["STRATA_DBG_SHAPE_RAW"])
        self.assertEqual(self.extra('return env_cfg::is_set("STRATA_DBG_SHAPE_IS_SET");'), ["STRATA_DBG_SHAPE_IS_SET"])
        self.assertEqual(self.extra('v = set("STRATA_DBG_SHAPE_SET");'), ["STRATA_DBG_SHAPE_SET"])

    def test_fusion_flag_and_env_macros(self):
        self.assertEqual(self.extra('return strata::core::resolve_fusion_flag("STRATA_DBG_SHAPE_FUSE", true);'),
                         ["STRATA_DBG_SHAPE_FUSE"])
        self.assertEqual(self.extra('STRATA_ENV_RAW(shape_raw, "STRATA_DBG_SHAPE_RAW_MACRO")'),
                         ["STRATA_DBG_SHAPE_RAW_MACRO"])
        self.assertEqual(self.extra('STRATA_ENV_SET(shape_on, "STRATA_DBG_SHAPE_SET_MACRO")'),
                         ["STRATA_DBG_SHAPE_SET_MACRO"])
        self.assertEqual(self.extra('STRATA_ENV_EQ1(shape_eq1, "STRATA_DBG_SHAPE_EQ1_MACRO")'),
                         ["STRATA_DBG_SHAPE_EQ1_MACRO"])

    def test_cache_first_helpers(self):
        self.assertEqual(self.extra('return strata::src_common::env_flag_cached(c, "STRATA_DBG_SHAPE_CACHED", false);'),
                         ["STRATA_DBG_SHAPE_CACHED"])
        self.assertEqual(self.extra('return strata::src_common::env_present_cached(c, "STRATA_DBG_SHAPE_PRESENT");'),
                         ["STRATA_DBG_SHAPE_PRESENT"])
        self.assertEqual(self.extra('return c.get("STRATA_DBG_SHAPE_INT", 0);'), ["STRATA_DBG_SHAPE_INT"])
        self.assertEqual(self.extra('pf_env::cached_bool(c, "STRATA_DBG_SHAPE_PEER", true);'),
                         ["STRATA_DBG_SHAPE_PEER"])
        self.assertEqual(self.extra('q36_placement_env_flag(s_keep, "STRATA_DBG_SHAPE_Q36");'),
                         ["STRATA_DBG_SHAPE_Q36"])
        self.assertEqual(self.extra('pr18_env_flag_cached(cache, "STRATA_DBG_SHAPE_PR18");'),
                         ["STRATA_DBG_SHAPE_PR18"])
        self.assertEqual(self.extra('iq_cached_env_eq1(v2_cache, "STRATA_DBG_SHAPE_IQ");'),
                         ["STRATA_DBG_SHAPE_IQ"])
        self.assertEqual(self.extra('cached_env_tristate(cache, "STRATA_DBG_SHAPE_TRI");'),
                         ["STRATA_DBG_SHAPE_TRI"])
        self.assertEqual(self.extra('envn_cached(s_n, "STRATA_DBG_SHAPE_N", 4096);'),
                         ["STRATA_DBG_SHAPE_N"])

    def test_launcher_read_shapes(self):
        self.assertEqual(self.launcher('default("STRATA_DBG_SHAPE_DEFAULT", True)'), ["STRATA_DBG_SHAPE_DEFAULT"])
        self.assertEqual(self.launcher('on("STRATA_DBG_SHAPE_ON")'), ["STRATA_DBG_SHAPE_ON"])
        self.assertEqual(self.launcher('if str(s.extra.get("STRATA_DBG_SHAPE_EXTRA") or "") != "1":'),
                         ["STRATA_DBG_SHAPE_EXTRA"])
        self.assertEqual(self.launcher('superchunk = str(env.get("STRATA_DBG_SHAPE_ENV", "8192"))'),
                         ["STRATA_DBG_SHAPE_ENV"])
        self.assertEqual(self.launcher('"chunk": preview["env"].get("STRATA_DBG_SHAPE_PREVIEW", "512"),'),
                         ["STRATA_DBG_SHAPE_PREVIEW"])
        self.assertEqual(self.launcher('if "STRATA_DBG_SHAPE_IN" in s.extra or "STRATA_DBG_SHAPE_IN" in os.environ:'),
                         ["STRATA_DBG_SHAPE_IN", "STRATA_DBG_SHAPE_IN"])
        self.assertEqual(self.launcher('environment()["STRATA_DBG_SHAPE_SUB"]'), ["STRATA_DBG_SHAPE_SUB"])
        self.assertEqual(self.launcher('key = "STRATA_DBG_SHAPE_KEY"'), ["STRATA_DBG_SHAPE_KEY"])

    def test_name_list_lines(self):
        self.assertEqual(
            self.extra('for (const char* e : {"STRATA_DBG_SHAPE_LIST_A", "STRATA_DBG_SHAPE_LIST_B",'),
            ["STRATA_DBG_SHAPE_LIST_A", "STRATA_DBG_SHAPE_LIST_B"])
        self.assertEqual(
            self.extra('                          "STRATA_DBG_SHAPE_LIST_C", "STRATA_DBG_SHAPE_LIST_D"})'),
            ["STRATA_DBG_SHAPE_LIST_C", "STRATA_DBG_SHAPE_LIST_D"])
        self.assertEqual(
            self.launcher('    "STRATA_DBG_SHAPE_KEYS_A", "STRATA_DBG_SHAPE_KEYS_B",'),
            ["STRATA_DBG_SHAPE_KEYS_A", "STRATA_DBG_SHAPE_KEYS_B"])
        # a name literal inside prose or a call argument list is not a name-list read
        self.assertEqual(self.extra('printf("STRATA_DBG_SHAPE_PROSE %s", x);'), [])
        self.assertEqual(self.launcher('print("STRATA_DBG_SHAPE_PROSE", "STRATA_DBG_SHAPE_PROSE_B")'), [])

    def test_conditional_getenv_names_are_both_reads(self):
        code = 'const char* v = std::getenv(impl_->faulted ? "STRATA_PLE_REFAULT_HINT" : "STRATA_PLE_MMAP_MERGE");'
        self.assertEqual(self.extra(code), ["STRATA_PLE_REFAULT_HINT", "STRATA_PLE_MMAP_MERGE"])
        self.assertEqual(self.extra('// ' + code), [])
        self.assertEqual(self.extra('setenv(flag ? "STRATA_DBG_A" : "STRATA_DBG_B", "1", 1);'), [])

    def test_negative_cases_do_not_match(self):
        negatives = (
            '// return flag_default_off("STRATA_DBG_SHAPE_COMMENT");',
            '/* STRATA_ENV_SET(x, "STRATA_DBG_SHAPE_BLOCK") */',
            '# default("STRATA_DBG_SHAPE_HASH", True)',
            '# s.extra.get("STRATA_DBG_SHAPE_PYCOMMENT")',
            '/// documentation: on("STRATA_DBG_SHAPE_DOC")',
            'const char* s = "flag_default_off(\\"STRATA_DBG_SHAPE_STRING\\")";',
            "note = 'default(\"STRATA_DBG_SHAPE_PYSTR\", True)'",
            'setenv("STRATA_DBG_SHAPE_WRITE", "1", 1);',
            'puts("STRATA_DBG_SHAPE_PRINT");',
            'printf("use STRATA_DBG_SHAPE_PROSE=1\\n");',
            'env["STRATA_DBG_SHAPE_ASSIGN"] = "1"',
            'some_unrelated_fn("STRATA_DBG_SHAPE_OTHER", 1);',
        )
        for line in negatives:
            with self.subTest(line=line):
                self.assertEqual(self.extra(line), [], line)
                self.assertEqual(self.launcher(line), [], line)


if __name__ == "__main__":
    unittest.main()
