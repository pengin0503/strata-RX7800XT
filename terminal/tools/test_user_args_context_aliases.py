"""D2 (v0.2.45/46 managed run config): context-length aliases resolve by option, never as duplicate flags.

`strata_control/user_args.py` is loaded on its own so this targeted test needs no third-party packages
(the full `tools.test_user_args` suite imports setup.py / jinja2).
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "strata_control" / "user_args.py"
spec = importlib.util.spec_from_file_location("strata_control_user_args", MODULE)
user_args = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(user_args)

CONTEXT_FLAGS = {"--max-context", "--max-ctx", "--ctx", "--context"}


class ContextAliases(unittest.TestCase):
    def test_merge_replaces_generated_alias_with_the_persons_spelling(self):
        self.assertEqual(user_args.merge(["--max-context", "32768", "--kv", "int8"], ["--max-ctx", "65536"]),
                         ["--kv", "int8", "--max-ctx", "65536"])
        self.assertEqual(user_args.merge(["--max-context", "32768", "--ctx", "65536"], []), ["--max-context", "32768"])
        self.assertEqual(len([a for a in user_args.merge(["--max-context", "32768"], ["--context", "8192"])
                              if a in CONTEXT_FLAGS]), 1)

    def test_capture_collapses_conflicting_aliases_and_honours_removal(self):
        hand = user_args.capture({"args": ["--max-context", "32768", "--max-ctx", "65536"],
                                  "args_written": ["--max-context", "32768"],
                                  "user_args": ["--max-ctx", "65536", "--ctx", "8192"]})
        self.assertEqual(hand, ["--max-ctx", "65536"])
        gone = user_args.capture({"args": ["--kv", "int8"],
                                  "args_written": ["--max-ctx", "32768", "--kv", "int8"],
                                  "user_args": ["--max-ctx", "65536"]})
        self.assertEqual(gone, [])

    def test_set_flag_and_apply_clear_other_aliases(self):
        self.assertEqual(user_args.set_flag(["--max-ctx", "65536", "--spec", "4"], "--max-context", "32768"),
                         ["--spec", "4", "--max-context", "32768"])
        self.assertEqual(user_args.set_flag(["--max-ctx", "65536", "--spec", "4"], "--max-context", None),
                         ["--spec", "4"])
        cfg = {"args": ["--max-context", "32768", "--spec", "4"], "user_args": ["--ctx", "8192"]}
        self.assertEqual(user_args.apply(cfg), ["--ctx"])
        self.assertEqual(cfg["args"], ["--spec", "4", "--ctx", "8192"])

    def test_non_context_flags_are_unchanged(self):
        self.assertEqual(user_args.merge(["--a", "1", "--b", "2", "--a", "3"], ["--a", "9", "--z"]),
                         ["--b", "2", "--a", "9", "--z"])
        self.assertEqual(user_args.capture({"args": ["--max-context", "32768", "--vram-reserve-mib", "0"],
                                           "args_written": ["--max-context", "32768", "--vram-reserve-mib", "700"]}),
                         ["--vram-reserve-mib", "0"])


if __name__ == "__main__":
    unittest.main()
