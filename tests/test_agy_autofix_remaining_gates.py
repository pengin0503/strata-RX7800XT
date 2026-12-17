"""Tests for agy autonomous real-hardware and upstream-CI autofix skill & runner."""

from __future__ import annotations

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import agy_autofix_remaining_gates as runner  # noqa: E402


def test_real_hw_autofix_skill_covers_all_remaining_gates() -> None:
    skill = REPO_ROOT / ".agents" / "skills" / "rx7800xt-real-hw-autofix" / "SKILL.md"
    assert skill.is_file()
    text = skill.read_text(encoding="utf-8")
    assert "sync_lgplv3_licenses.py" in text
    assert "ComposerControls.tsx" in text
    assert "terminal/tools/" in text
    assert "cmake --preset cpu" in text
    assert "BENCH-XESTRATA-MIX-S-AB.sh" in text


def test_runner_reports_all_four_gates_cleanly() -> None:
    report = runner.run_all_checks(REPO_ROOT)
    assert report["repo"] == "pengin0503/strata-RX7800XT"
    gate_names = [g["gate"] for g in report["gates"]]
    assert gate_names == [
        "lgplv3_licenses",
        "composer_ring_wiring",
        "upstream_ci_local",
        "mix_s_ab_readiness",
    ]
    for gate in report["gates"]:
        assert gate["autofix_cmd"]


def test_agy_rules_frontmatter_globs_are_strings_not_yaml_sequences() -> None:
    rules_dir = REPO_ROOT / ".agents" / "rules"
    for rule_file in sorted(rules_dir.glob("*.md")):
        lines = rule_file.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        for idx, line in enumerate(lines[1:], start=2):
            if line.strip() == "---":
                break
            if line.lstrip().startswith("globs:"):
                val = line.split(":", 1)[1].strip()
                assert not val.startswith("["), f"{rule_file.name}:{idx} globs must be a string, not a YAML sequence"
                assert val != "", f"{rule_file.name}:{idx} globs must be an inline string, not a multiline YAML sequence"


class TestAgyAutofixRemainingGates(unittest.TestCase):
    def test_real_hw_autofix_skill_covers_all_remaining_gates(self) -> None:
        test_real_hw_autofix_skill_covers_all_remaining_gates()

    def test_runner_reports_all_four_gates_cleanly(self) -> None:
        test_runner_reports_all_four_gates_cleanly()

    def test_agy_rules_frontmatter_globs_are_strings_not_yaml_sequences(self) -> None:
        test_agy_rules_frontmatter_globs_are_strings_not_yaml_sequences()


if __name__ == "__main__":
    unittest.main()
