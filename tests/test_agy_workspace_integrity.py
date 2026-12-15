"""Hardware-free integrity tests for the Google Antigravity (`agy`) workspace contract.

Automatically discovered by `tools/ci_hardware_free_all.py` (stdlib only, no GPU/ROCm
required). Protects dual-OS invariants (Windows 11 WDDM vs. Ubuntu 24.04.5 LTS / ROCm
10.2 KFD), rule byte caps, all 14 skills' frontmatter, Wave 1-6 supporting tooling, and
local markdown links across core Antigravity docs so zero-history sessions can resume
RX 7800 XT (`gfx1101`) work cleanly.
"""

from __future__ import annotations

from pathlib import Path
import re
import unittest
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent

AGENTS_MD_MAX_BYTES = 6_000
RULE_MD_MAX_BYTES = 24_000
MIN_SKILL_DESCRIPTION_LEN = 20

REQUIRED_RULES = (
    ".agents/rules/dual-os-invariants.md",
    ".agents/rules/gfx1101-kernels.md",
)

REQUIRED_SKILLS = (
    "session-resume",
    "linux-build",
    "linux-bench",
    "linux-profile",
    "linux-igpu-headless",
    "linux-power-cost",
    "linux-longctx",
    "linux-bottleneck-hunt",
    "linux-day1-pipeline",
    "zero-config-autotune",
    "dead-end-audit",
    "log-result",
    "rx7800xt-real-hw-autofix",
)

SUPPORTING_FILES = (
    "tools/agy_context_pack.py",
    "tools/SETUP-AGY-LINUX.sh",
    "tools/DETECT-GFX1101-HEADLESS-LINUX.sh",
    "tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh",
    "tools/ROCM-HIPGRAPH-AB-LINUX.sh",
    "tools/agy_session_logger.py",
    "tools/agy_dead_end_checker.py",
    "tools/rocm_verify_window_profiler.py",
    "tools/rocm_power_thermal_cost.py",
    "tools/linux_vs_win11_ab_reporter.py",
    "tools/LINUX-DAY1-FULL-SUITE.sh",
    "tools/LINUX-LONGCTX-NEEDLE-BENCH.sh",
    "tools/agy_kld_regression_guard.py",
    "tools/ROCM-ENV-DOCTOR-LINUX.sh",
    "tools/agy_pr24_readiness_report.py",
    "tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh",
    "tools/BENCH-MULTITURN-20T-LINUX.sh",
    "tools/ZERO-SPILL-AUDIT-LINUX.sh",
    "tools/TUNE-HIPBLASLT-SAFE-LINUX.sh",
    "tools/agy_bottleneck_hunter.py",
    "tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh",
    "tools/agy_priority_pipeline_runner.py",
    "tools/LINUX-QUICKSTART-CLONE-AND-RUN.sh",
    "tools/BUILD-STRATA-LINUX-ROCM102.sh",
    "tools/CHECK-TELEMETRY-DEPS-LINUX.sh",
    "tools/strata_zero_config_autotuner.py",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
    "docs/RX7800XT_WAVE3_OPERATIONS_GUIDE.md",
    "docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md",
    "docs/WIN11_TO_LINUX_TOOL_MATRIX.md",
    "docs/RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md",
    "docs/STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md",
)

AGY_LINK_CHECK_DOCS = (
    "AGENTS.md",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
    "docs/RX7800XT_WAVE3_OPERATIONS_GUIDE.md",
    "docs/ASUS_B650_TUF_IGPU_HEADLESS_BIOS_GUIDE.md",
    "docs/WIN11_TO_LINUX_TOOL_MATRIX.md",
    "docs/RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md",
    "docs/STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md",
)

FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
EXTERNAL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
PROHIBITION_LINE_RE = re.compile(
    r"\b(?:never|do\s+not|don't|forbid(?:den)?|must\s+not|not\s+use|avoid|prohibited|wrong)\b",
    re.IGNORECASE,
)


def _read_utf8_bytes_and_text(path: Path) -> tuple[bytes, str]:
    raw = path.read_bytes()
    return raw, raw.decode("utf-8")


def _parse_frontmatter(text: str) -> str | None:
    match = FRONTMATTER_RE.match(text)
    return match.group(1) if match else None


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1].strip()
    return value


def _extract_yaml_scalar(frontmatter: str, key: str) -> str | None:
    lines = frontmatter.splitlines()
    key_re = re.compile(rf"^{re.escape(key)}\s*:\s*(.*)$")
    for idx, line in enumerate(lines):
        match = key_re.match(line)
        if not match:
            continue
        raw_val = match.group(1).strip()
        block_indicator = raw_val in ("", ">", ">-", ">+", "|", "|-", "|+")
        collected: list[str] = []
        if not block_indicator:
            collected.append(raw_val)
        for cont in lines[idx + 1 :]:
            if cont.strip() == "":
                if block_indicator and collected:
                    collected.append("")
                continue
            if cont[0] in (" ", "\t"):
                collected.append(cont.strip())
            else:
                break
        return _strip_quotes(" ".join(part for part in collected if part).strip())
    return None


def _has_active_env_assignment(text: str, env_var: str, value: str) -> list[str]:
    assign_re = re.compile(rf"(?:\$env:)?{re.escape(env_var)}\s*=\s*['\"]?{re.escape(value)}\b")
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if assign_re.search(line) and not PROHIBITION_LINE_RE.search(line):
            violations.append(f"line {lineno}: {line.strip()}")
    return violations


def _find_broken_local_markdown_links(doc_path: Path, text: str) -> list[str]:
    scrubbed = FENCED_CODE_RE.sub("", text)
    missing_targets: list[str] = []
    for raw_target in MARKDOWN_LINK_RE.findall(scrubbed):
        target = raw_target.strip()
        if not target or target.startswith("#"):
            continue
        target = target[1 : target.index(">")].strip() if (target.startswith("<") and ">" in target) else target.split()[0]
        if not target or target.startswith("#") or EXTERNAL_SCHEME_RE.match(target):
            continue
        target = target.split("#", 1)[0].split("?", 1)[0].strip()
        if not target:
            continue
        decoded = unquote(target)
        resolved = (REPO_ROOT / decoded.lstrip("/")).resolve() if decoded.startswith("/") else (doc_path.parent / decoded).resolve()
        if not resolved.is_relative_to(REPO_ROOT) or not resolved.exists():
            missing_targets.append(target)
    return missing_targets


class TestAgyWorkspaceIntegrity(unittest.TestCase):
    def test_agents_md_dual_os_and_size_budget(self) -> None:
        agents_md = REPO_ROOT / "AGENTS.md"
        self.assertTrue(agents_md.is_file())
        raw, text = _read_utf8_bytes_and_text(agents_md)
        self.assertLessEqual(len(raw), AGENTS_MD_MAX_BYTES, f"AGENTS.md is {len(raw)} bytes (> {AGENTS_MD_MAX_BYTES})")
        self.assertRegex(text, re.compile(r"windows\s*11|win11", re.IGNORECASE))
        self.assertIn("14848", text)
        self.assertRegex(text, re.compile(r"ubuntu\s*24\.04", re.IGNORECASE))
        self.assertRegex(text, re.compile(r"rocm\s*10\.2", re.IGNORECASE))
        self.assertTrue("15360" in text and "15872" in text)
        self.assertIn("amdrocm10.2-gfx1101", text)
        for ref in ("docs/NEXT_ACTION.md", "docs/RX7800XT_MEASURED_LEDGER.md", "tools/agy_context_pack.py"):
            self.assertIn(ref, text)

    def test_rules_directory_valid_and_within_byte_cap(self) -> None:
        for rel_path in REQUIRED_RULES:
            self.assertTrue((REPO_ROOT / rel_path).is_file(), f"Missing rule: {rel_path}")
        for rule_file in sorted((REPO_ROOT / ".agents" / "rules").glob("*.md")):
            raw, text = _read_utf8_bytes_and_text(rule_file)
            self.assertLess(len(raw), RULE_MD_MAX_BYTES)
            self.assertIsNotNone(_parse_frontmatter(text))

    def test_required_skills_exist_with_valid_frontmatter(self) -> None:
        skills_root = REPO_ROOT / ".agents" / "skills"
        for skill_name in REQUIRED_SKILLS:
            with self.subTest(skill=skill_name):
                skill_md = skills_root / skill_name / "SKILL.md"
                self.assertTrue(skill_md.is_file(), f"Missing skill: {skill_name}")
                _, text = _read_utf8_bytes_and_text(skill_md)
                fm = _parse_frontmatter(text)
                self.assertIsNotNone(fm)
                assert fm is not None
                self.assertEqual(_extract_yaml_scalar(fm, "name"), skill_name)
                desc = _extract_yaml_scalar(fm, "description")
                self.assertIsNotNone(desc)
                assert desc is not None
                self.assertGreaterEqual(len(desc), MIN_SKILL_DESCRIPTION_LEN)

    def test_strict_dual_os_vram_cap_separation(self) -> None:
        _, invariants_text = _read_utf8_bytes_and_text(REPO_ROOT / ".agents" / "rules" / "dual-os-invariants.md")
        for cap in ("14848", "15360", "15872"):
            self.assertIn(cap, invariants_text)
        # The Win11 live skill was retired. Check the remaining Windows
        # launcher rather than requiring the removed file on the Linux branch.
        _, win11_text = _read_utf8_bytes_and_text(REPO_ROOT / "tools" / "launch-strata-desktop-qwen4.bat")
        self.assertNotRegex(win11_text, re.compile(r'(?im)^\s*set\s+"?STRATA_HIP_SAFE_CAP_MIB=15872\b'))
        _, linux_text = _read_utf8_bytes_and_text(REPO_ROOT / ".agents" / "skills" / "linux-bench" / "SKILL.md")
        self.assertEqual(_has_active_env_assignment(linux_text, "STRATA_HIP_SAFE_CAP_MIB", "14848"), [])

    def test_supporting_tools_and_docs_exist(self) -> None:
        for rel_path in SUPPORTING_FILES:
            with self.subTest(path=rel_path):
                p = REPO_ROOT / rel_path
                self.assertTrue(p.is_file(), f"Missing: {rel_path}")
                self.assertGreater(p.stat().st_size, 0)

    def test_all_agy_docs_local_markdown_links_resolve(self) -> None:
        for rel_path in AGY_LINK_CHECK_DOCS:
            with self.subTest(doc=rel_path):
                p = REPO_ROOT / rel_path
                _, text = _read_utf8_bytes_and_text(p)
                self.assertEqual(_find_broken_local_markdown_links(p, text), [])


if __name__ == "__main__":
    unittest.main()
