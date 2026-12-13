#!/usr/bin/env python3
"""Unit tests for Windows 11 Track 1-4 PowerShell parity wrappers."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRACK1_PS1 = TOOLS_DIR / "TRACK1-CUMULATIVE-KLD-WIN11.ps1"
GATE_PS1 = TOOLS_DIR / "RUN-TRACK1-4-GATE-WIN11.ps1"

sys.path.insert(0, str(TOOLS_DIR))
import track1_ab_evaluator as evaluator  # noqa: E402

_PS_BLOCK_COMMENT_RE = re.compile(r"<#.*?#>", re.DOTALL)
_PS_HERE_STRING_RE = re.compile(r"@'\n.*?\n'@|@\"\n.*?\n\"@", re.DOTALL)


def _strip_ps1_comments_and_here_strings(text: str) -> str:
    cleaned = _PS_BLOCK_COMMENT_RE.sub("", text)
    cleaned = _PS_HERE_STRING_RE.sub("''", cleaned)
    lines: list[str] = []
    for line in cleaned.splitlines():
        in_s = False
        in_d = False
        cut = len(line)
        for pos, ch in enumerate(line):
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif ch == "#" and not in_s and not in_d:
                cut = pos
                break
        lines.append(line[:cut])
    return "\n".join(lines)


def _check_balanced_delimiters(code: str) -> tuple[bool, str]:
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[str] = []
    in_s = False
    in_d = False
    escape = False

    for ch in code:
        if escape:
            escape = False
            continue
        if in_d and ch == "`":
            escape = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            continue
        if in_s or in_d:
            continue
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return False, f"Unmatched closing '{ch}'"
            stack.pop()
    if stack:
        return False, f"Unclosed delimiters: {stack}"
    return True, "ok"


class TestWin11Track14Wrappers(unittest.TestCase):
    def test_scripts_exist_and_basic_ps_structure(self) -> None:
        for path in (TRACK1_PS1, GATE_PS1):
            with self.subTest(script=path.name):
                self.assertTrue(path.is_file(), f"Missing {path}")
                text = path.read_text(encoding="utf-8")
                self.assertIn("#Requires -Version 5.1", text)
                self.assertIn("[CmdletBinding()]", text)
                self.assertIn("Set-StrictMode -Version Latest", text)
                self.assertIn("$ErrorActionPreference = 'Stop'", text)
                self.assertRegex(text, r"\[switch\]\s*\$DryRun\b")
                self.assertRegex(text, r"\btry\s*\{")
                self.assertRegex(text, r"\bfinally\s*\{")

                stripped = _strip_ps1_comments_and_here_strings(text)
                balanced, msg = _check_balanced_delimiters(stripped)
                self.assertTrue(balanced, f"{path.name} delimiter check failed: {msg}")

    def test_strict_invariants_enforced_in_both_wrappers(self) -> None:
        forbidden_hw_queues = re.compile(
            r"""(?i)\$env:GPU_MAX_HW_QUEUES\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""
        )
        forbidden_hc_q8 = re.compile(
            r"""(?i)(?:\$env:STRATA_HC_Q8|["']STRATA_HC_Q8["'])\s*=\s*["']?1["']?(?!\d)"""
        )
        forbidden_kv_fp8 = re.compile(
            r"""(?i)(?:\$env:STRATA_KV_FP8|["']STRATA_KV_FP8["'])\s*=\s*["']?1["']?(?!\d)"""
        )
        forbidden_hip_graph = re.compile(
            r"""(?i)(?:\$env:STRATA_HIP_GRAPH|["']STRATA_HIP_GRAPH["'])\s*=\s*["']?1["']?(?!\d)"""
        )
        forbidden_p0 = re.compile(
            r"""(?i)(?:\$env:|["'])(?:STRATA_HIP_VMM|STRATA_VERIFY_ASYNC_LAUNCH|STRATA_RDNA23_NO_PLE_MMAP)["']?\s*=\s*["']?1["']?(?!\d)"""
        )

        for path in (TRACK1_PS1, GATE_PS1):
            with self.subTest(script=path.name):
                text = path.read_text(encoding="utf-8")
                code = _strip_ps1_comments_and_here_strings(text)

                self.assertRegex(code, r"Remove-Item\s+Env:GPU_MAX_HW_QUEUES")
                self.assertRegex(code, r"Remove-Item\s+Env:STRATA_DRIVE_TEMP")
                self.assertRegex(code, r"\$env:STRATA_HC_Q8\s*=\s*'0'")
                self.assertRegex(code, r"\$env:STRATA_KV_FP8\s*=\s*'0'")
                self.assertRegex(code, r"\$env:STRATA_HIP_GRAPH\s*=\s*'0'")
                self.assertRegex(code, r"\$env:STRATA_HIP_SAFE_CAP_MIB\s*=\s*'14848'")
                self.assertRegex(code, r"\$env:STRATA_WDDM_MARGIN_MIB\s*=\s*'1024'")
                self.assertRegex(code, r"\$env:STRATA_ARENA_RAM_FALLBACK\s*=\s*'0'")
                self.assertRegex(code, r"\$env:STRATA_PLE_AUTO_RAM\s*=\s*'0'")

                # Default-OFF opt-in clearing before and in finally
                self.assertIn("$optInVars", code)
                self.assertGreaterEqual(
                    len(re.findall(r'Remove-Item\s+"Env:\$v"', code)),
                    2,
                    f"{path.name} must clear opt-in vars both before and in finally",
                )

                # 1050 mV untouched & no forbidden overrides
                self.assertIn("1050 mV", text)
                self.assertIsNone(forbidden_hw_queues.search(code))
                self.assertIsNone(forbidden_hc_q8.search(code))
                self.assertIsNone(forbidden_kv_fp8.search(code))
                self.assertIsNone(forbidden_hip_graph.search(code))
                self.assertIsNone(forbidden_p0.search(code))
                self.assertNotRegex(code, r"Set-Content[^\n]*pp_od_clk_voltage")
                self.assertNotRegex(code, r"Out-File[^\n]*pp_od_clk_voltage")

    def test_track1_win11_parity_arms_and_dry_run_payload(self) -> None:
        text = TRACK1_PS1.read_text(encoding="utf-8")
        for token in (
            "Invoke-Arm0Exact",
            "Invoke-Arm1CumulativeKld",
            "Invoke-Arm2Rdna3Dpp",
            "Invoke-Arm3ComputeRocm",
            "Invoke-Arm4Needle256k",
            "track1_ab_evaluator.py",
            "HSA_ENABLE_INTERRUPT",
            "HSA_ENABLE_SDMA",
            "262144",
            "q4_0",
        ):
            self.assertIn(token, text, f"Missing Track 1 parity token: {token}")

        # Extract embedded dry-run JSON here-string and validate via track1_ab_evaluator
        match = re.search(r"\$json\s*=\s*@'\n(.*?)\n'@", text, re.DOTALL)
        self.assertIsNotNone(match, "Missing embedded dry-run JSON payload")
        payload = json.loads(match.group(1))
        self.assertEqual(len(payload["arms"]), 5)
        for arm in payload["arms"]:
            res = evaluator.evaluate_record(arm)
            if arm.get("is_baseline_arm"):
                self.assertTrue(res["gates"]["hard_locks_ok"])
                self.assertTrue(res["gates"]["zero_ssd_ok"])
                self.assertTrue(res["gates"]["needle_256k_q4_0_ok"])
            else:
                self.assertEqual(res["verdict"], "ACCEPT", msg=f"Arm {arm['arm']} failed: {res}")

    def test_track1_4_gate_win11_parity_coverage(self) -> None:
        text = GATE_PS1.read_text(encoding="utf-8")
        for token in (
            "'all', 'track1', 'track2', 'track3', 'track4', 'hardware-free'",
            "TRACK1-CUMULATIVE-KLD-WIN11.ps1",
            "apply_track1_adversarial_hardening.py",
            "m9_ja_lora_6axis_eval.py",
            "bilingual_needle_512k_suite.py",
            "gfx1101_shape_lut_autotuner.py",
            "benchmark_record_ledger.py",
            "rocpd_compact_summarizer.py",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "$CpuCores",
            "$Priority",
            "$RunProfile",
        ):
            self.assertIn(token, text, f"Missing Track 1-4 gate token: {token}")

    def test_pwsh_syntax_and_dry_run_when_available(self) -> None:
        pwsh = shutil.which("pwsh") or shutil.which("powershell")
        if pwsh is None:
            self.skipTest("pwsh/powershell not available on this host")

        for path in (TRACK1_PS1, GATE_PS1):
            parse_cmd = (
                "$errs = $null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$null, [ref]$errs); "
                "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
            )
            res = subprocess.run(
                [pwsh, "-NoProfile", "-NonInteractive", "-Command", parse_cmd],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"pwsh AST parse failed for {path.name}: {res.stderr}")

        t1_res = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-File", str(TRACK1_PS1), "-DryRun"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(t1_res.returncode, 0, msg=t1_res.stderr)
        t1_json = json.loads(t1_res.stdout.strip())
        self.assertEqual(t1_json["verdict"], "ACCEPT")

        gate_res = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-File", str(GATE_PS1), "-DryRun"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(gate_res.returncode, 0, msg=gate_res.stderr)
        self.assertIn("[dry-run]", gate_res.stdout)


if __name__ == "__main__":
    unittest.main()
