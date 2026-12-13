#!/usr/bin/env python3
"""
rlvr_code_verifier.py — PR #17 Package J2: Safe Static & Test-Report RLVR Code Verifier
for Strata Desktop (Windows 11 + Linux, Python 3.11 stdlib-only).

Design & Safety:
  - Strictly opt-in, default OFF (`STRATA_LOCAL_RLHF_AUTOTEST="1"` or `--force-enable`).
    When disabled, returns `{enabled: False, verified: False, rlvr_score: None, delta_kld: 0.0}`.
  - Zero arbitrary code execution on the host OS: validates fenced code blocks safely via
    Python `ast.parse` (no exec/eval/subprocess) and static structural checks for C++/JS/TS,
    and ingests structured test-runner outputs (TAP / JUnit XML / exit-code JSON) produced
    by the user's own project test suite.
  - Integrates Strata's `shorter_better_sol_reward` (Dr. GRPO + ShorterBetter SOL + DAPO
    soft overlong penalty) with human A/B preference (hybrid RLVR + RLHF reward).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ENV_VAR_AUTOTEST = "STRATA_LOCAL_RLHF_AUTOTEST"
_MAX_XML_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap

_FENCED_BLOCK_RE = re.compile(
    r"```([a-zA-Z0-9_+#.-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)
_STUB_RE = re.compile(r"\b(TODO|FIXME|NotImplementedError|unimplemented!)\b", re.IGNORECASE)

_LANG_ALIASES: Dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "js": "javascript",
    "mjs": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "typescript": "typescript",
}


def is_autotest_enabled(force_enable: bool = False) -> bool:
    if force_enable:
        return True
    return os.environ.get(ENV_VAR_AUTOTEST, "") == "1"


def shorter_better_sol_reward(
    correct: bool,
    think_tokens: int = 256,
    sample_optimal_len: int = 512,
    max_len: int = 4096,
) -> float:
    tokens = max(0, int(think_tokens))
    opt_len = max(1, int(sample_optimal_len))
    max_l = max(1, int(max_len))
    base = 1.0 if correct else 0.0
    if not correct:
        overlong = max(
            0.0, (tokens - int(0.85 * max_l)) / max(1, int(0.15 * max_l))
        )
        return round(base - 0.5 * min(1.0, overlong), 6)
    excess = max(0, tokens - opt_len)
    sol_penalty = 0.25 * min(1.0, excess / opt_len)
    return round(max(0.2, base - sol_penalty), 6)


def extract_code_blocks(markdown_text: str) -> List[Tuple[str, str]]:
    blocks: List[Tuple[str, str]] = []
    for raw_lang, code in _FENCED_BLOCK_RE.findall(markdown_text or ""):
        norm = _LANG_ALIASES.get(raw_lang.strip().lower(), raw_lang.strip().lower())
        if norm in ("python", "cpp", "javascript", "typescript"):
            blocks.append((norm, code.strip()))
    return blocks


def _check_balanced_delimiters(code: str) -> Tuple[bool, str]:
    stack: List[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    in_quote: Optional[str] = None
    in_line_comment = False
    in_block_comment = False
    escaped = False
    n = len(code)
    i = 0
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
        elif ch in ("(", "{", "["):
            stack.append(ch)
        elif ch in (")", "}", "]"):
            if not stack or stack[-1] != pairs[ch]:
                return False, f"Unmatched closing '{ch}'"
            stack.pop()
        i += 1
    if in_block_comment:
        return False, "Unclosed block comment '/*'"
    if in_quote is not None:
        return False, f"Unclosed string literal {in_quote}"
    if stack:
        return False, f"Unclosed delimiter '{stack[-1]}'"
    return True, "balanced"


def parse_tap_report(tap_text: str) -> Dict[str, Any]:
    passed = 0
    failed = 0
    for line in (tap_text or "").splitlines():
        s = line.strip()
        if s == "ok" or s.startswith("ok "):
            passed += 1
        elif s == "not ok" or s.startswith("not ok "):
            failed += 1
    total = passed + failed
    return {
        "format": "tap",
        "total": total,
        "passed": passed,
        "failed": failed,
        "all_passed": total > 0 and failed == 0,
    }


def _safe_nonneg_int(val: Any) -> int:
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def parse_junit_xml_report(xml_text: str) -> Dict[str, Any]:
    empty = {
        "format": "junit_xml",
        "total": 0,
        "passed": 0,
        "failed": 0,
        "all_passed": False,
    }
    if not xml_text or len(xml_text) > _MAX_XML_BYTES:
        return empty
    lowered = xml_text.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        return empty
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return empty
    suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
    total = 0
    failed = 0
    for suite in suites:
        total += _safe_nonneg_int(suite.attrib.get("tests", 0))
        failed += _safe_nonneg_int(suite.attrib.get("failures", 0)) + _safe_nonneg_int(
            suite.attrib.get("errors", 0)
        )
    passed = max(0, total - failed)
    return {
        "format": "junit_xml",
        "total": total,
        "passed": passed,
        "failed": failed,
        "all_passed": total > 0 and failed == 0,
    }


@dataclass
class VerificationResult:
    enabled: bool
    verified: bool
    language: str
    status: str
    passed: bool
    warnings: int
    rlvr_score: Optional[float]
    detail: str
    delta_kld: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_code_response(
    response_text: str,
    preferred_lang: Optional[str] = None,
    external_test_passed: Optional[bool] = None,
    force_enable: bool = False,
    think_tokens: int = 256,
) -> VerificationResult:
    if not is_autotest_enabled(force_enable):
        return VerificationResult(
            enabled=False,
            verified=False,
            language=preferred_lang or "none",
            status="DISABLED",
            passed=False,
            warnings=0,
            rlvr_score=None,
            detail="Auto-test disabled (set STRATA_LOCAL_RLHF_AUTOTEST=1 or --force-enable).",
            delta_kld=0.0,
        )

    blocks = extract_code_blocks(response_text)
    if preferred_lang:
        norm_pref = _LANG_ALIASES.get(preferred_lang.lower(), preferred_lang.lower())
        blocks = [b for b in blocks if b[0] == norm_pref] or blocks

    if not blocks:
        return VerificationResult(
            enabled=True,
            verified=False,
            language=preferred_lang or "none",
            status="NO_CODE",
            passed=False,
            warnings=0,
            rlvr_score=0.0,
            detail="No supported fenced code block found.",
            delta_kld=0.0,
        )

    lang, code = blocks[0]
    warnings = len(_STUB_RE.findall(code))
    static_ok = True
    detail = "static check ok"

    if lang == "python":
        try:
            tree = ast.parse(code)
            if not tree.body:
                static_ok = False
                detail = "Empty Python module"
        except SyntaxError as exc:
            static_ok = False
            detail = f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
    else:
        balanced, msg = _check_balanced_delimiters(code)
        if not balanced:
            static_ok = False
            detail = f"{lang} delimiter error: {msg}"

    if external_test_passed is not None:
        passed = static_ok and bool(external_test_passed)
        if static_ok and not external_test_passed:
            detail = "External test suite reported FAIL"
        elif passed:
            detail = "Static check + external test suite PASS"
    else:
        passed = static_ok and warnings == 0

    base = shorter_better_sol_reward(passed, think_tokens=think_tokens)
    score = round(max(0.0, base - min(0.25, 0.05 * warnings)), 6) if passed else base

    return VerificationResult(
        enabled=True,
        verified=True,
        language=lang,
        status="PASS" if passed else "FAIL",
        passed=passed,
        warnings=warnings,
        rlvr_score=score,
        detail=detail,
        delta_kld=0.0,
    )


def verify_ab_candidates(
    cand_a: str,
    cand_b: str,
    lang: Optional[str] = None,
    external_pass_a: Optional[bool] = None,
    external_pass_b: Optional[bool] = None,
    alpha_rlvr: float = 0.6,
    human_pref_a: float = 0.5,
    human_pref_b: float = 0.5,
    force_enable: bool = False,
) -> Dict[str, Any]:
    res_a = verify_code_response(
        cand_a, preferred_lang=lang, external_test_passed=external_pass_a, force_enable=force_enable
    )
    res_b = verify_code_response(
        cand_b, preferred_lang=lang, external_test_passed=external_pass_b, force_enable=force_enable
    )
    def _unit(v: Any, default: float) -> float:
        if isinstance(v, bool) or v is None:
            return default
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return default
        return max(0.0, min(1.0, fv)) if math.isfinite(fv) else default

    alpha = _unit(alpha_rlvr, 0.6)
    pref_a = _unit(human_pref_a, 0.5)
    pref_b = _unit(human_pref_b, 0.5)
    score_a = res_a.rlvr_score if res_a.rlvr_score is not None else 0.5
    score_b = res_b.rlvr_score if res_b.rlvr_score is not None else 0.5
    hybrid_a = round(alpha * score_a + (1.0 - alpha) * pref_a, 6)
    hybrid_b = round(alpha * score_b + (1.0 - alpha) * pref_b, 6)
    recommended = "A" if hybrid_a > hybrid_b else ("B" if hybrid_b > hybrid_a else "tie")
    return {
        "enabled": res_a.enabled,
        "alpha_rlvr": alpha,
        "candidate_a": res_a.to_dict(),
        "candidate_b": res_b.to_dict(),
        "hybrid_score_a": hybrid_a,
        "hybrid_score_b": hybrid_b,
        "recommended": recommended,
        "delta_kld": 0.0,
    }


def run_self_test() -> int:
    print("=== Strata PR #17 Package J2: Safe RLVR Code Verifier Self-Test ===")
    prev = os.environ.pop(ENV_VAR_AUTOTEST, None)
    try:
        off_res = verify_code_response("```python\ndef f(): return 1\n```")
        assert off_res.enabled is False and off_res.verified is False
        assert off_res.status == "DISABLED" and off_res.rlvr_score is None
        assert off_res.delta_kld == 0.0
    finally:
        if prev is not None:
            os.environ[ENV_VAR_AUTOTEST] = prev

    py_ok = verify_code_response("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```", force_enable=True)
    py_bad = verify_code_response("```python\ndef broken(:\n    pass\n```", force_enable=True)
    assert py_ok.status == "PASS" and py_bad.status == "FAIL"

    tap_ok = parse_tap_report("TAP version 13\nok 1 - a\nok 2 - b\n1..2\n")
    tap_fail = parse_tap_report("TAP version 13\nok 1 - a\nnot ok 2 - b\n1..2\n")
    junit_ok = parse_junit_xml_report('<testsuite tests="3" failures="0" errors="0"/>')
    assert tap_ok["all_passed"] and not tap_fail["all_passed"] and junit_ok["all_passed"]

    ab = verify_ab_candidates(
        cand_a="```python\ndef fib(n: int) -> int:\n    return n\n```",
        cand_b="```python\ndef fib(n: int) -> int:\n    return n * 2\n```",
        lang="python",
        external_pass_a=True,
        external_pass_b=False,
        alpha_rlvr=0.6,
        human_pref_a=0.3,
        human_pref_b=0.7,
        force_enable=True,
    )
    assert ab["recommended"] == "A" and ab["hybrid_score_a"] > ab["hybrid_score_b"]
    print("=== ALL PR #17 PACKAGE J2 SELF-TESTS PASSED ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Strata Desktop Safe Static & Test-Report RLVR Verifier")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--force-enable", action="store_true")
    parser.add_argument("--json-in", type=Path, default=None)
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.json_in:
        try:
            payload = json.loads(args.json_in.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"ERROR reading --json-in {args.json_in}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(payload, dict):
            print("ERROR: --json-in payload must be a JSON object", file=sys.stderr)
            return 2
        out = verify_ab_candidates(
            cand_a=payload.get("cand_a", ""),
            cand_b=payload.get("cand_b", ""),
            lang=payload.get("lang"),
            external_pass_a=payload.get("external_pass_a"),
            external_pass_b=payload.get("external_pass_b"),
            alpha_rlvr=payload.get("alpha_rlvr", 0.6),
            human_pref_a=payload.get("human_pref_a", 0.5),
            human_pref_b=payload.get("human_pref_b", 0.5),
            force_enable=args.force_enable,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
