#!/usr/bin/env python3
"""Programmatic pre-implementation dead-end gate for Strata (RX 7800 XT / gfx1101).

Backs `.agents/skills/dead-end-audit/SKILL.md` so zero-history `agy` sessions can
immediately verify whether a candidate flag, kernel, or optimization technique is:
  - NO-GO:          Confirmed dead end on the target OS (or all OSes).
  - CONDITIONAL-GO: Blocked on another OS (e.g. Win11 WDDM) or cited in prior
                    ledger files, and valid for gated A/B re-testing on target OS.
  - GO:             No prior dead-end record; clear to test under standard gates.

Python 3.11+ standard library only (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Sequence

OsTag = Literal["linux-headless", "linux-display", "win11"]
Verdict = Literal["GO", "NO-GO", "CONDITIONAL-GO"]

VALID_OS_TAGS: Final[tuple[OsTag, ...]] = (
    "linux-headless",
    "linux-display",
    "win11",
)

EXIT_OK: Final[int] = 0
EXIT_NO_GO: Final[int] = 2

LEDGER_RELATIVE_PATHS: Final[tuple[Path, ...]] = (
    Path("docs") / "RX7800XT_MEASURED_LEDGER.md",
    Path("tools") / "agy_kld_gate_ledger.py",
)

MAX_LEDGER_HITS: Final[int] = 10
MAX_SNIPPET_LEN: Final[int] = 160


@dataclass(frozen=True, slots=True)
class DeadEndRule:
    """A verified dead-end or OS-scoped gate rule."""

    rule_id: str
    canonical_name: str
    patterns: tuple[re.Pattern[str], ...]
    scope: Literal["all-os", "win11-only"]
    prior_evidence: str
    nogo_rationale: str
    conditional_rationale: str | None = None

    def matches(self, target: str) -> bool:
        return any(pattern.search(target) for pattern in self.patterns)


@dataclass(frozen=True, slots=True)
class LedgerHit:
    """A keyword match discovered in a repository ledger file."""

    file: str
    line: int
    snippet: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "file": self.file,
            "line": self.line,
            "snippet": self.snippet,
        }


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Structured result of evaluating a candidate target on an OS profile."""

    target: str
    os_tag: OsTag
    verdict: Verdict
    prior_evidence: str
    rationale: str
    rule_id: str | None = None
    scope: str | None = None
    ledger_hits: tuple[LedgerHit, ...] = field(default_factory=tuple)

    def exit_code(self, *, no_fail_on_nogo: bool = False) -> int:
        if self.verdict == "NO-GO" and not no_fail_on_nogo:
            return EXIT_NO_GO
        return EXIT_OK

    def format_text(self) -> str:
        """Return the exact 3-line verdict format required by dead-end-audit."""
        return (
            f"Target: {self.target} on {self.os_tag}\n"
            f"Prior Evidence: {self.prior_evidence}\n"
            f"Verdict: {self.verdict} \u2014 {self.rationale}"
        )

    def to_dict(self, *, no_fail_on_nogo: bool = False) -> dict[str, object]:
        return {
            "target": self.target,
            "os_tag": self.os_tag,
            "verdict": self.verdict,
            "prior_evidence": self.prior_evidence,
            "rationale": self.rationale,
            "rule_id": self.rule_id,
            "scope": self.scope,
            "ledger_hits": [hit.to_dict() for hit in self.ledger_hits],
            "exit_code": self.exit_code(no_fail_on_nogo=no_fail_on_nogo),
        }


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


DEAD_END_REGISTRY: Final[tuple[DeadEndRule, ...]] = (
    DeadEndRule(
        rule_id="permanent-gpu-max-hw-queues",
        canonical_name="GPU_MAX_HW_QUEUES",
        patterns=(_compile(r"(?<![A-Z0-9_])GPU_MAX_HW_QUEUES(?:\s*=\s*\S+)?(?![A-Z0-9_])"),),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: GPU_MAX_HW_QUEUES (=1, =6, etc.) causes "
            "confirmed throughput regression and hardware queue contention across OSes."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; do not override GPU_MAX_HW_QUEUES."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-strata-hc-q8",
        canonical_name="STRATA_HC_Q8=1",
        patterns=(
            _compile(
                r"(?<![A-Z0-9_])STRATA_HC_Q8"
                r"(?!\s*=\s*(?:0|false|no|off)(?![A-Z0-9_]))"
                r"(?:\s*=\s*\S+)?(?![A-Z0-9_])"
            ),
        ),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: STRATA_HC_Q8=1 is a confirmed quality "
            "and throughput dead end on RX 7800 XT."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; do not re-enable STRATA_HC_Q8=1."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-strata-kv-fp8",
        canonical_name="STRATA_KV_FP8=1",
        patterns=(
            _compile(
                r"(?<![A-Z0-9_])STRATA_KV_FP8"
                r"(?!\s*=\s*(?:0|false|no|off)(?![A-Z0-9_]))"
                r"(?:\s*=\s*\S+)?(?![A-Z0-9_])"
            ),
        ),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: STRATA_KV_FP8=1 confirmed KLD quality "
            "gate failure on RX 7800 XT (gfx1101)."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; fails mandatory KLD quality gate."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-strata-l2-pf-2",
        canonical_name="STRATA_L2_PF=2",
        patterns=(_compile(r"(?<![A-Z0-9_])STRATA_L2_PF\s*=\s*2(?![A-Z0-9_])"),),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: STRATA_L2_PF=2 yields perf noise and "
            "KLD 0.006608 > 0.006 hard cap."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; violates KLD <= 0.006 hard cap."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-strata-qsa-sel-batch-64",
        canonical_name="STRATA_QSA_SEL_BATCH=64",
        patterns=(
            _compile(r"(?<![A-Z0-9_])STRATA_QSA_SEL_BATCH\s*=\s*64(?![A-Z0-9_])"),
        ),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: STRATA_QSA_SEL_BATCH=64 regressed "
            "ja decode -8.04% and code -3.19%."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; confirmed decode regression on ja and code."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-lm-head-lora-max-t-8",
        canonical_name="MAX_T=8 / lm_head_lora_proj_b_kernel MAX_T=8",
        patterns=(
            _compile(r"(?<![A-Z0-9_])MAX_T\s*=\s*8(?![A-Z0-9_])"),
        ),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: lm_head_lora_proj_b_kernel MAX_T=8 causes "
            "VGPR spill and occupancy collapse on gfx1101."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end; architectural VGPR spill on gfx1101."
        ),
    ),
    DeadEndRule(
        rule_id="permanent-global-lds-staged-moe",
        canonical_name="global LDS-staged MoE",
        patterns=(
            _compile(r"\bglobal\s+lds[-_\s]*staged\s+moe\b"),
            _compile(r"\bungated\s+lds[-_\s]*staged\s+moe\b"),
            _compile(r"\blds[-_\s]*staged\s+moe\b.*\bungated\b"),
        ),
        scope="all-os",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: ungated global LDS-staged MoE regresses "
            "on long prefill without batch-size gating."
        ),
        nogo_rationale=(
            "Permanent OS-agnostic dead end unless strictly batch-size gated."
        ),
    ),
    DeadEndRule(
        rule_id="win11-wddm-strata-hip-graph",
        canonical_name="STRATA_HIP_GRAPH=1",
        patterns=(
            _compile(
                r"(?<![A-Z0-9_])STRATA_HIP_GRAPH"
                r"(?!\s*=\s*(?:0|false|no|off)(?![A-Z0-9_]))"
                r"(?:\s*=\s*\S+)?(?![A-Z0-9_])"
            ),
        ),
        scope="win11-only",
        prior_evidence=(
            "RX7800XT_MEASURED_LEDGER: STRATA_HIP_GRAPH=1 is blocked on Win11 WDDM "
            "(2s TDR / submission overhead), not proven invalid on Linux KFD."
        ),
        nogo_rationale=(
            "Blocked on win11 WDDM due to 2s TDR and submission overhead."
        ),
        conditional_rationale=(
            "Win11 WDDM-only dead end; explicitly valid for Linux KFD A/B re-test "
            "with mandatory KLD gate."
        ),
    ),
)


def detect_repo_root(start: Path | None = None) -> Path:
    """Auto-detect the Strata repository root by walking upward from this script."""
    script_path = Path(__file__).resolve()
    origin = start.resolve() if start is not None else script_path
    search_dirs = [origin] if origin.is_dir() else [origin.parent]
    search_dirs.extend(search_dirs[0].parents)

    for candidate in search_dirs:
        if (candidate / ".git").exists() or (
            candidate / "docs" / "RX7800XT_MEASURED_LEDGER.md"
        ).is_file():
            return candidate

    if script_path.parent.name == "tools":
        return script_path.parent.parent
    return Path.cwd()


def _extract_search_tokens(target: str) -> tuple[str, ...]:
    """Build case-insensitive search tokens from a user-supplied target string."""
    cleaned = target.strip()
    if not cleaned:
        return ()

    if "=" in cleaned:
        key = cleaned.split("=", 1)[0].strip()
        if len(key) >= 4 and key.lower() != cleaned.lower():
            return (cleaned, key)
    return (cleaned,)


def scan_repo_ledgers(
    target: str,
    repo_root: Path,
    *,
    max_hits: int = MAX_LEDGER_HITS,
) -> tuple[LedgerHit, ...]:
    """Scan known ledger files for additional keyword hits (graceful if missing)."""
    if max_hits <= 0:
        return ()
    tokens = _extract_search_tokens(target)
    if not tokens:
        return ()

    lowered_tokens = tuple(tok.lower() for tok in tokens)
    hits: list[LedgerHit] = []

    for rel_path in LEDGER_RELATIVE_PATHS:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        rel_posix = rel_path.as_posix()
        try:
            with full_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    lowered_line = raw_line.lower()
                    if any(tok in lowered_line for tok in lowered_tokens):
                        snippet = " ".join(raw_line.strip().split())
                        if len(snippet) > MAX_SNIPPET_LEN:
                            snippet = snippet[: MAX_SNIPPET_LEN - 3] + "..."
                        hits.append(
                            LedgerHit(
                                file=rel_posix,
                                line=line_no,
                                snippet=snippet,
                            )
                        )
                        if len(hits) >= max_hits:
                            return tuple(hits)
        except OSError:
            continue

    return tuple(hits)


def evaluate_target(
    target: str,
    os_tag: OsTag = "linux-headless",
    repo_root: Path | None = None,
    changed_mechanism: str | None = None,
) -> CheckResult:
    """Evaluate a candidate flag/kernel/technique against registry + repo ledgers."""
    if os_tag not in VALID_OS_TAGS:
        raise ValueError(
            f"Unsupported os_tag {os_tag!r}; expected one of {VALID_OS_TAGS}"
        )

    cleaned_target = target.strip()
    resolved_repo = repo_root.resolve() if repo_root is not None else detect_repo_root()
    ledger_hits = scan_repo_ledgers(cleaned_target, resolved_repo)

    safety_rule_ids = {rule.rule_id for rule in DEAD_END_REGISTRY if rule.matches("GPU_MAX_HW_QUEUES=6") or rule.matches("GPU_MAX_HW_QUEUES=1")}
    for rule in DEAD_END_REGISTRY:
        if not rule.matches(cleaned_target):
            continue

        evidence = rule.prior_evidence
        if ledger_hits:
            hit_refs = ", ".join(f"{h.file}:{h.line}" for h in ledger_hits[:3])
            evidence = f"{evidence} Ledger hits ({len(ledger_hits)}): {hit_refs}."

        if rule.scope == "all-os" and os_tag != "win11" and changed_mechanism and changed_mechanism.strip() and rule.rule_id not in safety_rule_ids:
            return CheckResult(
                target=cleaned_target, os_tag=os_tag, verdict="CONDITIONAL-GO",
                prior_evidence=evidence,
                rationale="Proposed changed mechanism: " + changed_mechanism.strip() + ". Verify that it resolves the prior failure; require safety, KLD, Needle and measured A/B gates.",
                rule_id=rule.rule_id, scope=rule.scope, ledger_hits=ledger_hits,
            )

        if rule.scope == "all-os":
            return CheckResult(
                target=cleaned_target,
                os_tag=os_tag,
                verdict="NO-GO",
                prior_evidence=evidence,
                rationale=rule.nogo_rationale,
                rule_id=rule.rule_id,
                scope=rule.scope,
                ledger_hits=ledger_hits,
            )

        if rule.scope == "win11-only":
            if os_tag == "win11":
                return CheckResult(
                    target=cleaned_target,
                    os_tag=os_tag,
                    verdict="NO-GO",
                    prior_evidence=evidence,
                    rationale=rule.nogo_rationale,
                    rule_id=rule.rule_id,
                    scope=rule.scope,
                    ledger_hits=ledger_hits,
                )
            return CheckResult(
                target=cleaned_target,
                os_tag=os_tag,
                verdict="CONDITIONAL-GO",
                prior_evidence=evidence,
                rationale=rule.conditional_rationale or "Valid for gated Linux A/B re-test.",
                rule_id=rule.rule_id,
                scope=rule.scope,
                ledger_hits=ledger_hits,
            )

    if ledger_hits:
        hit_refs = ", ".join(f"{h.file}:{h.line}" for h in ledger_hits[:3])
        return CheckResult(
            target=cleaned_target,
            os_tag=os_tag,
            verdict="CONDITIONAL-GO",
            prior_evidence=(
                f"Not in built-in dead-end registry, but found {len(ledger_hits)} "
                f"ledger hit(s): {hit_refs}."
            ),
            rationale=(
                "Inspect cited ledger entries before coding; proceed only with "
                "fresh A/B measurement and KLD gate."
            ),
            rule_id=None,
            scope="ledger-hit",
            ledger_hits=ledger_hits,
        )

    return CheckResult(
        target=cleaned_target,
        os_tag=os_tag,
        verdict="GO",
        prior_evidence="No prior dead-end record or ledger hits found.",
        rationale=(
            "Clear to prototype and A/B benchmark under standard KLD and perf gates."
        ),
        rule_id=None,
        scope="unrecorded",
        ledger_hits=(),
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="agy_dead_end_checker.py",
        description=(
            "Pre-implementation dead-end audit gate for Strata (RX 7800 XT / gfx1101)."
        ),
    )
    parser.add_argument(
        "--target", "--idea",
        required=True,
        help=(
            "Candidate flag, kernel, or technique to check "
            "(e.g. STRATA_HIP_GRAPH=1, GPU_MAX_HW_QUEUES=1, MAX_T=8)."
        ),
    )
    parser.add_argument(
        "--os",
        dest="os_tag",
        default="linux-headless",
        choices=VALID_OS_TAGS,
        help="Target OS runtime profile (default: linux-headless).",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository root path to scan for ledger files (default: auto-detected).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit structured JSON output instead of the 3-line verdict format.",
    )
    parser.add_argument("--changed-mechanism", help="Document a materially redesigned Linux experiment; not a safety override.")
    parser.add_argument(
        "--no-fail-on-nogo",
        action="store_true",
        help="Return exit code 0 even when verdict is NO-GO.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    result = evaluate_target(
        target=args.target,
        os_tag=args.os_tag,
        repo_root=args.repo,
        changed_mechanism=args.changed_mechanism,
    )
    exit_code = result.exit_code(no_fail_on_nogo=args.no_fail_on_nogo)

    if args.as_json:
        print(json.dumps(result.to_dict(no_fail_on_nogo=args.no_fail_on_nogo), indent=2))
    else:
        print(result.format_text())

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
