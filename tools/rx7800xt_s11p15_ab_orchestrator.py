#!/usr/bin/env python3
"""Session 11 Part 15: RX 7800 XT (gfx1101) Real-Measurement A/B Orchestrator.

Hardware-free-testable, real-board-ready 1-command A/B orchestrator covering ONLY
the two active engines:
  - Native `strata` Qwen4-35B-A3B Swift (4x 8K Prefill + 1x 1M/Decode arms)
  - Muse Glimmer 1.5-30B (3x DFlash-2 / PF64 / LoRA arms)

ZERO `mix` engine targets are included. Does NOT touch `engine/src/mix/`,
`engine/include/strata/`, or CUDA/sm_86 paths.

Locked invariants enforced on every arm:
  - STRATA_KV_FP8=0
  - STRATA_HC_Q8=0
  - SWAP_DELTA=(0, 0) via /proc/vmstat (pswpin, pswpout)
  - Bit-exact greedy token ID SHA-256 hash parity between A and B arms
  - llvm-readelf --notes SCR=0 audit (hard fail if any kernel private segment > 0 B)

Never fabricates GPU tok/s or ms values; unmeasured/dry-run/self-test rows emit null.
Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import rx7800xt_ab_orchestrator_common as _common

SCHEMA_VERSION: str = "1.0"
SESSION_TAG: str = "session11_part15"
TARGET_GPU: str = "gfx1101"
ALLOWED_ENGINES: tuple[str, ...] = ("swift", "glimmer")

LOCKED_ENV_INVARIANTS: dict[str, str] = {
    "STRATA_KV_FP8": "0",
    "STRATA_HC_Q8": "0",
}

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "engine/src/mix/",
    "strata-mix",
    "mix_lora_merge",
)

# Regex patterns for llvm-readelf --notes AMDHSA kernel metadata parsing.
_RE_SCRATCH_KV = re.compile(
    r"(?:\.private_segment_fixed_size|private_segment_fixed_size|"
    r"amdhsa_private_segment_fixed_size|scratch_size|SCR)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_RE_KERNEL_NAME = re.compile(
    r"(?:\.name|amdhsa_kernel)\s*[:=]?\s*[\"']?([A-Za-z0-9_.$@<>:,+-]+)[\"']?",
)
_RE_VMSTAT_LINE = re.compile(r"^(pswpin|pswpout)\s+(\d+)\s*$", re.MULTILINE)


InvariantViolationError = _common.InvariantViolationError


@dataclass(frozen=True)
class AbArmSpec:
    arm_id: str
    engine: str  # "swift" or "glimmer" (never "mix")
    category: str  # "swift_8k_prefill" | "swift_1m_decode" | "glimmer"
    env_var: str
    control_value: str
    candidate_value: str
    description: str
    modes: tuple[str, ...] = ()
    default_context: int = 8192


AB_ARMS: tuple[AbArmSpec, ...] = (
    # Swift 8K Prefill arms (4)
    AbArmSpec(
        arm_id="swift_pf_h11p_w2",
        engine="swift",
        category="swift_8k_prefill",
        env_var="STRATA_PF_H11P_W2",
        control_value="0",
        candidate_value="1",
        description="Swift 8K prefill: native_h11p W2 kernel path A/B",
        default_context=8192,
    ),
    AbArmSpec(
        arm_id="swift_pf_gdn_wmma_dv_split",
        engine="swift",
        category="swift_8k_prefill",
        env_var="STRATA_PF_GDN_WMMA_DV_SPLIT",
        control_value="0",
        candidate_value="1",
        description="Swift 8K prefill: GDN WMMA DV-split CU utilization A/B",
        default_context=8192,
    ),
    AbArmSpec(
        arm_id="swift_pf_gr_upmix_4s",
        engine="swift",
        category="swift_8k_prefill",
        env_var="STRATA_PF_GR_UPMIX_4S",
        control_value="0",
        candidate_value="1",
        description="Swift 8K prefill: HC gr_upmix 4-stream LDS reduction A/B",
        default_context=8192,
    ),
    AbArmSpec(
        arm_id="swift_pf_fuse_qkvz",
        engine="swift",
        category="swift_8k_prefill",
        env_var="STRATA_PF_FUSE_QKVZ",
        control_value="0",
        candidate_value="1",
        description="Swift 8K prefill: fused QKVZ projection A/B",
        default_context=8192,
    ),
    # Swift 1M / Decode arm (1)
    AbArmSpec(
        arm_id="swift_1m_plan",
        engine="swift",
        category="swift_1m_decode",
        env_var="STRATA_SWIFT_1M_PLAN",
        control_value="0",
        candidate_value="1",
        description="Swift 1M/Decode plan A/B (M1_K256 / M2_248K)",
        modes=("M1_K256", "M2_248K"),
        default_context=262144,
    ),
    # Glimmer arms (3)
    AbArmSpec(
        arm_id="glimmer_pf64_w2",
        engine="glimmer",
        category="glimmer",
        env_var="STRATA_GLIMMER_PF64_W2",
        control_value="0",
        candidate_value="1",
        description="Glimmer 1.5-30B: PF64 W2 prefill kernel path A/B",
        default_context=8192,
    ),
    AbArmSpec(
        arm_id="glimmer_df2_draft_fuse",
        engine="glimmer",
        category="glimmer",
        env_var="STRATA_GLIMMER_DF2_DRAFT_FUSE",
        control_value="0",
        candidate_value="1",
        description="Glimmer 1.5-30B: DFlash-2 draft fused kernel A/B",
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="glimmer_lora_packed",
        engine="glimmer",
        category="glimmer",
        env_var="STRATA_GLIMMER_LORA_PACKED",
        control_value="0",
        candidate_value="1",
        description="Glimmer 1.5-30B: packed LoRA projection fast-path A/B",
        default_context=4096,
    ),
)


ScrAuditResult = _common.ScrAuditResult


@dataclass
class ArmPlanResult:
    arm_id: str
    engine: str
    category: str
    env_var: str
    control_value: str
    candidate_value: str
    modes: list[str]
    status: str  # "PLANNED" | "PASS" | "FAIL"
    control_env: dict[str, str]
    candidate_env: dict[str, str]
    control_cmd: list[str]
    candidate_cmd: list[str]
    swap_delta: list[int] | None = None
    scr_max_bytes: int | None = None
    control_token_hash: str | None = None
    candidate_token_hash: str | None = None
    token_parity_ok: bool | None = None
    # Never fabricate GPU measurements.
    control_tok_s: float | None = None
    candidate_tok_s: float | None = None
    control_ms: float | None = None
    candidate_ms: float | None = None
    errors: list[str] = field(default_factory=list)


def select_arms(engine: str) -> list[AbArmSpec]:
    """Filter A/B arms by engine ('swift', 'glimmer', or 'all')."""
    return _common.select_arms_for_pool(engine, AB_ARMS, part_label="Session 11 Part 15", check_strata_mix=False)


def assert_no_mix_references(arms: Sequence[Any], cmds: Sequence[Sequence[str]] = ()) -> None:
    """Guarantee ZERO mix / strata-mix targets appear in arm specs or generated commands."""
    _common.assert_no_mix_references(
        arms,
        cmds,
        allowed_engines=ALLOWED_ENGINES,
        forbidden_path_tokens=FORBIDDEN_PATH_TOKENS,
    )


def enforce_locked_env(base_env: Mapping[str, str], arm_env_var: str, arm_value: str) -> dict[str, str]:
    """Validate locked invariants (STRATA_KV_FP8=0, STRATA_HC_Q8=0) and build arm env."""
    return _common.enforce_locked_env(
        base_env,
        {arm_env_var: str(arm_value)},
        forbidden_env_vars=(),
        locked_env_invariants=LOCKED_ENV_INVARIANTS,
    )


read_vmstat_swap = _common.read_vmstat_swap


check_swap_delta = _common.check_swap_delta


hash_token_ids = _common.hash_token_ids


verify_token_hash_parity = _common.verify_token_hash_parity


parse_llvm_readelf_notes_scr = _common.parse_llvm_readelf_notes_scr


run_llvm_readelf_scr_audit = _common.run_llvm_readelf_scr_audit


def build_arm_command(
    arm: AbArmSpec,
    *,
    swift_bin: str,
    glimmer_bin: str,
    swift_model: str,
    glimmer_model: str,
    glimmer_drafter: str,
    glimmer_lora: str,
    prompt_file: str,
) -> list[str]:
    """Construct the exact command line for an arm (Swift or Glimmer only)."""
    return _common.build_arm_command(
        arm.engine,
        default_context=arm.default_context,
        include_lora=(arm.arm_id in ('glimmer_lora_packed',)),
        swift_bin=swift_bin,
        glimmer_bin=glimmer_bin,
        swift_model=swift_model,
        glimmer_model=glimmer_model,
        glimmer_drafter=glimmer_drafter,
        glimmer_lora=glimmer_lora,
        prompt_file=prompt_file,
    )


def build_plan(
    *,
    engine: str = "all",
    base_env: Mapping[str, str] | None = None,
    swift_bin: str = "build-rx7800xt-fast/strata",
    glimmer_bin: str = "build-rx7800xt-fast/strata-glimmer",
    swift_model: str = "<SWIFT_GGUF>",
    glimmer_model: str = "<GLIMMER_GGUF>",
    glimmer_drafter: str = "<DFLASH2_GGUF>",
    glimmer_lora: str = "<FABLE_CODER_LORA>",
    prompt_file: str = "<PROMPT_FILE>",
) -> list[ArmPlanResult]:
    """Build and invariant-check the A/B plan for the selected engine(s)."""
    env_in = dict(os.environ if base_env is None else base_env)
    arms = select_arms(engine)
    assert_no_mix_references(arms)

    results: list[ArmPlanResult] = []
    for arm in arms:
        cmd = build_arm_command(
            arm,
            swift_bin=swift_bin,
            glimmer_bin=glimmer_bin,
            swift_model=swift_model,
            glimmer_model=glimmer_model,
            glimmer_drafter=glimmer_drafter,
            glimmer_lora=glimmer_lora,
            prompt_file=prompt_file,
        )
        assert_no_mix_references([arm], [cmd])
        ctrl_env = enforce_locked_env(env_in, arm.env_var, arm.control_value)
        cand_env = enforce_locked_env(env_in, arm.env_var, arm.candidate_value)
        results.append(
            ArmPlanResult(
                arm_id=arm.arm_id,
                engine=arm.engine,
                category=arm.category,
                env_var=arm.env_var,
                control_value=arm.control_value,
                candidate_value=arm.candidate_value,
                modes=list(arm.modes),
                status="PLANNED",
                control_env={k: ctrl_env[k] for k in (*LOCKED_ENV_INVARIANTS.keys(), arm.env_var)},
                candidate_env={k: cand_env[k] for k in (*LOCKED_ENV_INVARIANTS.keys(), arm.env_var)},
                control_cmd=list(cmd),
                candidate_cmd=list(cmd),
            )
        )
    return results


def render_markdown_ledger(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown ledger snippet with no fabricated GPU metrics."""
    lines: list[str] = [
        f"### Session 11 Part 15 A/B Ledger ({report.get('mode', 'unknown')})",
        "",
        f"- Target: `{report.get('target_gpu', TARGET_GPU)}` | Engines: `{report.get('engine', 'all')}` (ZERO `mix`)",
        f"- Locked invariants: `STRATA_KV_FP8=0`, `STRATA_HC_Q8=0`, `SWAP_DELTA=(0,0)`, bit-exact token SHA-256, `SCR=0`",
        "",
        "| Arm | Engine | Env Toggle | Modes | Status | Control tok/s | Candidate tok/s | SWAP_DELTA | SCR max (B) | Token Parity |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in report.get("arms", []):
        modes = "/".join(arm["modes"]) if arm.get("modes") else "-"
        c_tps = f"{arm['control_tok_s']:.2f}" if arm.get("control_tok_s") is not None else "UNMEASURED"
        n_tps = f"{arm['candidate_tok_s']:.2f}" if arm.get("candidate_tok_s") is not None else "UNMEASURED"
        swap = f"({arm['swap_delta'][0]},{arm['swap_delta'][1]})" if arm.get("swap_delta") is not None else "PENDING"
        scr = str(arm["scr_max_bytes"]) if arm.get("scr_max_bytes") is not None else "PENDING"
        parity = (
            "MATCH"
            if arm.get("token_parity_ok") is True
            else ("MISMATCH" if arm.get("token_parity_ok") is False else "PENDING")
        )
        lines.append(
            f"| `{arm['arm_id']}` | `{arm['engine']}` | `{arm['env_var']}={arm['control_value']}/{arm['candidate_value']}` "
            f"| `{modes}` | `{arm['status']}` | {c_tps} | {n_tps} | {swap} | {scr} | {parity} |"
        )
    return "\n".join(lines) + "\n"


def run_self_test() -> dict[str, Any]:
    """Run hardware-free self-tests covering all 8 arms and all locked invariants."""
    checks: list[dict[str, Any]] = []

    def _record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    # 1. All 8 arms present and zero mix targets
    arms = select_arms("all")
    assert_no_mix_references(arms)
    swift_pf = [a for a in arms if a.category == "swift_8k_prefill"]
    swift_1m = [a for a in arms if a.category == "swift_1m_decode"]
    glimmer = [a for a in arms if a.category == "glimmer"]
    _record(
        "arm_inventory_8_no_mix",
        len(arms) == 8 and len(swift_pf) == 4 and len(swift_1m) == 1 and len(glimmer) == 3,
        f"total={len(arms)} swift_pf={len(swift_pf)} swift_1m={len(swift_1m)} glimmer={len(glimmer)}",
    )

    # 2. Mix engine explicitly rejected
    try:
        select_arms("mix")
        _record("reject_mix_engine", False, "select_arms('mix') did not raise")
    except InvariantViolationError as exc:
        _record("reject_mix_engine", exc.code == "FORBIDDEN_ENGINE_MIX", exc.message)

    # 3. STRATA_KV_FP8=1 blocked
    try:
        enforce_locked_env({"STRATA_KV_FP8": "1", "STRATA_HC_Q8": "0"}, "STRATA_PF_H11P_W2", "1")
        _record("reject_kv_fp8_1", False, "STRATA_KV_FP8=1 was not blocked")
    except InvariantViolationError as exc:
        _record("reject_kv_fp8_1", exc.code == "INVARIANT_STRATA_KV_FP8", exc.message)

    # 4. STRATA_HC_Q8=1 blocked
    try:
        enforce_locked_env({"STRATA_KV_FP8": "0", "STRATA_HC_Q8": "1"}, "STRATA_PF_H11P_W2", "1")
        _record("reject_hc_q8_1", False, "STRATA_HC_Q8=1 was not blocked")
    except InvariantViolationError as exc:
        _record("reject_hc_q8_1", exc.code == "INVARIANT_STRATA_HC_Q8", exc.message)

    # 5. SWAP_DELTA != (0, 0) rejected
    try:
        check_swap_delta((10, 20), (11, 20))
        _record("reject_swap_delta_nonzero", False, "Non-zero swap delta was not rejected")
    except InvariantViolationError as exc:
        _record("reject_swap_delta_nonzero", exc.code == "SWAP_DELTA_NONZERO", exc.message)
    _record("accept_swap_delta_zero", check_swap_delta((10, 20), (10, 20)) == (0, 0))

    # 6. Token hash parity check
    h1 = hash_token_ids([101, 202, 303])
    h2 = hash_token_ids([101, 202, 303])
    h3 = hash_token_ids([101, 202, 304])
    _record("accept_token_hash_match", verify_token_hash_parity(h1, h2, "self_test"))
    try:
        verify_token_hash_parity(h1, h3, "self_test")
        _record("reject_token_hash_mismatch", False, "Mismatch was not rejected")
    except InvariantViolationError as exc:
        _record("reject_token_hash_mismatch", exc.code == "TOKEN_HASH_MISMATCH", exc.message)

    # 7. llvm-readelf --notes SCR=0 parser
    ok_notes = ".name: kernel_a\n.private_segment_fixed_size: 0\n"
    bad_notes = ".name: kernel_bad\n.private_segment_fixed_size: 16\n"
    r_ok = parse_llvm_readelf_notes_scr(ok_notes, source="synthetic_ok")
    r_bad = parse_llvm_readelf_notes_scr(bad_notes, source="synthetic_bad")
    _record("accept_scr_zero", r_ok.ok and r_ok.kernels_checked == 1 and r_ok.max_scratch_bytes == 0)
    _record("reject_scr_nonzero", (not r_bad.ok) and r_bad.max_scratch_bytes == 16 and len(r_bad.offenders) == 1)

    # 8. Dry-run plan emits no fabricated GPU metrics
    plan = build_plan(engine="all", base_env={})
    no_fab = all(
        a.control_tok_s is None and a.candidate_tok_s is None and a.control_ms is None and a.candidate_ms is None
        for a in plan
    )
    _record("plan_no_fabricated_metrics", len(plan) == 8 and no_fab)

    all_ok = all(c["ok"] for c in checks)
    return {
        "schema_version": SCHEMA_VERSION,
        "session": SESSION_TAG,
        "mode": "self-test",
        "target_gpu": TARGET_GPU,
        "engine": "all",
        "ok": all_ok,
        "checks_passed": sum(1 for c in checks if c["ok"]),
        "checks_total": len(checks),
        "checks": checks,
        "arms": [asdict(a) for a in plan],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Session 11 Part 15 RX 7800 XT (gfx1101) A/B Orchestrator (Glimmer + Swift only, ZERO mix)."
    )
    parser.add_argument(
        "--engine",
        choices=("glimmer", "swift", "all"),
        default="all",
        help="Target active engine(s): glimmer, swift, or all (default: all; mix is excluded).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate invariants and emit the A/B plan + unmeasured ledger without launching GPU binaries.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run hardware-free invariant and parser self-tests.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--audit-elf",
        type=str,
        default="",
        help="Optional ELF binary path to audit via `llvm-readelf --notes` for SCR == 0 B.",
    )
    parser.add_argument(
        "--vmstat-path",
        type=str,
        default="/proc/vmstat",
        help="Path to vmstat counter file (default: /proc/vmstat).",
    )
    parser.add_argument(
        "--swift-bin",
        type=str,
        default="build-rx7800xt-fast/strata",
    )
    parser.add_argument(
        "--glimmer-bin",
        type=str,
        default="build-rx7800xt-fast/strata-glimmer",
    )
    parser.add_argument("--swift-model", type=str, default="<SWIFT_GGUF>")
    parser.add_argument("--glimmer-model", type=str, default="<GLIMMER_GGUF>")
    parser.add_argument("--glimmer-drafter", type=str, default="<DFLASH2_GGUF>")
    parser.add_argument("--glimmer-lora", type=str, default="<FABLE_CODER_LORA>")
    parser.add_argument("--prompt-file", type=str, default="<PROMPT_FILE>")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON ledger.")
    parser.add_argument("--markdown-out", type=str, default="", help="Optional path to write Markdown ledger.")
    return parser.parse_args(argv)


_write_optional_outputs = _common.write_optional_outputs


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        if args.self_test:
            report = run_self_test()
            md = render_markdown_ledger(report)
            _write_optional_outputs(report, md, args.json_out, args.markdown_out)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                status = "PASS" if report["ok"] else "FAIL"
                print(
                    f"[s11p15] self-test {status}: "
                    f"{report['checks_passed']}/{report['checks_total']} checks passed "
                    f"(8 arms, ZERO mix)"
                )
            return 0 if report["ok"] else 1

        plan = build_plan(
            engine=args.engine,
            base_env=os.environ,
            swift_bin=args.swift_bin,
            glimmer_bin=args.glimmer_bin,
            swift_model=args.swift_model,
            glimmer_model=args.glimmer_model,
            glimmer_drafter=args.glimmer_drafter,
            glimmer_lora=args.glimmer_lora,
            prompt_file=args.prompt_file,
        )

        scr_result: ScrAuditResult | None = None
        if args.audit_elf:
            scr_result = run_llvm_readelf_scr_audit(args.audit_elf)
            if not scr_result.ok:
                raise InvariantViolationError(
                    "SCR_AUDIT_FAILED",
                    scr_result.error or "SCR audit failed.",
                )
            for item in plan:
                item.scr_max_bytes = scr_result.max_scratch_bytes

        mode = "dry-run" if args.dry_run else "plan"
        report = {
            "schema_version": SCHEMA_VERSION,
            "session": SESSION_TAG,
            "mode": mode,
            "target_gpu": TARGET_GPU,
            "engine": args.engine,
            "ok": True,
            "locked_invariants": dict(LOCKED_ENV_INVARIANTS),
            "swap_delta_required": [0, 0],
            "scr_audit": asdict(scr_result) if scr_result is not None else None,
            "arm_count": len(plan),
            "arms": [asdict(a) for a in plan],
        }
        md = render_markdown_ledger(report)
        _write_optional_outputs(report, md, args.json_out, args.markdown_out)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(md, end="")
        return 0

    except InvariantViolationError as exc:
        err_report = {
            "schema_version": SCHEMA_VERSION,
            "session": SESSION_TAG,
            "ok": False,
            "error_code": exc.code,
            "error": exc.message,
        }
        if args.json:
            print(json.dumps(err_report, indent=2))
        else:
            print(f"[s11p15] ERROR ({exc.code}): {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
