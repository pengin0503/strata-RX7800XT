#!/usr/bin/env python3
"""Shared helpers for RX 7800 XT (gfx1101) Session 11 A/B orchestrator scripts.

Extracted from ``tools/rx7800xt_s11p{15..24}_ab_orchestrator.py`` to eliminate
duplicated invariant enforcement, audit parsers, delta calculations, command
builders, and output writers while preserving 100% backward compatibility with
every wave module and its unit test suite.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Locked hardware & invariant constants
# ---------------------------------------------------------------------------

TARGET_GPU = "gfx1101"
ALLOWED_ENGINES = ("swift", "glimmer")
ROCM102_ASM_VERIFY_TOOL = "tools/rx7800xt_rocm102_asm_verify.py"

LOCKED_ENV_INVARIANTS: dict[str, str] = {
    "STRATA_KV_FP8": "0",
    "STRATA_HC_Q8": "0",
}

FORBIDDEN_ENV_VARS: tuple[str, ...] = ("GPU_MAX_HW_QUEUES",)

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "engine/src/mix/",
    "strata-mix",
    "mix_lora_merge",
)

REQUIRED_RDNA3_ISA_TOKENS_W5: tuple[str, ...] = (
    "v_dual_",
    "v_dot4_i32_iu8",
    "v_dot2_f32_bf16",
    "v_wmma_",
    "v_pk_fma_f16",
    "v_add_f32_dpp",
)

REQUIRED_RDNA3_ISA_TOKENS_W6: tuple[str, ...] = (
    "v_dual_",
    "v_dot4_i32_iu8",
    "v_wmma_",
    "v_pk_fma_f16",
    "ds_swizzle_b32",
    "v_bfe_u32",
    "v_perm_b32",
    "v_exp_f32",
    "v_rsq_f32",
)

FORBIDDEN_RDNA3_ISA_TOKENS: tuple[str, ...] = ("v_dot4_i32_i8",)

# ---------------------------------------------------------------------------
# Shared regex patterns for llvm-readelf SCR & RDNA3 disassembly audits
# ---------------------------------------------------------------------------

_RE_SCRATCH_KV = re.compile(
    r"(?:\.private_segment_fixed_size|private_segment_fixed_size|"
    r"amdhsa_private_segment_fixed_size|scratch_size|SCR)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_RE_KERNEL_NAME = re.compile(
    r"(?:\.name|amdhsa_kernel)\s*[:=]?\s*[\"']?([A-Za-z0-9_.$@<>:,+-]+)[\"']?",
)


def _compile_isa_pattern(token: str) -> re.Pattern[str]:
    return re.compile(
        rf"\b{re.escape(token)}" if token.endswith("_") else rf"\b{re.escape(token)}\b",
        re.IGNORECASE,
    )


_RE_FORBIDDEN_ISA_DEFAULT: dict[str, re.Pattern[str]] = {
    tok: _compile_isa_pattern(tok) for tok in FORBIDDEN_RDNA3_ISA_TOKENS
}


# ---------------------------------------------------------------------------
# Exceptions & audit result dataclasses
# ---------------------------------------------------------------------------

class InvariantViolationError(RuntimeError):
    """Raised when a locked RX 7800 XT invariant or scope boundary is violated."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass
class ScrAuditResult:
    ok: bool
    source: str
    kernels_checked: int = 0
    max_scratch_bytes: int = 0
    offenders: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class AsmDisasmAuditResult:
    ok: bool
    source: str
    counts: dict[str, int] = field(default_factory=dict)
    missing_mnemonics: list[str] = field(default_factory=list)
    forbidden_hits: dict[str, int] = field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# Arm selection & invariant enforcement
# ---------------------------------------------------------------------------

def select_arms_for_pool(
    engine: str,
    pool: Sequence[Any],
    *,
    part_label: str,
    check_strata_mix: bool = True,
) -> list[Any]:
    """Filter A/B arms by engine ('swift', 'glimmer', or 'all')."""
    norm = engine.strip().lower()
    if norm == "mix" or (check_strata_mix and "strata-mix" in norm):
        label = "'mix' / 'strata-mix'" if check_strata_mix else "'mix'"
        raise InvariantViolationError(
            "FORBIDDEN_ENGINE_MIX",
            f"Engine {label} is explicitly excluded from {part_label}.",
        )
    if norm not in ("swift", "glimmer", "all"):
        raise InvariantViolationError(
            "INVALID_ENGINE",
            f"Unsupported engine '{engine}'. Expected one of: swift, glimmer, all.",
        )
    if norm == "all":
        return list(pool)
    return [arm for arm in pool if arm.engine == norm]


def assert_no_mix_references(
    arms: Sequence[Any],
    cmds: Sequence[Sequence[str]] = (),
    *,
    allowed_engines: Sequence[str] = ALLOWED_ENGINES,
    forbidden_path_tokens: Sequence[str] = FORBIDDEN_PATH_TOKENS,
) -> None:
    """Guarantee ZERO mix / strata-mix targets appear in arm specs or generated commands."""
    for arm in arms:
        if arm.engine not in allowed_engines:
            raise InvariantViolationError(
                "FORBIDDEN_ENGINE_MIX",
                f"Arm '{arm.arm_id}' has disallowed engine '{arm.engine}'.",
            )
        if hasattr(arm, "env_toggles"):
            toggle_text = " ".join(var for var, _, _ in arm.env_toggles)
        else:
            toggle_text = str(getattr(arm, "env_var", ""))
        combined = f"{arm.arm_id} {toggle_text} {arm.description}".lower()
        for tok in forbidden_path_tokens:
            if tok.lower() in combined:
                raise InvariantViolationError(
                    "FORBIDDEN_PATH_MIX",
                    f"Arm '{arm.arm_id}' references forbidden mix token '{tok}'.",
                )
    for cmd in cmds:
        joined = " ".join(cmd).lower()
        for tok in forbidden_path_tokens:
            if tok.lower() in joined:
                raise InvariantViolationError(
                    "FORBIDDEN_PATH_MIX",
                    f"Command references forbidden mix token '{tok}': {joined}",
                )


def enforce_locked_env(
    base_env: Mapping[str, str],
    arm_overrides: Mapping[str, str],
    *,
    forbidden_env_vars: Sequence[str] = FORBIDDEN_ENV_VARS,
    locked_env_invariants: Mapping[str, str] = LOCKED_ENV_INVARIANTS,
) -> dict[str, str]:
    """Validate locked invariants (STRATA_KV_FP8=0, STRATA_HC_Q8=0, optional forbidden vars)."""
    env = dict(base_env)
    for forbidden in forbidden_env_vars:
        if forbidden in env and str(env[forbidden]).strip() != "":
            raise InvariantViolationError(
                f"FORBIDDEN_ENV_{forbidden}",
                f"Locked invariant violated: {forbidden}={env[forbidden]!r} must be unset.",
            )
        if forbidden in arm_overrides and str(arm_overrides[forbidden]).strip() != "":
            raise InvariantViolationError(
                f"FORBIDDEN_ENV_{forbidden}",
                f"Arm attempts to set forbidden env var {forbidden}={arm_overrides[forbidden]!r}.",
            )
    for key, required_val in locked_env_invariants.items():
        if key in env and str(env[key]).strip() != required_val:
            raise InvariantViolationError(
                f"INVARIANT_{key}",
                f"Locked invariant violated: {key}={env[key]!r} (required {required_val!r}).",
            )
        env[key] = required_val
    for var, val in arm_overrides.items():
        if var in locked_env_invariants and str(val) != locked_env_invariants[var]:
            raise InvariantViolationError(
                f"INVARIANT_{var}",
                f"Arm attempts to override locked invariant {var}={val!r}.",
            )
        env[var] = str(val)
    return env


# ---------------------------------------------------------------------------
# Swap, token hash parity, SCR & RDNA3 disassembly audits
# ---------------------------------------------------------------------------

def read_vmstat_swap(vmstat_path: str | Path = "/proc/vmstat") -> tuple[int, int]:
    """Return (pswpin, pswpout) counters from /proc/vmstat."""
    pswpin = 0
    pswpout = 0
    text = Path(vmstat_path).read_text(encoding="utf-8")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        if parts[0] == "pswpin":
            pswpin = int(parts[1])
        elif parts[0] == "pswpout":
            pswpout = int(parts[1])
    return (pswpin, pswpout)


def check_swap_delta(before: tuple[int, int], after: tuple[int, int]) -> tuple[int, int]:
    """Compute SWAP_DELTA=(in_delta, out_delta) and hard-fail unless (0, 0)."""
    delta = (after[0] - before[0], after[1] - before[1])
    if delta != (0, 0):
        raise InvariantViolationError(
            "SWAP_DELTA_NONZERO",
            f"Locked invariant violated: SWAP_DELTA={delta} (required (0, 0)).",
        )
    return delta


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Deterministic SHA-256 hash over greedy token ID sequence."""
    payload = ",".join(str(int(tok)) for tok in token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def verify_token_hash_parity(control_hash: str, candidate_hash: str, arm_id: str) -> bool:
    """Hard-fail if greedy token ID SHA-256 hashes differ between A and B arms."""
    if not control_hash or not candidate_hash:
        raise InvariantViolationError(
            "TOKEN_HASH_MISSING",
            f"Arm '{arm_id}' missing greedy token ID hash.",
        )
    if control_hash != candidate_hash:
        raise InvariantViolationError(
            "TOKEN_HASH_MISMATCH",
            f"Arm '{arm_id}' greedy token ID hash mismatch: control={control_hash} != candidate={candidate_hash}.",
        )
    return True


def parse_llvm_readelf_notes_scr(notes_text: str, source: str = "llvm-readelf --notes") -> ScrAuditResult:
    """Parse llvm-readelf --notes output and enforce SCR == 0 B for every kernel."""
    current_kernel = "<unknown>"
    kernels_checked = 0
    max_scratch = 0
    offenders: list[dict[str, Any]] = []

    for raw_line in notes_text.splitlines():
        line = raw_line.strip()
        kmatch = _RE_KERNEL_NAME.search(line)
        if kmatch:
            current_kernel = kmatch.group(1)
        smatch = _RE_SCRATCH_KV.search(line)
        if smatch:
            scr_bytes = int(smatch.group(1))
            kernels_checked += 1
            if scr_bytes > max_scratch:
                max_scratch = scr_bytes
            if scr_bytes > 0:
                offenders.append({"kernel": current_kernel, "scratch_bytes": scr_bytes})

    ok = len(offenders) == 0
    error = None
    if offenders:
        first = offenders[0]
        error = (
            f"SCR>0 detected in {len(offenders)} kernel(s); "
            f"first={first['kernel']} ({first['scratch_bytes']} B)."
        )
    return ScrAuditResult(
        ok=ok,
        source=source,
        kernels_checked=kernels_checked,
        max_scratch_bytes=max_scratch,
        offenders=offenders,
        error=error,
    )


def audit_rdna3_asm_disasm(
    disasm_text: str,
    *,
    source: str = "rdna3_disasm",
    required_mnemonics: Sequence[str] = REQUIRED_RDNA3_ISA_TOKENS_W6,
    forbidden_mnemonics: Sequence[str] = FORBIDDEN_RDNA3_ISA_TOKENS,
    required_patterns: Mapping[str, re.Pattern[str]] | None = None,
    forbidden_patterns: Mapping[str, re.Pattern[str]] | None = None,
) -> AsmDisasmAuditResult:
    """Audit gfx1101 disassembly for required RDNA3 inline-ASM tokens and reject forbidden ones."""
    counts: dict[str, int] = {}
    missing: list[str] = []
    for tok in required_mnemonics:
        pat = required_patterns.get(tok) if required_patterns else None
        if pat is None:
            pat = _compile_isa_pattern(tok)
        hit_count = len(pat.findall(disasm_text))
        counts[tok] = hit_count
        if hit_count == 0:
            missing.append(tok)

    forbidden_hits: dict[str, int] = {}
    if forbidden_patterns is not None:
        forb_items = list(forbidden_patterns.items())
    elif tuple(forbidden_mnemonics) == FORBIDDEN_RDNA3_ISA_TOKENS:
        forb_items = list(_RE_FORBIDDEN_ISA_DEFAULT.items())
    else:
        forb_items = [(tok, _compile_isa_pattern(tok)) for tok in forbidden_mnemonics]

    for tok, pat in forb_items:
        hit_count = len(pat.findall(disasm_text))
        if hit_count > 0:
            forbidden_hits[tok] = hit_count

    errors: list[str] = []
    if forbidden_hits:
        joined_forb = ", ".join(f"{k} (x{v})" for k, v in forbidden_hits.items())
        errors.append(f"Forbidden RDNA3 ISA instruction(s) detected: {joined_forb}.")
    if missing:
        errors.append(f"Missing required RDNA3 ISA mnemonic(s): {', '.join(missing)}.")

    ok = not forbidden_hits and not missing
    return AsmDisasmAuditResult(
        ok=ok,
        source=source,
        counts=counts,
        missing_mnemonics=missing,
        forbidden_hits=forbidden_hits,
        error=" ".join(errors) if errors else None,
    )


def run_llvm_readelf_scr_audit(elf_path: str | Path) -> ScrAuditResult:
    """Run `llvm-readelf --notes <elf_path>` and enforce SCR == 0 B."""
    path = Path(elf_path)
    if not path.is_file():
        return ScrAuditResult(ok=False, source=str(path), error=f"ELF binary not found: {path}")
    readelf = shutil.which("llvm-readelf")
    if readelf is None:
        return ScrAuditResult(ok=False, source=str(path), error="llvm-readelf not found in PATH.")
    proc = subprocess.run(
        [readelf, "--notes", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        return ScrAuditResult(
            ok=False,
            source=str(path),
            error=f"llvm-readelf failed (rc={proc.returncode}): {proc.stderr.strip()}",
        )
    return parse_llvm_readelf_notes_scr(proc.stdout, source=str(path))


# ---------------------------------------------------------------------------
# Delta calculation & measurement application
# ---------------------------------------------------------------------------

def compute_delta(
    reference_tok_s: float | None,
    candidate_tok_s: float | None,
    reference_ms: float | None = None,
    candidate_ms: float | None = None,
) -> dict[str, float | None]:
    """Compute exact tok/s and ms deltas against a reference without fabricating values."""
    d_tps: float | None = None
    d_pct: float | None = None
    d_ms: float | None = None
    if reference_tok_s is not None and candidate_tok_s is not None and reference_tok_s > 0.0:
        d_tps = round(candidate_tok_s - reference_tok_s, 4)
        d_pct = round((candidate_tok_s - reference_tok_s) / reference_tok_s * 100.0, 2)
    if reference_ms is not None and candidate_ms is not None:
        d_ms = round(candidate_ms - reference_ms, 4)
    return {"delta_tok_s": d_tps, "delta_pct": d_pct, "delta_ms": d_ms}


def apply_measurements(
    plan: Sequence[Any],
    measurements: Mapping[str, Mapping[str, Any]],
) -> list[Any]:
    """Attach real measured values and auto-compute deltas against ledger baselines."""
    for item in plan:
        meas = measurements.get(item.arm_id)
        if meas is None:
            continue
        c_tps = meas.get("control_tok_s")
        n_tps = meas.get("candidate_tok_s")
        c_ms = meas.get("control_ms")
        n_ms = meas.get("candidate_ms")
        item.control_tok_s = float(c_tps) if c_tps is not None else None
        item.candidate_tok_s = float(n_tps) if n_tps is not None else None
        item.control_ms = float(c_ms) if c_ms is not None else None
        item.candidate_ms = float(n_ms) if n_ms is not None else None

        if "swap_before" in meas and "swap_after" in meas:
            sb = tuple(int(x) for x in meas["swap_before"])
            sa = tuple(int(x) for x in meas["swap_after"])
            delta = check_swap_delta((sb[0], sb[1]), (sa[0], sa[1]))
            item.swap_delta = [delta[0], delta[1]]

        if "scr_max_bytes" in meas and meas["scr_max_bytes"] is not None:
            scr = int(meas["scr_max_bytes"])
            if scr > 0:
                raise InvariantViolationError(
                    "SCR_AUDIT_FAILED",
                    f"Arm '{item.arm_id}' reported SCR={scr} B (> 0).",
                )
            item.scr_max_bytes = scr

        if "control_token_ids" in meas and "candidate_token_ids" in meas:
            item.control_token_hash = hash_token_ids(meas["control_token_ids"])
            item.candidate_token_hash = hash_token_ids(meas["candidate_token_ids"])
            item.token_parity_ok = verify_token_hash_parity(
                item.control_token_hash,
                item.candidate_token_hash,
                item.arm_id,
            )

        base_d = compute_delta(
            item.baseline_tok_s,
            item.candidate_tok_s,
            item.baseline_ms,
            item.candidate_ms,
        )
        item.delta_vs_baseline_tok_s = base_d["delta_tok_s"]
        item.delta_vs_baseline_pct = base_d["delta_pct"]
        item.delta_vs_baseline_ms = base_d["delta_ms"]

        ctrl_d = compute_delta(item.control_tok_s, item.candidate_tok_s)
        item.delta_vs_control_tok_s = ctrl_d["delta_tok_s"]
        item.delta_vs_control_pct = ctrl_d["delta_pct"]
        item.status = "PASS"
    return list(plan)


# ---------------------------------------------------------------------------
# Command, ROCm verify plan, cumulative pair & ablation matrix builders
# ---------------------------------------------------------------------------

def build_arm_command(
    engine: str,
    *,
    default_context: int,
    include_lora: bool = False,
    swift_bin: str = "build-rx7800xt-fast/strata",
    glimmer_bin: str = "build-rx7800xt-fast/strata-glimmer",
    swift_model: str = "<SWIFT_GGUF>",
    glimmer_model: str = "<GLIMMER_GGUF>",
    glimmer_drafter: str = "<DFLASH2_GGUF>",
    glimmer_lora: str = "<FABLE_CODER_LORA>",
    prompt_file: str = "<PROMPT_FILE>",
) -> list[str]:
    """Construct the exact command line for Swift or Glimmer (never mix)."""
    if engine == "swift":
        return [
            swift_bin,
            "--model",
            swift_model,
            "--tokens-file",
            prompt_file,
            "--ctx",
            str(default_context),
        ]
    if engine == "glimmer":
        cmd = [
            glimmer_bin,
            "--model",
            glimmer_model,
            "--drafter",
            glimmer_drafter,
            "--prompt",
            prompt_file,
            "--ctx",
            str(default_context),
        ]
        if include_lora:
            cmd.extend(["--lora", glimmer_lora])
        return cmd
    raise InvariantViolationError("FORBIDDEN_ENGINE_MIX", f"Unsupported engine '{engine}'.")


def build_rocm_verify_plan(
    repo_root: Path | None = None,
    *,
    anchor_file: str | Path | None = None,
    verify_tool: str = ROCM102_ASM_VERIFY_TOOL,
    required_isa: Sequence[str] = REQUIRED_RDNA3_ISA_TOKENS_W6,
    forbidden_isa: Sequence[str] = FORBIDDEN_RDNA3_ISA_TOKENS,
) -> dict[str, Any]:
    """Integrate `tools/rx7800xt_rocm102_asm_verify.py --rocm-compile` into the JSON plan."""
    if repo_root is not None:
        root = repo_root
    elif anchor_file is not None:
        root = Path(anchor_file).resolve().parents[1]
    else:
        root = Path(__file__).resolve().parents[1]
    verify_path = root / verify_tool
    present = verify_path.is_file()
    return {
        "tool": verify_tool,
        "command": ["python3", verify_tool, "--rocm-compile"],
        "command_shell": f"python3 {verify_tool} --rocm-compile",
        "present": present,
        "status": "READY" if present else "EXTERNAL_TOOL_PENDING",
        "required_isa": list(required_isa),
        "forbidden_isa": list(forbidden_isa),
        "scr_max_bytes": 0,
    }


def build_cumulative_pairs(
    all_arms: Sequence[Any],
    *,
    engine: str = "all",
    pair_suffix: str,
    waves: Sequence[int],
    base_env: Mapping[str, str] | None = None,
    swift_bin: str = "build-rx7800xt-fast/strata",
    glimmer_bin: str = "build-rx7800xt-fast/strata-glimmer",
    swift_model: str = "<SWIFT_GGUF>",
    glimmer_model: str = "<GLIMMER_GGUF>",
    glimmer_drafter: str = "<DFLASH2_GGUF>",
    glimmer_lora: str = "<FABLE_CODER_LORA>",
    prompt_file: str = "<PROMPT_FILE>",
) -> list[dict[str, Any]]:
    """Build cumulative ALL-ON vs ALL-OFF baseline comparison pairs per engine."""
    import os

    env_in = dict(os.environ if base_env is None else base_env)
    assert_no_mix_references(all_arms)
    engines_to_build = ALLOWED_ENGINES if engine.strip().lower() == "all" else (engine.strip().lower(),)
    pairs: list[dict[str, Any]] = []
    for eng in engines_to_build:
        eng_arms = [a for a in all_arms if a.engine == eng]
        if not eng_arms:
            continue
        all_off_overrides = {a.env_var: "0" for a in eng_arms}
        all_on_overrides = {a.env_var: "1" for a in eng_arms}
        off_env = enforce_locked_env(env_in, all_off_overrides)
        on_env = enforce_locked_env(env_in, all_on_overrides)
        keys = (*LOCKED_ENV_INVARIANTS.keys(), *(a.env_var for a in eng_arms))
        cmd = build_arm_command(
            eng,
            default_context=4096 if eng == "swift" else 262144,
            include_lora=(eng == "glimmer"),
            swift_bin=swift_bin,
            glimmer_bin=glimmer_bin,
            swift_model=swift_model,
            glimmer_model=glimmer_model,
            glimmer_drafter=glimmer_drafter,
            glimmer_lora=glimmer_lora,
            prompt_file=prompt_file,
        )
        assert_no_mix_references(eng_arms, [cmd])
        pairs.append(
            {
                "pair_id": f"{eng}_{pair_suffix}",
                "engine": eng,
                "arm_count": len(eng_arms),
                "waves": list(waves),
                "env_vars": [a.env_var for a in eng_arms],
                "all_off_env": {k: off_env[k] for k in keys},
                "all_on_env": {k: on_env[k] for k in keys},
                "command": cmd,
                "status": "PLANNED",
                "all_off_tok_s": None,
                "all_on_tok_s": None,
                "delta_tok_s": None,
                "delta_pct": None,
            }
        )
    return pairs


def build_ablation_matrix(
    selected_arms: Sequence[Any],
    full_pool: Sequence[Any],
    *,
    base_env: Mapping[str, str] | None = None,
    include_source_fields: bool = False,
) -> list[dict[str, Any]]:
    """Build single-arm leave-one-out ablation matrix across the full cumulative pool."""
    import os

    env_in = dict(os.environ if base_env is None else base_env)
    assert_no_mix_references(selected_arms)
    full_on = {a.env_var: "1" for a in full_pool}
    on_env = enforce_locked_env(env_in, full_on)
    rows: list[dict[str, Any]] = []
    for target in selected_arms:
        loo = dict(full_on)
        loo[target.env_var] = "0"
        loo_env = enforce_locked_env(env_in, loo)
        row: dict[str, Any] = {
            "ablation_id": f"ablate_{target.arm_id}",
            "arm_id": target.arm_id,
            "wave": target.wave,
            "engine": target.engine,
            "target_env_var": target.env_var,
        }
        if include_source_fields:
            row["source_repo"] = getattr(target, "source_repo", None)
            row["source_commit"] = getattr(target, "source_commit", None)
        row.update(
            {
                "leave_one_out_value": loo_env[target.env_var],
                "all_on_value": on_env[target.env_var],
                "other_arms_on_count": len(full_pool) - 1,
                "locked_invariants": dict(LOCKED_ENV_INVARIANTS),
                "status": "PLANNED",
                "loo_tok_s": None,
                "all_on_tok_s": None,
                "delta_tok_s": None,
            }
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Output & CLI helpers
# ---------------------------------------------------------------------------

def write_optional_outputs(report: Mapping[str, Any], md: str, json_out: str, md_out: str) -> None:
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out:
        Path(md_out).write_text(md, encoding="utf-8")


def build_base_arg_parser(
    description: str,
    *,
    include_audit_asm: bool = False,
    include_cumulative: bool = False,
    include_ablation: bool = False,
    include_rocm_verify: bool = False,
) -> argparse.ArgumentParser:
    """Create standard ArgumentParser with all shared RX 7800 XT orchestrator flags."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dry-run", action="store_true", help="Emit validated A/B plan without running GPU binaries.")
    parser.add_argument("--self-test", action="store_true", help="Run embedded synthetic unit tests.")
    parser.add_argument("--engine", default="all", help="Target engine: swift, glimmer, or all (mix forbidden).")
    parser.add_argument("--json-out", default="", help="Optional path to write structured JSON report.")
    parser.add_argument("--markdown-out", default="", help="Optional path to write Markdown ledger table.")
    parser.add_argument("--measurements-json", default="", help="Optional JSON file with measured GPU results.")
    parser.add_argument("--audit-scr", default="", help="Path to ELF binary for llvm-readelf --notes SCR == 0 B audit.")
    if include_audit_asm:
        parser.add_argument("--audit-asm", default="", help="Path to gfx1101 disassembly file for RDNA3 ISA audit.")
    if include_cumulative:
        parser.add_argument("--cumulative", action="store_true", help="Include cumulative ALL-ON vs ALL-OFF pair(s).")
    if include_ablation:
        parser.add_argument("--ablation", action="store_true", help="Emit leave-one-out single-arm ablation matrix.")
    if include_rocm_verify:
        parser.add_argument("--rocm-verify", action="store_true", help="Include rocm102 ASM verification plan.")
    parser.add_argument("--swift-bin", default="build-rx7800xt-fast/strata")
    parser.add_argument("--glimmer-bin", default="build-rx7800xt-fast/strata-glimmer")
    parser.add_argument("--swift-model", default="<SWIFT_GGUF>")
    parser.add_argument("--glimmer-model", default="<GLIMMER_GGUF>")
    parser.add_argument("--glimmer-drafter", default="<DFLASH2_GGUF>")
    parser.add_argument("--glimmer-lora", default="<FABLE_CODER_LORA>")
    parser.add_argument("--prompt-file", default="<PROMPT_FILE>")
    return parser
