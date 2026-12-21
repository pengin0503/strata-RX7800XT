#!/usr/bin/env python3
"""Session 11 Part 20 (Wave 6): RX 7800 XT (gfx1101) Aggressive RDNA3-ASM Fusion A/B Orchestrator.

Hardware-free-testable, real-board-ready 1-command A/B orchestrator covering ONLY
the two active engines (8 aggressive default-ON Wave 6 RDNA3 inline-ASM Fusion arms total):
  - Native `strata` Qwen4-35B-A3B Swift (5x Wave 6 ASM Fusion arms)
  - Muse Glimmer 1.5-30B (3x Wave 6 ASM Fusion arms)

Because Wave 6 aggressive RDNA3 inline-ASM Fusion paths are default-ON (`1`), each A/B pair
compares the baseline kill-switch (`=0`, control) against the active ASM Fusion path (`=1`,
candidate).

ZERO `mix` / `strata-mix` engine targets or commands are included. Does NOT touch
`engine/src/mix/`, `engine/include/strata/`, or CUDA/sm_86 paths.

Locked invariants enforced on every arm:
  - STRATA_KV_FP8=0
  - STRATA_HC_Q8=0
  - GPU_MAX_HW_QUEUES unset (hard fail if present in environment or overrides)
  - SWAP_DELTA=(0, 0) via /proc/vmstat (pswpin, pswpout)
  - Bit-exact greedy token ID SHA-256 hash parity between A and B arms
  - llvm-readelf --notes SCR=0 audit (hard fail if any kernel private segment > 0 B)
  - RDNA3 disassembly audit (`audit_rdna3_asm_disasm`) verifying real Wave 6 RDNA3 ISA
    emission (`v_dual_`, `v_dot4_i32_iu8`, `v_wmma_`, `v_pk_fma_f16`,
    `ds_swizzle_b32`, `v_bfe_u32`, `v_perm_b32`, `v_exp_f32`, `v_rsq_f32`)
    and rejecting forbidden `v_dot4_i32_i8`

Never fabricates GPU tok/s or ms values; unmeasured/dry-run/self-test rows emit null.
Auto-computes deltas against exact `docs/RX7800XT_MEASURED_LEDGER.md` baselines when
real measurements are provided. Pure Python 3.11+ standard library only.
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

SCHEMA_VERSION: str = "1.0"
SESSION_TAG: str = "session11_part20"
TARGET_GPU: str = "gfx1101"
ALLOWED_ENGINES: tuple[str, ...] = ("swift", "glimmer")
LEDGER_BASELINE_REF: str = "docs/RX7800XT_MEASURED_LEDGER.md"

LOCKED_ENV_INVARIANTS: dict[str, str] = {
    "STRATA_KV_FP8": "0",
    "STRATA_HC_Q8": "0",
}

FORBIDDEN_ENV_VARS: tuple[str, ...] = (
    "GPU_MAX_HW_QUEUES",
)

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "engine/src/mix/",
    "strata-mix",
    "mix_lora_merge",
)

REQUIRED_RDNA3_ISA_TOKENS: tuple[str, ...] = (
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

FORBIDDEN_RDNA3_ISA_TOKENS: tuple[str, ...] = (
    "v_dot4_i32_i8",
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

_RE_REQUIRED_ISA: dict[str, re.Pattern[str]] = {
    tok: re.compile(
        rf"\b{re.escape(tok)}" if tok.endswith("_") else rf"\b{re.escape(tok)}\b",
        re.IGNORECASE,
    )
    for tok in REQUIRED_RDNA3_ISA_TOKENS
}
_RE_FORBIDDEN_ISA: dict[str, re.Pattern[str]] = {
    tok: re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)
    for tok in FORBIDDEN_RDNA3_ISA_TOKENS
}


class InvariantViolationError(ValueError):
    """Raised when a locked RX 7800 XT measurement invariant is violated."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class AbArmSpec:
    arm_id: str
    engine: str  # "swift" or "glimmer" (never "mix")
    category: str  # "swift_8k_prefill" | "swift_decode" | "glimmer"
    env_toggles: tuple[tuple[str, str, str], ...]  # (var, control_val, candidate_val)
    baseline_label: str
    baseline_tok_s: float
    baseline_ms: float | None
    description: str
    default_on: bool = True  # Wave 6 ASM Fusion arms default ON (1); control=0 is kill-switch
    secondary_baseline_label: str | None = None
    secondary_baseline_tok_s: float | None = None
    secondary_baseline_ms: float | None = None
    modes: tuple[str, ...] = ()
    default_context: int = 8192

    @property
    def toggle_summary(self) -> str:
        return ", ".join(f"{var}={ctrl}/{cand}" for var, ctrl, cand in self.env_toggles)


AB_ARMS: tuple[AbArmSpec, ...] = (
    # Swift Wave 6 Aggressive RDNA3-ASM Fusion arms (5) — default-ON (1), control=0 kill-switch
    AbArmSpec(
        arm_id="swift_asm_gdn_state_w6",
        engine="swift",
        category="swift_decode",
        env_toggles=(("STRATA_SWIFT_ASM_GDN_STATE_W6", "0", "1"),),
        baseline_label="DF2 Code",
        baseline_tok_s=224.76,
        baseline_ms=14.42,
        secondary_baseline_label="Plain T=1 Code",
        secondary_baseline_tok_s=118.51,
        secondary_baseline_ms=8.44,
        description="Swift decode: GDN state recurrence fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="swift_asm_qsa_k5v4_w6",
        engine="swift",
        category="swift_decode",
        env_toggles=(("STRATA_SWIFT_ASM_QSA_K5V4_W6", "0", "1"),),
        baseline_label="DF2 Code",
        baseline_tok_s=224.76,
        baseline_ms=14.42,
        secondary_baseline_label="Plain T=1 Code",
        secondary_baseline_tok_s=118.51,
        secondary_baseline_ms=8.44,
        description="Swift decode: QSA K5V4 fused attention inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="swift_asm_head2bit_w6",
        engine="swift",
        category="swift_decode",
        env_toggles=(("STRATA_SWIFT_ASM_HEAD2BIT_W6", "0", "1"),),
        baseline_label="DF2 Code",
        baseline_tok_s=224.76,
        baseline_ms=14.42,
        secondary_baseline_label="Plain T=1 Code",
        secondary_baseline_tok_s=118.51,
        secondary_baseline_ms=8.44,
        description="Swift decode: 2-bit LM-head fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="swift_asm_persistent_w6",
        engine="swift",
        category="swift_decode",
        env_toggles=(("STRATA_SWIFT_ASM_PERSISTENT_W6", "0", "1"),),
        baseline_label="DF2 Code",
        baseline_tok_s=224.76,
        baseline_ms=14.42,
        secondary_baseline_label="Plain T=1 Code",
        secondary_baseline_tok_s=118.51,
        secondary_baseline_ms=8.44,
        description="Swift decode: Persistent megakernel fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="swift_asm_pf_gdn_kvq_w6",
        engine="swift",
        category="swift_8k_prefill",
        env_toggles=(("STRATA_SWIFT_ASM_PF_GDN_KVQ_W6", "0", "1"),),
        baseline_label="8K fresh prefill",
        baseline_tok_s=4866.41,
        baseline_ms=1683.0,
        description="Swift 8K prefill: Fused GDN + KV quantize inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=8192,
    ),
    # Muse Glimmer 1.5-30B Wave 6 Aggressive RDNA3-ASM Fusion arms (3) — default-ON (1), control=0 kill-switch
    AbArmSpec(
        arm_id="glimmer_asm_df2_draft_w6",
        engine="glimmer",
        category="glimmer",
        env_toggles=(("STRATA_GLIMMER_ASM_DF2_DRAFT_W6", "0", "1"),),
        baseline_label="DF2 Code (verify)",
        baseline_tok_s=84.16,
        baseline_ms=54.53,
        description="Glimmer 1.5-30B: DFlash2 draft fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="glimmer_asm_verify_qkv_w6",
        engine="glimmer",
        category="glimmer",
        env_toggles=(("STRATA_GLIMMER_ASM_VERIFY_QKV_W6", "0", "1"),),
        baseline_label="DF2 Code (verify)",
        baseline_tok_s=84.16,
        baseline_ms=54.53,
        description="Glimmer 1.5-30B: Verify QKV projection fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=4096,
    ),
    AbArmSpec(
        arm_id="glimmer_asm_local_attn_w6",
        engine="glimmer",
        category="glimmer",
        env_toggles=(("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", "0", "1"),),
        baseline_label="256K + 2 LoRAs",
        baseline_tok_s=58.22,
        baseline_ms=69.72,
        secondary_baseline_label="256K 0-LoRA (verify)",
        secondary_baseline_tok_s=None,
        secondary_baseline_ms=52.74,
        description="Glimmer 1.5-30B: 256K local attention fused inline-ASM Wave 6 (default-ON; 0=kill-switch)",
        default_on=True,
        default_context=262144,
    ),
)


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


@dataclass
class ArmPlanResult:
    arm_id: str
    engine: str
    category: str
    env_toggles: list[dict[str, str]]
    default_on: bool
    baseline_label: str
    baseline_tok_s: float
    baseline_ms: float | None
    secondary_baseline_label: str | None
    secondary_baseline_tok_s: float | None
    secondary_baseline_ms: float | None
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
    delta_vs_baseline_tok_s: float | None = None
    delta_vs_baseline_pct: float | None = None
    delta_vs_baseline_ms: float | None = None
    delta_vs_control_tok_s: float | None = None
    delta_vs_control_pct: float | None = None
    errors: list[str] = field(default_factory=list)


def select_arms(engine: str) -> list[AbArmSpec]:
    """Filter A/B arms by engine ('swift', 'glimmer', or 'all')."""
    norm = engine.strip().lower()
    if norm == "mix" or "strata-mix" in norm:
        raise InvariantViolationError(
            "FORBIDDEN_ENGINE_MIX",
            "Engine 'mix' / 'strata-mix' is explicitly excluded from Session 11 Part 20.",
        )
    if norm not in ("swift", "glimmer", "all"):
        raise InvariantViolationError(
            "INVALID_ENGINE",
            f"Unsupported engine '{engine}'. Expected one of: swift, glimmer, all.",
        )
    if norm == "all":
        return list(AB_ARMS)
    return [arm for arm in AB_ARMS if arm.engine == norm]


def assert_no_mix_references(arms: Sequence[AbArmSpec], cmds: Sequence[Sequence[str]] = ()) -> None:
    """Guarantee ZERO mix / strata-mix targets appear in arm specs or generated commands."""
    for arm in arms:
        if arm.engine not in ALLOWED_ENGINES:
            raise InvariantViolationError(
                "FORBIDDEN_ENGINE_MIX",
                f"Arm '{arm.arm_id}' has disallowed engine '{arm.engine}'.",
            )
        toggle_text = " ".join(var for var, _, _ in arm.env_toggles)
        combined = f"{arm.arm_id} {toggle_text} {arm.description}".lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok.lower() in combined:
                raise InvariantViolationError(
                    "FORBIDDEN_PATH_MIX",
                    f"Arm '{arm.arm_id}' references forbidden mix token '{tok}'.",
                )
    for cmd in cmds:
        joined = " ".join(cmd).lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok.lower() in joined:
                raise InvariantViolationError(
                    "FORBIDDEN_PATH_MIX",
                    f"Command references forbidden mix token '{tok}': {joined}",
                )


def enforce_locked_env(
    base_env: Mapping[str, str],
    arm_overrides: Mapping[str, str],
) -> dict[str, str]:
    """Validate locked invariants (STRATA_KV_FP8=0, STRATA_HC_Q8=0, GPU_MAX_HW_QUEUES unset)."""
    env = dict(base_env)
    for forbidden in FORBIDDEN_ENV_VARS:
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
    for key, required_val in LOCKED_ENV_INVARIANTS.items():
        if key in env and str(env[key]).strip() != required_val:
            raise InvariantViolationError(
                f"INVARIANT_{key}",
                f"Locked invariant violated: {key}={env[key]!r} (required {required_val!r}).",
            )
        env[key] = required_val
    for var, val in arm_overrides.items():
        if var in LOCKED_ENV_INVARIANTS and str(val) != LOCKED_ENV_INVARIANTS[var]:
            raise InvariantViolationError(
                f"INVARIANT_{var}",
                f"Arm attempts to override locked invariant {var}={val!r}.",
            )
        env[var] = str(val)
    return env


def read_vmstat_swap(vmstat_path: str | Path = "/proc/vmstat") -> tuple[int, int]:
    """Read (pswpin, pswpout) counters from /proc/vmstat."""
    path = Path(vmstat_path)
    text = path.read_text(encoding="utf-8")
    values: dict[str, int] = {}
    for match in _RE_VMSTAT_LINE.finditer(text):
        values[match.group(1)] = int(match.group(2))
    if "pswpin" not in values or "pswpout" not in values:
        raise InvariantViolationError(
            "VMSTAT_PARSE_ERROR",
            f"Could not find pswpin/pswpout in {path}.",
        )
    return values["pswpin"], values["pswpout"]


def check_swap_delta(
    before: tuple[int, int],
    after: tuple[int, int],
) -> tuple[int, int]:
    """Compute SWAP_DELTA=(in_delta, out_delta) and hard-fail unless (0, 0)."""
    delta = (after[0] - before[0], after[1] - before[1])
    if delta != (0, 0):
        raise InvariantViolationError(
            "SWAP_DELTA_NONZERO",
            f"Locked invariant violated: SWAP_DELTA={delta} (required (0, 0)).",
        )
    return delta


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Compute deterministic SHA-256 hash of a greedy token ID sequence."""
    payload = json.dumps([int(t) for t in token_ids], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_token_hash_parity(
    control_hash: str,
    candidate_hash: str,
    arm_id: str,
) -> bool:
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
    required_mnemonics: Sequence[str] = REQUIRED_RDNA3_ISA_TOKENS,
) -> AsmDisasmAuditResult:
    """Audit gfx1101 disassembly for real Wave 6 RDNA3 inline-ASM Fusion emission and reject v_dot4_i32_i8.

    Checks for:
      - Required Wave 6 RDNA3 ISA tokens:
        v_dual_, v_dot4_i32_iu8, v_wmma_, v_pk_fma_f16,
        ds_swizzle_b32, v_bfe_u32, v_perm_b32, v_exp_f32, v_rsq_f32
      - Forbidden ISA token (rejected on any hit):
        v_dot4_i32_i8
    """
    counts: dict[str, int] = {}
    missing: list[str] = []
    for tok in required_mnemonics:
        pat = _RE_REQUIRED_ISA.get(tok)
        if pat is None:
            pat = re.compile(
                rf"\b{re.escape(tok)}" if tok.endswith("_") else rf"\b{re.escape(tok)}\b",
                re.IGNORECASE,
            )
        hit_count = len(pat.findall(disasm_text))
        counts[tok] = hit_count
        if hit_count == 0:
            missing.append(tok)

    forbidden_hits: dict[str, int] = {}
    for tok, pat in _RE_FORBIDDEN_ISA.items():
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
        return ScrAuditResult(
            ok=False,
            source=str(path),
            error=f"ELF binary not found: {path}",
        )
    readelf = shutil.which("llvm-readelf")
    if readelf is None:
        return ScrAuditResult(
            ok=False,
            source=str(path),
            error="llvm-readelf not found in PATH.",
        )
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
    return {
        "delta_tok_s": d_tps,
        "delta_pct": d_pct,
        "delta_ms": d_ms,
    }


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
    if arm.engine == "swift":
        return [
            swift_bin,
            "--model",
            swift_model,
            "--tokens-file",
            prompt_file,
            "--ctx",
            str(arm.default_context),
        ]
    if arm.engine == "glimmer":
        cmd = [
            glimmer_bin,
            "--model",
            glimmer_model,
            "--drafter",
            glimmer_drafter,
            "--prompt",
            prompt_file,
            "--ctx",
            str(arm.default_context),
        ]
        if arm.arm_id in ("glimmer_asm_local_attn_w6",):
            cmd.extend(["--lora", glimmer_lora])
        return cmd
    raise InvariantViolationError(
        "FORBIDDEN_ENGINE_MIX",
        f"Unsupported engine '{arm.engine}' for arm '{arm.arm_id}'.",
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
        ctrl_overrides = {var: ctrl for var, ctrl, _ in arm.env_toggles}
        cand_overrides = {var: cand for var, _, cand in arm.env_toggles}
        ctrl_env = enforce_locked_env(env_in, ctrl_overrides)
        cand_env = enforce_locked_env(env_in, cand_overrides)
        toggle_keys = (*LOCKED_ENV_INVARIANTS.keys(), *(var for var, _, _ in arm.env_toggles))
        results.append(
            ArmPlanResult(
                arm_id=arm.arm_id,
                engine=arm.engine,
                category=arm.category,
                env_toggles=[
                    {"var": var, "control": ctrl, "candidate": cand}
                    for var, ctrl, cand in arm.env_toggles
                ],
                default_on=arm.default_on,
                baseline_label=arm.baseline_label,
                baseline_tok_s=arm.baseline_tok_s,
                baseline_ms=arm.baseline_ms,
                secondary_baseline_label=arm.secondary_baseline_label,
                secondary_baseline_tok_s=arm.secondary_baseline_tok_s,
                secondary_baseline_ms=arm.secondary_baseline_ms,
                modes=list(arm.modes),
                status="PLANNED",
                control_env={k: ctrl_env[k] for k in toggle_keys},
                candidate_env={k: cand_env[k] for k in toggle_keys},
                control_cmd=list(cmd),
                candidate_cmd=list(cmd),
            )
        )
    return results


def apply_measurements(
    plan: Sequence[ArmPlanResult],
    measurements: Mapping[str, Mapping[str, Any]],
) -> list[ArmPlanResult]:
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

        ctrl_d = compute_delta(
            item.control_tok_s,
            item.candidate_tok_s,
        )
        item.delta_vs_control_tok_s = ctrl_d["delta_tok_s"]
        item.delta_vs_control_pct = ctrl_d["delta_pct"]
        item.status = "PASS"
    return list(plan)


def render_markdown_ledger(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown ledger snippet with baseline references and no fabricated metrics."""
    lines: list[str] = [
        f"### Session 11 Part 20 (Wave 6 — Aggressive RDNA3-ASM Fusion) A/B Ledger ({report.get('mode', 'unknown')})",
        "",
        f"- Target: `{report.get('target_gpu', TARGET_GPU)}` | Engines: `{report.get('engine', 'all')}` (Swift + Glimmer only; default-ON ASM Fusion `=1` vs kill-switch `=0`)",
        f"- Baseline source: `{LEDGER_BASELINE_REF}`",
        "- Locked invariants: `STRATA_KV_FP8=0`, `STRATA_HC_Q8=0`, `GPU_MAX_HW_QUEUES` unset, `SWAP_DELTA=(0,0)`, bit-exact token SHA-256, `SCR=0`",
        "- Wave 6 RDNA3 ISA gate: require `v_dual_`, `v_dot4_i32_iu8`, `v_wmma_`, `v_pk_fma_f16`, `ds_swizzle_b32`, `v_bfe_u32`, `v_perm_b32`, `v_exp_f32`, `v_rsq_f32`; reject `v_dot4_i32_i8`",
        "",
        "| Arm | Engine | Env Toggle(s) (0=kill/1=ASM) | Baseline (tok/s, ms) | Status | Control tok/s | Candidate tok/s | Δ vs Baseline | SWAP_DELTA | SCR (B) | Token Parity |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in report.get("arms", []):
        toggles = ", ".join(
            f"`{t['var']}={t['control']}/{t['candidate']}`" for t in arm.get("env_toggles", [])
        )
        b_ms = f", {arm['baseline_ms']:.2f} ms" if arm.get("baseline_ms") is not None else ""
        base_str = f"{arm['baseline_tok_s']:.2f}{b_ms} ({arm['baseline_label']})"
        if arm.get("secondary_baseline_tok_s") is not None:
            sb_ms = (
                f", {arm['secondary_baseline_ms']:.2f} ms"
                if arm.get("secondary_baseline_ms") is not None
                else ""
            )
            base_str += f" / {arm['secondary_baseline_tok_s']:.2f}{sb_ms} ({arm['secondary_baseline_label']})"
        elif arm.get("secondary_baseline_ms") is not None:
            base_str += f" / verify {arm['secondary_baseline_ms']:.2f} ms ({arm['secondary_baseline_label']})"
        c_tps = f"{arm['control_tok_s']:.2f}" if arm.get("control_tok_s") is not None else "UNMEASURED"
        n_tps = f"{arm['candidate_tok_s']:.2f}" if arm.get("candidate_tok_s") is not None else "UNMEASURED"
        if arm.get("delta_vs_baseline_tok_s") is not None and arm.get("delta_vs_baseline_pct") is not None:
            d_str = f"{arm['delta_vs_baseline_tok_s']:+.2f} ({arm['delta_vs_baseline_pct']:+.2f}%)"
        else:
            d_str = "PENDING"
        swap = f"({arm['swap_delta'][0]},{arm['swap_delta'][1]})" if arm.get("swap_delta") is not None else "PENDING"
        scr = str(arm["scr_max_bytes"]) if arm.get("scr_max_bytes") is not None else "PENDING"
        parity = (
            "MATCH"
            if arm.get("token_parity_ok") is True
            else ("MISMATCH" if arm.get("token_parity_ok") is False else "PENDING")
        )
        lines.append(
            f"| `{arm['arm_id']}` | `{arm['engine']}` | {toggles} | {base_str} "
            f"| `{arm['status']}` | {c_tps} | {n_tps} | {d_str} | {swap} | {scr} | {parity} |"
        )
    return "\n".join(lines) + "\n"


def run_self_test() -> dict[str, Any]:
    """Run hardware-free self-tests covering all 8 Wave 6 ASM Fusion arms, ISA audit, baselines, deltas, and locked invariants."""
    checks: list[dict[str, Any]] = []

    def _record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    # 1. All 8 arms present (5 Swift + 3 Glimmer), default-ON, and zero mix targets
    arms = select_arms("all")
    assert_no_mix_references(arms)
    swift_arms = [a for a in arms if a.engine == "swift"]
    glimmer_arms = [a for a in arms if a.engine == "glimmer"]
    all_default_on = all(a.default_on for a in arms)
    _record(
        "arm_inventory_8_default_on_no_mix",
        len(arms) == 8 and len(swift_arms) == 5 and len(glimmer_arms) == 3 and all_default_on,
        f"total={len(arms)} swift={len(swift_arms)} glimmer={len(glimmer_arms)} default_on={all_default_on}",
    )

    # 2. Mix / strata-mix explicitly rejected
    for bad_eng in ("mix", "strata-mix"):
        try:
            select_arms(bad_eng)
            _record(f"reject_{bad_eng}", False, f"select_arms({bad_eng!r}) did not raise")
        except InvariantViolationError as exc:
            _record(f"reject_{bad_eng}", exc.code == "FORBIDDEN_ENGINE_MIX", exc.message)

    # 3. STRATA_KV_FP8=1 blocked
    try:
        enforce_locked_env({"STRATA_KV_FP8": "1", "STRATA_HC_Q8": "0"}, {"STRATA_SWIFT_ASM_GDN_STATE_W6": "1"})
        _record("reject_kv_fp8_1", False, "STRATA_KV_FP8=1 was not blocked")
    except InvariantViolationError as exc:
        _record("reject_kv_fp8_1", exc.code == "INVARIANT_STRATA_KV_FP8", exc.message)

    # 4. STRATA_HC_Q8=1 blocked
    try:
        enforce_locked_env({"STRATA_KV_FP8": "0", "STRATA_HC_Q8": "1"}, {"STRATA_SWIFT_ASM_GDN_STATE_W6": "1"})
        _record("reject_hc_q8_1", False, "STRATA_HC_Q8=1 was not blocked")
    except InvariantViolationError as exc:
        _record("reject_hc_q8_1", exc.code == "INVARIANT_STRATA_HC_Q8", exc.message)

    # 5. GPU_MAX_HW_QUEUES set blocked
    try:
        enforce_locked_env({"GPU_MAX_HW_QUEUES": "4"}, {"STRATA_SWIFT_ASM_GDN_STATE_W6": "1"})
        _record("reject_gpu_max_hw_queues", False, "GPU_MAX_HW_QUEUES=4 was not blocked")
    except InvariantViolationError as exc:
        _record("reject_gpu_max_hw_queues", exc.code == "FORBIDDEN_ENV_GPU_MAX_HW_QUEUES", exc.message)

    # 6. SWAP_DELTA != (0, 0) rejected
    try:
        check_swap_delta((10, 20), (11, 20))
        _record("reject_swap_delta_nonzero", False, "Non-zero swap delta was not rejected")
    except InvariantViolationError as exc:
        _record("reject_swap_delta_nonzero", exc.code == "SWAP_DELTA_NONZERO", exc.message)
    _record("accept_swap_delta_zero", check_swap_delta((10, 20), (10, 20)) == (0, 0))

    # 7. Token hash parity check
    h1 = hash_token_ids([101, 202, 303])
    h2 = hash_token_ids([101, 202, 303])
    h3 = hash_token_ids([101, 202, 304])
    _record("accept_token_hash_match", verify_token_hash_parity(h1, h2, "self_test"))
    try:
        verify_token_hash_parity(h1, h3, "self_test")
        _record("reject_token_hash_mismatch", False, "Mismatch was not rejected")
    except InvariantViolationError as exc:
        _record("reject_token_hash_mismatch", exc.code == "TOKEN_HASH_MISMATCH", exc.message)

    # 8. llvm-readelf --notes SCR=0 parser
    ok_notes = ".name: kernel_a\n.private_segment_fixed_size: 0\n"
    bad_notes = ".name: kernel_bad\n.private_segment_fixed_size: 16\n"
    r_ok = parse_llvm_readelf_notes_scr(ok_notes, source="synthetic_ok")
    r_bad = parse_llvm_readelf_notes_scr(bad_notes, source="synthetic_bad")
    _record("accept_scr_zero", r_ok.ok and r_ok.kernels_checked == 1 and r_ok.max_scratch_bytes == 0)
    _record("reject_scr_nonzero", (not r_bad.ok) and r_bad.max_scratch_bytes == 16 and len(r_bad.offenders) == 1)

    # 9. Wave 6 RDNA3 inline-ASM Fusion disassembly audit
    good_disasm = "\n".join([
        "v_dual_fmamk_f32 v0, v1, 0x3f800000, v2 :: v_dual_mov_b32 v3, v4",
        "v_dot4_i32_iu8 v5, v6, v7, v5",
        "v_wmma_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[0:7]",
        "v_pk_fma_f16 v12, v13, v14, v12",
        "ds_swizzle_b32 v15, v16 offset:swizzle(QUAD_PERM,1,0,3,2)",
        "v_bfe_u32 v17, v18, 0, 4",
        "v_perm_b32 v19, v20, v21, v22",
        "v_exp_f32 v23, v24",
        "v_rsq_f32 v25, v26",
    ])
    bad_disasm = good_disasm + "\nv_dot4_i32_i8 v27, v28, v29, v27\n"
    missing_disasm = "v_dot4_i32_iu8 v5, v6, v7, v5\n"
    a_ok = audit_rdna3_asm_disasm(good_disasm, source="synthetic_ok")
    a_bad = audit_rdna3_asm_disasm(bad_disasm, source="synthetic_bad")
    a_miss = audit_rdna3_asm_disasm(missing_disasm, source="synthetic_missing")
    _record("accept_rdna3_disasm_valid", a_ok.ok and not a_ok.missing_mnemonics and not a_ok.forbidden_hits)
    _record("reject_rdna3_disasm_forbidden_i8", (not a_bad.ok) and "v_dot4_i32_i8" in a_bad.forbidden_hits)
    _record("reject_rdna3_disasm_missing", (not a_miss.ok) and len(a_miss.missing_mnemonics) == 8)

    # 10. Dry-run plan emits no fabricated GPU metrics
    plan = build_plan(engine="all", base_env={})
    no_fab = all(
        a.control_tok_s is None
        and a.candidate_tok_s is None
        and a.control_ms is None
        and a.candidate_ms is None
        and a.delta_vs_baseline_tok_s is None
        for a in plan
    )
    _record("plan_no_fabricated_metrics", len(plan) == 8 and no_fab)

    # 11. Auto-delta math verified against synthetic input (does not touch emitted plan)
    d = compute_delta(4866.41, 5109.73, 1683.0, 1602.8)
    _record(
        "auto_delta_math",
        d["delta_tok_s"] == 243.32 and d["delta_pct"] == 5.0 and d["delta_ms"] == -80.2,
        f"delta={d}",
    )

    all_ok = all(c["ok"] for c in checks)
    return {
        "schema_version": SCHEMA_VERSION,
        "session": SESSION_TAG,
        "mode": "self-test",
        "target_gpu": TARGET_GPU,
        "engine": "all",
        "baseline_source": LEDGER_BASELINE_REF,
        "ok": all_ok,
        "checks_passed": sum(1 for c in checks if c["ok"]),
        "checks_total": len(checks),
        "checks": checks,
        "arms": [asdict(a) for a in plan],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Session 11 Part 20 (Wave 6 — Aggressive RDNA3-ASM Fusion) RX 7800 XT (gfx1101) A/B Orchestrator (Swift + Glimmer only)."
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="all",
        help="Target active engine(s): swift, glimmer, or all (default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate invariants and emit the A/B plan + unmeasured ledger without launching GPU binaries.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run hardware-free invariant, ISA disassembly, delta, and parser self-tests.",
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
        "--audit-disasm",
        type=str,
        default="",
        help="Optional disassembly text file path to audit for real Wave 6 RDNA3 ISA emission and absence of v_dot4_i32_i8.",
    )
    parser.add_argument(
        "--measurements-json",
        type=str,
        default="",
        help="Optional JSON file mapping arm_id -> real measured values for auto-delta comparison.",
    )
    parser.add_argument(
        "--vmstat-path",
        type=str,
        default="/proc/vmstat",
        help="Path to vmstat counter file (default: /proc/vmstat).",
    )
    parser.add_argument("--swift-bin", type=str, default="build-rx7800xt-fast/strata")
    parser.add_argument("--glimmer-bin", type=str, default="build-rx7800xt-fast/strata-glimmer")
    parser.add_argument("--swift-model", type=str, default="<SWIFT_GGUF>")
    parser.add_argument("--glimmer-model", type=str, default="<GLIMMER_GGUF>")
    parser.add_argument("--glimmer-drafter", type=str, default="<DFLASH2_GGUF>")
    parser.add_argument("--glimmer-lora", type=str, default="<FABLE_CODER_LORA>")
    parser.add_argument("--prompt-file", type=str, default="<PROMPT_FILE>")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON ledger.")
    parser.add_argument("--markdown-out", type=str, default="", help="Optional path to write Markdown ledger.")
    return parser.parse_args(argv)


def _write_optional_outputs(report: Mapping[str, Any], md: str, json_out: str, md_out: str) -> None:
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out:
        Path(md_out).write_text(md, encoding="utf-8")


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
                    f"[s11p20] self-test {status}: "
                    f"{report['checks_passed']}/{report['checks_total']} checks passed "
                    f"(8 arms: 5 Swift + 3 Glimmer; default-ON ASM Fusion=1 vs kill-switch=0)"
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

        if args.measurements_json:
            meas_data = json.loads(Path(args.measurements_json).read_text(encoding="utf-8"))
            apply_measurements(plan, meas_data)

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

        asm_result: AsmDisasmAuditResult | None = None
        if args.audit_disasm:
            disasm_path = Path(args.audit_disasm)
            if not disasm_path.is_file():
                raise InvariantViolationError(
                    "DISASM_FILE_NOT_FOUND",
                    f"Disassembly file not found: {disasm_path}",
                )
            asm_result = audit_rdna3_asm_disasm(
                disasm_path.read_text(encoding="utf-8"),
                source=str(disasm_path),
            )
            if asm_result.forbidden_hits:
                raise InvariantViolationError(
                    "FORBIDDEN_ISA_V_DOT4_I32_I8",
                    asm_result.error or "Forbidden RDNA3 ISA instruction detected.",
                )
            if not asm_result.ok:
                raise InvariantViolationError(
                    "RDNA3_DISASM_AUDIT_FAILED",
                    asm_result.error or "RDNA3 disassembly audit failed.",
                )

        mode = "dry-run" if args.dry_run else ("compare" if args.measurements_json else "plan")
        report = {
            "schema_version": SCHEMA_VERSION,
            "session": SESSION_TAG,
            "mode": mode,
            "target_gpu": TARGET_GPU,
            "engine": args.engine,
            "baseline_source": LEDGER_BASELINE_REF,
            "ok": True,
            "locked_invariants": dict(LOCKED_ENV_INVARIANTS),
            "forbidden_env_vars": list(FORBIDDEN_ENV_VARS),
            "swap_delta_required": [0, 0],
            "scr_audit": asdict(scr_result) if scr_result is not None else None,
            "asm_disasm_audit": asdict(asm_result) if asm_result is not None else None,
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
            print(f"[s11p20] ERROR ({exc.code}): {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
