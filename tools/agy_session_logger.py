#!/usr/bin/env python3
"""Structured zero-history experiment logger for Strata RX 7800 XT (gfx1101) + RTX 3060 (sm_86) 2-GPU benchmarking.

Records benchmark and optimization outcomes into an append-only JSONL log and
emits a ready-to-paste Markdown ledger row for `docs/RX7800XT_MEASURED_LEDGER.md`,
while enforcing strict OS-to-VRAM-cap, peak-VRAM, 0-SSD swap, and KLD gates.

Python 3.11+ standard library only. Zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Iterator

OS_CHOICES: tuple[str, ...] = ("linux-headless", "linux-display", "win11")
VERDICT_CHOICES: tuple[str, ...] = ("WIN", "NEUTRAL", "REGRESSION", "DEAD-END")
SCOPE_CHOICES: tuple[str, ...] = ("os-specific", "os-agnostic")

OS_LEDGER_TAGS: dict[str, str] = {
    "linux-headless": "[Linux-ROCm10.2-headless]",
    "linux-display": "[Linux-ROCm10.2-display]",
    "win11": "[Win11-WDDM-ROCm10.2]",
}

WIN11_MAX_VRAM_CAP_MIB: int = 14848
LINUX_DISPLAY_MAX_VRAM_CAP_MIB: int = 15360
LINUX_HEADLESS_MAX_VRAM_CAP_MIB: int = 15872

OS_MAX_VRAM_CAP_MIB: dict[str, int] = {
    "win11": WIN11_MAX_VRAM_CAP_MIB,
    "linux-display": LINUX_DISPLAY_MAX_VRAM_CAP_MIB,
    "linux-headless": LINUX_HEADLESS_MAX_VRAM_CAP_MIB,
}

KLD_GOLD_MAX: float = 0.001
KLD_SILVER_MAX: float = 0.005
KLD_BORDERLINE_MAX: float = 0.006

DEFAULT_LOG_PATH: str = "docs/bench-results/agy_experiment_log.jsonl"


class ValidationError(ValueError):
    """Raised when an experiment record violates a Strata gate or invariant."""


def classify_kld(delta_kld: float | None) -> str:
    """Classify a delta-KLD measurement into a canonical Strata quality tier."""
    if delta_kld is None:
        return "N/A"
    if not math.isfinite(delta_kld):
        raise ValidationError(f"delta_kld must be a finite number, got {delta_kld!r}")
    if delta_kld == 0.0:
        return "EXACT"
    if delta_kld <= KLD_GOLD_MAX:
        return "GOLD"
    if delta_kld <= KLD_SILVER_MAX:
        return "SILVER"
    if delta_kld <= KLD_BORDERLINE_MAX:
        return "BORDERLINE"
    return "REJECT"


def _escape_md_cell(text: str) -> str:
    """Escape characters that would break a single-line Markdown table cell."""
    return (
        text.replace("\r\n", " ")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("|", r"\|")
        .strip()
    )


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Validated, immutable experiment log entry."""

    timestamp_utc: str
    os: str
    ledger_tag: str
    experiment: str
    verdict: str
    scope: str
    vram_cap_mib: int
    peak_vram_mib: float | None
    decode_tok_s: float | None
    prefill_tok_s: float | None
    delta_kld: float | None
    kld_tier: str
    swap_bytes: int
    allow_cross_os_cap: bool
    notes: str | None
    gpu_topology: str = "2gpu-hetero"
    gpu2_peak_vram_mib: float | None = None
    pcie_replays: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    def to_markdown_row(self) -> str:
        """Render a ready-to-paste Markdown table row for RX7800XT_MEASURED_LEDGER.md."""
        date_str = self.timestamp_utc[:10]
        vram_cell = (
            f"{self.peak_vram_mib:.1f} / {self.vram_cap_mib} MiB"
            if self.peak_vram_mib is not None
            else f"— / {self.vram_cap_mib} MiB"
        )
        decode_cell = f"{self.decode_tok_s:.2f} tok/s" if self.decode_tok_s is not None else "—"
        prefill_cell = f"{self.prefill_tok_s:.2f} tok/s" if self.prefill_tok_s is not None else "—"
        kld_cell = (
            f"{self.delta_kld:.6f} ({self.kld_tier})"
            if self.delta_kld is not None
            else self.kld_tier
        )
        swap_cell = f"{self.swap_bytes} B"
        notes_cell = _escape_md_cell(self.notes) if self.notes else "—"
        experiment_cell = _escape_md_cell(self.experiment).replace("`", "'")

        return (
            f"| {date_str} | {self.ledger_tag} | `{experiment_cell}` | **{self.verdict}** "
            f"| `{self.scope}` | {vram_cell} | {decode_cell} | {prefill_cell} "
            f"| {kld_cell} | {swap_cell} | {notes_cell} |"
        )


def validate_and_build_record(
    *,
    os_profile: str,
    experiment: str,
    verdict: str,
    vram_cap_mib: int,
    peak_vram_mib: float | None = None,
    decode_tok_s: float | None = None,
    prefill_tok_s: float | None = None,
    delta_kld: float | None = None,
    swap_bytes: int = 0,
    scope: str = "os-specific",
    notes: str | None = None,
    allow_cross_os_cap: bool = False,
    timestamp_utc: str | None = None,
) -> ExperimentRecord:
    """Validate all Strata invariants and construct an immutable ExperimentRecord."""
    errors: list[str] = []

    if os_profile not in OS_LEDGER_TAGS:
        errors.append(f"Invalid --os {os_profile!r}; expected one of {OS_CHOICES}.")

    if not experiment or not experiment.strip():
        errors.append("--experiment must be a non-empty string.")

    if verdict not in VERDICT_CHOICES:
        errors.append(f"Invalid --verdict {verdict!r}; expected one of {VERDICT_CHOICES}.")

    if scope not in SCOPE_CHOICES:
        errors.append(f"Invalid --scope {scope!r}; expected one of {SCOPE_CHOICES}.")

    if vram_cap_mib <= 0:
        errors.append(f"--vram-cap-mib must be positive, got {vram_cap_mib}.")

    if os_profile in OS_MAX_VRAM_CAP_MIB:
        max_cap = OS_MAX_VRAM_CAP_MIB[os_profile]
        if vram_cap_mib > max_cap:
            errors.append(
                f"OS-to-VRAM-Cap violation: --os {os_profile!r} requires "
                f"vram_cap_mib <= {max_cap}, got {vram_cap_mib}."
            )
        if (
            os_profile in ("linux-display", "linux-headless")
            and vram_cap_mib == WIN11_MAX_VRAM_CAP_MIB
            and not allow_cross_os_cap
        ):
            errors.append(
                f"OS-to-VRAM-Cap violation: --os {os_profile!r} cannot use Win11 cap "
                f"{WIN11_MAX_VRAM_CAP_MIB} MiB unless --allow-cross-os-cap is passed."
            )

    if peak_vram_mib is not None:
        if not math.isfinite(peak_vram_mib) or peak_vram_mib < 0.0:
            errors.append(
                f"--peak-vram-mib must be a non-negative finite number, got {peak_vram_mib!r}."
            )
        elif peak_vram_mib > vram_cap_mib and verdict == "WIN":
            errors.append(
                f"Peak VRAM violation: --peak-vram-mib ({peak_vram_mib}) exceeds "
                f"--vram-cap-mib ({vram_cap_mib}) on verdict WIN."
            )

    if decode_tok_s is not None and (not math.isfinite(decode_tok_s) or decode_tok_s < 0.0):
        errors.append(
            f"--decode-tok-s must be a non-negative finite number, got {decode_tok_s!r}."
        )

    if prefill_tok_s is not None and (not math.isfinite(prefill_tok_s) or prefill_tok_s < 0.0):
        errors.append(
            f"--prefill-tok-s must be a non-negative finite number, got {prefill_tok_s!r}."
        )

    if swap_bytes < 0:
        errors.append(f"--swap-bytes must be non-negative, got {swap_bytes}.")
    elif swap_bytes > 0 and verdict == "WIN":
        errors.append(
            f"0-SSD guard violation: --swap-bytes ({swap_bytes}) > 0 is forbidden on verdict WIN."
        )

    kld_tier = "N/A"
    if delta_kld is not None:
        try:
            kld_tier = classify_kld(delta_kld)
        except ValidationError as exc:
            errors.append(str(exc))
        else:
            if delta_kld > KLD_BORDERLINE_MAX and verdict == "WIN":
                errors.append(
                    f"KLD gate violation: --delta-kld ({delta_kld}) > {KLD_BORDERLINE_MAX} "
                    f"(tier {kld_tier}) is forbidden on verdict WIN."
                )

    if errors:
        raise ValidationError(" | ".join(errors))

    ts = (
        timestamp_utc
        if timestamp_utc is not None
        else datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )

    return ExperimentRecord(
        timestamp_utc=ts,
        os=os_profile,
        ledger_tag=OS_LEDGER_TAGS[os_profile],
        experiment=experiment.strip(),
        verdict=verdict,
        scope=scope,
        vram_cap_mib=vram_cap_mib,
        peak_vram_mib=peak_vram_mib,
        decode_tok_s=decode_tok_s,
        prefill_tok_s=prefill_tok_s,
        delta_kld=delta_kld,
        kld_tier=kld_tier,
        swap_bytes=swap_bytes,
        allow_cross_os_cap=allow_cross_os_cap,
        notes=notes,
    )


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire a cross-platform (POSIX flock / Windows msvcrt) exclusive lock."""
    lock_fh = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    finally:
        lock_fh.close()


def append_jsonl(record: ExperimentRecord, log_path: Path) -> None:
    """Atomically append a single validated ExperimentRecord as one JSON line with file locking."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = log_path.with_name(f".{log_path.name}.lock")
    payload = (record.to_json() + "\n").encode("utf-8")
    with _exclusive_file_lock(lock_path):
        with log_path.open("a+b") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() > 0:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    payload = b"\n" + payload
                fh.seek(0, os.SEEK_END)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="agy_session_logger.py",
        description=(
            "Validate and log a Strata RX 7800 XT experiment outcome to JSONL "
            "and emit a ready-to-paste Markdown ledger row."
        ),
    )
    parser.add_argument(
        "--os",
        dest="os_profile",
        required=True,
        choices=OS_CHOICES,
        help="Target OS/driver profile.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        type=str,
        help="Short experiment identifier (e.g. hip-graph-ab-qwen4-iq3xxs).",
    )
    parser.add_argument(
        "--verdict",
        required=True,
        choices=VERDICT_CHOICES,
        help="Experiment outcome verdict.",
    )
    parser.add_argument(
        "--vram-cap-mib",
        required=True,
        type=int,
        help="Configured VRAM cap in MiB.",
    )
    parser.add_argument(
        "--peak-vram-mib",
        type=float,
        default=None,
        help="Measured peak VRAM in MiB.",
    )
    parser.add_argument(
        "--decode-tok-s",
        type=float,
        default=None,
        help="Measured decode throughput in tokens/sec.",
    )
    parser.add_argument(
        "--prefill-tok-s",
        type=float,
        default=None,
        help="Measured prefill throughput in tokens/sec.",
    )
    parser.add_argument(
        "--delta-kld",
        type=float,
        default=None,
        help="Measured delta-KLD against baseline.",
    )
    parser.add_argument(
        "--swap-bytes",
        type=int,
        default=0,
        help="Observed SSD swap/pagefile traffic in bytes (default: 0).",
    )
    parser.add_argument(
        "--scope",
        choices=SCOPE_CHOICES,
        default="os-specific",
        help="Whether the finding is os-specific or os-agnostic (default: os-specific).",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Optional free-form notes for the ledger row.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path(DEFAULT_LOG_PATH),
        help=f"Destination JSONL file path (default: {DEFAULT_LOG_PATH}).",
    )
    parser.add_argument(
        "--allow-cross-os-cap",
        action="store_true",
        help="Permit Linux profiles to run with the Win11 14848 MiB cap for cross-OS A/B runs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print Markdown + JSON without writing to --log-path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 2 on validation failure, 1 on I/O failure."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        record = validate_and_build_record(
            os_profile=args.os_profile,
            experiment=args.experiment,
            verdict=args.verdict,
            vram_cap_mib=args.vram_cap_mib,
            peak_vram_mib=args.peak_vram_mib,
            decode_tok_s=args.decode_tok_s,
            prefill_tok_s=args.prefill_tok_s,
            delta_kld=args.delta_kld,
            swap_bytes=args.swap_bytes,
            scope=args.scope,
            notes=args.notes,
            allow_cross_os_cap=args.allow_cross_os_cap,
        )
    except ValidationError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 2

    markdown_row = record.to_markdown_row()
    if args.dry_run:
        print(markdown_row)
        print(record.to_json())
        return 0

    try:
        append_jsonl(record, args.log_path)
    except OSError as exc:
        print(f"I/O ERROR writing {args.log_path}: {exc}", file=sys.stderr)
        return 1
    print(markdown_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
