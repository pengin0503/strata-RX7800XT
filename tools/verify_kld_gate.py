#!/usr/bin/env python3
"""Fixed-Baseline KLD Gate Verifier for Strata float32 logit dumps (--dump-logits).

Zero-dependency Python 3 (standard library only) tool that compares candidate arm
float32 logit dumps against a fixed baseline (`base_w9`), computes numerically
stable softmax KL(P_base || P_cand), top-1 / top-5 agreement, and max absolute
logit difference, and grades each case/arm:

  - GOLD   : KL <= 0.001
  - SILVER : 0.001 < KL <= 0.005
  - REJECT : KL > 0.005 or an explicitly configured per-case tail limit fails

Also ranks passing candidates using confident top-1 changes and the worst
1% / 10% of full-vocabulary TV distances. Compare identical input histories.
See docs/QUANT_TAIL.md for reference replay and quantization selection.

Supported binary float32 dump formats (auto-detected by default):
  1. Strata `--dump-logits` headered format:
       little-endian int32 header [n_vocab, n_rows] (8 bytes)
       followed by n_rows * n_vocab little-endian float32 values.
  2. Raw headerless float32 format (e.g. STRATA_DUMP_FIRST_LOGITS `.logits` / `.f32`):
       n_rows * n_vocab little-endian float32 values (1 row if --vocab-size omitted).
Do not pass speculative STRATA_LOGITS_DUMP records here. Their rejected rows
require native round counters; use bench_swift_q4lite.py for that comparison.
With a baseline directory each candidate arm must cover every baseline case.

Examples:
  python3 tools/verify_kld_gate.py --self-test
  python3 tools/verify_kld_gate.py --baseline base_w9/ja.logits --candidate arm1=cand/ja.logits
  python3 tools/verify_kld_gate.py --baseline bench/base_w9 --candidates-dir bench --fail-on-reject
"""

from __future__ import annotations

import argparse
import array
import datetime as dt
import heapq
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .artifact_fingerprint import open_regular, stat_identity
except ImportError:
    from artifact_fingerprint import open_regular, stat_identity

# ---------------------------------------------------------------------------
# Policy & Grading Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.1.0"
CONFIDENT_MARGIN = 0.05
DEFAULT_GOLD_MAX_KL = 0.001
DEFAULT_SILVER_MAX_KL = 0.005

GRADE_GOLD = "GOLD"
GRADE_SILVER = "SILVER"
GRADE_REJECT = "REJECT"

GRADE_RANK = {
    GRADE_GOLD: 0,
    GRADE_SILVER: 1,
    GRADE_REJECT: 2,
}

LOGIT_EXTENSIONS = (".logits", ".bin", ".f32")
_RUN_SUFFIX_RE = re.compile(r"_r\d+$")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogitDump:
    path: str
    fmt: str  # "headered" or "raw"
    rows: int
    vocab_size: int
    values: memoryview  # native float32 view ('f')
    raw_bytes: bytes | memoryview


@dataclass(frozen=True)
class CaseResult:
    arm: str
    case: str
    baseline_file: str
    candidate_file: str
    format: str
    rows: int
    vocab_size: int
    kl_mean: float
    kl_max: float
    top1_matches: int
    top1_agreement: float
    top5_agreement: float
    max_abs_logit_diff: float
    byte_exact: bool
    grade: str
    tv_mean: float = 0.0
    tv_cvar01: float = 0.0
    tv_cvar10: float = 0.0
    worst_tv_row: int = 0
    confident_flips: int = 0
    first_flip_row: int | None = None
    tail_failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArmResult:
    arm: str
    cases: List[CaseResult]
    kl_mean: float
    kl_max: float
    top1_agreement: float
    top5_agreement: float
    max_abs_logit_diff: float
    all_byte_exact: bool
    grade: str


# ---------------------------------------------------------------------------
# Binary Logit Dump Loader
# ---------------------------------------------------------------------------


def load_logit_dump(
    path: Path,
    fmt: str = "auto",
    vocab_size: Optional[int] = None,
    *, map_readonly: bool = False,
) -> LogitDump:
    """Load a Strata --dump-logits (headered) or raw float32 logit dump."""
    if fmt not in ("auto", "headered", "raw"):
        raise ValueError(f"Unsupported format: {fmt}")
    if not path.is_file():
        raise FileNotFoundError(f"Logit dump not found: {path}")

    # LOGS headers and positions are 4-byte aligned, but not logits. In
    # particular, the magic word interpreted as FP32 can dominate *both*
    # softmaxes and turn completely different predictions into GOLD. Refuse
    # this unsupported format even with --format raw, before loading the file.
    with open_regular(path) as stream:
        revision=stat_identity(os.fstat(stream.fileno()))
        if stream.read(4) in (b"LOGS", b"SLOG"):
            raise ValueError(f"{path}: speculative LOGS needs the Swift A/B committed-row verifier")
        stream.seek(0)
        # Only map completed private dumps whose writer has exited. General
        # callers keep a snapshot, even if the source is later overwritten.
        if map_readonly and os.fstat(stream.fileno()).st_size:
            raw = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
        else:
            raw = stream.read()
        if revision!=stat_identity(os.fstat(stream.fileno())) or revision!=stat_identity(path.stat()):
            raise ValueError(f"{path}: logit dump changed while reading")
    nbytes = len(raw)
    if nbytes == 0:
        raise ValueError(f"Logit dump is empty: {path}")

    def _try_headered() -> Optional[Tuple[int, int]]:
        if nbytes < 8:
            return None
        h_vocab, h_rows = struct.unpack_from("<ii", raw, 0)
        if h_vocab > 0 and h_rows > 0 and 8 + 4 * h_vocab * h_rows == nbytes:
            return h_vocab, h_rows
        return None

    def _parse_raw(size_err: str) -> Tuple[int, int]:
        if nbytes % 4 != 0:
            raise ValueError(size_err)
        total_floats = nbytes // 4
        if vocab_size is not None:
            if vocab_size <= 0 or total_floats % vocab_size != 0:
                raise ValueError(
                    f"{path}: {total_floats} floats not divisible by --vocab-size {vocab_size}"
                )
            return vocab_size, total_floats // vocab_size
        return total_floats, 1

    hdr = _try_headered() if fmt in ("headered", "auto") else None
    if hdr is not None:
        n_vocab, n_rows = hdr
        if vocab_size is not None and n_vocab != vocab_size:
            raise ValueError(f"{path}: header vocabulary {n_vocab} != --vocab-size {vocab_size}")
        detected_fmt = "headered"
        payload = memoryview(raw)[8:]
    elif fmt == "headered":
        raise ValueError(f"{path}: invalid headered --dump-logits file (size={nbytes} bytes)")
    else:
        err = (
            f"{path}: raw float32 file size {nbytes} is not a multiple of 4"
            if fmt == "raw"
            else f"{path}: file size {nbytes} is neither headered --dump-logits nor raw float32"
        )
        n_vocab, n_rows = _parse_raw(err)
        detected_fmt = "raw"
        payload = memoryview(raw)

    if sys.byteorder == "little":
        # Keep one immutable backing buffer per cached baseline, not both
        # raw bytes and an equally large array of decoded floats.
        vals = payload.cast("f")
    else:
        native = array.array("f")
        native.frombytes(payload)
        native.byteswap()
        vals = memoryview(native).toreadonly()

    return LogitDump(
        path=str(path),
        fmt=detected_fmt,
        rows=n_rows,
        vocab_size=n_vocab,
        values=vals,
        raw_bytes=raw,
    )


# ---------------------------------------------------------------------------
# Numerically Stable Softmax, KLD & Agreement Metrics
# ---------------------------------------------------------------------------


def _log_normalizer(row: Sequence[float]) -> Tuple[float, float, int]:
    """Return (maximum, log of shifted exp sum, argmax_index) without adding unlike scales.

    Validates finiteness of every logit and shifts by max(row) before exp().
    """
    if not row:
        raise ValueError("Empty logit row")

    _isfinite = math.isfinite
    _exp = math.exp
    max_val = -math.inf
    max_idx = 0

    for idx, v in enumerate(row):
        if not _isfinite(v):
            raise ValueError(f"Non-finite logit at index {idx}")
        if v > max_val:
            max_val = v
            max_idx = idx

    exp_sum = math.fsum(_exp(v - max_val) for v in row)
    return max_val, math.log(exp_sum), max_idx


def _topk_indices(row: Sequence[float], k: int) -> List[int]:
    """Return top-k indices sorted by descending logit (ties broken by smaller index)."""
    k = min(k, len(row))
    if k <= 0:
        return []
    # Negate index so smaller index wins ties when values are equal
    return [-neg_i for _, neg_i in heapq.nlargest(k, ((v, -i) for i, v in enumerate(row)))]


def _identical_finite_rows(a: Sequence[float], b: Sequence[float]) -> bool:
    # Only shortcut immutable, one-dimensional float views from the dump
    # reader. A matching NaN or infinity must never turn into a passing KL.
    if not (isinstance(a, memoryview) and isinstance(b, memoryview)
            and a.readonly and b.readonly and a.ndim == b.ndim == 1
            and a.format == b.format == "f" and len(a) and a == b):
        return False
    if not all(map(math.isfinite, a)):
        raise ValueError("Non-finite logit encountered")
    return True


def _row_divergence(
    base_row: Sequence[float],
    cand_row: Sequence[float],
    *,
    base_normalizer: Tuple[float, float, int] | None = None,
    with_tv: bool = False,
) -> Tuple[float, bool, float, float]:
    """Compute (kl, top1_match, max_abs_diff, optional total variation) for one vocab row.

    KL(P_base || P_cand) = sum_i P_base(i) * (log P_base(i) - log P_cand(i))
    computed directly in log-probability space to avoid log(0) or exp overflow.
    """
    n = len(base_row)
    if n != len(cand_row):
        raise ValueError(f"Vocab size mismatch: baseline={n}, candidate={len(cand_row)}")
    if n == 0:
        raise ValueError("Logit vector is empty")

    max_base, log_z_base, top1_base = (
        _log_normalizer(base_row) if base_normalizer is None else base_normalizer)
    max_cand, log_z_cand, top1_cand = _log_normalizer(cand_row)
    max_abs_diff = 0.0

    tv = 0.0

    def terms():
        nonlocal max_abs_diff, tv
        for a, b in zip(base_row, cand_row):
            diff = abs(a - b)
            if diff > max_abs_diff:
                max_abs_diff = diff
            # Subtract the row maximum first: max + log_z can round to max.
            log_pa = (a - max_base) - log_z_base
            pa = math.exp(log_pa)
            log_pb = (b - max_cand) - log_z_cand
            if with_tv:
                tv += abs(pa - math.exp(log_pb))
            if pa > 0.0:
                yield pa * (log_pa - log_pb)

    kl = math.fsum(terms())  # do not retain one Python float per vocab item
    if not math.isfinite(kl):
        raise ValueError("Non-finite KL divergence")
    kl = max(0.0, kl)
    return kl, top1_base == top1_cand, max_abs_diff, tv * 0.5


def compute_row_kl(base_row: Sequence[float], cand_row: Sequence[float]) -> float:
    """KL-only gate: no need for two full-vocabulary top-k searches."""
    if _identical_finite_rows(base_row, cand_row):
        return 0.0
    return _row_divergence(base_row, cand_row)[0]


def compute_row_kl_tv_top(
    base_row: Sequence[float], cand_row: Sequence[float]
) -> Tuple[float, float, bool, float, float]:
    """KL, TV, top-1 match, top-5 overlap and largest absolute logit change."""
    if _identical_finite_rows(base_row, cand_row):
        return 0.0, 0.0, True, 1.0, 0.0
    kl, top1, diff, tv = _row_divergence(base_row, cand_row, with_tv=True)
    return kl, tv, top1, _top5_overlap(base_row, cand_row), diff


def _top5_overlap(base_row, cand_row, fixed=None):
    k = min(5, len(base_row))
    b_top = frozenset(_topk_indices(base_row, k) if fixed is None else fixed)
    return len(b_top.intersection(_topk_indices(cand_row, k))) / float(k)


def compute_row_metrics(
    base_row: Sequence[float], cand_row: Sequence[float]
) -> Tuple[float, bool, float, float]:
    """Compute (kl, top1_match, top5_overlap, max_abs_diff) for one vocab row."""
    kl, top1_match, max_abs_diff, _ = _row_divergence(base_row, cand_row)
    return kl, top1_match, _top5_overlap(base_row, cand_row), max_abs_diff


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def grade_kld(
    kl: float,
    gold_max: float = DEFAULT_GOLD_MAX_KL,
    silver_max: float = DEFAULT_SILVER_MAX_KL,
) -> str:
    """Grade a KL divergence value against Fixed-Baseline thresholds."""
    if (
        isinstance(gold_max, bool)
        or isinstance(silver_max, bool)
        or not math.isfinite(gold_max)
        or not math.isfinite(silver_max)
        or gold_max < 0.0
        or silver_max < gold_max
    ):
        raise ValueError(
            f"Thresholds must be finite with 0 <= gold_max <= silver_max: "
            f"gold_max={gold_max}, silver_max={silver_max}"
        )
    if isinstance(kl, bool) or not math.isfinite(kl) or kl < 0.0:
        return GRADE_REJECT
    if kl <= gold_max:
        return GRADE_GOLD
    if kl <= silver_max:
        return GRADE_SILVER
    return GRADE_REJECT


def worst_grade(grades: Sequence[str]) -> str:
    if not grades:
        return GRADE_REJECT
    return max(grades, key=lambda g: GRADE_RANK.get(g, 99))


def tail_mean(values: Sequence[float], percent: int) -> float:
    """Empirical upper CVaR, with fractional mass at the cutoff."""
    if not len(values) or not 1 <= percent <= 100:
        raise ValueError("Tail requires samples and a percentage in [1,100]")
    whole, remainder = divmod(len(values) * percent, 100)
    worst = heapq.nlargest(whole + int(bool(remainder)), values)
    if remainder:
        worst[-1] *= remainder / 100
    return math.fsum(worst) / (len(values) * percent / 100)


@dataclass(frozen=True)
class TailLimits:
    max_tv_cvar01: float | None = None
    max_confident_flips: int | None = None

    def __post_init__(self):
        if self.max_tv_cvar01 is not None and not 0 <= self.max_tv_cvar01 <= 1:
            raise ValueError("--max-tv-cvar-1 must be in [0,1]")
        if self.max_confident_flips is not None and self.max_confident_flips < 0:
            raise ValueError("--max-confident-flips must be nonnegative")

    def failures(self, tv: float, flips: int) -> tuple[str, ...]:
        reasons = []
        if self.max_tv_cvar01 is not None and tv > self.max_tv_cvar01:
            reasons.append("tv_cvar01")
        if self.max_confident_flips is not None and flips > self.max_confident_flips:
            reasons.append("confident_flips")
        return tuple(reasons)


class _FixedBaseline:
    """Invocation-local evidence from immutable baseline bytes, not candidate rows."""

    def __init__(self, dump: LogitDump):
        self.dump = dump
        self.rows: Dict[int, Tuple[Tuple[float, float, int], tuple[int, ...]]] = {}

    def prepare(self, index: int, row: Sequence[float]):
        found = self.rows.get(index)
        if found is None:
            found = _log_normalizer(row), tuple(_topk_indices(row, 5))
            self.rows[index] = found
        return found


def compare_dumps(
    arm_name: str,
    case_name: str,
    base_dump: LogitDump,
    cand_dump: LogitDump,
    gold_max: float = DEFAULT_GOLD_MAX_KL,
    silver_max: float = DEFAULT_SILVER_MAX_KL,
    *,
    _fixed: _FixedBaseline | None = None,
    limits: TailLimits = TailLimits(),
) -> CaseResult:
    """Compare two loaded LogitDump objects row-by-row."""
    if _fixed is not None and _fixed.dump is not base_dump:
        raise ValueError("Prepared baseline does not belong to this dump")

    if base_dump.rows != cand_dump.rows or base_dump.vocab_size != cand_dump.vocab_size:
        raise ValueError(
            f"Shape mismatch for {arm_name}/{case_name}: "
            f"baseline=({base_dump.rows}, {base_dump.vocab_size}) vs "
            f"candidate=({cand_dump.rows}, {cand_dump.vocab_size})"
        )

    rows = base_dump.rows
    vocab = base_dump.vocab_size
    if rows <= 0 or vocab <= 0:
        raise ValueError(f"Invalid dump shape for {arm_name}/{case_name}: ({rows}, {vocab})")

    if base_dump.raw_bytes == cand_dump.raw_bytes:
        # Validate finiteness even for byte-exact dumps without running exp() per logit
        if not all(map(math.isfinite, base_dump.values)):
            raise ValueError("Non-finite logit encountered")
        grade = grade_kld(0.0, gold_max=gold_max, silver_max=silver_max)
        return CaseResult(
            arm=arm_name,
            case=case_name,
            baseline_file=base_dump.path,
            candidate_file=cand_dump.path,
            format=base_dump.fmt,
            rows=rows,
            vocab_size=vocab,
            kl_mean=0.0,
            kl_max=0.0,
            top1_matches=rows,
            top1_agreement=1.0,
            top5_agreement=1.0,
            max_abs_logit_diff=0.0,
            byte_exact=True,
            grade=grade,
        )

    base_mv = memoryview(base_dump.values)
    cand_mv = memoryview(cand_dump.values)
    prepared = _fixed or _FixedBaseline(base_dump)
    tvs: List[float] = []
    confident_flips = 0
    first_flip = None
    kls: List[float] = []
    top1_hits = 0
    top5_sum = 0.0
    max_abs = 0.0

    for r in range(rows):
        start = r * vocab
        end = start + vocab
        base_row = base_mv[start:end]
        cand_row = cand_mv[start:end]
        # Most exact optimization candidates differ at only a few rows. Do
        # not normalize/search both vocabularies for the unchanged rows.
        # Equality shortcut still validates all finite logits; infinities
        # and NaNs can never be treated as an exact passing result.
        if _identical_finite_rows(base_row,cand_row):
            kls.append(0.0);tvs.append(0.0)
            top1_hits+=1;top5_sum+=1.0
            continue
        normalizer, top = prepared.prepare(r, base_row)
        kl, top1_ok, row_max_abs, tv = _row_divergence(
            base_row, cand_row, base_normalizer=normalizer, with_tv=True)
        top5_ov = _top5_overlap(base_row, cand_row, top)
        tvs.append(min(1.0, tv))
        if not top1_ok:
            if first_flip is None:
                first_flip = r
            peak, log_z, _ = normalizer
            margin = math.exp(-log_z) * -math.expm1(base_row[top[1]] - peak)
            confident_flips += int(margin >= CONFIDENT_MARGIN)
        kls.append(kl)
        if top1_ok:
            top1_hits += 1
        top5_sum += top5_ov
        if row_max_abs > max_abs:
            max_abs = row_max_abs

    kl_mean = math.fsum(kls) / float(rows)
    kl_max = max(kls)
    # Fixed-baseline gate grades on worst-row KL (kl_max) so a single-token blowup
    # cannot hide behind kl_mean; for 1-row dumps kl_mean == kl_max.
    grade = grade_kld(kl_max, gold_max=gold_max, silver_max=silver_max)
    cvar01 = tail_mean(tvs, 1)
    failures = limits.failures(cvar01, confident_flips)

    return CaseResult(
        arm=arm_name,
        case=case_name,
        baseline_file=base_dump.path,
        candidate_file=cand_dump.path,
        format=f"{base_dump.fmt}/{cand_dump.fmt}"
        if base_dump.fmt != cand_dump.fmt
        else base_dump.fmt,
        rows=rows,
        vocab_size=vocab,
        kl_mean=kl_mean,
        kl_max=kl_max,
        top1_matches=top1_hits,
        top1_agreement=top1_hits / float(rows),
        top5_agreement=top5_sum / float(rows),
        max_abs_logit_diff=max_abs,
        byte_exact=False,
        grade=GRADE_REJECT if failures else grade,
        tv_mean=math.fsum(tvs) / rows,
        tv_cvar01=cvar01,
        tv_cvar10=tail_mean(tvs, 10),
        worst_tv_row=tvs.index(max(tvs)),
        confident_flips=confident_flips,
        first_flip_row=first_flip,
        tail_failures=failures,
    )


# ---------------------------------------------------------------------------
# Discovery & Matching (File or Directory)
# ---------------------------------------------------------------------------


def _list_logit_files(directory: Path) -> List[Path]:
    return [
        p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in LOGIT_EXTENSIONS
    ]


def _case_stem_without_run(stem: str) -> str:
    """Normalize `ja_r2` -> `ja` for run-indexed fallback matching against `base_w9`."""
    return _RUN_SUFFIX_RE.sub("", stem)


def _match_candidate_to_baseline(
    cand_file: Path,
    base_by_name: Dict[str, Path],
    base_by_stem: Dict[str, Path],
    base_by_prefix: Dict[str, List[Path]],
) -> Optional[Path]:
    exact = base_by_name.get(cand_file.name) or base_by_stem.get(cand_file.stem)
    if exact is not None:
        return exact
    matches = base_by_prefix.get(_case_stem_without_run(cand_file.stem), [])
    if len(matches) > 1:
        raise ValueError(f"Ambiguous baseline repeat for {cand_file.name}")
    return matches[0] if matches else None


def parse_candidate_spec(spec: str) -> Tuple[str, Path]:
    """Parse `[arm_name=]path` into (arm_name, Path)."""
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        p = Path(raw_path)
        return name.strip() or p.stem, p
    p = Path(spec)
    return (p.name if p.is_dir() else p.stem), p


def evaluate_arms(
    baseline: Path,
    candidate_specs: Sequence[Tuple[str, Path]],
    fmt: str = "auto",
    vocab_size: Optional[int] = None,
    gold_max: float = DEFAULT_GOLD_MAX_KL,
    silver_max: float = DEFAULT_SILVER_MAX_KL,
    *, limits: TailLimits = TailLimits(),
) -> List[ArmResult]:
    """Evaluate one or more candidate arms against a fixed baseline file or directory."""
    if not baseline.exists():
        raise FileNotFoundError(f"Baseline path not found: {baseline}")

    if limits != TailLimits() and fmt != "headered":
        # Auto mode can silently reinterpret two identically truncated headers as raw.
        if fmt == "auto":
            fmt = "headered"
        elif vocab_size is None:
            raise ValueError("Raw tail gating requires --vocab-size to establish row boundaries")
    if len({name for name, _ in candidate_specs}) != len(candidate_specs):
        raise ValueError("Duplicate arm name, use distinct NAME=PATH labels")
    arm_results: List[ArmResult] = []
    base_cache: Dict[Path, _FixedBaseline] = {}

    def _get_base(p: Path) -> _FixedBaseline:
        prepared = base_cache.get(p)
        if prepared is None:
            prepared = _FixedBaseline(load_logit_dump(p, fmt=fmt, vocab_size=vocab_size))
            base_cache[p] = prepared
        return prepared

    single_base: Optional[_FixedBaseline] = None
    base_by_name: Dict[str, Path] = {}
    base_by_stem: Dict[str, Path] = {}
    base_by_prefix: Dict[str, List[Path]] = {}

    if baseline.is_file():
        single_base = _get_base(baseline)
    else:
        base_files = _list_logit_files(baseline)
        if not base_files:
            raise ValueError(f"No logit dump files found in baseline directory: {baseline}")
        for p in base_files:
            if p.stem in base_by_stem:
                raise ValueError(f"Ambiguous baseline case: {p.stem}")
            base_by_name[p.name] = p
            base_by_stem[p.stem] = p
            base_by_prefix.setdefault(_case_stem_without_run(p.stem), []).append(p)

    for arm_name, cand_path in candidate_specs:
        cand_files = _list_logit_files(cand_path) if cand_path.is_dir() else [cand_path]
        if not cand_files:
            raise ValueError(f"No logit dump files found for arm '{arm_name}': {cand_path}")

        cases: List[CaseResult] = []
        remaining = set(base_by_name)
        for cf in cand_files:
            if single_base is not None:
                prepared = single_base
            else:
                bf = _match_candidate_to_baseline(cf, base_by_name, base_by_stem, base_by_prefix)
                if bf is None:
                    raise FileNotFoundError(
                        f"No matching baseline file in {baseline} for candidate {cf.name}"
                    )
                prepared = _get_base(bf)
                remaining.discard(bf.name)

            cases.append(
                compare_dumps(
                    arm_name=arm_name,
                    case_name=cf.stem,
                    base_dump=prepared.dump,
                    _fixed=prepared,
                    limits=limits,
                    cand_dump=load_logit_dump(cf, fmt=fmt, vocab_size=vocab_size),
                    gold_max=gold_max,
                    silver_max=silver_max,
                )
            )
        if remaining:
            raise ValueError(f"Arm {arm_name!r} missing baseline cases: {', '.join(sorted(remaining))}")
        arm_results.append(_aggregate_arm(arm_name, cases))

    return arm_results


def _aggregate_arm(arm_name: str, cases: List[CaseResult]) -> ArmResult:
    n = len(cases)
    if n == 0:
        raise ValueError(f"Cannot aggregate arm '{arm_name}' with zero cases")
    inv_n = 1.0 / float(n)
    return ArmResult(
        arm=arm_name,
        cases=cases,
        kl_mean=math.fsum(c.kl_mean for c in cases) * inv_n,
        kl_max=max(c.kl_max for c in cases),
        top1_agreement=math.fsum(c.top1_agreement for c in cases) * inv_n,
        top5_agreement=math.fsum(c.top5_agreement for c in cases) * inv_n,
        max_abs_logit_diff=max(c.max_abs_logit_diff for c in cases),
        all_byte_exact=all(c.byte_exact for c in cases),
        grade=worst_grade([c.grade for c in cases]),
    )


# ---------------------------------------------------------------------------
# Report Builders (JSON & Markdown)
# ---------------------------------------------------------------------------


def _quality_key(arm: ArmResult):
    return (sum(c.confident_flips for c in arm.cases),
            max(c.tv_cvar01 for c in arm.cases),
            max(c.tv_cvar10 for c in arm.cases),
            sum(c.rows - c.top1_matches for c in arm.cases),
            arm.kl_mean, arm.kl_max, arm.arm)


def build_report(
    baseline: Path,
    arms: Sequence[ArmResult],
    gold_max: float = DEFAULT_GOLD_MAX_KL,
    silver_max: float = DEFAULT_SILVER_MAX_KL,
    *, limits: TailLimits = TailLimits(),
) -> Dict[str, object]:
    counts = {GRADE_GOLD: 0, GRADE_SILVER: 0, GRADE_REJECT: 0}
    total_cases = 0
    for a in arms:
        counts[a.grade] = counts.get(a.grade, 0) + 1
        total_cases += len(a.cases)

    if not total_cases:
        raise ValueError("Cannot grade a KLD report without cases")
    overall = worst_grade([a.grade for a in arms])
    coverage = {tuple(sorted(c.baseline_file for c in a.cases)) for a in arms}
    eligible = [a for a in arms if a.grade != GRADE_REJECT]
    ranking = [a.arm for a in sorted(eligible, key=_quality_key)] if len(coverage) == 1 else None
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "baseline": str(baseline),
        "thresholds": {
            "gold_max_kl": gold_max,
            "silver_max_kl": silver_max,
            "confident_probability_margin": CONFIDENT_MARGIN,
            **asdict(limits),
        },
        "summary": {
            "quality_ranking": ranking,
            "total_arms": len(arms),
            "total_cases": total_cases,
            "gold_arms": counts[GRADE_GOLD],
            "silver_arms": counts[GRADE_SILVER],
            "reject_arms": counts[GRADE_REJECT],
            "overall_grade": overall,
            "gate_passed": counts[GRADE_REJECT] == 0,
        },
        "arms": [asdict(a) for a in arms],
    }


def render_markdown(report: Dict[str, object]) -> str:
    thresholds = report["thresholds"]
    summary = report["summary"]
    arms = report["arms"]

    lines = [
        "# Fixed-Baseline KLD Gate Verification Report",
        "",
        f"- **Baseline**: `{report['baseline']}`",
        f"- **Thresholds**: `GOLD <= {thresholds['gold_max_kl']}`, "
        f"`SILVER <= {thresholds['silver_max_kl']}`, `REJECT > {thresholds['silver_max_kl']}`",
        f"- **Overall**: **{summary['overall_grade']}** "
        f"(Arms: {summary['total_arms']} | GOLD: {summary['gold_arms']}, "
        f"SILVER: {summary['silver_arms']}, REJECT: {summary['reject_arms']})",
        "",
        "| Arm | Case | Shape (Rows x Vocab) | KL(base\\|\\|cand) | Max KL | Top-1 Agree | Top-5 Agree | Max \\|ΔLogit\\| | Exact | Grade |",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]

    for arm in arms:
        for c in arm["cases"]:
            shape = f"{c['rows']}x{c['vocab_size']}"
            exact_str = "YES" if c["byte_exact"] else "NO"
            lines.append(
                f"| `{c['arm']}` | `{c['case']}` | `{shape}` | "
                f"{c['kl_mean']:.6f} | {c['kl_max']:.6f} | "
                f"{c['top1_agreement'] * 100.0:.2f}% | {c['top5_agreement'] * 100.0:.2f}% | "
                f"{c['max_abs_logit_diff']:.6f} | {exact_str} | **{c['grade']}** |"
            )

    ranking = summary["quality_ranking"]
    lines.extend([
        "",
        "## Distribution tails",
        "",
        f"- Per-case limits (None = off): TV CVaR 1% {thresholds['max_tv_cvar01']}, "
        f"confident flips {thresholds['max_confident_flips']}",
        "- Passing arms, best first: " + ("incomparable repeat counts" if ranking is None
                                         else " > ".join(ranking) or "none"),
        "",
        "| Arm | Case | Mean TV | CVaR 1% | CVaR 10% | Worst row | Confident flips | First flip | Tail failures |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for arm in arms:
        for c in arm["cases"]:
            lines.append(
                f"| {c['arm']} | {c['case']} | {c['tv_mean']:.6f} | {c['tv_cvar01']:.6f} | "
                f"{c['tv_cvar10']:.6f} | {c['worst_tv_row']} | {c['confident_flips']} | "
                f"{c['first_flip_row']} | {', '.join(c['tail_failures'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Built-in Self-Test Suite
# ---------------------------------------------------------------------------


def _write_raw_f32(path: Path, values: Sequence[float]) -> None:
    arr = array.array("f", values)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(arr.tobytes())


def _write_headered_f32(path: Path, rows: int, vocab: int, values: Sequence[float]) -> None:
    assert len(values) == rows * vocab
    hdr = struct.pack("<ii", vocab, rows)
    arr = array.array("f", values)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(hdr + arr.tobytes())


def run_self_test() -> int:
    """Run comprehensive self-tests covering math, formats, grading, and CLI exit codes."""
    checks: List[Tuple[str, bool, str]] = []

    def _record(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, cond, detail))
        status = "PASS" if cond else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[self-test] {status}: {name}{suffix}")

    with tempfile.TemporaryDirectory(prefix="verify_kld_gate_") as tmp:
        root = Path(tmp)

        # 1. Exact identical raw float32 dump -> KL == 0, GOLD
        base_logits = [4.2, 3.1, 2.5, 1.8, 1.2, 0.4, -0.5, -1.7, -2.9, -4.0]
        p_base_raw = root / "base_raw.logits"
        p_exact_raw = root / "cand_exact.logits"
        _write_raw_f32(p_base_raw, base_logits)
        _write_raw_f32(p_exact_raw, base_logits)

        d_base = load_logit_dump(p_base_raw)
        d_exact = load_logit_dump(p_exact_raw)
        _record("one_copy_per_dump",
                sys.byteorder != "little" or getattr(d_base.values, "obj", None) is d_base.raw_bytes)
        res_exact = compare_dumps("exact", "case1", d_base, d_exact)
        _record(
            "exact_raw_f32_gold",
            res_exact.kl_mean == 0.0
            and res_exact.top1_agreement == 1.0
            and res_exact.top5_agreement == 1.0
            and res_exact.max_abs_logit_diff == 0.0
            and res_exact.byte_exact
            and res_exact.grade == GRADE_GOLD,
            f"kl={res_exact.kl_mean:.6f}, grade={res_exact.grade}",
        )

        # 2. Headered multi-row --dump-logits format (GOLD, SILVER, REJECT)
        row0 = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0]
        row1 = [-1.5, 0.5, 6.0, 4.8, 3.2, 2.1, 1.0, -0.4]
        base_multi = row0 + row1

        # Tiny perturbation -> GOLD (<= 0.001)
        gold_multi = [x + (0.015 if i % 2 == 0 else -0.010) for i, x in enumerate(base_multi)]
        # Moderate perturbation -> SILVER (0.001 < KL <= 0.005)
        silver_multi = [x + (0.08 if i % 2 == 0 else -0.06) for i, x in enumerate(base_multi)]
        # Large perturbation flipping top-1 -> REJECT (> 0.005)
        reject_multi = list(base_multi)
        reject_multi[0], reject_multi[1] = row0[1], row0[0] + 1.5
        reject_multi[8 + 2], reject_multi[8 + 3] = row1[3], row1[2] + 1.5

        base_dir = root / "base_w9"
        arm_gold_dir = root / "arm_gold"
        arm_silver_dir = root / "arm_silver"
        arm_reject_dir = root / "arm_reject"
        for d in (base_dir, arm_gold_dir, arm_silver_dir, arm_reject_dir):
            d.mkdir(parents=True, exist_ok=True)

        _write_headered_f32(base_dir / "ja_r1.logits", 2, 8, base_multi)
        _write_headered_f32(arm_gold_dir / "ja_r1.logits", 2, 8, gold_multi)
        _write_headered_f32(arm_silver_dir / "ja_r1.logits", 2, 8, silver_multi)
        _write_headered_f32(arm_reject_dir / "ja_r2.logits", 2, 8, reject_multi)

        arm_results = evaluate_arms(
            baseline=base_dir,
            candidate_specs=[
                ("arm_gold", arm_gold_dir),
                ("arm_silver", arm_silver_dir),
                ("arm_reject", arm_reject_dir),
            ],
        )
        by_arm = {a.arm: a for a in arm_results}

        _record(
            "headered_gold_grade",
            by_arm["arm_gold"].grade == GRADE_GOLD
            and 0.0 < by_arm["arm_gold"].kl_mean <= DEFAULT_GOLD_MAX_KL
            and by_arm["arm_gold"].cases[0].format == "headered"
            and by_arm["arm_gold"].cases[0].rows == 2
            and by_arm["arm_gold"].cases[0].vocab_size == 8,
            f"kl={by_arm['arm_gold'].kl_mean:.6f}, grade={by_arm['arm_gold'].grade}",
        )
        _record(
            "headered_silver_grade",
            by_arm["arm_silver"].grade == GRADE_SILVER
            and DEFAULT_GOLD_MAX_KL < by_arm["arm_silver"].kl_mean <= DEFAULT_SILVER_MAX_KL,
            f"kl={by_arm['arm_silver'].kl_mean:.6f}, grade={by_arm['arm_silver'].grade}",
        )
        _record(
            "headered_reject_grade_and_run_fallback",
            by_arm["arm_reject"].grade == GRADE_REJECT
            and by_arm["arm_reject"].kl_mean > DEFAULT_SILVER_MAX_KL
            and by_arm["arm_reject"].top1_agreement == 0.0,
            f"kl={by_arm['arm_reject'].kl_mean:.6f}, top1={by_arm['arm_reject'].top1_agreement:.2f}",
        )

        # 3. Numerical stability: extreme logit shift (+10000 and -10000)
        shifted_pos = [x + 10000.0 for x in base_logits]
        shifted_neg = [x - 10000.0 for x in base_logits]
        kl_pos, top1_pos, top5_pos, _ = compute_row_metrics(shifted_pos, base_logits)
        kl_neg, top1_neg, top5_neg, _ = compute_row_metrics(shifted_neg, base_logits)
        _record(
            "numerical_stability_extreme_shift",
            math.isfinite(kl_pos)
            and math.isfinite(kl_neg)
            and kl_pos < 1e-12
            and kl_neg < 1e-12
            and top1_pos
            and top1_neg
            and top5_pos == 1.0
            and top5_neg == 1.0,
            f"kl_pos={kl_pos:.3e}, kl_neg={kl_neg:.3e}",
        )

        # Tied logits at fp32-scale magnitudes must keep their log(2) normalization.
        huge_kl = compute_row_metrics([1e30, 1e30], [0.0, 0.0])[0]
        _record("large_common_shift", huge_kl == 0.0, f"kl={huge_kl}")
        _record("kl_only_matches_full_report",
                compute_row_kl(row0, base_logits[:8]) == compute_row_metrics(row0, base_logits[:8])[0])

        # 4. Exact threshold boundary checks (including NaN / +Inf / -Inf -> REJECT)
        _record(
            "threshold_boundaries",
            grade_kld(0.0) == GRADE_GOLD
            and grade_kld(0.001) == GRADE_GOLD
            and grade_kld(0.0010001) == GRADE_SILVER
            and grade_kld(0.005) == GRADE_SILVER
            and grade_kld(0.0050001) == GRADE_REJECT
            and grade_kld(-0.01) == GRADE_REJECT
            and grade_kld(float("nan")) == GRADE_REJECT
            and grade_kld(float("inf")) == GRADE_REJECT
            and grade_kld(float("-inf")) == GRADE_REJECT,
            "GOLD<=0.001, SILVER<=0.005, REJECT>0.005|NaN|Inf",
        )

        # 4b. Multi-row worst-row blowup must grade REJECT even when kl_mean <= 0.001
        many_rows = 600
        many_base = row0 * many_rows
        many_blowup = list(many_base)
        many_blowup[0], many_blowup[1] = row0[1], row0[0] + 0.35
        p_many_base = root / "many_base.logits"
        p_many_blow = root / "many_blowup.logits"
        _write_headered_f32(p_many_base, many_rows, 8, many_base)
        _write_headered_f32(p_many_blow, many_rows, 8, many_blowup)
        res_blow = compare_dumps("blowup", "multi", load_logit_dump(p_many_base), load_logit_dump(p_many_blow))
        _record(
            "worst_row_kl_max_enforced",
            res_blow.kl_mean <= DEFAULT_GOLD_MAX_KL
            and res_blow.kl_max > DEFAULT_SILVER_MAX_KL
            and res_blow.grade == GRADE_REJECT,
            f"kl_mean={res_blow.kl_mean:.6f}, kl_max={res_blow.kl_max:.6f}, grade={res_blow.grade}",
        )

        # 5. Non-finite rejection
        nan_caught = False
        try:
            compute_row_metrics([1.0, float("nan")], [1.0, 2.0])
        except ValueError:
            nan_caught = True
        _record("non_finite_rejected", nan_caught)

        # 6. JSON + Markdown report generation & CLI --fail-on-reject exit codes
        out_json = root / "report.json"
        out_md = root / "report.md"
        rc_reject = main(
            [
                "--baseline",
                str(base_dir),
                "--candidates-dir",
                str(root),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--fail-on-reject",
                "--quiet",
            ]
        )
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        md_text = out_md.read_text(encoding="utf-8")
        _record(
            "cli_fail_on_reject_and_outputs",
            rc_reject == 1
            and parsed["summary"]["gate_passed"] is False
            and parsed["summary"]["reject_arms"] == 1
            and "| Arm | Case |" in md_text
            and "**REJECT**" in md_text,
            f"rc={rc_reject}, arms={parsed['summary']['total_arms']}",
        )

        rc_pass = main(
            [
                "--baseline",
                str(base_dir),
                "--candidate",
                f"gold={arm_gold_dir}",
                "--candidate",
                f"silver={arm_silver_dir}",
                "--fail-on-reject",
                "--quiet",
            ]
        )
        _record("cli_pass_without_reject", rc_pass == 0, f"rc={rc_pass}")

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"[self-test] Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="verify_kld_gate.py",
        description=(
            "Zero-dependency Fixed-Baseline KLD Gate verifier for Strata float32 "
            "logit dumps (--dump-logits) comparing candidate arms against base_w9."
        ),
    )
    p.add_argument(
        "--baseline",
        type=Path,
        help="Path to fixed baseline (base_w9) logit dump file or directory.",
    )
    p.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="[NAME=]PATH",
        help="Candidate arm logit dump file or directory (repeatable).",
    )
    p.add_argument(
        "--candidates-dir",
        type=Path,
        help="Directory containing candidate arm subdirectories (baseline dir is skipped).",
    )
    p.add_argument(
        "--format",
        choices=("auto", "headered", "raw"),
        default="auto",
        help="Logit dump format (auto assumes headered when tail limits are enabled).",
    )
    p.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Vocab size for multi-row raw float32 dumps without an 8-byte header.",
    )
    p.add_argument(
        "--gold-threshold",
        type=float,
        default=DEFAULT_GOLD_MAX_KL,
        help=f"Maximum KL for GOLD grade (default: {DEFAULT_GOLD_MAX_KL}).",
    )
    p.add_argument(
        "--silver-threshold",
        type=float,
        default=DEFAULT_SILVER_MAX_KL,
        help=f"Maximum KL for SILVER grade (default: {DEFAULT_SILVER_MAX_KL}).",
    )
    p.add_argument("--max-tv-cvar-1", type=float,
                   help="Reject a case above this worst 1%% mean TV (0..1).")
    p.add_argument("--max-confident-flips", type=int,
                   help="Per-case top-1 flip budget when reference probability lead >= 0.05.")
    p.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="Exit with code 1 if any evaluated arm grades REJECT.",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        help="Write full JSON report to this path.",
    )
    p.add_argument(
        "--out-md",
        type=Path,
        help="Write Markdown table report to this path.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of Markdown table.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout report output.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in verification self-test suite and exit.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.baseline is None:
        parser.error("--baseline is required unless --self-test is specified.")

    if (
        not math.isfinite(args.gold_threshold)
        or not math.isfinite(args.silver_threshold)
        or args.gold_threshold < 0
        or args.silver_threshold < args.gold_threshold
    ):
        parser.error("Thresholds must be finite and satisfy 0 <= --gold-threshold <= --silver-threshold.")

    candidate_specs: List[Tuple[str, Path]] = [
        parse_candidate_spec(spec) for spec in args.candidate
    ]

    if args.candidates_dir is not None:
        if not args.candidates_dir.is_dir():
            print(
                f"error: --candidates-dir is not a directory: {args.candidates_dir}",
                file=sys.stderr,
            )
            return 2
        baseline_resolved = args.baseline.resolve()
        for entry in sorted(args.candidates_dir.iterdir()):
            if not entry.is_dir():
                continue
            if entry.resolve() == baseline_resolved or entry.name == "base_w9":
                continue
            if _list_logit_files(entry):
                candidate_specs.append((entry.name, entry))

    if not candidate_specs:
        parser.error("Provide at least one --candidate or --candidates-dir with logit dumps.")

    try:
        limits = TailLimits(args.max_tv_cvar_1, args.max_confident_flips)
        arms = evaluate_arms(
            limits=limits,
            baseline=args.baseline,
            candidate_specs=candidate_specs,
            fmt=args.format,
            vocab_size=args.vocab_size,
            gold_max=args.gold_threshold,
            silver_max=args.silver_threshold,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = build_report(
        limits=limits,
        baseline=args.baseline,
        arms=arms,
        gold_max=args.gold_threshold,
        silver_max=args.silver_threshold,
    )

    need_json = args.out_json is not None or (not args.quiet and args.json)
    need_md = args.out_md is not None or (not args.quiet and not args.json)
    json_text = (json.dumps(report, indent=2, ensure_ascii=False) + "\n") if need_json else ""
    md_text = render_markdown(report) if need_md else ""

    if args.out_json is not None:
        _atomic_write_text(args.out_json, json_text)

    if args.out_md is not None:
        _atomic_write_text(args.out_md, md_text)

    if not args.quiet:
        sys.stdout.write(json_text if args.json else md_text)

    if args.fail_on_reject and not report["summary"]["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
