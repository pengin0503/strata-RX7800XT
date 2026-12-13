#!/usr/bin/env python3
"""Strata Gate — RX 7800 XT (Win11 25H2 / gfx1101 / Qwen4-35B-A3B) Unified Evaluation Gate.

Modes (--mode bench|kld|fast-gate|full):
  - bench:     S_40/40/20 composite score, tok/kWh & JPY/1M tok @ 31 JPY/kWh, interleaved ABABAB
               (drop pair 1, 20% trimmed median, seeded bootstrap 95% CI > 1.005, SPRT-z 4-look).
  - kld:       KLD vs base_w9 (Gold mean <= 0.001, p99.9 <= 0.15, top1 >= 0.995) +
               --kld-deterministic env/flag bundle generator.
  - fast-gate: <0.1 ms JA Quality Watchdog (non-JIS Hanzi / Hangul / Bopomofo,
               ZH function-word regex, O(N) 32-gram loop #1188, です・ます consistency,
               overthink_marker_rate).
  - full:      Unified v0.2.29 gate combining bench/energy, Base_W9 KLD, fast-gate,
               Dec-7 MTP sidecar (Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata), and
               RX 7800 XT gfx1101 WDDM 0-SSD (14.50 GiB VRAM / 25.50 GiB RAM) invariants.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

REF_JA_TOK_S: float = 126.42
REF_CODE_TOK_S: float = 161.03
REF_P16K_TOK_S: float = 3904.19
WEIGHT_JA: float = 0.40
WEIGHT_CODE: float = 0.40
WEIGHT_P16K: float = 0.20

SYSTEM_OVERHEAD_W: float = 35.0
PSU_EFFICIENCY: float = 0.90
DEFAULT_JPY_PER_KWH: float = 31.0
JPY_1M_OUT_FACTOR_AT_31: float = 8.6111

TARGET_GPU: str = "RX 7800 XT"
TARGET_GFX: str = "gfx1101"
WDDM_0SSD_VRAM_CAP_GIB: float = 14.50
WDDM_0SSD_RAM_CAP_GIB: float = 25.50
WDDM_0SSD_VRAM_CAP_MIB: float = 14848.0
WDDM_0SSD_RAM_CAP_MIB: float = 26112.0

MTP_SIDECAR_FILENAME: str = "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"
MTP_SIDECAR_DEC7_SHA256: str = "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248"
MTP_SIDECAR_DEC4_SHA256: str = "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2"

POWER_PRESETS: dict[str, dict[str, float]] = {
    "210w": {"gpu_w": 210.0, "cpu_w": 20.0, "wall_w": round((210.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2)},
    "180w": {"gpu_w": 180.0, "cpu_w": 20.0, "wall_w": round((180.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2)},
}

DEFAULT_MIN_GAIN: float = 1.005
DEFAULT_TRIM_FRACTION: float = 0.20
DEFAULT_BOOTSTRAP_SAMPLES: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261208

KLD_GOLD_MEAN_MAX: float = 0.001
KLD_SILVER_MEAN_MAX: float = 0.005
KLD_P999_MAX: float = 0.15
KLD_TOP1_MATCH_MIN: float = 0.995
KLD_ALLOWED_BASELINES: tuple[str, ...] = ("base_w9", "v000_golden_base_w9")

KLD_DETERMINISTIC_ENV: dict[str, str] = {
    "STRATA_IQ_MT_MIN": "1",
    "STRATA_SPEC_FIXED": "1",
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
    "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
}
KLD_DETERMINISTIC_CLI_ARGS: tuple[str, ...] = (
    "--prompt-cache", "0",
    "--adapt-swaps", "0",
    "--pcie-frac", "0",
    "--pipeline-windows", "0",
)

_RE_HANGUL = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
_RE_BOPOMOFO = re.compile(r"[\u3100-\u312F\u31A0-\u31BF]")
_RE_CJK_IDEOGRAPH = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
_RE_ZH_FUNC_WORDS = re.compile(
    r"(?:的是|不是|就是|还是|只是|都是|也是|没有|已经|应该|这个|那个|这些|那些|"
    r"我们|你们|他们|什么|怎么|为什么|哪里|这样|那样|非常|其实|当然|比如|例如|"
    r"可以|需要|因为|但是|而且|虽然|不过|或者|并且|因此|对于|关于|通过|进行|您好|谢谢|请问|"
    r"[\u4E00-\u9FFF](?:吗|呢|吧|啊)(?=[，。！？?!\s]|$))"
)
_RE_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_RE_POLITE_END = re.compile(r"(?:です|ます|でした|ました|ません|でしょう|ください|いたします|おります|ございます)(?=[。！？!?\n」』）)]|$)")
_RE_PLAIN_END = re.compile(r"(?:である|だった|であった|ではない|じゃない|(?<![んンっッ])だ)(?=[。！？!?\n」』）)]|$)")
_RE_OVERTHINK = re.compile(r"\b(?:Wait|But|Alternatively)\b|待って|しかし")
_RE_SENTENCE_SPLIT = re.compile(r"[。！？!?.\n]+")

_JIS_HANZI_CACHE: frozenset[str] | None = None


def _get_jis_hanzi_set() -> frozenset[str]:
    global _JIS_HANZI_CACHE
    if _JIS_HANZI_CACHE is None:
        jis: list[str] = []
        for start, end in ((0x3400, 0x4DC0), (0x4E00, 0xA000)):
            for cp in range(start, end):
                ch = chr(cp)
                try:
                    ch.encode("cp932")
                    jis.append(ch)
                except UnicodeEncodeError:
                    pass
        _JIS_HANZI_CACHE = frozenset(jis)
    return _JIS_HANZI_CACHE


def resolve_power_preset(name: str) -> dict[str, float]:
    key = name.strip().lower()
    if key not in POWER_PRESETS:
        raise ValueError(f"Unknown power preset {name!r}; expected one of {tuple(POWER_PRESETS.keys())}")
    return dict(POWER_PRESETS[key])


def compute_composite_score(ja_tok_s: float, code_tok_s: float, p16k_tok_s: float) -> float:
    if not all(
        not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x > 0
        for x in (ja_tok_s, code_tok_s, p16k_tok_s)
    ):
        raise ValueError("All throughputs must be finite and > 0")
    return ((ja_tok_s / REF_JA_TOK_S) ** WEIGHT_JA) * ((code_tok_s / REF_CODE_TOK_S) ** WEIGHT_CODE) * ((p16k_tok_s / REF_P16K_TOK_S) ** WEIGHT_P16K)


@dataclass(frozen=True)
class EnergyEfficiencyResult:
    wall_power_w: float
    tok_s: float
    tok_per_kwh: float
    jpy_per_1m_tok: float
    jpy_per_kwh: float


def compute_jpy_per_1m_out(p_gpu_w: float, p_cpu_w: float, tok_s: float, *, jpy_per_kwh: float = DEFAULT_JPY_PER_KWH) -> tuple[float, float]:
    if isinstance(tok_s, bool) or not isinstance(tok_s, (int, float)) or not math.isfinite(tok_s) or tok_s <= 0:
        raise ValueError("tok_s must be finite and > 0")
    if not all(
        not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
        for x in (p_gpu_w, p_cpu_w, jpy_per_kwh)
    ):
        raise ValueError("Power and electricity rate must be finite and >= 0")
    p_wall = (p_gpu_w + p_cpu_w + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY
    factor = JPY_1M_OUT_FACTOR_AT_31 * (jpy_per_kwh / DEFAULT_JPY_PER_KWH)
    return p_wall, factor * p_wall / tok_s


def compute_preset_jpy_per_1m_out(preset: str, tok_s: float, *, jpy_per_kwh: float = DEFAULT_JPY_PER_KWH) -> tuple[float, float]:
    cfg = resolve_power_preset(preset)
    return compute_jpy_per_1m_out(cfg["gpu_w"], cfg["cpu_w"], tok_s, jpy_per_kwh=jpy_per_kwh)


def compute_energy_efficiency(
    p_gpu_w: float,
    p_cpu_w: float,
    tok_s: float,
    *,
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH,
) -> EnergyEfficiencyResult:
    p_wall, jpy_per_1m = compute_jpy_per_1m_out(p_gpu_w, p_cpu_w, tok_s, jpy_per_kwh=jpy_per_kwh)
    tok_per_kwh = (tok_s * 3_600_000.0) / p_wall
    return EnergyEfficiencyResult(
        wall_power_w=p_wall,
        tok_s=tok_s,
        tok_per_kwh=tok_per_kwh,
        jpy_per_1m_tok=jpy_per_1m,
        jpy_per_kwh=jpy_per_kwh,
    )


def compute_preset_energy_efficiency(
    preset: str,
    tok_s: float,
    *,
    jpy_per_kwh: float = DEFAULT_JPY_PER_KWH,
) -> EnergyEfficiencyResult:
    cfg = resolve_power_preset(preset)
    return compute_energy_efficiency(cfg["gpu_w"], cfg["cpu_w"], tok_s, jpy_per_kwh=jpy_per_kwh)


@dataclass(frozen=True)
class MtpSidecarCheckResult:
    filename: str | None
    expected_filename: str
    sha256: str | None
    expected_sha256: str
    is_dec7: bool
    is_superseded_dec4: bool
    passed: bool
    reason: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_mtp_sidecar(
    sidecar_path: str | Path | None = None,
    *,
    sha256: str | None = None,
    require_exists: bool = False,
) -> MtpSidecarCheckResult:
    """Validate v0.2.29 Dec-7 MTP sidecar filename and SHA-256 (rejecting Dec-4)."""
    filename: str | None = None
    norm_sha: str | None = sha256.strip().lower() if sha256 is not None else None
    reasons: list[str] = []

    if sidecar_path is not None:
        p = Path(sidecar_path)
        filename = p.name
        if filename != MTP_SIDECAR_FILENAME:
            reasons.append(f"filename={filename!r} != expected {MTP_SIDECAR_FILENAME!r}")
        if p.is_file():
            file_sha = _sha256_file(p)
            if norm_sha is None:
                norm_sha = file_sha
            elif not file_sha.startswith(norm_sha):
                reasons.append(f"file sha256={file_sha[:12]} != provided {norm_sha[:12]}")
        elif require_exists:
            reasons.append(f"sidecar file not found: {p}")

    is_dec4 = False
    is_dec7 = False
    if norm_sha is not None:
        if len(norm_sha) < 8 or any(ch not in "0123456789abcdef" for ch in norm_sha):
            reasons.append(f"invalid sha256 format: {norm_sha!r}")
        elif MTP_SIDECAR_DEC4_SHA256.startswith(norm_sha):
            is_dec4 = True
            reasons.append(
                f"superseded Dec-4 MTP sidecar ({norm_sha[:8]}); refresh to Dec-7 {MTP_SIDECAR_FILENAME} ({MTP_SIDECAR_DEC7_SHA256[:8]})"
            )
        elif MTP_SIDECAR_DEC7_SHA256.startswith(norm_sha):
            is_dec7 = True
        else:
            reasons.append(f"sha256={norm_sha[:12]} != Dec-7 {MTP_SIDECAR_DEC7_SHA256[:12]}")
    elif sidecar_path is None:
        reasons.append("neither sidecar_path nor sha256 provided")
    elif not reasons:
        # Filename matched and file was not required to exist on disk
        is_dec7 = True

    return MtpSidecarCheckResult(
        filename=filename,
        expected_filename=MTP_SIDECAR_FILENAME,
        sha256=norm_sha,
        expected_sha256=MTP_SIDECAR_DEC7_SHA256,
        is_dec7=is_dec7 and not reasons,
        is_superseded_dec4=is_dec4,
        passed=not reasons,
        reason="ok" if not reasons else "; ".join(reasons),
    )


@dataclass(frozen=True)
class WddmInvariantResult:
    gpu: str
    gfx: str
    vram_mib: float
    ram_mib: float
    shared_vram_mib: float
    pagefile_bytes: int
    io_read_bytes: int
    vram_cap_mib: float
    ram_cap_mib: float
    passed: bool
    violations: list[str] = field(default_factory=list)


def validate_wddm_invariants(
    *,
    vram_mib: float = 0.0,
    ram_mib: float = 0.0,
    shared_vram_mib: float = 0.0,
    pagefile_bytes: int = 0,
    pagefile_mib: float = 0.0,
    io_read_bytes: int = 0,
    io_read_mbps: float = 0.0,
    gfx: str = TARGET_GFX,
    env: Mapping[str, Any] | None = None,
) -> WddmInvariantResult:
    """Validate RX 7800 XT gfx1101 WDDM 0-SSD 14.50 GiB VRAM / 25.50 GiB RAM invariants."""
    violations: list[str] = []
    if gfx.strip().lower() != TARGET_GFX:
        violations.append(f"gfx={gfx!r} != {TARGET_GFX!r}")
    if not all(
        math.isfinite(float(x))
        for x in (vram_mib, ram_mib, shared_vram_mib, pagefile_mib, io_read_mbps)
    ):
        violations.append("memory/io metrics must be finite (no NaN/Inf)")
    else:
        if vram_mib < 0 or ram_mib < 0 or shared_vram_mib < 0:
            violations.append("memory metrics must be >= 0")
        effective_vram = vram_mib + shared_vram_mib
        if effective_vram > WDDM_0SSD_VRAM_CAP_MIB:
            violations.append(
                f"vram_mib={effective_vram:.2f} > {WDDM_0SSD_VRAM_CAP_MIB:.1f} ({WDDM_0SSD_VRAM_CAP_GIB:.2f} GiB)"
            )
        if shared_vram_mib > 0.0:
            violations.append(f"shared_vram_mib={shared_vram_mib:.2f} > 0 (WDDM shared VRAM spill forbidden)")
        if ram_mib > WDDM_0SSD_RAM_CAP_MIB:
            violations.append(
                f"ram_mib={ram_mib:.2f} > {WDDM_0SSD_RAM_CAP_MIB:.1f} ({WDDM_0SSD_RAM_CAP_GIB:.2f} GiB)"
            )
        if pagefile_bytes < 0 or pagefile_mib < 0.0 or io_read_bytes < 0 or io_read_mbps < 0.0:
            violations.append("pagefile/io metrics must be >= 0")
        if pagefile_bytes > 0 or pagefile_mib > 0.0:
            violations.append(f"0-SSD breach: pagefile_bytes={pagefile_bytes}, pagefile_mib={pagefile_mib}")
        if io_read_bytes > 0 or io_read_mbps > 0.0:
            violations.append(f"0-SSD breach: io_read_bytes={io_read_bytes}, io_read_mbps={io_read_mbps}")

    if env is not None:
        for key in ("STRATA_HC_Q8", "STRATA_HIP_GRAPH", "STRATA_HIP_VMM", "STRATA_VERIFY_ASYNC_LAUNCH"):
            if key in env and str(env[key]) != "0":
                violations.append(f"{key}={env[key]!r} must be '0'")
        if "PAL_DISABLE_SDMA" in env and str(env["PAL_DISABLE_SDMA"]) != "1":
            violations.append(f"PAL_DISABLE_SDMA={env['PAL_DISABLE_SDMA']!r} must be '1'")

    return WddmInvariantResult(
        gpu=TARGET_GPU,
        gfx=gfx,
        vram_mib=vram_mib,
        ram_mib=ram_mib,
        shared_vram_mib=shared_vram_mib,
        pagefile_bytes=pagefile_bytes,
        io_read_bytes=io_read_bytes,
        vram_cap_mib=WDDM_0SSD_VRAM_CAP_MIB,
        ram_cap_mib=WDDM_0SSD_RAM_CAP_MIB,
        passed=not violations,
        violations=violations,
    )


def trimmed_median(values: Sequence[float], trim_fraction: float = DEFAULT_TRIM_FRACTION) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("values must contain only finite numbers")
    if not math.isfinite(trim_fraction) or not (0.0 <= trim_fraction < 0.5):
        raise ValueError(f"trim_fraction must be in [0.0, 0.5), got {trim_fraction!r}")
    ordered = sorted(values)
    k = int(math.floor(len(ordered) * trim_fraction))
    if k > 0 and len(ordered) - 2 * k >= 1:
        ordered = ordered[k : len(ordered) - k]
    return float(statistics.median(ordered))


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("sorted_vals must be non-empty")
    if not math.isfinite(q) or not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0.0, 1.0], got {q!r}")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@dataclass(frozen=True)
class InterleavedGateResult:
    total_pairs: int
    kept_pairs: int
    trimmed_median_ratio: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    bootstrap_pass: bool
    sprt_decision: str
    passed: bool


def evaluate_interleaved_ababab(
    pairs: Sequence[tuple[float, float]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    min_gain: float = DEFAULT_MIN_GAIN,
    drop_first_pair: bool = True,
) -> InterleavedGateResult:
    if not pairs:
        raise ValueError("pairs must be non-empty")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot!r}")
    if not math.isfinite(min_gain) or min_gain <= 0.0:
        raise ValueError(f"min_gain must be finite and > 0, got {min_gain!r}")
    dropped = 1 if (drop_first_pair and len(pairs) > 1) else 0
    kept = list(pairs[dropped:])
    ratios: list[float] = []
    for a, b in kept:
        if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
            raise ValueError(f"Interleaved pair values must be finite and > 0, got ({a!r}, {b!r})")
        ratios.append(b / a)
    tm = trimmed_median(ratios)
    rng = random.Random(seed)
    n = len(ratios)
    boots = sorted(trimmed_median([ratios[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    ci_low, ci_high = _percentile(boots, 0.025), _percentile(boots, 0.975)

    log_r = [math.log(r) for r in ratios]
    thresh = math.log(min_gain)
    sprt_decision = "CONTINUE"
    active_looks = min(4, len(log_r))
    for k in range(1, active_looks + 1):
        nk = max(1, int(math.ceil(len(log_r) * k / active_looks)))
        sub = log_r[:nk]
        excess = statistics.fmean(sub) - thresh
        upper = 2.024 / math.sqrt(k / 4.0)
        lower = -1.645 / math.sqrt(k / 4.0)
        if nk >= 2:
            sd = statistics.stdev(sub)
            z = (float("inf") if excess > 0 else (float("-inf") if excess < 0 else 0.0)) if sd == 0.0 else excess / (sd / math.sqrt(nk))
        else:
            z = 0.0
        if z >= upper:
            sprt_decision = "ACCEPT"
            break
        if z <= lower or k == 4:
            sprt_decision = "REJECT"
            break

    boot_pass = ci_low > min_gain
    return InterleavedGateResult(len(pairs), len(kept), tm, ci_low, ci_high, boot_pass, sprt_decision, boot_pass and sprt_decision == "ACCEPT")


@dataclass(frozen=True)
class KldGateResult:
    num_positions: int
    mean_kld: float
    p99_9_kld: float
    max_kld: float
    top1_match: float
    tier: str
    passed: bool
    baseline: str = "base_w9"


def _log_softmax(logits: Sequence[float]) -> tuple[list[float], int]:
    if not logits:
        raise ValueError("logits must be non-empty")
    if not all(math.isfinite(v) for v in logits):
        raise ValueError("logits must contain only finite numbers")
    mx = max(logits)
    argmax = logits.index(mx)
    log_z = mx + math.log(sum(math.exp(v - mx) for v in logits))
    return [v - log_z for v in logits], argmax


def evaluate_kld_summary(
    mean_kld: float,
    *,
    p99_9_kld: float = 0.0,
    max_kld: float | None = None,
    top1_match: float = 1.0,
    num_positions: int = 1,
    baseline: str = "base_w9",
) -> KldGateResult:
    norm_base = baseline.strip().lower()
    if norm_base not in KLD_ALLOWED_BASELINES:
        raise ValueError(f"KLD baseline must be one of {KLD_ALLOWED_BASELINES}, got {baseline!r}")
    if (
        not (math.isfinite(mean_kld) and math.isfinite(p99_9_kld) and math.isfinite(top1_match))
        or (max_kld is not None and (not math.isfinite(max_kld) or max_kld < 0))
        or mean_kld < 0
        or p99_9_kld < 0
        or not (0.0 <= top1_match <= 1.0)
    ):
        raise ValueError("Invalid KLD summary metrics")
    tail_ok = p99_9_kld <= KLD_P999_MAX and top1_match >= KLD_TOP1_MATCH_MIN
    if mean_kld <= KLD_GOLD_MEAN_MAX and tail_ok:
        tier, passed = "GOLD", True
    elif mean_kld <= KLD_SILVER_MEAN_MAX and tail_ok:
        tier, passed = "SILVER", False
    else:
        tier, passed = "FAIL", False
    return KldGateResult(
        num_positions=num_positions,
        mean_kld=mean_kld,
        p99_9_kld=p99_9_kld,
        max_kld=p99_9_kld if max_kld is None else max_kld,
        top1_match=top1_match,
        tier=tier,
        passed=passed,
        baseline=norm_base,
    )


def evaluate_kld_pairs(
    ref_seq: Sequence[Sequence[float]],
    cand_seq: Sequence[Sequence[float]],
    *,
    baseline: str = "base_w9",
) -> KldGateResult:
    if len(ref_seq) != len(cand_seq) or not ref_seq:
        raise ValueError("Mismatched or empty logit sequences")
    norm_base = baseline.strip().lower()
    if norm_base not in KLD_ALLOWED_BASELINES:
        raise ValueError(f"KLD baseline must be one of {KLD_ALLOWED_BASELINES}, got {baseline!r}")
    klds: list[float] = []
    hits = 0
    for r, c in zip(ref_seq, cand_seq):
        if len(r) != len(c) or not r:
            raise ValueError("Mismatched or empty logit vectors")
        lp, rt = _log_softmax(r)
        lq, ct = _log_softmax(c)
        kl = max(0.0, sum(math.exp(p) * (p - q) for p, q in zip(lp, lq)))
        klds.append(kl)
        if rt == ct:
            hits += 1
    sk = sorted(klds)
    mean_kl = statistics.fmean(klds)
    p999 = _percentile(sk, 0.999)
    top1 = hits / len(klds)
    tail_ok = p999 <= KLD_P999_MAX and top1 >= KLD_TOP1_MATCH_MIN
    if mean_kl <= KLD_GOLD_MEAN_MAX and tail_ok:
        tier, passed = "GOLD", True
    elif mean_kl <= KLD_SILVER_MEAN_MAX and tail_ok:
        tier, passed = "SILVER", False
    else:
        tier, passed = "FAIL", False
    return KldGateResult(len(klds), mean_kl, p999, sk[-1], top1, tier, passed, norm_base)


def kld_deterministic_bundle() -> dict[str, Any]:
    return {"env": dict(KLD_DETERMINISTIC_ENV), "cli_args": list(KLD_DETERMINISTIC_CLI_ARGS)}


def _max_nonoverlapping_ngram_repeats(text: str, n: int = 32) -> int:
    if len(text) < n * 2:
        return 1
    counts: dict[str, int] = {}
    last_end: dict[str, int] = {}
    best = 1
    for i in range(0, len(text) - n + 1):
        gram = text[i : i + n]
        if i >= last_end.get(gram, 0):
            c = counts.get(gram, 0) + 1
            counts[gram] = c
            last_end[gram] = i + n
            if c > best:
                best = c
    return best


@dataclass(frozen=True)
class FastGateRecordResult:
    record_id: str
    non_jis_hanzi: list[str]
    hangul_count: int
    bopomofo_count: int
    zh_func_word_matches: list[str]
    max_32gram_repeats: int
    loop_detected: bool
    register_consistency: float
    overthink_marker_rate: float
    elapsed_ms: float
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)


def evaluate_ja_watchdog(text: str, *, record_id: str = "0") -> FastGateRecordResult:
    t0 = time.perf_counter()
    hangul_n = len(_RE_HANGUL.findall(text))
    bopomofo_n = len(_RE_BOPOMOFO.findall(text))
    zh_matches = _RE_ZH_FUNC_WORDS.findall(text)

    non_jis: list[str] = []
    try:
        text.encode("cp932")
    except UnicodeEncodeError:
        jis_set = _get_jis_hanzi_set()
        seen: set[str] = set()
        for ch in _RE_CJK_IDEOGRAPH.findall(text):
            if ch not in jis_set and ch not in seen:
                seen.add(ch)
                non_jis.append(ch)

    max_rep = _max_nonoverlapping_ngram_repeats(text, 32)
    loop_det = max_rep >= 3

    prose = _RE_CODE_FENCE.sub("", text)
    polite = len(_RE_POLITE_END.findall(prose))
    plain = len(_RE_PLAIN_END.findall(prose))
    tot_end = polite + plain
    reg_cons = (max(polite, plain) / tot_end) if tot_end > 0 else 1.0

    sentences = max(1, len([s for s in _RE_SENTENCE_SPLIT.split(prose) if s.strip()]))
    overthink_n = len(_RE_OVERTHINK.findall(text))
    overthink_rate = overthink_n / sentences

    reasons: list[str] = []
    if non_jis:
        reasons.append(f"non_jis_hanzi={''.join(non_jis[:8])}")
    if hangul_n:
        reasons.append(f"hangul={hangul_n}")
    if bopomofo_n:
        reasons.append(f"bopomofo={bopomofo_n}")
    if zh_matches:
        reasons.append(f"zh_func_words={zh_matches[:4]}")
    if loop_det:
        reasons.append(f"32gram_loop={max_rep}")
    if tot_end >= 2 and reg_cons < 0.85:
        reasons.append(f"register_consistency={reg_cons:.2f}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FastGateRecordResult(
        record_id=record_id,
        non_jis_hanzi=non_jis,
        hangul_count=hangul_n,
        bopomofo_count=bopomofo_n,
        zh_func_word_matches=zh_matches,
        max_32gram_repeats=max_rep,
        loop_detected=loop_det,
        register_consistency=round(reg_cons, 4),
        overthink_marker_rate=round(overthink_rate, 4),
        elapsed_ms=round(elapsed_ms, 4),
        passed=not reasons,
        failure_reasons=reasons,
    )


def _emit_json(payload: Any, out_path: Path | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=str(out_path.parent),
                prefix=f".{out_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(text + "\n")
                fh.flush()
            os.replace(tmp_path, out_path)
        except BaseException:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
    else:
        print(text)


def _populate_energy_fields(
    target: dict[str, Any],
    *,
    ja_tok_s: float,
    power_preset: str | None,
    gpu_w: float | None,
    cpu_w: float | None,
    jpy_per_kwh: float,
) -> None:
    if power_preset is not None:
        eff = compute_preset_energy_efficiency(power_preset, ja_tok_s, jpy_per_kwh=jpy_per_kwh)
        target["power_preset"] = power_preset
    elif gpu_w is not None and cpu_w is not None:
        eff = compute_energy_efficiency(gpu_w, cpu_w, ja_tok_s, jpy_per_kwh=jpy_per_kwh)
    else:
        return
    target["wall_power_w"] = round(eff.wall_power_w, 2)
    target["jpy_per_kwh"] = round(eff.jpy_per_kwh, 2)
    target["tok_per_kwh"] = round(eff.tok_per_kwh, 2)
    target["jpy_per_1m_tok"] = round(eff.jpy_per_1m_tok, 3)
    target["jpy_per_1m_out"] = round(eff.jpy_per_1m_tok, 3)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_gate.py")
    parser.add_argument("--mode", choices=("bench", "kld", "fast-gate", "full"), default="bench")
    parser.add_argument("--kld-deterministic", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--power-preset", choices=tuple(POWER_PRESETS.keys()), default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ja", type=float)
    parser.add_argument("--code", type=float)
    parser.add_argument("--p16k", type=float)
    parser.add_argument("--gpu-w", type=float)
    parser.add_argument("--cpu-w", type=float)
    parser.add_argument("--jpy-per-kwh", type=float, default=DEFAULT_JPY_PER_KWH)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--mtp-sidecar", type=str, default=None)
    parser.add_argument("--mtp-sha256", type=str, default=None)
    parser.add_argument("--vram-mib", type=float, default=None)
    parser.add_argument("--ram-mib", type=float, default=None)
    parser.add_argument("--shared-vram-mib", type=float, default=0.0)
    parser.add_argument("--pagefile-bytes", type=int, default=0)
    parser.add_argument("--io-read-bytes", type=int, default=0)
    parser.add_argument("--kld-mean", type=float, default=None)
    parser.add_argument("--kld-p999", type=float, default=0.0)
    parser.add_argument("--kld-top1", type=float, default=1.0)
    parser.add_argument("--kld-baseline", type=str, default="base_w9")
    args = parser.parse_args(argv)

    if args.kld_deterministic:
        _emit_json(kld_deterministic_bundle(), args.out)
        return 0
    if args.baseline_only:
        ja = args.ja if args.ja is not None else REF_JA_TOK_S
        code = args.code if args.code is not None else REF_CODE_TOK_S
        p16k = args.p16k if args.p16k is not None else REF_P16K_TOK_S
        payload: dict[str, Any] = {
            "mode": "baseline_only",
            "baseline": {
                "ja_toks": ja,
                "code_toks": code,
                "p16k_toks": p16k,
                "s_40_40_20": round(compute_composite_score(ja, code, p16k), 5),
            },
            "kld_deterministic": kld_deterministic_bundle(),
        }
        _populate_energy_fields(
            payload["baseline"],
            ja_tok_s=ja,
            power_preset=args.power_preset,
            gpu_w=args.gpu_w,
            cpu_w=args.cpu_w,
            jpy_per_kwh=args.jpy_per_kwh,
        )
        _emit_json(payload, args.out)
        return 0

    if args.mode == "bench":
        out: dict[str, Any] = {}
        ok = True
        if args.ja and args.code and args.p16k:
            out["s_40_40_20"] = round(compute_composite_score(args.ja, args.code, args.p16k), 5)
        if args.ja:
            _populate_energy_fields(
                out,
                ja_tok_s=args.ja,
                power_preset=args.power_preset,
                gpu_w=args.gpu_w,
                cpu_w=args.cpu_w,
                jpy_per_kwh=args.jpy_per_kwh,
            )
        if args.mtp_sidecar is not None or args.mtp_sha256 is not None:
            mtp_res = validate_mtp_sidecar(args.mtp_sidecar, sha256=args.mtp_sha256)
            out["mtp_sidecar"] = asdict(mtp_res)
            ok = ok and mtp_res.passed
        if args.vram_mib is not None or args.ram_mib is not None:
            wddm_res = validate_wddm_invariants(
                vram_mib=args.vram_mib or 0.0,
                ram_mib=args.ram_mib or 0.0,
                shared_vram_mib=args.shared_vram_mib,
                pagefile_bytes=args.pagefile_bytes,
                io_read_bytes=args.io_read_bytes,
            )
            out["wddm_invariants"] = asdict(wddm_res)
            ok = ok and wddm_res.passed
        _emit_json(out, args.out)
        return 0 if ok else 1

    if args.mode == "kld":
        if args.input:
            data = json.loads(args.input.read_text(encoding="utf-8"))
            if "ref_logits" in data and "cand_logits" in data:
                kld_res = evaluate_kld_pairs(
                    data["ref_logits"],
                    data["cand_logits"],
                    baseline=data.get("baseline", args.kld_baseline),
                )
            else:
                kld_res = evaluate_kld_summary(
                    float(data["mean_kld"]),
                    p99_9_kld=float(data.get("p99_9_kld", 0.0)),
                    max_kld=data.get("max_kld"),
                    top1_match=float(data.get("top1_match", 1.0)),
                    num_positions=int(data.get("num_positions", 1)),
                    baseline=str(data.get("baseline", args.kld_baseline)),
                )
        elif args.kld_mean is not None:
            kld_res = evaluate_kld_summary(
                args.kld_mean,
                p99_9_kld=args.kld_p999,
                top1_match=args.kld_top1,
                baseline=args.kld_baseline,
            )
        else:
            _emit_json({"error": "Provide --input or --kld-mean for --mode kld"}, args.out)
            return 1
        _emit_json(asdict(kld_res), args.out)
        return 0 if kld_res.passed else 1

    if args.mode == "fast-gate" and args.input:
        recs = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
        results = [evaluate_ja_watchdog(r.get("text", ""), record_id=str(r.get("id", i))) for i, r in enumerate(recs)]
        ok = all(r.passed for r in results)
        _emit_json({"passed": ok, "records": [asdict(r) for r in results]}, args.out)
        return 0 if ok else 1

    if args.mode == "full":
        data = json.loads(args.input.read_text(encoding="utf-8")) if args.input else {}
        full_out: dict[str, Any] = {"mode": "full"}
        checks_ok = True

        bench_cfg = data.get("bench", {}) if isinstance(data.get("bench"), Mapping) else {}
        ja = args.ja if args.ja is not None else bench_cfg.get("ja_toks")
        code = args.code if args.code is not None else bench_cfg.get("code_toks")
        p16k = args.p16k if args.p16k is not None else bench_cfg.get("p16k_toks")
        if ja and code and p16k:
            bench_out: dict[str, Any] = {"s_40_40_20": round(compute_composite_score(float(ja), float(code), float(p16k)), 5)}
            _populate_energy_fields(
                bench_out,
                ja_tok_s=float(ja),
                power_preset=args.power_preset or bench_cfg.get("power_preset"),
                gpu_w=args.gpu_w if args.gpu_w is not None else bench_cfg.get("gpu_w"),
                cpu_w=args.cpu_w if args.cpu_w is not None else bench_cfg.get("cpu_w"),
                jpy_per_kwh=float(bench_cfg.get("jpy_per_kwh", args.jpy_per_kwh)),
            )
            full_out["bench"] = bench_out

        kld_cfg = data.get("kld")
        if isinstance(kld_cfg, Mapping):
            if "ref_logits" in kld_cfg and "cand_logits" in kld_cfg:
                kld_res = evaluate_kld_pairs(
                    kld_cfg["ref_logits"],
                    kld_cfg["cand_logits"],
                    baseline=str(kld_cfg.get("baseline", args.kld_baseline)),
                )
            else:
                kld_res = evaluate_kld_summary(
                    float(kld_cfg["mean_kld"]),
                    p99_9_kld=float(kld_cfg.get("p99_9_kld", 0.0)),
                    top1_match=float(kld_cfg.get("top1_match", 1.0)),
                    baseline=str(kld_cfg.get("baseline", args.kld_baseline)),
                )
            full_out["kld"] = asdict(kld_res)
            checks_ok = checks_ok and kld_res.passed
        elif args.kld_mean is not None:
            kld_res = evaluate_kld_summary(
                args.kld_mean,
                p99_9_kld=args.kld_p999,
                top1_match=args.kld_top1,
                baseline=args.kld_baseline,
            )
            full_out["kld"] = asdict(kld_res)
            checks_ok = checks_ok and kld_res.passed

        wddm_cfg = data.get("wddm", data.get("invariants"))
        if isinstance(wddm_cfg, Mapping) or args.vram_mib is not None or args.ram_mib is not None:
            wc = wddm_cfg if isinstance(wddm_cfg, Mapping) else {}
            wddm_res = validate_wddm_invariants(
                vram_mib=float(args.vram_mib if args.vram_mib is not None else wc.get("vram_mib", 0.0)),
                ram_mib=float(args.ram_mib if args.ram_mib is not None else wc.get("ram_mib", 0.0)),
                shared_vram_mib=float(args.shared_vram_mib or wc.get("shared_vram_mib", 0.0)),
                pagefile_bytes=int(args.pagefile_bytes or wc.get("pagefile_bytes", 0)),
                io_read_bytes=int(args.io_read_bytes or wc.get("io_read_bytes", 0)),
                gfx=str(wc.get("gfx", TARGET_GFX)),
                env=wc.get("env") if isinstance(wc.get("env"), Mapping) else None,
            )
            full_out["wddm_invariants"] = asdict(wddm_res)
            checks_ok = checks_ok and wddm_res.passed

        mtp_cfg = data.get("mtp_sidecar")
        if isinstance(mtp_cfg, Mapping) or args.mtp_sidecar is not None or args.mtp_sha256 is not None:
            mc = mtp_cfg if isinstance(mtp_cfg, Mapping) else {}
            mtp_res = validate_mtp_sidecar(
                args.mtp_sidecar if args.mtp_sidecar is not None else mc.get("path", mc.get("filename")),
                sha256=args.mtp_sha256 if args.mtp_sha256 is not None else mc.get("sha256"),
            )
            full_out["mtp_sidecar"] = asdict(mtp_res)
            checks_ok = checks_ok and mtp_res.passed

        fg_recs = data.get("fast_gate_records")
        if isinstance(fg_recs, list):
            fg_results = [evaluate_ja_watchdog(r.get("text", ""), record_id=str(r.get("id", i))) for i, r in enumerate(fg_recs)]
            fg_ok = all(r.passed for r in fg_results)
            full_out["fast_gate"] = {"passed": fg_ok, "records": [asdict(r) for r in fg_results]}
            checks_ok = checks_ok and fg_ok

        full_out["passed"] = checks_ok
        _emit_json(full_out, args.out)
        return 0 if checks_ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
