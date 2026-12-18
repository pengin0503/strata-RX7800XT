#!/usr/bin/env python3
"""Future-Quantization Transcoder & 0-SSD Recipe Manifest Generator
for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on RX 7800 XT
(16 GB VRAM + 32 GB DDR5 RAM).

Capabilities:
  - Inspects a Mistral `params.json` + `consolidated.safetensors.index.json`
    (real checkpoint or synthetic test directory) and generates a validated
    `nemochonk_quant_manifest.json`.
  - Assigns explicit per-tensor and per-role target quantization codecs
    (trunk, router, shared_expert, dense_ffn, hot_vram_routed_experts,
    cold_ddr5_routed_experts, mtp) for ANY current or future quantization
    codec (`--custom-quant NAME:BPW[:BLOCK[:SCALE[:QUALITY_SAFE]]]`).
  - Hard `qscale_weight` E4M3 Grid Verification: scans BF16 trunk tensors +
    `qscale_weight` metadata, embeds explicit `scale_mode: "E4M3GridRoundOnly"`
    (never rescaling by `qscale_weight`), and provides
    `verify_e4m3_grid_rounding(weights, qscale)` to catch the `1/4096`
    rescaling bug (`InvalidMultiplyScale`).
  - Emits exact per-sublayer placement rules (`VRAM` vs `DDR5_RAM`) across
    all 72 sublayers (including all 28 MoE sublayers), guaranteeing strict
    0-SSD spill (`ssd_spill_bytes == 0`) for the selected hardware profile
    (`ubuntu_rocm102`, `windows_wddm`, or custom VRAM+RAM).
  - Atomic JSON writes (`tempfile` + `os.replace`), Python stdlib only,
    strict NaN/Inf and path-traversal guards.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Ensure sibling tools/ modules can be imported regardless of invocation CWD.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from _rx7800xt_common import validate_finite_float as _common_validate_float, validate_int as _common_validate_int  # noqa: E402
import nemochonk_rx7800xt_planner as planner  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (aligned with nemochonk_config.hpp & nemochonk_quant_codec.hpp)
# ---------------------------------------------------------------------------

MANIFEST_SCHEMA_VERSION = "1.0.0"

# OCP FP8 E4M3FN constants (1 sign, 4 exponent bits bias=7, 3 mantissa bits).
# Max normal value is 448.0 = (1 + 6/8) * 2^(15 - 7) = 1.75 * 256.
FP8_E4M3_MAX = 448.0
FP8_E4M3_EXPONENT_BIAS = 7
FP8_E4M3_MIN_SUBNORMAL = 2.0 ** -9  # 0.001953125

# TrunkScaleMode enum strings (exact match to strata::nemochonk::TrunkScaleMode)
TRUNK_SCALE_MODE_E4M3_GRID_ROUND_ONLY = "E4M3GridRoundOnly"
TRUNK_SCALE_MODE_PRE_CONVERTED_DIRECT = "PreConvertedDirect"
TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE = "InvalidMultiplyScale"

# Canonical tensor roles covered by the manifest
TENSOR_ROLES: Tuple[str, ...] = (
    "trunk",
    "router",
    "shared_expert",
    "dense_ffn",
    "hot_vram_routed_experts",
    "cold_ddr5_routed_experts",
    "mtp",
)

SUBLAYER_CHAR_TO_KIND: Dict[str, str] = {
    "M": "GdpLinear",
    "*": "DsaSparse",
    "E": "MoeFfn",
    "-": "DenseFfn",
}

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_INDEX_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")
_QSCALE_SUFFIX = ".qscale_weight"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TranscoderError(ValueError):
    """Base error for NemoChonk transcoder validation failures."""


class ZeroSsdSpillError(TranscoderError):
    """Raised when a quantization recipe violates the hard 0-SSD invariant."""


class PathTraversalError(TranscoderError):
    """Raised when an unsafe or escaping path is supplied."""


class QScaleRescalingBugError(TranscoderError):
    """Raised when forbidden qscale_weight multiplication is detected."""


# ---------------------------------------------------------------------------
# Strict NaN/Inf & path-traversal guards
# ---------------------------------------------------------------------------


def _reject_non_finite_json_constant(token: str) -> Any:
    raise TranscoderError(f"Non-finite JSON constant rejected: {token!r}")


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    return _common_validate_float(
        value,
        name,
        min_value=min_value,
        max_value=max_value,
        strictly_positive=strictly_positive,
        error_cls=TranscoderError,
    )


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    return _common_validate_int(
        value,
        name,
        min_value=min_value,
        max_value=max_value,
        error_cls=TranscoderError,
    )


def _assert_no_non_finite_recursive(obj: Any, path: str = "$") -> None:
    """Recursively verify a JSON-compatible structure contains zero NaN/Inf values."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise TranscoderError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_non_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_non_finite_recursive(item, f"{path}[{idx}]")


def validate_safe_path(
    raw_path: str | Path,
    *,
    base_dir: Optional[Path] = None,
    must_exist: bool = False,
    allow_absolute: bool = True,
) -> Path:
    """Validate a filesystem path against null-byte injection and traversal escapes."""
    text = str(raw_path)
    if not text or not text.strip():
        raise PathTraversalError("Path must be a non-empty string")
    if "\x00" in text:
        raise PathTraversalError("Null byte rejected in path")

    posix_parts = PurePosixPath(text.replace("\\", "/")).parts
    if ".." in posix_parts:
        raise PathTraversalError(f"Path traversal component '..' rejected: {text!r}")

    p = Path(text)
    if not allow_absolute and (p.is_absolute() or PureWindowsPath(text).is_absolute()):
        raise PathTraversalError(f"Absolute path rejected: {text!r}")

    if base_dir is not None:
        resolved_base = base_dir.resolve()
        candidate = (resolved_base / p).resolve() if not p.is_absolute() else p.resolve()
        try:
            candidate.relative_to(resolved_base)
        except ValueError as exc:
            raise PathTraversalError(
                f"Path {text!r} escapes base directory {str(resolved_base)!r}"
            ) from exc
        resolved = candidate
    else:
        resolved = p.resolve()

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Required path does not exist: {resolved}")
    return resolved


def validate_shard_filename(shard_name: str, checkpoint_dir: Optional[Path] = None) -> str:
    """Strictly validate a safetensors shard filename from weight_map."""
    if not isinstance(shard_name, str) or not shard_name.strip():
        raise PathTraversalError(f"Invalid shard filename: {shard_name!r}")
    if "\x00" in shard_name:
        raise PathTraversalError(f"Null byte in shard filename: {shard_name!r}")
    if "\\" in shard_name:
        raise PathTraversalError(f"Backslash rejected in shard filename: {shard_name!r}")
    posix = PurePosixPath(shard_name)
    win = PureWindowsPath(shard_name)
    if posix.is_absolute() or win.is_absolute() or win.drive:
        raise PathTraversalError(f"Absolute shard path rejected: {shard_name!r}")
    if ".." in posix.parts:
        raise PathTraversalError(f"Path traversal in shard filename rejected: {shard_name!r}")
    if len(posix.parts) != 1 or posix.name in (".", ".."):
        raise PathTraversalError(
            f"Shard filename must be a plain basename inside checkpoint_dir: {shard_name!r}"
        )
    if checkpoint_dir is not None:
        validate_safe_path(shard_name, base_dir=checkpoint_dir, must_exist=False, allow_absolute=False)
    return shard_name


def load_json_strict(path: Path) -> Any:
    """Load JSON rejecting NaN/Infinity/-Infinity constants."""
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_non_finite_json_constant)
    _assert_no_non_finite_recursive(data, str(path.name))
    return data


def atomic_write_json(target_path: str | Path, payload: Dict[str, Any]) -> Path:
    """Atomically write JSON via tempfile + fsync + os.replace with allow_nan=False."""
    resolved = validate_safe_path(target_path, must_exist=False, allow_absolute=True)
    _assert_no_non_finite_recursive(payload, "manifest")
    serialized = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"

    parent = resolved.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=".tmp_nemochonk_manifest_",
            suffix=".json",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, str(resolved))
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return resolved


# ---------------------------------------------------------------------------
# Hard qscale_weight E4M3 Grid Verification
# ---------------------------------------------------------------------------


def _quantize_scalar_to_e4m3(value: float) -> float:
    """Round a finite float to the nearest representable OCP FP8 E4M3FN value.

    Format: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits.
    - Max normal value: 448.0 (exp_field=15, mant=6; exp_field=15,mant=7 is NaN).
    - Subnormals: exp_field=0, step = 2^-9 = 1/512, range [0, 7/512].
    - Normals: exp_field in [1..15], value = (1 + m/8) * 2^(e - 7).
    """
    v = _validate_finite_float(value, "e4m3_input")
    if v == 0.0:
        return 0.0
    sign = -1.0 if v < 0.0 else 1.0
    av = abs(v)
    if av >= FP8_E4M3_MAX:
        return sign * FP8_E4M3_MAX

    # Subnormal threshold: smallest normal is 2^-6 = 0.015625 (= 8 * 2^-9).
    min_normal = 2.0 ** (1 - FP8_E4M3_EXPONENT_BIAS)  # 2^-6
    if av < min_normal:
        # Round-to-nearest-even in units of 2^-9
        units = round(av / FP8_E4M3_MIN_SUBNORMAL)
        if units >= 8:
            return sign * min_normal
        return sign * (units * FP8_E4M3_MIN_SUBNORMAL)

    # Normal range
    exp = math.floor(math.log2(av))
    # Clamp exponent to [1 - bias, 15 - bias] = [-6, 8]
    exp = max(-6, min(8, exp))
    scale = 2.0 ** exp
    mant_scaled = round((av / scale - 1.0) * 8.0)
    if mant_scaled >= 8:
        exp += 1
        mant_scaled = 0
    if exp > 8 or (exp == 8 and mant_scaled >= 7):
        return sign * FP8_E4M3_MAX
    return sign * ((1.0 + mant_scaled / 8.0) * (2.0 ** exp))


@dataclass(frozen=True)
class E4M3GridVerificationResult:
    ok: bool
    scale_mode: str
    rescaling_bug_detected: bool
    max_abs_weight: float
    qscale: float
    max_abs_over_qscale: float
    expected_e4m3_max: float
    magnitude_ratio_if_multiplied: float
    candidate_magnitude_ratio: Optional[float]
    max_round_error: float
    grid_rounded_weights: Tuple[float, ...]
    reason: str


def verify_e4m3_grid_rounding(
    weights: Sequence[float],
    qscale: float,
    *,
    candidate_weights: Optional[Sequence[float]] = None,
    rtol: float = 0.05,
) -> E4M3GridVerificationResult:
    """Verify BF16 trunk weights + `qscale_weight` E4M3 grid marker semantics.

    In native Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) checkpoints,
    `qscale_weight` is an E4M3 grid marker satisfying `max(|W / qscale|) == 448.0`,
    NOT a dequantization multiplier. Multiplying `W * qscale` divides weights by
    ~4096 (when `max|W| ~ 0.109`) and collapses generation into garbage.

    This verifier:
      1. Rejects empty sequences, non-finite (NaN/Inf) values, and non-positive `qscale`.
      2. Checks whether `weights` itself already suffered the `1/4096` rescaling bug
         (e.g., `max|W / qscale|` collapsed far below `448.0`, or `qscale` does not
         match `max|W| / 448.0`).
      3. Computes safe `E4M3GridRoundOnly` rounded weights:
            `w_grid = e4m3_round(w / qscale) * qscale`
         preserving original weight magnitude (`max|w_grid| ≈ max|W|`).
      4. If `candidate_weights` is provided, checks whether `candidate_weights`
         was erroneously produced by multiplying `weights * qscale` (the `1/4096`
         rescaling bug) or otherwise diverges from E4M3 grid rounding.
    """
    if not isinstance(weights, (list, tuple)) or len(weights) == 0:
        raise TranscoderError("weights must be a non-empty sequence of finite numbers")

    qs = _validate_finite_float(qscale, "qscale", strictly_positive=True)
    tol = _validate_finite_float(rtol, "rtol", min_value=0.0, max_value=0.5)

    clean_weights: List[float] = [
        _validate_finite_float(w, f"weights[{i}]") for i, w in enumerate(weights)
    ]
    max_abs_w = max(abs(w) for w in clean_weights)
    if max_abs_w == 0.0:
        raise TranscoderError("weights cannot be all zeros when verifying qscale_weight")

    max_abs_over_qscale = max_abs_w / qs
    grid_rounded: List[float] = []
    max_err = 0.0
    for w in clean_weights:
        q_scaled = _quantize_scalar_to_e4m3(w / qs)
        w_round = q_scaled * qs
        grid_rounded.append(w_round)
        err = abs(w_round - w)
        if err > max_err:
            max_err = err

    # Check if candidate_weights was supplied (e.g. auditing a transcoded tensor)
    cand_ratio: Optional[float] = None
    if candidate_weights is not None:
        if not isinstance(candidate_weights, (list, tuple)) or len(candidate_weights) != len(clean_weights):
            raise TranscoderError("candidate_weights must match weights length")
        clean_cand = [
            _validate_finite_float(w, f"candidate_weights[{i}]")
            for i, w in enumerate(candidate_weights)
        ]
        max_abs_cand = max(abs(w) for w in clean_cand)
        cand_ratio = max_abs_cand / max_abs_w

        # Detect the classic W * qscale (1/4096) rescaling bug!
        # If candidate magnitude collapsed to ~qscale * max_abs_w (within 10x of qscale and << 0.25)
        if cand_ratio < 0.1 and (
            abs(cand_ratio - qs) <= max(qs * 0.25, 1e-6) or cand_ratio <= 0.01
        ):
            return E4M3GridVerificationResult(
                ok=False,
                scale_mode=TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE,
                rescaling_bug_detected=True,
                max_abs_weight=max_abs_w,
                qscale=qs,
                max_abs_over_qscale=max_abs_over_qscale,
                expected_e4m3_max=FP8_E4M3_MAX,
                magnitude_ratio_if_multiplied=qs,
                candidate_magnitude_ratio=cand_ratio,
                max_round_error=max_err,
                grid_rounded_weights=tuple(grid_rounded),
                reason=(
                    f"Detected forbidden qscale_weight rescaling bug (InvalidMultiplyScale): "
                    f"candidate magnitude collapsed by {cand_ratio:.6g}x (expected ~1.0x, "
                    f"qscale={qs:.6g} ~ 1/{(1.0 / qs):.1f})."
                ),
            )

        # Also check element-wise fidelity against E4M3 grid-rounded weights
        cand_vs_grid_err = max(abs(c - g) for c, g in zip(clean_cand, grid_rounded))
        if cand_vs_grid_err > max(max_abs_w * (tol + 0.08), 1e-6):
            return E4M3GridVerificationResult(
                ok=False,
                scale_mode=TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE,
                rescaling_bug_detected=True,
                max_abs_weight=max_abs_w,
                qscale=qs,
                max_abs_over_qscale=max_abs_over_qscale,
                expected_e4m3_max=FP8_E4M3_MAX,
                magnitude_ratio_if_multiplied=qs,
                candidate_magnitude_ratio=cand_ratio,
                max_round_error=max_err,
                grid_rounded_weights=tuple(grid_rounded),
                reason=(
                    f"Candidate weights diverge from E4M3GridRoundOnly output "
                    f"(max_err={cand_vs_grid_err:.6g}, ratio={cand_ratio:.6g})."
                ),
            )

    # Check whether input weights themselves already suffered W * qscale collapse
    # (when W was already multiplied by qscale, max|W/qscale| == max|W_orig| << 448).
    rel_diff_from_448 = abs(max_abs_over_qscale - FP8_E4M3_MAX) / FP8_E4M3_MAX
    if max_abs_over_qscale < FP8_E4M3_MAX * 0.1:
        return E4M3GridVerificationResult(
            ok=False,
            scale_mode=TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE,
            rescaling_bug_detected=True,
            max_abs_weight=max_abs_w,
            qscale=qs,
            max_abs_over_qscale=max_abs_over_qscale,
            expected_e4m3_max=FP8_E4M3_MAX,
            magnitude_ratio_if_multiplied=qs,
            candidate_magnitude_ratio=cand_ratio,
            max_round_error=max_err,
            grid_rounded_weights=tuple(grid_rounded),
            reason=(
                f"Detected probable pre-applied qscale_weight rescaling bug: "
                f"max|W/qscale|={max_abs_over_qscale:.6g} << {FP8_E4M3_MAX:.1f} "
                f"(expected max|W/qscale|==448.0 for E4M3GridRoundOnly)."
            ),
        )

    if rel_diff_from_448 > tol:
        return E4M3GridVerificationResult(
            ok=False,
            scale_mode=TRUNK_SCALE_MODE_E4M3_GRID_ROUND_ONLY,
            rescaling_bug_detected=False,
            max_abs_weight=max_abs_w,
            qscale=qs,
            max_abs_over_qscale=max_abs_over_qscale,
            expected_e4m3_max=FP8_E4M3_MAX,
            magnitude_ratio_if_multiplied=qs,
            candidate_magnitude_ratio=cand_ratio,
            max_round_error=max_err,
            grid_rounded_weights=tuple(grid_rounded),
            reason=(
                f"E4M3 grid marker mismatch: max|W/qscale|={max_abs_over_qscale:.4f}, "
                f"expected {FP8_E4M3_MAX:.1f} +/- {tol * 100:.1f}%."
            ),
        )

    return E4M3GridVerificationResult(
        ok=True,
        scale_mode=TRUNK_SCALE_MODE_E4M3_GRID_ROUND_ONLY,
        rescaling_bug_detected=False,
        max_abs_weight=max_abs_w,
        qscale=qs,
        max_abs_over_qscale=max_abs_over_qscale,
        expected_e4m3_max=FP8_E4M3_MAX,
        magnitude_ratio_if_multiplied=qs,
        candidate_magnitude_ratio=cand_ratio,
        max_round_error=max_err,
        grid_rounded_weights=tuple(grid_rounded),
        reason=(
            f"Verified E4M3GridRoundOnly: max|W/qscale|={max_abs_over_qscale:.4f} "
            f"(~448.0); weights rounded to E4M3 grid without rescaling."
        ),
    )


# ---------------------------------------------------------------------------
# Checkpoint inspection (`params.json` + `consolidated.safetensors.index.json`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SublayerDescriptor:
    index: int
    symbol: str
    kind: str


def parse_hybrid_pattern(pattern: str) -> Tuple[SublayerDescriptor, ...]:
    if not isinstance(pattern, str) or len(pattern) != planner.NUM_SUBLAYERS:
        raise TranscoderError(
            f"hybrid_pattern must be a {planner.NUM_SUBLAYERS}-char string, "
            f"got length {len(pattern) if isinstance(pattern, str) else 'N/A'}"
        )
    descriptors: List[SublayerDescriptor] = []
    counts = {"M": 0, "*": 0, "E": 0, "-": 0}
    for idx, ch in enumerate(pattern):
        if ch not in SUBLAYER_CHAR_TO_KIND:
            raise TranscoderError(f"Invalid hybrid_pattern symbol {ch!r} at sublayer {idx}")
        counts[ch] += 1
        descriptors.append(SublayerDescriptor(index=idx, symbol=ch, kind=SUBLAYER_CHAR_TO_KIND[ch]))

    if (
        counts["M"] != planner.NUM_GDP_LAYERS
        or counts["*"] != planner.NUM_DSA_LAYERS
        or counts["E"] != planner.NUM_MOE_LAYERS
        or counts["-"] != planner.NUM_DENSE_LAYERS
    ):
        raise TranscoderError(
            f"hybrid_pattern layer counts mismatch NemoChonk-Nano: got {counts}, "
            f"expected M={planner.NUM_GDP_LAYERS}, *={planner.NUM_DSA_LAYERS}, "
            f"E={planner.NUM_MOE_LAYERS}, -={planner.NUM_DENSE_LAYERS}"
        )
    return tuple(descriptors)


@dataclass(frozen=True)
class CheckpointInspection:
    checkpoint_dir: str
    model_name: str
    hybrid_pattern: str
    sublayers: Tuple[SublayerDescriptor, ...]
    dim: int
    hidden_dim: int
    vocab_size: int
    max_position_embeddings: int
    moe_num_routed_experts: int
    moe_top_k: int
    moe_num_shared_experts: int
    num_mtp_layers: int
    weight_map: Dict[str, str]
    shard_files: Tuple[str, ...]
    qscale_weight_tensors: Tuple[str, ...]
    paired_bf16_trunk_tensors: Tuple[str, ...]
    orphaned_qscale_tensors: Tuple[str, ...]
    detected_scale_mode: str
    params_raw: Dict[str, Any]
    index_metadata: Dict[str, Any]


def inspect_checkpoint(checkpoint_dir: str | Path) -> CheckpointInspection:
    """Inspect Mistral `params.json` + `consolidated.safetensors.index.json`."""
    ckpt_path = validate_safe_path(checkpoint_dir, must_exist=True, allow_absolute=True)
    if not ckpt_path.is_dir():
        raise TranscoderError(f"Checkpoint path is not a directory: {ckpt_path}")

    params_path = validate_safe_path(
        "params.json", base_dir=ckpt_path, must_exist=True, allow_absolute=False
    )
    index_path = validate_safe_path(
        "consolidated.safetensors.index.json",
        base_dir=ckpt_path,
        must_exist=True,
        allow_absolute=False,
    )

    params = load_json_strict(params_path)
    if not isinstance(params, dict):
        raise TranscoderError("params.json must contain a JSON object")

    index_data = load_json_strict(index_path)
    if not isinstance(index_data, dict):
        raise TranscoderError("consolidated.safetensors.index.json must contain a JSON object")

    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise TranscoderError("consolidated.safetensors.index.json must contain a non-empty 'weight_map'")

    # Validate quantization metadata in params.json against forbidden qscale rescaling
    quant_meta = params.get("quantization", {})
    if not isinstance(quant_meta, dict):
        raise TranscoderError("params.json 'quantization' field must be an object")

    raw_scale_mode = quant_meta.get("scale_mode")
    if raw_scale_mode == TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE or quant_meta.get(
        "multiply_by_qscale_weight"
    ) is True:
        raise QScaleRescalingBugError(
            "params.json requests forbidden qscale_weight multiplication "
            "(InvalidMultiplyScale). NemoChonk BF16 trunk qscale_weight is an "
            "E4M3 grid marker (max|W/scale|==448), not a dequantization multiplier."
        )

    model_name = str(params.get("model_name", planner.MODEL_NAME))
    hybrid_pattern = str(params.get("hybrid_pattern", planner.HYBRID_PATTERN))
    sublayers = parse_hybrid_pattern(hybrid_pattern)

    dim = _validate_int(params.get("dim", planner.DIM), "params.dim", min_value=1)
    hidden_dim = _validate_int(params.get("hidden_dim", planner.HIDDEN_DIM), "params.hidden_dim", min_value=1)
    vocab_size = _validate_int(params.get("vocab_size", planner.VOCAB_SIZE), "params.vocab_size", min_value=1)
    max_pos = _validate_int(
        params.get("max_position_embeddings", planner.MAX_POSITION_EMBEDDINGS),
        "params.max_position_embeddings",
        min_value=1,
        max_value=planner.MAX_POSITION_EMBEDDINGS,
    )
    if "n_layers" in params:
        n_layers = _validate_int(params["n_layers"], "params.n_layers", min_value=1)
        if n_layers != planner.NUM_SUBLAYERS:
            raise TranscoderError(
                f"params.n_layers={n_layers} does not match expected {planner.NUM_SUBLAYERS} sublayers"
            )

    moe_cfg = params.get("moe", {})
    if not isinstance(moe_cfg, dict):
        raise TranscoderError("params.json 'moe' field must be an object")
    moe_num_experts = _validate_int(
        moe_cfg.get("num_experts", planner.MOE_NUM_ROUTED_EXPERTS),
        "params.moe.num_experts",
        min_value=1,
    )
    if moe_num_experts != planner.MOE_NUM_ROUTED_EXPERTS:
        raise TranscoderError(
            f"Expected {planner.MOE_NUM_ROUTED_EXPERTS} routed experts, got {moe_num_experts}"
        )
    moe_top_k = _validate_int(
        moe_cfg.get("num_experts_per_tok", planner.MOE_TOP_K),
        "params.moe.num_experts_per_tok",
        min_value=1,
        max_value=moe_num_experts,
    )
    moe_shared = _validate_int(
        moe_cfg.get("num_shared_experts", planner.MOE_NUM_SHARED_EXPERTS),
        "params.moe.num_shared_experts",
        min_value=0,
    )

    mtp_cfg = params.get("mtp", {})
    if not isinstance(mtp_cfg, dict):
        raise TranscoderError("params.json 'mtp' field must be an object")
    num_mtp = _validate_int(
        mtp_cfg.get("num_mtp_layers", planner.NUM_MTP_LAYERS),
        "params.mtp.num_mtp_layers",
        min_value=0,
    )

    # Validate every weight_map entry and scan qscale_weight markers
    clean_weight_map: Dict[str, str] = {}
    shards_seen: set[str] = set()
    qscale_tensors: List[str] = []
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name.strip():
            raise TranscoderError(f"Invalid tensor name in weight_map: {tensor_name!r}")
        if "\x00" in tensor_name:
            raise PathTraversalError(f"Null byte rejected in tensor name: {tensor_name!r}")
        safe_shard = validate_shard_filename(shard_name, checkpoint_dir=ckpt_path)
        clean_weight_map[tensor_name] = safe_shard
        shards_seen.add(safe_shard)
        if tensor_name.endswith(_QSCALE_SUFFIX):
            qscale_tensors.append(tensor_name)

    qscale_tensors.sort()
    paired_trunk: List[str] = []
    orphaned_qscale: List[str] = []
    for qs_name in qscale_tensors:
        base_weight = qs_name[: -len(_QSCALE_SUFFIX)] + ".weight"
        if base_weight in clean_weight_map:
            paired_trunk.append(base_weight)
        else:
            orphaned_qscale.append(qs_name)

    # Always enforce E4M3GridRoundOnly whenever qscale_weight markers are present
    # (or as default safe trunk scale mode for native Mistral checkpoints).
    detected_scale_mode = TRUNK_SCALE_MODE_E4M3_GRID_ROUND_ONLY
    if not qscale_tensors and raw_scale_mode == TRUNK_SCALE_MODE_PRE_CONVERTED_DIRECT:
        detected_scale_mode = TRUNK_SCALE_MODE_PRE_CONVERTED_DIRECT

    index_metadata = index_data.get("metadata", {})
    if not isinstance(index_metadata, dict):
        index_metadata = {}

    return CheckpointInspection(
        checkpoint_dir=str(ckpt_path),
        model_name=model_name,
        hybrid_pattern=hybrid_pattern,
        sublayers=sublayers,
        dim=dim,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        max_position_embeddings=max_pos,
        moe_num_routed_experts=moe_num_experts,
        moe_top_k=moe_top_k,
        moe_num_shared_experts=moe_shared,
        num_mtp_layers=num_mtp,
        weight_map=clean_weight_map,
        shard_files=tuple(sorted(shards_seen)),
        qscale_weight_tensors=tuple(qscale_tensors),
        paired_bf16_trunk_tensors=tuple(sorted(paired_trunk)),
        orphaned_qscale_tensors=tuple(sorted(orphaned_qscale)),
        detected_scale_mode=detected_scale_mode,
        params_raw=params,
        index_metadata=index_metadata,
    )


# ---------------------------------------------------------------------------
# Tensor classification & per-sublayer placement rules
# ---------------------------------------------------------------------------


def _extract_layer_index(tensor_name: str) -> Optional[int]:
    m = _LAYER_INDEX_RE.search(tensor_name)
    if m is None:
        return None
    return int(m.group(1))


def _extract_expert_index(tensor_name: str) -> Optional[int]:
    m = _EXPERT_INDEX_RE.search(tensor_name)
    if m is None:
        return None
    return int(m.group(1))


def classify_tensor_role(
    tensor_name: str,
    sublayer_by_idx: Dict[int, SublayerDescriptor],
    hot_experts_per_layer: int,
) -> Tuple[str, str, Optional[int], Optional[int]]:
    """Classify a checkpoint tensor into (role, placement, sublayer_idx, expert_idx).

    Roles:
      - `mtp`: built-in MTP speculative drafter layer -> VRAM
      - `router`: MoE gate/router weights -> VRAM
      - `shared_expert`: MoE shared expert weights -> VRAM
      - `hot_vram_routed_experts`: routed experts [0 .. hot_experts_per_layer - 1] -> VRAM
      - `cold_ddr5_routed_experts`: routed experts [hot_experts_per_layer .. 511] -> DDR5_RAM
      - `dense_ffn`: 4 Dense FFN sublayers ('-') -> VRAM
      - `trunk`: GDP ('M'), DSA ('*'), embeddings, lm_head, norms, wide residuals -> VRAM
    """
    lower = tensor_name.lower()

    # 1. MTP speculative drafter layer
    if lower.startswith("mtp.") or lower.startswith("mtp_") or ".mtp." in lower or "speculative_head" in lower:
        return ("mtp", "VRAM", None, None)

    layer_idx = _extract_layer_index(tensor_name)
    sublayer = sublayer_by_idx.get(layer_idx) if layer_idx is not None else None

    # 2. MoE sublayer tensors
    if sublayer is not None and sublayer.kind == "MoeFfn":
        if "shared_expert" in lower or "shared_mlp" in lower:
            return ("shared_expert", "VRAM", layer_idx, None)
        expert_idx = _extract_expert_index(tensor_name)
        if expert_idx is not None:
            if expert_idx < hot_experts_per_layer:
                return ("hot_vram_routed_experts", "VRAM", layer_idx, expert_idx)
            return ("cold_ddr5_routed_experts", "DDR5_RAM", layer_idx, expert_idx)
        # Packed/fused routed experts tensor without per-expert index
        if "routed_experts" in lower or (".experts." in lower and "shared" not in lower):
            return ("cold_ddr5_routed_experts", "DDR5_RAM", layer_idx, None)
        # MoE router / gate
        if (
            ".gate." in lower
            or lower.endswith(".gate")
            or ".router." in lower
            or lower.endswith(".router")
            or "gate.weight" in lower
            or "router.weight" in lower
        ):
            return ("router", "VRAM", layer_idx, None)
        return ("trunk", "VRAM", layer_idx, None)

    # 3. Dense FFN sublayer tensors ('-')
    if sublayer is not None and sublayer.kind == "DenseFfn":
        if any(tok in lower for tok in ("feed_forward", "mlp", "w1", "w2", "w3", "gate_proj", "up_proj", "down_proj")):
            return ("dense_ffn", "VRAM", layer_idx, None)
        return ("trunk", "VRAM", layer_idx, None)

    # 4. Everything else (GDP, DSA, embeddings, lm_head, norms, wide residuals)
    return ("trunk", "VRAM", layer_idx, None)


def build_sublayer_placement_rules(
    sublayers: Sequence[SublayerDescriptor],
    *,
    trunk_codec: str,
    router_codec: str,
    shared_expert_codec: str,
    dense_ffn_codec: str,
    hot_expert_codec: str,
    cold_expert_codec: str,
    hot_experts_per_layer: int,
) -> List[Dict[str, Any]]:
    """Emit exact placement rules (`VRAM` vs `DDR5_RAM`) for all 72 sublayers."""
    cold_experts_per_layer = planner.MOE_NUM_ROUTED_EXPERTS - hot_experts_per_layer
    rules: List[Dict[str, Any]] = []
    for sl in sublayers:
        if sl.kind == "MoeFfn":
            rules.append(
                {
                    "sublayer_index": sl.index,
                    "symbol": sl.symbol,
                    "kind": sl.kind,
                    "placement": "HYBRID_VRAM_DDR5_RAM" if cold_experts_per_layer > 0 else "VRAM",
                    "components": {
                        "router": {"placement": "VRAM", "target_codec": router_codec},
                        "shared_expert": {"placement": "VRAM", "target_codec": shared_expert_codec},
                        "hot_vram_routed_experts": {
                            "placement": "VRAM",
                            "target_codec": hot_expert_codec,
                            "expert_count": hot_experts_per_layer,
                            "expert_index_range": (
                                [0, hot_experts_per_layer - 1] if hot_experts_per_layer > 0 else []
                            ),
                        },
                        "cold_ddr5_routed_experts": {
                            "placement": "DDR5_RAM",
                            "target_codec": cold_expert_codec,
                            "expert_count": cold_experts_per_layer,
                            "expert_index_range": (
                                [hot_experts_per_layer, planner.MOE_NUM_ROUTED_EXPERTS - 1]
                                if cold_experts_per_layer > 0
                                else []
                            ),
                        },
                    },
                    "ssd_spill_allowed": False,
                }
            )
        elif sl.kind == "DenseFfn":
            rules.append(
                {
                    "sublayer_index": sl.index,
                    "symbol": sl.symbol,
                    "kind": sl.kind,
                    "placement": "VRAM",
                    "target_codec": dense_ffn_codec,
                    "ssd_spill_allowed": False,
                }
            )
        else:
            # GdpLinear ('M') or DsaSparse ('*')
            entry: Dict[str, Any] = {
                "sublayer_index": sl.index,
                "symbol": sl.symbol,
                "kind": sl.kind,
                "placement": "VRAM",
                "target_codec": trunk_codec,
                "ssd_spill_allowed": False,
            }
            if sl.kind == "DsaSparse":
                entry["kv_cache_placement"] = "VRAM"
            elif sl.kind == "GdpLinear":
                entry["recurrent_state_placement"] = "VRAM"
            rules.append(entry)
    return rules


# ---------------------------------------------------------------------------
# Manifest generation
# ---------------------------------------------------------------------------


def _codec_summary(spec: planner.QuantFormatSpec) -> Dict[str, Any]:
    return {
        "name": spec.name,
        "block_size": spec.block_size,
        "bits_per_weight_x1000": spec.bits_per_weight_x1000,
        "scale_bytes_per_block": spec.scale_bytes_per_block,
        "alignment_bytes": spec.alignment_bytes,
        "effective_bpw": round(spec.effective_bpw, 4),
        "supports_rdna3_gpu": spec.supports_rdna3_gpu,
        "supports_zen5_avx512": spec.supports_zen5_avx512,
        "reasoning_quality_safe": spec.reasoning_quality_safe,
    }


def generate_quant_manifest(
    checkpoint_dir: str | Path,
    *,
    profile_name: str = "ubuntu_rocm102",
    vram_gib: Optional[float] = None,
    ram_gib: Optional[float] = None,
    context_tokens: int = 131072,
    trunk_codec: Optional[str] = None,
    hot_expert_codec: Optional[str] = None,
    cold_expert_codec: Optional[str] = None,
    router_codec: str = "BF16",
    shared_expert_codec: Optional[str] = None,
    dense_ffn_codec: Optional[str] = None,
    mtp_codec: Optional[str] = None,
    hot_experts_per_layer: Optional[int] = None,
    custom_quants: Sequence[str] = (),
    quant_registry_json: Optional[str | Path] = None,
    allow_quality_unsafe: bool = False,
    fp8_dsa_kv: bool = True,
    runtime_vram_overhead_bytes: int = planner.DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES,
    runtime_ram_overhead_bytes: int = planner.DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES,
) -> Dict[str, Any]:
    """Inspect checkpoint and generate a validated 0-SSD `nemochonk_quant_manifest.json` dict.

    Guarantees `ssd_spill_bytes == 0`; raises `ZeroSsdSpillError` if the requested
    codecs/context/hardware budget cannot fit in VRAM + DDR5 RAM with zero SSD spill.
    """
    _validate_int(
        context_tokens,
        "context_tokens",
        min_value=0,
        max_value=planner.MAX_POSITION_EMBEDDINGS,
    )
    _validate_int(
        runtime_vram_overhead_bytes,
        "runtime_vram_overhead_bytes",
        min_value=0,
        max_value=planner.UINT64_MAX,
    )
    _validate_int(
        runtime_ram_overhead_bytes,
        "runtime_ram_overhead_bytes",
        min_value=0,
        max_value=planner.UINT64_MAX,
    )

    inspection = inspect_checkpoint(checkpoint_dir)
    profile, budget = planner.resolve_hardware_profile(
        profile_name, vram_gib=vram_gib, ram_gib=ram_gib
    )

    reg = planner.QuantCodecRegistry()
    if quant_registry_json is not None:
        safe_reg_path = validate_safe_path(quant_registry_json, must_exist=True, allow_absolute=True)
        reg.load_json_registry(safe_reg_path)
    custom_registered: List[planner.QuantFormatSpec] = []
    for spec_str in custom_quants:
        custom_registered.append(reg.register_custom_spec(spec_str))

    # Validate explicit auxiliary codecs up front
    router_spec = reg.require(router_codec)

    # Resolve HeterogeneousQuantPlan + strict 0-SSD check
    if hot_experts_per_layer is not None:
        _validate_int(
            hot_experts_per_layer,
            "hot_experts_per_layer",
            min_value=0,
            max_value=planner.MOE_NUM_ROUTED_EXPERTS,
        )
        t_name = trunk_codec or "Q4_K_M"
        h_name = hot_expert_codec or "IQ3_XS"
        c_name = cold_expert_codec or "IQ3_XXS"
        reg.require(t_name)
        reg.require(h_name)
        reg.require(c_name)
        plan = planner.HeterogeneousQuantPlan(
            trunk_codec=t_name,
            hot_expert_codec=h_name,
            cold_expert_codec=c_name,
            hot_experts_per_layer=hot_experts_per_layer,
            context_tokens=context_tokens,
            fp8_dsa_kv=fp8_dsa_kv,
            runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
            runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
        )
        eval_res = planner.evaluate_zero_ssd_plan(reg, plan, budget)
        if not eval_res.valid:
            raise TranscoderError(f"Invalid quantization plan: {eval_res.error}")
        if not eval_res.zero_ssd_feasible or eval_res.ssd_spill_bytes != 0:
            raise ZeroSsdSpillError(
                f"0-SSD spill violation: recipe spills {eval_res.ssd_spill_bytes} bytes "
                f"({eval_res.ssd_spill_bytes / planner.GIB:.3f} GiB) beyond "
                f"VRAM ({profile.vram_usable_gib:.2f} GiB) + RAM ({profile.ram_usable_gib:.2f} GiB) budget "
                f"(fits_vram={eval_res.fits_vram}, fits_ram={eval_res.fits_ram})."
            )
    else:
        cand = planner.find_best_zero_ssd_plan(
            reg,
            profile,
            budget,
            context_tokens=context_tokens,
            trunk_codec=trunk_codec,
            hot_expert_codec=hot_expert_codec,
            cold_expert_codec=cold_expert_codec,
            allow_quality_unsafe=allow_quality_unsafe,
            fp8_dsa_kv=fp8_dsa_kv,
            runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
            runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
        )
        if cand is None or not cand.evaluation.zero_ssd_feasible or cand.evaluation.ssd_spill_bytes != 0:
            # Compute diagnostic spill if all three codecs were explicitly locked
            detail = ""
            if trunk_codec and hot_expert_codec and cold_expert_codec:
                _, diag = planner.max_hot_experts_for_codecs(
                    reg,
                    budget,
                    trunk_codec=trunk_codec,
                    hot_expert_codec=hot_expert_codec,
                    cold_expert_codec=cold_expert_codec,
                    context_tokens=context_tokens,
                    fp8_dsa_kv=fp8_dsa_kv,
                    runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
                    runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
                )
                detail = (
                    f" (min ssd_spill_bytes={diag.ssd_spill_bytes}, "
                    f"fits_vram={diag.fits_vram}, fits_ram={diag.fits_ram})"
                )
            raise ZeroSsdSpillError(
                f"0-SSD spill violation: no valid quantization recipe fits within "
                f"profile={profile.name} (VRAM={profile.vram_usable_gib:.2f} GiB, "
                f"RAM={profile.ram_usable_gib:.2f} GiB) at context_tokens={context_tokens}{detail}."
            )
        plan = cand.plan
        eval_res = cand.evaluation

    # Resolve all 7 role codecs
    resolved_trunk_spec = reg.require(plan.trunk_codec)
    resolved_hot_spec = reg.require(plan.hot_expert_codec)
    resolved_cold_spec = reg.require(plan.cold_expert_codec)
    resolved_shared_spec = reg.require(shared_expert_codec or plan.trunk_codec)
    resolved_dense_spec = reg.require(dense_ffn_codec or plan.trunk_codec)
    resolved_mtp_spec = reg.require(mtp_codec or plan.trunk_codec)

    # Account for per-role VRAM byte deltas when auxiliary codecs override trunk_codec
    role_param_counts = (
        (router_spec, planner.NUM_MOE_LAYERS * inspection.dim * inspection.moe_num_routed_experts),
        (resolved_shared_spec, planner.NUM_MOE_LAYERS * inspection.moe_num_shared_experts * 3 * inspection.dim * inspection.hidden_dim),
        (resolved_dense_spec, planner.NUM_DENSE_LAYERS * 3 * inspection.dim * inspection.hidden_dim),
        (resolved_mtp_spec, inspection.num_mtp_layers * inspection.vocab_size * inspection.dim),
    )
    role_vram_delta_bytes = 0
    for role_spec, param_cnt in role_param_counts:
        if param_cnt > 0 and role_spec.name != resolved_trunk_spec.name:
            base_bytes = planner.packed_weight_bytes(param_cnt, resolved_trunk_spec)
            override_bytes = planner.packed_weight_bytes(param_cnt, role_spec)
            role_vram_delta_bytes += override_bytes - base_bytes

    # If auto-optimizing hot_experts_per_layer and positive role_vram_delta_bytes overflows VRAM,
    # re-solve max hot_experts_per_layer with the exact extra VRAM overhead before rejecting.
    if hot_experts_per_layer is None and role_vram_delta_bytes > 0 and (
        eval_res.total_vram_bytes + role_vram_delta_bytes > budget.vram_budget_bytes
    ):
        adj_plan, adj_eval = planner.max_hot_experts_for_codecs(
            reg,
            budget,
            trunk_codec=plan.trunk_codec,
            hot_expert_codec=plan.hot_expert_codec,
            cold_expert_codec=plan.cold_expert_codec,
            context_tokens=context_tokens,
            fp8_dsa_kv=fp8_dsa_kv,
            runtime_vram_overhead_bytes=runtime_vram_overhead_bytes + role_vram_delta_bytes,
            runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
        )
        if not adj_eval.zero_ssd_feasible or adj_eval.ssd_spill_bytes != 0:
            raise ZeroSsdSpillError(
                f"0-SSD spill violation after per-role codec overrides: "
                f"ssd_spill_bytes={adj_eval.ssd_spill_bytes} on profile={profile.name}."
            )
        plan = adj_plan
        eval_res = adj_eval
        adjusted_vram_bytes = eval_res.total_vram_bytes
        adjusted_vram_headroom = eval_res.vram_headroom_bytes
    else:
        adjusted_vram_bytes = max(0, eval_res.total_vram_bytes + role_vram_delta_bytes)
        adjusted_vram_headroom = budget.vram_budget_bytes - adjusted_vram_bytes
        if adjusted_vram_bytes > budget.vram_budget_bytes:
            spill_bytes = adjusted_vram_bytes - budget.vram_budget_bytes
            raise ZeroSsdSpillError(
                f"0-SSD spill violation after per-role codec overrides: VRAM exceeds budget by "
                f"{spill_bytes} bytes ({spill_bytes / planner.GIB:.3f} GiB) on profile={profile.name}."
            )

    effective_scale_mode = inspection.detected_scale_mode

    role_codecs: Dict[str, Dict[str, Any]] = {
        "trunk": {
            "target_codec": resolved_trunk_spec.name,
            "placement": "VRAM",
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "codec_spec": _codec_summary(resolved_trunk_spec),
        },
        "router": {
            "target_codec": router_spec.name,
            "placement": "VRAM",
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "codec_spec": _codec_summary(router_spec),
        },
        "shared_expert": {
            "target_codec": resolved_shared_spec.name,
            "placement": "VRAM",
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "codec_spec": _codec_summary(resolved_shared_spec),
        },
        "dense_ffn": {
            "target_codec": resolved_dense_spec.name,
            "placement": "VRAM",
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "codec_spec": _codec_summary(resolved_dense_spec),
        },
        "hot_vram_routed_experts": {
            "target_codec": resolved_hot_spec.name,
            "placement": "VRAM",
            "experts_per_moe_sublayer": plan.hot_experts_per_layer,
            "codec_spec": _codec_summary(resolved_hot_spec),
        },
        "cold_ddr5_routed_experts": {
            "target_codec": resolved_cold_spec.name,
            "placement": "DDR5_RAM",
            "experts_per_moe_sublayer": planner.MOE_NUM_ROUTED_EXPERTS - plan.hot_experts_per_layer,
            "codec_spec": _codec_summary(resolved_cold_spec),
        },
        "mtp": {
            "target_codec": resolved_mtp_spec.name,
            "placement": "VRAM",
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "codec_spec": _codec_summary(resolved_mtp_spec),
        },
    }

    # Build per-tensor transcode entries from consolidated.safetensors.index.json
    sublayer_by_idx = {sl.index: sl for sl in inspection.sublayers}
    qscale_set = set(inspection.qscale_weight_tensors)
    paired_trunk_set = set(inspection.paired_bf16_trunk_tensors)

    tensor_recipes: List[Dict[str, Any]] = []
    role_counts: Dict[str, int] = {r: 0 for r in TENSOR_ROLES}
    qscale_marker_count = 0

    for tensor_name in sorted(inspection.weight_map.keys()):
        shard = inspection.weight_map[tensor_name]
        if tensor_name in qscale_set:
            qscale_marker_count += 1
            paired_weight = tensor_name[: -len(_QSCALE_SUFFIX)] + ".weight"
            tensor_recipes.append(
                {
                    "tensor_name": tensor_name,
                    "source_shard": shard,
                    "role": "qscale_marker",
                    "placement": "METADATA_ONLY",
                    "target_codec": "FP32_MARKER",
                    "scale_mode": TRUNK_SCALE_MODE_E4M3_GRID_ROUND_ONLY,
                    "multiply_by_qscale_weight": False,
                    "paired_weight_tensor": paired_weight if paired_weight in inspection.weight_map else None,
                    "e4m3_max_val": FP8_E4M3_MAX,
                }
            )
            continue

        role, placement, sublayer_idx, expert_idx = classify_tensor_role(
            tensor_name, sublayer_by_idx, plan.hot_experts_per_layer
        )
        role_counts[role] += 1
        target_codec = role_codecs[role]["target_codec"]
        has_qscale = tensor_name in paired_trunk_set

        entry: Dict[str, Any] = {
            "tensor_name": tensor_name,
            "source_shard": shard,
            "role": role,
            "placement": placement,
            "target_codec": target_codec,
            "sublayer_index": sublayer_idx,
            "expert_index": expert_idx,
        }
        if role in ("trunk", "router", "shared_expert", "dense_ffn", "mtp"):
            entry["scale_mode"] = effective_scale_mode
            entry["multiply_by_qscale_weight"] = False
            if has_qscale:
                entry["qscale_weight_tensor"] = tensor_name[: -len(".weight")] + _QSCALE_SUFFIX
        tensor_recipes.append(entry)

    # Build exact 72-sublayer placement table (including all 28 MoE sublayers)
    sublayer_placements = build_sublayer_placement_rules(
        inspection.sublayers,
        trunk_codec=resolved_trunk_spec.name,
        router_codec=router_spec.name,
        shared_expert_codec=resolved_shared_spec.name,
        dense_ffn_codec=resolved_dense_spec.name,
        hot_expert_codec=resolved_hot_spec.name,
        cold_expert_codec=resolved_cold_spec.name,
        hot_experts_per_layer=plan.hot_experts_per_layer,
    )
    moe_sublayer_indices = [
        sl.index for sl in inspection.sublayers if sl.kind == "MoeFfn"
    ]

    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_type": "nemochonk_quant_manifest",
        "model": inspection.model_name,
        "architecture": {
            "hybrid_pattern": inspection.hybrid_pattern,
            "num_sublayers": planner.NUM_SUBLAYERS,
            "num_gdp_layers": planner.NUM_GDP_LAYERS,
            "num_dsa_layers": planner.NUM_DSA_LAYERS,
            "num_moe_layers": planner.NUM_MOE_LAYERS,
            "num_dense_layers": planner.NUM_DENSE_LAYERS,
            "num_mtp_layers": inspection.num_mtp_layers,
            "dim": inspection.dim,
            "hidden_dim": inspection.hidden_dim,
            "vocab_size": inspection.vocab_size,
            "max_position_embeddings": inspection.max_position_embeddings,
            "moe_num_routed_experts": inspection.moe_num_routed_experts,
            "moe_top_k": inspection.moe_top_k,
            "moe_num_shared_experts": inspection.moe_num_shared_experts,
            "moe_sublayer_indices": moe_sublayer_indices,
        },
        "source_checkpoint": {
            "shard_count": len(inspection.shard_files),
            "shard_files": list(inspection.shard_files),
            "tensor_count": len(inspection.weight_map),
            "role_tensor_counts": role_counts,
            "qscale_marker_count": qscale_marker_count,
        },
        "qscale_verification": {
            "scale_mode": effective_scale_mode,
            "multiply_by_qscale_weight": False,
            "forbidden_scale_mode": TRUNK_SCALE_MODE_INVALID_MULTIPLY_SCALE,
            "e4m3_max_val": FP8_E4M3_MAX,
            "qscale_weight_tensors_found": len(inspection.qscale_weight_tensors),
            "paired_bf16_trunk_tensors": list(inspection.paired_bf16_trunk_tensors),
            "orphaned_qscale_tensors": list(inspection.orphaned_qscale_tensors),
            "invariant": (
                "BF16 trunk qscale_weight is an E4M3 grid marker (max|W/scale|==448). "
                "Round to E4M3 grid only; NEVER multiply W by qscale_weight."
            ),
        },
        "hardware_profile": {
            "name": profile.name,
            "description": profile.description,
            "gpu_name": profile.gpu_name,
            "cpu_name": profile.cpu_name,
            "vram_usable_gib": profile.vram_usable_gib,
            "ram_usable_gib": profile.ram_usable_gib,
            "vram_budget_bytes": budget.vram_budget_bytes,
            "ram_budget_bytes": budget.ram_budget_bytes,
        },
        "zero_ssd_residency": {
            "zero_ssd_feasible": eval_res.zero_ssd_feasible,
            "fits_vram": eval_res.fits_vram,
            "fits_ram": eval_res.fits_ram,
            "ssd_spill_bytes": eval_res.ssd_spill_bytes,
            "context_tokens": plan.context_tokens,
            "fp8_dsa_kv": plan.fp8_dsa_kv,
            "hot_experts_per_layer": plan.hot_experts_per_layer,
            "cold_experts_per_layer": planner.MOE_NUM_ROUTED_EXPERTS - plan.hot_experts_per_layer,
            "trunk_bytes": eval_res.trunk_bytes,
            "hot_expert_bytes": eval_res.hot_expert_bytes,
            "cold_expert_bytes": eval_res.cold_expert_bytes,
            "dsa_kv_bytes": eval_res.dsa_kv_bytes,
            "gdp_state_bytes": eval_res.gdp_state_bytes,
            "runtime_vram_overhead_bytes": plan.runtime_vram_overhead_bytes,
            "runtime_ram_overhead_bytes": plan.runtime_ram_overhead_bytes,
            "total_vram_bytes": adjusted_vram_bytes,
            "total_ram_bytes": eval_res.total_ram_bytes,
            "vram_headroom_bytes": adjusted_vram_headroom,
            "ram_headroom_bytes": eval_res.ram_headroom_bytes,
            "reasoning_quality_warning": eval_res.reasoning_quality_warning,
            "warnings": list(eval_res.warnings),
        },
        "role_codecs": role_codecs,
        "custom_codecs_registered": [_codec_summary(s) for s in custom_registered],
        "sublayer_placements": sublayer_placements,
        "mtp_placement": {
            "num_mtp_layers": inspection.num_mtp_layers,
            "placement": "VRAM",
            "target_codec": resolved_mtp_spec.name,
            "scale_mode": effective_scale_mode,
            "ssd_spill_allowed": False,
        },
        "tensors": tensor_recipes,
    }

    _assert_no_non_finite_recursive(manifest, "manifest")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Future-Quantization Transcoder & 0-SSD Recipe Manifest Generator "
            "for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to checkpoint directory containing params.json and consolidated.safetensors.index.json.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for atomic nemochonk_quant_manifest.json write.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(planner.BUILTIN_HARDWARE_PROFILES.keys()),
        default="ubuntu_rocm102",
        help="Hardware residency profile (default: ubuntu_rocm102).",
    )
    parser.add_argument("--vram-gib", type=float, default=None, help="Override usable VRAM budget in GiB.")
    parser.add_argument("--ram-gib", type=float, default=None, help="Override usable DDR5 RAM budget in GiB.")
    parser.add_argument(
        "--context",
        type=str,
        default="128K",
        help="Target context length (e.g. 32K, 128K, 256K, 512K, 1M, or integer; default: 128K).",
    )
    parser.add_argument("--trunk-codec", type=str, default=None, help="Lock trunk codec.")
    parser.add_argument("--hot-expert-codec", type=str, default=None, help="Lock VRAM hot-expert codec.")
    parser.add_argument("--cold-expert-codec", type=str, default=None, help="Lock DDR5 cold-expert codec.")
    parser.add_argument("--router-codec", type=str, default="BF16", help="MoE router codec (default: BF16).")
    parser.add_argument("--shared-expert-codec", type=str, default=None, help="Override shared expert codec.")
    parser.add_argument("--dense-ffn-codec", type=str, default=None, help="Override dense FFN codec.")
    parser.add_argument("--mtp-codec", type=str, default=None, help="Override MTP drafter codec.")
    parser.add_argument(
        "--hot-experts-per-layer",
        type=int,
        default=None,
        help="Explicit hot routed experts per MoE sublayer (0..512); auto-maximized if omitted.",
    )
    parser.add_argument(
        "--custom-quant",
        action="append",
        default=[],
        metavar="NAME:BPW[:BLOCK[:SCALE[:QUALITY_SAFE]]]",
        help="Register a custom/future quantization codec (repeatable).",
    )
    parser.add_argument(
        "--quant-registry-json",
        type=str,
        default=None,
        help="Path to JSON file defining additional quantization codecs.",
    )
    parser.add_argument(
        "--allow-quality-unsafe",
        action="store_true",
        help="Allow quality-warning codecs (e.g. IQ2_S/IQ2_XS/IQ2_XXS) in auto-optimization.",
    )
    parser.add_argument(
        "--fp16-dsa-kv",
        action="store_true",
        help="Use FP16 DSA KV (10 KiB/tok) instead of default FP8 DSA KV (5 KiB/tok).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print generated manifest JSON to stdout.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        context_tokens = planner._parse_context_arg(args.context)
        manifest = generate_quant_manifest(
            args.checkpoint_dir,
            profile_name=args.profile,
            vram_gib=args.vram_gib,
            ram_gib=args.ram_gib,
            context_tokens=context_tokens,
            trunk_codec=args.trunk_codec,
            hot_expert_codec=args.hot_expert_codec,
            cold_expert_codec=args.cold_expert_codec,
            router_codec=args.router_codec,
            shared_expert_codec=args.shared_expert_codec,
            dense_ffn_codec=args.dense_ffn_codec,
            mtp_codec=args.mtp_codec,
            hot_experts_per_layer=args.hot_experts_per_layer,
            custom_quants=args.custom_quant,
            quant_registry_json=args.quant_registry_json,
            allow_quality_unsafe=args.allow_quality_unsafe,
            fp8_dsa_kv=not args.fp16_dsa_kv,
        )
        written_path: Optional[Path] = None
        if args.output:
            written_path = atomic_write_json(args.output, manifest)
    except (
        TranscoderError,
        ValueError,
        KeyError,
        FileNotFoundError,
        json.JSONDecodeError,
        OverflowError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json or written_path is None:
        print(json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False))
    else:
        res = manifest["zero_ssd_residency"]
        rc = manifest["role_codecs"]
        print(
            f"Wrote {written_path} | profile={manifest['hardware_profile']['name']} "
            f"| trunk={rc['trunk']['target_codec']} hot={rc['hot_vram_routed_experts']['target_codec']} "
            f"cold={rc['cold_ddr5_routed_experts']['target_codec']} "
            f"| hot_experts={res['hot_experts_per_layer']}/512 "
            f"| ssd_spill_bytes={res['ssd_spill_bytes']} "
            f"| scale_mode={manifest['qscale_verification']['scale_mode']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
