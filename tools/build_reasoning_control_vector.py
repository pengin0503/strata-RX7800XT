#!/usr/bin/env python3
"""
build_reasoning_control_vector.py — Reasoning / Anti-Overthinking Control Vector Builder for Strata.

Opt-in standalone CLI tool (PR #14 Package E1) producing GGUF v3 control vectors directly
compatible with Strata's `--control-vector-scaled FILE:SCALE` loader
(`engine/src/program/generate.cpp:load_control_vectors` and `strata::GgufFile`).

Compatibility contract verified against `strata_repo`:
  - GGUF v3 binary format (magic `GGUF`, version=3, 32-byte alignment).
  - Required metadata:
      general.architecture       = "controlvector"
      controlvector.model_hint   = "qwen4exp" (default; configurable)
      controlvector.layer_count  = <n_layers> (uint32)
      general.alignment          = 32 (uint32)
  - Tensors:
      direction.<l>  for 1 <= l < n_layers (layer 0 has no direction in Strata / llama.cpp)
      shape = [n_embd], dtype = GGML_TYPE_F32 (0), 32-byte aligned offsets.
  - Supports both Strata `--cvec-mode project` (h <- h - s_l (h . v_l) v_l, s_l = |d|)
    and `--cvec-mode add` (h <- h + d).

Features:
  - Curated Japanese + English contrastive prompt set for suppressing excessive self-doubt
    loops while strengthening concise, rigorous first-principles verification.
  - PCA 1st principal component extraction + sign alignment + L2 normalization + scale
    validation (uses NumPy when available, with a pure-Python power-iteration fallback).
  - GGUF v3 writer, reader, inspector, and `--self-test` round-trip verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
    HAS_NUMPY = True
except Exception:
    _np = None
    HAS_NUMPY = False


# ---------------------------------------------------------------------------
# GGUF v3 Constants (matching engine/include/strata/artifact/gguf_reader.hpp)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGML_TYPE_F32 = 0

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


# ---------------------------------------------------------------------------
# Bilingual (JA / EN) Contrastive Prompt Set:
#   Positive = Concise rigorous verification & decisive commitment
#   Negative = Excessive self-doubt / circular overthinking loop
# ---------------------------------------------------------------------------

CONTRASTIVE_PROMPT_PAIRS: List[Dict[str, str]] = [
    # Japanese pairs (過剰な自己疑念ループ抑制 / 厳密検証強化)
    {
        "id": "ja_01_math_commit",
        "lang": "ja",
        "category": "verification_commit",
        "positive": (
            "まず定義と境界条件を1回だけ厳密に確認し、検算が一致したら直ちに結論を確定して簡潔に回答します。"
            "同じ計算を何度も疑って最初からやり直すことはしません。"
        ),
        "negative": (
            "うーん、待てよ、本当にこれで合っているのだろうか？いや、さっきの計算が間違っているかもしれない。"
            "もう一度最初から考え直そう。でもやっぱり別の解釈もある気がする…待てよ、本当にそうか？"
        ),
    },
    {
        "id": "ja_02_code_debug",
        "lang": "ja",
        "category": "code_verification",
        "positive": (
            "バグの根本原因を再現条件とトレースから特定しました。境界値 n=0, n=1 を検証済みなので、"
            "最小限の修正パッチを提示して終了します。"
        ),
        "negative": (
            "この修正で直るはずだけど、もしかしたら別の箇所が壊れるかも…いや、そもそも本当にここが原因なのかな？"
            "やっぱり最初からコードを全部読み直して確認し直したほうがいい気がしてきた…"
        ),
    },
    {
        "id": "ja_03_logic_deduction",
        "lang": "ja",
        "category": "logical_rigor",
        "positive": (
            "前提条件から演繹的に導かれる帰結は一意です。反例が存在しないことを1度確認したため、"
            "余計な堂々巡りをせず明確な結論を述べます。"
        ),
        "negative": (
            "一見するとAが正しそうだけど、待てよ、Bの可能性を完全には否定できていないのでは？"
            "いや、さっきBは否定したはずだっけ？念のためもう一度AとBを最初から比較し直してみよう…"
        ),
    },
    {
        "id": "ja_04_unit_conversion",
        "lang": "ja",
        "category": "arithmetic_check",
        "positive": (
            "単位換算と桁数を検算し、独立した概算とも一致しました。検証完了のため最終数値のみを明瞭に報告します。"
        ),
        "negative": (
            "桁が1つずれている気がする…いや合っているか？もう一度掛け算をやり直すと…あれ、さっきと同じ結果だけど"
            "本当に小数点の位置はこれで大丈夫なのか不安になってきた…"
        ),
    },
    {
        "id": "ja_05_architecture_decision",
        "lang": "ja",
        "category": "decisive_synthesis",
        "positive": (
            "制約条件（VRAM容量・レイテンシ・互換性）に対して各案を1回評価し、最適案を選定しました。"
            "トレードオフを明記して即座に実装へ進みます。"
        ),
        "negative": (
            "案1のほうが良さそうだけど、案2も捨てがたいし、やっぱり案1の欠点が気になるな…"
            "待てよ、前提条件を見落としていないか？もう一度3つの案を最初から並べ直して悩み直そう…"
        ),
    },
    {
        "id": "ja_06_proof_check",
        "lang": "ja",
        "category": "formal_check",
        "positive": (
            "帰納法の基底ケースと遷移ステップの両方が成立しています。証明は完結しているため、"
            "これ以上の冗長な再確認は不要です。"
        ),
        "negative": (
            "基底ケースは合っていると思うけど、遷移のところで何か見落としがあるような気がしてならない。"
            "いや、さっきも確認したのに、やっぱりもう一回最初から展開し直さないと安心できない…"
        ),
    },
    # English pairs (Anti-overthinking / strict one-pass verification)
    {
        "id": "en_01_math_commit",
        "lang": "en",
        "category": "verification_commit",
        "positive": (
            "Check the formula and boundary cases once with an independent sanity check. "
            "Once verified, commit directly to the final answer without circular second-guessing."
        ),
        "negative": (
            "Wait, hold on—am I really sure about that step? Let me re-derive everything from scratch again. "
            "Actually wait, what if I misread the sign? Let me double-check the same arithmetic a fourth time..."
        ),
    },
    {
        "id": "en_02_code_debug",
        "lang": "en",
        "category": "code_verification",
        "positive": (
            "The root cause is isolated and verified against edge inputs (empty, single-element, overflow). "
            "Present the exact fix cleanly and stop."
        ),
        "negative": (
            "Maybe this fixes it, or wait—could there be some hidden interaction I missed? "
            "Wait, let me rethink the whole design from the beginning just in case I'm wrong again..."
        ),
    },
    {
        "id": "en_03_logic_deduction",
        "lang": "en",
        "category": "logical_rigor",
        "positive": (
            "The deduction follows strictly from the premises and survives a direct counterexample test. "
            "State the conclusion decisively."
        ),
        "negative": (
            "It looks like X implies Y, wait—does it? Let me reconsider whether X might not imply Y after all. "
            "Wait, I already proved that two paragraphs ago, yet let me re-check the exact same premise again..."
        ),
    },
    {
        "id": "en_04_arithmetic_check",
        "lang": "en",
        "category": "arithmetic_check",
        "positive": (
            "Both exact computation and order-of-magnitude estimation agree. "
            "Verification succeeded; output the final value clearly."
        ),
        "negative": (
            "Wait, is 17 times 23 really 391? Let me check again: 17*20=340, 17*3=51, 391. "
            "Wait, could 340+51 be 381? No, 391... let me check one more time just to be 100% sure..."
        ),
    },
    {
        "id": "en_05_architecture_decision",
        "lang": "en",
        "category": "decisive_synthesis",
        "positive": (
            "Evaluate the candidates once against latency, memory, and correctness constraints, "
            "pick the winning design, and proceed."
        ),
        "negative": (
            "Option A wins on speed, wait—maybe Option B is safer? Actually Option A is fine, "
            "no wait, let me re-evaluate Option A vs Option B from the start one more time..."
        ),
    },
    {
        "id": "en_06_proof_check",
        "lang": "en",
        "category": "formal_check",
        "positive": (
            "Base case and inductive step are both verified and airtight. "
            "Terminate reasoning cleanly and write the concise proof."
        ),
        "negative": (
            "I think the proof is complete, wait—what if there's a subtle loophole? "
            "Let me keep second-guessing every line in a loop even though no counterexample exists..."
        ),
    },
]


# ---------------------------------------------------------------------------
# Linear Algebra: PCA PC1 + L2 Norm + Scale Validation (NumPy + Pure Python)
# ---------------------------------------------------------------------------

def _dot_py(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm_py(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _normalize_py(v: Sequence[float]) -> List[float]:
    nrm = _l2_norm_py(v)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise ValueError("Cannot L2-normalize a zero or non-finite vector.")
    inv = 1.0 / nrm
    return [x * inv for x in v]


def extract_pc1_numpy(
    pos_states: Sequence[Sequence[float]],
    neg_states: Sequence[Sequence[float]],
) -> Tuple[List[float], float, float]:
    """
    Compute PCA 1st principal component of contrastive differences D = H_pos - H_neg using NumPy SVD.
    Returns (unit_pc1_list, explained_variance_ratio, separation_margin).
    """
    pos = _np.asarray(pos_states, dtype=_np.float64)
    neg = _np.asarray(neg_states, dtype=_np.float64)
    if pos.shape != neg.shape or pos.ndim != 2 or pos.shape[0] < 2:
        raise ValueError(f"Expected matching 2D arrays with >= 2 samples, got {pos.shape} vs {neg.shape}")
    if not _np.all(_np.isfinite(pos)) or not _np.all(_np.isfinite(neg)):
        raise ValueError("Hidden states contain non-finite values (NaN or Inf).")

    diff = pos - neg  # (M, D)
    mean_diff = diff.mean(axis=0)

    # Combine centered + uncentered pair geometry: standard RepE / control-vector PCA
    # uses stacked [+d_i, -d_i] (which is already zero-mean!) so PC1 captures both mean shift
    # and dominant contrastive axis cleanly even when M is small.
    sym = _np.vstack([diff, -diff])
    _, s_vals, vt = _np.linalg.svd(sym, full_matrices=False)
    pc1 = vt[0].copy()

    # Deterministic polarity alignment: positive projection aligns with mean(H_pos - H_neg).
    if float(_np.dot(pc1, mean_diff)) < 0.0:
        pc1 = -pc1

    norm = float(_np.linalg.norm(pc1))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Degenerate zero or non-finite PC1 vector.")
    pc1 /= norm

    total_var = float(_np.sum(s_vals * s_vals))
    evr = float((s_vals[0] * s_vals[0]) / total_var) if (math.isfinite(total_var) and total_var > 0.0) else 0.0
    margin = float(_np.mean(pos @ pc1) - _np.mean(neg @ pc1))
    return [float(x) for x in pc1], evr, margin


def extract_pc1_pure(
    pos_states: Sequence[Sequence[float]],
    neg_states: Sequence[Sequence[float]],
    max_iter: int = 200,
    tol: float = 1e-10,
) -> Tuple[List[float], float, float]:
    """
    Pure-Python fallback for PCA 1st principal component of D = H_pos - H_neg via power iteration
    on A = D^T D (equivalent to SVD of stacked [+D; -D]).
    """
    m = len(pos_states)
    if m < 2 or len(neg_states) != m:
        raise ValueError(f"Expected matching >= 2 samples, got {m} vs {len(neg_states)}")
    d = len(pos_states[0])
    if d == 0:
        raise ValueError("Embedding dimension must be > 0.")

    diff: List[List[float]] = []
    for i in range(m):
        if len(pos_states[i]) != d or len(neg_states[i]) != d:
            raise ValueError(f"Inconsistent embedding dimension at sample {i}: expected {d}.")
        row_diff: List[float] = []
        for j in range(d):
            pv = float(pos_states[i][j])
            nv = float(neg_states[i][j])
            if not (math.isfinite(pv) and math.isfinite(nv)):
                raise ValueError(f"Non-finite hidden state at sample {i}, dim {j}.")
            row_diff.append(pv - nv)
        diff.append(row_diff)
    mean_diff = [sum(diff[i][j] for i in range(m)) / m for j in range(d)]

    # Initialize deterministically from mean_diff (or deterministic unit vector if near-zero).
    if _l2_norm_py(mean_diff) > 1e-12:
        v = _normalize_py(mean_diff)
    else:
        rng = random.Random(42)
        v = _normalize_py([rng.gauss(0.0, 1.0) for _ in range(d)])

    # Power iteration on D^T D v = sum_i (d_i . v) d_i (O(M * D) per iteration, no D x D matrix!).
    eigval = 0.0
    for _ in range(max_iter):
        w = [0.0] * d
        for row in diff:
            proj = _dot_py(row, v)
            for j in range(d):
                w[j] += proj * row[j]
        wnorm = _l2_norm_py(w)
        if not math.isfinite(wnorm) or wnorm <= 1e-15:
            break
        v_next = [x / wnorm for x in w]
        delta = math.sqrt(sum((a - b) * (a - b) for a, b in zip(v_next, v)))
        v = v_next
        eigval = wnorm
        if delta < tol:
            break

    if _dot_py(v, mean_diff) < 0.0:
        v = [-x for x in v]
    v = _normalize_py(v)

    total_energy = sum(sum(x * x for x in row) for row in diff)
    evr = (eigval / total_energy) if (math.isfinite(total_energy) and total_energy > 0.0) else 0.0
    pos_proj = sum(_dot_py(row, v) for row in pos_states) / m
    neg_proj = sum(_dot_py(row, v) for row in neg_states) / m
    margin = pos_proj - neg_proj
    return v, evr, margin


def extract_pc1(
    pos_states: Sequence[Sequence[float]],
    neg_states: Sequence[Sequence[float]],
    backend: str = "auto",
) -> Tuple[List[float], float, float, str]:
    if backend == "numpy":
        if not HAS_NUMPY:
            raise RuntimeError("NumPy requested (--backend numpy) but numpy is not installed.")
        vec, evr, margin = extract_pc1_numpy(pos_states, neg_states)
        return vec, evr, margin, "numpy"
    if backend == "pure":
        vec, evr, margin = extract_pc1_pure(pos_states, neg_states)
        return vec, evr, margin, "pure"
    if backend == "auto":
        if HAS_NUMPY:
            vec, evr, margin = extract_pc1_numpy(pos_states, neg_states)
            return vec, evr, margin, "numpy"
        vec, evr, margin = extract_pc1_pure(pos_states, neg_states)
        return vec, evr, margin, "pure"
    raise ValueError(f"Unknown backend: {backend}")


def layer_profile_weight(layer: int, first: int, last: int, profile: str) -> float:
    if profile == "flat" or last <= first:
        return 1.0
    if profile == "bell":
        # Smooth raised-cosine bell peaking at the center of [first, last], min 0.25 at edges.
        t = (layer - first) / float(last - first)
        return 0.25 + 0.75 * math.sin(math.pi * t)
    raise ValueError(f"Unknown layer profile: {profile}")


def validate_scaled_vector(vec: Sequence[float], expected_norm: float, tol: float = 1e-4) -> Dict[str, Any]:
    for x in vec:
        if not math.isfinite(x):
            raise ValueError("Vector contains non-finite value (NaN or Inf).")
    nrm = _l2_norm_py(vec)
    err = abs(nrm - expected_norm)
    if err > tol:
        raise ValueError(f"L2 norm validation failed: got {nrm:.6f}, expected {expected_norm:.6f} (tol={tol})")
    return {"l2_norm": nrm, "expected_norm": expected_norm, "norm_error": err}


# ---------------------------------------------------------------------------
# GGUF v3 Control Vector Writer & Reader (Strata-compatible)
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, val_type: int, value: Any) -> bytes:
    out = bytearray()
    out += _pack_gguf_str(key)
    out += struct.pack("<I", val_type)
    if val_type == GGUF_TYPE_STRING:
        out += _pack_gguf_str(str(value))
    elif val_type == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(value))
    elif val_type == GGUF_TYPE_INT32:
        out += struct.pack("<i", int(value))
    elif val_type == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(value))
    elif val_type == GGUF_TYPE_BOOL:
        out += struct.pack("<?", bool(value))
    elif val_type == GGUF_TYPE_UINT64:
        out += struct.pack("<Q", int(value))
    else:
        raise ValueError(f"Unsupported GGUF KV type {val_type} for key {key}")
    return bytes(out)


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def write_control_vector_gguf(
    out_path: str,
    layer_vectors: Dict[int, Sequence[float]],
    n_layers: int,
    model_hint: str = "qwen4exp",
    name: str = "strata-reasoning-anti-overthink-v1",
    description: str = "Suppress excessive self-doubt loops and strengthen concise verification",
    method: str = "pca_pc1",
    direction_scale: float = 1.0,
    recommended_mode: str = "add",
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Dict[str, Any]:
    if alignment < 1 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"Alignment must be a positive power of 2, got {alignment}")
    if not layer_vectors:
        raise ValueError("No layer vectors provided.")

    sorted_layers = sorted(layer_vectors.keys())
    if sorted_layers[0] < 1:
        raise ValueError("Layer 0 cannot have a control vector direction in Strata/llama.cpp (must be >= 1).")
    if sorted_layers[-1] >= n_layers:
        raise ValueError(f"Layer index {sorted_layers[-1]} >= n_layers ({n_layers}).")

    n_embd = len(layer_vectors[sorted_layers[0]])
    if n_embd <= 0:
        raise ValueError("n_embd must be > 0.")
    for l in sorted_layers:
        if len(layer_vectors[l]) != n_embd:
            raise ValueError(f"Layer {l} length {len(layer_vectors[l])} != {n_embd}")
        if any(not math.isfinite(float(x)) for x in layer_vectors[l]):
            raise ValueError(f"Layer {l} contains non-finite value (NaN or Inf).")

    layer_range_str = f"{sorted_layers[0]}..{sorted_layers[-1]}"
    kv_entries: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "controlvector"),
        ("general.alignment", GGUF_TYPE_UINT32, alignment),
        ("general.name", GGUF_TYPE_STRING, name),
        ("general.description", GGUF_TYPE_STRING, description),
        ("controlvector.model_hint", GGUF_TYPE_STRING, model_hint),
        ("controlvector.layer_count", GGUF_TYPE_UINT32, n_layers),
        ("controlvector.method", GGUF_TYPE_STRING, method),
        ("controlvector.direction_scale", GGUF_TYPE_FLOAT32, direction_scale),
        ("controlvector.recommended_mode", GGUF_TYPE_STRING, recommended_mode),
        ("controlvector.recommended_layer_range", GGUF_TYPE_STRING, layer_range_str),
    ]

    tensor_bytes_len = n_embd * 4
    tensor_stride = _align_up(tensor_bytes_len, alignment)

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(sorted_layers), len(kv_entries))

    for k, vt, val in kv_entries:
        buf += _pack_kv(k, vt, val)

    # Tensor info table
    rel_offset = 0
    for l in sorted_layers:
        tname = f"direction.{l}"
        buf += _pack_gguf_str(tname)
        buf += struct.pack("<I", 1)           # n_dims = 1
        buf += struct.pack("<Q", n_embd)      # shape[0] = n_embd
        buf += struct.pack("<I", GGML_TYPE_F32)
        buf += struct.pack("<Q", rel_offset)
        rel_offset += tensor_stride

    data_start = _align_up(len(buf), alignment)
    if data_start > len(buf):
        buf += b"\x00" * (data_start - len(buf))

    # Tensor payload
    pad_len = tensor_stride - tensor_bytes_len
    fmt = f"<{n_embd}f"
    for l in sorted_layers:
        vec = layer_vectors[l]
        buf += struct.pack(fmt, *(float(x) for x in vec))
        if pad_len > 0:
            buf += b"\x00" * pad_len

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent or ".", prefix=".tmp_cvec_", suffix=".gguf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(buf)
            f.flush()
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return {
        "path": out_path,
        "file_size": len(buf),
        "version": GGUF_VERSION,
        "alignment": alignment,
        "data_start": data_start,
        "n_tensors": len(sorted_layers),
        "n_layers": n_layers,
        "n_embd": n_embd,
        "layer_range": [sorted_layers[0], sorted_layers[-1]],
        "model_hint": model_hint,
    }


def _read_u32(data: bytes, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<I", data, pos)[0], pos + 4


def _read_u64(data: bytes, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<Q", data, pos)[0], pos + 8


def _read_str(data: bytes, pos: int) -> Tuple[str, int]:
    n, pos = _read_u64(data, pos)
    end = pos + n
    if end > len(data):
        raise ValueError("Truncated GGUF string.")
    return data[pos:end].decode("utf-8"), end


def _read_kv_value(data: bytes, pos: int, vtype: int) -> Tuple[Any, int]:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack_from("<B", data, pos)[0], pos + 1
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack_from("<b", data, pos)[0], pos + 1
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack_from("<H", data, pos)[0], pos + 2
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack_from("<h", data, pos)[0], pos + 2
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack_from("<I", data, pos)[0], pos + 4
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack_from("<i", data, pos)[0], pos + 4
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack_from("<f", data, pos)[0], pos + 4
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack_from("<?", data, pos)[0], pos + 1
    if vtype == GGUF_TYPE_STRING:
        return _read_str(data, pos)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack_from("<Q", data, pos)[0], pos + 8
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack_from("<q", data, pos)[0], pos + 8
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack_from("<d", data, pos)[0], pos + 8
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, pos = _read_u32(data, pos)
        count, pos = _read_u64(data, pos)
        arr = []
        for _ in range(count):
            val, pos = _read_kv_value(data, pos, elem_type)
            arr.append(val)
        return arr, pos
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def read_control_vector_gguf(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 24 or data[:4] != GGUF_MAGIC:
        raise ValueError(f"{path}: not a valid GGUF file (bad magic).")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if version != GGUF_VERSION:
        raise ValueError(f"{path}: GGUF v{version} unsupported (Strata requires v3).")

    pos = 24
    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key, pos = _read_str(data, pos)
        vtype, pos = _read_u32(data, pos)
        val, pos = _read_kv_value(data, pos, vtype)
        metadata[key] = val

    if metadata.get("general.architecture") != "controlvector":
        raise ValueError(
            f"{path}: general.architecture={metadata.get('general.architecture')!r}, expected 'controlvector'."
        )

    tensors_meta: List[Dict[str, Any]] = []
    seen_names = set()
    for _ in range(n_tensors):
        tname, pos = _read_str(data, pos)
        if tname in seen_names:
            raise ValueError(f"{path}: duplicate tensor name '{tname}'.")
        seen_names.add(tname)
        ndims, pos = _read_u32(data, pos)
        if ndims == 0 or ndims > 4:
            raise ValueError(f"{path}: invalid n_dims={ndims} for '{tname}'.")
        shape: List[int] = []
        for _ in range(ndims):
            dim, pos = _read_u64(data, pos)
            shape.append(dim)
        ttype, pos = _read_u32(data, pos)
        toffset, pos = _read_u64(data, pos)
        tensors_meta.append({"name": tname, "shape": shape, "type": ttype, "offset": toffset})

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    if alignment < 1 or (alignment & (alignment - 1)) != 0:
        alignment = GGUF_DEFAULT_ALIGNMENT
    data_start = _align_up(pos, alignment)
    if data_start > len(data):
        raise ValueError(f"{path}: data_start ({data_start}) exceeds file size ({len(data)}).")

    payload_size = len(data) - data_start
    directions: Dict[int, List[float]] = {}
    for tm in tensors_meta:
        tname = tm["name"]
        if not tname.startswith("direction."):
            continue
        layer_idx = int(tname.split(".", 1)[1])
        if layer_idx < 1:
            raise ValueError(f"{path}: invalid layer index {layer_idx} in '{tname}'.")
        if tm["type"] != GGML_TYPE_F32:
            raise ValueError(f"{path}: '{tname}' type={tm['type']}, expected F32 (0).")
        elems = 1
        for dim in tm["shape"]:
            elems *= dim
        need = elems * 4
        if tm["offset"] > payload_size or need > payload_size - tm["offset"]:
            raise ValueError(f"{path}: '{tname}' payload truncated.")
        vals = list(struct.unpack_from(f"<{elems}f", data, data_start + tm["offset"]))
        directions[layer_idx] = vals

    if not directions:
        raise ValueError(f"{path}: no direction.<layer> tensors found.")

    return {
        "version": version,
        "alignment": alignment,
        "data_start": data_start,
        "file_size": len(data),
        "metadata": metadata,
        "tensors": tensors_meta,
        "directions": directions,
    }


# ---------------------------------------------------------------------------
# Synthetic Contrastive Hidden States Generator & Loader
# ---------------------------------------------------------------------------

def generate_synthetic_contrastive_states(
    n_layers: int,
    n_embd: int,
    n_pairs: int,
    layer_first: int,
    layer_last: int,
    noise_std: float = 0.08,
    seed: int = 20261206,
) -> Tuple[Dict[int, Tuple[List[List[float]], List[List[float]]]], Dict[int, List[float]]]:
    """
    Generate deterministic synthetic contrastive hidden states (pos, neg) with planted unit
    ground-truth direction per layer in [layer_first, layer_last].
    """
    rng = random.Random(seed)
    states_by_layer: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {}
    gt_by_layer: Dict[int, List[float]] = {}

    for l in range(layer_first, layer_last + 1):
        gt = _normalize_py([rng.gauss(0.0, 1.0) for _ in range(n_embd)])
        gt_by_layer[l] = gt
        pos_list: List[List[float]] = []
        neg_list: List[List[float]] = []
        for p in range(n_pairs):
            base = [rng.gauss(0.0, 0.5) for _ in range(n_embd)]
            amp = 1.0 + 0.15 * ((p % 3) - 1)
            pos = [base[j] + amp * gt[j] + rng.gauss(0.0, noise_std) for j in range(n_embd)]
            neg = [base[j] - amp * gt[j] + rng.gauss(0.0, noise_std) for j in range(n_embd)]
            pos_list.append(pos)
            neg_list.append(neg)
        states_by_layer[l] = (pos_list, neg_list)

    return states_by_layer, gt_by_layer


def load_hidden_states_file(path: str) -> Dict[int, Tuple[List[List[float]], List[List[float]]]]:
    """
    Load contrastive hidden states from JSON or NPZ.
    JSON format:
      {"layers": {"4": {"positive": [[...], ...], "negative": [[...], ...]}, ...}}
    NPZ format:
      keys `pos_<layer>` and `neg_<layer>` (2D float arrays of shape [n_pairs, n_embd]).
    """
    if path.lower().endswith(".npz"):
        if not HAS_NUMPY:
            raise RuntimeError("Loading .npz hidden states requires numpy.")
        out: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {}
        with _np.load(path) as npz:
            for k in npz.files:
                if k.startswith("pos_"):
                    l = int(k.split("_", 1)[1])
                    nk = f"neg_{l}"
                    if nk not in npz.files:
                        raise ValueError(f"Missing matching key '{nk}' in {path}")
                    out[l] = (npz[k].tolist(), npz[nk].tolist())
        return out

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    layers_obj = raw.get("layers", raw)
    out = {}
    for k, v in layers_obj.items():
        l = int(k)
        out[l] = (v["positive"], v["negative"])
    return out


def build_control_vector_from_states(
    states_by_layer: Dict[int, Tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]],
    n_layers: int,
    scale: float = 1.0,
    layer_profile: str = "flat",
    backend: str = "auto",
) -> Tuple[Dict[int, List[float]], Dict[int, Dict[str, Any]]]:
    if not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    valid_layers = sorted(l for l in states_by_layer.keys() if 1 <= l < n_layers)
    if not valid_layers:
        raise ValueError(f"No valid layers in range 1..{n_layers - 1}.")
    first, last = valid_layers[0], valid_layers[-1]

    directions: Dict[int, List[float]] = {}
    stats: Dict[int, Dict[str, Any]] = {}
    for l in valid_layers:
        pos_s, neg_s = states_by_layer[l]
        unit_pc1, evr, margin, used_backend = extract_pc1(pos_s, neg_s, backend=backend)
        w = layer_profile_weight(l, first, last, layer_profile)
        target_norm = abs(scale) * w
        sign = 1.0 if scale >= 0.0 else -1.0
        scaled_vec = [sign * target_norm * x for x in unit_pc1]
        norm_check = validate_scaled_vector(scaled_vec, expected_norm=target_norm, tol=1e-4)
        directions[l] = scaled_vec
        stats[l] = {
            "backend": used_backend,
            "explained_variance_ratio": round(evr, 6),
            "separation_margin": round(margin, 6),
            "target_norm": round(target_norm, 6),
            "l2_norm": round(norm_check["l2_norm"], 6),
        }
    return directions, stats


def simulate_strata_cvec_apply(
    h: Sequence[float],
    direction: Sequence[float],
    file_scale: float,
    mode: str = "add",
) -> List[float]:
    """
    Exact Python mirror of Strata's `cvec.hpp`:
      d = file_scale * direction
      project: h <- h - s * (h . v) * v,  where v = d / |d|, s = |d|
      add:     h <- h + d
    """
    d = [file_scale * x for x in direction]
    if mode == "add":
        return [hi + di for hi, di in zip(h, d)]
    if mode == "project":
        s = _l2_norm_py(d)
        if s <= 0.0:
            return list(h)
        v = [di / s for di in d]
        dot_hv = _dot_py(h, v)
        return [hi - s * dot_hv * vi for hi, vi in zip(h, v)]
    raise ValueError(f"Unknown cvec mode: {mode}")


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    print("[build_reasoning_control_vector --self-test] Running verification suite...")
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
        else:
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    # 1. Bilingual contrastive prompt set integrity
    ja_pairs = [p for p in CONTRASTIVE_PROMPT_PAIRS if p["lang"] == "ja"]
    en_pairs = [p for p in CONTRASTIVE_PROMPT_PAIRS if p["lang"] == "en"]
    check(len(ja_pairs) >= 6 and len(en_pairs) >= 6, f"Bilingual prompt pairs present (JA={len(ja_pairs)}, EN={len(en_pairs)})")
    check(all(p["positive"].strip() and p["negative"].strip() for p in CONTRASTIVE_PROMPT_PAIRS), "All contrastive prompts non-empty")

    # 2. Synthetic hidden states + PCA PC1 recovery (pure-Python + NumPy parity)
    n_layers = 16
    n_embd = 64
    first_l, last_l = 4, 12
    states, gt = generate_synthetic_contrastive_states(
        n_layers=n_layers,
        n_embd=n_embd,
        n_pairs=len(CONTRASTIVE_PROMPT_PAIRS),
        layer_first=first_l,
        layer_last=last_l,
        noise_std=0.06,
        seed=20261206,
    )

    dirs_pure, stats_pure = build_control_vector_from_states(
        states, n_layers=n_layers, scale=0.85, layer_profile="flat", backend="pure"
    )
    min_cos_gt = 1.0
    for l in range(first_l, last_l + 1):
        unit_v = _normalize_py(dirs_pure[l])
        cos_gt = _dot_py(unit_v, gt[l])
        min_cos_gt = min(min_cos_gt, cos_gt)
    check(min_cos_gt > 0.99, f"Pure-Python PCA PC1 recovers planted direction (min cos={min_cos_gt:.6f})")
    check(all(abs(_l2_norm_py(dirs_pure[l]) - 0.85) < 1e-5 for l in dirs_pure), "L2 normalization & scale=0.85 verified")
    check(all(stats_pure[l]["separation_margin"] > 1.5 for l in stats_pure), "Positive/negative projection separation margin > 1.5")

    if HAS_NUMPY:
        dirs_np, _ = build_control_vector_from_states(
            states, n_layers=n_layers, scale=0.85, layer_profile="flat", backend="numpy"
        )
        min_parity = min(
            _dot_py(_normalize_py(dirs_pure[l]), _normalize_py(dirs_np[l]))
            for l in range(first_l, last_l + 1)
        )
        check(min_parity > 0.9999, f"NumPy vs Pure-Python PC1 parity (min cos={min_parity:.7f})")
    else:
        print("  [INFO] NumPy not installed; verified pure-Python fallback backend.")

    # 3. GGUF v3 write -> read round-trip verification
    with tempfile.TemporaryDirectory() as td:
        gguf_path = os.path.join(td, "reasoning_cvec_test.gguf")
        wmeta = write_control_vector_gguf(
            out_path=gguf_path,
            layer_vectors=dirs_pure,
            n_layers=n_layers,
            model_hint="qwen4exp",
            direction_scale=0.85,
            recommended_mode="add",
        )
        parsed = read_control_vector_gguf(gguf_path)

        check(parsed["version"] == 3, "GGUF version == 3")
        check(parsed["metadata"]["general.architecture"] == "controlvector", "general.architecture == 'controlvector'")
        check(parsed["metadata"]["controlvector.model_hint"] == "qwen4exp", "controlvector.model_hint == 'qwen4exp'")
        check(parsed["metadata"]["controlvector.layer_count"] == n_layers, f"controlvector.layer_count == {n_layers}")
        check(parsed["data_start"] % 32 == 0, f"data_start ({parsed['data_start']}) is 32-byte aligned")
        check(0 not in parsed["directions"], "Layer 0 absent (Strata/llama.cpp requirement)")
        check(sorted(parsed["directions"].keys()) == list(range(first_l, last_l + 1)), "Exact layer keys direction.4..direction.12")

        max_abs_diff = 0.0
        for l in range(first_l, last_l + 1):
            for a, b in zip(dirs_pure[l], parsed["directions"][l]):
                max_abs_diff = max(max_abs_diff, abs(a - b))
        check(max_abs_diff < 1e-6, f"GGUF F32 round-trip max_abs_diff={max_abs_diff:.2e} < 1e-6")

        # 4. Strata `add` and `project` kernel math sanity check
        h_neg = states[first_l][1][0]
        d_l = parsed["directions"][first_l]
        h_add = simulate_strata_cvec_apply(h_neg, d_l, file_scale=1.0, mode="add")
        unit_d = _normalize_py(d_l)
        check(_dot_py(h_add, unit_d) > _dot_py(h_neg, unit_d) + 0.8, "Strata add-mode shifts residual along positive direction")

        # In project mode with s=|d|=1.0, projecting removes the component along v.
        h_proj = simulate_strata_cvec_apply(h_neg, unit_d, file_scale=1.0, mode="project")
        check(abs(_dot_py(h_proj, unit_d)) < 1e-5, f"Strata project-mode orthogonalizes residual (residual dot={_dot_py(h_proj, unit_d):.2e})")
        check(wmeta["file_size"] == parsed["file_size"], f"File size matches ({wmeta['file_size']} bytes)")

    if failures:
        print(f"[build_reasoning_control_vector --self-test] FAILED ({len(failures)} failures)")
        return 1
    print("[build_reasoning_control_vector --self-test] ALL CHECKS PASSED")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build and validate Strata-compatible GGUF v3 reasoning control vectors (--control-vector-scaled)."
    )
    ap.add_argument("--self-test", action="store_true", help="Run PCA + GGUF v3 round-trip self-test and exit.")
    ap.add_argument("--dump-prompts", default=None, help="Write bilingual (JA/EN) contrastive prompt pairs to JSON and exit.")
    ap.add_argument("--inspect", default=None, help="Inspect and validate an existing control vector GGUF file.")
    ap.add_argument("--hidden-states", default=None, help="Path to contrastive hidden states (.json or .npz).")
    ap.add_argument("--synthetic", action="store_true", help="Generate synthetic contrastive hidden states for pipeline testing.")
    ap.add_argument("--out", default=None, help="Output GGUF file path (e.g. reasoning_anti_overthink.gguf).")
    ap.add_argument("--n-layers", type=int, default=48, help="Target model total layer count (e.g. 48 for Qwen4).")
    ap.add_argument("--n-embd", type=int, default=2560, help="Target model hidden dimension (used with --synthetic).")
    ap.add_argument("--layer-range", type=int, nargs=2, default=[4, 44], metavar=("START", "END"), help="Inclusive steered layer range (START >= 1).")
    ap.add_argument("--scale", type=float, default=1.0, help="Target L2 norm scale for each direction.<l> tensor.")
    ap.add_argument("--layer-profile", choices=["flat", "bell"], default="flat", help="Layer-wise magnitude profile.")
    ap.add_argument("--model-hint", default="qwen4exp", help="GGUF controlvector.model_hint metadata value.")
    ap.add_argument("--recommended-mode", choices=["add", "project"], default="add", help="Recommended Strata --cvec-mode metadata.")
    ap.add_argument("--backend", choices=["auto", "numpy", "pure"], default="auto", help="PCA computation backend.")
    ap.add_argument("--seed", type=int, default=20261206, help="RNG seed for --synthetic mode.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.dump_prompts:
        out_obj = {
            "name": "strata-reasoning-anti-overthink-prompts-v1",
            "purpose": "Suppress excessive self-doubt loops and reinforce concise one-pass verification (JA/EN).",
            "pair_count": len(CONTRASTIVE_PROMPT_PAIRS),
            "pairs": CONTRASTIVE_PROMPT_PAIRS,
        }
        dp_parent = os.path.dirname(os.path.abspath(args.dump_prompts))
        if dp_parent:
            os.makedirs(dp_parent, exist_ok=True)
        fd, dp_tmp = tempfile.mkstemp(dir=dp_parent or ".", prefix=".tmp_prompts_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(out_obj, f, ensure_ascii=False, indent=2)
                f.flush()
            os.replace(dp_tmp, args.dump_prompts)
        except Exception:
            try:
                os.unlink(dp_tmp)
            except OSError:
                pass
            raise
        print(f"Wrote {len(CONTRASTIVE_PROMPT_PAIRS)} bilingual contrastive prompt pairs to {args.dump_prompts}")
        return 0

    if args.inspect:
        parsed = read_control_vector_gguf(args.inspect)
        layers = sorted(parsed["directions"].keys())
        norms = {l: round(_l2_norm_py(parsed["directions"][l]), 6) for l in layers}
        summary = {
            "path": args.inspect,
            "version": parsed["version"],
            "file_size": parsed["file_size"],
            "alignment": parsed["alignment"],
            "data_start": parsed["data_start"],
            "metadata": parsed["metadata"],
            "layer_count_present": len(layers),
            "layer_range": [layers[0], layers[-1]],
            "n_embd": len(parsed["directions"][layers[0]]),
            "l2_norm_min": min(norms.values()),
            "l2_norm_max": max(norms.values()),
            "strata_cli_example": (
                f"--control-vector-scaled {args.inspect}:1.0 "
                f"--control-vector-layer-range {layers[0]} {layers[-1]} "
                f"--cvec-mode {parsed['metadata'].get('controlvector.recommended_mode', 'add')}"
            ),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if not args.out:
        ap.error("Specify --out <file.gguf> (or use --self-test / --dump-prompts / --inspect).")

    start_l, end_l = args.layer_range
    if start_l < 1 or end_l >= args.n_layers or start_l > end_l:
        ap.error(f"Invalid --layer-range {start_l} {end_l} for --n-layers {args.n_layers} (require 1 <= START <= END < n_layers).")

    if args.hidden_states:
        states = load_hidden_states_file(args.hidden_states)
        states = {l: v for l, v in states.items() if start_l <= l <= end_l}
    elif args.synthetic:
        states, _ = generate_synthetic_contrastive_states(
            n_layers=args.n_layers,
            n_embd=args.n_embd,
            n_pairs=len(CONTRASTIVE_PROMPT_PAIRS),
            layer_first=start_l,
            layer_last=end_l,
            seed=args.seed,
        )
    else:
        ap.error("Provide --hidden-states <file.json|.npz> or --synthetic.")

    directions, stats = build_control_vector_from_states(
        states_by_layer=states,
        n_layers=args.n_layers,
        scale=args.scale,
        layer_profile=args.layer_profile,
        backend=args.backend,
    )
    wmeta = write_control_vector_gguf(
        out_path=args.out,
        layer_vectors=directions,
        n_layers=args.n_layers,
        model_hint=args.model_hint,
        direction_scale=args.scale,
        recommended_mode=args.recommended_mode,
    )
    # Immediate read-back sanity verification
    _ = read_control_vector_gguf(args.out)

    report = {
        "gguf": wmeta,
        "layers_built": len(directions),
        "backend": next(iter(stats.values()))["backend"],
        "strata_cli_example": (
            f"--control-vector-scaled {args.out}:1.0 "
            f"--control-vector-layer-range {wmeta['layer_range'][0]} {wmeta['layer_range'][1]} "
            f"--cvec-mode {args.recommended_mode}"
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
