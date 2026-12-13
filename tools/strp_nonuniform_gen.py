#!/usr/bin/env python3
"""strp_nonuniform_gen.py — STRP v1 Expert Profile Inspector, Non-Uniform Generator & Validator.

Targets `pengin0503/strata` (`rx7800xt-opt`, commit `142cdfe`):
  - Reader/Writer: `engine/src/core/expert_cache.cpp:177-315`
  - Reference CLI: `terminal/tools/make_profile.py:33-127`

Binary format (`STRP` v1, little-endian, no checksum):
  Offset 0..3       : magic = b"STRP" (4 B)
  Offset 4..23      : uint32[5] = (version=1, n_layers, n_expert, slots, n_ranked) (20 B)
  Offset 24..24+4N-1: uint16[2 * n_ranked] = [(layer, expert), ...] in priority order (4*N B)
  Offset 24+4N..end : int32[n_layers * n_expert] = table[layer][expert] -> slot or -1 (4*L*E B)

For Qwen4-35B-A3B (L=40, E=256, N=10,240):
  24 + (10,240 * 4) + (40 * 256 * 4) = 24 + 40,960 + 40,960 = 81,944 bytes exact.
"""
from __future__ import annotations

import argparse
import math
import os
import statistics
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MAGIC = b"STRP"
VERSION = 1
DEFAULT_LAYERS = 40
DEFAULT_EXPERTS = 256
EXPECTED_QWEN4_BYTES = 24 + (DEFAULT_LAYERS * DEFAULT_EXPERTS * 4) * 2  # 81,944


def expected_file_size(n_layers: int, n_expert: int, n_ranked: Optional[int] = None) -> int:
    nr = n_layers * n_expert if n_ranked is None else n_ranked
    return 24 + 4 * nr + 4 * n_layers * n_expert


def read_strp(path: Path) -> Tuple[dict, List[Tuple[int, int]], List[int]]:
    """Read and strictly validate a STRP v1 binary file."""
    blob = path.read_bytes()
    if len(blob) < 24:
        raise ValueError(f"{path}: truncated header ({len(blob)} < 24 bytes)")
    if blob[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic {blob[:4]!r}, expected {MAGIC!r}")
    version, n_layers, n_expert, slots, n_ranked = struct.unpack_from("<5I", blob, 4)
    if version != VERSION:
        raise ValueError(f"{path}: unsupported STRP version {version} (expected {VERSION})")
    if n_layers == 0 or n_expert == 0 or n_layers > 65535 or n_expert > 65535:
        raise ValueError(f"{path}: invalid dimensions {n_layers}x{n_expert}")
    if n_ranked > slots:
        raise ValueError(f"{path}: n_ranked ({n_ranked}) > slots ({slots})")

    pair_bytes = 4 * n_ranked
    table_elems = n_layers * n_expert
    table_bytes = 4 * table_elems
    want_size = 24 + pair_bytes + table_bytes
    if len(blob) != want_size:
        raise ValueError(
            f"{path}: file size mismatch: got {len(blob):,} bytes, expected {want_size:,} bytes "
            f"(24 + 4*{n_ranked} + 4*{n_layers}*{n_expert})"
        )

    ranked: List[Tuple[int, int]] = [
        struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n_ranked)
    ]
    table_off = 24 + pair_bytes
    table: List[int] = list(struct.unpack_from(f"<{table_elems}i", blob, table_off))

    meta = {
        "path": str(path),
        "size_bytes": len(blob),
        "version": version,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "slots": slots,
        "n_ranked": n_ranked,
    }
    return meta, ranked, table


def _validate_loaded_strp(
    meta: dict,
    ranked: Sequence[Tuple[int, int]],
    table: Sequence[int],
    expect_layers: Optional[int] = None,
    expect_experts: Optional[int] = None,
) -> dict:
    nl, ne = meta["n_layers"], meta["n_expert"]
    if expect_layers is not None and nl != expect_layers:
        raise ValueError(f"Expected n_layers={expect_layers}, got {nl}")
    if expect_experts is not None and ne != expect_experts:
        raise ValueError(f"Expected n_expert={expect_experts}, got {ne}")

    seen = set()
    rebuilt = [-1] * (nl * ne)
    for slot, (l, e) in enumerate(ranked):
        if not (0 <= l < nl and 0 <= e < ne):
            raise ValueError(f"Pair at slot {slot} out of bounds: ({l}, {e}) for {nl}x{ne}")
        if (l, e) in seen:
            raise ValueError(f"Duplicate pair ({l}, {e}) at slot {slot}")
        seen.add((l, e))
        rebuilt[l * ne + e] = slot

    if table != rebuilt:
        mismatches = sum(1 for a, b in zip(table, rebuilt) if a != b)
        raise ValueError(f"Inverse lookup table mismatch ({mismatches} differing entries)")

    meta["valid"] = True
    meta["complete_bijection"] = (len(ranked) == nl * ne)
    return meta


def validate_strp(path: Path, expect_layers: Optional[int] = None, expect_experts: Optional[int] = None) -> dict:
    """Full structural & inverse-table bijection validation (exact C++ parity)."""
    meta, ranked, table = read_strp(path)
    return _validate_loaded_strp(meta, ranked, table, expect_layers=expect_layers, expect_experts=expect_experts)


def write_strp(path: Path, ranked: Sequence[Tuple[int, int]], n_layers: int, n_expert: int) -> int:
    """Write STRP v1 atomically (matching write_expert_profile in expert_cache.cpp:275-315)."""
    if not (0 < n_layers <= 65535 and 0 < n_expert <= 65535):
        raise ValueError(f"Invalid dimensions {n_layers}x{n_expert}")
    table = [-1] * (n_layers * n_expert)
    pairs_buf = bytearray(4 * len(ranked))
    seen = set()
    for slot, (l, e) in enumerate(ranked):
        if not (0 <= l < n_layers and 0 <= e < n_expert):
            raise ValueError(f"Pair out of range: ({l}, {e})")
        if (l, e) in seen:
            raise ValueError(f"Duplicate pair ({l}, {e}) at slot {slot}")
        seen.add((l, e))
        table[l * n_expert + e] = slot
        struct.pack_into("<HH", pairs_buf, 4 * slot, l, e)

    header = MAGIC + struct.pack("<5I", VERSION, n_layers, n_expert, len(ranked), len(ranked))
    table_buf = struct.pack(f"<{n_layers * n_expert}i", *table)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(pairs_buf)
            f.write(table_buf)
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return len(header) + len(pairs_buf) + len(table_buf)


def read_routing_trace(
    path: Path, n_layers: int, n_expert: int, use_weights: bool = False
) -> Dict[Tuple[int, int], float]:
    """Read `--dump-routing` binary records: (<ii layer, k), k*int32 ids, k*float32 weights."""
    blob = path.read_bytes()
    off = 0
    scores: Dict[Tuple[int, int], float] = defaultdict(float)
    n_bytes = len(blob)
    while off + 8 <= n_bytes:
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        rec_bytes = 8 * k
        if k < 0 or off + rec_bytes > n_bytes:
            break
        if 0 <= layer < n_layers and k > 0:
            ids = struct.unpack_from(f"<{k}i", blob, off)
            if use_weights:
                weights = struct.unpack_from(f"<{k}f", blob, off + 4 * k)
                for e, w in zip(ids, weights):
                    if 0 <= e < n_expert and math.isfinite(w):
                        scores[(layer, e)] += float(w)
            else:
                for e in ids:
                    if 0 <= e < n_expert:
                        scores[(layer, e)] += 1.0
        off += rec_bytes
    return scores


def layer_importance_weights(
    n_layers: int,
    curve: str,
    alpha: float = 1.0,
    u_edge_boost: float = 1.6,
    layer_scores: Optional[List[List[float]]] = None,
) -> List[float]:
    """Compute per-layer multiplicative priority weight w[layer] > 0."""
    if n_layers <= 0:
        return []
    if curve == "uniform":
        return [1.0] * n_layers
    if curve in ("power-law", "zipf"):
        raw = [1.0 / ((l + 1.0) ** alpha) for l in range(n_layers)]
    elif curve == "u-curve":
        mid = (n_layers - 1) / 2.0
        raw = [
            1.0 + (u_edge_boost - 1.0) * (abs(l - mid) / max(mid, 1.0)) ** alpha
            for l in range(n_layers)
        ]
    elif curve == "variance":
        if layer_scores is None:
            raise ValueError("curve='variance' requires per-layer expert scores")
        raw = []
        for l in range(n_layers):
            vals = layer_scores[l]
            mean_v = sum(vals) / max(len(vals), 1)
            if mean_v <= 0.0:
                raw.append(1.0)
            else:
                std_v = statistics.pstdev(vals)
                cv = std_v / mean_v
                raw.append(max(1e-6, (1.0 + cv) ** alpha))
    else:
        raise ValueError(f"Unknown curve: {curve}")

    mean_w = sum(raw) / max(len(raw), 1)
    if not math.isfinite(mean_w) or mean_w <= 0.0:
        return [1.0] * n_layers
    return [w / mean_w for w in raw]


def scores_from_existing_strp(
    ranked: Sequence[Tuple[int, int]], n_layers: int, n_expert: int, rank_decay: float = 0.75
) -> List[List[float]]:
    """Infer smooth proxy frequency scores from an existing STRP ranking via Zipf rank decay."""
    grid = [[0.0] * n_expert for _ in range(n_layers)]
    for slot, (l, e) in enumerate(ranked):
        grid[l][e] = 1.0 / ((slot + 1.0) ** rank_decay)
    return grid


def build_nonuniform_ranking(
    scores: List[List[float]],
    n_layers: int,
    n_expert: int,
    curve: str = "u-curve",
    alpha: float = 1.2,
    u_edge_boost: float = 1.5,
    min_per_layer: int = 0,
) -> Tuple[List[Tuple[int, int]], List[float]]:
    """Rank all (layer, expert) pairs with non-uniform per-layer weighting."""
    lw = layer_importance_weights(
        n_layers, curve=curve, alpha=alpha, u_edge_boost=u_edge_boost, layer_scores=scores
    )
    per_layer_sorted: List[List[int]] = [
        sorted(range(n_expert), key=lambda e, l=l: (-scores[l][e], e))
        for l in range(n_layers)
    ]

    ranked: List[Tuple[int, int]] = []
    seen = set()

    for k in range(min(min_per_layer, n_expert)):
        for l in range(n_layers):
            e = per_layer_sorted[l][k]
            ranked.append((l, e))
            seen.add((l, e))

    rem: List[Tuple[float, int, int]] = []
    for l in range(n_layers):
        w = lw[l]
        row = scores[l]
        for e in range(n_expert):
            if (l, e) not in seen:
                rem.append((-(row[e] * w), l, e))
    rem.sort()
    for _, l, e in rem:
        ranked.append((l, e))
    return ranked, lw


def inspect_strp(path: Path, cutoffs: Sequence[int] = (5000, 6153, 7007)) -> None:
    meta, ranked, table = read_strp(path)
    meta = _validate_loaded_strp(meta, ranked, table)
    nl, ne = meta["n_layers"], meta["n_expert"]
    print(f"File       : {path}")
    print(f"Size       : {meta['size_bytes']:,} bytes (valid={meta['valid']}, complete={meta['complete_bijection']})")
    print(
        f"Header     : magic=STRP version={meta['version']} layers={nl} experts={ne} "
        f"slots={meta['slots']} n_ranked={meta['n_ranked']}"
    )
    for k in cutoffs:
        if k <= 0 or k > len(ranked):
            continue
        counts = [0] * nl
        for l, _ in ranked[:k]:
            counts[l] += 1
        mn, mx = min(counts), max(counts)
        avg = sum(counts) / nl
        std = statistics.pstdev(counts)
        print(f"\nTop-{k:,} slot distribution across {nl} layers:")
        print(f"  min={mn}  max={mx}  mean={avg:.2f}  stdev={std:.2f}  ratio(max/min)={mx / max(mn, 1):.2f}x")
        first5 = ", ".join(f"L{i}:{counts[i]}" for i in range(min(5, nl)))
        mid0 = nl // 2 - 2
        mid5 = ", ".join(f"L{i}:{counts[i]}" for i in range(max(0, mid0), min(nl, mid0 + 5)))
        last5 = ", ".join(f"L{i}:{counts[i]}" for i in range(max(0, nl - 5), nl))
        print(f"  early : {first5}")
        print(f"  middle: {mid5}")
        print(f"  late  : {last5}")


def run_self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "base_40x256.bin"
        p2 = Path(td) / "reweighted_40x256.bin"
        scores = [
            [(1.0 / ((e + 1.0) ** (0.8 + 0.01 * l))) for e in range(DEFAULT_EXPERTS)]
            for l in range(DEFAULT_LAYERS)
        ]
        ranked_base, _ = build_nonuniform_ranking(scores, DEFAULT_LAYERS, DEFAULT_EXPERTS, curve="uniform")
        sz1 = write_strp(p1, ranked_base, DEFAULT_LAYERS, DEFAULT_EXPERTS)
        assert sz1 == EXPECTED_QWEN4_BYTES == 81_944, f"Expected 81,944 bytes, got {sz1}"
        m1 = validate_strp(p1, DEFAULT_LAYERS, DEFAULT_EXPERTS)
        assert m1["valid"] and m1["complete_bijection"]

        for curve in ("power-law", "zipf", "u-curve", "variance"):
            _, r_in, _ = read_strp(p1)
            sc = scores_from_existing_strp(r_in, DEFAULT_LAYERS, DEFAULT_EXPERTS)
            r_out, _ = build_nonuniform_ranking(
                sc, DEFAULT_LAYERS, DEFAULT_EXPERTS, curve=curve, alpha=1.2, u_edge_boost=1.6, min_per_layer=8
            )
            sz2 = write_strp(p2, r_out, DEFAULT_LAYERS, DEFAULT_EXPERTS)
            assert sz2 == 81_944, f"Curve {curve}: expected 81,944 bytes, got {sz2}"
            m2 = validate_strp(p2, DEFAULT_LAYERS, DEFAULT_EXPERTS)
            assert m2["valid"] and m2["complete_bijection"]
        print(f"[PASS] STRP v1 roundtrip self-test passed (exact {EXPECTED_QWEN4_BYTES:,} bytes across all 4 curves).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="STRP v1 expert-profile inspector, non-uniform generator, and validator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect and validate an existing STRP v1 file.")
    p_ins.add_argument("input", type=Path, help="Path to STRP v1 .bin file")
    p_ins.add_argument("--cutoffs", default="5000,6153,7007", help="Comma-separated top-K slot budgets to analyze")

    p_gen = sub.add_parser("generate", help="Generate or re-weight a STRP v1 file with a non-uniform layer curve.")
    p_gen.add_argument("--out", type=Path, required=True, help="Output STRP v1 .bin path")
    p_gen.add_argument("--base", type=Path, help="Existing STRP v1 file to re-weight (e.g. expert-profile-q4lite-freq.bin)")
    p_gen.add_argument("--traces", type=Path, nargs="*", default=[], help="One or more --dump-routing trace files")
    p_gen.add_argument("--use-weights", action="store_true", help="Sum router weights instead of raw hit counts from traces")
    p_gen.add_argument("--n-layers", type=int, default=DEFAULT_LAYERS, help="Model layer count (default: 40 for Qwen4-35B-A3B)")
    p_gen.add_argument("--n-expert", type=int, default=DEFAULT_EXPERTS, help="Experts per layer (default: 256)")
    p_gen.add_argument("--curve", choices=["uniform", "power-law", "zipf", "u-curve", "variance"], default="u-curve")
    p_gen.add_argument("--alpha", type=float, default=1.2, help="Curve exponent / strength")
    p_gen.add_argument("--u-edge-boost", type=float, default=1.6, help="Edge multiplier for u-curve")
    p_gen.add_argument("--rank-decay", type=float, default=0.75, help="Proxy Zipf decay when re-weighting an existing STRP")
    p_gen.add_argument("--min-per-layer", type=int, default=0, help="Guarantee at least N top experts per layer first")

    sub.add_parser("self-test", help="Run built-in 81,944-byte roundtrip validation check.")

    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        run_self_test()
        return 0
    if args.cmd == "inspect":
        cutoffs = [int(x.strip()) for x in args.cutoffs.split(",") if x.strip()]
        inspect_strp(args.input, cutoffs=cutoffs)
        return 0
    if args.cmd == "generate":
        nl, ne = args.n_layers, args.n_expert
        if not args.base and not args.traces:
            ap.error("Provide at least one of --base or --traces")
        if args.base:
            meta, base_ranked, _ = read_strp(args.base)
            nl, ne = meta["n_layers"], meta["n_expert"]
            scores = scores_from_existing_strp(base_ranked, nl, ne, rank_decay=args.rank_decay)
        else:
            scores = [[0.0] * ne for _ in range(nl)]
        if args.traces:
            trace_freq: Dict[Tuple[int, int], float] = defaultdict(float)
            for tp in args.traces:
                for k, v in read_routing_trace(tp, nl, ne, use_weights=args.use_weights).items():
                    trace_freq[k] += v
            scale = max(trace_freq.values(), default=1.0)
            for l in range(nl):
                for e in range(ne):
                    scores[l][e] = trace_freq.get((l, e), 0.0) + scores[l][e] * (1e-3 * scale)

        ranked, lw = build_nonuniform_ranking(
            scores, nl, ne, curve=args.curve, alpha=args.alpha,
            u_edge_boost=args.u_edge_boost, min_per_layer=args.min_per_layer
        )
        written = write_strp(args.out, ranked, nl, ne)
        validate_strp(args.out, nl, ne)
        print(
            f"[OK] Wrote {args.out}: {written:,} bytes "
            f"({nl}x{ne}, curve={args.curve}, alpha={args.alpha}, min_per_layer={args.min_per_layer}, "
            f"layer_weight_range=[{min(lw):.3f}, {max(lw):.3f}], roundtrip=PASS)"
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())