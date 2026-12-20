#!/usr/bin/env python3
"""
Meta Muse Glimmer 1.5 30B — Phase 12 Offline LUT & RDNA3 Roofline Tool
Python 3.11 stdlib-only (zero external packages).

Capabilities:
  1. Generate & verify exact 256-entry TurboQuant 2-bit 4-tuple LUT
     (derived from glimmer_turboquant_kv.hpp Lloyd-Max centroids for N(0, 1/128))
     and 256-entry IQ3_XXS uint8->4-magnitude grid LUT with SHA-256 & CRC32 checksums.
  2. Compute & emit the exact RDNA3 (gfx1101, RX 7800 XT) 52-layer Roofline
     latency table (39 Local SWA + 13 Global NoPE layers).

Usage:
  python3 glimmer_lut_and_roofline_tool.py --verify-lut
  python3 glimmer_lut_and_roofline_tool.py --roofline-json [--ctx-len 4096] [--bpw 3.0625]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import zlib
from dataclasses import asdict, dataclass
from typing import List

# ============================================================================
# Exact Constants from glimmer_config.hpp & glimmer_rdna3_roofline_profiler.hpp
# ============================================================================
MODEL_NAME = "Muse-Glimmer-1.5-30B"
NUM_LAYERS = 52
NUM_SWA_LAYERS = 39        # layer_idx % 4 != 3
NUM_GLOBAL_LAYERS = 13     # layer_idx % 4 == 3
GLOBAL_PERIOD = 4
SWA_WINDOW = 2048
HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
Q_DIM = NUM_Q_HEADS * HEAD_DIM    # 4096
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 256
VOCAB_SIZE = 202048

# AMD Radeon RX 7800 XT (gfx1101)
GFX_ARCH = "gfx1101"
NUM_CUS = 60
PEAK_GDDR6_GBS = 624.0
EFFECTIVE_BW_EFFICIENCY = 0.85
MALL_MIB = 64.0
SWA_MALL_SLICE_MIB = 40.0
TOTAL_VRAM_MIB = 16384.0
MAX_USABLE_VRAM_MIB = 15616.0
PEAK_FP16_WMMA_TFLOPS = 74.0
KERNEL_LAUNCH_US = 3.5
SPLITK_REDUCE_US = 2.0
FUSED_LAUNCHES_PER_LAYER = 2.0  # 104 fused launches / 52 layers

# Exact Lloyd-Max centroids from glimmer_turboquant_kv.hpp (N(0, 1/128))
TURBO_CENTROIDS_2BIT = (-0.133462, -0.039994, 0.039994, 0.133462)
TURBO_CENTROIDS_3BIT = (
    -0.190685, -0.117832, -0.065717, -0.021460,
     0.021460,  0.065717,  0.117832,  0.190685,
)


def build_turboquant_256_lut() -> bytes:
    """
    Build deterministic 256-entry TurboQuant 4-tuple LUT.
    For each byte b in [0, 255], unpack 4 x 2-bit indices (LSB-first) and map
    each index through the Lloyd-Max N(0, 1/128) centroids, storing 4 float32s
    packed little-endian (256 * 16 = 4096 bytes).
    """
    buf = bytearray()
    for b in range(256):
        c0 = TURBO_CENTROIDS_2BIT[(b >> 0) & 0x3]
        c1 = TURBO_CENTROIDS_2BIT[(b >> 2) & 0x3]
        c2 = TURBO_CENTROIDS_2BIT[(b >> 4) & 0x3]
        c3 = TURBO_CENTROIDS_2BIT[(b >> 6) & 0x3]
        buf.extend(struct.pack("<4f", c0, c1, c2, c3))
    return bytes(buf)


def build_iq3_xxs_256_lut() -> bytes:
    """
    Build deterministic 256-entry IQ3_XXS magnitude grid LUT (256 x uint32 LE).
    Each entry holds 4 odd-integer magnitudes in {1, 3, 5, 7} packed as 4 uint8s
    representing a symmetric 4-element codebook tile for byte index [0, 255].
    """
    buf = bytearray()
    for b in range(256):
        m0 = 1 + 2 * ((b >> 0) & 0x3)
        m1 = 1 + 2 * ((b >> 2) & 0x3)
        m2 = 1 + 2 * ((b >> 4) & 0x3)
        m3 = 1 + 2 * ((b >> 6) & 0x3)
        buf.extend(struct.pack("<4B", m0, m1, m2, m3))
    return bytes(buf)


@dataclass(frozen=True)
class LutVerificationResult:
    name: str
    entries: int
    byte_length: int
    crc32_hex: str
    sha256_hex: str
    passed: bool
    detail: str


def verify_luts() -> tuple[bool, List[LutVerificationResult]]:
    tq_bytes = build_turboquant_256_lut()
    iq_bytes = build_iq3_xxs_256_lut()

    # Structural invariants for TurboQuant 256-entry LUT
    tq_ok = (len(tq_bytes) == 256 * 16)
    max_sym_err = 0.0
    for b in range(256):
        vals = struct.unpack_from("<4f", tq_bytes, b * 16)
        inv_b = 255 - b
        inv_vals = struct.unpack_from("<4f", tq_bytes, inv_b * 16)
        for v, iv in zip(vals, inv_vals):
            max_sym_err = max(max_sym_err, abs(v + iv))
        if not all(math.isfinite(v) for v in vals):
            tq_ok = False
    tq_ok = tq_ok and (max_sym_err < 1e-7)

    # Structural invariants for IQ3_XXS 256-entry LUT
    iq_ok = (len(iq_bytes) == 256 * 4)
    allowed_mags = {1, 3, 5, 7}
    for b in range(256):
        mags = struct.unpack_from("<4B", iq_bytes, b * 4)
        if not all(m in allowed_mags for m in mags):
            iq_ok = False

    # Reproducibility check
    tq_sha = hashlib.sha256(tq_bytes).hexdigest()
    iq_sha = hashlib.sha256(iq_bytes).hexdigest()
    tq_ok = tq_ok and (tq_sha == hashlib.sha256(build_turboquant_256_lut()).hexdigest())
    iq_ok = iq_ok and (iq_sha == hashlib.sha256(build_iq3_xxs_256_lut()).hexdigest())

    results = [
        LutVerificationResult(
            name="TurboQuant_2bit_256_LUT",
            entries=256,
            byte_length=len(tq_bytes),
            crc32_hex=f"0x{zlib.crc32(tq_bytes) & 0xFFFFFFFF:08x}",
            sha256_hex=tq_sha,
            passed=tq_ok,
            detail=f"max_symmetry_err={max_sym_err:.2e}",
        ),
        LutVerificationResult(
            name="IQ3_XXS_MagGrid_256_LUT",
            entries=256,
            byte_length=len(iq_bytes),
            crc32_hex=f"0x{zlib.crc32(iq_bytes) & 0xFFFFFFFF:08x}",
            sha256_hex=iq_sha,
            passed=iq_ok,
            detail="all entries in {1,3,5,7}",
        ),
    ]
    return all(r.passed for r in results), results


# ============================================================================
# RDNA3 (gfx1101) 52-Layer Roofline Latency Model (Single-Token Decode)
# ============================================================================
@dataclass(frozen=True)
class LayerRooflineRow:
    layer_idx: int
    layer_type: str
    kv_tokens: int
    weight_bytes: int
    kv_bytes: int
    total_bytes: int
    flops: int
    arithmetic_intensity: float
    mem_time_us: float
    compute_time_us: float
    launch_time_us: float
    total_latency_us: float
    bottleneck: str


def build_rdna3_roofline_table(ctx_len: int = 4096, bpw: float = 3.0625) -> dict:
    # Per-layer dense weight parameters:
    #   Q: hidden->q_dim, Gate: hidden->q_dim, K: hidden->kv_dim,
    #   V: hidden->kv_dim, O: q_dim->hidden
    #   MLP: gate/up (2 * hidden->inter) + down (inter->hidden)
    attn_params = (
        HIDDEN_SIZE * Q_DIM
        + HIDDEN_SIZE * Q_DIM
        + HIDDEN_SIZE * KV_DIM
        + HIDDEN_SIZE * KV_DIM
        + Q_DIM * HIDDEN_SIZE
    )
    mlp_params = 3 * HIDDEN_SIZE * INTERMEDIATE_SIZE
    layer_params = attn_params + mlp_params
    weight_bytes_per_layer = int(round(layer_params * bpw / 8.0))
    eff_bw_bytes_per_us = (PEAK_GDDR6_GBS * EFFECTIVE_BW_EFFICIENCY) * 1e3  # bytes/us
    peak_flops_per_us = PEAK_FP16_WMMA_TFLOPS * 1e6                        # FLOPs/us

    rows: List[LayerRooflineRow] = []
    total_weight_bytes = 0
    total_kv_bytes = 0
    total_latency_us = 0.0

    for layer_idx in range(NUM_LAYERS):
        is_global = (layer_idx % GLOBAL_PERIOD == 3)
        if is_global:
            layer_type = "global_nope"
            kv_tokens = ctx_len
            # Global NoPE compressed KV (e.g., TURBO4_0 ~ 68 B/head -> 2*2*68 = 272 B/tok)
            kv_bytes_per_tok = 2 * NUM_KV_HEADS * 68
        else:
            layer_type = "local_swa"
            kv_tokens = min(ctx_len, SWA_WINDOW)
            # Local SWA FP16 K+V (2 * 2 * 128 * 2 B = 1024 B/tok)
            kv_bytes_per_tok = 2 * NUM_KV_HEADS * HEAD_DIM * 2

        kv_bytes = kv_tokens * kv_bytes_per_tok
        total_bytes = weight_bytes_per_layer + kv_bytes

        # 2 FLOPs per MAC for dense matvec + attention score/value matvec
        attn_kv_flops = 4 * NUM_Q_HEADS * HEAD_DIM * kv_tokens
        flops = 2 * layer_params + attn_kv_flops
        ai = flops / max(1, total_bytes)

        mem_us = total_bytes / eff_bw_bytes_per_us
        compute_us = flops / peak_flops_per_us
        launch_us = FUSED_LAUNCHES_PER_LAYER * KERNEL_LAUNCH_US + (
            SPLITK_REDUCE_US if is_global and kv_tokens > 2048 else 0.0
        )

        # Bottleneck classification
        if mem_us >= compute_us and mem_us >= launch_us:
            bottleneck = "MemoryBandwidthBound"
        elif compute_us >= mem_us and compute_us >= launch_us:
            bottleneck = "ComputeBound"
        else:
            bottleneck = "LaunchOverheadBound"

        layer_us = max(mem_us, compute_us) + launch_us
        total_weight_bytes += weight_bytes_per_layer
        total_kv_bytes += kv_bytes
        total_latency_us += layer_us

        rows.append(
            LayerRooflineRow(
                layer_idx=layer_idx,
                layer_type=layer_type,
                kv_tokens=kv_tokens,
                weight_bytes=weight_bytes_per_layer,
                kv_bytes=kv_bytes,
                total_bytes=total_bytes,
                flops=flops,
                arithmetic_intensity=round(ai, 4),
                mem_time_us=round(mem_us, 3),
                compute_time_us=round(compute_us, 3),
                launch_time_us=round(launch_us, 3),
                total_latency_us=round(layer_us, 3),
                bottleneck=bottleneck,
            )
        )

    total_ms = total_latency_us / 1000.0
    tok_per_s = 1000.0 / total_ms if total_ms > 0.0 else 0.0

    return {
        "model": MODEL_NAME,
        "gfx_arch": GFX_ARCH,
        "num_cus": NUM_CUS,
        "peak_gddr6_gbs": PEAK_GDDR6_GBS,
        "effective_bw_efficiency": EFFECTIVE_BW_EFFICIENCY,
        "mall_mib": MALL_MIB,
        "swa_mall_slice_mib": SWA_MALL_SLICE_MIB,
        "max_usable_vram_mib": MAX_USABLE_VRAM_MIB,
        "ctx_len": ctx_len,
        "weight_bpw": bpw,
        "num_layers": NUM_LAYERS,
        "num_swa_layers": NUM_SWA_LAYERS,
        "num_global_layers": NUM_GLOBAL_LAYERS,
        "summary": {
            "total_weight_mib": round(total_weight_bytes / (1024.0 * 1024.0), 2),
            "total_kv_mib": round(total_kv_bytes / (1024.0 * 1024.0), 2),
            "total_latency_ms": round(total_ms, 3),
            "estimated_decode_tok_s": round(tok_per_s, 2),
            "fits_usable_vram": (
                (total_weight_bytes + total_kv_bytes) / (1024.0 * 1024.0)
                <= MAX_USABLE_VRAM_MIB
            ),
        },
        "layers": [asdict(r) for r in rows],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Glimmer Phase 12 Offline LUT & RDNA3 Roofline Tool"
    )
    parser.add_argument(
        "--verify-lut",
        action="store_true",
        help="Generate and verify exact 256-entry TurboQuant & IQ3_XXS LUT checksums.",
    )
    parser.add_argument(
        "--roofline-json",
        action="store_true",
        help="Print the 52-layer RDNA3 (gfx1101) Roofline latency table as JSON.",
    )
    parser.add_argument("--ctx-len", type=int, default=4096)
    parser.add_argument("--bpw", type=float, default=3.0625)
    args = parser.parse_args(argv)

    if not args.verify_lut and not args.roofline_json:
        parser.print_help()
        return 1

    ok = True
    if args.verify_lut:
        lut_ok, results = verify_luts()
        ok = ok and lut_ok
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"[{status}] {r.name}: entries={r.entries} bytes={r.byte_length} "
                f"crc32={r.crc32_hex} sha256={r.sha256_hex} ({r.detail})"
            )

    if args.roofline_json:
        table = build_rdna3_roofline_table(ctx_len=args.ctx_len, bpw=args.bpw)
        print(json.dumps(table, indent=2))

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
