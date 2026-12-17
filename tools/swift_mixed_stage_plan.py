#!/usr/bin/env python3
"""Read-only capacity gate for a future native Swift CUDA+HIP layer split."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys

SCHEMA = "strata.swift-mixed-stage.v1"
NUM_LAYERS, WIDTH, HC = 40, 2048, 4
PREFILL_ROW_B = WIDTH * HC * 4
# Verifier::handoff_floats: streams + pending output + inject.
VERIFY_ROW_B = (WIDTH * HC + WIDTH + HC) * 4
CAP_BYTES = (1 << 63) - 1  # Shared with a future signed C++ consumer.
MAX_INPUT_BYTES = 1 << 20
# Raw expert payload (not allocator charges): validated against the archived
# Swift header roster in docs/research/swift_deep_device_2026_12_14.
NATIVE_ROUTED_MIB = (242, 178, 206, 246, 242, 258, 274, 330, 262, 242,
                     262, 274, 230, 306, 242, 330, 330, 274, 274, 330,
                     330, 330, 258, 330, 330, 330, 246, 330, 246, 330,
                     330, 330, 330, 274, 306, 302, 330, 294, 330, 330)
LAYER_KEYS = "dense_bytes expert_bytes kv_bytes state_bytes"
GPU_KEYS = ("backend runtime_ordinal pci_bdf arch total_vram_bytes free_vram_bytes "
            "cap_vram_bytes reserve_vram_bytes fixed_vram_bytes pinned_budget_bytes")


class InvalidPlan(ValueError):
    """Malformed or internally inconsistent planning input."""


def _obj(value: object, fields: str, where: str) -> dict:
    expected = set(fields.split())
    if type(value) is not dict or set(value) != expected:
        raise InvalidPlan(f"{where}: requires exactly {', '.join(sorted(expected))}")
    return value


def _integer(value: object, where: str, lo: int = 0, hi: int = CAP_BYTES) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise InvalidPlan(f"{where}: expected an integer from {lo} to {hi}")
    return value


def _checked_sum(values, where: str) -> int:
    n = sum(values)
    if not 0 <= n <= CAP_BYTES:
        raise InvalidPlan(f"{where}: exceeds signed 64-bit byte accounting")
    return n


def _aligned(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _gpu(x: object, name: str) -> dict:
    d = _obj(x, GPU_KEYS, name)
    for key in GPU_KEYS.split():
        if key.endswith("_bytes"):
            _integer(d[key], f"{name}.{key}", int(key in ("total_vram_bytes", "fixed_vram_bytes")))
    _integer(d["runtime_ordinal"], f"{name}.runtime_ordinal", 0, 1023)
    archs = {"cuda": "sm_86", "hip": "gfx1101"}
    if not isinstance(d["backend"], str) or archs.get(d["backend"]) != d["arch"]:
        raise InvalidPlan(f"{name}: expected cuda/sm_86 or hip/gfx1101")
    if not isinstance(d["pci_bdf"], str) or not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[01][0-9a-fA-F]\.[0-7]", d["pci_bdf"]):
        raise InvalidPlan(f"{name}.pci_bdf: required physical PCI domain:bus:device.function")
    if not d["free_vram_bytes"] <= d["total_vram_bytes"] or not d["cap_vram_bytes"] <= d["total_vram_bytes"]:
        raise InvalidPlan(f"{name}: free VRAM and cap cannot exceed physical VRAM")
    # Cap is a card-wide occupancy limit, not another pool of memory.
    occupied = d["total_vram_bytes"] - d["free_vram_bytes"]
    cap_room = min(d["free_vram_bytes"], max(0, d["cap_vram_bytes"] - occupied))
    return {**d, "pci_bdf": d["pci_bdf"].lower(), "occupied_vram_bytes": occupied,
            "bounded_vram_bytes": max(0, cap_room - d["reserve_vram_bytes"])}


def _handoff(x: object) -> dict:
    tr = _obj(x, "kind prefill_rows verify_rows prefill_slots verify_slots", "transport")
    kind = tr["kind"]
    if kind not in ("host_staged", "shared_memfd_serial"):
        raise InvalidPlan("transport.kind: expected shared_memfd_serial or host_staged; mixed-runtime P2P is not assumed")
    pf = _integer(tr["prefill_rows"], "transport.prefill_rows", 1, 32768)
    vf = _integer(tr["verify_rows"], "transport.verify_rows", 1, 8)
    np = _integer(tr["prefill_slots"], "transport.prefill_slots", 1, 8)
    nv = _integer(tr["verify_slots"], "transport.verify_slots", 1, 8)
    pinned_one = np*_aligned(pf*PREFILL_ROW_B, 4096) + nv*_aligned(vf*VERIFY_ROW_B, 4096)
    if kind == "shared_memfd_serial":
        if np != 2 or nv != 2:
            raise InvalidPlan("shared_memfd_serial: the native seam layout reserves two prompt and two verify slots")
        # A ready-word page per verify slot. One physical mapping; each
        # worker registers all of it. No device staging beyond the native
        # per-role scratch already charged through fixed_vram_bytes.
        pinned_one += nv * 4096
        host_physical, device_one = pinned_one, 0
    else:
        # Independent pinned bounce slabs when no mapping is shared.
        host_physical = 2*pinned_one
        device_one = np*_aligned(pf*PREFILL_ROW_B, 256) + nv*_aligned(vf*VERIFY_ROW_B, 256)
    return {**tr, "prefill_bytes_per_row": PREFILL_ROW_B, "verify_bytes_per_row": VERIFY_ROW_B,
            "host_pinned_bytes_per_worker": pinned_one, "host_physical_pinned_bytes": host_physical,
            "vram_bytes_per_worker": device_one, "peer_access": False}


def _layer_prefix(x: object) -> dict[str, list[int]]:
    if type(x) is not list or len(x) != NUM_LAYERS:
        raise InvalidPlan(f"layers: expected {NUM_LAYERS} ordered Swift layers")
    totals = {"cuda": [0], "hip": [0]}
    for idx, layer in enumerate(x):
        l = _obj(layer, "index cuda hip", f"layers[{idx}]")
        if _integer(l["index"], f"layers[{idx}].index", 0, NUM_LAYERS-1) != idx:
            raise InvalidPlan(f"layers[{idx}].index: layers must appear once in model order")
        qsa = idx % 4 == 3
        for backend, p in totals.items():
            where = f"layers[{idx}].{backend}"
            charges = _obj(l[backend], LAYER_KEYS, where)
            minimum = dict(dense_bytes=1, expert_bytes=NATIVE_ROUTED_MIB[idx] << 20,
                           kv_bytes=int(qsa), state_bytes=int(not qsa))
            for k, lo in minimum.items():
                _integer(charges[k], f"{where}.{k}", lo)
            p.append(_checked_sum([p[-1], *charges.values()], where))
    return totals


def plan(raw: object) -> dict:
    """Return immutable capacity-only advice, never start a GPU worker."""
    req = _obj(raw, "schema model_sha256 session_sha256 max_context transport host prefix suffix layers cut_layer", "input")
    if req["schema"] != SCHEMA:
        raise InvalidPlan(f"schema: expected {SCHEMA!r}")
    for key in ("model_sha256", "session_sha256"):
        value = req[key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) or value == "0"*64:
            raise InvalidPlan(f"{key}: expected a nonzero lowercase SHA-256 receipt")
    max_ctx = _integer(req["max_context"], "max_context", 1, 1048576)
    cut = req["cut_layer"]
    if cut is not None:
        _integer(cut, "cut_layer", 2, NUM_LAYERS-1)
    a, b = (_gpu(req[k], k) for k in ("prefix", "suffix"))
    if a["backend"] == b["backend"] or a["pci_bdf"] == b["pci_bdf"]:
        raise InvalidPlan("prefix and suffix must name distinct physical cards and independent CUDA/HIP runtimes")
    tr = _handoff(req["transport"])
    if tr["prefill_rows"] > max_ctx or tr["verify_rows"] > max_ctx:
        raise InvalidPlan("a hand-off cannot hold more rows than max_context")
    host = _obj(req["host"], "available_bytes reserve_bytes unassigned_pinned_bytes", "host")
    for k, v in host.items():
        _integer(v, f"host.{k}")
    one_pin = tr["host_pinned_bytes_per_worker"]
    host_pin_total = tr["host_physical_pinned_bytes"]
    host_need = _checked_sum([host["unassigned_pinned_bytes"], host_pin_total], "host pinned sum")
    host_limit = max(0, host["available_bytes"] - host["reserve_bytes"])
    reasons = []
    if host_need > host_limit:
        reasons.append(f"pinned host transport and reservations need {host_need} bytes, only {host_limit} available")
    for d in (a, b):
        if one_pin > d["pinned_budget_bytes"]:
            reasons.append(f"{d['backend']} pinned budget is {d['pinned_budget_bytes']} bytes, worker requires {one_pin}")
    sums = _layer_prefix(req["layers"])
    by_a, by_b = sums[a["backend"]], sums[b["backend"]]
    io = tr["vram_bytes_per_worker"]

    def stage(d, lo, hi, subtotal) -> dict:
        need = _checked_sum([d["fixed_vram_bytes"], subtotal, io], f"{d['backend']} stage bytes")
        return {**d, "layers": [lo, hi], "layer_vram_bytes": subtotal, "transport_vram_bytes": io,
                "required_vram_bytes": need, "remaining_vram_bytes": max(0, d["bounded_vram_bytes"]-need),
                "deficit_vram_bytes": max(0, need-d["bounded_vram_bytes"])}

    def consider(k):
        x, y = stage(a, 0, k, by_a[k]), stage(b, k, NUM_LAYERS, by_b[-1]-by_b[k])
        deficit = max(x["deficit_vram_bytes"], y["deficit_vram_bytes"])
        ratio = max(Fraction(s["required_vram_bytes"], max(1, s["bounded_vram_bytes"])) for s in (x,y))
        # Full-fit before overflow, then balance pressure (not speed).
        return (deficit, ratio, k), [x,y]

    score, chosen = min((consider(k) for k in ([cut] if cut is not None else range(2, NUM_LAYERS))),
                        key=lambda c: c[0])
    deficit, _, k = score
    if deficit:
        reasons.append(f"no eligible contiguous cut fits both device budgets; best exceeds at least one by {deficit} bytes")
    receipt = hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    result = dict(schema=SCHEMA, status="no_fit" if reasons else "capacity_fit", native_mixed_execution=False,
                  model_sha256=req["model_sha256"], session_sha256=req["session_sha256"], max_context=max_ctx,
                  planning_input_sha256=receipt, transport=tr,
                  host={**host, "transport_pinned_bytes": host_pin_total,
                        "required_pinned_bytes": host_need, "bounded_bytes": host_limit})
    if reasons:
        return {**result, "reasons": reasons, "best_rejected": {"cut_layer": k, "stages": chosen}}
    return {**result, "cut_layer": k, "stages": chosen}


def _unique_fields(pairs):
    d = {}
    for key, value in pairs:
        if key in d:
            raise InvalidPlan(f"duplicate JSON key: {key}")
        d[key] = value
    return d


def _reject_nonfinite(value: str):
    raise InvalidPlan(f"non-finite JSON number: {value}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="audited stage-accounting JSON; read only")
    opts = parser.parse_args(argv)
    try:
        if not opts.input.is_file():
            raise InvalidPlan(f"not a regular file: {opts.input}")
        with opts.input.open("rb") as source:
            raw = source.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise InvalidPlan("input exceeds the 1 MiB planning manifest limit")
        result = plan(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_fields,
                                 parse_constant=_reject_nonfinite))
    except (OSError, ValueError, RecursionError) as ex:
        print(json.dumps({"schema": SCHEMA, "status": "invalid_input", "error": str(ex),
                          "native_mixed_execution": False}, ensure_ascii=True, allow_nan=False))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    return 0 if result["status"] == "capacity_fit" else 3


if __name__ == "__main__":
    sys.exit(main())
