#!/usr/bin/env python3
"""Build and validate a fixed per-layer Swift expert-cache profile offline."""

import argparse
import csv
import hashlib
import json
import os
import re
import stat
import struct
from math import lcm
from pathlib import Path

import make_profile

LAYERS, EXPERTS, TOP = 40, 256, 8
RECORD = struct.Struct("<10i32x")   # ignore weights; batched routes may write zeros
PAIRS = LAYERS * EXPERTS
SPLITS = ("train", "holdout")


def stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def read_trace(path, *, count_hits=True, ordered_t1=False):
    counts = [0] * PAIRS if count_hits else []
    rows = [0] * LAYERS
    digest = hashlib.sha256()
    next_layer = 0
    with path.open("rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_size % RECORD.size:
            raise ValueError(f"{path}: empty, partial, or non-regular routing trace")
        for block in iter(lambda: f.read(RECORD.size * 8192), b""):
            if len(block) % RECORD.size:
                raise ValueError(f"{path}: partial routing record")
            digest.update(block)
            for record in RECORD.iter_unpack(block):
                layer, top = record[0], record[1]
                ids = record[2:]
                if not 0 <= layer < LAYERS or top != TOP or len(set(ids)) != TOP or min(ids) < 0 or max(ids) >= EXPERTS:
                    raise ValueError(f"{path}: invalid Swift layer, top-K, or expert ID")
                if ordered_t1:
                    if layer != next_layer:
                        raise ValueError(f"{path}: invalid T1 layer order")
                    next_layer = layer + 1 if layer + 1 < LAYERS else 0
                rows[layer] += 1
                if count_hits:
                    base = layer * EXPERTS
                    for expert in ids:
                        counts[base + expert] += 1
        if stamp(info) != stamp(os.fstat(f.fileno())) or stamp(info) != stamp(path.stat()):
            raise ValueError(f"{path}: trace changed during analysis")
    if not rows[0] or any(count != rows[0] for count in rows):
        raise ValueError(f"{path}: uneven layer coverage; capture a complete non-speculative trace")
    return counts, dict(file=path.name, sha256=digest.hexdigest(), rows_per_layer=rows[0])


def read_baseline(path):
    size = 24 + 8 * PAIRS
    bad = "baseline must be a full 40×256 native STRP v1 ranking"
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise ValueError(bad)
    with path.open("rb") as f:
        if stamp(info) != stamp(os.fstat(f.fileno())):
            raise ValueError("baseline changed before reading")
        blob = f.read(size + 1)
        if stamp(info) != stamp(path.stat()) or stamp(info) != stamp(os.fstat(f.fileno())):
            raise ValueError("baseline changed during reading")
    if len(blob) != size or struct.unpack_from("<4s5I", blob) != (b"STRP", 1, LAYERS, EXPERTS, PAIRS, PAIRS):
        raise ValueError(bad)
    pairs = list(struct.iter_unpack("<HH", blob[24:24 + 4 * PAIRS]))
    inverse = struct.unpack_from(f"<{PAIRS}i", blob, 24 + 4 * PAIRS)
    for rank, (layer, expert) in enumerate(pairs):
        if layer >= LAYERS or expert >= EXPERTS or inverse[layer * EXPERTS + expert] != rank:
            raise ValueError("baseline STRP contains an invalid or duplicate pair")
    return pairs, hashlib.sha256(blob).hexdigest()


def rank_training(baseline, train):
    # A domain's total contribution per layer is exactly one. The longer
    # code corpus cannot drown out Japanese. Held-out data never enters here.
    grouped = [[] for _ in range(LAYERS)]
    for layer, expert in baseline:
        grouped[layer].append(expert)
    totals = [sum(counts) // LAYERS for counts in train]
    scale = lcm(*totals)
    weighted = list(zip(train, (scale // n for n in totals), strict=True))
    for layer, experts in enumerate(grouped):
        start = layer * EXPERTS
        experts.sort(key=lambda e: -sum(c[start + e] * w for c, w in weighted))
    # Interleave ranks so the profile is also useful to inspect by threshold.
    return [(layer, grouped[layer][rank]) for rank in range(EXPERTS) for layer in range(LAYERS)]


def coverage_tables(orders, counts, budgets, layer_bytes=None):
    if not budgets:
        return []
    total = sum(counts)
    result = [{} for _ in budgets]
    all_miss_bytes = (sum(sum(counts[i:i + EXPERTS]) * size
                          for i, size in zip(range(0, PAIRS, EXPERTS), layer_bytes, strict=True))
                      if layer_bytes is not None else None)
    for key, pairs in orders.items():
        by_layer = [[] for _ in range(LAYERS)]
        limit = budgets[-1]
        for layer, expert in pairs:
            if len(by_layer[layer]) < limit:
                by_layer[layer].append(counts[layer * EXPERTS + expert])
        covered, covered_bytes, prev = 0, 0, 0
        for k, result_k in zip(budgets, result, strict=True):
            for layer, row in enumerate(by_layer):
                added = sum(row[prev:k])
                covered += added
                if layer_bytes is not None:
                    covered_bytes += added * layer_bytes[layer]
            result_k[key] = dict(covered=covered, total=total, rate=covered / total)
            if all_miss_bytes is not None:
                result_k[key]["logical_miss_weight_bytes"] = all_miss_bytes - covered_bytes
            prev = k
    return result


def analyze(baseline_path, domains, budgets, layer_bytes=None):
    if not domains or not budgets or sorted(set(budgets)) != list(budgets) or not 1 <= budgets[0] <= budgets[-1] <= EXPERTS:
        raise ValueError("provide domains and unique ascending budgets from 1 to 256")
    if layer_bytes is not None and (len(layer_bytes) != LAYERS or
                                    any(type(x) is not int or x <= 0 for x in layer_bytes)):
        raise ValueError("expected 40 positive per-layer expert byte sizes")
    baseline, base_sha = read_baseline(baseline_path)
    data, receipts, seen = {}, {}, set()
    for domain, paths in sorted(domains.items()):
        if set(paths) != set(SPLITS) or any(not paths[split] for split in SPLITS):
            raise ValueError(f"{domain}: require both train and independent holdout files")
        counts, receipts[domain] = {}, {}
        for split in SPLITS:
            merged = [0] * PAIRS
            receipts[domain][split] = []
            for path in paths[split]:
                batch, receipt = read_trace(path)
                if receipt["sha256"] in seen:
                    raise ValueError(f"{path}: duplicate routing data across manifest entries")
                seen.add(receipt["sha256"])
                receipts[domain][split].append(receipt)
                for i, value in enumerate(batch):
                    merged[i] += value
            counts[split] = merged
        data[domain] = counts
    ranked = rank_training(baseline, [v["train"] for v in data.values()])
    orders = {"baseline": baseline, "candidate": ranked}
    tables = {domain: coverage_tables(orders, counts["holdout"], budgets, layer_bytes) for domain, counts in data.items()}
    report = {}
    for i, k in enumerate(budgets):
        heldout = {domain: values[i] for domain, values in tables.items()}
        delta = {d: v["candidate"]["rate"] - v["baseline"]["rate"] for d, v in heldout.items()}
        report[str(k)] = dict(total_slots=k * LAYERS, holdout=heldout,
                              delta_pp={d: round(100 * n, 8) for d, n in delta.items()},
                              mean_domain_delta_pp=round(100 * sum(delta.values()) / len(delta), 8),
                              worst_domain_delta_pp=round(100 * min(delta.values()), 8),
                              holdout_no_domain_regression=all(
                                  v["candidate"]["covered"] >= v["baseline"]["covered"] for v in heldout.values()))
    train_zero = sum(not any(v["train"][i] for v in data.values()) for i in range(PAIRS))
    return dict(schema=1, baseline_sha256=base_sha, capture=receipts, budgets=report,
                training_zero_hit_pairs=train_zero, layer_expert_bytes=layer_bytes, policy="equal-domain training; uniform slots per layer",
                evidence="offline routed-entry coverage; not speed or quality measurements"), ranked, data


def unique_keys(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError(f"duplicate manifest member: {k}")
        d[k] = v
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--slots", type=int, nargs="+", default=[32, 64, 128, 192, 256],
                   help="strictly increasing slots per layer")
    p.add_argument("--layer-bytes", help="40 comma-separated measured bytes per expert in each layer; optional")
    p.add_argument("--out", required=True, type=Path, help="must not exist")
    a = p.parse_args(argv)
    try:
        m = json.loads(a.manifest.read_text(), object_pairs_hook=unique_keys)
        model = m["model_sha256"]
        if not isinstance(model, str) or not re.fullmatch(r"[0-9a-f]{64}", model):
            raise ValueError("model_sha256 must identify the native GGUF (64 lowercase hex characters)")
        domains = {}
        for domain, splits in m["domains"].items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", domain) or set(splits) != set(SPLITS):
                raise ValueError("each alphanumeric domain label needs train and holdout")
            if any(not isinstance(paths, list) for paths in splits.values()):
                raise ValueError("trace sets must be lists of paths")
            domains[domain] = {k: [a.manifest.parent / path for path in paths] for k, paths in splits.items()}
        sizes = [int(n) for n in a.layer_bytes.split(",")] if a.layer_bytes else None
        report, ranked, counts = analyze(a.baseline, domains, a.slots, sizes)
        a.out.mkdir()  # never clobber a deployed or previous candidate
        filename = a.out / "candidate.strp"
        make_profile.write_profile(filename, ranked, n_expert=EXPERTS, n_layer=LAYERS)
        report["candidate_sha256"] = hashlib.sha256(filename.read_bytes()).hexdigest()
        report["model_sha256_declared"] = model
        with (a.out / "expert_counts.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["domain", "layer", "expert", "train_hits", "holdout_hits", "rank_in_layer"])
            for domain, subsets in counts.items():
                for r, (layer, expert) in enumerate(ranked):
                    i = layer * EXPERTS + expert
                    writer.writerow([domain, layer, expert, subsets["train"][i], subsets["holdout"][i],
                                     r // LAYERS + 1])
        (a.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
