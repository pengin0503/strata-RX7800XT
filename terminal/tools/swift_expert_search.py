#!/usr/bin/env python3
"""Compare fixed Swift expert-cache placements without selecting on holdout traces."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import os
import stat
import struct
import re
from pathlib import Path
from statistics import median
from math import fsum

import make_profile
import swift_expert_placement as placement

BUDGETS = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240)
POLICIES = ("equal-domain", "pooled", "equal-trace", "repeat-support", "median-domain")
EXPERTS, LAYERS, PAIRS = placement.EXPERTS, placement.LAYERS, placement.PAIRS


@dataclass
class Sample:
    counts: list[int]
    visits: int
    receipt: dict


def model_digest(path):
    if not path.is_file():
        raise ValueError("model hash input must be a regular file")
    d = hashlib.sha256()
    with path.open("rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError("model hash input must be a non-empty regular file")
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
        if placement.stamp(info) != placement.stamp(path.stat()):
            raise ValueError("model file changed during hashing")
    return d.hexdigest()


def prompt_digest(path):
    # Normalize the actual token IDs, not textual spelling or whitespace.
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"{path}: token ID file must be regular and within 16 MiB")
    with path.open("rb") as f:
        raw = f.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError(f"{path}: token ID file exceeds 16 MiB")
    words = re.split(rb"[\s,]+", raw.strip(b" ,\t\r\n"))
    if not 1 <= len(words) <= 1048576:
        raise ValueError(f"{path}: invalid Swift token count")
    out = hashlib.sha256()
    block = bytearray()
    for word in words:
        if not re.fullmatch(rb"[0-9]{1,6}", word) or int(word) >= 248320:
            raise ValueError(f"{path}: invalid Swift token ID")
        block.extend(struct.pack("<I", int(word)))
        if len(block) == 32768:
            out.update(block)
            block.clear()
    out.update(block)
    return out.hexdigest()


def read_manifest(path):
    m = json.loads(path.read_text(), object_pairs_hook=placement.unique_keys)
    model = m["model_sha256"]
    if not isinstance(model, str) or not re.fullmatch(r"[0-9a-f]{64}", model):
        raise ValueError("model_sha256 must be the 64-digit native GGUF digest")
    domains = {}
    seen_trace, seen_prompt = set(), set()
    for name, splits in sorted(m["domains"].items()):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", name) or set(splits) != set(placement.SPLITS):
            raise ValueError("each named domain needs train and holdout")
        if not isinstance(splits["train"], list) or len(splits["train"]) < 2:
            raise ValueError(f"{name}: search needs at least two training traces")
        if not isinstance(splits["holdout"], list) or not splits["holdout"]:
            raise ValueError(f"{name}: search needs independent holdout traces")
        domains[name] = {}
        for split, inputs in sorted(splits.items()):
            samples = []
            for entry in inputs:
                detail = entry if isinstance(entry, dict) else {"path": entry}
                if set(detail) - {"path", "prompt_ids", "prompt_ids_sha256", "rows_per_layer"}:
                    raise ValueError("invalid trace manifest field")
                counts, receipt = placement.read_trace(path.parent / detail["path"])
                digest = receipt["sha256"]
                if digest in seen_trace:
                    raise ValueError("duplicate trace bytes across manifest entries")
                seen_trace.add(digest)
                if "rows_per_layer" in detail:
                    expected = detail["rows_per_layer"]
                    if type(expected) is not int or expected != receipt["rows_per_layer"]:
                        raise ValueError("trace rows_per_layer does not match the capture")
                has_prompt = "prompt_ids" in detail
                if has_prompt or "prompt_ids_sha256" in detail:
                    declared = detail.get("prompt_ids_sha256")
                    prompt = prompt_digest(path.parent / detail["prompt_ids"]) if has_prompt else declared
                    if "prompt_ids_sha256" in detail and declared != prompt:
                        raise ValueError("declared prompt hash does not match its normalized IDs")
                    if not isinstance(prompt, str) or not re.fullmatch(r"[0-9a-f]{64}", prompt) or prompt in seen_prompt:
                        raise ValueError("invalid or duplicate prompt_ids_sha256")
                    seen_prompt.add(prompt)
                    receipt.update(prompt_ids_sha256=prompt, prompt_hash_verified=has_prompt)
                samples.append(Sample(counts, receipt["rows_per_layer"] * placement.TOP, receipt))
            domains[name][split] = sorted(samples, key=lambda s: s.receipt.get("prompt_ids_sha256", s.receipt["sha256"]))
    if not domains:
        raise ValueError("at least one domain is required")
    return model, domains


def merged(samples):
    return [sum(values) for values in zip(*(s.counts for s in samples), strict=True)]


def ordered(pairs):
    out = [[] for _ in range(LAYERS)]
    for layer, expert in pairs:
        out[layer].append(layer * EXPERTS + expert)
    return out


def ranks(baseline, training, *, policies=POLICIES):
    traces = list(training.values())
    needs_domain = any(p in ("equal-domain", "pooled", "repeat-support", "median-domain") for p in policies)
    domain_counts = [merged(t) for t in traces] if needs_domain else []
    domain_visits = [sum(s.visits for s in t) for t in traces] if needs_domain else []
    scores = {p: [] for p in policies}
    needs_normalized = any(p in scores for p in ("equal-domain", "repeat-support", "median-domain"))
    for i in range(PAIRS):
        if needs_normalized:
            normalized = [d[i] / n for d, n in zip(domain_counts, domain_visits, strict=True)]
            eq = fsum(normalized)
        if "equal-domain" in scores:
            scores["equal-domain"].append(eq)
        if "pooled" in scores:
            scores["pooled"].append(sum(d[i] for d in domain_counts))
        if "equal-trace" in scores:
            scores["equal-trace"].append(
                fsum(fsum(s.counts[i] / s.visits for s in t) / len(t) for t in traces))
        if "repeat-support" in scores:
            scores["repeat-support"].append(
                (fsum(sum(s.counts[i] > 0 for s in t) / len(t) for t in traces), eq))
        if "median-domain" in scores:
            scores["median-domain"].append((median(normalized), eq))
    return {p: [sorted(layer, key=score.__getitem__, reverse=True) for layer in baseline]
            for p, score in scores.items()}


def curves(rank, counts, budgets):
    result = [0] * len(budgets)
    for layer in rank:
        prev = value = 0
        for i, k in enumerate(budgets):
            value += sum(counts[e] for e in layer[prev:k])
            result[i] += value
            prev = k
    return result


def summary(baseline, candidate, total):
    return {d: dict(baseline_hits=b, candidate_hits=candidate[d], visits=total[d], gain_visits=candidate[d] - b,
                    delta_pp=round(100 * (candidate[d] - b) / total[d], 8))
            for d, b in baseline.items()}


def delta_score(rows):
    ds = [Fraction(v["gain_visits"], v["visits"]) for v in rows.values()]
    return min(ds), sum(ds) / len(ds)


def search(baseline, domains, chosen_budget):
    budgets = sorted(set(BUDGETS) | {chosen_budget})
    n_folds = min(5, min(len(v["train"]) for v in domains.values()))
    base = ordered(baseline)
    total = dict.fromkeys(domains, 0)
    base_hits = {d: [0] * len(budgets) for d in domains}
    hits = {p: {d: [0] * len(budgets) for d in domains} for p in POLICIES}
    fingerprints = {p: [hashlib.sha256() for _ in budgets] for p in POLICIES}
    for fold in range(n_folds):
        train, validation = {}, {}
        for d, traces in domains.items():
            train[d] = [s for i, s in enumerate(traces["train"]) if i % n_folds != fold]
            validation[d] = merged([s for i, s in enumerate(traces["train"]) if i % n_folds == fold])
        rank = ranks(base, train)
        # Different scoring rules often produce the exact same ranking.
        # Keep separate receipts, but compute each identical trace replay
        # and each vector of per-budget fingerprints only once per fold.
        groups = {}
        for p, layers in rank.items():
            key = tuple(map(tuple, layers))
            groups.setdefault(key, []).append(p)
        for layers, names in groups.items():
            for i, k in enumerate(budgets):
                selected = bytes(e % EXPERTS for layer in layers for e in sorted(layer[:k]))
                for p in names:
                    fingerprints[p][i].update(selected)
        for d, counts in validation.items():
            total[d] += sum(counts)
            for i, v in enumerate(curves(base, counts, budgets)):
                base_hits[d][i] += v
            for layers, names in groups.items():
                values = curves(layers, counts, budgets)
                for p in names:
                    for i, v in enumerate(values):
                        hits[p][d][i] += v
    dev, chosen, best = [], None, None
    for i, k in enumerate(budgets):
        for p in POLICIES:
            by_domain = summary({d: v[i] for d, v in base_hits.items()},
                                {d: v[i] for d, v in hits[p].items()}, total)
            score = delta_score(by_domain)
            row = dict(policy=p, slots_per_layer=k, domains=by_domain, worst_delta_pp=round(float(100 * score[0]), 8),
                       mean_delta_pp=round(float(100 * score[1]), 8), placement_sha256=fingerprints[p][i].hexdigest())
            dev.append(row)
            if k == chosen_budget and score[0] >= 0 and score[1] > 0 and (best is None or score > best):
                chosen, best = row, score
    report = dict(schema=1, development=dev, folds=n_folds, selection=chosen,
                  unique_development_placements=len({r["placement_sha256"] for r in dev}),
                  candidate_sha256=None, holdout=None, evidence="offline routed-entry coverage only")
    if chosen is None:
        return report, None
    # Only the predetermined budget and winning development policy see
    # holdout. A failed holdout never promotes a runner-up.
    policy = chosen["policy"]
    final = ranks(base, {d: v["train"] for d, v in domains.items()}, policies=(policy,))[policy]
    validation = {d: merged(v["holdout"]) for d, v in domains.items()}
    report["holdout"] = summary({d: curves(base, v, [chosen_budget])[0] for d, v in validation.items()},
                                {d: curves(final, v, [chosen_budget])[0] for d, v in validation.items()},
                                {d: sum(v) for d, v in validation.items()})
    worst, mean = delta_score(report["holdout"])
    if worst < 0 or mean <= 0:
        return report, None
    return report, [(l, final[l][k] % EXPERTS) for k in range(EXPERTS) for l in range(LAYERS)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--budget", type=int, required=True, help="preselected deployment slots PER layer")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--check-model", type=Path, help="hash the supplied native GGUF and require manifest match")
    a = p.parse_args(argv)
    try:
        if not 1 <= a.budget <= EXPERTS:
            raise ValueError("budget must be between 1 and 256 per layer")
        baseline, base_sha = placement.read_baseline(a.baseline)
        model, domains = read_manifest(a.manifest)
        if a.check_model and model_digest(a.check_model) != model:
            raise ValueError("model digest does not match the manifest")
        report, result = search(baseline, domains, a.budget)
        report.update(baseline_sha256=base_sha, model_sha256_declared=model, preselected_budget=a.budget,
                      model_hash_verified=a.check_model is not None,
                      capture={d: {k: [s.receipt for s in ss] for k, ss in v.items()} for d, v in domains.items()})
        a.out.mkdir()
        if result is not None:
            candidate = a.out / "candidate.strp"
            make_profile.write_profile(candidate, result, n_expert=EXPERTS, n_layer=LAYERS)
            report["candidate_sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
        (a.out / "search.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
