"""Recompute matched rates and validate complete reports without a GPU."""
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def load(name):
    return json.loads((folder / f"{name}.json").read_text())


def require(ok, what):
    if not ok:
        raise ValueError(what)


def aggregate(rows, runs):
    def total(key):
        return sum(r[key] for r in rows)
    prefill, decode = total("prefill_ms"), total("decode_ms")
    rounds = sum(r["rounds"] if "rounds" in r else round(r["decode_tok"] / r["avg_accept"])
                 for r in rows)
    return dict(prefill_tok_s=round(total("prefill_tok") * 1000 / prefill, 3),
                decode_tok_s=round(total("decode_tok") * 1000 / decode, 3),
                decode_tokens=total("decode_tok") / runs, rounds=rounds / runs,
                stage_ms=round((prefill + decode) / runs, 3))


peak = 0
outputs = {}
summary = {}


def observe(r):
    global peak
    if "peak_vram_mib" in r:
        mem = r["peak_vram_mib"]
        require(not r["swap_delta"], "swap")
    else:
        mem = r["vram_bytes"] / 2**20
        require(not r["pswpin_delta"] and not r["pswpout_delta"], "swap")
    require(0 < mem <= 15872, "VRAM")
    peak = max(peak, mem)


def check_output(name, r):
    require(outputs.setdefault(name, r["output_sha256"]) == r["output_sha256"], name)


hashes = []
for key in ("remote", "merged"):
    reports = [load(key), load(key + "-repeat")]
    require(reports[0]["hashes"] == reports[1]["hashes"], "different binaries")
    hashes.append(reports[0]["hashes"])
    for r in reports:
        require(r["gates"]["needle_ok"] and not r["baseline_hash_mismatches"], key)
        for suite, count in (("fixed", 4), ("chat", 6), ("needle", 3), ("wrap", 1)):
            require(len(r[suite]) == count, suite)
            for row in r[suite]:
                observe(row)
                check_output(row["id"], row)
                if suite == "needle":
                    require(row["needle_ok"], "Needle")
    for suite in ("fixed", "chat"):
        summary.setdefault(suite, {})[key] = aggregate([row for r in reports for row in r[suite]], 2)
require(len(outputs) == 14, "unified prompts")
for model in ("model", "draft_model"):
    require(hashes[0][model] == hashes[1][model], model)

for name, files, count in (("fresh", ["merged-held", "merged-reverse"], 6),
                           ("practical", ["merged-practical"], 8)):
    reports = [load(f) for f in files]
    for report in reports:
        require(report["swap_ok"] and report["screen"] and len(report["pairs"]) == count, name)
        require(report["pairs"].keys() == reports[0]["pairs"].keys(), name)
        for h, side in zip(hashes, report["hashes"], strict=True):
            require(side == {"runner": h["binary"], **h["hsaco"]}, "snapshot mismatch")
        for case, pair in report["pairs"].items():
            for side in ("ref", "test"):
                observe(pair[side])
                check_output(case, pair[side])
            require(pair["same"] and pair["ref"]["finish"] == pair["test"]["finish"], case)
    summary[name] = {k: aggregate([r[s] for d in reports for r in d["pairs"].values()], len(files))
                     for k, s in (("remote", "ref"), ("merged", "test"))}

probes = load("order-kl")
require(not probes["screen"] and probes["swap_ok"] and len(probes["pairs"]) == 11, "logit probe")
for key in ("base", "root", "upstream"):
    for case, variants in probes["pairs"].items():
        r = variants[key]
        require(case in outputs and 0 < r["rows"] == r["argmax"], case)
        require(not r["forced"] and r["ids_sha256"] == variants["root"]["ids_sha256"], case)
        if key == "root":
            require(r["exact"] == r["rows"] and r["rounds"][0] + 1 == r["rows"], case)
        # The owner selected the original revision and the common root-only
        # verifier as gates. Always report the concurrent revision separately.
        if key != "upstream":
            require(0 <= r["max_kl"] <= 0.006, case)
        check_output(case, r)
    summary[key] = {field: sum(p[key][field] for p in probes["pairs"].values())
                    for field in ("rows", "exact", "argmax")}
    summary[key]["max_kl"] = max(p[key]["max_kl"] for p in probes["pairs"].values())
smoke = load("smoke")
require(len(smoke) == 9, "short chat")
for case, r in smoke.items():
    require(r["same"] and r["test"]["sha"] == outputs["c0"], case)
    observe(r["ref"])
    observe(r["test"])
tiles = load("tiles")
for case in ("ja", "quote"):
    for width in (202048, 49152, 1024):
        r = tiles[f"{case}/{width}"]
        observe(r)
        require(r["exact_logits"] == 15 * width and r["winners"] == 240, case)
require(any(v["tail"] for k, v in tiles.items() if k.endswith("/49152")), "no mapped winner")
summary["peak_mib"] = round(peak, 3)
print(json.dumps(summary, indent=2))
