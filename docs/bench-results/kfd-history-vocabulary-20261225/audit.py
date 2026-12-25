"""Check a common verifier against root-only decoding and both source revisions."""
import argparse
import json
from pathlib import Path
import runpy

api = runpy.run_path(str(Path(__file__).with_name("compare.py")))
ap = argparse.ArgumentParser(description=__doc__)
for key in ("base", "upstream", "root", "candidate", "out"):
    ap.add_argument(key, type=Path)
ap.add_argument("cases", nargs="+", choices=api["tasks"])
a = ap.parse_args()
sides = ("root", "base", "upstream")
report = {"hashes": {key: api["check"].hashes(getattr(a, key)) for key in (*sides, "candidate")},
          "screen": False, "pairs": {}}
start = api["bench"].read_pswp()
ok = True
for case in a.cases:
    target = api["probe"](a.candidate, case)
    results = {}
    for key in sides:
        other = api["probe"](getattr(a, key), case)
        if key == "root" and other[2] != len(other[1]) - 1:
            raise ValueError("expected one prediction per round after prefill")
        results[key] = api["compare"](other, target)
        if key != "upstream" and results[key]["max_kl"] > 0.006:
            ok = False
    print(case, {k: (r["rows"], r["exact"], r["max_kl"]) for k, r in results.items()}, flush=True)
    report["pairs"][case] = results
    report["swap_ok"] = start == api["bench"].read_pswp()
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    if not report["swap_ok"]:
        raise SystemExit(1)
raise SystemExit(int(not ok))
