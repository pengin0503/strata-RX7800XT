"""Exercise original IDs and both sides of the sliced-head dispatch boundary."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kfd-affine-history-20261225"))
import pairs

bench = pairs.check.bench
ref, test, out = map(Path, sys.argv[1:])
prompt = bench.load_prompt_suites(Path(__file__).resolve().parents[1] /
                                  "kfd-depth-20261224/results.json")[1][0]["prompt"]
rows = {}
reference = None
for mode, limit in [("off", 0), ("tree", 0), ("tree", 202047), ("tree", 1024), ("tree", 49152),
                    ("tree", 40960), ("tree-chain", 49152), ("tree32", 49152), ("on", 49152)]:
    pair = {}
    for name, folder in [("ref", ref), ("test", test)]:
        cmd = pairs.check.command(folder, prompt, 24)
        cmd[cmd.index("--dflash2") + 1] = mode
        cmd.extend(["--df2-shortlist", str(limit)])
        stdout, _, mem = bench.run_with_telemetry(cmd, env=os.environ.copy())
        if not 0 < mem["vram_bytes"] <= 15872 * 2**20 or mem["pswpin_delta"] or mem["pswpout_delta"]:
            raise ValueError(mem)
        stats = bench.parse_stats(stdout)
        ids = next(s for s in stdout.splitlines() if "Token IDs:" in s).split(":", 1)[1].split()
        if not ids or len(ids) != stats["decode_tok"] + 1:
            raise ValueError("incomplete IDs")
        pair[name] = dict(ids=list(map(int, ids)), sha=stats["output_sha256"], **mem)
        if reference is None:
            reference = pair[name]
    pair["same"] = all(v["ids"] == reference["ids"] and v["sha"] == reference["sha"]
                       and v["ids"][-1] in (200001, 200008) for v in pair.values())
    rows[f"{mode}/{limit}"] = pair
    print(mode, limit, pair["same"], flush=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
sys.exit(int(not all(p["same"] for p in rows.values())))
