"""Compare real sliced Q6_K projection and top-16 original IDs with a full draft.
The diagnostic runner maps the first draft's logits and reads tree32's existing
top-16 buffers. Both modes use the production HSACOs. No timing is reported.
"""
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

import numpy as np

api = runpy.run_path(str(Path(__file__).with_name("compare.py")))
bench = api["bench"]
V = bench.VOCAB_SIZE


def build(src, work):
    native = src / "engine/src/kfd_native"
    header = (native / "kfd_df2_speculative.hpp").read_text()
    runner = (native / "strata_glimmer_kfd.cpp").read_text()
    # A normal draft keeps logits on device. Flush only in the diagnostic
    # runner so that the CPU sees the final dirty cache lines too.
    fence = "ib_draft_, draft_fva, target,\n            /*send_irq=*/false, 0u, /*flush_gl2=*/false"
    if header.count(fence) != 1:
        raise ValueError("check draft fence")
    header = header.replace(fence, fence.removesuffix("false") + "true")
    anchor = "const uint64_t d_logits = alloc_v(static_cast<uint64_t>(kBlockSize - 1) * V_draft * 4);"
    at = "                round_draft_ms = d_ms;"
    if header.count(anchor) != 1 or runner.count(at) != 1:
        raise ValueError("check diagnostic anchors")
    header = "inline const void* first_logits;\ninline int first_width;\n" + header.replace(
        anchor, anchor[:-2] + """, true);
        if (!d_logits) return false;
        first_logits = scratch_bufs_.back().host_ptr;
        first_width = V_draft;""")
    runner = runner.replace(at, at + """
                if (first_logits) {
                    auto* f = std::fopen(std::getenv("FIRST_DRAFT"), "wb");
                    if (!f || !tree32_mode) return 1;
                    std::fwrite(first_logits, 4, 15 * first_width, f);
                    std::fwrite(slot->top_ids, 4, 15 * 16, f);
                    std::fwrite(slot->top_scores, 4, 15 * 16, f);
                    if (std::fclose(f)) return 1;
                    first_logits = nullptr;
                }""")
    (work / "kfd_df2_speculative.hpp").write_text(header)
    (work / "probe.cpp").write_text(runner)
    subprocess.run(["g++", "-std=c++23", "-O3", "-DNDEBUG", "-I" + str(native),
                    "-I" + str(src / "engine/src"), "-I" + str(src / "engine/include"),
                    "-I" + str(src / "engine/src/glimmer"), "-I" + str(src / "engine/src/glimmer/hip"),
                    str(work / "probe.cpp"), "-o", str(work / "runner")], check=True)


def columns(prompt, rows):
    groups = rows // 16
    fixed = groups - groups // 3
    recent = dict.fromkeys(t // 16 for t in reversed(prompt[1:]) if fixed * 16 <= t < V)
    selected = list(dict.fromkeys([*range(fixed), *recent, *range(groups)]))[:groups]
    return (16 * np.sort(selected)[:, None] + np.arange(16)).ravel()


def capture(work, snap, path, name, rows):
    cmd = api["check"].command(work, api["tasks"][name][0], 4)
    cmd[cmd.index("--hsaco-dir") + 1] = str(snap)
    cmd[cmd.index("--dflash2") + 1] = "tree32"
    cmd += ["--df2-shortlist", str(rows)]
    stdout, _, mem = bench.run_with_telemetry(cmd, env=dict(os.environ, FIRST_DRAFT=str(path)))
    if not 0 < mem["vram_bytes"] <= 15872 * 2**20 or mem["pswpin_delta"] or mem["pswpout_delta"]:
        raise ValueError(mem)
    prompt = list(map(int, re.search(r"Prompt IDs \(\d+\): ([0-9 ]+)", stdout)[1].split()))
    data = np.fromfile(path, dtype="<f4")
    logits = data[:-480].reshape(15, rows)
    ids = data[-480:-240].view("<i4").reshape(15, 16)
    scores = data[-240:].reshape(15, 16)
    return prompt, logits, ids, scores, mem


def validate(full, sliced, prompt, ids, scores):
    idx = columns(prompt, sliced.shape[1])
    if not np.isfinite(sliced).all() or not np.array_equal(
            sliced.view("<u4"), full[:, idx].view("<u4")):
        raise ValueError("projected rows differ from original rows")
    top = np.argsort(-sliced, axis=1, kind="stable")[:, :16]
    if not np.array_equal(ids, idx[top]) or not np.array_equal(
            scores.view("<u4"), np.take_along_axis(sliced, top, axis=1).view("<u4")):
        raise ValueError("winner ID or score mismatch")
    return dict(exact_logits=sliced.size, winners=ids.size, tail=int((ids >= sliced.shape[1]).sum()))


if __name__ == "__main__":
    src, snap, out = map(Path, sys.argv[1:])
    report = {}
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory(dir="/dev/shm") as s:
        work = Path(d)
        build(src, work)
        for name in ("ja", "quote"):
            for width in (V, 49152, 1024):
                prompt, rows, ids, scores, mem = capture(work, snap, Path(s) / f"{name}-{width}", name, width)
                if width == V:
                    tokens, full = prompt, rows
                if tokens != prompt:
                    raise ValueError("different input IDs")
                result = validate(full, rows, prompt, ids, scores)
                print(name, width, result, flush=True)
                report[f"{name}/{width}"] = dict(result, **mem)
    if not any(r["tail"] for k, r in report.items() if k.endswith("/49152")):
        raise ValueError("no out-of-prefix winner exercised")
    out.write_text(json.dumps(report, indent=2) + "\n")
