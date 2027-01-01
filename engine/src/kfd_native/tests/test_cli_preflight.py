#!/usr/bin/env python3
"""Run the linked native executable's input checks; no model, DRM or /dev/kfd required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(binary: Path) -> None:
    def reject(*argv, message):
        run = subprocess.run([binary, *argv], capture_output=True, text=True, timeout=10)
        assert run.returncode == 1 and message in run.stderr, (argv, run.returncode, run.stderr)
        assert "KfdDriver::open" not in run.stderr

    cap = subprocess.run([binary, "--native-projection-capabilities"],
                         capture_output=True, text=True, timeout=10)
    assert cap.returncode == 0 and not cap.stderr, (cap.returncode, cap.stderr)
    info = json.loads(cap.stdout)
    assert info["schema"] == 1
    assert info["scope"] == "compiled_native_projection_adapter"
    assert info["runtime_verified"] is False and info["model_graph_verified"] is False
    by_wire = {row["wire"]: row for row in info["formats"]}
    assert set(by_wire) == {2, 3, 8, 20}
    for wire, name, flag, files, cuda in [
        (2, "Q4_0", "STRATA_KFD_Q4_0_PROJECTION",
         ["glimmer_q4_0_projection_gfx1101.gfx1101.hsaco"], "STRATA_CUDA_SM86_Q4_0_FFN"),
        (8, "Q8_0", "STRATA_KFD_Q8_PROJECTION",
         ["glimmer_dflash2_gfx1101.gfx1101.hsaco", "glimmer_q8_projection_gfx1101.gfx1101.hsaco"],
         "STRATA_CUDA_SM86_Q8_FFN"),
        (20, "IQ4_NL", "STRATA_KFD_IQ4_NL_PROJECTION",
         ["glimmer_iq4_nl_projection_gfx1101.gfx1101.hsaco"], "STRATA_CUDA_SM86_IQ4_NL_FFN"),
        (3, "Q4_1", "STRATA_KFD_Q4_1_PROJECTION",
         ["glimmer_q4_1_projection_gfx1101.gfx1101.hsaco"], "STRATA_CUDA_SM86_Q4_1_FFN")]:
        row = by_wire[wire]
        assert row["name"] == name and row["compiled_adapter"] is True
        assert row["enable_env"] == flag and row["enable_value"] == "1"
        assert row["required_hsaco"] == files and row["requires_repack"] is True
        assert row["cuda_enable_env"] == cuda and isinstance(row["cuda_ffn_compiled"], bool)
        assert len(row["required_symbols"]) == 3
    reject("--native-projection-capabilities", "--ctx", "64", message="Unknown or incomplete option")

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "questions.jsonl"
        alias = source.with_suffix(".alias")
        source.write_bytes(b'{"prompt":"untouched"}\n')
        os.link(source, alias)
        reject("--batch-jsonl", source, "--batch-out", alias, message="aliases input")
        reject("--model", source, "--dump-logits", alias, message="aliases input")
        reject("--serve", "--batch-jsonl", source, message="different execution modes")
        reject("--batch-out", alias, message="requires --batch-jsonl")
        reject("--batch-jsonl", source, "--dump-logits", alias, message="single-prompt mode")
        reject("--batch-jsonl", Path(tmp) / "absent", message="Cannot open --batch-jsonl")
        reject("--lora", alias, message="refusing base-model substitution")
        reject("--porrt", "8088", message="Unknown or incomplete option")
        reject("--hsaco-dir", message="Unknown or incomplete option")
        for option, value in [("--ctx", "12x"), ("--max-tokens", "-1"),
                              ("--port", "80abc"), ("--ffn-split-nv", "oops"),
                              ("--ctx", "9999999999999999999")]:
            reject(option, value, message="Invalid integer")
        prompt = Path(tmp) / "p"
        prompt.write_bytes(b"hello")
        symlink = Path(tmp) / "p.sym"
        symlink.symlink_to(prompt)
        hard = Path(tmp) / "p.hard"
        os.link(prompt, hard)
        for out in (prompt, hard, symlink):
            reject("--prompt-file", prompt, "--prompt-file", source, "--dump-logits", out, message="aliases input")
            reject("--prompt-file", prompt, "--batch-jsonl", source, "--batch-out", out, message="aliases input")
        limit = ["--skip-repack", "--ctx", "1", "--max-tokens", "2"]
        for opt in ("--dflash2-model", "--dflash-model"):
            reject("--dflash2", "off", opt, "none", *limit, message="Require 1")
            reject(opt, "none", "--dflash2", "off", *limit, message="Require 1")
            reject(opt, "none", *limit, message="would skip loading")
        reject("--probe-layer0", "--ctx", "1", "--max-tokens", "2", message="Require 1")
        assert prompt.read_bytes() == b"hello"
        assert source.read_bytes() == b'{"prompt":"untouched"}\n'


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))
    print("KFD CLI preflight passed")
