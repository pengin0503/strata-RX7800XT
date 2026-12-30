#!/usr/bin/env python3
"""Run the linked native executable's input checks; no model, DRM or /dev/kfd required."""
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
        assert source.read_bytes() == b'{"prompt":"untouched"}\n'


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))
    print("KFD CLI preflight passed")
