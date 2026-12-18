#!/usr/bin/env python3
"""Run a local llama-server for Strata Desktop's Custom model API (Linux)."""
import argparse
import os
from pathlib import Path
import re
import shutil
import sys

ALIAS = "nemochonk-nano-95b"
HOST = "127.0.0.1"


def bounded(low, high):
    def parse(value):
        try:
            number = int(value)
        except ValueError:
            number = low - 1
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"expected an integer in {low}..{high}")
        return number

    return parse


def gpu_layers(value):
    return value if value in ("auto", "all") else str(bounded(0, 1024)(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--llama-server", required=True,
                        help="Explicit path to a llama-server build with NemoChonk support")
    parser.add_argument("--model", required=True, type=Path,
                        help="Existing local GGUF; for split GGUFs select the first shard")
    parser.add_argument("--port", default=18088, type=bounded(1, 65535))
    parser.add_argument("--ctx", default=2048, type=bounded(1, 1048576))
    parser.add_argument("--threads", default=8, type=bounded(1, 256))
    parser.add_argument("--gpu-layers", default="auto", type=gpu_layers)
    parser.add_argument("--cpu-moe-layers", type=bounded(0, 1024),
                        help="Store expert weights on CPU for the first N GGUF blocks")
    args = parser.parse_args()

    if args.model.suffix.lower() != ".gguf" or not args.model.is_file():
        parser.error("--model must be an existing local .gguf file")
    split = re.search(r"-(\d{5})-of-\d{5}\.gguf$", args.model.name, re.IGNORECASE)
    if split and split[1] != "00001":
        parser.error("select the first shard (-00001-of-XXXXX.gguf)")
    try:
        with args.model.open("rb") as model:
            if model.read(4) != b"GGUF":
                parser.error("--model does not have a GGUF header")
        swaps = Path("/proc/swaps").read_text().splitlines()
    except OSError as exc:
        parser.error(str(exc))
    if not swaps or not swaps[0].startswith("Filename"):
        parser.error("could not verify Linux swap status")
    if len(swaps) != 1:
        parser.error("Linux swap is active; stop here rather than paging model data")

    binary = args.llama_server
    if not Path(binary).is_absolute():
        parser.error("--llama-server must be an absolute path")
    if not Path(binary).is_file() or not shutil.which(binary):
        parser.error("--llama-server must be an executable file")
    cmd = [
        binary, "--host", HOST, "--port", str(args.port),
        "--model", str(args.model.resolve()), "--alias", ALIAS,
        "--ctx-size", str(args.ctx), "--parallel", "1", "--threads", str(args.threads),
        "--n-gpu-layers", args.gpu_layers,
    ]
    if args.cpu_moe_layers is not None:
        cmd += ["--n-cpu-moe", str(args.cpu_moe_layers)]
    cmd += ["--jinja"]

    # Explicit local model and loopback only; do not inherit llama.cpp options
    # from another server/profile (including model URLs, drafts or bind host).
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_ARG_")}
    print(f"Strata Desktop: http://{HOST}:{args.port}/v1  |  Model ID: {ALIAS}",
          file=sys.stderr, flush=True)
    try:
        os.execve(binary, cmd, env)
    except OSError as exc:
        parser.exit(1, f"Could not start llama-server: {exc}\n")


if __name__ == "__main__":
    main()
