#!/usr/bin/env python3
"""Run a local llama-server for Strata Desktop's Custom model API (Linux)."""
import argparse
import math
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


def device_name(value):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value) or value.lower() == "none":
        raise argparse.ArgumentTypeError("use an exact device ID printed by --list-devices")
    return value


def split_weights(value):
    parts = value.split(",")
    if any(not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", p) for p in parts):
        raise argparse.ArgumentTypeError("expected comma-separated positive weights")
    if any(not math.isfinite(float(p)) or float(p) <= 0 for p in parts):
        raise argparse.ArgumentTypeError("each weight must be finite and positive")
    return parts


def local_weights(parser, model):
    if model.suffix.lower() != ".gguf" or not model.is_file():
        parser.error("--model must be an existing local .gguf file")
    split = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})(\.gguf)", model.name, re.IGNORECASE)
    if split:
        prefix, first, total, suffix = split.groups()
        if first != "00001":
            parser.error("select the first shard (-00001-of-XXXXX.gguf)")
        if not 1 <= int(total) <= 1024:
            parser.error("unsupported number of GGUF shards (expected 1..1024)")
        paths = tuple(model.with_name(f"{prefix}-{n:05d}-of-{total}{suffix}")
                      for n in range(1, int(total) + 1))
    else:
        paths = (model,)
    for path in paths:
        if not path.is_file():
            parser.error(f"missing GGUF shard: {path.name}")
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                parser.error(f"{path.name}: invalid GGUF header")
    return paths


def validate_pack(paths, builtin_mtp):
    # Read each directory once. Do not decompress or map weight payloads merely
    # to check membership; keep symlink shard names for the server itself.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terminal" / "tools"))
    from gguf_reader import GGUFFile

    keys = {"general.architecture", "nemochonk.block_count", "nemochonk.nextn_predict_layers",
            "split.no", "split.count", "split.tensors.count"}
    seen, missing = set(), set()
    total = architecture = None
    trunk_seen = False
    for index, path in enumerate(paths):
        gguf = GGUFFile(path, keep_metadata=keys.__contains__)
        meta = gguf.metadata
        if index == 0:
            architecture = meta.get("general.architecture")
            if builtin_mtp:
                n = meta.get("nemochonk.block_count")
                if (architecture != "nemochonk" or type(meta.get("nemochonk.nextn_predict_layers")) is not int or
                        meta["nemochonk.nextn_predict_layers"] != 1 or type(n) is not int or n < 2):
                    raise ValueError("expected a NemoChonk GGUF with one built-in MTP block")
                missing = {f"blk.{n-1}.nextn.{k}.weight" for k in
                           ("eh_proj", "enorm", "hnorm", "shared_head_norm")}
        if len(paths) > 1:
            if type(meta.get("split.no")) is not int or meta["split.no"] != index:
                raise ValueError(f"{path.name}: shard index does not match its filename")
            if type(meta.get("split.count")) is not int or meta["split.count"] != len(paths):
                raise ValueError(f"{path.name}: inconsistent shard count")
            declared = meta.get("split.tensors.count")
            if type(declared) is not int or declared < 1 or (total is not None and total != declared):
                raise ValueError(f"{path.name}: inconsistent pack tensor count")
            total = declared
            if "general.architecture" in meta and meta["general.architecture"] != architecture:
                raise ValueError(f"{path.name}: incompatible GGUF architecture")
        for t in gguf.tensors:
            if t.name in seen:
                raise ValueError(f"duplicate tensor across GGUF directory: {t.name}")
            seen.add(t.name)
            trunk_seen |= t.name.startswith("blk.0.")
            missing.discard(t.name)
            if not t.shape or not all(t.shape) or t.offset % gguf.alignment:
                raise ValueError(f"{path.name}: invalid tensor layout ({t.name})")
            payload = gguf._size - gguf.data_start
            size = t.expected_bytes()
            if t.offset >= payload or (size is not None and size > payload - t.offset):
                raise ValueError(f"{path.name}: tensor outside its shard ({t.name})")
    if total is not None and len(seen) != total:
        raise ValueError("incomplete GGUF tensor set")
    if missing:
        raise ValueError(f"missing built-in MTP tensors: {', '.join(sorted(missing))}")
    if builtin_mtp and not trunk_seen:
        raise ValueError("expected a combined Nano model, not a separate draft-only GGUF")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--llama-server", required=True,
                        help="Explicit path to a llama-server build with NemoChonk support")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path,
                      help="Existing local GGUF; for split GGUFs select the first shard")
    mode.add_argument("--list-devices", action="store_true",
                      help="List backends/devices without loading a model")
    parser.add_argument("--port", default=18088, type=bounded(1, 65535))
    parser.add_argument("--ctx", default=2048, type=bounded(1, 1048576))
    parser.add_argument("--threads", default=8, type=bounded(1, 256))
    parser.add_argument("--kv-type", choices=("f16", "bf16", "q8_0", "q4_0"),
                        help="Opt in to matching K/V cache formats supported by your llama-server")
    parser.add_argument("--prefill-batch", type=bounded(1, 1048576),
                        help="Maximum logical prompt batch (default: use server default)")
    parser.add_argument("--prefill-ubatch", type=bounded(1, 1048576),
                        help="Physical prompt microbatch; smaller values limit prefill workspace")
    parser.add_argument("--gpu-layers", default="auto", type=gpu_layers)
    parser.add_argument("--cpu-moe-layers", type=bounded(0, 1024),
                        help="Store expert weights on CPU for the first N GGUF blocks")
    parser.add_argument("--device", type=device_name, action="append", default=[],
                        help="Explicit ID from --list-devices; repeat for layer splitting")
    parser.add_argument("--tensor-split", type=split_weights,
                        help="One positive relative weight per explicit device")
    parser.add_argument("--builtin-mtp", action="store_true",
                        help="Opt in to an embedded Nano MTP head (requires llama.cpp #35052)")
    args = parser.parse_args()

    binary = args.llama_server
    if not Path(binary).is_absolute():
        parser.error("--llama-server must be an absolute path")
    if not Path(binary).is_file() or not shutil.which(binary):
        parser.error("--llama-server must be an executable file")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_ARG_")}

    if args.list_devices:
        try:
            os.execve(binary, [binary, "--list-devices"], env)
        except OSError as exc:
            parser.exit(1, f"Could not list llama-server devices: {exc}\n")
    if args.prefill_ubatch is not None and args.prefill_batch is None:
        parser.error("--prefill-ubatch requires an explicit --prefill-batch")
    if args.prefill_batch is not None and args.prefill_batch > args.ctx:
        parser.error("--prefill-batch cannot exceed --ctx")
    if args.prefill_ubatch is not None and args.prefill_ubatch > args.prefill_batch:
        parser.error("--prefill-ubatch cannot exceed --prefill-batch")
    if len(args.device) != len(set(args.device)):
        parser.error("--device IDs must be unique")
    if args.device and args.gpu_layers == "0":
        parser.error("--device is incompatible with --gpu-layers 0")
    if args.tensor_split is not None and (len(args.device) < 2 or
                                          len(args.tensor_split) != len(args.device)):
        parser.error("--tensor-split needs one weight per explicit device (at least two devices)")

    try:
        paths = local_weights(parser, args.model)
        if args.builtin_mtp or len(paths) > 1:
            try:
                validate_pack(paths, args.builtin_mtp)
            except (OSError, ValueError) as exc:
                purpose = "built-in MTP" if args.builtin_mtp else "split GGUF"
                parser.error(f"could not validate {purpose}: {exc}")
        swaps = Path("/proc/swaps").read_text().splitlines()
    except OSError as exc:
        parser.error(str(exc))
    if not swaps or not swaps[0].startswith("Filename"):
        parser.error("could not verify Linux swap status")
    if len(swaps) != 1:
        parser.error("Linux swap is active; stop here rather than paging model data")

    # llama.cpp finds the remaining shards by the supplied first-shard name.
    # Keep a symlink's basename and directory, not its content-addressed target.
    cmd = [
        binary, "--host", HOST, "--port", str(args.port),
        "--model", str(paths[0].absolute()), "--alias", ALIAS,
        "--ctx-size", str(args.ctx), "--parallel", "1", "--threads", str(args.threads),
        "--n-gpu-layers", args.gpu_layers,
    ]
    if args.kv_type is not None:
        cmd += ["--cache-type-k", args.kv_type, "--cache-type-v", args.kv_type]
    if args.prefill_batch is not None:
        cmd += ["--batch-size", str(args.prefill_batch)]
    if args.prefill_ubatch is not None:
        cmd += ["--ubatch-size", str(args.prefill_ubatch)]
    if args.cpu_moe_layers is not None:
        cmd += ["--n-cpu-moe", str(args.cpu_moe_layers)]
    if args.device:
        cmd += ["--device", ",".join(args.device)]
        if len(args.device) > 1:
            cmd += ["--split-mode", "layer"]
    if args.tensor_split is not None:
        cmd += ["--tensor-split", ",".join(args.tensor_split)]
    if args.builtin_mtp:
        cmd += ["--spec-type", "draft-mtp"]
    cmd += ["--jinja"]

    print(f"Strata Desktop: http://{HOST}:{args.port}/v1  |  Model ID: {ALIAS}",
          file=sys.stderr, flush=True)
    try:
        os.execve(binary, cmd, env)
    except OSError as exc:
        parser.exit(1, f"Could not start llama-server: {exc}\n")


if __name__ == "__main__":
    main()
