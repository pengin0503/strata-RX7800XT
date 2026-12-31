#!/usr/bin/env python3
"""Run a local llama-server for Strata Desktop's Custom model API (Linux)."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

MIB = 1024 ** 2
# llama.cpp accepts signed int32 arguments; no model-specific caps here.
INT_MAX = 2**31 - 1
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
    return value if value in ("auto", "all") else str(bounded(0, INT_MAX)(value))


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
        if int(total) == 0:
            parser.error("GGUF shard count must be positive")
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
    seen, missing, identities = set(), set(), set()
    packed_bytes, exact_extent = 0, True
    total = architecture = None
    trunk_seen = False
    for index, path in enumerate(paths):
        info = path.stat()
        identity = (info.st_dev, info.st_ino)
        if identity in identities:
            raise ValueError(f"duplicate physical GGUF shard: {path.name}")
        identities.add(identity)
        gguf = GGUFFile(path, keep_metadata=keys.__contains__)
        extent, exact = gguf.minimum_payload_extent()
        if extent > info.st_size:
            raise ValueError(f"{path.name}: tensor outside its shard")
        packed_bytes += info.st_size
        exact_extent &= exact
        meta = gguf.metadata
        if index == 0:
            architecture = meta.get("general.architecture")
            if not isinstance(architecture, str) or not architecture:
                raise ValueError("missing GGUF architecture")
            if builtin_mtp:
                n = meta.get("nemochonk.block_count")
                if (architecture != "nemochonk" or type(meta.get("nemochonk.nextn_predict_layers")) is not int or
                        meta["nemochonk.nextn_predict_layers"] != 1 or type(n) is not int or n < 2):
                    raise ValueError("expected a NemoChonk GGUF with one built-in MTP block")
                missing = {f"blk.{n-1}.nextn.{k}.weight" for k in
                           ("eh_proj", "enorm", "hnorm", "shared_head_norm")}
        if len(paths) == 1 and (meta.get("split.count", 1) != 1 or meta.get("split.no", 0) != 0):
            raise ValueError("GGUF split metadata requires its original shard set")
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
    if total is not None and len(seen) != total:
        raise ValueError("incomplete GGUF tensor set")
    if not seen:
        raise ValueError("GGUF pack has no model tensors")
    if missing:
        raise ValueError(f"missing built-in MTP tensors: {', '.join(sorted(missing))}")
    if builtin_mtp and not trunk_seen:
        raise ValueError("expected a combined Nano model, not a separate draft-only GGUF")
    return {"architecture": architecture, "tensor_count": len(seen),
            "file_bytes": packed_bytes, "exact_wire_extent": exact_extent}


def swap_status(text):
    lines = text.splitlines()
    if not lines or lines[0].split() != ["Filename", "Type", "Size", "Used", "Priority"]:
        raise ValueError("could not verify Linux swap status")
    # /proc/swaps names may contain escaped spaces; numeric columns are final.
    used = 0
    for row in lines[1:]:
        fields = row.rsplit(None, 4)
        if len(fields) != 5:
            raise ValueError("invalid /proc/swaps entry")
        size, pages = int(fields[-3]), int(fields[-2])
        if not 0 <= pages <= size:
            raise ValueError("invalid /proc/swaps usage")
        used += pages
    return {"configured": len(lines)-1, "used_kib": used}


def launch_env():
    # Never inherit argument/RPC overrides or CUDA unified-memory spill.
    prefixes = ("LLAMA_ARG_", "LLAMA_SERVER_", "LLAMA_RPC_", "GGML_RPC_")
    spill = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY"}
    return {k:v for k,v in os.environ.items()
            if not k.upper().startswith(prefixes) and k.upper() not in spill}


def device_reserve(value):
    name, sep, amount = value.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError("expected DEVICE=MiB")
    return device_name(name), bounded(0, INT_MAX)(amount)


def resident_capacity_report(model, rows, host_meminfo, host_reserve_mib):
    """Advisory serialized footprint vs free physical budgets, not a loader fit proof."""
    matches = re.findall(r"^MemAvailable:\s+([0-9]+) kB$", host_meminfo, re.M)
    host = int(matches[0])*1024 if len(matches)==1 else None
    budget = max(0,host-host_reserve_mib*MIB) if host is not None else None
    gpu = sum(r["resident_budget_mib"]*MIB for r in rows)
    file_bytes = model["file_bytes"]
    remainder = max(0,file_bytes-gpu)
    return {"gpu_resident_budget_bytes":gpu,"host_available_bytes":host,
            "host_resident_budget_bytes":budget,
            "serialized_bytes_beyond_gpu_budget":remainder,
            "serialized_bytes_beyond_combined_budget":max(0,remainder-budget) if budget is not None else None,
            "scope":"advisory serialized file footprint, not actual backend placement or memory-fit guarantee"}


def auto_split(binary, env, devices, reserve, device_reserves=None):
    # Explicit device IDs; do not infer support from model/vendor labels.
    result = subprocess.run([binary, "--list-devices"], env=env, check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", timeout=20)
    if result.returncode:
        raise ValueError(f"device enumeration failed (exit {result.returncode})")
    rows = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*): (.+) \(([0-9]+) MiB, ([0-9]+) MiB free\)\s*", line)
        if not match or match[1] not in devices:
            continue
        key, name, total, free = match.groups()
        total, free = int(total), int(free)
        if key in rows or not 0 <= free <= total:
            raise ValueError(f"ambiguous device memory report for {key}")
        rows[key] = {"id":key, "name":name, "total_mib":total, "free_mib":free}
    if any(d not in rows for d in devices):
        raise ValueError("missing selected device or readable VRAM; use --list-devices or explicit --tensor-split")
    overrides = device_reserves or {}
    for d in devices:
        rows[d]["reserve_mib"] = overrides.get(d, reserve)
        rows[d]["resident_budget_mib"] = max(0,rows[d]["free_mib"]-rows[d]["reserve_mib"])
    weights = [rows[d]["resident_budget_mib"] for d in devices]
    if min(weights) <= 0:
        raise ValueError("reserve leaves no free memory on a selected GPU")
    # This is only a ratio; layer granularity, KV, and scratch remain backend costs.
    return [str(n) for n in weights], [rows[d] for d in devices]


def cache_type(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("expected a backend cache type")
    return value


def model_alias(value):
    if not value.strip() or any(ord(c)<32 or ord(c)==127 for c in value):
        raise argparse.ArgumentTypeError("expected a nonempty model alias without control characters")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--llama-server", required=True,
                        help="Explicit path to a llama-server build supporting the selected GGUF")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path,
                      help="Existing local GGUF; for split GGUFs select the first shard")
    mode.add_argument("--list-devices", action="store_true",
                      help="List backends/devices without loading a model")
    parser.add_argument("--port", default=18088, type=bounded(1, 65535))
    parser.add_argument("--ctx", default=2048, type=bounded(1, INT_MAX))
    parser.add_argument("--threads", default=8, type=bounded(1, INT_MAX))
    parser.add_argument("--threads-batch", type=bounded(1, INT_MAX),
                        help="Optional independent CPU prefill thread count")
    parser.add_argument("--alias",type=model_alias,default=ALIAS,
                        help="Desktop/API model ID; defaults to the original Nano alias")
    parser.add_argument("--kv-type", type=cache_type,
                        help="Set a common K/V cache format supported by your llama-server")
    parser.add_argument("--kv-type-k",type=cache_type,help="Explicit per-role key-cache format")
    parser.add_argument("--kv-type-v",type=cache_type,help="Explicit per-role value-cache format")
    parser.add_argument("--flash-attn",choices=("auto","on","off"),
                        help="Explicit backend Flash Attention mode; omit to keep backend default")
    parser.add_argument("--prefill-batch", type=bounded(1, INT_MAX),
                        help="Maximum logical prompt batch (default: use server default)")
    parser.add_argument("--prefill-ubatch", type=bounded(1, INT_MAX),
                        help="Physical prompt microbatch; smaller values limit prefill workspace")
    parser.add_argument("--gpu-layers", default="auto", type=gpu_layers)
    parser.add_argument("--cpu-moe-layers", type=bounded(0, INT_MAX),
                        help="Store expert weights on CPU for the first N GGUF blocks")
    parser.add_argument("--device", type=device_name, action="append", default=[],
                        help="Explicit ID from --list-devices; repeat for layer splitting")
    parser.add_argument("--tensor-split", type=split_weights,
                        help="One positive relative weight per explicit device")
    parser.add_argument("--plan", action="store_true", help="Inspect local headers and print launch argv, without loading weights")
    parser.add_argument("--auto-split", action="store_true", help="Use free-VRAM ratios from the selected IDs; no fit guarantee")
    parser.add_argument("--reserve-mib", type=bounded(0, INT_MAX), default=2048,
                        help="Per-device free-memory reserve for --auto-split")
    parser.add_argument("--device-reserve", type=device_reserve, action="append", default=[],
                        help="Per-device override DEVICE=MiB for --auto-split, repeat as needed")
    parser.add_argument("--host-reserve-mib", type=bounded(0, INT_MAX), default=2048,
                        help="Physical RAM reserve in the advisory --plan report")
    parser.add_argument("--fixed-placement", action="store_true",
                        help="Opt in to llama-server --fit off (no automatic placement changes)")
    parser.add_argument("--no-mmap", action="store_true", help="Opt in to eagerly reading weights into RAM instead of file-backed mmap")
    parser.add_argument("--mlock",action="store_true",
                        help="Request backend memory locking (requires enough physical RAM and OS permission)")
    parser.add_argument("--builtin-mtp", action="store_true",
                        help="Opt in to an embedded Nano MTP head (requires llama.cpp #35052)")
    args = parser.parse_args()

    binary = args.llama_server
    if not Path(binary).is_absolute():
        parser.error("--llama-server must be an absolute path")
    if not Path(binary).is_file() or not shutil.which(binary):
        parser.error("--llama-server must be an executable file")
    env = launch_env()

    if args.list_devices:
        try:
            os.execve(binary, [binary, "--list-devices"], env)
        except OSError as exc:
            parser.exit(1, f"Could not list llama-server devices: {exc}\n")
    if args.prefill_ubatch is not None and args.prefill_batch is None:
        parser.error("--prefill-ubatch requires an explicit --prefill-batch")
    if args.prefill_ubatch is not None and args.prefill_ubatch > args.prefill_batch:
        parser.error("--prefill-ubatch cannot exceed --prefill-batch")
    if len(args.device) != len(set(args.device)):
        parser.error("--device IDs must be unique")
    if args.device and args.gpu_layers == "0":
        parser.error("--device is incompatible with --gpu-layers 0")
    if args.tensor_split is not None and (len(args.device) < 2 or
                                          len(args.tensor_split) != len(args.device)):
        parser.error("--tensor-split needs one weight per explicit device (at least two devices)")

    if args.auto_split and (args.tensor_split is not None or len(args.device) < 2):
        parser.error("--auto-split needs at least two explicit devices and no --tensor-split")
    reserves = dict(args.device_reserve)
    if (len(reserves) != len(args.device_reserve) or any(d not in args.device for d in reserves)
            or (reserves and not args.auto_split)):
        parser.error("--device-reserve requires --auto-split and unique selected device IDs")
    rows = None
    residency = None
    try:
        paths = local_weights(parser, args.model)
        model = validate_pack(paths, args.builtin_mtp)
        swap = swap_status(Path("/proc/swaps").read_text())
        if args.auto_split:
            args.tensor_split, rows = auto_split(binary, env, args.device, args.reserve_mib, reserves)
            if args.plan:
                try:
                    meminfo = Path("/proc/meminfo").read_text()
                except OSError:
                    meminfo = ""
                residency = resident_capacity_report(model, rows, meminfo, args.host_reserve_mib)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        purpose = "built-in MTP" if args.builtin_mtp else "local GGUF or placement"
        parser.error(f"could not validate {purpose}: {exc}")
    if swap["used_kib"] and not args.plan:
        parser.error("Linux swap is already in use; free memory before starting inference")
    if swap["configured"] and not args.plan:
        print("Linux swap is configured but unused; verify no paging during inference with --strict-live.",
              file=sys.stderr)

    # llama.cpp finds the remaining shards by the supplied first-shard name.
    # Keep a symlink's basename and directory, not its content-addressed target.
    cmd = [
        binary, "--host", HOST, "--port", str(args.port),
        "--model", str(paths[0].absolute()), "--alias", args.alias,
        "--ctx-size", str(args.ctx), "--parallel", "1", "--threads", str(args.threads),
        "--n-gpu-layers", args.gpu_layers,
    ]
    key_format=args.kv_type_k if args.kv_type_k is not None else args.kv_type
    val_format=args.kv_type_v if args.kv_type_v is not None else args.kv_type
    if key_format is not None:
        cmd += ["--cache-type-k",key_format]
    if val_format is not None:
        cmd += ["--cache-type-v",val_format]
    if args.threads_batch is not None:
        cmd += ["--threads-batch",str(args.threads_batch)]
    if args.flash_attn is not None:
        cmd += ["--flash-attn",args.flash_attn]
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
    if args.fixed_placement:
        cmd += ["--fit", "off"]
    if args.no_mmap:
        cmd += ["--no-mmap"]
    if args.mlock:
        cmd += ["--mlock"]
    cmd += ["--jinja"]

    if args.plan:
        print(json.dumps({"mode":"plan-only", "engine":"local llama-server (not native Strata)",
                          "model":model, "shards":[str(p.absolute()) for p in paths],
                          "swap":swap, "devices":rows, "argv":cmd,
                          "resident_capacity":residency,
                          "notice":"Header/device inspection only; VRAM, CPU residency, backend support and speed are unverified."},
                         indent=2))
        return

    print(f"Strata Desktop: http://{HOST}:{args.port}/v1  |  Model ID: {args.alias}",
          file=sys.stderr, flush=True)
    try:
        os.execve(binary, cmd, env)
    except OSError as exc:
        parser.exit(1, f"Could not start llama-server: {exc}\n")


if __name__ == "__main__":
    main()
