#!/usr/bin/env python3
"""Opt-in RX 7800 XT + RTX 3060 layer split for a local llama.cpp binary.

This does not change Strata's native engine. See docs/HETEROGENEOUS_VULKAN.md.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

# Use the repository's bounded GGUF header parser without third-party packages.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from terminal.tools.gguf_reader import GGUFFile

MIB = 1024 ** 2
BACKEND_PAIRS = {
    "vulkan-vulkan": ("Vulkan", "Vulkan"),
    "vulkan-cuda": ("Vulkan", "CUDA"),
    "rocm-cuda": ("ROCm", "CUDA"),
}
DEFAULT_PAIR = "vulkan-vulkan"
DEVICE = re.compile(r"^\s*((Vulkan|ROCm|CUDA)[0-9]+): (.+) \(([0-9]+) MiB, ([0-9]+) MiB free\)\s*$")
DEVICE_ROW = re.compile(r"^\s*(Vulkan|ROCm|CUDA)[0-9]+:")
AMD = re.compile(r"\b(?:AMD|Radeon|RADV)\b", re.I)
NVIDIA = re.compile(r"\b(?:NVIDIA|GeForce|Quadro)\b", re.I)
SOFTWARE = re.compile(r"\b(?:CPU|llvmpipe|lavapipe|swiftshader|software)\b", re.I)
RTX_3060 = re.compile(r"\bRTX\s+3060\b", re.I)
MOBILE_OR_TI = re.compile(r"\b(?:Laptop|Mobile|Ti)\b", re.I)
RX_7800 = re.compile(r"\bRX\s+7800\s+XT\b", re.I)
SHARD = re.compile(r"(?P<base>.+)-(?P<index>[0-9]{5})-of-(?P<count>[0-9]{5})\.gguf$")
UNPIN_ENV = ("LLAMA_ARG_", "LLAMA_SERVER_", "LLAMA_RPC_", "GGML_RPC_")
UNPIN_ENV_KEYS = {"GGML_CUDA_DEVICES", "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "GGML_BACKEND_PATH"}
HEADER_KEYS = {"general.architecture", "general.name", "split.count", "split.no", "split.tensors.count",
               "qwen4exp.ple.layers"}


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    total_mib: int
    free_mib: int


@dataclass(frozen=True)
class Model:
    path: Path
    shards: tuple[Path, ...]
    arch: str
    bytes: int


def parse_devices(stdout: str, backend_pair: str = DEFAULT_PAIR) -> dict[str, Device]:
    allowed = BACKEND_PAIRS[backend_pair]
    lines = stdout.splitlines()
    try:
        marker = lines.index("Available devices:")
    except ValueError:
        raise ValueError(f"llama.cpp did not report an Available devices list for {backend_pair}; "
                         "check the selected build, backend libraries and drivers") from None
    devices = {}
    for line in lines[marker + 1:]:
        row = DEVICE_ROW.match(line)
        if not row or row[1] not in allowed:
            continue
        match = DEVICE.fullmatch(line)
        if not match:
            raise ValueError(f"cannot read VRAM from {row[1]} device row: {line.strip()}")
        key, backend, name, total, free = match.groups()
        if key in devices:
            raise ValueError(f"duplicate {backend} ID: {key}")
        dev = Device(key, name.strip(), int(total), int(free))
        if not 0 <= dev.free_mib <= dev.total_mib or dev.total_mib <= 0:
            raise ValueError(f"invalid {backend} VRAM report for {key}")
        devices[key] = dev
    if not devices:
        raise ValueError(f"no {backend_pair} devices reported; check drivers, installed backend libraries "
                         "and GPU permissions")
    return devices


def select_pair(devices, amd_id, nvidia_id, backend_pair=DEFAULT_PAIR):
    amd_backend, nvidia_backend = BACKEND_PAIRS[backend_pair]
    if (amd_id == nvidia_id or amd_id not in devices or nvidia_id not in devices
            or not amd_id.startswith(amd_backend) or not nvidia_id.startswith(nvidia_backend)):
        raise ValueError(f"select distinct {amd_backend} (AMD) and {nvidia_backend} (NVIDIA) IDs exactly as "
                         f"reported by --list-devices; available IDs: {', '.join(devices)}")
    amd, nvidia = devices[amd_id], devices[nvidia_id]
    if amd.free_mib <= 0 or nvidia.free_mib <= 0:
        raise ValueError("selected cards must both report positive free memory")
    if (SOFTWARE.search(amd.name) or NVIDIA.search(amd.name) or not AMD.search(amd.name)
            or not RX_7800.search(amd.name)):
        raise ValueError(f"{amd_id} is not unambiguously the AMD Radeon RX 7800 XT ({amd.name})")
    if (SOFTWARE.search(nvidia.name) or AMD.search(nvidia.name) or not NVIDIA.search(nvidia.name)
            or MOBILE_OR_TI.search(nvidia.name) or not RTX_3060.search(nvidia.name)):
        raise ValueError(f"{nvidia_id} is not unambiguously the desktop NVIDIA RTX 3060 ({nvidia.name})")
    return amd, nvidia


def parse_pair(raw: str) -> tuple[int, int]:
    if not re.fullmatch(r"[1-9][0-9]{0,5},[1-9][0-9]{0,5}", raw):
        raise ValueError("expected two positive integer values separated by a comma (AMD,NVIDIA)")
    a, b = raw.split(",")
    return int(a), int(b)


def inspect_model(path: Path) -> Model:
    # Keep the filename spelling for symlinked shards: llama.cpp also
    # discovers next shards from the supplied file's basename.
    path = path.expanduser().absolute()
    if path.suffix != ".gguf":
        raise ValueError("--model must be an existing local .gguf, not a pack, sidecar directory, or URL")
    match = SHARD.fullmatch(path.name)
    if match:
        if match["index"] != "00001":
            raise ValueError("pass the first shard (-00001-of-...), with every original GGUF shard beside it")
        n = int(match["count"])
        if not 2 <= n <= 256:
            raise ValueError("unsupported GGUF shard count; expected 2 to 256")
        shards = tuple(path.with_name(f"{match['base']}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1))
    else:
        shards = (path,)
    headers, bytes_total, names, file_ids = [], 0, set(), set()
    for part in shards:
        try:
            info = part.stat()
        except FileNotFoundError:
            raise ValueError(f"missing GGUF shard/file: {part}") from None
        file_id = (info.st_dev, info.st_ino)
        if not stat.S_ISREG(info.st_mode) or file_id in file_ids:
            raise ValueError(f"GGUF shards must be distinct regular files: {part}")
        file_ids.add(file_id)
        g = GGUFFile(part, keep_metadata=HEADER_KEYS.__contains__)
        headers.append(g)
        bytes_total += info.st_size
        if not g.tensors:
            raise ValueError(f"empty GGUF tensor directory: {part.name}")
        for t in g.tensors:
            if t.name in names or not t.shape or any(d <= 0 for d in t.shape):
                raise ValueError(f"duplicate or invalid tensor in GGUF: {t.name}")
            names.add(t.name)
            size = t.expected_bytes()
            left = info.st_size - g.data_start - t.offset
            if left <= 0 or (size is not None and size > left):
                raise ValueError(f"truncated GGUF tensor: {part.name}/{t.name}")
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError("first GGUF file has no general.architecture")
    if len(shards) > 1:
        total = meta.get("split.tensors.count")
        if type(total) is not int or total != len(names):
            raise ValueError("GGUF split metadata does not match the total tensor count")
        for i, g in enumerate(headers):
            if (g.metadata.get("split.count") != len(shards) or g.metadata.get("split.no") != i
                    or g.metadata.get("split.tensors.count") != total
                    or g.metadata.get("general.architecture", arch) != arch
                    or g.metadata.get("general.name", meta.get("general.name")) != meta.get("general.name")):
                raise ValueError(f"inconsistent GGUF split metadata: {g.path.name}")
    elif meta.get("split.count", 1) != 1 or meta.get("split.no", 0) != 0:
        raise ValueError("GGUF split metadata requires the complete original shards and first shard filename")
    if arch == "qwen4exp" and (meta.get("general.name") == "Swift" or meta.get("qwen4exp.ple.layers")):
        if "per_layer_token_embd.weight" not in names:
            raise ValueError("qwen4exp PLE tensor missing; use the complete original GGUF, not Strata's stripped trunk and PLE sidecar")
    return Model(path, shards, arch, bytes_total)


def plan_memory(devices, model_bytes, ratio, reserve):
    caps = tuple(dev.free_mib - r for dev, r in zip(devices, reserve))
    if any(cap <= 0 for cap in caps):
        raise ValueError("reserve reaches or exceeds free VRAM on a selected device")
    denom = sum(ratio) * MIB
    estimate = tuple((model_bytes * role + denom - 1) // denom for role in ratio)
    if any(weight > cap for weight, cap in zip(estimate, caps)):
        raise ValueError(f"file-byte split estimate {estimate} MiB exceeds available planning budgets {caps} MiB "
                         "in AMD,NVIDIA order; adjust ratio or use a smaller complete GGUF")
    return caps, estimate


def discovery_env():
    # Keep ICD selection and runtime library paths, but no inherited llama.cpp
    # arguments, virtual device counts, unified-memory spill or custom backend.
    return {k: value for k, value in os.environ.items()
            if not k.upper().startswith(UNPIN_ENV) and k.upper() not in UNPIN_ENV_KEYS}


def reject_ambient_config(cwd: Path, env: dict[str, str]) -> None:
    # Pinned upstream llama.cpp may load global and user defaults before argv.
    # Options without an explicit override (RPC, CPU MoE, tensor overrides, …)
    # could survive and make this no longer an isolated two-device run.
    if os.name == "nt":
        roots = [Path(env[k]) for k in ("PROGRAMDATA", "APPDATA") if env.get(k)]
    else:
        user = Path(env["XDG_CONFIG_HOME"]) if env.get("XDG_CONFIG_HOME") else Path.home() / ".config"
        roots = [Path("/etc"), user]
    for root in roots:
        config = cwd / root / "llama.cpp/config.ini"
        try:
            config.stat()
        except FileNotFoundError:
            continue
        raise ValueError(f"ambient llama.cpp config.ini found at {config}; "
                         "use an isolated environment without llama.cpp config defaults")


def pinned_binary(raw: str, expected: str) -> Path:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("--binary-sha256 needs the exact SHA-256 of the locally installed executable")
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"not a local executable file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(MIB), b""):
            h.update(block)
    if h.hexdigest() != expected.lower():
        raise ValueError("llama.cpp executable SHA-256 mismatch; refusing discovery or start")
    return path


def discover(binary: Path, env: dict[str, str], backend_pair: str = DEFAULT_PAIR) -> dict[str, Device]:
    result = subprocess.run([str(binary), "--list-devices"], env=env, cwd=binary.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=20, text=True, errors="replace", check=False)
    if result.returncode:
        raise ValueError(f"llama.cpp {backend_pair} discovery exited {result.returncode}: {result.stdout.strip()[-900:]}")
    return parse_devices(result.stdout, backend_pair)


def build_argv(binary, model, devices, ratio, ctx_size, server_port, prompt, predict):
    cmd = [str(binary), "--offline", "--model", str(model.path), "--device", ",".join(d.id for d in devices),
           "--split-mode", "layer", "--tensor-split", ",".join(map(str, ratio)), "--gpu-layers", "all",
           "--fit", "off", "--ctx-size", str(ctx_size)]
    if server_port is not None:
        return cmd + ["--host", "127.0.0.1", "--port", str(server_port), "--parallel", "1"]
    return cmd + ["--prompt", prompt or "", "--n-predict", str(predict)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True, help="path to a locally installed, trusted llama-server or llama-cli")
    p.add_argument("--binary-sha256", required=True, help="expected SHA-256, from your pinned local build")
    p.add_argument("--model", type=Path, help="original GGUF, or first shard of the complete original set")
    p.add_argument("--backend-pair", choices=tuple(BACKEND_PAIRS), default=DEFAULT_PAIR,
                   help="AMD backend first, NVIDIA second; default vulkan-vulkan")
    p.add_argument("--amd-device", help="explicit llama.cpp ID for the Radeon RX 7800 XT (VulkanN or ROCmN)")
    p.add_argument("--nvidia-device", help="explicit llama.cpp ID for the GeForce RTX 3060 (VulkanN or CUDAN)")
    p.add_argument("--ratio", help="required layer placement percentages/weights in AMD,NVIDIA order, e.g. 16,12")
    p.add_argument("--reserve-mib", default="2048,2048", help="planning headroom per card, AMD,NVIDIA; default 2048,2048")
    p.add_argument("--ctx-size", type=int, default=4096, help="explicit initial context; default 4096")
    p.add_argument("--mode", choices=("server", "cli"), default="server")
    p.add_argument("--port", type=int, default=8080, help="server loopback port only")
    p.add_argument("--prompt", help="local CLI text; never passed to the server")
    p.add_argument("--predict", type=int, default=64, help="CLI generation budget; default 64")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--list-devices", action="store_true", help="only enumerate device IDs for the selected backend pair")
    actions.add_argument("--dry-run", action="store_true", help="discover and check, then show JSON argv (default)")
    actions.add_argument("--run", action="store_true", help="start the pinned local llama.cpp executable")
    args = p.parse_args(argv)
    try:
        if not args.list_devices:
            if not args.model or not args.amd_device or not args.nvidia_device or not args.ratio:
                raise ValueError("--model, --amd-device, --nvidia-device, and --ratio are required for a plan")
            if not 1 <= args.ctx_size <= 1048576 or not 1 <= args.port <= 65535 or args.predict < 1:
                raise ValueError("ctx-size must be in 1..1048576, port in 1..65535, predict positive")
            if args.mode == "server" and args.prompt is not None:
                raise ValueError("--prompt is only for CLI mode")
            if args.mode == "cli" and not args.prompt:
                raise ValueError("--mode cli requires an explicit --prompt")
            ratio, reserve = parse_pair(args.ratio), parse_pair(args.reserve_mib)
        binary = pinned_binary(args.binary, args.binary_sha256)
        env = discovery_env()
        reject_ambient_config(binary.parent, env)
        devices = discover(binary, env, args.backend_pair)
        if args.list_devices:
            print(json.dumps([vars(d) for d in devices.values()], indent=2))
            return 0
        pair = select_pair(devices, args.amd_device, args.nvidia_device, args.backend_pair)
        model = inspect_model(args.model)
        caps, estimate = plan_memory(pair, model.bytes, ratio, reserve)
        cmd = build_argv(binary, model, pair, ratio, args.ctx_size,
                         args.port if args.mode == "server" else None, args.prompt, args.predict)
        print(json.dumps({"mode": "run" if args.run else "dry-run",
                          "engine": "llama.cpp (not native Strata)", "backend_pair": args.backend_pair,
                          "binary_sha256": args.binary_sha256.lower(),
                          "architecture": model.arch, "shard_count": len(model.shards),
                          "devices_amd_then_nvidia": [vars(d) for d in pair],
                          "planning_budget_mib": caps, "rough_file_bytes_split_mib": estimate,
                          "notice": "Not VRAM caps or a fit guarantee; watch actual layer placement, KV, buffers and swap.",
                          "argv": cmd}, ensure_ascii=False, indent=2), flush=True)
        if not args.run:
            return 0
        result = subprocess.run(cmd, env=env, cwd=binary.parent, check=False)
        if result.returncode:
            print("llama.cpp did not complete successfully. See its log; verify original GGUF shards, "
                  "architecture/quant support and device allocations. No backend or model retry.", file=sys.stderr)
        return result.returncode if result.returncode >= 0 else 128 - result.returncode
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"strata-hetero-vulkan: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
