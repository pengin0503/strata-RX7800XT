#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Mixed run-config conversion adapted from civcode/Strata
# mixed_split/tools/make_mixed_config.py at 9d80eef (MIT).
"""Prepare a separate, serial native Swift CUDA-front/HIP-host run config."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

LIMIT = 1 << 20
PCI_DEVICES = Path("/sys/bus/pci/devices")
PCI_ADDRESS = re.compile(r"([0-9a-f]{4}|[0-9a-f]{8}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7])", re.I)
ROSTER = ROOT / "docs/research/swift_deep_device_2026_12_14/swift_header.json"
AMD_UUID = re.compile(r"GPU-(?!0{16}$)[0-9a-f]{16}", re.I)
NVIDIA_UUID = re.compile(r"GPU-(?!00000000-0000-0000-0000-000000000000$)[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)
FILTERS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
           "HSA_OVERRIDE_GFX_VERSION")
FILE_ARGS = {"--native", "--ple-gguf", "--native-head-gguf", "--native-dense-gguf", "--expert-profile"}
VALUE_ARGS = {"--pack", "--max-context", "--prefill", "--kv", "--kv-resident", "--expert-cache",
              "--vram-reserve-mib", "--threads", "--pool-workers"} | FILE_ARGS
SWITCH_ARGS = {"--kv-grow", "--stop-eos"}
FORBIDDEN = {"--front-exe", "--front-stage", "--front-layers", "--front-arg"}


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def read_small(path: Path) -> str:
    require(path.is_file(), f"not a regular file: {path}")
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    require(len(data) <= LIMIT, f"metadata file exceeds {LIMIT} bytes: {path}")
    return data.decode("utf-8-sig")


def no_dup(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, f"duplicate JSON key: {k}")
        out[k] = v
    return out


def reject_nonfinite(value):
    raise ValueError(f"non-finite JSON number: {value}")


def read_json(path: Path):
    return json.loads(read_small(path), object_pairs_hook=no_dup, parse_constant=reject_nonfinite)


def path_value(raw, cwd: Path, name: str, *, directory: bool = False) -> Path:
    require(isinstance(raw, str) and bool(raw) and not re.search(r"[\x00-\x1f\x7f]", raw) and "$" not in raw,
            f"{name}: use a literal path, not an expansion")
    p = (cwd / Path(raw).expanduser()).resolve(strict=True)
    require(p.is_dir() if directory else (p.is_file() and p.stat().st_size > 0), f"{name}: unusable path {p}")
    return p


def build_exe(raw: str, backend: str) -> Path:
    require(Path(raw).expanduser().is_absolute(), f"{backend} executable must have an absolute path")
    exe = path_value(raw, Path.cwd(), f"{backend} executable")
    require(os.access(exe, os.X_OK), f"{backend} executable is not executable: {exe}")
    cache = next((d / "CMakeCache.txt" for d in exe.parents if (d / "CMakeCache.txt").is_file()), None)
    require(cache is not None, f"{backend} executable needs its local CMake build cache")
    values = dict(line.split("=", 1) for line in read_small(cache).splitlines()
                  if "=" in line and not line.startswith(("#", "//")))
    required = {"STRATA_MIXED_SPLIT:BOOL": "ON", "STRATA_GEOMETRY:STRING": "q4_lite",
                "STRATA_NATIVE_EXPERTS:BOOL": "ON", f"STRATA_ENABLE_{backend.upper()}:BOOL": "ON",
                f"STRATA_ENABLE_{'CUDA' if backend == 'hip' else 'HIP'}:BOOL": "OFF"}
    for key, value in required.items():
        require(values.get(key) == value, f"{backend} build must have {key}={value}: {cache}")
    key, arch = ("CMAKE_HIP_ARCHITECTURES", "gfx1101") if backend == "hip" else ("CMAKE_CUDA_ARCHITECTURES", "86")
    configured = next((v for k, v in values.items() if k.startswith(key + ":")), "")
    archs = [
        (part.strip().split(":", 1)[0] if backend == "hip" else part.strip())
        .removesuffix("-real").removesuffix("-virtual")
        for part in configured.split(";")
        if part.strip()
    ]
    require(arch in archs, f"{backend} build must explicitly include {arch}: {cache}")
    return exe


def probe(args: list[str]) -> str:
    env = {k: v for k, v in os.environ.items() if k not in FILTERS}
    env["LC_ALL"] = "C"
    res = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         errors="replace", timeout=8, check=False)
    require(res.returncode == 0, f"{args[0]} failed; verify the GPU driver ({res.returncode})")
    require(len(res.stdout) <= LIMIT, f"{args[0]} returned an implausibly large inventory")
    return res.stdout


def verify_amd_gpu(amd: str) -> str:
    require(AMD_UUID.fullmatch(amd) is not None, "provide a full GPU-xxxxxxxxxxxxxxxx UUID from rocminfo")
    rocminfo = Path(os.environ.get("ROCM_PATH") or "/opt/rocm") / "bin" / "rocminfo"
    amd_text = probe([str(rocminfo) if rocminfo.is_file() else "rocminfo"])
    rows = []
    for record in re.split(r"^\s*Agent\s+\d+:?[ \t]*$", amd_text, flags=re.M)[1:]:
        card = {}
        for name, value in re.findall(r"^[ \t]*(Name|Uuid|Marketing Name|Device Type):[ \t]*([^\r\n]*)", record, re.M):
            # rocminfo also prints nested ISA names later in this agent.
            card.setdefault(name, value.strip())
        rows.append(card)
    selected = [row for row in rows if row.get("Uuid", "").strip().lower() == amd.lower()]
    require(len(selected) == 1, "ROCm UUID is stale, missing or duplicated")
    card = selected[0]
    require(card.get("Name", "").strip() == "gfx1101" and card.get("Device Type", "").strip() == "GPU",
            "ROCm UUID does not name a GPU with the compiled gfx1101 instruction set")
    return "GPU-" + card["Uuid"][4:]


def verify_nv_gpu(nv: str) -> tuple[str,str]:
    require(NVIDIA_UUID.fullmatch(nv) is not None, "provide a full NVIDIA GPU UUID from nvidia-smi -L")
    table = csv.reader(probe(["nvidia-smi", "--query-gpu=uuid,name,compute_cap,memory.total,pci.bus_id",
                              "--format=csv,noheader,nounits"]).splitlines(), skipinitialspace=True)
    selected_nv = [[field.strip() for field in row] for row in table if row and row[0].strip().lower() == nv.lower()]
    require(len(selected_nv) == 1, "CUDA UUID is stale, missing or duplicated")
    row = selected_nv[0]
    require(len(row) == 5 and row[2] == "8.6",
            "CUDA UUID does not name a GPU with the compiled sm_86 instruction set")
    require(re.fullmatch(r"[0-9]{1,7}", row[3]) is not None and int(row[3]) > 0,
            "CUDA device memory report is unavailable")
    if int(row[3]) < 11 * 1024:
        print(f"Selected CUDA GPU reports {row[3]} MiB: smaller than the measured 12 GiB board. "
              "Choose a cut using actual placement and scratch budgets; no fit guarantee.", file=sys.stderr)
    return "GPU-" + row[0][4:], row[4]


def gpu_pair(amd: str, nv: str) -> tuple[str,str,str]:
    require(AMD_UUID.fullmatch(amd) is not None, "provide a full GPU-xxxxxxxxxxxxxxxx UUID from rocminfo")
    require(NVIDIA_UUID.fullmatch(nv) is not None, "provide a full NVIDIA GPU UUID from nvidia-smi -L")
    rx=verify_amd_gpu(amd)
    cuda,bdf=verify_nv_gpu(nv)
    return rx,cuda,bdf


def pcie_address(value: str) -> str | None:
    m = PCI_ADDRESS.fullmatch(value)
    if not m or int(m[1], 16) > 0xffff:
        return None
    return f"{int(m[1], 16):04x}:{m[2].lower()}:{m[3].lower()}.{m[4]}"


def read_sys_attr(device: Path, name: str) -> str:
    try:
        with (device / name).open(encoding="ascii") as f:
            value = f.read(128).strip()
        return value
    except (OSError, UnicodeError):
        return ""


def amd_pcie_device(uuid: str) -> Path | None:
    # Match the validated ROCr GPU ID to the kernel's per-device unique ID;
    # never assume card0, HIP ordinal 0 or the first AMD endpoint.
    try:
        matches = []
        for dev in PCI_DEVICES.iterdir():
            if pcie_address(dev.name) != dev.name or read_sys_attr(dev, "vendor") != "0x1002":
                continue
            uid = read_sys_attr(dev, "unique_id").lower().removeprefix("0x")
            if re.fullmatch(r"[0-9a-f]{1,16}", uid) and uid.zfill(16) == uuid[4:].lower():
                matches.append(dev)
        return matches[0] if len(matches) == 1 else None
    except OSError:
        return None


def link_row(role: str, device: Path) -> str:
    def rate(which: str) -> str:
        value = read_sys_attr(device, which + "_link_speed")
        m = re.fullmatch(r"([0-9]{1,3}(?:\.[0-9]+)? GT/s)(?: PCIe)?", value)
        return m[1] if m else "unknown rate"

    def width(which: str) -> str:
        value = read_sys_attr(device, which + "_link_width")
        return "x" + value if re.fullmatch(r"[1-9][0-9]?", value) else "unknown width"

    return (f"  {role} {device.name} current={rate('current')} {width('current')} "
            f"max={rate('max')} {width('max')}")


def encoding_ceiling(rate: str, width: str) -> float | None:
    # PCIe generations 1-5 only, encoding ceiling (decimal GB/s).
    rate_match = re.fullmatch(r"(2\.5|5(?:\.0)?|8(?:\.0)?|16(?:\.0)?|32(?:\.0)?) GT/s(?: PCIe)?", rate)
    if not rate_match or not re.fullmatch(r"[1-9][0-9]?", width) or int(width) > 32:
        return None
    gt = float(rate_match[1])
    return gt * int(width) / 8 * (0.8 if gt <= 5 else 128 / 130)


def path_ceiling(device: Path) -> tuple[float | None, float | None]:
    hops = [device] + [hop for hop in device.parents if pcie_address(hop.name) == hop.name]
    def minimum(which):
        caps = [encoding_ceiling(read_sys_attr(h, which + "_link_speed"),
                                 read_sys_attr(h, which + "_link_width")) for h in hops]
        return min(caps) if all(c is not None for c in caps) else None
    return minimum("current"), minimum("max")


def pcie_report(amd_uuid: str, nv_bus_id: str) -> list[str]:
    address = pcie_address(nv_bus_id)
    nv_dev = PCI_DEVICES / address if address is not None else None
    if nv_dev is not None and read_sys_attr(nv_dev, "vendor") != "0x10de":
        nv_dev = None
    result = ["PCIe/OCuLink snapshot only: idle links may downshift; not a throughput measurement."]
    for role, device in (("AMD", amd_pcie_device(amd_uuid)), ("NVIDIA", nv_dev)):
        try:
            device = device.resolve(strict=True) if device is not None else None
        except (OSError, RuntimeError):
            device = None
        if device is None or pcie_address(device.name) != device.name:
            result.append(f"  {role} PCIe address unavailable or ambiguous")
            continue
        result.append(link_row(role, device))
        for hop in device.parents:
            if pcie_address(hop.name) == hop.name:
                result.append(link_row("upstream", hop))
        current, maximum = path_ceiling(device)
        fmt = lambda n: "unknown" if n is None else f"{n:.3f} GB/s"
        result.append(f"  {role} path encoding-only ceilings, directional: current={fmt(current)} max={fmt(maximum)}")
    return result


def unity_args(base, cwd: Path) -> tuple[dict[str, list[str]], list[str]]:
    require(isinstance(base, list) and bool(base) and all(isinstance(x, str) and x and "\0" not in x for x in base),
            "base config args must be a nonempty string list")
    parsed = {}
    omitted = []
    i = 0
    while i < len(base):
        flag = base[i]
        require(bool(re.fullmatch(r"--[a-z0-9][a-z0-9-]*", flag)),
                f"base args: expected a separate --option at argument {i+1}")
        require(flag not in FORBIDDEN, "use an unsplit Swift base config, not an existing mixed worker config")
        i += 1
        end = i
        while end < len(base) and not base[end].startswith("--"):
            end += 1
        args = base[i:end]
        i = end
        if flag not in VALUE_ARGS | SWITCH_ARGS:
            if flag not in ("--serve", "--mmap-experts"):
                omitted.append(flag)
            continue
        want = int(flag in VALUE_ARGS)
        require(len(args) == want, f"base args: {flag} requires {want} value(s)")
        require(flag not in parsed or flag == "--native-dense-gguf", f"duplicate {flag}")
        if args and flag in FILE_ARGS | {"--pack"}:
            args = [str(path_value(args[0], cwd, flag, directory=flag == "--pack"))]
        parsed.setdefault(flag, []).extend(args)
    return parsed, sorted(set(omitted))


def gguf_set(first: Path) -> list[Path]:
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first.name, re.I)
    if not match:
        return [first]
    prefix, index, count = match.groups()
    require(index == "00001" and 2 <= int(count) <= 32, "--native must identify the first of 2–32 GGUF shards")
    return [path_value(f"{prefix}-{i:05d}-of-{count}.gguf", first.parent, "--native shard")
            for i in range(1, int(count) + 1)]


def header_span(g: GGUFFile, t) -> None:
    n = t.expected_bytes()
    at = g.data_start + t.offset
    require(n is not None and n > 0 and t.offset % g.alignment == 0 and at + n <= g.path.stat().st_size,
            f"invalid or truncated GGUF tensor {t.name} in {g.path}")


def verified_assets(args: dict[str, list[str]]) -> None:
    require({"--pack", "--native", "--ple-gguf"} <= args.keys(), "base needs --pack, --native and separate --ple-gguf")
    pack = Path(args["--pack"][0])
    for name in ("index.txt", "dense.bin", "native_experts.txt"):
        path_value(name, pack, "in-place Swift pack")
    for name in ("experts.bin", "hadamard.txt"):
        require(not (pack / name).exists() and not (pack / name).is_symlink(),
                f"use an in-place Swift pack; {name} would override the native roster")
    paths = gguf_set(Path(args["--native"][0]))
    for flag in ("--native-head-gguf", "--native-dense-gguf"):
        require(all(Path(p) in paths for p in args.get(flag, [])), f"{flag}: only a shard of the same native model is allowed")
    headers = [GGUFFile(p, keep_metadata=lambda k: k in ("general.architecture", "split.no", "split.count",
                       "qwen4exp.block_count", "qwen4exp.nextn_predict_layers", "qwen4exp.embedding_length",
                       "qwen4exp.expert_count", "qwen4exp.expert_used_count")) for p in paths]
    md = headers[0].metadata
    expected = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2048,
                "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8}
    count, mtp = md.get("qwen4exp.block_count"), md.get("qwen4exp.nextn_predict_layers", 0)
    require(all(md.get(k) == v for k, v in expected.items()) and type(count) is int and type(mtp) is int
            and mtp in (0, 1) and count - mtp == 40, "the GGUF does not match native Swift's 40-layer geometry")
    mapping = {}
    for i, g in enumerate(headers):
        require(g.metadata.get("split.count", 1) == len(headers) and g.metadata.get("split.no", 0) == i,
                "native GGUF split metadata does not match the shard filenames")
        for t in g.tensors:
            require(t.name not in mapping, f"duplicate native tensor: {t.name}")
            mapping[t.name] = g, t
    for key, layers in read_json(ROSTER)["gate_up_down_type_to_layers"].items():
        for layer in layers:
            for role, type_id in zip(("gate", "up", "down"), map(int, key.split("/"))):
                name = f"blk.{layer}.ffn_{role}_exps.weight"
                require(name in mapping, f"Swift roster tensor missing: {name}")
                g, t = mapping[name]
                shape = [512, 2048, 256] if role == "down" else [2048, 512, 256]
                require(t.type_id == type_id and t.shape == shape, f"Swift IQ3_XXS roster mismatch: {name}")
                header_span(g, t)
    ple_path = Path(args["--ple-gguf"][0])
    require(ple_path not in paths, "pass the separate Q8_0 PLE GGUF, not a model shard")
    ple = GGUFFile(ple_path, keep_metadata=lambda k: False)
    tables = [t for t in ple.tensors if t.name == "per_layer_token_embd.weight"]
    require(len(tables) == 1 and tables[0].type_id == 8 and len(tables[0].shape) == 2
            and tables[0].shape[0] == 128 and tables[0].shape[1] > 0, "expected the separate Swift Q8_0 128-wide PLE table")
    header_span(ple, tables[0])


def convert(base: Path, hip: Path, cuda: Path, cut: int, amd: str, nv: str, port: int):
    require(2 <= cut <= 39, "--front-layers must be 2–39 (one or more Swift layers remain on AMD)")
    require(1 <= port <= 65535, "--port must be 1–65535")
    require(not hip.samefile(cuda), "HIP host and CUDA front must be different executables, not aliases or hard links")
    cfg = read_json(base)
    require(isinstance(cfg, dict) and cfg.get("backend") == "hip", 'base config must be a verified single-card "backend": "hip" run config')
    require(not any(cfg.get(k) for k in ("replicas", "split_serve", "split_engine")), "base config is already split or replicated")
    cwd = path_value(cfg.get("cwd", str(base.parent)), base.parent, "base.cwd", directory=True)
    args, omitted = unity_args(cfg.get("args"), cwd)
    for flag in ("--max-context", "--prefill"):
        if flag not in args:
            require(flag != "--max-context", "base args must record the intended --max-context")
            continue
        value = args[flag][0]
        require((flag == "--prefill" and value == "auto") or
                re.fullmatch(r"[0-9]{1,7}", value) and 1 <= int(value) <= (1048576 if flag == "--max-context" else 65280),
                f"unsupported {flag} for mixed Swift")
    verified_assets(args)
    model = cfg.get("model_name", "swift")
    require(isinstance(model, str) and 0 < len(model) <= 128 and not re.search(r"[\x00-\x1f\x7f]", model),
            "invalid base model_name")
    # Construct only known-safe keys. Never carry through base env/scripts,
    # draft overrides, cached GPU ordinals, local layer split or unsafe I/O.
    out = {
        "backend": "hip",
        "family": "qwen4",
        "arch": "qwen4exp",
        "model_name": model + "-mixed",
        "cwd": str(cwd),
        "exe": str(hip),
        "host": "127.0.0.1",
        "port": port,
        "parallel": 1,
        "mtp": False,
        "drafting": "off",
        "draft_costs": False,
        "fit_max_tokens": False,
        "open_browser": False,
        "env": {
            "ROCR_VISIBLE_DEVICES": amd,
            "STRATA_MIXED_ROCM_UUID": amd,
            "STRATA_MIXED_CUDA_UUID": nv,
            "HSA_ENABLE_SDMA": "0",
            "STRATA_HIP_GRAPH": "0",
            "STRATA_PLE_CP2_PATH": "",
            "STRATA_PLE_RAM_NOPIN": "0",
            "STRATA_PLE_AUTO_RAM": "0",
        },
        "args": [],
    }
    if cfg.get("tokenizer"):
        out["tokenizer"] = str(path_value(cfg["tokenizer"], cwd, "base.tokenizer", directory=True))
    if isinstance(cfg.get("sampling"), dict):
        out["sampling"] = cfg["sampling"]
    for flag, values in args.items():
        if flag == "--native-dense-gguf":
            for value in values:
                out["args"] += [flag, value]
        else:
            out["args"] += [flag, *values]
    out["args"] += ["--serve", "--mmap-experts", "--ple-io", "direct", "--spec", "1",
                    "--suffix-draft", "0", "--pipeline-windows", "0", "--prompt-cache", "0",
                    "--conversation-cache-mib", "0", "--conversation-cache-slots", "0",
                    "--conversation-spill-mib", "0",
                    "--front-exe", str(cuda), "--front-layers", str(cut)]
    return out, omitted


def write_new(path: Path, payload: str) -> None:
    # O_EXCL protects existing configs, including aliases/symlinks. This is
    # called only on explicitly requested output, after all checks passed.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags, 0o600)
    try:
        f = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        path.unlink(missing_ok=True)
        raise
    try:
        with f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Reads local GGUF headers and GPU inventory. No GPU job or model setup is started; "
               "use the capacity planner before choosing a cut. Defaults to JSON on stdout.")
    parser.add_argument("base", type=Path)
    parser.add_argument("--hip-exe", required=True, help="absolute path in a q4_lite gfx1101 mixed build")
    parser.add_argument("--front-exe", required=True, help="absolute path in a separate q4_lite sm_86 CUDA mixed build")
    parser.add_argument("--front-layers", required=True, type=int, help="2–39 native Swift layers on CUDA")
    parser.add_argument("--rocm-uuid", required=True, help="full UUID of the RX 7800 XT from rocminfo")
    parser.add_argument("--cuda-uuid", required=True, help="full UUID of the RTX 3060 from nvidia-smi -L")
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--serial-prefill", action="store_true",
                        help="use one synchronous front RPC and one registered prompt buffer; do not combine with read-ahead")
    parser.add_argument("--pcie-report", action="store_true",
                        help="report the selected endpoints and their visible upstream link states to stderr")
    parser.add_argument("--output", type=Path, help="write a new config file; never overwrites an existing path")
    a = parser.parse_args(argv)
    try:
        require(sys.platform == "linux", "mixed Swift requires Linux")
        base = a.base.expanduser().resolve(strict=True)
        output = a.output.expanduser().absolute() if a.output is not None else None
        if output is not None:
            require(not output.exists() and not output.is_symlink(), f"output already exists: {output}")
        require(2 <= a.front_layers <= 39, "--front-layers must be 2–39 (one or more Swift layers remain on AMD)")
        require(1 <= a.port <= 65535, "--port must be 1–65535")
        hip, cuda = build_exe(a.hip_exe, "hip"), build_exe(a.front_exe, "cuda")
        amd, nv, nv_bus_id = gpu_pair(a.rocm_uuid, a.cuda_uuid)
        out, removed = convert(base, hip, cuda, a.front_layers, amd, nv, a.port)
        if a.serial_prefill:
            out["env"]["STRATA_MIXED_PF_SERIAL"] = "1"
            out["env"]["STRATA_MIXED_PF_AHEAD"] = "0"
        payload = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if output is None:
            sys.stdout.write(payload)
        else:
            write_new(output, payload)
            print(output)
        print("Mixed v1: serial text only. Base settings and files were not changed; no fit/speed claims.",
              file=sys.stderr)
        print("Base process env, GPU numbering, launch hooks and runtime overrides were not carried over.",
              file=sys.stderr)
        if removed:
            print("Base engine flags omitted: " + ", ".join(removed), file=sys.stderr)
        if a.pcie_report:
            for line in pcie_report(amd, nv_bus_id):
                print(line, file=sys.stderr)
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired, RuntimeError) as e:
        print(f"strata_mixed_native_config: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
