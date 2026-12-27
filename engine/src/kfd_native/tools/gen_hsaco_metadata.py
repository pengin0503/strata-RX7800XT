#!/usr/bin/env python3
"""Offline build-time codegen: parses NT_AMDGPU_METADATA from gfx1101 .hsaco ELFs
via llvm-readobj --notes and emits a pure C++23 constexpr header (zero runtime reflection)."""
import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

GFX1101_MAX_LDS_BYTES = 32768
GFX1101_WAVEFRONT_SIZE = 32


def parse_simple_yaml_kernels(yaml_text: str) -> list[dict]:
    """Dependency-free parser for llvm-readobj AMDHSA COv5 amdhsa.kernels YAML."""
    kernels: list[dict] = []
    cur = None
    in_args = False
    cur_arg = None

    def flush_arg():
        nonlocal cur_arg
        if cur is not None and cur_arg is not None:
            vk = cur_arg.get(".value_kind", "")
            if vk.startswith("hidden_"):
                cur["has_hidden_args"] = True
            else:
                cur["explicit_args"].append(cur_arg)
            cur_arg = None

    for raw in yaml_text.splitlines():
        line = raw.rstrip()
        if line.startswith("  - .") or line.startswith("- ."):
            flush_arg()
            if cur is not None:
                kernels.append(cur)
            cur = {"explicit_args": [], "has_hidden_args": False}
            kv = line.split("- ", 1)[1]
            # llvm-readobj normally starts a kernel with "- .args:".
            in_args = kv.strip() == ".args:"
            if ":" in kv:
                k, v = kv.split(":", 1)
                cur[k.strip()] = v.strip().strip("'\"")
            continue
        if cur is None:
            continue
        stripped = line.strip()
        if stripped == ".args:":
            in_args = True
            continue
        if in_args and stripped.startswith("- ."):
            flush_arg()
            cur_arg = {}
            kv = stripped[2:]
            if ":" in kv:
                k, v = kv.split(":", 1)
                cur_arg[k.strip()] = v.strip().strip("'\"")
            continue
        if in_args and cur_arg is not None and ":" in stripped and line.startswith("      "):
            k, v = stripped.split(":", 1)
            cur_arg[k.strip()] = v.strip().strip("'\"")
            continue
        if ":" in stripped:
            flush_arg()
            in_args = False
            k, v = stripped.split(":", 1)
            cur[k.strip()] = v.strip().strip("'\"")

    flush_arg()
    if cur is not None:
        kernels.append(cur)
    return kernels


def extract_kernels(llvm_readobj: str, hsaco: pathlib.Path) -> list[dict]:
    out = subprocess.check_output([llvm_readobj, "--notes", str(hsaco)], text=True)
    m = re.search(r"(---\s*\namdhsa\.kernels:.*?\n\.\.\.)", out, re.DOTALL)
    if not m:
        raise ValueError(f"{hsaco}: no complete AMDHSA kernel metadata note")
    metadata = m.group(1)
    if not re.search(
            r"""^amdhsa\.target:\s*['"]?(?:amdgcn-amd-amdhsa--|amdgpu11\.01-amd-amdhsa-unknown-)gfx1101(?:[:'"\s]|$)""",
            metadata, re.MULTILINE):
        raise ValueError(f"{hsaco}: missing or incompatible gfx1101 target")
    parsed = parse_simple_yaml_kernels(metadata)
    if not parsed:
        raise ValueError(f"{hsaco}: empty AMDHSA kernel list")
    out_list = []
    for k in parsed:
        sym = k.get(".symbol", "")
        for field in (".symbol", ".kernarg_segment_size", ".kernarg_segment_align",
                      ".group_segment_fixed_size", ".private_segment_fixed_size", ".wavefront_size"):
            if not k.get(field):
                raise ValueError(f"{hsaco}: kernel {sym!r} missing {field}")
        out_list.append({
            "hsaco_file": hsaco.name,
            "symbol": sym,
            "kernarg_size": int(k[".kernarg_segment_size"]),
            "kernarg_align": int(k[".kernarg_segment_align"]),
            "static_lds_bytes": int(k[".group_segment_fixed_size"]),
            "scratch_bytes": int(k[".private_segment_fixed_size"]),
            "vgpr_count": int(k.get(".vgpr_count", 0)),
            "sgpr_count": int(k.get(".sgpr_count", 0)),
            "wavefront_size": int(k[".wavefront_size"]),
            "has_hidden_args": bool(k.get("has_hidden_args", False)),
        })
    return out_list



def validate_strict_gfx1101(kernels: list[dict]) -> list[str]:
    """Fail-closed static audit for RX 7800 XT (gfx1101) Native KFD HSACO metadata."""
    if not kernels:
        return ["No gfx1101 kernels to verify"]
    errors: list[str] = []
    for k in kernels:
        sym = k.get("symbol", "<unknown>")
        hsaco = k.get("hsaco_file", "<unknown>")
        if int(k.get("scratch_bytes", 0)) != 0:
            errors.append(
                f"{hsaco}:{sym}: private_segment_fixed_size={k['scratch_bytes']} != 0 (0-scratch invariant violated)"
            )
        if int(k.get("static_lds_bytes", 0)) > GFX1101_MAX_LDS_BYTES:
            errors.append(
                f"{hsaco}:{sym}: group_segment_fixed_size={k['static_lds_bytes']} > {GFX1101_MAX_LDS_BYTES}"
            )
        if int(k.get("wavefront_size", 0)) != GFX1101_WAVEFRONT_SIZE:
            errors.append(
                f"{hsaco}:{sym}: wavefront_size={k['wavefront_size']} != {GFX1101_WAVEFRONT_SIZE}"
            )
    return errors


def emit_header(kernels: list[dict], out_path: pathlib.Path) -> None:
    lines = [
        "#pragma once",
        "// AUTO-GENERATED by engine/src/kfd_native/tools/gen_hsaco_metadata.py",
        "#include <array>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace strata::kfd::hsaco_meta {",
        "",
        "struct KernelMeta {",
        "    std::string_view hsaco_file;",
        "    std::string_view symbol;",
        "    uint32_t kernarg_size;",
        "    uint32_t kernarg_align;",
        "    uint32_t static_lds_bytes;",
        "    uint32_t scratch_bytes;",
        "    uint16_t vgpr_count;",
        "    uint16_t sgpr_count;",
        "    uint8_t  wavefront_size;",
        "    bool     has_hidden_args;",
        "};",
        "",
        f"inline constexpr std::array<KernelMeta, {len(kernels)}> kAllKernels = {{{{",
    ]
    for k in kernels:
        lines.append(
            f'    {{"{k["hsaco_file"]}", "{k["symbol"]}", '
            f'{k["kernarg_size"]}u, {k["kernarg_align"]}u, '
            f'{k["static_lds_bytes"]}u, {k["scratch_bytes"]}u, '
            f'{k["vgpr_count"]}u, {k["sgpr_count"]}u, '
            f'{k["wavefront_size"]}u, {"true" if k["has_hidden_args"] else "false"}}},'
        )
    max_lds = max((int(k["static_lds_bytes"]) for k in kernels), default=0)
    max_priv = max((int(k["scratch_bytes"]) for k in kernels), default=0)
    lines += [
        "}};",
        "",
        f"inline constexpr uint32_t kHsacoKernelCount     = {len(kernels)}u;",
        f"inline constexpr uint32_t kHsacoMaxLdsBytes     = {max_lds}u;",
        f"inline constexpr uint32_t kHsacoMaxPrivateBytes = {max_priv}u;",
        "",
        "} // namespace strata::kfd::hsaco_meta",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_self_test() -> int:
    good = [
        {
            "hsaco_file": "glimmer_attention_gfx1101.gfx1101.hsaco",
            "symbol": "qknorm_rope_tree32_kernel",
            "kernarg_size": 128,
            "kernarg_align": 8,
            "static_lds_bytes": 0,
            "scratch_bytes": 0,
            "vgpr_count": 48,
            "sgpr_count": 40,
            "wavefront_size": 32,
            "has_hidden_args": True,
        },
        {
            "hsaco_file": "glimmer_attention_gfx1101.gfx1101.hsaco",
            "symbol": "glimmer_shared_row_attn_split64_f16_kernel",
            "kernarg_size": 120,
            "kernarg_align": 8,
            "static_lds_bytes": 10496,
            "scratch_bytes": 0,
            "vgpr_count": 96,
            "sgpr_count": 48,
            "wavefront_size": 32,
            "has_hidden_args": True,
        },
    ]
    assert validate_strict_gfx1101(good) == [], "Expected valid kernels to pass strict gfx1101 check"
    bad_scratch = [{**good[0], "scratch_bytes": 16}]
    bad_lds = [{**good[0], "static_lds_bytes": 32769}]
    bad_wave = [{**good[0], "wavefront_size": 64}]
    assert len(validate_strict_gfx1101(bad_scratch)) == 1
    assert len(validate_strict_gfx1101(bad_lds)) == 1
    assert len(validate_strict_gfx1101(bad_wave)) == 1
    with tempfile.TemporaryDirectory() as td:
        hdr = pathlib.Path(td) / "glimmer_hsaco_metadata_gen.hpp"
        emit_header(good, hdr)
        text = hdr.read_text(encoding="utf-8")
        assert "qknorm_rope_tree32_kernel" in text
        assert "kHsacoKernelCount     = 2u;" in text
        assert "kHsacoMaxLdsBytes     = 10496u;" in text
        assert "kHsacoMaxPrivateBytes = 0u;" in text
    print("[PASS] gen_hsaco_metadata.py --self-test (strict gfx1101 + emit_header)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run hardware-free self-test without llvm-readobj")
    ap.add_argument("--llvm-readobj", default=None)
    ap.add_argument("--output", default=None, type=pathlib.Path)
    ap.add_argument("--strict-gfx1101", action="store_true", help="Fail if any kernel violates 0-scratch, <=32KiB LDS, or Wave32")
    ap.add_argument("hsacos", nargs="*", type=pathlib.Path)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.llvm_readobj or args.output is None or not args.hsacos:
        ap.error("--llvm-readobj, --output, and at least one hsaco are required unless --self-test is passed")
    all_k: list[dict] = []
    for h in args.hsacos:
        try:
            all_k.extend(extract_kernels(args.llvm_readobj, h))
        except ValueError as exc:
            ap.error(str(exc))
    if args.strict_gfx1101:
        errs = validate_strict_gfx1101(all_k)
        if errs:
            for e in errs:
                print(f"[gen_hsaco_metadata] STRICT_GFX1101_FAIL: {e}", file=sys.stderr)
            return 2
    emit_header(all_k, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
