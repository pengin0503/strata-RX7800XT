#!/usr/bin/env python3
"""Audit real gfx1101 HIP objects. This is static resource evidence, NOT throughput."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


FIELDS = (
    "vgpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size",
    "vgpr_spill_count", "sgpr_spill_count", "wavefront_size", "max_flat_workgroup_size",
    "kernarg_segment_size",
)
KERNELS = {
    "sampler": ("sampler_split_part_kernel_plain", "sampler_split_part_kernel"),
    "verify_kernels": ("guarded_argmax_rows_kernel", "argmax_rows_kernel", "logits_nonfinite_kernel"),
}


GDN_BASES = {
    "gdn_fused_commit_kernel": ("gdn_step_commit_layers_kernel",),
    "gdn_rolling_commit_kernel<true>": ("gdn_step_commit_layers_kernel",),
    "gdn_rolling_commit_kernel<false>": ("gdn_step_commit_kernel<false>",
                                        "gdn_state_replay_kernel<8>", "gdn_state_replay_kernel<16>"),
}
GDN_KERNELS = {"verify_kernels": tuple(GDN_BASES) + tuple(dict.fromkeys(n for v in GDN_BASES.values() for n in v))}


def signature(name):
    # Only the known one-argument template specializations, not other
    # instantiations like the debug kernel or a different window cap.
    base, _, suffix = name.partition("<")
    template = {"": "", "true>": "ILb1EE", "false>": "ILb0EE",
                "8>": "ILi8EE", "16>": "ILi16EE"}[suffix]
    return f"{len(base)}{base}{template}E"


def parse(notes, names):
    if not re.search(r"^amdhsa\.target:\s+[^\n]*-gfx1101(?:\s|:|$)", notes, re.M):
        raise ValueError("missing gfx1101 target")
    found = {}
    for block in notes.split("  - .args:")[1:]:
        symbol = re.search(r"\.name:\s+(\S+)", block)
        if not symbol:
            continue
        # Match exact unqualified Itanium name, not the generic prefix of plain.
        for name in names:
            if signature(name) not in symbol[1]:
                continue
            if name in found:
                raise ValueError(f"ambiguous kernel {name}")
            stats = {}
            for key in FIELDS:
                match = re.search(rf"\.{key}:\s+(\d+)", block)
                if not match:
                    raise ValueError(f"missing {name}.{key}")
                stats[key] = int(match[1])
            found[name] = stats
    if set(names) != set(found):
        raise ValueError(f"missing kernels: {sorted(set(names) - set(found))}")
    return found


def resource_report(build, llvm, kernels=KERNELS):
    stats = {}
    for unit, names in kernels.items():
        objects = [build / "CMakeFiles" / f"{target}.dir/src/kernels/cuda/{unit}.cu.o"
                   for target in ("strata_head_kernels", "strata_kernels")]
        obj, = [p for p in objects if p.is_file()]
        # llvm-objdump can materialize images next to its input. Never
        # pollute the build or read a stale code object from an older run.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(obj, Path(tmp) / "unit.o")
            subprocess.run([llvm / "llvm-objdump", "--offloading", "unit.o"], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL)
            image, = Path(tmp).glob("unit.o*gfx1101*")
            notes = subprocess.check_output([llvm / "llvm-readelf", "--notes", image], text=True)
        stats.update(parse(notes, names))
    return stats


def audit(stats, gdn=False):
    for name, data in stats.items():
        if data["wavefront_size"] != 32 or data["vgpr_count"] <= 0:
            raise ValueError(f"{name}: expected Wave32 resource metadata")
        if any(data[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size")):
            raise ValueError(f"{name}: spill or private scratch")
    if gdn:
        for candidate, baselines in GDN_BASES.items():
            for old in baselines:
                a, b = stats[old], stats[candidate]
                if a["max_flat_workgroup_size"] != 128 or b["max_flat_workgroup_size"] != 128:
                    raise ValueError(f"{candidate}: expected 128-thread limit")
                for field in ("vgpr_count", "group_segment_fixed_size"):
                    if b[field] >= a[field]:
                        raise ValueError(f"{candidate}: no {field} reduction vs {old}")
        return
    plain, generic = (stats[k] for k in KERNELS["sampler"])
    if plain["max_flat_workgroup_size"] != generic["max_flat_workgroup_size"]:
        raise ValueError("different sampler workgroup bounds")
    if plain["vgpr_count"] >= generic["vgpr_count"]:
        raise ValueError("no VGPR reduction on this toolchain")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path, help="single-config Release CMake build directory")
    cli.add_argument("--llvm-bin", type=Path, required=True, help="ROCm LLVM bin directory")
    cli.add_argument("--gdn", action="store_true", help="audit rolling commit vs 8/16 replay and both commit paths")
    args = cli.parse_args()
    try:
        report = resource_report(args.build.resolve(), args.llvm_bin.resolve(),
                                 GDN_KERNELS if args.gdn else KERNELS)
        print(json.dumps(report, indent=2, sort_keys=True))
        audit(report, args.gdn)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        cli.exit(1, f"resource audit failed: {error}\n")
