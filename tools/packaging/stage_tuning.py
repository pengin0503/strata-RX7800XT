#!/usr/bin/env python3
"""Put the hipBLASLt tuning tables into a staged AMD engine package and record the hipBLASLt version in its BUILD.json.

    python packaging/stage_tuning.py --stage <stage folder> --archs "gfx1200 gfx1201" --rocm <ROCm devel root> [--tables tools/hip]
                                     [--expect gfx1201]

The stage folder is the one packaging/package_engine.py is pointed at. The hipBLASLt version is read from the ROCm tree the package's
libraries come from (include/hipblaslt/hipblaslt-version.h; 1.5.0 is 100500), written to BUILD.json as ``hipblaslt_version``, and every
table of tools/hip for one of --archs and exactly that version is copied to ``<stage>/tuning/``. An architecture without a table keeps plain
hipBLAS: it is listed on stdout, and --expect makes it an error for the ones that must have one. The tables are measured per architecture and
version (docs/AMD_HIP.md, Tuning table); nothing is calibrated or invented here. Windows packages do the same inside tools/hip/package_windows.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "terminal"          # the Terminal's source tree: the same layout as the archive
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "tools"))

from strata_control import hipblaslt_tuning as ht  # noqa: E402


def stage_rocblas(stage_dir: Path, archs: list[str], tables: Path) -> list[str]:
    """The engine chooses only its exact architecture and full rocBLAS build string at runtime."""
    out = stage_dir / ht.TABLE_DIR
    copied = []
    if not tables.is_dir():
        return copied
    for src in sorted(tables.iterdir()):
        match = re.fullmatch(r"(gfx[0-9a-f]+)-rocblas-([0-9][A-Za-z0-9._+-]*)\.txt", src.name)
        if not match or match[1] not in archs or not src.is_file():
            continue
        with src.open(encoding="utf8") as f:
            header = next((s.strip() for s in f if s.strip() and not s.lstrip().startswith("#")), "")
        if header.split() != ["STRATA_ROCBLAS_TUNING_V1", match[1], match[2]]:
            raise SystemExit(f"rocBLAS table header does not match its filename: {src}")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / src.name)
        copied.append(src.name)
    return copied


def stage_strp(stage_dir: Path, selected: Path) -> str:
    """Validate the exact staged bytes, then publish. A profile is never installed implicitly."""
    from strp_nonuniform_gen import validate_strp
    stage_dir.mkdir(parents=True, exist_ok=True)
    name = "qwen4_strp_ranks.bin"
    with tempfile.NamedTemporaryFile(dir=stage_dir, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copyfile(selected, tmp)
        validate_strp(tmp, expect_layers=40, expect_experts=256)
        tmp.replace(stage_dir / name)
    finally:
        tmp.unlink(missing_ok=True)
    return name


def stage(stage_dir: Path, archs: list[str], version: int | None, tables: Path, expect: list[str]) -> list[str]:
    if version is None:
        raise SystemExit("cannot read the hipBLASLt version of this ROCm tree (include/hipblaslt/hipblaslt-version.h): "
                         "an AMD package must record hipblaslt_version")
    info = stage_dir / "BUILD.json"
    meta = json.loads(info.read_text(encoding="utf-8-sig")) if info.is_file() else {}
    meta["hipblaslt_version"] = version
    info.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(info.parent), prefix=".BUILD.json.", suffix=".tmp", delete=False) as fh:
            tmp_path = fh.name
            fh.write(json.dumps(meta, indent=1) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, info)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    copied = ht.stage_tables(stage_dir, archs, version, tables)
    left = ht.missing_report(archs, version, tables)
    for arch, have in left.items():
        print(f"no hipBLASLt table for {arch} with hipBLASLt {version} (the repo has: {', '.join(map(str, have)) or 'none'}): plain hipBLAS there")
    bad = [a for a in expect if a in left]
    if bad:
        raise SystemExit(f"required tables are missing for {', '.join(bad)} at hipBLASLt {version}")
    copied.extend(stage_rocblas(stage_dir, archs, tables))
    return copied


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--archs", required=True, help="space, comma or semicolon separated")
    ap.add_argument("--rocm", type=Path, help="the ROCm devel root (its include/hipblaslt/hipblaslt-version.h)")
    ap.add_argument("--version", type=int, help="the hipBLASLt version number (100500), instead of --rocm")
    ap.add_argument("--tables", type=Path, default=ROOT / "tools" / "hip")
    ap.add_argument("--expect", default="", help="architectures that must have a table (an error when one is missing)")
    ap.add_argument("--strp-profile", type=Path, help="also stage this calibrated Qwen4 40x256 STRP profile (opt-in)")
    a = ap.parse_args(argv)
    archs = [x for x in re.split(r"[;, ]+", a.archs) if x]
    version = a.version if a.version else ht.version_from_header(a.rocm) if a.rocm else None
    copied = stage(a.stage, archs, version, a.tables, [x for x in re.split(r"[;, ]+", a.expect) if x])
    if a.strp_profile is not None:
        copied.append(stage_strp(a.stage, a.strp_profile))
    print(f"AMD package (hipBLASLt {version}): " + (", ".join(copied) if copied else "no tuning tables in this package"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
