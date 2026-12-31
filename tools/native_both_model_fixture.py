"""Combined native KFD + SM86 synthetic screening, not dual-model execution."""
from __future__ import annotations
from contextlib import redirect_stdout
from pathlib import Path
import os
import stat
from tools.artifact_fingerprint import stat_identity
import subprocess
import sys

from tools import kfd_model_fixture as kfd, native_cuda_model_fixture as cuda
from tools.native_fixture_registry import standalone_defines


def describe(plan,direct=False,exact=False,share_x=False,gu=False):
    amd=kfd.describe(plan,direct,gu)
    nv=cuda.select(plan,exact,share_x)
    plan["native_cuda_ffn"]=nv
    active_amd={f:s for f,s in amd.items() if s["selected"]}
    active_nv=bool(nv["requested_triplets"])
    targets=list(dict.fromkeys([*(t for s in active_amd.values() for t in s["build_targets"]),
                                *nv["build_targets"]]))
    report=dict(selected_backends=[*(["kfd"] if active_amd else []),*(["native-cuda"] if active_nv else [])],
                build_targets=targets,serial_fixture_execution=True,
                scope="independent selected native synthetic primitives; no mixed-model/placement/speed claim",
                model_supported=False,release_gate_eligible=False)
    plan["native_both"]=report
    return report


def validate_assets(plan,build,backends,direct,gu=False):
    """Refuse a missing second backend artifact before spending first GPU time."""
    executables=[]
    modules=[]
    if "kfd" in backends:
        executables.append(build/kfd.TARGET)
        modules.extend(build/"hsaco"/p for fmt,cfg in kfd.FORMATS.items()
                       if plan[cfg["key"]].get("selected") for p in kfd.fixture_modules(fmt,direct,gu))
    if "native-cuda" in backends:executables.append(build/cuda.TARGET)
    stamps={}
    for p in dict.fromkeys(executables+modules):
        try:
            resolved=p.resolve(strict=True)
            info=p.stat()
            if not stat.S_ISREG(info.st_mode) or build not in resolved.parents or p.resolve(strict=True)!=resolved:
                raise ValueError(f"selected native fixture artifact missing or outside build: {p}")
            stamps[p]=(resolved,stat_identity(info))
        except OSError as exc:
            raise ValueError(f"selected native fixture artifact missing or outside build: {p}") from exc
    if not all(os.access(p,os.X_OK) for p in executables):
        raise ValueError("selected native fixture is not executable")
    return stamps


def run(plan,build,uuid,*,build_selected=False,jobs=4,timeout=600,reuse_dir=None,
        direct=False,exact=False,share_x=False,gu=False):
    from tools.qualification_environment import validate_execution_environment
    validate_execution_environment(os.environ)
    from tools.cmake_target_loop import cache_snapshot,run as target_loop
    from tools.kfd_placement_screen import zero_swap_used
    from tools.kfd_unified_bench import read_pswp,SWAP_COUNTERS
    from tools.strata_mixed_native_config import verify_nv_gpu
    report=describe(plan,direct,exact,share_x,gu)
    backends=report["selected_backends"]
    if not backends:
        report.update(status="NO_MATCHING_NATIVE_PRIMITIVE",current_board_execution_complete=False)
        return 1
    if "native-cuda" in backends and not uuid:
        raise ValueError("native CUDA triplets selected; provide --nvidia-uuid")
    before=read_pswp()
    if not zero_swap_used() or set(before)!=set(SWAP_COUNTERS):
        raise ValueError("swap is in use or observations unavailable")
    amd=kfd.device_identity() if "kfd" in backends else None
    nv=verify_nv_gpu(uuid) if "native-cuda" in backends else None
    stamps={}
    def artifacts_current():
        try:
            return all(p.resolve(strict=True)==resolved and stat_identity(p.stat())==identity
                       for p,(resolved,identity) in stamps.items())
        except OSError:return False
    def stable():
        return (artifacts_current() and zero_swap_used() and read_pswp()==before
                and (amd is None or kfd.device_identity()==amd)
                and (nv is None or verify_nv_gpu(uuid)==nv))
    build=Path(build).resolve()
    snap=cache_snapshot(build,kfd.SOURCE)
    if snap is None:raise ValueError("configure a standalone native fixture build first")
    values=snap["values"]
    if amd is not None and values.get("STRATA_BUILD_OFFLINE_HSACO")!="ON":
        raise ValueError("selected KFD fixtures require STRATA_BUILD_OFFLINE_HSACO=ON")
    if nv is not None and values.get("STRATA_KFD_ENABLE_CUDA_SM86")!="ON":
        raise ValueError("selected SM86 fixtures require STRATA_KFD_ENABLE_CUDA_SM86=ON")
    if build_selected:
        def launch(cmd,**kwargs):return subprocess.run(cmd,stdout=sys.stderr,**kwargs)
        with redirect_stdout(sys.stderr):
            report["incremental_fixture_build"]=target_loop(
                kfd.SOURCE,build,standalone_defines(values),report["build_targets"],jobs,launch=launch)
    rc=0;changed=False
    if not stable():
        report.update(status="NATIVE_ARTIFACT_BOARD_OR_SWAP_CHANGED",current_board_execution_complete=False)
        return 1
    stamps=validate_assets(plan,build,backends,direct,gu)
    for backend in backends:
        if not rc and not stable():
            changed=True
            rc=1
        if rc:
            if backend=="native-cuda":
                plan["native_cuda_ffn"].update(status="NOT_EXECUTED_AFTER_FAILURE",current_board_execution_complete=False)
            continue
        if backend=="kfd":
            rc=kfd.run(plan,build,build_selected=False,jobs=jobs,timeout=timeout,reuse_dir=reuse_dir,direct=direct,gu=gu)
        else:
            rc=cuda.run(plan,build,uuid,build_selected=False,jobs=jobs,timeout=timeout,reuse_dir=reuse_dir,
                        exact=exact,share_x=share_x)
        if not stable():
            changed=True;rc=1
    if changed:
        # Earlier individual receipts may have been valid within their own
        # bounds, but do not call this combined run a board qualification.
        for cfg in kfd.FORMATS.values():
            if plan[cfg["key"]].get("selected"):
                plan[cfg["key"]].update(status="NATIVE_ARTIFACT_BOARD_OR_SWAP_CHANGED",synthetic_receipt_ok=False,
                                       current_board_execution_complete=False)
        if "native-cuda" in backends:
            for row in plan["native_cuda_ffn"].get("results",[]):
                row.update(status="NATIVE_ARTIFACT_BOARD_OR_SWAP_CHANGED",synthetic_receipt_ok=False,current_board_execution_complete=False)
            plan["native_cuda_ffn"].update(status="NATIVE_ARTIFACT_BOARD_OR_SWAP_CHANGED",current_board_execution_complete=False)
    full_amd=all(plan[cfg["key"]].get("current_board_execution_complete") is True
                 for cfg in kfd.FORMATS.values() if plan[cfg["key"]].get("selected"))
    full_nv="native-cuda" not in backends or plan["native_cuda_ffn"].get("current_board_execution_complete") is True
    complete=not rc and full_amd and full_nv
    report.update(status="NATIVE_ARTIFACT_BOARD_OR_SWAP_CHANGED" if changed else
                         "INCOMPLETE_NATIVE_FIXTURE_SCREEN" if rc else
                         "SELECTED_NATIVE_FIXTURES_EXECUTED" if complete else "SELECTED_NATIVE_PRIOR_EVIDENCE_REUSED",
                  current_board_execution_complete=complete)
    return rc
