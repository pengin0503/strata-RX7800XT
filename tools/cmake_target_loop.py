#!/usr/bin/env python3
"""Guarded target-scoped CMake build: skip explicit configure only on intact evidence.

CMake's own dependency checks still run on every requested build. No binary or
object is reused on the strength of a timing record or Git timestamp.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import tempfile

STAMP=".strata_target_loop.json"
LOCK=".strata_target_loop.lock"
COMPILERS=("CMAKE_C_COMPILER","CMAKE_CXX_COMPILER","CMAKE_CUDA_COMPILER","CMAKE_HIP_COMPILER",
           "CMAKE_CUDA_HOST_COMPILER","STRATA_OFFLINE_HIPCLANG","STRATA_LLVM_READOBJ",
           "CMAKE_LINKER","CMAKE_AR","CMAKE_RANLIB",
           "CMAKE_C_COMPILER_LAUNCHER","CMAKE_CXX_COMPILER_LAUNCHER",
           "CMAKE_CUDA_COMPILER_LAUNCHER","CMAKE_HIP_COMPILER_LAUNCHER")
INITIAL_ENV=("CC","CXX","CUDACXX","HIPCXX","HIP_PATH","ROCM_PATH","HIP_CLANG_PATH",
             "CUDA_HOME","CUDA_PATH","CMAKE_TOOLCHAIN_FILE","CMAKE_PREFIX_PATH",
             "CFLAGS","CXXFLAGS","HIPFLAGS","CUDAFLAGS","LDFLAGS")
CONFIG_ENV=(*INITIAL_ENV,"PATH","LD_LIBRARY_PATH")


def cache_snapshot(build,source):
    path=build/"CMakeCache.txt"
    if not path.is_file(): return None
    raw=path.read_bytes()
    values={}
    for line in raw.decode("utf-8").splitlines():
        m=re.fullmatch(r"([^:/][^:]*):[^=]+=(.*)",line)
        if m and not line.startswith(("//","#")):
            values[m[1]]=m[2]
    if values.get("CMAKE_HOME_DIRECTORY")!=str(source) or values.get("CMAKE_CACHEFILE_DIR")!=str(build):
        raise ValueError("build directory belongs to another source or location; use the correct build directory")
    toolchain={}
    for name in COMPILERS:
        p=values.get(name)
        if not p or p.endswith("-NOTFOUND"):continue
        # CMake launchers may be a semicolon-separated executable and args.
        # Only the actual executable is a file, while the full selection is
        # already bound by the CMake cache.
        path=Path(p.split(";",1)[0] if name.endswith("_LAUNCHER") else p)
        if not path.is_absolute():
            resolved=shutil.which(p)
            if resolved is None: raise ValueError(f"toolchain {name} unavailable")
            path=Path(resolved)
        st=path.stat()
        toolchain[name]=[str(path.resolve()),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
    return dict(cache_sha256=hashlib.sha256(raw).hexdigest(),values=values,toolchain=toolchain)


def ensure_file_api_query(build):
    q=build/".cmake/api/v1/query/cmakeFiles-v1"
    q.parent.mkdir(parents=True,exist_ok=True)
    if q.exists():
        if not q.is_file() or q.is_symlink():raise ValueError("invalid CMake file API query")
        return False
    q.touch(exist_ok=False)
    return True


def configure_inputs(build,source):
    """Read CMake's declared actual configure inputs, not a source-tree scan.

    File API paths include nested CMakeLists, included/external modules,
    generated CMake files and CMAKE_CONFIGURE_DEPENDS. A stable Linux local
    inode revision catches replacements even when size/mtime are restored.
    Missing or malformed evidence must not authorize a skipped configure.
    """
    reply=build/".cmake/api/v1/reply"
    try:
        indexes=sorted(reply.glob("index-*.json"))
        if not indexes:return None
        index=json.loads(indexes[-1].read_text())
        ref=index["reply"]["cmakeFiles-v1"]
        name=ref["jsonFile"]
        if Path(name).name!=name or not name.startswith("cmakeFiles-v1-"):return None
        doc=json.loads((reply/name).read_text())
        if (doc.get("kind")!="cmakeFiles" or doc.get("version",{}).get("major")!=1
                or doc.get("paths")!={"source":str(source),"build":str(build)}):return None
        stamps={}
        for row in doc["inputs"]:
            path=Path(row["path"])
            if not path.is_absolute():path=source/path
            if path in stamps:continue
            st=path.stat()
            if not stat.S_ISREG(st.st_mode):return None
            stamps[path]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
        if source/"CMakeLists.txt" not in stamps:return None
        # Keep the actual remembered input set and revisions separate from
        # generated file API index names (which may change on reconfigure).
        return {str(path):stamp for path,stamp in sorted(stamps.items())}
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return None


def generated_targets(build):
    """CMake generators publish target directory paths; no new subprocess."""
    try:
        return {Path(row).name.removesuffix(".dir") for row in
                (build/"CMakeFiles/TargetDirectories.txt").read_text().splitlines()
                if row.endswith(".dir")}
    except OSError:
        return set()


def read_stamp(build):
    try:
        value=json.loads((build/STAMP).read_text())
        return value if isinstance(value,dict) and value.get("version")==1 else None
    except (OSError,ValueError): return None


def write_stamp(build,doc):
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",dir=build,delete=False) as f:
            tmp=Path(f.name);json.dump(doc,f,sort_keys=True)
        os.replace(tmp,build/STAMP)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def define_values(defines):
    result={}
    for expression in defines:
        m=re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(?::[A-Za-z]+)?=(.*)",expression)
        if m is None:raise ValueError(f"expected CMake definition KEY=VALUE: {expression!r}")
        result[m[1]]=m[2]
    return result


def matching_defines(values,want):
    return all(values.get(k)==v for k,v in want.items())


def run(source,build,defines,targets,jobs,force=False,launch=subprocess.run):
    source=Path(source).resolve();build=Path(build).resolve()
    if not (source/"CMakeLists.txt").is_file():raise ValueError("source has no CMakeLists.txt")
    if build==source:raise ValueError("out-of-source build required")
    if jobs<1 or not targets or any(not re.fullmatch(r"[A-Za-z0-9_.+-]+",t) or t.startswith("-") for t in targets):
        raise ValueError("positive jobs and explicit target names required")
    targets=list(dict.fromkeys(targets))
    want=define_values(defines)
    build.mkdir(parents=True,exist_ok=True)
    def invoke(argv):
        print("+ "+shlex.join(argv),flush=True)
        result=launch(argv,check=False)
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode,argv)
    with (build/LOCK).open("a+") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError("build directory is busy; another guarded build is running") from None
        snap=cache_snapshot(build,source)
        stamp=read_stamp(build)
        new_query=ensure_file_api_query(build)
        inputs=configure_inputs(build,source) if snap and not new_query else None
        # GNU Make parses its target list before running CMake's regeneration
        # rule. A new target in a changed top-level CMakeLists can otherwise
        # fail on the first multi-target invocation even after regenerating.
        source_cmake=hashlib.sha256((source/"CMakeLists.txt").read_bytes()).hexdigest()
        initial={k:os.environ.get(k) for k in INITIAL_ENV}
        config={k:os.environ.get(k) for k in CONFIG_ENV}
        # Keep a stable cache on a warm build. Changing effective compiler
        # binaries / selection variables warrants a new directory, not silent
        # reuse of object files built by the old compiler.
        if snap and stamp:
            if stamp.get("initial_env")!=initial:
                raise ValueError("toolchain selection environment changed; use a new build directory")
            prior=stamp.get("toolchain") or {}
            if any(snap["toolchain"].get(k)!=v for k,v in prior.items()):
                raise ValueError("toolchain executable changed; use a new build directory")
        known_targets=generated_targets(build)|set(stamp.get("built_targets",[])) if stamp else generated_targets(build)
        matching=bool(snap and stamp and inputs is not None and set(targets)<=known_targets
                      and stamp.get("configure_inputs")==inputs
                      and stamp.get("cache_sha256")==snap["cache_sha256"]
                      and stamp.get("source_cmake_sha256")==source_cmake
                      and stamp.get("defines")==defines and stamp.get("config_env")==config
                      and matching_defines(snap["values"],want))
        configure=int(force or not matching)
        if configure:
            gen=["-G","Ninja"] if snap is None and shutil.which("ninja") else []
            invoke(["cmake","-S",str(source),"-B",str(build),*gen,*("-D"+d for d in defines)])
            snap=cache_snapshot(build,source)
            if snap is None or not matching_defines(snap["values"],want):
                raise ValueError("configured cache does not match requested definitions")
            inputs=configure_inputs(build,source)
            if inputs is None:
                raise ValueError("CMake did not provide complete configure input evidence")
            known_targets=generated_targets(build)
        before=snap["toolchain"]
        invoke(["cmake","--build",str(build),"-j",str(jobs),"--target",*targets])
        after=cache_snapshot(build,source)
        final_inputs=configure_inputs(build,source)
        if final_inputs!=inputs:
            raise ValueError("CMake configure input changed during build; artifact unusable")
        if (after is None or before!=after["toolchain"] or not matching_defines(after["values"],want)
                or hashlib.sha256((source/"CMakeLists.txt").read_bytes()).hexdigest()!=source_cmake):
            raise ValueError("configuration or toolchain changed during build; artifact unusable")
        write_stamp(build,dict(version=1,cache_sha256=after["cache_sha256"],defines=defines,
                               source_cmake_sha256=source_cmake,toolchain=after["toolchain"],
                               configure_inputs=final_inputs,built_targets=sorted(known_targets|set(targets)),
                               initial_env=initial,config_env=config))
        return dict(configure_runs=configure,build_runs=1,targets=targets)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--define",action="append",default=[]);p.add_argument("--target",action="append",required=True)
    p.add_argument("--jobs",type=int,default=os.cpu_count() or 4);p.add_argument("--reconfigure",action="store_true")
    a=p.parse_args(argv)
    try:
        result=run(a.source,a.build_dir,a.define,a.target,a.jobs,a.reconfigure)
        print("[STRATA TARGET BUILD] "+json.dumps(result))
        return 0
    except (OSError,ValueError) as exc:
        p.error(str(exc))
    except subprocess.CalledProcessError as exc:
        return exc.returncode


if __name__=="__main__":
    raise SystemExit(main())
