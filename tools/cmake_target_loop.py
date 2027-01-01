#!/usr/bin/env python3
"""Guarded target-scoped CMake build: skip explicit configure only on intact evidence.

CMake's own dependency checks still run on every requested build. No binary or
object is reused on the strength of a timing record or Git timestamp.
"""
from __future__ import annotations
from contextlib import contextmanager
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

try:
    from .artifact_fingerprint import open_regular,stat_identity
except ImportError:
    from artifact_fingerprint import open_regular,stat_identity

STAMP=".strata_target_loop.json"
LOCK=".strata_target_loop.lock"
COMPILERS=("CMAKE_C_COMPILER","CMAKE_CXX_COMPILER","CMAKE_CUDA_COMPILER","CMAKE_HIP_COMPILER",
           "CMAKE_CUDA_HOST_COMPILER","STRATA_OFFLINE_HIPCLANG","STRATA_LLVM_READOBJ",
           "CMAKE_LINKER","CMAKE_AR","CMAKE_RANLIB","CMAKE_NM","CMAKE_OBJCOPY","CMAKE_OBJDUMP","CMAKE_STRIP",
           "CMAKE_C_COMPILER_AR","CMAKE_CXX_COMPILER_AR","CMAKE_CUDA_COMPILER_AR","CMAKE_HIP_COMPILER_AR",
           "CMAKE_C_COMPILER_RANLIB","CMAKE_CXX_COMPILER_RANLIB","CMAKE_CUDA_COMPILER_RANLIB","CMAKE_HIP_COMPILER_RANLIB",
           "CMAKE_C_COMPILER_LAUNCHER","CMAKE_CXX_COMPILER_LAUNCHER",
           "CMAKE_CUDA_COMPILER_LAUNCHER","CMAKE_HIP_COMPILER_LAUNCHER")
INITIAL_ENV=("CC","CXX","CUDACXX","HIPCXX","HIP_PATH","ROCM_PATH","HIP_CLANG_PATH",
             "CUDA_HOME","CUDA_PATH","CMAKE_TOOLCHAIN_FILE","CMAKE_PREFIX_PATH",
             "CFLAGS","CXXFLAGS","HIPFLAGS","CUDAFLAGS","LDFLAGS","CPATH","C_INCLUDE_PATH","CPLUS_INCLUDE_PATH",
             "LIBRARY_PATH","COMPILER_PATH","GCC_EXEC_PREFIX","HIP_DEVICE_LIB_PATH","ROCM_DEVICE_LIB_PATH",
             "HIPCC_COMPILE_FLAGS_APPEND","HIPCC_LINK_FLAGS_APPEND","CUDAHOSTCXX","NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")
CONFIG_ENV=(*INITIAL_ENV,"PATH","LD_LIBRARY_PATH")


def same_initial_env(old,new):
    # Older stamps omitted fields newly included in the guard. An absent
    # field is compatible with an unset value, never with a new effective value.
    return isinstance(old,dict) and all(old.get(k)==new.get(k) for k in set(old)|set(new))


def stable_bytes(path):
    with open_regular(path) as fd:
        before=stat_identity(os.fstat(fd.fileno()))
        data=fd.read()
        if before!=stat_identity(os.fstat(fd.fileno())) or before!=stat_identity(path.stat()):
            raise ValueError(f"CMake metadata changed while reading: {path}")
    return data


def executable_stamp(spec,name):
    p=spec.split(";",1)[0] if name.endswith("_LAUNCHER") else spec
    path=Path(p)
    if not path.is_absolute():
        resolved=shutil.which(p)
        if resolved is None:raise ValueError(f"toolchain {name} unavailable")
        path=Path(resolved)
    st=path.stat()
    if not stat.S_ISREG(st.st_mode):raise ValueError(f"toolchain {name} is not a regular file")
    return [str(path.resolve(strict=True)),*stat_identity(st)]


def generator_stamps(values,selected_cmake):
    return {k:executable_stamp(p,k) for k,p in
            {"CMAKE_COMMAND":values.get("CMAKE_COMMAND"),"CMAKE_MAKE_PROGRAM":values.get("CMAKE_MAKE_PROGRAM"),
             "selected_cmake":selected_cmake}.items() if p and not p.endswith("-NOTFOUND")}


def lock_file(path):
    fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NONBLOCK|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_uid!=os.getuid():
            raise ValueError("untrusted CMake build lock")
        return os.fdopen(fd,"a+")
    except BaseException:
        os.close(fd);raise


@contextmanager
def build_guard(build):
    """Sibling lock survives --clean; shared by both public build loops."""
    build=Path(build).resolve()
    build.parent.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(str(build).encode()).hexdigest()[:20]
    with lock_file(build.parent/f".strata-build-{key}.lock") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError("build directory is busy; another guarded build is running") from None
        yield


def cache_snapshot(build,source):
    path=build/"CMakeCache.txt"
    if not path.exists() and not path.is_symlink():return None
    if not path.is_file() or path.is_symlink():raise ValueError("CMakeCache.txt must be a regular local file")
    raw=stable_bytes(path)
    values={}
    for line in raw.decode("utf-8").splitlines():
        m=re.fullmatch(r"([^:/][^:]*):[^=]+=(.*)",line)
        if m and not line.startswith(("//","#")):
            if m[1] in values:raise ValueError(f"duplicate CMake cache entry {m[1]}")
            values[m[1]]=m[2]
    if values.get("CMAKE_HOME_DIRECTORY")!=str(source) or values.get("CMAKE_CACHEFILE_DIR")!=str(build):
        raise ValueError("build directory belongs to another source or location; use the correct build directory")
    toolchain={}
    for name in COMPILERS:
        p=values.get(name)
        if not p or p.endswith("-NOTFOUND"):continue
        toolchain[name]=executable_stamp(p,name)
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
        index=json.loads(stable_bytes(indexes[-1]))
        ref=index["reply"]["cmakeFiles-v1"]
        name=ref["jsonFile"]
        if Path(name).name!=name or not name.startswith("cmakeFiles-v1-"):return None
        doc=json.loads(stable_bytes(reply/name))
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
                stable_bytes(build/"CMakeFiles/TargetDirectories.txt").decode().splitlines()
                if row.endswith(".dir")}
    except (OSError,ValueError):
        return set()


def read_stamp(build):
    try:
        value=json.loads(stable_bytes(build/STAMP))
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


def compile_object_targets(source, build, tus):
    """Ask a configured Ninja build for every direct object of each requested TU.

    Never replay command strings or guess a target from a basename. Headers,
    unity/custom builds, missing per-config outputs and unsupported generators
    must use the normal target/integration loop instead of a false success.
    """
    wanted = {p: set() for p in tus}
    try:
        rows = json.loads(stable_bytes(build / "compile_commands.json"))
        if not isinstance(rows, list):
            raise ValueError("invalid compilation database")
        for row in rows:
            wd = Path(row["directory"])
            if not wd.is_absolute():
                raise ValueError("invalid compilation working directory")
            tu = (wd / row["file"]).resolve()
            if tu not in wanted:
                continue
            obj = (wd / row["output"]).resolve().relative_to(build)
            if obj.suffix != ".o" or str(obj).startswith("-"):
                raise ValueError("invalid object output")
            wanted[tu].add(obj.as_posix())
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("no trustworthy per-object compilation database; use --target for this build") from exc
    missing = [str(p.relative_to(source)) for p, owners in wanted.items() if not owners]
    if missing:
        raise ValueError("TU not directly compiled in this configuration: " + ", ".join(missing)
                         + "; use its owning --target (e.g. custom HSACO/unity build)")
    return {str(p.relative_to(source)): sorted(owners) for p, owners in wanted.items()}


def run(source,build,defines,targets,jobs,force=False,launch=subprocess.run,*,tus=()):
    source=Path(source).resolve();build=Path(build).resolve()
    if not (source/"CMakeLists.txt").is_file():raise ValueError("source has no CMakeLists.txt")
    if build==source:raise ValueError("out-of-source build required")
    tus = sorted({(source / p).resolve() for p in tus})
    if any(not p.is_file() or not p.is_relative_to(source) or
           p.suffix.lower() not in {".c", ".cc", ".cpp", ".cxx", ".cu", ".hip"} for p in tus):
        raise ValueError("--tu requires existing translation units under --source; use --target for headers/shared edits")
    if jobs<1 or not (targets or tus) or (targets and tus) or any(not re.fullmatch(r"[A-Za-z0-9_.+-]+",t) or t.startswith("-") for t in targets):
        raise ValueError("positive jobs and explicit target names required")
    targets=list(dict.fromkeys(targets))
    want=define_values(defines)
    enabled_export = {"ON", "TRUE", "YES", "1"}
    if tus and want.get("CMAKE_EXPORT_COMPILE_COMMANDS", "ON").upper() not in enabled_export:
        raise ValueError("--tu requires CMAKE_EXPORT_COMPILE_COMMANDS=ON")
    build.mkdir(parents=True,exist_ok=True)
    selected_cmake=shutil.which("cmake")
    if selected_cmake is None:raise ValueError("cmake unavailable")
    def invoke(argv):
        print("+ "+shlex.join(argv),flush=True)
        result=launch(argv,check=False)
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode,argv)
    with build_guard(build),lock_file(build/LOCK) as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError("build directory is busy; another guarded build is running") from None
        snap=cache_snapshot(build,source)
        if tus and ((snap and snap["values"].get("CMAKE_GENERATOR") != "Ninja")
                    or (snap is None and not shutil.which("ninja"))):
            raise ValueError("--tu needs a single-config Ninja build; use --target for this generator")
        stamp=read_stamp(build)
        new_query=ensure_file_api_query(build)
        inputs=configure_inputs(build,source) if snap and not new_query else None
        # GNU Make parses its target list before running CMake's regeneration
        # rule. A new target in a changed top-level CMakeLists can otherwise
        # fail on the first multi-target invocation even after regenerating.
        source_cmake=hashlib.sha256(stable_bytes(source/"CMakeLists.txt")).hexdigest()
        initial={k:os.environ.get(k) for k in INITIAL_ENV}
        config={k:os.environ.get(k) for k in CONFIG_ENV}
        # Keep a stable cache on a warm build. Changing effective compiler
        # binaries / selection variables warrants a new directory, not silent
        # reuse of object files built by the old compiler.
        if snap and stamp:
            if not same_initial_env(stamp.get("initial_env"),initial):
                raise ValueError("toolchain selection environment changed; use a new build directory")
            prior=stamp.get("toolchain") or {}
            if any(snap["toolchain"].get(k)!=v for k,v in prior.items()):
                raise ValueError("toolchain executable changed; use a new build directory")
        known_targets=generated_targets(build)|set(stamp.get("built_targets",[])) if stamp else generated_targets(build)
        gen_before=generator_stamps(snap["values"],selected_cmake) if snap else None
        matching=bool(snap and stamp and inputs is not None and set(targets)<=known_targets
                      and stamp.get("generator_tools")==gen_before
                      and stamp.get("configure_inputs")==inputs
                      and stamp.get("cache_sha256")==snap["cache_sha256"]
                      and stamp.get("source_cmake_sha256")==source_cmake
                      and stamp.get("defines")==defines and stamp.get("config_env")==config
                      and matching_defines(snap["values"],want))
        export_ready = (snap is not None and
                        snap["values"].get("CMAKE_EXPORT_COMPILE_COMMANDS", "").upper() in enabled_export and
                        (build / "compile_commands.json").is_file())
        configure=int(force or not matching or (bool(tus) and not export_ready))
        if configure:
            gen=["-G","Ninja"] if snap is None and shutil.which("ninja") else []
            export_flag = ["-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"] if tus and "CMAKE_EXPORT_COMPILE_COMMANDS" not in want else []
            invoke([selected_cmake,"-S",str(source),"-B",str(build),*gen,*("-D"+d for d in defines),*export_flag])
            snap=cache_snapshot(build,source)
            if snap is None or not matching_defines(snap["values"],want):
                raise ValueError("configured cache does not match requested definitions")
            inputs=configure_inputs(build,source)
            if inputs is None:
                raise ValueError("CMake did not provide complete configure input evidence")
            known_targets=generated_targets(build)
        owners = {}
        if tus:
            owners = compile_object_targets(source, build, tus)
            targets = sorted({obj for group in owners.values() for obj in group})
        before=snap["toolchain"]
        gen_before=generator_stamps(snap["values"],selected_cmake)
        invoke([selected_cmake,"--build",str(build),"-j",str(jobs),"--target",*targets])
        after=cache_snapshot(build,source)
        final_inputs=configure_inputs(build,source)
        if final_inputs!=inputs:
            raise ValueError("CMake configure input changed during build; artifact unusable")
        if (after is None or before!=after["toolchain"] or gen_before!=generator_stamps(after["values"],selected_cmake)
                or not matching_defines(after["values"],want)
                or hashlib.sha256(stable_bytes(source/"CMakeLists.txt")).hexdigest()!=source_cmake):
            raise ValueError("configuration or toolchain changed during build; artifact unusable")
        write_stamp(build,dict(version=1,cache_sha256=after["cache_sha256"],defines=defines,
                               source_cmake_sha256=source_cmake,toolchain=after["toolchain"],
                               configure_inputs=final_inputs,built_targets=sorted(known_targets if tus else known_targets|set(targets)),
                               initial_env=initial,config_env=config,generator_tools=gen_before))
        return dict(configure_runs=configure,build_runs=1,targets=targets,
                    **({"object_owners": owners, "scope": "direct_objects_only_not_linked_or_run"} if tus else {}))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--define",action="append",default=[])
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--target", action="append", default=[])
    group.add_argument("--tu", action="append", default=[], metavar="SOURCE_FILE",
                       help="Ninja only: build direct objects for this file relative to --source; "
                            "repeatable. Does not link, run tests, or qualify hardware.")
    p.add_argument("--jobs",type=int,default=os.cpu_count() or 4);p.add_argument("--reconfigure",action="store_true")
    a=p.parse_args(argv)
    try:
        result=run(a.source,a.build_dir,a.define,a.target,a.jobs,a.reconfigure,tus=a.tu)
        print("[STRATA TARGET BUILD] "+json.dumps(result))
        return 0
    except (OSError,ValueError) as exc:
        p.error(str(exc))
    except subprocess.CalledProcessError as exc:
        return exc.returncode


if __name__=="__main__":
    raise SystemExit(main())
