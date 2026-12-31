"""Opt-in same-boot reuse of prior synthetic fixture receipts, never speed/qualification."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from tools.artifact_fingerprint import fingerprint_many, Fingerprint, stat_identity

KEY=re.compile(r"[0-9a-f]{64}")
MAX_RECEIPT=4*1024*1024


def _path_stamp(path):
    try:
        return (str(path.resolve(strict=True)),stat_identity(path.stat()))
    except FileNotFoundError:
        return None


def _watch_paths(paths):
    """Watch search directories, symlink targets, and loader index revisions."""
    expanded=set(map(Path,paths))
    expanded.update((Path("/etc/ld.so.cache"),Path("/etc/ld.so.preload")))
    for path in tuple(expanded):
        if path.is_dir():
            expanded.add(path.resolve(strict=True))
            # glibc can choose a faster CPU-specific variant before the base.
            # Include even absent hwcaps dirs so a newly installed one fails closed.
            cap=path/"glibc-hwcaps"
            expanded.add(cap)
            if cap.is_dir():expanded.update(p for p in cap.iterdir() if p.is_dir())
    return [(p,_path_stamp(p)) for p in sorted(expanded)]


def _watch_current(watched):
    try:return all(_path_stamp(path)==stamp for path,stamp in watched)
    except OSError:return False


class DependencyInventory(list):
    def __init__(self,files,watched):
        super().__init__(files)
        self.watched=watched


def add_explicit_dependencies(deps,extra,env):
    paths=[*deps,*extra]
    watched=getattr(deps,"watched",None)
    if watched is None:
        watched=_watch_paths([Path(p).parent for p in deps]+
                             [Path(d) for d in env.get("LD_LIBRARY_PATH","").split(":") if d])
    return DependencyInventory(paths,watched)


@dataclass
class Identity:
    key:str
    files:list[tuple[Path,Fingerprint]]
    watched:list

    def current(self):
        return all(fp.still_current(path) for path,fp in self.files) and self.loader_current()

    def loader_current(self):
        return _watch_current(self.watched)


@dataclass
class IdentityTemplate:
    files:list
    watched:list
    suffix:str

    def make(self,args):
        # argv sorts before all other v2 fields. Keep EXACT existing key
        # bytes, without serializing full env/dependency evidence per shape.
        raw='{"argv": '+json.dumps(args,sort_keys=True)+', '+self.suffix
        return Identity(hashlib.sha256(raw.encode()).hexdigest(),self.files,self.watched)


def identity_template(exe,env,cwd,backend,gpu,boot,deps,known=None):
    """Validate common input identity once for multiple related trial keys."""
    known={} if known is None else known
    paths=list(dict.fromkeys([Path(exe),*sorted(set(map(Path,deps)))]))
    for path in paths:
        if path in known and not known[path].still_current(path):
            raise OSError(f"fixture dependency changed during run: {path}")
    missing=[p for p in paths if p not in known]
    if missing:
        memo={fp.identity:fp for fp in known.values()}
        known.update(zip(missing,fingerprint_many(missing,memo=memo)))
    files=[(path,known[path]) for path in paths]
    if not all(fp.still_current(path) for path,fp in files):
        raise OSError("fixture dependencies changed while preparing receipt keys")
    watched=getattr(deps,"watched",None)
    if watched is None:
        watched=_watch_paths([p.parent for p in paths[1:]]+
                             [Path(d) for d in env.get("LD_LIBRARY_PATH","").split(":") if d])
    if not _watch_current(watched):
        raise OSError("loader search directories changed after dependency discovery")
    payload=dict(version=2,env=env,cwd=str(cwd),backend=backend,gpu=gpu,boot=boot,
                 files=[(str(p),f.sha256) for p,f in files],
                 loader=[(str(p),stamp) for p,stamp in watched])
    return IdentityTemplate(files,watched,json.dumps(payload,sort_keys=True)[1:])


def identity(exe,args,env,cwd,backend,gpu,boot,deps,known=None):
    """Exact recorded inputs; digest-only env, no credentials in the cache."""
    return identity_template(exe,env,cwd,backend,gpu,boot,deps,known).make(args)


def _elf_search_dirs(paths,env):
    """Batch readelf; retain each dependency's own ORIGIN and search paths."""
    dirs={Path(d) for d in env.get("LD_LIBRARY_PATH","").split(":") if d}
    paths=list(dict.fromkeys(map(Path,paths)))
    for offset in range(0,len(paths),64):
        group=paths[offset:offset+64]
        # Physical fixture paths with ambiguous output labels cannot support
        # reuse. Inference/fixture execution itself remains available.
        if any("\n" in str(p) or "\r" in str(p) for p in group):
            raise ValueError("ambiguous ELF filename")
        output=subprocess.run(["/usr/bin/readelf","-d","--",*map(str,group)],env=env,
                              capture_output=True,text=True,timeout=10,check=True).stdout
        path=group[0] if len(group)==1 else None
        seen={path} if path is not None else set()
        expected=set(group)
        for line in output.splitlines():
            if line.startswith("File: "):
                path=Path(line[6:])
                if path not in expected or path in seen:
                    raise ValueError("ambiguous batched ELF inventory")
                seen.add(path)
                continue
            if "(RUNPATH)" not in line and "(RPATH)" not in line:continue
            match=re.search(r"\[([^\]]*)\]",line)
            if not match or path is None:raise ValueError("unknown ELF loader search path")
            for token in match[1].split(":"):
                token=token.replace("${ORIGIN}",str(path.parent)).replace("$ORIGIN",str(path.parent))
                p=Path(token)
                if not token or "$" in token or not p.is_absolute():
                    raise ValueError("unresolved ELF loader search path")
                dirs.add(p)
        if seen!=expected:raise ValueError("incomplete batched ELF inventory")
    return dirs


def _ldd(exe,env):
    output=subprocess.run(["/usr/bin/ldd",str(exe)],env=env,capture_output=True,text=True,
                          timeout=10,check=True).stdout
    deps=[]
    for line in output.splitlines():
        line=line.strip()
        if line.startswith("linux-vdso.so"):continue
        m=re.fullmatch(r"(?:[^\s]+\s+=>\s+)?(/.+?)\s+\(0x[0-9a-fA-F]+\)",line)
        if not m:raise ValueError("unresolved loader dependency")
        p=Path(m[1])
        if not p.is_file():raise ValueError("missing loader dependency")
        deps.append(p)
    if not deps:raise ValueError("empty loader inventory")
    return sorted(set(deps))


def linked_dependencies(exe,env,backend):
    """Only local trusted project fixture binaries; unknown loader inventory means no reuse."""
    if any(env.get(k) for k in ("LD_PRELOAD","LD_AUDIT")):
        return None
    if env.get("LD_LIBRARY_PATH") and any(
            not Path(d).is_absolute() or not Path(d).is_dir()
            for d in env["LD_LIBRARY_PATH"].split(":")):
        return None
    try:
        # The discovery helper itself uses the system programs, not arbitrary
        # executable names from PATH. Preserve the fixture's loader settings.
        env={**env,"LC_ALL":"C","PATH":"/usr/sbin:/usr/bin:/sbin:/bin"}
        deps=_ldd(exe,env)
        initial=list(deps)
        search=_elf_search_dirs([Path(exe),*deps],env)
        watched=_watch_paths(search|{p.parent for p in deps})
        if _ldd(exe,env)!=initial or not _watch_current(watched):return None
        if backend=="kfd":
            # Pure KFD uses the kernel driver and explicit code objects, not a
            # dynamically loaded HIP/ROCr or CUDA runtime. Refuse ambiguous linkage.
            if any(p.name.startswith(("libamdhip64","libhsa-runtime","libcuda","libcudart"))
                   for p in deps):
                return None
            return DependencyInventory(sorted(set(deps)),watched)
        # The runtime may load the GPU driver via dlopen rather than DT_NEEDED.
        # Include visible driver/runtime candidates; unresolved inventory => fresh run.
        prefixes=("libcuda.so","libnvidia-ml.so","libnvidia-ptxjitcompiler.so") if backend=="cuda" else (
                  "libamdhip64.so","libhsa-runtime64.so","libhsakmt.so","libdrm_amdgpu.so")
        loader=subprocess.run(["/sbin/ldconfig","-p"],env=env,capture_output=True,text=True,
                              timeout=10,check=True).stdout
        for line in loader.splitlines():
            m=re.search(r"^\s*(\S+)\s+\(.*\)\s+=>\s+(/.+)$",line)
            if m and m[1].startswith(prefixes):
                p=Path(m[2])
                if not p.is_file():return None
                deps.append(p)
        for p,_ in watched:
            if p.is_dir():
                for prefix in prefixes:
                    deps.extend(x for x in p.glob(prefix+"*") if x.is_file())
        primary=prefixes[0]
        if not any(p.name.startswith(primary) for p in deps):return None
        all_watched=_watch_paths(search|{p.parent for p in deps})
        if not _watch_current(watched) or not _watch_current(all_watched):return None
        return DependencyInventory(sorted(set(deps)),all_watched)
    except (OSError,subprocess.SubprocessError,ValueError):
        return None


def boot_identity(backend):
    try:
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if not re.fullmatch(r"[0-9a-f-]{36}",boot):return None
        version=Path("/proc/driver/nvidia/version" if backend=="cuda" else "/sys/module/amdgpu/version")
        # Some in-kernel AMD versions expose no separate module version.
        if backend=="cuda" and not version.is_file():return None
        return json.dumps([boot,os.uname().release,version.read_text() if version.is_file() else None])
    except OSError:
        return None


def _unique_json(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise ValueError("duplicate receipt JSON key")
        out[key]=value
    return out


def _valid_utc(value):
    if not isinstance(value,str):return False
    try:
        date=datetime.fromisoformat(value)
        return date.tzinfo is not None and date.utcoffset()==timezone.utc.utcoffset(date)
    except (ValueError,TypeError,OverflowError):return False


class ReceiptStore:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,mode=0o700,exist_ok=True)
        st=self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
            raise ValueError("fixture receipt directory must be private and owned by this user")
        self._root_id=(st.st_dev,st.st_ino)

    def _root_current(self):
        try:
            st=self.root.lstat()
            return (stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o077
                    and (st.st_dev,st.st_ino)==self._root_id)
        except OSError:return False

    def path(self,key):
        if not KEY.fullmatch(key):raise ValueError("invalid receipt key")
        return self.root/(key+".json")

    def find(self,key,validate):
        try:
            if not self._root_current():return None
            path=self.path(key)
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
            with os.fdopen(fd,"rb") as f:
                st=os.fstat(f.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077 or st.st_nlink!=1:return None
                if st.st_size>MAX_RECEIPT:return None
                raw=f.read(MAX_RECEIPT+1)
                if (len(raw)>MAX_RECEIPT or stat_identity(os.fstat(f.fileno()))!=stat_identity(st)
                        or stat_identity(path.lstat())!=stat_identity(st)):return None
                data=json.loads(raw,object_pairs_hook=_unique_json)
            if (self._root_current() and data.get("version")==1 and data.get("key")==key
                    and _valid_utc(data.get("created_utc")) and isinstance(data.get("stdout"),str)
                    and validate(data["stdout"])):
                return data
        except (OSError,ValueError,TypeError,AttributeError):
            pass
        return None

    def save(self,key,stdout,*,created_utc=None):
        if not self._root_current():return
        if created_utc is not None and not _valid_utc(created_utc):return
        payload=json.dumps(dict(version=1,key=key,created_utc=created_utc or datetime.now(timezone.utc).isoformat(),stdout=stdout)).encode()
        if len(payload)>MAX_RECEIPT:return
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
                tmp=Path(f.name)
                f.write(payload)
            if self._root_current():
                os.replace(tmp,self.path(key))
        except OSError:
            pass
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
