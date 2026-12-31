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
from tools.artifact_fingerprint import fingerprint, Fingerprint

KEY=re.compile(r"[0-9a-f]{64}")
MAX_RECEIPT=4*1024*1024


@dataclass
class Identity:
    key:str
    files:list[tuple[Path,Fingerprint]]

    def current(self):
        return all(fp.still_current(path) for path,fp in self.files)


def identity(exe,args,env,cwd,backend,gpu,boot,deps,known=None):
    """Exact recorded inputs; digest-only env, no credentials in the cache."""
    known={} if known is None else known
    paths=[Path(exe),*sorted(set(map(Path,deps)))]
    files=[]
    for path in dict.fromkeys(paths):
        fp=known.get(path)
        if fp is None:
            fp=fingerprint(path)
            known[path]=fp
        elif not fp.still_current(path):
            raise OSError(f"fixture dependency changed during run: {path}")
        files.append((path,fp))
    payload=dict(version=1,argv=args,env=env,cwd=str(cwd),backend=backend,gpu=gpu,boot=boot,
                 files=[(str(p),f.sha256) for p,f in files])
    digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    return Identity(digest,files)


def linked_dependencies(exe,env,backend):
    """Only local trusted project fixture binaries; unknown loader inventory means no reuse."""
    if any(env.get(k) for k in ("LD_PRELOAD","LD_AUDIT")):
        return None
    if env.get("LD_LIBRARY_PATH") and any(
            not Path(d).is_absolute() or not Path(d).is_dir()
            for d in env["LD_LIBRARY_PATH"].split(":")):
        return None
    try:
        result=subprocess.run(["ldd",str(exe)],env=env,capture_output=True,text=True,
                              timeout=10,check=True).stdout
        deps=[]
        for line in result.splitlines():
            line=line.strip()
            if line.startswith("linux-vdso.so"):continue
            m=re.fullmatch(r"(?:[^\s]+\s+=>\s+)?(/.+?)\s+\(0x[0-9a-fA-F]+\)",line)
            if not m: return None
            p=Path(m[1])
            if not p.is_file():return None
            deps.append(p)
        if not deps:return None
        if backend=="kfd":
            # Pure KFD uses the kernel driver and explicit code objects, not a
            # dynamically loaded HIP/ROCr or CUDA runtime. Refuse ambiguous linkage.
            if any(p.name.startswith(("libamdhip64","libhsa-runtime","libcuda","libcudart"))
                   for p in deps):
                return None
            return sorted(set(deps))
        # The runtime may load the GPU driver via dlopen rather than DT_NEEDED.
        # Include visible driver/runtime candidates; unresolved inventory => fresh run.
        prefixes=("libcuda.so","libnvidia-ml.so","libnvidia-ptxjitcompiler.so") if backend=="cuda" else (
                  "libamdhip64.so","libhsa-runtime64.so","libhsakmt.so","libdrm_amdgpu.so")
        loader=subprocess.run(["ldconfig","-p"],env=env,capture_output=True,text=True,
                              timeout=10,check=True).stdout
        for line in loader.splitlines():
            m=re.search(r"^\s*(\S+)\s+\(.*\)\s+=>\s+(/.+)$",line)
            if m and m[1].startswith(prefixes):
                p=Path(m[2])
                if not p.is_file():return None
                deps.append(p)
        for d in env.get("LD_LIBRARY_PATH","").split(":"):
            if not d:
                if env.get("LD_LIBRARY_PATH"):return None # cwd-dependent search path
                continue
            p=Path(d)
            if not p.is_absolute() or not p.is_dir():return None
            for prefix in prefixes:
                deps.extend(x for x in p.glob(prefix+"*") if x.is_file())
        primary=prefixes[0]
        if not any(p.name.startswith(primary) for p in deps):return None
        return sorted(set(deps))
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


class ReceiptStore:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,mode=0o700,exist_ok=True)
        st=self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
            raise ValueError("fixture receipt directory must be private and owned by this user")

    def path(self,key):
        if not KEY.fullmatch(key):raise ValueError("invalid receipt key")
        return self.root/(key+".json")

    def find(self,key,validate):
        try:
            fd=os.open(self.path(key),os.O_RDONLY|os.O_NOFOLLOW)
            with os.fdopen(fd,"rb") as f:
                st=os.fstat(f.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:return None
                if st.st_size>MAX_RECEIPT:return None
                raw=f.read(MAX_RECEIPT+1)
                if len(raw)>MAX_RECEIPT:return None
                data=json.loads(raw)
            if (data.get("version")==1 and data.get("key")==key
                    and isinstance(data.get("created_utc"),str) and isinstance(data.get("stdout"),str)
                    and validate(data["stdout"])):
                return data
        except (OSError,ValueError,TypeError,AttributeError):
            pass
        return None

    def save(self,key,stdout,*,created_utc=None):
        payload=json.dumps(dict(version=1,key=key,created_utc=created_utc or datetime.now(timezone.utc).isoformat(),stdout=stdout)).encode()
        if len(payload)>MAX_RECEIPT:return
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
                tmp=Path(f.name)
                f.write(payload)
            os.replace(tmp,self.path(key))
        except OSError:
            pass
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
