"""Read-only look at a .strata file's header and Section 0 (its manifest), to tell which model family a file of any name is.

A .strata v1.0 / v1.1 file starts with the 8 bytes STRATA\\0\\1 and a 4 KiB header frame with six 64-byte section entries: at 0x10 in the 4 KiB
layout, at 0x20 in the 16 KiB-aligned layout (tools/inkling_tokenizer._section0 decides which, the same rule as the engine's reader). Section 0 is
a zstd-compressed JSON manifest with `arch` and `config` (the model's own config: `model_type`). Nothing is written and no weights are read.

The Python Strata ships has no zstd module, so a manifest written with real compression cannot always be unpacked here. Then the family comes
from the file's name or, failing that, from its size (see `family_from_hints`), and the result says so (`manifest_read` False) and the caller words it as
a guess for the person to check. A manifest in a zstd frame of stored blocks (what the tests write) is read without any module.
"""

from __future__ import annotations

import io
import json
import os
import re
import stat
import struct
from pathlib import Path

MAGIC = b"STRATA\x00\x01"
MAX_MANIFEST = 64 * 1024 * 1024

def _manifest_limit() -> int:
    """Metadata inspection budget; a deliberate local override is not a model whitelist."""
    raw = os.environ.get("STRATA_MANIFEST_MAX_MIB", "")
    # Same explicit positive int32 MiB convention as the native reader.
    if re.fullmatch(r"[+]?[0-9]{1,10}", raw):
        mib = int(raw)
        if 0 < mib <= 2**31 - 1:
            return mib << 20
    return MAX_MANIFEST

def _budget_error(what: str, actual: int, maximum: int) -> ValueError:
    return ValueError(f"Section 0 {what} {actual} bytes exceeds inspection budget {maximum} bytes (STRATA_MANIFEST_MAX_MIB)")

INKLING = "inkling-2-mini"
HY4 = "hy4-flash"
_INKLING_WORDS = re.compile(r"inkling")
_HY4_WORDS = re.compile(r"hy[-_ ]?4|hy4|hunyuan")
#: no zstd module and no hint in the name: a file this big is HY-4 Flash (its smallest build is 62 GB), a file this small is Inkling-2-Mini (its biggest is 20 GB)
HY4_MIN_BYTES = 45 * 10 ** 9
INKLING_MAX_BYTES = 30 * 10 ** 9


class NeedsZstd(RuntimeError):
    """Section 0 is compressed and this Python has no zstd module."""


def _scan_frame(raw: bytes):
    """Validate one bounded Zstd frame and optional skippable alignment.

    Return raw/RLE payload when possible. Compressed/checksummed frames must
    be decoded by a real Zstd implementation, never guessed from a prefix.
    """
    if len(raw) < 6 or struct.unpack_from("<I",raw,0)[0] != 0xFD2FB528:
        raise ValueError("Section 0 is not a zstd frame")
    d=raw[4]
    if d & 0x08:
        raise ValueError("Section 0 uses a reserved Zstd frame bit")
    pos=5
    single=bool(d & 0x20)
    checksum=bool(d & 0x04)
    def uint(n):
        nonlocal pos
        if pos+n>len(raw):
            raise ValueError("Section 0 frame header is cut short")
        value=int.from_bytes(raw[pos:pos+n],"little")
        pos+=n
        return value
    window=None
    if not single:
        wd=uint(1)
        base=1 << (10+(wd>>3))
        window=base+(base>>3)*(wd&7)
    dictionary=uint((0,1,2,4)[d&3])
    if dictionary:
        raise ValueError("Section 0 requires an unsupported Zstd dictionary")
    fcs_n={0:1 if single else 0,1:2,2:4,3:8}[d>>6]
    content=uint(fcs_n) if fcs_n else None
    if fcs_n==2:
        content+=256
    if single:
        window=content
    maximum = _manifest_limit()
    for what, amount in (("Zstd window", window), ("declared manifest", content)):
        if amount is not None and amount > maximum:
            raise _budget_error(what, amount, maximum)
    out=bytearray()
    block_limit=min(128<<10,window) if window is not None else 128<<10
    for _ in range(65536):
        h=uint(3)
        last,kind,size=h&1,(h>>1)&3,h>>3
        if kind==3 or size>block_limit:
            raise ValueError("Section 0 contains an invalid Zstd block")
        length=1 if kind==1 else size
        if pos+length>len(raw):
            raise ValueError("Section 0 block is cut short")
        if kind==2:
            out=None
        elif out is not None:
            if size > maximum - len(out):
                raise _budget_error("decoded manifest", len(out) + size, maximum)
            if kind==0:
                out.extend(memoryview(raw)[pos:pos+size])
            else:
                out.extend(raw[pos:pos+1]*size)
        pos+=length
        if last:
            break
    else:
        raise ValueError("Section 0 has too many Zstd blocks")
    if checksum:
        uint(4)
    frame_end=pos
    if out is not None and content is not None and len(out)!=content:
        raise ValueError("Section 0 Zstd declared size differs from decoded blocks")
    while pos<len(raw):
        magic=uint(4)
        if (magic & 0xfffffff0)!=0x184d2a50:
            raise ValueError("Section 0 has unexpected trailing data")
        length=uint(4)
        if length>len(raw)-pos:
            raise ValueError("Section 0 alignment frame is cut short")
        pos+=length
    return frame_end,content,None if checksum or out is None else bytes(out)


def _raw_frame(raw: bytes) -> bytes:
    """Decode valid raw/RLE frames without a dependency; real compression
    and checksum verification require Zstd."""
    _end,_size,out=_scan_frame(raw)
    if out is None:
        raise NeedsZstd("Section 0 requires a real Zstd decoder")
    return out


def _bounded_stream(reader):
    maximum = _manifest_limit()
    out=bytearray()
    while True:
        part=reader.read(min(1<<20,maximum-len(out)+1))
        if not part:
            return bytes(out)
        if len(part) > maximum - len(out):
            raise _budget_error("decoded manifest", len(out) + len(part), maximum)
        out.extend(part)


def _decompress(raw: bytes) -> bytes:
    end,content,out=_scan_frame(raw)
    if out is not None:
        return out
    frame=io.BytesIO(raw[:end])
    try:
        from compression import zstd as module
    except ImportError:
        module=None
    if module is not None:
        with module.ZstdFile(frame,"rb") as reader:
            out=_bounded_stream(reader)
    else:
        try:
            import zstandard
        except ImportError:
            raise NeedsZstd("Section 0 requires a real Zstd decoder") from None
        with zstandard.ZstdDecompressor().stream_reader(frame,read_across_frames=False) as reader:
            out=_bounded_stream(reader)
    if content is not None and len(out)!=content:
        raise ValueError("Section 0 decompressed size differs from the frame header")
    return out


def _stamp(info):
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def _current(path,stream,stamp):
    try:
        return _stamp(os.fstat(stream.fileno()))==stamp and _stamp(Path(path).stat())==stamp
    except OSError:
        return False


def _header_from_stream(path,stream):
    from tools import inkling_tokenizer
    details=os.fstat(stream.fileno())
    stamp=_stamp(details)
    frame=stream.read(4096)
    if frame[:8]!=MAGIC:
        raise ValueError("the file does not begin with a STRATA v1.0/v1.1 header")
    try:
        offset,length=inkling_tokenizer._section0(frame,details.st_size)
    except ValueError as exc:
        raise ValueError(f"the .strata header is not valid: {exc}") from None
    if not _current(path,stream,stamp):
        raise ValueError("the .strata file changed during header inspection")
    layout="16k" if _is_16k(frame,details.st_size) else "4k"
    return {"size":details.st_size,"layout":layout,"section0":(offset,length),
            "profile":struct.unpack_from("<H",frame,12)[0],"_source_stamp":stamp}


def read_header(path: Path) -> dict:
    """Validated Section 0 location and descriptor identity, no weights read."""
    from tools.gguf_reader import open_regular
    with open_regular(path) as stream:
        return _header_from_stream(path,stream)


def _is_16k(frame: bytes, size: int) -> bool:
    """Section 0 entry at 0x20 valid and 16 KiB aligned, the one at 0x10 not (the engine's rule, same as _section0 picks)."""
    entry = struct.Struct("<QQ32sIIQ")

    def aligned(base: int, page: int) -> bool:
        try:
            ents = [entry.unpack_from(frame, base + 64 * i) for i in range(6)]
        except struct.error:
            return False
        live = [e for e in ents if e[1]]
        return bool(live) and all(e[3] == i for i, e in enumerate(ents)) and all(e[0] % page == 0 and e[0] >= 4096 and e[0] + e[1] <= size for e in live)
    return aligned(0x20, 16384) and not aligned(0x10, 4096)


def read_manifest(path: Path, header: dict | None = None) -> dict:
    """Section 0 as a dict. ValueError: the file is not a valid .strata. NeedsZstd: valid, but its manifest cannot be unpacked here."""
    from tools.gguf_reader import open_regular
    with open_regular(path) as stream:
        head=_header_from_stream(path,stream)
        if header is not None:
            if header.get("_source_stamp") not in (None,head["_source_stamp"]):
                raise ValueError("the .strata file changed after header inspection")
            if any(header.get(k)!=head[k] for k in ("section0","size","layout")):
                raise ValueError("the supplied .strata header no longer matches Section 0")
        offset,length=head["section0"]
        maximum = _manifest_limit() + 16384
        if length > maximum:
            raise _budget_error("compressed manifest", length, maximum)
        stream.seek(offset)
        raw=stream.read(length)
        if len(raw)!=length or not _current(path,stream,head["_source_stamp"]):
            raise ValueError("the .strata file changed or manifest is cut short")
    try:
        text = _decompress(raw)
    except NeedsZstd:
        raise
    except Exception as exc:                                         # noqa: BLE001 - a bad frame is a damaged file
        raise ValueError(f"the .strata manifest cannot be read: {exc}") from None
    try:
        from strata_control.json_helpers import strict_json_loads
        value = strict_json_loads(text.decode("utf-8"),reject_duplicates=True)
    except (UnicodeError, ValueError):
        raise ValueError("the .strata manifest is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError("the .strata manifest is not a JSON object")
    return value


def family_of_manifest(manifest: dict) -> str | None:
    """The setup family a manifest's own words name ("inkling-2-mini", "hy4-flash"), None when it names none Strata's engines run."""
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    fields=(manifest.get("arch"),manifest.get("model_type"),config.get("model_type"),text.get("model_type"))
    archs=config.get("architectures")
    if isinstance(archs,list):
        fields=(*fields,*archs)
    inkling=hy4=False
    for value in fields:
        if value is None:
            continue
        if not isinstance(value,str):
            raise ValueError("the .strata model family fields must be strings")
        word=value.lower()
        inkling |= bool(_INKLING_WORDS.search(word))
        hy4 |= bool(_HY4_WORDS.search(word))
    if inkling and hy4:
        raise ValueError("the .strata manifest names conflicting model families")
    return INKLING if inkling else HY4 if hy4 else None


def family_from_hints(name: str, size: int) -> str | None:
    """The family when the manifest could not be unpacked: by the file's name, else by its size (a guess the caller says out loud)."""
    low = str(name or "").lower()
    if _INKLING_WORDS.search(low):
        return INKLING
    if _HY4_WORDS.search(low):
        return HY4
    if size >= HY4_MIN_BYTES:
        return HY4
    if 0 < size <= INKLING_MAX_BYTES:
        return INKLING
    return None


INFO_TIMEOUT = 15.0


def _engine_programs() -> list:
    """[(family, program path)] of the installed engines that read a .strata file (strata-inkling, strata-hy4); a missing one is left out."""
    from strata_control import engine_component, hy4_family, inkling_family
    found = []
    for family, component in ((inkling_family.FAMILY, inkling_family.COMPONENT), (hy4_family.FAMILY, hy4_family.COMPONENT)):
        try:
            exe = engine_component.expand(engine_component.REFERENCE_PREFIX + component, {}, full=False)
        except Exception:                                            # noqa: BLE001 - no such engine installed (or a damaged folder): not asked
            continue
        if exe and Path(exe).is_file():
            found.append((family, Path(exe)))
    return found


def _run_info(exe: Path, path: Path, timeout: float = INFO_TIMEOUT) -> str | None:
    """`exe --info FILE`: the program's own account of the pack's header (it reads Section 0 and starts no graphics card, loads no weights); its output, or None when it fails."""
    import subprocess
    import sys
    from strata_control.childenv import quiet_crash_env
    from strata_control import native_helpers
    exe=Path(exe).absolute()
    argv=[str(exe),"--info",str(Path(path).absolute())]
    env=quiet_crash_env(dict(os.environ))
    try:
        before=_stamp(exe.stat())
        if sys.platform=="linux":
            done=native_helpers._bounded_linux_run(argv,timeout,env,cwd=str(exe.parent))
            output=done.stdout.decode("utf-8",errors="replace")
        else:
            done=subprocess.run(argv,capture_output=True,timeout=timeout,env=env,cwd=str(exe.parent),
                                stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if len(done.stdout)>native_helpers.MAX_OUTPUT or len(done.stderr)>native_helpers.MAX_OUTPUT:
                return None
            output=done.stdout.decode("utf-8",errors="replace")
        if _stamp(exe.stat())!=before:
            return None
    except (OSError,subprocess.SubprocessError,native_helpers.Unavailable):
        return None
    return output if done.returncode==0 else None


def parse_info(text: str | None) -> dict:
    """The key=value facts of an engine's `--info` line (arch=inkling2_loop layers=24 hidden=2304 ...); {} when there is none."""
    result=None
    for line in str(text or "").splitlines():
        if not line.startswith("arch="):
            continue
        if result is not None:
            return {}
        result={}
        for part in line.split():
            if "=" not in part:
                continue
            key,value=part.split("=",1)
            if not key or not value or key in result:
                return {}
            result[key]=value
    return result or {}


def family_from_engine(path: Path) -> tuple[str | None, dict]:
    """(family, the engine's facts) for a file whose manifest this Python cannot unpack: ask the installed engines `--info FILE`, the one the file's name
    points to first. The first program that answers with an `arch` Strata runs names the family. (None, {}) when no engine is installed or none answers."""
    programs = _engine_programs()
    hint = family_from_hints(Path(path).name, 0)
    programs.sort(key=lambda item: item[0] != hint)
    for family, exe in programs:
        facts = parse_info(_run_info(exe, Path(path)))
        named = family_of_manifest({"arch": facts.get("arch")}) if facts.get("arch") else None
        if named is not None and named == family:                    # an answer counts only for the family of the engine that gave it (a wrong-family file must not pass as this one)
            return named, facts
    return None, {}


def inspect(path: Path) -> dict:
    """{"layout", "size", "family", "arch", "manifest_read", "guessed", "name", "build"} of one .strata file. ValueError for a file that is not a valid .strata."""
    head = read_header(path)
    result = {"layout": head["layout"], "size": head["size"], "profile": head["profile"], "family": None, "arch": None, "manifest_read": False,
              "guessed": False, "name": None}
    try:
        manifest = read_manifest(path, head)
    except NeedsZstd:
        family, facts = family_from_engine(path)                     # first: installed engine header reading
        try:
            if _stamp(Path(path).stat())!=head["_source_stamp"]:
                raise ValueError("the .strata file changed during engine inspection")
        except OSError:
            raise ValueError("the .strata file changed during engine inspection") from None
        if family is not None:
            result.update(family=family, arch=facts.get("arch"), engine_facts=facts, read_by_engine=True)
            return result
        result["family"] = family_from_hints(Path(path).name, head["size"])      # last: the name, then the size (a guess, said out loud)
        result["guessed"] = result["family"] is not None
        return result
    result["manifest_read"] = True
    result["family"] = family_of_manifest(manifest)
    result["arch"] = str(manifest.get("arch") or "") or None
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    result["name"] = next((str(v) for v in (manifest.get("name"), manifest.get("model_name"), config.get("_name_or_path"), manifest.get("build")) if isinstance(v, str) and v), None)
    result["build"] = str(manifest.get("build") or "") or None
    return result
