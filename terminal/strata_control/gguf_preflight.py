"""Bounded structural read of the GGUF metadata needed for import preview.

This reads tensor directory entries and checks their declared byte ranges, but it
does not read tensor payloads or establish provenance.
"""

from __future__ import annotations

import math
import hashlib
from collections import OrderedDict, namedtuple
from threading import Lock
import os
import stat
import struct
from pathlib import Path

from strata_control.profiles import ProfileError
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUF_LIMITS, wire_layout, open_regular, GGUFFile


MAX_HEADER_BYTES = GGUF_LIMITS["MAX_HEADER_BYTES"]
MAX_METADATA_KEYS = GGUF_LIMITS["MAX_METADATA_KEYS"]
HINT_HEADER_BYTES = 1024 * 1024
HINT_METADATA_KEYS = 4096
MAX_STRING_BYTES = GGUF_LIMITS["MAX_STRING_BYTES"]
MAX_ARRAY_ITEMS = GGUF_LIMITS["MAX_ARRAY_ITEMS"]
MAX_TENSORS = GGUF_LIMITS["MAX_TENSORS"]

# Wave s11p57: canonical 14-type GSQ-RCO mixed-precision allowlist (ISTA-DASLab Muse Glimmer 1.5-30B)
GSQ_RCO_14_TYPES: tuple[str, ...] = (
    "IQ1_S", "IQ1_M", "IQ2_XXS", "Q2_0", "IQ2_XS", "IQ2_S", "Q2_K",
    "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K",
)
_GSQ_RCO_ALLOWED_SET = frozenset(GSQ_RCO_14_TYPES) | frozenset({"F32", "F16", "BF16", "Q8_0", "Q4_0"})
_GSQ_RCO_NEW_LOWBIT_TYPES = frozenset({
    "IQ1_S", "IQ1_M", "IQ2_XXS", "Q2_0", "IQ2_XS", "IQ2_S", "Q2_K", "IQ4_XS", "IQ3_S", "Q3_K",
})
_EMBD_CPU_RECOMMEND_TYPES = frozenset({"BF16", "F16", "F32"})
_EMBD_QUANT_TYPES = frozenset({"Q8_0", "Q6_K", "Q4_K"})
_LMHEAD_W3_QUANT_TYPES = frozenset({"Q4_K", "IQ4_XS", "IQ3_S", "Q3_K"})
GSQ_RCO_OPT_IN_FLAGS: tuple[str, ...] = (
    "STRATA_GLIMMER_GSQ_RCO_MIXED",
    "STRATA_GLIMMER_EMBD_CPU",
    "STRATA_GLIMMER_LMHEAD_W3",
)


def estimate_gsq_rco_vram_split(
    meta: dict,
    *,
    token_embd_bytes: int = 0,
    cpu_resident_embd: bool = True,
) -> dict:
    """Estimate GPU VRAM vs CPU RAM split for GSQ-RCO GGUFs with CPU-resident BF16 token_embd."""
    total = max(0, int(meta.get("payload_bytes_required", 0)))
    embd = max(0, int(token_embd_bytes))
    cpu_ram = min(total, embd) if cpu_resident_embd else 0
    gpu_vram = max(0, total - cpu_ram)
    tensor_types = meta.get("tensor_types") or {}
    all_known = all(t in _GSQ_RCO_ALLOWED_SET for t in tensor_types.keys())
    return {
        "gpu_vram_bytes": gpu_vram,
        "cpu_ram_bytes": cpu_ram,
        "all_gsq_rco_known": all_known,
    }


from .rx7800xt_budget import (
    GLIMMER_BF16_EMBD_REF_BYTES,
    GLIMMER_DEFAULT_MAX_CTX,
    compute_glimmer_ddr5_ram_budget,
)


def recommend_gsq_rco_runtime_env(
    tensor_qtypes,
    token_embd_qtype: str | None,
    vram_gib: float = 16.0,
    *,
    opt_in: bool = False,
    model_gpu_bytes: int = 0,
    token_embd_bytes: int = 0,
    dflash2_bytes: int = 0,
    mmproj_bytes: int = 0,
    kv_act_bytes: int = 0,
    reserve_mib: int = 768,
    max_ctx: int = GLIMMER_DEFAULT_MAX_CTX,
    ram_gib: float = 32.0,
) -> dict:
    """Recommend strictly opt-in Wave s11p59 GSQ-RCO runtime env flags.

    Preserves default-OFF safety: ``effective_env`` keeps all three flags at
    ``"0"`` unless ``opt_in=True`` is explicitly passed by the caller.
    """
    if isinstance(tensor_qtypes, dict):
        raw_types = tensor_qtypes.keys()
    else:
        raw_types = tensor_qtypes or ()
    norm_types = frozenset(
        str(t).strip().upper() for t in raw_types if t is not None and str(t).strip()
    )
    embd_norm = (
        str(token_embd_qtype).strip().upper()
        if token_embd_qtype is not None and str(token_embd_qtype).strip()
        else None
    )
    if vram_gib is None or isinstance(vram_gib, bool):
        vram = 0.0
    else:
        try:
            vram = float(vram_gib)
        except (TypeError, ValueError):
            vram = 0.0
        if not math.isfinite(vram) or vram < 0.0:
            vram = 0.0

    lowbit_hits = tuple(sorted(norm_types & _GSQ_RCO_NEW_LOWBIT_TYPES))
    all_known = all(t in _GSQ_RCO_ALLOWED_SET for t in norm_types)
    lmhead_hits = tuple(sorted(norm_types & _LMHEAD_W3_QUANT_TYPES))

    rec_mixed = bool(lowbit_hits)
    if model_gpu_bytes > 0 and vram > 0.0:
        usable_vram_bytes = max(0, int(vram * (1024 ** 3)) - max(0, int(reserve_mib)) * (1024 ** 2))
        total_with_embd = (
            max(0, int(model_gpu_bytes))
            + max(0, int(token_embd_bytes))
            + max(0, int(dflash2_bytes))
            + max(0, int(mmproj_bytes))
            + max(0, int(kv_act_bytes))
        )
        rec_embd_cpu = (
            (embd_norm in _EMBD_CPU_RECOMMEND_TYPES or embd_norm in _EMBD_QUANT_TYPES)
            and (total_with_embd > usable_vram_bytes)
        )
    else:
        rec_embd_cpu = (embd_norm in _EMBD_CPU_RECOMMEND_TYPES) and (0.0 < vram <= 16.0)
    rec_lmhead_w3 = bool(lmhead_hits) and ((0.0 < vram <= 16.0) or bool(lowbit_hits))

    recommended_env = {
        "STRATA_GLIMMER_GSQ_RCO_MIXED": "1" if rec_mixed else "0",
        "STRATA_GLIMMER_EMBD_CPU": "1" if rec_embd_cpu else "0",
        "STRATA_GLIMMER_LMHEAD_W3": "1" if rec_lmhead_w3 else "0",
    }
    effective_env = dict(recommended_env) if opt_in else {k: "0" for k in GSQ_RCO_OPT_IN_FLAGS}
    reasons = {
        "STRATA_GLIMMER_GSQ_RCO_MIXED": (
            f"detected GSQ-RCO low-bit tensor types: {', '.join(lowbit_hits)}"
            if rec_mixed
            else "no GSQ-RCO low-bit tensor types detected (default OFF)"
        ),
        "STRATA_GLIMMER_EMBD_CPU": (
            f"token_embd is {embd_norm} on {vram:g} GiB VRAM; CPU residency saves "f"~{(token_embd_bytes / (1024 ** 3)) if token_embd_bytes > 0 else 2.5:.2f} GiB VRAM"
            if rec_embd_cpu
            else f"CPU-resident token_embd not required (token_embd={embd_norm or 'unknown'}, vram_gib={vram:g})"
        ),
        "STRATA_GLIMMER_LMHEAD_W3": (
            f"quantized LM-Head types ({', '.join(lmhead_hits)}) benefit from fused softcap+argmax W3"
            if rec_lmhead_w3
            else "quantized LM-Head W3 fusion not triggered (default OFF)"
        ),
    }
    eff_max_ctx = max(2048, min(int(max_ctx or GLIMMER_DEFAULT_MAX_CTX), GLIMMER_DEFAULT_MAX_CTX))
    eff_ram_gib = max(0.0, float(ram_gib or 0.0))
    recommended_kv_fmt = "k8v4" if eff_max_ctx >= 131072 else "q8_0"
    kv_bytes_per_tok = {"q8_0": 7072, "k8v4": 5408, "q4_0": 3744}[recommended_kv_fmt]
    embd_saved_bytes = (
        max(0, GLIMMER_BF16_EMBD_REF_BYTES - int(token_embd_bytes))
        if int(token_embd_bytes) > 0 and embd_norm in _EMBD_QUANT_TYPES
        else 0
    )
    ddr5_ram_budget = compute_glimmer_ddr5_ram_budget(max_ctx=eff_max_ctx, ram_gib=eff_ram_gib)
    return {
        "default_off": not bool(opt_in),
        "recommended_env": recommended_env,
        "effective_env": effective_env,
        "reasons": reasons,
        "ddr5_ram_budget": ddr5_ram_budget,
        "detected": {
            "new_lowbit_qtypes": lowbit_hits,
            "lmhead_quant_qtypes": lmhead_hits,
            "all_gsq_rco_known": all_known,
            "token_embd_qtype": embd_norm,
            "token_embd_bytes": int(max(0, int(token_embd_bytes))),
            "token_embd_saved_vs_bf16_bytes": embd_saved_bytes,
            "token_embd_is_quantized": bool(embd_norm in _EMBD_QUANT_TYPES),
            "vram_gib": vram,
            "max_ctx": eff_max_ctx,
        },
    }
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}
CAPTURE_STRINGS = {"general.architecture", "tokenizer.ggml.model", "clip.projector_type"}
PRESENCE_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}
_SPLIT_KEYS = {"split.no","split.count","split.tensors.count"}
_SPLIT_INT_FORMAT = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",10:"<Q",11:"<q"}


# A successful full inspection can be followed by a native profile scan and a
# display-name lookup. Reuse only a descriptor-bound, validated directory.
# Large directories retain just a checkpoint; small ones retain immutable
# shapes/types within an aggregate bound (8 x 4096 tensor names <= 8 MiB of
# UTF-8 names plus bounded geometry/entry overhead).
_DIRECTORY_LIMIT = 8
_DIRECTORY_TENSORS = 4096
_NAME_NOT_CACHED = object()
_DirectoryEntry=namedtuple("_DirectoryEntry","offset tensors name rows split_fields summary")
_directory_cache = OrderedDict()
_native_summary_cache = OrderedDict()
_hint_cache = OrderedDict()
_directory_lock = Lock()

def _policy_key():
    # A changed inspection budget must never inherit a stale admission.
    return (MAX_HEADER_BYTES,MAX_METADATA_KEYS,MAX_STRING_BYTES,MAX_ARRAY_ITEMS,MAX_TENSORS,
            GGUF_LIMITS["MAX_TENSOR_DIMS"],GGUF_LIMITS["MAX_ALIGNMENT"])

def _cache_get(cache,key):
    with _directory_lock:
        value=cache.get(key)
        if value is not None:
            cache.move_to_end(key)
        return value

def _cache_put(cache,key,value):
    with _directory_lock:
        cache[key]=value
        cache.move_to_end(key)
        while len(cache)>_DIRECTORY_LIMIT:
            cache.popitem(last=False)

def _get_directory(stamp):
    return _cache_get(_directory_cache,(stamp,_policy_key()))

def _remember_directory(stamp, value):
    _cache_put(_directory_cache,(stamp,_policy_key()),value)

def _copy_summary(report):
    return {**report,"tensor_types":dict(report["tensor_types"]),"expert_tensor_types":dict(report["expert_tensor_types"])}

def _cacheable_summary(report):
    # Unknown wire type IDs may be adversarially numerous, and arbitrary
    # metadata strings may be large. Don't retain an unbounded result.
    if any(isinstance(v,str) and len(v)>4096 for v in report.values()):
        return None
    if any(len(report[k])>1024 or any(len(n)>256 for n in report[k]) for k in ("tensor_types","expert_tensor_types")):
        return None
    return _copy_summary(report)

def _source_current(stream, original, stamp):
    try:
        return (GGUFFile._stamp(os.fstat(stream.fileno())) == stamp and
                GGUFFile._stamp(Path(original).stat()) == stamp)
    except OSError:
        return False


class _Reader:
    def __init__(self, stream, size: int, *, limit: int | None = None):
        self.stream, self.size, self.used = stream, size, 0
        self.limit = min(size, MAX_HEADER_BYTES if limit is None else limit)

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def take(self, count: int) -> bytes:
        if count < 0 or count > self.remaining:
            raise ProfileError("GGUF metadata exceeds the bounded inspection limit", 5)
        data = self.stream.read(count)
        if len(data) != count:
            raise ProfileError("GGUF metadata is truncated", 5)
        self.used += count
        return data

    def skip(self, count: int) -> None:
        if count < 0 or count > self.remaining:
            raise ProfileError("GGUF metadata exceeds the bounded inspection limit", 5)
        self.stream.seek(count, os.SEEK_CUR)
        self.used += count

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self, *, capture: bool = False, errors: str = "strict", max_bytes=None) -> str | None:
        size = self.u64()
        if size > (MAX_STRING_BYTES if max_bytes is None else max_bytes):
            raise ProfileError("GGUF metadata string is too large to inspect", 5)
        if not capture:
            self.skip(size)
            return None
        try:
            return self.take(size).decode("utf-8", errors)
        except UnicodeError:
            raise ProfileError("GGUF metadata has invalid UTF-8", 5) from None

    def skip_strings(self, count: int) -> None:
        """Skip GGUF tokenizer strings in bounded windows; never prefetch past the end of a valid array.

        Each remaining string occupies at least its eight-byte length. A window of at most
        8 * count bytes (including a split length from the last window) therefore stays inside
        the array. A body spanning a window is skipped, not allocated or decoded.
        """
        tail = b""
        while count:
            window = tail + self.take(min(65536, count * 8) - len(tail))
            pos = 0
            while pos + 8 <= len(window):
                size = struct.unpack_from("<Q", window, pos)[0]
                if size > MAX_STRING_BYTES:
                    raise ProfileError("GGUF metadata string is too large to inspect", 5)
                count -= 1
                pos += 8 + size
            if pos > len(window):
                self.skip(pos - len(window))
            tail = window[pos:]                        # 0..7 bytes of the next length

    def value(self, kind: int, *, capture: bool = False) -> object:
        if kind == 8:
            return self.string(capture=capture)
        if kind == 9:
            element_type, count = self.u32(), self.u64()
            if count > MAX_ARRAY_ITEMS:
                raise ProfileError("GGUF metadata array exceeds the inspection limit", 5)
            if element_type == 8:
                self.skip_strings(count)
            elif element_type in SCALAR_BYTES:
                self.skip(count * SCALAR_BYTES[element_type])
            else:
                raise ProfileError("GGUF metadata has an unsupported array type", 5)
            return element_type, count
        if kind not in SCALAR_BYTES:
            raise ProfileError("GGUF metadata has an unsupported value type", 5)
        if capture and kind in (4, 10):
            return struct.unpack("<I" if kind == 4 else "<Q", self.take(SCALAR_BYTES[kind]))[0]
        self.skip(SCALAR_BYTES[kind])
        return None


def _read_split_field(reader, kind):
    # Structural preview doesn't reject an advisory wrong type in isolation;
    # complete-set admission will reject it instead of interpreting it as an
    # absent field. Keep the native helper's summary schema unchanged.
    fmt=_SPLIT_INT_FORMAT.get(kind)
    if fmt is None:
        reader.value(kind)
        return None
    return struct.unpack(fmt,reader.take(SCALAR_BYTES[kind]))[0]


def model_metadata_hints(path, *, architecture_only: bool = False) -> dict | None:
    """Read local identification hints without copying a fixed MiB or reading tokenizer words.

    Identification may appear anywhere in the bounded metadata region, not
    necessarily before a tokenizer array. Never infer a language decoder's
    geometry from an unrelated projector/vision metadata namespace.
    """
    facts = {"arch": None, "layers": None, "hidden": None, "vocab": None}
    try:
        with open_regular(path) as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode):
                return None
            stamp=GGUFFile._stamp(details)
            cache_key=(stamp,_policy_key(),HINT_HEADER_BYTES,HINT_METADATA_KEYS,architecture_only)
            cached=_cache_get(_hint_cache,cache_key)
            if cached is not None:
                return dict(cached) if _source_current(stream,path,stamp) else None
            def remember():
                if not _source_current(stream,path,stamp):
                    return None
                if isinstance(facts["arch"],str) and len(facts["arch"])<=4096:
                    _cache_put(_hint_cache,cache_key,dict(facts))
                return facts
            reader = _Reader(stream, details.st_size, limit=HINT_HEADER_BYTES)
            if reader.take(4) != b"GGUF":
                return None
            reader.skip(12)  # version and tensor count are not prerequisites for these hints
            keys = reader.u64()
            geometry = {}
            for _ in range(min(keys, HINT_METADATA_KEYS)):
                key = reader.string(capture=True, errors="replace")
                kind = reader.u32()
                if kind == 8:
                    wanted = key == "general.architecture"
                    value = reader.string(capture=wanted, errors="replace")
                    if wanted:
                        facts["arch"] = value
                        if architecture_only:
                            return remember()
                elif kind in (4, 5, 10, 11) and not architecture_only and key.endswith((".block_count", ".embedding_length")):
                    fmt = {4:"<I",5:"<i",10:"<Q",11:"<q"}[kind]
                    value = struct.unpack(fmt, reader.take(SCALAR_BYTES[kind]))[0]
                    if value > 0:
                        geometry[key] = value
                elif kind in SCALAR_BYTES:
                    size = SCALAR_BYTES[kind]
                    if size > reader.remaining:
                        break
                    reader.skip(size)
                elif kind == 9:
                    element_type, count = reader.u32(), reader.u64()
                    if key == "tokenizer.ggml.tokens" and not architecture_only:
                        if element_type == 8 and 0 < count <= MAX_ARRAY_ITEMS:
                            facts["vocab"] = count
                        arch = facts["arch"]
                        if arch and arch+".block_count" in geometry and arch+".embedding_length" in geometry:
                            break
                    if count > MAX_ARRAY_ITEMS:
                        break
                    if element_type in SCALAR_BYTES:
                        size = count * SCALAR_BYTES[element_type]
                        if size > reader.remaining:
                            break
                        reader.skip(size)
                    elif element_type == 8:
                        if count > reader.remaining // 8:
                            break
                        reader.skip_strings(count)
                    else:
                        break
                else:
                    break
            arch = facts["arch"]
            if arch:
                facts["layers"] = geometry.get(arch+".block_count")
                facts["hidden"] = geometry.get(arch+".embedding_length")
            return remember()
    except (ProfileError, OSError, TypeError, ValueError, OverflowError, MemoryError, struct.error):
        return None


def real_model_file(path: Path) -> Path:
    """The regular file a model path stands for. A model file the person picked can be a link (a Hugging Face cache snapshot, an
    Ollama blob, a shortcut to a bigger drive): it is followed here, once, and the target is what gets opened. Strata's own state files
    (run configs, profiles, runtime records) keep the strict no-link rule in their readers."""
    try:
        target = Path(os.path.realpath(path))
        info = target.stat()
    except OSError:
        if os.path.islink(path):
            raise ProfileError(f"{Path(path).name} is a link to a file that is not there", 5) from None
        raise ProfileError(f"{Path(path).name} is missing", 5) from None
    if not stat.S_ISREG(info.st_mode):
        raise ProfileError("GGUF shard must be a regular file", 5)
    return target


def general_name(path: Path) -> str | None:
    """The maker's name for the model (`general.name`) of one GGUF file, only to suggest a name for the person's own list; None when there is none or the
    header cannot be read. Read within the same bounds as inspect_metadata; never raises."""
    try:
        target = real_model_file(Path(path))
        with open_regular(target) as stream:
            details = os.fstat(stream.fileno())
            stamp = GGUFFile._stamp(details)
            cached = _get_directory(stamp)
            if cached is not None and cached.name is not _NAME_NOT_CACHED:
                return cached.name if _source_current(stream,path,stamp) else None
            reader = _Reader(stream, details.st_size)
            if reader.take(4) != b"GGUF":
                return None
            _version, _tensors, keys = reader.u32(), reader.u64(), reader.u64()
            if keys > MAX_METADATA_KEYS:
                return None
            for _ in range(keys):
                key = reader.string(capture=True)
                kind = reader.u32()
                if key == "general.name":
                    value = reader.value(kind, capture=True)
                    return value if isinstance(value, str) and _source_current(stream,path,stamp) else None
                reader.value(kind)
    except (ProfileError, OSError, ValueError, struct.error):
        return None
    return None


def validated_split_fields(path: Path, stamp) -> dict:
    """Return split fields from a previously validated shard identity.

    The Python full scan already cached the fields. Older/optional native
    helpers return a summary only; scan metadata (not tensor data) in that
    case without changing their protocol.
    """
    cached=_get_directory(stamp)
    if cached is not None:
        return dict(cached.split_fields)
    try:
        with open_regular(real_model_file(path)) as stream:
            details=os.fstat(stream.fileno())
            if GGUFFile._stamp(details)!=stamp:
                raise ProfileError("GGUF changed during split metadata inspection",5)
            reader=_Reader(stream,details.st_size)
            if reader.take(4)!=b"GGUF" or reader.u32() not in (2,3):
                raise ProfileError("GGUF header version is not recognized",5)
            reader.skip(8)
            keys=reader.u64()
            if keys>MAX_METADATA_KEYS:
                raise ProfileError("GGUF metadata count exceeds the inspection limit",5)
            fields={}
            seen=set()
            for _ in range(keys):
                key=reader.string(capture=True,max_bytes=256)
                if not key or key in seen:
                    raise ProfileError("GGUF metadata key is empty or duplicated",5)
                seen.add(key)
                kind=reader.u32()
                if key in _SPLIT_KEYS:
                    fields[key]=_read_split_field(reader,kind)
                else:
                    reader.value(kind)
            if not _source_current(stream,path,stamp):
                raise ProfileError("GGUF changed during split metadata inspection",5)
            return fields
    except ProfileError:
        raise
    except (OSError,ValueError):
        raise ProfileError("GGUF split metadata could not be read",5) from None


def tensor_types(path: Path, *, shapes: dict[str, tuple[int, ...]] | None = None,
                 split_fields: dict[str,int | None] | None = None) -> dict[str, int]:
    """name -> GGML type of every tensor in one GGUF v3 shard's directory (a link to one is followed), read within the same bounds as
    inspect_metadata; the metadata values are skipped. For the Qwen3.6 loader check (strata_control/q36_types.py)."""
    try:
        original=Path(path)
        path = real_model_file(original)
        with open_regular(path) as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode):
                raise ProfileError("GGUF shard must be a regular file", 5)
            reader = _Reader(stream, details.st_size)
            stamp = GGUFFile._stamp(details)
            cached = _get_directory(stamp)
            local_split={}
            if cached is not None:
                directory_start,tensors,rows,local_split=cached.offset,cached.tensors,cached.rows,cached.split_fields
                if rows is not None:
                    out = {name: kind for name, (kind, _) in rows.items()}
                    if not _source_current(stream,original,stamp):
                        raise ProfileError("GGUF changed during metadata inspection",5)
                    if shapes is not None:
                        shapes.update((name, shape) for name, (_, shape) in rows.items())
                    if split_fields is not None:
                        split_fields.update(local_split)
                    return out
                reader.skip(directory_start)
            else:
                if reader.take(4) != b"GGUF":
                    raise ProfileError("file does not begin with a GGUF header", 5)
                version, tensors, keys = reader.u32(), reader.u64(), reader.u64()
                if version not in (2, 3):
                    raise ProfileError("Strata metadata preflight requires GGUF v2 or v3", 5)
                if not 0 <= tensors <= MAX_TENSORS or keys > MAX_METADATA_KEYS:
                    raise ProfileError("GGUF tensor or metadata count exceeds the inspection limit", 5)
                seen_keys=set()
                for _ in range(keys):
                    key=reader.string(capture=True,max_bytes=256)
                    if not key or key in seen_keys:
                        raise ProfileError("GGUF metadata key is empty or duplicated",5)
                    seen_keys.add(key)
                    kind=reader.u32()
                    if split_fields is not None and key in _SPLIT_KEYS:
                        local_split[key]=_read_split_field(reader,kind)
                    else:
                        reader.value(kind)
            out: dict[str, int] = {}
            local_shapes = {} if shapes is not None else None
            for _ in range(tensors):
                name = reader.string(capture=True,max_bytes=256)
                if not name or len(name) > 256:
                    raise ProfileError("GGUF tensor name is invalid or too long", 5)
                if name in out:
                    raise ProfileError("GGUF tensor name is duplicated", 5)
                dimensions = reader.u32()
                if not 1 <= dimensions <= GGUF_LIMITS["MAX_TENSOR_DIMS"]:
                    raise ProfileError("GGUF tensor dimension count is invalid", 5)
                if shapes is None:
                    reader.skip(8 * dimensions)
                else:
                    local_shapes[name] = tuple(reader.u64() for _ in range(dimensions))
                out[name] = reader.u32()
                reader.skip(8)
            if (GGUFFile._stamp(os.fstat(stream.fileno()))!=GGUFFile._stamp(details) or
                    GGUFFile._stamp(original.stat())!=GGUFFile._stamp(details)):
                raise ProfileError("GGUF changed during metadata inspection",5)
            if local_shapes is not None:
                shapes.update(local_shapes)
            if split_fields is not None:
                split_fields.update(local_split)
            return out
    except ProfileError:
        raise
    except (OSError,ValueError):
        raise ProfileError("GGUF metadata could not be read", 5) from None


_RESULT_TYPES = {"architecture": (str, type(None)), "projector_type": (str, type(None)), "tokenizer_model": (str, type(None)),
                 "tokenizer_tokens_present": bool, "tokenizer_merges_present": bool, "tensor_count_reported": int,
                 "tensor_count_scanned": int, "tensor_types": dict, "expert_tensor_types": dict, "header_bytes_scanned": int,
                 "payload_bytes_required": int, "payload_extent_valid": bool}


def _valid_result(value: object) -> bool:
    """The native helper's result has exactly the Python result's keys and types (bool is not taken for int)."""
    if not isinstance(value, dict) or set(value) != set(_RESULT_TYPES):
        return False
    for key, kinds in _RESULT_TYPES.items():
        item = value[key]
        if not isinstance(item, kinds) or (kinds is int and type(item) is bool):
            return False
        if kinds is int and item < 0:
            return False
    for key in ("tensor_types", "expert_tensor_types"):
        if not all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in value[key].items()):
            return False
    count=value["tensor_count_reported"]
    types=value["tensor_types"]; experts=value["expert_tensor_types"]
    return (value["tensor_count_scanned"] == count <= MAX_TENSORS and
            sum(types.values())==count and all(n<=types.get(t,0) for t,n in experts.items()) and
            24<=value["header_bytes_scanned"]<=MAX_HEADER_BYTES and
            (count==0 or value["payload_bytes_required"]>0) and value["payload_extent_valid"] is True)


def _native_inspect(path: Path) -> dict | None:
    """#5961: the strata-gguf-preflight helper's answer under the native-helper contract (strata_control/native_helpers.py), only when it is
    opted in. None: not opted in, or the helper broke the contract (the Python reader below is then the answer). A rejection it gives within
    the contract is a rejection here too, with its code."""
    from strata_control import native_helpers
    if not native_helpers.enabled("gguf-preflight"):
        return None
    env = dict(os.environ)
    if not native_helpers.enabled("gguf-preflight", env):
        return None
    folder = env.get(native_helpers.DIR_ENV, "").strip()
    if folder:
        # The same absolute directory must be used by both the identity
        # probe and actual helper invocation, even if cwd later changes.
        env[native_helpers.DIR_ENV] = str(Path(folder).absolute())
    target = real_model_file(Path(path))
    try:
        helper=native_helpers.program("gguf-preflight", env)
        if helper is None:
            return None
        before=GGUFFile._stamp(target.stat())
        helper_stamp=GGUFFile._stamp(helper.stat())
        # Do not retain raw environment secrets in a cache key, but don't
        # reuse a helper report from a different process environment either.
        env_hash=hashlib.sha256(repr(sorted(env.items())).encode("utf-8","surrogatepass")).digest()
        key=(before,str(helper),helper_stamp,env_hash,_policy_key())
        result=_cache_get(_native_summary_cache,key)
        if result is None:
            result=native_helpers.call("gguf-preflight", "inspect", [str(target)], validate=_valid_result, environ=env)
        if GGUFFile._stamp(Path(path).stat())!=before or GGUFFile._stamp(target.stat())!=before:
            raise ProfileError("GGUF changed during native metadata inspection",5)
        if GGUFFile._stamp(helper.stat())!=helper_stamp:
            return None
        if result["header_bytes_scanned"]+result["payload_bytes_required"]>before[2]:
            return None
        retained=_cacheable_summary(result)
        if retained is not None:
            _cache_put(_native_summary_cache,key,retained)
        return _copy_summary(result)
    except native_helpers.Rejected as exc:
        raise ProfileError(exc.message, exc.code if exc.code in (5, 6) else 5) from None
    except (native_helpers.Unavailable,OSError):
        return None


def inspect_metadata(path: Path) -> dict:
    """Return only bounded compatibility signals from one regular GGUF v3 shard (a link to one is followed)."""
    native = _native_inspect(path)
    if native is not None:
        return native
    try:
        original=Path(path)
        path = real_model_file(original)
        with open_regular(path) as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode):
                raise ProfileError("GGUF shard must be a regular file", 5)
            stamp=GGUFFile._stamp(details)
            cached=_get_directory(stamp)
            if cached is not None and cached.summary is not None:
                if not _source_current(stream,original,stamp):
                    raise ProfileError("GGUF changed during metadata inspection",5)
                return _copy_summary(cached.summary)
            reader = _Reader(stream, details.st_size)
            if reader.take(4) != b"GGUF":
                raise ProfileError("file does not begin with a GGUF header", 5)
            version, tensors, keys = reader.u32(), reader.u64(), reader.u64()
            if version not in (2, 3):
                raise ProfileError("Strata metadata preflight requires GGUF v2 or v3", 5)
            # tensors == 0 is a real file: a split set made with llama.cpp's gguf-split (Unsloth's) keeps only the metadata in its first shard
            if not 0 <= tensors <= MAX_TENSORS or keys > MAX_METADATA_KEYS:
                raise ProfileError("GGUF tensor or metadata count exceeds the inspection limit", 5)
            found: dict[str, object] = {}
            model_name = None
            split_fields={}
            seen_keys=set()
            for _ in range(keys):
                key = reader.string(capture=True,max_bytes=256)
                if not key or key in seen_keys:
                    raise ProfileError("GGUF metadata key is empty or duplicated", 5)
                seen_keys.add(key)
                value_type = reader.u32()
                if key in CAPTURE_STRINGS and value_type != 8:
                    raise ProfileError("GGUF architecture or tokenizer model is not a string", 5)
                if key in _SPLIT_KEYS:
                    split_fields[key]=_read_split_field(reader,value_type)
                    continue
                if key == "general.name" and value_type == 8:
                    length = reader.u64()
                    if length > MAX_STRING_BYTES:
                        raise ProfileError("GGUF metadata string is too large to inspect",5)
                    if length <= 4096:
                        raw = reader.take(length)
                        try:
                            model_name = raw.decode("utf-8")
                        except UnicodeError:
                            model_name = None
                    else:
                        reader.skip(length)
                        model_name = _NAME_NOT_CACHED
                    continue
                value = reader.value(value_type, capture=key in CAPTURE_STRINGS or
                                     key == "general.alignment")
                if key in CAPTURE_STRINGS:
                    found[key] = value
                elif key in PRESENCE_KEYS:
                    found[key] = value_type == 9 and isinstance(value, tuple) and \
                        value[0] == 8 and value[1] > 0
                elif key == "general.alignment":
                    found[key] = value
            alignment = found.get("general.alignment", 32)
            if type(alignment) is not int or not 8 <= alignment <= GGUF_LIMITS["MAX_ALIGNMENT"] or alignment % 8:
                raise ProfileError("GGUF tensor alignment is invalid", 5)
            tensor_types: dict[str, int] = {}
            expert_types: dict[str, int] = {}
            required_payload_bytes = 0
            extents: list[tuple[int, int]] = []
            ordered=True
            previous_end=0
            directory_start = reader.used
            rows = {} if tensors <= _DIRECTORY_TENSORS else None
            tensor_names = rows if rows is not None else set()
            has_unknown_geometry = False
            for _ in range(tensors):
                name = reader.string(capture=True,max_bytes=256)
                if not name or len(name) > 256:
                    raise ProfileError("GGUF tensor name is invalid or too long", 5)
                if name in tensor_names:
                    raise ProfileError("GGUF tensor name is duplicated", 5)
                if rows is None:
                    tensor_names.add(name)
                dimensions = reader.u32()
                if not 1 <= dimensions <= GGUF_LIMITS["MAX_TENSOR_DIMS"]:
                    raise ProfileError("GGUF tensor dimension count is invalid", 5)
                elements = 1
                first_dim = 0
                shape = [] if rows is not None else None
                for axis in range(dimensions):
                    size = reader.u64()
                    if axis == 0:
                        first_dim = size
                    if size == 0 or size > 1_000_000_000 or elements > ((1 << 63)-1) // size:
                        raise ProfileError("GGUF tensor shape is invalid", 5)
                    elements *= size
                    if shape is not None:
                        shape.append(size)
                type_id, offset = reader.u32(), reader.u64()
                if rows is not None:
                    rows[name] = (type_id, tuple(shape))
                layout = wire_layout(type_id)
                type_name = layout[0] if layout else None
                geometry = layout[1:] if layout else None
                if offset % alignment:
                    raise ProfileError("GGUF tensor offset is not aligned", 5)
                if geometry is None:
                    type_name = f"TYPE_{type_id}"
                    has_unknown_geometry = True
                    needed = offset + 1  # lower bound only, not validation of unknown encoding
                else:
                    if first_dim % geometry[0] or elements % geometry[0]:
                        raise ProfileError("GGUF tensor has an unsupported encoding or shape", 5)
                    needed = offset + elements // geometry[0] * geometry[1]
                required_payload_bytes = max(required_payload_bytes, needed)
                if offset < previous_end:
                    ordered=False
                previous_end=needed
                extents.append((offset, needed))
                tensor_types[type_name] = tensor_types.get(type_name, 0) + 1
                if "_exps" in name or ".experts." in name:
                    expert_types[type_name] = expert_types.get(type_name, 0) + 1
            data_start = (reader.used + alignment - 1) // alignment * alignment
            if not ordered:
                extents.sort()
                if any(extents[i+1][0] < extents[i][1] for i in range(len(extents)-1)):
                    raise ProfileError("GGUF tensor byte ranges overlap", 5)
            if tensors and data_start + required_payload_bytes > details.st_size:
                raise ProfileError("GGUF tensor payload is shorter than its directory requires", 5)
            # A one-tensor shard may end on its declared alignment (e.g. 16 KiB);
            # distinguish actual alignment padding from previously rejected trailing data.
            payload_end = data_start + required_payload_bytes
            padded_end = ((payload_end + alignment - 1) // alignment) * alignment
            if tensors == 1 and not has_unknown_geometry and details.st_size - payload_end >= 64 and details.st_size != padded_end:
                raise ProfileError("single-tensor GGUF shard has unexplained trailing bytes", 5)
            if (GGUFFile._stamp(os.fstat(stream.fileno()))!=GGUFFile._stamp(details) or
                    GGUFFile._stamp(original.stat())!=GGUFFile._stamp(details)):
                raise ProfileError("GGUF changed during metadata inspection",5)
            report={"architecture": found.get("general.architecture"),
                    "projector_type": found.get("clip.projector_type"),
                    "tokenizer_model": found.get("tokenizer.ggml.model"),
                    "tokenizer_tokens_present": found.get("tokenizer.ggml.tokens") is True,
                    "tokenizer_merges_present": found.get("tokenizer.ggml.merges") is True,
                    "tensor_count_reported": tensors, "tensor_count_scanned": tensors,
                    "tensor_types": dict(sorted(tensor_types.items())),
                    "expert_tensor_types": dict(sorted(expert_types.items())),
                    "header_bytes_scanned": reader.used,
                    "payload_bytes_required": required_payload_bytes,
                    "payload_extent_valid": True}
            _remember_directory(stamp,_DirectoryEntry(directory_start,tensors,model_name,rows,split_fields,_cacheable_summary(report)))
            return report
    except ProfileError:
        raise
    except (OSError,ValueError):
        raise ProfileError("GGUF metadata could not be read", 5) from None
