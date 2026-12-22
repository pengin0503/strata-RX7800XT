#!/usr/bin/env python3
"""Static duplication regression-prevention guard for Strata model directories.

Prevents future copy-pasted `__global__` kernels, duplicated Wave32/DPP
primitives, and duplicated GGUF/Safetensors/io_uring loaders inside model
directories (`nemochonk/`, `q4lite/`, `qwen35/`, `ling32/`, `inkling2/`, `split/`) while allowing
thin wrappers/recipes that delegate to canonical headers.

Rules:
  - DUP_GLOBAL_KERNEL  : Copy-pasted `__global__` kernel across model dirs or
                         duplicating a canonical kernel (exact normalized hash
                         or token 5-gram Jaccard >= 0.80 for >= 40 tokens).
                         Thin wrappers (<= 6 statements, <= 25 non-trivial
                         tokens, delegating to canonical `strata::`/`gfx1101_`/
                         `detail::` helpers) are exempt.
  - DUP_WAVE_PRIMITIVE : Duplicated Wave32/DPP/shuffle-butterfly `__device__`
                         primitive in a model dir instead of delegating to
                         `strata::core::wave32_*` / canonical primitives.
                         1-2 statement forwarding aliases are exempt.
  - DUP_LOADER_IMPL    : Re-implemented GGUF, Safetensors, or raw io_uring
                         loader in a model dir instead of using canonical
                         readers under `strata/artifact/` or `strata/platform/`.
  - DUP_RAW_ATOI_GETENV: Direct `atoi`/`atoll`/`atol`/`atof(getenv(...))` in a
                         model dir (or `engine/src/core/` under
                         `--check-env-hygiene`) instead of
                         `strata::platform::parse_env_int`.
  - DUP_STATIC_GETENV  : Cached `static ... getenv(...)` (enabled under
                         `--check-env-hygiene`) across model dirs and
                         `engine/src/core/`.

Uses a JSON ratchet allowlist (`tools/kernel_dedup_allowlist.json`) so legacy
files are baselined while any new duplication fails CI immediately.

Exit codes:
  0 - Clean (no unallowlisted violations, and no stale entries if --strict-stale)
  1 - Violations found (or stale allowlist entries under --strict-stale)
  2 - Usage / configuration error

Pure Python 3.11+ standard library only; strictly read-only unless
`--write-allowlist` is passed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

SCHEMA_VERSION: str = "1.0"

DEFAULT_MODEL_DIRS: tuple[str, ...] = (
    "engine/src/nemochonk",
    "engine/src/q4lite",
    "engine/src/qwen35",
    "engine/src/ling32",
    "engine/src/inkling2",
    "engine/src/split",
)

DEFAULT_CANONICAL_DIRS: tuple[str, ...] = (
    "engine/include/strata/common",
    "engine/include/strata/core",
    "engine/include/strata/artifact",
    "engine/src/kernels/hip",
)

DEFAULT_CORE_HYGIENE_DIRS: tuple[str, ...] = (
    "engine/src/core",
    "engine/src/mix",
)

# Canonical SSOT helper definitions guarded against non-forwarding redefinition
# under `--check-env-hygiene` (Wave s11p68 permanent CI guard).
SSOT_GUARDED_HELPERS: dict[str, tuple[str, str]] = {
    "is_aligned16": ("engine/src/common/device_math.cuh", "strata::src_common::"),
    "safe_silu_88": ("engine/src/common/device_math.cuh", "strata::src_common::"),
    "safe_sigmoid_88": ("engine/src/common/device_math.cuh", "strata::src_common::"),
    "safe_silu_80_fast": ("engine/src/common/device_math.cuh", "strata::src_common::"),
    "safe_sigmoid_80_fast": ("engine/src/common/device_math.cuh", "strata::src_common::"),
    "rdna3_fdot2_u32": ("engine/src/glimmer/hip/glimmer_device_common.cuh", "strata::glimmer::hip_common::"),
    "swar_sign_negate_i8x4": ("engine/src/glimmer/hip/glimmer_device_common.cuh", "strata::glimmer::hip_common::"),
}
_RE_SSOT_HELPER_DEF = re.compile(
    r"(?:\b(?:bool|float|double|int|uint32_t|uint64_t|int32_t|int64_t|void|auto|unsigned)\b[\s*&]+)"
    r"(" + "|".join(re.escape(k) for k in SSOT_GUARDED_HELPERS) + r")\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{",
)

DEFAULT_ALLOWLIST_REL: str = "tools/kernel_dedup_allowlist.json"

SOURCE_EXTS: frozenset[str] = frozenset(
    {".cu", ".cuh", ".hip", ".hpp", ".h", ".inl", ".inc", ".cpp", ".cc"}
)

SKIP_SUBDIR_NAMES: frozenset[str] = frozenset({"tests", "board_tests", "bench"})

MIN_KERNEL_TOKENS: int = 40
JACCARD_THRESHOLD: float = 0.80
JACCARD_NGRAM: int = 5
THIN_WRAPPER_MAX_STATEMENTS: int = 6
THIN_WRAPPER_MAX_TOKENS: int = 25

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STRING_OR_CHAR = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_RE_STRING_OR_COMMENT = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)
_RE_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9A-Fa-f]+|\d+(?:\.\d+)?[fFuUlL]*|::|<<=|>>=|<=|>=|==|!=|&&|\|\||->|[+\-*/%&|^~!=<>?:;,.()\[\]{}]")

_RE_GLOBAL_KW = re.compile(r"\b__global__\b")
_RE_DEVICE_KW = re.compile(r"\b__device__\b")
_RE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Delegation markers that qualify a small kernel or device helper as a thin wrapper.
_RE_CANONICAL_DELEGATION = re.compile(
    r"\b(?:strata::|gfx1101_|detail::)|::[A-Za-z_][A-Za-z0-9_]*\s*(?:<[^>]*>)?\s*\("
)
_RE_WAVE_CANONICAL_DELEGATION = re.compile(
    r"\b(?:strata::core::wave32_|strata::common::|gfx1101_)"
)

# Wave32/DPP primitive duplication patterns inside __device__ functions.
_RE_RAW_DPP_INTRINSIC = re.compile(
    r"\b(?:__builtin_amdgcn_permlanex16|__builtin_amdgcn_update_dpp|__builtin_amdgcn_mov_dpp)\b"
)
_RE_SHFL_CALL = re.compile(
    r"\b__shfl_(?:xor|down)(?:_sync)?\s*\("
)
_RE_BUTTERFLY_LOOP = re.compile(
    r"\bfor\s*\([^)]*(?:>>=\s*1|/=\s*2)[^)]*\)[^{;]*\{[^}]*__shfl_(?:xor|down)",
    re.DOTALL,
)

# Loader re-implementation patterns inside model directories.
_RE_CANONICAL_LOADER_INCLUDE = re.compile(
    r'#\s*include\s*[<"](?:[^>"]*/)?(?:strata/artifact/(?:gguf_reader|gguf_split|mix1_reader|strata_reader)\.hpp'
    r'|strata/platform/io_uring_direct_loader\.hpp'
    r'|strata/common/gguf_wire\.hpp|strata/common/safetensors_core\.hpp|safetensors_lite\.hpp)[>"]'
)
_RE_GGUF_LOADER_IMPL = re.compile(
    r"\b0x46554747[uUlL]*\b"
    r"|memcmp\s*\([^,]+,\s*\"GGUF\"\s*,\s*4\s*\)"
    r"|\benum\s+(?:class\s+)?(?:GgufValueType|gguf_value_type|GGUFType)\b"
)
_RE_SAFETENSORS_LOADER_IMPL = re.compile(
    r"\"data_offsets\"[^\n]{0,2000}\"__metadata__\"|\"__metadata__\"[^\n]{0,2000}\"data_offsets\"",
    re.DOTALL,
)
_RE_IO_URING_LOADER_IMPL = re.compile(
    r"\b(?:io_uring_setup|io_uring_enter|SYS_io_uring_setup|SYS_io_uring_enter|__NR_io_uring_setup|__NR_io_uring_enter)\b"
)

# Environment-parsing hygiene patterns (prevent regression back from strata::platform::parse_env_int).
_RE_RAW_ATOI_GETENV = re.compile(
    r"\b(?:std::)?(?:atoi|atoll|atol|atof)\s*\(\s*(?:std::)?getenv\s*\("
)
_RE_STATIC_GETENV = re.compile(
    r"\bstatic\b[^;{}\n]*\b(?:std::)?getenv\s*\("
)

# C++ / CUDA / HIP keywords & standard types preserved during token normalization.
_PRESERVED_TOKENS: frozenset[str] = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue",
    "return", "goto", "const", "constexpr", "static", "inline", "volatile", "extern",
    "struct", "class", "union", "enum", "namespace", "using", "typedef", "typename",
    "template", "auto", "void", "bool", "char", "short", "int", "long", "unsigned",
    "signed", "float", "double", "size_t", "ptrdiff_t", "int8_t", "uint8_t", "int16_t",
    "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "half", "__half", "half2",
    "__half2", "_Float16", "__hip_bfloat16", "__hip_bfloat162", "float2", "float4",
    "int2", "int4", "uint2", "uint4", "short4", "ushort4", "short8", "ushort8",
    "true", "false", "nullptr", "sizeof", "alignof", "alignas", "noexcept",
    "static_cast", "reinterpret_cast", "const_cast", "bit_cast",
    "__global__", "__device__", "__host__", "__shared__", "__constant__", "__restrict__",
    "__align__", "__launch_bounds__", "__syncthreads", "__threadfence", "__threadfence_block",
    "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize", "x", "y", "z",
    "fmaf", "expf", "exp2f", "logf", "log2f", "sqrtf", "rsqrtf", "fabsf", "fmaxf", "fminf",
    "__float2half", "__half2float", "__float_as_int", "__int_as_float",
    "__shfl_xor", "__shfl_xor_sync", "__shfl_down", "__shfl_down_sync",
    "__ballot", "__ballot_sync", "__any", "__all", "atomicAdd", "atomicMax", "atomicCAS",
    "STRATA_HIP_LDS_BARRIER",
})

_PUNCT_TOKENS: frozenset[str] = frozenset({"{", "}", "(", ")", "[", "]", ";", ","})


@dataclass(frozen=True)
class ExtractedFunc:
    kind: str  # "global" or "device"
    name: str
    file: str
    model_dir: str  # "" for canonical_dirs
    line: int
    body: str
    norm_tokens: tuple[str, ...]
    body_hash: str
    statement_count: int
    nontrivial_tokens: int


@dataclass(frozen=True)
class DedupViolation:
    rule_id: str  # DUP_GLOBAL_KERNEL | DUP_WAVE_PRIMITIVE | DUP_LOADER_IMPL
    file: str
    line: int
    symbol: str
    message: str
    matched_ref: str = ""
    similarity: float = 1.0

    def allowlist_key(self) -> tuple[str, str, str]:
        return (self.rule_id, self.file, self.symbol)


def _strip_comments_only(src: str) -> str:
    """Remove C/C++ comments while preserving newlines and string literals."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        if tok.startswith("//"):
            return ""
        return tok

    return _RE_STRING_OR_COMMENT.sub(_repl, src)


def _strip_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and replace string/char contents while preserving newlines."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        if tok.startswith("//"):
            return ""
        q = tok[0]
        nl = "\n" * tok.count("\n")
        return f"{q}{nl}{q}"

    return _RE_STRING_OR_COMMENT.sub(_repl, src)


def _skip_balanced(src: str, start: int, open_ch: str, close_ch: str) -> int:
    """Given `src[start] == open_ch`, return index right after matching `close_ch`, or -1."""
    if start >= len(src) or src[start] != open_ch:
        return -1
    depth = 0
    i = start
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _skip_ws(src: str, idx: int) -> int:
    n = len(src)
    while idx < n and src[idx].isspace():
        idx += 1
    return idx


def _normalize_body(body: str) -> tuple[tuple[str, ...], str, int, int]:
    """Normalize a function body into canonicalized tokens, SHA-256 hash, stmt count, and nontrivial token count."""
    raw_tokens = _RE_TOKEN.findall(body)
    ident_map: dict[str, str] = {}
    norm: list[str] = []
    nontrivial = 0
    for tok in raw_tokens:
        if tok not in _PUNCT_TOKENS:
            nontrivial += 1
        if _RE_IDENT.fullmatch(tok) and tok not in _PRESERVED_TOKENS:
            mapped = ident_map.get(tok)
            if mapped is None:
                mapped = f"v{len(ident_map)}"
                ident_map[tok] = mapped
            norm.append(mapped)
        else:
            norm.append(tok)
    norm_tuple = tuple(norm)
    digest = hashlib.sha256(" ".join(norm_tuple).encode("utf-8")).hexdigest()[:16]
    # Approximate statement count by counting ';' (good upper bound for thin-wrapper check).
    stmt_count = body.count(";")
    return norm_tuple, digest, stmt_count, nontrivial


def _parse_func_after_qualifier(
    cleaned: str,
    qual_end: int,
    *,
    kind: str,
    rel_file: str,
    model_dir: str,
    line_no: int,
) -> tuple[ExtractedFunc | None, int]:
    """Parse a `__global__` or `__device__` function definition starting right after the qualifier."""
    n = len(cleaned)
    idx = qual_end
    last_ident = ""
    while idx < n:
        idx = _skip_ws(cleaned, idx)
        if idx >= n:
            return None, idx
        ch = cleaned[idx]
        if ch == "#":
            # Skip preprocessor directive line (handling backslash line continuations).
            while idx < n:
                nl = cleaned.find("\n", idx)
                if nl < 0:
                    idx = n
                    break
                if nl > idx and cleaned[nl - 1] == "\\":
                    idx = nl + 1
                    continue
                idx = nl + 1
                break
            continue
        if ch == ";":
            return None, idx + 1
        if ch == "{":
            # Reached a block before seeing `name(...)`; not a function definition.
            return None, idx + 1
        if ch == "[":
            # Skip C++ attribute `[[...]]`
            end = _skip_balanced(cleaned, idx, "[", "]")
            if end < 0:
                return None, n
            idx = end
            continue
        if ch == "<":
            # Skip template argument list `<...>`
            end = _skip_balanced(cleaned, idx, "<", ">")
            if end < 0:
                return None, n
            idx = end
            continue
        if ch == "(":
            # If preceded by __launch_bounds__ / __attribute__ / decltype / alignas, skip and continue.
            if last_ident in ("__launch_bounds__", "__attribute__", "decltype", "alignas", "__align__"):
                end = _skip_balanced(cleaned, idx, "(", ")")
                if end < 0:
                    return None, n
                idx = end
                last_ident = ""
                continue
            if not last_ident or last_ident in ("if", "for", "while", "switch", "return", "sizeof", "operator"):
                return None, idx + 1
            # Parameter list of the function!
            params_end = _skip_balanced(cleaned, idx, "(", ")")
            if params_end < 0:
                return None, n
            # Scan post-parameter qualifiers until `{` or `;`.
            scan = params_end
            while scan < n:
                scan = _skip_ws(cleaned, scan)
                if scan >= n:
                    return None, n
                c2 = cleaned[scan]
                if c2 == ";":
                    return None, scan + 1
                if c2 == "{":
                    body_end = _skip_balanced(cleaned, scan, "{", "}")
                    if body_end < 0:
                        return None, n
                    body = cleaned[scan + 1 : body_end - 1]
                    norm_tokens, digest, stmt_count, nontrivial = _normalize_body(body)
                    fn = ExtractedFunc(
                        kind=kind,
                        name=last_ident,
                        file=rel_file,
                        model_dir=model_dir,
                        line=line_no,
                        body=body,
                        norm_tokens=norm_tokens,
                        body_hash=digest,
                        statement_count=stmt_count,
                        nontrivial_tokens=nontrivial,
                    )
                    return fn, body_end
                if c2 == "(":
                    end_p = _skip_balanced(cleaned, scan, "(", ")")
                    if end_p < 0:
                        return None, n
                    scan = end_p
                    continue
                if c2 == ":":
                    # Member initializer list or trailing return type -> skip token
                    scan += 1
                    continue
                m_q = _RE_IDENT.match(cleaned, scan)
                if m_q:
                    scan = m_q.end()
                    continue
                scan += 1
            return None, n

        m_id = _RE_IDENT.match(cleaned, idx)
        if m_id:
            tok = m_id.group(0)
            idx = m_id.end()
            # Ignore qualifiers that are not function names.
            if tok in ("__global__", "__device__", "__host__", "static", "inline",
                       "__forceinline__", "__noinline__", "extern", "constexpr",
                       "const", "volatile", "typename", "template", "struct", "class"):
                if tok == "__global__" and kind == "device":
                    return None, idx
                continue
            last_ident = tok
            continue
        if cleaned[idx : idx + 2] == "::":
            idx += 2
            continue
        if ch in ("*", "&"):
            idx += 1
            continue
        if ch == '"':
            # e.g. extern "C"
            end_q = cleaned.find('"', idx + 1)
            idx = (end_q + 1) if end_q >= 0 else n
            continue
        idx += 1
    return None, n


def extract_functions(
    cleaned_src: str,
    *,
    rel_file: str,
    model_dir: str,
) -> tuple[list[ExtractedFunc], list[ExtractedFunc]]:
    """Extract all `__global__` and `__device__` function definitions from comment/string-stripped source."""
    globals_list: list[ExtractedFunc] = []
    devices_list: list[ExtractedFunc] = []
    seen_spans: set[tuple[str, int, str]] = set()

    for m in _RE_GLOBAL_KW.finditer(cleaned_src):
        line_start = cleaned_src.rfind("\n", 0, m.start()) + 1
        if cleaned_src[line_start : m.start()].lstrip().startswith("#"):
            continue
        line_no = cleaned_src.count("\n", 0, m.start()) + 1
        fn, _ = _parse_func_after_qualifier(
            cleaned_src, m.end(), kind="global", rel_file=rel_file, model_dir=model_dir, line_no=line_no
        )
        if fn is not None:
            key = (fn.kind, fn.line, fn.name)
            if key not in seen_spans:
                seen_spans.add(key)
                globals_list.append(fn)

    for m in _RE_DEVICE_KW.finditer(cleaned_src):
        # Skip preprocessor directives and invalid same-line `__global__ __device__`.
        line_start = cleaned_src.rfind("\n", 0, m.start()) + 1
        line_prefix = cleaned_src[line_start : m.start()]
        if line_prefix.lstrip().startswith("#") or "__global__" in line_prefix:
            continue
        line_no = cleaned_src.count("\n", 0, m.start()) + 1
        fn, _ = _parse_func_after_qualifier(
            cleaned_src, m.end(), kind="device", rel_file=rel_file, model_dir=model_dir, line_no=line_no
        )
        if fn is not None:
            key = (fn.kind, fn.line, fn.name)
            if key not in seen_spans:
                seen_spans.add(key)
                devices_list.append(fn)

    return globals_list, devices_list


def is_thin_global_wrapper(fn: ExtractedFunc) -> bool:
    """Return True if a `__global__` kernel is a thin delegating wrapper/recipe."""
    if fn.statement_count <= THIN_WRAPPER_MAX_STATEMENTS and fn.nontrivial_tokens <= THIN_WRAPPER_MAX_TOKENS:
        return bool(_RE_CANONICAL_DELEGATION.search(fn.body))
    return False


def is_thin_wave_alias(fn: ExtractedFunc) -> bool:
    """Return True if a `__device__` helper is a 1-2 statement forwarding alias to canonical wave32 primitives."""
    if fn.statement_count <= 2 and _RE_WAVE_CANONICAL_DELEGATION.search(fn.body):
        return True
    return False


def _token_ngrams(tokens: tuple[str, ...], n: int = JACCARD_NGRAM) -> frozenset[tuple[str, ...]]:
    if len(tokens) < n:
        return frozenset()
    return frozenset(tokens[i : i + n] for i in range(len(tokens) - n + 1))


def _jaccard(a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _collect_source_files(root: Path, rel_dirs: Sequence[str], *, skip_tests: bool) -> list[tuple[Path, str, str]]:
    """Collect `(abs_path, rel_posix, dir_key)` for source files under `rel_dirs`."""
    results: list[tuple[Path, str, str]] = []
    seen: set[Path] = set()
    for rel_dir in rel_dirs:
        norm_dir = rel_dir.strip().rstrip("/")
        if not norm_dir:
            continue
        base = (root / norm_dir).resolve()
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in SOURCE_EXTS:
                continue
            rel_inside = p.relative_to(base)
            if skip_tests and any(part in SKIP_SUBDIR_NAMES for part in rel_inside.parts[:-1]):
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                rel_posix = rp.relative_to(root.resolve()).as_posix()
            except ValueError:
                rel_posix = (Path(norm_dir) / rel_inside).as_posix()
            results.append((rp, rel_posix, norm_dir))
    return results


def check_ssot_helper_duplication(rel_file: str, raw_src: str) -> list[DedupViolation]:
    """Flag non-forwarding local redefinitions of canonical SSOT helpers outside their SSOT header."""
    cleaned = _strip_comments_and_strings(raw_src)
    violations: list[DedupViolation] = []
    for m in _RE_SSOT_HELPER_DEF.finditer(cleaned):
        sym = m.group(1)
        canon_file, canon_ns = SSOT_GUARDED_HELPERS[sym]
        if rel_file == canon_file:
            continue
        brace_idx = m.end() - 1
        end_idx = _skip_balanced(cleaned, brace_idx, "{", "}")
        if end_idx < 0:
            continue
        body = cleaned[brace_idx + 1 : end_idx - 1]
        if canon_ns in body and body.count(";") <= 2:
            continue
        line_no = cleaned.count("\n", 0, m.start()) + 1
        violations.append(
            DedupViolation(
                rule_id="DUP_SSOT_HELPER",
                file=rel_file,
                line=line_no,
                symbol=sym,
                message=(
                    f"Non-forwarding local redefinition of canonical SSOT helper `{sym}`; "
                    f"delegate to `{canon_ns}{sym}` in `{canon_file}`"
                ),
                matched_ref=f"{canon_file}:{sym}",
            )
        )
    return violations


def check_wave_primitives(device_funcs: Sequence[ExtractedFunc]) -> list[DedupViolation]:
    """Detect duplicated Wave32/DPP/shuffle-butterfly primitives inside model dirs."""
    violations: list[DedupViolation] = []
    for fn in device_funcs:
        if not fn.model_dir:
            continue
        if is_thin_wave_alias(fn):
            continue
        reasons: list[str] = []
        if m_dpp := _RE_RAW_DPP_INTRINSIC.search(fn.body):
            reasons.append(f"raw DPP intrinsic `{m_dpp.group(0)}`")
        if _RE_BUTTERFLY_LOOP.search(fn.body):
            reasons.append("warp shuffle butterfly reduction loop")
        elif len(_RE_SHFL_CALL.findall(fn.body)) >= 3:
            reasons.append("multi-step warp shuffle reduction (>=3 __shfl_* calls)")
        if reasons:
            violations.append(
                DedupViolation(
                    rule_id="DUP_WAVE_PRIMITIVE",
                    file=fn.file,
                    line=fn.line,
                    symbol=fn.name,
                    message=(
                        f"Duplicated Wave32/DPP primitive `{fn.name}` ({', '.join(reasons)}); "
                        "delegate to `strata::core::wave32_*` or `strata::common` primitives"
                    ),
                    matched_ref="engine/include/strata/core/hip_wave32_primitives.cuh",
                )
            )
    return violations


def is_unit_test_file(file_path: Path) -> bool:
    """Return True for unit test source/header files (`*_test.*`, `*_tests.*`, `test_*.*`)."""
    stem = file_path.stem.lower()
    return stem.endswith("_test") or stem.endswith("_tests") or stem.startswith("test_")


def check_loader_duplication(file_path: Path, rel_file: str, raw_text: str) -> list[DedupViolation]:
    """Detect re-implemented GGUF, Safetensors, or raw io_uring loaders in model dirs."""
    if is_unit_test_file(file_path):
        return []
    no_comments = _strip_comments_only(raw_text)
    has_canonical_inc = bool(_RE_CANONICAL_LOADER_INCLUDE.search(no_comments))
    violations: list[DedupViolation] = []

    if m := _RE_GGUF_LOADER_IMPL.search(no_comments):
        line_no = no_comments.count("\n", 0, m.start()) + 1
        violations.append(
            DedupViolation(
                rule_id="DUP_LOADER_IMPL",
                file=rel_file,
                line=line_no,
                symbol="gguf_loader",
                message=(
                    f"Re-implemented GGUF container parser (`{m.group(0).strip()}`) in model directory; "
                    "reuse `engine/include/strata/artifact/gguf_reader.hpp`"
                ),
                matched_ref="engine/include/strata/artifact/gguf_reader.hpp",
            )
        )

    if m := _RE_SAFETENSORS_LOADER_IMPL.search(no_comments):
        if not has_canonical_inc:
            line_no = no_comments.count("\n", 0, m.start()) + 1
            violations.append(
                DedupViolation(
                    rule_id="DUP_LOADER_IMPL",
                    file=rel_file,
                    line=line_no,
                    symbol="safetensors_loader",
                    message=(
                        "Re-implemented Safetensors container parser in model directory; "
                        "reuse `engine/src/image/vae/safetensors_lite.hpp`"
                    ),
                    matched_ref="engine/src/image/vae/safetensors_lite.hpp",
                )
            )

    if m := _RE_IO_URING_LOADER_IMPL.search(no_comments):
        line_no = no_comments.count("\n", 0, m.start()) + 1
        violations.append(
            DedupViolation(
                rule_id="DUP_LOADER_IMPL",
                file=rel_file,
                line=line_no,
                symbol="io_uring_loader",
                message=(
                    f"Re-implemented raw io_uring loader (`{m.group(0)}`) in model directory; "
                    "reuse `engine/include/strata/platform/io_uring_direct_loader.hpp`"
                ),
                matched_ref="engine/include/strata/platform/io_uring_direct_loader.hpp",
            )
        )

    return violations


def check_raw_atoi_getenv_hygiene(
    file_path: Path,
    rel_file: str,
    raw_text: str,
    *,
    include_static_getenv: bool = False,
) -> list[DedupViolation]:
    """Detect raw `atoi(getenv(...))` (and optionally `static ... getenv(...)`) patterns."""
    if is_unit_test_file(file_path):
        return []
    no_comments = _strip_comments_only(raw_text)
    violations: list[DedupViolation] = []

    for m in _RE_RAW_ATOI_GETENV.finditer(no_comments):
        line_no = no_comments.count("\n", 0, m.start()) + 1
        violations.append(
            DedupViolation(
                rule_id="DUP_RAW_ATOI_GETENV",
                file=rel_file,
                line=line_no,
                symbol="raw_atoi_getenv",
                message=(
                    f"Raw `{m.group(0).strip()}...)` env parse; "
                    "use `strata::platform::parse_env_int` from "
                    "`engine/include/strata/platform/host_helpers.hpp`"
                ),
                matched_ref="engine/include/strata/platform/host_helpers.hpp",
            )
        )

    if include_static_getenv:
        for m in _RE_STATIC_GETENV.finditer(no_comments):
            line_no = no_comments.count("\n", 0, m.start()) + 1
            violations.append(
                DedupViolation(
                    rule_id="DUP_STATIC_GETENV",
                    file=rel_file,
                    line=line_no,
                    symbol="static_getenv",
                    message=(
                        "Cached `static ... getenv(...)` read; prefer "
                        "`strata::platform::parse_env_int` or uncached env helpers in "
                        "`engine/include/strata/platform/host_helpers.hpp`"
                    ),
                    matched_ref="engine/include/strata/platform/host_helpers.hpp",
                )
            )

    return violations


def check_duplicate_global_kernels(
    model_kernels: Sequence[ExtractedFunc],
    canonical_kernels: Sequence[ExtractedFunc],
) -> list[DedupViolation]:
    """Detect copy-pasted `__global__` kernels across model dirs or duplicating canonical kernels."""
    # Filter out thin wrappers and tiny glue kernels (< MIN_KERNEL_TOKENS).
    active_model = [
        fn for fn in model_kernels
        if not is_thin_global_wrapper(fn) and fn.nontrivial_tokens >= MIN_KERNEL_TOKENS
    ]
    active_canon = [
        fn for fn in canonical_kernels
        if fn.nontrivial_tokens >= MIN_KERNEL_TOKENS
    ]

    model_ngrams = [_token_ngrams(fn.norm_tokens) for fn in active_model]
    canon_ngrams = [_token_ngrams(fn.norm_tokens) for fn in active_canon]

    canon_by_hash: dict[str, ExtractedFunc] = {}
    for fn in active_canon:
        canon_by_hash.setdefault(fn.body_hash, fn)

    violations: list[DedupViolation] = []
    flagged_indices: set[int] = set()

    # 1. Check model kernels against canonical kernels.
    for i, mfn in enumerate(active_model):
        if mfn.body_hash in canon_by_hash:
            cfn = canon_by_hash[mfn.body_hash]
            flagged_indices.add(i)
            violations.append(
                DedupViolation(
                    rule_id="DUP_GLOBAL_KERNEL",
                    file=mfn.file,
                    line=mfn.line,
                    symbol=mfn.name,
                    message=(
                        f"`__global__` kernel `{mfn.name}` duplicates canonical kernel "
                        f"`{cfn.name}` in `{cfn.file}:{cfn.line}` (exact normalized match)"
                    ),
                    matched_ref=f"{cfn.file}:{cfn.name}",
                    similarity=1.0,
                )
            )
            continue

        len_m = len(mfn.norm_tokens)
        best_sim = 0.0
        best_cfn: ExtractedFunc | None = None
        for j, cfn in enumerate(active_canon):
            len_c = len(cfn.norm_tokens)
            if min(len_m, len_c) / max(len_m, len_c) < 0.70:
                continue
            sim = _jaccard(model_ngrams[i], canon_ngrams[j])
            if sim >= JACCARD_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_cfn = cfn
        if best_cfn is not None:
            flagged_indices.add(i)
            violations.append(
                DedupViolation(
                    rule_id="DUP_GLOBAL_KERNEL",
                    file=mfn.file,
                    line=mfn.line,
                    symbol=mfn.name,
                    message=(
                        f"`__global__` kernel `{mfn.name}` closely duplicates canonical kernel "
                        f"`{best_cfn.name}` in `{best_cfn.file}:{best_cfn.line}` "
                        f"(Jaccard={best_sim:.2f})"
                    ),
                    matched_ref=f"{best_cfn.file}:{best_cfn.name}",
                    similarity=round(best_sim, 4),
                )
            )

    # 2. Check cross-model-dir duplication (different model_dir).
    n_model = len(active_model)
    for i in range(n_model):
        fn_a = active_model[i]
        len_a = len(fn_a.norm_tokens)
        for j in range(i + 1, n_model):
            fn_b = active_model[j]
            if fn_a.model_dir == fn_b.model_dir:
                continue
            if j in flagged_indices:
                continue
            if fn_a.body_hash == fn_b.body_hash:
                flagged_indices.add(j)
                violations.append(
                    DedupViolation(
                        rule_id="DUP_GLOBAL_KERNEL",
                        file=fn_b.file,
                        line=fn_b.line,
                        symbol=fn_b.name,
                        message=(
                            f"`__global__` kernel `{fn_b.name}` duplicates `{fn_a.name}` in "
                            f"`{fn_a.file}:{fn_a.line}` (exact normalized match); extract to canonical header"
                        ),
                        matched_ref=f"{fn_a.file}:{fn_a.name}",
                        similarity=1.0,
                    )
                )
                continue
            len_b = len(fn_b.norm_tokens)
            if min(len_a, len_b) / max(len_a, len_b) < 0.70:
                continue
            sim = _jaccard(model_ngrams[i], model_ngrams[j])
            if sim >= JACCARD_THRESHOLD:
                flagged_indices.add(j)
                violations.append(
                    DedupViolation(
                        rule_id="DUP_GLOBAL_KERNEL",
                        file=fn_b.file,
                        line=fn_b.line,
                        symbol=fn_b.name,
                        message=(
                            f"`__global__` kernel `{fn_b.name}` closely duplicates `{fn_a.name}` in "
                            f"`{fn_a.file}:{fn_a.line}` (Jaccard={sim:.2f}); extract to canonical header"
                        ),
                        matched_ref=f"{fn_a.file}:{fn_a.name}",
                        similarity=round(sim, 4),
                    )
                )

    return violations


def load_allowlist(path: Path) -> set[tuple[str, str, str]]:
    """Load ratchet allowlist JSON into a set of `(rule_id, file, symbol)` keys."""
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to load allowlist {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid allowlist schema in {path}: expected object with 'entries' list")
    keys: set[tuple[str, str, str]] = set()
    for item in data["entries"]:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid allowlist entry in {path}: {item!r}")
        rule_id = item.get("rule_id")
        file_rel = item.get("file")
        symbol = item.get("symbol")
        if not (isinstance(rule_id, str) and isinstance(file_rel, str) and isinstance(symbol, str)):
            raise ValueError(f"Allowlist entry missing string rule_id/file/symbol: {item!r}")
        keys.add((rule_id, file_rel, symbol))
    return keys


def write_allowlist(path: Path, violations: Sequence[DedupViolation]) -> dict[str, Any]:
    """Write sorted deterministic ratchet allowlist JSON."""
    unique: dict[tuple[str, str, str], DedupViolation] = {}
    for v in violations:
        unique.setdefault(v.allowlist_key(), v)
    entries = [
        {
            "rule_id": v.rule_id,
            "file": v.file,
            "symbol": v.symbol,
            "matched_ref": v.matched_ref,
        }
        for _, v in sorted(unique.items())
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "Ratchet baseline for legacy kernel/wave/loader duplications in model directories. "
            "New entries must NOT be added; remove entries as files are deduplicated."
        ),
        "entries": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def run_audit(
    root: Path,
    *,
    model_dirs: Sequence[str] = DEFAULT_MODEL_DIRS,
    canonical_dirs: Sequence[str] = DEFAULT_CANONICAL_DIRS,
    allowlist_path: Path | None = None,
    strict_stale: bool = False,
    check_env_hygiene: bool = False,
    core_hygiene_dirs: Sequence[str] = DEFAULT_CORE_HYGIENE_DIRS,
) -> dict[str, Any]:
    """Run full kernel/wave/loader deduplication audit and return structured report."""
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        raise ValueError(f"Root directory does not exist: {resolved_root}")

    model_files = _collect_source_files(resolved_root, model_dirs, skip_tests=True)
    canon_files = _collect_source_files(resolved_root, canonical_dirs, skip_tests=True)
    model_rel_set = {rel_posix for _, rel_posix, _ in model_files}
    core_hygiene_files: list[tuple[Path, str, str]] = []
    if check_env_hygiene:
        core_hygiene_files = [
            item
            for item in _collect_source_files(resolved_root, core_hygiene_dirs, skip_tests=True)
            if item[1] not in model_rel_set
        ]

    model_globals: list[ExtractedFunc] = []
    model_devices: list[ExtractedFunc] = []
    canon_globals: list[ExtractedFunc] = []
    all_violations: list[DedupViolation] = []

    for abs_path, rel_posix, mdir in model_files:
        try:
            raw = abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        cleaned = _strip_comments_and_strings(raw)
        g_fns, d_fns = extract_functions(cleaned, rel_file=rel_posix, model_dir=mdir)
        model_globals.extend(g_fns)
        model_devices.extend(d_fns)
        all_violations.extend(check_loader_duplication(abs_path, rel_posix, raw))
        all_violations.extend(
            check_raw_atoi_getenv_hygiene(
                abs_path,
                rel_posix,
                raw,
                include_static_getenv=check_env_hygiene,
            )
        )
        if check_env_hygiene:
            all_violations.extend(check_ssot_helper_duplication(rel_posix, raw))

    for abs_path, rel_posix, _ in core_hygiene_files:
        try:
            raw = abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        all_violations.extend(
            check_raw_atoi_getenv_hygiene(
                abs_path,
                rel_posix,
                raw,
                include_static_getenv=True,
            )
        )
        all_violations.extend(check_ssot_helper_duplication(rel_posix, raw))

    for abs_path, rel_posix, _ in canon_files:
        try:
            raw = abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        cleaned = _strip_comments_and_strings(raw)
        g_fns, _ = extract_functions(cleaned, rel_file=rel_posix, model_dir="")
        canon_globals.extend(g_fns)

    all_violations.extend(check_duplicate_global_kernels(model_globals, canon_globals))
    all_violations.extend(check_wave_primitives(model_devices))

    # Deduplicate identical (rule_id, file, line, symbol) findings and sort deterministically.
    seen_v: set[tuple[str, str, int, str]] = set()
    deduped_all: list[DedupViolation] = []
    for v in sorted(all_violations, key=lambda x: (x.rule_id, x.file, x.line, x.symbol)):
        vk = (v.rule_id, v.file, v.line, v.symbol)
        if vk not in seen_v:
            seen_v.add(vk)
            deduped_all.append(v)

    allow_keys = load_allowlist(allowlist_path) if allowlist_path is not None else set()
    active_violations: list[DedupViolation] = []
    matched_allow_keys: set[tuple[str, str, str]] = set()
    for v in deduped_all:
        k = v.allowlist_key()
        if k in allow_keys:
            matched_allow_keys.add(k)
        else:
            active_violations.append(v)

    stale_keys = sorted(allow_keys - matched_allow_keys)
    stale_entries = [
        {"rule_id": r, "file": f, "symbol": s} for r, f, s in stale_keys
    ]

    counts = {
        "DUP_GLOBAL_KERNEL": 0,
        "DUP_WAVE_PRIMITIVE": 0,
        "DUP_LOADER_IMPL": 0,
        "DUP_RAW_ATOI_GETENV": 0,
    }
    if check_env_hygiene:
        counts["DUP_STATIC_GETENV"] = 0
        counts["DUP_SSOT_HELPER"] = 0
    for v in active_violations:
        counts[v.rule_id] = counts.get(v.rule_id, 0) + 1

    raw_counts = {
        "DUP_GLOBAL_KERNEL": 0,
        "DUP_WAVE_PRIMITIVE": 0,
        "DUP_LOADER_IMPL": 0,
        "DUP_RAW_ATOI_GETENV": 0,
    }
    if check_env_hygiene:
        raw_counts["DUP_STATIC_GETENV"] = 0
        raw_counts["DUP_SSOT_HELPER"] = 0
    for v in deduped_all:
        raw_counts[v.rule_id] = raw_counts.get(v.rule_id, 0) + 1

    passed = (len(active_violations) == 0) and (not strict_stale or len(stale_entries) == 0)

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "root": str(resolved_root),
        "files_scanned": len(model_files) + len(canon_files) + len(core_hygiene_files),
        "model_files_scanned": len(model_files),
        "canonical_files_scanned": len(canon_files),
        "core_hygiene_files_scanned": len(core_hygiene_files),
        "env_hygiene_enabled": check_env_hygiene,
        "global_kernels_extracted": len(model_globals) + len(canon_globals),
        "device_functions_extracted": len(model_devices),
        "counts": counts,
        "raw_counts": raw_counts,
        "allowlisted_count": len(matched_allow_keys),
        "stale_allowlist": stale_entries,
        "strict_stale": strict_stale,
        "violations": [asdict(v) for v in active_violations],
        "_all_violations_objs": deduped_all,
    }


def _format_human_report(report: dict[str, Any]) -> str:
    c = report["counts"]
    lines = [
        "=== Strata Kernel / Wave / Loader Deduplication Guard ===",
        (
            f"Status: {report['status']} | Files: {report['files_scanned']} "
            f"(model={report['model_files_scanned']}, canonical={report['canonical_files_scanned']}) | "
            f"Violations: DUP_GLOBAL_KERNEL={c['DUP_GLOBAL_KERNEL']} "
            f"DUP_WAVE_PRIMITIVE={c['DUP_WAVE_PRIMITIVE']} DUP_LOADER_IMPL={c['DUP_LOADER_IMPL']} "
            f"DUP_RAW_ATOI_GETENV={c.get('DUP_RAW_ATOI_GETENV', 0)}"
            + (
                f" DUP_STATIC_GETENV={c.get('DUP_STATIC_GETENV', 0)} DUP_SSOT_HELPER={c.get('DUP_SSOT_HELPER', 0)}"
                if report.get("env_hygiene_enabled")
                else ""
            )
            + f" | Allowlisted: {report['allowlisted_count']} | Stale: {len(report['stale_allowlist'])}"
        ),
    ]
    for v in report["violations"]:
        lines.append(
            f"  [FAIL] {v['rule_id']} {v['file']}:{v['line']} ({v['symbol']}) - {v['message']}"
        )
    for st in report["stale_allowlist"]:
        tag = "FAIL" if report["strict_stale"] else "WARN"
        lines.append(
            f"  [{tag}] STALE_ALLOWLIST {st['rule_id']} {st['file']} ({st['symbol']})"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        prog="check_kernel_dedup.py",
        description="Regression-prevention guard against copy-pasted kernels, wave primitives, and loaders in model dirs.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Repository root directory (default: {default_root})",
    )
    parser.add_argument(
        "--model-dirs",
        nargs="+",
        default=list(DEFAULT_MODEL_DIRS),
        help="Model source directories to guard (relative to --root)",
    )
    parser.add_argument(
        "--canonical-dirs",
        nargs="+",
        default=list(DEFAULT_CANONICAL_DIRS),
        help="Canonical shared header/kernel directories (relative to --root)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help=f"Ratchet allowlist JSON file (default: <root>/{DEFAULT_ALLOWLIST_REL})",
    )
    parser.add_argument(
        "--write-allowlist",
        action="store_true",
        help="Write/refresh the ratchet allowlist JSON from current findings and exit 0",
    )
    parser.add_argument(
        "--strict-stale",
        action="store_true",
        help="Fail if the allowlist contains stale entries no longer present in sources",
    )
    parser.add_argument(
        "--check-env-hygiene",
        action="store_true",
        help=(
            "Enable extended env-parsing hygiene checks across engine/src/core/ "
            "and flag cached `static ... getenv(...)` reads in model and core dirs"
        ),
    )
    parser.add_argument(
        "--core-hygiene-dirs",
        nargs="+",
        default=list(DEFAULT_CORE_HYGIENE_DIRS),
        help="Core runtime directories scanned under --check-env-hygiene (relative to --root)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    root = args.root.resolve()
    allowlist_path = (
        args.allowlist
        if args.allowlist is not None
        else (root / DEFAULT_ALLOWLIST_REL)
    )
    if not allowlist_path.is_absolute():
        allowlist_path = root / allowlist_path

    try:
        report = run_audit(
            root,
            model_dirs=args.model_dirs,
            canonical_dirs=args.canonical_dirs,
            allowlist_path=None if args.write_allowlist else allowlist_path,
            strict_stale=args.strict_stale,
            check_env_hygiene=args.check_env_hygiene,
            core_hygiene_dirs=args.core_hygiene_dirs,
        )
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    all_objs: list[DedupViolation] = report.pop("_all_violations_objs")

    if args.write_allowlist:
        written = write_allowlist(allowlist_path, all_objs)
        out = {
            "status": "WRITTEN",
            "allowlist": str(allowlist_path),
            "entries_written": len(written["entries"]),
            "raw_counts": report["raw_counts"],
        }
        if args.as_json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(
                f"Wrote {len(written['entries'])} allowlist entries to {allowlist_path} "
                f"(raw_counts={report['raw_counts']})"
            )
        return 0

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(_format_human_report(report))

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
