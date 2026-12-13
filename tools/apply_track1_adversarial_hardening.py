#!/usr/bin/env python3
"""Track 1 adversarial review hardening patcher (Python 3 stdlib only).

Idempotent, anchor-verified patcher handling four Track 1 P0/P1 items:
  (a) Opt-in guard for `mix_bf16_gemm_n4_kernel` in
      `engine/src/kernels/cuda/mix_mad1_gfx1101.cu` behind
      `STRATA_MIX_DPP_REDUCE=1` or `STRATA_MIX_PF_FUSE=1` (default OFF so
      `exact` baseline stays bit-exact `0.000000`).
  (b) Avalon `--prefill-chunk auto` lower-bound OOM guard helper
      (`choose_safe_prefill_chunk`) and anchor patcher for
      `engine/src/mix/mix_main.cpp`.
  (c) Build flag verifier/injector for `-march=znver5` and
      `-Wl,--enable-new-dtags` (`DT_RUNPATH` instead of `DT_RPATH`).
  (d) Ledger/snapshot labeler utility `tag_empty_kv_alloc_rows(text)` marking
      512K/1M `pos=15` rows explicitly as `alloc/smoke (pos=15)` distinct from
      `filled`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Callable, Mapping, NamedTuple, Optional, Sequence


# ---------------------------------------------------------------------------
# Constants & idempotency markers
# ---------------------------------------------------------------------------

N4_OPT_IN_MARKER = "// [Track1-Hardening:P0-n4-opt-in]"
AVALON_OOM_MARKER = "// [Track1-Hardening:P0-avalon-oom-guard]"
BUILD_FLAGS_MARKER = "# [Track1-Hardening:P1-build-flags]"
ALLOC_SMOKE_LABEL = "alloc/smoke (pos=15)"

REQUIRED_BUILD_FLAGS = ("-march=znver5", "-Wl,--enable-new-dtags")

N4_HELPER_SNIPPET = """\
// [Track1-Hardening:P0-n4-opt-in] default OFF so exact baseline stays bit-exact 0.000000
static inline bool strata_mix_n4_opt_in_enabled() {
    const char* dpp = std::getenv("STRATA_MIX_DPP_REDUCE");
    const char* pf = std::getenv("STRATA_MIX_PF_FUSE");
    const bool dpp_on = (dpp != nullptr && dpp[0] == '1' && dpp[1] == '\\0');
    const bool pf_on = (pf != nullptr && pf[0] == '1' && pf[1] == '\\0');
    return dpp_on || pf_on;
}
"""

AVALON_CPP_GUARD_SNIPPET = """\
// [Track1-Hardening:P0-avalon-oom-guard] lower-bound OOM guard (64 / 32 fallback)
static inline int strata_choose_safe_prefill_chunk(
    size_t headroom_bytes,
    size_t ws_128,
    size_t ws_64,
    size_t ws_32,
    int selected_chunk) {
    if (headroom_bytes >= ws_128) {
        return selected_chunk;
    }
    if (headroom_bytes >= ws_64) {
        std::fprintf(
            stderr,
            "[WARN] --prefill-chunk auto: headroom (%zu B) < ws(128) (%zu B); "
            "falling back to prefill_chunk=64\\n",
            headroom_bytes,
            ws_128);
        return 64;
    }
    if (headroom_bytes >= ws_32) {
        std::fprintf(
            stderr,
            "[WARN] --prefill-chunk auto: headroom (%zu B) < ws(64) (%zu B); "
            "falling back to prefill_chunk=32\\n",
            headroom_bytes,
            ws_64);
        return 32;
    }
    std::fprintf(
        stderr,
        "[WARN] --prefill-chunk auto: headroom (%zu B) < ws(32) (%zu B); "
        "clamping to prefill_chunk=32 (OOM risk)\\n",
        headroom_bytes,
        ws_32);
    return 32;
}
"""


@dataclasses.dataclass
class PatchResult:
    item: str
    path: str
    status: str  # patched | already_patched | would_patch | needs_patch | anchor_missing | file_missing
    changed: bool
    details: str

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


class PrefillChunkDecision(NamedTuple):
    chunk_size: int
    warning: Optional[str]


# ---------------------------------------------------------------------------
# (a) Opt-in guard for mix_bf16_gemm_n4_kernel
# ---------------------------------------------------------------------------

def is_n4_kernel_opt_in(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True iff STRATA_MIX_DPP_REDUCE=1 or STRATA_MIX_PF_FUSE=1.

    Default is OFF so the `exact` baseline remains bit-exact (0.000000).
    """
    source = os.environ if env is None else env
    return (
        source.get("STRATA_MIX_DPP_REDUCE") == "1"
        or source.get("STRATA_MIX_PF_FUSE") == "1"
    )


_N4_DISPATCH_IF_RE = re.compile(
    r"(?P<prefix>^[ \t]*if\s*\(\s*N\s*==\s*4)(?=[ \t\r\n]*(?:\)|&&))",
    re.MULTILINE,
)


def is_n4_guard_applied(text: str) -> bool:
    return (
        N4_OPT_IN_MARKER in text
        and "strata_mix_n4_opt_in_enabled()" in text
        and "STRATA_MIX_DPP_REDUCE" in text
        and "STRATA_MIX_PF_FUSE" in text
    )


def patch_mix_mad1_n4_guard(text: str) -> tuple[str, bool, str]:
    """Wrap `if (N == 4)` dispatch for `mix_bf16_gemm_n4_kernel` behind opt-in env guard."""
    if is_n4_guard_applied(text):
        return text, False, "already hardened with opt-in env guard"

    if "mix_bf16_gemm_n4_kernel" not in text:
        return text, False, "anchor missing: mix_bf16_gemm_n4_kernel not found"

    # Find the `if (N == 4 ...)` whose nearby body invokes mix_bf16_gemm_n4_kernel.
    target_match: Optional[re.Match[str]] = None
    for match in _N4_DISPATCH_IF_RE.finditer(text):
        window = text[match.end() : match.end() + 600]
        if "mix_bf16_gemm_n4_kernel" in window:
            target_match = match
            break

    if target_match is None:
        return (
            text,
            False,
            "anchor missing: `if (N == 4)` dispatch preceding mix_bf16_gemm_n4_kernel not found",
        )

    prefix = target_match.group("prefix")
    replacement_if = f"{prefix} && strata_mix_n4_opt_in_enabled()"
    updated = (
        text[: target_match.start()]
        + replacement_if
        + text[target_match.end() :]
    )

    # Ensure <cstdlib> is included for std::getenv if not already present.
    if "#include <cstdlib>" not in updated and "#include <stdlib.h>" not in updated:
        updated = "#include <cstdlib>\n" + updated

    # Insert helper right after the last #include line (or at top if none).
    include_matches = list(re.finditer(r"^[ \t]*#include[^\n]*\n", updated, re.MULTILINE))
    if include_matches:
        insert_pos = include_matches[-1].end()
        updated = updated[:insert_pos] + "\n" + N4_HELPER_SNIPPET + "\n" + updated[insert_pos:]
    else:
        updated = N4_HELPER_SNIPPET + "\n" + updated

    return (
        updated,
        True,
        "wrapped `if (N == 4)` dispatch behind STRATA_MIX_DPP_REDUCE=1 / STRATA_MIX_PF_FUSE=1 (default OFF)",
    )


# ---------------------------------------------------------------------------
# (b) Avalon --prefill-chunk auto lower-bound OOM guard
# ---------------------------------------------------------------------------

def choose_safe_prefill_chunk(
    headroom_bytes: int,
    ws_fn: Callable[[int], int],
    candidates: Sequence[int] = (2048, 1024, 512, 256, 128),
) -> PrefillChunkDecision:
    """Choose a safe prefill chunk size with 64/32 fallback below ws_fn(128).

    When `headroom_bytes >= ws_fn(128)`, returns the largest standard candidate
    whose workspace fits within `headroom_bytes` and `warning=None`.
    When `headroom_bytes < ws_fn(128)`, falls back to `64` if `ws_fn(64) <= headroom_bytes`,
    else `32` (with an explicit warning in all fallback cases, noting OOM risk
    if even `ws_fn(32)` exceeds `headroom_bytes`).
    """
    if (
        isinstance(headroom_bytes, bool)
        or (isinstance(headroom_bytes, float) and not math.isfinite(headroom_bytes))
        or headroom_bytes < 0
    ):
        raise ValueError("headroom_bytes must be non-negative")

    ws_128 = ws_fn(128)
    if headroom_bytes >= ws_128:
        ordered = sorted(set(candidates), reverse=True)
        for chunk in ordered:
            if chunk >= 128 and ws_fn(chunk) <= headroom_bytes:
                return PrefillChunkDecision(chunk_size=chunk, warning=None)
        return PrefillChunkDecision(chunk_size=128, warning=None)

    ws_64 = ws_fn(64)
    if headroom_bytes >= ws_64:
        warning = (
            f"WARNING: --prefill-chunk auto headroom ({headroom_bytes} B) is below "
            f"ws(128) ({ws_128} B); falling back to prefill_chunk=64 (ws={ws_64} B)."
        )
        return PrefillChunkDecision(chunk_size=64, warning=warning)

    ws_32 = ws_fn(32)
    if headroom_bytes >= ws_32:
        warning = (
            f"WARNING: --prefill-chunk auto headroom ({headroom_bytes} B) is below "
            f"ws(64) ({ws_64} B); falling back to prefill_chunk=32 (ws={ws_32} B)."
        )
        return PrefillChunkDecision(chunk_size=32, warning=warning)

    warning = (
        f"WARNING: --prefill-chunk auto headroom ({headroom_bytes} B) is below "
        f"ws(32) ({ws_32} B); clamping to prefill_chunk=32 with OOM risk."
    )
    return PrefillChunkDecision(chunk_size=32, warning=warning)


_AVALON_ANCHOR_RE = re.compile(
    r"(?P<headroom>headroom_bytes|vram_headroom)[^\n]*\n(?:[^\n]*\n){0,20}?"
    r"(?P<indent>^[ \t]*)(?P<stmt>(?:int\s+)?prefill_chunk\s*=\s*128\s*;)",
    re.MULTILINE,
)

_AVALON_DYN_UBATCH_RE = re.compile(
    r"(?P<headroom>headroom_b(?:ytes)?|vram_headroom)\b[^\n]*\n(?:[^\n]*\n){0,5}?"
    r"(?P<indent>^[ \t]*)int\s+best_c\s*=\s*128\s*;\n"
    r"(?P<cands_line>[ \t]*const\s+int\s+candidates\s*\[\s*\]\s*=\s*\{[^}]*128[^}]*\}\s*;\n)"
    r"[ \t]*for\s*\(\s*int\s+cand\s*:\s*candidates\s*\)\s*\{\n"
    r"(?P<skip_line>[ \t]*if\s*\([^\n]*\)\s*continue\s*;\n)?"
    r"(?P<ws_body>(?:[^\n]*\n){1,30}?)"
    r"[ \t]*if\s*\(\s*ws\s*<=\s*(?P=headroom)\s*\)\s*\{\n"
    r"[ \t]*best_c\s*=\s*cand\s*;\n"
    r"[ \t]*break\s*;\n"
    r"[ \t]*\}\n"
    r"(?P<loop_end>[ \t]*\})",
    re.MULTILINE,
)


def is_avalon_oom_guard_applied(text: str) -> bool:
    return (
        AVALON_OOM_MARKER in text
        and "strata_choose_safe_prefill_chunk" in text
    )


def patch_mix_main_avalon_guard(text: str) -> tuple[str, bool, str]:
    """Patch `engine/src/mix/mix_main.cpp` with Avalon lower-bound OOM guard."""
    if is_avalon_oom_guard_applied(text):
        return text, False, "already hardened with Avalon 64/32 OOM guard"

    if "--prefill-chunk" not in text and "prefill_chunk" not in text:
        return text, False, "anchor missing: --prefill-chunk / prefill_chunk not found"

    match = _AVALON_ANCHOR_RE.search(text)
    if match is not None:
        indent = match.group("indent")
        stmt = match.group("stmt")
        headroom_var = match.group("headroom")
        guarded_block = (
            f"{indent}{stmt}\n"
            f"{indent}prefill_chunk = strata_choose_safe_prefill_chunk(\n"
            f"{indent}    {headroom_var}, ws_fn(128), ws_fn(64), ws_fn(32), prefill_chunk);"
        )
        updated = text[: match.start("indent")] + guarded_block + text[match.end("stmt") :]
    else:
        dyn_match = _AVALON_DYN_UBATCH_RE.search(text)
        if dyn_match is None:
            return (
                text,
                False,
                "anchor missing: `--prefill-chunk` VRAM headroom `prefill_chunk = 128;` site not found",
            )
        indent = dyn_match.group("indent")
        headroom_var = dyn_match.group("headroom")
        cands_line = dyn_match.group("cands_line")
        skip_line = dyn_match.group("skip_line") or ""
        ws_body = dyn_match.group("ws_body")
        guarded_block = (
            f"{indent}int best_c = 128;\n"
            f"{cands_line}"
            f"{indent}auto ws_fn = [&](int cand) -> size_t {{\n"
            f"{ws_body}"
            f"{indent}    return ws;\n"
            f"{indent}}};\n"
            f"{indent}for (int cand : candidates) {{\n"
            f"{skip_line}"
            f"{indent}    if (ws_fn(cand) <= {headroom_var}) {{\n"
            f"{indent}        best_c = cand;\n"
            f"{indent}        break;\n"
            f"{indent}    }}\n"
            f"{indent}}}\n"
            f"{indent}best_c = strata_choose_safe_prefill_chunk(\n"
            f"{indent}    {headroom_var}, ws_fn(128), ws_fn(64), ws_fn(32), best_c);"
        )
        updated = text[: dyn_match.start("indent")] + guarded_block + text[dyn_match.end("loop_end") :]

    if "#include <cstdio>" not in updated and "#include <stdio.h>" not in updated:
        updated = "#include <cstdio>\n" + updated
    if "#include <cstddef>" not in updated and "#include <stddef.h>" not in updated:
        updated = "#include <cstddef>\n" + updated

    include_matches = list(re.finditer(r"^[ \t]*#include[^\n]*\n", updated, re.MULTILINE))
    if include_matches:
        insert_pos = include_matches[-1].end()
        updated = (
            updated[:insert_pos]
            + "\n"
            + AVALON_CPP_GUARD_SNIPPET
            + "\n"
            + updated[insert_pos:]
        )
    else:
        updated = AVALON_CPP_GUARD_SNIPPET + "\n" + updated

    return (
        updated,
        True,
        "injected Avalon --prefill-chunk auto 64/32 OOM guard helper and call site",
    )


# ---------------------------------------------------------------------------
# (c) Build flag verifier / injector (-march=znver5 & -Wl,--enable-new-dtags)
# ---------------------------------------------------------------------------

def _strip_hash_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def verify_build_flags(text: str) -> dict[str, object]:
    """Verify required Zen 5 AVX-512 and DT_RUNPATH flags in a build file."""
    active_text = _strip_hash_comments(text)
    has_znver5 = bool(
        re.search(r"(?:^|[\s\"'(;:])-march=znver5(?:$|[\s\"');>])", active_text, re.MULTILINE)
    )
    has_new_dtags = bool(
        re.search(
            r"(?:^|[\s\"'(;])-Wl,--enable-new-dtags(?:$|[\s\"');])",
            active_text,
            re.MULTILINE,
        )
    )
    has_disable_new_dtags = "--disable-new-dtags" in active_text
    missing: list[str] = []
    if not has_znver5:
        missing.append("-march=znver5")
    if not has_new_dtags:
        missing.append("-Wl,--enable-new-dtags")
    return {
        "ok": has_znver5 and has_new_dtags and not has_disable_new_dtags,
        "has_znver5": has_znver5,
        "has_enable_new_dtags": has_new_dtags,
        "has_disable_new_dtags": has_disable_new_dtags,
        "missing": missing,
    }


_CMAKE_ANCHOR_RE = re.compile(r"^[ \t]*project\s*\((?:[^()]|\([^()]*\))*\)[ \t]*\n?", re.MULTILINE)
_MAKE_ANCHOR_RE = re.compile(r"^[ \t]*(?:CXXFLAGS|LDFLAGS)\s*[:+?]?=.*\n?", re.MULTILINE)


def patch_build_flags_text(text: str, filename: str = "CMakeLists.txt") -> tuple[str, bool, str]:
    """Idempotently verify/inject `-march=znver5` and `-Wl,--enable-new-dtags`."""
    status = verify_build_flags(text)
    if status["ok"]:
        return text, False, "required build flags already present (-march=znver5, -Wl,--enable-new-dtags)"

    updated = text
    # Replace conflicting --disable-new-dtags if present.
    if status["has_disable_new_dtags"]:
        updated = updated.replace("--disable-new-dtags", "--enable-new-dtags")

    recheck = verify_build_flags(updated)
    if recheck["ok"]:
        return updated, True, "replaced --disable-new-dtags with --enable-new-dtags"

    missing = recheck["missing"]
    lower_name = Path(filename).name.lower()

    if lower_name == "cmakelists.txt" or lower_name.endswith(".cmake"):
        match = _CMAKE_ANCHOR_RE.search(updated)
        if match is None:
            return text, False, "anchor missing: CMake `project(...)` directive not found"
        lines = [BUILD_FLAGS_MARKER]
        if "-march=znver5" in missing:
            lines.append("add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-march=znver5>)")
        if "-Wl,--enable-new-dtags" in missing:
            lines.append("if(UNIX AND NOT APPLE)")
            lines.append("  add_link_options(-Wl,--enable-new-dtags)")
            lines.append("endif()")
        block = "\n".join(lines) + "\n"
        insert_pos = match.end()
        if insert_pos > 0 and not updated[:insert_pos].endswith("\n"):
            block = "\n" + block
        updated = updated[:insert_pos] + block + updated[insert_pos:]
        return updated, True, f"injected CMake build flags: {', '.join(missing)}"

    if lower_name == "makefile" or lower_name.endswith(".mk"):
        match = _MAKE_ANCHOR_RE.search(updated)
        if match is None:
            return text, False, "anchor missing: Makefile CXXFLAGS/LDFLAGS assignment not found"
        lines = [BUILD_FLAGS_MARKER]
        if "-march=znver5" in missing:
            lines.append("CXXFLAGS += -march=znver5")
        if "-Wl,--enable-new-dtags" in missing:
            lines.append("LDFLAGS += -Wl,--enable-new-dtags")
        block = "\n".join(lines) + "\n"
        insert_pos = match.end()
        if insert_pos > 0 and not updated[:insert_pos].endswith("\n"):
            block = "\n" + block
        updated = updated[:insert_pos] + block + updated[insert_pos:]
        return updated, True, f"injected Makefile build flags: {', '.join(missing)}"

    return text, False, f"unsupported build file type: {filename}"


# ---------------------------------------------------------------------------
# (d) Ledger / snapshot labeler utility: tag_empty_kv_alloc_rows(text)
# ---------------------------------------------------------------------------

_CTX_512K_1M_RE = re.compile(
    r"(?:^|[\s|,;(\[])(?:512\s*[kK]|524288|1\s*[mM]|1024\s*[kK]|1048576)(?:$|[\s|,;)\]:/_-])"
)
_POS_15_RE = re.compile(r"\bpos\s*[=:]\s*15\b", re.IGNORECASE)
_FILLED_WORD_RE = re.compile(r"\bfilled\b", re.IGNORECASE)


def tag_empty_kv_alloc_rows(text: str) -> str:
    """Explicitly mark 512K/1M `pos=15` rows as `alloc/smoke (pos=15)` distinct from `filled`.

    Idempotent: rows already containing `alloc/smoke (pos=15)` are left unchanged.
    Non-matching rows (e.g., truly filled 512K/1M rows at high `pos`, or smaller
    contexts) are untouched.
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []

    for line in lines:
        if not (_CTX_512K_1M_RE.search(line) and _POS_15_RE.search(line)):
            out.append(line)
            continue

        if ALLOC_SMOKE_LABEL in line:
            out.append(line)
            continue

        newline = ""
        body = line
        if body.endswith("\r\n"):
            newline = "\r\n"
            body = body[:-2]
        elif body.endswith("\n"):
            newline = "\n"
            body = body[:-1]

        if _FILLED_WORD_RE.search(body):
            tagged = _FILLED_WORD_RE.sub(ALLOC_SMOKE_LABEL, body)
        elif body.strip().startswith("|") and body.strip().endswith("|"):
            # Markdown table row without a `filled` token: append tag inside last cell.
            last_pipe = body.rfind("|")
            prefix = body[:last_pipe].rstrip()
            suffix = body[last_pipe:]
            tagged = f"{prefix} [{ALLOC_SMOKE_LABEL}] {suffix}"
        else:
            tagged = f"{body} | {ALLOC_SMOKE_LABEL}"

        out.append(tagged + newline)

    return "".join(out)


# ---------------------------------------------------------------------------
# Repo orchestration & CLI
# ---------------------------------------------------------------------------

def _discover_build_files(repo_root: Path) -> list[Path]:
    candidates = [
        repo_root / "CMakeLists.txt",
        repo_root / "engine" / "CMakeLists.txt",
        repo_root / "Makefile",
    ]
    found = [p for p in candidates if p.is_file()]
    return found


_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "build"})


def _discover_ledger_files(repo_root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            lower = fname.lower()
            if (lower.endswith(".md") or lower.endswith(".txt")) and (
                "ledger" in lower or "snapshot" in lower
            ):
                found.append(Path(dirpath) / fname)
    found.sort()
    return found


def _apply_transform_to_file(
    *,
    item: str,
    repo_root: Path,
    file_path: Path,
    transform: Callable[[str], tuple[str, bool, str]],
    dry_run: bool,
    verify_only: bool,
) -> PatchResult:
    rel = str(file_path.relative_to(repo_root))
    if not file_path.is_file():
        return PatchResult(
            item=item,
            path=rel,
            status="file_missing",
            changed=False,
            details=f"target file not found: {rel}",
        )

    original = file_path.read_text(encoding="utf-8")
    updated, changed, details = transform(original)

    if details.startswith("anchor missing"):
        return PatchResult(
            item=item,
            path=rel,
            status="anchor_missing",
            changed=False,
            details=details,
        )

    if not changed:
        return PatchResult(
            item=item,
            path=rel,
            status="already_patched",
            changed=False,
            details=details,
        )

    if verify_only:
        return PatchResult(
            item=item,
            path=rel,
            status="needs_patch",
            changed=False,
            details=f"unhardened: {details}",
        )

    if dry_run:
        return PatchResult(
            item=item,
            path=rel,
            status="would_patch",
            changed=True,
            details=f"dry-run: {details}",
        )

    orig_mode = file_path.stat().st_mode
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(file_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
            tmp_f.write(updated)
        os.chmod(tmp_name, orig_mode)
        os.replace(tmp_name, file_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return PatchResult(
        item=item,
        path=rel,
        status="patched",
        changed=True,
        details=details,
    )


def run_hardening(
    repo_root: Path,
    *,
    dry_run: bool = False,
    verify_only: bool = False,
) -> tuple[bool, list[PatchResult]]:
    """Run all 4 Track 1 adversarial hardening transforms against `repo_root`."""
    results: list[PatchResult] = []

    # (a) mix_mad1_gfx1101.cu opt-in guard
    cu_path = repo_root / "engine" / "src" / "kernels" / "cuda" / "mix_mad1_gfx1101.cu"
    results.append(
        _apply_transform_to_file(
            item="n4_opt_in_guard",
            repo_root=repo_root,
            file_path=cu_path,
            transform=patch_mix_mad1_n4_guard,
            dry_run=dry_run,
            verify_only=verify_only,
        )
    )

    # (b) mix_main.cpp Avalon --prefill-chunk auto lower-bound OOM guard
    mix_main_path = repo_root / "engine" / "src" / "mix" / "mix_main.cpp"
    results.append(
        _apply_transform_to_file(
            item="avalon_prefill_oom_guard",
            repo_root=repo_root,
            file_path=mix_main_path,
            transform=patch_mix_main_avalon_guard,
            dry_run=dry_run,
            verify_only=verify_only,
        )
    )

    # (c) Build flags verifier/injector
    build_files = _discover_build_files(repo_root)
    if not build_files:
        results.append(
            PatchResult(
                item="build_flags",
                path="CMakeLists.txt",
                status="file_missing",
                changed=False,
                details="no CMakeLists.txt or Makefile found under repo root",
            )
        )
    else:
        for bf in build_files:
            results.append(
                _apply_transform_to_file(
                    item="build_flags",
                    repo_root=repo_root,
                    file_path=bf,
                    transform=lambda txt, name=bf.name: patch_build_flags_text(txt, name),
                    dry_run=dry_run,
                    verify_only=verify_only,
                )
            )

    # (d) Ledger/snapshot empty KV alloc row tagger
    ledger_files = _discover_ledger_files(repo_root)
    for lf in ledger_files:
        def _ledger_transform(txt: str) -> tuple[str, bool, str]:
            tagged = tag_empty_kv_alloc_rows(txt)
            if tagged == txt:
                return txt, False, "all 512K/1M pos=15 rows already tagged as alloc/smoke (pos=15)"
            return tagged, True, "tagged 512K/1M pos=15 rows as alloc/smoke (pos=15)"

        results.append(
            _apply_transform_to_file(
                item="ledger_kv_alloc_tags",
                repo_root=repo_root,
                file_path=lf,
                transform=_ledger_transform,
                dry_run=dry_run,
                verify_only=verify_only,
            )
        )

    if verify_only:
        ok = all(r.status == "already_patched" for r in results)
    else:
        ok = all(r.status in {"patched", "already_patched", "would_patch"} for r in results)

    return ok, results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply or verify Track 1 adversarial review hardening patches."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Path to the target repository root (default: current directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report planned changes without modifying files.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify all hardening items are already applied; exit non-zero otherwise.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    mode = "verify_only" if args.verify_only else ("dry_run" if args.dry_run else "apply")
    ok, results = run_hardening(
        repo_root,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
    )

    if args.json_output:
        payload = {
            "repo_root": str(repo_root),
            "mode": mode,
            "ok": ok,
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Track 1 Adversarial Hardening ({mode}) @ {repo_root}")
        for r in results:
            print(f"  [{r.status}] {r.item} ({r.path}): {r.details}")
        print(f"Overall: {'OK' if ok else 'FAILED'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
