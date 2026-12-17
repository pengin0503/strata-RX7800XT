#!/usr/bin/env python3
"""Shared helpers for RX 7800 XT hardware-free invariant test suites."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
import re
import unittest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_STATIC_GETENV_DIRECT = re.compile(r"\bstatic\s+(?:const\s+)?[^\n;]*\b(?:std::)?getenv\b")
_RE_STATIC_GETENV_LAMBDA = re.compile(
    r"\bstatic\s+(?:const\s+)?[^;{}]*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^}]*\b(?:std::)?getenv\b",
    re.DOTALL,
)
_RE_STATIC_GETENV_STRUCT = re.compile(r"\bstatic\s+struct\b[^;]*\{[^}]*\b(?:std::)?getenv\b", re.DOTALL)
_RE_RAW_ATOI = re.compile(r"\b(?:std::)?atoi\s*\(")


@lru_cache(maxsize=None)
def _read_abs_text(path_str: str) -> str:
    return Path(path_str).read_text(encoding="utf-8")


def read_repo_text(rel_path: str | Path) -> str:
    """Read a UTF-8 file relative to REPO_ROOT (or an absolute Path), cached."""
    p = Path(rel_path)
    return _read_abs_text(str(p if p.is_absolute() else REPO_ROOT / p))


def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ block and line comments while preserving line count."""
    no_block = _RE_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
    return _RE_LINE_COMMENT.sub("", no_block)


def assert_no_static_getenv(test_case: unittest.TestCase, src: str, label: str) -> None:
    """Assert zero static-latched getenv() calls (direct, lambda, or struct)."""
    code = strip_cpp_comments(src)
    test_case.assertIsNone(_RE_STATIC_GETENV_DIRECT.search(code), f"{label}: forbidden static getenv caching")
    test_case.assertIsNone(_RE_STATIC_GETENV_LAMBDA.search(code), f"{label}: forbidden static lambda getenv caching")
    test_case.assertIsNone(_RE_STATIC_GETENV_STRUCT.search(code), f"{label}: forbidden static struct getenv caching")


def assert_no_raw_atoi_getenv(
    test_case: unittest.TestCase,
    src: str,
    label: str,
    *,
    pattern: re.Pattern[str] = _RE_RAW_ATOI,
) -> None:
    """Assert zero raw atoi() (or custom family regex) calls in comment-stripped code."""
    m = pattern.search(strip_cpp_comments(src))
    test_case.assertIsNone(m, f"{label}: forbidden raw {m.group(0) if m else 'atoi('}")


def assert_env_hygiene(
    test_case: unittest.TestCase,
    files: Iterable[str | Path] | Mapping[str | Path, str],
    *,
    atoi_pattern: re.Pattern[str] = _RE_RAW_ATOI,
) -> None:
    """Run static-getenv and raw-atoi hygiene checks across repo paths or {label: src}."""
    items = (
        [(k.name if isinstance(k, Path) else str(k), v) for k, v in files.items()]
        if isinstance(files, Mapping)
        else [(Path(p).name, read_repo_text(p)) for p in files]
    )
    for label, src in items:
        assert_no_static_getenv(test_case, src, label)
        assert_no_raw_atoi_getenv(test_case, src, label, pattern=atoi_pattern)


def extract_function_body(
    src: str,
    signature_re: str,
    *,
    literal: bool = False,
    include_signature: bool = False,
) -> str:
    """Extract the brace-balanced body following a regex or literal signature."""
    if literal:
        sig_start = src.find(signature_re)
        if sig_start < 0:
            raise AssertionError(f"Signature not found: {signature_re}")
        search_from = sig_start + len(signature_re)
    else:
        m = re.search(signature_re, src, flags=re.M)
        if not m:
            raise AssertionError(f"Function not found for pattern: {signature_re}")
        sig_start, search_from = m.start(), m.end() - 1
    start = src.find("{", search_from)
    if start < 0:
        raise AssertionError(f"Opening brace not found for: {signature_re}")
    depth = 0
    for idx in range(start, len(src)):
        if src[idx] == "{":
            depth += 1
        elif src[idx] == "}":
            depth -= 1
            if depth == 0:
                return src[sig_start : idx + 1] if include_signature else src[start : idx + 1]
    raise AssertionError(f"Unclosed brace for: {signature_re}")
