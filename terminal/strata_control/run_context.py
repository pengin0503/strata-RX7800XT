#!/usr/bin/env python3
"""Unified run-config context length parser (backported from upstream Niko1221/Strata PR #8118)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

CONTEXT_FLAGS: tuple[str, ...] = ("--max-context", "--max-ctx", "--ctx", "--context")
ARCH_CONTEXT_FLAG: dict[str, str] = {
    "hy4-flash": "--context",
    "ling32": "--ctx",
}
MAX_VALID_CONTEXT = 16_777_216


def _parse_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 1 <= raw <= MAX_VALID_CONTEXT else None
    if not isinstance(raw, str):
        return None
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    raw = raw.lstrip('0')
    if not raw or len(raw) > len(str(MAX_VALID_CONTEXT)):
        return None
    val = int(raw)
    return val if 1 <= val <= MAX_VALID_CONTEXT else None


def context_option(args: Sequence[Any], arch: str = "") -> tuple[int, str] | None:
    """Index and spelling of the effective saved option. Q4 Lite assigns both max flags
    to the same field in argv order. Preserve the architecture-specific overrides."""
    preferred = ARCH_CONTEXT_FLAG.get(str(arch).strip().lower())
    groups = ((preferred,), CONTEXT_FLAGS[:2], ("--ctx",), ("--context",))
    for flags in groups:
        if not flags[0]:
            continue
        for i in range(len(args) - 1, -1, -1):
            if isinstance(args[i], str):
                flag = args[i].partition("=")[0]
                if flag in flags:
                    return i, flag
    return None


def context_tokens(cfg: Mapping[str, Any] | None) -> int | None:
    if not isinstance(cfg, Mapping):
        return None
    args = cfg.get("args")
    if not isinstance(args, (list, tuple)):
        return None
    option = context_option(args, cfg.get("arch") or "")
    if option is None:
        return None
    i, flag = option
    if args[i] != flag:
        return _parse_positive_int(args[i][len(flag) + 1:])
    return _parse_positive_int(args[i + 1]) if i + 1 < len(args) else None
