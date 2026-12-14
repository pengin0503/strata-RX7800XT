#!/usr/bin/env python3
"""
Qwen4-Only Transparent PLaMo 3 Translate 2B Proxy Module for Strata server.py.

Design invariants (Wave 12, 2026-12-05):
  - Default OFF; strictly gated on Qwen4 models ONLY (100% bypassed for Gemma 4 & all other models).
  - Preserves fenced code blocks, inline code, URLs, file paths, CLI flags, technical identifiers,
    reasoning_content (<think>), and OpenAI tool_calls byte-for-byte untouched via [[Pk]] sentinel
    bijection check.
  - Uses PFN-recommended raw PFML3 on /v1/completions with temperature=0.0, top_p=1.0, top_k=0,
    min_p=0.0, repeat_penalty=1.0, stop=["<|plamo:tag|>", "<|plamo:bos|>"] (zero 107,520-vocab sort
    overhead on CPU).
  - SHA-256 history translation LRU cache keeps prior turns byte-identical to protect Strata's KV prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

JA_SCRIPT_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
QWEN4_MODEL_RE = re.compile(r"qwen4[-_]?35b[-_]?a3b", re.IGNORECASE)

TECH_SPAN_RE = re.compile(
    r"(`[^`\n]+`"
    r"|https?://[^\s)\]>\"']+"
    r"|[A-Za-z]:\\[^\s\"'`<>|]+"
    r"|0x[0-9A-Fa-f]+"
    r"|--?[a-zA-Z0-9][a-zA-Z0-9_-]*"
    r"|\b[a-z]+_[a-z0-9_]+\b"
    r"|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b)"
)

FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)")


@dataclass(frozen=True)
class ProxyConfig:
    enabled: bool = False
    plamo_base_url: str = "http://127.0.0.1:8097/v1"
    plamo_model: str = "plamo-3-translate"
    translate_thinking: bool = False
    form: str = "polite"
    lru_max_entries: int = 2048


def should_activate_proxy(model_name: str, cfg: ProxyConfig, bypass_header: bool = False) -> bool:
    if not cfg.enabled or bypass_header:
        return False
    return bool(QWEN4_MODEL_RE.search(model_name or ""))


def contains_japanese(text: str) -> bool:
    return bool(JA_SCRIPT_RE.search(text or ""))


def mask_prose_spans(prose: str) -> Tuple[str, Dict[str, str]]:
    mapping: Dict[str, str] = {}

    def _repl(m: re.Match[str]) -> str:
        key = f"[[P{len(mapping)}]]"
        mapping[key] = m.group(0)
        return key

    masked = TECH_SPAN_RE.sub(_repl, prose)
    return masked, mapping


def unmask_prose_spans(translated: str, mapping: Dict[str, str]) -> Optional[str]:
    for key in mapping:
        if translated.count(key) != 1:
            return None
    out = translated
    for key, val in mapping.items():
        out = out.replace(key, val, 1)
    return out


def build_pfml3_prompt(
    text: str,
    src_lang: str,
    dst_lang: str,
    sentinels: Dict[str, str],
    form: str = "polite",
    prev_pair: Optional[Tuple[str, str]] = None,
) -> str:
    parts = ["<|plamo:tag|>dataset<|plamo:msg|>translation"]
    if prev_pair is not None:
        prev_src, prev_dst = prev_pair
        parts.append(f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>{src_lang}<|plamo:msg|>{prev_src}")
        form_kv = f"<|plamo:key|>form<|plamo:val|>{form}" if dst_lang == "ja" else ""
        parts.append(f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{dst_lang}{form_kv}<|plamo:msg|>{prev_dst}")
    if sentinels:
        g_entries = "".join(f"<|plamo:index|>{k}<|plamo:item|>{k}" for k in sentinels)
        parts.append(f"<|plamo:tag|>glossary{g_entries}")
    parts.append(f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>{src_lang}<|plamo:msg|>{text}")
    form_kv = f"<|plamo:key|>form<|plamo:val|>{form}" if dst_lang == "ja" else ""
    parts.append(f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{dst_lang}{form_kv}<|plamo:msg|>")
    return "".join(parts)


def build_plamo3_payload(prompt: str, max_tokens: int = 1024, model: str = "plamo-3-translate") -> Dict[str, object]:
    return {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "top_p": 1.0,
        "min_p": 0.0,
        "top_k": 0,
        "repeat_penalty": 1.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "id_slot": 0,
        "stop": ["<|plamo:tag|>", "<|plamo:bos|>"],
    }


class HistoryTranslationLRU:
    def __init__(self, max_entries: int = 2048) -> None:
        self._max = max(0, int(max_entries))
        self._data: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _key(role: str, content: str) -> str:
        return hashlib.sha256(f"{role}\0{content}".encode("utf-8")).hexdigest()

    def get(self, role: str, content: str) -> Optional[str]:
        k = self._key(role, content)
        with self._lock:
            if k not in self._data:
                return None
            self._data.move_to_end(k)
            return self._data[k]

    def put(self, role: str, content: str, translated: str) -> None:
        if self._max <= 0:
            return
        k = self._key(role, content)
        with self._lock:
            self._data[k] = translated
            self._data.move_to_end(k)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


def split_preserving_fences(markdown: str) -> List[Tuple[bool, str]]:
    out: List[Tuple[bool, str]] = []
    pos = 0
    for m in FENCE_SPLIT_RE.finditer(markdown):
        if m.start() > pos:
            out.append((False, markdown[pos : m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    if pos < len(markdown):
        out.append((False, markdown[pos:]))
    return out


def run_self_test() -> None:
    cfg_off = ProxyConfig(enabled=False)
    cfg_on = ProxyConfig(enabled=True)

    assert not should_activate_proxy("qwen4-35b-a3b-balanced", cfg_off)
    assert should_activate_proxy("Qwen4-35B-A3B-Balanced.strata", cfg_on)
    assert not should_activate_proxy("gemma-4-26B-A4B-it", cfg_on)
    assert not should_activate_proxy("gemma-4-12B-unified", cfg_on)
    assert not should_activate_proxy("Qwen4-35B-A3B-Balanced.strata", cfg_on, bypass_header=True)

    sample = "K:\\Strata で `--pool-workers 5` と `cpu_moe` (0x0554) を確認:\n```cpp\nint x = 1;\n```\n詳細: https://github.com/pengin0503/Strata"
    segs = split_preserving_fences(sample)
    assert len(segs) == 3 and segs[1][0] is True and "int x = 1;" in segs[1][1]

    masked, mapping = mask_prose_spans(segs[0][1])
    assert "`--pool-workers 5`" not in masked and "K:\\Strata" not in masked and "0x0554" not in masked
    assert unmask_prose_spans(masked, mapping) == segs[0][1]
    assert unmask_prose_spans("corrupted without sentinels", mapping) is None

    prompt = build_pfml3_prompt(masked, "ja", "en", mapping)
    assert "<|plamo:tag|>glossary" in prompt and "<|plamo:index|>[[P0]]" in prompt
    payload = build_plamo3_payload(prompt)
    assert payload["temperature"] == 0.0 and payload["top_p"] == 1.0 and payload["min_p"] == 0.0 and payload["top_k"] == 0
    assert payload["stop"] == ["<|plamo:tag|>", "<|plamo:bos|>"]

    lru = HistoryTranslationLRU(max_entries=2)
    lru.put("user", "こんにちは", "Hello")
    assert lru.get("user", "こんにちは") == "Hello"
    lru.put("user", "a", "A")
    lru.put("user", "b", "B")
    assert lru.get("user", "こんにちは") is None

    print("ja_translate_proxy.py: SELF-TEST PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-Only PLaMo 3 Transparent Proxy Helper")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
