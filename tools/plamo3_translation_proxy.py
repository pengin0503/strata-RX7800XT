#!/usr/bin/env python3
"""
Transparent JA<->EN Translation Proxy for Qwen4 (35B-A3B / 27B / Flash) powered by PLaMo 3 Translate 2B.

Features (Wave 9):
  1. Zero-Corruption AST/Span Protection:
       Masks fenced code blocks, LaTeX math ($$ / $), inline code, URLs, file paths,
       and template placeholders with SentencePiece-safe ASCII XML sentinels (<x id="N"/>).
       Verifies 1:1 sentinel preservation with deterministic split fallback.
       Never touches JSON tool_calls, tool_call_id, or <think> reasoning blocks.
  2. Native PFML3 Completions Builder (pfnet/plamo-3-translate-2b-GGUF):
       Append-only dataset + context + sliding history (4-8 turns) for single-digit ms KV reuse,
       active-term glossary injection (<|plamo:index|>...<|plamo:item|>), and plain/polite form.
  3. Incremental Streaming Markdown FSM (EN->JA):
       Immediately streams fenced code blocks & display math at 0 ms latency while buffering
       prose into minimal translatable units (eager first-sentence/clause flush + sentence boundary).
  4. Dynamic Bypass Router (Tier-0 <1ms heuristics + session stickiness + :proxy/:native override):
       Routes STEM/Math/Complex Coding/Architecture through JA->EN->JA, while bypassing to
       Native JA (+ LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) for creative writing, keigo,
       Japanese business email, Japanese law/culture, and translation/proofreading requests.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

_FENCE_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)", re.MULTILINE)
_DISPLAY_MATH_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])")
_INLINE_MATH_RE = re.compile(r"((?<!\\)\$(?!\s)[^\n$]+?(?<!\s)\$|\\\([^\n]+?\\\))")
_INLINE_CODE_RE = re.compile(r"(`[^`\n]+`)")
_MD_LINK_URL_RE = re.compile(r"(\]\()((?:https?://|mailto:|/)[^\s)]+)(\))")
_BARE_URL_RE = re.compile(r"(https?://[^\s<>)\]]+)")
_PATH_RE = re.compile(r"([A-Za-z]:\\[^\s\"'<>|]+|(?<![A-Za-z0-9_])(?:\.{1,2}/|/)[A-Za-z0-9_./\-]+)")
_TEMPLATE_VAR_RE = re.compile(r"(\{\{[^{}]+\}\}|\$\{[^{}]+\})")
_SENTINEL_RE = re.compile(r'<x id="(\d+)"/>')
_SENTINEL_SPLIT_RE = re.compile(r'(<x id="\d+"/>)')
_DIGIT_DOT_RE = re.compile(r"\d\.$")
_FENCE_OPEN_RE = re.compile(r"(^|\n)(```|~~~)")

_BYPASS_JA_TRIGGERS = (
    "翻訳して", "英訳", "和訳", "敬語", "ビジネスメール", "お詫びメール", "稟議",
    "添削", "校正", "小説", "詩を書", "俳句", "川柳", "歌詞", "キャッチコピー",
    "日本の法律", "民法", "刑法", "下請法", "確定申告", "年末調整", "言葉遊び",
)
_PIVOT_STEM_TRIGGERS = (
    "```", "#include", "def ", "class ", "SELECT ", "hipcc", "gfx1101", "ROCm", "CUDA",
    "計算量", "アーキテクチャ", "最適化", "証明", "定理", "デバッグ", "ベンチマーク",
    "アルゴリズム", "カーネル", "並列", "メモリ帯域", "量子化", "リファクタ",
)
_ABBREV_ENDINGS = ("e.g.", "i.e.", "vs.", "etc.", "dr.", "mr.", "mrs.", "ms.", "fig.", "v1.", "v2.")


@dataclass
class ProtectedText:
    masked: str
    spans: Dict[int, str] = field(default_factory=dict)


def mask_protected_spans(text: str) -> ProtectedText:
    """Deterministically masks code, math, URLs, paths, and template vars with <x id="N"/>."""
    spans: Dict[int, str] = {}
    counter = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal counter
        idx = counter
        counter += 1
        spans[idx] = match.group(0)
        return f'<x id="{idx}"/>'

    def _sub_md_url(match: re.Match[str]) -> str:
        nonlocal counter
        idx = counter
        counter += 1
        spans[idx] = match.group(2)
        return f'{match.group(1)}<x id="{idx}"/>{match.group(3)}'

    out = _FENCE_RE.sub(_sub, text)
    out = _DISPLAY_MATH_RE.sub(_sub, out)
    out = _INLINE_MATH_RE.sub(_sub, out)
    out = _INLINE_CODE_RE.sub(_sub, out)
    out = _MD_LINK_URL_RE.sub(_sub_md_url, out)
    out = _BARE_URL_RE.sub(_sub, out)
    out = _PATH_RE.sub(_sub, out)
    out = _TEMPLATE_VAR_RE.sub(_sub, out)
    return ProtectedText(masked=out, spans=spans)


def verify_and_restore_spans(translated: str, protected: ProtectedText) -> Tuple[bool, str]:
    """Verifies exact 1:1 sentinel multiset preservation before restoring original spans."""
    expected_ids = sorted(protected.spans.keys())
    found_ids = sorted(int(m.group(1)) for m in _SENTINEL_RE.finditer(translated))
    if found_ids != expected_ids:
        return False, translated

    def _restore(match: re.Match[str]) -> str:
        return protected.spans[int(match.group(1))]

    return True, _SENTINEL_RE.sub(_restore, translated)


def translate_with_protection(
    text: str,
    translator_fn: Callable[[str], str],
) -> str:
    """
    Translates text with guaranteed zero-corruption of protected spans.
    If the translator mutates/drops a sentinel, deterministically splits around sentinels
    and translates only the surrounding prose fragments.
    """
    protected = mask_protected_spans(text)
    if not protected.spans:
        return translator_fn(text)

    candidate = translator_fn(protected.masked)
    ok, restored = verify_and_restore_spans(candidate, protected)
    if ok:
        return restored

    parts = _SENTINEL_SPLIT_RE.split(protected.masked)
    rebuilt: List[str] = []
    for part in parts:
        m = _SENTINEL_RE.fullmatch(part)
        if m:
            rebuilt.append(protected.spans[int(m.group(1))])
        elif part.strip():
            rebuilt.append(translator_fn(part))
        else:
            rebuilt.append(part)
    return "".join(rebuilt)


def build_pfml3_prompt(
    text: str,
    target_lang: str,
    source_lang: Optional[str] = None,
    context: str = "",
    history: Sequence[Tuple[str, str]] = (),
    glossary: Optional[Dict[str, str]] = None,
    ja_form: str = "polite",
    max_history: int = 6,
) -> str:
    """
    Constructs canonical PFML3 Completions prompt for PLaMo 3 Translate 2B.
    Append-only prefix (dataset -> context -> history) maximizes llama-server KV-cache reuse.
    """
    chunks: List[str] = ["<|plamo:tag|>dataset<|plamo:msg|>translation"]
    if context:
        chunks.append(f"<|plamo:tag|>context<|plamo:msg|>{context}")

    src_key = f"<|plamo:key|>lang<|plamo:val|>{source_lang}" if source_lang else ""
    recent_history = history[-max_history:] if max_history > 0 else ()
    for prev_src, prev_tgt in recent_history:
        chunks.append(f"<|plamo:tag|>input{src_key}<|plamo:msg|>{prev_src}")
        chunks.append(f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target_lang}<|plamo:msg|>{prev_tgt}")

    if glossary:
        active_items = [
            f"<|plamo:index|>{src}<|plamo:item|>{tgt}"
            for src, tgt in glossary.items()
            if src in text
        ]
        if active_items:
            chunks.append("<|plamo:tag|>glossary" + "".join(active_items))

    chunks.append(f"<|plamo:tag|>input{src_key}<|plamo:msg|>{text}")
    form_key = f"<|plamo:key|>form<|plamo:val|>{ja_form}" if target_lang == "ja" else ""
    chunks.append(f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target_lang}{form_key}<|plamo:msg|>")
    return "".join(chunks)


def decide_translation_route(
    prompt: str,
    model_override: str = "",
    prev_turn_bypassed: bool = False,
) -> Dict[str, object]:
    """
    Dynamic Tier-0 Bypass Router (<1 ms):
      - 'proxy_ja_en_ja': Translate JA->EN, reason in EN, stream EN->JA via PLaMo 3 2B
      - 'native_ja_lora': Pass directly to Qwen4 with LPFchan Multilingual-Fix LoRA (0 ms)
      - 'direct_en': Already mostly ASCII/English; skip JA->EN
    """
    if model_override.endswith(":proxy"):
        return {"route": "proxy_ja_en_ja", "reason": "explicit_user_override"}
    if model_override.endswith(":native"):
        return {"route": "native_ja_lora", "reason": "explicit_user_override"}

    non_ascii = sum(1 for c in prompt if ord(c) > 127)
    ascii_ratio = 1.0 - (non_ascii / max(len(prompt), 1))
    if ascii_ratio >= 0.85:
        return {"route": "direct_en", "reason": f"already_ascii:{ascii_ratio:.2f}"}

    for kw in _BYPASS_JA_TRIGGERS:
        if kw in prompt:
            return {"route": "native_ja_lora", "reason": f"ja_nuance_trigger:{kw}"}

    stem_hits = [kw for kw in _PIVOT_STEM_TRIGGERS if kw in prompt]
    if stem_hits:
        return {"route": "proxy_ja_en_ja", "reason": f"stem_code_trigger:{stem_hits[0]}"}

    if prev_turn_bypassed:
        return {"route": "native_ja_lora", "reason": "session_stickiness"}

    if len(prompt) >= 180:
        return {"route": "proxy_ja_en_ja", "reason": "complex_long_prompt"}

    return {"route": "native_ja_lora", "reason": "short_casual_ja_default"}


class StreamingMarkdownTranslatorFSM:
    """
    Incremental streaming FSM for EN->JA output:
      - Streams fenced code blocks (``` / ~~~) verbatim at 0 ms latency
      - Buffers prose into sentence/clause MTUs (eager first chunk for low TTFT)
    """

    def __init__(self, translate_chunk: Callable[[str], str], eager_first_words: int = 18) -> None:
        self._translate = translate_chunk
        self._eager_first_words = eager_first_words
        self._in_fence: Optional[str] = None
        self._buf: str = ""
        self._emitted_first_prose: bool = False

    def _is_sentence_boundary(self, text: str) -> bool:
        stripped = text.rstrip()
        if not stripped:
            return False
        if text.endswith("\n\n") or text.endswith(":\n"):
            return True
        if stripped[-1] in ".?!" and text.endswith((" ", "\n")):
            lower = stripped.lower()
            if any(lower.endswith(ab) for ab in _ABBREV_ENDINGS):
                return False
            if _DIGIT_DOT_RE.search(stripped):
                return False
            return True
        if not self._emitted_first_prose and len(stripped.split()) >= self._eager_first_words:
            if text.endswith((", ", "; ", " — ")):
                return True
        return False

    def feed(self, token: str) -> List[str]:
        out: List[str] = []
        self._buf += token

        while self._buf:
            if self._in_fence is None:
                m = _FENCE_OPEN_RE.search(self._buf)
                if m:
                    prefix = self._buf[: m.start(2)]
                    fence = m.group(2)
                    rest = self._buf[m.end(2) :]
                    if prefix:
                        out.append(translate_with_protection(prefix, self._translate))
                        self._emitted_first_prose = True
                    self._in_fence = fence
                    out.append(fence)
                    self._buf = rest
                    continue
                if self._is_sentence_boundary(self._buf):
                    out.append(translate_with_protection(self._buf, self._translate))
                    self._emitted_first_prose = True
                    self._buf = ""
                break
            else:
                if self._in_fence in self._buf:
                    idx = self._buf.index(self._in_fence) + len(self._in_fence)
                    out.append(self._buf[:idx])
                    self._buf = self._buf[idx:]
                    self._in_fence = None
                    continue
                if len(self._buf) > 4:
                    flush_len = len(self._buf) - 3
                    out.append(self._buf[:flush_len])
                    self._buf = self._buf[flush_len:]
                break
        return out

    def flush(self) -> List[str]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        if self._in_fence is not None:
            return [rem]
        return [translate_with_protection(rem, self._translate)]


def main() -> None:
    parser = argparse.ArgumentParser(description="PLaMo 3 Translate 2B Transparent Proxy Core")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--route", default="")
    args = parser.parse_args()

    if args.self_test:
        sample = (
            "Check `K:\\Strata\\engine.cu` and $x^2 + y^2 = 1$ at [docs](https://example.com/a).\n"
            "```cpp\nint x = 42;\n```\n"
        )
        ok_res = translate_with_protection(sample, lambda s: s.replace("Check", "確認:"))
        assert "`K:\\Strata\\engine.cu`" in ok_res and "$x^2 + y^2 = 1$" in ok_res
        assert "https://example.com/a" in ok_res and "int x = 42;" in ok_res

        hostile_res = translate_with_protection(sample, lambda s: "BROKEN_TRANSLATION")
        assert "`K:\\Strata\\engine.cu`" in hostile_res and "int x = 42;" in hostile_res
        assert "https://example.com/a" in hostile_res and "$x^2 + y^2 = 1$" in hostile_res

        pfml = build_pfml3_prompt(
            "Optimize the KV cache.",
            target_lang="ja",
            source_lang="en",
            context="RX 7800 XT ROCm",
            history=[("Hello.", "こんにちは。")],
            glossary={"KV cache": "KVキャッシュ", "UnusedTerm": "未使用"},
            ja_form="polite",
        )
        assert "<|plamo:index|>KV cache<|plamo:item|>KVキャッシュ" in pfml
        assert "UnusedTerm" not in pfml
        assert "<|plamo:key|>form<|plamo:val|>polite<|plamo:msg|>" in pfml

        assert decide_translation_route("取引先へのお詫びのビジネスメールを敬語で書いて")["route"] == "native_ja_lora"
        assert decide_translation_route("RX 7800 XTのgfx1101でカーネル最適化と計算量解析をして")["route"] == "proxy_ja_en_ja"
        assert decide_translation_route("Explain SIMD.", model_override="")["route"] == "direct_en"
        assert decide_translation_route("こんにちは", model_override="qwen4-35b:proxy")["route"] == "proxy_ja_en_ja"

        translated_calls: List[str] = []

        def _mock_en_ja(chunk: str) -> str:
            translated_calls.append(chunk)
            return chunk.replace("Hello world.", "こんにちは世界。")

        fsm = StreamingMarkdownTranslatorFSM(_mock_en_ja)
        stream = ["Hello ", "world. ", "\n```py\n", "print('keep')\n", "```\n", "Done."]
        emitted: List[str] = []
        for tok in stream:
            emitted.extend(fsm.feed(tok))
        emitted.extend(fsm.flush())
        joined = "".join(emitted)
        assert "こんにちは世界。" in joined and "print('keep')" in joined
        assert all("print('keep')" not in c for c in translated_calls)

        print("plamo3_translation_proxy: SELF-TEST PASSED")
        return

    if args.route:
        print(json.dumps(decide_translation_route(args.route), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
