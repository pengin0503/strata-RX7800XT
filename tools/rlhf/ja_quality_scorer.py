#!/usr/bin/env python3
"""Fast Japanese Naturalness & Quality Auto-Scorer for Strata Desktop RLHF.

Target repo path: tools/rlhf/ja_quality_scorer.py
Pure Python 3.11+ standard-library-only (zero third-party packages,
zero subprocess/eval/exec).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

SCORE_WEIGHTS: dict[str, float] = {
    "repetition_loop_score": 0.22,
    "translationese_score": 0.18,
    "register_consistency_score": 0.16,
    "script_balance_score": 0.18,
    "structure_integrity_score": 0.14,
    "conciseness_score": 0.12,
}

# Strictly Simplified-Chinese-only characters (zero overlap with Japanese JIS Joyo/Jinmeiyo kanji)
STRICT_SC_CHARS: frozenset[str] = frozenset(
    "这们为说请觉欢经经过进还运选"
    "么书买产亲仅从众优伤价伟传关兴养农创别动务华协厂历厉发变听员"
    "问间题现实际应该结统计设备处对导层岁师帮并广开张录归忆态总爱"
    "战报护据无时显术极构标样检权气汉测济热电确离种积简线组织终给"
    "续维网罗习联节获补见观规视认让议记讲许论证评识词译试话详语误"
    "读课调谈谢负贡财责质费资赛车转轮软轻载较输达连远违适逻错键长"
    "门闭阅队阳难页项顺须预领频风飞马验鱼鸟"
    "个头络码写库执览盘缓帧图乐汇辑级稳环启签栏块链单夹档账户钥锁卫险"
)

JAPANESE_BOTSU_COMPOUNDS_RE = re.compile(
    r"(?:没収|没頭|没入|没落|没後|没年|没交渉|没個性|没常識|没却|没義道|埋没|日没|出没|沈没|水没|全没|戦没|病没|死没|陥没)"
)

# Strictly non-Japanese Chinese discourse/grammar phrases that leak even without SC characters
ZH_PHRASE_LEAK_RE = re.compile(
    r"(?:可以|但是|或者|而是|您好|如下所示|以及|由于|因此|此外|首先|其次|例如|比如|就是|正在|目前)"
)

_ZERO_WIDTH_RE = re.compile(r"[\x00\u00ad\u200b\u200c\u200d\u2060\ufeff]")

FENCED_CODE_BLOCK_RE = re.compile(r"(?m)^[ \t]{0,3}```[^\n]*\n.*?^[ \t]{0,3}```[ \t]*$", re.DOTALL)
UNCLOSED_FENCE_TAIL_RE = re.compile(r"(?m)^[ \t]{0,3}```[^\n]*\n.*$", re.DOTALL)
FENCE_LINE_RE = re.compile(r"(?m)^[ \t]{0,3}```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
QUOTED_SPAN_RE = re.compile(r"「[^」]*」|『[^』]*』")

HIRAGANA_RE = re.compile(r"[\u3040-\u309F]")
KATAKANA_RE = re.compile(r"[\u30A0-\u30FF\u31F0-\u31FF\uFF66-\uFF9F]")
KANJI_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u3005]")
LATIN_RE = re.compile(r"[A-Za-z]")
CONTENT_CHAR_RE = re.compile(
    r"[\u3040-\u30FF\u31F0-\u31FF\uFF66-\uFF9F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u3005A-Za-z0-9\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A]"
)

TRANSLATIONESE_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?:それは|これは|それらは|これらは)[^。！？\n]{1,35}です(?:[。！]|が|ね|よ|$)"), 1.25),
    (re.compile(r"ことができます|ことが可能です|ことができるでしょう"), 1.15),
    (re.compile(r"ことは(?:非常に|とても|極めて)?(?:重要|大切|不可欠|必須)です"), 1.35),
    (re.compile(r"あなたの(?:質問|コード|システム|環境|プロジェクト|問題|目標|ニーズ|要件|設定|データ|ファイル|アプリ|タスク|チーム|ビジネス)"), 1.20),
    (re.compile(r"(?:^|[。、！？\s])あなた(?:は|が|に|を)"), 0.90),
    (re.compile(r"によって(?:提供|作成|生成|サポート|管理|実行|制御|設計|維持)され(?:ます|ています|ており|る)"), 1.30),
    (re.compile(r"することを確認してください|することを忘れないでください"), 1.15),
    (re.compile(r"(?:結論として(?:は)?|要約すると|まとめると、|以上のことから)、"), 0.85),
    (re.compile(r"という事実(?:は|が|を|に)"), 1.00),
    (re.compile(r"以下の(?:手順|ステップ|ポイント|理由|方法)(?:に従う|を確認する|を使用する)ことで"), 0.95),
    (re.compile(r"(?:私|わたし)は[^。！？\n]{1,25}(?:だと思います|と考えます|を提案します)"), 0.85),
    (re.compile(r"において(?:非常に)?重要な役割を果た(?:します|しています|す)"), 1.10),
    (re.compile(r"を考慮に入れること(?:が|は)(?:重要|大切|必要)です"), 1.15),
    (re.compile(r"に留意(?:してください|する必要があります)"), 0.90),
)

FILLER_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"ご質問ありがとうございます"), 1.20),
    (re.compile(r"(?:素晴らしい|良い|とても良い)質問です"), 1.20),
    (re.compile(r"もちろんです[！!。]"), 1.00),
    (re.compile(r"喜んでお手伝い(?:します|いたします)"), 1.10),
    (re.compile(r"お手伝いできて(?:嬉しい|うれしい)です"), 1.10),
    (re.compile(r"何か(?:他に|ほかに)(?:ご質問|お手伝いできること|不明な点|ご不明点)[^。！？\n]{0,25}(?:ありますか|お知らせください|お聞かせください|どうぞ|お気軽に)"), 1.15),
    (re.compile(r"(?:お役に立てれば|ご参考になれば)(?:幸い|嬉しい)です"), 0.95),
    (re.compile(r"それでは、?(?:さっそく|早速)?(?:見ていきましょう|始めましょう|解説していきましょう)"), 0.90),
    (re.compile(r"以下に(?:詳細|手順|回答|説明|概要)を(?:記載|説明|紹介|まとめ)(?:します|いたします)[。:]?"), 0.85),
    (re.compile(r"お気軽に(?:ご質問|お問い合わせ|お尋ね)ください"), 0.90),
)

POLITE_END_RE = re.compile(
    r"(?:"
    r"ませんでした|でしょうか|ましょうか|ましたか|でしたか|ですよね|ますよね|"
    r"でしょう|ましょう|ございます|いたします|おります|"
    r"ください|なさい|ませんか|ですか|ますか|ですね|ますね|ですよ|ますよ|"
    r"ました|でした|ません|です|ます"
    r")$"
)

PLAIN_END_RE = re.compile(
    r"(?:"
    r"である|であった|ではない|でない|だろう|だった|"
    r"べきだ|はずだ|わけだ|ものだ|ことだ|のだ|んだ|そうだ|ようだ|"
    r"[\u4E00-\u9FFF\u30A0-\u30FF]だ|"
    r"(?:する|した|できる|できた|ある|あった|いる|いた|なる|なった|"
    r"れる|られる|せる|させる|ない|なかった|くる|きた|いく|いった|"
    r"おく|おいた|みる|みた|しまう|しまった|やすい|にくい|ほしい|たい|"
    r"高い|低い|多い|少ない|大きい|小さい|強い|弱い|速い|早い|遅い|"
    r"良い|よい|いい|悪い|新しい|古い|正しい|難しい|易しい|長い|短い|広い|狭い)"
    r")$"
)

CHAR_RUN_RE = re.compile(r"([^\s\-=*_~#`|>])\1{5,}")
CONSECUTIVE_LOOP_RE = re.compile(r"(.{4,80}?)\1{2,}", re.DOTALL)
_HORIZ_WS_RE = re.compile(r"[ \t]+")
_ALL_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"[。！？\n]+")
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+・]|\d+[.)．、])\s*")
_REG_SPLIT_RE = re.compile(r"[。！？!?]+")
_TRUNC_END_RE = re.compile(r"(?:[、，,・]|(?:の|を|に|が|は|で|と|て|へ|や|も|けど|けれど|ため|から))$")
_EXCESS_BLANK_RE = re.compile(r"\n{4,}")


def _clamp01(value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _sanitize_input(text: Any) -> str:
    if text is None:
        return ""
    raw = text if isinstance(text, str) else str(text)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = _ZERO_WIDTH_RE.sub("", raw)
    raw = unicodedata.normalize("NFC", raw)
    return raw


def _strip_code_and_urls(text: str) -> str:
    prose = FENCED_CODE_BLOCK_RE.sub("\n", text)
    if len(FENCE_LINE_RE.findall(prose)) % 2 == 1:
        prose = UNCLOSED_FENCE_TAIL_RE.sub("\n", prose)
    prose = INLINE_CODE_RE.sub(" ", prose)
    prose = URL_RE.sub(" ", prose)
    return prose


def _score_repetition_loop(text: str, prose: str) -> tuple[float, dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return 0.0, {"char_runs": 0, "consecutive_loops": 0, "tail_loop": False, "dup_sentence_ratio": 0.0}

    penalty = 0.0
    char_runs = CHAR_RUN_RE.findall(prose)
    if char_runs:
        penalty += min(0.45, 0.20 * len(char_runs))

    normalized_no_ws = _HORIZ_WS_RE.sub(" ", prose)
    # Guard against regex backtracking on very large inputs
    loop_scan_text = (
        normalized_no_ws[:8000] + "\n" + normalized_no_ws[-4000:]
        if len(normalized_no_ws) > 12000
        else normalized_no_ws
    )
    loop_matches = list(CONSECUTIVE_LOOP_RE.finditer(loop_scan_text))
    meaningful_loops = [
        m for m in loop_matches if CONTENT_CHAR_RE.search(m.group(1))
    ]
    if meaningful_loops:
        max_loop_span = max(m.end() - m.start() for m in meaningful_loops)
        loop_ratio = max_loop_span / max(1, len(loop_scan_text))
        penalty += min(0.85, 0.38 + 0.18 * (len(meaningful_loops) - 1) + 0.65 * loop_ratio)

    tail = normalized_no_ws[-220:]
    tail_loop = False
    if len(tail) >= 24:
        for gram_len in (8, 12, 18, 28):
            if len(tail) < gram_len * 3:
                continue
            counts = Counter(tail[i : i + gram_len] for i in range(0, len(tail) - gram_len + 1, 2))
            if counts:
                top_gram, top_cnt = counts.most_common(1)[0]
                if top_cnt >= 3 and CONTENT_CHAR_RE.search(top_gram):
                    tail_loop = True
                    break
    if tail_loop:
        penalty += 0.45

    raw_sentences = [
        cs for s in _SENT_SPLIT_RE.split(prose) if len(cs := _ALL_WS_RE.sub("", s)) >= 8
    ]
    dup_ratio = 0.0
    if len(raw_sentences) >= 3:
        unique_cnt = len(set(raw_sentences))
        dup_ratio = (len(raw_sentences) - unique_cnt) / len(raw_sentences)
        if dup_ratio > 0.20:
            penalty += min(0.60, (dup_ratio - 0.15) * 1.15)

    compact_prose = _ALL_WS_RE.sub("", prose)
    if len(compact_prose) >= 120:
        grams = [compact_prose[i : i + 12] for i in range(0, len(compact_prose) - 11, 4)]
        if grams:
            unique_gram_ratio = len(set(grams)) / len(grams)
            if unique_gram_ratio < 0.72:
                penalty += min(0.50, (0.72 - unique_gram_ratio) * 1.4)

    score = _clamp01(1.0 - penalty)
    return round(score, 4), {
        "char_runs": len(char_runs),
        "consecutive_loops": len(meaningful_loops),
        "tail_loop": tail_loop,
        "dup_sentence_ratio": round(dup_ratio, 4),
    }


def _score_translationese(prose: str) -> tuple[float, dict[str, Any]]:
    compact_len = len(_ALL_WS_RE.sub("", prose))
    if compact_len == 0:
        return 1.0, {"hit_count": 0, "weighted_hits": 0.0}

    hit_count = 0
    weighted_hits = 0.0
    for pattern, weight in TRANSLATIONESE_PATTERNS:
        matches = pattern.findall(prose)
        if matches:
            hit_count += len(matches)
            weighted_hits += len(matches) * weight

    if hit_count == 0:
        return 1.0, {"hit_count": 0, "weighted_hits": 0.0}

    density = weighted_hits / max(1.0, compact_len / 160.0)
    penalty = min(0.95, 0.12 * weighted_hits + 0.14 * density)
    score = _clamp01(1.0 - penalty)
    return round(score, 4), {
        "hit_count": hit_count,
        "weighted_hits": round(weighted_hits, 3),
    }


def _score_register_consistency(prose: str) -> tuple[float, dict[str, Any]]:
    cleaned = QUOTED_SPAN_RE.sub("", prose)
    polite_count = 0
    plain_count = 0

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "|", ">", "---", "===", "***")):
            continue
        line = _LIST_PREFIX_RE.sub("", line)
        for seg in _REG_SPLIT_RE.split(line):
            s = seg.strip(" \t　」』）)】、,：:…・")
            if len(s) < 6 or not (HIRAGANA_RE.search(s) or KANJI_RE.search(s)):
                continue
            if POLITE_END_RE.search(s):
                polite_count += 1
            elif PLAIN_END_RE.search(s):
                plain_count += 1

    total = polite_count + plain_count
    if total <= 1:
        dominant = "keigo" if polite_count == 1 else ("joutai" if plain_count == 1 else "neutral")
        return 1.0, {"polite_sentences": polite_count, "plain_sentences": plain_count, "dominant": dominant}

    minority = min(polite_count, plain_count)
    if minority == 0:
        dominant = "keigo" if polite_count > 0 else "joutai"
        return 1.0, {"polite_sentences": polite_count, "plain_sentences": plain_count, "dominant": dominant}

    mix_ratio = minority / total
    penalty = min(0.92, mix_ratio * 1.55 + 0.14)
    score = _clamp01(1.0 - penalty)
    return round(score, 4), {"polite_sentences": polite_count, "plain_sentences": plain_count, "dominant": "mixed"}


def _score_script_balance(prose: str) -> tuple[float, dict[str, Any]]:
    hira = len(HIRAGANA_RE.findall(prose))
    kata = len(KATAKANA_RE.findall(prose))
    kanji = len(KANJI_RE.findall(prose))
    latin = len(LATIN_RE.findall(prose))
    jp_total = hira + kata + kanji

    sc_found: list[str] = [ch for ch in prose if ch in STRICT_SC_CHARS]
    if "没" in prose:
        prose_without_jp_botsu = JAPANESE_BOTSU_COMPOUNDS_RE.sub("", prose)
        sc_found.extend("没" for ch in prose_without_jp_botsu if ch == "没")

    zh_phrases: list[str] = ZH_PHRASE_LEAK_RE.findall(prose)
    zh_leak_detected = bool(sc_found or zh_phrases)

    sc_penalty = min(0.88, 0.28 + 0.12 * len(sc_found)) if sc_found else 0.0
    zh_phrase_penalty = min(0.75, 0.22 + 0.14 * len(zh_phrases)) if zh_phrases else 0.0
    zh_total_penalty = min(0.92, sc_penalty + zh_phrase_penalty)

    ratio_penalty = 0.0
    hira_ratio = hira / jp_total if jp_total > 0 else 0.0
    kanji_ratio = kanji / jp_total if jp_total > 0 else 0.0
    kata_ratio = kata / jp_total if jp_total > 0 else 0.0

    if jp_total < 5:
        if latin >= 20:
            ratio_penalty = 0.70
        elif jp_total == 0:
            ratio_penalty = 0.85
    elif jp_total >= 20:
        if hira_ratio < 0.16:
            ratio_penalty += min(0.45, (0.16 - hira_ratio) * 2.5)
        elif hira_ratio > 0.88:
            ratio_penalty += min(0.35, (hira_ratio - 0.88) * 2.5)
        if kanji_ratio > 0.65:
            ratio_penalty += min(0.35, (kanji_ratio - 0.65) * 1.4)

    score = _clamp01(1.0 - zh_total_penalty - ratio_penalty)
    return round(score, 4), {
        "hiragana": hira,
        "katakana": kata,
        "kanji": kanji,
        "latin": latin,
        "hiragana_ratio": round(hira_ratio, 3),
        "katakana_ratio": round(kata_ratio, 3),
        "kanji_ratio": round(kanji_ratio, 3),
        "sc_chars_found": sorted(set(sc_found)),
        "sc_char_count": len(sc_found),
        "zh_phrase_leaks": sorted(set(zh_phrases)),
        "zh_phrase_count": len(zh_phrases),
        "zh_leak_detected": zh_leak_detected,
    }


def _score_structure_integrity(text: str, prose: str) -> tuple[float, dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return 0.0, {"unclosed_code_fence": False, "unbalanced_brackets": 0, "truncated_ending": True}

    penalty = 0.0
    fence_count = len(FENCE_LINE_RE.findall(text))
    unclosed_fence = (fence_count % 2) == 1
    if unclosed_fence:
        penalty += 0.45

    bracket_pairs = (("「", "」"), ("『", "』"), ("（", "）"))
    unbalanced_count = 0
    for opener, closer in bracket_pairs:
        depth = 0
        for ch in prose:
            if ch == opener:
                depth += 1
            elif ch == closer:
                if depth > 0:
                    depth -= 1
                else:
                    unbalanced_count += 1
        unbalanced_count += depth

    if unbalanced_count > 0:
        penalty += min(0.55, 0.22 * unbalanced_count)

    truncated_ending = False
    ends_with_closed_fence = (not unclosed_fence) and stripped.endswith("```")
    lines = stripped.splitlines()
    last_line = lines[-1].strip() if lines else ""
    ends_with_table_or_heading = last_line.startswith(("#", "|"))

    if not ends_with_closed_fence and not ends_with_table_or_heading and len(stripped) >= 15:
        valid_end_chars = "。！？!?.」』）)】\"'”’…〜ー:`"
        if stripped[-1] not in valid_end_chars:
            if _TRUNC_END_RE.search(stripped):
                truncated_ending = True
                penalty += 0.30
            elif len(last_line) >= 30:
                truncated_ending = True
                penalty += 0.20

    score = _clamp01(1.0 - penalty)
    return round(score, 4), {
        "unclosed_code_fence": unclosed_fence,
        "unbalanced_brackets": unbalanced_count,
        "truncated_ending": truncated_ending,
    }


def _score_conciseness(text: str, prose: str) -> tuple[float, dict[str, Any]]:
    compact = _ALL_WS_RE.sub("", text)
    if len(compact) < 10:
        return 0.20 if compact else 0.0, {"filler_hits": 0, "excess_blank_lines": 0}

    penalty = 0.0
    filler_hits = 0
    filler_weight = 0.0

    for pattern, weight in FILLER_PATTERNS:
        matches = pattern.findall(prose)
        if matches:
            filler_hits += len(matches)
            filler_weight += len(matches) * weight

    if filler_hits > 0:
        short_factor = 1.35 if len(compact) < 140 else 1.0
        penalty += min(0.65, 0.16 * filler_weight * short_factor)

    excess_blanks = len(_EXCESS_BLANK_RE.findall(text))
    if excess_blanks > 0:
        penalty += min(0.25, 0.08 * excess_blanks)

    if len(compact) >= 80:
        unique_ratio = len(set(compact)) / len(compact)
        if unique_ratio < 0.12:
            penalty += min(0.35, (0.12 - unique_ratio) * 3.0)

    score = _clamp01(1.0 - penalty)
    return round(score, 4), {"filler_hits": filler_hits, "excess_blank_lines": excess_blanks}


def _build_badges(sub_scores: dict[str, float], diagnostics: dict[str, Any], ja_score: float) -> list[str]:
    badges: list[str] = []
    if sub_scores["repetition_loop_score"] < 0.75:
        badges.append("反復ループ検出")
    if sub_scores["translationese_score"] < 0.80:
        badges.append("翻訳調の表現")
    if sub_scores["register_consistency_score"] < 0.80:
        badges.append("文体混在(敬体/常体)")

    sb_diag = diagnostics["script_balance"]
    sc_count = sb_diag["sc_char_count"]
    zh_phrase_count = sb_diag.get("zh_phrase_count", 0)
    if sc_count > 0:
        badges.append(f"簡体字混入({sc_count}文字)")
    if zh_phrase_count > 0:
        badges.append(f"中国語表現混入({zh_phrase_count}件)")
    if sc_count == 0 and zh_phrase_count == 0 and sub_scores["script_balance_score"] < 0.75:
        badges.append("文字種バランス偏り")

    struct_diag = diagnostics["structure_integrity"]
    if struct_diag["unclosed_code_fence"]:
        badges.append("コードブロック未閉鎖")
    if struct_diag["unbalanced_brackets"] > 0:
        badges.append("括弧の不一致")
    if struct_diag["truncated_ending"]:
        badges.append("末尾の途切れ")

    if sub_scores["conciseness_score"] < 0.78:
        badges.append("冗長な定型句")

    if not badges:
        if ja_score >= 0.90:
            badges.append("自然な日本語")
        elif ja_score >= 0.80:
            badges.append("概ね自然な日本語")
        else:
            badges.append("要確認")
    return badges


def score_japanese_response(text: Any) -> dict[str, Any]:
    clean_text = _sanitize_input(text)

    if not clean_text.strip():
        zero_subs: dict[str, float] = {k: 0.0 for k in SCORE_WEIGHTS}
        empty_diag: dict[str, Any] = {
            "is_empty": True,
            "repetition_loop": {"char_runs": 0, "consecutive_loops": 0, "tail_loop": False, "dup_sentence_ratio": 0.0},
            "translationese": {"hit_count": 0, "weighted_hits": 0.0},
            "register_consistency": {"polite_sentences": 0, "plain_sentences": 0, "dominant": "neutral"},
            "script_balance": {
                "hiragana": 0,
                "katakana": 0,
                "kanji": 0,
                "latin": 0,
                "hiragana_ratio": 0.0,
                "katakana_ratio": 0.0,
                "kanji_ratio": 0.0,
                "sc_chars_found": [],
                "sc_char_count": 0,
                "zh_phrase_leaks": [],
                "zh_phrase_count": 0,
                "zh_leak_detected": False,
            },
            "structure_integrity": {"unclosed_code_fence": False, "unbalanced_brackets": 0, "truncated_ending": True},
            "conciseness": {"filler_hits": 0, "excess_blank_lines": 0},
        }
        return {
            "ja_score": 0.0,
            "grade": "D",
            "badges": ["空の回答"],
            "sub_scores": zero_subs,
            **zero_subs,
            "diagnostics": empty_diag,
        }

    prose = _strip_code_and_urls(clean_text)
    if not CONTENT_CHAR_RE.search(clean_text):
        zero_subs = {k: 0.0 for k in SCORE_WEIGHTS}
        _, struct_diag = _score_structure_integrity(clean_text, prose)
        _, sb_diag = _score_script_balance(prose)
        punct_diag: dict[str, Any] = {
            "is_empty": False,
            "repetition_loop": {"char_runs": 0, "consecutive_loops": 0, "tail_loop": False, "dup_sentence_ratio": 0.0},
            "translationese": {"hit_count": 0, "weighted_hits": 0.0},
            "register_consistency": {"polite_sentences": 0, "plain_sentences": 0, "dominant": "neutral"},
            "script_balance": sb_diag,
            "structure_integrity": struct_diag,
            "conciseness": {"filler_hits": 0, "excess_blank_lines": 0},
        }
        return {
            "ja_score": 0.0,
            "grade": "D",
            "badges": ["実質内容なし"],
            "sub_scores": zero_subs,
            **zero_subs,
            "diagnostics": punct_diag,
        }

    rep_score, rep_diag = _score_repetition_loop(clean_text, prose)
    trans_score, trans_diag = _score_translationese(prose)
    reg_score, reg_diag = _score_register_consistency(prose)
    script_score, script_diag = _score_script_balance(prose)
    struct_score, struct_diag = _score_structure_integrity(clean_text, prose)
    concise_score, concise_diag = _score_conciseness(clean_text, prose)

    sub_scores: dict[str, float] = {
        "repetition_loop_score": rep_score,
        "translationese_score": trans_score,
        "register_consistency_score": reg_score,
        "script_balance_score": script_score,
        "structure_integrity_score": struct_score,
        "conciseness_score": concise_score,
    }
    ja_score = round(sum(sub_scores[k] * w for k, w in SCORE_WEIGHTS.items()), 4)
    grade = "A" if ja_score >= 0.90 else ("B" if ja_score >= 0.80 else ("C" if ja_score >= 0.65 else "D"))
    diagnostics: dict[str, Any] = {
        "is_empty": False,
        "repetition_loop": rep_diag,
        "translationese": trans_diag,
        "register_consistency": reg_diag,
        "script_balance": script_diag,
        "structure_integrity": struct_diag,
        "conciseness": concise_diag,
    }
    badges = _build_badges(sub_scores, diagnostics, ja_score)
    return {
        "ja_score": ja_score,
        "grade": grade,
        "badges": badges,
        "sub_scores": sub_scores,
        **sub_scores,
        "diagnostics": diagnostics,
    }


_METRIC_LABELS_JA: dict[str, str] = {
    "repetition_loop_score": "反復耐性",
    "translationese_score": "翻訳調の少なさ",
    "register_consistency_score": "文体の一貫性",
    "script_balance_score": "文字種・簡体字耐性",
    "structure_integrity_score": "構造の整合性",
    "conciseness_score": "簡潔さ",
}


def compare_japanese_pair(response_a: Any, response_b: Any, tie_threshold: float = 0.02) -> dict[str, Any]:
    if isinstance(tie_threshold, bool):
        raise ValueError(f"tie_threshold must be finite and >= 0.0, got {tie_threshold!r}")
    raw_thresh = float(tie_threshold)
    if not math.isfinite(raw_thresh) or raw_thresh < 0.0:
        raise ValueError(f"tie_threshold must be finite and >= 0.0, got {tie_threshold!r}")
    thresh = raw_thresh
    detail_a = score_japanese_response(response_a)
    detail_b = score_japanese_response(response_b)
    score_a = detail_a["ja_score"]
    score_b = detail_b["ja_score"]
    diff = score_a - score_b
    margin = round(abs(diff), 4)

    preferred = "A" if diff > thresh else ("B" if diff < -thresh else "tie")
    deltas = [(detail_a["sub_scores"][k] - detail_b["sub_scores"][k], k) for k in SCORE_WEIGHTS]

    if preferred == "tie":
        summary_ja = f"引き分け（A: {score_a:.2f} / B: {score_b:.2f}、差 {margin:.2f}）。日本語品質は同等です。"
    else:
        sign = 1.0 if preferred == "A" else -1.0
        top_reasons = [
            _METRIC_LABELS_JA[k]
            for d, k in sorted(deltas, key=lambda item: item[0] * sign, reverse=True)
            if d * sign >= 0.05
        ][:2]
        reason_str = "・".join(top_reasons) if top_reasons else "総合バランス"
        summary_ja = f"回答{preferred}が優位（A: {score_a:.2f} / B: {score_b:.2f}、差 {margin:.2f}）。主な優位点: {reason_str}。"

    return {
        "preferred": preferred,
        "margin": margin,
        "score_a": score_a,
        "score_b": score_b,
        "summary_ja": summary_ja,
        "detail_a": detail_a,
        "detail_b": detail_b,
    }


def _run_self_test() -> int:
    clean_ja = (
        "GPUのメモリ帯域を有効に活かすには、バッチサイズと量子化形式のバランスが重要です。\n"
        "たとえばQ4_K_M形式を選ぶと、VRAM消費を抑えつつ推論速度と精度を両立できます。\n"
        "まず基準プロンプトで速度を計測し、問題なければコンテキスト長を段階的に広げてください。\n\n"
        "```python\n"
        "def estimate_vram_gb(params_b: float, bpw: float) -> float:\n"
        "    return round(params_b * bpw / 8.0, 2)\n"
        "```\n\n"
        "上記の関数でモデル本体のおおよその必要容量を見積もれます。"
    )
    translationese_ja = (
        "ご質問ありがとうございます！もちろんです！喜んでお手伝いします。\n"
        "それは非常に重要なトピックです。あなたはGPUのメモリを最適化することができます。\n"
        "あなたのシステムにおいて、適切な量子化を選択することは重要です。\n"
        "この機能は最新のバックエンドによって提供されます。\n"
        "設定を変更することを確認してください。結論として、それは素晴らしい解決策です。\n"
        "何か他にご質問はありますか？お役に立てれば幸いです。"
    )
    sc_leaked_ja = (
        "这个設定を使うと、モデルの推論速度を向上できます。\n"
        "我们はVRAMの消費を抑えるため、量子化形式を选択しました。\n"
        "请確認してください。没有問題であれば、そのまま进めて大丈夫です。\n"
        "经过テストの結果、非常に安定して运行しています。"
    )
    zh_phrase_leaked_ja = (
        "您好、モデルの推論設定について説明します。\n"
        "首先、VRAM上限を14848MiBに設定してください。但是、HIP Graphsは無効にします。\n"
        "因此、安定した性能を維持できます。例如、Q4_K_M形式が推奨されます。"
    )
    repetition_loop_ja = (
        "推論速度を改善するにはキャッシュ設定を見直します。\n"
        "キャッシュ設定を見直します。キャッシュ設定を見直します。"
        "キャッシュ設定を見直します。キャッシュ設定を見直します。\n"
        "設定を確認します。設定を確認します。設定を確認します。設定を確認します。"
    )
    broken_structure_ja = (
        "以下のコマンドでベンチマークを実行できます。\n"
        "「出力ログを確認して、異常値がないかチェックしてください。\n"
        "（特に温度と消費電力は重要です。\n"
        "```bash\n"
        "python3 bench.py --runs 5\n"
    )
    mixed_register_ja = (
        "このツールは日本語の自然さを自動で評価します。\n"
        "推論結果の品質を素早く把握できるのだ。\n"
        "まず基準テキストを読み込み、各指標を算出します。\n"
        "その結果をもとに回答を比較することが重要である。\n"
        "最後にスコアとバッジを画面へ表示します。\n"
        "これにより作業効率が大きく向上する。"
    )
    clean_ja_alt = (
        "GPUのメモリ帯域を活かすには、バッチサイズと量子化方式の調整が欠かせません。\n"
        "Q4_K_M形式なら、VRAM使用量を抑えながら推論速度と精度のバランスを取れます。\n"
        "まずは基準プロンプトで速度を測り、安定していればコンテキスト長を少しずつ伸ばしてください。\n\n"
        "```python\n"
        "def estimate_vram_gb(params_b: float, bpw: float) -> float:\n"
        "    return round(params_b * bpw / 8.0, 2)\n"
        "```\n\n"
        "この関数を使うと、モデル本体に必要な容量の目安をすぐ計算できます。"
    )

    tests_passed = 0
    total_tests = 8

    def _check(name: str, condition: bool, detail: str) -> None:
        nonlocal tests_passed
        print(f"[{'PASS' if condition else 'FAIL'}] {name}: {detail}")
        if condition:
            tests_passed += 1

    res_clean = score_japanese_response(clean_ja)
    res_trans = score_japanese_response(translationese_ja)
    _check("Test 1 (Clean >= 0.85 & beats translationese)", res_clean["ja_score"] >= 0.85 and res_clean["ja_score"] > res_trans["ja_score"], f"clean={res_clean['ja_score']:.4f} vs trans={res_trans['ja_score']:.4f}")

    res_sc = score_japanese_response(sc_leaked_ja)
    _check("Test 2 (Natural beats Simplified-Chinese-leaked)", res_clean["ja_score"] > res_sc["ja_score"] and res_sc["diagnostics"]["script_balance"]["sc_char_count"] >= 5 and res_sc["diagnostics"]["script_balance"]["zh_leak_detected"], f"clean={res_clean['ja_score']:.4f} vs sc={res_sc['ja_score']:.4f}")

    res_rep = score_japanese_response(repetition_loop_ja)
    _check("Test 3 (Natural beats repetition-loop)", res_clean["ja_score"] > res_rep["ja_score"] and res_rep["repetition_loop_score"] < 0.60, f"clean={res_clean['ja_score']:.4f} vs rep={res_rep['ja_score']:.4f}")

    res_broken = score_japanese_response(broken_structure_ja)
    _check("Test 4 (Unclosed fence & broken brackets)", res_broken["structure_integrity_score"] < 0.50 and res_broken["diagnostics"]["structure_integrity"]["unclosed_code_fence"], f"broken_struct={res_broken['structure_integrity_score']:.4f}")

    res_mixed = score_japanese_response(mixed_register_ja)
    _check("Test 5 (Register mixing)", res_mixed["register_consistency_score"] < 0.60 and res_mixed["diagnostics"]["register_consistency"]["dominant"] == "mixed", f"mixed_reg={res_mixed['register_consistency_score']:.4f}")

    cmp_a = compare_japanese_pair(clean_ja, translationese_ja)
    cmp_b = compare_japanese_pair(sc_leaked_ja, clean_ja)
    cmp_tie = compare_japanese_pair(clean_ja, clean_ja_alt)
    _check("Test 6 (Pairwise A / B / tie)", cmp_a["preferred"] == "A" and cmp_b["preferred"] == "B" and cmp_tie["preferred"] == "tie", f"A={cmp_a['preferred']}, B={cmp_b['preferred']}, tie={cmp_tie['preferred']}")

    res_zh_phrase = score_japanese_response(zh_phrase_leaked_ja)
    _check("Test 7 (ZH discourse phrase leak detection)", res_zh_phrase["diagnostics"]["script_balance"]["zh_leak_detected"] and res_zh_phrase["diagnostics"]["script_balance"]["zh_phrase_count"] >= 4 and res_clean["ja_score"] > res_zh_phrase["ja_score"], f"zh_phrases={res_zh_phrase['diagnostics']['script_balance']['zh_phrase_leaks']}")

    res_empty = score_japanese_response("")
    res_none = score_japanese_response(None)
    res_ws = score_japanese_response("   \n\t\u200b  ")
    res_punct = score_japanese_response("。。。！？")
    _check("Test 8 (Empty/None/whitespace/punct resilience)", res_empty["ja_score"] == 0.0 and res_none["ja_score"] == 0.0 and res_ws["ja_score"] == 0.0 and res_punct["ja_score"] == 0.0 and res_empty["grade"] == "D", f"empty={res_empty['ja_score']}, none={res_none['ja_score']}, punct={res_punct['ja_score']}")

    print(f"\nSelf-test summary: {tests_passed}/{total_tests} passed.")
    return 0 if tests_passed == total_tests else 1


def _load_compare_payload(path_arg: str | None) -> dict[str, Any]:
    if path_arg and path_arg != "-":
        raw = Path(path_arg).read_text(encoding="utf-8")
    elif hasattr(sys.stdin, "buffer"):
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    else:
        raw = sys.stdin.read()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Input JSON must be an object with 'responseA' and 'responseB'.")
    return data


def _dump_json(payload: dict[str, Any], *, json_only: bool = False) -> str:
    if json_only:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast Japanese Naturalness & Quality Auto-Scorer for Strata Desktop RLHF.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit with 0 on success.")
    parser.add_argument("--compare-json", metavar="PATH", help="Path to JSON file (or '-' for stdin) containing responseA and responseB.")
    parser.add_argument("--score-text", metavar="TEXT", help="Score a single Japanese response string and print JSON output.")
    parser.add_argument("--json-only", action="store_true", help="Emit single-line compact deterministic JSON.")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if args.score_text is not None:
        print(_dump_json(score_japanese_response(args.score_text), json_only=args.json_only))
        return 0
    if args.compare_json is not None or not sys.stdin.isatty():
        payload = _load_compare_payload(args.compare_json)
        result = compare_japanese_pair(
            payload.get("responseA", payload.get("response_a", "")),
            payload.get("responseB", payload.get("response_b", "")),
        )
        print(_dump_json(result, json_only=args.json_only))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
