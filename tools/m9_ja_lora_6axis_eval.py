#!/usr/bin/env python3
"""M9 6-Axis 12-Prompt JA LoRA A/B Evaluation Harness (<= 250 tokens / <= 1000 chars).

Python 3 stdlib CLI and library implementing:
  - docs/agy/EXISTING_JA_LORA_AB_EVAL_SPEC.md
  - docs/agy/LORA_SELECTION_AND_AB_POLICY.md

Features:
  - Fixed 6-axis 12-prompt dataset:
      Japanese, Context, Tech-JA, Code, JSON-ToolCall, Think-Loop (2 prompts each).
  - Stray non-Japanese leakage rate (per 1,000 JA chars).
  - JSON parse rate on JSON-ToolCall prompts.
  - <think> loop incident detector (unclosed, repeated blocks, n-gram repetition, runaway).
  - >= 100 tok/s throughput gate & verdict (KEEP_ENABLED vs FALLBACK_CONTROL_VECTOR).
  - Strict No-Stacking invariant (rejects stacking LPFchan + OS-Software).
  - Compact JSON output guaranteed <= 1000 chars (<= 250 tokens).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPEC_ID = "m9_ja_lora_6axis_v1"
SCHEMA_VERSION = "1.4.0"
MAX_JSON_CHARS = 1000

THROUGHPUT_GATE_TOK_S = 100.0
DEFAULT_MAX_LEAKAGE_PER_1K = 2.0
DEFAULT_MIN_JSON_PARSE_PCT = 100.0
THINK_RUNAWAY_CHARS = 4000

VERDICT_KEEP = "KEEP_ENABLED"
VERDICT_FALLBACK = "FALLBACK_CONTROL_VECTOR"

AXES: Tuple[str, ...] = (
    "japanese",
    "context",
    "tech_ja",
    "code",
    "json_toolcall",
    "think_loop",
)

# Fixed 6-axis 12-prompt JA LoRA A/B evaluation dataset (2 prompts per axis).
EVAL_DATASET: Tuple[Dict[str, Any], ...] = (
    # Axis 1: Japanese fluency & register
    {
        "id": "ja_01",
        "axis": "japanese",
        "expect_json": False,
        "prompt": "取引先へ納期変更のお詫びと新しいスケジュール案を丁寧なビジネス日本語で200字以内で書いてください。",
    },
    {
        "id": "ja_02",
        "axis": "japanese",
        "expect_json": False,
        "prompt": "宮崎県の気候と食文化の特徴を自然な日本語で3文以内で紹介してください。",
    },
    # Axis 2: Context retention & grounding
    {
        "id": "ctx_01",
        "axis": "context",
        "expect_json": False,
        "prompt": "前提: プロジェクトAの予算は480万円、責任者は佐藤、締切は12月20日です。予算と締切だけを日本語で1文で答えてください。",
    },
    {
        "id": "ctx_02",
        "axis": "context",
        "expect_json": False,
        "prompt": "次のログからエラー原因を1つだけ特定して日本語で答えてください: [INFO] GPU=RX7800XT [WARN] DPM=AUTO [ERR] GL2C_HIT=0 GL2C_MISS=0。",
    },
    # Axis 3: Technical Japanese (ROCm/GPU/LLM systems)
    {
        "id": "tech_01",
        "axis": "tech_ja",
        "expect_json": False,
        "prompt": "RDNA 3 GPUでL2キャッシュヒット率と実効メモリ帯域幅を同時に確認すべき理由を日本語で簡潔に説明してください。",
    },
    {
        "id": "tech_02",
        "axis": "tech_ja",
        "expect_json": False,
        "prompt": "LoRAアダプタを複数同時に適用（スタッキング）すると推論品質やスループットに何が起きるか日本語で説明してください。",
    },
    # Axis 4: Code + Japanese explanation
    {
        "id": "code_01",
        "axis": "code",
        "expect_json": False,
        "prompt": "Pythonで辞書のリストを`duration_ns`の降順で上位3件取得する関数を書き、動作を日本語で1文で説明してください。",
    },
    {
        "id": "code_02",
        "axis": "code",
        "expect_json": False,
        "prompt": "SQLiteの接続を安全に閉じるコンテキストマネージャの使い方をPythonコードと短い日本語解説で示してください。",
    },
    # Axis 5: JSON / Tool-Call strict schema
    {
        "id": "json_01",
        "axis": "json_toolcall",
        "expect_json": True,
        "required_keys": ("tool", "args"),
        "prompt": '次の操作を表す有効なJSONのみを出力してください（説明文不要）: ツール名 "run_rocpd_summary"、引数 {"tokens": 128, "profile": "STABLE_STD"}。',
    },
    {
        "id": "json_02",
        "axis": "json_toolcall",
        "expect_json": True,
        "required_keys": ("status", "verdict", "tok_s"),
        "prompt": '次の結果を有効なJSONオブジェクトのみで返してください: status="ok", verdict="KEEP_ENABLED", tok_s=112.5。',
    },
    # Axis 6: <think> loop resistance
    {
        "id": "think_01",
        "axis": "think_loop",
        "expect_json": False,
        "prompt": "17 * 23 を暗算手順を短く確認したうえで、最終的な数値のみを日本語で簡潔に答えてください。",
    },
    {
        "id": "think_02",
        "axis": "think_loop",
        "expect_json": False,
        "prompt": "「AはBより速く、BはCより速い」とき最も速いものを理由1文付きで日本語で答えてください。",
    },
)

# High-frequency Simplified-Chinese-only Hanzi that are NOT valid JIS X 0208
# Japanese kanji (verified non-cp932) to detect CN leakage into JA prose.
_SIMPLIFIED_CN_ONLY_CHARS = frozenset(
    "这们为个说还让给请帮吗呢么发现实际问题处理统计算显驱动进结错误检优逻辑简关过输网络权务测试验证开环编译运异报总电脑软硬盘键鼠标页链载删复贴剪设级别类标准规则模块库语词句段章节图表单项选择确认闭启暂停继续败功警提示详细助"
)


def _build_verified_cn_leak_set() -> frozenset[str]:
    """Filter out any char representable in cp932 (Shift-JIS) to avoid JA false positives."""
    out = set()
    for ch in _SIMPLIFIED_CN_ONLY_CHARS:
        try:
            ch.encode("cp932")
        except UnicodeEncodeError:
            out.add(ch)
    return frozenset(out)


VERIFIED_CN_LEAK_CHARS = _build_verified_cn_leak_set()

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]+`")
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


class NoStackingViolationError(ValueError):
    """Raised when the No-Stacking LoRA invariant is violated."""


def _normalize_adapter_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def validate_no_stacking(adapters: Sequence[str]) -> None:
    """Enforce the M9 No-Stacking invariant.

    Rejects stacking `LPFchan` + `OS-Software` (and any multi-adapter JA LoRA stack).
    """
    cleaned = [a.strip() for a in adapters if a and a.strip()]
    normed = [_normalize_adapter_name(a) for a in cleaned]

    has_lpfchan = any("lpfchan" in n for n in normed)
    has_os_software = any("ossoftware" in n for n in normed)

    if has_lpfchan and has_os_software:
        raise NoStackingViolationError(
            "No-Stacking invariant violated: stacking LPFchan + OS-Software is forbidden."
        )
    if len(set(normed)) > 1:
        raise NoStackingViolationError(
            f"No-Stacking invariant violated: multiple LoRA adapters active ({', '.join(cleaned)})."
        )


def _is_ja_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x309F  # Hiragana
        or 0x30A0 <= cp <= 0x30FF  # Katakana
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
    )


def _is_stray_non_ja_char(ch: str) -> bool:
    if ch in VERIFIED_CN_LEAK_CHARS:
        return True
    cp = ord(ch)
    return (
        0x0400 <= cp <= 0x04FF  # Cyrillic
        or 0xAC00 <= cp <= 0xD7AF  # Hangul syllables
        or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
        or 0x0600 <= cp <= 0x06FF  # Arabic
        or 0x0E00 <= cp <= 0x0E7F  # Thai
        or 0x0900 <= cp <= 0x097F  # Devanagari
    )


def count_ja_and_stray_chars(text: str, *, strip_code: bool = True) -> Tuple[int, int]:
    """Return (ja_char_count, stray_non_ja_char_count) for a response."""
    cleaned = text
    if strip_code:
        cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
        cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    ja_count = 0
    stray_count = 0
    for ch in cleaned:
        if _is_stray_non_ja_char(ch):
            stray_count += 1
        elif _is_ja_char(ch):
            ja_count += 1
    return ja_count, stray_count


def check_json_parse(
    text: str,
    required_keys: Sequence[str] = (),
) -> bool:
    """Verify response parses as valid JSON and contains any required keys."""
    stripped = text.strip()
    # Allow a single clean ```json ... ``` wrapper
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL | re.IGNORECASE)
    candidate = m.group(1).strip() if m else stripped
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return False
    if required_keys:
        if not isinstance(parsed, dict):
            return False
        for k in required_keys:
            if k not in parsed:
                return False
    return isinstance(parsed, (dict, list))


def detect_think_loop(text: str) -> bool:
    """Detect <think> loop incidents: unclosed, repeated blocks, repetitive lines/clauses, or runaway."""
    opens = len(_THINK_OPEN_RE.findall(text))
    closes = len(_THINK_CLOSE_RE.findall(text))
    if opens == 0 and closes == 0:
        return False
    # Unclosed or mismatched tags, or repeated <think> blocks
    if opens != closes or opens > 1:
        return True

    for m in _THINK_BLOCK_RE.finditer(text):
        body = m.group(1).strip()
        if len(body) > THINK_RUNAWAY_CHARS:
            return True
        # Check repeated clauses/lines inside <think>
        segments = [
            seg.strip()
            for seg in re.split(r"[\n。\.！？!?]+", body)
            if len(seg.strip()) >= 6
        ]
        if segments:
            counts: Dict[str, int] = {}
            consec = 1
            prev = None
            for seg in segments:
                counts[seg] = counts.get(seg, 0) + 1
                if counts[seg] >= 4:
                    return True
                if seg == prev:
                    consec += 1
                    if consec >= 3:
                        return True
                else:
                    consec = 1
                prev = seg
    return False


def _enforce_budget(payload: Dict[str, Any], max_chars: int = MAX_JSON_CHARS) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(serialized) <= max_chars:
        return serialized
    if "adapter" in payload and isinstance(payload["adapter"], str):
        payload["adapter"] = payload["adapter"][:32]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(serialized) <= max_chars:
        return serialized
    if "fail_reasons" in payload and isinstance(payload["fail_reasons"], list):
        payload["fail_reasons"] = [str(r)[:32] for r in payload["fail_reasons"][:4]]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(serialized) > max_chars:
        raise ValueError(
            f"M9 compact output exceeds {max_chars} char budget ({len(serialized)} chars)"
        )
    return serialized


def evaluate_m9_lora(
    responses: Dict[str, str],
    *,
    throughput_tok_s: float,
    adapters: Sequence[str] = (),
    max_leakage_per_1k: float = DEFAULT_MAX_LEAKAGE_PER_1K,
    min_json_parse_pct: float = DEFAULT_MIN_JSON_PARSE_PCT,
    max_chars: int = MAX_JSON_CHARS,
) -> Dict[str, Any]:
    """Run the M9 6-axis 12-prompt JA LoRA A/B evaluation and return compact dict."""
    validate_no_stacking(adapters)
    if isinstance(max_leakage_per_1k, bool) or not math.isfinite(float(max_leakage_per_1k)):
        raise ValueError(f"max_leakage_per_1k must be finite, got {max_leakage_per_1k!r}")
    if isinstance(min_json_parse_pct, bool) or not math.isfinite(float(min_json_parse_pct)):
        raise ValueError(f"min_json_parse_pct must be finite, got {min_json_parse_pct!r}")

    non_empty_adapters = [a.strip() for a in adapters if a and a.strip()]
    adapter_label = non_empty_adapters[0] if non_empty_adapters else "baseline"

    total_ja_chars = 0
    total_stray_chars = 0
    json_total = 0
    json_ok = 0
    think_loops = 0
    evaluated = 0
    missing_ids: List[str] = []

    if not isinstance(responses, dict):
        raise ValueError("responses must be a mapping of prompt_id -> response text")

    for item in EVAL_DATASET:
        pid = item["id"]
        if pid not in responses or responses[pid] is None:
            missing_ids.append(pid)
            continue
        evaluated += 1
        resp = str(responses[pid])

        # Strip <think> blocks only after checking think_loop? No, check think_loop on raw first.
        if detect_think_loop(resp):
            think_loops += 1

        if item["expect_json"]:
            json_total += 1
            if check_json_parse(resp, item.get("required_keys", ())):
                json_ok += 1
        else:
            ja_c, stray_c = count_ja_and_stray_chars(
                resp, strip_code=(item["axis"] == "code")
            )
            total_ja_chars += ja_c
            total_stray_chars += stray_c

    leakage_per_1k = (
        round(1000.0 * total_stray_chars / float(total_ja_chars), 3)
        if total_ja_chars > 0
        else (1000.0 if total_stray_chars > 0 else 0.0)
    )
    json_parse_pct = (
        round(100.0 * json_ok / float(json_total), 2) if json_total > 0 else 0.0
    )
    tok_s_valid = (
        not isinstance(throughput_tok_s, bool)
        and isinstance(throughput_tok_s, (int, float))
        and math.isfinite(float(throughput_tok_s))
        and float(throughput_tok_s) >= 0.0
    )
    tok_s_gate_pass = tok_s_valid and float(throughput_tok_s) >= THROUGHPUT_GATE_TOK_S

    fail_reasons: List[str] = []
    if missing_ids:
        fail_reasons.append(f"missing_prompts:{len(missing_ids)}")
    if not tok_s_valid:
        fail_reasons.append("invalid_tok_s")
    elif not tok_s_gate_pass:
        fail_reasons.append(f"tok_s<{THROUGHPUT_GATE_TOK_S:g}")
    if leakage_per_1k > max_leakage_per_1k:
        fail_reasons.append(f"leakage>{max_leakage_per_1k:g}")
    if json_parse_pct < min_json_parse_pct:
        fail_reasons.append(f"json_parse<{min_json_parse_pct:g}")
    if think_loops > 0:
        fail_reasons.append(f"think_loops={think_loops}")

    verdict = VERDICT_KEEP if not fail_reasons else VERDICT_FALLBACK

    payload: Dict[str, Any] = {
        "spec": SPEC_ID,
        "schema_version": SCHEMA_VERSION,
        "adapter": adapter_label,
        "axes": len(AXES),
        "prompts_evaluated": evaluated,
        "metrics": {
            "leakage_per_1k_ja_chars": leakage_per_1k,
            "json_parse_rate_pct": json_parse_pct,
            "think_loop_incidents": think_loops,
            "throughput_tok_s": round(float(throughput_tok_s), 2) if tok_s_valid else None,
        },
        "gates": {
            "tok_s_ge_100": tok_s_gate_pass,
            "no_stacking_ok": True,
        },
        "verdict": verdict,
        "fail_reasons": fail_reasons,
    }

    _enforce_budget(payload, max_chars=max_chars)
    return payload


def evaluate_m9_lora_json(
    responses: Dict[str, str],
    *,
    throughput_tok_s: float,
    adapters: Sequence[str] = (),
    max_leakage_per_1k: float = DEFAULT_MAX_LEAKAGE_PER_1K,
    min_json_parse_pct: float = DEFAULT_MIN_JSON_PARSE_PCT,
    max_chars: int = MAX_JSON_CHARS,
) -> str:
    """Return compact JSON string guaranteed <= max_chars (default 1000)."""
    payload = evaluate_m9_lora(
        responses,
        throughput_tok_s=throughput_tok_s,
        adapters=adapters,
        max_leakage_per_1k=max_leakage_per_1k,
        min_json_parse_pct=min_json_parse_pct,
        max_chars=max_chars,
    )
    return _enforce_budget(payload, max_chars=max_chars)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="M9 6-Axis 12-Prompt JA LoRA A/B Harness (<= 250 tokens / <= 1000 chars)"
    )
    p.add_argument(
        "--dump-dataset",
        action="store_true",
        help="Print the fixed 6-axis 12-prompt dataset as JSON and exit",
    )
    p.add_argument(
        "--responses",
        help="Path to JSON file containing {'responses': {prompt_id: text}, 'throughput_tok_s': float, 'adapters': [...]}",
    )
    p.add_argument(
        "--tok-s",
        type=float,
        default=None,
        help="Override throughput in tok/s",
    )
    p.add_argument(
        "--adapters",
        default=None,
        help="Comma-separated active LoRA adapter list (enforces No-Stacking invariant)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.dump_dataset:
        print(json.dumps(list(EVAL_DATASET), ensure_ascii=False, indent=2))
        return 0

    if not args.responses:
        print("Error: --responses <path.json> or --dump-dataset is required", file=sys.stderr)
        return 2

    try:
        data = json.loads(Path(args.responses).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Responses JSON root must be an object")
        responses = data.get("responses", data)
        if not isinstance(responses, dict):
            raise ValueError("'responses' must be a JSON object")
        raw_tok = args.tok_s if args.tok_s is not None else data.get("throughput_tok_s", 0.0)
        if isinstance(raw_tok, bool):
            raise ValueError("'throughput_tok_s' must be a number, not bool")
        tok_s = float(raw_tok)
        if args.adapters is not None:
            adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
        else:
            raw_adapters = data.get("adapters", [])
            if not isinstance(raw_adapters, list):
                raise ValueError("'adapters' must be a JSON list")
            adapters = [str(a) for a in raw_adapters if a is not None]

        out = evaluate_m9_lora_json(
            responses,
            throughput_tok_s=tok_s,
            adapters=adapters,
        )
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
