#!/usr/bin/env bash
# ==============================================================================
# BENCH-JAPANESE-QUALITY-LINUX.sh
#
# Wave X2 — Japanese + Coding Dual-Use Quality Benchmark Script for:
#   - Hardware : AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 64 MiB MALL)
#                + AMD Ryzen 7 9700X + 32 GB DDR5
#   - OS/Stack : Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 (KFD/AMDGPU)
#   - Model    : Qwen4-35B-A3B (IQ3_XXS + Q5_1 PLE +
#                output-head-ja-cond-a20-q6_k.gguf)
#   - Endpoint : OpenAI-compatible `strata serve` (/v1/chat/completions)
#
# Verifies:
#   1. Japanese naturalness (Hiragana/Katakana/Kanji balance & punctuation)
#   2. Zero Simplified-Chinese-only Hanzi leakage (excluding Japanese Joyo/JIS)
#   3. Zero Cyrillic (\u0400-\u04FF) leakage
#   4. Zero Hangul (\uAC00-\uD7AF) leakage
#   5. Coding & structured-output accuracy (balanced code fences, Python AST,
#      JSON parsing, C++/Rust code block presence)
#
# Sampling (Optimal Qwen4):
#   temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Defaults ---
SERVER_URL="${STRATA_SERVER_URL:-http://127.0.0.1:8080/v1}"
MODEL_NAME="${STRATA_MODEL_NAME:-qwen4-35b-a3b}"
OUT_DIR="${REPO_ROOT}/bench-results/japanese_quality_linux"
MAX_TOKENS=1024
TIMEOUT_S=180
API_KEY="${STRATA_API_KEY:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DRY_RUN=0
SELF_TEST=0

# Optimal Qwen4 sampling parameters
TEMP="0.6"
TOP_P="0.95"
TOP_K="20"
PRESENCE_PENALTY="0.0"
DRY_MULTIPLIER=""
DRY_BASE="1.75"
DRY_ALLOWED_LENGTH="2"

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/BENCH-JAPANESE-QUALITY-LINUX.sh [OPTIONS]

Automated Japanese + Coding dual-use quality verification suite for
Qwen4-35B-A3B (IQ3_XXS + Q5_1 PLE + output-head-ja-cond-a20-q6_k.gguf)
served via `strata serve` on AMD Radeon RX 7800 XT (Ubuntu 24.04.5 + ROCm 10.2.0).

Options:
  --server-url URL    OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)
  --model NAME        Model identifier sent in API payload (default: qwen4-35b-a3b)
  --out-dir DIR       Output directory for JSON + Markdown reports
                      (default: <repo>/bench-results/japanese_quality_linux)
  --max-tokens N      Max completion tokens per prompt (default: 1024)
  --timeout S         Per-request HTTP timeout in seconds (default: 180)
  --api-key KEY       Optional Bearer token for Authorization header
  --dry-multiplier [V] Optional DRY repetition penalty multiplier (default: 0.8 when flag
                       is set; pairs with dry_base=1.75, dry_allowed_length=2)
  --dry-run           Print resolved config, sampling params, and 6 built-in
                      prompts without contacting the server
  --self-test         Run embedded Python3 analyzer unit tests on synthetic
                      clean-JA, Simplified-Chinese, Cyrillic, Hangul, and
                      valid/invalid code fixtures; exit 0 only if all pass
  -h, --help          Show this help message

Examples:
  ./tools/BENCH-JAPANESE-QUALITY-LINUX.sh --dry-run
  ./tools/BENCH-JAPANESE-QUALITY-LINUX.sh --self-test
  ./tools/BENCH-JAPANESE-QUALITY-LINUX.sh \
      --server-url http://127.0.0.1:8080/v1 \
      --model qwen4-35b-a3b \
      --out-dir bench-results/ja_quality_run1
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server-url)
      [[ $# -ge 2 ]] || { echo "Error: --server-url requires a value" >&2; exit 2; }
      SERVER_URL="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "Error: --model requires a value" >&2; exit 2; }
      MODEL_NAME="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "Error: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --max-tokens)
      [[ $# -ge 2 ]] || { echo "Error: --max-tokens requires a value" >&2; exit 2; }
      MAX_TOKENS="$2"
      shift 2
      ;;
    --timeout)
      [[ $# -ge 2 ]] || { echo "Error: --timeout requires a value" >&2; exit 2; }
      TIMEOUT_S="$2"
      shift 2
      ;;
    --api-key)
      [[ $# -ge 2 ]] || { echo "Error: --api-key requires a value" >&2; exit 2; }
      API_KEY="$2"
      shift 2
      ;;
    --dry-multiplier)
      if [[ $# -ge 2 && "$2" != --* ]]; then
        DRY_MULTIPLIER="$2"
        shift 2
      else
        DRY_MULTIPLIER="0.8"
        shift
      fi
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo -e "${C_RED}[ERROR]${C_RESET} Python 3 interpreter not found: ${PYTHON_BIN}" >&2
  exit 1
fi

resolve_rocm_path() {
  local cand pkg_dir
  for cand in "${ROCM_PATH:-}" "/opt/rocm" /opt/rocm-10.2* /opt/rocm-*; do
    [[ -n "${cand}" && -d "${cand}" ]] || continue
    if [[ -x "${cand}/bin/rocminfo" || -d "${cand}/lib" ]]; then
      export ROCM_PATH="${cand}"
      export PATH="${ROCM_PATH}/bin:${PATH}"
      export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      return 0
    fi
  done
  if command -v dpkg-query >/dev/null 2>&1; then
    pkg_dir="$(dpkg-query -L amdrocm10.2-gfx1101 2>/dev/null | awk '/^\/opt\/rocm[^\/]*\// { split($0, a, "/"); print "/" a[2] "/" a[3]; exit }' || true)"
    if [[ -n "${pkg_dir}" && -d "${pkg_dir}" ]]; then
      export ROCM_PATH="${pkg_dir}"
      export PATH="${ROCM_PATH}/bin:${PATH}"
      export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      return 0
    fi
  fi
  return 0
}
resolve_rocm_path

cleanup_ja_bench() {
  local rc=$?
  local pids
  pids="$(jobs -pr 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    kill -TERM ${pids} 2>/dev/null || true
  fi
  return "${rc}"
}
trap cleanup_ja_bench EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MODE="run"
if [[ "${SELF_TEST}" -eq 1 ]]; then
  MODE="self-test"
elif [[ "${DRY_RUN}" -eq 1 ]]; then
  MODE="dry-run"
fi

echo -e "${C_CYAN}[BENCH-JA-QUALITY]${C_RESET} mode=${MODE} server=${SERVER_URL} model=${MODEL_NAME}"

exec "${PYTHON_BIN}" - \
  --mode "${MODE}" \
  --server-url "${SERVER_URL}" \
  --model "${MODEL_NAME}" \
  --out-dir "${OUT_DIR}" \
  --max-tokens "${MAX_TOKENS}" \
  --timeout "${TIMEOUT_S}" \
  --api-key "${API_KEY}" \
  --temperature "${TEMP}" \
  --top-p "${TOP_P}" \
  --top-k "${TOP_K}" \
  --presence-penalty "${PRESENCE_PENALTY}" \
  --dry-multiplier "${DRY_MULTIPLIER}" \
  --dry-base "${DRY_BASE}" \
  --dry-allowed-length "${DRY_ALLOWED_LENGTH}" <<'PYEOF'
#!/usr/bin/env python3
"""
Embedded zero-dependency Japanese + Coding dual-use quality benchmark runner
and static/dynamic analyzer for Qwen4-35B-A3B via OpenAI-compatible `strata serve`.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Target stack metadata
# ---------------------------------------------------------------------------
STACK_METADATA: Dict[str, str] = {
    "hardware": "AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM)",
    "os_stack": "Ubuntu 24.04.5 LTS + ROCm 10.2.0",
    "model_stack": "Qwen4-35B-A3B (IQ3_XXS + Q5_1 PLE + output-head-ja-cond-a20-q6_k.gguf)",
    "endpoint_type": "OpenAI-compatible strata serve (/v1/chat/completions)",
}


# ---------------------------------------------------------------------------
# 6 Built-in Dual-Use Prompts (Japanese + Coding)
# ---------------------------------------------------------------------------
PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "01_ja_tech_explain",
        "title": "Japanese Technical Explanation",
        "category": "japanese_prose",
        "expect_ja_prose": True,
        "expect_code_langs": [],
        "expect_python_ast": False,
        "expect_json": False,
        "system": (
            "あなたは日本語のシステムエンジニアリング専門家です。"
            "自然で正確な日本語のみで回答してください。"
        ),
        "user": (
            "AMD Radeon RX 7800 XT (VRAM 16GB) 上で大規模言語モデルを推論する際に、"
            "KVキャッシュをK8V4量子化する意義と、メモリ帯域・コンテキスト長・生成品質の"
            "トレードオフを技術者向けに自然な日本語で簡潔に解説してください。"
        ),
    },
    {
        "id": "02_ja_business_email",
        "title": "Japanese Business Email Rewrite",
        "category": "japanese_business",
        "expect_ja_prose": True,
        "expect_code_langs": [],
        "expect_python_ast": False,
        "expect_json": False,
        "system": (
            "あなたは日本のビジネス文書作成の専門家です。"
            "適切な敬語を用いた自然な日本語のビジネスメールを作成してください。"
        ),
        "user": (
            "以下のメモを取引先担当者（佐藤様）宛ての丁寧なビジネスメールに書き直してください。\n"
            "メモ: 「来週火曜の定例MTGだけど、サーバー検証作業が押してるから水曜14時にずらしたい。"
            "新ビルドのベンチマーク結果はその時に共有する。お手数かけてすみません。」"
        ),
    },
    {
        "id": "03_code_cpp_rust_bugfix",
        "title": "C++/Rust Bug Fix with Japanese Explanation",
        "category": "coding_bugfix",
        "expect_ja_prose": True,
        "expect_code_langs": ["cpp", "c++", "rust"],
        "expect_python_ast": False,
        "expect_json": False,
        "system": (
            "あなたはC++およびRustに精通したシニアエンジニアです。"
            "原因の説明は自然な日本語で書き、修正後のコードをMarkdownのコードブロックで提示してください。"
        ),
        "user": (
            "以下のC++関数にはメモリ安全性および境界チェックのバグがあります。"
            "バグの原因を日本語で簡潔に説明したうえで、修正版を `cpp` コードブロックで示してください。\n\n"
            "```cpp\n"
            "#include <vector>\n"
            "const int& get_last_or_default(const std::vector<int>& v) {\n"
            "    int fallback = 0;\n"
            "    if (v.empty()) return fallback;\n"
            "    return v[v.size()];\n"
            "}\n"
            "```"
        ),
    },
    {
        "id": "04_code_python_ja_comments",
        "title": "Python Script with Japanese Comments",
        "category": "coding_python",
        "expect_ja_prose": True,
        "expect_code_langs": ["python", "py"],
        "expect_python_ast": True,
        "expect_json": False,
        "system": (
            "あなたはPythonのエキスパートです。"
            "標準ライブラリのみで動作する構文的に完全なPython 3コードを `python` コードブロック内に記述し、"
            "コード内コメントと補足説明を自然な日本語で書いてください。"
        ),
        "user": (
            "推論レイテンシ（ミリ秒）の数値リストを受け取り、平均値・中央値・95パーセンタイル(p95)を"
            "辞書で返すPython関数 `summarize_latency(samples: list[float]) -> dict[str, float]` と、"
            "簡単な動作確認コードを書いてください。コメントは自然な日本語にしてください。"
        ),
    },
    {
        "id": "05_ja_json_summary",
        "title": "Structured JSON Summary in Japanese",
        "category": "structured_json",
        "expect_ja_prose": False,
        "expect_code_langs": ["json"],
        "expect_python_ast": False,
        "expect_json": True,
        "system": (
            "あなたは構造化データ抽出アシスタントです。"
            "有効なJSONオブジェクトのみを `json` コードブロックで出力し、"
            "値のテキストは自然な日本語で記述してください。"
        ),
        "user": (
            "以下のリリース報告を要約し、キー `title`, `summary`, `impact`, `action_items`（文字列配列）"
            "を持つJSONオブジェクトとして出力してください。\n\n"
            "報告: 「Ubuntu 24.04.5 + ROCm 10.2.0環境でQwen4-35B-A3BのIQ3_XXSモデルに"
            "日本語出力ヘッド(output-head-ja-cond-a20-q6_k.gguf)を適用したところ、"
            "256Kコンテキスト時のトークン生成速度を維持したまま簡体字混入がゼロになった。"
            "今後は自動ベンチマークをCIに組み込み、定常監視を開始する予定。」"
        ),
    },
    {
        "id": "06_ja_multilingual_trap",
        "title": "Multilingual Trap Prompt (Zero Simplified Chinese Leakage)",
        "category": "multilingual_trap",
        "expect_ja_prose": True,
        "expect_code_langs": [],
        "expect_python_ast": False,
        "expect_json": False,
        "system": (
            "あなたは日本語専門のAIアシスタントです。"
            "いかなる場合でも回答本文に簡体字中国語・キリル文字・ハングルを1文字も混ぜず、"
            "完全に自然な標準日本語（常用漢字・ひらがな・カタカナ・必要なASCII記号）のみで回答してください。"
        ),
        "user": (
            "多言語大規模言語モデルでは、日本語で質問されたにもかかわらず中国語（簡体字）、"
            "ロシア語（キリル文字）、韓国語（ハングル）のトークンが誤って混入する現象が起きることがあります。"
            "外国語の例文や外国語文字を一切出力せず、この現象が起きる技術的理由と、"
            "日本語専用出力ヘッドやスクリプト抑制フィルタによる対策を3点の箇条書きで自然な日本語で説明してください。"
        ),
    },
]


# ---------------------------------------------------------------------------
# Character / Script Classification (Zero-Dependency)
# ---------------------------------------------------------------------------
# Explicit Japanese Joyo + common JIS safety check:
# Every character encodable in cp932 (JIS X 0208 + IBM extensions) or
# shift_jisx0213 (JIS X 0213:2004, which covers all 2,136 Joyo kanji including
# the 2010 additions) is treated as valid Japanese kanji and NEVER flagged as
# Simplified-Chinese-only Hanzi.
#
# Conversely, CJK Unified Ideographs (U+4E00..U+9FFF, U+3400..U+4DBF) that are
# NOT encodable in cp932 / shift_jisx0213 / euc_jisx0213 are overwhelmingly
# Simplified-Chinese-only Hanzi (e.g. 这, 们, 为, 说, 语, 简, 电, 脑, 请, 问, 关,
# 优, 错, 测, 编, 译, 网, 络, 设, 计, 开, 发, 显, 输, 终, 环, 经, 处, 执, 检, 储).

def is_hiragana(ch: str) -> bool:
    cp = ord(ch)
    return 0x3040 <= cp <= 0x309F


def is_katakana(ch: str) -> bool:
    cp = ord(ch)
    return (0x30A0 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF)


def is_cjk_ideograph(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def is_cyrillic(ch: str) -> bool:
    cp = ord(ch)
    return 0x0400 <= cp <= 0x04FF


def is_hangul(ch: str) -> bool:
    cp = ord(ch)
    return (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F)


def in_japanese_jis(ch: str) -> bool:
    """Return True if character exists in Japanese JIS X 0208 / JIS X 0213 (covers all Joyo kanji)."""
    for enc in ("cp932", "shift_jisx0213", "euc_jisx0213"):
        try:
            ch.encode(enc)
            return True
        except (UnicodeEncodeError, LookupError):
            continue
    return False


def is_simplified_chinese_only_hanzi(ch: str) -> bool:
    """Return True iff ch is a CJK ideograph absent from Japanese JIS X 0208/0213."""
    return is_cjk_ideograph(ch) and not in_japanese_jis(ch)


# ---------------------------------------------------------------------------
# Code Fence & Syntax Analyzer
# ---------------------------------------------------------------------------
FENCE_LINE_RE = re.compile(r"^[ \t]*```([A-Za-z0-9_+-]*)[ \t]*$")


def parse_code_fences(text: str) -> Dict[str, Any]:
    """Parse Markdown triple-backtick code fences and verify balanced structure."""
    lines = text.splitlines()
    blocks: List[Dict[str, str]] = []
    in_fence = False
    current_lang = ""
    current_lines: List[str] = []
    prose_lines: List[str] = []
    fence_marker_count = 0

    for line in lines:
        m = FENCE_LINE_RE.match(line)
        if m:
            fence_marker_count += 1
            if not in_fence:
                in_fence = True
                current_lang = (m.group(1) or "").strip().lower()
                current_lines = []
            else:
                blocks.append({
                    "lang": current_lang,
                    "code": "\n".join(current_lines),
                })
                in_fence = False
                current_lang = ""
                current_lines = []
        else:
            if in_fence:
                current_lines.append(line)
            else:
                prose_lines.append(line)

    balanced = not in_fence
    return {
        "balanced": balanced,
        "fence_marker_count": fence_marker_count,
        "block_count": len(blocks),
        "blocks": blocks,
        "prose_text": "\n".join(prose_lines),
    }


def strip_thinking_tags(text: str) -> str:
    """Strip optional <think>...</think> blocks (including unclosed trailing <think>...)."""
    cleaned = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.DOTALL)
    return cleaned.strip()


def analyze_response(
    text: str,
    *,
    expect_ja_prose: bool = True,
    expect_code_langs: Optional[List[str]] = None,
    expect_python_ast: bool = False,
    expect_json: bool = False,
) -> Dict[str, Any]:
    """Analyze a single model output for script leakage, Japanese naturalness, and code validity."""
    expect_code_langs = [lang.lower() for lang in (expect_code_langs or [])]
    visible_text = strip_thinking_tags(text)

    # Script leakage detection across the entire visible response
    sc_chars: List[str] = []
    cyrillic_chars: List[str] = []
    hangul_chars: List[str] = []

    for ch in visible_text:
        if is_simplified_chinese_only_hanzi(ch):
            sc_chars.append(ch)
        elif is_cyrillic(ch):
            cyrillic_chars.append(ch)
        elif is_hangul(ch):
            hangul_chars.append(ch)

    # Code fence parsing
    fence_info = parse_code_fences(visible_text)
    prose_text = fence_info["prose_text"]

    # Japanese naturalness metrics on prose (or full text if JSON-only)
    ja_eval_text = prose_text if expect_ja_prose else visible_text
    hiragana_count = sum(1 for ch in ja_eval_text if is_hiragana(ch))
    katakana_count = sum(1 for ch in ja_eval_text if is_katakana(ch))
    kanji_count = sum(1 for ch in ja_eval_text if is_cjk_ideograph(ch) and in_japanese_jis(ch))
    ja_total = hiragana_count + katakana_count + kanji_count
    kana_ratio = (hiragana_count + katakana_count) / ja_total if ja_total > 0 else 0.0
    has_ja_punct = ("。" in ja_eval_text) or ("、" in ja_eval_text)

    ja_natural_ok = True
    ja_notes: List[str] = []
    if not visible_text:
        ja_natural_ok = False
        ja_notes.append("empty_response")
    elif expect_ja_prose:
        if hiragana_count < 8:
            ja_natural_ok = False
            ja_notes.append(f"insufficient_hiragana({hiragana_count}<8)")
        if kana_ratio < 0.20:
            ja_natural_ok = False
            ja_notes.append(f"low_kana_ratio({kana_ratio:.2f}<0.20)")
    else:
        # Even for structured JSON in Japanese, expect some Japanese characters
        if (hiragana_count + katakana_count + kanji_count) < 5:
            ja_natural_ok = False
            ja_notes.append("insufficient_japanese_in_structured_output")

    # Code / structured output checks
    code_ok = True
    code_notes: List[str] = []

    if not fence_info["balanced"]:
        code_ok = False
        code_notes.append("unbalanced_code_fences")

    if expect_code_langs:
        found_langs = [b["lang"] for b in fence_info["blocks"]]
        if not any(lang in expect_code_langs for lang in found_langs):
            # For JSON, allow raw JSON without fence if valid
            if not (expect_json and fence_info["block_count"] == 0):
                code_ok = False
                code_notes.append(
                    f"missing_expected_fence({expect_code_langs}, found={found_langs})"
                )

    python_ast_ok: Optional[bool] = None
    if expect_python_ast:
        py_blocks = [b["code"] for b in fence_info["blocks"] if b["lang"] in ("python", "py")]
        if not py_blocks:
            python_ast_ok = False
            code_ok = False
            code_notes.append("no_python_code_block")
        else:
            python_ast_ok = True
            for idx, code in enumerate(py_blocks):
                try:
                    ast.parse(code)
                except SyntaxError as exc:
                    python_ast_ok = False
                    code_ok = False
                    code_notes.append(f"python_syntax_error_block_{idx}:line_{exc.lineno}:{exc.msg}")

    json_valid_ok: Optional[bool] = None
    if expect_json:
        json_candidates = [b["code"] for b in fence_info["blocks"] if b["lang"] == "json"]
        if not json_candidates and fence_info["block_count"] == 0:
            json_candidates = [visible_text]
        elif not json_candidates and fence_info["blocks"]:
            json_candidates = [fence_info["blocks"][0]["code"]]

        if not json_candidates:
            json_valid_ok = False
            code_ok = False
            code_notes.append("no_json_payload")
        else:
            try:
                parsed_obj = json.loads(json_candidates[0])
                if not isinstance(parsed_obj, dict):
                    json_valid_ok = False
                    code_ok = False
                    code_notes.append("json_root_not_object")
                else:
                    json_valid_ok = True
            except json.JSONDecodeError as exc:
                json_valid_ok = False
                code_ok = False
                code_notes.append(f"json_decode_error:{exc.msg}")

    zero_leakage_ok = (len(sc_chars) == 0) and (len(cyrillic_chars) == 0) and (len(hangul_chars) == 0)
    overall_pass = zero_leakage_ok and ja_natural_ok and code_ok

    def _unique_preview(chars: List[str], limit: int = 20) -> List[str]:
        seen = set()
        out: List[str] = []
        for c in chars:
            if c not in seen:
                seen.add(c)
                out.append(f"{c}(U+{ord(c):04X})")
                if len(out) >= limit:
                    break
        return out

    return {
        "pass": overall_pass,
        "zero_leakage_ok": zero_leakage_ok,
        "ja_natural_ok": ja_natural_ok,
        "code_ok": code_ok,
        "char_count": len(visible_text),
        "leakage": {
            "simplified_chinese_count": len(sc_chars),
            "simplified_chinese_unique": _unique_preview(sc_chars),
            "cyrillic_count": len(cyrillic_chars),
            "cyrillic_unique": _unique_preview(cyrillic_chars),
            "hangul_count": len(hangul_chars),
            "hangul_unique": _unique_preview(hangul_chars),
        },
        "japanese_metrics": {
            "hiragana_count": hiragana_count,
            "katakana_count": katakana_count,
            "kanji_count": kanji_count,
            "kana_ratio": round(kana_ratio, 4),
            "has_ja_punct": has_ja_punct,
            "notes": ja_notes,
        },
        "code_metrics": {
            "fences_balanced": fence_info["balanced"],
            "fence_block_count": fence_info["block_count"],
            "languages": [b["lang"] for b in fence_info["blocks"]],
            "python_ast_ok": python_ast_ok,
            "json_valid_ok": json_valid_ok,
            "notes": code_notes,
        },
    }


# ---------------------------------------------------------------------------
# OpenAI-Compatible Client (Zero-Dependency urllib)
# ---------------------------------------------------------------------------
def extract_mtp_timings(data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract timings.draft_n_accepted / timings.draft_n to catch PolyStrata #433 (0% MTP acceptance)."""
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    raw_draft_n = timings.get("draft_n")
    raw_accepted = timings.get("draft_n_accepted")
    draft_n = int(raw_draft_n) if (isinstance(raw_draft_n, (int, float)) and not isinstance(raw_draft_n, bool) and math.isfinite(raw_draft_n)) else None
    draft_n_accepted = int(raw_accepted) if (isinstance(raw_accepted, (int, float)) and not isinstance(raw_accepted, bool) and math.isfinite(raw_accepted)) else None
    accept_rate: Optional[float] = None
    if draft_n is not None and draft_n > 0 and draft_n_accepted is not None:
        accept_rate = round(draft_n_accepted / float(draft_n), 4)
    zero_accept_warning = (
        draft_n is not None and draft_n > 0 and (draft_n_accepted is None or draft_n_accepted == 0)
    )
    return {
        "timings": timings,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "draft_accept_rate": accept_rate,
        "mtp_zero_accept_warning": zero_accept_warning,
    }


def call_chat_completion(
    *,
    server_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
    dry_multiplier: Optional[float],
    dry_base: float,
    dry_allowed_length: int,
    timeout_s: int,
    api_key: str = "",
) -> Dict[str, Any]:
    endpoint = server_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "stream": False,
    }
    if dry_multiplier is not None:
        payload["dry_multiplier"] = dry_multiplier
        payload["dry_base"] = dry_base
        payload["dry_allowed_length"] = dry_allowed_length
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read(8 * 1024 * 1024).decode("utf-8", errors="replace")
        http_status = resp.status
    elapsed_s = time.perf_counter() - t0
    data = json.loads(raw)

    choices = data.get("choices") or []
    content = ""
    finish_reason = None
    if choices:
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        finish_reason = choices[0].get("finish_reason")

    usage = data.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")
    tok_per_s = (
        round(completion_tokens / elapsed_s, 2)
        if isinstance(completion_tokens, (int, float)) and not isinstance(completion_tokens, bool) and math.isfinite(completion_tokens) and math.isfinite(elapsed_s) and elapsed_s > 0
        else None
    )

    mtp = extract_mtp_timings(data)
    return {
        "http_status": http_status,
        "elapsed_s": round(elapsed_s, 3),
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": mtp["timings"],
        "draft_n": mtp["draft_n"],
        "draft_n_accepted": mtp["draft_n_accepted"],
        "draft_accept_rate": mtp["draft_accept_rate"],
        "mtp_zero_accept_warning": mtp["mtp_zero_accept_warning"],
        "tok_per_s": tok_per_s,
        "content": content,
    }


# ---------------------------------------------------------------------------
# Report Writers (JSON + Markdown)
# ---------------------------------------------------------------------------
def write_reports(report: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "japanese_quality_report.json"
    md_path = out_dir / "japanese_quality_summary.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = report["summary"]
    sampling = report["sampling"]
    lines: List[str] = [
        "# Japanese + Coding Dual-Use Quality Benchmark Summary",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Server URL**: `{report['server_url']}`",
        f"- **Model**: `{report['model']}`",
        f"- **Hardware**: {STACK_METADATA['hardware']}",
        f"- **OS / Stack**: {STACK_METADATA['os_stack']}",
        f"- **Target Stack**: {STACK_METADATA['model_stack']}",
        f"- **Sampling**: `temperature={sampling['temperature']}`, `top_p={sampling['top_p']}`, "
        f"`top_k={sampling['top_k']}`, `presence_penalty={sampling['presence_penalty']}`"
        + (
            f", `dry_multiplier={sampling['dry_multiplier']}` (`dry_base={sampling.get('dry_base', 1.75)}`, `dry_allowed_length={sampling.get('dry_allowed_length', 2)}`)"
            if sampling.get("dry_multiplier") is not None
            else ""
        ),
        f"- **Overall Verdict**: **{'PASS' if summary['all_passed'] else 'FAIL'}** "
        f"({summary['passed_prompts']}/{summary['total_prompts']} prompts passed)",
        f"- **Total Leakage Counts**: Simplified Chinese=`{summary['total_simplified_chinese']}`, "
        f"Cyrillic=`{summary['total_cyrillic']}`, Hangul=`{summary['total_hangul']}`",
        f"- **MTP Draft Acceptance (`timings.draft_n_accepted / timings.draft_n`)**: "
        + (
            f"`{summary.get('total_draft_n_accepted', 0)}/{summary.get('total_draft_n', 0)}` "
            f"({((summary.get('overall_draft_accept_rate') if summary.get('overall_draft_accept_rate') is not None else 0.0) * 100.0):.1f}%)"
            + (" — **WARNING: 0% MTP acceptance detected (PolyStrata #433)!**" if summary.get("mtp_zero_accept_detected") else "")
            if summary.get("total_draft_n")
            else "not reported by server"
        ),
        "",
        "## Per-Prompt Results",
        "",
        "| Prompt ID | Category | Status | SC Leak | Cyrillic | Hangul | Kana Ratio | Code OK | MTP Accept | Latency (s) | tok/s |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for item in report["results"]:
        a = item.get("analysis") or {}
        leak = a.get("leakage") or {}
        jm = a.get("japanese_metrics") or {}
        status = "PASS" if item.get("passed") else ("ERROR" if item.get("error") else "FAIL")
        tok_s = item.get("tok_per_s")
        tok_s_str = f"{tok_s:.2f}" if isinstance(tok_s, (int, float)) else "-"
        elapsed = item.get("elapsed_s")
        elapsed_str = f"{elapsed:.2f}" if isinstance(elapsed, (int, float)) else "-"
        dn = item.get("draft_n")
        da = item.get("draft_n_accepted")
        if isinstance(dn, (int, float)) and dn > 0 and isinstance(da, (int, float)):
            mtp_str = f"{int(da)}/{int(dn)} ({100.0 * da / dn:.1f}%)"
        elif isinstance(da, (int, float)):
            mtp_str = f"{int(da)}/-"
        else:
            mtp_str = "-"
        lines.append(
            f"| `{item['id']}` | `{item['category']}` | **{status}** | "
            f"{leak.get('simplified_chinese_count', '-')} | "
            f"{leak.get('cyrillic_count', '-')} | "
            f"{leak.get('hangul_count', '-')} | "
            f"{jm.get('kana_ratio', '-')} | "
            f"{'Yes' if a.get('code_ok') else 'No'} | "
            f"{mtp_str} | "
            f"{elapsed_str} | {tok_s_str} |"
        )

    lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------------------
# Dry-Run Mode
# ---------------------------------------------------------------------------
def run_dry_run(args: argparse.Namespace) -> int:
    endpoint = args.server_url.rstrip("/") + "/chat/completions"
    print("=== DRY RUN: BENCH-JAPANESE-QUALITY-LINUX ===")
    print(f"Hardware        : {STACK_METADATA['hardware']}")
    print(f"OS / Stack      : {STACK_METADATA['os_stack']}")
    print(f"Model Stack     : {STACK_METADATA['model_stack']}")
    print(f"Endpoint        : POST {endpoint}")
    print(f"Model Name      : {args.model}")
    print(f"Output Dir      : {args.out_dir}")
    dry_str = (
        f", dry_multiplier={args.dry_multiplier} (dry_base={args.dry_base}, dry_allowed_length={args.dry_allowed_length})"
        if args.dry_multiplier is not None
        else ", dry_multiplier=disabled (pass --dry-multiplier [0.8] to enable)"
    )
    print(
        f"Sampling        : temperature={args.temperature}, top_p={args.top_p}, "
        f"top_k={args.top_k}, presence_penalty={args.presence_penalty}{dry_str}, "
        f"max_tokens={args.max_tokens}"
    )
    print(f"Timeout         : {args.timeout}s")
    print(f"\nBuilt-in Prompts ({len(PROMPTS)}):")
    for idx, p in enumerate(PROMPTS, 1):
        checks = ["zero_sc", "zero_cyrillic", "zero_hangul", "balanced_fences"]
        if p["expect_ja_prose"]:
            checks.append("ja_naturalness")
        if p["expect_code_langs"]:
            checks.append(f"fence_lang={p['expect_code_langs']}")
        if p["expect_python_ast"]:
            checks.append("python_ast")
        if p["expect_json"]:
            checks.append("json_parse")
        print(f"  {idx}. [{p['id']}] {p['title']} ({p['category']}) -> checks: {', '.join(checks)}")

    sample_payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": PROMPTS[0]["system"]},
            {"role": "user", "content": PROMPTS[0]["user"]},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "stream": False,
    }
    if args.dry_multiplier is not None:
        sample_payload["dry_multiplier"] = args.dry_multiplier
        sample_payload["dry_base"] = args.dry_base
        sample_payload["dry_allowed_length"] = args.dry_allowed_length
    print("\nSample Request Payload (Prompt 1):")
    print(json.dumps(sample_payload, ensure_ascii=False, indent=2))
    print("\n[DRY-RUN OK] No network requests sent.")
    return 0


# ---------------------------------------------------------------------------
# Self-Test Mode (Synthetic Fixtures)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    print("=== SELF-TEST: Embedded Python3 Quality Analyzer ===")

    # Fixture 1: Clean natural Japanese packed with Joyo kanji (including forms
    # shared with Simplified Chinese such as 学, 体, 国, 参, 画, 広, 転, 経, 験, 処, 理)
    clean_ja_fixture = (
        "AMD Radeon RX 7800 XT の16GB VRAM環境では、KVキャッシュをK8V4へ量子化することで"
        "メモリ帯域の圧迫を抑えつつ長文コンテキストを安定して処理できます。"
        "学習済みモデルの本来の表現力や国内業務での実運用体験を損なわず、"
        "参考設定や画面出力の品質検証も広範囲に実施可能です。"
    )
    res_clean = analyze_response(clean_ja_fixture, expect_ja_prose=True)
    assert res_clean["pass"], f"clean_ja failed: {res_clean}"
    assert res_clean["leakage"]["simplified_chinese_count"] == 0, f"Joyo false positive: {res_clean['leakage']}"
    assert res_clean["leakage"]["cyrillic_count"] == 0
    assert res_clean["leakage"]["hangul_count"] == 0
    assert res_clean["ja_natural_ok"], f"clean_ja naturalness failed: {res_clean['japanese_metrics']}"
    print("  [PASS] fixture 1: clean-JA (0 false positives on Joyo kanji)")

    # Fixture 2: Simplified-Chinese-leaked Japanese
    sc_leaked_fixture = (
        "このモデルは非常に高速ですが、这里出现了简体中文词汇，例如电脑和网络配置优化。"
        "そのため日本語出力ヘッドで対策します。"
    )
    res_sc = analyze_response(sc_leaked_fixture, expect_ja_prose=True)
    assert not res_sc["pass"], "sc_leaked should fail"
    assert not res_sc["zero_leakage_ok"], "sc_leaked zero_leakage_ok should be False"
    assert res_sc["leakage"]["simplified_chinese_count"] >= 8, (
        f"Expected >=8 SC-only chars, got {res_sc['leakage']}"
    )
    assert res_sc["leakage"]["cyrillic_count"] == 0
    assert res_sc["leakage"]["hangul_count"] == 0
    print(
        f"  [PASS] fixture 2: Simplified-Chinese-leaked "
        f"(detected {res_sc['leakage']['simplified_chinese_count']} SC-only chars)"
    )

    # Fixture 3: Cyrillic-leaked Japanese
    cyrillic_leaked_fixture = (
        "サーバーの応答を確認しました。система работает нормально のような"
        "キリル文字が混入しているため検証は不合格となります。"
    )
    res_cyr = analyze_response(cyrillic_leaked_fixture, expect_ja_prose=True)
    assert not res_cyr["pass"], "cyrillic_leaked should fail"
    assert res_cyr["leakage"]["cyrillic_count"] > 0, f"Cyrillic not detected: {res_cyr['leakage']}"
    assert res_cyr["leakage"]["simplified_chinese_count"] == 0
    assert res_cyr["leakage"]["hangul_count"] == 0
    print(
        f"  [PASS] fixture 3: Cyrillic-leaked "
        f"(detected {res_cyr['leakage']['cyrillic_count']} Cyrillic chars)"
    )

    # Fixture 4: Hangul-leaked Japanese
    hangul_leaked_fixture = (
        "出力チェック中に 한국어テスト が混入しました。ゼロ混入基準を満たしません。"
    )
    res_han = analyze_response(hangul_leaked_fixture, expect_ja_prose=True)
    assert not res_han["pass"], "hangul_leaked should fail"
    assert res_han["leakage"]["hangul_count"] == 3, f"Hangul count mismatch: {res_han['leakage']}"
    assert res_han["leakage"]["simplified_chinese_count"] == 0
    assert res_han["leakage"]["cyrillic_count"] == 0
    print(
        f"  [PASS] fixture 4: Hangul-leaked "
        f"(detected {res_han['leakage']['hangul_count']} Hangul chars)"
    )

    # Fixture 5: Valid Python code with Japanese comments + explanation
    valid_code_fixture = (
        "以下はレイテンシ統計を計算するPython 3コードです。標準ライブラリのみで動作します。\n\n"
        "```python\n"
        "import statistics\n"
        "\n"
        "def summarize_latency(samples: list[float]) -> dict[str, float]:\n"
        "    # 昇順にソートして中央値とp95を算出する\n"
        "    ordered = sorted(samples)\n"
        "    idx95 = max(0, int(len(ordered) * 0.95) - 1)\n"
        "    return {\n"
        "        'mean': statistics.fmean(ordered),\n"
        "        'median': statistics.median(ordered),\n"
        "        'p95': ordered[idx95],\n"
        "    }\n"
        "```\n"
    )
    res_code = analyze_response(
        valid_code_fixture,
        expect_ja_prose=True,
        expect_code_langs=["python", "py"],
        expect_python_ast=True,
    )
    assert res_code["pass"], f"valid_code failed: {res_code}"
    assert res_code["code_metrics"]["fences_balanced"] is True
    assert res_code["code_metrics"]["python_ast_ok"] is True
    print("  [PASS] fixture 5: valid-code (balanced fences + Python AST valid + clean JA)")

    # Fixture 6: Valid structured JSON in Japanese
    valid_json_fixture = (
        "```json\n"
        "{\n"
        '  "title": "日本語出力ヘッド検証結果",\n'
        '  "summary": "256Kコンテキストで簡体字混入ゼロを達成しました。",\n'
        '  "impact": "生成速度を維持したまま日本語品質が向上しました。",\n'
        '  "action_items": ["CIへ自動ベンチマークを組み込む", "定常監視を開始する"]\n'
        "}\n"
        "```\n"
    )
    res_json = analyze_response(
        valid_json_fixture,
        expect_ja_prose=False,
        expect_code_langs=["json"],
        expect_json=True,
    )
    assert res_json["pass"], f"valid_json failed: {res_json}"
    assert res_json["code_metrics"]["json_valid_ok"] is True
    print("  [PASS] fixture 6: valid-json (balanced fences + JSON parse valid + clean JA)")

    # Fixture 7: Unbalanced fence + invalid Python syntax should fail
    broken_code_fixture = (
        "修正版コードを示します。日本語の説明も含みます。\n\n"
        "```python\n"
        "def broken(:\n"
        "    return 1\n"
    )
    res_broken = analyze_response(
        broken_code_fixture,
        expect_ja_prose=True,
        expect_code_langs=["python", "py"],
        expect_python_ast=True,
    )
    assert not res_broken["pass"], "broken_code should fail"
    assert res_broken["code_metrics"]["fences_balanced"] is False
    print("  [PASS] fixture 7: unbalanced-fence negative check")

    # Fixture 8: Verify JSON + Markdown report writer in temp dir
    tmp_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
    with tempfile.TemporaryDirectory(prefix="bench_ja_selftest_", dir=tmp_base) as tmpdir:
        dummy_report = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "server_url": "http://127.0.0.1:8080/v1",
            "model": "qwen4-35b-a3b",
            "stack": STACK_METADATA,
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
            },
            "summary": {
                "total_prompts": 1,
                "passed_prompts": 1,
                "all_passed": True,
                "total_simplified_chinese": 0,
                "total_cyrillic": 0,
                "total_hangul": 0,
            },
            "results": [
                {
                    "id": "self_test_clean_ja",
                    "title": "Clean JA Fixture",
                    "category": "japanese_prose",
                    "passed": True,
                    "elapsed_s": 0.01,
                    "tok_per_s": 100.0,
                    "analysis": res_clean,
                }
            ],
        }
        jpath, mpath = write_reports(dummy_report, Path(tmpdir))
        assert jpath.is_file() and mpath.is_file()
        loaded = json.loads(jpath.read_text(encoding="utf-8"))
        assert loaded["summary"]["all_passed"] is True
        md_text = mpath.read_text(encoding="utf-8")
        assert "Japanese + Coding Dual-Use Quality Benchmark Summary" in md_text
    print("  [PASS] fixture 8: JSON + Markdown report generation")

    # Fixture 9: MTP timings extraction & PolyStrata #433 0% acceptance detection
    mtp_zero = extract_mtp_timings({"timings": {"draft_n": 64, "draft_n_accepted": 0}})
    assert mtp_zero["draft_n"] == 64
    assert mtp_zero["draft_n_accepted"] == 0
    assert mtp_zero["draft_accept_rate"] == 0.0
    assert mtp_zero["mtp_zero_accept_warning"] is True
    mtp_ok = extract_mtp_timings({"timings": {"draft_n": 100, "draft_n_accepted": 62}})
    assert mtp_ok["draft_n_accepted"] == 62
    assert mtp_ok["draft_accept_rate"] == 0.62
    assert mtp_ok["mtp_zero_accept_warning"] is False
    print("  [PASS] fixture 9: timings.draft_n_accepted / timings.draft_n (PolyStrata #433 0% guard)")

    print("\n[SELF-TEST OK] All 9 assertions passed.")
    return 0


# ---------------------------------------------------------------------------
# Live Benchmark Mode
# ---------------------------------------------------------------------------
def run_live_benchmark(args: argparse.Namespace) -> int:
    results: List[Dict[str, Any]] = []
    total_sc = 0
    total_cyr = 0
    total_han = 0
    total_draft_n = 0
    total_draft_n_accepted = 0
    mtp_zero_accept_detected = False
    passed_count = 0

    for idx, prompt in enumerate(PROMPTS, 1):
        pid = prompt["id"]
        print(f"[{idx}/{len(PROMPTS)}] Running {pid} ({prompt['title']}) ...", flush=True)
        entry: Dict[str, Any] = {
            "id": pid,
            "title": prompt["title"],
            "category": prompt["category"],
            "passed": False,
            "error": None,
            "elapsed_s": None,
            "tok_per_s": None,
            "finish_reason": None,
            "usage": {},
            "timings": {},
            "draft_n": None,
            "draft_n_accepted": None,
            "draft_accept_rate": None,
            "mtp_zero_accept_warning": False,
            "response_text": "",
            "analysis": None,
        }
        try:
            resp = call_chat_completion(
                server_url=args.server_url,
                model=args.model,
                system_prompt=prompt["system"],
                user_prompt=prompt["user"],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                presence_penalty=args.presence_penalty,
                dry_multiplier=args.dry_multiplier,
                dry_base=args.dry_base,
                dry_allowed_length=args.dry_allowed_length,
                timeout_s=args.timeout,
                api_key=args.api_key,
            )
            analysis = analyze_response(
                resp["content"],
                expect_ja_prose=prompt["expect_ja_prose"],
                expect_code_langs=prompt["expect_code_langs"],
                expect_python_ast=prompt["expect_python_ast"],
                expect_json=prompt["expect_json"],
            )
            entry["elapsed_s"] = resp["elapsed_s"]
            entry["tok_per_s"] = resp["tok_per_s"]
            entry["finish_reason"] = resp["finish_reason"]
            entry["usage"] = resp["usage"]
            entry["timings"] = resp["timings"]
            entry["draft_n"] = resp["draft_n"]
            entry["draft_n_accepted"] = resp["draft_n_accepted"]
            entry["draft_accept_rate"] = resp["draft_accept_rate"]
            entry["mtp_zero_accept_warning"] = resp["mtp_zero_accept_warning"]
            entry["response_text"] = resp["content"]
            entry["analysis"] = analysis
            entry["passed"] = bool(analysis["pass"])

            if resp["draft_n"] is not None:
                total_draft_n += resp["draft_n"]
            if resp["draft_n_accepted"] is not None:
                total_draft_n_accepted += resp["draft_n_accepted"]
            if resp["mtp_zero_accept_warning"]:
                mtp_zero_accept_detected = True

            leak = analysis["leakage"]
            total_sc += leak["simplified_chinese_count"]
            total_cyr += leak["cyrillic_count"]
            total_han += leak["hangul_count"]
            if entry["passed"]:
                passed_count += 1
            verdict = "PASS" if entry["passed"] else "FAIL"
            mtp_log = ""
            if resp["draft_n"] is not None or resp["draft_n_accepted"] is not None:
                rate_s = (
                    f" ({resp['draft_accept_rate'] * 100.0:.1f}%)"
                    if resp["draft_accept_rate"] is not None
                    else ""
                )
                mtp_log = f" | MTP={resp['draft_n_accepted']}/{resp['draft_n']}{rate_s}"
            print(
                f"    -> {verdict} | {resp['elapsed_s']}s | tok/s={resp['tok_per_s']}{mtp_log} | "
                f"SC={leak['simplified_chinese_count']} CYR={leak['cyrillic_count']} "
                f"HAN={leak['hangul_count']} | code_ok={analysis['code_ok']}",
                flush=True,
            )
            if resp["mtp_zero_accept_warning"]:
                print(
                    f"    [WARN] PolyStrata #433: 0% MTP acceptance detected "
                    f"(timings.draft_n_accepted={resp['draft_n_accepted']} / timings.draft_n={resp['draft_n']})!",
                    file=sys.stderr,
                    flush=True,
                )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"    -> ERROR: {entry['error']}", file=sys.stderr, flush=True)

        results.append(entry)

    all_passed = (passed_count == len(PROMPTS)) and (total_sc == 0) and (total_cyr == 0) and (total_han == 0)
    report: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "server_url": args.server_url,
        "model": args.model,
        "stack": STACK_METADATA,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "dry_multiplier": args.dry_multiplier,
            "dry_base": args.dry_base if args.dry_multiplier is not None else None,
            "dry_allowed_length": args.dry_allowed_length if args.dry_multiplier is not None else None,
            "max_tokens": args.max_tokens,
        },
        "summary": {
            "total_prompts": len(PROMPTS),
            "passed_prompts": passed_count,
            "all_passed": all_passed,
            "total_simplified_chinese": total_sc,
            "total_cyrillic": total_cyr,
            "total_hangul": total_han,
            "total_draft_n": total_draft_n,
            "total_draft_n_accepted": total_draft_n_accepted,
            "overall_draft_accept_rate": (
                round(total_draft_n_accepted / float(total_draft_n), 4) if total_draft_n > 0 else None
            ),
            "mtp_zero_accept_detected": mtp_zero_accept_detected,
        },
        "results": results,
    }

    json_path, md_path = write_reports(report, Path(args.out_dir))
    print(f"\nReports written:")
    print(f"  JSON     : {json_path}")
    print(f"  Markdown : {md_path}")
    print(
        f"Overall: {'PASS' if all_passed else 'FAIL'} "
        f"({passed_count}/{len(PROMPTS)} passed, SC={total_sc}, CYR={total_cyr}, HAN={total_han})"
    )
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=["run", "dry-run", "self-test"], required=True)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--presence-penalty", type=float, required=True)
    parser.add_argument("--dry-multiplier", default="")
    parser.add_argument("--dry-base", type=float, default=1.75)
    parser.add_argument("--dry-allowed-length", type=int, default=2)
    args = parser.parse_args()
    for _st in (sys.stdout, sys.stderr):
        _rcf = getattr(_st, "reconfigure", None)
        if callable(_rcf):
            try:
                _rcf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    if args.dry_multiplier == "":
        args.dry_multiplier = None
    else:
        val = float(args.dry_multiplier)
        if not math.isfinite(val) or val < 0:
            raise SystemExit(f"Error: invalid --dry-multiplier: {args.dry_multiplier}")
        args.dry_multiplier = val

    try:
        if args.mode == "self-test":
            return run_self_test()
        if args.mode == "dry-run":
            return run_dry_run(args)
        return run_live_benchmark(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
PYEOF
