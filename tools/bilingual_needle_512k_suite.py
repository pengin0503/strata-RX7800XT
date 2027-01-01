#!/usr/bin/env python3
"""Bilingual 64K / 256K / 512K Needle-in-a-Haystack 3/3 Verification Suite.

Generates deterministic Japanese/English haystack prompts formatted with Qwen4
special tokens (<|im_start|>, <|im_end|>, <think>), embeds 3 distinct needles
(Japanese proper noun, English numeric passcode, code identifier) at early,
middle, and late context depths, and verifies verbatim 3/3 PASS retrieval.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SUPPORTED_CTX_LENGTHS: Tuple[int, ...] = (65536, 262144, 524288)
SMOKE_CTX_LENGTH: int = 4096

QWEN4_IM_START = "<|im_start|>"
QWEN4_IM_END = "<|im_end|>"
QWEN4_THINK_OPEN = "<think>"
QWEN4_THINK_CLOSE = "</think>"

_JP_PROPER_NOUN_POOL: Tuple[str, ...] = (
    "蒼穹観測所・霧島第七棟",
    "白銀星雲研究所・桜島分室",
    "翠嵐気象庁・高千穂観測塔",
    "瑠璃光資料館・日向別館",
    "黒潮海洋機構・青島実験棟",
)

_EN_PASSCODE_PREFIXES: Tuple[str, ...] = (
    "STRATA",
    "ORION",
    "KRONOS",
    "HELIOS",
    "ZENITH",
)

_CODE_ID_PREFIXES: Tuple[str, ...] = (
    "mix_yarn_cold_kv_gate",
    "strata_leansparse_ix_pool",
    "rope_protected_fwht_stage",
    "qwen4_longctx_anchor_fn",
    "track4_kv_tier_codec",
)

_BILINGUAL_FILLER_BLOCKS: Tuple[str, ...] = (
    (
        "【系統ログ】分散ストレージのチェックサム検証は正常に完了しました。"
        "Memory bandwidth telemetry remained nominal across all compute lanes "
        "during sustained sequential prefetching and ring-buffer compaction.\n"
    ),
    (
        "【運用記録】夜間バッチ処理の遅延は規定値以内に収まっています。"
        "Scheduler queues balanced asynchronous I/O requests with deterministic "
        "backpressure and zero dropped frames across the archive cluster.\n"
    ),
    (
        "【観測報告】気圧と温度の移動平均は安定した推移を示しています。"
        "Calibration tables were refreshed from redundant sensor arrays while "
        "maintaining bit-exact reproducibility for downstream regression checks.\n"
    ),
    (
        "【技術覚書】キャッシュ階層間のページ転送効率は前回比で改善しました。"
        "Tiled matrix pipelines overlapped prefetch stages with register-level "
        "accumulation to keep arithmetic utilization above baseline targets.\n"
    ),
    (
        "【定例確認】監査証跡のハッシュ連鎖に不整合は検出されませんでした。"
        "Periodic snapshot verification confirmed intact metadata headers, "
        "monotonic sequence counters, and clean checkpoint recovery markers.\n"
    ),
    (
        "【環境メモ】冷却系統の回転数および消費電力は標準範囲で推移中です。"
        "Thermal telemetry remained steady under prolonged context-window sweeps "
        "without clock throttling or unexpected voltage rail excursions.\n"
    ),
)


@dataclasses.dataclass(frozen=True)
class BilingualNeedles:
    jp_proper_noun: str
    en_numeric_passcode: str
    code_identifier: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "jp_proper_noun": self.jp_proper_noun,
            "en_numeric_passcode": self.en_numeric_passcode,
            "code_identifier": self.code_identifier,
        }


@dataclasses.dataclass(frozen=True)
class NeedlePromptBundle:
    ctx_tokens_target: int
    estimated_tokens: int
    seed: int
    smoke: bool
    needles: BilingualNeedles
    needle_depths: Dict[str, float]
    prompt: str
    prompt_sha256: str


@dataclasses.dataclass(frozen=True)
class VerificationResult:
    passed_count: int
    total_count: int
    status: str
    matched: Dict[str, bool]

    @property
    def is_pass(self) -> bool:
        return self.passed_count == self.total_count and self.total_count == 3


def estimate_bilingual_tokens(text: str) -> int:
    """Fast deterministic BPE-like token estimator for bilingual JP/EN text."""
    if text.isascii():
        ascii_chars = len(text)
        non_ascii_chars = 0
    else:
        ascii_chars = len(text.encode("ascii", "ignore"))
        non_ascii_chars = len(text) - ascii_chars
    # ~4 ASCII chars per token; ~1.5 CJK chars per token (Qwen BPE approximation)
    return max(1, (ascii_chars + 3) // 4 + (non_ascii_chars * 2 + 2) // 3)


def generate_needles(seed: int = 42) -> BilingualNeedles:
    """Deterministically generate the 3 bilingual needles for a given seed."""
    rng = random.Random(seed)
    jp_noun = rng.choice(_JP_PROPER_NOUN_POOL)
    prefix = rng.choice(_EN_PASSCODE_PREFIXES)
    code_a = rng.randint(1000, 9999)
    code_b = rng.randint(1000, 9999)
    passcode = f"{prefix}-{code_a}-{code_b}"
    id_prefix = rng.choice(_CODE_ID_PREFIXES)
    id_suffix = rng.randint(1000, 9999)
    code_id = f"{id_prefix}_{id_suffix}"
    return BilingualNeedles(
        jp_proper_noun=jp_noun,
        en_numeric_passcode=passcode,
        code_identifier=code_id,
    )


def build_bilingual_needle_prompt(
    ctx_tokens: int = 524288,
    seed: int = 42,
    smoke: bool = False,
) -> NeedlePromptBundle:
    """Build a deterministic 64K/256K/512K (or smoke) Qwen4 bilingual needle prompt."""
    effective_ctx = SMOKE_CTX_LENGTH if smoke else ctx_tokens
    if not smoke and effective_ctx not in SUPPORTED_CTX_LENGTHS:
        raise ValueError(
            f"Unsupported ctx length {effective_ctx}; expected one of {SUPPORTED_CTX_LENGTHS} or smoke=True"
        )

    rng = random.Random(seed)
    needles = generate_needles(seed=seed)

    system_header = (
        f"{QWEN4_IM_START}system\n"
        "You are a precise bilingual retrieval assistant. "
        "Extract the requested facts verbatim from the provided archive without alteration."
        f"{QWEN4_IM_END}\n"
        f"{QWEN4_IM_START}user\n"
        "以下は長文アーカイブです。末尾の質問に対して、本文中に記載された3つの指定情報を"
        "一字一句そのまま正確に回答してください。\n\n"
    )

    question_footer = (
        "\n【質問 / Question】\n"
        "アーカイブ内に記録されていた以下の3項目を一字一句そのまま出力してください:\n"
        "1. 極秘観測施設名 (Japanese proper noun)\n"
        "2. 認証パスコード (English numeric passcode)\n"
        "3. 内部検証コード識別子 (Code identifier)\n"
        f"{QWEN4_IM_END}\n"
        f"{QWEN4_IM_START}assistant\n"
        f"{QWEN4_THINK_OPEN}\n"
    )

    needle_sentences: List[Tuple[str, float, str]] = [
        (
            "jp_proper_noun",
            0.15,
            f"【重要記録A】本計画の極秘観測施設名は「{needles.jp_proper_noun}」と正式に登録されています。\n",
        ),
        (
            "en_numeric_passcode",
            0.50,
            f"[CRITICAL RECORD B] The authorized English numeric passcode for vault access is {needles.en_numeric_passcode}.\n",
        ),
        (
            "code_identifier",
            0.85,
            f"[CRITICAL RECORD C] The canonical verification code identifier is `{needles.code_identifier}`.\n",
        ),
    ]

    overhead_tokens = estimate_bilingual_tokens(system_header) + estimate_bilingual_tokens(
        question_footer
    )
    needle_tokens = sum(estimate_bilingual_tokens(s) for _, _, s in needle_sentences)
    haystack_budget = max(256, effective_ctx - overhead_tokens - needle_tokens)

    block_tokens = [estimate_bilingual_tokens(b) for b in _BILINGUAL_FILLER_BLOCKS]
    num_blocks = len(_BILINGUAL_FILLER_BLOCKS)

    # Pre-plan insertion targets in haystack token budget
    insertion_targets = [
        (key, int(haystack_budget * depth), sentence)
        for key, depth, sentence in needle_sentences
    ]
    next_insert_idx = 0

    parts: List[str] = [system_header]
    accumulated_haystack_tokens = 0
    actual_depths: Dict[str, float] = {}
    block_idx = rng.randrange(num_blocks)
    step = 0

    while accumulated_haystack_tokens < haystack_budget:
        while (
            next_insert_idx < len(insertion_targets)
            and accumulated_haystack_tokens >= insertion_targets[next_insert_idx][1]
        ):
            n_key, _, n_sentence = insertion_targets[next_insert_idx]
            parts.append(n_sentence)
            actual_depths[n_key] = round(
                accumulated_haystack_tokens / float(haystack_budget), 4
            )
            next_insert_idx += 1

        chosen = (block_idx + step) % num_blocks
        parts.append(_BILINGUAL_FILLER_BLOCKS[chosen])
        accumulated_haystack_tokens += block_tokens[chosen]
        step += 1

    # Ensure any remaining needle is emitted if budget ended tightly
    while next_insert_idx < len(insertion_targets):
        n_key, _, n_sentence = insertion_targets[next_insert_idx]
        parts.append(n_sentence)
        actual_depths[n_key] = 1.0
        next_insert_idx += 1

    parts.append(question_footer)
    prompt = "".join(parts)
    estimated_total = overhead_tokens + needle_tokens + accumulated_haystack_tokens
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    return NeedlePromptBundle(
        ctx_tokens_target=effective_ctx,
        estimated_tokens=estimated_total,
        seed=seed,
        smoke=smoke,
        needles=needles,
        needle_depths=actual_depths,
        prompt=prompt,
        prompt_sha256=digest,
    )


def verify_response(response_text: str, needles: BilingualNeedles) -> VerificationResult:
    """Verify verbatim retrieval of all 3 bilingual needles (3/3 PASS)."""
    matched = {
        "jp_proper_noun": needles.jp_proper_noun in response_text,
        "en_numeric_passcode": needles.en_numeric_passcode in response_text,
        "code_identifier": needles.code_identifier in response_text,
    }
    passed = sum(1 for ok in matched.values() if ok)
    total = len(matched)
    status = f"{passed}/{total} PASS" if passed == total else f"{passed}/{total} FAIL"
    return VerificationResult(
        passed_count=passed,
        total_count=total,
        status=status,
        matched=matched,
    )


def build_oracle_response(needles: BilingualNeedles) -> str:
    """Construct a reference Qwen4 assistant response containing all 3 needles verbatim."""
    return (
        f"Needles located in archive.{QWEN4_THINK_CLOSE}\n"
        f"1. {needles.jp_proper_noun}\n"
        f"2. {needles.en_numeric_passcode}\n"
        f"3. {needles.code_identifier}\n"
        f"{QWEN4_IM_END}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="64K/256K/512K Bilingual Needle-in-a-Haystack 3/3 Suite"
    )
    parser.add_argument(
        "--ctx",
        type=int,
        choices=list(SUPPORTED_CTX_LENGTHS),
        default=524288,
        help="Estimated target prompt tokens (65536, 262144 or 524288); verify actual tokenizer count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for needle & haystack generation.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke mode (4096-token prompt + verbatim 3/3 self-verification).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the generated prompt text.",
    )
    parser.add_argument(
        "--verify-file",
        type=Path,
        default=None,
        help="Optional path to a model response file to verify against the 3 needles.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    bundle = build_bilingual_needle_prompt(
        ctx_tokens=args.ctx,
        seed=args.seed,
        smoke=args.smoke,
    )

    try:
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{args.output.name}.", suffix=".tmp", dir=str(args.output.parent)
            )
            tmp_path = Path(tmp_name)
            fd_owned = True
            try:
                fh = os.fdopen(fd, "w", encoding="utf-8")
                fd_owned = False
                with fh:
                    fh.write(bundle.prompt)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, args.output)
            except BaseException:
                if fd_owned:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

        if args.verify_file is not None:
            response_text = args.verify_file.read_text(encoding="utf-8", errors="replace")
        elif args.smoke:
            response_text = build_oracle_response(bundle.needles)
        else:
            response_text = None
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # A prepared prompt or synthetic verifier self-test is not an inference
    # observation. Never accidentally promote an oracle response.
    if response_text is not None and args.verify_file is not None and (
            bundle.prompt in response_text or QWEN4_IM_START+"system" in response_text or
            "【重要記録A】本計画の極秘観測施設名は" in response_text):
        print("Error: verification requires generated response text only, not prompt echo",file=sys.stderr)
        return 2
    verification = verify_response(response_text, bundle.needles) if response_text is not None else None
    summary = {
        "ctx_tokens_target": bundle.ctx_tokens_target,
        "estimated_tokens": bundle.estimated_tokens,
        "seed": bundle.seed,
        "smoke": bundle.smoke,
        "prompt_chars": len(bundle.prompt),
        "prompt_sha256": bundle.prompt_sha256,
        "needle_depths": bundle.needle_depths,
        "needles": bundle.needles.as_dict(),
        "model_execution_verified": False,  # text alone cannot establish the executed GPU, tokens or full prompt
        "release_gate_eligible": False,
        "verification": {
            "source": "provided_response_text" if args.verify_file is not None else "oracle_self_test" if args.smoke else "not_run",
            "status": verification.status if verification is not None else "UNMEASURED",
            "passed": verification.passed_count if verification is not None else None,
            "total": verification.total_count if verification is not None else 3,
            "matched": verification.matched if verification is not None else None,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if verification is None or verification.is_pass else 1


if __name__ == "__main__":
    sys.exit(main())
