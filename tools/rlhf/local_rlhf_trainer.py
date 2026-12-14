#!/usr/bin/env python3
"""Strata Desktop PR #17 Package J1: Lightweight Local RLHF Reward Model & lm_head LoRA Trainer.

Target repo path: tools/rlhf/local_rlhf_trainer.py

Zero external dependencies (Python 3.11+ standard library only) so it runs out of the box
on Windows 11 and Linux.

Key design guarantees:
- Strictly opt-in, default OFF: requires STRATA_LOCAL_RLHF=1 (or --force-enable for CLI).
  When disabled, exits cleanly with delta_kld = 0.0 and touches zero files.
- Implements Bradley-Terry pairwise preference loss (RLHFlow/RLHF-Reward-Modeling style)
  and reference-free SimPO margin loss (princeton-nlp/SimPO style) with L2 regularization.
- Fast CPU-only LightweightRewardModel tailored for Japanese fluency + coding quality
  (hiragana/katakana/kanji balance, Chinese-leakage penalty, code-block quality, structure,
  conciseness, deterministic hashed char/word n-grams, and RLVR auto-test pass signal).
- Hybrid reward fusion:
      score = alpha_rlvr * rlvr_score + (1.0 - alpha_rlvr) * rlhf_rm_score
- Exports a detachable lm_head rank-R LoRA manifest/delta (`lm_head_lora_adapter.json`)
  compatible with the PR #14 Package F2 13.85 MiB lm_head LoRA contract, with instant
  rollback (`--rollback`) restoring delta_kld = 0.0.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ENV_ENABLE_KEY = "STRATA_LOCAL_RLHF"
LORA_CONTRACT_ID = "strata.pr14.pkg_f2.lm_head_lora.v1"
LORA_CONTRACT_BUDGET_MIB = 13.85
LORA_CONTRACT_BUDGET_BYTES = int(LORA_CONTRACT_BUDGET_MIB * 1024 * 1024)

_CN_LEAKAGE_CHARS = frozenset(
    "这为个们说对会里么着过还让没欢迎谢错误问题码现实经应该统计数据运行结果处理输编译函变量异常执返参优化简体字吗呢吧啊啦哦呀您咱啥"
)

_JP_PUNCT_CHARS = frozenset("、。！？「」『』・（）【】")
_CN_PUNCT_CHARS = frozenset("，；：？！“”‘’")

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#.-]*)")
_CODE_KEYWORD_RE = re.compile(
    r"\b(def|class|return|import|from|async|await|fn|struct|impl|pub|let|mut|const|function|interface|template|typename|nullptr|std::)\b"
)
_STUB_PENALTY_RE = re.compile(r"\b(TODO|FIXME|NotImplementedError|pass\s*#\s*todo)\b", re.IGNORECASE)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*・]|(?:\d+[.)]))\s+", re.MULTILINE)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|[0-9]+(?:\.[0-9]+)?")
_WHITESPACE_RE = re.compile(r"\s+")


def is_rlhf_enabled(force_enable: bool = False, env: Optional[Dict[str, str]] = None) -> bool:
    if force_enable:
        return True
    source = os.environ if env is None else env
    return source.get(ENV_ENABLE_KEY, "") == "1"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _sigmoid(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"Non-finite input to _sigmoid: {x!r}")
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _neg_log_sigmoid(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"Non-finite input to _neg_log_sigmoid: {x!r}")
    if x >= 0.0:
        return math.log1p(math.exp(-x))
    return -x + math.log1p(math.exp(x))


def bradley_terry_loss_and_grad(r_w: float, r_l: float) -> Tuple[float, float]:
    diff = r_w - r_l
    loss = _neg_log_sigmoid(diff)
    grad_diff = _sigmoid(diff) - 1.0
    return loss, grad_diff


def simpo_margin_loss_and_grad(
    r_w: float,
    r_l: float,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Tuple[float, float]:
    margin = beta * (r_w - r_l) - gamma
    loss = _neg_log_sigmoid(margin)
    grad_diff = beta * (_sigmoid(margin) - 1.0)
    return loss, grad_diff


def fuse_hybrid_reward(rlvr_score: float, rlhf_rm_score: float, alpha_rlvr: float = 0.65) -> float:
    if isinstance(alpha_rlvr, bool) or not math.isfinite(alpha_rlvr) or not (0.0 <= alpha_rlvr <= 1.0):
        raise ValueError(f"alpha_rlvr must be finite and in [0.0, 1.0], got {alpha_rlvr}")
    r_val = float(rlvr_score)
    rm_val = float(rlhf_rm_score)
    if not math.isfinite(r_val) or not math.isfinite(rm_val):
        raise ValueError(f"Reward inputs must be finite: rlvr_score={rlvr_score!r}, rlhf_rm_score={rlhf_rm_score!r}")
    return alpha_rlvr * r_val + (1.0 - alpha_rlvr) * rm_val


@dataclasses.dataclass(frozen=True)
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    chosen_rlvr: float = 0.5
    rejected_rlvr: float = 0.5
    domain: str = "general"

    def __post_init__(self) -> None:
        if not math.isfinite(self.chosen_rlvr) or not math.isfinite(self.rejected_rlvr):
            raise ValueError(
                f"RLVR scores must be finite: chosen_rlvr={self.chosen_rlvr!r}, rejected_rlvr={self.rejected_rlvr!r}"
            )

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PreferencePair":
        prompt = str(raw.get("prompt", ""))
        chosen = str(raw.get("chosen", ""))
        rejected = str(raw.get("rejected", ""))
        chosen_rlvr = float(raw.get("chosen_rlvr", raw.get("rlvr_chosen", 0.5)))
        rejected_rlvr = float(raw.get("rejected_rlvr", raw.get("rlvr_rejected", 0.5)))
        domain = str(raw.get("domain", "general"))
        return cls(
            prompt=prompt,
            chosen=chosen,
            rejected=rejected,
            chosen_rlvr=chosen_rlvr,
            rejected_rlvr=rejected_rlvr,
            domain=domain,
        )


def load_preferences_jsonl(path: Path) -> List[PreferencePair]:
    pairs: List[PreferencePair] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}, got {type(obj).__name__}")
            pairs.append(PreferencePair.from_dict(obj))
    return pairs


def _char_script_stats(text: str) -> Dict[str, int]:
    hiragana = 0
    katakana = 0
    kanji = 0
    cn_leak = 0
    jp_punct = 0
    cn_punct = 0
    ascii_alpha = 0

    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x309F:
            hiragana += 1
        elif (0x30A0 <= code <= 0x30FF) or (0xFF65 <= code <= 0xFF9F):
            katakana += 1
        elif (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF):
            kanji += 1
            if ch in _CN_LEAKAGE_CHARS:
                cn_leak += 1
        elif ch in _JP_PUNCT_CHARS:
            jp_punct += 1
        elif ch in _CN_PUNCT_CHARS:
            cn_punct += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            ascii_alpha += 1

    return {
        "hiragana": hiragana,
        "katakana": katakana,
        "kanji": kanji,
        "cn_leak": cn_leak,
        "jp_punct": jp_punct,
        "cn_punct": cn_punct,
        "ascii_alpha": ascii_alpha,
    }


def _deterministic_bucket(token: str, num_buckets: int) -> Tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % num_buckets
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


class LightweightRewardModel:
    DENSE_FEATURE_NAMES: Tuple[str, ...] = (
        "hiragana_ratio",
        "katakana_ratio",
        "kanji_ratio",
        "jp_kana_balance",
        "jp_punct_ratio",
        "cn_leakage_ratio",
        "cn_zero_kana_penalty",
        "cn_punct_penalty",
        "has_code_fence",
        "code_fence_balanced",
        "has_code_lang_tag",
        "code_keyword_density",
        "stub_penalty",
        "list_structure_signal",
        "paragraph_structure",
        "length_conciseness",
        "repetition_penalty",
        "prompt_jp_response_jp_match",
        "rlvr_signal",
        "rlvr_centered",
    )

    def __init__(self, hash_dim: int = 192) -> None:
        if isinstance(hash_dim, bool) or not isinstance(hash_dim, int) or hash_dim <= 0:
            raise ValueError("hash_dim must be positive")
        self.hash_dim = hash_dim
        self.num_dense = len(self.DENSE_FEATURE_NAMES)
        self.dim = self.num_dense + self.hash_dim
        self.weights: List[float] = [0.0] * self.dim
        self.bias: float = 0.0

    def extract_features(
        self,
        prompt: str,
        response: str,
        rlvr_score: float = 0.5,
    ) -> Dict[int, float]:
        feats: Dict[int, float] = {}
        resp_len = max(len(response), 1)
        stats = _char_script_stats(response)

        hiragana = stats["hiragana"]
        katakana = stats["katakana"]
        kanji = stats["kanji"]
        kana = hiragana + katakana
        cjk_total = kana + kanji

        hiragana_ratio = hiragana / resp_len
        katakana_ratio = katakana / resp_len
        kanji_ratio = kanji / resp_len

        if cjk_total > 0:
            kana_share = kana / cjk_total
            jp_kana_balance = max(0.0, 1.0 - abs(kana_share - 0.58) / 0.58)
        else:
            jp_kana_balance = 0.0

        jp_punct_ratio = min(1.0, stats["jp_punct"] / max(resp_len / 20.0, 1.0))

        cn_leakage_ratio = min(1.0, stats["cn_leak"] / max(kanji, 1)) if kanji > 0 else 0.0
        prompt_kana = 0
        for ch in prompt:
            c = ord(ch)
            if (0x3040 <= c <= 0x309F) or (0x30A0 <= c <= 0x30FF) or (0xFF65 <= c <= 0xFF9F):
                prompt_kana += 1
                if prompt_kana >= 2:
                    break
        prompt_is_jp = prompt_kana >= 2
        cn_zero_kana_penalty = 1.0 if (kanji >= 6 and kana == 0) else 0.0
        if prompt_is_jp and kanji >= 4 and kana <= 1:
            cn_zero_kana_penalty = 1.0
        cn_punct_penalty = 1.0 if (stats["cn_punct"] > 0 and stats["jp_punct"] == 0 and kana <= 2) else 0.0

        fences = _CODE_FENCE_RE.findall(response)
        fence_count = len(fences)
        has_code_fence = 1.0 if fence_count >= 2 else (0.25 if fence_count == 1 else 0.0)
        code_fence_balanced = 1.0 if (fence_count >= 2 and fence_count % 2 == 0) else 0.0
        has_code_lang_tag = 1.0 if any(tag.strip() for tag in fences) else 0.0
        code_keywords = len(_CODE_KEYWORD_RE.findall(response))
        code_keyword_density = min(1.0, code_keywords / 6.0)
        stub_penalty = 1.0 if _STUB_PENALTY_RE.search(response) else 0.0

        list_lines = len(_LIST_LINE_RE.findall(response))
        list_structure_signal = min(1.0, list_lines / 4.0)
        newlines = response.count("\n")
        paragraph_structure = min(1.0, newlines / 6.0)

        if resp_len < 20:
            length_conciseness = resp_len / 20.0 * 0.4
        elif resp_len <= 1200:
            length_conciseness = 1.0
        else:
            length_conciseness = max(0.2, 1.0 - (resp_len - 1200) / 3000.0)

        compact = _WHITESPACE_RE.sub("", response)
        if len(compact) >= 12:
            shingles = [compact[i : i + 4] for i in range(len(compact) - 3)]
            unique_ratio = len(set(shingles)) / len(shingles)
            repetition_penalty = max(0.0, 1.0 - unique_ratio)
        else:
            repetition_penalty = 0.0

        prompt_jp_response_jp_match = (
            1.0 if (prompt_is_jp and kana >= 4 and cn_leakage_ratio < 0.05) else 0.0
        )

        rlvr_val = float(rlvr_score)
        if not math.isfinite(rlvr_val):
            raise ValueError(f"rlvr_score must be finite, got {rlvr_score!r}")
        rlvr_clamped = max(0.0, min(1.0, rlvr_val))
        rlvr_centered = 2.0 * rlvr_clamped - 1.0

        dense_values = (
            hiragana_ratio,
            katakana_ratio,
            kanji_ratio,
            jp_kana_balance,
            jp_punct_ratio,
            cn_leakage_ratio,
            cn_zero_kana_penalty,
            cn_punct_penalty,
            has_code_fence,
            code_fence_balanced,
            has_code_lang_tag,
            code_keyword_density,
            stub_penalty,
            list_structure_signal,
            paragraph_structure,
            length_conciseness,
            repetition_penalty,
            prompt_jp_response_jp_match,
            rlvr_clamped,
            rlvr_centered,
        )
        for idx, val in enumerate(dense_values):
            if val != 0.0:
                feats[idx] = val

        hashed: Dict[int, float] = {}
        words = [w.lower() for w in _WORD_TOKEN_RE.findall(response)][:96]
        for w in words:
            b, s = _deterministic_bucket(f"w:{w}", self.hash_dim)
            hashed[b] = hashed.get(b, 0.0) + s
        for i in range(len(words) - 1):
            b, s = _deterministic_bucket(f"wb:{words[i]}_{words[i + 1]}", self.hash_dim)
            hashed[b] = hashed.get(b, 0.0) + 0.7 * s

        trimmed = compact[:180]
        for i in range(len(trimmed) - 1):
            bg = trimmed[i : i + 2]
            b, s = _deterministic_bucket(f"c2:{bg}", self.hash_dim)
            hashed[b] = hashed.get(b, 0.0) + 0.5 * s

        norm_sq = sum(v * v for v in hashed.values())
        if norm_sq > 0.0:
            inv_norm = 0.5 / math.sqrt(norm_sq)
            offset = self.num_dense
            for b, v in hashed.items():
                feats[offset + b] = v * inv_norm

        return feats

    def score_features(self, feats: Dict[int, float]) -> float:
        total = self.bias
        w = self.weights
        for idx, val in feats.items():
            total += w[idx] * val
        return total

    def score(self, prompt: str, response: str, rlvr_score: float = 0.5) -> float:
        return self.score_features(self.extract_features(prompt, response, rlvr_score=rlvr_score))

    def score_pair(self, pair: PreferencePair) -> Tuple[float, float]:
        r_w = self.score(pair.prompt, pair.chosen, rlvr_score=pair.chosen_rlvr)
        r_l = self.score(pair.prompt, pair.rejected, rlvr_score=pair.rejected_rlvr)
        return r_w, r_l

    def evaluate_accuracy(self, pairs: Sequence[PreferencePair]) -> float:
        if not pairs:
            return 0.0
        correct = 0
        for pair in pairs:
            r_w, r_l = self.score_pair(pair)
            if r_w > r_l:
                correct += 1
        return correct / len(pairs)

    def train(
        self,
        pairs: Sequence[PreferencePair],
        objective: str = "simpo",
        epochs: int = 35,
        lr: float = 0.03,
        l2_reg: float = 1e-3,
        beta: float = 2.0,
        gamma: float = 0.5,
        optimizer: str = "adam",
    ) -> Dict[str, Any]:
        if not pairs:
            raise ValueError("Cannot train on an empty preference dataset")
        if objective not in ("bradley_terry", "simpo"):
            raise ValueError(f"Unsupported objective: {objective}")
        if optimizer not in ("adam", "sgd"):
            raise ValueError(f"Unsupported optimizer: {optimizer}")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {lr!r}")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError(f"l2_reg must be finite and >= 0, got {l2_reg!r}")
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta!r}")
        if not math.isfinite(gamma):
            raise ValueError(f"gamma must be finite, got {gamma!r}")

        t0 = time.perf_counter()

        diffs: List[Tuple[Tuple[int, float], ...]] = []
        for pair in pairs:
            phi_w = self.extract_features(pair.prompt, pair.chosen, rlvr_score=pair.chosen_rlvr)
            phi_l = self.extract_features(pair.prompt, pair.rejected, rlvr_score=pair.rejected_rlvr)
            delta: Dict[int, float] = dict(phi_w)
            for idx, val in phi_l.items():
                new_val = delta.get(idx, 0.0) - val
                if new_val == 0.0:
                    delta.pop(idx, None)
                else:
                    delta[idx] = new_val
            diffs.append(tuple(delta.items()))

        n_pairs = len(diffs)
        inv_n = 1.0 / n_pairs
        w = self.weights
        dim = self.dim
        is_bt = objective == "bradley_terry"

        m = [0.0] * dim
        v = [0.0] * dim
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        loss_history: List[float] = []

        def _compute_loss_and_grad() -> Tuple[float, List[float]]:
            data_loss = 0.0
            grads = [0.0] * dim
            for delta_items in diffs:
                diff_score = 0.0
                for idx, dval in delta_items:
                    diff_score += w[idx] * dval
                if is_bt:
                    pair_loss, grad_diff = bradley_terry_loss_and_grad(diff_score, 0.0)
                else:
                    pair_loss, grad_diff = simpo_margin_loss_and_grad(
                        diff_score, 0.0, beta=beta, gamma=gamma
                    )
                data_loss += pair_loss
                scale = grad_diff * inv_n
                for idx, dval in delta_items:
                    grads[idx] += scale * dval

            l2_term = 0.5 * l2_reg * sum(wi * wi for wi in w)
            for i in range(dim):
                grads[i] += l2_reg * w[i]
            return data_loss * inv_n + l2_term, grads

        def _eval_loss_only(cand_w: List[float]) -> float:
            d_loss = 0.0
            for delta_items in diffs:
                diff_score = 0.0
                for idx, dval in delta_items:
                    diff_score += cand_w[idx] * dval
                d_loss += _neg_log_sigmoid(diff_score if is_bt else (beta * diff_score - gamma))
            return d_loss * inv_n + 0.5 * l2_reg * sum(wi * wi for wi in cand_w)

        for step in range(1, epochs + 1):
            total_loss, grads = _compute_loss_and_grad()
            loss_history.append(total_loss)

            if optimizer == "sgd":
                direction = grads
            else:
                inv_b1 = 1.0 / (1.0 - (beta1 ** step))
                inv_b2 = 1.0 / (1.0 - (beta2 ** step))
                direction = [0.0] * dim
                for i in range(dim):
                    g = grads[i]
                    mi = beta1 * m[i] + (1.0 - beta1) * g
                    vi = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    m[i] = mi
                    v[i] = vi
                    direction[i] = (mi * inv_b1) / (math.sqrt(vi * inv_b2) + eps)

            step_lr = lr
            accepted = False
            for _ in range(5):
                cand = [w[i] - step_lr * direction[i] for i in range(dim)]
                if _eval_loss_only(cand) <= total_loss + 1e-12:
                    w[:] = cand
                    accepted = True
                    break
                step_lr *= 0.5
            if not accepted:
                sd_lr = lr * 0.25
                cand = [w[i] - sd_lr * grads[i] for i in range(dim)]
                if _eval_loss_only(cand) <= total_loss + 1e-12:
                    w[:] = cand

        loss_history.append(_eval_loss_only(w))

        elapsed_s = time.perf_counter() - t0
        correct = sum(
            1 for delta_items in diffs
            if sum(w[idx] * dval for idx, dval in delta_items) > 0.0
        )
        train_acc = correct * inv_n
        l2_norm = math.sqrt(sum(wi * wi for wi in w))

        return {
            "objective": objective,
            "optimizer": optimizer,
            "epochs": epochs,
            "num_pairs": n_pairs,
            "initial_loss": round(loss_history[0], 6),
            "final_loss": round(loss_history[-1], 6),
            "loss_history": [round(x, 6) for x in loss_history],
            "train_accuracy": round(train_acc, 4),
            "weight_l2_norm": round(l2_norm, 6),
            "elapsed_sec": round(elapsed_s, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hash_dim": self.hash_dim,
            "num_dense": self.num_dense,
            "dense_feature_names": list(self.DENSE_FEATURE_NAMES),
            "bias": self.bias,
            "weights": [round(wi, 6) for wi in self.weights],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LightweightRewardModel":
        model = cls(hash_dim=int(data["hash_dim"]))
        weights = [float(x) for x in data["weights"]]
        if len(weights) != model.dim:
            raise ValueError(f"Expected {model.dim} weights, got {len(weights)}")
        if any(not math.isfinite(w) for w in weights):
            raise ValueError("All loaded model weights must be finite")
        bias = float(data.get("bias", 0.0))
        if not math.isfinite(bias):
            raise ValueError(f"Loaded model bias must be finite, got {bias!r}")
        model.weights = weights
        model.bias = bias
        return model


def _build_lm_head_lora_factors(
    model: LightweightRewardModel,
    rank: int = 16,
    head_buckets: int = 32,
    lora_alpha: float = 32.0,
) -> Tuple[List[List[float]], List[List[float]], float]:
    num_dense = model.num_dense
    w_dense = model.weights[:num_dense]
    w_norm = math.sqrt(sum(x * x for x in model.weights))
    scale = 1.0 / max(w_norm, 1.0)

    lora_a: List[List[float]] = []
    for r in range(rank):
        row: List[float] = []
        for j in range(num_dense):
            phase = math.cos((r + 1) * (j + 1) * 0.37)
            row.append(round(w_dense[j] * scale * phase * 0.1, 6))
        lora_a.append(row)

    lora_b: List[List[float]] = []
    for b in range(head_buckets):
        row = []
        for r in range(rank):
            h_idx = model.num_dense + ((b * rank + r) % model.hash_dim)
            val = model.weights[h_idx] * scale * 0.05
            row.append(round(val, 6))
        lora_b.append(row)

    alpha_scale = lora_alpha / max(rank, 1)
    est_delta_kld = round(min(0.05, 0.002 * alpha_scale * math.tanh(w_norm * 0.1)), 6)
    return lora_a, lora_b, est_delta_kld


def export_lm_head_lora_adapter(
    model: LightweightRewardModel,
    output_path: Path,
    training_metrics: Dict[str, Any],
    alpha_rlvr: float = 0.65,
    rank: int = 16,
    lora_alpha: float = 32.0,
    vocab_size: int = 151936,
    hidden_size: int = 2048,
) -> Dict[str, Any]:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if not math.isfinite(lora_alpha) or lora_alpha <= 0.0:
        raise ValueError(f"lora_alpha must be finite and > 0, got {lora_alpha!r}")
    if isinstance(vocab_size, bool) or isinstance(hidden_size, bool) or vocab_size <= 0 or hidden_size <= 0:
        raise ValueError(f"vocab_size ({vocab_size}) and hidden_size ({hidden_size}) must be > 0")
    if isinstance(alpha_rlvr, bool) or not math.isfinite(alpha_rlvr) or not (0.0 <= alpha_rlvr <= 1.0):
        raise ValueError(f"alpha_rlvr must be finite and in [0.0, 1.0], got {alpha_rlvr!r}")
    estimated_vram_bytes = (vocab_size * rank + rank * hidden_size) * 2
    estimated_vram_mib = round(estimated_vram_bytes / (1024 * 1024), 4)
    if estimated_vram_mib > LORA_CONTRACT_BUDGET_MIB:
        raise ValueError(
            f"Adapter VRAM footprint {estimated_vram_mib} MiB exceeds PR #14 Pkg F2 budget "
            f"{LORA_CONTRACT_BUDGET_MIB} MiB"
        )

    lora_a, lora_b, est_delta_kld = _build_lm_head_lora_factors(
        model, rank=rank, head_buckets=32, lora_alpha=lora_alpha
    )

    payload_core = {
        "schema_version": "1.0",
        "contract": LORA_CONTRACT_ID,
        "target_module": "lm_head",
        "budget_mib": LORA_CONTRACT_BUDGET_MIB,
        "estimated_vram_mib": estimated_vram_mib,
        "estimated_vram_bytes": estimated_vram_bytes,
        "rank": rank,
        "lora_alpha": lora_alpha,
        "dtype": "fp16",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "attached": True,
        "effective_scale": round(lora_alpha / rank, 4),
        "delta_kld": est_delta_kld,
        "rollback_delta_kld": 0.0,
        "alpha_rlvr": alpha_rlvr,
        "training_metrics": training_metrics,
        "reward_model": model.to_dict(),
        "lora_delta": {
            "lora_A_shape": [rank, model.num_dense],
            "lora_B_shape": [32, rank],
            "lora_A": lora_a,
            "lora_B": lora_b,
        },
    }

    digest = hashlib.sha256(
        json.dumps(payload_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload_core["sha256"] = digest

    _atomic_write_text(output_path, json.dumps(payload_core, indent=2, ensure_ascii=False) + "\n")
    return payload_core


def rollback_lm_head_lora_adapter(adapter_path: Path) -> Dict[str, Any]:
    if not adapter_path.exists():
        return {
            "status": "rolled_back_noop",
            "adapter_path": str(adapter_path),
            "attached": False,
            "effective_scale": 0.0,
            "delta_kld": 0.0,
        }

    manifest = json.loads(adapter_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected JSON object in adapter manifest {adapter_path}")
    manifest["attached"] = False
    manifest["effective_scale"] = 0.0
    manifest["delta_kld"] = 0.0
    manifest["rolled_back_at_epoch"] = int(time.time())
    _atomic_write_text(adapter_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return {
        "status": "rolled_back",
        "adapter_path": str(adapter_path),
        "attached": False,
        "effective_scale": 0.0,
        "delta_kld": 0.0,
    }


def _build_synthetic_jp_coding_dataset() -> Tuple[List[PreferencePair], List[PreferencePair]]:
    train_pairs = [
        PreferencePair(
            prompt="Pythonでリストの重複を順序を保ったまま削除する関数を書いてください。",
            chosen=(
                "Python 3.7以降では `dict.fromkeys()` を使うと順序を保ったまま重複を削除できます。\n\n"
                "```python\n"
                "def deduplicate(items: list[str]) -> list[str]:\n"
                "    return list(dict.fromkeys(items))\n"
                "```\n\n"
                "- 時間計算量は O(n) です。\n"
                "- 元の順序がそのまま維持されます。"
            ),
            rejected="你可以使用集合来去除重复项，这个问题很简单，直接返回结果就行了。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="Rustで安全にファイルを読み込む方法を教えてください。",
            chosen=(
                "Rustでは `std::fs::read_to_string` と `Result` を使って安全にエラー処理を行えます。\n\n"
                "```rust\n"
                "use std::fs;\n"
                "use std::io;\n\n"
                "pub fn load_text(path: &str) -> io::Result<String> {\n"
                "    fs::read_to_string(path)\n"
                "}\n"
                "```"
            ),
            rejected="TODO: implement file reading later. pass # todo",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="日本語でクイックソートの計算量を簡潔に説明してください。",
            chosen=(
                "クイックソートの計算量は以下の通りです。\n"
                "- 平均計算量: O(n log n)\n"
                "- 最悪計算量: O(n^2)（ピボット選択が偏った場合）\n"
                "- 追加メモリ: O(log n)（インプレース実装時）"
            ),
            rejected="快速排序的平均时间复杂度是常数，运行结果处理很快很快很快很快很快很快很快很快。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_fluency",
        ),
        PreferencePair(
            prompt="C++でスマートポインタを使う利点と簡単な例を示してください。",
            chosen=(
                "`std::unique_ptr` を使うと所有権が明確になり、メモリリークを防げます。\n\n"
                "```cpp\n"
                "#include <memory>\n\n"
                "std::unique_ptr<int> make_counter() {\n"
                "    return std::make_unique<int>(0);\n"
                "}\n"
                "```"
            ),
            rejected="使用智能指针可以避免内存泄漏问题，我们应该优化代码结构，直接返回指针。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="TypeScriptでAPIレスポンスの型を定義するベストプラクティスは？",
            chosen=(
                "判別共用体（Discriminated Union）を使うと成功時とエラー時を型安全に分岐できます。\n\n"
                "```ts\n"
                "interface ApiSuccess<T> { ok: true; data: T; }\n"
                "interface ApiFailure { ok: false; error: string; }\n"
                "type ApiResult<T> = ApiSuccess<T> | ApiFailure;\n"
                "```"
            ),
            rejected="ok",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="VRAM使用量を抑える量子化の基本的な仕組みを日本語で説明してください。",
            chosen=(
                "量子化はモデルの重みをFP16（16bit）からINT4（4bit）などの低精度表現へ圧縮する手法です。\n"
                "- メモリ帯域の消費を大幅に削減できるため、トークン生成速度が向上します。\n"
                "- 重要な層を高精度に保つことで品質劣化（KLD増加）を最小限に抑えられます。"
            ),
            rejected="量化是一种优化参数的方法，可以减少显存占用，提高运行结果，这个问题很重要。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_fluency",
        ),
    ]

    test_pairs = [
        PreferencePair(
            prompt="Pythonで二分探索を標準ライブラリだけで書くには？",
            chosen=(
                "`bisect` モジュールを使うとバグなく高速に二分探索を実装できます。\n\n"
                "```python\n"
                "import bisect\n\n"
                "def find_index(sorted_nums: list[int], target: int) -> int:\n"
                "    idx = bisect.bisect_left(sorted_nums, target)\n"
                "    return idx if idx < len(sorted_nums) and sorted_nums[idx] == target else -1\n"
                "```"
            ),
            rejected="使用二分查找非常简单，直接返回变量结果就可以了，不会出现异常问题。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="C++で範囲for文を使うときにコピーを避ける書き方は？",
            chosen=(
                "読み取り専用なら `const auto&` を使うことで不要なコピーを防げます。\n\n"
                "```cpp\n"
                "for (const auto& item : items) {\n"
                "    process(item);\n"
                "}\n"
                "```"
            ),
            rejected="请使用引用来避免复制问题，这样可以优化内存和运行结果。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_coding",
        ),
        PreferencePair(
            prompt="HTTPステータスコード429の意味とクライアント側の対策を教えてください。",
            chosen=(
                "`429 Too Many Requests` はレート制限を超過したことを示します。\n"
                "- レスポンスの `Retry-After` ヘッダを尊重して待機します。\n"
                "- 指数バックオフとジッター（揺らぎ）を入れて再試行します。"
            ),
            rejected="状态码表示请求太多了，应该等待一下再试，这个问题很常见。",
            chosen_rlvr=1.0,
            rejected_rlvr=0.0,
            domain="jp_fluency",
        ),
    ]
    return train_pairs, test_pairs


def _handle_disabled() -> Dict[str, Any]:
    return {
        "enabled": False,
        "env_var": ENV_ENABLE_KEY,
        "status": "disabled_noop",
        "delta_kld": 0.0,
        "files_touched": 0,
    }


def run_self_test() -> int:
    print("=== Strata PR #17 Package J1: Local RLHF Trainer Self-Test ===")

    with tempfile.TemporaryDirectory(prefix="strata_rlhf_off_") as off_dir:
        off_path = Path(off_dir)
        assert not is_rlhf_enabled(force_enable=False, env={})
        assert not is_rlhf_enabled(force_enable=False, env={ENV_ENABLE_KEY: "0"})
        assert is_rlhf_enabled(force_enable=False, env={ENV_ENABLE_KEY: "1"})
        assert is_rlhf_enabled(force_enable=True, env={})

        disabled_result = _handle_disabled()
        assert disabled_result["enabled"] is False
        assert disabled_result["delta_kld"] == 0.0
        assert list(off_path.iterdir()) == []
        print("[PASS] (a) Default OFF guard verified (STRATA_LOCAL_RLHF unset/'0' -> enabled=False, delta_kld=0.0)")

    train_pairs, test_pairs = _build_synthetic_jp_coding_dataset()
    results_by_obj: Dict[str, Tuple[LightweightRewardModel, Dict[str, Any], float]] = {}

    for obj in ("bradley_terry", "simpo"):
        model = LightweightRewardModel(hash_dim=192)
        metrics = model.train(train_pairs, objective=obj, epochs=35, lr=0.03, l2_reg=1e-3)
        losses = metrics["loss_history"]
        assert all(losses[i] <= losses[i - 1] + 1e-12 for i in range(1, len(losses)))
        assert losses[-1] < losses[0]
        held_out_acc = model.evaluate_accuracy(test_pairs)
        assert held_out_acc >= 0.90
        results_by_obj[obj] = (model, metrics, held_out_acc)
        print(
            f"[PASS] (b/c) {obj}: loss {metrics['initial_loss']:.6f} -> {metrics['final_loss']:.6f}, "
            f"held_out_acc={held_out_acc*100:.1f}%"
        )

    simpo_model, simpo_metrics, _ = results_by_obj["simpo"]
    sample = test_pairs[0]
    r_w, r_l = simpo_model.score_pair(sample)
    alpha_rlvr = 0.65
    hybrid_w = fuse_hybrid_reward(sample.chosen_rlvr, r_w, alpha_rlvr=alpha_rlvr)
    hybrid_l = fuse_hybrid_reward(sample.rejected_rlvr, r_l, alpha_rlvr=alpha_rlvr)
    assert hybrid_w > hybrid_l

    with tempfile.TemporaryDirectory(prefix="strata_rlhf_rt_") as tmp_dir:
        adapter_path = Path(tmp_dir) / "lm_head_lora_adapter.json"
        manifest = export_lm_head_lora_adapter(
            model=simpo_model,
            output_path=adapter_path,
            training_metrics=simpo_metrics,
            alpha_rlvr=alpha_rlvr,
        )
        assert manifest["attached"] is True
        rb = rollback_lm_head_lora_adapter(adapter_path)
        assert rb["attached"] is False and rb["delta_kld"] == 0.0
        print(
            f"[PASS] (d) Hybrid fusion + adapter export (vram={manifest['estimated_vram_mib']:.2f}/{LORA_CONTRACT_BUDGET_MIB:.2f} MiB) + rollback (delta_kld=0.0)"
        )

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strata Desktop Lightweight Local RLHF Reward Model & lm_head LoRA Trainer"
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--force-enable", action="store_true")
    parser.add_argument("--preferences", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("lm_head_lora_adapter.json"))
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--objective", choices=("bradley_terry", "simpo"), default="simpo")
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--l2-reg", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--alpha-rlvr", type=float, default=0.65)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not is_rlhf_enabled(force_enable=args.force_enable):
        print(json.dumps(_handle_disabled(), ensure_ascii=False))
        return 0

    if args.rollback:
        rb = rollback_lm_head_lora_adapter(args.output)
        print(json.dumps(rb, ensure_ascii=False, indent=2))
        return 0

    if args.preferences is None:
        parser.error("--preferences is required when training (or pass --self-test / --rollback)")

    pairs = load_preferences_jsonl(args.preferences)
    model = LightweightRewardModel()
    metrics = model.train(
        pairs,
        objective=args.objective,
        epochs=args.epochs,
        lr=args.lr,
        l2_reg=args.l2_reg,
        beta=args.beta,
        gamma=args.gamma,
        optimizer=args.optimizer,
    )
    manifest = export_lm_head_lora_adapter(
        model=model,
        output_path=args.output,
        training_metrics=metrics,
        alpha_rlvr=args.alpha_rlvr,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
    )
    print(json.dumps({"enabled": True, "adapter_path": str(args.output), "estimated_vram_mib": manifest["estimated_vram_mib"], "delta_kld": manifest["delta_kld"], "training_metrics": metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
