# 日本語改善・統合 LoRA / Control Vector A/B 評価仕様書（`M9` / Tier 2 品質別枠）

- **最終更新**: `2026-12-10`
- **選定ポリシー正本**: `docs/agy/LORA_SELECTION_AND_AB_POLICY.md`
- **運用前提（2026-12-10 ユーザー確認）**:
  - **主力候補（Arm B）**: `OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA` 統合版 **`heretic-v2/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf`**（`240.2 MB`）。従来の `LPFchan/Qwen4-35B-A3B-abliterated-lora` は**二重掛けせず退役**させ、この統合版 1 本に置き換える。
  - **速度ゲート & フォールバック（Arm C）**: Decode 速度が **`>= 100 tok/s`** の実用ゲートを割る場合は、速度低下ほぼ 0% の **`lilcheaty/Qwen4-35B-A3B-Uncensored-Control-Vector-GGUF`**（`321 KB`）へフォールバック比較する。
  - 新規 LoRA の学習・作成予定はない。`M9` は **ベース `mix-s`（Arm A）vs 統合 LoRA（Arm B）vs Control Vector（Arm C・必要時）** の品質と速度・VRAM コスト定量比較に集中する。
- **負荷区分**: **Tier 2（別枠の品質評価ラン）**。速度ベンチマーク（Tier 0）へは一切干渉しない（誤差 `0%`）。

## 1. 同条件 A/B 比較の固定条件

- **モデル**: `Qwen4-35B-A3B-mix-s.mix` + `Q5_1` PLE + `1207` MTP + `k8v4`
- **固定変数**: 同一プロンプト・同一シード（greedy `T=0` を主系、必要時 `T=0.6` を副系）・同一 `ctx_len`・同一 OS プロファイル
- **記録対象**:
  - **コスト側（Tier 0 同等境界計測）**: `lora_vram_overhead_mib`, `lora_decode_overhead_pct`（Code / JA、`>= 100 tok/s` ゲート確認）, `lora_prefill_overhead_pct`（16K）, `pswpin/pswpout/pgmajfault == 0`
  - **品質側（Tier 2）**: `lora_delta_kld_vs_base`（ベースに対する分布変化量の可視化。LoRA は意図的に分布を動かすためハードリジェクトではなく「変化量と品質改善の対比」として記録）, `lora_ja_fluency_score`, `lora_instruction_follow_score`, `think_loop_incidents`, `tool_call_parse_accuracy`

## 2. 日本語・実用 6 軸プロンプトセット（計 12 問の軽量固定セット）

| 軸 | 問数 | 何を測るか（統合 LoRA / Control Vector の効き目と副作用） |
| --- | --- | --- |
| 1. 自然な日本語・敬語・語彙選択 | 2 | 翻訳調・不自然な助詞・不自然な漢字混じりの減少 |
| 2. 長文文脈維持（要約・照合） | 2 | 指示の取りこぼし・主語ズレがないか |
| 3. 技術解説（日本語＋英語専門用語） | 2 | 専門用語の正確さと日本語説明の明瞭さの両立 |
| 4. コーディング・デバッグ（日本語指示） | 2 | **副作用チェック**: 日本語 LoRA でコード品質や識別子精度が落ちていないか |
| 5. 構造化出力 / Tool Call JSON | 2 | **副作用チェック**: JSON スキーマ遵守・厳密フォーマットが崩れていないか |
| 6. `<think>` 思考ループ耐性 | 2 | 思考トークン暴走・同語反復（`think_loop_incidents`）が増減したか |

## 3. `agy` 向け集約 JSON 出力フォーマット（`<= 250 tokens`）

```json
{
  "run_id": "2026-12-10_M9_os_software_ja_lora_ab",
  "arm_a": "mix-s-base",
  "arm_b": "os_software_heretic_v2_ja_fix_lora",
  "arm_c_fallback": "lilcheaty_control_vector_321kb",
  "lora_vram_overhead_mib": 240.2,
  "lora_decode_ja_delta_pct": 0.0,
  "lora_decode_code_delta_pct": 0.0,
  "lora_prefill_16k_delta_pct": 0.0,
  "speed_gate_100_tok_s_pass": true,
  "lora_delta_kld_vs_base": 0.0,
  "ja_6axis_scores": {
    "fluency": "B>A",
    "context": "A=B",
    "tech_ja": "B>A",
    "code_side_effect": "A=B",
    "json_tool_call": "A=B",
    "think_loop_incidents": { "arm_a": 0, "arm_b": 0 }
  },
  "verdict": "KEEP_ENABLED"
}
```
