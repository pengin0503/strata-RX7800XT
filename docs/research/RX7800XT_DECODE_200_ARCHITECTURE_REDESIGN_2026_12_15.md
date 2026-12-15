# RX 7800 XT Decode 200 tok/s — アーキテクチャ刷新方針

- 日付: 2026-12-15
- 状態: 方針・設計仮説。実装・新規実機測定ではない。
- 対象: Ubuntu / ROCm 10.2 / gfx1101 / Ryzen 7 9700X / 32 GiB RAM / 単一 RX 7800 XT 16 GiB。
- 目的: Qwen4-35B-A3B Swift を最初の実証対象に、モデル・量子化名に依存しない推論基盤を設計し直す。200 tok/s は単一要求の確定出力速度の開発目標であり、達成保証・実測値ではない。

## 1. 開発思想

既存設計を守ること自体を目標にしない。局所的な改善が繰り返し数%にとどまる場合、個々の実装でなく演算分割、依存関係、データ表現、メモリ所有権、実行方式という前提を疑う。必要なら破壊的変更、旧経路の置換、全面的な書き直しを行う。破壊は目的でなく、不要な仕事を消すための手段である。

既存の優れた実装は再利用する。互換性維持のためだけに重複した経路を増設しない。共通経路まで無効化する必要はない。gfx1101 を最優先し、CUDA 専用最適化・Windows 対応は本件の対象外。品質、正しさ、安定性、意図しない SSD spill ゼロ、再現可能な測定と Git rollback は維持する。新しい管理機構や候補数の増加自体を成果としない。

## 2. 根拠と現状

出典: [Swift 12/13 実機プロファイル](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md#0-最新の-rocprofv3-ボトルネック内訳ee5cd1799-decode-29-rounds)、[測定台帳](../RX7800XT_MEASURED_LEDGER.md)、[NEXT_ACTION](../NEXT_ACTION.md)。

測定基準は ee5cd1799、Swift GSQ-RCO IQ3_XXS 14.47 GiB、PLE Q8_0 direct、MTP Q4 expert、spec3、Linux display cap 15360 MiB、定格 auto。IQ4 本体の速度を測った値ではない。

| ワークロード | Decode tok/s |
|---|---:|
| 短文日本語（95K draft vocab） | 113.13 |
| コード（95K draft vocab） | 154.77 |
| コード（別の64K draft vocab） | 156.20 |
| 32K needle 後 | 150.97 |

短文の報告ラウンド時間は約14.24 ms。95K と64Kの結果を同一条件の改善として扱わない。最新コードの性能は再測定が必要。

| カーネル群 | GPU 時間 / round |
|---|---:|
| HC BF16 up/down | 2.129 ms（約680 MB/round と報告） |
| 密行列 MMVQ | 2.016 ms（206 dispatch/round） |
| Routed MoE expert | 1.756 ms |
| Router/QSA 射影 | 1.146 ms |
| Target lm_head | 0.914 ms |
| GDN | 0.770 ms |
| MTP lm_head | 0.664 ms |
| 同期・commit 周辺 | 0.551 ms |
| MoE routing | 0.246 ms |

カーネル時間は重なり得るため合計は critical path ではない。報告上の bytes は最新の実測 DRAM counter と同一視しない。HC/MMVQ の比重が大きく、router のみを最適化する余地は限定的。MTP 採択差、VRAM 圧迫による常駐率低下、ホスト待ちの影響は新しいトレースで因果を確かめる。過去の設計資料では Swift の decode host stall は 0.04 ms/round とされ、現時点で PCIe/SSD 待ちを主因と断定しない。

## 3. 数値目標

実効 decode = 1000 × 確定出力 token/round ÷ wall-clock ms/round。棄却した draft や複数ユーザー合算は含めない。200 tok/s は 5 ms/確定 token。

| 確定 token/round | 200 tok/s に必要な最大 ms/round |
|---:|---:|
| 1.0 | 5.0 |
| 1.6 | 8.0 |
| 2.0 | 10.0 |
| 2.2 | 11.0 |
| 2.5 | 12.5 |
| 2.8 | 14.0 |
| 3.0 | 15.0 |

14.24 ms を仮の共通時間として逆算すると日本語は約1.61、95Kコードは約2.20 token/round。直接観測の採択数ではない。同じ時間で200に到達するには2.848 token/round が必要。実際の幅、suffix lookup、補正 token を含む確定数の定義はランタイムのカウンターで確認する。

段階目標（未実測）: 通常 decode 150 tok/s、投機 decode 200–250 tok/s を探索する。短文コード、日本語、32K、128K以上は別々に報告。128K以上での200維持は別の挑戦であり、コンテキストに依存する低下を隠さない。624 GB/s の公称帯域と 3B×4.5bit の単純モデルから得る約370 tok/sは、HC/PLE/追加テンソル/KV/転送を無視した参考値で、実機上限の証明ではない。

## 4. 刷新する設計（優先順は暫定、最新測定で更新）

| 優先 | 領域 | 再設計 |
|---|---|---|
| S | HC | Up/Down と後続演算をまとめ、重み・activation の再読出しを削減。Wave32 向けレイアウトと重み保持。選択的 Q8/Q6 は品質検証付きの別実験。 |
| S | MMVQ | 演算を独立した小 GEMV の集合として扱う設計を見直す。複数射影で activation 量子化と読出しを共有し、結果の直接消費、不要な中間バッファと launch の削減を狙う。 |
| S | 投機 decode | 採択長/round と検証時間を同時最適化。既存 MTP 蒸留・語彙改善、動的深度、適応的候補検証、採択済み中間値再利用を検証。ターゲット分布・サンプリング意味論を維持。 |
| A | GPU 実行基盤 | verify→commit→draft のデバイス常駐実行を探る。依存 DAG、graph、バッファ寿命を一体で扱い、ホスト往復と redundant work を消す。常駐 kernel は占有率や同期安全性込みで比較。 |
| A | メモリ基盤 | VRAM/RAM/PLE placement と workspace を統一した予算で決める。転送を隠すだけでなく削減し、expert hit/miss の露出時間を測定。prefill scratch と decode の常駐重みの競合を解消。 |
| A | 長文 | QSA 選択→attention→出力、GDN の rollback/commit、KV cache の hot/cold placement を統合的に検討。32K/128K/256K で token 当たりの仕事量を追跡。 |
| B | 個別 kernel | VGPR/LDS/spill/occupancy と実効帯域を計測し、上記の構造改革後に残る支配コストを詰める。 |

API/tokenizer/startup/prefill の改善には独立した価値があるが、定常 decode 200 の達成として計上しない。既存の実装済み候補、棄却記録、PR の未計測変更を調査して重複を避ける。特定の量子化専用のリライトを共通化と誤称しない。別形式へは operation/shape/layout/capability による dispatch と検証済み fallback を使う。

## 5. 実行と受入

1. 最新 HEAD の同一 Swift artifact、PLE/MTP、語彙、サンプラー、文脈、power、実メモリ配置を固定し、JA/code/32K の paired baseline を採取する。通常 decode と MTP/suffix を分離する（native IQ の spec1 制約を尊重）。
2. 既存 rocprofv3 と [Swift measured campaign](SWIFT_MEASURED_CAMPAIGN_2026_12_14.md) を利用。実際に通る dispatch、critical path、DRAM bytes、PCIe bytes、expert miss、GPU/CPU 待ち、確定数、採択深度、draft/verify/commit 時間、peak VRAM/RAM を記録。帯域・演算は実測校正率との比較を優先する。
3. 最大の露出コストを消す設計案を実装する。既存コードの削除・置換も可。小さな修正の羅列に戻らない。同種の退行やレビュー指摘が反復するなら設計・所有権・不変条件そのものを見直す。
4. [実験プロトコル](../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) に従い、同一条件で原則3回以上交互 A/B、median/range、KLD <= 0.006、needle 3/3、安定性、意図しない spill/swap 0 を確認。厳密変更は parity、量子化など品質変更は追加の held-out 品質評価、投機変更は確定出力/分布と rollback を検証。意図的 PLE I/O と spill を分離する。
5. 優位性が確認できた設計を統合し、不要になった旧実装を撤去する。測定台帳と NEXT_ACTION を更新し、残る critical path を再計測する。性能向上が止まった時は原因と制約を示し、目標値を達成済みとして扱わない。

関連: [次期ロードマップ](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)、[Astra 137案レビュー](SWIFT_ASTRA_137_CANDIDATE_REVIEW_2026_12_14.md)。本資料はこれらの追加候補集ではなく、局所最適化から構造改革へ移行するための優先順位と判定原則を定める。

今回の保存作業は文書のみ。新規 GPU 測定、コード実装、性能向上の実証は行っていない。
