# Next Action

[AGENTS.md](../AGENTS.md) が不変条件、このページが唯一の現行キュー。NOW を進める（WAIT は解除条件を待つ）。BOARD は実機専用、記録と履歴は再投入しない。

## Next Action Queue

| 状態 | ID | 作業 | 完了条件 | 根拠・入口 |
| --- | --- | --- | --- | --- |
| NOW | MEMORY | R25でKFD/CUDA/pin/relay tableの工程別実所有者レシートと配置予算比較を実装済み。未計上のCPU resident重み・RAM fallback実所有者の寿命を接続し、過剰予約と重複を取り除く。 | relay GTTや借用ownerを重ねず、実確保/退役・容量と予測を照合。既存合法配置を維持し暗黙のSSD/swapなし。実機のG10照合はBOARD-AB。 | [R25実装・残件](research/RX7800XT_RTX3060_ENGINE_ARCH_R25_2027_01_01.md) |
| NEXT | ROUND-YIELD | R25で実Tree32 fanout 4/2の適応経路（既定OFF、M32固定）とOFF/ON実round記録を配線済み。異なる物理verify幅で本当に省ける演算・転送を切り分ける。 | M32のfanout変更をverify幅削減と混同しない。短文/長い思考の同条件、確定tok/s・ms/round・品質で判断。 | [R25](research/RX7800XT_RTX3060_ENGINE_ARCH_R25_2027_01_01.md) |
| NEXT | DAY0 | 未知のGGUFをテンソルの役割・物理形式と実行能力で既存高速演算に結び、足りない演算だけ追加する。 | 認識、実行可能、初回正答、実測高速を分ける。既存形式と新規形式の小型fixtureで経路と結果を検証。 | [既存の共通化設計](superpowers/specs/2026-12-31-generic-local-intake.md) |
| BOARD | BOARD-AB | W7/W5の実機一致、統合配置OFF/ON、4E/4F相当の長文生成を別々のA/Bで確認する。R22/R23のFFN・Attention・LM・DFlash実行レシートとR24のV1 signed-zero対照、G11/G13/G14・cold/SWA候補とR25のowner phases・Tree32 yield・2D tap候補を個別に照合。 | 同じ出力終端・物理GPU・モデルで精度、メモリ、転送、確定tok/sを記録。品質ゲート通過前に既定ONにしない。 | [短い実機検証ループ](../tools/rx7800xt_fast_board_loop.py) |

## Current Records

| 状態 | ID | 実装・観測済み | 制約・再開条件 | 根拠 |
| --- | --- | --- | --- | --- |
| HOST | R20-CORE | MoE加算順序とルーター集約を修正。MoE 1082/1082、W7 42/42、対象HIPコンパイル済み。 | 実機の一致・速度は未確認。修正をやり直さずBOARD-ABへ。 | [R20](research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md) |
| HOST | R20-MIX | FFN＋LMの共同配置は実装済み。81条件で総当たりと一致し、9条件で推定コスト改善。 | 新しい順位付けは既定OFF。2GPU実測ではない。 | [実装・検証範囲](research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md) |
| HOST | R20-DAY0 | GGUFの架空の上限撤廃、実構造判定、uint64 seed・GPU識別・デコードラウンド計測を反映。 | 未知モデルの推論成功を示すものではない。Nano 95Bの重み取得・実機計測は不要な再試行をしない。 | [R20の検証記録](research/RX7800XT_RTX3060_COMMON_R20_ARCHITECTURE_2027_01_01.md) |
| HOST | R21-ENGINE | 137件の推論エンジン改善（KFD・CUDA・共通量子化・Nano・投機生成・Inkling CPU・混合配置）。 | GPU速度は未確認、新規GPU高速化は既定OFF。実機で各候補を比較し、品質・実測性能で採否判断する。EXEC-PLANの完了とは別。 | [R21実装と検証範囲](research/RX7800XT_RTX3060_ENGINE_R21_2027_01_01.md) |
| HOST | R22-EXEC | FFN の所有者・物理スライス・活性化需要と KFD 行投影 ABI を実行経路に結合。AVX2 リレー転置も配線。 | 実機での出力一致・速度は未確認。CPUの数値/バイト一致、M1完了レシートの配線のみ。 | [R22](research/RX7800XT_RTX3060_EXECUTION_PLAN_R22_2027_01_01.md) |
| HOST | EXEC-PLAN | R23: 132件の実装（KFD/CUDA投影の物理計画、CUDA LM/DFlash、KV所有権、共通量子化、CPU推論、配置・投機データ流）。 | EXEC-PLANのホスト配線は完了、GPUの一致と速度はBOARD-ABで確認。MEMORYで実容量・寿命の共同計画へ。 | [R23](research/RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md) |
| HOST | REVIEW | R24の146独立改善（グラフ・役割量子化・KV・2GPU・native・比較・API）。D1/Q1/P1/G2〜G4/B1/B2等のhost実装。 | V1は診断fixtureのみ、GPU数値/速度はBOARD-AB。G10の残件はMEMORY、非greedy sampler・新規GPU混在roleは未実装。 | [R24](research/RX7800XT_RTX3060_ENGINE_REVIEW_R24_2027_01_01.md) |
| HOST | R25-ENGINE | 129機構の共通推論基盤改善。G10 relay実owner、Tree32 fanout、CoW/履歴、DAY0物理形式、CPU/GPU演算、長文serving。 | GPU速度/数値・実容量未測定。KFD/CUDA予算レシートをBOARD-ABで照合。非greedy native APIと混在role GPU残件は未解決。 | [R25](research/RX7800XT_RTX3060_ENGINE_ARCH_R25_2027_01_01.md) |
| MEASURED | SWIFT-4EF | Swift HIP＋CUDAの長文4E/4Fは17.83/17.30 ms/round、確定3.24/2.19 tok/round、181.72/126.49 tok/s。 | 終端条件が異なり直接の回帰証明ではない。NanoやネイティブKFDの速度に一般化しない。 | [実測台帳](RX7800XT_MEASURED_LEDGER.md) |

## References

- [更新手順：IDで閉じる・根拠を残す・再投入の条件](../.agents/skills/log-result/SKILL.md)
- [共通方針と品質ゲート](../AGENTS.md)
- [実験手順・採用条件](ARCHITECTURE_EXPERIMENT_PROTOCOL.md)
- [不採用の実験と再試行の条件](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md)
- [KFD単体](KFD_RX7800XT.md)
- [KFD＋CUDA リレー](KFD_2GPU_RELAY.md)
- <a id="pre-flight-verification-commands-linux-strata"></a>[Swiftビルド・実行手順](NEXT_ACTION_ARCHIVE_2027_01_01.md#pre-flight-verification-commands-linux-strata)
- [Desktop応答待ちの既存設計](superpowers/specs/2026-12-31-desktop-response-latency.md)
- <a id="history"></a>[旧ランブック全文：履歴・未選択の候補・手順。現行キューではない](NEXT_ACTION_ARCHIVE_2027_01_01.md)
