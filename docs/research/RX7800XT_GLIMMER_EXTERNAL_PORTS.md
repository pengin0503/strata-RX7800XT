# Muse Glimmer 1.5 30B 外部実装の移植候補

2026-12-28 調査。基準は Strata `04dee3466`、Linux KFD の RX 7800 XT 単体と RTX 3060 併用。
すべて Strata では未実装の候補または既存処理の別方式で、移植後の性能は未測定。
リンクは調査時の公開ソースに固定した。番号は識別用。採用順は実機のボトルネックで決める。

## 既存設計と優先順位

[設計 A〜D](../superpowers/specs/2026-12-28-glimmer-engine-ports-design.md) を 01〜04 とする。
順に Pyroclast の長文 KV 共有、Valinor と Enigma の会話退避、museglimmer-hip の出力語彙分割、
Citri 等の検証幅選択。詳細と採用条件は設計書を参照。

[実機台帳](../RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) では、単体の 38.4K 入力で
Verify16 の 104.80 ms 中 68.91 ms が全層の QK 正規化と Attention。長文では 01 と 13 を優先する。
混成 2 枚の Q4_K_M では Verify16 が 35.31 ms。通常生成では 12・14、VRAM の制約で
RTX 側に余分に FFN を割り当てる場合は 06 を先に調べる。

## 追加調査 1

| ID | 外部実装 | 上流の処理と移植時の判断材料 |
|---|---|---|
| 05 | [Silex](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_engine.cu#L1267) | Prefill を因果順の 2 組に分け、通信と演算を重ねる。Global Attention は一括。Strata の FFN 分割では既存の 3 ストリーム処理後に残る待ち時間が対象。 |
| 06 | [glimmer-hip](https://github.com/hibobmaster/glimmer-hip/blob/b546da84e72187d105a31ed49755c5b3824d7ea4/src/glimmer_model.cpp#L698) | 入力埋め込みを RAM から検索し必要な行だけ転送。出力語彙分割とは独立。Draft と本体の両方で転送費用を数える。 |
| 07 | [glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/cuda/dflash/screen_head.cu#L5) | Draft 用 1 bit 語彙選別後に候補を再評価。既存の語彙絞り込みに対する追加効果、符号表の VRAM、採用率を比較。 |
| 08 | [mengine](https://github.com/satellitedown/mengine/blob/92e9e1fb94502730114c658696eb7b205941191c/src/kernels/head/speculative_round.cu#L138) | GPU で一致長と次トークンを確定。上流の線形判定を Tree16 に適用するには分岐、停止条件、KV 確定位置の整合が必要。 |
| 09 | [Silex](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_engine.cu#L2039) | 編集・再生成時にターン境界の状態を復元。同じ会話で再計算する入力長と初回応答時間を比較。 |
| 10 | [glimmer-hip](https://github.com/hibobmaster/glimmer-hip/blob/b546da84e72187d105a31ed49755c5b3824d7ea4/src/kv_pool.cpp#L116) | 使用中の会話の大域 KV を VRAM と固定 RAM に分ける。容量重視。全履歴を読む際の PCIe 負荷に注意。 |
| 11 | [glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/src/scheduler/prefill_pack.rs#L67) | 複数入力を 16 行境界でまとめ、端数を別処理。同時リクエスト時の総処理量が対象。 |

[Silex の 2×3090 計測](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/docs/glimmer-allreduce.md#L7) では 32K の処理時間が
従来 20.34 秒、DMA 改善後 18.14 秒、さらに 05 を加えて 15.36 秒。全改善分を 05 単独の効果に含めない。

## 追加調査 2

| ID | 外部実装 | 上流の処理と移植時の判断材料 |
|---|---|---|
| 12 | [ZINC](https://github.com/zolotukhin/zinc/blob/470b2ec48ca500a51db98d49846594c9031f89b2/src/shaders/cuda/glimmer.cu#L606) | 常駐ワークグループが Gate・Up と Down を 1 カーネルで処理。中間結果の一部が揃うと Down を開始。分割後の行数と同期の進行保証が課題。 |
| 13 | [hipEngine](https://github.com/shisa-ai/hipEngine/blob/2fe6083e46e15e35dd7bad8aa762085c16ebe272/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip#L218) | Q の 8 断片をレジスタ 5 と LDS 3 に分配。01 で WMMA 化した際のスピル抑制策。現行の単一 wave への効果は未確認。 |
| 14 | [glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/cuda/gemm/q4tc_qe_persistent.cuh#L4) | sm_86 の常駐 GEMM に cp.async と mbarrier を使用。[16 行用の適用条件](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/cuda/gemm/dispatch.cu#L205) は出力幅依存。Q4TC と Q4_K の配置差に注意。 |
| 15 | [Marlin](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu#L207) | 複数列にまたがるストライプで SM 間の負荷を均等化。14 と独立に端数タイルの待ち時間と部分和の費用を比較。 |
| 16 | [ZINC](https://github.com/zolotukhin/zinc/blob/470b2ec48ca500a51db98d49846594c9031f89b2/src/shaders/cuda/glimmer.cu#L107) | 起動済みのブロックが依存処理の終了を待つ間に後続の重みを先読み。RDNA4 の命令と同期を gfx1101 で再検討する必要がある。 |
| 17 | [hipEngine](https://github.com/shisa-ai/hipEngine/blob/2fe6083e46e15e35dd7bad8aa762085c16ebe272/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_draft_attention.hip#L48) | Draft の非因果 GQA4 を WMMA で計算。採用率と確定トークン毎秒で評価。 |
| 18 | [glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/src/dflash/hidraft.rs#L157) | HiDraft が遠方 23 ページ × 64 と直近 512 を Draft 用に選択。再転送量とホスト RAM 使用量も評価。 |
| 19 | [hipfire](https://github.com/warpfront/hipfire/blob/c1061ff001f24d0fd42f575525bee5adc14256c9/crates/hipfire-generate/src/dense.rs#L3925) | 4 区間ごとに通常生成を測り、確定 1 トークンの時間で投機実行の継続を判断。計測自体の負荷を含める。 |
| 20 | [ninfer-kvmem-actkv](https://github.com/melis2023/ninfer-kvmem-actkv/blob/97c42192e26a6b66770af91dd96a2976ac01e830/kvmem/include/kvmem/lrfu.hpp#L43) | ActKV が参照頻度と新しさで履歴を選別。本体の Attention 対象を省くため回答品質への影響がある。18 と区別して扱う。 |

[ZINC の報告](https://github.com/zolotukhin/zinc/blob/470b2ec48ca500a51db98d49846594c9031f89b2/docs/ROCM_GLIMMER.md#L332) の 1.5 ms 短縮は起動関連施策の合計。
各候補の短縮見込みには転用しない。比較時は同じ重み・入力・分割・生成条件を固定し、
[棄却記録](../RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) と照合する。
