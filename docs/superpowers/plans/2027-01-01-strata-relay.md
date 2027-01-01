# native KFD＋CUDA の FFN リレーと終端 LM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 2GPU で終端の予測に不要な転送と固定メモリを減らし、任意の FFN Graph が作れない場合も安全に直接実行できる条件を定める。

**Architecture:** 既存の終端 LM が選んだ行から、必要な最終層の出力と CUDA のチャンクを逆算する。CUDA の確保は実際の入力契約に合わせる。Graph は準備時に代替可能性を判断する。

**Tech Stack:** C++23、gfx1101 KFD/PM4、CUDA sm_86、pinned RAM

**Spec:** [DeepSeek 向け設計](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)・[R23](../../research/RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md)・[2GPU リレー](../../KFD_2GPU_RELAY.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) と [モデル開放方針](../../../.agents/rules/model-openness.md) に従う。形状・実際の演算・所有者で判定。既存の Swift / Glimmer、65/35 の分割実績、全語彙検証、明示 GPU 配置を維持。高速化は既定 OFF、不適合なら従来経路。モデル名や実測値で起動を制限しない。
- 基準 `28bcb38d2`。以下は `engine/src/kfd_native/` 相対。cpp は `strata_glimmer_kfd.cpp`、RT は `kfd_hetero_2gpu.hpp`、CU は `cuda_ffn_sm86.cu`、KN は `tests/test_kfd_native_cxx23.cpp`。試験・関数・切替名は提案。点数は上記設計の S×F。GPU 性能と出力一致は未検証。
- [G1〜G14](2027-01-01-strata-native.md) のうち G1 は実機前提。T3 と T4 は独立、T1 → T2。共有ファイルは直列に編集。各 ID ごとに KN の反例、最小変更、再実行、差分確認を一つのコミット単位とする。

## Review Focus

- T1　同じ幅で短い終端の後に満杯の終端を実行しても行指定が残らない。
- T2　既存の末尾省略と同時に使っても中央の生きたチャンクを選び、削減量を二重に数えない。
- T2　Verify・KV のみ・全行出力の仕事を終端 1 行の扱いにしない。
- T3　返送の精度とスロットが交互に変わっても未完了の DMA と重ならない。
- T4　Graph 準備の資源不足と実行開始後のエラーを区別する。

## 共通の検証

リポジトリ直下で各 ID の変更前後に KN を実行。前は記載の旧挙動、後は全件成功を確認。CUDA 有効ビルドの実行ファイルでのみ BOARD へ進む。

```bash
cmake --build build-kfd-native --target test_kfd_native_cxx23 -j 4 &&
  build-kfd-native/test_kfd_native_cxx23
python3 tools/ci_hardware_free_all.py --quick --changed-only
```

### T1　終端 WMMA の最終 postnorm と LM ミラーを 1 行に限定　6×6=36

cpp 3954–4018,5318–5340、RT 831–833。[既存カーネル](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip#L3902) は blockIdx.x ごとの独立した行を処理し、4012–4013 で同じ FP16 を両方に書く。分割 LM の PF512、H=6656 では GTT に 6,815,744 B 書き、RTX 用に読むのは 13,312 B。差は 6,802,432 B。これは RX の論理書込量で CUDA H2D は変わらない。最終タイルだけの費用。

- [ ] KN の `terminal_postnorm_row` に `dual_prefill_tail(280,512,512,false)` を通す。物理512、実入力280、`terminal_prefill_lm(512,280,false,true)` の入力は279。現状の最終 postnorm の grid.x は512。続けて512行なら511を選ぶことを検査。
- [ ] RT に `terminal_post_args(PostNormResNextNormBatchedF16HeteroArgs base, int tile, int row)` を追加し、検査済みの引数を optional で返す。元の先頭から `row*H` 要素だけ d_res・d_sub・有効な d_ext_sub・d_norm_f16・有効な d_mirror_f16 を各型幅で進める。null、重み、eps は不変。範囲と加算を検査し、予期しない出力先があれば従来形を選ぶ。
- [ ] cpp の `build_wmma_prefill` で `STRATA_KFD_TERMINAL_POST_ROW=1`、hetero、最終層、最終正規化後の利用者が LM 1 行のみの場合に既存カーネルを grid.x=1 で発行。tap は cpp 3742 で既に採取。全層の KV、Attention、RX の Down、FFN 完了待ち、LM 用 RELEASE_MEM と LM の offset はそのまま。
- [ ] 固定終端は tile−1 を構築時に設定。可変終端は post カーネルに preload がなく `KernargArena::peek_next_host_ptr` で更新可能な場合のみ採用。IB スロット別に元の引数を持ち、先行ジョブ完了後に LM と同じ input_first で両方を更新してから公開。可変更新不能なら最初から旧 grid。KN で 280→512、FP32/FP16、LM 分割有無、hot64、preload、番兵を確認。

### T2　最終 FFN だけ LM 入力行を含む CUDA チャンクを送る　6×5=30

T1 が成立したジョブ限定。RT 320–336,605–609,780–853、CU 4241–4265,4297–4358。従来の末尾省略は全層共通で、満杯なら全く減らない。PF512、バッチ64では最終層の8チャンク中、行511を含む最後の1個だけで T1 の読出し範囲を満たす。H=6656 で H2D は `448×7488=3,354,624` B、FP16 D2H は `448×13312=5,963,776` B 減る試算。RX の入力ミラーと RX 側 FFN は全行のまま。

- [ ] KN の `terminal_ffn_chunk` は既存の末尾試験（1083付近）を拡張。最大幅64/128/256/512、要求64/128/256、PF384 両設定、実入力33〜最大幅で容量を最大幅に固定。`dual_prefill_tail` が一度で全入力を選ぶ3,906条件のうち、既存 trim 後からも2,030条件で最終層だけ縮小可。ホストで現行関数を組合せて確認した延べ数で、実利用頻度ではない。
- [ ] RT に `terminal_chunk(int relayed,int batch,int input_first) -> CudaRelayChunk`。既存 `CudaRelayChunkPlan` の該当区間を返す。cpp から T1 の実際の IB 選択と行を arm 時に渡す。`STRATA_KFD_TERMINAL_FFN_CHUNK=1` かつ選択済みの時だけ最終層で使用。分割 LM 無効時は pending_lm_rows_ が0になるので、選択をこの値から推定しない。
- [ ] 行優先の x、scale、y を offset×H、offset×(H/32)、offset×H×返送型幅だけ進める（順に int8 要素、float 要素、B）。CU の同じ幅の直接実行を使用し M=1 への変更を避ける。読まれない範囲だけゼロ埋めを省略。前層の trim とゼロ埋め、失敗時の解除を保持。ホストで PF512 の全チャンクを64/128/256に分け、`I8RelayChunk::stage_bound` の通常と起点変更を両 scale 配置で照合し28/28バイト列一致。
- [ ] G3 の完了値は `(L−1)*relayed+selected.rows` で集計し、差分を末尾省略と分離。実入力280・trim ON・バッチ64なら relayed=320、区間[256,320)、追加の省略は256行。KN で全行参照と選択行の一致、失敗時の未計上、KV のみ・Verify16/32・T1 不成立の無変更を照合。

### T3　native I8 専用の CUDA 固定メモリを縮小　5×8=40

RT 313–315,516,787、CU 3656–3665,4281,4335–4357,4404,4441。native worker は常に I8 入力だが両スロットに host FP16 入力を確保し、排他的な FP16/FP32 戻りも別確保。GTT の既存共有や G4 の upload 借用とは別。CU 3230 などの device FP16 は I8 入力時にも必要。

- [ ] KN の `native_relay_pinned_bytes` で `HeteroExecutionShape{6656,52,b}.cuda_host_bytes()` を照合。b=64/128/256 の順で現行16,162,816 / 23,937,024 / 39,485,440 B をホスト確認。提案は12,754,944 / 17,121,280 / 25,853,952 B。いずれも FFN upload の8 MiB 込みで LM・GTT を除く。差は `8*b*H` B。
- [ ] `hetero_execution_cost.hpp` に `CudaRelayHostLayout` を置き、cpp 1777 の見積りと RT 経由の CU 初期化で同じ選択を渡す。`STRATA_KFD_COMPACT_RELAY_PIN=1` の native 専用初期化を `cuda_ffn_sm86.hpp` に追加。従来 init と standalone の pinned API は維持。
- [ ] CU は各スロットを I8＋scale と FP32 容量の戻り各1確保にし、FP16 戻りは同じ先頭のビューとする。host FP16 入力は確保せず、その専用インスタンスの run_layer_f16 はコピー前に拒否。device 側は一切重ねない。Graph 破棄と DMA 完了後に所有者だけを解放。途中初期化失敗時も同様。
- [ ] KN と CUDA ベンチで別スロットの番兵、FP16→FP32→FP16、1/16/32/64/65/512行、Graph と直接実行、early input 両設定、部分失敗で解放回数を確認。G10 へは同じ所有者を一度だけ渡す。固定 RAM の削減を VRAM や転送量の削減に算入しない。

### T4　任意 FFN Graph の生成失敗で全層の起動を止めない　8×2=16

静的追跡。CU 3368–3386,4150–4168 → RT 546–548 → cpp 2313–2318。例えば52層の最後の補助 M=1 Graph の instantiate だけが資源不足でも、現状は正常な主 Graph も全破棄し起動失敗。発生頻度と実機回復は未確認。LM には既に直接経路がある。

- [ ] KN の `optional_graph_prepare_failure` に準備段階ごとの失敗を注入。既存の全体失敗と、要求52主＋52補助の末尾だけ失敗する時の期待値52主＋51補助を区別。
- [ ] `cuda_ffn_relay.hpp` に準備段階、エラー種別、正常終了確認から継続可否を判定する関数を置く。まず録画が正常に閉じ、instantiate 単体のメモリ不足が確認でき、ストリーム同期・エラー状態・一時資源解放がすべて正常な場合だけ対象枠を空にする。原因不明・enqueue・upload・実行・同期異常は既存の失敗処理を維持。実行後の再送は禁止。
- [ ] CU で成功した枠だけ公開し、空枠は既存 `I8ReplayShape::select` と `Launch::Automatic` により同じ CUDA 直接経路へ。失敗した枠、行数、理由を準備時に記録。主枠欠落時は補助の選択条件も検査し、無効な補助を成功件数に含めない。RequireReplay と明示 OFF は保持。
- [ ] KN で主のみ欠落・補助のみ欠落・同期失敗・再初期化を照合。BOARD はテスト用の準備失敗注入と `--gpu2-no-graph` を同じ重みで比較し、実 OOM を起こさない。生成 ID と実際の再生数・直接実行数を確認。

## BOARD

[G1 の実機確認](../../research/GLIMMER_INFERENCE_REVIEW_2027_01_01.md) 後、同一モデル、draft、HSACO、物理 GPU、k、出力終端で交互比較。以下は T1 の例。T2 は T1 を有効に固定して T2 だけ変更。T3 は T1/T2 を外して単独比較。T4 は上記の異常系に限定。

```bash
unset STRATA_DRIVE_TEMP
export STRATA_HIP_SAFE_CAP_MIB=15872
: "${MODEL:?GGUF}" "${K:?対照の分割数}" "${PROMPT_FILE:?同一の入力}"
cmake --build build-kfd-native --target strata-glimmer-kfd bench_cuda_ffn_sm86 -j 4
for on in 0 1 1 0; do
  STRATA_KFD_TERMINAL_POST_ROW="$on" STRATA_CUDA_SM86_RELAY_BATCH=64 \
    build-kfd-native/strata-glimmer-kfd --model "$MODEL" --gpu2 cuda \
    --ffn-split-nv "$K" --gpu2-fp16-d2h --ctx 4096 --prefill512 \
    --dflash2 tree --df2-shortlist 49152 --prompt-file "$PROMPT_FILE" --max-tokens 129 || break
done
```

実入力280・511・512行になるケースと複数タイル、短文、長文を選び、実入力長と確保容量を別記。実際の IB、選択行とチャンク、LM 入力ビット、生成 ID、方向別ペイロード、各所有者のピーク、TTFT、確定 tok/s を比較。実行されなかった候補は未測定。採用は同条件の再現可能な実機改善、ΔKLD ≤ 0.005（上限0.006）、Needle 3/3、安定性、swap・意図しない SSD 退避 0 B を満たす場合のみ。
