# Muse Glimmer 1.5 30B 外部実装の移植候補

2026-12-28 調査。初回の基準は Strata `04dee3466`、[28〜35](#ports-28-35) は `304023aa4`、Linux KFD の RX 7800 XT 単体と RTX 3060 併用。
すべて Strata では未実装の候補または既存処理の別方式で、移植後の性能は未測定。
リンクは調査時の公開ソースに固定した。番号は識別用。採用順は実機のボトルネックで決める。

[35件の適用条件と実験設計](RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md) では、各案を現行コードと照合し、必要な容量、比較対象、採用を見送る条件を整理した。
[長文](RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#attention) · [投機生成](RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#speculation) · [FFN・転送](RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#compute) · [会話・起動](RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#serving)

## 既存設計と優先順位

[設計 A〜D](../superpowers/specs/2026-12-28-glimmer-engine-ports-design.md) を 01〜04 とする。
順に Pyroclast の長文 KV 共有、Valinor と Enigma の会話退避、museglimmer-hip の出力語彙分割、
Citri 等の検証幅選択。詳細と採用条件は設計書を参照。

[実機台帳](../RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) では、単体の 38.4K 入力で
Verify16 の 104.80 ms 中 68.91 ms が全層の QK 正規化と Attention。[経路確認](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) の上で、FP16 では 28、RotG4 では 01 を優先し、WMMA 化する場合に 13 を検討する。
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

## 追加調査 3 — 混成 2 枚の転送と毎ラウンドの演算

以下の 7 件も公開コードの調査のみ。21 と 22 は既存の FFN 分割やモデル構成を維持して比較できる。
23 と 24 は同じ上流の別の処理で、通信回数と VRAM の再見積もりが必要になる。

### 21. Silex — GPU から返す部分和の Q8 圧縮

[16 要素ごとのパックと復元](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_kernels.cuh#L3364)。
05 は通信を演算に重ねる方式。ここでの対象は転送形式。Silex は 16 個の INT8 と FP16 スケール 1 個を送る。
Strata の [混成 FFN](../../engine/src/kfd_native/kfd_hetero_2gpu.hpp) は入力が既に INT8 で、
Verify16 の既定の戻り値が FP16。RTX からホストへの部分和だけを対象にした場合の計算は以下の通り。

| 形式 | 1 層の転送量 | 52 層の合計 |
|---|---:|---:|
| FP16 | 16 × 6,656 × 2 B = 208 KiB | 10,816 KiB |
| Q8 | 16 × 6,656 ÷ 16 × 18 B = 117 KiB | 6,084 KiB |

片方向のデータ本体が 43.75% 減る。制御情報、逆方向、符号化・復元時間を含まない。
上流の一致報告は Q8 同士の比較。FP16 からの変更には誤差があるので、同一入力で KLD、Needle、
確定トークン列、GPU 待ち時間、ラウンド全体の時間を確認する。

### 22. swik — Verify16 の Q・K・V・Gate の一括実行

[起動条件](https://github.com/SKY138m/swik/blob/b768657dfb543746d144a55d386065e03414b606/src/glimmer_gpu.rs#L1804) と
[4 行列に対応する WMMA カーネル](https://github.com/SKY138m/swik/blob/b768657dfb543746d144a55d386065e03414b606/hip/quant_wmma16.hip#L3664)。
[現行の KFD](../../engine/src/kfd_native/strata_glimmer_kfd.cpp) は量子化形式に応じた Q・Gate のペア処理と
K・V の Split-K を別々に発行する。swik は 4 行列をインターリーブ配置し、十分なブロック数がある場合に一括発行する。

[RX 9070 の上流結果](https://github.com/SKY138m/swik/blob/b768657dfb543746d144a55d386065e03414b606/docs/speed.md#L274) は 36 プロンプトで Verify が 31.46 → 30.06 ms/ラウンド。
Split-K を外すと加算順が変わり、F32 基準の top-1 不一致は 576 箇所中 2 → 3。単純な等価変換とは扱わない。
gfx1101 では特に小さい K・V の並列度低下と、起動回数削減の差し引きを見る。

### 23. museglimmer-hip — 本体の Q・Gate・O 分割と K・V 複製

[分割比](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/include/museglimmer/config.hpp#L66) と
[重みの配置](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/model.cpp#L339)。
RX 7800 XT と RX 9060 XT で Q ヘッドを 20 対 12 に分け、K・V は両方で全ヘッドを計算する。
03 の語彙分割とは独立。KV を GPU 間で毎回交換せずに済む一方、複製分のメモリと O 投影後の合算が必要。
混成 2 枚では両カードの演算差、長文での KV 容量、同期費用を含めて現行の RX 単独 Attention と比べる。

### 24. museglimmer-hip — DFlash-2 自体の 2 GPU 分割

[重み分割](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/dflash2.cpp#L118) と
[両 GPU の実行ループ](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/engine.cpp#L1115)。
Draft の 5 層で KV ヘッドを 5 対 3、Q を 20 対 12 に分割。23 と違って KV も分担する。
[既存の RTX への全移動案](RX7800XT_HETERO_2GPU_28GB_ARCHITECTURE_DESIGN_2026_12_27.md) と比較する。
各層で Attention と FFN の結果を合算するため、Gen3 x4 では小さい Draft の演算短縮分を同期が上回る可能性がある。

### 25. muse-glimmer-cuda — SoloSpec による軽量な投機生成

[検証行・分岐行・提案行のマスク](https://github.com/BloedeBleidd/muse-glimmer-cuda/blob/02a06cfb9ed0b908f7db39203797e02229da4b23/src/engine/solospec.cpp#L430) と
[本体への LoRA 適用](https://github.com/BloedeBleidd/muse-glimmer-cuda/blob/02a06cfb9ed0b908f7db39203797e02229da4b23/src/engine/model.cpp#L523)。
本体を共有し、提案行に専用の学習済みアダプターを適用する。独立した Draft モデルの VRAM を減らす候補。
上流は Blackwell と EXL3 を使用。現行 GGUF との整合、採用率、追加の行演算を含めて評価する。移植規模は大きい。

### 26. glimmer-turbo-coldstart — ロード済みの層から長文の読み込みを開始

[非同期ロード](https://github.com/ping98k/glimmer-turbo-coldstart/blob/00077714bce269d4567e2e4fa1e6542360e87af3/src/llama-model.cpp#L2244) と
[層ごとの入力処理](https://github.com/ping98k/glimmer-turbo-coldstart/blob/00077714bce269d4567e2e4fa1e6542360e87af3/src/llama-context.cpp#L3548)。
後続層の重みを読みながら準備済みの層で Prefill を実行する。デスクトップ起動直後やモデル切替時の長文が対象。
KFD の再配置と GPU 転送の完了、途中キャンセルを含めて起動から最初のトークンまでを比較する。

### 27. glimmer-lab — 表から JSON Lines を生成する際のテンプレート提案

[研究用 C++ 抜粋](https://github.com/bennyboy0409/glimmer-lab/blob/1a27be58cf8c0175b88257399f702979b5e71c23/results/layout/layout_excerpt.cpp#L43)。
先頭の出力行から書式を得て、表の後続行で候補を組み立て、本体で検証する。一致しない部分は破棄する。
既出テキストの単純なコピーと異なり、値が行ごとに変わる変換が対象。公開物は依存ヘルパーが必要な抜粋。
評価対象を定型の表変換に限定し、通常のチャットでの速度改善には換算しない。

<a id="ports-28-35"></a>

## 追加調査 4 — 長文の計算と会話での再利用

基準 `304023aa4`。以下は設計候補で、Strata の改善量は未測定。
[38,401 入力での経路判定](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) を先に行う。
FP16 なら 28、圧縮なら既存 01 と 29 が最初の比較対象。

| ID と設計 | 上流で確認した実装 | Strata での使い方 |
|---|---|---|
| [28](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#fp16) | FlashAttention の [PackGQA](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/hopper/pack_gqa.h#L59-L71) と [タイル充填率](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/hopper/heuristics.h#L9-L17) | FP16 Tree16 の同じ行にある隣の Q ヘッドを組にする。深さで変わる4分割と出力の量子化単位を維持。 |
| [29](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#pf128) | Transformers の [上書き前の窓](https://github.com/huggingface/transformers/blob/34e382a53d222eea062a2612031de701bd61c366/src/transformers/cache_utils.py#L654-L679) と MLX LM の [複数行追加時の保持長](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py#L444-L480) | 128 行の行列積と 64 行ごとの履歴更新を分離。前半が必要とする未圧縮行を守る。 |
| [30](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#recent) | Triton の [対角より前と対角の処理分離](https://github.com/triton-lang/triton/blob/7b35e54aea340b84b74a02c2cbf010e385bea89e/python/tutorials/06-fused-attention.py#L54-L79) | 01 の共有対象を直近の FP16 リングにも広げる。全行が見える部分だけ共有し、祖先は行別。 |
| [31](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#pipeline) | FlashInfer の [次の K と V を別々に供給するループ](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/include/flashinfer/attention/decode.cuh#L317-L354) | RotG4 の 16 トークン分の復号結果を LDS に置き、次の圧縮データだけを先読み。 |
| [32](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#split) | vLLM の [gfx1100 設定](https://github.com/vllm-project/vllm/blob/2c053d11e23ea1041d709dd8a412f993226510c3/vllm/v1/attention/ops/triton_unified_attention.py#L81-L95) と [分割数](https://github.com/vllm-project/vllm/blob/2c053d11e23ea1041d709dd8a412f993226510c3/vllm/v1/attention/ops/triton_unified_attention.py#L145-L152)、FlashAttention の [負荷分散の見積もり](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/hopper/heuristics.h#L19-L58) | 主に M=1 の RotG4。CTA 数・実履歴・部分和の容量から分割数を絞る。 |
| [33](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#merge) | FlashInfer の [分割ごとの出力](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/include/flashinfer/attention/decode.cuh#L371-L380) と [空状態を考慮した結合](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/include/flashinfer/attention/cascade.cuh#L45-L74) | 回転空間で未正規化のまま結合。逆変換を1回に保つ。32 と対で評価。 |
| [34](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#cancel) | Enigma LABZ の [切断検知](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/disconnect.patch#L21-L43) と [復帰処理](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/system-checkpoint.patch#L80-L94) | SSE の読み込み中断を完了済みタイル境界で反映。後続要求の待ち時間を測る。 |
| [35](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#system) | Enigma LABZ の [システム境界](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/system-checkpoint.patch#L7-L34) と [保存位置の保護](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/system-checkpoint.patch#L38-L57) | 同じ指示を繰り返す別会話向け。先頭の Global KV が不変な間だけ、巻き戻し用にリングを保存。 |

[Enigma の実測条件](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/README.md#L37-L48) は 24 GB 機と独自サーバー。
起動時のディスク先読みや他機種の短縮率は見積もりに含めない。各リンクは調査時のコミットに固定。
外部コードの取り込みなし。実装でソースを再利用する場合は各版のライセンスと表示条件を個別に確認する。

<a id="ports-36-47"></a>

## 追加調査 36〜47

[12件の設計・容量表・比較手順](RX7800XT_GLIMMER_PORTS_36_47.md) · 基準 `14d4df699`。表の出典は移植の着想を得た処理。Strata 固有の変更点と見積もりは番号別の設計を参照。

| ID | 外部実装で確認した処理 | Strata で試す変更 |
|---|---|---|
| [36](RX7800XT_GLIMMER_PORTS_36_47.md#p36) | [llama.cpp の配置比較](https://github.com/ggml-org/llama.cpp/blob/2da0b02475e852c933bc6613ca86b9a2161440ee/common/fit.cpp#L220-L246) | 単発の FP16 必要量を実際の圧縮形式の確保量と比較 |
| [37](RX7800XT_GLIMMER_PORTS_36_47.md#p37) | [vLLM の KV 更新のみの経路](https://github.com/vllm-project/vllm/blob/b97ae44ff245ed71432124d74aa9548bdb280b77/vllm/model_executor/models/gemma4.py#L617-L648) | 途中の入力タイルの層51で Q と Gate の投影を省く |
| [38](RX7800XT_GLIMMER_PORTS_36_47.md#p38) | [llama.cpp の最終出力行選択](https://github.com/ggml-org/llama.cpp/blob/2da0b02475e852c933bc6613ca86b9a2161440ee/src/models/llama.cpp#L157-L172) | 最後の入力タイルの層51で FFN に渡す行を絞る |
| [39](RX7800XT_GLIMMER_PORTS_36_47.md#p39) | [FlashInfer の追記位置](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/flashinfer/page.py#L639-L671) | 4〜15行の追記で無効行の KV 書込みと先行退避を防ぐ |
| [40](RX7800XT_GLIMMER_PORTS_36_47.md#p40) | [Sequoia の木の予算配分](https://github.com/Infini-AI-Lab/Sequoia/blob/0ff3ff71475ca148f2dfb7545e0de5caf5c67b39/tree_search.py#L31-L50) | Tree16 の幅を維持し、到達率で親と子の順位を事前に配分 |
| [41](RX7800XT_GLIMMER_PORTS_36_47.md#p41) | [Quest の符号別極値](https://github.com/mit-han-lab/Quest/blob/01c1623bf9395009520874e989e29f683203b357/evaluation/quest_attention.py#L146-L184) | RotG4 の K をページ別に要約し、通常生成で読む範囲を選択 |
| [42](RX7800XT_GLIMMER_PORTS_36_47.md#p42) | [KVQuant の K の外れ値制限](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L266-L283) | K の復号誤差が最大の次元だけを補正 |
| [43](RX7800XT_GLIMMER_PORTS_36_47.md#p43) | [MInference の列と対角の集計](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/minference_forward.py#L232-L247) | 直前の入力タイルから次に読む列と相対距離を選ぶ |
| [44](RX7800XT_GLIMMER_PORTS_36_47.md#p44) | [vLLM の窓外保持](https://github.com/vllm-project/vllm/blob/b97ae44ff245ed71432124d74aa9548bdb280b77/vllm/v1/core/single_type_kv_cache_manager.py#L1432-L1440) | 編集で直前の圧縮境界をまたいだときだけ原本64行を復元 |
| [45](RX7800XT_GLIMMER_PORTS_36_47.md#p45) | [SGLang の投入と結果処理の重畳](https://github.com/sgl-project/sglang/blob/00ee9ce2e99a87abea712d3f6aee2a3b69ef7f6d/python/sglang/srt/managers/scheduler.py#L2618-L2638) | 確定済み本文の送信を次の生成ラウンドに重ねる |
| [46](RX7800XT_GLIMMER_PORTS_36_47.md#p46) | [llama.cpp の GPU 別容量計算](https://github.com/ggml-org/llama.cpp/blob/2da0b02475e852c933bc6613ca86b9a2161440ee/common/fit.cpp#L452-L471) | 実確保と同じ KV 形式を使って RTX 3060 への FFN 分割を決める |
| [47](RX7800XT_GLIMMER_PORTS_36_47.md#p47) | [vLLM の入力行数制限](https://github.com/vllm-project/vllm/blob/b97ae44ff245ed71432124d74aa9548bdb280b77/vllm/v1/core/sched/scheduler.py#L909-L926) | 圧縮サーバーで先頭2,112行だけ広いタイルを許す |
