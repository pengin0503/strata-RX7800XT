# Glimmer 1.5 30B の移植設計 — RX 7800 XT と RTX 3060

2026-12-28 · 基準 [6277d0431](https://github.com/pengin0503/strata-RX7800XT/commit/6277d043120a4c863febcda5646c27241b001f49) · **候補すべて実機未測定（UNMEASURED）**

現行の Linux KFD、GGUF、DFlash-2、デスクトップを維持する。RX 単体の IQ3_S と
RX + RTX の Q4_K_M を別々に改善する。量子化の変更、モデル乗り換え、OS 設定変更は含めない。
以下は [12/28 の設計](../../research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md) を補う選定案。
同文書の短縮見込み、VRAM 回収量、演算結果のビット一致は未確認。下記の採用条件を満たすまで既定動作を変えない。

## 選定と順序

| 順 | 対象 | 選ぶ理由と判断指標 |
|---|---|---|
| A | Pyroclast の長文4行処理を RotG4 に移す | 単体 38,401 入力で Verify16 の 104.80 ms 中 68.91 ms が qknorm+attn。全52層の合算なので短縮できるのはその一部。長文 Prefill と確定生成速度を両方見る |
| B | Valinor と Enigma の会話退避を混成2枚へ広げる | 現状は明示的に単体限定。A→B→A で読み直す入力と初回応答の待ち時間を減らす。発生頻度・効果は未測定 |
| C | museglimmer-hip の語彙分割を条件付きで採用 | 2枚の Verify16 35.31 ms のうち LM Head 約2 ms。出力重みを共有するドラフトの安全性を先に解決する |
| D | Citri と RDNA3 版 llama.cpp の検証幅選択 | 検証幅8の実行経路が未完成。A の後に費用を較正するまで保留 |

根拠は [実機台帳](../../RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) と
[棄却記録](../../RX7800XT_REJECTED_EXPERIMENTS_SSOT.md)。
[Pyroclast の RX 7800 XT 報告](https://github.com/AlienTekOrigin/Pyroclast/issues/41#issuecomment-8069937355)
は IQ3_XXS、画像なし、120,000 入力で 549 tok/s 読み込み、123.7 tok/s 生成。
異なるモデルファイルと入力のため当方の速度予測には使わない。Qwen4 専用の qwengine、
RDNA4 専用の高速経路、KV を近似選別する方式は今回見送る。

## A — 遠い履歴だけを4行で共有する

移植元は Pyroclast の [a_long](https://github.com/AlienTekOrigin/Pyroclast/blob/d1dcfcc4f579745a0a2c52387a19a32060081213/kernels/musefar.h)
と [four_tokens](https://github.com/AlienTekOrigin/Pyroclast/blob/d1dcfcc4f579745a0a2c52387a19a32060081213/kernels/muse.cpp#L792)。
共通履歴と行別末尾を分離する。元の WMMA、量子化、部分和の順序まで一括で変更すると誤差を切り分けられない。
非商用利用を前提とし、直接移植する部分には [原ライセンスと著作権表示](https://github.com/AlienTekOrigin/Pyroclast/blob/d1dcfcc4f579745a0a2c52387a19a32060081213/LICENSE)
を同梱する。移植元の範囲を明記し、既存コードのライセンスは維持する。

### 配置と不変条件

- [emit_cold_attention](../../../engine/src/kfd_native/strata_glimmer_kfd.cpp) から呼ばれる
  [RotG4 カーネル](../../../engine/src/glimmer/hip/glimmer_global_kv_2bit_gfx1101.hpp) のみ。
  `cold && use_rotg4`（ctx ≤458,752）の13 Global 層で Tree16 と4の倍数の行 Prefill が対象。
  M=1、4の倍数でないタイル、SWA、FP16 専用、旧 2bit は従来通り。
  既存の64行上限、evict → store → attention の順序、KV 配置を維持する。
- 1ブロックは同じ Q ヘッドの連続4行。grid=(32,M/4,1)、block=(128,1,1)。
  wave=w、lane=threadIdx.x%32、row=4×blockIdx.y+w、kvh=qh/16。
  各行に独立した Q、softmax、マスク、出力を持つ。
  既存の gridDim.y をそのまま論理行数に使うと64行が16行になり、圧縮境界がずれる。
- 物理格納末尾 stored は通常の行バッチで base+M、Tree で base。
  可視長 len はそれぞれ base+row+1 と base。冷領域の行数は全 wave 共通で
  64×ceil(max(0,stored−2112)/64) を既存の上限で制限する。
  パディングを含む M と有効行数を区別する。先頭64行、直近2048行のリング、Tree の祖先列は行ごとに処理する。
- 冷領域を16トークンずつ処理する。wave w がタイル内 w, w+4, w+8, w+12 の K5/V4 を復号。
  各 lane が4要素を書き、K と V の FP32 配列を合わせて 16×128×2×4 = 16,384 B の LDS を使う。
  全員が書き終えてから全 wave が 0..15 の順に読み、読み終えてから次のタイルを上書きする。
  同期を行別のマスクや条件分岐に入れない。冷領域が空ならブロック全体でループを飛ばす。
- 既存と同じ Wave32 内積、FP32 オンライン softmax、逆 WHT 1回、sink との結合、recent、祖先、gate の順。
  復号回数の理論値は対象の冷領域で従来の 1/4。グローバルメモリの実転送量や速度の倍率は未確定。
  LDS とバリアが律速なら、同じ順序で1 wave が複数行の状態を持つ方式を別実験にする。
  旧案の Split-K は和の順序を変える。過去の最大 KL 0.0265502 の再発を避け、初回から併用しない。

### 合否

CPU で全 (行,head,lane) の一意性、タイル内の供給担当、2111/2112/2113、2175/2176/2177、
複数周回・最終部分タイル・Tree の兄弟不可視を検査する。
HSACO の Wave32、LDS ≤32 KiB、scratch 0 B と PM4 の引数・workgroup サイズを照合する。
後日、同じ強制入力で旧カーネルと行別出力、logits、採択経路、生成 ID を比較する。
圧縮しない基準との品質比較も別に行う。初回は算術順序を保つため、差異があれば原因解明まで採用しない。

## B — 2GPU の会話を1件だけ RAM に退避する

[Valinor の prompt_save / prompt_load](https://github.com/chaples55/valinor-llm/blob/0e805f569ed6710ea262a0965511c02abe82c3d6/tools/server/server-context.cpp#L359)
の再利用量による保存判断と [Enigma の live-fork](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/muse-glimmer-1.5-30b/citri/live-fork.patch)
を参照。既存の [ParkedChat](../../../engine/src/kfd_native/kfd_chat_park.hpp) は Enigma 由来の1件退避を実装済み。
スロットの増設やファイル保存は不要。次の2変更を別々に検証する。

1. FFN のみを RTX に渡し、全 target/draft KV が RX にある構成に限定して
   `keep_swa && !hetero_on` の制限を緩める。FP16、row prefill、Tree16 またはドラフトなし、
   `STRATA_KFD_CHAT_CACHE_MIB` の既存上限 1024 MiB と 0 無効を維持する。
   前要求の CUDA relay 完了、draft 投影完了、snapshot worker アイドル、CQ release を確認後に SDMA。
   最初の混成版は保存も復元も同期的に fence を待つ。GTT には Global の有効行と両リングの物理配置を保存し、
   FFN の一時バッファや同期フラグは保存しない。target と draft は一体で復元する。
2. 別実験で同一会話の深い編集にも退避対象を拡大する。既存の全ミス時の条件に加え、
   旧履歴長−再利用長 ≥4096 かつ旧履歴の半分以上を失う場合だけ保存候補にする（初期仮説）。
   軽い追記や浅い編集で転送を増やさない。復元は [LiveSwaReuse](../../../engine/src/kfd_native/kfd_serve_prefix.hpp)
   の判定が現用より長く、2048以上のときだけ。保存済みの方が長い場合の保護、LoRA epoch、generation を引き継ぐ。

容量不足はコピー前に見送り、転送開始後の失敗・timeout は両状態を破棄してサーバー停止。
転送成功前に新しい ID を公開しない。全ワーカー停止までバッファを再利用・解放しない。
A→B→A、深い編集→元に戻す、通常追記、切断、予算境界、古い fence、部分失敗をテスト。
同一入力で再使用量、読み直し量、転送バイト、TTFT と3要求合計時間を比較する。復帰だけ速くても総時間が悪化すれば棄却する。

## C — 2GPU の語彙分割はドラフトの参照先から決める

[museglimmer-hip の分割](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/include/museglimmer/config.hpp#L70)
と [各デバイスの argmax](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/engine.cpp#L863)
を参照する。先方は AMD 同士。当方は PCIe Gen3 x4 の RTX 3060 と組むので、全 logits の常時転送は避ける。

**旧案のまま RX の output.weight を短縮すると範囲外参照になる。**
[ドラフト](../../../engine/src/kfd_native/kfd_df2_speculative.hpp) も target_out_w_va を共有し、
[候補表](../../../engine/src/kfd_native/kfd_df2_wave_bc.hpp) は入力に応じて語彙末尾までの任意の16行タイルを選ぶ。
既定の49,152行は件数であって最大 ID ではない。以下を一体で扱う。

### メモリ配置

1. 最初は V=202,048、H=6,656、Q6_K、FP16 KV、row prefill、Tree16、既定 shortlist、
   head_screen 無効の組合せに絞る。V はトークナイザから検査する。
   それ以外は割当て前に既存の全語彙配置を選ぶ。候補 ID の切捨てや精度変更は禁止。
2. 旧案の RX [0,141440)、RTX [141440,202048) を初回の候補とする。
   1行は 26×210 = 5,460 B。RTX 部分は 330,919,680 B（約315.59 MiB）。
   RX の REPACK16 の末尾にドラフト専用の追補領域を連続確保する。
   3,072 枠のうち 2,048 枠は固定なので、最大 1,024 タイル × 26 × 3,360 B
   = 89,456,640 B（85.31 MiB）。差引約230.28 MiB は重みだけの上限。
   二重の作業領域、ページ丸め、CUDA 用領域、ヘッドの部分結果と外部 VRAM を含めて
   [分割プランナー](../../../engine/src/kfd_native/kfd_hetero_2gpu.hpp) で k を再計算し、減少を仮定しない。
3. 読み取り専用 GGUF の元行から必要な上位タイルだけを要求開始時に同じ形式に再配置する。
   元重みの寿命をサーバー終了まで保証し、参照不能な場合は起動時に全語彙配置を選ぶ。
   単発入力と prepare_shortlist の双方で、論理タイル→元 ID 表と論理タイル→物理タイル表を分ける。
   後者だけを df2_q6k_sliced_kernel に渡す。selector、Top-K、履歴には元 ID を渡す。
   ACE 完了 → 追補転送完了 → 両表の公開 → 次の draft の順。空表の次要求は両表を恒等に戻す。
   上限超過・転送失敗時はその要求を開始しない。全語彙を短いバッファで読む経路を作らない。

### 実行と検証

- まず全重みを残した診断構成で、同じ最終正規化済み FP16 行を両 GPU に渡し、RTX の候補を照合する。
  NV 分の Q6_K は [cuda_ffn_sm86.cu](../../../engine/src/kfd_native/cuda_ffn_sm86.cu) の再配置を検討。
  同じ重みでも積和順序が違えば出力は変わる。CPU 側の分割・結合検査と GPU 数値検査を分離する。
  RX の低 K → 高 K の順序と、Verify16 のタイル依存の開始位置を元の語彙座標で再現する。
  同じ入力・同じ木の各有効行で勝者 ID、採択ノード列、最終トークン列の完全一致を要求する。
  KL が閾値内でも1件の不一致で棄却し、最初に分岐した行の両側の上位値と順位差を保存する。
  全 logits のビット一致は診断用に別記する。
- RX 側の [reduce_lmhead_argmax_tiles_kernel](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip#L10746)
  は現在 ID のみを出す。分割時は両側で (sign(output_mult) を掛けた FP32 値, グローバル ID) を返す。
  無効 ID と NaN は除き、同点は小さい ID、全無効時のみ最終 ID 0。
  RTX オフセットは一度だけ加える。Verify16 で H2D 212,992 B（208 KiB）、D2H 128 B。
- FFN ジョブに「ヘッドあり、行数、先頭行」を追加。最終層後に専用 GTT に書いて release し、
  同一世代の relay と RX の完了を待ってから merge し、slot の ID を確定する。
  入力が未公開のまま relay を待つ循環を作らない。失敗・期限超過時は commit せず worker を停止し、
  完了前の領域を使い回さない。非最終 Prefill と logits なしの step はヘッド通知も待ちも不要。
- AR と小幅 Prefill は32語/タイル、Verify16 は64語/タイル。
  Prefill は最後の有効行だけを RTX に渡し、小幅なら argmax[rows−1]、広幅なら pf64_argmax[0] と結合。
  パディング、lm_input の末尾補正、run_step、初回出力、verify、probe、replay を漏らさない。
  診断用 dump_logits_rows も短縮後に V 行を RX だけから読めない。両側の全 logits を元順で復元し
  out_mult を一度だけ適用する。全 RX に戻した dump だけで分割版の精度を認定しない。
- 境界 ID 141439/141440/202047、上位タイル1024個、重複、次要求で上位ゼロ、同点、NaN、
  異常完了のテストを先行。後日 k 固定でヘッド単体、その後に自動 k で全体を比較する。
  追補構築を含む TTFT、Draft、Verify16、確定 tok/s、全語彙 KL を記録する。

## D — 幅8は実行経路が成立してから

[Citri の幅別コスト](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/314a07ebea9fa66d2c4372803d4183c6b6919f95/benchmark-muse-glimmer.md#L120)
と [RDNA3 の観測打ち切り処理](https://github.com/ushotmireal/muse-glimmer-rdna3/blob/eccf63f7e169ee141e46102b9c9cd04de5737e33/patches/02-adaptive-rdna3.patch#L9)
を採る。現状の ib8_pre/post は空で has_verify8 は偽。さらに Tree と混成は幅8の対象外。
[select_verify_width](../../../engine/src/glimmer/glimmer_dflash2_adaptive_width.hpp) の呼び出しだけでは変わらない。

まず RX 単体の Tree16 で、同じ木のルートを含む祖先閉包の8ノードを選び、
親・マスク・位置・commit 用経路の対応を保つ。元の16行から8行の採択数をオフラインで再生する。
幅8で全採択した標本は9番目の失敗に数えない。EOS、残り生成数による打ち切りも別扱い。
実際に8行分だけ処理する IB と偶奇行・分岐の一致を確認した後、同じ入力長ごとの
「追加確定数 > 追加ミリ秒 × 現在の確定 tok/ms」で16行を選ぶ。
費用未較正、木が不正、非有限値なら16行維持。固定16との比較を経るまで混成に広げない。

## 引き継ぎ

1. A の配置と境界を CPU で検査し、次に gfx1101 向けオフラインコンパイル。
   既存の `engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp` と
   `test_citri_ports_cxx23.cpp` の関連ケースを拡張し、ルートで `python3 tools/ci_hardware_free_all.py --kfd-fast`。
   B は A と独立、C はドラフトの参照証明が先、D の時間較正は A の後。
2. 実機での判断は後続作業。[実験規約](../../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) と
   [KFD 手順](../../KFD_RX7800XT.md) に従い、候補ごとに1変更、同一ホスト・同一入力 ID・同一量子化で交互比較。
   A は 8K/38,401/120K と容量内の長い入力（`--serve --gpu2 off --ctx 262144 --kv-2bit --dflash2 tree`
   で `cold_stream=1` と `codec=rotg4:k5v4` を確認）、B は既存 serve-bench に会話切替を追加、
   C は 2GPU Q4_K_M、D は日本語・コード・散文を分ける。予約長と実入力長、タイル速度と全体速度を区別する。
3. 記録先案は `docs/bench-results/glimmer-ports-<日付>/<A-D>/`。両 SHA、モデルと入力のハッシュ、
   実コマンド、ドライバ、クロック、VRAM/RAM、PCIe、swap と失敗例を残す。
   KLD ≤ 0.006、Needle 3/3、安定動作、意図しない退避 0 B、実用課題の品質維持を必須とし、
   反復のばらつきを超える実効改善がないものは採用しない。現段階では測定台帳を更新しない。
