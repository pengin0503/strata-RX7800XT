# Swift / RX 7800 XT：新規最適化の調査 第5集

**追加47案。設計と参照計算のみ、実装・実機測定なし。** 基準ソース [`bc537d0`](https://github.com/pengin0503/strata-RX7800XT/tree/bc537d047d77b74a62885e2ad7d23ec0ddf5ece5)。主対象は Linux / Ryzen 7 9700X / RAM 32 GB / RX 7800 XT単機・native `strata` / `q4_lite` / Swift IQ3_XXS / PLE Q8_0 direct / `mtp-rt-q4` / 95,324 ID。Linux displayの目安は15360 MiB、swap・意図しないSSD spillは禁止。既定のgreedy/spec3/32Kと、streamed・確率生成・複数slot・別packは別実験。

既存 [第1集](SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md)・[第2集](SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md)・[第3集](SWIFT_ASTRA_EXTERNAL_METHODS_WAVE3_2026_12_14.md)・[第4集](SWIFT_ASTRA_EXTERNAL_METHODS_WAVE4_2026_12_14.md) の175案、[Swift移植21項目](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) と[次期21項目](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)に照合。同じ操作の名前や適用場所を変えただけの案は数えない。既存の[採否レビュー](SWIFT_ASTRA_137_CANDIDATE_REVIEW_2026_12_14.md)と[再現済み反証](SWIFT_ASTRA_137_REFERENCE_GATES_2026_12_14.md)の停止条件も維持する。外部GPUの倍率はSwiftの予測値にしない。

## 先に試す順

1. **M01（PLEの投機履歴差分）。** 参照では全分割・全採択位置に対して一致し、T=3で理論のsnapshot書き込みが1/9。次はcopyとrestoreを合わせた露出時間。最初は単一slot・非pipeline限定。
2. **H01/H07（prefill scratch）。** H01の消費済み活性とH07の行列展開上限は別。実arenaの最大値を計算し、一つずつメモリ減が確認できる場合のみ。既存バッファの別名参照やdispatch差があれば中止。
3. **Q01（整数補正の再利用）とD01（MTP hidden射影先行）。** 前者の数学上の和は同じ。後者はIDの予測を新たに足さない。どちらも本命は短文の**露出した**GPU時間で、帯域競合や起動分を差し引く。
4. **M02（PLE AIO補充）。** 本当に8件以上まとまって返るかをトレースで先に見る。VFS以下の実read件数とsubmit呼出数を混同しない。


## M. PLE・MoE・データ移動

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| M01 | **PLEは9行全部でなく捨てる1行だけ退避。** [ReplaySSM](https://arxiv.org/abs/2610.13778) の状態再構成を有限履歴へ翻案。`verify_record.inl` / `native_ple_postops.cu::history_batch_snap_kernel` / `verify_capture.inl`。追出し行ログと最終生履歴の連結から、採択数aで `[a:a+9]` を復元。同じチャネルの生値を先に読む。GDN更新ログとは別。 | 非pipeline単一slotを先に。1,048,576通りの添字参照は一致。現行commitの行番号→採択数、T>9と全拒否、別窓上書き、復元後のbit、追加restore込み時間。T=3のsnapshot書込み理論864→96 KiB（生履歴・arenaは別）。 |
| M02 | **PLEのAIO完了を1件ずつ補充せず、受信束を処理してから一括補充。** [io_submit](https://man7.org/linux/man-pages/man2/io_submit.2.html) / [io_getevents](https://man7.org/linux/man-pages/man2/io_getevents.2.html) → `PleReader::Impl::process/finish/pump` と `DirectFile::submit_batch`。現行と同じAPI・read集合・最大深さで、待ちを加えず空いた枠を最大32件ずつ補う。 | 独立65,536read・深さ256・部分送信なしのモデルで一件補充65,288回、8件ずつ完了なら8,168回、32件なら2,048回。完了1件ずつなら差なし。実束幅・部分失敗/再発行・QD低下とP99を先に確認。 |
| M03 | **アプリ内だけでdecode用PLE枠を守る。** [Linux Kyber](https://docs.kernel.org/5.17/block/kyber-iosched.html) / [SlackTier](https://arxiv.org/abs/2611.13413) → `PleReader::Impl::pump/record_latency`。期限超過かtail悪化が見えたときだけ、prefill／投機の未発行枠を下げて本命decodeを空ける。OSの設定やSSD配置は変更しない。 | 同じI/O予算でprefill/投機/decodeの競合を再生。飢餓を作る、TTFTや総readが悪化、単発で競合0なら採らない。 |
| M04 | **PLEのgated全面バッファを同じ乗算の再計算で消す。** [XLA GPU fusion](https://openxla.org/xla/gpu_architecture) → `native_ple_postops.cu::native_ple_postops_batch` / `prefill_helpers.inl::run_ple_block`。RMS・conv残差で同じ `__fmul_rn(value,gate)` を使う。規格化・除算や履歴の順は変えない。 | 4096行同時の2048×4 FP32は128 MiBの論理scratch。共有arenaのpeakは別。追加load、VGPR、帯域、bitで判定。 |
| M05 | **verify層0の待ちに、層1 PLEの独立key/value射影だけを重ねる。** [FlexEngram](https://arxiv.org/abs/2611.37738) → `verify_record.inl` の層1 PLEと `verify_init.inl` の専用 `ple_key_/ple_val_`。層0完了が不要な射影だけ、完了後に従来のhidden gate/conv。近似hiddenや共有xn/zは使わない。 | 専用bufferがあるBF16 batch、フラグ世代とgraph join、入力とstate bit、層0 CPU miss待ちが露出していること。prefill H2Dの先行とは別。 |
| M06 | **staged MMQの満杯グループ順を2段待ちの合計で選ぶ。** [Johnsonの二段スケジューリング](https://doi.org/10.1002/nav.3800010110) → `prefill_run_moe_prep.inl` のorder / `prefill_run_moe_stage.inl::stage_one/flush`。同じ構成の満杯groupだけ、準備＋DMAとGPUの見積で再順序づけ、端数は固定。 | 非stream_allのみ。既存tier/行数sort対照、有限ring・複数stagerでは理論最適性なし。待ち再生、元src・slot生存、TTFTが改善しないなら終了。 |
| M07 | **寄与の薄いexpertは選択を維持して静的に幅縮小。** [Attribution-Guided MoE](https://arxiv.org/abs/2606.18304) → `native_expert_layout` / `expert_cache.cpp::open_sized`。Top8の処理を維持し特定expertだけ512→256、中間軸を既存連続GU行/down列単位で残す。第4集M05の入力依存スキップとは別。 | 元の連続blockを切れない、幅別group増、稀expertの品質、実VRAM、combined時間で棄却。元モデルから派生した別実験、既定の差し替えなし。 |
| M08 | **相互寄与の低いexpertだけ静的に除外し、残りを完全常駐へ。** [SHAPE](https://arxiv.org/abs/2606.09886) / [DCEP](https://arxiv.org/abs/2610.41236) → `native_router.cu::native_router_topk` とprefill側の同一マスク。頻度だけでなく共選択・出力寄与を評価し、元IDを保ってTop8を再計算。既出の僅差置換やK削減とは別。 | 元全員常駐なら不要。最小除外でCPU missがなくなるか、未学習JA/Code/長文と稀なexpertの品質。M07と同時に測らない。 |

## H. prefill・GDN・HCの作業領域と実行計画

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| H01 | **GDN内で消費済みQKV領域へ出力を上書き。** [ExecuTorchの寿命計画](https://docs.pytorch.org/executorch/stable/compiler-memory-planning.html) → `prefill_plan.inl::gdn_set_bytes` / `prefill_init.inl`。convと履歴の最終読込み後、y/tpとy_hを旧qkv内の別区画へ。現状のGDN/QSA/MoE間共有より細かい。 | paddingなしで局所上限24 KiB/token、4096行なら96 MiB。他のregionが最大なら全体効果0。fused/非fused/端数のpoison、末状態、alias非重複・実peak。 |
| H02 | **HC upのQ8_0をLDSへ入れる瞬間だけBF16化。** [Marlinの復号配置](https://github.com/IST-DASLab/marlin) → `prefill_helpers.inl::hc_acquire_q8_views` / `kernels_moe_qsa.cuh::gr_upmix_kernel`。Q8_0のdown/upが揃いupmixが発火する場合だけ、up全面をVRAMに展開せず32値ずつsBへ。新たに量子化する案ではない。 | 量子化済みHCの品質が先。元のBF16丸めと出力、CTAによる同じweight復号の反復、取得した時間とscratchの実peak。 |
| H03 | **小さいHC injectだけ本流と並行。** [HIP concurrent execution](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/how-to/hip_runtime_api/asynchronous.html) → `prefill_run.inl`。非融合/非Q8でxn16完了後、4出力のinjectをdown→SiLU→upに重ね、gr_write前でjoin。専用scratch/handle。 | 注入・残差と出力bit。同一バッファread/writeの競合、event込み半層時間、帯域競合。shared expertの並列化とは別。 |
| H04 | **W16展開保存枠を残りの節約時間/byteで選ぶ。** [Norn](https://arxiv.org/abs/2611.32295) を参考に `gemm.cu::Gemm::native` の先着順・最初の不足で閉じる方式を見直す。反復chunkのみ、露出復号時間×残り再利用で保存先を先に決める。 | 同VRAM、reserve・F16 pad/MMQの早期returnとside_scratchを除外。16GB上で空き0・1 chunkは無効、TTFTやH2Dが悪化なら棄却。 |
| H05 | **層0で文脈を読む直前まで、同じtokenの射影を1回に。** [FBGEMMのunique/inverse](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/cpp-api/split_table_batched_embeddings.html) → `prefill_run_chunk_setup.inl` / `prefill_helpers.inl::run_gdn_mixer`。Swiftは層0 GDN、PLEは層1。chunk内U種でembedding・HC・QKV/Z/αβを計算し、conv前にT順へ戻す。永続的な頻出token表ではない。 | LB=0・外部/画像埋込み・tapなし、実際に位置やコンテキストに依存する操作の手前まで。R/injectも元順。U/T、scatter、GEMM形による丸め、初層状態とTTFT。 |
| H06 | **HC/GDNの名前解決を同一runの初回に束縛。** [ExecuTorch runtime](https://docs.pytorch.org/executorch/stable/runtime-overview.html) → `layout.cpp::LayerView::get/name` / `prefill_run.inl` / `prefill_helpers.inl`。文字バッファの再利用だけでなく、安定weight参照と寸法を複数chunkの実行表にする。再loadを跨がず、借用scratchや動的viewは毎回。 | find回数・hostの発行間隔・TTFT、fallbackと診断の出力。graphやLt descriptor自体は変更しない。実コストが隠れていれば棄却。 |
| H07 | **実射影寸法の上限からdequant面を見積もる。** [ExecuTorch shape bounds](https://docs.pytorch.org/executorch/stable/compiler-memory-planning.html) → `prefill_plan.inl` / `prefill_init.inl` / `gemm.cu`。固定32Mi要素FP16＝64 MiB/面に対し、例のQKV 8192×2048は32 MiB、stride+64なら33 MiB。QSA・PLE・BF16・MMQのFP32・fallbackなど全分岐を含める。 | sideありの2面を分け、不明時は現行。dispatch変更は不可。すべてのwrite範囲・canary・bitとpeak。H01は活性の寿命、こちらは重み展開面の上限。 |
| H08 | **GDN conv出力をprep/scanの読む時刻16×head順へ直接書く。** [Tensor Seeks Layout](https://arxiv.org/abs/2608.21555) / [LP-GEMM](https://arxiv.org/abs/2604.04599) → `gdn_wmma12.inc::gdn_conv_l2_h16_kernel` と `kernels_gdn_hip_wmma.cuh`。名前に反し対応gfx11分岐あり。convの書込先から[chunk16,head,時刻,128]、同head時刻間16 KiB→256 Bのstrideへ。 | STRATA_GDN_FUSE_GFX11、長文WMMA実発火、非splitから。端数・padding・全段bitとcache miss/総時間。別transposeを必要とするなら利点を再評価。 |
| H09 | **prefill dense MMQ入力をFP16からレジスタ経由でQ8_1へ。** [AMD ATOMの融合事例](https://rocm.blogs.amd.com/software-tools-optimization/atom-high-interactivity-mi355/README.html) の中間往復削減のみ → `gemm.cu::native_mmq`。1024行以下のslice、FP32一時面に書かず既存量子化へ。1024×2048なら8 MiB中間の書込みと再読を避ける論理値。 | STRATA_DENSE_MMQ、対応型、K%256=0・K≤8192・beta=0・無pad・先行fallbackなし。scale/sum/padのbyte、追加命令、TTFT。多射影融合とは別。 |
| H10 | **長文の最後2〜3区間だけ、別カーネル経路へ落ちる端数を避ける。** [VPPの動的分割コスト研究](https://arxiv.org/abs/2608.26523) を参考に `prefill_run.inl` / `prefill_run_chunk_setup.inl`。合計と区間数を保持して、GDN/HC/GEMM/expert stream床のdispatch閾値周囲の不均等割のみ比較する。 | forced/pipelineは除外。tail_room、停止、checkpoint、PLEの先読み位置を維持。境界±1・同一結果、計画込みで現equal_cutを超えない場合は棄却。 |

## K. QSA・KV・長文

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| K01 | **Vの4セルを1 dwordにまとめ、次元方向から読む。** [vLLMのK/V別配置](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/paged_attn.py#L16-L26) → `kv_q8.cu::kv_append_q8_kernel` / `qsa_decode_attn_kernels.cuh::load_v1/attn_chunk_body`。INT8 Vだけpage→KV頭→次元→4セルに転置。不完全page・境界は既存read。ID圧縮とは違いVの物理配置。 | 読むbyte数は不変。4 load→1の実命令・append/prefill再配置費、未確定尾部の不参照・scaleと演算順。 |
| K02 | **主Q/Kの互逆のscaleをRoPEのペア単位で校正。** [SmoothAttention](https://arxiv.org/html/2405.04532v1) → `prefill_helpers.inl::run_qsa_q_and_indexer_prep` / `verify_record_qsa.inl`。Kの外れ値をQ側へ移す。SwiftのGQAで同KV頭を共有するQ頭とRoPEペアの整合が条件。indexerは変更しない。 | 反例：Q=(1,0)、K=(0,1)、Qだけ90°回転。先にλ=(2,1)でQを掛けKを割ると内積1→2、λ=(2,2)なら1。全位置で検証し、同bitとKLD/Needle、低bit化が品質・総時間に返らなければ棄却。 |
| K03 | **V4に落とす層を一定数だけオフライン選別。** [KVTuner](https://arxiv.org/abs/2502.04420) → `layer_qsa_kv.inl::kv_pool_bytes/kv_hybrid`。slot数やhot/coldは固定し、10 QSA層のうち例として4層だけK8V4。32Kのpayload概算330→300 MiB（付帯領域外）、4層の組合せ210通り。 | 同容量の別配置および既存plannerと比較。既に同じ選択が使える場合は未採用の校正だけとして扱う。prefill混在fallback・FWHT込みの時間や質が負ければ棄却。 |
| K04 | **Vだけ低ランク格納し、attention後gateの前で戻す。** [Eigen Attention](https://arxiv.org/abs/2408.05646) → `prefill_run_qsa.inl` の `attn_v.weight` / `verify_record_qsa.inl`。Q/K不変、Vを256→128。要素gateがあるためWoへ無条件に吸収しない。32K×10層payload 330→247.5 MiB（基底等外）。 | 復元に16×256×128＝524,288 MAC/行/層。既存一律K8V4の目安255 MiBとの差7.5 MiB、同品質かつ総時間が勝つ場合のみ。 |
| K05 | **前窓の閾値を候補生成に使い、今の全スコアで証明してから選ぶ。** [Guess–Verify–Refine](https://arxiv.org/abs/2604.22312) → `qsa_select_common.cuh::order_key/block_topk_kernel` / `verify_record_qsa.inl`。全blockを採点し、旧閾値以上の実セル数≥2051かつ候補≤768 blockなら候補内で厳密選択。不足・溢れは通常radix。KVAやscore省略ではない。 | 合成12件では安定4件だけ短経路、score半減4件と全同点4件はfallbackして全件ID一致。実通過率と通常register kernelの露出時間、部分tail・tieを比較。 |
| K06 | **park復元の後続QSA層を先頭GDNと重ねる。** [CachedAttention](https://arxiv.org/abs/2403.19708) → `conversation_state_snapshot.inl::conversation_snapshot_restore` / `conversation_snapshot.cpp::conversation_kv_restore` / `prefill_run_qsa.inl`。先にGDN/PLE/末尾を戻し、先頭3 GDN層と次QSAのKV復元を重ね各QSA直前だけ待つ。第1集K09の一括復元と違い復帰後の計算まで重ねる。 | 完全常駐への復帰＋追記、32Kなら1層分約33 MiB＋索引4 MiB。途中失敗でdirty破棄、未完slot非公開、slot世代・TTFT・同転送量を比較。 |
| K07 | **parked GDNの保存時点をanchor＋差分鎖にする。** [PrefixChain](https://arxiv.org/abs/2611.40264) → `conversation_state.cpp::checkpoint_save/conversation_checkpoint_restore`。既保存4時点を厳密anchorと直前の復号済み行列からのrank8残差3本に。live更新や未保存時点からの再構築を省くものではない。 | FP32の理論モデルで4時点251.25→93.75 MiB（metadata・作業域外）。親追出し時の基点化、解放後の実RAM、累積誤差・TTFT・分岐後KLD。厳密cacheとは混ぜない。 |
| K08 | **QSA WMMAのsoftmax指数命令を一部だけ多項式へ分散。** [FlashAttentionの混合exp実装](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py#L422-L463) → `qsa_prompt_attn_wmma.cuh::prompt_attn_wmma_body` の各threadの `exp2f(x−m)` の一部。整数指数＋小数部多項式を混ぜ、mask/非有限/範囲外/再scale係数は元のまま。第3集の再scale省略とは別。 | RDNA3の指数命令で露出待ちがある場合だけ。置換率0/25/50%、FP32重み誤差、KLD/Needle、VALU/VGPRとprefill。GPU側の実装なしで速度は言わない。 |

## D. MTP・投機生成・サンプラー

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| D01 | **target headと、IDを必要としないMTP hidden射影を重ねる。** [HeadStart](https://arxiv.org/abs/2612.06227) の重ね方を `verify_record_post.inl` / `mtp_bind_record.inl::record_front` の `Rin→hn→fc_hidden→h2` へ。IDや次のexpertを予想せず、候補行を最低1行計算し不採択分を捨てる。KVは採択後。 | 1行のRは32 KiB。MMVQ分割が変わる場合の丸め、alias、最終headとの帯域競合、合流費と不要計算。第1集D01のID依存e2キャッシュとは別。 |
| D02 | **2段目draftだけ、routerが集中した場合にexpert 8→4。** [RIVET](https://arxiv.org/abs/2612.01990) → `mtp_bind_record.inl::record_rest`。MTP 1層の2段目だけ、実group/compute/combine数を下げる。targetとsharedはそのまま、ゼロ重みだけでは省けない。 | Q4_0の4 expert分は理論6.75 MiB/対象段、常駐量は変わらない。実際に2段目が起動した割合と全窓の採択・ms/確定token、JA/Code別。 |
| D03 | **2段目hiddenを初段ID確定前に作り、headを2列で一度読む。** [Make Every Draft Count](https://arxiv.org/abs/2602.21224) → `mtp_prefill_draft.inl::capture_round/capture_step`。ID注入に依存しない補助予測器を学習し、既存95,324行を2列一括headへ。通常のMTP本体をT>1実行する案ではない。 | Q6_K一走査の論理上限152.73 MiB。不要な2列目、初段公開とPLE先読みの遅延、連続受理を含める。語彙削減・低rankとは別。 |
| D04 | **同じ履歴に対し、訓練入力をtarget由来とdraft自己予測由来で混ぜる。** [HSM](https://arxiv.org/abs/2611.34092) → `mtp_prefill_draft.inl::capture_step` の `Rin_` に対応。detach設定は固定し、第4集D06の逆勾配を変える案と分離。 | 旧spec2ログでは不足。JA/Codeの2段目改善と初段退行を別計測、どちらか片側の改善だけなら学習を広げない。 |
| D05 | **MTP上位以外のexpertを小さい補償FFNで近似。** [DraftExpert](https://arxiv.org/abs/2607.24434) → `mtp_bind_record.inl::record_rest`。shared＋1位の実expertは維持し、残りの重み付き加算を共通FFNへ。target変更やexpert対統合ではない。 | 固定少数化のみ、補償あり、従来を比較。追加重みの読み込み費より受理回復が大きい場合だけ。D02とは加算しない。 |
| D06 | **MTPが確定済みtarget QSAの1層を、専用Qで参照。** [G-MTP](https://arxiv.org/abs/2611.25813) → `verify_record_qsa.inl` の確定pool / `mtp_bind_record.inl::record_rest`。未確定末尾はMTP自前、GDNは不使用。targetとdraft KVが同じだとは仮定しない。 | 時刻、RoPE、rotation、未来行漏れと巻き戻し。専用Qの学習、参照費・採択低下がcatch-up削減を上回るなら棄却。 |
| D07 | **suffix不一致時に、同一要求内の似た句末から1列だけ提案。** [AdaPLD](https://arxiv.org/abs/2606.05742) → `generate.cpp::sfx.propose`。確定句末の軽い表現で近傍を探す。現DraftSourceのID列とは別の対応表を使い、通常verifierを通す。 | 近義異文、短文での探索費、同要求/確定行の境界。ローリングハッシュや通常の同文一致に上積みがなければ棄却。 |
| D08 | **MTP初段をanchorとして離れたDF2後段を並列提案。** [DMTP](https://arxiv.org/abs/2611.37561) → `generate.cpp::draft_next` / `dflash2_runtime.inl::draft_launch/record_block`。二者択一ではなく、MTP初段ID＋残差をDF2側に渡す。 | 互換pack、両方の常駐・catch-up、絶対位置とanchorの整合が必要。spec3では後続1個で割に合わない可能性、cap超過で即終了。 |
| D09 | **タスクの例をtargetではなくdraftだけに表示。** [AsymSpec](https://arxiv.org/abs/2611.34010) → `mtp_prefill_draft.inl::prefill` / `mtp_bind_record.inl::record_rest` の別小KV領域。MTPは独立LMでないので対応するtarget由来Rも要る。実prompt・位置・PLEは不変。 | 例の生成・保存、ターゲットとの互換性、短文冒頭の受理を計測。eval例を学習・校正へ混ぜず、保持費が利得より大なら棄却。 |
| D10 | **確率サンプラーの各区間Top-Kを反復選出からradix境界へ。** [RadiK](https://arxiv.org/abs/2501.14336) → `sampler.cu::split_part_body` の4096語CTA。固定桁histogramとk位境界、選んだk件だけ現行順へ。従来案1-D10の区間上限で一部を再処理する方式ではなく各区間常にk件。 | sample k=32/64、±0・同点小ID・非有限・Philox、LDS/atomicと出力列・時間。greedy対象外。 |

## Q. 量子化表現・整数内積

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| Q01 | **Q4_K/Q5_Kのゼロ点補正で使う活性の部分和を出力行ごとに作り直さない。** [QServe](https://arxiv.org/abs/2405.04532) のW4A8整数演算分離をヒントに、`native_mmvq_quant_single.cuh::q4_q8_dot_impl` と `native_mmvq_il_kernels.cuh` の `dot2` を調査。32値のQ8_1につき、現lane対応の非隣接4値×2の整数和を4本、同じCTAの複数出力で再利用する。丸め済みFP16 `ds` の1本のsumには置換しない。 | まず保守的に4×int16＝8 B/ブロック追加。LOAD/LDSがDP4Aを上回れば棄却。scale・m・FMA順と同じ整数（最悪±1024）を保ち、実Swiftで到達する単一列・P2を個別確認。単純な融合や第4集の符号表ではない。 |
| Q02 | **ドラフトQ4_0の別グループ間にまたがる共分散でscaleと符号を一緒に選び直す。** [JointQ](https://arxiv.org/abs/2611.20384) → `terminal/tools/mtp_rt.py::quant_q4_0` の別オフライン候補。隣接する2×32値など限定し、同じ活性標本上の `X·ΔW` をFP16のscale丸め後に評価、影響する複数グループを同時再評価。第2集Q09の同一IQ3_XXS block内符号調整や第1集の固定コードscale蒸留とは別。 | 同一高精度原本が必要。形式・重みバイト・カーネル変更なし。同じ校正サイズで現Q4_0、独立group最適化、結合更新を比較。実holdoutの採択長に差がない、学習データへ過適合なら終了。 |

## S. トークン化・サーバー・端末

| ID | 原典とSwiftに加える操作 | 効く条件・最小反証 |
|---|---|---|
| S01 | **Qwen向け正規表現の前分割に、境界走査の短経路。** [Peek2](https://aclanthology.org/2026.acl-srw.10/) → `terminal/tools/strata_tokenizer.py` の `QWEN35_PATTERN.findall`。特殊語の外側だけ走査器で範囲を作り、曖昧区間は既存regex。第2集はcacheやタグ側、こちらは語の切り分け。 | Qwen2.5版をそのまま使わず、結合濁点・単独数字・改行・縮約・非BMPで境界とIDを比較。単発native CLIには不達、serve前処理時間のみ。 |
| S02 | **BPE missの文字列pair比較を整数pairに。** [Hugging Face tokenizers](https://github.com/huggingface/blog/blob/main/tokenizers-v1.md) → `strata_tokenizer.py` のcache/ignore_merges両miss。整数pair→(rank,出力ID)、作業域再利用、同順位なら左位置も比較。既存の長いpiece用heapだけの改善ではない。 | 63/64/65 byte、同順位・欠損merge・未知バイトの例外と全ID。初期辞書変換・起動RSSを含め、実missが少なければ見送り。 |
| S03 | **長い入力の末尾を編集した場合だけ、未完BPEの状態まで巻き戻す。** [Incremental BPE](https://proceedings.mlr.press/v306/jiang26l.html) → `strata_tokenizer.py::PromptEncoder`。特殊語の直後までに加えて、最後の未完piece内の限定状態を保存し差分再開。count用コピー省略とは別。 | plain区間変更、跨ぐ特殊語・regex再分割・語全体が語彙に直接当たる場合は破棄または再評価。全token ID、再利用byte、RAMとp95。 |
| S04 | **長いstop列を失敗リンクで逐次比較。** [Aho–Corasick参照実装](https://docs.rs/aho-corasick/latest/aho_corasick/enum.MatchKind.html) → `terminal/serve/server_parts/core.py::StopMatcher.push`。feed内の全完結→最小開始位置→指定順を維持、未完の最長末尾を保持。短い4件以下は既存で十分な可能性。 | abcd/bcの分割によって既存の観測結果が異なるので、同じfeed分割・tool/think flush・Unicode・重複接頭辞を対照。マッチャー起動込みで勝てなければ棄却。 |
| S05 | **長い非stringツール引数の閉じタグを差分で探す。** [vLLM Qwen parser](https://github.com/vllm-project/vllm/blob/main/vllm/parser/qwen3.py) → `terminal/serve/frontend.py::OutputParser._scan`。raw状態で閉じ候補まで差分と末尾だけ検査。曖昧入れ子・重複キー・finishでは元の解析へ。第2集の入力タグとは別。 | 16,384文字を4文字刻みで閉じタグなしなら累計33,562,624文字の候補走査/複製長（実時間ではない）。全切断点のevent列と確定args一致、通常短い引数で退行させない。 |
| S06 | **大きい単発GENの初回promptだけ固定共有メモリで送る。** [vLLM ShmRingBuffer](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/shm_broadcast.py) / [memfd](https://man7.org/linux/man-pages/man2/memfd_create.2.html) → `terminal/serve/server.py` から実際のnative Swift serve入口をcapabilityで交渉。int32配列は上限2 MiBの継承領域、pipeは世代/長さ。既出S07のBGEN差分とは別。 | ACK前に上書きしない。再起動/STOP/範囲外、実q4_liteハンドラ到達、短ID・既存差分には元経路。6桁ID×32,768ならCSV 229,375→131,072 B（合成、速度は未測定）。 |
| S07 | **切断を定期pollでなく世代付きwakeで通知。** [Python select/epoll](https://docs.python.org/3/library/select.html) → `server.py::_watch_client` と単発generate。Linux非TLSを先に。half-closeの通知だけでは切断と断定せず、確認して現所有者だけ取消。 | 長文の中断直後の再送、読者遅延、half-close、再起動で誤STOPゼロ。切断→DONEと次のTTFT。通常生成tok/sには数えない。 |
| S08 | **通常テキストSSEだけ再利用bytearrayへencode。** [msgspec encode_into](https://msgspec.dev/api) → `server.py` の通常delta。tool/usage/例外/LPは現行のまま。 | JA、制御文字、改行、[DONE] とflush順をバイト照合。依存とcopy、CPU/割当/P99。効果がなければ依存を足さない。 |
| S09 | **reasoning loop診断のn-gram窓を増分管理。** [Python deque/Counter](https://docs.python.org/3/library/collections.html) → `server_parts/base.py` / `server.py` の既定off経路。512 tokenごとの全文lower＋分割を、直近3万語の12-gram増減と2千語の評価に。 | 未確定語・文脈で変わる小文字・2048字周期・窓落ちと停止位置の一致。機能offでは効果0、RAMや判定が悪化なら見送り。 |

### 原理の重複を除外した結果（件数外）

- [FlashAttention split heuristic](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/heuristics.h#L16-L53) の形状別分割は `flash_splitkv_planner.hpp` と重なるため新案に数えない。ただし実HIPの幅2051では、64→128セルで3行時に部分和1,634,688→842,112 B・CTA198→102、1行ではCTA66→34となる理論差を確認。既存plannerを実経路へ結ぶなら、1行を巻き込む固定128を避ける。
- [HAG](https://arxiv.org/abs/1906.03707) を参考に、同一16個のPLE論理行のkey/value射影をまとめる案はH05の一意化→scatterと機構が近いため派生扱い。 `run_ple_block` のhidden/gate/historyは共有せず、in-placeのkey正規化前に元順へ戻す。実unique比を先に採る。

## 実行済み・GPUを使わない反証

- **M01：9行PLE履歴。** [現行snapshotの参照点](https://github.com/pengin0503/strata-RX7800XT/blob/bc537d047d77b74a62885e2ad7d23ec0ddf5ece5/engine/src/core/verify_record.inl#L349-L366) と [commitの参照点](https://github.com/pengin0503/strata-RX7800XT/blob/bc537d047d77b74a62885e2ad7d23ec0ddf5ece5/engine/src/core/verify_capture.inl#L318-L327) を確認。初期ID −9…−1、提案T=1…16、可能な群分割を全列挙し、採択0…Tで計**1,048,576通り**（採択1以上983,041通り）を独立再生したところ、追出しログ＋最終9行で正しい窓を復元。HISTORY=9・2048×4 FP32のT=3で退避書込み864→96 KiBは理論（768 KiB差/窓）。GPUの実memcpy件数・read/write・既存arenaの減少量は未確認。合成モデルではcommit値を採択数と置いたので、到達実装のオフセットを置き換える前に確認。

- **Q01：整数部分和。** 4,096語群＋全値−128／127の両極端から、レーン対応の4和ずつ計**16,392件**を `DP4A(0x01010101,…)` の符号付き整数モデルと直接和で比較し全一致。範囲−1024〜1016、int16に収まる。Q8_1のFP16 `ds` はグループ全体向けで4和を表現しない。GPUやFMA処理全体の一致、実速度は未確認。
- **Q02：独立量子化の反例。** 元2値(0.49,0.49)、同時入力(1,1)、候補各{0,1}では、独立の重み誤差最小(0,0)は出力の二乗誤差0.9604。結合候補(0,1)なら0.0004。簡単な反例で、Swiftの実分布に効果があるとは言えない。

- **K05：予測閾値の反例。** 完成8192ブロック・末尾0〜3の合成で、安定4件は短経路、score半減4件は候補不足、全同点4件は候補溢れ。**全12件のID一致のうち8件は従来経路へのfallback**。前回閾値を無検証で信頼しない。
- **M02：補充呼出の参照モデル。** 65,536 read・深さ256・部分発行なしで、到着束1/8/32に対し65,288 / 8,168 / 2,048回。従来はすべて65,288回。実SSDの完了束・IRQ・read bytesと速度は未確認。
- **投機候補の損益の向き:** 平均C ms/窓、L確定token/窓の基準で、追加費をΔC、確定数差をΔLとすると `ΔL > L × ΔC / C` のときだけ改善。例として仮のC=14.24 msで0.10 ms削れても、許容されるLの相対低下は約0.702%未満。実測ではなく、受理率のポイント差でもない。

### 実機での採否

[Swift A/B](../SWIFT_Q4LITE_AB.md) の同一資産、同じOS/VRAM条件。dispatch・到達形・実体のある露出待ちを先に確認。bit一致案は、尾部・tie・非有限・拒否後・state・再開を含めて比較。近似案は KLD ≤ 0.006、Needle 3/3、未学習JA/Code/長文、安定性、暗黙spillゼロ。tok/s、TTFT、P95、RAM/VRAM/pinned、PCIe/I/Oは別々に判断。prefixが長くても完全常駐・streamedは混ぜず、複数slotや別packの効果を単発に移さない。

### M01の参照計算（Node.jsまたは任意のJS実行環境）

```javascript
let n=0, commits=0;
for(let T=1;T<=16;T++){
 const ref=Array.from({length:T+1},(_,a)=>Array.from({length:9},(_,j)=>a+j-9));
 for(let mask=0;mask<(1<<(T-1));mask++){
  let live=ref[0].slice(),ev=[],lo=0;
  for(let hi=1;hi<=T;hi++){
   if(hi<T&&!(mask&(1<<(hi-1))))continue;
   const merged=live.concat(Array.from({length:hi-lo},(_,j)=>lo+j));
   ev.push(...merged.slice(0,hi-lo));live=merged.slice(hi-lo);lo=hi;
  }
  const joined=ev.concat(live);
  for(let a=0;a<=T;a++){
   for(let j=0;j<9;j++)if(joined[a+j]!==ref[a][j])throw Error("history mismatch");
   n++;if(a)commits++;
  }
 }
}
console.log(JSON.stringify({n,commits}));
```
