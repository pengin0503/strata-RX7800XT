# Swift / RX 7800 XT：外部手法からの追加設計 第4集

**追加38案の設計。未実装・実機未計測。** ソース基準 [`5d30fe1`](https://github.com/pengin0503/strata-RX7800XT/tree/5d30fe1fb2ee19730c509fdf5beb94495a54deaa)。Linux / Ryzen 7 9700X / 32 GB / RX 7800 XT (gfx1101)、単一GPUのnative `strata` / `q4_lite` / Swift IQ3_XXS / PLE Q8_0 direct / `mtp-rt-q4` / MTP語彙95,324 IDを優先。現行記録のheadやsample設定を勝手に切り替えない。Linux displayのVRAM capは15360 MiB、swapと意図しないSSD spillは不可。

[Swift移植21項目](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md)、[次期21項目](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)、[第1集54案](SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md)、[第2集44案](SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md)、[第3集39案](SWIFT_ASTRA_EXTERNAL_METHODS_WAVE3_2026_12_14.md)、[137案の採否](SWIFT_ASTRA_137_CANDIDATE_REVIEW_2026_12_14.md)、[次工程の参照検証](SWIFT_ASTRA_137_REFERENCE_GATES_2026_12_14.md) と照合。論文の実績とSwiftへの翻案は区別し、外部GPUの倍率は移さない。

## 先に試す順番

1. **D02：長文MTPのQスケール。** 学習やフォーマット変更が要らず、長さ・窓の記録だけで適用条件を確認できる。段別の受理と総時間が改善しないなら即終了。
2. **D01：低ランクhead。** 95,324語を削ると語彙外に逃す失敗が混ざるため、語彙は維持。先に既存Swift draftのhiddenをオフラインで再生し、Q6/Q4両基準に勝てそうなrankだけ実機候補へ。
3. **K08／M01：意図した長文メモリ境界の候補。** K08はstreamedのprefill→decodeだけ、M01はCPU miss＋Q8_Kだけ。対象経路が出ない通常短文の記録には効果を計上しない。
4. **H02／Q01：CPUで早期棄却できる案。** H02はFP32の丸め差が既にあるため実モデルの再帰状態トレースから。Q01は実 `qh` の頻度を数え、圧縮余地のない形式にはkernelを作らない。


## H. GDN・Hyper-Connection・再帰計算

| ID | 外部手法とSwiftで変える処理 | 早い反証と棄却条件 |
|---|---|---|
| H01 | **3行verifyの出力を、状態を書き進めず一括で求める。** [TreeWY](https://arxiv.org/html/2608.20961v1) の鎖に限定した考え方を `verify_kernels_gdn.cuh::gdn_step_split_kernel<true>` のn_keep=nullへ。K·S₀/Q·S₀と3×3因果三角解で出力を得る。木・確定delta保持は導入せず、commitは従来通り。 | split出力があるn=2/3とn=1 fallbackの同じ初期stateで採択ID・出力とcommit後を比較。通常Tでの実dispatchがない、追加内積込みで負ける、丸めによる許容外の差なら棄却。 |
| H02 | **GDN prepの16行直列逆行列を8×8ずつ並列計算。** [cuDNN Linear Attention](https://arxiv.org/html/2611.36424v1) の三角逆行列を `kernels_gdn_hip_wmma.cuh::gdn_wmma_prep_kernel` へ。対角A/Dを別に解き、左下は−D⁻¹CA⁻¹。第2集H10–H12の共有、表、圧縮とは別。素直なループ数では1920→1472積和/16行（2つの8×8密積を含む。ISA・待ち時間は別）。 | T端数・極端gateで逆残差、最終stateとprep+scan総時間を確認。gfx1101 WMMA実発火時だけ、順序変更は品質検証枠。 |
| H03 | **GDNの長文1件をhead内の時系列方向へ分割。** [FlashQLA](https://arxiv.org/html/2611.32039v1) を参考に `gdn_wmma_scan_kernel` の16行直列ループを大区間化。初期状態0の結果Bと遷移Aから境界をAS+Bで接続。既存splitはV列方向。減衰の切り捨てなしで比較。 | 16K/32K、非零初期stateで各境界・最終state・要約の演算/VRAMと総時間。巨大なA要約が有利さを消す、またはquad経路のみなら見送り。 |
| H04 | **GDN verifyの同列4部分和を1 wave内に配置。** [AMDのHIP reduction](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.2/tutorial/reduction.html) を `verify_kernels_gdn.cuh::gdn_step_split_kernel` へ。4 waveで32列を共同処理する配置から、1 waveで8列×4行群。同列のK・出力部分和を、順を保ったshuffleで集約する。第2集H03はHC側。 | n=2/3とn=1 fallbackで数値、K/Qの配布とloadの非連続化、barrier待ちと実帯域。LDSを減らしてもround差がなければ棄却。 |
| H05 | **HCの潜在軸を対応する行・列ごと刈る。** [FLAP](https://arxiv.org/abs/2312.11983) の変動ベース枝刈りを `rdna_gr.cu::rdna_gr_down/up_body` に翻案。SiLU後の変動×up列ノルムで低感度の潜在32次元を選び、down行・up列を同時除去。平均差はsigmoid前に補いinjectは温存。 | 8192幅、BF16、対応する2行列なら理論1 MiB/箇所。1層holdoutからmixed・KLD、loaderと別形状の費用を含める。単純なHC量子化ではなく近似の構造変更。 |
| H06 | **HCの出力ゲートで低変動の連続タイルだけ固定。** [mHC経路の介入研究](https://arxiv.org/html/2609.05309v1) は動機のみでSwiftはSinkhornではない。`rdna_gr.cu::up_body` でstream×連続16列の実加重残差が小さいsigmoid行を定数化し、対応up行を省略。down・injectと4本の残差は変更しない。 | 全層一律禁止。JA/Code/長文別に十分まとまったタイルがあるか、mixedと採択に偏りがないかを評価。H05は潜在幅、こちらは出力側で別。 |
| H07 | **verify側の因果畳み込みで3時刻を1 threadで回す。** [causal-conv1dの更新カーネル](https://github.com/Dao-AILab/causal-conv1d/blob/main/csrc/causal_conv1d_update.cu) を `verify_kernels_gdn.cuh::gdn_conv_ab_kernel/gdn_conv_l2_body` に翻案。非commitでt_begin=0・単一slotのVだけ。4 tap窓をレジスタ内でずらし、確定時の履歴更新は不変。 | channel当たり論理参照は入力12→6、重み12→4の想定（DRAM転送ではない）。従来の乗算/加算順とhのbit、CTAが減る影響を含む総時間。 |
| H08 | **GDN splitの最後に完了したCTAでnorm/Q8まで。** [CUDAの終了検出サンプル](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/2_Concepts_and_Techniques/threadFenceReduction) の手法を `verify_kernels_gdn.cuh::gdn_step_norm_multi` に翻案。各headの4 CTAが公開後に最後の1つだけ128列norm・sigmoid・任意Q8を実行。単一CTA一体型への置換ではない。 | device-scope release/acquire、slot/graph世代別counter、非spinが必須。並行replayのstale検出、n≥2実dispatch、atomic/末尾待ち込みで負ければ棄却。 |

## K. 長文QSA・KV・会話再開

| ID | 外部手法とSwiftで変える処理 | 早い反証と棄却条件 |
|---|---|---|
| K01 | **QSA prefillでQ·Kだけ整数WMMAにする。** [SageAttention](https://arxiv.org/abs/2410.02367) と [LLVM AMDGPU builtins](https://clang.llvm.org/docs/AMDGPUBuiltinReference.html) → `qsa_prompt_attn_wmma.cuh::prompt_attn_wmma_body`。Qを頭×64次元ごとにINT8化して既存KコードとIU8 WMMA、INT32へ貯めた後にscale。P·Vとindexerは従来。 | ±128を保守的に見ても64値の積和上限1,048,576でINT32内。符号形式・実ISA、QK誤差、変換込みTTFT・KLD/Needle。INT8機能名やCUDA実績だけで採らない。 |
| K02 | **cold Kを時間方向に同一チャネルで量子化。** [KIVI](https://arxiv.org/abs/2402.02750) → `kv_q8.cu::kv_append_q8_kernel` / `kv_stream.cu::stage_cold_kernel`。Kだけ連続32確定tokenでscale共有、Vはtoken内。回転や昇降格は変えず量子化軸を比較。 | 8ページの確定済み群だけ。未完・未来を混ぜない。同byte Q4_64対照のK誤差、KLD/Needle、4セル読みのscale増を測り遅ければ棄却。 |
| K03 | **parked会話間で完全一致のKV断片を共有。** [PagedAttention](https://arxiv.org/abs/2309.06180) → `ConversationBuffer` / `ConversationKv`。完成済みの不変断片を同世代または全byte検証後に参照共有。書き込み・exchangeの前に該当断片だけ複製し末尾は私有。第1集K08の復元DMA省略とは別でRAM所有を減らす。 | A→B→A、親破棄、並行分離、pending完了とdigest、peak RAM。一致機会が少ないか参照管理費に負けるなら棄却。 |
| K04 | **parked会話の追出しを再計算費/実解放量で調整。** [When Fancy Eviction Fails](https://arxiv.org/abs/2609.28870) を対照に `ConversationCache::drop_oldest` / `oldest_evictable_bytes`。単発を先に戻す試用列、同程度の古さなら再計算ms/解放byteが小さい順。既存の再開先選択・checkpoint新設とは別。 | pin/guardと見積・実追出し同一性。長会話＋単発の時系列holdoutでLRU比の総再計算/P95が改善しないなら棄却。 |
| K05 | **複数slot間で同じ64セルのK/Vロードだけを共用。** [Hydragen](https://arxiv.org/abs/2402.05099) → `qsa_decode_attn.cu::qsa_decode_attn_slots`。共通prefix全体でなく、系譜・KV・順序が一致する実選択chunkだけ。Q・max/分母/和・merge順はslot別。 | 最初に実選択の完全一致chunk率。単一slotは対象外、探索込みで遅い・ID/出力差なら見送り。 |
| K06 | **近接queryで同じKを読むならhalf展開を1回だけ。** [Sieve](https://arxiv.org/abs/2612.11674) → `prefill_run_qsa.inl::STRATA_SEL_OVERLAP` / `qsa_prompt_attn_wmma.cuh::i8_to_h`。完全常駐prefillで重複KのINT8コードを無scaleのhalfへ一度展開し、有界領域で共用。V側とscale、ID順は従来。 | 4/8/16行の実重複率、halfの2倍幅と書戻し、TTFT。K01の整数経路とは競合し、効果は合算しない。 |
| K07 | **streamed KVのCLOCKを2 bit寿命にする。** [AVSG](https://arxiv.org/abs/2609.37538) の寿命管理だけを `kv_stream.cu::resolve_body` に翻案。参照bitを飽和寿命にし、同roundの複数行hitは1回加算。保護・全圧時の強制割当を維持。同容量で第1集K04の層別配分とは別。 | 実トレースの反復・走査を混ぜ、miss byte・P95・被害slot探索回数。参照漏れ・誤復元・追加atomicで逆転なら棄却。 |
| K08 | **最後のprefillが既に持つ完成KVページを最初のdecodeへ引き継ぐ。** [MFlashKV](https://arxiv.org/abs/2612.09588) の局面間引継ぎのみ。 `prefill_run_qsa.inl` の `m.stage` 再利用前に、最終query群の選択済みページを空きslotへD2Dし `layer_qsa_kv.inl::qsa_kv_resolve` の初回missを減らす。streamed INT8、SSD・学習は不要。 | 既にwarm・空きなし・cold圧縮型は除外。stageの完了と世代、TTFT＋先頭8 token、無駄PCIe/D2Dを測定。第3集K05の層間ではなく同層のprefill→decode。 |

## D. MTP・DFlash2・生成候補

| ID | 外部手法とSwiftで変える処理 | 早い反証と棄却条件 |
|---|---|---|
| D01 | **ドラフトheadを全95,324語のまま低ランク二段射影へ。** [SlimSpec](https://arxiv.org/abs/2605.10453) → `mtp_bind_record.inl::record_rest/project_draft_head`。95,324行は削らず2048→r→95,324に置換して学習。r=256の係数は195,223,552→24,927,232（12.77%、型・pack除く）。残差LoRAや部分語彙とは違いhead自体を置換。 | Q6_Kとpacked Q4の両対照で採択・中間再量子化・2起動込みms/確定token。係数比を速度と数えず未知JA/Codeで判定。 |
| D02 | **MTPのQだけを実際に見える鍵数で校正。** [SharpDraft](https://arxiv.org/abs/2610.05106) → `mtp_bind_record.inl::record_rest` のnorm/RoPE後 `qcur_`。window/floorで可視の鍵数に応じてscale、選択IDやtargetは不変。 | 絶対位置だけで強めない。窓飽和やfloorを跨ぎ、注意集中・距離別採択を確認。長文で効かず短文退行なら棄却。 |
| D03 | **コード全文の編集再出力で元文のカーソルを再同期。** [EfficientEdit](https://arxiv.org/abs/2506.02780) → `program/generate.cpp` の `sfx.propose` / `spec::propose_from_sources`。挿入・削除後に固有行へ同期して非変更区間を通常窓で提案。採択でのみカーソル前進。 | 重複行・字下げ・BPE境界を含め完全な通常verifyを維持。既存AutoSAMに対し未知コードのms/確定tokenが足りなければ棄却。 |
| D04 | **明示schemaの構造が決まる箇所だけ候補源へ。** [GaaD](https://arxiv.org/abs/2611.28349) を同じ候補ディスパッチに翻案。JSONキーや定型記号列を文法状態から予測し未使用行に提案。無検証採択は流用せず、全候補をgreedyの通常targetで検証。 | 文字列が確定してもtoken境界は別。escape、鍵順、BPEと巻戻しでの出力差ゼロ、既存MTPとの比較で追跡費が勝つなら棄却。 |
| D05 | **draftサンプルの温度を候補マージ後のmargin×段で選ぶ。** [Draft Calibration](https://arxiv.org/abs/2611.33111) → `sampler.cu::spec_draft_merge_kernel` の `sampled_probs_warp` 前。既存固定温度とは別。選択時に用いたqをそのままverifierへ渡す。 | normalized qのgate top、固定窓、suffixなしから。極小語彙で結合分布が一致し、定数温度最適値より未知JA/Codeの重なりと時間が勝つ場合のみ。greedy対象外。 |
| D06 | **MTPの次段誤差を初段の連続状態へ戻す。** [FACT](https://arxiv.org/abs/2611.23463) → `mtp_prefill_draft.inl::capture_round/capture_step` の `mtp_select(R_→Rin_)`。spec3を学習側で模し、離散IDに勾配を通さず2段目から初段連続残差へ。同じlossでdetachの有無だけ比較。 | spec2旧ログは不足。重みやlossを同時に変えず、保留で第2提案の連続採択と未知会話時間が伸びなければ終了。 |
| D07 | **DFlash2の学習tapを中間状態用に圧縮。** [SpecZip](https://arxiv.org/abs/2611.35534) → `generate.cpp::df2_tap_dump` から派生する別学習形式、`dflash2_runtime.inl::record_context`。PCA＋分散別量子化を一律量子化・fcへの射影折り込みと比較。教師logitの圧縮とは別。 | 現在のprompt同値テスト形式は変更しない。実学習時だけ、同容量で保留採択と総書込量。推論速度には数えない。 |
| D08 | **DFlash2ブロックの後半予測に、左側のhiddenの軽い補正を加える。** [XPress](https://arxiv.org/abs/2608.02438) → `dflash2_runtime.inl::record_block` の `fn_` の出力。ヘッドとselectorへ同じ補正結果を渡す。既存df2_selectと通常のcausal attentionとは対照を分ける。 | 後続位置から前に情報を漏らさず、2案目以降の回収と追加費。補正が後段受理を伸ばさないなら棄却。 |
| D09 | **DFlash2の非採択末尾hiddenを次窓のMASKにだけ再利用。** [ReTrace](https://arxiv.org/abs/2608.29748) → `dflash2_runtime.inl::draft_launch/record_block`。絶対位置と訂正後の確定側に揃え、ゲート付き加算。拒否KV・IDは確定側へ入れない。 | 全採択・先頭拒否・巻戻し・別要求、古いhiddenの無効化。重なる有用行が少ないか費用が上回れば棄却。D07–D09は別の互換pack/学習素材が要り、標準MTPの成果へ合算しない。 |

## M. MoE・PCIe・PLE

| ID | 外部手法とSwiftで変える処理 | 早い反証と棄却条件 |
|---|---|---|
| M01 | **CPU expertが使うQ8_KをGPU側で作り、FP32の代わりに送る。** [EchoMoE](https://arxiv.org/abs/2611.22215) の通信表現の着想を `verify_record_ffn.inl::doorbell_publish_res` / `expert_source_adapter.inl::expert_pool_dispatch_multi` に翻案。CPU miss・GU入力Q8_K・Hadなしだけ。2048値の8192→8×292＝2336 B/行（同期/metadata外）。GPUのQ8_1流用は不可。 | `q8k_avx2.inc` の最大絶対値同点・±0・丸め・bsumsと全byte一致。早いdoorbellを遅らせる費用を含めP95を比較し、帯域が元々隠れていれば終了。 |
| M02 | **よく同時に必要なPLE行を同じ物理ページに置く。** [HyperPage](https://arxiv.org/abs/2611.16149) → `ngram/ple_reader.cpp::PleReader::issue`。cache miss後の共参照トレースで同じ4 KiBへ集めた別資産と論理ID索引。Swift q4_liteは128値/行、Q8_0は136 Bなので余計なpage headerがなければ30行＝4080 B。元GGUFは維持する。 | 固定順30行の対照と未知会話を比較。同じ論理出力、物理read枚数、索引RAMとSSD追加容量・生成費。ソースの旧170 Bコメントを使わず実行時assetを確認。 |
| M03 | **PLEの孤立missだけサブページdirect read。** [Linux statx/DIOALIGN](https://man7.org/linux/man-pages/man2/statx.2.html) → `platform/direct_file.cpp::DirectFile::open` / `PleReader::issue`。bufferとoffset/lengthの整列制約を別に評価し、対応FSだけ512 B予定の小readへ。密な要求は従来ページ単位。 | 136 B行でも境界を跨ぐ場合は複数セクタ。FS/kernelが不明・未対応なら既存。発行syscallではなく実ディスクread bytes/待ち/短読/エラーを見て差がなければ棄却。 |
| M04 | **唯一のcold expertだけ内部をCPU/GPUで分ける。** [HeteGen](https://arxiv.org/abs/2403.01164) → `expert_pool_dispatch_multi` / `verify_record_post.inl::native_expert_grouped`。512中間軸を256ずつ、GU行＋対応down列ごとに分割。GPUへは半blob、CPUからは部分出力1行。既存のexpert整数個の分担・GUのみ常駐と別。 | ブロック境界、Had設定、合算順の品質を確認。転送と合算込みP95で従来CPUのみ/GPUのみの良い方を超えなければ棄却。 |
| M05 | **冷expertの微小gateで対応up行の読込みを省く。** [CATS](https://arxiv.org/abs/2404.08763) → `native_expert.cpp::native_gu_rows_impl` / `iq_avx512.cpp::iq512_fused_gu_rows`。1 tokenのCPU missだけ、gateを先に求め小さいSiLU出力のup行を読まず0。expert数とdown形状は変えない。 | 融合解除を含むCPU層時間。大きいupとの積をgateだけで見落とさないか、外れ値・JA/Code別KLD/Needle。品質悪化や読込み差なしで棄却。 |
| M06 | **複数expertのupに共通低ランク基底。** [SLBF](https://arxiv.org/abs/2610.09342) → `verify_record_post.inl::native_expert_grouped` / `native_gu_rows_impl`。境界expertのupのみAₑBで近似、同じtoken入力のBxを共有しAₑへ分岐。ドラフトexpert同士の統合やHC残差とは別。 | 元IQ3比で基底＋係数＋scaleの総量が減り、同時選択頻度がある群限定。rank不足・再構成誤差と保持率・総時間で棄却。 |
| M07 | **CPU expertのdown用Q8_Kを256値の完了単位で先に作る。** [ggml Q8_K参照](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) の独立ブロックを `pool_dispatch.inl::ExpertPool::dep_task` へ。512値の両方を待って1 workerで量子化する代わりに各256値の最後のproducerが先に作り、両方揃ってdown。待ち方式を変える既存3-M08とは別。 | d_act=Q8_K、回転/dumpなし。release/acquireの設定と故意の片側遅延、全byte/出力一致。追加atomic・不均衡込みspeedが不利なら棄却。 |
| M08 | **CPU担当の先頭連続expertだけ、部分出力を1行に合成して返す。** [DeepEPの局所reduce参照](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/utils/refs.py#L179-L250) → `expert_pool_dispatch_multi` / `native_moe.cu::combine_k10_vec4`。重み既知の窓で先頭から連続2枠以上がCPUなら元の初項乗算→rank順FMAでprefix合成しGPUで続行する。途中や末尾では使わない。 | 2048×4×(m−1) B/該当tokenの理論削減。先頭連続頻度、初項の丸め、±0/FTZ/非有限と全bitを比較。CUDAとCPUのFMA/加算まとまりが異なる経路には適用不可。 |
| M09 | **H11PのGPUタイル端数だけCPUへ。** [Alcor](https://arxiv.org/abs/2612.16088) のhot expert内token分担を `prefill_run_moe_prep.inl` / `native_h11p_kernel` に翻案。例えば129行の同じexpertでは128 GPU、最後の1行だけCPU。既存expert丸ごとのCPU化、第3集G10のGPU内相乗り、M04の中間次元分割とは別。 | fused内のroutingは現状CPU-shareとそのまま併用不可。RAMの安定複本、端数通知、元slot復元が前提。同期・Dm FP16解除・算術差込みでTTFT/品質が勝たなければ棄却。 |

## Q. 量子化・LoRA・重み表現

| ID | 外部手法とSwiftで変える処理 | 早い反証と棄却条件 |
|---|---|---|
| Q01 | **Q6_K packed headの上位ビット面だけを可逆辞書化。** [ZipServ](https://arxiv.org/abs/2603.17435) のlane並列復号の考え方を `engine/src/kernels/cuda/native_mmvq_packed.cuh::native_q6_k_packed_kernel` の `qh` へ。32個の32 bit wordごとに頻出4個＋bitmap＋生例外。offset付きの独立tile、計算時にレジスタで復元。第2集のBF16指数差とは対象・符号化とも別。 | 128 Bの元tileに対し最小モデルは辞書16＋mask4＋offset4＋ceil(hit/4)＋4×miss B。hitが6以下では利得なし。実 `qh` を先にCPU集計し、低い圧縮率・indexと展開で失う帯域・VGPR増なら終了。look-upは各bit一致、Q6_K全体の圧縮率とは別。 |
| Q02 | **同形状LoRAの凍結射影を共通化し、層ごとはベクトルのみ学習。** [VeRA](https://arxiv.org/abs/2310.11454) を参考に、`scripts/mix_lora_merge.py` の通常に独立した因子と別形式で、初期は同形状の少数GDN dense（同一input幅・行マッピング）だけ。入力の二段射影は消えないが、同じA/Bを層ごとにVRAMへ持たない。既存Super-LoRAは能力の統合、第2集Q04は異なるAの入力共有であり別。 | 学習可能パラメータではなく終端VRAM、追加の乗算と起動、JA/Codeの品質を同rank/同コストで比較。native Swift loader/dispatchがその形式を使えない場合はCPU設計止まり。巨大rankが必要なら棄却。 |
| Q03 | **量子化コードと小さい補正を交互に合わせるhead変換。** [LoftQ](https://arxiv.org/abs/2310.08659) から、対応する高精度原本のあるターゲットheadだけで、ベースQ5_K/Q6_Kの丸めと小rank残差を交互に解く。 `engine/src/core/native_head.cpp` / `engine/include/strata/kernels/lm_head_lora.hpp`。事後SVDのHC案や通常のタスクLoRAとは異なる。 | 現行Q6_K、Q5_Kのみ、事後rank補正、交互更新の4対照。同一GGUF来歴、実装で異なるhead形式や補正が到達するか、全語彙のKLD/Needleとmsを確認。補正でvhead/packedの高速経路を失う場合は総時間で棄却。 |
| Q04 | **小さい射影だけでtrellis符号の有効性を先に試算。** [QTIP](https://arxiv.org/abs/2406.11235) の隣接コード間でbitを共有する形式を `terminal/tools/mtp_rt.py::quant_q4_0` の別対照で研究。変えるのは一律scaleや精度配分ではなく符号列。元BF16が追えるドラフトdenseの1枚・activation再生から、同容量のQ4_0誤差より意味のある差がある場合のみgfx1101 decode設計へ。 | 実装なしで合成／保留activationsの誤差と符号のrow独立性を確認。CPU基準で差なし、タイルの接頭依存でランダムrow検証が重い、またはCUDA命令が前提なら見送り。 |

### 既存案からの派生（新規件数外）

- [KVSeal](https://arxiv.org/abs/2611.40469) の可逆圧縮を、完成済みQSA索引 `layer_qsa_kv.inl::st.idx_pooled` のFP32指数に応用する案は、第2集Q10の指数差圧縮に近い。索引の追記・巻き戻しと有界escapeは新たな制約だが、今回は別件として加算しない。32K×10層で索引約40 MiB、指数8→4 bitの削減上限約5 MiB。まず既存Q10の実分布評価が通ってから派生を検討する。

## 数字の読み方・A/B

- **Dotで行った補助計算のみ:** Q01の辞書/bitmap/例外は合成512タイルで元の32-bit word列と一致。擬似ランダム例は辞書付き137 Bで、元の128 Bへfallbackする。4値だけの対照は32 B。実Swiftの `qh` もGPUの復号費も未確認。Q02の例は30層・2048→4096・rank 16・FP16の因子/スケール本体だけで、独立5,898,240 B、共通443,328 B。これは形式の容量であり、同じ品質が得られるという意味ではない。
- **H02の参照計算:** 合成16×16の単位下三角行列を各振幅128例、計384例で直列対8+8分割と比較。FP32相当で最大要素差は振幅0.125で 2.98e-8、0.5で 2.38e-7、ストレス1.5で 1.53e-5。**数学的に等価でも丸めは一致しない**ことを確認。実gate分布、HIPのFMA、長期状態は未検証。
- [Swift A/B](../SWIFT_Q4LITE_AB.md) の資産/条件を一致させる。16K/32Kと64K以降、cold/温、steady token/sとTTFTを区別。実dispatchと露出待ち、p95、VRAM/RSS/pinned、PCIe、read/write、swapを記録。最初は候補1つ。
- 厳密な案は同点・非有限・末尾・rollback・再開を含む状態比較。数値/モデル変更はKLD ≤ 0.006、Needle 3/3、別のJA/Code/長文、安定性を要求。合成データの結果を実機採用根拠にしない。外部実装のCUDA/PTX、TMA、複数GPU、WSLやクラウドGPUを必須とする版は無条件には採らない。
- [前回の参照検証](SWIFT_ASTRA_137_REFERENCE_GATES_2026_12_14.md) のPLE遅延経路は引き続き、転送性能計測より先に確認。第3集QSA分割統合は前回の最優先を維持し、今回の新規件数に含めない。
