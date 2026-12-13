# Swift / RX 7800 XT：外部手法からの追加設計 第3集

**外部研究を参考にした追加39案。設計のみで、未実装・未計測。** 基準は [`6bd69ce`](https://github.com/pengin0503/strata-RX7800XT/tree/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e)。Linux / 9700X / 32 GB / gfx1101単体、native `strata` / `q4_lite` / Swift IQ3_XXS / PLE Q8_0 direct / `mtp-rt-q4` / 95,324 ID語彙。Linux displayのVRAM capは15360 MiB。swap・意図しないSSD spillは禁止。CPU/Dotの分析は実機性能の証明ではない。

[移植21項目](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md)、[次期21項目](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)、[第1集54案](SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md)、[第2集44案](SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md)、[Swift Super-LoRA](SWIFT_SUPER_LORA_LIGHTWEIGHT.md) を対照。外部の手法名だけでは候補に数えず、実際に変わる処理・Swift上の場所・棄却条件を記す。原典の速度値はSwiftの予測値に転用しない。

## 最初にふるいにかける候補

| 候補 | 実機を使わず先に確認 | 実機を使う段階 |
|---|---|---|
| K01 / K02 | QSAのscore・tie・末尾・丸めを参照と照合。K01の中間領域上限、K02の除外率を合成/実トレースで評価。 | streamed長文と完全常駐を分け、選択・全prefill・decodeを別計測。 |
| G09 | SwiftがH11Pを実行する構成か確認。128符号×parityのpacked値を全列挙し、ビルドでLDS・VGPRの差を見る。 | occupancyの段が実際に変わるか、増えた命令がTTFTを逆転しないか確認。 |
| D01 | 同じcaptureを全分布と圧縮targetの2方式で保存。対象部分のbyte数と保留データ損失を比較。 | 確定token当たり時間を実機で評価するのは、候補重みを作った後。ログ圧縮自体は学習時I/O。 |
| M08 | dependencyの欠落・重複・spin回数を負荷別にCPUで再現。 | 部分常駐の混在時だけ、PCIe/GPU側と重ねたP95を測る。 |

## G. GPUのタイル・I/O・計算分割

| ID | 外部手法とSwiftへの翻案 | 先に確認すること・棄却条件 |
|---|---|---|
| G01 | **H11P downの出力を協調storeに変える。** [CUTLASSのepilogue設計](https://docs.nvidia.com/cutlass/4.3.4/media/docs/cpp/efficient_gemm.html) にならい、`engine/src/prefill/moe_fused_iq_hip_h11p.cuh::native_h11p_kernel` の最終K消費後、空いたLDSで結果を転置して連続float4で書く。前回の無効load省略やDm容量の削減とは別で、出力バイト総量は同じ。 | D16 offから。端数、各laneの奇偶、barrierとbit一致。store transaction減をLDS同期・VGPRが相殺するなら棄却。 |
| G02 | **同一expertのfeature tileを近接実行。** [Tritonのgrouped order](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) を、同H11Pの `p=w/NFB, fb=w%NFB` に翻案。1 expertが128行タイルを複数持つ大prefillだけ、同じfeature blockの複数pをまとめる。別expertには跨がない。 | 旧IDとの全単射、activationsの再読とweightのL2 hit、整列計算を含め判定。少数tokenやexpert分布が散っている場合は無効。 |
| G03 | **短文QSAで4 queryの同じK/VをWMMAタイルにまとめる。** [FlashAttention-2](https://arxiv.org/abs/2307.08691) の作業分割を参考に、`qsa_prompt_attn_wmma.cuh::prompt_attn_wmma_body` で、Swiftの16:2ではKV head当たり8 query headなので連続2 query×8頭を1組の16行に詰める（元のコード注釈の12は別geometry）。QSA選択省略とは別で、attention本体のK/Vを共有する。 | 末尾32セルや未来マスクは最大値計算にも入れない。queryごとのscaleと因果性を比較し、VGPR・並列性・TTFTで判定。 |
| G04 | **packed Kを片側waveで読み、復号前に交換。** [AMD RDNA3 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) のfragment複製要件に合わせ、`qsa_prompt_attn_wmma.cuh` で両半waveが同じ2断片をloadする部分を片側1行ずつに分け、packedレジスタを相互交換。 | 実メモリ命令・VGPR・TTFT・欠損末尾を比較。現行が既に同一ラインにcoalesceされ、shuffleの方が高ければ棄却。 |
| G05 | **次K・現Vのloadを別のWMMA計算へ重ねる。** [FlashAttention-3](https://arxiv.org/abs/2407.08608) の原理のみ。現在先読みするrow IDに加え、同ファイルで次Kの16セルを現P·V前、現VをQ·K側へ。Hopper命令を要求しない。 | VGPR spill、waitcnt、元順の出力、TTFT。隠れていないglobal-memory待ちが減らなければ棄却。 |
| G06 | **online maxが不変の有限行は再scale係数を1にする。** [FlashAttention-4](https://arxiv.org/abs/2603.05451) の再scale削減を、同ファイルで厳密なmax不変のときだけ。wave全行が不変なら係数loadも短縮。閾値による近似は採らない。 | exp2(0)がもともと軽い場合や、分岐損が大きければ棄却。FMAの結合を変えず、既存の丸めを保持。 |
| G07 | **長さが混ざるslotの実在するQSA chunkだけを詰める。** [FlashInfer](https://arxiv.org/abs/2501.01005) の不均一バッチ計画を `qsa_decode_attn.cu::qsa_decode_attn_slots` / `qsa_decode_attn_kernels.cuh` へ。矩形gridから有効(row,chunk)のprefix表を作り、同じstep幅の全層で再利用。 | merge_v2向け。固定graphポインタと未初期化tailの不参照を検証。1 slotは従来、batchのばらつきが小さいか計画費が勝つなら棄却。 |
| G08 | **QSA decodeが1 chunkのとき部分和の書戻しとmergeを省く。** [vLLM PagedAttention](https://github.com/vllm-project/vllm/blob/v0.6.3/vllm/attention/ops/paged_attn.py#L108-L126) の分割なしパスにならい、`qsa_decode_attn.cu` / `qsa_decode_attn_kernels.cuh` で全行の幅≤64と既知の場合だけ、CTA内の正規化で直接出力。 | 幅63–65・空・全mask・±0・graph再生を比較。幅判定のGPU→host同期が必要なら棄却。前回のmerge後段融合とは違い別mergeを消す。 |
| G09 | **IQ3_XXSの符号表をparityで分解。** [T-MAC](https://arxiv.org/abs/2407.00088) の分解LUTを参考に、`moe_fused_iq_hip_h11p.cuh` の7bit＋偶数parityの128×uint4表を、parity復元と4bit×2の既存16×uint2表に変更。対象表2,048→128 Bの見込み。 | 全128パターンでpacked half一致。二重lookups・popcountと実occupancyを含め、prefillが遅くなるなら棄却。CPU向けT-MACの実装そのものを移植する案ではない。 |
| G10 | **複数expertの端数をCTAの独立wave群に詰める。** [MegaBlocks](https://arxiv.org/abs/2211.15841) のdroplessブロック疎分割を同H11Pのtail専用へ翻案。空waveを別expertの小タイルへ割当、異なる重み・scaleは混ぜない。旧G11は無効rowのload省略のみ。 | GUペア、slot、合成順を保つ。端数の実比率・追加dispatch・準備とTTFTを計測し、H11Pが発火しない場合は効果ゼロ。 |

## K. 長文・QSA選択・KV

SwiftのQSAでは完成4セルのpooled key、4頭×128次元から得る `Σ ReLU(q·k)`、未完tail・選択幅・tie/時系列順が契約。外部の通常attention用ページ選択とは目的関数が異なる。以下は実装も結果の外挿もしていない。

| ID | 外部手法とSwiftへの翻案 | 先に確認すること・棄却条件 |
|---|---|---|
| K01 | **QSAスコアを分割し、上位候補だけマージ。** [StreamIndex](https://arxiv.org/abs/2605.02568) → `prefill_init.inl` の `m.sel_scores`、`prefill_run_qsa.inl` / `qsa_select_common.cuh::block_topk_kernel`。全score行列を持たず、キー方向の分割ごとに完成4セルblock上位513と未完tailを別管理。第1集G12はID側の寿命、こちらはscore幅。 | 同じFP32演算順・セルtie・端数0/1/2/3でID完全一致。64K以上でscratch減と速度が確保されないなら棄却。 |
| K02 | **QSAスコアを厳密な上下界で枝刈り。** [Quest](https://arxiv.org/abs/2406.10774) の成分min/maxを、`verify_record_qsa.inl::qsa_block_scores_long` / `qsa_select_common.cuh::block_scores_kernel` のpooled keyに応用。完成16〜64行の群ごとにQSAの全頭ReLU和を丸め込みで上界化。実採点した候補で下界を作り、上界が厳密に閾値未満の群だけ省く。 | 等値・tail・非有限・巻き戻しで汚れた群は厳密評価。既存shadow Questの固定ページ予算ではない。IDの差1件でも棄却。上界が緩く全群を読む場合も不要。 |
| K03 | **検証窓の先頭queryで候補順を一度作る。** [PIVOT](https://arxiv.org/abs/2607.24593) → `verify_record_qsa.inl`。完成済み共通prefixだけ先頭queryをproxyに採点し、各行を再採点。新規block/tailは常に元規則。厳密版はproxyを閾値の初期化にのみ使い、残りはK02で認証。 | 後続の仮説queryを前の行の候補選択に混ぜない。未認証の候補限定は別の近似案。棄却後の先頭出力、recallと全検証時間で判定。 |
| K04 | **完成過去区間を因果IVFで束ねる。** [AttentionIndex](https://arxiv.org/abs/2611.02508) → `prefill_run_qsa.inl` / `verify_record_qsa.inl` の `idx_pooled`。完成区間だけcentroid/postingsを固定、可変末尾は全走査。元の4頭scoreで候補を再評価。索引世代を明示する。 | 後続tokenで過去の索引を動かさない。クラスタ半径で未探索を保証できなければ近似とし、複数Needle・反復コード・日本語で測る。構築・間接read・索引RAMが勝てば棄却。 |
| K05 | **前QSA層の選択を次QSA層の先読みだけに使う。** [Multi-layer Indexer](https://arxiv.org/abs/2611.03768) → `verify_record_qsa.inl` / `kv_stream.cu::resolve_body`。途中のGDN層中に次層の予測ページを小バッファへ。次層本来の選択と照合したものだけ採用し、不確定ページ・別slot・旧世代は除外。 | 次層のselectionやCLOCK犠牲選定を変更しない。実トレースで層間一致率、無駄PCIe、expert転送との競合を測り、streaming P95悪化なら棄却。 |
| K06 | **host-only選択KVはCPUで部分attentionし、GPU結果とマージ。** [HGCA](https://arxiv.org/abs/2507.03153) / [Mosaic](https://arxiv.org/abs/2605.07719) → `verify_record_qsa.inl` のresolve手前と `qsa_decode_attn.cu::attn_merge_v2_kernel`。現行と同じ選択IDのhost側を9700Xで計算し、局所最大・分母・重み付き和をマージ。 | 16頭×256のQとFP32出力だけで往復約32 KiB、別に統計・ID・同期あり。小さなmissでは不利。CPU expertと競合するため高miss・余力ありのみ。演算順やexp差に品質ゲートを適用。 |
| K07 | **GDNの確定済み更新因子を複数窓にまたいで保持。** [DeltaLog](https://arxiv.org/abs/2608.15533) → `verify_record.inl::gdn_step_norm_multi` / `verify_capture.inl::gdn_commit_layers`。基底FP32状態と短い `(g,k,delta)` を持ち、行列を毎回書き戻さずS·q/S·kを計算。既存は入力再生、前回G01は同一窓のみ。 | 採択分だけ公開、flush/parkで時系列適用、conv履歴は別管理。L=2/4/8で長い生成・拒否・境界後の累積誤差とflush P99を測る。 |
| K08 | **checkpointのない途中分岐を近似GDN再生で開く。** [Tail-Replay](https://arxiv.org/abs/2608.30310) / [SuffixReplay](https://arxiv.org/abs/2609.33477) → `conversation_cache.hpp::best` / `conversation_state_snapshot.inl::conversation_snapshot_restore_prefix`。共通prefixのQSA KVを使い、GDNだけ直近anchorから再構築。PLE/conv/可変QSA末尾・MTP整合状態は保持。 | 近似専用で厳密cacheに入れない。仮に30層×2048 FP16値×512 tokenなら約60 MiBの履歴費。再分岐時の誤差と容量・TTFTが現行checkpoint再読より不利なら棄却。 |

## M. MoE・ホスト転送・スケジュール

| ID | 外部手法とSwiftへの翻案 | 先に確認すること・棄却条件 |
|---|---|---|
| M01 | **CPU/PCIe分担で「何個」だけでなく「どのexpert」を選ぶ。** [HeteroMoE](https://arxiv.org/abs/2611.40668) を参考に `engine/include/strata/core/expert_source.hpp::PcieModel::pick` / `expert_pool_dispatch_multi` を拡張。現行のmiss個数と重なり時間のモデルに、expertごとの担当行数ntとGPU追加費を加え、fused CPU帯域/演算の境目を扱う。 | 同じmiss数でもntが待ち時間の残差を説明すること。判断時間込みP95、CPU/GPU演算順の品質差で比較。`--pcie-frac 0` や全常駐には効かない。 |
| M02 | **cold待ち中に独立slotだけ1層進める。** [Bevy](https://arxiv.org/abs/2611.04794) の考え方を `verify_batch_run.inl::Verifier::run_slot_rows` / `commit_slot_prefixes` で検討。別要求の全hit行だけ先行し、同じ層で再合流。既存のbatch admissionや前回M12の同一要求内expert先行とは別。 | 複数要求専用。GDN/PLE状態、乱数、commitをslot分離し待ち上限を設ける。重み再読・graph分割/再捕捉・P99の悪化が勝てば棄却。 |
| M03 | **expert常駐統計を採択・棄却別にする。** [AcceptMoE](https://arxiv.org/abs/2608.02989) の採択確率の観点のみ。 `engine/src/program/generate.cpp` のusage/adaptで、採択行と棄却側だけの観測を分ける。ターゲットが使うexpertは制限せず、棄却の測定費用もゼロにしない。verdict前に配置更新しない。 | 単なる学習型配置ではなく、投機がusageを汚す場合のみ。棄却率別にmiss待ち/確定tokenと昇格往復を測り、追跡費または反復棄却の待ち増が勝てば棄却。 |
| M04 | **境界帯expertのGUだけ常駐、downを後から重ねる。** [MoEpic](https://arxiv.org/abs/2509.08342) の部分常駐を `iq_kernels.cu::native_expert_layout/native_expert_grouped` / `verify_record_post.inl::grouped` で検討。最熱expertは丸ごと、境界帯のみGU/downの参照を分離。routing確定後downだけ固定上限stagingに送り、GU中に隠す。 | 先読み予測・量子化・nibble mirrorの再掲ではない。同VRAMで既存CPU経路よりH2D/待ちが増えれば棄却。全常駐では不要。 |
| M05 | **小T・全hitではexpert group化をバイパス。** [Expert Bytes, Kernel Bandwidth](https://arxiv.org/abs/2610.34440) を参考に `verify_kernels.cu::resident_plan_kernel` / `verify_record_post.inl::grouped`。節約する読み出しよりgroup生成・間接参照が費用になる形状を既測表で選び、1 token×1 expertで直接slot参照。 | D2H判定・二重dispatch禁止。T=1–3別、combine順、plan異常、graph種類とverify全体を比較。前回M09のrouting整列高速化ではない。 |
| M06 | **動的昇降格が割に合わない層を停止。** [SRP/SCH](https://arxiv.org/abs/2505.16056) → `generate.cpp` のusage/adapt / `online_router_hotset_tracker.hpp`。同容量で最良固定セットと理想的に先読みできる仮想cacheをオフライン比較し、差が乏しい層の昇格処理を停止。 | oracleは実行時に使わず、話題が変わったら再開できる因果的な条件を設ける。hit率は速度予測でない。JA→コード切替で露出待ち増なら戻す。 |
| M07 | **非resident expertの和集合が小さい独立slotを同じbatchへ。** [Expert Activation Patterns](https://arxiv.org/abs/2604.23150) の知見を `verify_batch_run.inl::Verifier::stage_batch` / `expert_pool_dispatch_multi` に翻案。既に待機中のslotの層別sketchを使う。M02の層先行ではなくbatch境界だけ。 | 最古優先、待機延長禁止、graph種類を制限。原典の多ノード成果は流用しない。P99・再capture・CPUのmulti処理込みで悪化なら棄却。 |
| M08 | **CPU expertをspin待ちから完了駆動へ。** [oneTBB continue_node](https://www.intel.com/content/www/us/en/docs/onetbb/developer-guide-api-reference/2023-2/continue-node.html) の依存完了通知だけを `engine/src/kernels/cpu/pool_dispatch.inl::ExpertPool::dep_task` に適用。mode 7の既存依存を維持し、最後のGU workerが量子化を一度だけ行い、down区画をready bitsetで公開。待つworkerは別GUへ。追加workerやTBB依存なし。 | 全worker数で二重実行・欠落・停止とmemory orderを検証し、CPU miss数×nt別にspin cycles/P95。元のspinが僅少でqueue操作が相殺するなら棄却。 |
| M09 | **既存PLE slabをio_uring固定バッファとして比較。** [liburingの固定バッファ登録](https://github.com/axboe/liburing/blob/master/man/io_uring_register.2) / [read_fixed](https://github.com/axboe/liburing/blob/master/man/io_uring_prep_read_fixed.3)。`engine/src/platform/direct_file.cpp::DirectFile::submit_batch` は現在Linux native AIO＋eventfdに対応。`ngram/ple_reader.cpp::slot_buf` の既存slabだけを固定登録し、ページ集合と発行順は変更しない。 | 新規slab・SQPOLLなし。pin上限・登録失敗時はAIO、未完了の登録解除は禁止。部分submit・短読・close/wakeを照合。CPU cycles/read、露出P95、TTFTで負ければ棄却。全RAM hitには無関係。 |

## D. MTP・蒸留・安全な検証

| ID | 外部手法とSwiftへの翻案 | 先に確認すること・棄却条件 |
|---|---|---|
| D01 | **蒸留ログの教師分布をTop-128＋残余に。** [Offline Top-K KD](https://arxiv.org/abs/2608.03796) を `engine/include/strata/core/mtp_distill.hpp::Capture::commit` / `terminal/tools/mtp_distill.py::objective` に翻案。95,324×FP32＝381,296 B/例を128組のIDと確率＋残余質量へ。予測側は全行で分母を計算し、tailはひとつの区分としてKLに残す。前回D11の不変基底重複削減とは別。 | 固定温度、Q8_1入力などの費用は別。全分布ログと保留のJA/Codeの連続受理・SSD書込み量を比べ、tail内順位を失う損が大なら棄却。推論速度には数えない。 |
| D02 | **draft headで位置ごとに連続した候補行だけ射影。** [DynaSpec](https://arxiv.org/abs/2510.13847) を参考に `mtp_bind_record.inl::record_rest` / `mtp_q4_packed.cuh::project_argmax_prob`。固定95K行は維持し、hiddenから少数のクラスタ区間を選ぶ。特殊IDを常設し、低確信なら全量。要求別の語彙ファイル切替ではない。 | 最初はgreedy・固定窓のみ。元のIDでtie、全語彙targetは変更しない。subset内softmaxの値をそのまま確信に使わず、分類/間接アクセス/再実行費込みで判定。 |
| D03 | **ターゲットが選ばなかった次点から1トークン補う。** [Token Recycling](https://arxiv.org/abs/2408.08696) の再利用を `verify_record_post.inl::pick_head` / `spec/draft_policy.cpp::choose_hybrid` へ。確定prefixで観測された上位候補だけを要求内表へ入れ、MTP末尾に1提案。BFS木も、採択済み本文だけのsuffixも用いない。 | 拒否後の履歴や別要求は封じる。過去に生成されなかった遷移の回収、全logitの読戻しが不要か、区切り記号の衝突率で棄却。 |
| D04 | **異なる深さのtarget情報を初段draftだけに渡す。** [EAGLE-3](https://arxiv.org/abs/2503.01840) の特徴融合を `mtp_bind_record.inl::record_front` の `Rin_→fc_hidden` に翻案。確定した行から中間層2点の小射影だけを取り、既存targetとMTPを凍結して補助射影を学習。木構築や全HC保存は行わない。 | 隠れ状態を得る追加処理・バッファ寿命を含む。未知会話で初段一致や確定token当たりのmsが改善しなければ棄却。 |
| D05 | **確率生成で固定2段をまとめて検証。** [Block Verification](https://arxiv.org/abs/2403.10444) を `engine/include/strata/core/spec_prob.hpp::spec_verify_row` / `verify.cpp::Verifier::run` へ。既存の行独立min(1,p/q)ではなく、原典のprefix重み・採択長・補正分布を扱う。p,qは実際のpenalty/top-k/top-p/min-p/温度の後。 | マスク付きNULL、suffix、点質量混合、可変停止、greedyには適用しない。極小語彙を全列挙し出力**結合分布**・ゼロ確率・EOS・巻戻しを比較。旧残差処理をそのまま流用しない。 |
| D06 | **サンプリングで実際に使う分布の重なりを学習。** [Acceptance-Aware Draft Training](https://arxiv.org/abs/2609.24150) → `mtp_distill.py::objective` / `sampler.cu::spec_draft_sample`。逐次到達を考慮した分布重なりΣmin(p,q)に適合させる。既出のgreedy順位蒸留とは別。語彙外q=0でteacherをsubsetへ再正規化しない。 | spec2旧ログだけでは不足。top-k境界の学習近似と検証を分離し、温度別の現行検証・総時間でA/B。D05との効果は足さない。 |
| D07 | **長文draftで「直近＋重要な遠方」を読む。** [RIFT](https://arxiv.org/abs/2610.31098) / [SparseSpec-L](https://arxiv.org/abs/2607.27735) を参考に `verify_record_qsa.inl` の確定行選択を位置IDに要約し、`mtp_bind_record.inl::record_rest` の `window_ids` に限定数を足す。target KV/GDNは流用せずdraft自身のKVを読む。 | 先は全draft KV保持から、VRAM節約は主張しない。不確定・上書き済み・未来セルは禁止。重要箇所を再訪する長文や選択費込みで負けるなら棄却。 |
| D08 | **冗長なdraft expert対を一つの物理expertに。** [M-SMoE](https://arxiv.org/abs/2310.01334) → `mtp_load_bind.inl::MtpDrafter::load` / `mtp_bind_record.inl::record_rest`。ルータ傾向と出力類似性で選んだ少数対をgate/up/downの中間ニューロン対応を揃えて統合し、論理IDは維持。物理的に同じ場合だけ重みを合算。 | 十分な原本とloader拡張が前提。targetは不変。回収したVRAMをexpert常駐に使っても受理長低下で負けるなら棄却。 |
| D09 | **候補源の起動前に確定token数を予測。** [SpecRouter/ReFit](https://arxiv.org/abs/2612.00644) → `spec/draft_policy.cpp::choose_hybrid` / `CostLearner`。target最終hiddenの小予測器でMTP・suffix・直接の確定数を見積もり、既存のコスト表と合わせ1経路だけ起動。depthのEMA変更ではない。 | 学習時は同じprefixから各経路を真に再生。MTP省略後のKV追い付き費を含め、再開できない形状は除外。D2H同期や別タスクの退行が勝てば棄却。 |

## Q. 量子化・資産変換

| ID | 外部手法とSwiftへの翻案 | 先に確認すること・棄却条件 |
|---|---|---|
| Q01 | **SwiGLUのup側とdown列に相殺するスケールを焼き込む。** [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html) のactivation/weight間のスケール移動を `engine/src/kernels/cuda/iq_kernels_expdec_quant.cuh` の `silu(gate) * up → Q8_1 → down` に適用。gateは不変、up出力を軸別に割り、downの入力列に同じ係数を掛ける。第2集Q06は**置換**、こちらは**再スケール**で同一グループ内の突出値だけをならす。 | 元重みの来歴を確認できるドラフトexpertだけから、係数1・2のべき・自由実数を比較。非線形gateの手前には適用しない。再量子化で生じる総誤差と受理長を分離し、別ソースのcode/JAでms/確定tokenが勝たなければ棄却。 |
| Q02 | **HC downの一部に疎な高精度残差を残す。** [SqueezeLLM](https://proceedings.mlr.press/v235/kim24f.html) / [SpQR](https://arxiv.org/abs/2306.03078) のdense+sparseを、`engine/src/core/native_dense.cpp` / `kernels/cuda/rdna_gr.cu` の帯域律速行列の小集団に限定。既存Q8の主成分に対し、感度の高い数要素のBF16差分をgroupメタデータに持ち、最終加算に寄せる。単にテンソルをQ8/Q6に振り分ける案でも、第2集Q10の可逆整数符号化でもない。 | 永続BF16副本を残さず、差分のidx・境界タイル・復号・loadを含めた容量で比較。既存HC Q8の品質・性能制約を再試験。dotのCPU誤差評価→実機一層→長文へ進み、残差が密になるかroundが遅くなったら棄却。 |
| Q03 | **HC downの量子化残差を少数基底で補う。** [SVDQuant](https://arxiv.org/abs/2411.05007) の低ランク成分への外れ値分離を小さなHC downだけで検証。学習LoRAを足すのでなく、元BF16と圧縮候補との差をSVDし、FP16低ランクの基底射影を1入力について一度だけ計算、元のrow群で共有する。Q02の要素残差とは別方式で、互いの効果は足さない。 | 原典は拡散モデルで、Swiftへの効果は未検証。rank 2/4/8のCPU holdout→1層、追加FMA/起動・全体帯域差・再帰後のKLDを比較。短い局所誤差だけ改善、別launcherが支配、あるいはBF16レベルの品質に届かなければ棄却。 |

## 実機に持ち込む前の判定

- **厳密案:** 同じビットを求める場合は、出力に加えて更新する状態・tie・NaN・短い末尾・拒否後の継続・snapshotを検査。計算順を変えるだけでもFP32/FP16の結果は変わり得る。確率生成はtarget verifierの残差分布を守り、乱数消費順が同じかとは分ける。
- **近似案:** KLD ≤ 0.006、Needle 3/3、安定性、意図しないspillゼロを最低ラインに、JA/Code/長文の保留セットで同分布に近いことを確認。固定ログのteacher replayは順位付けに使えても、未観測の分岐やGPU時間は証明しない。
- [既存のSwift A/B手順](../SWIFT_Q4LITE_AB.md) に準拠。cold/温、短文と16K/32K、完全常駐とstreamed、単発と複数slotを切り分ける。実際のdispatchがある場合だけ、tok/s、TTFT、p95、露出待ち、VRAM/RSS、pinned、read/writeとswapを記録。原典のGPU・batch構成・モデルの結果は初期値に使わない。
- **移植対象から除くもの:** [FlashAttention-3](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) のTMA/WGMMAやネイティブFP8による性能値は[RDNA3 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/)の根拠ではない。[Sarathi](https://www.usenix.org/conference/osdi24/presentation/agrawal) の複数同時リクエストの改善をユーザーの単発速度には換算しない。[FlexGen](https://proceedings.mlr.press/v202/sheng23a.html) の大バッチや全面SSDオフロードも前提外。作業の分割・依存関係の考え方だけを参照する。

### 優先案のソース入口

- G03: [`engine/include/strata/core/geometries/q4_lite.hpp`](https://github.com/pengin0503/strata-RX7800XT/blob/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e/engine/include/strata/core/geometries/q4_lite.hpp)
- G09: [`engine/src/prefill/moe_fused_iq_hip_h11p.cuh`](https://github.com/pengin0503/strata-RX7800XT/blob/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e/engine/src/prefill/moe_fused_iq_hip_h11p.cuh)
- K01: [`engine/src/prefill/prefill_init.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e/engine/src/prefill/prefill_init.inl)
- D01: [`engine/include/strata/core/mtp_distill.hpp`](https://github.com/pengin0503/strata-RX7800XT/blob/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e/engine/include/strata/core/mtp_distill.hpp)
- M08: [`engine/src/kernels/cpu/pool_dispatch.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/6bd69ceb958c8e8f9f3887cb3b45bddcea1af22e/engine/src/kernels/cpu/pool_dispatch.inl)
