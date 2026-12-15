# Swift / RX 7800 XT：追加の最適化設計 第2集

**追加44案の設計のみ。実装・モデル変更・実機計測なし。** 基準ソースは [`828ae12`](https://github.com/pengin0503/strata-RX7800XT/tree/828ae1294fa806558c47ee17c6ffc040c1a19ac7)。対象は Linux、Ryzen 7 9700X・RAM 32 GB・RX 7800 XT / gfx1101、単体GPU、native `strata` (`q4_lite`) + Swift IQ3_XXS GGUF + PLE Q8_0 direct + `mtp-rt-q4`、95,324 ID語彙。swap・意図しないSSD spillなし。主目的は実ユーザーの応答開始・生成完了・メモリ余裕。それぞれ改善点が異なるので、負荷や経路をまたいで速度を合算しない。

[移植21項目](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md)、[次期21項目](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)、[前回の54案](SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md)、[Super-LoRA](SWIFT_SUPER_LORA_LIGHTWEIGHT.md) を対照。前回と同じ分岐やテンソルに触れる場合でも、変える計算・所有権・データ移動が独立しているものだけを掲載。候補は採用済みの機能ではなく、条件付きの設計仮説。

## はじめに絞る候補

1. **長文：H06/H07。** LDSが32 KiBをわずかに超えるGR kernelと、使われないFP32書き出しをそれぞれ狙う。先に実dispatchと読み手を確認。H06の占有率とH07の書き出し量は別指標で、組み合わせるのは単独効果確認後。
2. **冷起動：R01＋R04を別々に。** プロファイル転送が支配的な冷起動と、ヘッダ解析コストが見える温起動を分ける。起動だけの変更をdecode tok/sには含めない。
3. **可逆圧縮とLoRAの量子化誤差：Q10とQ03。** Q10はBF16の指数が狭いタイルだけを可逆圧縮し、まずCPUでeligible率を確認。Q03はLoRA向け。 学習やランク増をせず、同じLoRAの量子化後の誤差を下げられるかをCPUで先に選別できる。Swift nativeへのロード検証ができなければ推論候補には昇格しない。
4. **体感：S03/S11。** 実機なしでもtoken countと表示の完全一致を起点に計測できる。GPUでなくホストやUIが律速するときだけ効く。


## H. Hyper-Connection・dense kernel・graph

Swiftのこの経路は4-streamのsigmoid GR。別モデル向けのSinkhorn最適化は適用しない。H10–H12はgfx1101でchunked/MMA GDNを実行する場合のみ。quad経路では対象外。特記がなければ `engine/src/` 相対。

| ID | 提案・着手箇所 | 検証と棄却条件 |
|---|---|---|
| H01 | **HC upの全CTAで繰り返す係数生成を1回にする。** `kernels/cuda/rdna_gr.cu::up_body`。2048幅÷16列の各CTAで同じRMS、8分割partialの折り畳み、SiLUを再計算する。BF16 T=3でdown→up間に小さな係数表を生成する。既存の量子化・2段/グリッド融合とは別。 | FP32 FMA順とRの別名参照を保存。追加launchとL2読込みを含め実dispatchの短縮がなければ棄却。 |
| H02 | **Q8出力をCTA内32列で確定する。** 同 `rdna_gr.cu` の `q8_tail`。2 CTAのfence＋atomicを、1 CTAが16列を2巡してLDSでまとめる方式へ。汎用 `gr_up_q32_kernel` の単なる有効化ではなくRDNA split-K向け。 | QFUSE時だけ。Q8_1 scale/sum/丸め順が一致し、CTA数半減・spill損の影響を上回ること。 |
| H03 | **HCの4チャネル積和をwave内でまとめる。** 同 `up_body`。4×4 laneを同waveに配置、2列/waveで従来と同じ順にshuffle集約し、共有配列と最終barrierを除く。 | QFUSE off、BF16 T=3限定から。散在load/storeを増やして遅くなるなら棄却。H02とは独立に測定。 |
| H04 | **HC down末尾の余ったwaveをRMS和へ使う。** 同 `rdna_gr.cu` のT=3/LR=256。4 inject行だけの末尾CTAでは2 waveをinject、他もRMS和に使う。従来順の二乗和を維持し、通常CTAの特例を外す。 | 新規launchを増やさない。既にコンパイラが同等に削減していないか確認、末尾とbit一致・P95で判定。 |
| H05 | **MTP batchのSwift 256×8 routerを2発で処理。** `core/mtp_bind_record.inl` は現状T>1かつ512×10のみ一括GEMV＋top-k。Swiftにも既存256×8 multiを選べるようにする。前回G05の順位選択アルゴリズムは変えない。 | 複数slot向けで単発MTP改善は保証しない。tie・NaN・重み和を全行照合。複数行の実dispatchがなければ保留。 |
| H06 | **GR upmixのLDS paddingをXOR配置で不要に。** `prefill/kernels_moe_qsa.cuh::gr_upmix_kernel` の `sB[4×16][256+8]` は33,792 B。半精度8値単位で行依存XORを使い32,768 Bへ。既存のグリッド順swizzleとは別。 | LDS容量だけで見ると2 CTAの余地が出るが、実occupancyはthread/VGPR/bank conflict次第。WMMA断片のbyte/出力一致とprefillで判定。 |
| H07 | **mixer出力の使われないFP32副本をstoreしない。** `prefill/kernels_gr.cuh` / `kernels_moe_qsa.cuh` / `prefill_run.inl`。tapなしの該当mixerで後段GDN/QSAが `mixed_h` または `mixed_bf` しか読まない経路。FFN側はCPU等の消費者を維持。 | 幅2048×16,384×40層が全て対象なら論理store上限は5 GiB削減（実VRAM/DRAM差ではない）。poisonで読者漏れを検証し、TTFTが改善しなければ棄却。 |
| H08 | **prefill GDN alpha/betaを1回の射影＋epilogueに。** `prefill/prefill_helpers.inl` / `kernels_gdn_base.cuh`。32行射影2本を64行WMMAとし、dt/softplus/sigmoidをepilogueに寄せて `m.ab` の往復を減らす。既存T2-2はdecode MMVQ。 | 非有限・閾値20前後・長い再帰状態を比較。演算順が変われば厳密案とせず、品質ゲートへ。起動数だけの評価は不可。 |
| H09 | **prefill RMS+RoPEの全行LDSを省く。** `prefill/kernels_moe_qsa.cuh::rms_rope_rows_kernel`。decodeにある手法をprefill固有の二乗の丸め・block sum・mRoPE式を保って適用。相方の値を上書き前にreadし、registerからstore。block sum内の同期は残す。 | 128/256次元、in-place alias、RoPE表fallbackを照合。再ロードのコストが同期削減を超えるなら棄却。 |
| H10 | **GDN prefillの同じQ/K head内積をwave間共有。** `prefill/kernels_gdn_hip_wmma.cuh`。HV=32、HK=16の該当経路では2 waveが同じQ·K/K·Kを再計算する。1 waveで作った2×16×16個のFP32結果をLDSに置き、β・decay以降はvh別。 | 追加2 KiBとbarrier、他wave待ち込みで判定。末尾と長文の再帰状態一致が必要。前回G01はdecode検証後の再生で別。 |
| H11 | **GDN prepで求めたdecay表をscanで再利用。** 同ファイルのprep/scan間に、最後の行との差の指数とprefix指数を2×16 FP32で保存し、scanの列別expと一部prefix再計算を省く。 | split/非splitを別々に試し、T mod 16、端数、丸め、scratch増を確認。exp節約を転送が上回れば棄却。 |
| H12 | **GDN一時領域の2枚の下三角だけを詰めて渡す。** 同ファイルのtp。片側を反転して16×17個に詰め、scanで構造上のゼロを復元。対象領域は512→272要素で、エンジン全体のpeakではない。 | 端数・非有限時は従来を維持、alignmentと別名の競合、アドレス算術、実peak/速度で判定。H11と一体で計上しない。 |
| H13 | **全verify graphのupload待ちをまとめる。** `core/verify_pipelined.inl` / `verify_capture.inl`。 `capture_all` で全形状を個別uploadして即同期する代わりに、NoEvict内だけ保持したまま順序付きにuploadし最後に同期。shape別cacheの再掲ではない。 | 遅延した失敗・OOMで既存初回launch fallbackを維持。効果はcapture_all時のTTFTと初回P95のみで、steady-state tok/sは対象外。 |

## Q. モデル資産・量子化・LoRA

| ID | 提案・着手箇所 | 検証と棄却条件 |
|---|---|---|
| Q01 | **同寿命のnative dense行列を整列slabに束ねる。** `engine/src/core/native_dense.cpp` の行列ごとの `cudaMalloc` をdevice・format・寿命が同じ範囲でまとめ、offset表を計画と割当で共用する。重みのバイト列は変えない。 | 冷起動の確保時間・実VRAM余白・使えるexpert枠を測定。HIPの現行allocatorで差がなければ棄却。既存コメントの別GPUでの粒度は採用根拠にしない。 |
| Q02 | **raw token embeddingだけ、頻出行の小さなVRAM表へ。** `engine/src/core/native_head.cpp::NativeEmbed` の全host／全VRAMに加え、元token IDを維持した物理rowの間接参照。cold行はhost、hot行はdevice。前回D01はMTP射影後の値、こちらはターゲット/prefillも通る埋め込みそのもの。 | 全IDの行バイトが一致。PCIe・TTFTの改善から失うexpert容量と二重表の費用を引いて判断。 |
| Q03 | **Q8_0 LoRAの因子をランク空間で回して丸めやすくする。** `scripts/mix_lora_merge.py::_equalize_q8_factors` の対角補正/ALSとは別に、少数のGivens回転 `R` を選び `(B Rᵀ)(R A)` の量子化後誤差を低減。丸め前の積は同じでランクや推論演算は増やさない。 | 現行Q8_0補正との同ランク比較。holdout劣化・再現不能・有意な誤差低減なしで棄却。Swift nativeでのロード互換とベース整合は別途必要。 |
| Q04 | **GDN QKV/Z用LoRAを共同右基底へ圧縮。** `mix_lora_merge.py::_reconcile_fused_qkv_gate` / `_compute_pair_svd_slices`。同一入力の複数出力で既存Aが異なる場合も、出力方向に組み合わせて共通の右基底を求める。現行の同一A流用・テンソル単体KnOTSとは別。 | 共通基底でランクが膨らむ、QKV/Zの片方が劣化、Swiftで共有dispatchできない場合は棄却。近似圧縮であり、等価とは仮定しない。 |
| Q05 | **MTP dense Q4の起動時二重保持をやめる。** `engine/src/core/mtp_load_bind.inl` / `mtp.cpp` のdense変換では元Q8をGPUに載せてからQ4領域を追加する。等しい丸めのcompact packと型付きoffset表をオフラインで作り、必須BF16/F32や未対応だけ残す。現在のhead-only記録条件とは別のarm。 | Q4全バイト・ドラフトID・共有slot・未変換fallbackを確認。ホスト読込みとデバイスpeakを分け、二重保持が解消しないなら棄却。 |
| Q06 | **SwiGLUの出力振幅で量子化グループを並べ替える。** `terminal/tools/mtp_rt.py` / `iq_kernels_expdec_quant.cuh`。十分な精度の元重みがあるとき、振幅の近い成分をQ8_1の32要素グループに集めるよう、expert gate/up行とdown列を一対一に同じ置換で動かし最終Q4化。Wave32向けrepackや精度の再割当とは別。 | 最初はドラフトexpertのみ。再量子化損、発火分布の偏り、holdoutの採択や総速度の退行で棄却。元重みがないときは無理に再量子化しない。 |
| Q07 | **ドラフトheadの共通成分を引いてからQ4_0化。** `mtp_load_bind.inl::make_q4_head`。全行から共通ベクトル `c` を引くと非量子化では全logitから同じ `c·x` が引かれるだけ。32列ごとに中央値等を比較し、量子化後の近接順位の崩れを減らす。推論時に加算を戻さず、前回D14のID別biasとは別。 | ターゲットは変更しない。最初は絶対logitを判断に使わないdraft greedy専用。capture CRCを更新し別会話で採択と速度を確認。変換誤差が増えれば棄却。 |
| Q08 | **厳密vhead二段選別の残差上限をブロック別に。** `engine/src/kernels/cuda/vhead_bitplane.cu` の1行全体のboundを256列区分 `Σ norm(r_b)·norm(x_b)` にする。`W−Wscreen` の実残差と演算丸めを保守的に含め、証明できないときは全評価。 | 現行Q6_K入口は4≤T≤16かつlogit dump・head LoRAなし。argmax/tie/非有限一致と第二段の残存タイル、メタデータ量を比較。一般head高速化の標語だけの再掲ではない。 |
| Q09 | **IQ3_XXSの形式を変えず活性誤差で合法符号を選び直す。** `engine/src/quant/dequant.cpp` の格子ID＋符号。高精度原本と活性が得られるexpertだけ、256重みブロック内で `x·ΔW` の誤差を見ながら合法な近傍へ補正。ビット数・カーネルは不変。 | 原本由来が検証できない場合は保留。同サイズの基準とKLD、稀なexpert、長文で比較し品質低下なら棄却。 |
| Q10 | **HC BF16を精度を落とさず12 bitで運ぶ。** `terminal/tools/iq_pack.py` / `engine/src/kernels/cuda/rdna_gr.cu`。256要素タイルで指数幅≤15のものだけ、符号＋仮数8 bitはそのまま、基底指数＋4 bit差分にする。他のタイルは生BF16。registerで復元し、恒常的な二重常駐は避ける。既出のHC Q8/Q6とは違い、形式は可逆。 | 適格タイルは512→384 B（索引・padding前）。まず実重みの指数分布を走査、全bit roundtripと同じFMA、VGPR/復号込みのroundを検査。圧縮率が低い、read分岐やprefill scratchで相殺される場合は棄却。 |

**先に確かめる反例（件数外）:** [Q6_K bitplaneの残差境界](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/engine/src/kernels/cuda/vhead_bitplane.cu#L376-L431) は、符号付きの項に非負の丸め誤差項を足してから二乗する。合法な要素 `d_all=1.015625, sc=127, v=28` では `d_sub=128.984375, d_q=129, c=-2`。現式の要素値の絶対値に安全係数を掛けても約257.691、一方screenとの差の絶対値は258.4375。したがってこの式だけでは一般の上限を証明できない。**実機で誤ったtokenを確認したわけではない。** Q08の前に残差と演算丸めを覆う上限を証明し、不能なら全行評価へ戻す設計にする。

## R. 起動・RAM・pinned転送

| ID | 提案・着手箇所 | 検証と棄却条件 |
|---|---|---|
| R01 | **起動時のexpert profile fillを2面パイプラインに。** `engine/src/program/generate.cpp` のprofile fillと `expert_cache.cpp::fill_slot_blocking`。既存先読みは残し、HIPで1 blobずつ同期する転送を `fill_slot_queued_parts` 等の有界stagingへ。前回M11が扱うprefill時のDMA集約とは別。 | 部分転送・失敗、slot CRC・profile→slot・tail guardを検証。DMA完了前はslot非公開。cold READY時間とpeak pinnedの両方を比較。 |
| R02 | **起動時に二度と読まないモデル範囲だけを段階返却。** `expert_source_pin_complement.inl`。主に部分常駐HIP向け。既存CUDA統合GPUの全常駐後のdropとは別で、メモリ圧迫時の一括DONTNEEDの代わりに、最終消費済みのcleanな全ページのみ。RAM側補集合・借用復元・共有ページ・未完DMAが使う範囲は除外。 | read_bytes、major fault、MemAvailable、初回prefill P95。再読が増え、圧迫を減らせなければ棄却。 |
| R03 | **CPU専用repack scratchを非pinnedに分ける。** `weights.cpp::WeightTable::load` のDMA出力2面とCPU変換scratchを一緒にpinしている箇所。DMA出力はpinのまま、GPUが決して読まないscratchだけpageableへ。 | 変換なしには無関係。最大約4 MiBはpin削減の概算でRSS減ではない。変換後の全バイトとpinned不足時の挙動・READYを確認。 |
| R04 | **不変GGUFヘッダを起動内で共用。** `engine/include/strata/artifact/gguf_reader.hpp::GgufFile::open`。既存キャッシュhitでもvector/mapをlock下でコピーする処理を、検証済みメタデータの不変共有へ。payloadのmapping寿命は別管理。 | 先頭4 KiBとサイズが同じ差し替え、別世代、起動途中の失敗をテスト。warm起動やheap peakに差がなければ棄却。 |
| R05 | **起動を通じたWILLNEEDの総予算を作る。** `native_dense.cpp` / `native_head.cpp` / `weights.cpp` / `mtp_load_bind.inl`。ファイルごとの全量助言を、ロード順と未消費byte量を使った共通の移動窓へ。PSIやcgroup圧迫で縮むのは任意先読み分だけ。 | cold/warmの再fault、read_bytes、READYとRAM peak。先読み不足で遅くなるだけなら棄却。R02は消費後、こちらは消費前。 |
| R06 | **MTP dense.binを小窓で直接最終位置へ。** `mtp_load_bind.inl::MtpDrafter::load` のdense全量 `read_file` を、境界・重複・末尾を検証したoffset表に従い逐次転送へ。既存expert用stagingを再利用。全量を要するQ4変換は対象外でQ05とは別。 | ハッシュと途中切り詰め、起動時peak、H2D完了前の参照がないことを確認。分割で遅くなる場合はthresholdで分ける。 |
| R07 | **WidenF16だけ16ビットで送りGPUで展開。** `weights.cpp::WeightTable::load` の `Conv::WidenF16`。CPUで32 bit化してから転送する代わりに、16 bitのままH2Dして制限付きdevice scratchで復元。`Bf16High` は対象外。 | 実行がないSwift資産では件数効果ゼロ。到達時のみ対象転送半減が理論上限で、65,536通りの入力（NaN/denormを含む）を参照と照合。 |
| R08 | **起動中の未反映pinを短命なclaimに計上。** `pinned_impl.inl::free_ram_room` / `conversation_memory.cpp::scan_cgroups` / `pin_budget.hpp`。親cgroupの制約と、確保中のpin、実行中のrollback用確保を統一会計にする。 | 確定済みは二重計上しない。shared arena未使用・競合なしは効果なし。余裕不足時は先読みを縮め、swapやSSDへの暗黙fallbackで成功扱いしない。 |
| R09 | **WeightTableの連続Copy planeを入力側でまとめて読む。** `engine/src/core/weights.cpp::WeightTable::load`。参照する(src file/offset/length, dst)を先に確定し、同じファイルの連続範囲から小さな `preadv` で分散先へ。既存のH2D宛先側集約とは別。 | skip/パディングを跨がず、短いread/EOFを検証。既に整列済みでsyscallやREADY時間が減らないSwift資産なら棄却。 |

**別枠（件数外）: RX 7800 XT + RTX 3060。** `engine/CMakeLists.txt` は通常HIP/CUDAを同時に有効化できず、`remote_experts.cpp::DeviceScope` は同じランタイムのdevice番号を想定する。単純な `--peer-device` 追加ではない。CUDAを別ワーカーとして、長文prefillで大きくまとまるexpert群だけを固定配置し、連携は有界なCPU共有メモリの入力行と結果だけ。GPUポインタ共有や直接P2Pは仮定しない。短文decodeからは外す。CPU往復・待ちを含む実機の単GPU対照を越えず、または型・丸め・順序を揃えられないなら採用しない。

## S. 端末・serveの前処理と表示

| ID | 提案・着手箇所 | 検証と棄却条件 |
|---|---|---|
| S01 | **Tokenizer初期化後に元の辞書を保持しない。** `terminal/serve/server.py::_main` の長寿命スコープからvocab辞書・merges文字列の読込みだけを短命関数へ。 `terminal/tools/strata_tokenizer.py` の変換後表が保持するべきデータだけ残す。 | READY後のPSS・起動peak・全 token ID。32 GB環境で余裕が増えない、または診断機能が元辞書を使うなら対象外。 |
| S02 | **満杯になったTokenizerキャッシュに新しい話題が入る道を作る。** `strata_tokenizer.py::Tokenizer._encode_plain` の20万piece上限で追加が止まる構造を、試用・再参照で昇格する2区画へ。 | 長文コード → 日本語／逆順を満杯後に測り、ms/千文字・並行時lock・RSSで判定。IDは不変。 |
| S03 | **count専用で一致prefixの既存ID列をコピーしない。** `strata_tokenizer.py::PromptEncoder.encode` と `server.py::_count_tokens`。既知の確定境界までを数え、suffixだけtokenize。 | plain/special境界・末尾の結合・UTF-8・LRU非更新を確認。元の全encodeと個数が違うケースはfallback。p95とID割当数で判定。 |
| S04 | **非既定の思考モードでJinjaの履歴描画を再利用。** `terminal/serve/server.py` の `effort_end` 候補生成で履歴を最大3回描画する経路。Swift用テンプレートで末尾の分離を証明できる場合だけ履歴1回＋末尾組み立て。 | assistant prefill、ツール履歴、引用中のthink、special span・最終IDまで一致。テンプレートを名前だけで信用しない。 |
| S05 | **制御タグを含み得ない履歴チャンクはタグ検査を即終了。** `terminal/serve/frontend.py::_has_tag` / `_mark_deep`。先頭文字集合で候補の有無を先に判定し、候補ありでは既存の最長順と境界規則を維持。 | 日本語長文、`<`が多いコード、assistant/toolのラップ内外を比較。タグ多発で退行するなら適用範囲を狭める。 |
| S06 | **API監視の長文ログをロック内で毎回再連結しない。** `terminal/serve/server.py::_captured` の共有lock内の最大262,144文字への逐次追加を、有界チャンク＋取得/完了時のみjoinへ。 | Unicode末尾、truncated、時系列、監視OFFでは保持しない規則を維持。lock待ちP99や完了時間が改善しないなら棄却。 |
| S07 | **BGENにも世代付きprefix差分転送。** `server.py` のBGENと `engine/include/strata/program/prompt_wire.hpp`。単発既存のidsuffix/idprefixに対し、batch slot世代＋serialを照合するcapabilityを交渉し、長い会話の全CSV再転送を避ける。mirrorはKVではない。 | 明示missかつ未実行のときだけ全件で再送。STOP・再割当・再起動時の無効化、同じ入力ID、32K交互会話のpipe bytes/TTFTを検証。 |
| S08 | **coalesce待ちを到着通知で早く終わらせる。** `server.py::_coalesce` のPAR-Hモードの固定待ちを同じ締切の通知待ちに。枠満、追加余地なし、取消で即解除。本機単発経路は変えない。 | PAR-Hは既定off。単独と短時間集中で、TTFT、batch成立率、公平性。固定待ちを消しても稼働率が落ちるなら棄却。 |
| S09 | **TURN_ID境界をslot更新時に索引化。** `server.py::_slot_prefix` / `_last_turn`。slot lock保持中の毎回の後方探索を前境界検索に変え、完全なID検証は残す。前回K10とは異なりslot選定規則は不変。 | 分岐・消去・再割当で同じslotと境界。lock P95と索引のメモリ増で評価。 |
| S10 | **エンジン起動とテンプレート準備を重ねる。** `server.py::_main` / `frontend.py`。非lazy単一GPUでspawn後にJinja compileとエンジン非依存準備を開始する。エンジンへの機能probeはREADY後のまま、両方完了まではリクエストを受けない。 | 失敗時は子を停止。起動した瞬間ではなく最初の正常応答までを測定。CPU/IO競合で逆に遅れるなら棄却。 |
| S11 | **ストリーム追記でMarkdown全文を再分割しない。** `app/host/src/components/Markdown.tsx`。完成区間の既存memoとは別に、未確定fence・数式・ツール区間からのみ再parse。 | CRLF分割、60行数式境界、再同期/編集で全文再構築と同じDOM。長い応答のUI P95・フレーム落ちを測り、GPU tok/sとは分離。 |
| S12 | **長いデスクトップ会話で固定履歴を再走査しない。** `app/host/src/lib/store.ts` / `screens/Chat.tsx`。送信は末尾から有効40件で止め、streamは可変末尾と固定履歴を構造共有。run ID索引で複数のfindも外す。 | 巻戻し・再開・引用・並び順で同じpayloadと表示。1000件の入力反応を確認し、送信内容が変わるなら棄却。 |

## 実機A/Bの進め方

- [Swift A/B](../SWIFT_Q4LITE_AB.md) に合わせ、同一コミット・モデルハッシュ・語彙・設定・環境で、候補を1件ずつ。短文JA、コード、16K prefill、32K Needleを別枠。同じリクエストのHTTP直結・native直結を混ぜない。冷/温起動、TTFT、inter-token遅延、decode tok/s、終了までの時間、0-swap、RSSとlocked・VRAMピークを別に記録する。
- 「bit一致候補」は変換器/状態テストを最初に行う。丸め順や演算型が変わる場合はbit一致と呼ばない。品質を変える候補には KLD ≤ 0.006、Needle 3/3、タスク別holdout、長文/繰り返し安定性を適用。役に立つデータのない案は低優先のままにする。
- profilerの相関IDで区間を前処理、ロード、prefill、検証、commit、表示に分ける。ベースラインで当該経路が出ない、該当区間が既に隠れている、条件分岐追加でP95が悪化する場合は対象を狭めるか棄却。
- 前回のM01を含みPLE経路を測るときは、前回設計の「遅延gather時のupload完了確認」を先に再現テストする。まだ実機での不具合確認はしていない。

GPUなしでの最初の反例は `terminal/serve/test_prompt_encoder.py`、`test_prompt_wire.py`、`test_admit_order.py`、`test_detok.py` に相当する構成で作る。LoRAの量子化候補はCPU上の因子積・丸め後誤差まで、GPU案はdispatch/ISA監査と参照計算まで。本資料では新しいテストコードを追加していない。

着手箇所（基準SHA）:

- H01: [`engine/src/kernels/cuda/rdna_gr.cu`](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/engine/src/kernels/cuda/rdna_gr.cu#L391-L487)
- H06: [`engine/src/prefill/kernels_moe_qsa.cuh`](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/engine/src/prefill/kernels_moe_qsa.cuh#L401-L475)
- R04: [`engine/include/strata/artifact/gguf_reader.hpp`](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/engine/include/strata/artifact/gguf_reader.hpp#L482-L518)
- Q03: [`scripts/mix_lora_merge.py`](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/scripts/mix_lora_merge.py#L1223-L1260)
- S03: [`terminal/tools/strata_tokenizer.py`](https://github.com/pengin0503/strata-RX7800XT/blob/828ae1294fa806558c47ee17c6ffc040c1a19ac7/terminal/tools/strata_tokenizer.py#L591-L643)

参考: [AMD ROCm Programming Guide](https://rocm-handbook.amd.com/projects/amd-rocm-programming-guide/en/docs-10.2.0/)、[Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)、[Linux PSI](https://docs.kernel.org/accounting/psi.html)。

## 12月15日: PR #39のR06とR09を個別に再検証

**R06を選択採用。** [PR #39 の 4b2f0d7](https://github.com/pengin0503/strata-RX7800XT/commit/4b2f0d78045f0a51ce55ce72b32c60ceaa481898) の発案から、同じ開いた dense.bin のサイズとテンソル範囲・型・行幅・重複を転送前に検証する部分を通常経路に採用した。STRATA_MTP_DENSE_STREAM=1 でのみ16 MiBのpageable窓を使う。Q4投影変換（proj/all）は元データを保持するため従来通り、headのみは適用対象。追加のpinはない。窓ごとに同期して再利用するため、総H2Dバイトが同じでも起動時の転送回数は原則1→ceil(file bytes / 16 MiB)。実機で起動時間を確認するまでは既定化しない。

疎な合成ファイルのCPU再生では各3回、読んだ全バイトのハッシュが一致。1 MiB +13 BはRSS不変、48 MiB +13 Bで50,688→17,920 KiB、80 MiB +13 Bで83,456→17,920 KiB。RSSは再生プロセスのみで、実エンジンのRAMや物理SSDの読み出し・推論速度の測定ではない。再生は [mtp_rss_probe.cpp](pr39_runtime_io/mtp_rss_probe.cpp) をLinuxのC++17で -Iengine/include を付けてビルドし、同じ合成ファイルに old / bounded の引数を渡す。回帰テストは HOST の mtp_dense_io_test。

**R09は不採用。** [2401a6f](https://github.com/pengin0503/strata-RX7800XT/commit/2401a6fe200c8006320bb3089ddff7e1f239283f) と [0d82694](https://github.com/pengin0503/strata-RX7800XT/commit/0d82694e4a4f158c5b91d06df5915609df5a240d) だけを c502110 の WeightTable に適用し、4,096行で比較。同じ転送先・送信回数・ハッシュにもかかわらず、stdio先読みを外して下表のLinux read系システムコール数が増加した。32 B／256 B整列に限り穴を飛ばすことでOS→プロセスのバイト数は1,276,485→358,981 B。ほか3件は同量。物理I/Oは全件0 B（tmpfsに生成）。

| 1行の有効バイト／格納stride | 旧 → #39のread系syscall |
| --- | ---: |
| 32 / 32 | 90 → 570 |
| 32 / 256 | 315 → 4,155 |
| 256 / 256 | 317 → 4,157 |
| 2,048 / 2,048 | 2,113 → 4,161 |

再現: 両PRコミットを取得済みのリポジトリルートで、次をLinux＋GCC/glibcで実行する。tmpは十分な空きのあるRAM-backed領域を使う。プロセスの /proc/self/io 差分のため、indexやその計測用読み取りも数に含む。

```bash
tmp=$(mktemp -d)
git show c502110:engine/src/core/weights.cpp > "$tmp/base.cpp"
cp "$tmp/base.cpp" "$tmp/pr39.cpp"
for rev in 2401a6f 0d82694; do
  git show --format= "$rev" -- engine/src/core/weights.cpp | patch "$tmp/pr39.cpp"
done
for arm in base pr39; do
  g++ -std=c++20 -O2 -Iengine/tests/weight_staging_mock -Iengine/include \
    -Wl,--wrap=fseeko -Wl,--wrap=fread -Wl,--wrap=pread \
    docs/research/pr39_runtime_io/pack_read_probe.cpp "$tmp/$arm.cpp" -o "$tmp/$arm"
  "$tmp/$arm" "$tmp/$arm-32-tight" 32 32
  "$tmp/$arm" "$tmp/$arm-32-pad" 32 256
  "$tmp/$arm" "$tmp/$arm-256" 256 256
  "$tmp/$arm" "$tmp/$arm-2048" 2048 256
done
```

### 第39 PRからの狭い再採用：pageable scratch と厳密な連続 Copy

[30abbd0](https://github.com/pengin0503/strata-RX7800XT/commit/30abbd0e7) と同じく、
GPUが読まない変換入力をpageableに分離した。最大幅の合成面ではpinが20→16 MiB、
DMA 3回と出力バイトは同一。CPU scratchを追加で全量ゼロ書きせず、完全に読めた面だけ変換する。

R09の無条件preadは引き続き不採用。同一ファイル、同一送信スロットで
入力・出力の両方が厳密に隣接するCopyだけをまとめる。変換、現スロットでのHC変換、
入力/出力の穴、ファイル境界で止める。小さいrunや分離した範囲は従来のstdioを維持し、
Linuxの結合済み64 KiB以上だけpreadを使う。合成packの出力・転送回数・要求バイトは
一致。先の4形状ではread系syscall不変（90 / 315 / 317 / 2,113）。うち32 B連続では
freadとfseekoの呼び出しがそれぞれ4,096→512。

| 128 KiBの独立行で通常の送信用スロットを確保した合成pack | read系syscall |
| --- | ---: |
| 256行 × 32 KiB、穴なし | 264→72 |
| 256行 × 48 KiB、穴なし | 264→136 |
| 4,096行 × 256 B、穴なし | 319→71 |

新しい任意引数は行数と先頭の独立行のバイト数。Linux/GCCで、十分な空きのあるtmpfsを使う。

```bash
tmp=$(mktemp -d)
git show 15e2f3157:engine/src/core/weights.cpp > "$tmp/base.cpp"
for arm in base current; do
  src="$tmp/base.cpp"
  test "$arm" = base || src=engine/src/core/weights.cpp
  g++ -std=c++20 -O2 -Iengine/tests/weight_staging_mock -Iengine/include \
    -Wl,--wrap=fseeko -Wl,--wrap=fread -Wl,--wrap=pread \
    docs/research/pr39_runtime_io/pack_read_probe.cpp "$src" -o "$tmp/$arm"
  "$tmp/$arm" "$tmp/$arm-32k" 32768 256 256 131072
  "$tmp/$arm" "$tmp/$arm-48k" 49152 256 256 131072
  "$tmp/$arm" "$tmp/$arm-256large" 256 256 4096 131072
done
```

これらはCPUでの入出力境界と回数の測定で、物理SSD動作・GPU起動時間の測定ではない。
R06は前段で既に同一FDの厳密な検証とopt-inの窓転送を採用済みのため、既定は変更しない。
