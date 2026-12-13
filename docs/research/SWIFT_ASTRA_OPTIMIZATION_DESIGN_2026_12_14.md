# Swift / RX 7800 XT：追加の最適化設計

**追加54案の設計のみ。未実装・未計測。** 本番の推論経路だけでなく、学習・診断・会話再開の改善も含む。 対象は Linux / Ryzen 7 9700X / 32 GB RAM / RX 7800 XT (gfx1101) の単一 GPU。基準ソースは [`c9313f3`](https://github.com/pengin0503/strata-RX7800XT/tree/c9313f3465af4a4d68e880ce59a408017bd9a946)。既存の [Swift移植21項目](STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) と [次期ロードマップ21項目](SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md) に対する差分であり、そちらの概算を実測値として扱わない。[Super-LoRA案](SWIFT_SUPER_LORA_LIGHTWEIGHT.md) も既出として扱う。候補は互いに加算できない。

**固定ベース:** native `strata` + `q4_lite` + Swift IQ3_XXS GGUF + PLE Q8_0 direct + `mtp-rt-q4` + 95,324 IDのJA/Codeドラフト語彙。Linux display時のVRAM capは15360 MiB。headlessの結果は別枠。mix-sの数値は移植理由にしか用いない。意図したPLE読み出しのみ許し、swapや意図しないSSD spillは禁止。

**案の読み方:** 「厳密」は既存出力・状態の一致が設計目標、「ドラフト」はターゲットの重みを変えないが検証とサンプリングの意味を保つ必要あり、「品質検証」は数値・モデルの変更で同等性を仮定しない。GPUまわりの機能可否はインストール済みROCmとgfx1101で確認する。候補の順位は疑似精度の改善率ではなく、現行計測上の支配コスト、検証しやすさ、失敗時の戻しやすさで付ける。

## 優先順位と先に潰す反例

| 順 | 試す候補 | 先に確認すること |
|---|---|---|
| 1 | **G02** 短文QSAのindexer query/score省略、**D01/D02** MTPの確定済み演算再利用 | 表示環境の短文JA/Codeの両方で、実際に通るdispatchか。QSAの閾値を跨ぐ窓は従来へ戻す。 |
| 2 | **M01** Q8_0のままPLE転送、**G12/M07** prefillの一時領域 | M01はprefillの転送を減らす話。既存Swiftのdecode host stallは台帳上0.04 ms/roundで、ここからdecodeの大幅向上は見込まない。G12/M07はarenaの最終peak、expert枠またはchunk上限が本当に変わるかで判断。 |
| 3 | **G01** GDN採択後の再内積削減、**M12** 到着済みexpertを先に開始 | 余計に増えたメモリ書込み・launchを含め、単独で露出待ちが短くなること。 |
| 4 | **D12/D14** 教師とのズレを分解して低コスト補正 | 語彙外なら語彙修復、語彙内の少数混同なら補正、広範なズレなら既存のスケール蒸留/LoRAへ。未学習のJAとCodeを別判定し、LoRAあり/なしを混ぜない。 |
| 条件付き | **K02/K04/K05/K06** streamed長文、**K08–K11** 会話再開 | 同じ32Kでも完全常駐とstreamedは別実験。会話を繰り返さないワークロードに再開最適化の効果を足さない。 |

**計測前の確認事項（候補数には含めない）:** [`ple_start_upload` と `ple_land`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/prefill/prefill_run_chunk_setup.inl#L143-L192) を静的に読むと、早期uploadできなかったときに `ple_land` が `ple_pending=false` にしてから、同フラグで早期returnする `ple_start_upload(true)` を呼ぶ。通常と遅延gatherの両方で **copy完了がlayer 1利用の前に1回だけ発生するか** を失敗注入で確認し、再現する場合はM01/M06のA/Bを保留。これは未再現のコード上の懸念で、ここで修正しない。

**重複として除外:** 通常のMTP LoRA・全段蒸留・自動depth・用途別語彙・tree、一般的なレイアウト詰め直し・ターゲットhead高速化・shape別HIP graph、学習型配置や次層予測・PLE予測prefetch・PLE混合精度、動的KVの残実装・rotated KV、Super-LoRAのKnOTS/TIES/DARE・ランク予算探索。複数の調査で重なった短文QSA、ID表現、IDリング、位置入力圧縮もそれぞれ一件に統合。


## G. gfx1101 カーネル

| ID | 提案・着手箇所 | 効く条件と棄却条件 |
|---|---|---|
| G01 | **GDNの検証中間値を採択後に再利用。** `verify_kernels_gdn.cuh` / `verify_capture.inl`。検証中の FP32 `delta[col,t]` と decay を保存し、コミットでは採択prefixの状態更新だけを元の演算順で再生。既存rollingは入力を再生するが、ここではゲート後の内積を再計算しない。 | 採択0〜T、直後の拒否・次ラウンドで状態のビット一致。中間値の書き出し・読み直し込みでroundが縮まらなければ棄却。 |
| G02 | **短文QSAでは連番になるセレクターを通さない。** `verify_record_qsa.inl` / `qsa_select_topk_kernels.cuh`。対象全行が選択幅以下で既存top-kが必ず連番を返す場合に限り、探索用Q射影・正規化・採点をスキップ。K追記・snapshotは継続する。 | 選択幅の前後、短文から長文への境界と拒否後の次roundで同じID・状態。既存経路で既に完全省略される形状や、短文でdispatchが減らない場合は棄却。 |
| G03 | **QSAの最終merge→gate→Q8_1を一体化。** `verify_record_qsa.inl` / `qsa_decode_attn.cu`。非回転INT8経路から始め、最終accumulatorを中間グローバルバッファへ書かずにgateと次射影用の量子化を行う。 | 32要素ごとのscale・sum・コードまで一致。同時に VGPR 増・occupancy低下を測り、元より遅ければ棄却。 |
| G04 | **INT8 KV追記の64値を1 waveで処理。** `kv_q8.cu`。現在の2 wave + LDS受け渡しの代わりに各laneが2値担当。非有限処理・格納FP16 scale・丸め順は変えない。 | 端の行、ゼロ、非有限、clamp境界を含めバイト一致。LDS/同期を消してもappend時間が縮まらなければ棄却。 |
| G05 | **router lane内を勝者木にする。** `native_router.cu` の256×8。各lane保有8候補を毎順位で再走査せず、選出laneの木だけを更新。全体softmaxとtie順、加算順は維持。 | 全同値・非有限・同laneから8個採択する合成ケースでIDと重み一致。分岐コスト・レジスタ増でroundを悪化させれば棄却。 |
| G06 | **MMVQのwave間集約を分散。** `native_mmvq_multi.cuh`。NW>1でwave0だけが集約する経路を、同じ順に足す担当waveを(token,出力行)単位で分ける構成にする。 | 元の加算とbutterfly順で一致。短い末尾と共有mem増を含め速くならなければ棄却。 |
| G07 | **QSA indexer追記の直前tailを同じCTAで退避。** `native_qsa_indexer.cu` / `verify_record_qsa.inl`。append CTAに上書き前の保存を移し、独立した `idx_snap` コピー起動を消す。採択時の逆向きコピー融合は既存。 | grp=0・非batchから、すべてのtail位相×拒否長で後続のpool/dead状態一致を必須にする。 |
| G08 | **QSA radixの境界binだけ精査。** `qsa_select_topk_kernels.cuh`。上位桁が決まったら境界binの候補だけ上限付きLDSに送り、下位桁を探索。最終emit順はそのまま。 | 同点過多で溢れたら元のscan。長文の実dispatchで、上位候補・部分ブロック・完全同点を一致させる。 |
| G09 | **完全常駐INT8 QSAの選択IDを連続ページ単位で渡す。** `qsa_select_topk_kernels.cuh` → `qsa_decode_attn_kernels.cuh`。連続4セル単位を(論理ブロック,採択数,出力位置)で表し、ページを一度参照してID列を元順に復元。streamedのK05とは別。prefillでは(page ID, valid mask)を使い、恒等行は範囲で表す派生を同じ案として扱う。 | 同点・64境界・無効マスク・不完全ブロックで同一ID。復号コスト込みで改善しなければ棄却。 |
| G10 | **prefill expertの128行タイルを直引き。** `prefill/moe_fused_iq_hip_h11p.cuh` / `moe_fused.cu`。group時にexpert prefixからタイル表を作り、GU/downの各feature tileで行う二分探索をなくす。 | 空expert、端数、batch境界で同一出力。表生成を数え、H11PがSwiftで選択されない形状に効果を割り当てない。 |
| G11 | **H11Pの無効activation行はglobalから読まない。** 同H11P。余り行を最終行の実ロードで埋める代わりに無効行をLDSでゼロにする。既存COLSKIPはWMMA省略で、これは読み出し省略。 | 全barrierと重み担当を維持。1/15/16/17/63/64/65/127/128行の有効出力を照合。境界分岐で速さが相殺されるなら棄却。 |
| G12 | **prefill選択IDを使い切ってからリング化。** `prefill/prefill_run_qsa.inl`。短い連続ブロックごとに選択直後にattentionで消費し、全TのIDを持たない。共用scratchの上書きは避ける。 | 一時量削減の概算は `(T−B)×選択幅×4 B` から追加scratchを差し引く。絶対位置・KV・chunk dispatchを維持できず速度退行なら棄却。 |
| G13 | **二群GDN splitの出力を使わない群AでQと内積を省く。** `verify_record.inl` / `verify_kernels_gdn.cuh`。通常版の `need_out` 分岐をsplitにも持たせ、Aは状態更新のみ。LDS再利用前のbarrierは維持する。 | 2群・T≥2かつ実dispatchがあるときだけ。Aの状態、Bの出力、P95を確認。 |
| G14 | **QSA mergeのsoftmax係数を列で共有。** `qsa_decode_attn.cu` の `merge_v2`。各出力列で同じchunk max・exp・正規化分母をwaveで計算し共有。列ごとのFMA順は維持。G03の後段融合とは別。 | 既にISAでuniform化済み、またはbarrierが計算節約を相殺するなら棄却。dead/空/非有限を含め一致。 |

## M. PLE・専門家・メモリ移動

| ID | 提案・着手箇所 | 効く条件と棄却条件 |
|---|---|---|
| M01 | **PLE Q8_0を圧縮状態でH2D。** `kernels/ngram.cpp::PleTable::gather_batch` / `prefill_run_chunk_setup.inl` / `prefill_helpers.inl`。directで読む生Q8_0をpinnedに詰め、GPU側で従来と同じBF16 hi/loまたはF16入力へ。既存のIQ4_NL compactとは別。 | 16 heads×136 B = 2176 B/token。FP32展開2048×4 Bに対し、16,384入力tokenの理論H2D 128→34 MiB（アラインメント等を除く。速度は未計測）。CPU展開・GPU復号・layer1待ち込みで勝ち、入力一致が条件。 |
| M02 | **PLE先読み外れで不足I/Oを先に発行。** `ngram.cpp` の部分一致で全ticketのcollectが不足分発行を邪魔しないよう独立バッファ化。不要ticketは寿命管理下で後から回収。 | 先読み精度を変えず、spec棄却率別のP99・read数を計測。reset時のdrainとエラー、世代違いを検証。I/Oを増やして待ちが縮まらなければ棄却。 |
| M03 | **進行中の同じ物理ページreadをticket横断で共有。** `ngram/ple_reader.cpp::PleReader::issue`。現在同一ticket内の折り畳みに加え、進行中ページ表で4 KiB読み取りと完了を共有。 | 跨ぎ行・short read・解除とエラーが全購読先に伝わること。物理read重複が少ない、ロックが増える場合は棄却。M02とは別測定。 |
| M04 | **PLEの2-gram/3-gram生Q8パックを別々に再利用。** `ngram.cpp` / `ple_reader.cpp`。16head一括やFP32 token cacheを分け、片側一致のとき8headだけ再利用。 | 既存row cacheの効果以上にhash/照合・コピーが減る場合だけ。表の世代・EOS・分割境界の一致、同RAMでのP99を確認。 |
| M05 | **長い一過性prefillでdecode用PLE行を追い出さない。** `ple_reader.cpp` のraw RowCacheに小試用領域を設け、再参照で保護へ昇格。FP32 token cacheとは別。 | 連続会話・切替・ランダム長文を同容量で比較。初回待ちや切替が悪化、物理readのP99が改善しないなら棄却。 |
| M06 | **PLEの小区間ごとにI/O→upload→演算を重ねる。** `prefill_run.inl` / `prefill_run_chunk_setup.inl` / `prefill_helpers.inl`。全chunk collectを待たず、2面の有界リングで先頭区間を開始。 | 履歴順を維持。ページdedup喪失と小さいDMA増を含め、TTFTとpeakが悪化なら棄却。M01と組み合わせる前に個別測定。 |
| M07 | **H11Pが実際には使わないprefill用workspaceを予約しない。** `prefill_plan.inl` / `prefill_init.inl` / `prefill_run_moe_fused.inl`。Xqを必要なMMQ末尾幅までにし、FP16 fallbackが到達不能なら `dq_gu/dq_d` を省く。 | 非対応層・短い末尾・layer-major有無でplannerと実割当が一致。共有arenaの他用途が最大を決める場合はpeak削減なしと記録。 |
| M08 | **MoE down一時行列を列タイルで使い回す。** `prefill_init.inl` / `prefill_run.inl`。常駐expert層で256列ずつ全8枠を元の順で合成する。対象 `Dm` は4096 token/2048幅で理論256→32 MiB、エンジンのpeakを意味しない。 | Hの再読み出しと起動増を含め測定。部分常駐時に同じexpertを再転送するなら棄却。 |
| M09 | **staged MMQのrouteメタデータをGPUで安定整列。** `prefill_run_moe_prep.inl`。非fused・非CPU/peerの経路で256-bin、安定offset/scatterを作り、hostは件数表だけを取得する。fusedのgroupとは別。 | slot/src順序、debugの互換、TTFTを確認。GPU整列や同期でTTFTを悪化させれば棄却。 |
| M10 | **疎なCPU expert担当では必要行だけD2H。** 同ファイル。CPUで使うtokenを一意化してGPU gather、対象が密なら先行フル転送を維持。 | 大小のCPU割当で行一致、bytesだけでなく転送開始の遅れを含むレイヤ時間を測る。CPU shareなしでは対象外。 |
| M11 | **両側の仮想アドレスが連続するexpert DMAだけ束ねる。** `prefill_run_issuer.inl` / `prefill_init.inl`。既存event間引きではなくDMA発行自体を減らす。pinned側・device ring側がそれぞれ同一の有効登録範囲で連続し、世代とguardを跨がないときだけ。 | 集約用CPUコピーは禁止。run長、発行回数、先頭expert待ちP95が改善しなければ棄却。 |
| M12 | **fused prefillで到着済みexpert区間を先行。** `prefill_run_moe_fused.inl`。グループ済み連続IDの末尾1 blob待ちでresident全体が止まらないよう、ready区間で分割し従来slot/srcと集約順を維持。 | 空launchの抑制とringのrelease世代を検証。追加launch時間が転送待ち削減を上回れば棄却。 |
| M13 | **非resident枠のリングを実際の層別配置で縮める。** `prefill_ring_alloc.inl` / `prefill_run_issuer.inl`。世代・T中心のリングサイズに、先行する数レイヤの非resident blob上限＋解放余白を反映。 | resident slotの借用や再充填bytesまでサイクルを測る。queue飢餓・最終待ちや総転送量が増えたら棄却。 |

## D. MTP・蒸留・サンプリング

| ID | 提案・着手箇所 | 効く条件と棄却条件 |
|---|---|---|
| D01 | **頻出IDのMTP埋め込み側射影を先計算。** `mtp_bind_record.inl::record_front` の token→埋め込み→RMS→Q8_1→`fc_embedding` は履歴非依存。最終 `e2_` を512 IDだけFP32で保持（幅2048なら4 MiB）、単発ヒットでFC不要。履歴依存のhidden側は保持しない。 | 重み・型・数値経路を一致させ、同IDでビット一致。ヒットによる短縮より探索・VRAMの機会費用が大きければ棄却。 |
| D02 | **既に量子化した採択行を再利用。** `mtp_prefill_draft.inl::capture_round` のT>1で採択行を行0にコピーし再量子化する代わりに、`mtp_bind_record.inl::record_front` で作ったQ8_1行を寿命終了直前に再利用。 | 全採択数、行0 aliasで scale/sum/値一致。生存期間を延ばして別用途を遅らせる場合や起動削減がなければ棄却。 |
| D03 | **MTPの段・絶対位置をGPUで再生。** `mtp_prefill_draft.inl` の頭数分のstep/posの展開・mapped copyを、少数の基点値から既存の規則式で復元。verify側（`verify_capture.inl`／`verify_record.inl`）では連続窓をtokens＋pos0だけで渡す同じ機構を使う。非連続batchは対象外。一般multi-copy融合とは別。 | 位置末尾・長窓・巻き戻しで一致。展開を含め元より遅いなら棄却。特殊経路は最初は現行のまま。 |
| D04 | **ドラフトlogit一時領域の過大予約をなくす。** `mtp_load_bind.inl` の `max_t×全語彙×FP32` を実経路のsubset幅・同時行数・full fallback要否で決め、`bind_bytes` と割当を共通化。packed greedyのlogits非使用は到達可能な全消費者から確認。 | Top2、共有、バッチ、デバッグ、full fallbackで溢れない。graph作成後に割当を動かさず、解放枠が実運用で生きるか別計測。 |
| D05 | **MTP起動時のGPU往復を避けてQ4 headを構築。** `mtp_load_bind.inl::make_q4_head`。GGUFの元Q6_K行とデバイス表現が等しい場合だけ、対象行をmmapから直接読み元と同じ量子化・packを小バッファで実行。 | 行順CRC・成果物一致。ランダムfaultで冷起動P95が上がれば棄却。常時キャッシュ書き込みは行わない。 |
| D06 | **Top2診断の全logit読戻しを削る。** `mtp_load_bind.inl::record_top2` / `mtp_q4_packed.cuh`。95,324語×FP32の約372 KiB/stepのD2H＋同期を、GPUの上位2件と差分の回収に変更。診断だけの改善。 | tie・非有限と行順をCPU参照と比較。VGPRが膨らむなら診断専用を厳守。本番速度改善には計上しない。 |
| D07 | **確率消費者ゼロのgreedy専用で exp 集約を省く。** `mtp_q4_packed.cuh::packed_arg_combine` のID-only版。min-p、chain rule、統計、確率サンプルが使うときは現行を維持。 | 利用者ゼロを実行経路から証明できないなら作らない。tieの小ID優先・非有限規則と全出力を維持し、exp/VGPR削減の実利を確認。 |
| D08 | **罰則履歴を仮説行ごとに複製しない。** `program/generate.cpp`。窓開始時の履歴と窓のIDだけをGPUに送り、各行をスライドビュー化。確定分だけリング更新。 | 窓途中拒否、`pen_gen0`、末尾、復元時に現行履歴と一致。短い履歴では従来経路を残す。 |
| D09 | **罰則を疎な(block, ID, 回数)にまとめる。** `sampler.cu::split_part_body`。4096語ブロックごとの全履歴再走査を、該当IDだけの処理に置換。D08とは独立。 | bias→repeat→freq/presenceの順・重複・±0を保つ。ソートやatomic込みで長履歴が短縮しなければ棄却。無罰則greedyは対象外。 |
| D10 | **Top-Kの区間ごとの候補数を上限証明で節約。** 同カーネル。まず区間上位mと次点上限、暫定global K位に次点が届く区間だけ追加抽出。比較はscoreとtie順の組。 | 候補不足は全面算出。単一区間に上位が集中する反例を含め、乱数とtop-pを維持。再処理率とP95が悪ければ棄却。 |
| D11 | **蒸留captureの不変基底を一度だけ保存。** `engine/include/strata/core/mtp_distill.hpp` / `terminal/tools/mtp_distill.py`。毎系列で繰り返す約105 MiBの語彙＋基底をハッシュで共用し、例を検査和付きチャンクにする。 | 破損・中断からの再開、系列境界、旧形式との復元・loss一致をCPUで検証。以降の学習データ書き込みを削る案で速度記録には無関係。 |
| D12 | **語彙外失敗と順位失敗を分離し、定数サイズの語彙を修復。** 同capture。全語彙teacherの勝者・subset外確率質量・subset内marginを記録。頻度だけでなく失った連続採用数を基準に、同じ語数で交換する。 | 新規IDのドラフト重みを再収集し、別プロジェクトのholdoutで再採点。特殊IDの脱落や未知データで実時間が伸びなければ棄却。用途別語彙切替の再掲ではない。 |
| D13 | **後段の誤りに到達頻度と検証費を反映したmargin蒸留。** `mtp_prefill_draft.inl` / `mtp_distill.py`。spec3で教師履歴と一致した最初の失敗まで、混同ペアの順位に損失を付ける。通常のspec2条件付きKLと比較。 | 拒否後の仮想履歴を教師データに混ぜない。深さ別の連続採択数とms/確定tokenで判定し、固定ログから新しい連鎖の速度を断定しない。 |
| D14 | **行列を追加しない、深さ別の疎なlogit補正。** `mtp_q4_packed.cuh` / `mtp_distill.py`。ドラフトgreedyで繰り返し混同するIDだけを対象にFP16補正を学習。95,324語の密形式でも1段約186 KiBで、行列積は増やさない。 | ターゲット不変で、無補正・スケール調整との3群。読み増し、過学習、JA/Codeの片側退行で棄却。LoRAそのものではない。 |
| D15 | **蒸留の前向き・勾配で同一特徴を再利用。** `mtp_distill.py::objective`。限定したtrainable行だけ特徴を保存し、固定行は温度・入力が同じ間だけlogitsまたは分母寄与を再利用。全語彙の正規化は残す。 | 固定maskのloss/勾配、丸め後の重み、peak RSS/epoch時間を比較。全行の特徴を常駐させず、メモリ効率が悪化なら棄却。 |

## K. 長文・KV・会話再利用

| ID | 提案・着手箇所 | 効く条件と棄却条件 |
|---|---|---|
| K01 | **KVA state-only層で旧KVの全量先読みをやめる。** `prefill_run_chunk_setup.inl::kv_prefetch_after` / `prefill_run_qsa.inl`。attentionを飛ばす層では開始端の4セル境界で上書きしうるページだけ保護する。既存KVAと同じ設定で比べる。Swiftの場合は `STRATA_KVA_ANY_MODEL` も必要で、そもそものKVA採用評価とは別。 | すべての開始位置mod 4、chunk末尾で保存状態がバイト一致。KVA対象外では変更しない。TTFTが縮まらなければ棄却。 |
| K02 | **長いprefixへの短い追記で、選ばれたページだけ取る。** 同ファイルと `prefill_plan.inl`。indexer先行、選択ページ和集合だけを一時プールに詰め、元のID順のattention。 | `STRATA_QSA_DUMP_STEPS` 等で和集合密度を再生。追加同期待ちを含め全量DMAより遅い密な形状では従来経路。 |
| K03 | **KV map失効後の全slot memsetを省く。** `layer_qsa_kv.inl::qsa_state_zero`。streamed経路で map reset により全slotが参照不能であることを前提に、末尾の未書込部分だけを明示ゼロにする。 | 未使用枠を毒値で埋めて検証。state hash、拒否・reset・再利用で未初期化読み出しや差分が出たら棄却。 |
| K04 | **同じVRAMでKV常駐枠を層ごとに割り振る。** `layer_qsa_kv.inl::kv_plan` / `session.cpp`。一律windowを、層別のトレース上で同一CLOCKを使った追加slot当たりのmiss削減順に配分。各層の最小枠と選択和集合の上限を厳守。 | 未見長文のmiss bytes/P95が下がる場合だけ。総VRAM増・過少枠による退避を許さない。 |
| K05 | **複数検証行をまたいでKVページlookupをまとめる。** `kv_stream.cu::resolve_body`。既存の行内重複除去に加え、昇順IDをmergeまたはbitsetでまとめ、stamp/CASをuniqueページに限定。attentionへの渡し順は変えない。 | 低重複は従来経路。行間の共有・拒否時のslot対応、overflowをCPUで照合し、集約コスト込みで判定。 |
| K06 | **ほぼ全ヒット用のKV resolve＋copy。** `kv_stream.cu::kv_stream_resolve`。少数行のとき単一CTA内で解決、0 missなら即終了、少数missは同CTAでcopy。大量missも取りこぼさず、必要なら別経路。CPUへの照会は増やさない。 | 既存HIPのmissゼロでも走るcopyの固定費を狙う。突然の大量missでp99悪化なら棄却。K02–K06のstreamedでの勝ちを32K完全常駐記録の伸びとして扱わない。 |
| K07 | **単発・有限windowのドラフトKVを真のringに。** `mtp_load_bind.inl` / `layer_qsa_kv.inl`。計算対象の先頭を制限するだけで全長host/VRAMを予約する構成から、window＋投機先行分だけにする。保存・再開・無制限窓は従来。 | wrap、最大拒否、位置境界で必要セルとドラフトIDが一致。CPUで生存区間を証明してからpeak比較。動的な混合量子化ではない。 |
| K08 | **復元時も共通祖先の完成ページは転送しない。** `conversation_snapshot.cpp` のsave側にある不変ページ判定を、restore側で世代と系譜を検証可能な範囲に限定して使う。トークン一致だけでは不可。不完全ページやPLE/GDNの状態は復元する。 | 分岐A→B→A、別chunk分割、復元後のdigestを比較。共有識別子の取り違えやTTFT退行で棄却。 |
| K09 | **snapshot restoreの層別syncを横断コマンドリストにする。** `conversation_state_snapshot.inl` / `conversation_snapshot.cpp` / `conversation_state.cpp`。検証を先行し、小片を束ねてH2D・一括refresh。途中失敗時にdrainしてから公開。 | イベントと所有権の失敗注入、STATE_HASH、restore P95。過剰な同時pinned領域・partial状態公開で棄却。 |
| K10 | **最長prefixではなく増分TTFTで再開先を選ぶ。** `conversation_cache.hpp::best` / `generate.cpp`。現席、別slot、park候補の再prefill時間、退避・復元・再充填・別slot停止を比較。 | holdoutのTTFTと全時間を測る。候補選択やchunk差が出力に影響する形状は適用外。 |
| K11 | **分岐履歴から保存前にcheckpointを選別。** `prompt_checkpoint_grid.hpp::next_periodic_checkpoint` / `generate.cpp`。既存の保存後の追い出しとは違い、再利用で省ける時間が保存・追い出し費以下なら周期checkpointの新設を抑える。 | 明示pin・root・turn等の境界を守る。時系列holdoutで書き込み・再読・P95を比較し、長文追記を悪化させれば棄却。 |
| K12 | **RoPE表を絶対位置の上限まで段階生成。** `layer_qsa_kv.inl` / `qsa_state_bytes`。層共有のcos/sin全長初期化を現リクエスト＋投機余裕までに限定し、予約アドレスは保持。追記で不足分を同じFP64式・位置で生成。 | 回転64次元/262,144位置の構成ならFP32 cosとsinの全表64 MiBだが、VRAM節約は別途遅延コミットが使える場合だけ。mRoPE・境界・graph寿命、初回TTFT/追記P99で判定。 |

## 共通の検証・棄却ルール

1. [Swift A/B手順](../SWIFT_Q4LITE_AB.md) から始める。ベースと候補を同一コミット・同一資産のハッシュで固定し、一度にフラグ1件。JA/Codeの短文、16K prefill、32K Needle、会話の追記を分ける。A/B・B/Aを交互に最低3組、差が小さければ追加。キャッシュ冷/温、コンパイル時刻、外部負荷・温度を分離。
2. 速度は受理率だけで判断しない。中央値とペア差、prefill tok/s、TTFT、decode tok/s、P95ラウンド、コミットされたトークン数、実際のdispatch、VGPR/LDS/scratch、ピークVRAM/RSS/locked、swap-in/out、意図したPLE I/Oとそれ以外を記録。プロファイル実行の時間は非計測結果と別に保存。
3. 厳密案は状態やキャッシュの別名参照まで比較。tie、NaN、末尾、拒否、rollback、reset、再開、容量不足、連続要求を含める。ドラフト案はgreedyの一致に加えて、確率サンプラーでは残差分布とトークンIDの整合を確認する。異なる乱数消費で同一seedの文字列が違うことと、分布が変わることは別。
4. 数値を動かす案は KLD ≤ 0.006、Needle 3/3、安定性、意図しないspillゼロを満たし、短いKLDだけでなく未学習の日本語・コード・長文で検証。失敗が平均値で隠れないようワークロード別に確認する。CPUリプレイは候補除外には使えるが、未観測の経路・速度・GPU実行の証明にはならない。
5. 実機がない間は、既存ログからコスト帰属、CPU参照テスト、ISA/ビルド監査、固定seedでの反例抽出まで。計測を始めたら各候補を単体で判定し、通った組だけ2×2の組合せを測る。異なる候補が同じカーネル起動や転送を消すなら効果の二重計上はしない。

## 実機を借りる回数を減らす: 1回の採取で候補をふるいにかける

- **採取A（通常）**: 同じ prompt ID と生成位置で通常実行を採取し、device/host/I/Oの時刻を相関IDで結ぶ。カーネル時間の総和ではなく、重なっていない待ちを数える。重なりの仮定を外した上限が通常のペア差ノイズに届かない案は保留。
- **採取B（学習/再生専用）**: Swift MTPの既存キャプチャを別実行で取り、teacher位置・語彙ID・GGUF/PLE/MTPハッシュを記録。ランダムな同一会話内token分割ではなく、会話やコードリポジトリ単位で分離する。大きな生ログはGitHubに保存しない。匿名の集計と再現条件だけを残す。
- **採取C（候補別）**: A/Bの無計測走行と詳細プロファイルを別途取り直す。ルーティングや下書きがAと変わる案はロギング済みの実行を反事実として使わない。JIT・起動・転送を別ラベルにして、カーネル改善をエンドツーエンド改善と取り違えない。

### 着手箇所の索引（基準SHA）

- G01: [`engine/src/kernels/cuda/verify_kernels_gdn.cuh`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/kernels/cuda/verify_kernels_gdn.cuh#L623-L635)
- G02: [`engine/src/kernels/cuda/qsa_select_topk_kernels.cuh`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/kernels/cuda/qsa_select_topk_kernels.cuh#L96-L113)
- D01: [`engine/src/core/mtp_bind_record.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/core/mtp_bind_record.inl#L195-L217)
- M01: [`engine/src/prefill/prefill_run_chunk_setup.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/prefill/prefill_run_chunk_setup.inl#L156-L194)
- M12: [`engine/src/prefill/prefill_run_moe_fused.inl`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/prefill/prefill_run_moe_fused.inl#L43-L83)
- K08: [`engine/src/core/conversation_snapshot.cpp`](https://github.com/pengin0503/strata-RX7800XT/blob/c9313f3465af4a4d68e880ce59a408017bd9a946/engine/src/core/conversation_snapshot.cpp#L815-L859)

### 参考資料

- [AMD GPUOpen: RDNA Performance Guide](https://gpuopen.com/learn/rdna-performance-guide/)、[ROCm: HIP Graph Management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/graph_management.html)
- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)、[Zhou et al., DistillSpec](https://arxiv.org/abs/2310.08461)
