# Swift / RX 7800 XT：137案の採否レビュー

対象は [第1集54案](SWIFT_ASTRA_OPTIMIZATION_DESIGN_2026_12_14.md)・[第2集44案](SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md)・[第3集39案](SWIFT_ASTRA_EXTERNAL_METHODS_WAVE3_2026_12_14.md)。冒頭の数字は集番号（例：`3-K01`）。コード基準は [`ff9e87f`](https://github.com/pengin0503/strata-RX7800XT/tree/ff9e87f3d18f84a8a41a18ba99042470ff506189)。Linux displayのRX 7800 XT、9700X、RAM 32 GB、native `strata` / `q4_lite` / Swift IQ3_XXS / PLE Q8_0 direct / `mtp-rt-q4` / 95,324 ID。実装・実機計測・既定値変更なし。

- **先行検証**: 到達と差分を見込め、最小の反証が具体化している。先に試すが、採用済みではない。
- **条件待ち**: 特定構成・データ・真の律速・同等性の証明を待つ。現時点では実装しない。
- **見送り**: 現条件と設計のままでは効果、コスト、同等性のいずれかが見合わない。別設計に変えれば再検討可。

### この監査で実際に確かめた小さな反証テスト

| 対象 | 実行した範囲・確認できたこと | 未確認 |
|---|---|---|
| 3-K01 長文QSAの分割統合 | 現行の「完成4セル、tieは先頭、emitは時系列順」を整数scoreでモデル化。幅2051なら各分割で完成上位513ブロックと部分tailを保持する方式が、0〜65,539セル・同点/偏り/ランダム・分割幅1/64/513/769/2700の**550ケース**で全ソート参照と一致。完成ブロックで514位以下なら同じ分割に上位513×4=2052セルがあるため局所破棄可能。 | HIPのscore丸め・NaN・unsigned order key、実arena/merge/TTFT。tailは現行のscore補正を保持するのであって無条件採用ではない。 |
| 3-G09 IQ3_XXS符号表 | `bb=i⊕(parity(i)<<7)` と同じマスクを、下位／上位4ビットの2表として組み立てても**128/128符号**の論理packedマスクが一致。 | 実half演算・bit roundtrip、ISA・bank conflict・占有率・TTFT。 |
| 2-Q08 vhead Q6_K | コードの `e=d_q*c+abs(d_sub−d_q)*abs(v)` に `d_all=1.015625, sc=127, v=28` を入れ直した。一要素あたり安全係数込み257.691281に対し、対応する実残差の絶対値258.4375。**一般上限の証明には反例がある**。さらに別tileの合成A/Bでは、真値A=917336.875 < B=917471.8125 なのに現式のA下界=917526.4375 > B上界。残りを0とすると真の勝者Bを除外する条件まで参照計算で再現。 | 実際に使用中のSwift経路で候補を誤除外したかどうか。数学的な上限を再構成するまではこの案を進めず、証明不能なら全面評価。 |
| 1-M01 / 1-M06 PLE | prefill_run_chunk_setupの順を静的確認。早期uploadが不可の経路では、ple_landがpendingをfalseにした後でstart_upload(true)を呼び、先頭guardが完了扱いで戻る。 | 遅延gather・side stream無効で、実際にlayer1が旧バッファを読むかの失敗注入。ここでは修正しない。 |
| 3-D01 蒸留ログ | 固定温度・上位128のIDとFP32確率を各4 B、tail質量をFP32で持つ仮定では、教師項目381,296→1,028 B/例（ヘッダ・Q8_1入力は別）。 | 教師分布のtail内の順位損、学習後のJA/Code採択・総SSD書き込み。 |

Q6_K反例の再現入力：先頭256値のQ8_1を `q=127,d=1/128`、残りを0。Aは上表の値を256回、Bは `d_all=1` で最初の15小群を `sc=127,v=30`、最後の16値は `sc=22` に `v=30` を13個と `v=26` を3個。A/Bを別の16行tileへ。既定のpacked Q6/T=3はこのbitplane経路を通らない。

これらはDot上の独立参照計算で、エンジンを改造して測ったものではない。以降の各行は、到達条件・破綻理由と次に行う反証の指定。


## 集計

| 対象 | 先行検証 | 条件待ち | 見送り | 合計 |
|---|---:|---:|---:|---:|
| 第1集 | 20 | 28 | 6 | 54 |
| 第2集 | 16 | 22 | 6 | 44 |
| 第3集 | 10 | 19 | 10 | 39 |
| 合計 | 46 | 69 | 22 | 137 |

## 着手順（通過したものだけ次へ）

| 順 | 先にやること | その結果で止めるもの |
|---|---|---|
| 0 | **ベースラインを確認。** [Swift A/Bコード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/tools/bench_swift_q4lite.py#L259-L285) は標準がgreedy・spec3・32K・KV residentオプションなし。Q4_0/Q4_0はMTP expertの型であり、標準headがpacked Q4という意味ではない。PLE遅延gatherを最初に失敗注入。 | 1-M01/06は正しいlayer1入力が確認できるまで速度比較を止める。Q4 head専用、確率サンプル、streamed、serveの改善を既定の記録条件に混ぜない。 |
| 1 | **長文の3-K01、短文の1-G02。** 分割統合は全IDと実scratch、短文の探索省略は窓跨ぎとstate。同じ領域でも対象長が違うので別テスト。次に3-K02を通常HIP scoreで検証。 | 3-K02の「long helperだけ」への変更は [HIPで到達しない](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/verify_helpers.inl#L108-L118)。数学的な上界や実除外率が不足なら打切り。 |
| 2 | **CPU側だけで判断できる1-D11/3-D01、2-Q10、3-M08。** 蒸留I/Oを固定部と例の部に分け、BF16の適格分布と指数の境界を実packで数え、CPU依存スケジュールの待ちを測る。 | 旧学習品質が落ちれば教師圧縮は除外。BF16の削減byteがpadding/scratchに消えれば圧縮は不要。mode7が実行されなければspin最適化は対象外。 |
| 3 | **1-G03/1-G04、2-H01/06/07、1-M12を個別測定。** 都度dispatchを確認し、QSA/KV・HC・expert転送のどの露出待ちを消すかを区別。 | 1-G13/2-H05の現入口は主要な記録条件で不発、3-G09は符号一致しても現LDS境界を越えないため見送り。 |
| 別枠 | **3-D05/D06、3-M02/M07、3-K08** はそれぞれsample・複数要求・近似再開の別実験。 | 現在の単発greedyの高速化として数えない。2-Q08は正しい境界を証明するまで分割高速化そのものを見送る。 |

## 個別レビュー

### 第1集

#### GPUカーネル

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **1-G01** GDNの検証中間値を採択後に再利用。 | 条件待ち | verify_kernels_gdnの全層rollingと単層replayは別。出力splitだけの記録では通常窓・1行末尾のdelta欠損 | 1群非batchで0～全採択後の30層state、T=3で約1.406 MiBのdelta保存込み時間 |
| **1-G02** 短文QSAでは連番になるセレクターを通さない。 | 先行検証 | qsa_select_commonは恒等でもverify_record_qsaで先に探索Qとscoreを計算。graphを短文判定で固定不可 [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/verify_record_qsa.inl#L130-L145) | 2051前後を跨ぎ拒否→再開、ID/idx_tail・探索起動数・短文JA/Code |
| **1-G03** QSAの最終merge→gate→Q8_1を一体化。 | 先行検証 | verify_record_qsaのgateはqfull後半。逆回転・split・別attentionで二重gateさせない | 同一INT8 mergeで0/極値/非有限、Q8_1 sum/scale/code、3処理の時間・spill |
| **1-G04** INT8 KV追記の64値を1 waveで処理。 | 先行検証 | kv_q8は2 waveの最大値だけでなく格納後FP16 scaleによる丸め直しが契約。FP8/host mirrorは除外 | maxを31/32境界、0/飽和/非有限・追記でbyte一致、appendとround |
| **1-G05** router lane内を勝者木にする。 | 条件待ち | native_routerの勝者lane別加算順は必須。勝者laneだけの木でもWave32全体が分岐を扱う | 8勝を同lane/分散、全同値と非有限、ID重み、VGPRとround |
| **1-G06** MMVQのwave間集約を分散。 | 条件待ち | native_mmvq_multiでNW>1と複数出力が必要。TSの横断和を分散すると加算順が変わる | TS無効の出現率、端数・3列のbit一致、LDSと集約末尾 |
| **1-G07** QSA indexer追記の直前tailを同じCTAで退避。 | 先行検証 | native_qsa_indexerはpos=0/4セル境界でdead/pooledも更新。逆方向のrestoreでは退避代用不可 | grp=0非batch、全4位相×拒否後の次選択、dead/block_pos/pool・起動数 |
| **1-G08** QSA radixの境界binだけ精査。 | 条件待ち | qsa_selectでwideはreachがfit超、またはcountedかつ>22528等。通常32Kは約8192 blockで対象外 | 実dispatch後に閾値±1・同点・tail1–3、ID一致と溢れfallback、選択時間 |
| **1-G09** 完全常駐INT8 QSAの選択IDを連続ページ単位で渡す。 | 見送り | QSA tieで部分ブロック。32bit×3記述子なら4セル16→12 B、3セル以下は得なし | 実ページ充足率と索引込みbytes、64境界の部分tie復元と再参照減が大きい場合だけ再審 |
| **1-G10** prefill expertの128行タイルを直引き。 | 条件待ち | H11Pのpはbatchローカルでe0とspp依存。既存64行tile表を単純流用すると奇数/空expertがずれる | H11P発火を確認、0/1/64/65/128/129行とbatch境界、表生成込み時間 |
| **1-G11** H11Pの無効activation行はglobalから読まない。 | 条件待ち | H11Pの無効行は同じ末尾を再読するのでcacheに乗りやすい。分岐でprefetchを妨げ得る | 1/15/16/17/63/64/65/127/128行で出力と実VMEM/DRAM、tail P95 |
| **1-G12** prefill選択IDを使い切ってからリング化。 | 先行検証 | prefill_initは複数用途の最大arena。T16384→B1024のID約120.18 MiB差はpeakと同義でない | plannerのmax比較、two-pass offで端数・絶対位置・attn_h stride、peak/TTFT |
| **1-G13** 二群GDN splitの出力を使わない群AでQと内積を省く。 | 見送り | verify_recordのB群splitはSTRATA_GDN_SPLITとB≥2行が必要。通常T=3は2+1で発火しない [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/verify_record.inl#L563-L593) | T=3で起動ゼロ確認、T≥4の実発火がある場合だけ状態/B出力/P95再評価 |
| **1-G14** QSA mergeのsoftmax係数を列で共有。 | 条件待ち | decode merge_v2は任意、n_actで既に短縮。共有barrierで短文のexp削減を相殺しそう | V2の0/1/7/8/9 chunk、dead/非有限と順序、ISAのexp・merge時間 |

#### PLE・MoE・転送

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **1-M01** PLE Q8_0を圧縮状態でH2D。 | 先行検証 | prefill_runのrawはIQ4_NL用、Q8_0はFP32。prefill_run_chunk_setupで遅延時pending解除後にuploadが早期returnし得る [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/prefill/prefill_run_chunk_setup.inl#L143-L192) | gather遅延と2chunkの世代印、layer1入力一致を先に確かめ、同pinで16K実H2D/復号/TTFT |
| **1-M02** PLE先読み外れで不足I/Oを先に発行。 | 先行検証 | gather_batchのdirect・16 token以下・部分hitは未使用ticketもcollectしてから不足分。queue満杯では順序だけで進まない | 未使用1件を遅延、1hit+1miss/深さ1と通常、reset/短読/全hitエラー、発行時刻/P99 |
| **1-M03** 進行中の同じ物理ページreadをticket横断で共有。 | 条件待ち | PleReader::issueはページ開始で既に統合し跨ぎ行・2ページもある。開始位置一致だけでは欠落 | 4K/8K一部重複・逆順collect・短読。同時重複bytesやロック待ちが利得未満なら打切り |
| **1-M04** PLEの2-gram/3-gram生Q8パックを別々に再利用。 | 見送り | gather_batchは16head一括だがPleReaderは各行もcache.find。片側一致だけで物理read減らず二重保持 | 同総RAMで2語前だけ変更、8行hit時hash/copy、世代/EOS、P99 |
| **1-M05** 長い一過性prefillでdecode用PLE行を追い出さない。 | 条件待ち | RowCacheは既に8-way CLOCKで再参照保護。試用枠はwayを奪い話題変化に逆効果も | 会話A→長文→A/Bのread/P99と新話題初動を同容量で比較 |
| **1-M06** PLEの小区間ごとにI/O→upload→演算を重ねる。 | 条件待ち | ple_gatherは既に次chunkを非同期化。copied/raw_free eventを区間間で単純再使用すると上書き | 1-M01の遅延確認後、2面総量固定。履歴/出力、page統合損・DMA数とlayer1待ち |
| **1-M07** H11Pが実際には使わないprefill用workspaceを予約しない。 | 先行検証 | prefill_planのp1a_packは1層だけ適合でも真。実fusedには回転なし、mixed_h、H_bytesも要る | stream_all_min前後・端数1・非対応1層混在でmoe_set_bytesと実確保/arena peak |
| **1-M08** MoE down一時行列を列タイルで使い回す。 | 条件待ち | prefill DmはCPU/peer書戻し・dm16補正も共用。1層でも全幅要求なら最大枠が残る | 全常駐層・同4096入力で256列化、H再読・合成値・peak/TTFT、再DMAなら終了 |
| **1-M09** staged MMQのrouteメタデータをGPUで安定整列。 | 条件待ち | staged prepはmappedでもID転記が前層slot/src同期を兼ね、tier sortでoffset順が変わる | 非fused MMQ/CPU-peerなし、256-bin偏在・16群端数・tier sortでoff/slot/src一致 |
| **1-M10** 疎なCPU expert担当では必要行だけD2H。 | 条件待ち | 非stream_allは早期D2H、必要token一意化は後段で既に実施。候補は担当決定まで転送を遅らせる | CPU担当数固定で重複率を振り、行復元・転送量・層P95を先行全転送と比較 |
| **1-M11** 両側の仮想アドレスが連続するexpert DMAだけ束ねる。 | 条件待ち | device ringはMAXBLOB刻み、issuerは実byte。短blob・借用境界・世代違いで連続性が切れる | 両側登録範囲込みrun長、全て1なら終了。fold/releaseの内容・DMA数・先頭P95 |
| **1-M12** fused prefillで到着済みexpert区間を先行。 | 先行検証 | moe_fusedはring/3以下に抑えるが連続ID中の最終転送まで待つ。未選択expertにも解放必要 | 末尾だけ遅延、全/交互hit/空tile、used_of世代と出力、launch込みWaitCopy/TTFT |
| **1-M13** 非resident枠のリングを実際の層別配置で縮める。 | 先行検証 | ring_slots HIP既定候補96と実stage_slots下限、借用深さは別。縮小すると非resident数も変わる | STRATA_PREFILL_RINGを振って同chunkの借用→復元、総H2D/peak/初回decode待ち |

#### MTP・サンプリング・蒸留

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **1-D01** 頻出IDのMTP埋め込み側射影を先計算。 | 先行検証 | record_frontの履歴なしe2だけ可。capture_stepはtokenがGPUで直前決定し、host判定やFC後上書きでは計算費が残る | T=1の実hit率×FC時間、4MiBの常駐機会費とGPU分岐、T違いのe2一致 |
| **1-D02** 既に量子化した採択行を再利用。 | 先行検証 | capture_roundの採択行再量子化に対しK/V用xq_はQ射影直前まで生存。catchup全行offの採択ゼロは対象外 | T=2/3/5、qfuse両方、行0aliasと2304 B一致、行コピー込みlaunch |
| **1-D03** MTPの段・絶対位置をGPUで再生。 | 先行検証 | MTP stepとverifyのqsa_step_fill・Q/KV/index3領域は別、後者のstrideはTではなくMT | p=3/4・末尾・T<MT・拒否直後、multi-copy対照と入力待ち＋GPU展開 |
| **1-D04** ドラフトlogit一時領域の過大予約をなくす。 | 先行検証 | mtp_load_bindは語彙/共有判定前にlogits全幅を確保。Q6_Kは必須だがsubsetで狭め得る、複数slotは行数別 | 4×max_t×(全幅−95324) Bの差、subset欠落/full/共有の上限と実peak |
| **1-D05** MTP起動時のGPU往復を避けてQ4 headを構築。 | 条件待ち | make_q4_headの往復はQ4 head時だけ。native_headのruntime packと生GGUF行は同一とは限らない | 非連続IDで変換後canonical/packed byte、major faultと冷READY P95 |
| **1-D06** Top2診断の全logit読戻しを削る。 | 見送り | record_top2は定義のみでMTPの現経路に呼出がなく、serve側は値を読むだけ。flagは融合を止める [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/mtp_load_bind.inl#L576-L596) | 既知の第2位になる拒否例の呼出・−1率・D2H。ゼロなら削る転送は存在しない |
| **1-D07** 確率消費者ゼロのgreedy専用で exp 集約を省く。 | 条件待ち | packed Q4非coupled限定。greedyでもgenerateのコスト・累積確率・lookup chainが確率を消費しうる | Q4 armで消費ゼロを確認、tie/非有限IDと窓幅、exp/VGPR/時間 |
| **1-D08** 罰則履歴を仮説行ごとに複製しない。 | 条件待ち | generateのT×hist_n同期送信はserve罰則時だけ。CLIなし、既定のprompt/過去turn除外で全履歴ringは不可 | 0/短/上限とpen_prompt二値、途中拒否・再開でpenalty_rows一致、転送/P95 |
| **1-D09** 罰則を疎な(block, ID, 回数)にまとめる。 | 条件待ち | samplerのsplitは各4096語で走査するがfreq=±0ではknown_hit_countが再カウントしない | split実到達、同一ID連続/全別、freq値別の候補順位と疎表準備込み時間 |
| **1-D10** Top-Kの区間ごとの候補数を上限証明で節約。 | 条件待ち | samplerの通常top-kとspec確率はmergeが別。greedyでは不発、追加パスで全区間しきい値が必要 | K=1/64、4095/4096同点と一区間偏り。ID/確率/乱数、補完率とP95 |
| **1-D11** 蒸留captureの不変基底を一度だけ保存。 | 先行検証 | Capture::openは約105.09 MiBの語彙/基底を系列ごとに複製。CRCはMTP全体を識別しない | 同基底2系列を単調位置のまま別々に復元し旧loss、語順変更/末尾欠落/書込量 |
| **1-D12** 語彙外失敗と順位失敗を分離し、定数サイズの語彙を修復。 | 先行検証 | verifyは全幅row0をCPUへ送るがCapture::commitはsubsetのみ保存。旧ログから語彙外勝者は復元不可 | subset外に唯一正解の合成例、実脱落率→交換後のCRC・特殊ID・未知会話 |
| **1-D13** 後段の誤りに到達頻度と検証費を反映したmargin蒸留。 | 条件待ち | captureはmax_t=2必須、次段でxq_を上書き。spec3指定だけでは教師ペアが取れない | 先頭拒否/2段目拒否/全採択で教師対1/2/2、段の入力・anchorと従来KL/確定token |
| **1-D14** 行列を追加しない、深さ別の疎なlogit補正。 | 条件待ち | SMTPOUT1はscaleのみでbias非対応、packed Q4融合前の補正が要る。既定Q6は不通 | 混同対の会話横断再現、ゼロ補正の同点/確率と未知JA/Codeの深さ別採択 |
| **1-D15** 蒸留の前向き・勾配で同一特徴を再利用。 | 見送り | 現Adamは全行更新で分母キャッシュ不可。16例×95,324行×64blockで特徴だけ約372 MiB | mask固定で全行学習と品質同等の場合だけ、loss/勾配・RSS/epochを再評価 |

#### 長文・KV・再開

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **1-K01** KVA state-only層で旧KVの全量先読みをやめる。 | 見送り | prefill_runのKVA ANY_MODEL例外・近似state-only・streamed・p0>0が同時に必要。先読みoffでもstage本体は全量 | 2片目も近似対象を用意しp0 mod4の隣接セルとcopy/TTFT。対象層ゼロなら打切り |
| **1-K02** 長いprefixへの短い追記で、選ばれたページだけ取る。 | 条件待ち | prefillのD2Hはident_table依存。compact一覧に表を流用すると新規KVの書戻し先破損 | 64K+128 token、選択和集合とPCIe/TTFT、先頭端共有と全選択でKV一致 |
| **1-K03** KV map失効後の全slot memsetを省く。 | 条件待ち | layer_qsa_kvではmapとstateのpage_tableがalias。mode1はmap失効、STATE_HASHはhost側で未初期化slotの安全を証明しない | slot毒値、異会話で1〜3セル上書き→拒否→再開始。読出値・reset/初回時間 |
| **1-K04** 同じVRAMでKV常駐枠を層ごとに割り振る。 | 条件待ち | sessionのfirst＋一定rest strideは異サイズで重なる。1行最大514ページ、3行なら1024枠では安全上限不足 | 10層carve非重複、3行互いに疎・最大窓でページ欠落、総VRAM/miss bytes/P95 |
| **1-K05** 複数検証行をまたいでKVページlookupをまとめる。 | 条件待ち | kv_streamはCASで同一page miss readを既に1回化。削減はlookup/stamp、hit率の分母が変わる | 同slot全重複/無重複と別slot同ID。固有missと読出値、resolve時間 |
| **1-K06** ほぼ全ヒット用のKV resolve＋copy。 | 条件待ち | kv_streamはkernel境界でmap公開。単一CTAではbarrier必須、INT8 copyの稼働threadは一部のみ | miss0/1/全入替を交互、graphでslotとコピー完了、120 CTAの起動と最悪P99 |
| **1-K07** 単発・有限windowのドラフトKVを真のringに。 | 先行検証 | MTP有限windowに対してresident=0の単発はring要求を無視。既定32K同士は節約ゼロ、64K以上のみ | 約32,844セルと4セルwrap、最長lookup・全拒否の生存セル/ID、32K/64K/128K peakとTTFT |
| **1-K08** 復元時も共通祖先の完成ページは転送しない。 | 条件待ち | snapshotのstreamed part0〜3はhost alias、part4 device。saveのunchanged値では復元先世代を証明不可、fixed coldは既存拒否 | A→B→Aの世代再利用、異chunk・tail1〜3、pooled/dead/mtp hashと実H2D省略 |
| **1-K09** snapshot restoreの層別syncを横断コマンドリストにする。 | 先行検証 | restore transfer_queuedはprivate stream、refresh_residencyはnull stream。同期削除だけではmode2 ringを先に更新 | 全park復元の遅延/途中失敗、未完公開/早期free防止、P95とpeak pinned |
| **1-K10** 最長prefixではなく増分TTFTで再開先を選ぶ。 | 条件待ち | conversation_cache::bestはfloor未満を捨て最長候補のみ返す。park-gainは復元費ではない | 現席32K対parked+1/+4K・同長別slot。画像/cvec/tieとTTFT/P95/他slot停止 |
| **1-K11** 分岐履歴から保存前にcheckpointを選別。 | 先行検証 | generateで周期とtailが同時成立。保存しなくても次の周期を進めないと即再試行、tailも消し得る | 16384跨ぎと同時tail/ckpt=0/pin/root/turnを時系列再生、保存差し引き再読とP95 |
| **1-K12** RoPE表を絶対位置の上限まで段階生成。 | 先行検証 | sessionのRoPE表を他層とMTPが借用、builderはpos0始まりで登録長device別。ポインタだけ進めると位相が巻き戻る | 旧末端±1・mRoPE/YaRN/別sessionで全長FP32一致。32K表8MiB、初回TTFTと延伸P99 |

### 第2集

#### Hyper-Connection・dense・graph

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **2-H01** HC upの全CTAで繰り返す係数生成を1回にする。 | 先行検証 | rdna_gr::up_bodyでBF16 T=3の128 CTAが同じfold/rs/SiLUを反復。Rと次半層aliasで表の寿命制約 | pending write別のlo/rs/inject_outと出力bit、追加launch/read込み時間とL2 |
| **2-H02** Q8出力をCTA内32列で確定する。 | 条件待ち | rdna_gr::q8_tailはQFUSE実経路のみ、汎用q32と別。128→64 CTAで並列性低下 | 発火数、連続replayで32列境界のcode/scale/sum/counter、spillとround |
| **2-H03** HCの4チャネル積和をwave内でまとめる。 | 条件待ち | up_bodyのT=3/QFUSE offの4×4配置でR/bo_prevが散り、木状shuffleは4項逐次和と異なる | 加算順・alias・符号0、VMEM/VGPR/round |
| **2-H04** HC down末尾の余ったwaveをRMS和へ使う。 | 見送り | rdna_grの17番目CTAで4行だけでもact分岐済み。RMS担当を移すだけでは総仕事は減らない | ISAの無効dot8とCTA待ち。実際に偏りが出た場合だけbarrier・同順bit・末尾P95 |
| **2-H05** MTP batchのSwift 256×8 routerを2発で処理。 | 見送り | mtp_bind_record::record_restはconst T=1。複数行は別のmtp_batch_slots::record_rest_slots [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/mtp_bind_record.inl#L310-L327) | n_acc>1の実到達時だけ別経路で再審査、256×8 tie/NaN/ID/重み、launch/P95 |
| **2-H06** GR upmixのLDS paddingをXOR配置で不要に。 | 先行検証 | gr_upmixのum_fragは連続16値。8値XORはペア順破壊リスク。32 KiB化しても512 thread/VGPR制約 | WMMA断片の全byte・端数15、bank conflict・同居CTA・prefill |
| **2-H07** mixer出力の使われないFP32副本をstoreしない。 | 先行検証 | prefillのhalf=0かつtap/dump/HC_UPMIX_CHECKなしに限定、half=1はCPU/量子化の読者あり | mixed poison、BF16x2/tap/後続出力/fallback、論理5GiBと物理DRAM/TTFTを分離 |
| **2-H08** prefill GDN alpha/betaを1回の射影＋epilogueに。 | 条件待ち | prefill_helpersはldy64の32行射影2本、gateはv>20厳密。WMMA化でBF16低位補正と順序を壊し得る | BF16x2 offと20±1 ULP/非有限・終端state、2 GEMM＋gateとTTFT |
| **2-H09** prefill RMS+RoPEの全行LDSを省く。 | 先行検証 | rms_rope_rowsはin-placeで相方先読み。block_sum同期は残し、二乗丸めとmRoPEを保持 | qsa_nr_parityの128/256・alias別/同・表fallback、追加load/LDS/時間 |
| **2-H10** GDN prefillの同じQ/K head内積をwave間共有。 | 条件待ち | GDN WMMAのGW_VPK=2だけ。quad不達、2KiB共有はwave内waitだけで足りずCTA同期、β/decayはvh固有 | T=16n±1と異β、全state・prep＋scanと同期費 |
| **2-H11** GDN prepで求めたdecay表をscanで再利用。 | 条件待ち | GDN表は16token/headで128B増。末尾glはゼロ埋め後sg[15]、実行最後や比で代用不可 | split/非splitのT mod16全種、state/出力、H12なしでexp・scratch/合計 |
| **2-H12** GDN一時領域の2枚の下三角だけを詰めて渡す。 | 見送り | 非splitのtpはyの別名。512→272 halfでも割当peak不変、非有限で構造0を仮定不可 | split scratchが律速時だけ全タイル復元・非有限fallback・alignment・peak |
| **2-H13** 全verify graphのupload待ちをまとめる。 | 条件待ち | verify graph既存execは早期return。NoEvictはupload成功保証ではなく冷間のみ | 新規upload本数、途中OOM/遅延失敗時のshape毎fallback、初回P95/peak |

#### 量子化・資産・LoRA

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **2-Q01** 同寿命のnative dense行列を整列slabに束ねる。 | 先行検証 | NativeDenseの2MiBはRTX推定。行列ごとの解放/packed登録にslab内アドレスを混ぜると二重解放 | 小大混在・途中失敗・再loadでoffset/alignment/解除、gfx1101の実VRAM・起動P95・expert枠 |
| **2-Q02** raw token embeddingだけ、頻出行の小さなVRAM表へ。 | 条件待ち | NativeEmbedは全VRAMも可、SwiftのIQ3名だけでembedding型やmapped到達は決まらない | 同VRAMでhot 0/512/4096、全IDbit、JA/CodeのPCIe・TTFT・追い出し費 |
| **2-Q03** Q8_0 LoRAの因子をランク空間で回して丸めやすくする。 | 先行検証 | mix_lora_mergeは未整列blockをF16へ退避し得る。回転で型やALS回数を変えると比較が崩れる | 同rank/型/ALSで恒等対回転、丸め前BAと再読holdout誤差、片方F16なら除外 |
| **2-Q04** GDN QKV/Z用LoRAを共同右基底へ圧縮。 | 条件待ち | _split_fused_qkv_gate_pairは同じAを複製済み。本体MMVQ融合はLoRA共通射影の証明でない | 異なるA・同一入力のみ、QKV/Z別誤差と実bytes。Aを一度だけ実行する経路なしなら速度は対象外 |
| **2-Q05** MTP dense Q4の起動時二重保持をやめる。 | 条件待ち | mtp_load_bindのQ8/Q4二重保持はdense変換のみ。mtp-rt-q4はexpert型。台帳上all armはCode性能低下 | dense単独で常駐不足を再現し、共有slot型/Q4 byte/fallback、実expert枠や総時間 |
| **2-Q06** SwiGLUの出力振幅で量子化グループを並べ替える。 | 条件待ち | mtp_rtは既製Q4を通せるため原本証明でない。群内置換ではmax不変、群間置換でdown scale変化 | 同由来原本で恒等・群内・群間を比較、活性誤差とdown再量子化、採択長と確定token時間 |
| **2-Q07** ドラフトheadの共通成分を引いてからQ4_0化。 | 条件待ち | make_q4_headの定数シフト不変は実数のみ。台帳head armはCodeで元Q6より遅い | 同95,324 IDのQ6/packed Q4 c=0/あり、別会話の教師順位・連続採択・総時間、CRC更新 |
| **2-Q08** 厳密vhead二段選別の残差上限をブロック別に。 | 見送り | vhead_bitplane現式で真の勝者を除外する合成反例あり。既定のQ6 packed/T=3はnative_head/verify条件で対象外 [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/kernels/cuda/vhead_bitplane.cu#L376-L432) | 2タイル反例と全行argmax。丸め・非有限・同点を覆う上界を証明するまで分割不可 |
| **2-Q09** IQ3_XXSの形式を変えず活性誤差で合法符号を選び直す。 | 条件待ち | Swift A/Bは一部型18があれば通る。IQ3_XXS格子と符号表は型21/22へ流用不可、原本未確認 | GU/down実型・由来突合、型18を合法符号往復。xΔW/稀expert/KLD/Needle |
| **2-Q10** HC BF16を精度を落とさず12 bitで運ぶ。 | 先行検証 | rdna_grは実行BF16をuint4読出。0を含む指数分布と整列で12bit利得が消え得る [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/kernels/cuda/rdna_gr.cu#L400-L430) | 256値で適格率p集計、平均overhead≥128p Bなら容量益なし。全bit・VGPR/round |

#### 起動・RAM

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **2-R01** 起動時のexpert profile fillを2面パイプラインに。 | 先行検証 | profile fillはadmit後に通常blobを同期、nibble別。expert_cacheはpoolなしだとstream0非同期、fills_増は完了でない | 2面再利用直前を遅らせ途中失敗、公開fence・末尾最大512B・slot CRC、cold READY/pin peak |
| **2-R02** 起動時に二度と読まないモデル範囲だけを段階返却。 | 条件待ち | 層別releaseはrole_ptrなしexperts.bin用。GGUFの別roleは物理page共有、外向き丸め不可 | 同page末端の2roleと借用復元。内側の消費済みpageだけでMemAvailable・fault/read・初回P95 |
| **2-R03** CPU専用repack scratchを非pinnedに分ける。 | 先行検証 | WeightTableは非Copy入力scratchを2×strideと共にpin。CPU入力寿命とDMA出力寿命は別 | skip後実量、混在/4MiB境界/不足でbyte、pin peak/READY。scratch=0なら終了 |
| **2-R04** 不変GGUFヘッダを起動内で共用。 | 条件待ち | GgufFileキャッシュはpath/size/先頭4096で照合しlock中にtensor/metaを複製。共有化前に世代誤認防止 | 同prefix/sizeで後方header差替、旧handle後のoffset、再open/lock/heap peak/READY |
| **2-R05** 起動を通じたWILLNEEDの総予算を作る。 | 条件待ち | WeightTableは既に64MiB窓。dense/head/MTPの助言が未消費のまま重なる場合だけ共通上限に意味 | 同ロード順で重複除外の未消費最大値、cold/warmのPSI/read/READY |
| **2-R06** MTP dense.binを小窓で直接最終位置へ。 | 先行検証 | MTP sharedなしはdense全量readと同期。q4_はall/proj指定時でmtp-rt-q4資産名とは別 | flag別到達、窓境界/穴/末尾切詰めのhash/失敗、staging二重確保なしのRSS peak/READY |
| **2-R07** WidenF16だけ16ビットで送りGPUで展開。 | 見送り | WidenF16はcodesかつscales_fp16 planeのみ。nativeでskipやBf16Highは対象外、GPU一時枠増 | skip後の対象bytes÷2から上限、launchを上回る時だけ65,536値一致とREADY/VRAM |
| **2-R08** 起動中の未反映pinを短命なclaimに計上。 | 先行検証 | pinned共有tmpfsのleaf中心予算で親上限・未反映claimが盲点。既確保reserveの二重控除にも注意 | 親だけ制限/子maxに2並列claim、一方失敗・再試行の残高、不要拒否と上限 |
| **2-R09** WeightTableの連続Copy planeを入力側でまとめて読む。 | 条件待ち | WeightTable::read_atはstdioなので呼出数とsyscallは別。WidenF16/skip/別出力面を連続Copyに混ぜない | 実syscallとCopy run長、iov途中短読/EOF/面再利用でbyte一致、readとcold READY |

#### サーバー・デスクトップ

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **2-S01** Tokenizer初期化後に元の辞書を保持しない。 | 先行検証 | _mainのvocab.json経路は元辞書とmerges保持。Tokenizerはids/ranks別構築だがtokens/typesは現役 | 同packの別processで全ID、起動peakとREADY後PSS。allocator保持でPSS不変なら棄却 |
| **2-S02** 満杯になったTokenizerキャッシュに新しい話題が入る道を作る。 | 条件待ち | _encode_plainの20万上限は≤256文字の異piece。Qwen4は語彙直hitでBPE迂回し満杯率と費用が別 | code↔JAの再missとBPE呼出、ID/ms/千字/RSS/並行待ち |
| **2-S03** count専用で一致prefixの既存ID列をコピーしない。 | 先行検証 | _count_tokensは長さのみ、PromptEncoderはstore=falseでも完全一致list化と部分slice。mark一部省略は済み [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/terminal/tools/strata_tokenizer.py#L591-L643) | 完全一致・max_special_len−1境界・plainだけ変更、同数/LRU不変、count API割当/p95 |
| **2-S04** 非既定の思考モードでJinjaの履歴描画を再利用。 | 条件待ち | effort既定start、endでもhigh/xhighは1回。3回はoff等、startswithだけでは履歴同一性を証明しない | tools/assistant途中/引用thinkで履歴・special位置・最終ID完全一致、3回出現率×時間 |
| **2-S05** 制御タグを含み得ない履歴チャンクはタグ検査を即終了。 | 先行検証 | frontendのCONTROLは動的で「<」だけの判断は不正。候補ありは最長順とtool外枠例外必須 | 非「<」制御語・重複接頭辞・分割tool・記号密コード、ID/plain/CPU時間 |
| **2-S06** API監視の長文ログをロック内で毎回再連結しない。 | 条件待ち | _capturedの共有lock連結はapi_monitor既定off時不発。各262144は文字、GET再結合へ転嫁し得る | Unicode262143/4/5、並行GETで本文/切詰め/順序、OFF保持0とON lock p99/総時間 |
| **2-S07** BGENにも世代付きprefix差分転送。 | 条件待ち | generate_batchedは単独GEN、競合BGEN、後続BCOはCSV。PromptWireは直前1件mirrorでKVとは別 | 交互32K、GEN→STOP→BGEN/再割当/再起動。未実行missだけ再送、ID/生成回数とpipe bytes/TTFT |
| **2-S08** coalesce待ちを到着通知で早く終わらせる。 | 条件待ち | _coalesceは非画像COALESCE_PREFILL>1。10msの不足待ちと成立後待ちは別、到着だけで32token/総量条件を満たさない | 1/9ms到着と31/32token・満枠/取消/期限、先頭TTFT・成立率・後続p99 |
| **2-S09** TURN_ID境界をslot更新時に索引化。 | 見送り | _slot_prefixは完全継続で探索せず部分一致も後方block化済み。索引を足してもID一致/他枠比較が残る | 通常続き対長い未区切り分岐の探索数・slot_cv p95。長距離が頻発するなら再考 |
| **2-S10** エンジン起動とテンプレート準備を重ねる。 | 条件待ち | 非lazy単体のREADY後にChatTemplate作成。重ねられるのはlocal compile等でengine依存probeは不可 | 冷温のJinja区間、初回正常応答、構文/起動失敗で残存子・早期受付なし |
| **2-S11** ストリーム追記でMarkdown全文を再分割しない。 | 先行検証 | Markdownの完成部memoでも更新ごとに全文split、16行以上2走査。600字付近の確定境界が動く | CR/LF・15→16行・599→600字・数式59→60・未閉鎖/編集のDOM比較、UI p95 |
| **2-S12** 長いデスクトップ会話で固定履歴を再走査しない。 | 先行検証 | storeの全件絞込後40件取得とpatchAssistant全配列map、Chatの各行3回run検索は既存coalescer後も残る | 1000件にlocal/timeSkip/空欄/写真、再開/戻しのpayload/対象ID、送信時間と追記UIを別測定 |

### 第3集

#### GPUカーネル

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **3-G01** H11P downの出力を協調storeに変える。 | 先行検証 | H11PのD16無効時、128×128 FP32出力は64 KiB。再利用できるwt+btは36 KiBなので全転置不可、32行単位に限定 | 1/31/32/33/127/128行でslot・出力一致。barrier込みstore transactionとTTFT |
| **3-G02** 同一expertのfeature tileを近接実行。 | 条件待ち | H11Pのgrid-strideで同一expertが128行tile1個なら再利用不能。128行超の実分布とCTA同時性が必要 | 128対129、偏り512行で順列の全単射とL2/activation再読、prefill時間 |
| **3-G03** 短文QSAで4 queryの同じK/VをWMMAタイルにまとめる。 | 先行検証 | qsa_prompt_attn_wmmaはSwiftで16/2=8頭ずつ。後続行の未来Vをmaskだけで除外すると共用vmaxに混ざる | 63/64/65、後行Vだけ極大化。前行不変、個別scale、奇数端、VGPRとTTFT |
| **3-G04** packed Kを片側waveで読み、復号前に交換。 | 条件待ち | qsa_prompt_attn_wmmaの両半waveのアドレスは既にcoalesceしている可能性。packed交換は16ワード＋scale分増える | 幅15/16/17・負pageで断片一致、ISA load数と実transaction、shuffle待ち |
| **3-G05** 次K・現Vのloadを別のWMMA計算へ重ねる。 | 条件待ち | 同WMMAは現V16＋K32ワードとQ・accが生存。さらに次Kを抱えるためspillの懸念 | 現Kの最終消費後に16セルだけ先行、split別のVGPR・scratch・waitcnt |
| **3-G06** online maxが不変の有限行は再scale係数を1にする。 | 見送り | 再scale expはsub==0の有効行のみ。全行不変判定の共有同期と丸め維持に対し節約が小さい | max不変/全更新/全maskのISAでexpと同期を比較、露出待ちがあった時だけ再開 |
| **3-G07** 長さが混ざるslotの実在するQSA chunkだけを詰める。 | 条件待ち | qsa_decode_attn_slotsの固定gridに詰めるだけでは起動CTA総数不変。merge_v2以外は未書込tailを読める | 幅1と2051の混在、尾部毒値、slot入替・graph再生。計画込みP95と実行CTA |
| **3-G08** QSA decodeが1 chunkのとき部分和の書戻しとmergeを省く。 | 条件待ち | qsa_decode_attnのcapは大きくreplayでstep幅だけ変化。host既知で専用形状を選べないとmerge廃止不可 | 同じgraphで63→64→65、空/全mask/±0。D2Hや再captureが必要なら棄却 |
| **3-G09** IQ3_XXSの符号表をparityで分解。 | 見送り | H11Pの既定HGRID宣言値は41,988→40,068 Bでも実装内のLDS計画項が既に3。符号表縮小だけではその境界を跨がない [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/prefill/moe_fused_iq_hip_h11p.cuh#L165-L205) | 128符号に加えコンパイル実メタデータ。実LDS境界かbank競合の改善があるときだけ再開 |
| **3-G10** 複数expertの端数をCTAの独立wave群に詰める。 | 条件待ち | H11Pの全CTAが単一expertのblob・srow・barrierを共有。空waveを再割当するだけでは別重みが混ざる | 1/63/64/65行のexpertに逆符号重み。GU/down/slot一致、実tail率と追加launch |

#### 長文・KV・再開

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **3-K01** QSAスコアを分割し、上位候補だけマージ。 | 先行検証 | prefill_initのsel_scoresはGDN/MoE/HCとのmax共有。score縮小はpeak減と同義でない [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/prefill/prefill_init.inl#L331-L356) | 2050–2055/全同点/分割末尾、上位513＋独立tailで全ID、64K/256K region・時間 |
| **3-K02** QSAスコアを厳密な上下界で枝刈り。 | 先行検証 | verify_helpersでHIPはselect_long_on=false。qsa_block_scores_longだけでは不達、通常scoreで4頭丸めを覆う [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/core/verify_helpers.inl#L108-L118) | INDEXER_INT8 off、相殺/1ULP/tie/tail/拒否後に上界違反ゼロ、除外率とverify |
| **3-K03** 検証窓の先頭queryで候補順を一度作る。 | 条件待ち | qsa_select_scores_warpは既に最大8行でkeyを一読。proxyの直列化はn=1で無益 | K02確立後同slot n2/3で後続候補だけ変更、先頭不変・後段全IDとGPU総時間 |
| **3-K04** 完成過去区間を因果IVFで束ねる。 | 見送り | verifyは暫定appendし採択後再構築。可変pooledからcentroid更新で棄却未来が過去を変える | 同prefix/異棄却/異chunk、64Kの1.6万keyで索引維持・readが全走査に勝つ場合だけ再審 |
| **3-K05** 前QSA層の選択を次QSA層の先読みだけに使う。 | 条件待ち | verify_initのsel_は層ごと上書きで9遷移分の退避要。前層一致と次層host missは別 | 予測∩次層実miss、reject/slot交替の世代、余分PCIeとexpert競合込みP95 |
| **3-K06** host-only選択KVはCPUで部分attentionし、GPU結果とマージ。 | 見送り | 通常resolve後はhost missもVRAM化済み。merge_v2は選択式。Q＋返却だけで約32KiB | 0/8/64 missのID/統計/同期と次窓再miss、CPU expert併走P99/KLD |
| **3-K07** GDNの確定済み更新因子を複数窓にまたいで保持。 | 条件待ち | GDN行列とconvは同一stride、T=1自己commitとfused commitもあり通常commitだけでは不整合 | 1行→3行全拒否→部分採択→park、L2/4/8でhash/conv/長期KL/flush P99 |
| **3-K08** checkpointのない途中分岐を近似GDN再生で開く。 | 見送り | prefix KV復元はdead/spareやGDN checkpointを代替しない。512行60MiBはFP32行列＋conv約62.81MiBに近い | 分岐mod4反復、厳密cache非混入と複数Needle/長期KL、補助状態込みpeak/厳密再読TTFT |

#### PLE・MoE・転送

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **3-M01** CPU/PCIe分担で「何個」だけでなく「どのexpert」を選ぶ。 | 条件待ち | expert_source_adapterはpcie_numまたはmodel有効と対象層限定。ADAPT_FETCHはusage選抜済み | 同じnmissでnt偏在だけ変更、判断込み層P95・H2D・logit、staging上限厳守 |
| **3-M02** cold待ち中に独立slotだけ1層進める。 | 見送り | verify_batch_runのexec_bmは行集合単位。単一会話の投機行は独立slotでなく、途中層にcommit境界なし | 2要求片方coldを注入、逐次比のKV/GDN/採択と再capture込みP99 |
| **3-M03** expert常駐統計を採択・棄却別にする。 | 条件待ち | generateのusageはadapt、退避可、実slotでのみ。adapterは採否前に加算後減衰するので後から減算不可 | 棄却率を振り2窓でverdict後に一度集約、昇格往復と確定token当たり待ち |
| **3-M04** 境界帯expertのGUだけ常駐、downを後から重ねる。 | 見送り | native_expert_layoutのdown_offはupの2倍、groupedは単一blob。分割で現在のCPU missを毎回DMAに変え得る | 境界帯で同VRAM、downの最低転送時間とGU/CPU待ち比較。再pin/SSD必要なら終了 |
| **3-M05** 小T・全hitではexpert group化をバイパス。 | 先行検証 | resident_plan_kernelはmiss時skip解除と全常駐異常plan_errを区別。全hit直参照でも省けない | T=1–3、重複率両端、異常slot。順序・エラー一致、D2Hなしverifyとgraph数 |
| **3-M06** 動的昇降格が割に合わない層を停止。 | 先行検証 | generate::adaptは全層gain順で更新上限を裁断。層別hit最適を足すと転送予算超過 | 同初期slotと全層上限で固定/現行/理想を再生。JA→コードの再開遅延・露出待ち |
| **3-M07** 非resident expertの和集合が小さい独立slotを同じbatchへ。 | 見送り | stage_batchはbkey単位でcapture。単一要求または全槽が同時に入れば選ぶ余地がない | 待機3/収容2で最古固定、FIFO比のmiss和集合、再capture込みP99・graph VRAM |
| **3-M08** CPU expertをspin待ちから完了駆動へ。 | 先行検証 | pool_dispatchのmode7は非static/numa_n_=0/複数worker/GU-downとも非Q2。最終GUは現状releaseのみ [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/src/kernels/cpu/pool_dispatch.inl#L149-L188) | 最終GUを遅くしてnt/workerを振り、量子化1回・欠落なし・出力一致、spin cyclesとP95 |
| **3-M09** 既存PLE slabをio_uring固定バッファとして比較。 | 条件待ち | PLE slab固定登録は二重確保なしでも回収不能RAMを増やす。DirectFileは既にAIO一括 | 同direct miss列、登録拒否・短読・close中wake、現AIO比cycles/read・露出P95・pin量 |

#### MTP・サンプリング・蒸留

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **3-D01** 蒸留ログの教師分布をTop-128＋残余に。 | 先行検証 | Capture::commitの教師は95,324条件付き。1例383,612→約3,344 B、新メタ別で固定基底は残る [コード](https://github.com/pengin0503/strata-RX7800XT/blob/ff9e87f3d18f84a8a41a18ba99042470ff506189/engine/include/strata/core/mtp_distill.hpp) | tail内順位だけ反転して集約KLと全KLの差を確認。旧形式holdout/SSD量、全幅診断は圧縮前 |
| **3-D02** draft headで位置ごとに連続した候補行だけ射影。 | 条件待ち | packed headのtieはtoken IDでなく変換前subset行順。標準Q6_Kは別経路 | 順不同語彙と区間跨ぎtieの全選択一致、固定窓でrecall・分類/再実行込みms |
| **3-D03** ターゲットが選ばなかった次点から1トークン補う。 | 条件待ち | pick_headは1位のみ、現generateはchooseとchainでchoose_hybridを呼ばず差し込み先が異なる | 未学習コードのsuffix外れ窓で仮の回収上限対T→T+1費用、要求間/拒否後漏れゼロ |
| **3-D04** 異なる深さのtarget情報を初段draftだけに渡す。 | 条件待ち | 既存tapは採否前の全行、fc_hiddenへの追加はK/Vも変え「初段だけ」に閉じない | 採択行選択後に限定し過去KV hash、初段一致と特徴採取費。旧captureに特徴なし |
| **3-D05** 確率生成で固定2段をまとめて検証。 | 条件待ち | spec_verify_rowは独立、既定pickはμ/NULL、greedy不通。まずnormalized q＋gate top/T=3のみ | 3語2段の一致/不交/重複を全列挙。出力結合分布・停止・EOS state、同期費 |
| **3-D06** サンプリングで実際に使う分布の重なりを学習。 | 条件待ち | 旧row0 teacherと別温度/cutの実qから重なりを復元不可、既定μは正規化qでない | 後処理済み分布を温度別にID外部結合、語彙外/切断込み重なりと実採択を検証 |
| **3-D07** 長文draftで「直近＋重要な遠方」を読む。 | 見送り | 既定mtp_window=32768と32K contextでは恒等IDで、追加できる遠方がそもそもない | 未読ID数0なら終了。別の有限窓で同数置換を試す場合だけ未構築/上書き禁止と長文採択 |
| **3-D08** 冗長なdraft expert対を一つの物理expertに。 | 見送り | loaderはgeometryとexperts.bin長を厳密照合、実行は論理ID直参照。単なる複製でVRAM減なし | 元重み由来とmappingがあるときだけ1対、同時routing・誤差・実blob減と回収枠 |
| **3-D09** 候補源の起動前に確定token数を予測。 | 先行検証 | generateの提案前省略はDFlash2のみ、MTPを作ってからpolicyがsuffix採否。choose_hybrid変更のみではゼロ | suffixが勝つ頻度×回避費からKV追付き・PLE先読み損・予測費を引く。正の上限が出てから学習 |

#### 量子化・資産・LoRA

| ID・元の案 | 判定 | 現行経路での根拠・制約 | 最小の反証／次に測るもの |
|---|---|---|---|
| **3-Q01** SwiGLUのup側とdown列に相殺するスケールを焼き込む。 | 条件待ち | SiLU後の32値量子化は群一様の2冪伸縮をほぼ相殺。既製Q4再圧縮では由来が混ざる | 高精度draft原本、gate固定、係数1/群一様/軸別。down誤差と採択/確定ms |
| **3-Q02** HC downの一部に疎な高精度残差を残す。 | 条件待ち | fused_grはQ8上下が揃うとlaunch_q8でreturn、rdna_grを通らない。HC Q8の品質低下をdownだけに帰せない | BF16/downのみ/upのみ/両Q8の局所再生、疎残差後の索引込み容量/時間/品質 |
| **3-Q03** HC downの量子化残差を少数基底で補う。 | 先行検証 | 補正入力は生Rでなく注入・norm後。SVD重み誤差の低下だけではmixed後を保証しない | 1層rank0/2/4/8、3-Q02と同byte、未見会話のdown/mixed誤差と追加launch後の時間 |

## 採否を更新する実機手順

1. [Swift A/B手順](../SWIFT_Q4LITE_AB.md) の同一シャシ・同一OSプロファイル・同一ビルドと資産を使用。まずdispatch/範囲が**実際に通るか**確認し、不発を改善0として数えず対象外にする。現行の基準はnative Swiftであり、mix-sの記録を再利用しない。
2. コードの不変性を主張するものはID、状態、同点、非有限、末尾、rollbackと再開を比較。確率サンプルは結合分布と乱数消費順を別に扱う。数値を動かす案はKLD ≤ 0.006、Needle 3/3、JA/Code/長文のholdout、長時間安定性を確認。検証を省いて通過扱いにはしない。
3. 短文JA/Code、16K一括、32K Needle、64K以降streamed、serve/複数slot、cold/warm起動は別層。中央値とペア差、P95、TTFT、定常tok/s、RAM/pinned/VRAM、H2D/D2H、プロセス・システムswap、意図したPLE以外のSSD I/Oを記録。最低3組をA/B・B/Aで交互に回し、差が揺れ以下なら保留。cap 15360 MiBのdisplay結果とheadlessは混ぜない。
4. 効果の時間上限は `ベースラインで露出した対象時間 × 実dispatch率 × 実ヒット率` を越えない（単純な削減モデルの場合）。GPUと隠れていたCPU時間、論理バイト、slot占有を直接tok/sへ換算しない。最初から2案を同時にONにしない。
5. 次を同じ対照として束ね、足し算しない：短文QSA `1-G02` と `3-G03`、score表とID表 `3-K01` と `1-G12`、MTP captureの固定部と例ごとの教師 `1-D11` と `3-D01`、PLE転送 `1-M01` と `1-M06`、expert転送順とready先行 `1-M11` と `1-M12`。後者が前者を補うときも単独対照を残す。
