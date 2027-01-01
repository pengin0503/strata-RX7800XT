# R24 — 共通推論基盤のレビュー・実装 (2027-01-01)

基準: `b3cdf9f61ad2a929a878d08fbcdb2d535c075199`（Block32の実機記録と最新レビューを含む）。[現行キュー](../NEXT_ACTION.md)、[既存レビュー設計](ENGINE_WORKER_DESIGN_2027_01_01.md)、[R23](RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md)を起点とした。G1の実機解決済み事項は再実装しない。

## 独立した変更の台帳

6並列の6.2 Astra Highと統合担当による実装。下記は条件数・テスト数・新しい環境変数数ではなく、異なる実装上の仕組み。各レーン合計148から、G3の実行レシートと取込側、G2/L2のcold slab費用と削減の一体化を重複分として各1件除外し、**146件**を保守的に計上する。

### Native KFD (17)
1. 実ページ丸め済みKV所有者の割当・配置共通化、固定見積り拒否撤廃。
2. 完了した要求のprefill/decode別FFN/LM転送量。
3. scalar/prefill/verifyでfence後のfresh IDだけ公開。
4. 分割LMの古いscore/pair排除と実slice合流。
5. probe flagとプロンプト文字列の独立解析。
6. 元のプロンプトを別名出力で破壊しない。
7. drafter明示OFFを引数順に依存させない。
8. `--skip-repack`のraw GGUFをTile16と誤認しない。
9. KFD RX VRAM/GTTの実確保・解放に基づく工程別ピーク。
10. wide WMMAでUpの寿命終了後にO/Down scratchを借用。
11. single-shot Tree16でfence済みtapの借用。
12. V1の実機fixtureでsigned zeroを切り分ける対照。
13. 複数shapeの数値失敗を隠さない比較継続。
14. poison・非有限値・未書込・列の正確な80 bit値を区別した比較。
15. mixed Q4_K K/Q6_K Vの正しい役割別射影（contextとdraft）。
16. Q6_K Downの1 planeと対応residual norm。
17. 実際の81 draft roleのsource/expanded/256B offset/ページ所有者を共通計算。

V1そのものは未解決。G13では対象PF256/512の一時領域4.875/11.375 MiBを削減する計画。G14のfixtureでは最大7,766,016 B借用可。G11の81-role形状fixtureは元1,632,578,560 B、slab 1,781,285,888 B、物理1,781,288,960 B。合成/host検証、実機数値・速度ではない。`STRATA_KFD_WIDE_PROJ_BORROW_UP`、`STRATA_KFD_DF2_SINGLE_TAP_LEASE`、`STRATA_KFD_DF2_Q6_VALUE_DOWN`は既定OFF。最後は対象draftの既存BF16 selector conversionと合わせて比較。

### 2GPU配置・計画 (20)
1. mixed physical Gate/Up/Downの実層別AR join/critical path。2. 同費用での最良FFN-only cutを共同LM比較の対照にする。3. 明示LM cutを尊重し、入り得ない指定をsilent overrideしない。4. 候補kと寿命に応じた物理FFN upload stage pin/device借用。5. 物理CUDA軸と最小AMD geometryを共有し、合法な狭い幅を受け入れる。6. AMD mirror/readとCUDA copy/returnの実relay行範囲、成功したRX FFN論理bytes。7. LMの単一job mirrorとcopy/return費用を区別。8. causal tailのO(1) chunk計画、従来kernel recipe/M1維持。9. 実行可能なnaive50/50対照を同じ方向別行・return scheduleで評価。10. integer convex makespan探索で方向別layer cutを決定。11. 2種の実microbatchと逆方向を一度だけ価格化し全転送bytes計算。12. CUDA benchmarkの実device probe/init/receipt identity。13. LM split/tailを固定V202048ではなく実Q6_K geometryから選ぶ。14. LM-only benchmarkを無関係なFFN条件・固定hidden幅と分離。15. raw dequant LM oracleでweight rowを入力間共有。16. oracle/resultの非有限値を正常max-errorにしない。17. Block32 activation roundingをdot/neuron loop外で共有（算術不変）。18. Gate一時領域を入力ごとに共有。19. FFN-only fixtureの不要FP16 mirror生成を省略。20. equal-run max-plus閉形式でmicrobatch walkを排除。既存採用済み配置は維持し、新しい順位付けは既存opt-inの中で検証。

明示cut 32768を誤って131328に上書きしていた例を修正。同じ転送対照0.727795/0.432068→両者0.432068（推定ms）。混在52層の推定最小cut k27→26（採用ではない）。72層、256K文脈、4096–4195行、64 microbatchまでの3000回配置計算は228.302→64.822 ms (3.52倍)、cut/checksumと予測時間合計一致。144条件の全128行cut総当りoracle、ASan/UBSan。Block32 CPU fixture H512 I512 M17は39.934→14.583 ms、8,704出力bit checksum一致。実機の通信速度ではない。

### 共通量子化 (23)
1. map expertでGate/Up wire metadataを別管理。2. 混在型の全行・部分slice演算子。3. 一致するoperator/strideのみactivation pack共有。4. RAM preloadでも型を保持。5. 単一型の旧device/serialized形式に混在bytesを誤登録しない。6. 物理軸（[D,I,2,E]を含む）からexpert stride。7. raw/SF4 directoryのuint32切詰め回避。8. 役割別scale数・Up NVFP4。9. identity scaleとfused aliasの不要vector排除。10. signed-zeroを含むbit一致SF4 repack。11. 登録済みdecoder/dotでCPU capability判定。12. 実wireのファイルspan。13. PLE隣接overlapを実wireで判定。14. S_K output layout overflow対策。15. 部分出力前に非重複・decoder存在確認。16. row decoderの事前束縛とunaligned scale header。17. 43-wire登録表からPython生成、F8のバイト保存。18. Q1_0。19. Q8_1/Q8_K。20. 符号付きI8/I16。21. writerは物理lengthを先に検査。22. 非2冪alignmentとbounded zero padding。23. strided C-order書出しの1 MiB scratch。

Q4_0 Gate＋IQ4_NL Upの実bytesでUp誤復号−8→−127。混在I16の256 logitsはF32計算対照とbit一致（mapped/copied）。16 MiB strided書出しpeak 16,778,317→1,050,133 B、ファイルSHA一致。CPU/物理wireの検証に限る。GPU混在Gate/Upの新演算子は未実装・未測定であり、旧単一型device形式では表現不能、既存対応経路は維持。

### KV/キャッシュ/長文 (25)
挿入ancestor保護、pin+path floor、split後の未一致suffix回収、direct/subtree pin分離、失敗時allocation/receipt原子性、free node再利用、実uncached chunk課金と先行pin、部分edge fork境界のrepin、prefix伸長後の継続、page directory移動、取得時transient peak、最終ownerのみ物理回収計上、completion tombstone保持しprompt/page解放、no-progress待ち停止、合成prompt move、要求/queue公開原子性、cold missの全prompt不要alloc、64-bitを越える全chunkとtail証跡、exact match後のsummary再利用、strict-extension richer donor保護（mainとslot）、protected/unreclaimable pool統合費用、park元のpitch/draft base固定、single-shot live rowsからcold slabを選ぶ、ring tailの合法wrap、SWA最初の可視行再利用。既存置換policyを一律上書きしない。

実heap counter 256K×32要求（8388608 prompt tokens、両方同数）で処理完了後追加heap保持34,083,912→5,192 B、peak35,116,104→1,078,424 B。4-page forkの停滞解消、同じ192 promptの再要求で追加prefill 0。1M設定/262K liveの2bit cold物理差1,472,200,704 Bは計画値。新しいcold-fit/ring-wrap/SWA reuse候補は既定OFF。KFD実機では未計測。

### グラフ・モデル取込 (18)
SWA/full/recurrent/QSA/MTPの実consumer判定、サンプル制限の先の非周期GGUF layer schedule、実layer数からKV価格、全shardを遅延走査、tied/独立LM head、sandwich residual順とnorm alias、役割別singleton rank、物理tensor identity/coverage共有、整数geometryとpacked幅、native/JSのsplit総数意味、FFN projectionとactivation lane順分離、Nano router bias型、Desktop実tensor directoryの原子的発見、Q36 table別F32/F16/packed token gatherのsingle/batch/MTP共有、Q36参照の実operator capability、32未満tailを含むscalar GEMV、Q36既存F32/Q5_K decoder再利用、参照で未使用MTP payload取得回避。300層/3002 tensorのhost layout check 5交互測定中央値64.996→25.383 ms（2.56倍）。CUDA13.2 sm86 Q36参照と本体のobject compile成功。strided SwiGLUはhostのみ、新GPU kernelを称していない。

### 比較・計測 (23)
同一の物理終端条件定義、isolated/paired ID、実finishとround取込、実totalからphase rate、欠測/ゼロを分けたdelta、process単位energy、O(N)方向転送集計、batch物理順序、fixed/stop/first ID共通、partial結果を非rankで保存、全ID fingerprint、forced除外、proposal/verified/accepted/correction/ordinary別カウント、1024出力区間と実round wallの境界、G3 phase/owner/direction照合、NVIDIA VRAMとpower/energyの欠測分離、streaming workload digest、実入力の人工的上限撤廃、UTF8 extrema選択1 pass、stderrレシートscanの一時alloc削減、起動計画の本文copy排除、complete/failed報告の原子的書出し、モデル・prompt・HSACO等への出力alias禁止。

4096レポート集計1885.74→45.22 ms（41.7倍）、同じ1024 B/output。12長文Unicode workload digestは同一、peak28,801,761→1,293,061 B。全1028 IDと1K境界を跨ぐroundのC++→Python照合。実機の採用条件は短縮しない。

### Glimmer実行・HTTP統合 (22)
1. scalar/batchのKV増設を投入前の共通物理容量に置く。
2. 拡張余裕が入らない場合だけ必要容量で再試行。
3. 途中enqueue失敗でも先行移動をretireし、所有者を失わない。
4. activation型に依存せず正しい圧縮Q8/Q4 global KVアドレスと演算に接続。
5. raw混在roleは実decoder、LMは対応argmax、Q5_Kは既存Tile16に接続、誤ったQ4固定復号をしない。
6. mixed dispatch失敗又はgraph launch失敗を古い出力・二重実行にしない。
7. scalar graphの実bucket条件とembeddingロード条件を同じにする。
8. CPU embeddingの不正ID/転送失敗をゼロベクトル成功にしない（pageable copyの余分なfenceは追加しない）。
9. logits不要行の成功と失敗を区別。
10. batch→scalarで物理SWA ringを共有、scalar-onlyは従来layout、captureは実変更時だけ破棄。
11. prompt/生成余地を実context容量で計算（固定32語予約・HTTPの固定131072を廃止）。
12. context末尾で既存合法verify幅→普通ARへ移り、残りを生成。
13. 0進捗commitを失敗として終端。
14. stop成立に必要なIDまでを使用量に計上し、検証ブロック全体を公開数にしない。
15. 部分公開・切断・draft未更新AR tailの不確かなKV再利用を無効化。
16. Tree tap部分転送の失敗をretireしてcommitを公開しない。
17. SSEと通常HTTPが実ロードモデルを通知（要求aliasで異なる実体を装わない）。
18. tool definitions/calls/arguments/id/order/tool replyを既存ATEM templateへ結び、空toolsの通常prompt不変。
19. templateの信頼できる境界ごとにencodeし、全履歴を単一tokenizer workspaceに強制しない。
20. LoRA index/scaleを完全JSON・有限数・実整数として処理、不正prefix受理をやめる。
21. HTTP本文の長いコピーを除去。
22. コンテキスト超過や実行失敗を成功completionにしない（非stream 400/500、streamは終端error）。

反例: P,A,EN,D,Bとstop=ENDでは公開PA、使用量4 ID、後続Bなし。空stopのbatch decodeは1回のまま。4095+1/4096、4064+32、物理確保の失敗注入、tool ID変更でencoded IDs差、空toolsとのtoken parity、LoRA strict parse検証。A3の明示temperatureは保存・実効greedyを診断するが非greedy GPU samplerは未配線。未知のtool拡張は従来経路を診断付きで保持し拒否しない。これらの診断のみは改善件数に加算しない。

## 検証・採用について

- KFD Releaseホスト CTest 19/19、Glimmerホスト CTest 4/4（cloudではZen5固有codegenを無効化）、量子化・Inkling統合CTest 4/4、Python KFD 146/146、quant関連36/36、Node Desktop 33/33、wire registry一致。quick hardware-free検証20 PASS・0 FAIL・2 SKIP（full Python/Nodeはquick対象外、対象suiteは別実行済み）。
- 各レーンのtarget CPU/ASan/UBSan、Glimmer 130件、radix14/14、conversation 75,093 checks、Q36 CUDA13.2 object、KFD CUDA有効host構文。HIP側は公式ROCm 6.2.4 headerでhost C++構文を確認するが、ROCm 10.2の実ビルドやGPU実行を意味しない。
- **V1のsigned zeroの根本解決・GPUの同一性と速度は未確認**。新規高速化の既定OFFを維持。BOARD-ABのfresh matched E2Eで、同一artifact/入力/終端、ΔKLD≤0.005（上限0.006）、Needle3/3、実容量、方向転送、確定tok/s、安定性、swap/意図しないSSD退避0を確認する。
- 既存の正しい機構を壊さず、量子化/モデル名の人工的拒否を増やさない。GPU混在役割の不足、実CUDA/pinned/RAM所有者の工程別確定ピーク、非greedy APIの実行は後続。B5の実測binからROUND-YIELD候補を識別。GPUは未実行、Nano実重量も未取得。
