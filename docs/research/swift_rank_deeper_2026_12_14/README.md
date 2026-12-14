# FoldRelay / CutMap：4桁のままQSAの選択と書き出しを軽くする

設計・検証：Dot内の6.3 Astra XHigh。対象はLinux / RX 7800 XT（gfx1101、Wave32）/ Ryzen 9700X / RAM 32 GB、Swift Qwen4 IQ3_XXS、native strata、PLE Q8_0 direct、INT8 KV、95,324語のMTP Q4、greedy spec 3。基準は [857eb56d](https://github.com/pengin0503/strata-RX7800XT/tree/857eb56dea5f883475bf240ec9ed34c955040cb9)。研究用の単体試作で、推論本体・モデルは変更していない。**CPUで照合しgfx1101向けにコンパイルしたが、GPU実行時間は未測定。**

**次に測る案は、4桁のままの `mask` と、出力だけ整列し直す `mask_record`。** [前回のRankFork](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/docs/research/swift_deeper_long_2026_12_14/README.md)の「末尾を分ける」「第1桁を広げる」は使わない。今回の同期短縮は閾値分布に依存せず、出力書き込みは分布で勝ち負けが変わる。全履歴を採点する仕事は残るので、これだけで長い思考の減速を解消したとは言えない。

## 1. 入口を追い直すと16Kでも一部が対象になる

[Swift計測用の環境整理](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/tools/bench_swift_q4lite.py#L119-L151)の後、HIPの [generate.cpp:3656–3689](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/program/generate.cpp#L3656-L3689) はdevice 0の情報を渡す。[arch_defaults.cpp:574–580](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/arch_defaults.cpp#L574-L580) → [gfx11_extra.hpp:41–54](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/include/strata/core/gfx11_extra.hpp#L41-L54) が単体gfx1101の `STRATA_TOPK_REG_MIN_BLOCKS` を **4,096** にする。前回の7,168は [qsa_select.cu:450–536](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/qsa_select.cu#L450-L536) で変数が無い時の値。CPUでも実際の設定ヘルパーを切り出し、gfx1101、接尾辞あり、旧既定、別GPUの4例を確認した。起動ログで設定・実GPUを再確認する。

[通常生成はP−1行をprefill](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/program/generate.cpp#L23591)。先頭0、16,384行ずつ、[選択バッチ256行](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/prefill/prefill_staging.inl#L471-L475) の仮定では、[バッチ末尾のn_bid+1](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/prefill/prefill_run_qsa.inl#L84-L103) が判定単位。最初の対象行は16,129。QSA層ごとの対象行数は以下の通り。実行中のリサイズ、別batch、旧設定、他の経路で変わる。時間比ではない。

|prompt ID数|prefill全行|gfx1101既定のregister行|7,168の場合|
|---:|---:|---:|---:|
|16,384|16,383|255|0|
|32,768|32,767|16,639|4,351|
|65,536|65,535|49,407|37,119|

[単発verify](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/verify_record_qsa.inl#L270-L280) はactive数なし。[max_blocks = max_cells/4 + 2](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/verify_init.inl#L377-L380) が33,792以下なら通常は静的PER=33。実際に各threadが受け持つ個数は `per=ceil((floor(n/4)+1)/1024)`。32,768～40,959の連続位置なら最初の4Kは9、次の4Kは10。投機・棄却により実際の問い合わせはこの単純列と異なる。**現在位置で静的PERを決めるとgraph再生で範囲を越す**。短縮版は実際の起動上限 `reach<=1024*PER` が必要。40,960セルでmax_blocks=10,242なのでPER=11、73,728セルなら19を対照にした。prefillのactive上限8,192以下ならPER=8も比較できる。入力行のstrideは元のmax_blocksのまま。

適用条件はSwiftの4セル/ブロック、上限2,051、1,024 threads・Wave32のregister経路だけ。既存の全採用分岐は変更しない。旧版、ref、wide、multi、PER66、別geometryを除外する。短文は別バイナリ/graphも含め既存最速と直接比較し、変更版の静的な資源増による回帰も確認する。

## 2. FoldRelay：4桁分の同期を減らす

[元のregister本体](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/qsa_select_topk_kernels.cuh#L77-L199)の順序キー、ブロック重み、4桁、上位選択、同点優先、セルの時系列順を維持。FP32の採点、KV、後続の加算順は変えない。

1. **fold**：各waveが自分のhistを埋めた後のCTA同期①を残す。従来は32行の和をhist[0]へ戻し、同期して逆順に再読する。代わりにthread t<256が列255−tを32行から直接加算し、そのままwave内scanに載せる。各waveの和をs_warpへ置き、同期②。
2. **relay**：8 waveが閾値の桁と上側セル数を決め、同期③後に全waveが読む。この後の同期は不要。次桁のhist初期化が始まっても前桁のhistの読みは②で済んでいる。次の桁判定の共有変数の上書きは次の①②より後。最後の桁でs_warpを再利用しても前の読みは③より前。各wave内のクリア後のwave barrierとCTA同期のfenceは残す。
3. **echo**：前回の `gt + (eq<<12)` の排他的prefixを1回だけ取る。gtは閾値より上、eqは同点のセル数。上側総数≤2,050、eq≤135,167なので32 bit符号付きで安全。wave末尾が合計をs_warpへ置いて同期。全waveが32個の合計を独立にDPP scanし、自分のwaveの排他的prefixをreadlaneで採る。以後s_warpは読取り専用。元のwave 0経由の総計を誰も使わない末端専用であり、共通関数を一律に置換しない。

同期回数は、選択の必要な1行につき従来5×4+6=26、前回のpackのみ23、fold 19、relay 15、terminal2 14、echo 13。echoはwave合計のscanを32回複製するので、同期が1つ多くてもwave 0だけで処理するterminal2を比較対象に残す。同期は [LLVMの実行同期](https://llvm.org/docs/AMDGPUExecutionSynchronization.html) と [HIPのwave制約](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html) に合わせ、実コードのLDS用barrierを抽出した。CPUの共有メモリ読み書きモデルは8通りの勝者waveを検査し、残した13個（後述の再配置では14個）を1個ずつ抜くと全てで競合例を検出。実GPUのメモリ順序の検証ではない。

## 3. CutMap：時系列順を2本のビット列にし、必要なら再配置

- **direct**：強い対照。桁ループのみ展開を抑え、キーごとの展開は維持。範囲外・長さ0を重み0にする。64 bitの行アドレスはそのまま、行内だけ32 bit。上側と同点のセル数を数え、全jをもう一度調べて出力する。4セルそろった時だけ16 Bのmemcpy、端数は1～3セル。16 B境界への強制キャストはしない。
- **mask**：各threadが持つ連続したブロックに上側・同点の2本のビット列を作る。PER≤31では各32 bit、33では各64 bit。空thread、範囲外キー、末尾長0のダミーを除き、4×popcountから最終ブロックの不足セル数を引く。prefixから求めた同点予算が尽きるまで両方の最下位の1を順に消費し、以降は上側だけ。ブロック内で切るときも若いセルから。もう一度すべてのキーを調べる必要がない反面、ctzとループ制御が増える。
- **mask_record**：密な出力へ並べ直すため、使い終わったhistの先頭514 dwordを再利用する。選択幅2,051では必ず512個の完全な4セル組と、合計3セルの1～2組になる。小さい組は「最後に採る同点ブロックの先頭」と「時系列末尾の不完全ブロック」だけで、後者の後に別の組はない。従って**出力位置pで始まる組の通し番号はceil(p/4)**。それ以前の完全な組に加えて、既出の小さい組は最大1個だからだ。

各組の先頭で `i=(p+3)>>2, d=4*i-p` とし、`16*block_id+4*d+(4-take)` をhistのi番に1回だけ書く。全体同期を1個追加し、thread i=0..512が出力の4iから4個（最後は3個）を受け持つ。手元の組の `d` セルを飛ばし、足りない分だけi+1の組の先頭を足す。途中で小さい組に出会っても、それは最初の小さい組なら4境界から始まり、2つ目なら出力末尾。3組目にまたがらない。これで各waveは出力上で連続する範囲を書く。元のhistとは寿命が重ならない。全2,051セルをLDSへ預ける単純な **mask_cells** も比較する。両方で同期は14個。globalの論理書込み量はいずれも8,204 Bのまま。

## 4. 何が改善し、何が悪化したか

[CPU照合](replay.json)は合成3,789行（うち選択3,712行）、全per=1..33、境界・NaN・±0・±∞・subnormal・同点・第33ビット・末尾0～3・最大135,167セルを含む。FP32比較でブロックを選んだ独立の対照と比較し、557行はセル単位の順序でも再確認。実際のキー関数と出力式を共有し、閾値と上側セル数、11,361回の静的幅別再生、11,633,664個のthread別prefix、4種の出力計93,205,644 IDと前後番兵が一致した。これは同一入力を複数条件で再生した総数で、9千万個の異なるモデル出力ではない。ホストのASan/UBSanでも同じ結果。

|32K+8Kの合成512行ずつ|directで書く(wave,j)数|maskで回るwave反復数|direct / mask / recordの64 B区画合計（q=0）|
|---|---:|---:|---:|
|4つの正値部分の和|124,422|36,727|248,741 / 129,320 / 66,048|
|16水準|115,804|35,057|233,933 / 128,551 / 66,048|
|完全同点、または先頭集中（各）|9,728|9,728|262,656 / 262,656 / 66,048|
|位置をずらした反例|33,280|33,280|131,584 / **164,352** / 66,048|

各1,024位置のうち64行を使用。上の1行目では最初→最後の1Kで、候補数は532,032→646,720、maskの出力反復は4,530→4,708。**採点とhist処理には候補増が残る。** 表の反復数はwave内で最も多くの組を出力するlaneの回数を合計したもの。区画数は64 B整列した先頭、pitch=2,051セルとして、各wave・各出力ステップで触れる64 B区画を数えた。端数組と完全組を分け、端数組は1イベントとする。q=1,2のずれもJSONに付記。実トランザクションや時間ではない。[HIPの連続アクセス指針](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/how-to/performance_guidelines.html)を参考にした代理指標。

反例は8 laneごとに、先頭はj=0、次はj=0..3、続く3 laneはj=3だけを高得点にする。jでそろっていた書込みが各laneの「第何番目の当選か」でずれる。**反復数が同じでも512/512行でq=0の区画数が増える。** recordで回避できるが、追加同期・LDS待ち・展開費用が上回るなら不採用。全同点では元から効率よく埋まるため、反復削減だけを理由にmaskを選ばない。

[コード生成48条件](probe.json)。Debian Clang 19.1.7、HIP device-only、gfx1101、O3。registerカーネル本体全体とDPP、キー、LDS barrierをソースから抽出。HIPヘッダなしでthread/block座標、atomicAdd、bit cast、launch boundsを代替し、アセンブリからELFを生成。ROCm本番ビルドではない。バイト数はコンパイラ報告の静的コード長、VGPRはカーネルの静的使用数。全例でLDSは32,908 B。同期はループの展開状態によらず選択1行のプロトコル上の数。

|静的PER・対照|コード B|VGPR|SGPR spill数|private B/thread|同期|
|---|---:|---:|---:|---:|---:|
|33 stock|41,272|155|42|0|26|
|33 v3 packのみ|41,000|155|41|0|23|
|33 echoまで|40,696|155|41|0|13|
|33 direct|18,708|120|0|0|13|
|33 mask|11,680|90|0|0|13|
|33 mask_record|11,896|92|0|0|14|
|11 stock（幅だけ変更）|19,636|60|0|0|26|
|11 direct|7,272|54|0|0|13|
|11 mask|5,344|46|0|0|13|
|11 mask_record|5,572|48|0|0|14|
|11 mask_cells|5,616|48|0|0|14|
|11 mask_dyn|3,980|35|0|0|13|
|19 mask_dyn|5,368|31|0|80|13|
|33 mask_dyn|7,796|76|0|144|13|

元のSGPR spillはVGPR laneへの退避で、デバイスメモリへの書出しやSSD spillではない。動的な内側ループの `mask_dyn` はPER11でv_movrelsを使うが、19/33はscratch命令が25/43行あり、そのまま広げない。静的なmaskも選択行が短くて実際のperが小さいと余分なpredicateを払う。元のbreakを保つ `mask_keep_break` と、桁ループもコンパイラ任せの `mask_auto` を対照に残した。VGPRやコード長の減少から、実効並列度・速度倍率は求められない。

## 5. 実機での判定と再現

1. 既存最速、静的幅だけ変更、v3のみ、terminal2/echo、direct、mask、mask_record、mask_cellsを分ける。最初はPER33同士、次に上限を確認できるPER11同士を比較。mask_recordがmaskを上回る条件は、非連続な書出しで露出した時間の短縮が、追加同期・LDS・展開時間の合計を超えること。既存の `scores+topk` 合算やside streamの並列区間を丸ごと改善可能時間とみなさない。処理全体の+1%には、純短縮が元のwallの1/101を超える必要がある。
2. [現行ハーネス](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/tools/bench_swift_q4lite.py#L536-L595) は既定32,768/256、品質は冒頭最大8行、速度はrun全体のprefill/decode、greedy IDは生成分全件を比較する。この試作のarmや1K別時刻は未実装。32K+8Kは40,960以上＋両側同じ余裕を確保。採択を確定した窓ごとに**累積採択数と単調時計**を記録し、j×1,024を初めて越えた窓までを切る。実際の採択差/経過秒を使い、跨ぎ分と未完区間を併記する。投機行を分母に入れず、tokenごとのGPU同期は追加しない。別の診断走行でdispatch・スコア・ID全件・KV・logit・採択・真の露出時間を確認。
3. 短文JA/Code、16K/32K/64K入力、各2K/8K出力、常駐/streamedを分離。入力・思考・生成予算を削らない。初回応答、prefill、各1K、末尾/先頭比、総時間を同条件のAB/BA最低10対で比較し、速度比片側95%下限>1.01かつ短文・末尾回帰なしまで保留。選択ID・出力bit、KLD≤0.006、Needle 3/3、VRAM 15,360 MiB以内、RAM 32 GB内、swap・意図しないSSD spillなし。実機の未整列書込みの正しさと性能も確認する。

```sh
# 本ディレクトリから。ROOTは857eb56dのソースツリー。対象17ファイルのSHA256を検証する。
ROOT=../../..
python3 -B phase_probe.py "$ROOT" --cpu | cmp - replay.json
ASAN_OPTIONS=detect_leaks=0 python3 -B phase_probe.py "$ROOT" --cpu --sanitize | cmp - replay.json
CXX=clang-19 python3 -B phase_probe.py "$ROOT" | cmp - probe.json
python3 -B phase_probe.py "$ROOT" --show 11 mask_record   # 起動せず、生成した試作用ソースを表示
```

Python標準ライブラリ、HOSTCXX=g++（C++17）、GPU出力比較はDebian clang-19 19.1.7 (3+b1)。CPU試験は `replay.cpp` に抽出式を挿入して一時実行。ASan/UBSan時は実行環境のptrace制約からリーク検査だけを無効化。外部の実スコアを照合するなら `--cpu --scores rows.json` を使う。形式は前回と同じ `[{"n":5,"fp32_bits":[1065353216,1073741824]}]`（各行n//4+1個、末尾0でもダミー1個）。モデルの重みや実プロンプトは含まない。
