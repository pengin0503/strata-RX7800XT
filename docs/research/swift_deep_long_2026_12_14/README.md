# 長文速度の再設計：CellLoom → Hinge4、TwinCut → LayerLoan

設計・参照試作の作成: Dot内の6.3 Astra XHigh

[rx7800xt-opt @ 628b6afb](https://github.com/pengin0503/strata-RX7800XT/tree/628b6afbe97814b9b2b3fc89d27f1ec926f965c0)。既存のCellLoom/TwinCutのファイルは変更しない。Linux native strata / q4_lite / Swift IQ3_XXS / 9700X・32 GB / RX 7800 XT gfx1101、INT8 KV、MTP Q4・JA/Code 95,324語・spec 3・greedy、PLE Q8_0 direct。エンジンへの変更・GPU実測なし。

## 何を変えたか

* **CellLoomの優先順位を変更。** 16K以降のprefillはまずKだけを既存HIPと速い対照の間で試す。Vの3命令差や生成用K-affineの1命令差を速度とみなさない。一方、生成が伸びると選択後の幅は2,051セルで止まっても、**その前**のindexerとtop-kが読む履歴は増える。そこで全スコアと元の順位規則を維持したまま、選択の重い桁数を削るHinge4を追加する。
* **TwinCutの2相探索を常用しない。** 通常KV常駐では無効。単発verifierで本当にstreamed KVの選択unionが溢れる場合だけ、同時利用しないQSA層間で一つの一時枠を貸し回す。1相で全てを読み、全探索なしで転送量の窓内下界に達する。既存1相で足りる場合、予算不足、他のexpertを押し出す場合は採用しない。

## CellLoom v2：選択前の全履歴を対象にする

基準 [c34508cd](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860) から Round 14 (628b6afb) までを照合。以下の行番号は後者。[単発verify](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/core/verify_record_qsa.inl#L271-L280) で HIP の長文別経路が無効のとき、4×128 の採点後に [qsa_block_topk](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_select.cu#L463-L549)。対象は [register版の1024 threads×PER=33](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_select_topk_kernels.cuh#L95-L199) だけ。active数を与えないdecodeは **容量側** の max_blocks ≤33,792、数を与えるprefillの既定はreach 7,168～22,528が候補。ref、wide、固定環境変数、別shape・短文は無理に切り替えない。Round 14の環境変数・Wave64等の差分はこのWave32の4桁選択を置換していない。graphで短文と長文が同じ容量を使う場合、graph別建て・切替えの費用も計上する。

### Hinge4：順位境界を3桁以内で確定できるかを、その桁の集計で証明する

* 変えないものは [order_keyと採点](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_select_common.cuh#L184-L215)、全履歴の採点数、タイブレーク、最終出力順。登録済み FP32 順序キー k は ±0 同順位、NaN は最下位 0、±∞ も元の順。参照はRN・非FTZ、実機では**元のキー生成を共有**し、コンパイラ・fast-math・FTZ差による変化は不可。末尾加点 +1e9 を最上位保証とみなさない。n 個の可視セルに対し b ごとの重みは通常4、最後のみ n%4、0なら除外。幅 w=min(n,2051) を、キー降順、同点は b 昇順、セル内昇順で取り、最後に**選ばれたIDを時系列順**に出す。
* 従来の高位から8 bit×4回、warp別256 bins、各桁CTA barrier 5回を対照にする。各桁で大きいbinから走査し残順位 r を含むbinを選び、上位の重みを引く。選ばれた区間 [L,U) の重み m が r と等しいなら中を全て採る。m≤4でも非空ブロックは1個しかない（部分ブロックが最大1個）ので r 個を採る。実閾値を得ずに切り上げ可能。この **early** だけの対照も必ず測る。元の2回のexclusive scanは変えず、k≥U を全採用、L≤k<U の先頭 r 個だけ採る。U=2^32 はwrapさせず上位なしと扱う。
* **zoom1**：第1桁の配置だけ変更。k<2^31 は例外bin 0。残りは b=(k>>24)−128。b<64 は 1+b、b>64 は 128+b、b=64（元スコア [2,8)）だけ 65+((k>>17)&127)。0～255で単調、よって選択区間は連続。次の桁からは通常8 bitずつ。hot領域は残り17 bit、coldは24 bit。例外binを選んだ場合だけ [0,2^31) 内で通常4桁をやり直し、最大 **5桁**。符号混在でも順位正解。通常のReLU和は非負だが、この例外を先に消さない。zoom2は [2,32) の2つの上位byteに合計128 binsを割り当て18 bitを残す幅広の対照。hot帯は設計例でSwiftの分布を観測したものではない。
* **hinge1**：hotの第3桁を数えると残り1 bit。その桁の同一binに対して、重み w_b の代わりに `w_b + ((k&1)==0 ? w_b<<18 : 0)` を **unsigned 32 bit** で既存の1回のatomicAddに載せる。下位18 bitには総重みしか入らず、全体でも 4×33,792 < 2^18。warp横断の**同じbinだけ**をmod 2^32で加算し、bin間scanには必ず下18 bitだけ渡す。選択binの m<16,384 なら上14 bitは偶数側の重みそのもの、奇数側は差で確定。上位から残順位を引き最下位bitと等値予算を確定。m≥16,384なら上位を信じず第4桁へ。hinge2は残り2 bitの0,1,2に各4 bit、3は差、m<16でのみ可。大きなbinの桁上がりが他のbinには漏れない。signed加算のoverflowは許さない。
* 既存の勝者threadが区間・残順位・終了フラグを書き、元の同期後にCTA全体で判定。余分なhist平面・再読出し・ID再整列・計算省略は不要。ただし第一桁の変換、unsigned集計、mask、区間比較、終了制御とVGPR増は無料ではない。最後の1桁が小さくても、現カーネルの全ヒストグラム初期化・fold・同期は小さくならない。逆に**早期終了で全てのスコア読出しが消えるわけでもない**。

### 実験で残すもの、落とすもの

各対照について同じ**安定整列の全ID**と比較。小さな全順位8,254件、bin端1,022点、最大33,792ブロック、非有限値・符号・±0混在、bit境界、先頭/末尾の部分ブロック、意図した上位fieldの桁上がりを含む。負閾値では4→5桁の反例あり。

下表は29 / 16,384 / 32,768 / 65,536セルから各8個の1,024区間、各区間の509～512番目の4行をサンプル、計128行/分布。うち8行は全採用で0桁。数字は**総桁数**。連続風は各頭について16 bit乱数2個の中心化した和をReLUに通した4頭合算（離散）。その256倍、1/8刻み、全同点0.25を負対照等にした。[qsa_topk_parity.cpp](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/qsa_topk_parity.cpp#L34-L55)のタイ類型を参考にした**合成**であり、Swiftの実スコア・GPU速度ではない。特に [2,8) に境界が入る割合は未知。

|分布|既存4桁|early|zoom1|hinge1|zoom2|hinge2|
|---|---:|---:|---:|---:|---:|---:|
|連続風|480|360|274|268|286|280|
|帯域外×256|480|360|360|360|360|360|
|1/8刻み|480|480|480|384|480|480|
|全同点0.25|480|480|480|480|480|480|

* 連続風で32K開始のみなら128→early 98→zoom1 71→hinge1 68。29開始では96→67→67→67。全開始点合計でearly比のhinge1のhist atomic更新は1,296,559→1,065,928、桁内のCTA同期は1,800→1,340。ただし **zoom1比では6桁、30同期、12 atomicしか削れない**。非バイパス120行で桁コストが仮に等しければ追加費用の上限は1行あたり0.05桁相当。従って最初の実験は **early→zoom1**。密な同点が実測で多く、zoom1から有意に速いときだけpackedを残す。hinge2、帯域外・全同点での追加処理は原則落とす。実分布で帯を変える場合は学習用の別リクエストで層ごとに固定し、同一入力からの後知恵選択をしない。
* 32K+8Kの採択経路だけでも1層の各1K区間の採点ブロック数は8,520,448→10,355,456、選択セルはともに2,100,224。**伸びる採点そのものを削る手法ではない。** 既存の [STRATA_QSA_ROWS](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_select.cu#L117-L145) 等の最速同品質scorerを固定し、遅い側でtop-kが占める**隠れていない**時間を測る。グラフ起動・検証の棄却行・cache待ち・受理率に起因する遅さに桁削減の効果を割り当てない。

### 16K prefill：Kだけに先行する棄却条件

[WMMAのi8_to_h](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh#L69-L74) はソース上ではスカラ抽出。対象は[2タイル×4個のK変換とhi/loのFP16 WMMA](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_prompt_attn_wmma.cuh#L242-L255)。旧CellLoomのLLVM断片（K 530→273、Vの強い対照306→303、decodeのD 163→162命令行）を実機の時間や実HIPとみなさない。今回の追加は**採否の前段**：Aの実行ISAで既に同じpacked処理ならKは追わず、scorer・top-k計測を優先する。全体WGのVGPR、占有、spill、VMEM wait、VOPD、WMMAと重なる部分を含めたKだけの差を比較する。V・生成Dを同時に有効にして差を水増ししない。

[旧Linux Swift](https://github.com/pengin0503/strata-RX7800XT/blob/5277adf5bdfc2744217365f72d0f05d9e83f2c62/docs/NEXT_ACTION.md#L12-L17)の16K全体4,046.9 tok/sは約4,048.53 ms。1%の速度向上には正味40.08 ms超の短縮が必要。wall T、他を変えず短縮可能な時間の割合 f、当該区間の**時間短縮率** r、追加費用 h なら `fr > 1/101 + h/T`。対象部分が完全消失しても f≤1/101 なら単独採用不可。h=5 msなら概算で、r=20%ならf>5.57%、r=10%ならf>11.136%が必要。旧32K Needleの150.97 tok/sは短い生成であり、2K/8Kの T には使わない。生成も区間別に実測Tを代入する。総スコア時間でも全QSAでもなく、**介入可能な部分のクリティカルパス**を測る。

## TwinCut v2：LayerLoanは転送ではなく段数で競う

**通常の完全常駐ではoff。** [verify_record_qsa.inl:589–605](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/core/verify_record_qsa.inl#L589-L605) の !batch_rec_・単一要求・連続T=3・host正本のInt8 KV mode 1のみ。 [複数slotガード](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/core/verify_record_qsa.inl#L146-L175) は別。mode 0、drafterのring、Q4、hybrid、複数要求、同時進行の層、分割verify、別のattentionは対象外。例として `--kv-resident 4096` は4,096 **セル**＝1,024通常slot相当。0は完全常駐、32,768セルなら8,192 slot相当で通常は溢れない。現行の単発ではもともと一括resolveであり、**2相が常時走っているわけではない**。元が合法な1相なら利得0として無効にする。

### 1,540ページで十分かつ必要

4セル/ページ、幅2,051。全採用の短い行は最大513ページ。長い行は上位の完全ブロックと末尾だけで、閾値で1ブロックを切る。末尾を採らなければ513ページ。n%4=3で末尾を採れば残り2,048なのでやはり513。n%4=1,2で末尾を採った場合だけ514になりうる。末尾だけを途中で切ることもできない（2,051 mod 4=3、末尾長≤3）。連続3行のうち1,2の両方で514になったら同じ論理末尾ページを使うので、和集合は最大3×513+1=1,540。先頭位置mod 4すべてで上限に達する構成をテストした。

* hard予約は層ごとに容量と要求から**両方**除き、正しい版を保持中に限る。通常の実効slot数 S≥1,024。残る要求集合 U、その通常hit集合 H とすると、m=|U|−|H| ページが窓内不可避。通常領域で使える S−|H| に収まる分だけmissを入れ、余り max(0,|U|−S) は一時slotへ**hostから直接**送る。選択済hitを追い出さず、一時データを通常領域にコピーし直さない。余りの上限は516ページ、K,V,scale合計4,224 B/ページで2,179,584 B。直列10層で**1組**。通常poolのslot数は増やさないが、別途このVRAMと管理領域の予算が必要。10層すべてを1,540へ恒久増設する差分は21,795,840 B。空いているなら後者も必ず測る。
* 4本の配列（K,V,各scale）それぞれに全層の通常領域を同じページ順で並べ、その末尾に共用516ページを設ける。層 l の基点を a_l、共用領域の先頭を A とする。通常slotは従来の相対値、一時slot j はページ表に **A−a_l+j** として、[chunkのアドレス式](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/qsa_decode_attn_kernels.cuh#L328-L340)をそのまま使う。各planeで連続する単一の確保を前提とし、別allocationを越える算術は不可。共通の整列paddingをページ単位で費用化しint32範囲も確認。VMM、CPU再マップ、追加のattention内分岐を仮定しない。
* 現行[resolve_body](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/kv_stream.cu#L144-L259) はmissリストを n_slots で制限する。単なるページ表の差替えでは不可。新設計はmiss_block, miss_slotを各1,540件、計12,320 Bにし、通常分の直後に一時分を置いてcleanupのリストも兼用。個数・epoch・検証用カウンタとalign等は別。n_slotsとCLOCKの手・参照bit・stampは**通常だけ**に使い、実hit・sticky・sink・未完writerをvictimにしない。soft hotは元の規則の範囲でのみ再利用。pending appendがhost正本と同期せず、hardでも保持できない場合は不適格。取得可能数を予約前に保証できない場合は元の合法な処理または安全な行分割を選ぶ。失敗時は -2 を含め予約・表・版の整合を復旧してからリトライし、overflowを正常扱いしない。
* 順序は同一stream内でappend完了→resolve→全コピー完了→既存33×2×3 chunks→merge。両KV headの読出しが終わった後に限り一時entryを外す。別launchならその費用を入れ、merge内で兼ねるならmergeがページ表を読まずchunk完了に依存すること、後続が全merge完了を待つことを証明する。graph再生、棄却・部分採択・EOS・復元・キャンセルでも正本の版とtable寿命を検査。古い貸出参照を次層・次窓へ持ち越さない。参照コードは決定的なvictim順の整数タグと期待順の比較で、実CLOCK・同期・DMA・数値attentionは未検証。1,540ページ例の両head 12,306読出しで恒久1,540とのタグ列一致、hard付き、容量不足・重複等も検査。

### 同予算対照で転送優位は消える

TwinCut v1の合成窓を再生成。各窓の初期hit集合を揃え、同じ516ページを10層に均等寄りに配る（1,076×6層、1,075×4層、各窓を順に割当て）対照を追加。通常領域の追加管理費は別、比較は**payload予算**。既存テストの抽出を模した64窓と、意図的にhitを増やした294窓。合計転送ページ：

|分布|行丸ごと2相 1,024|TwinCut v1|価格3相 1,024|均等配分の行別3相|均等配分の価格3相|LayerLoan 1相|
|---|---:|---:|---:|---:|---:|---:|
|parity型64|73,747|73,747|73,747|73,747|73,747|73,747|
|skew 294|137,279|125,288|115,669|116,826|114,562|114,562|

* 1,024固定の価格3相から1,107ページ減に見えるが、**同payload予算で価格順を再計算すると358/358窓で転送同数**。余った予算で転送を減らせるという主張は棄却。単発では理想的なvictimを使う行別・価格3相も実装済み速度ではない。しかも1,540ページの同じ要求を直後に再実行する負対照では、恒久1,540が0 miss、貸出が516 miss。均等配分の持越しhitもこの単発集計では過小評価しうる。
* 残す条件は**複数のresolve/copy/chunk依存段を1段にでき、総wallも縮む場合だけ**。転送差 D=対照−貸出ページ、実効帯域 b GB/s、消せる露出待ち L µs、追加費用 E µs とすると、直列の近似損益は `L + 4,224D/(1,000b) > E`。同予算で初期hit同一ならここではD=0。持越しmiss差はDに含める。重複したDMAと計算を加算せず、実測の露出差で置き換える。例えば仮24 GB/sで516ページの再読出しは90.816 µsの転送量に相当する。Lが小さい、または同等の1相が既に使えるならこの系統を打ち切る。

## 再実行・採用条件

Python 3.10以降の標準ライブラリ。TwinCut v1を同じリポジトリから使い、LF正規化後のSHA-256を検査する。下記は本ディレクトリから実行。別配置では `--twin` を明示する。

```sh
python3 -B deep_long.py --twin ../twin_cut_2026_12_14/twin_cut.py > check.json
cmp result.json check.json
```

任意で `--header FILE`。公開[Swift GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/tree/6e756eda6afacf513878395e435ba72364288f1d) の `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`、先頭2,048 Bを検証して同じJSONを再生成した。ヘッダだけであり、実重み・KV・選択traceではない。将来の実スコア用 `python3 -B deep_long.py --scores rows.json` は `[{"n":5,"fp32_bits":[1065353216,1073741824]}]` の形式でn//4+1個（重み0の末尾含む）、順序キー加工前のFP32生ビットをunsigned整数で受け、全IDを照合する。採取機能は含めない。

1. gfx1101上で実dispatchと元のISAを確認。既存最速、early、zoom1、hinge1を分離し、Kのみ、同予算の均等分配、合法な一括、2・3相、共用一括も別測定。長文の実traceを最低1,000検証窓/条件、除外率・実hit・閾値bin・転送・cleanup・scratch・VGPR/LDS・帯域・spillを取得。候補を固定後は別の問題で確認し、計時中の1 token同期はしない。
2. 短文JA/Code、16Kと32K Needle、29・16K・32K・64K入力から各2K/8K生成。各armで同じmax context（32K+8Kなら40,960以上、64K+8Kなら73,728以上にlookahead等の余白）、同一pack・設定・clock・初期状態。常駐/streamedは別。EOS未達は継ぎ足さず再選定。思考・文脈を切らない。全ID・logit・受理列・KV状態・merge等に1件でも差、Needle 3/3・既存KLD閾値未達、既存以外のSSD退避、swap、VRAM 15,360 MiB超、RAM 32 GB超、expert押出しで他を遅くした場合は失格。意図したPLE Q8_0 directは別計上。
3. 予熱後AB/BA交互で最低10対、必要なら増やす。事前指定した対象でphaseと総wallの両方を測り、**総速度比の片側95%下限>1.01** が採用条件。paired run単位に再標本化し1,024採択tokenごとの比も同時評価、全対照と各binで中央値・P95時間の悪化なし、速度比の同時下限<0.99なら保留。初回応答時間、prefill全体、各1K・末尾/先頭の実速度も併記。旧版比の非劣化と、同じrunの終盤で先頭速度を保てるかは別判定。後者は未解決。短文が落ちる場合は独立した旧graphを維持できない限り採用しない。

先行例：[PyTorch radix selection](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/SortingRadixSelect.cuh)の一意候補終了、[TensorRT-LLMのDSA top-k](https://nvidia.github.io/TensorRT-LLM/1.3.0rc8/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)の絞込み、[vLLM HiSparse](https://docs.vllm.ai/en/latest/design/hisparse/) の検証union一括は既存。ローカルのCUDA sampling・既刊Waveの境界候補圧縮/前回閾値・層別allocation・CLOCK調整とも区別する。今回の差は重み付き順序キーの局所拡大と桁上がりを検証する同一bin集計、連続3行の厳密上限による直列層共用と同予算での反証。汎用的な早期終了・メモリ共有・一括解決自体の新規性は主張しない。
