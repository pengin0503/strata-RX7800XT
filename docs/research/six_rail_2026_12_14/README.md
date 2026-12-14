# SixRail — Swift の HC 検証 3 行を 4 発行の周期に詰める

設計・参照試作の作成: Dot内の6.3 Astra XHigh

**目的は短文 greedy の実時間短縮。容量節約ではない。** Linux / RX 7800 XT (gfx1101) / Ryzen 9700X / 32 GB、native `strata` の `q4_lite` 形状、Swift IQ3_XXS、PLE Q8_0 direct、MTP `--spec 3`。既定 BF16 hyper-connection (HC) のうち実際に `rdna_gr` で T=3 が走る経路に絞る。対象版 [rx7800xt-opt @ cadde759](https://github.com/pengin0503/strata-RX7800XT/tree/cadde7594397d7232d6d0263381cd74dddd25a4d)。本体の変更なし。実機の速度・数値一致は未測定。

[既報プロファイル](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/docs/research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md) は旧版 `ee5cd1799` の 29 rounds。BF16 HC down/up 合計 2.129 ms、全体の目安 14.24 ms/round。検証器の wait と個々の GPU 時間を二重に足さない。出力数・受理列不変なら、速度比 1.01 を超えるには **正味 140.9901 µs/round 超**を短縮する必要がある。全 HC 時間が直列に効き追加費用がゼロという最良条件でも必要な局所時間短縮は約 6.62%。これは採用の条件であって改善予測ではない。

## 方法

[rdna_gr.cu:148–154](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/rdna_gr.cu#L148-L154) の `dot8` は uint4 の BF16 8 個を 2 個ずつ左 16 bit シフト・上位 16 bit マスクで FP32 化し、順番に `fmaf` を行う。重み 2 行 A/B × token 3 行 0/1/2 を 1 lane で扱い、1 座標 j あたり FP32 積和 6 個と、2 座標先の A/B 用展開 2 個を次の 4 命令に詰める。いずれも Wave32 の VOPD。転送、積和回数、重み形式、積和のオペランド順、partial 境界を変えない。

|位相|X|Y|
|---|---|---|
|0|A0(j)|B1(j)|
|1|A1(j)|B2(j)|
|2|A2(j)|B(j+2) を展開|
|3|B0(j)|A(j+2) を展開|

各累積は必ず 4 発行間隔、同じ累積の j 順を保つ。A/B の展開から最初の消費まで 5/6 発行。先頭に j=0,1 の単発展開を計 4 命令。最終 2 座標の位相 2/3 は単発 FMAC にする。長さ D で合計 **4D+4 命令**。本体の 8 演算に対して 1 命令で最大 2 演算、すなわち 4 がこの演算集合の定常下限。命令発行間隔はレイテンシ保証でもクロック数でもない。

## バンクを成立させる配置

[AMD RDNA3 ISA §7.6, PDF p.77](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content#page=77) の VOPD は X/Y の宛先が偶奇別、両 SRC0、両 SRC1 がそれぞれ別 VGPR bank、両 SRC2 が偶奇別でなければならない。単に 2 命令ずつ並べると制約を破る。

- A の累積を v0,2,4、B を v1,3,5。展開済み A/B は v6–11 の 3 組リングで偶奇を固定。毎回 `src0=展開済み重み, src1=FP32 入力` とする。位相 0/1 では token 1 の入力だけ他の 2 行と bank をずらす。
- 8 座標ごとの raw A/B の dword×4 はどちらも bank 0 から開始。位相 2/3 の Y は SRC0 に 16 または SGPR の 0xffff0000、SRC1 に次の packed dword。j mod 8 = 0…7 でその bank は **1,1,2,2,3,3,0,0**。最後の 2 個は次タイル先頭。よって token 0/2 の LDS 読み込み先を、下 4 値では bank 2 から、上 4 値では bank 0 からにすると **2,3,0,1,0,1,2,3** となり、一度も衝突しない。token 1 はその逆。VGPR の割当だけを変え、LDS 上の実アドレスは変えない。
- 試作は入力 8 個ずつを二重化し、1 面目は token 0 の下/上 v26:29 / v16:19、1 は v12:15 / v34:37、2 は v30:33 / v20:23。2 面目は +28。packed A/B は v68:71 / v72:75、次面は +8。v0…83 の範囲に収まるが、実カーネルには別にアドレス、残差、正規化等の生存値も要る。実際の割当を検査するまで 84 VGPR のカーネルとは呼ばない。

## 実行経路と時間を増やさないための条件

- [verify_record.inl:369–393](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/core/verify_record.inl#L369-L393) → [fused_gr.cu:243–264](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/fused_gr.cu#L243-L264) → [rdna_gr.cu:736–796](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/rdna_gr.cu#L736-L796)。`STRATA_GR_RDNA` または `STRATA_HIP_FAST_DEC` で RDNA 経路が実際に選ばれ、`w_down/up` が BF16、Q8 コピー・`s_down/s_up`・persistent 経路が不使用であること。全窓が T=3 とは限らず、グループ分割で実際に 2+1 なら対象外。動的な切替用の別 kernel は起動せず、該当する 2 kernel の内側だけを置き換える設計。
- **down** は [RW=2](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/rdna_gr.cu#L190-L243) の同じ 256 threads、17×8 CTA。1 wave で隣接 2 出力行、1 lane で `j=(lane+32q)×8+i, q=0..3, i=0..7` の 32 個を順に読む。1024 列の slice 境界と `wsum` は維持。最終 rg=16 の 4 inject 行だけが有効で、余る 6 waves は必須の共有 staging と同期を終えてから dot だけを省く。inject なしの経路には適用しない。既存 down の token 2+1 内側ループを 3 本同時に保持するが、比較相手にも理想的に重み展開を 3 token 間で共用した完全 unroll を与える。
- **up** は [通常版](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/rdna_gr.cu#L403-L499) の 128 CTA × 256 threads から **128 CTA × 128 threads** へ。各 lane は同じ出力列に対し 2 行を読む。`rr=t>>2, q=t&3, c=rr>>4, d=16×bx+(rr&15)`。A は `c×2048+d`、B は `(c+2)×2048+d`、双方とも `j=8×(q+4u)+i, u=0..7, i=0..7` の 64 個。4-lane 集約順、q=0 の別々の sigmoid・residual・norm、LDS の 4 チャネル加算順を維持する。前段 `idx<T×PR` の stride は **128** に変更、全 producer が従来と同じ値を一度書いてから barrier。必要な場合の `q8_tail<3,16,128>` は 2 CTA の fence、counter、Q8_1 の max/sum/丸めを維持。VOPD に DPP reduction を同梱しない。
- up の内積本体で同じ lo を 2 行へ使い、2 行分の 128-bit LDS 読み出し要求が 96→48/lane-pair になる。一方 **総 waves は 1,024→512**。producer の仕事と barrier は減らず、latency hiding 不足で逆転し得る。up の regroup だけを行う対照を必ず設ける。
- 実装する場合、最初の A/B 重みと 3 token の入力を読んでから v0…5=+0、SGPR mask（断片では s8）を定義する。8 個ごとに反対面へ次の VMEM/LDS ロードを先行し、次の重みは**現タイルの j mod 8 = 6 の展開より前**、次の入力は次タイルの位相 0 より前に完了を保証。最終タイルは読み過ぎない。VGPR への読出し先、アドレス、wait、既存の同期は ISA で確認。引数・他の生存値と固定番号を衝突させない。無理に move で並べ替えると利得はなくなる。専用コードオブジェクトまたはレジスタ割当まで制御する生成器が必要で、単に HIP に断片を貼る実装ではない。

## 検算結果

### 1. 実アセンブルと対照

Dot クラウド Linux で **LLVM 19.1.7 の AMDGPU backend、gfx1101** を使用。生成した VALU 断片を副作用付き inline assembly の器でオブジェクトへ変換し、ELF の .text を LLVM で逆アセンブルして命令数を再計数した。実行可能な単体 kernel ではなく、データ到着・アドレス・初期化・DPP・出力・同期はこの断片の前提。以下は **静的な命令列の観測**であり、GPU 実行時間ではない。

|内積の単位|FP32 FMAC|展開|VOPD|単発|合計 / 符号長|素朴な連続 VGPR 配置で不合法な組|
|---|---:|---:|---:|---:|---:|---:|
|down、2 行×3、D=32|192|64|124|8|132 / 1,024 B|80|
|up、2 行×3、D=64|384|128|252|8|260 / 2,048 B|160|

負例は 3 token の 8 個を v12…19、v20…27、v28…35 に連続配置。SRC1 が同じ bank になる。実行して誤動作させるのではなく静的に拒否。正常配置は違反 0、累積間隔 4、定常の展開→初回使用の最短間隔 5。全 dot8 の座標は down 266,240 群、up 262,144 群を重複・欠落なしで被覆。

比較として、同じ weight と LDS アドレス式を持つ完全展開ループを LLVM IR で作り、BF16 の bit 操作と `llvm.fma.f32` を最適化付きでコンパイル。発行元の C++/HIP 全体をコンパイルしたものではない。MIX は理想的に FP16 で表せると仮定して、重みだけ `fpext half` に置き換えた対照。

|IR の形状|BF16 VALU 行数 / うち VOPD|MIX VALU 行数|BF16 VGPR|weight / LDS の 128-bit load 数|
|---|---:|---:|---:|---:|
|down T=3、R=2|197 / 75|208|101|8 / 24|
|up T=3、R=1|214 / 51|201|64|8 / 48|
|up T=3、R=2|443 / 89|404|104|16 / 48|

**この表にはアドレス演算等が含まれるため、上の断片とは直接引き算しない。** `probe.json` に T=1/2 も記録した。初案として検討した FP16 への指数移動＋`v_fma_mix_f32` は down T=3 で既に悪化した。FP16 の表現範囲・denorm モードや補償側の FP32 丸めを無視しても勝てず、主案から外した。SixRail は FP16 を使わず、重みの BF16 bit 列、FP32 入力をそのまま使う。

### 2. CPU と公開 Swift の数値チェック

- CPU 上で VGPR の内容をシンボルで実行し、元の row / token / 座標順と一致することを確認。さらに Linux `libm.fmaf` による数値検算。合成 128 組は 36,864 FMA、768 本の最終値が前向き参照と bit 一致。逆順にする負例は **636/768 本が不一致**。
- [公開 Swift GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) の先頭 11,006,688 B を調べ、trunk 40 層の HC は元ファイル上では各側が Q8_0 の down+inject [8192,260] と up [256,8192] であることを確認。これは実行時の型とは別。[split](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/terminal/tools/qwen4_split_gguf.py#L62-L68) と [compat BF16](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/terminal/tools/iq_pack.py#L316-L341) に沿い、Q8_0 の FP16 scale × signed code を BF16 最近接偶数にした値で試す。全ファイルではなく **blk.0.hc_attn** の down/inject、norm（未使用）、up の連続区間のみ。各 128 lane-pair を抽出し、入力は合成 FP32。計 73,728 FMA、**1,536/1,536 本が bit 一致**、逆順だと 1,273 本不一致。重みを同梱しない。実際のユーザーの pack、全層、隠れ状態、実機の結果ではない。
- 実機では `fmaf` と `v_dual_fmac_f32` の contraction、丸め、FTZ、符号付きゼロ、非有限値の扱いを同一設定で再検証する。CPU 試験は有限入力のレジスタ順序検査で、機械コードの動的実行、同期、残差・softmax・トークンの bit 一致を証明しない。

## どこまで効けば全体が 1% 速くなるか

全 40 層×2 回を同じ形で実行すると置いた **条件付きの試算**。output HC は入れない。有効重みの論理量は 676,331,520 B/round。従来も候補も同じなので、これだけを 2.129 ms で割った見かけの 317.68 GB/s が、他の条件不変で 340.21 GB/s を超えなければ、HC 単独で 1% は払えない。実際の DRAM 帯域や達成可能な帯域とは異なる。HBM/VRAM の待ちでほぼ全部隠れているなら不採用。

1. **対照を有利にする。** 各 BF16 内積の FMAC と unpack を足し、LLVM が作った全 VOPD がその演算だけを節約したと置く。アドレス演算に使った VOPD も全て控除する。さらに変換・補償が無料で 1 FMAC あたり 1 命令の MIX も仮想対照に含める。down は `min(256−75,192)=181`、up の 2 行分は `min(2×(256−51),512−89,384)=384`。これは数えた命令列をもとにする比較用の尺度。将来のコンパイラの理論下限ではない。
2. **候補の加算費用。** 2 行 3 token ごとの単発 8、初期値 +0 を 6 moves として別途加え、さらに余分な VALU を a 本、VOPD の相対実効費用を ρ とする。down は `124ρ+14+a`、up は `252ρ+14+a`。SGPR mask の設定、VGPR 圧、wait、並列性の変化等の未計上純損を C µs/round と置く。元と同じロードや同期に無料の利得は与えない。
3. **実効割合が未知。** down / up の lane-pair は 2,662,400 / 1,310,720。これで荷重した候補／対照の比を 1 から引いた値を r、2,129 µs のうちこの比に比例して実際の wall が動く実効割合を e とする。T=3 発火率、他ストリームとの重なり、メモリ待ちを含む。相ごとに特性が違う場合は実測の `Δdown+Δup` を使い、合成比を外挿しない。モデル上の正味は `2129×r×e−C` µs。

|仮定 a, ρ, C|r|+1% に必要な e|e=15% の正味|e=40% の正味|
|---|---:|---:|---:|---:|
|0, 1.00, 0|27.32%|24.24%|87.24 µs|232.65 µs|
|8, 1.00, 25|24.09%|32.36%|51.94 µs|180.17 µs|
|同上、down だけ|9.46%|82.43%|5.21 µs|55.55 µs|
|8, 1.15, 25|14.04%|55.54%|19.83 µs|94.54 µs|
|8, 1.35, 25|0.63%|達成不可|−22.99 µs|−19.63 µs|

感度表の a, ρ, C, e は測定値ではない。特に 2 行目の仮定で e=40% なら 14.24→14.060 ms で約 +1.28%、**e=15% なら約 +0.37% に留まる**。29+256 の要求全体ではさらに、窓総数 R、prefill・初回 capture・最終 flush 等の時間 F、追加の単発費用 ΔF に対して `R×正味短縮−ΔF > (R×14240+F)/101` が必要。2 行目の 40% 例でも ΔF=0 のとき F/R が約 3,957 µs 以上なら達しない。旧計測から現在の採択率や F を推定しない。

## 実機での最短の棄却手順

1. **対象確認。** まず現行 HEAD、Linux ROCm の実ビルドで、同じ JA・コードの 29+256、greedy、seed・重み・電力・クロックを固定して dispatch と 3 行率、実際の down/up のクリティカルパスを測り直す。短文化や受理数の変動を速度利益にしない。仮に HC を丸ごと消しても 1% に届かなければ終了。T=1/2、Q8 HC、他の GPU には無条件展開しない。
2. **同一 workload の対照。** まず stock、`STRATA_RDNA_GR_STREAM`、`STRATA_RDNA_GR_FINE_UP`、`STRATA_RDNA_GR_DOWN_RW=1/2`、全 3 行 unroll、up 2 行化だけを同じ bit 一致条件で比較し、最速を対照にする。その上で down 単独、up 単独、併用の 3 通りを測る。実カーネルのコードオブジェクトで VOPD 数、追加 move、VGPR・LDS、spill、load 数、VMEM/LDS 待ち、active waves、wall を検証。特に up の waves 半減、LDS 読出しの寄せ替え、先読み距離不足で遅くなれば落とす。理想のパケット列を保てない場合は実コードで表を計算し直し、最大限有利な e=1 でも届かなければ打切り。
3. **品質と実時間。** まず同一入力の全 partial、R、inject、lo、mixed、Q8_1 scale/sum/コード、logits、採択列と最終 ID が bit 一致。微小値、±0、極端値、非有限ガード、末尾 CTA、graph 再生を含む。差異 1 件・新規 spill・swap・予定外 SSD I/O で棄却。VRAM 15,360 MiB、RAM 32 GB、PLE Q8_0 direct 維持。Needle 3/3、既存 KLD 基準も通す。JA・コードそれぞれ最低 20 組の AB/BA を交互実行。**要求全体 wall の速度比のペア・ブートストラップ 95% 下限が 1.01 超**、P95 遅延悪化なしを採用条件にする。GPU 計測がない現段階では採用しない。

## 再現

Linux Python 3.10 以降、標準ライブラリとシステム libm。通常の検算はネットワーク・GPU・LLVM 不要。`result.json` の感度表の 75/51/89 は `probe.json` の観測値を固定したもの。LLVM 観測を再生成するには別途 `libLLVM-19.so`（試験は 19.1.7、AMDGPU 有効）を使う。

```sh
python3 -B six_rail.py > /tmp/six-check.json
cmp /tmp/six-check.json result.json
python3 -B six_rail.py --asm 32   # down の VALU 断片、実行不可
python3 -B six_rail.py --asm 64   # up も同様
python3 -B six_rail.py --llvm     # 重み不要、実コンパイルと逆アセンブルだけ
```

任意の実データ検算は公開 revision `6e756eda6afacf513878395e435ba72364288f1d` の下記範囲（両端を含む）をローカルで使用。モデル全体は不要。正しい 4,524,032 B で SHA256 `cf6527f52203c5fad3a6f2067a9cebb1289e0da7919411ea815ebafe0d1fc850` でなければ拒否する。

```sh
curl -fLsS --max-filesize 4524032 --range 1727083232-1731607263 \
  'https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/resolve/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' \
  -o /tmp/six-hc.bin
python3 -B six_rail.py --slice /tmp/six-hc.bin
python3 -B six_rail.py --llvm --slice /tmp/six-hc.bin > /tmp/six-probe.json
cmp /tmp/six-probe.json probe.json
```

LLVM の版や backend が違えば命令数やハッシュは変わり得る。CPU 参照はアセンブル前の同じ packet データを使う。逆アセンブル検査は長さと VOPD 数の確認であり、実 GPU 上の命令結果を読み戻したものではない。

## 先行例との違い

- [RDNA3 ISA §7.6](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content#page=77) と [V_DUAL_FMAC_F32](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content#page=369)、[LLVM 19 の VOPD 結合器](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/llvm/lib/Target/AMDGPU/GCNCreateVOPD.cpp)、[seb-v の RDNA3 FP32 SGEMM](https://github.com/seb-v/fp32_sgemm_amd) には dual issue、レジスタ制約、手動での bank 配置という先行例がある。これら自体は新規ではない。
- 同リポジトリ [rdna_gr.cu:545–718](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/engine/src/kernels/cuda/rdna_gr.cu#L545-L718) には重み先読み、2 行 down、細粒度 up が既にある。[第 2 集 H01–04、Q10](https://github.com/pengin0503/strata-RX7800XT/blob/cadde7594397d7232d6d0263381cd74dddd25a4d/docs/research/SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md) の係数生成・末尾集約・12 bit 指数圧縮とも異なる。提案部分は **T=3 の 6 本の依存鎖と 2 座標先の展開を 4 位相へ割り当て、切替境界まで衝突しない 4 値単位の入力レジスタ配置を同時に決め、up 側も同じ形に写す**こと。世界初は主張しない。
