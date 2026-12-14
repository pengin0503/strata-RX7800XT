# QuarterDot：Q4のドラフト語彙を、Q6の検証内積にも使う

設計・参照試作の作成: Dot内の6.3 Astra XHigh

**これはVRAMを空ける代わりに検証側の読出しと計算を増やす案。** 両方に勝てるわけではない。既存のQ4_0ドラフトheadを一切書き換えず、対応するQ6_Kターゲットheadの行だけを、Q4からの予測と短い補正値で表す。補正値の下位2 bitは保存せず、Q4の生の符号から戻す。4要素の整数内積で割算を最後に1回行えば、元のQ6を個々に展開しなくても同じ整数が得られる。

実装したのは[CPU参照](quarter_dot.py)のみ。[同梱結果](result.json)は合成入力。独立検算では公開SwiftのQ6_K実重み192行を使用した（§4）。実際の95K語彙での分布、実効VRAM、GPU bit一致、速度は未確認。本体・モデル・起動設定は変更していない。

## 1. 誰に効くか

基準は [rx7800xt-opt @18c1f871](https://github.com/pengin0503/strata-RX7800XT/tree/18c1f87115674b490938809b89a3766adad8c5b9)、Linux / Ryzen 9700X / RAM 32 GB / RX 7800 XT (gfx1101)、単一GPUのnative `strata` / `q4_lite` / Swift IQ3_XXS / PLE Q8_0 direct / MTP。まず[Swift A/BのT2](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/docs/SWIFT_Q4LITE_AB.md#L65-L80)のうち `--mtp-q4 head` と `STRATA_MTP_Q4_PACKED=1` が実際に発火する場合だけ。**`mtp-rt-q4` はその証拠ではない。** 一般のMTP設定を変えた効果とは分ける。

- [NativeHead](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/core/native_head.cpp#L172-L190) が読む `output.weight` が幅2048の**Q6_K（型14）**であることをGGUFと実行ログ双方で確認する。専門家がIQ3_XXSでもhead型は確定しない。幅・型が異なるなら対象外。
- [MTPの変換](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/core/mtp_load_bind.inl#L43-L120)は同じheadの一部を[gather](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/core/mtp_load_bind.inl#L846-L945)し、復号してQ4_0化し、[Wave32用に並べ替える](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/include/strata/kernels/mtp_q4_packed.hpp)。同一モデル・同一世代・同一ID対応・同一バイト列が条件。重複ID、別head、蒸留sidecar、LoRA、split/host、別のQ6 packed副本やvheadを併用する場合は初版対象外。現在の共有drafter同士が同じバッファを指す分を二重に数えない。
- 同型の通常draftなら、まずQ6の行を直接参照するか語彙順を可逆に並べ替えて、重複コピーだけをなくす。95,324行×1,680 B＝160,144,320 Bの**別の**節約余地。Q4を維持する本案には加算しない。Q4を使う費用対効果はこの普通の共有対照にも勝つ必要がある。
- 前提は**保存したVRAMが常駐expert等に使われ、実行中の転送待ちが減ること**。全hitで既に余裕がある場合や、既存の全幅headを別の読者のために残す場合は原則採用しない。

## 2. 二つの完成済み量子化表現を結ぶ整数条件

Q6_Kの256個の符号付き整数を16個ずつの組に分ける。各組で `v∈[-32,31]` はQ6の6-bit codeから32を引いた値、`D∈[0,15]` は同じ位置のQ4の**生**nibble、`d=D−8`。Q6の16個の符号付きsubscaleとFP16の全体scaleはそのまま保持し、Q4の32要素単位scaleも保持する。両者の符号・丸め・group境界が等しいという仮定はしない。

1組のヘッダは1 byte。上位2 bitが `w−2`（w=2,3,4,5）、下位6 bitが2の補数の傾き `a∈[-32,31]`。0xc0（w=5,a=0）だけはraw6特例で、`e=v+32` を格納する。通常の組は

```text
C = 2^(w−1)
e = v − ceil(a·d/4) + C          0 ≤ e < 2^w
```

を満たす最小wを選ぶ。あるwでの可否を64通り総当たりする必要はない。各位置で

```text
4(v−C)+1 ≤ a·d ≤ 4(v+C)
```

が必要十分だから、負のdでは両端を反転し、d=0は0の包含を検査する。16個分の整数区間と[-32,31]を交差させ、予約値を除く。可能なら4の倍数、次に2の倍数、それ以外の順にaを選ぶ。なければraw6。これは**この符号族に限った**最小幅。固定した16境界とヘッダの下では各組を独立に最短にすると、行末整列後も最小サイズの一つになる。

### 低位2 bitを内積内で復元する

`φ = (−a·D) mod 4` を0..3で表す。Dとdは4を法として合同。よって `4·ceil(a·d/4)=a·d+φ`。ここから

```text
r = 4e + φ                                  0 ≤ r ≤ 127  (w ≤ 5)
4v = a·D + r − (8a+4C)
dot4(v,x) = [a·sdot4(D,x) + sdot4(r,x) − (8a+4C)·sum4(x)] / 4
```

が**任意の符号付きint8活性x**で厳密に成り立つ。例えば `−a mod 4` が0/1/2/3なら、φは順に0、Dの下位2 bit、Dの下位1 bitの2倍、Dの下位2 bitを4で符号反転したもの。4 byteを個別に処理するかbyte間carryが入らない実装を使う。w=5までならrはsigned int8で非負のまま扱える。raw6ではこの上限を満たさないので `e−32` に戻して通常の1回の積和を行う。

分子の絶対値は緩く見ても `32×4×15×128 + 4×127×128 + 320×4×128 = 474,624` 以下でint32に収まり、4で割り切れる。丸めた浮動小数で補正しない。**sum4は同じ4要素だけの整数和**。Q8_1が持つ32要素分の丸め済みscale付きsumではない。必要なら `sdot4(0x01010101,x)` を行ごとでなく複数の出力行で共有する。

[Q6KTraits::apply](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/kernels/cuda/native_mmvq_multi.cuh#L161-L195) の `iqs=0..31` は各256につき `j=128·floor(iqs/16)+4·(iqs mod 16)` と `j+64` から各4要素を読む。いずれも16境界を越えない。上式で**それぞれ別個に**復元してから、元と同じsubscale・Q8 scale・全体scale・加算順で後続演算に戻す。[IL経路](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/kernels/cuda/native_mmvq_il_kernels.cuh#L333-L361)などは別検証が必要。整数一致は、ビルド後のFMA縮約、reduction、非有限検査、tie、最終token一致を証明しない。

**強い対照**は同じpayloadを使い、`v=ceil(a·d/4)+e−C` を4 byteずつ先に作って、現行どおりsdot4を1回だけ行う方式。T=3なら復号を3列で共有できる。本案の直接内積は通常組で列ごとにsdot4が2回、sum4未共有ならさらに1回、その他の整数演算も要る。重み読出し量は同じ。**直接内積が勝つとは予想を固定しない**。復号先行に負ければ直接経路を棄却する。

## 3. ランダムアクセスと読出し予算

[モデルの寸法](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/include/strata/core/geometry.hpp#L25-L29) と [q4_lite](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/include/strata/core/geometries/q4_lite.hpp) を使うと、全V=248,320行、部分J=95,324行で、最小の独立配置は `V×1,680 + J×1,152 = 526,990,848 B`。Q6は8×210 B、Q4は64×18 B。汎用Q4が変換前の広いバッファを確保する場合でも余剰は節約額に入れない。

- 既存のpacked Q4全行を変更せず残す。ターゲット側は256 Bの固定記述子（型・寸法・世代・照合値等の予算）、全V行に8 Bずつのディレクトリ（16 B単位の格納先offsetとQ4部分行番号、非共有は番兵）。合計 `F=256+align16(8V)`。これは実装案の予算。試作は行内の実バイト列を構成し、全体ディレクトリは課金のみ。
- 非共有行は元の1,680 B。共有行は冒頭に8本の16-bit相対offset。各256要素は18 Bの元scale、16 Bのヘッダ、16組分の `2w` Bずつのlittle-endian残差。組内の先頭要素を下位に置く。各組は2 B整列、行だけ末尾を16 B整列。従って行サイズ `z=align16(16+8×34+2Σw)` は800..1,824 B。開始位置は16ヘッダから幅を引いてprefix和を取る。SIMD実装でのprefix和、2 B境界、16 byte loadの余り、rawと通常の分岐混在は追加費用。次行への投機的な過読は禁止。
- 共有行では検証時にQ4の先頭1,024 Bだけを1回読むと**仮定**する（scale不要）。[packedの並び](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/kernels/cuda/mtp_q4_packed.cuh#L57-L88)はドラフト向けで、検証側では離れた位置のnibble、重複load、cache line分割が起こりうる。この試算は固有データ量でVMEM命令数・実帯域・実時間ではない。

共有集合Sを選ぶと、純節約Bとターゲット1走査で増える論理読出しBは

```text
G = Σ(1680−z) − F
R = Σ(1024+z−1680) + F = 1024·|S| − G
```

となる。非採用なら両方0。1行の理論最良でもz=800なので**144 B余分に読む**。小さいzほど必ず節約が大きく、追加読出しも小さい。同じ行数なら最小zからの接頭列が全ての選択に弱く優越する。従ってz<1,680を昇順に取り、予算Rに収まる最長接頭列を選び、G≤0なら全体を戻すだけでこのモデルの最大Gを得る。行ごとに転送費や再利用率が異なる場合はこの最適性は失われる。

| 全J行がこのzだった場合のみ | 純節約 MiB | 1走査の追加読出し MiB |
|---:|---:|---:|
| 800 | 78.10 | 14.99 |
| 1,056 | 54.83 | 38.26 |
| 1,168 | 44.65 | 48.44 |
| 1,296 | 33.01 | 60.08 |
| 1,552 | 9.74 | 83.35 |

これは仮定の両端と中間を示した表で、**Swiftへの外挿ではない**。別途、allocator粒度、alignment、構築中のRAM/VRAMピーク、複数の読者やGPU graphの寿命を数える。新旧全表を同時保持せず、起動時にサイズ計画→小区間の再符号化・照合→最終位置へuploadの二巡が候補。読者に通常の連続Q6配列として渡さない。[verifyの通常head](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/core/verify_record_post.inl#L475-L505)以外のprefill・単発・再読込経路も確認し、全利用者の切替前は採用不可。起動遅延と再読込も測る。

## 4. 公開Swift headでの独立検算

[OS-Software公開GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) のrevision `6e756eda6afacf513878395e435ba72364288f1d`、ファイル `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`。公開元の先頭範囲から `output.weight` が型14、2048×248,320、先頭byte 11,006,688であることを確認した。先頭・中央・末尾の各64行（ID 0..63、124128..124191、248256..248319）を使った。先頭16 MiB内の最初の組と、別途取得した範囲を合わせた3区間は、両端を含め `11006688..11114207`、`219541728..219649247`、`428076768..428184287`。全体はダウンロードせず、重みは同梱しない。

**実データなのは公開Q6_Kの192行。Q4はその行からCPUで生成し、活性は合成した。** 利用者の手元のtrunk、実際のJA/Code 95,324 IDや実行時draftではない。連続した3区間を選んだ検算なので母集団の推定には使わない。

| 192行のターゲット部分 | 元Q6_K | 整数傾き | 1/2刻み | 1/4刻み・各256を16 B整列 | 1/4刻み・行末だけ16 B整列 |
|---|---:|---:|---:|---:|---:|
| 行内の全費用を含む合計 B | 322,560 | 196,256 | 191,744 | 198,000 | **185,328** |

- 16要素ごとの符号24,576組の内訳は幅2/3/4/5/rawが10,544 / 13,206 / 545 / 208 / 73。負の傾き6,284組、奇数傾き3,146組。元のQ6_Kバイトと、3種の活性に対する整数内積294,912件は全一致。
- 137,232 B少ない行payloadの代わりにQ4の符号196,608 Bを読むので、1走査で**59,376 B増える**（全体ディレクトリ前）。しかも192行だけではV全体の固定費1,986,816 Bを回収できず、この配置での採用判定は**0行**。疎なディレクトリに変えれば別の評価が要る。95K行での節約量は未判定。
- この試作を別に走らせた検算記録と全項目一致。[dequant_q6_K](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/quant/dequant.cpp#L351-L379) → [q4_0_refのscalar側](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/quant/act_ref.cpp#L290-L318) → [pack_row](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/include/strata/kernels/mtp_q4_packed.hpp#L23-L40) を切り出した一時C++検査（g++、`-O2 -ffp-contract=off`、half変換は `_Float16`）ともcanonical＋packed計442,368 Bが一致。これは本体のビルドでも実機検証でもない。

## 5. 反例と再現

同じディレクトリでPython 3.10以上、標準ライブラリのみ。

```bash
python3 quarter_dot.py | cmp - result.json
```

[result.json](result.json) の合成試験は、全84行・部分32行の縮小問題（元の合計177,984 B、共有時ディレクトリ928 B）。幅は実際の2,048のまま。6条件でQ6の復号再pack、Q4のWave32 pack往復、対応位置のnibble、3種の活性での整数内積294,912件を**fallback前**に照合。さらに合法な1成分×4活性206,760件、傾き区間と64通り総当たりの比較6,144件、予算別の行選択と全256部分集合の比較816件が一致した。

| 条件 | 行全体で幅3固定の純節約B | 整数傾き | 1/2刻み | 1/4刻み | 1/4刻みの追加読出しB |
|---|---:|---:|---:|---:|---:|
| balanced：絶対subscale 64..111 | 19,552 | 18,624 | 20,256 | 21,376 | 11,392 |
| flat3：全組で飽和を作る | **19,552** | 19,040 | 19,040 | 19,040 | 13,728 |
| uneven：片側の絶対subscale 0..31 | 0 | 8,128 | 9,232 | 10,256 | 22,512 |
| selfcheck：リポジトリの試験用分布 | 0 | 13,888 | 15,344 | 16,480 | 16,288 |
| independent：独立のQ4符号 | 0 | 0 | 0 | 0 | 0 |
| degenerate：全subscaleが0 | 0 | 0 | 0 | 0 | 0 |

- [selfcheckの生成規則](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/quant/selfcheck.cpp#L36-L73) は乱数byteと固定FP16 scale。実重みではない。全条件のseedはコード内に固定。flat3では全16要素のうち先頭3つを−32,26,31にすると後二つが同じQ4符号に潰れ、差5なので幅2では表せない。全て幅3なら行内offsetを不要にでき、固定幅が勝つ。独立・退化例に1/4方式を強制すると53,760 BのQ6部分が58,368 Bに**増える**。採用0は不利な方式を止めた結果。
- `row3/4/5` は各行固定幅で一組でも入らなければ元の行。 `fixed3/4/5` は各256単位で指定幅、収まらなければ元の210 B（offset上位bitにraw印）。`block` は各256ごとに最短の共通幅かraw。`aligned_block` は各256を16 Bに切上げる。`integer/half/quarter` は傾き刻みだけを変更。対照はサイズ計算で、全対照のGPU復号を実装したものではない。`quarter_budget_10pct` はRを全ターゲット元サイズの10%以内に制限。selfcheckは27行を選び、14,000 B節約・13,648 B増。
- 負例：a=−3、D=9、w=2、e=2、xの先頭だけ4なら、φを落とすと正解0が−3。a=16、D=8、w=2、e=2、4要素和1で残り28要素和−1なら、32要素和0を代用すると正解0が34。signed scaleを勝手に正にする、Q4のscaleから元Q6を再量子化する、といった置換もしない。

**公開サンプルの追試。** 対応GGUFを既に保持している場合、次で3組をファイルから切り出さず再現する。出力JSON（整列キー、UTF-8、LF末尾）のSHA-256は `fc7d3cd4080433508679a3d725bdefbdd23ac65c03ec58196a2bcb669e93ad65`。順に連結したQ6は `b3e00d4acfafc19ea7420dd0954251cff9c5455da0d751d193321816eb3f849d`、導出したcanonical Q4は `9c76a84350a71954982133a36deaed006a27a3340814144e0c8d2d6a2647b3ca`。

```bash
python3 - "$gguf" <<'PY'
import json, sys
from quarter_dot import T, draft, study, read_gguf
with open(sys.argv[1], 'rb') as f:
    offset, vocab = read_gguf(f)
    assert (offset, vocab) == (11006688, 248320)
    def pairs():
        for first in (0, 124128, 248256):
            f.seek(offset + first*T)
            for _ in range(64):
                row = f.read(T)
                yield row, draft(row)
    print(json.dumps(study(pairs(), vocab), indent=2, sort_keys=True))
PY
```

**手元の全ID検査。** `--gguf` はoutput.weightのある信頼済みlittle-endian GGUF v3、`--ids` はID順のlittle-endian int32列。生成物は標準出力の集計だけ。全行のPython検査は時間がかかる。

```bash
python3 quarter_dot.py --gguf "$gguf" --ids "$vocab_bin" --compare
```

`--observed "$canonical_q4"` を追加すれば、同じID順の既存canonical Q4_0と全byte照合し、1件の差でも停止する。packedのままの入力は不可。省略時はCPU導出だけで、実際のMTP表との一致は判定できない。最小GGUFでID順違い・範囲外・重複も拒否確認済み。試作は任意のGGUFを検証する汎用loaderではない。

## 6. 棄却条件

1. **適用と品質。** 実資産の型、IDと世代、Q4全byte、再構成Q6全byteを一次ゲートとする。次に実行時のT=1/2/3、全対象dispatch、繰返し・取消・再開でlogit・非有限flag・tie・draft選択・target選択・次窓状態の対応を確認。1 bitでも違えば厳密案として中止。既存のKLD・32K Needle 3/3も通す。総当たりの対象は整数までで、FP32の順序・契約は逆アセンブルと実測が必要。
2. **容量と追加費用。** 最初の仮基準は全95,324 IDでR≤元のtarget一走査の10%、G≥32 MiB。この両立がなければGPU実装に進まない。実際に常駐枠が増えない、expert待ちが減らない、既存headの副本が残る、RAM・起動時ピークが増えてswap/SSD退避が起こる、表示付き15,360 MiBを超える場合も不採用。動作中のSSD利用は既定のPLE direct以外に増やさない。
3. **速度。** native同型・同型の単純共有・現行の独立packed Q4・固定幅・1/2刻み・1/4刻みの復号先行と直接内積を、同じ語彙・同じ入力のJA/Code各7組以上で順を入れ替えて比較。同型とQ4ではdraft自体が違うので同じ採択率とみなさない。GPU側の実read、命令、VGPR spill、占有、head時間とCPU/PCIe待ちを別々に測る。16K prefillとdecodeを分け、各タスクの確定token当たり総時間中央値が最良の適格対照より1%以上改善、P95退行2%以内を仮基準とする。誤差内なら保留。低速でも容量が浮いた、というだけで速度改善とはしない。

## 7. 既存手法との境界

- [Matryoshka Quantization](https://proceedings.mlr.press/v267/nair25a.html)、[SPEQ](https://arxiv.org/abs/2510.18525)、[BS-Spec](https://arxiv.org/abs/2610.22877) は上位bit等を共有する系統。[BitNest](https://arxiv.org/abs/2610.02800) は強い低精度側から残差で高精度側を組み立てる。[Ferrell Duo](https://github.com/wpferrell/Bigsmall/blob/main/papers/FERRELL_DUO_PAPER.md) はINT4と厳密なBF16復元を一つの保存形式に持つ。**二精度の共存・残差圧縮・bit共有そのものは新規性としない。**
- 今回の焦点は、既存の非入れ子Q4_0とQ6_Kの両バイト列を変えず、**16要素の可否区間、保存不要な下位2 bitを4要素の整数内積で戻す条件、追加読出し制約下での行選択**を一緒に決める点。世界初の主張ではない。
- 既存第1集D05の起動時転送、第2集Q05のMTP dense二重保持、Q07の再量子化、Q08のvhead上界、[既存の二段選別](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/kernels/cuda/vhead_bitplane.cu#L8-L19)とは異なり、語彙を刈らず全行を評価する。前段候補のQSA 4セル×8頭還元は[既存の2セルXOR配置](https://github.com/pengin0503/strata-RX7800XT/blob/18c1f87115674b490938809b89a3766adad8c5b9/engine/src/kernels/cuda/qsa_pattn.cu#L157-L185)に近いため別の新案に数えなかった。
