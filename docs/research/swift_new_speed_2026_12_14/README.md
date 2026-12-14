# Cutline-12 | 3行分の索引を整数で囲み、順位が動きうる鍵だけ元のFP32に戻す

設計・参照検証：Dot内の6.3 Astra XHigh。対象は [Strata 857eb56](https://github.com/pengin0503/strata-RX7800XT/tree/857eb56dea5f883475bf240ec9ed34c955040cb9) の Linux / RX 7800 XT / native Swift Qwen4 IQ3_XXS、q4_lite、PLE Q8_0 direct、MTP Q4・95,324語、greedy spec 3。**推論本体・モデルの変更なし。GPUは未実行。** ここでの一致はCPU上の選択IDであって、実機の出力・速度・KLDではない。

**残す案はC12とC16の直接比較。** 公開Swiftの10層の実際の索引射影・正規化重みと**人工隠れ入力**で、C12の中心値だけを使うと60行中27行で選択IDが変わった。両端の順位を使って必要箇所だけ元の演算で再採点すると60行すべて一致。3行で共有できる元鍵の精査集合は10,767 / 184,310（5.84%）。ただしC16はより少ない精査と軽い復号で競合する。全同点・強い相殺では早く諦めないと逆効果で、末尾の速度維持もまだ証明できていない。

## 何が違うか

対象は長文の**生成中**に履歴に比例して増える `idx_pooled` の採点。[通常の単一リクエスト](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/verify_record_qsa.inl#L270-L280) のうち、実際に同一slotの3行をまとめて採点し、出力が選択以外に使われない場合のみ。`--spec 3` だけで3行到達を仮定しない。HIPの [select_long_on](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/verify_helpers.inl#L154-L158) はfalseなので `qsa_block_scores_long` にだけ追加しても届かない。通常の [qsa_block_scores](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/qsa_select.cu#L91-L133) と直後のtop-kが比較単位。既定multiは既に3行に鍵を一読で供給する。ROWS、HALVE、前案の単独scan融合、同等のFP32高効率版をそれぞれ対照に置く。

- 既存の [HIP INT8版](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/qsa_select_int8_hip.cuh#L100-L238) も候補を再採点する。capture中は不使用、呼出しごとに鍵を変換し、hostへ下限列を戻して順位を判定する。既存の [CUDA two-pass](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/include/strata/kernels/qsa_two_pass.hpp#L1-L40) も境界帯を再評価するが、対象はpromptの3×TF32で、中心の順位と最大誤差を使う。**二段選別そのものは新しくない。**
- [FlashTopK](https://github.com/Tencent-Hunyuan/FlashTopK) は推定閾値の失敗時にもGPU上で正しいtop-kを回収する。32頭のtoken選択、FP8/BF16・NVIDIAが主対象。[Zarc](https://arxiv.org/abs/2611.29252) も軽量な証明と元ベクトルを分ける。ここでは単一内積やホストからの都度取得を使わない。[Ozaki II](https://arxiv.org/abs/2504.08009) のような多倍長GEMMの再構成も目的ではない。
- 今回の組合せは、**4頭の和を1個の有界整数にした非対称な3項展開、符号ニブルをシフト込みで直接掛ける2本のaccumulator、上下端それぞれの513位を1 dword/鍵で扱い、3行の精査だけ共有する仕組み**。前のQuest型ページmin/max、前queryの予測と異なり、全鍵に粗計算を行う。世界初とは主張しない。

## 整数の中心値と誤差

1行の4頭×128値で共有する2のべき乗 `s=2^eq`、鍵1本128値で `t=2^ek` を選び、`abs(q/s),abs(k/t)≤126` を満たす最小の指数を −30…30 から取る。非有限値、非ゼロで絶対値が2^-60未満、または126·2^30超、想定外の丸めモードはFP32へ。以下はnearest-even、添字省略。QはR=256、KはC=16。PとJは一度丸めた整数。

```text
P = round(R*q/s) = R*A + a         a ∈ [-128,127]
J = round(C*k/t) = C*B + b         b ∈ [-8,7]
D_h = 256*(A_h·B) + a_h·B + A_h·(16*b)
S = Σ_h max(0, D_h)                 scoreの単位 = s*t/256
```

`A=floor((P+R/2)/R)`、Bも同様。負値でゼロ方向の除算にしない。`16*b` は符号付き8bitにそのまま入る。16座標ずつの隣り合う2断片を同じ16 Bの上下ニブルに詰め、`(x<<4)&0xf0f0f0f0` と `x&0xf0f0f0f0` を符号付きIU8入力として使う。これで内積後の16倍と一般の符号拡張が消え、低位2項を1本の累積器へ直列に足せる。主項は別に累積。上限は `512*(256*126²+2*126*128)=2,097,414,144`、4頭の和もint32内。負の符号付き整数をC++で左シフトしない。

真の積は各次元で `256/(R*C)*(P+e)(J+f)`、`|e|,|f|≤1/2`。落とした `a*b` の和は `||a||₁*C/2`、他は `(||P||₁+4||J||₁)/2 + 512/4` 以下。ReLUは差を広げない。したがって整数単位の半径を次にできる。Q側の和は4頭、K側は1頭分。

```text
Bq = ceil[128*(C*||a||1 + ||P||1 + 256)/(R*C)] + 4096
Bk = ceil[512*||J||1/(R*C)]
radius = Bq + Bk
```

- 4096は元のFP32演算用。4項の積和（深さ≤4）、[XOR 16→8→4→2→1](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/qsa_select_common.cuh#L71-L78)、4頭のReLU和（有効加算≤3）で丸め深さ≤12。各内積の誤差にReLUの1-Lipschitz性を使い、全絶対積和に `γ12=12·2^-24/(1−12·2^-24)` を掛けると `γ12·512·256·126² < 1,490`。FP32の有限な通常積、同じ加算木、正しいRNの積/加算またはFMAを想定する。微小な中間和をflushしても、仮に2,048項×2^-126を最大倍率2^68で足して1単位未満。fast-mathによる再結合や別の精度はこの証明の対象外。
- `Bq,Bk` は各24bit内（広い中間値で計算）、上位8bitに指数+30を入れる。区間 `[max(0,S−radius), S+radius]·s*t/256` はFP32化後に下を0側、上を∞側に1 ULP拡張し、**両端とも**正のfloatの上位16bitを切り出す。0は0。比較が単調であれば同binを「不明」にできる。1鍵・1行あたり上下端で4 B。CPUは指数bit操作と `ldexp+nextafter` も照合。
- [RDNA3のWave32配置](https://gpuopen.com/learn/wmma_on_rdna3/) では16鍵を列に、3行の頭をそれぞれ行0/2/4/6、1/3/5/7、8/10/12/14へ置く。ほか4行はゼロ。入力は上下halfで同じものを読む。4頭が同一lane内に揃い、3行間のscore混合なし。16座標×8回、各3 WMMA。出力が1 waveあたり16鍵でも、行列命令1個と通常命令1個が同じ時間という意味ではない。

## 513位を使う理由とグラフ案

[選択幅](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/include/strata/kernels/qsa.hpp#L131-L140) が2,051で、可視セル数がこれを超える行のみ。完成鍵の上位512個は4×512セル、未完tailが全て入っても2,051以下。513位が唯一の部分採用候補である。[RankFork](../swift_deeper_long_2026_12_14/README.md) のこの性質を使い、採点自体を変える。各行で完成鍵の下端binの513位をL、上端binの513位をUとすると、真の513位binは単調性により必ず[L,U]。**上端がL未満なら確定落ち、下端がUを超えれば確定残し、他は元の全精度。** 513位と同点の鍵は必ず再計算する。確定落ちのscoreを−∞、確定残しをFLT_MAXにしても、元の513位と同点の時系列順、部分採用元、513位とtailの大小関係は変わらない。tailは元のdead鍵と+1e9fの条件で別途採点し、絶対優先にしない。結果のscore表は非同一なので、score dump・外部読者があれば使わない。

1. [append](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/kernels/cuda/native_qsa_indexer.cu#L89-L113) と [commit](https://github.com/pengin0503/strata-RX7800XT/blob/857eb56dea5f883475bf240ec9ed34c955040cb9/engine/src/core/verify_capture.inl#L259-L325) を分ける。sidecarは**確定済みの64セル単位**（16鍵）だけ。slot、層、epoch、確定frontierで保護し、巻き戻し・park・再利用で無効化。n0が最初の行の可視長なら通常は `16*floor((n0−1)/64)` 鍵まで。真の確定frontierより先は使わない。可変部分と新規完成鍵・deadは元の採点。公開は変換完了後、未準備なら元の経路へ。
2. GPUでQの符号と半径を作り、固定gridで3行の区間を出す。各行ごと上下端の16bit順位を別々に求める（例：上8bit、該当下8bitのradix）。既存のscore領域と同じ幅だが、読者・寿命は再確認が必要。
3. 各鍵を1 workerが3行まとめて分類して、境界にある行の3bit maskと鍵IDを記録。各行の精査は独立、読みだけ共有。和集合が1,024鍵を超えたら、固定gridの精査段を全行FP32に切り替える。部分書込みのまま採用しない。境界外は上記の番兵で埋め、通常の時系列top-kに渡す。CPU参照では集合と上限超過回数を計数し、上限超過でもあえて全境界を精査してIDを検査した。GPU上のキュー・同期・fallbackは未実装。
4. 上記をhost同期・動的確保なしで実現できるかが次の課題。T≠3、短文、batch、width変更、複数slot、別の採点flag、非対応のグラフ、入力や世代の異常は従来どおり。量子化結果をKV、注意スコア、logit、MTP判定に渡さない。

## 反証の結果

公開 [Swift 第1 shard](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) のヘッダと、block 3,7,…,39 の `indexer.{k_norm,k_proj,q_norm,q_proj}` だけを範囲確認した（10×2,622,464 B、[位置とSHA-256](check.py)）。BF16射影とFP32のgammaは実値。**実プロンプト・活性値ではない。** 2,048次元の符号入力を64個の独立な符号から作り、グループごとに合算して射影。Kは4本のhalf丸め後の平均、RMS、先頭64次元に簡易RoPE。Qは独立に生成。固定のRMS・角度・加算順は実モデルそのものではない。1層につき32,769と40,957可視セル開始の各3行。学習済み分布下での速度や精査率の推定ではなく、重みによる偏りへの試験である。

|方式|16鍵のWMMA|精査集合、上限前|1,024超 /20|近似だけでIDが違う行 /60|上限適用後の論理鍵量比|
|---|---:|---:|---:|---:|---:|
|HH 両者8bit|8|182,829|20|60|125.78%|
|HQ Qだけ低位あり|16|106,117|20|60|125.78%|
|C10|24|30,529|20|55|132.03%|
|C11|24|17,558|1|47|49.64%|
|**C12**|24|**10,767**|0|27|**44.12%**|
|C12x 低位同士も足す|32|9,088|0|29|43.21%|
|C13|24|7,410|0|21|45.43%|
|C16|24|4,385|0|13|53.16%|
|FP16化＋FP32木＋L2上界|非WMMA|4,582|0|18|54.05%|

全方式で精査後は[実重み由来600行](projected.csv)と[合成1,800行](result.csv)の全IDがCPUのFMA版と一致。これは同じ240行を10方式で見た数であり、2,400件の独立標本ではない。区間への包含はFMA版・非縮約版の両方で検査した。全FP32のままでもXOR木を単純な左からの加算に変えると実重み試験で356,730個のscoreのbitが変わった。`check.py` の別検査はニブル対256種、配置復元384 score、ニブル交換で365不一致。世代モデル1,280ケースで3,378タイル確認、旧世代を無検査で使うと532タイルが古かった。

- **論理鍵量**は各窓の3行で最大の完成鍵数Fに対し `F*(16*鍵bit数+4)+512*精査和集合`。上限超過では精査和集合をFとする。比較対象は既に1回読みの `512*F`。末尾の完全精度鍵にも保守的にsidecar分を課した。C12では94,366,720→41,637,464 B。**これは時間でも実トラフィックでもない**。Qの再読、上下端を2回選択する費用、変換、出力、追加同期、cache、非連続読出し等は別。40,960セル・10層に196 Bの副表だけで19.14 MiB追加（lookahead・作業領域は別）。
- C12の上下端を切り詰めない強い対照では10,050鍵、下限だけで残せば33,609鍵、中心順位±最大誤差と各区間を比較すると13,169鍵。外れ鍵18本の合成窓は最大誤差法で8,189/8,192に広がるが、両端順位なら408。逆に全同点・1 ULP差・相殺で全再評価、クラスタ例でも3,185/8,192となり上限超過。切替後も粗計算分は失う。
- C11は上限なしでも実重み試験で44.68%と近い。合成32K開始・8区間×4窓では42.39%でC12の42.60%より僅かに軽い。3bit展開の追加費を測るまで除外しない。C12xの追加8 WMMAは実重み試験で節約する元鍵が1,679本のみ。C16は[Clang 19.1.7 gfx1101の断片](probe.json)でC12の231行/92 VGPRに対し194行/91 VGPR、いずれも24 WMMA・private 0。16鍵の上下端までで、変換・順位・再採点・実行なし。direct/rowsは1鍵断片で、命令行の単純比較やGPU時間への換算はできない。
- **長思考の課題は残る。** 32K側10層の論理鍵量18,778,624 B、40K側22,858,840 Bでなお+21.73%。同じ投影重みでも異なる人工query、連続生成ではない。合成bin0…7も各1K区間に4窓を置いたサンプルであり、8Kを走らせたものではない。

## 実機で打ち切る条件

元の採点のうち他作業に隠れない時間をX、区間生成・両順位・精査・追加起動・変換・副表更新の露出時間をY、従来roundをTとする。他が同じなら+1% tok/sには **X−Y > T/101** が要る。`idx_select(side_)` のときは並行作業を含む合流点で差を測り、カーネル単体の合算を使わない。元の採点が消えても届かない場合はここで終了。実際の全行fallback率、窓内の最大候補数、Q再読とWMMA待ち、グラフ節数、scratch、追加VRAM、既存最速FP32対照との差を取る。副表の初期作成をTTFTから隠して比較しない。

実Swiftで長文prefillと連続生成を分ける。短文JA/Code、16K・32K・64K開始、2K/8K生成を同条件でAB/BA。32K+8Kは40,960以上に先読み余裕を加える。各1Kと末尾対先頭、全選択ID・順序・全出力ID・受理・logit、KLD≤0.006、Needle 3/3、VRAM表示時15,360 MiB以内、RAM 32 GB内、swap・意図しないSSD spill 0。resident/streamed別。短文・P95の悪化や差異は棄却。入力や思考を短くして速度を稼がない。

## 再現

GCC 14.2、x86-64 FMA、C++17、Python標準ライブラリ。assertを切らない。二つのCSVは最終行が `#` の検算行。投影結果はlibmや浮動小数点設定で変わり得る。重み・実プロンプトは同梱しない。オプションのHIP断片はDebian clang-19、GPU不要。

```sh
set -eo pipefail
g++ -std=c++17 -O3 -mfma -fno-fast-math -ffp-contract=off -Wall -Wextra -pedantic cutline.cpp -o /tmp/cutline
/tmp/cutline | cmp - result.csv
python3 -B check.py                         # 同梱CSVの集計と配置・世代検査
# 任意：上の固定revisionの第1 shardをローカルに持っている場合のみ
python3 -B check.py --shard "$GGUF" --dir "$NEW_DIR"
/tmp/cutline "$NEW_DIR" | cmp - projected.csv
# 任意：コンパイラ版が違えばELF hashや命令数は変わる
CXX=clang-19 python3 -B probe.py | cmp - probe.json
```
