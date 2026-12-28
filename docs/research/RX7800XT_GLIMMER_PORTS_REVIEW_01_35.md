# Glimmer 移植候補 01〜35 の適用条件と実験設計

2026-12-28 · [基準 b32c78377](https://github.com/pengin0503/strata-RX7800XT/commit/b32c78377ff4aaa1f1d1ff754a2e1ac312e6d84f) · **設計のみ。移植による改善量はすべて未測定。**
[移植元一覧](RX7800XT_GLIMMER_EXTERNAL_PORTS.md) · [01〜04 の詳細](../superpowers/specs/2026-12-28-glimmer-engine-ports-design.md) · [28〜35 の詳細](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md) · [次の作業](../NEXT_ACTION.md)

対象は Muse Glimmer 1.5 30B。RX 7800 XT 単体の IQ3_S を第一に、RTX 3060 を既に併用する Q4_K_M も別枠で扱う。
同じ時間を複数の改善案に配分しない。下記の数値はバイト数、仕事量、試験条件の計算。計測値を使う場合は出典を示す。

| 設計の対象 | 候補番号から各節へ |
|---|---|
| [長文・Attention](#attention) | [01](#p01) · [10](#p10) · [13](#p13) · [20](#p20) · [22](#p22) · [28](#p28) · [29](#p29) · [30](#p30) · [31](#p31) · [32](#p32) · [33](#p33) |
| [投機生成](#speculation) | [04](#p04) · [07](#p07) · [08](#p08) · [17](#p17) · [18](#p18) · [19](#p19) · [25](#p25) · [27](#p27) |
| [FFN・語彙・転送](#compute) | [03](#p03) · [05](#p05) · [06](#p06) · [12](#p12) · [14](#p14) · [15](#p15) · [16](#p16) · [21](#p21) · [23](#p23) · [24](#p24) |
| [会話・起動](#serving) | [02](#p02) · [09](#p09) · [11](#p11) · [26](#p26) · [34](#p34) · [35](#p35) |

[実験の組み合わせと判定](#gates)

## どこから調べるか

| 症状 | 次に確認するもの | その後の判断 |
|---|---|---|
| 長い入力後の生成が遅い | [実行経路](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#route) と層別の所要時間 | FP16 かつ O 投影の入力が packed なら [28](#p28)。RotG4 なら [01](#p01)。通常生成で Q が少なければ [32](#p32) |
| 圧縮時の新規入力が遅い | [29](#p29) で同じ128行を処理する費用 | 行列積が律速なら128行化、冷領域が律速なら01。両方を同時に変えない |
| 短文・コード生成の確定数が少ない | [19](#p19) で AR と投機の損益を測り、[04](#p04) で同じ木を再生 | Draft の時間内訳に応じて [07](#p07) か [17](#p17)。定型作業だけ [27](#p27) |
| チャットで待たされる | [34](#p34) の切断、[35](#p35) の共通指示、[09](#p09) の編集を区別 | 別会話への復帰には [02](#p02)。1枠で比較してから保存先を増やす |
| 2枚で転送待ちが多い | [21](#p21) の隠れない帰路と [05](#p05) の重ねられる時間 | 演算側が遅ければ [14](#p14)・[15](#p15)。VRAM が原因で分割量が増える場合だけ [06](#p06)・[03](#p03) |

[実機台帳](../RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) の 38,401 入力、104.80 ms 中 68.91 ms は52層合算。
`--profile-v16` と圧縮経路はこの版で両立しない。元の計測の実行経路は未確認。仮に合算区間の割合 f だけが対象で、それが r 倍に高速化し、追加費用が d ms なら、短縮は `68.91×f×(1−1/r)−d` ms。例えば f=0.5、r=2、d=0 でも17.23 ms。**対象層の比率を測ってから短縮量を見積もる。**

<a id="attention"></a>

## 長文の Attention と Prefill

[KFD の経路選択](../../engine/src/kfd_native/strata_glimmer_kfd.cpp) · [RotG4 の配置](../../engine/src/kfd_native/kfd_global_kv_2bit.hpp) · [復号と Attention](../../engine/src/glimmer/hip/glimmer_global_kv_2bit_gfx1101.hpp)

Tree16 の確定済み長さを P、`B=max(0,ceil((P−2112)/64))` とする。冷領域は 1ブロック 20 KiB、先頭と直近の確保枠は1層 2.0625 MiB。表は **その P のブロックまで** を数えた量で、起動時は予約長から確保される。P は生成余地を別に要する。

| P | B | 冷トークン | 冷＋FP16枠／層 | 冷のみ／13層 | 01 の前→後の K/V ペア復号回数／13層 |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 95 | 6,080 | 3.92 MiB | 24.12 MiB | 40,468,480 → 10,117,120 |
| 38,401 | 568 | 36,352 | 13.16 MiB | 144.22 MiB | 241,958,912 → 60,489,728 |
| 120,000 | 1,842 | 117,888 | 38.04 MiB | 467.70 MiB | 784,662,528 → 196,165,632 |
| 262,144 | 4,063 | 260,032 | 81.42 MiB | 1,031.62 MiB | 1,730,772,992 → 432,693,248 |

[64 MiB MALL の検討](RX7800XT_INFINITY_CACHE_AND_GPU_CONTROL.md) では1層の合計が収まるかだけではヒット率を決められない。例えば P=262,144 でも1 KV ヘッド分の冷領域は39.68 MiB。ヘッドをまとめる順序と復号の共有を別々に評価する。

<a id="p01"></a>

### 01 冷領域の4行共有を2行共有と比較する

[Pyroclast の役割分担](https://github.com/AlienTekOrigin/Pyroclast/blob/d1dcfcc4f579745a0a2c52387a19a32060081213/kernels/musefar.h#L4-L10) に倣い、同じ qh の行だけを束ねる。比較は従来・2行・4行。16トークンを FP32 で置く LDS はいずれの共有版も16 KiB。Tree16 の CTA は512→256→128、各 CTA の wave は1→2→4。全 wave 数は512のまま。4行版の冷復号回数は `13×32×(16/4)×64×B`。内積・指数関数・累積の件数は減らない。

P=38,401 では1 CTA が2,272タイルを処理する。供給完了と上書き前で毎回2回同期すれば4,544回。4行版の方が復号は少なくても、2行版が速い可能性がある。両者の行別 FP32 出力が同じことを先に確認。B=0、1、568 で待ち時間と復号時間を分け、待ちが残る場合だけ31へ。4行を1 wave のレジスタに抱える案は別比較。

<a id="p28"></a>

### 28 packed 出力でのみ2ヘッド化する

[FlashAttention の行・ヘッド対応](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/hopper/pack_gqa.h#L59-L71) を使う先を選ぶ。[既存 vec4](../../engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp) は16 laneずつの2ヘッドで自然指数のスコアを使う。[packed 版](../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip) は32 lane、底2、`popcount(active)` で分割。前者をそのまま使うと内積の順序・指数の単位まで変わる。対象層はロード時に `qt_o∈{18,21}` の Global 層を数え、ゼロなら打ち切る。

[詳細案](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#fp16) の共有前後で `ordered_kv_prefix<8>` が読む V 8本を共用し、スコア8個×2組と累積を独立に置く。LDS 4,608 B の両側に書き込み、非ゼロ wave の早期復帰をバリア後に統一する。隣接ヘッドで極大値が逆、片方に非有限値、同一親の兄弟、境界511/512も照合する。Q8 の scale、packed bytes、以後の O 出力の最初の差を保存。非 packed 層まで含む見かけの読み出し削減率を出さない。

<a id="p29"></a>

### 29 128行化の損益をタイル単位で判定する

[Transformers の旧窓参照](https://github.com/huggingface/transformers/blob/34e382a53d222eea062a2612031de701bd61c366/src/transformers/cache_utils.py#L654-L679) と [MLX LM の保持長](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py#L462-L480) に基づく [2組の退避と上書き順](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#pf128) は固定。`build_wmma_prefill` で同一の128行に対し、前後半の64行を連続実行する時間と比較する。各 Global 層は前半の Attention 完了まで後半を格納できないため、Attention 自体の回数は半減しない。`wide_gu` は128行から使える一方、[別々の広幅射影](../../engine/src/kfd_native/kfd_pf64_prefill.hpp) の閾値は256行以上。全層が同じ GEMM に変わるという仮定を置かない。

追加の常駐量をもう一段見積もる。H=6656、I=19968、Verify16、全層融合可、FP16 post-norm、拡張用部分和が required 内に収まる場合、64行の Gate と Up は各 4.875 MiB。128行融合の中間も4.875 MiBで収まる。`layout.required` は後段投影が1.625→3.25 MiBになり +1.625 MiB。既存見積もり9.625と合わせ **11.25 MiB**。融合不可の層が1つでもあれば Gate と Up の確保が合計さらに9.75 MiB 増え、`d_xf16` は2.4375→4.875 MiB。差分は合計 **23.4375 MiB** に拡大する。実容量は丸め・Draft・追加 IB を含め起動時に照合する。

`p=2112`、最後の合法開始位置、最後の層の KV だけで打ち切る場合を先行。非終端では従来の2枚とも最終層の Attention を省く。128行版が前半の最終層 Attention を余計に実行すると比較が歪むので、最終層は両半分の格納だけで終わる経路の費用も分ける。新規入力の全体 TTFT が縮まず短い追記だけ悪化する構成は棄却。

<a id="p30"></a>

### 30 共通の直近リングを読む価値を上限から見る

[Triton の対角分離](https://github.com/triton-lang/triton/blob/7b35e54aea340b84b74a02c2cbf010e385bea89e/python/tutorials/06-fused-attention.py#L54-L79) を直近領域に適用する。Tree16 の同じ qh の4行では直近の可視長が一致する。P=38,401 の直近は1,985行。先頭 slot は `(568×64) mod 2048=1536` なので512行と1,473行に分け、16行タイルを32+92個、端数1行を処理する。完全タイル1,984行を共有してもゲート・祖先・内積は残る。`13×512×1984×512×3/4` B が論理ロード削減の上限。直近の実データは1層約2 MiB なので実 VRAM 転送削減との混同を避ける。01 後の全体に占める割合が反復ノイズ以下なら保留。

<a id="p31"></a>

### 31 復号前の先読み距離を決める

[供給ループ](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/include/flashinfer/attention/decode.cuh#L317-L352) の考え方で、先読みなし、次の K のみ、次の K/V の順に比較。1ヘッド16トークンを128スレッドで均等に持つと生データは K=11 B、V=9 B／スレッド。32-bit 換算の総量下限は両者合計5本。個別の丸め、アドレス、既存値との生存期間は別に増える。1行の端で次ヘッドを読み越さないこと、K5 の上位ビットと V4 の mode が交互でも一致することを確認。最終タイルの次をガード領域に置く。scratch が発生した時点で停止。

<a id="p13"></a>

### 13 Q の5断片をレジスタに残す案の適用範囲

[hipEngine の配置](https://github.com/shisa-ai/hipEngine/blob/2fe6083e46e15e35dd7bad8aa762085c16ebe272/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip#L218-L244) は16要素の half 断片8つを持つ WMMA 用。現在の01は各 lane に4つの FP32 Q を持つ。ここから3断片を追い出す対象は存在しない。将来の WMMA 版でのみ検討する。上流と同じ `[wave][48][16]` の half 配置なら4 wave で6,144 B、全8断片のうち後ろ2つだけなら4,096 B。共有 K/V 16 KiB に足し、softmax と整列を含め32 KiB 以下にする。まず同じ WMMA 算術で8+0、6+2、5+3を比較し、元の FP32 との品質差を別記。spill 回避量より LDS 往復が重ければ却下。


<a id="p32"></a>

### 32 少数クエリの Split-K を選ぶ

M=1 を独立測定。現状32 CTA に対し2分割64、4分割128。[vLLM の gfx1100](https://github.com/vllm-project/vllm/blob/2c053d11e23ea1041d709dd8a412f993226510c3/vllm/v1/attention/ops/triton_unified_attention.py#L87-L92) の目安128をそのまま採用しない。60 CU で1 CU に同時1 CTA と仮置きした末尾効率 `N/(60×ceil(N/60))` は順に53.3%、53.3%、71.1%。これは常駐率ではなく、64 CTA では最後の4 CTA に時間が偏り得るという検査仮説。32/64/128 の完了時間分布を測る。

B=95 で4分割は23/24/24/24組、B=568 は142ずつ。空区間も含め `[floor(sB/S),floor((s+1)B/S))` とする。既存 [SharedRow](../../engine/src/kfd_native/kfd_shared_row_attn.hpp) の固定16/64分割は別経路。M=1 の実行中にコンテキストが伸びたときの IB 切替費用を含めて、固定2が可変選択より良ければ固定を採る。

<a id="p33"></a>

### 33 部分和と逆変換の正しさを先に調べる

[FlashInfer の空状態処理](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/include/flashinfer/attention/cascade.cuh#L53-L73) を参考に、[回転空間での結合式](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#merge) の最小検査例を用意する。1次元を抜き出して `(m,l,a)=(0,2,6),(−1,2,10)` なら結合後 `(0,3,11)`、出力 11/3。`l=0` の区間の m,a を NaN で汚しても変わらない。全空のときは sink と recent だけを評価。指数の底を混ぜず、逆 WHT は結合後の128次元全体に1回。V の符号復元と gate を分割ごとに適用しない。

S=4、M=1 の部分和は65 KiB、書き戻しと読出しで130 KiB/層、全13層で1.65 MiB。追加の dispatch と同期も負担になる。まず S=1 の二段化でその費用と算術一致を測り、次に S=2/4。過去の [8 wave 失敗](../RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) はテキスト一致でも KL 0.00782753。分割境界の直前・直後で全 logits による再検査が必須。

<a id="p10"></a>

### 10 使用中の KV の RAM 配置は容量不足時に限定する

[glimmer-hip](https://github.com/hibobmaster/glimmer-hip/blob/b546da84e72187d105a31ed49755c5b3824d7ea4/src/kv_pool.cpp#L116-L122) は mapped pinned RAM を確保する。Strata の候補は64トークン単位の古い圧縮済みブロックだけを移し、書込み中の直近領域と先頭を RX に残す。仮に全13層で1,024組を移すと260 MiBを回収するが、全履歴を読む1回につき最低でも同量の異なるデータを要する。仮の実効20 GB/sなら片道13.63 ms。全 CTA が RAM を直接再読すればさらに増える。01 で復号を共有してもこの必要量は残る。

移す組数を `ceil(不足バイト/(13×20480))` で切り上げ、超過分、固定 RAM、SDMA 二重バッファも引き直す。連続した古い区間を各層の共有ステージに1回ずつ読み、未完了コピーへの参照を禁止。直接 GTT 読出しと比較する。既定量が VRAM 内で収まる場合は対象外。02 の休止会話とは転送頻度が異なる。

<a id="p20"></a>

### 20 LRFU による選別は品質リスクを別に測る

[上流の preview](https://github.com/melis2023/ninfer-kvmem-actkv/blob/97c42192e26a6b66770af91dd96a2976ac01e830/kvmem/include/kvmem/lrfu.hpp#L56-L78) では確定履歴から試算し、負のスコアも扱う。初回は **出力に一切反映せず** 全履歴 Attention の参照ログで64行ごとの重要度を調べる。前ラウンドまでの情報のみで候補を選び、当該ラウンドの全計算で答え合わせする。現在の全 QK を使った選別で QK 計算まで削れたと数えない。

同じ履歴で「直近のみ」「頻度のみ」「減衰つき」を同じブロック数で比較。先頭・直近・祖先は保護。棄却された枝でスコアを進めず、再試行・巻き戻しの状態を比較。捨てた softmax 質量を δ、各 V のノルム上限を R とすると、そのヘッドで再正規化した出力との差は三角不等式で最大 `2δR`。これは後段の KL を保証しない。遠方の固有名詞・コード定義・複数 Needle の失敗が出れば本体では保留。Draft 限定の18とは分離する。

<a id="p22"></a>

### 22 Q・Gate・K・V の一括実行は分割を残して比較する

[swik の判定](https://github.com/SKY138m/swik/blob/b768657dfb543746d144a55d386065e03414b606/src/glimmer_gpu.rs#L1805-L1814) では `2×ceil(4096/128)+2×ceil(256/128)=68` で64以上を満たす。さらに4重みがすべて interleaved である必要がある。現行は量子化型により Q/Gate の対処理と K/V の Split-K=4 を使い分け、TreeNorm が部分和を回収する。

最初は Verify16、Q/Gate=18/18、K/V が既存のペア対象に限定。Q/Gate の `2×64` CTA と K/V の `16×2×4` CTA を論理区間に分け、実際の block サイズ、LDS、入力 scale が共存可能かを先に確認する。Q/Gate は128スレッド・動的 LDS 16 KiB、K/V は32スレッド・動的 LDS なし。単純に128スレッドに揃えると遊休 lane と VGPR が増える。現在も投影間に一律の待機はないので、減らせる起動はこの例で1層1回。4部分和の書込先、加算順、K/V の向き、TreeNorm の入力を照合する。分割を外す判断は別の品質実験。

<a id="speculation"></a>

## 投機生成と提案の品質

[Draft の実行](../../engine/src/kfd_native/kfd_df2_speculative.hpp) · [候補選択と履歴投影](../../engine/src/kfd_native/kfd_df2_wave_bc.hpp) · [Tree16 の採択](../../engine/src/glimmer/glimmer_dflash2_zero_entropy_tree.hpp) · [生成ループ](../../engine/src/kfd_native/strata_glimmer_kfd.cpp)

比較は同じ接頭辞・同じ木を固定した診断と、各方式に自由生成させる本試験を分ける。1ラウンドで仮に a 個確定し、Draft、Verify、commit、ホスト処理と未隠蔽の待ちを含む経過時間を t とする。比較は **Σa / Σt**。各ラウンドの速度の単純平均を使わない。並行する ACE 時間も重ねて加算しない。

<a id="p19"></a>

### 19 通常生成に戻す判断を先に較正する

[hipfire](https://github.com/warpfront/hipfire/blob/c1061ff001f24d0fd42f575525bee5adc14256c9/crates/hipfire-generate/src/dense.rs#L3928-L3955) は最初の有効窓後の AR をウォームアップにし、以降4窓ごとに測る。悪化1.05、改善0.98、悪化2回という上流定数は比較用。まず同じモデル・同じ k・同じ KV・同じ接頭辞で AR と固定 Tree16 を別々に実行し、文脈長ごとの `ms/token` を得る。AR は `--dflash2 off` で常駐量や自動 k が変わるため、そのままオンライン判定の教師にしない。

次の比較は Draft 常駐のまま `run_step` と `commit_ctx1` を通す AR。未完了 ACE を待ち、同一の強制トークンから再開可能かを調べる。4窓のうち EOS・上限打切り・強制出力・CopyOnly を通常窓と混ぜない。測定窓も含めてユーザーが受け取る速度を報告。短い要求で試行だけが増える場合、要求内切替を見送る。

<a id="p04"></a>

### 04 8行検証で省ける仕事を木から再生する

[上流の打切り処理](https://github.com/ushotmireal/muse-glimmer-rdna3/blob/eccf63f7e169ee141e46102b9c9cd04de5737e33/patches/02-adaptive-rdna3.patch#L9-L37) は線形の幅に依存。Tree16 は親より先に子を選べない。提案時点のスコアだけで親が選択済みの子を順に追加し、根込み8行を構成する。同点は元の行順。親番号・祖先ビット・位置・採択後の元行への写像を残す。検証の正解を見てから8行を選ぶと採択率が過大になる。

幅16が勝つ境界は `a16/a8 > t16/t8`。例として a8=5、t8=40 ms、t16=46 ms なら a16 は平均5.75を超える必要がある。8行目で完走した事例は次の失敗を意味しない。`ib8_pre/post` は現在空、Tree も分岐で除外される。WMMA が16行に丸める演算、LM-Head、Draft の固定15候補を分け、実際に省ける時間がなければ幅選択を作らない。

<a id="p08"></a>

### 08 GPU で経路を求めても確定権限は分ける

[上流の greedy](https://github.com/satellitedown/mengine/blob/92e9e1fb94502730114c658696eb7b205941191c/src/kernels/head/speculative_round.cu#L131-L147) は線形の先頭一致。Strata では根から `argmax[cur]` に一致する最小番号の子を探す。例として根0→子2→孫5で失敗した場合、保存する KV はノード `[0,2,5]`、出力は `[argmax[0],argmax[2],argmax[5]]`。末尾の bonus は次の anchor で、この時点の KV にない。先頭2出力で停止する場合は両列とも長さ2に切る。

初回は既存 CPU 判定を維持し、GPU 結果を同じ木で照合する。16個の argmax は64 B。ノード・ID・長さを全件 GTT に戻せば転送はむしろ増える。狙いは経路を VRAM に残して commit への待ちを減らすこと。`reasoning_guard`、停止 ID、残りトークン、`prepare_store(pos+acc)` による退避、ACE 完了を経るまでは公開しない。タイムアウト、古い世代、同一トークンの兄弟、全採用を試す。ホスト待ちが減らなければ追加 dispatch を採らない。

<a id="p07"></a>

### 07 Draft の1 bit 選別は既存49,152語と比べる

[glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/cuda/dflash/screen_head.cu#L5-L19) は符号行列と活性の複数ビット面を使う。RX に同じ bmma 実行時間は仮定しない。Glimmer 本体の `head_screen` は Verify 側の別物。Draft は15行分を `df2_q6k_sliced_kernel` → 64分割の Top16 → selector に渡す。

| 比較する範囲 | 1 bit の符号本体 | Q6_K 行の本体 |
|---|---:|---:|
| 全202,048語 | 160.32 MiB | 1,052.08 MiB |
| 既定49,152語 | 39.00 MiB | 255.94 MiB |

1行 `6656/8=832 B` と `26×210=5460 B`。全語彙を符号で走査すると、既定の Q6_K 読み出しより小さく保つには追加で読む Q6_K は最大18,363語、16行タイルなら1,147タイル（18,352語）まで。実際には補正、候補和集合の16行への丸め、再評価の重複、Top16 の費用がある。49,152語だけの符号表は要求ごとの詰替え費用も数える。候補数を変えて15行の Top1/Top16 再現率、枝別採択、確定速度を比較。03 と併用すると上位タイルが毎ラウンド変わり得るので固定追補の保証から外れる。

<a id="p17"></a>

### 17 非因果 GQA4 の履歴部分だけ WMMA 化する

[上流のマスク](https://github.com/shisa-ai/hipEngine/blob/2fe6083e46e15e35dd7bad8aa762085c16ebe272/hipengine/kernels/hip_gfx1100/attention/muse_glimmer_draft_attention.hip#L120-L138) と [現行 df2_bidir_attn_gqa4_kernel](../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip) で下端を比較する。現行は16行とも履歴 `[max(0,ctx_len−2048),ctx_len)` と **ブロック全16行** が見える。上流の行別の窓を流用すると末尾行が参照する履歴が変わる。まず履歴への16行×16キーだけを WMMA にし、現在のブロックの K/V は既存の FP32 順序を維持する。

1 KV ヘッドの16キーを半精度 K/V で置くと8 KiB。処理単位を1 Q ヘッド×16行にすると32 CTA、4ヘッドもまとめると8 CTA。後者の並列性低下を先に見る。履歴長0、511/512、2,048/2,049、複数周回で各行の最初と最後の参照位置を比較。Draft 単体が速くても `a新/a旧 ≤ t新/t旧` なら不採用。

<a id="p18"></a>

### 18 遠方ページのために捨てた履歴をどう持つか

[HiDraft](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/src/dflash/hidraft.rs#L143-L170) はページ順位をホストで確定し、前回と同じ遠方集合なら再転送を省く。23×64+512=1,984行は現在の2,048行窓に入る。ただし `first_prefill_offset` は期限切れの投影を省くので、窓に入ることと遠方の元データが残っていることは別問題。

- 5層の投影後の K/V は1行20 KiB、64行1.25 MiB、遠方23組で28.75 MiB。毎回全入替なら仮の20 GB/sで転送だけで1.51 ms。全長65,536行の保持は1.25 GiB。
- 5本の投影前 tap は1行66,560 B、全長65,536行で4.0625 GiB。毎回の再投影と合わせて比較する。保存とスコア計算を含めた新規 TTFT を必ず加える。

まず同じ1,984行で直近のみ、固定間隔、順位選択を比較。位置は絶対位置を保持し、重複と近傍の二重算入を除く。過去の未採択枝を混ぜない。検索・長い編集で採択数が伸びない場合は追加の常駐を認めない。

<a id="p25"></a>

### 25 SoloSpec はアダプターとモデルの対応が先

[提案行のマスク](https://github.com/BloedeBleidd/muse-glimmer-cuda/blob/02a06cfb9ed0b908f7db39203797e02229da4b23/src/engine/solospec.cpp#L444-L463) と [LoRA の適用](https://github.com/BloedeBleidd/muse-glimmer-cuda/blob/02a06cfb9ed0b908f7db39203797e02229da4b23/src/engine/model.cpp#L519-L531) を分けて見る。対象 GGUF と同じ基盤重み、語彙、層番号、LoRA の対象行列・rank・scale、学習した提案位置の対応を確認できるまで実行候補にしない。互換の学習済み資産は今回未確認。既存 `--lora` は KFD で警告して無視される。

VRAM 差は Draft 専用領域の解放分からアダプター `Σ rank×(入力幅+出力幅)×要素バイト`、増えた行の scratch と提案 KV を引く。共有の embedding・出力行列は解放できない。提案行をすべて変えても検証行の logits が一致し、提案行が commit されないことが前提。DFlash-2 と同じ総時間・メモリ・品質で勝てない場合は見送る。

<a id="p27"></a>

### 27 JSON Lines の書式提案を既存のコピー機能と比べる

[上流抜粋](https://github.com/bennyboy0409/glimmer-lab/blob/1a27be58cf8c0175b88257399f702979b5e71c23/results/layout/layout_excerpt.cpp#L43-L67) は文字列から繰り返しの型を探す。初回は引用符・改行を正しくエスケープでき、各列の対応が一意な表に限定。例は列「都市」「気温」の先頭行からキー順と空白を得て、次行の値だけを差し替える場合。値の重複、空欄、型変更、結合文字、途中打切り、曖昧な列は提案を止める。

先頭行を含めて再トークン化し、確定済み ID 列を完全な先頭として持つ場合だけ次の最大15 ID を渡す。BPE の境界が変わったら破棄。既存 `CopyOnly/HybridMerge` と同じ提案枠を使い、ターゲットの照合前に出力しない。無効・既存コピー・書式提案の3条件で、検証済み行/秒、JSON 構文、値と行数、通常文での誤発火を確認する。

<a id="compute"></a>

## FFN、語彙、混成2枚の転送

[現行の分割計画と GTT](../../engine/src/kfd_native/kfd_hetero_2gpu.hpp) · [CUDA の実行と回収](../../engine/src/kfd_native/cuda_ffn_sm86.cu) · [既存 A/B の手順](../KFD_2GPU_RELAY.md)

`I=19968=78×256`、RTX 側 k 組、RX 側 78−k 組。転送する残差の幅 H=6656 は k に依存しない。自動 k のままでは VRAM 削減と演算速度が混ざる。まず VRAM 内で動く同じ k、同じ head_screen・CUDA Graph 状態で比較し、次に自動選択を含む通常利用を比べる。各層の合計は概ね `max(RX側FFN,入力転送+RTX側FFN+帰路)+合算`。パイプラインがある場合は重ならない区間を時系列で測る。

<a id="p21"></a>

### 21 帰路の Q8 を最初に試す条件

[Silex の量子化](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_kernels.cuh#L3389-L3403) は16要素の絶対値最大から `inv=127/amax` で整数化し、復元 scale は `FP16(amax/127)`。Strata は RTX の部分和だけが転送対象。RX の部分和まで丸める必要はない。まず現行 FP16 の結果を入力にして転送誤差を分離。その後に FP32 出力からの直接パックを別比較する。

| 全52層の場合 | 現行の入力 | 現行の FP16 帰路 | 候補の Q8 帰路 | 削減分 |
|---|---:|---:|---:|---:|
| Verify16 | 5.94 MiB | 10.56 MiB | 5.94 MiB | 4.62 MiB |
| PF512 | 190.125 MiB | 338 MiB | 190.125 MiB | 147.875 MiB |

非終端の KV 保存だけのタイルは51層。M=1 と非 WMMA の短い入力は現在 FP32 帰路なのでこの表から除く。Verify16 で減る4,845,568 B は仮の3.5 GB/sで1.38 ms、1層約26.6 µs。実際の余裕は帰路のうち RX が待った分まで。隠れた帰路は短縮に足さない。

[現行の replay 条件](../../engine/src/kfd_native/cuda_ffn_relay.hpp) の out_f16 真偽だけでは3形式を区別できない。GTT の値と scale、転送長、CUDA Graph の固定ポインタ、RX 側の復元・加算を同一形式で選ぶ。全ゼロ、極小 scale のゼロ丸め、外れ値、±127、非有限値、末尾チャンク、直接実行と Graph を含める。全層の累積誤差、両方向コピー、CPU の memcpy と待ちまで含めて採否を決める。

<a id="p05"></a>

### 05 既存の CUDA 内パイプラインを越えて重ねる部分

[Silex](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_engine.cu#L1267-L1287) は因果順に半分ずつ進め、Global Attention は1回に保つ。現行の `max_batch=64` では PF512 は既に8チャンクで H2D/compute/D2H を重ねる。`out_ready[l]` は層全体の終了時だけ立つ。新しい機会は先頭側の結果が揃ってから最後の回収までの間に RX が進める区間。

最小比較は PF512 を前後256行に分け、第4チャンクまでの GTT 書戻し時刻（ゼロ始まり ci=3 の結果は ci=5 の `copy_out` で公開可能）を記録するだけ。先頭の post-norm と次の SWA 投影に使える時間が短ければ止める。進める場合は層・半分・世代で完了を区別し、`l&1` の GTT スロットは両半分の読了前に再利用しない。前半の KV を後半から参照できること、次の Global 層の前に合流すること、最終タイルの最後の有効行・tap が同じことを検査。分割による RX の PF512→256 の損失を引く。21 とはまず個別に比較。

<a id="p06"></a>

### 06 入力埋め込みを RAM に移す損益

[上流](https://github.com/hibobmaster/glimmer-hip/blob/b546da84e72187d105a31ed49755c5b3824d7ea4/src/glimmer_model.cpp#L698-L714) は BF16 行をホスト側で作る。RX ではまず GGUF の量子化行をそのまま使い GPU 復号を保つ案を比較する。V=202048 で IQ3_S は1行2,860 B、全体551.09 MiB、Q4_K は3,744 B、721.42 MiB。Verify16 で16個すべて異なる場合は45,760 / 59,904 B。PF512 の Q4_K なら最大1,916,928 B。表の削減分から固定行と作業バッファを引く。

問題は ID が分かる時点。Prefill は入力時にまとめられるが、Draft は anchor と固定 mask、検証木の候補は直前の GPU 出力で変わる。mask は常駐、重複 ID はまとめ、元の ID と小表の行番号を分ける。target は embedding norm 有り、Draft は無し。GPU から ID を取り戻す新たな待ちを要するなら、読み取り専用の GPU 可視 RAM と常駐版を先に比較。単体で収まるときは常駐を維持。混成で k が実際に減るか、同じ品質でより長い履歴が入る場合だけ優先。

<a id="p03"></a>

### 03 語彙分割の追補を再利用する条件

[museglimmer-hip の境界](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/include/museglimmer/config.hpp#L69-L75) は126,976語で、[各 GPU の結果](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/engine.cpp#L861-L870) に分割オフセットを反映する。Strata の [設計 C](../superpowers/specs/2026-12-28-glimmer-engine-ports-design.md) では141,440語で切る。RTX 部分315.59 MiB から最大追補85.31 MiBを引いた RX の解放上限は230.28 MiB。1組151.6 MiB の例なら約1.52組分。必要量の端数と `k_speed=20` の下限により実減少は0、1、2のいずれもあり得る。追補を二重に取れば上限はさらに85.31 MiB減る。

[候補表](../../engine/src/kfd_native/kfd_df2_wave_bc.hpp) は先頭 BOS を飛ばし、固定2,048タイルの後に末尾優先の最大1,024タイルを選び、最終的に元 ID 順に並べる。次要求で集合が同じでも物理順が変わる場合に備え、追補は元タイル ID と重み世代で照合。例は `[8840,12627]→[12627]→[]`。2番目では既存の物理枠を再使用し、最後は恒等表。`d_tiles` を現在は Q6_K 読出しと Top16 merge の双方に使うため、物理表だけを書き換えると ID が壊れる。

Verify16 では208 KiB の H2D と128 B の結果のほか、追補の構築費がある。1要求の追加準備時間を C、1ラウンドの純短縮を d とすると `d>0` かつ `rounds>C/d` が必要。全重みを残した診断で境界・同点・NaN と全 logits を先に確認。短い会話と高 ID の多い日本語を別集計する。07 の動的候補と同時導入しない。

<a id="p12"></a>

### 12 Gate/Up と Down の常駐処理に必要な進行保証

[ZINC](https://github.com/zolotukhin/zinc/blob/470b2ec48ca500a51db98d49846594c9031f89b2/src/shaders/cuda/glimmer.cu#L610-L635) の78組を26ずつ消費する方式は単体では整合する。k=22 では RX は56組なので3区間に分けると例として18/19/19。26固定では最終区間が欠ける。まず RX 単体、M=16、同じ量子化型の層で Gate/Up の完了分布と Down の開始余地を調べる。FP16 中間の書込みと再読は1層あたり `2×16×19968×2=1,277,952 B`。上流も中間を介すため、全量が消えるとは仮定しない。

Down が未実行の生産者を待って全 CU を占有しないよう、準備済みの仕事のみを取得し、進めない場合は生産に戻れる順序を要する。完了フラグはデータ公開後、層と世代ごとに分離。スケジュール順に依存する待機案は採らない。部分和を区間順に保持する費用、量子化単位32と256の境界、k=0/20/22/29 の全出力列被覆を調べる。

<a id="p16"></a>

### 16 次の重みの先読みで何を追い出すか

[ZINC の制御](https://github.com/zolotukhin/zinc/blob/470b2ec48ca500a51db98d49846594c9031f89b2/src/shaders/cuda/glimmer.cu#L92-L110) は先行ブロック数、ページ、間隔を指定する。gfx1101 で同じ命令・発行順・進行保証は未確認。12の常駐化と切り離し、現行バリアを維持したまま、次の重みが確定している無通信区間だけを見る。重みを読んでいない時間と、次の使用まで残る時間を別に測る。

例は4 KiB 単位の0/64/256ページ、0/256 KiB/1 MiB。読み捨てが最適化で消えないか ISA で確認。現行の MALL グルーピングのまま、対象層と直前層の合計、キャッシュミス、追加読出しを比較。先行処理が帯域律速、余地がない、命令の有効性が確認できない場合は終了。GPU-MCU や無期限のスピンは前提にしない。

<a id="p14"></a>

### 14 RTX の常駐 GEMM が合う形状を洗い出す

[上流](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/cuda/gemm/dispatch.cu#L204-L211) の M=16 向け条件は `m_pad/8=2`、出力行が256の倍数かつ **8,704超**。`rows` の解釈で判定が変わる。Strata の Gate 片側なら `256k` で k≥35、Gate+Up を連結した論理行数なら `512k` で k≥18、Down の H=6,656 は範囲外。現行の融合版は1 CTA で両側を計算し、grid は片側幅。連結しただけで上流の効率を見込まない。

初回は Q4_K ペアのみ。再配置を維持し、常駐数と二段読み込みだけを変え、M=16、k=20/22/24 と容量が許す k≥35 で比較する。Q4TC の符号・スケールを流用しない。既存 CUDA Graph と直接実行の両方で spill、末尾、FP16 の丸め、層全体と Verify の時間を比較。M=1 の専用 GEMV は除外。

<a id="p15"></a>

### 15 末尾の負荷分散は分割 K の費用込みで決める

[Marlin](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu#L207-L214) は列をまたぐストライプで均す。現行 M=16 の Gate/Up は `8k` CTA、Down は208 CTA。28 SM で同時1 CTA/SM の簡易モデルを使うと次の差がある。

| k | Gate/Up CTA | 最後の組の CTA | 全組の充填率 |
|---:|---:|---:|---:|
| 20 | 160 | 20 | 95.2% |
| 22 | 176 | 8 | 89.8% |
| 24 | 192 | 24 | 98.0% |
| 29 | 232 | 8 | 92.1% |

実際の常駐数はレジスタ・共有メモリ・他の処理に依存する。k=22 と24の差を、同じ k で再配分あり・なしに分けて比較する。まず出力タイル単位の割当、次に境界列だけ K を256単位で分ける。後者では Gate と Up の両方の全和を得てから SiLU、Down は決めた順で部分和を結合。ロック待ち・一時領域・追加丸めを含める。14で既に末尾が隠れた場合は打ち切る。

<a id="p23"></a>

### 23 本体の20対12分割は KV ヘッド境界に注意する

[上流の分割](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/include/museglimmer/config.hpp#L66-L81) の通り Q0..19 と Q20..31 を担当すると、`kvh=qh>>4` より RX は両ヘッド、RTX は KV1 のみを必要とする。RTX ローカルの qh から直接シフトすると KV0 を誤読する。O 投影の入力列は2,560/1,536でどちらも256整列。各 GPU で出力全 H の部分和を作り、足してから残差・正規化を1回行う。

全 KV 複製を基準とし、必要な KV1 だけを複製する案を別比較。P=38,401 の線形 FP16 Global は全13層で487.51 MiB、片側のみなら243.76 MiB。予約長262,144なら3,328/1,664 MiB。SWA、重み、Tree の仮置きと同期は別。両側の commit・巻き戻し・再利用を統一しない限り02を使えない。仮に毎層 INT8+scale 入力と FP16 出力をもう1往復すれば Verify16 に16.50 MiB追加。各 GPU の入力精度が違う場合も別の品質試験が必要。

<a id="p24"></a>

### 24 Draft を分ける案と全移動の比較

[Draft の5対3分割](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/dflash2.cpp#L118-L126) では Q=20/12 が GQA4 の境界に一致する。[層ループ](https://github.com/kisentech/museglimmer-hip/blob/412891bf1a35132f15aab8334a2c5baeb4050e3f/src/engine.cpp#L1114-L1130) は5層で Attention と FFN の計10回の合算。M=16、FP16、幅6,656なら片方向1回208 KiB。各合算で両方向に1回ずつ同量を動かすモデルなら合計4.0625 MiB。初期入力、出力、tap、制御待ちは別。

対照は RX 単体 Draft、[RTX 全移動](RX7800XT_HETERO_2GPU_28GB_ARCHITECTURE_DESIGN_2026_12_27.md)、5対3。全移動で5本の FP16 tap を16行送れば1.015625 MiB。採択後に必要行だけ送ると `a×66560 B` だが、現行の最終 tap 後の先行投影を失う。共有の出力行列と埋め込みの所在、RTX FFN との競合、10段の同期、両側の採択経路を含めて判断する。既存の Draft 単体時間だけを節約可能額にしない。

<a id="serving"></a>

## 会話、複数要求、起動

[サーバー](../../engine/src/kfd_native/kfd_http_server.hpp) · [再利用判定](../../engine/src/kfd_native/kfd_serve_prefix.hpp) · [退避の計画](../../engine/src/kfd_native/kfd_chat_park.hpp) · [入力の構築](../../engine/src/glimmer/glimmer_chat_prompt.hpp)

同じ1枠を取り合う02・09・35は、新しい要求の先頭一致だけで選ばない。「今のままで再利用できる行数」と「復元によって余分に再利用できる行数」を区別する。復元で省ける再計算時間から保存・復元・追加の投影とタイル分断の時間を差し引く。現在の1枠を失う損失も記録する。予測に未来の入力を使わない。

<a id="p02"></a>

### 02 混成2枚の会話退避に入る長さ

[Valinor の容量判定](https://github.com/chaples55/valinor-llm/blob/0e805f569ed6710ea262a0965511c02abe82c3d6/tools/server/server-context.cpp#L359-L386) は本体と Draft の両方を数える。Strata で現用が target SWA 2,560、Draft 2,304行なら物理リングは142.5 MiB。Global の1行は13 KiB。FP16 限定の退避に必要な量は次の通り。実際には確保した容量と `draft_kv.size` を使う。

| 保存する ID 数 | Global | 合計 | 1,024 MiB 枠 |
|---:|---:|---:|---|
| 32,768 | 416 MiB | 558.5 MiB | 入る |
| 65,536 | 832 MiB | 974.5 MiB | 入る |
| 131,072 | 1,664 MiB | 1,806.5 MiB | 入らない |

この仮定での上限は69,435行。`STRATA_KFD_CHAT_CACHE_MIB` が未設定なら枠は0で無効。保存枠以外の VRAM とモデル側の最大長も別に確認。現行では `keep_swa && !hetero_on` が必須で、GPU2 分の同期が未検証。保存開始前に FFN worker 完了、ACE 完了、CQ release、前回 SDMA 完了を確認する。保存が成功してから所有者を更新。A→B→A の全時間と A→B→C の無駄な転送を比較し、容量不足は現用データを書き換える前に見送る。23・24で KV 所有者が増えた構成は対象外。

<a id="p09"></a>

### 09 ターン境界の復帰は物理リングが足りない場合に使う

[Silex の分割位置](https://github.com/rafaelkupper/silex/blob/6a742716e920aef624cec8bdf4404a3396a38b87/src/glimmer/glimmer_engine.cu#L2037-L2062) を参考に、直前質問の手前だけを保存候補にする。同じ会話でも `LiveSwaReuse` が持つ最古位置で再開できれば SDMA は不要。例として保存済みの末尾10,000、物理容量2,560、window=2,048、パディングなしなら最古7,440。再使用長9,488ならちょうど足り、9,487なら不足。物理書込みが10,064まであれば境界は9,552にずれる。Draft も新しい質問末尾から必要な窓を個別に検査する。

現状はすべての会話を切り替える02とは別に、長い回答の再生成、ユーザーの1文字編集、途中の分岐、同文の再送を比較する。`reuse≤新入力長−1` を維持し、古い回答の最終 logits を流用しない。圧縮済みブロック数の巻戻しは対象外。07 の候補表とコピー履歴を復元後の ID から作り直す。

<a id="p35"></a>

### 35 Global を複製しない保存で必要な所有権

[Enigma の保護する境界](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/system-checkpoint.patch#L38-L57) を1件に限定する。P=32,768 の例で02の558.5 MiBに対してリングのみ142.5 MiB。1往復で832 MiBのコピーを避けられるのは、Global の先頭 P 行を復帰時まで保持できた場合に限る。次の質問で先頭が変わる場合は02が有利になり得る。

| 操作 | 保存状態の扱い |
|---|---|
| 保存前 | 完全な system の EOT 直後までの ID と利用者の共有範囲を照合。P で区間を切り、最後の Draft 窓の投影を省かない |
| 先頭不変の追記・質問差替え | P 以降だけを書き換える。保存した両リングに対応する物理書込み末尾も保持 |
| P 未満への書込み・他会話の復元・枠の再利用 | 最初の DMA 発行より前に保存状態を失効。コピー途中の失敗後は復活させない |
| P が同じで先頭 ID が異なる、利用者不明 | 再使用なし。ハッシュだけで同一視しない |
| 中止・再試行 | 先頭の世代と両リングのコピー完了が証明できる場合だけ復元。途中の target を公開しない |

現用の `cache_generation` と保存枠の所有者と Global 先頭の世代は別々に照合。02と共有する枠の旧所有者を失効させる前に、その転送の完了を待つ。初回の保存に120 ms追加、再利用ごとに50 ms節約という仮例では3回目の再使用から純益。実際の頻度で集計する。

<a id="p34"></a>

### 34 切断、遅い読み手、停止文字列を区別する

[Enigma の中止通知](https://github.com/jarojarojaro-jaro/enigma-labz/blob/6ec17a6ce06113b9d232eb6faa3568859c1ff182/muse-glimmer-1.5-30b/citri/disconnect.patch#L21-L43) は独立した keepalive を利用する。[前案](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#cancel) のタイル境界からの通知は軽量だが、現行 `handle_client` は送信 timeout を30秒に設定する。周期5秒の空 delta を呼んでも、読み手の停止で送信が詰まれば後続要求は長く待つ。タイル残時間、通知間隔、送信待ち、状態破棄、次要求の TTFT を個別に測る。

まず空コメントが既存送信の途中に挟まらない単一書き手を維持する。切断が確定したら次のタイルを投入しない。一時的な送信不可は切断と区別し、送信途中のコメントを重ねない。送信側半閉じでも受信中の利用者を落とさない。通常の stop matcher が返す false を切断扱いにしない。RST、無読取り、正常な長文、stop、明示的中止、GPU timeout の6条件で次要求の出力 ID とキャッシュ状態を比較。切断後に送れた一度のコメントを生存保証にしない。

<a id="p11"></a>

### 11 複数の短い入力を詰める前に需要を確認する

[glimmer-forge の区間と端数](https://github.com/ApatheticMioz/glimmer-forge/blob/1efd29d70bcc87cb4fb6c8398d4a129836e57815/src/scheduler/prefill_pack.rs#L64-L106) は複数の同時要求が前提。現在の `serve_one` は1接続を処理してから次に進み、バッチも要求を順番に処理する。待ち行列が常時空なら保留。初回は同時到着済みの独立した JSONL、同じモデル、Draft なし、FP16 に限り、待ち時間を増やして次の利用者を集めない。

例として長さ33と47では、先頭32ずつを64行にまとめても残りは1と15。個別の履歴、位置、マスク、物理 KV、最終有効行、出力 ID が必要。`build_wmma_prefill` は全体の最終行しか射影しないため、要求ごとの最終 logits と端数の費用を足す。A の内容だけ変えて B の全出力が同じことを確認。総 tok/s が上がっても先着要求の p95 TTFT が悪化する用途は分ける。

<a id="p26"></a>

### 26 読み込みと最初の長文処理を重ねる

[上流の初期ロード](https://github.com/ping98k/glimmer-turbo-coldstart/blob/00077714bce269d4567e2e4fa1e6542360e87af3/src/llama-model.cpp#L2244-L2257) と [層ごとの待機](https://github.com/ping98k/glimmer-turbo-coldstart/blob/00077714bce269d4567e2e4fa1e6542360e87af3/src/llama-context.cpp#L3548-L3594) に対し、現行は全層転送、REPACK16、KV 準備、静的 IB 構築を経て初めて実行可能。最初に起動時刻、各層の転送・再配置終了、KV と引数確定、要求到着、先頭の非空出力を時系列で記録する。サーバー準備後にしか入力を受けない経路には重ねる入力がない。まず起動時にプロンプトが既知の単発で評価する。

層順に全入力を進めると、層間に FP32 hidden だけでも `P×6656×4` B、P=8,192 で208 MiB、38,401 で約975 MiB。既存のタイル単位の scratch 前提を超える。初回は先頭512行分だけ先行し、層間 hidden は13 MiB。転送中の重みと再配置後の重みを区別し、再配置完了、KV 有効、引数固定のすべてを満たした層だけ開始。共有する SDMA、scratch、5本の tap、失敗時の drain を計上する。OS ページキャッシュの温冷、モデル切替と常駐再利用を分け、起動から初回応答までの改善が無ければ終了。

<a id="gates"></a>

## 実験の組み合わせと判定

### 同時に変更すると原因が分からなくなるもの

| 対象 | 比較の順序 | 次段へ進めない条件 |
|---|---|---|
| 01・29・30・31 | 同じ圧縮経路で現行、01のみ、29のみ、両方。次に30か31を1件ずつ | 01で算術が変化、29で先行上書き、または両案で同じ LDS を同時に使用 |
| 32・33 | S=1 の一段と二段、同じ二段の S=2/4 | 空区間や回転基底の混入、和順序が原因の品質低下 |
| 03・06・07 | 出力・入力・Draft 候補を別々に比較し、それぞれ固定 k → 自動 k | 03の追補範囲に07の候補が入る証明がない、または06で毎ラウンド ID のホスト待ちが追加 |
| 04・08・19・27 | まず固定の木と採択ログ、次に候補生成か検証側の片方だけを変更 | どの枝が採択されたか、時間短縮と採択増のどちらが原因かを区別できない |
| 05・14・15・21 | 現行の CUDA Graph を維持し、計算・帰路・前半公開のいずれか1つを変更 | 形式の違う Graph を再生、世代の違う結果を消費、出力未完了のまま解放 |
| 02・09・34・35 | まず中止時に全破棄、次に1種類だけを保存、最後に1枠の選択を比較 | 保存完了前に参照、先頭上書き後に古い ID を再使用、機密の異なる要求の共有 |

2案の単独短縮を加算しない。例えば入力処理時間を `T00,T10,T01,T11` としたとき、`T11−T10−T01+T00` が正なら両案の同時適用は単純加算より遅い。最も速い単独案と比べても改善するかを確認する。

### 再現するための記録

1. [実行経路確認用コマンド](../superpowers/specs/2026-12-28-glimmer-kv-and-serving-ports-design.md#measure) を最初に使う。同一入力で生成上限を変える試験は経路の識別専用。通常の速度比較では上限を固定する。[単体の実機手順](../KFD_RX7800XT.md)、[混成の実機手順](../KFD_2GPU_RELAY.md) を使い、実際の `compressed`、codec、タイル数、k、head_screen、Graph の使用有無を記録する。
2. 変更前後の SHA、GGUF・HSACO・入力 ID のハッシュ、全引数、ドライバ、表示接続、クロックと電力、実入力長と予約長、モデル常駐状態を揃える。新規入力、同一指示の別質問、編集復帰、切断、日本語・コード・表変換、長文検索を別集計する。各ケースを A/B/B/A で反復し、回数・中央値・ばらつきと失敗を残す。TTFT は最初の非空本文、生成は実際に確定した ID を数える。
3. 同一計算の配置変更は中間出力・採択経路・ID の差を先に調べる。丸めや対象を変える実験は全 logits、最大 KL と発生位置、実用課題の正答率を別記。圧縮は同じ codec の対照と非圧縮の品質基準の両方を使う。フル語彙を評価できない経路で KL を0と記録しない。
4. [実験規約](../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) に従い、KLD ≤0.006、Needle 3/3、安定性、意図しない SSD 退避と OS swap 0 B、表示時15,360 MiB／ヘッドレス15,872 MiBを確認。gfx1101 の新カーネルは Wave32・scratch 0 B・LDS ≤32 KiB。個別の演算が速くても、本来の作業の改善がばらつきを超えなければ保留。後続の実測先は `docs/bench-results/glimmer-ports-<日付>/<ID>/`。

### 今回確認した範囲

基準版の C++23 ヘッダーを使い、`layer_scratch_layout` と `fp16_activation_bytes` の64/128行・融合可否、`prepare_draft_tiles` の上位タイル数0〜1,024と連続する3要求、Tree の0→2→5の採択、`ChatParkPlan` の容量5例、`LiveSwaReuse` の602例を CPU で確認した。再現する場合は09の保存末尾10,000、物理末尾10,000/10,064、Draft なしで先頭一致長9,400〜9,700を各1回とする。上位タイル試験は BOS の後ろに `202047−16i` を順に加える。

ここで確認したのは現行の関数と設計の前提。提案したカーネル、実機の速度、品質、同期の安全性は未検証。
