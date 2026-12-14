# Swift | SixRail / Braid8 再設計

Linux RX 7800 XT / 9700X / 32 GB、native strata の IQ3_XXS・q4_lite、PLE Q8_0 direct、95,324 語の既存 draft、greedy spec 3 固定。推論本体・モデル無変更。Dot クラウドでの参照検査、実機での時間は未測定。

旧設計の参照は [c34508c](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research)。実行経路は [628b6af](https://github.com/pengin0503/strata-RX7800XT/tree/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda) で再照合。rdna_gr.cu、iq_kernels_lds_fused.cuh、iq_kernels_split.cuh、iq_kernels_rowdot.cuh は両時点で同一。iq_kernels.cu で EXP_MODE_DEC、EXP8_DYN_LDS_NT 等の環境値の static キャッシュが外れた。実行ごとに実 dispatch を記録し、カーネルが選ばれない場合の寄与はゼロとする。

## 先に訂正する点：モデル名は実際の型でも実行時間比でもない

**公開版の GU (gate/up) で IQ3_XXS は 40 層中 3 層だけ。IQ3_S は 18 層。** [Swift GGUF の固定 revision](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) の第 1 shard の先頭 11,006,688 B を解析した。0 始まりの trunk のみ。全層の gate/up 各 [2048,512,256] と down [512,2048,256] を検査した。down の型や draft 層を GU の母数に足さない。

|GU type|層|件数|
|---|---|---:|
|18 / IQ3_XXS|13, 34, 37|3|
|21 / IQ3_S|7, 15, 16, 19, 20, 21, 23, 24, 25, 27, 29, 30, 31, 32, 35, 36, 38, 39|18|
|16 / 17 / 22 / 29|内訳は [swift_header.json](swift_header.json)|5 / 4 / 9 / 1|

[通常の pack](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/terminal/tools/iq_pack.py#L633-L656) では `native_experts.txt` の gu_type/d_type に元テンソルの type_id を記録する。実機ではまず同表と資産の digest を固定し、`kExpert` の gu_form=1・GU type・層別の実呼出、sub16、SWAR、cn、residency を確認する。**3/40、18/40 は公開版の層数比であって、手元の型・発火率・時間比ではない**。旧 [Braid8](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research/braid8_2026_12_14) の一様合成サンプル −12.015% は実重みの測定ではなく、80 MiB も全 40 層×256 枠を仮定した場合だけ。旧 [SixRail](https://github.com/pengin0503/strata-RX7800XT/tree/c34508cde367318239bac4f26ffb8aaa53c35860/docs/research/six_rail_2026_12_14) の 84 VGPR は演算断片の番号上限で、実効 occupancy でも全カーネル資源でもない。以下は旧案を書き換えず、この二点を補正する v2 の追加設計。

**先に試すのは SixRail の W4＋UC32。** 追加の重み表現が不要で、対照を揃えやすい。Braid8 は TG21 の辞書待ちが実機で露出した場合だけ次点。どちらも本番採用の判定は未了。

## 1. SixRail v2：waves 数を維持するのでなく、不足分を weight 先行発行で補う

### 1.1 何を変えるか

[verify_record.inl:369–391](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/core/verify_record.inl#L369-L391) → [fused_gr.cu:241–264](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/fused_gr.cu#L241-L264) → [rdna_gr.cu:736–796](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/rdna_gr.cu#L736-L796)。実際のグループが T=3、BF16 行、RDNA 経路のときだけ。spec 3 でも 2+1、persistent、Q8 コピーや s_down/s_up 経路なら除外。HC の Q8 出力有無と、重みが Q8 かどうかは別。入力の PLE Q8_0 direct は無変更。

- [現行 up](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/rdna_gr.cu#L403-L499) は 16 列・256 threads・128 CTA・1,024 waves。旧 SixRail の 16 列・128 threads・128 CTA・512 waves と別に、**32 列・256 threads・64 CTA・512 waves** を試す。1 CTA が 16 列を 2 巡する旧第 2 集 H02 と違い、同時に 32 列を受け持ち、各 lane は 2 チャネル × 3 token。H02 の Q8 局所化自体は既出。
- `q=t&3, rr=t>>2, c=rr>>5, dd=rr&31, d=32*bx+dd`。2 行は `y=(c+2*r)*2048+d, r=0,1`。各行の `8*(q+4*u)+i` を u=0..7, i=0..7 の順に読む。同じ 4 lane の還元順 XOR 1→2、q=0 の残差更新・norm・sigmoid、チャネル加算順 0,1,2,3 は変えない。R と R_out の別名参照を維持する。g は [3][4][33]、lo は [3][256]、rs は [3][4]、論理 LDS 合計 **4,704 B**。
- 最初の 12 threads は rs を生成し同期、256 threads が各 t 列について k=0..2 の lo を作る。partial は各チャネルの 2 slice を先に加算し rs と fmaf、4 チャネルは元の順のまま。inject 12 個は bx==0 だけで計算、同じ CTA だけが外部の rs/lo/inject を書く。同期後に dot。全 CTA の lo 生成は 98,304→49,152、lo に対応する partial の論理項数は 786,432→393,216。範囲外の inject の無効処理を旧コンパイラが消す可能性があるので、それを利得に含めない。weight 総量は同じ。
- g 生成後に同期、t<96 の 3 waves が token ごとに 32 列を合算して mixed を元と同じ FP32 で書く。Q8 要求時にはその値をレジスタから [wmax32、wsum32_xor、q8_1_quant、q8_1_ds](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/rdna_gr.cu#L376-L401) に渡す。各組を丸ごと 1 CTA で所有するため、2 CTA 間 counter・fence・mixed 再読が不要。旧経路との混在を 32 列内で禁止し、切替時と graph replay 時に counter=0 を確認。Q8 不使用時にこの利益を数えない。
- [down](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/rdna_gr.cu#L190-L245) は RW=2 の通常領域、17×8 CTA、256 threads。各 wave 2 行、各 lane の slice 内 `8*(lane+32*u)+i` の順を維持。末尾 rg=16 の inject CTA は既存分岐と同期を維持し、断片の対象外とする。追加の kernel launch は設けない。

### 1.2 W2 / W4 / W8 の切替

旧 4 位相の 6 FMAC＋2 抽出、入力の 2 面と raw の bank 整合は維持。変更点は **入力の面数と重みの面数を分離**すること。8 座標単位のタイル u の raw 行 r は `v[68+8*(u%W)+4*r : +3]`。冒頭に W 組の A/B を先行発行。前のタイルを使い終えてから順次補充。次タイル先頭の抽出は現タイルの j=6 の位相 2 からなので、その直前に weight の wait を置く。LDS は次の面まで用意し、現面の使用前に wait。発行順が分かる同種の load だけの区間に限り未使用の後続分を除いて待つ。外からの SMEM、他の load、barrier との混在や順序の保証が崩れたら全待ち対照に戻す。0 番タイルは依然コールドで、無条件の待ち解消は主張しない。

[rail_probe.py](rail_probe.py) は旧生成器と LLVM 19.1.7 AMDGPU backend を使い、gfx1101 向けにアドレス計算、nontemporal 相当の weight load、LDS load、明示 clobber、wait、+0 初期化、内積、検算用 store までをアセンブルし、ELF の .text を逆アセンブルした。64 列などへの拡張や演算順変更はない。**実行用 HC ではない**。引数は事前にブロック先頭へ調整された weight と準備済み LDS を仮定し、producer、DPP、残差、Q8、同期コードは未収録。手書き ASM が必要な hazard spacing をコンパイラが保証するわけではない。下の lead は最後の weight 発行からそのタイルの wait までの演算パケット数。時間ではない。

|断片|VGPR 実数 / 割当推定|VGPR 上限 waves/SIMD|VALU / VOPD|weight / LDS b128|タイル順 lead|
|---|---:|---:|---:|---:|---|
|down W2|88 / 96|16|146 / 124|8 / 24|0,30,26,26|
|down W4|104 / 120|12|146 / 124|8 / 24|0,30,62,94|
|up W2|88 / 96|16|277 / 252|16 / 48|0,30,26,26,26,26,26,26|
|up W4|104 / 120|12|277 / 252|16 / 48|0,30,62,94,90,90,90,90|
|up W8|136 / 144|10|277 / 252|16 / 48|0,30,62,94,126,158,190,222|

全断片で private segment、SGPR/VGPR spill は 0。W4 は W2 に対し 16 VGPR 増で末尾タイルの lead を 26→90 にする。W8 の末尾は 222 だが、最初の weight の発行待ち、VMEM の混雑が悪化し得る。全待ち、W2、W4、W8 を別々に測る。通常 IR の R1 up は 64 VGPR、R2 は 104 VGPR、down R2 は 101 VGPR。通常 IR は旧比較の単純化したアドレス・出力なので、断片の差をそのまま速度や有効命令の差としない。詳細は [rail_result.json](rail_result.json)。

### 1.3 実効 occupancy を誤読しない

[RX 7800 XT の構成](https://rocm.docs.amd.com/en/docs-6.3.2/reference/gpu-arch-specs.html)、[AMD の occupancy 解説](https://gpuopen.com/learn/occupancy-explained/)、[RDNA3 ISA §3.3.2.1](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf#page=26) に基づく算定。60 CU = 30 WGP = 120 SIMD32、WGP 当たり 768 KiB から 1,536 VGPR/SIMD、Wave32 は 24 刻み、上限 16 waves/SIMD。レジスタ単独の理論上限は `min(16, floor(1536/(24*ceil(V/24))))`。

|配置|総 waves|全 grid が同時常駐しても平均 waves/SIMD|均等に割った最大負荷の目安 WGP / CU mode|
|---|---:|---:|---:|
|現行 up 128×8|1,024|8.53|10 / 12|
|旧 paired 128×4|512|4.27|5 / 6|
|新 paired 64×8|512|4.27|6 / 8|
|down 136×8|1,088|9.07|10 / 12|

右端は `ceil(CTA数/30) × waves/CTA ÷ 4` と `ceil(CTA数/60) × waves/CTA ÷ 2`。WGP 配分の偏り、LDS・barrier 制限、実際の同時起動、他 stream との共存を含まない。新 up では 4.27/16 ≈ **26.7% が単独 grid の全 SIMD 平均の天井**。VGPR 単独で 16→10 になってもこの天井は変わらないが、最大負荷の WGP に 3 CTA、CU mode なら 2 CTA が載る保証はない。さらに最後の CTA の偏り、最初の小さい producer 区間、VMEM/LDS 待ちや他の kernel との競合に注意。W8 を全経路へ強制しない。down の CU mode では 120 の次の 144 刻みへ増えると 12→10 に落ちるので既存 W2 も残す。

実機の判定には全 kernel の .vgpr_count、.workgroup_processor_mode、静的＋動的 LDS、scratch、[hipOccupancyMaxActiveBlocksPerMultiprocessor](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/occupancy.html) と実際に見える CU/WGP 数、実測 active waves、VMEM/LDS wait、経過時間を別々に記録。API が返す理論 resident blocks と実測 active waves は別。最小構成は (a) stock / STREAM / FINE_UP / down RW=1,2、(b) R2 のみ UC16、(c) R2 のみ UC32＋ローカル Q8、(d) c＋SixRail W2/W4/W8、(e) down W2/W4 単独と最良 up 併用。c が最速なら手書き ISA 部を捨てる。Q8 on/off、短長を分離。

### 1.4 実重みを増やした CPU 反証

[rail_full.py](rail_full.py) は公開 blk.0.hc_attn_up の全 8,192×256 要素を Q8_0 から BF16 最近接偶数に復元し、同じ合成 FP32 lo で標準行順と UC32 の 6 本の積和を比較。各経路 6,291,456 回の Linux libm.fmaf、**partial 98,304、4 lane 合算後 24,576、mixed 6,144 個すべて CPU bit 一致**。XOR の順を変えた負例は 9,424 / 24,576 個不一致。[rail_full.json](rail_full.json)。lo、更新済み residual、norm、rs は合成、exp は NumPy。GPU の __expf、Q8 tail、同期、ID、全モデルでの bit 一致までは検証していない。旧 1,536 鎖サンプルも別途再実行した。

## 2. Braid8 v2：辞書を引く 7 通りの仮説をまたいで安全な配置を選ぶ

### 2.1 発火条件と物理レイアウト

[新しい dispatch](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/iq_kernels.cu#L551-L590) の `STRATA_EXP_LAYOUTS` 有効、em0=8、非 nibble、had_block=0、g_exp_phase≠2、幅 2,048、FFN 512、256 threads での fused GU だけ。グループ数の都合で em0=0 になる経路、別の fast path、cold streaming や非対応 pack を除外。**TG18 は [実行時フラグ](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/iq_kernels.cu#L394-L438)、TG21 はテンプレート既定値**なので、`STRATA_IQ3_SWAR_NEG` 環境変数だけで両者の条件が揃ったと思わない。SWAR_NEG=true に限定する。false では第 2 表の領域が sign mask と重なる。

[実際の CTA](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/iq_kernels_lds_fused.cuh#L262-L437) は gate と up 各 32 行を処理。[sub16](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/iq_kernels_rowdot.cuh#L469-L537) は行 2i/2i+1 を Wave32 の上下 16 lane に対応させ、各行の群番号は `lane%16 + {0,32,16,48}`。full は単一行ずつ `lane+{0,32}`。同時に 2 行の dot を計算しても辞書 load は別命令として扱う。kbx=群番号÷8、iqs=2×(群番号 mod 8)。**sub16 はソフトウェアの行配置で、LDS 読出しが 16 lane ごとに分割される意味ではない。**

[Split<18> / Split<21>](https://github.com/pengin0503/strata-RX7800XT/blob/628b6afbe97814b9b2b3fc89d27f1ec926f965c0/engine/src/kernels/cuda/iq_kernels_split.cuh#L290-L404) を参照した。256 重み当たり TG18=98 B、TG21=110 B。ともに先頭 2 B の fp16 d の次に 64 B の低位索引。TG21 はさらに qh[8] から 9 番目の bit を取り出し、512 語を読む。d、符号、局所尺度、qh とも v2 の主案では変えない。活性 Q8_1、内積の整数補正、浮動小数加算順、SwiGLU、Q8_1 再量子化も変えない。

### 2.2 校正：同じ bank の対を意図的に作る

[AMD の HIP hardware guide](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html) の 64 banks は WGP の構成。[AMD reduction guide](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/patterns/examples/reduction.html) はこれを 32 banks の 2 組に分け、1 wave は所属組を使うと説明する。そこから **1 命令で 32 lanes が同一 phase に併合される**とは決まらない。CDNA の ds_read_b128 の phase 規則を gfx1101 の scalar read にそのまま当てはめない。

- 基本 P は 1 wave の 8 命令ごと、各 phase における「同一 bank 内の異なる dword 番地数」の最大値を足す。32 一括、連続 16、連続 8、偶奇 16、lane mod 4 ごとの 8、同一番地を併合しない 32、仮想 64 bank の一括 32 の **7 仮説**。最後の 2 つは仕様を主張するのでなく保守的な反証条件。実サイクル数ではない。
- [phase_keys.py](phase_keys.py) は stride1、全 lane 同番地、10 種のペアを作る。lane l の語番地を `(l & ~(1<<b)) + stride*((l>>b)&1)`、b=0…4、stride=32 / 64 とする。ペアの lane は bit b だけ異なる。stride 32 の 5 試行で衝突が予想される b の組は、一括なら 0,1,2,3,4、連続 16 なら 0,1,2,3、偶奇 16 なら 1,2,3,4。**12 入力のモデル応答は 7 通りすべて異なった**。[phase_keys.json](phase_keys.json)。これは候補の識別可能性であって GPU での校正結果ではない。
- gfx1101 用の簡約 LLVM IR では、2 個の packed index と qh から 8 個の値を読み XOR を保存する。逆アセンブルすると両型とも独立した `ds_load_b32` 8 本。選択 bit が既に手元にある有利な条件でも TG18 は 29→31 VALU / 9→10 VGPR、TG21 は 43→49 / 17→18。実 GU の sign、apply、sidecar 取得、barrier は未収録。本体の同じ命令が 8 本でなければ再モデリングする。
- 実機では CU/WGP モードと wave 幅を揃え、書き込みは全表初期化の 1 回のみ、同期後に各 12 入力で dword の self-loop `table[a]=a` を volatile 読み出し。次の読出し番地に前結果を使う依存列と、8 つの独立列の両方を測る。1 wave と本体相当の 8 waves/CTA を分ける。反復数 256/512/1024 で増分時間を比較、順を交互に入れ替え、最終 checksum を確認。ISA で省略・結合を除外。プロファイラが列挙できる LDS 競合カウンタがあれば併記する。モデルの倍率をそのまま時間に当てず、対応を識別不能なら配置を採用しない。

### 2.3 新しい選択法と実重みでの反証

[braid_consensus.py](braid_consensus.py) の主案は、**辞書色の探索順だけを変え、実行時の lane や加算順は動かさない**。

1. n=256 または 512。ρ(i)=i XOR (1+2×(i>>5))。変わるのは下位 5 bit だけで、ρ は逆写像も自分自身。辞書を D と D'[i]=D[ρ(i)] の 2 枚にする。第 2 表を使う群は専用の常駐バッファを作る時点で低位索引だけを ρ(i) の下位 byte にしておく。これで推論中の索引 XOR 変換が不要。TG21 の qh は不変。**TG21 では第 2 表の起点は 512 語後であり、256 ではない。**
2. 8 語のどこかで同一番地を読む lane 同士をつないだ連結成分を同色にして、broadcast を分割しない。旧 G の探索を通常、lane mod 4 別、逆順の 3 つで実行。戻した mask を**元の lane 順**で再採点する。7 仮説のどれかの wave 内合計が増えた案を落とし、残りと全 0 から P32、選択数、順序番号の順に最小化。保証は 7 仮説の wave 合計だけで、個々の命令・実 GPU 時間ではない。
3. 1 wave に uint32 の selector を 1 個。full の sidecar は行ごと 2 語、sub16 は 2 行ごと 4 語（順序 0,32,16,48）。group から一意に引けるようサブタイプを固定する。`D_staged[encoded_i + n * ((word >> lane) & 1)]` を 8 語に共用する。元の GGUF や通常 pack は変更しない。**変換済みの行を標準 decoder で読むのは禁止**。スロットの世代・重み hash・型・phase 版・lane 配置を selector と不可分にし、フォールバックでは必ず元の行を使う。専用データを他 reader と両立できない場合は中止。

実データは公開版の (層, expert) = TG18 (13,0), (34,79), (37,213)、TG21 (7,0), (27,79), (39,213)。各 gate と up の全 512 行、計 5,111,808 B。各行列を 8 波ずつに区切り乱数 seed=131103 で 1 波ずつ抽出。型と配置ごとに 768 波、各 196,608 語の参照。入力文の呼出頻度に基づく重み付けではなく、同じ重みを別配置で再評価している。TG21 の G は旧アルゴリズムを 512 語に拡張した対照であって旧版の適用実績ではない。

|型 / 配置|元 P32|G|G に 7 条件を追加しただけ|v2|元比 P32 減|連続 P16 / P8 減|
|---|---:|---:|---:|---:|---:|---:|
|TG18 sub16|19,102|17,280|17,926|17,576|7.99%|3.62 / 2.98%|
|TG18 full|19,082|17,186|17,814|17,466|8.47%|3.77 / 3.35%|
|TG21 sub16|20,347|17,240|17,885|17,136|15.78%|7.16 / 5.92%|
|TG21 full|20,341|17,247|17,949|17,154|15.67%|7.30 / 5.95%|

TG18 では元の G の P32 が良いが、sub16 で偶奇 16 仮説が 47 波、mod4 の 8 仮説が 104 波悪化。TG21 は 37 波・81 波。v2 は 7 仮説ごとに退行 0、同一語数も不変。これは条件として課した結果であり独立した速度実証ではない。全 3,072 波で、selector の bit pack/unpack、専用低位 byte 復元、辞書 786,432 語の一致を検査。全 12 行列すべての byte に対する逆照合も行ったが、非抽出波は selector=0。結果は [consensus.json](consensus.json)。

### 2.4 捨てる案と有利な対照

[braid_phase.py](braid_phase.py) / [braid_result.json](braid_result.json) は同じ 12 行列の**全波**を走査。ここだけ旧 G の比較用サブサンプルは先頭から 4 番目を 8 波ごとに採った固定間隔版で、上の層化抽出とは混ぜない。

|sub16 各 6,144 波|元 P32|全 ρ (1 枚だけ)|wave 共通 1 bit、7 仮説非悪化|行ペア最適化、CTA 合計で非悪化|
|---|---:|---:|---:|---:|
|TG18|152,608|153,748|150,979 (−1.07%)|149,374 (−2.12%)|
|TG21|162,546|162,872|160,235 (−1.42%)|159,499 (−1.87%)|

- 全 ρ は両方悪化。wave 共通 1 bit を 4 ブロックの d の符号に繰り返す案では、今回 49,152 ブロックの d が全て非負・有限。専用コピー上で符号を取り除き、全 393,216 群で符号・局所補正後の整数 dot と FP32 項を同一の合成活性で検査した。負数・−0・非有限なら対象外。元の 1 bit/lane より安いが利得が薄く停止。追加 0 B は metadata だけで、コピー不要を意味しない。
- 行ペアの対照は 32 行で偶数行を固定し奇数行だけ割当問題を解く。gate/up の両方を合計、P32 を優先し同点なら語数を減らす。連続 16/8 では各 phase 内の lane が同じで合計は不変。7 指標と語数が CTA 合計で非悪化かつ P32 が改善した CTA は 31/48、28/48 にとどまる。こちらも止める。
- 旧 G の公開版 TG18 全枠の理論 metadata は 8 KiB/枠 × 768 枠 = **6 MiB**。TG21 も全枠なら別に 36 MiB、合計 42 MiB。実装するなら呼出頻度上位の専用常駐枠だけ。元を同時保有する場合の GU コピーは 1 枠当たり **784 KiB / 880 KiB** で、8 KiB のほうだけを見ない。追加 LDS は TG18 +1 KiB、TG21 +2 KiB。例えば lds_nt=2 で論理 LDS は TG18 6,672→7,696 B、TG21 7,696→9,744 B。全 0 selector＋2 表、sidecar 読出しだけ、旧ランタイム変換、v2 前変換、元の通常版を対照にする。G と v2 の演算入力は同じであるべきで、前変換を実施しても slot 減、コールド転送、他経路への変換戻し、初期化コストで負けるなら止める。

## 3. 実時間での停止線と再現

旧プロファイル 14,240 µs/round という**参考値**で出力と受理を同一に保った場合、1.01 倍超には正味 140.99 µs/round 超が必要。仮に辞書指標と露出待ちが比例し、全追加費用が無料でも、TG21 sub16 の P32 減なら元の辞書待ちが約 893 µs、P16 なら約 1,970 µs、P8 なら約 2,380 µs/round 必要。TG18 の P32 だけでは約 1,765 µs 必要。これは **辞書だけが変化する仮定を反証するための費用線**。実機では現行 round を測り直す。前変換や初回 graph・prefill を含めた要求全体の短縮が `元 wall/101` 以下なら +1% を満たさない。同じ待ちを二重に足さない。

1. 実資産の型、対象選択率とクリティカルパスを測る。実 GPU で calibration と ISA 一致を確認し、Phase に対する対照、または W2/W4/W8 と既存最速経路を比較。取得できないカウンタは欠測扱い。TG21 が不発、全 GU を消しても届かない、または 2 表の追加待ちだけで相殺なら終了。各案単独で判定後にのみ併用を再計測する。
2. 全 partial、R_out/lo/inject/mixed、GU の補正後 dot、SwiGLU、Q8_1 の scale/sum/コード、logits、採択・棄却、次状態、確定 ID を照合。±0、非有限処理、境界、fallback、slot 交換、counter、連続 replay を含む。差異 1 件、新規 spill、swap、予定外 SSD 退避は棄却。VRAM ≤15,360 MiB、RAM 32 GB、既存 KLD、32K Needle 3/3。
3. 同じ JA・コード、29+256、16K prefill、32K 長文、seed・電力・clock・モデル・コンテキスト固定。コールドと温間を分離し、各 20 組以上 AB/BA、確定 token 当たり要求全体 wall の paired bootstrap 95% 下限で短文の速度比 >1.01、長文・TTFT・P95 の退行なし。観測が粗い場合は保留。GPU 実測がない現在は**未採用**。

先行例：[QuIP#](https://proceedings.mlr.press/v235/tseng24a.html) は格子辞書、[QUICK](https://arxiv.org/abs/2402.10076) はオフラインの重み配置と共有メモリ競合対策を扱う。本案の調査対象は既存 Swift での T=3 専用の先読み距離と paired UC32、実 IQ3 混合型に対する配置仮説の選択制約と原符号を維持する変換。手法全般の新規性や他 GPU での効果は主張しない。

### 再現手順

Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0 (行ペア対照)、Linux libm、AMDGPU 有効の libLLVM-19.so (19.1.7) を使用。dot クラウドには /dev/kfd がなく、実際の RX 7800 XT 実行はしていない。ローカルの固定 revision 第 1 shard があれば必要な 14 範囲だけを [samples.py](samples.py) で抜き出せる。引数なしでは両端を含むオフセットと SHA-256 を表示するだけ。必要量 20,642,528 B。通信機能はなく、元ファイルに書き込まない。重みと辞書は同梱しない。旧 Python 参照 2 ファイルと ggml-common.h はリポジトリの c34508c 版を使う。

```bash
# このフォルダで実行。ROOT はリポジトリのルート、GGUF は上記固定版の第1 shard。
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
SRC="$ROOT/docs/research"
B="$SRC/braid8_2026_12_14"
S="$SRC/six_rail_2026_12_14"
H="$ROOT/engine/third_party/strata-llama/ggml/src/ggml-common.h"
D="$(mktemp -d)/samples"
python3 -B samples.py --shard "$GGUF" --dir "$D"
python3 -B swift_header.py "$D/metadata" | cmp - swift_header.json
python3 -B phase_keys.py | cmp - phase_keys.json
python3 -B braid_phase.py "$D" "$H" --old "$B" | cmp - braid_result.json
python3 -B braid_consensus.py "$D" "$H" "$B" | cmp - consensus.json
python3 -B rail_probe.py "$S" --hc "$D/hc0.bin" | cmp - rail_result.json
python3 -B rail_full.py "$D/hc0.bin" | cmp - rail_full.json
```

`phase_keys.py` と `rail_probe.py "$S"` (最後の --hc なし) は GGUF なしでも実行可能。後者に `--show` を加えると逆アセンブルを標準エラーに出す。旧版参照 Python の SHA-256 は braid8.py が `db777f867203597e9ccb085b092496369fb36381b7b6b60719ec636c853eb5c1`、six_rail.py が `757a6223a494e089a9f7772ef982b733c7682bca900abee74a43c63ffa71bf4c`。異なるビルド、libm、NumPy の exp、同点時の割当順では digest や静的命令数が変わり得る。CPU で同じ入力を二方式に通した bit 比較と、生成済み JSON との一致は分けて判定する。
