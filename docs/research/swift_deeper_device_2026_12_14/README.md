# SixRail v3 | HC up の先読みと並列性を再点検

設計・参照検証：Dot内の6.3 Astra XHigh。推論本体・モデル無変更、GPU実測未実施。
対象は native strata、Swift、q4_lite、Linux RX 7800 XT / Ryzen 9700X / 32 GB、PLE Q8_0 direct、95,324 語 draft、greedy spec 3。対象はそのうち実際に RDNA 版の BF16 HC up T=3 を通る区間のみ。

**判断：最初の対照は手書き VOPD なしの `cpp_mid_split`。次に `trim6_split` と `mid8_split` を測る。** 「最初にすべて読み始めれば producer の間に隠れる」とは言えない。先頭に置いた重みロードは、今回の Clang では最初の barrier を越える前に全待ちになった。逆に、3 token 分の partial を先に合算し、SiLU の直前に読み始めると、最初の全待ちまでに 59 本の VALU 命令を挟めた。遅延を 59 サイクル隠せたという意味ではない。全経路を含めた静的検証であり、速度向上・実効占有率はまだ分からない。

## 1. 今回どこまで検証したか

- [前回 v2](https://github.com/pengin0503/strata-RX7800XT/tree/be7e8cd277082b02ed90c0737ca0502381cf9b51/docs/research/swift_deep_device_2026_12_14) は準備済み LDS から内積結果を検算用に書き出すまで。v3 は **実際の 1,368 B の by-value 引数、rs、partial 合算、lo、inject、内積、DPP、残差・norm・sigmoid、mixed と条件付き Q8_1 出力**を一つの HIP コンパイル単位にした。比較機の stock / stream / fine は [099eee80 の rdna_gr.cu](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/rdna_gr.cu#L369-L502) の関数本体を抽出して T=3 で実体化。paired は同じ計算の研究用モデル。前回の runtime に投入できるコードではなく、起動・リンクしない。
- 2 時点の差分を確認した。[verify_record.inl:369–391](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/core/verify_record.inl#L369-L391) と FusedGrArgs は同一。rdna_gr.cu はローカルの barrier 代替定義がなくなり、fused_gr.cu とともに [共通ヘッダ](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/include/strata/core/hip_wave32_primitives.cuh#L96-L110) を参照するようになった。旧ビルドで違う機械語だったとは断定しない。実際の [dispatch](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/engine/src/kernels/cuda/rdna_gr.cu#L734-L786) は必ず再確認。persistent、T=2+1、Q8 コピー、s_down/s_up が有効ならこの候補は使わない。出力の Q8_1 有無と重みの型は別。
- Debian Clang 19.1.7 の HIP device-only、gfx1101、Wave32、-O3 でアセンブリを生成し、さらに ELF へアセンブル、LLVM 19 で .text を逆アセンブル。**ROCm ビルドそのものではない。** GPU の型・数学関数・atomic・fence などにヘッダ不要の代替定義を用い、__expf は exp2f(x log₂e)、__ldg は通常の読出し、launch bounds は workgroup 上限と waves/EU に対応づけた。q8_1_finite.hpp、LDS 専用 barrier、DPP は元の実装を使用。実ビルドでは OCML、コンパイラ、オプションで命令が変わる。全 38 主対照、contract off 6、強い同期 6、レジスタ配置 28 を [probe.json](probe.json) に記録した。

## 2. 先読みをどこに置くか

元の up は 16 列×256 threads×128 CTA。v2 から引き継いだ paired は 32 列×256 threads×64 CTA。t ごとの列は `32*bx+((t>>2)&31)`、担当チャネルは `t>>7` と `(t>>7)+2`。q=t&3 の担当座標 `8*(q+4*u)+j`（u,j=0..7）、3 token の各 FMAC 順、XOR 1→2、チャネル 0→3 の加算順を維持する。1 CTA が 32 列を所有するので Q8_1 使用時に 2 CTA 間の counter を使わず同じ mixed 値から量子化する。これ自体は v2 の設計。

v3 では先頭 W タイルの A/B 計 2W 個の b128 ロードを C++ の nontemporal 読出しで行い、各 dword を個別の固定レジスタ入出力として内積へ渡す。後続タイルだけを内積中に先読みする。誤って既存 VMEM と混ぜないため、手書き部分の入口は保守的に vmcnt(0) lgkmcnt(0) とした。

1. 最初の 12 threads が rs を作る。後述の係数共有を使う場合は別 wave の t=32..43 が担当。**元の barrier A は残す**。
2. 各 t は 3 token について 8 slice を 2 個ずつ加算し、rs を掛ける 4 段の fmaf を元の順で行う。正規化した 3 個の値を保持し、bx=0 のみ別途 inject を作る。
3. この時点で先頭 2W 個を読み始める。コンパイラ任せの free と区別するため、実験の mid では 3 個の値を空の volatile ASM の入出力にし、memory clobber で読出しの前後を区切る。これは wait の削除でも同期の代用でもない。3 本の SiLU と lo の書き出しを済ませ **元の barrier B を残す**。
4. 内積、DPP、in-place 残差と g の生成、barrier C、mixed、必要なら Q8_1。A/B/C を省かない。

**実際に出た命令での照合**。初回バッチの最後の load から、vmcnt の閾値が初回ロード本数を初めて下回るまでを数えた。分岐の両辺をたどった保守的な範囲で、実行頻度の推定ではない。閾値 0 はその時点までの VMEM load 全待ち。非ゼロなら一部が残り得る。

|対照|位置|初回 b128|間の VALU|wait の閾値|
|---|---|---:|---:|---:|
|prologue4_split|rs の前|8|5–7|0|
|late4_split|barrier B の後|8|6|6|
|delayed4_split|SiLU 後、barrier B の前|8|0|0|
|mid4_split|3 本の SiLU 直前|8|59|0|
|trim6_split|同上|12|59|0|
|mid8_split|同上|16|59|0|
|cpp_mid_split|同じ再配置、内積は通常 C++|16|57|13|

prologue では一部の wave だけが rs のために待つという想定も崩れた。全分岐が A の前までに vmcnt(0) を通る。**共通ヘッダの 0xFC07 自体は LDS 用**で、前後の別の依存関係からコンパイラが足した wait と区別する。mid も B の前で全待ちするが、それまでに 3 本の SiLU がある。contract off なら 62 VALU、強い同期対照では 59。逆に free4 は表の定義では 78 本でも、直後に vmcnt(28) があり、部分和の別の待ちが複数入る。78 本の無停止区間とは言えず、free を実時間で負けと決めつけない。

## 3. 8 本の空きレジスタを全部は解放しない

v2 は v0..5 が累積、v6..11 が展開、2 面の入力は v12..67 のうち 48 本、raw は v68 以降。**v24:25、v38:39、v52:53、v66:67** はどの入力でも使われない。ここも破壊すると宣言していたため、周囲の producer と残差側に必要な値を別のレジスタへ追い出す。空きだけをコンパイラに返す。新たに LDS へ逃がさず、内積で使う VGPR 番号は変えない。

[RDNA3 ISA §3.3.2.1](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf#page=26) と [RX 7800 XT 機種表](https://rocm.docs.amd.com/en/docs-6.3.2/reference/gpu-arch-specs.html) に沿い、Wave32 の VGPR は 24 本刻みと置いた。W6 の無選別版 126 本を 120 本の枠へ入れるため、空き 8 本中 6 本を解放する全 28 組を比較。VGPR、waitcnt 数、VALU 数、コード長の順で選んだ **trim6 は v24:25 だけを予約したまま**。8 本全部返した open6 は 118 本だが割当枠が同じで、逆に 7 VALU と 4 waitcnt が増えた。

|全体の静的対照|VGPR→枠|VGPR だけの waves/SIMD 上限|VALU|waitcnt / うち vmcnt(0)|コード B|内積中に後から発行する組数 / 各 wait までの演算パケット|
|---|---:|---:|---:|---:|---:|---|
|stock|68→72|16|580|76 / 17|6,216|比較外|
|stream / fine|72→72|16|592 / 591|82 / 18|6,196 / 6,192|比較外|
|cpp_mid_split|100→120|12|814|97 / 21|8,700|比較外|
|trim3_split|96→96|16|742|68 / 23|8,056|5 / 58|
|mid4_split|110→120|12|742|67 / 23|8,052|4 / 90|
|mid5_split|118→120|12|742|66 / 23|8,048|3 / 122|
|mid6_split|126→144|10|742|65 / 23|8,044|2 / 154|
|open6_split|118→120|12|749|69 / 23|8,052|2 / 154|
|**trim6_split**|**120→120**|**12**|**742**|**65 / 23**|**8,044**|**2 / 154**|
|mid8_split|142→144|10|742|63 / 22|8,036|0 / なし|

数は分岐・ループ本体を各 1 回だけ数えた静的な値で、動的な命令数でもサイクル数でもない。v2 の W4 断片は 104 本だったが、今回、後置する同じ W4 の全体モデル late4 では 115 本。主対照の private segment と SGPR/VGPR spill は全て 0。trim6 の LDS 4,752 B、SGPR 14 本。逆アセンブル後の内積 384 FMAC・252 VOPD のレジスタ系列を、VMEM と LDS 別々の順序付き待ち行列として検査した。mid4 で LDS 待ちか VMEM 待ちを過度に緩める、入力座標を 1 つずらす、という 3 負例を全て検出。これは命令の並びとデータ依存の検査であり、ハードウェアの発行順序、producer の全ポインタ計算や ALU hazard を証明しない。

## 4. 追加の係数共有は独立に切る

元の q=0 ごとの残差更新 `fmaf(bo_prev[d], 2*sigm(inj_prev[c]/4), R[i])` で、2 番目の因子だけが同じ token・チャネルの全列で共通。既存の 1 回目の barrier の手前で t=32..43 が `k=(t-32)>>2, c=t&3` の 12 個を作り、48 B の LDS に書く。apply が false なら入力を読まず、元の残差書込み分岐も残す。新規 launch なし。**[第 2 集 H01](https://github.com/pengin0503/strata-RX7800XT/blob/099eee80e9d3d002dfaac272265cd6d15d55a1ab/docs/research/SWIFT_ASTRA_OPTIMIZATION_WAVE2_2026_12_14.md#L21-L23) と重複計算を省く思想は同じ**だが、H01 は rs と lo を別 kernel で CTA 横断共有する。今回は残差側の因子だけを CTA 内共有する。H02 の Q8 局所化も既出。新規性は主張しない。

全 3 token の apply が true のとき、因子の論理評価は 3×4×2,048=24,576→3×4×64=768 回。**exp 全体や所要時間が 32 分の 1 になるわけではない**。wave としては 8 waves×6 箇所→1 wave×1 箇所/CTA が目安。別 wave に割り当てても並行実行の保証はない。動的な k のため引数読出しが増え、最初の barrier の待ちを伸ばす恐れがある。mid4_none、同じ 12 threads に rs と因子を持たせた mid4_same、別 wave の mid4_split を比較する。静的 VALU は 833、737、742。apply=0 では評価削減はゼロなので、追加負担があれば旧経路に戻す。

[phase_check.py](phase_check.py) は有限の合成入力と libm を使用。3 token の 8 通りの apply で in-place R 196,608 個、mixed 49,152 個、Q8_1 1,536 ブロック（55,296 B）が同じ CPU 上で bit 一致。チャネルを取り違える負例は 98,304 箇所不一致。lo 768 と inject 12 も照合。内積の前後は独立の合成入力で、GPU の数学関数、実際の同期、全モデルでの ID・結果を検証したものではない。[結果](phase_check.json)

## 5. 実機での棄却順

1. **実行対象を確認。** 現行の T=3 BF16 up の実 dispatch と重なりを測る。stock、STREAM、FINE_UP の最速が対照。Q8 on/off、apply=0/一部/全てを分ける。カーネル時間と verifier の待ちを重複加算しない。
2. **少ない waves が足を引っ張らないか。** [AMD の occupancy 解説](https://gpuopen.com/learn/occupancy-explained/) の通り、上表は常駐可能な上限でしかない。30 WGP×4 SIMD の全体平均で stock は最大 1,024/120=8.53 waves/SIMD、paired は 512/120=4.27。**trim6 の上限 12 と mid8 の 10 は、どちらも 4.27 より高く、枠を減らしても実効 occupancy を上げた証拠にならない。** 均等配置でも 64 CTA を一斉に載せるには最大 3 CTA/WGP が要る。実際に 2 CTA/WGP なら最大 60 CTA で 4 CTA が残る。全カーネルの metadata と [HIP occupancy API](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/occupancy.html)、実測 active waves、VMEM/LDS stall、クロック、経過時間を分けて比較。W8 が stall も時間も小さければ W6 のレジスタ工夫を捨てる。W6 が 121 本に達した時点で今回の枠効果は消える。
3. **追加費用を含む対照。** 手書き内積なし cpp_mid_split、mid4_none/same/split、free4、trim6、trim6_fullwait、mid8 を比較。C++ 対照が最速なら手書きは不要。trim6 は mid8 より初回発行を 16→12 本に抑える代わりに 2 組を内積中に追加する。trim6_fullwait と同じ待ち命令数でも閾値が違う。順序保証、DPP/VALU hazard、追加 move、scratch、spill を実ビルドで再確認。実機で遅ければ、静的スコアが良くても棄却する。
4. **最終判断。** R/lo/inject/mixed、Q8 の d/sum/コード、logits、受理列、次状態・確定 ID の bit 一致。±0、極端値・非有限、graph 再生、旧 kernel への復帰と counter 初期化を確認。VRAM ≤15,360 MiB、RAM 32 GB、swap 0、意図しない SSD 退避なし、既定 KLD と 32K Needle 3/3。JA・コードの 29+256 を各 20 組以上の AB/BA、同じ電力・重み・seed で比較。最終 wall の速度比の paired bootstrap 95% 下限 >1.01、TTFT・P95・16K/32K 長文に退行なしが必要。上限の理論値を実時間の代替にしない。

## 再現

Dot クラウド Linux、Python 3.12.16、NumPy 2.3.5、Debian clang-19 19.1.7 (3+b1)、AMDGPU 対応 libLLVM-19.so。/dev/kfd はなく、GPU は使用していない。スクリプトはネットワーク・モデル不要。ROOT に 099eee80 のリポジトリルートを指定する。入力 6 本は [up_probe.py](up_probe.py) の PINS で SHA-256 照合。比較版の違いを検出したら、該当 6 ファイルを固定版のまま別の空ディレクトリに basename で置いてその場所を指定してもよい。出力に重み・コンパイラは含めない。

```bash
set -eo pipefail
export CXX=clang-19
python3 -B up_probe.py "$ROOT" | cmp - probe.json
python3 -B phase_check.py | cmp - phase_check.json
# 選んだ対照のアセンブリは標準エラーに出る
python3 -B up_probe.py "$ROOT" --show trim6_split
```

別の LLVM/ROCm 版では命令、hash、28 通りの最良配置が変わり得る。最良配置が変わった場合はスクリプトも一致を拒否する。変更したいのは速度だけで、今回の静的検査だけで本体には入れない。
