# OddRail-55：SwiftのIQ3_S expertを再量子化せず、4群まとめて読む

設計・参照試作：Dot内の6.3 Astra XHigh。対象は[本線 ff070980](https://github.com/pengin0503/strata-RX7800XT/tree/ff07098048e0f4b7184322f382860bcb04ef6644)の native strata / q4_lite、Linux・RX 7800 XT (gfx1101)・9700X・RAM 32 GB。推論本体・原本GGUF・学習済み重みは変更していない。以下はCPU検算とコンパイラ出力であり、GPU実行時間ではない。

**最初に測るのは原配置のまま符号表だけを変える raw_pair。次に同じ表を使う rail_pair。** 新形式は1行列450,560 Bのまま。Clang 19で調べた4群/レーンの断片では重みのglobal load命令が20本から6本になった。転送する重みが70%減ったわけではない。符号表を強化した同条件の原配置と比較しても静的命令行数は11.07～21.66%少ない。ただし2条件ではVGPRが4本増え、転置費と同時実行数も含めた速度は未判定。

## 1. どの重みに届くか

[公開Swift GGUFの固定版](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)の先頭11,006,688 Bを[前回のヘッダ読取](../swift_deep_device_2026_12_14/swift_header.py)で再確認した。名前はIQ3_XXSだが、trunk 40層のうち **IQ3_S (type 21) はgate/upが各18層、downが30層、3行列すべてが該当するのは17層**。一方、IQ3_XXS (18) のgate/upは各3層にとどまる。対象はgate/up各 [2048,512,256]、down [512,2048,256]、1 expert・1行列は4096ブロック。対象66面×256 expertsは合計7.090 GiB。これは全層を新形式で**複製してはいけない**理由で、転送量・稼働率・実行時間比を意味しない。

[通常のパック](../../../terminal/tools/iq_pack.py#L620-L656)はtypeとGGUF中の位置をnative_experts.txtに記録する。[verifyのpost](../../../engine/src/core/verify_record_post.inl#L25-L68)→[grouped](../../../engine/src/kernels/cuda/iq_kernels.cu#L535-L575)→[GU](../../../engine/src/kernels/cuda/iq_kernels_lds_fused.cuh#L262-L416)・[down](../../../engine/src/kernels/cuda/iq_kernels_lds_fused.cuh#L10-L194)を対象とする。離散gfx11では[自動モード8](../../../engine/src/kernels/hip/hip_unsloth_wmma.cu#L789-L811)が候補だが、環境変数、装置指定、0 < grid_groups < cap_groupsでのモード0化、Hadamard、nibble、別カーネルで外れる。型21は[型18の実行時SWAR切替](../../../engine/src/kernels/cuda/iq_kernels.cu#L394-L433)と異なり[テンプレート既定](../../../engine/cmake/strata_gpu_engine.cmake#L123-L126)。実行時の環境変数だけでSWARが選ばれたと見なさない。STRATA_QWEN4_SUBWARPが無効ならGUは32レーン、downは16レーン。有効時は16・8レーン。後述の4配置を混同しない。NCは同じexpertが処理するentry数。spec 3でも全expertでNC=3になるとは限らない。

## 2. 独立した二つの変更

### 奇数だけの符号処理

[IQ3_Sの辞書](../../../engine/third_party/strata-llama/ggml/src/ggml-common.h#L1052)の全512語、2,048バイトが正の奇数。奇数gなら符号を反転するとき、2の補数の最下位bitは元と同じ1で、上位7 bitだけが反転する。したがってbyte内で `(-g)&255 == (g^0xfe)`。元の[Split<21>::load](../../../engine/src/kernels/cuda/iq_kernels_split.cuh#L350-L404)と同じ格子を使い、符号だけを変更する。

- **pair**：符号1 Bの下/上4 bitに対応する0x00/0xfeのマスクを隣接2語にして、LDSの `uint2[256]` に置く。符号1 Bで8係数を処理。現行の別々の低・高表と同じ2,048 Bの追加LDS、読み出し後はXORだけ。符号表の初期化を含めて比較した。既存の表も2アドレス命令にまとまりうるので、LDS命令が半減するとは主張しない。
- **plane**：符号32 bitを8語×4 byteから4 byte×8語へ転置。語jの負号は `((plane >> j) & 0x01010101u) * 254u` で取り出す。各byteは0か254で桁上がりがない。符号表不要。単独の生配列上のSWAR対照は従来式と、4 bitから同じ0xfeを作るbxorの両方。16語だけを参照するtiny表も比較した。
- **適用禁止の反例**：同じ処理をIQ3_XXSの格子に誤用すると、256語×16符号パターン×4 byteで8,192 byte不一致。型18や別辞書の流用はしない。符号情報を無視する方法でも、マイナスゼロを消す方法でもない。

### 55 B/レーン相当のレイアウト

型21の元ブロックは d 2 B、低位索引64 B、上位索引8 B、符号32 B、局所倍率4 Bで110 B。32係数を1群とする。連続4個の9 bit索引を36 bitに並べ、下32 bitと上4 bitに分ける。4番目だけがwordをまたぐ。2組で群ごとに2 word + 1 byte。4群の上位各byteをまとめて1 wordにし、倍率の4 nibbleは1 halfwordにする。FP16のdは8レーン間で重複するので同じ格納位置から読む。4群の符号は元の4 wordか転置後の4 word。**変換に丸め・精度変更・追加の色タグはない。**

|1行列内の先頭offset (B)|内容|1レーンの読出し|
|---:|---|---:|
|0 / 131,072|群0・1および群2・3の下位word|16 B × 2|
|262,144|符号4語|16 B|
|393,216|4群の索引上位|4 B|
|425,984|4個の局所倍率|2 B|
|442,368|dを4個、8レーンで共用|8 B|
|450,560|終端|追加なし|

8,192レーン×55 B。論理上の格納は55 B/レーンだが、命令が個々のレーンに要求する幅は重複するdを含めて62 B（元64 B）。実データのサイズは変わらない。先頭16 B以上の整列を前提とし、GGUF先頭やshardの絶対位置からVRAMの整列は推測しない。

wは行列内の論理wave番号0..255、lはlane 0..31、jは0..3。各群番号を行内の32係数単位で示す。この順序で同じレーンから4群を読み、FP32項の合算順を維持する。

|配置|行番号|行内の群|
|---|---|---|
|gu32|16⌊w/8⌋+w%8+8⌊j/2⌋|l+32(j%2)|
|gu16|2w+⌊l/16⌋|l%16+[0,32,16,48]のj番目|
|d16|64⌊w/8⌋+2(w%8)+⌊l/16⌋+16j|l%16|
|d8|64⌊w/8⌋+4(w%8)+⌊l/8⌋+32⌊j/2⌋|l%8+8(j%2)|

例えばgu16はt, t+32の和とt+16, t+48の和を先に作り、これらを加えてから8,4,2,1で縮約する。d16は別出力4行、d8は2行で、別の行を一緒に加算しない。物理的なCTAの連続番号がそのままwとは限らない。gu16では同じwaveがgateとupを別々に持つ。[既存の縮約](../../../engine/src/kernels/cuda/iq_kernels_rowdot.cuh#L469-L571)を維持し、downでも活性化を並べ替えない。

[QUICK](https://arxiv.org/abs/2402.10076)のような事前インターリーブ自体は既知。[Braid8](../swift_deep_device_2026_12_14/README.md)が調整するLDS上の格子ID配置は使わない。ここで試す差は、**4群の9 bit索引・奇数符号・d共有を局所和の木に合わせ、既存110 B/ブロックに収めたままロードをまとめる**点。量子化境界を動かす第2集Q06/Q09、4 bitに広げる[鏡像](../STRATA_SWIFT_GFX1101_NIBBLE_MIRROR.md)、HCのSixRail、出力headのQuarterDot、索引採点のCutlineとは別で、推定利得は足さない。世界初という主張はしない。

## 3. 再現できたこと、逆効果の条件

[CPU結果](result.json)：trunk 7/27/39層のexpert 0/79/213各1つ、gate・up・downの9行列、計4,055,040 Bを固定版のrangeとSHA-256で照合。全てがtype 21の層を選んだ抽出であり、実際のrouting頻度は分からない。2配置×2符号方式で元byte列への完全逆変換に成功。独立の通常符号演算と全packed語を照合し、planeで改めて合成Q8_1入力3組に対する1,769,472個の整数積和・FP32項、55,296個の縮約後の値が一致。これは2配置の再生込みで、モデル推論や異なる55,296トークンではない。誤った符号の転置で8,847,772係数、誤った和の木で34,808出力が不一致。FMA縮約なしのCPUモデルであり、実ビルドと同じ最終logitsを保証しない。

[Clang 19.1.7でのgfx1101出力](probe.json)：4配置×NC=1/3×11対照。実ソースからSplit型21のload/apply、SWAR、dot4、DPPを抽出。1レーン4群、gridと活性のLDS準備、部分和、検算用出力をHIP device-onlyでコンパイルし、ELF化した。表は静的命令行数 / VGPR。命令の意味は[AMD RDNA3 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf)を参照。ヘッダなしの代替型、4群固定・1行列の独立断片で、実際のgroupオフセット、ポインタ選択、同時gate/upの生存期間、外側の反復、SwiGLU・Q8再量子化、キャッシュ圧は含まない。実ROCm本体ではない。

|配置 / NC|現行table|現行SWAR|raw_pair|low8_pair|rail_pair|rail_plane|
|---|---:|---:|---:|---:|---:|---:|
|gu32 / 1|618 / 95|653 / 90|579 / 93|520 / 95|459 / 85|486 / 65|
|gu32 / 3|884 / 120|930 / 118|845 / 124|789 / 122|727 / 121|751 / 107|
|d16 / 1|660 / 95|694 / 88|596 / 92|551 / 91|485 / 75|525 / 59|
|d16 / 3|997 / 119|1043 / 93|935 / 112|902 / 104|831 / 102|868 / 79|
|gu16 / 1|615 / 95|633 / 92|577 / 97|516 / 99|452 / 93|456 / 97|
|gu16 / 3|832 / 129|866 / 120|795 / 124|743 / 130|671 / 128|701 / 129|
|d8 / 1|557 / 97|602 / 90|519 / 99|491 / 93|431 / 84|457 / 82|
|d8 / 3|817 / 125|854 / 117|777 / 123|750 / 122|691 / 127|724 / 116|

- 元配置の強い対照raw_pairに加え、同じストライプでも9 bit索引を8+1のままにしたlow8_pairを入れた。rail_pairは8条件で静的命令が最少。全88断片でprivate segment 0、dot4は32×NC。global_loadは23→9、うち共通3が辞書・活性用。展開静止画であってループ反復や実時間ではない。NC=3のgu16/d8ではraw_pairよりVGPRが各4増える。planeは対pairで符号表2,048 BとLDS命令を節約するが、整数命令が増える。tinyは符号表を64 Bに減らしても、全条件でrail_pairより命令が多く第一候補から外す。
- 64 Bを1区画、各重みload命令・wave内で同じ区画だけを一度数えると、基底64 B整列時はgu32/d16で26,112→7,168、gu16で26,368→7,168、d8で26,880→7,168。基底を16 Bずらすと新配置は8,576区画へ増加。これはL0やMALLのhit以前の**アドレスの散らばり**であり、キャッシュも実トランザクションもモデル化していない。行列全体のユニークな64 B区画は整列時に両方7,040。帯域だけが律速し、旧版でも再利用が効けばこの部分の利益はゼロでよい。

## 4. 実機で止める条件

1. 最初はraw_pairだけ。追加のGPU常駐を要求せず、旧経路のステージ表だけを変更する。次に、prefillを既存形式で終えた後、十分長く同じslotを使うと判明した場合だけ同サイズの置換を試す。原本GGUF、既存pack・CPU・PCIe・prefillはそのまま。対象slotは読者の完了後、別scratchで1行列ずつ変換・照合し、役割・型・版・配置・generationごとに切替。scratch、変換待ち、メタデータも計測。常駐中にraw経路へ戻す場合、元のbyte列復元と完了待ちが必要。旧graphへの誤投入を禁止し、適用可否や形式が異なるslotを1回の一律dispatchに混ぜない。簡単な実機対照として、対象layerの全VRAM slotの形式とgraphを固定し、入替なし・継続利用中だけ比較する。これは本体未実装の手順である。
2. 1回の変換・復元にC、1回の同じslotの再利用で露出時間をΔ短縮するなら、N回でNΔ>Cが最低条件。Δ≤0なら停止。短文では変換を挟まず旧版を保持。1%の全体速度向上には差引短縮が旧wallの1/101超必要。重みが同量のため、転送帯域だけを削減理由にしない。NC分布、dispatch件数、cache eviction、LDS待ち、VGPR・scratch、GPU処理とCPU expertの並列区間、切替コストを含める。全層常時複製・短文退行・長文途中での無条件変換は却下。
3. [現在のA/B条件](../../SWIFT_Q4LITE_AB.md)と同じモデル由来・40層のtype列、PLE Q8_0 direct、MTP Q4、95,324 ID、greedy spec 3を固定。短文JA/Code、16K・32K Needle入力、各2K・8K生成（32K+8Kは40,960以上と同一lookahead余白）で実行。常駐とstreamedは別。入力処理、TTFT、採択1Kごとの速度、末尾/先頭、最終wallを分ける。AB/BA最低10対で総速度比の片側95%下限が1.01超、短文と末尾に回帰なし、全中間値とID一致、KLD≤0.006、Needle 3/3、VRAM 15,360 MiB・RAM 32 GB以内、swap・意図しないSSD spillなしが採用条件。既存ハーネスにこのarmや区間計測はない。expert側を軽くしても履歴依存のQSA採点の増加率自体は変わらない。

## 再現方法

本ディレクトリから。ROOTはff070980のソースツリー、SHARDは上記公開版の最初のGGUF。Python 3.12、NumPy 2.3.5、Debian Clang 19.1.7。重みは含めない。合成試験とコンパイラ比較にモデルは不要。

```sh
set -eo pipefail
python3 -B replay.py "$ROOT" | cmp - synthetic.json
CXX=clang-19 python3 -B probe.py "$ROOT" | cmp - probe.json
# 実重みを手元に持つ場合だけ
python3 -B replay.py "$ROOT" --shard "$SHARD" | cmp - result.json
python3 -B ../swift_deep_device_2026_12_14/swift_header.py "$SHARD" | cmp - ../swift_deep_device_2026_12_14/swift_header.json
```

[replay.py](replay.py)冒頭のSAMPLESは絶対offsetとSHA-256。--samplesの場合はmetadataと「層-expert-gate」「層-expert-up」「層-expert-down」の各範囲を使用する。書出し・自動ダウンロード・GPU起動はない。[probe.py](probe.py)は4ソースファイルのhashを確認する。別コンパイラの命令数・バイナリhashが一致する保証はない。
