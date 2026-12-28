# Glimmer 移植設計 28〜35 — 長文の入力、生成、会話の再利用

2026-12-28 · [基準 304023aa4](https://github.com/pengin0503/strata-RX7800XT/commit/304023aa44adbde535c78c89f695d40c80550fb7) · RX 7800 XT 単体、Glimmer 1.5 30B IQ3_S、Linux KFD。
**全案未実装、性能・品質とも実機未測定**。[移植元の該当行一覧](../../research/RX7800XT_GLIMMER_EXTERNAL_PORTS.md#ports-28-35) · [既存設計 A〜D](2026-12-28-glimmer-engine-ports-design.md) · [実機での比較手順](#measure)

| 実際に遅い操作 | 最初の比較 | 次に進む条件 |
|---|---|---|
| FP16 で長い会話を生成 | [28 同じ行の2ヘッド](#fp16) | 対象の Global 層と出力形式を確認。Q8 出力の層が少なければ対象比率を見直す |
| RotG4 で長い会話を生成 | 既存 01 の冷領域4行共有 | 直近 FP16 が残るなら [30](#recent)、復号待ちなら [31](#pipeline)。通常生成 M=1 は [32・33](#split) |
| 圧縮時の新規入力が遅い | [29 行列積だけ128行](#pf128) | 01 と独立に測り、両方が有効なときだけ組み合わせる |
| タブを閉じても次の入力が待たされる | [34 完了境界で中止](#cancel) | 切断後の再利用ミスが高価なら [35 指示の再利用](#system) |

<a id="route"></a>

## 先に 38,401 入力の実行経路を識別する

[台帳](../../RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261228) の 104.80 ms 中 68.91 ms は全52層の `qknorm+attn`。
**そのうち RotG4 が何 ms を占めるかは不明**。元の実行ファイル、全引数、起動ログを突き合わせるまでは、13 層への時間配分や短縮率の根拠にしない。

- [CLI と経路判定](../../../engine/src/kfd_native/strata_glimmer_kfd.cpp) では `--profile-v16` が `bench_v16` を立て、`cold && bench_v16` は実行前に失敗する。`23654c685` でも同じ。手元の版でこのオプションから台帳と同じ形式の出力が得られた場合、圧縮経路には入っていない。別ビルドでの測定の可能性は残る。
- `--kv-2bit --ctx 262144` では [GlobalKvPool2BitLayout::fp16_capacity](../../../engine/src/kfd_native/kfd_global_kv_2bit.hpp) が判定に使う値。旧形式の予算で `2112 + 4063 × 9 = 38,679` 行。9 は 64 行の圧縮ブロックの片面 `(4096 + 512) B ÷ 512 B`。実際の圧縮形式を選ぶ `use_rotg4` と、圧縮を使う `cold` は別の判定。
- 単発 Tree16 は BOS 込み `P + max_tokens − 1` で決まる。P=38,401 なら上限 279 まで FP16、280 から圧縮。生成を途中で止めても予約時の選択は変わらない。`--serve` は同じ入力でも全長を予約する。[以前の容量試験](../../bench-results/kfd-kv-budget-20261224/README.md) でも同じ境界を確認できる。ログの `compressed=1`、`cold_stream=1`、`codec=rotg4:k5v4` を保存する。
- [RotG4 本体](../../../engine/src/glimmer/hip/glimmer_global_kv_2bit_gfx1101.hpp) で Tree16 の base が 38,401 の場合、冷領域は `ceil((38401−2112)/64) = 568` ブロック、36,352 行。先頭64、直近1,985。base 38,400 なら 567 ブロック、36,288 行。入力長と各ラウンドの base を別に記録する。

<a id="fp16"></a>

## 28 — FP16 Tree16 で隣の Q ヘッドが K/V を一緒に読む

FlashAttention は同じ KV ヘッドに属する Q をまとめてタイルに詰める。Strata では [Tree16 の入口](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip) が `use_vec4` で分岐する。
まず `!cold && is_global && tree_mode && !tree32_mode && packed` の通常の Tree16 検証だけ。`packed` は O 投影の型 18/21。既に `verify_vec4_attention` を使う非 packed の層を対象数に含めない。
[既存の分割関数](../../../engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp) は行の祖先数により境界が変わる。別の行を同時処理すると、同じ wave が担当する過去区間がずれる。

1. 4 wave 版で grid を (32,16) → (16,16)、block=128。群 g の担当は `qh=2g,2g+1`、`kvh=g>>3`。行 m を固定。分岐・深さが違う行の部分和は共有しない。
2. `ordered_attention4` と同じ `prefix=base`、`suffix=popcount(mask[m] & 0xffff)`。合計512未満は wave 0 のみ、以上は従来の `attention_prefix_partition`。同じ順に K と V の uint2 を各 lane で一度ずつ読み、2本の Q で独立に内積・online softmax を更新する。最終 wave がマスク下位ビット順に祖先を処理する。
3. 既存の `merge_attention<4>` は非ゼロ wave が同期後に戻る。既存の呼出し側の早期 return を残して2回呼ぶと2回目のバリアに全員が到達できない。2ヘッド分を別々の LDS 領域（計 `2×3×6×32×4 = 4608 B`）に書き、全員で1回同期してから wave 0 が同じ順に両方を結合し、gate、`store_head128_q8_i8_packed_w32` へ渡す。出力オフセットは物理 g から論理 qh に戻し、`gridDim.y=16` を維持。wave 0 だけが出力する。片方の非有限スコアで他方を飛ばさない。
4. 1層の過去部の論理 K/V 読出しは `32 × 16 × base × 512 B` から半分。base=38,401 なら約 9.38 → 4.69 GiB。ユニーク量は両方 37.50 MiB。64 MiB MALL で吸収される割合は不明。CTA 半減、2組の状態による VGPR 増、バリア増が損失要因。既存の8キー先読みを固定して比べる。変更するなら別の対照を置く。

511/512/513 の境界、鎖・兄弟・深さ混在、ヘッド15/16境界を含めて全組の参照先、packed 値と scale、logits、採択ノードを照合する。読み出しが減ってもラウンドが縮まなければ棄却。

<a id="pf128"></a>

## 29 — 圧縮時の行列積を128行にし、履歴は64行ずつ進める

Transformers は複数行を書き込むとき、上書き前の窓を含む参照範囲を返す。MLX LM は先頭の固定部分を保ち、最初の行に必要な履歴を残す。Strata は古い履歴も別精度で使うので、**同じ位置をどの精度で読むか**まで守る。窓全体の連結コピーは不要。

初回は RX 単体、`cold && use_rotg4`、WMMA 使用可、`p≥2112`、`p mod 64=0`、128 行すべて有効で残容量も十分な入力に限定。先頭から 2,112 までは既存の hot PF64。非整列、残り127以下、末尾パディング、通常生成、Tree 検証では現行の選択を維持する。短い追記を無理に整列させない。

### 先に2組を圧縮し、上書きは各層で二度に分ける

`B=(p−2112)/64` とし、開始時に確定した冷ブロック数と一致することを確認する。
[退避処理](../../../engine/src/glimmer/hip/glimmer_kv_batch.hpp) は FP16 を読み、別領域に圧縮を書くだけ。従って古い2組の圧縮は同時にできる。
一方、128行をまとめてリングに書くと、先の64行が必要な次の64行分の FP16 を壊す。

| 順序 | 操作 | 読める範囲。位置は0始まり、右端を含まない |
|---|---|---|
| 1 | 全13層の K/V で B、B+1 を圧縮 | 元の `[p−2048,p−1920)` はリングに残す。前半が B+1 を圧縮値として読むのは禁止 |
| 2 | 各 Global 層で Q/Gate/K/V を128行投影し、前半だけ正規化・格納 | 前半の行 r=0..63 は sink、冷 `[64,p−1984)`、FP16 `[p−1984,p+r+1)` の順 |
| 3 | 前半 Attention 完了を待ち、後半64行を正規化・格納 | 後半の r=0..63 は sink、冷 `[64,p−1920)`、FP16 `[p−1920,p+64+r+1)` の順 |
| 4 | 後半 Attention 後に変換・O 投影・FFN を128行処理 | 全層と必要な Draft 投影の完了を待ち、次の位置 p+128、冷ブロック B+2 を公開 |

例えば p=2112 で前半の行0は 128..191 を FP16 で読む。128行の先行格納では位置 2176..2239 に上書きされる。両半分で `gridDim.y=64`、論理 base は p と p+64。前半の出力を後半終了まで残す。SWA の39層は通常の128行処理。

### KFD での変更境界

- [実行側](../../../engine/src/kfd_native/strata_glimmer_kfd.cpp) の `prepare_store` は現在 +1 しか許さない。専用の2組版を同一 MEC の先頭に置く。例は grid=(2,64,52)、`plane=z%26`、`block=B+z/26`、`read_head=(64×block)&2047`。従来シンボルは z をそのまま索引にするため流用不可。最後のブロックと確保量を検証。退避完了バリアの後に store を出す。進行中のカーソルと再利用可能な確定値を分け、途中失敗は部分公開せず無効化。未完了のキューは再使用しない。
- [正規化・格納](../../../engine/src/glimmer/hip/glimmer_pf64_batch_gfx1101.hpp) と `emit_cold_attention` に、変更しない p と別の `p+64` 用位置スロットを用意。後半の FP32 ポインタは Q/Gate/out が `64×4096` 要素、K/V が `64×256` 要素ずれる。前半読了と後半上書きの間にも PM4 バリアを入れる。最終層の `kv_out` は **後半の格納後** に切る。最後の logits が要らないタイルでは最終層の Attention 自体を省ける。
- [タイル計画](../../../engine/src/kfd_native/kfd_pf64_prefill.hpp) で熱い64行用と128行用が共用する `pf_slice(2)` を分離。圧縮128用に1スライス追加し、`finish_static` に両方を登録。現在の128行呼出しは `compressed=false` が既定。新しい経路を明示し、`max_prefill_m` の上限だけを外さない。tap の省略範囲も各 IB 専用にし、5層の捕捉と live 行の Draft 投影を確認する。
- 長文で PF64 → PF128 の追加量は SWA `39×64×1024 B = 2.4375 MiB`、FP32 attention 1 MiB、FP32 hidden 1.625 MiB、Tree 時の taps 4.0625 MiB、IB 0.5 MiB。これだけで **9.625 MiB**。別に FFN の融合可否、層 scratch、量子化領域、Draft リング、アラインメントを再計算。`GlobalKv2BitSlabSpec` の固定見積もりだけでは判定しない。

38,401 の新規入力なら先頭33組の後に64行組が567個と1行残る。283対をまとめ、64行1組と末尾1行を維持。ターゲットの入力単位は 601 → 318、退避するブロック数は同じ568。時間短縮率への換算はしない。重みの再読、追加バリア、SWA と GEMM の丸めの差を測る。先に同一の投影値を注入して2回のPF64と KV バイト・行別出力を比較し、その後に行列積を含む品質を評価する。

<a id="recent"></a>

## 30 — 直近リングの全行共通部分を読み分ける

既存 01 の4行×同一ヘッドの CTA を使う。Triton の因果領域の切り分けを、圧縮済み領域に続く FP16 に適用する。
冷領域が生じた後の開始位置を `a=64+64×blocks_for(stored)` とする。4行の可視末尾の最小値を e とし、`[a,e)` だけを共有。通常入力は `end=base+row+1`、Tree は全行 `end=base`。リングの物理 slot は `(t−64)&2047`。境界で二つの連続範囲に分け、各範囲の完全な16行タイルを4 wave で読み、残端は元の順で各自処理する。

16 トークン × 128 次元 × K/V × FP16 = 8 KiB。01 の 16 KiB LDS を最後の読み出しバリア後に再利用する。逆回転と sink 結合を終えてから読む。残り `[e,end)`、Tree の祖先、gate は行ごと。同期は全 wave が通る範囲に限定。全員が同じタイルを読む数と LDS 待ちを記録し、キャッシュに収まる短い区間で悪化すれば採らない。

<a id="pipeline"></a>

## 31 — 復号の待ちが残る場合の先読み

FlashInfer の供給と消費の時間差を参考にする。gfx1101 では通常のベクトルロードを使う。01 の16トークン分の FP32 K/V を現行の LDS 16 KiB に置く。次の同じ KV ヘッドの圧縮 K 1,408 B と V 1,152 B は合計 2,560 B。まず次の K だけをレジスタに先読みし、現タイルの最後の読み終わりを全 wave が確認してから復号・上書きする。次に V の先読みを独立に比較。16トークンに満たない次区間への投機ロードは禁止。

最初・定常・最終タイルを分ける。現行配置は2ヘッド交互なので、各トークンの開始位置を `(2t+kvh)×88` と `(2t+kvh)×72` で求める。16バイト境界を仮定しない。逆アセンブルで load と待機命令の間隔、VGPR、scratch を確認。先読み位置がコンパイラに戻される場合や常駐 wave が減って実効速度を失う場合は中止する。

<a id="split"></a>

## 32 — RotG4 の分割数を決める

[旧案 1C](../../research/RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md) の固定候補を、実際の仕事量で絞る。vLLM の gfx1100 で次元128の目安は `next_pow2(ceil(128/grid_fill))`。上流の grid_fill は要求数×KV ヘッド数。Strata では Q の分担が違う。FlashAttention の「端数を抑えつつ少ない分割を選ぶ」考え方を使い、SM 数や L2 の閾値は移さない。

- 初回は通常生成 M=1、`--dflash2 off` の Global のみ。従来の1ヘッド1 wave なら32 CTA。`S=1,2,4` で32/64/128 CTA。対して 01 の Tree16 は既に128 CTA、PF64 は512 CTA。後二者を並列度だけでさらに分割しない。投機ありの M=1 と Verify の間で別の和順序にならないよう、両者の一致を確認するまで Tree 経路に広げない。
- `B=blocks_for(stored)`。分割 s はブロック `[floor(sB/S),floor((s+1)B/S))`。境界は64トークン単位。先頭と直近は分割しない。B=568 なら S=4 で各142組。B=0 は冷処理なし。
- 各 S を固定したビルドで実履歴ごとの費用を採取。`B<S` の空区間も検査する。実用候補は `S≤B` で分割と結合の合計が小さく、差がばらつき以内なら小さい S。`--ctx` のみで決めない。動的選択は別実験とし、既存のホストが送信前に持つ確定位置から事前構築した IB を選ぶ。位置を知るための GPU 待機は追加しない。IB 複製の費用も含める。

<a id="merge"></a>

## 33 — 分割した冷領域を回転空間で結合する

FlashInfer は正規化した出力と対数和を扱う。ここでは同一の回転基底のまま、各区間から底2の最大スコア m、重み和 l、未正規化の128次元 a を FP32 で渡す。別の dispatch で s の昇順に結合する。空区間は l=0 を必ず書き、読み側は l を見てから m と a に触る。全区間が空なら冷領域を飛ばす。

`m=max(m₁,m₂)`、`wᵢ=2^(mᵢ−m)`、`l=w₁l₁+w₂l₂`、`a=w₁a₁+w₂a₂`。
結合後の a に1回だけ逆 WHT と V の符号復元を適用。sink の状態と結合し、recent を追記し、最後に正規化と gate。分割ごとに正規化した値を上式の a に入れない。実数上の式は同じでも加算順が変わるため、**ビット一致や ΔKLD=0 は仮定しない**。

部分和は `M×32×S×130×4 B`。M=1、S=4 で65 KiB、M=16、S=4 で1,040 KiB。各層で再使用。
[SharedRow の容量計算](../../../engine/src/kfd_native/kfd_shared_row_attn.hpp) は圧縮 Global を除外し、[層バッファ](../../../engine/src/kfd_native/kfd_pf64_prefill.hpp) は部分和用拡張に失敗すると小さくなる。実確保サイズ、Q/Gate の寿命、`part_o/m/l` の各上限を検証する。既存の結合カーネルを回転空間にそのまま使わない。B=0,1,S−1,S,S+1、極端なスコア、空領域を NaN で汚したケース、同一強制入力での最大 KL を確認する。

<a id="cancel"></a>

## 34 — 切断された SSE の入力処理を止める

[HTTP 側](../../../engine/src/kfd_native/kfd_http_server.hpp) はチャット・テキスト双方で空の delta を受けると、既定5秒周期で SSE コメントを送れる。
[run_generation](../../../engine/src/kfd_native/strata_glimmer_kfd.cpp) は Prefill ループで通知せず、最初の出力片まで送信失敗を検知できない。サーバーは同時に1要求を処理するため、次の利用者にも待ちが発生する。

1. Enigma の進捗時中止を移す。最初は単体の SSE に限定。各タイルの target fence、関連する Draft 投影の完了を確認してから `on_delta(空文字列)` を呼ぶ。最終タイルでも最初のトークン公開前に確認する。空文字を tokenizer・stop matcher・usage に通さない。非ストリームと CLI の結果は変えない。
2. 書き込み失敗で `client_ok=false`、入力中止を正常終了や GPU 障害と区別する。未送信の ID・終了チャンクを作らない。TCP の受信側 EOF だけでは送信先の消失と断定しない。切断が送信成功に見える場合や [send_all](../../../engine/src/glimmer/glimmer_serve_sse_utils.hpp) の送信待ちも計測。5秒以内の中止は保証しない。
3. 初回は途中のタイルを次回の再利用対象にしない。`first_prefill_offset` が古い Draft 履歴の投影を省くため、完了した target の長さだけでは再開できない。書込済みなら現用の prefix、retained、要求固有の履歴と冷ブロック数を無効化し、次要求は位置0から上書きする。圧縮時は `glob_kv_bytes=0` で [ChatParkPlan](../../../engine/src/kfd_native/kfd_chat_park.hpp) が空になる。クリア済みとは扱わず、未来の無効行を読まないことを検査する。保証できなければ同じ状態を再使用しない。
4. キュー timeout や DMA 失敗は中止成功に変換しない。新しい要求を受けず、ワーカー完了前に解放しない。35 の復元は独立に検証してから加える。

SSE の両 API で、切断なし、直後の RST、書込み半閉じ、keepalive 無効、stop 一致、最後の投影中の離脱を比較。中止済み要求の余分な処理行数、次要求を送ってから最初の **非空本文** までの時間と ID 一致を記録。role やコメントの到着を TTFT にしない。

<a id="system"></a>

## 35 — 同じシステム指示のためにリングだけを保存する

Enigma はシステム指示の終了位置でチェックポイントを維持する。Strata の既存 02 は別会話全体、09 は編集・再生成向け。今回は **同じ指示で毎回違う質問** を受ける場合に限定する。単体の FP16・row prefill・Tree16 または Draft なし。圧縮、異なる先頭、ファイル保存、再起動をまたぐ復元は対象外。

- [ChatPromptCache](../../../engine/src/glimmer/glimmer_chat_prompt.hpp) が持つ先頭 system メッセージの EOT 直後の ID 数を P とする。BOS 込み。最初は1件、P≥1,024 を比較開始の仮説とする。文字列の長さや区切りの検索で代用しない。完全な先頭 ID 列、モデル・tokenizer・テンプレート・アダプター世代、KV 配置、利用者の共有範囲が一致するときだけ復元可能とする。共有範囲を特定できないサービスでは有効にしない。
- P でタイルを切り、余分な物理書込み末尾も記録。`Df2ContextProjection::first_prefill_offset` の判定をこの区間だけ prompt_end=P にし、[Draft の窓](../../../engine/src/kfd_native/kfd_df2_wave_bc.hpp) を確実に作る。全投影を待って、ターゲット SWA と [Draft の KV](../../../engine/src/kfd_native/kfd_df2_speculative.hpp) を物理配置ごと GTT に保存。現行の退避上限内で1枠を共有し、上限0なら無効にする。全体退避が同じ GTT に書き始める前にシステム保存を失効させ、逆方向も同様に扱う。初回は同期コピー。
- Global は線形で `[0,P)` が残り続ける間だけ参照する。P 未満への書込み、別会話の復元、clear、モデル変更、途中失敗の **前** に参照を無効化。追記でも変化する通常の cache_generation とは別に先頭が上書きされた世代を管理。Global を上書きした後は ID が再一致しても復活させない。
- [LiveSwaReuse](../../../engine/src/kfd_native/kfd_serve_prefix.hpp) で現用の方が同等以上ならコピーを省く。復元時は CQ release、SDMA fence、両リングの有効範囲を確認し、P と先頭 ID だけを新世代で公開してから残りを再計画する。保存前後のパディングは採択トークンに数えない。
- 論理コピー量は片道 `39×1024×target_capacity + 5×4096×draft_capacity` B。例として容量 2560/2304 なら 97.5+45=142.5 MiB。全体保存に含まれる Global `13×1024×P` B は P=32,768 で416 MiB。省けるのは転送・退避 RAM であり、GPU 常駐量は変わらない。実測にはアロケータの丸めも入れる。

同じ指示＋質問 A→B→C、A への追記、先頭1 ID 差、別指示を挟んで戻る場合、長い質問で Draft が窓外になる場合を試す。初回の追加投影、保存、復元、全ミスを含めた合計時間で判断。再利用ごとの節約時間が正なら、初回追加費用を超えるのに必要な再利用回数も示す。

<a id="measure"></a>

## 実機での比較手順

[ビルドとモデルの指定](../../KFD_RX7800XT.md) に従い、リポジトリ直下で `MODEL`、`DRAFT` を設定する。`PROMPT` は既知の同一入力ファイル。以下は **現行バイナリの経路確認**。各ログの Prompt IDs が BOS 込み38,401件かを検査する。入力に機密を含めない。

```bash
set -euo pipefail
exe=./build-kfd-native/strata-glimmer-kfd
common=(--model "${MODEL:?}" --dflash2-model "${DRAFT:?}" --dflash2 tree --gpu2 off
        --ctx 262144 --kv-2bit --hsaco-dir build-kfd-native-hsaco/hsaco)
out=$(mktemp -d)
git rev-parse HEAD > "$out/revision"
sha256sum "$exe" "$MODEL" "$DRAFT" "${PROMPT:?}" build-kfd-native-hsaco/hsaco/*.hsaco > "$out/hashes"
for n in 279 280; do
  "$exe" "${common[@]}" --prompt-file "$PROMPT" --max-tokens "$n" > "$out/$n.log" 2>&1
  awk '/Prompt IDs/ { ok=($3=="(38401):") } END { exit !ok }' "$out/$n.log"
  grep -E 'Global KV budget=|cold_stream=|cold blocks after prompt=' "$out/$n.log"
done
grep -q 'compressed=0' "$out/279.log"
grep -q 'cold_stream=1 codec=rotg4:k5v4' "$out/280.log"
printf 'Logs in %s\n' "$out"
```

279/280 は経路確認にだけ使う。性能比較の A/B では生成上限も同じにする。28 は FP16、01/29〜33 は圧縮を固定する。32 は Draft 引数を除き `--dflash2 off`。29 は対照・候補とも `--prefill128` を明示し、対照の上限64と候補の実際のタイル数を確認する。現行 `--profile-pf` は `!compressed` でしか時刻を挿入しない。先頭の hot タイルを圧縮区間の代表値にしない。

- **経路別の時間**を取る後続実験では、実際の Tree ラウンド上で層種別・出力型別に区間を分ける。QK 正規化、Global Attention、変換・再量子化、SWA を分離し、計測なしの通常生成でも同じ傾向か確かめる。検証リプレイの禁止条件は維持する。
- **会話**は `"$exe" "${common[@]}" --serve --host 127.0.0.1 --port 18080` で34の圧縮ケースを確認。35 と 34 の FP16 対照は `--kv-2bit` を外し、収まる `--ctx` に変更して同じ一組を測る。通常追記と切断・新規質問を分け、再利用 ID 数、再計算行数、送受信量、TTFT、全要求の合計を残す。
- **合否**は [実験規約](../../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) と [棄却例](../../RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) に従う。同じドライバ、クロック、表示構成、モデル、プロンプト、生成条件で A/B/B/A を反復。8K、38,401、120K のうち各経路に入る長さを使い、日本語・コード・長文検索を含める。入力全体と確定 tok/s、採択長、ピーク VRAM/RAM、swap、誤差と失敗例を `docs/bench-results/glimmer-ports-<日付>/<ID>/` に記録する。
- **採用条件**は Wave32、scratch 0 B、LDS ≤32 KiB、VRAM 上限内（ヘッドレス15,872 MiB、表示あり15,360 MiB）、KLD ≤0.006、Needle 3/3、意図しない SSD 退避と swap 0 B、安定性と実用課題の品質維持。圧縮の品質は非圧縮基準とも照合する。実測のばらつきを超えない候補は保留。

### 設計時の CPU 照合範囲

`304023aa4` のヘッダーを C++23 で読み、FP16 上限と `attention_prefix_partition`（prefix 0〜65,535、祖先数1〜16、計1,048,576通り）の区間被覆を確認した。
別途、位置番号を格納値とするリングで、開始位置 `2112+64i`（i=0..31）の全128行について、各半分の格納後に参照する FP16 列と期待する絶対位置列が一致した。上限458,752までの整列した7,134開始位置で、52個の z が2組×26面を一度ずつ覆うことを確認した。
B=0..7,135 と S=1,2,4 の21,408通りで分割の被覆と最大幅を照合し、空状態を含む24例でスカラーの結合式を倍精度の直接計算と比較した。これらは添字と数式の検査であり、GPU の同期、命令順、FP32 の誤差、実機速度は後続の検証対象。
