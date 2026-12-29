# NemoChonk Nano 95B A7B の KFD 実重み検査

RX 7800 XT（gfx1101）と RTX 3060 12 GiB（sm_86）を使う Ubuntu 向け。現時点の実行範囲は GGUF の検査、配置計算、選択した専門家の up → 活性化 → down と合算です。テキスト生成、全重みの常駐、モデル全体の速度と品質は未検証です。既存の合成応答サーバーは使いません。

## 最初に試すファイル

[ISTA-DASLab の GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) の `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` を基準とします。同配布元の公開 5 課題平均は IQ3_XXS が 85.69、IQ3_S が 85.76 です。小差のため、まず約 2.75 GiB 軽い方を使用します。日本語の品質は別途確認が必要です。

[CreeJee Derisked](https://huggingface.co/CreeJee/NemoChonk-Nano-95B-A7B-Unified-GGUF/tree/main/Derisked) は思考の短縮を狙って重みを変えた派生版です。思考を含む同一のトークン予算で、正答率、完答率、正解までの時間を比べます。別モデル間の差と同じモデルでの実装誤差は別々に記録します。

| テキスト GGUF | 全重み GiB | RX 単体時の RAM 上の重み GiB | 2 枚時の RAM 上の重み GiB | RX と RTX に置く専門家数 | CPU 検査ブロック |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSQ-RCO IQ3_XXS | 34.45 | 21.45 | 10.95 | 4,258 + 4,978 | 4 |
| GSQ-RCO IQ3_S | 37.20 | 24.20 | 13.71 | 3,874 + 4,590 | 3 |
| Derisked GSQ-RCO IQ3_S | 41.12 | 予算超過 | 17.62 | 3,258 + 4,251 | 12 |

表は配布ファイル先頭 32 MiB にある各 1,048 テンソルを使った計算です。既定の上限は順に RX 15 GiB、RTX 11 GiB、RAM 28 GiB。そこから実行用にそれぞれ 2、0.5、2 GiB を仮に確保します。ヘッドレス時は `--headless` で RX の上限を 15.5 GiB に変更できます。実際の空きが少ない場合は `--rx-mib`、`--rtx-mib`、`--ram-mib` で下げてください。コンテキスト長によって KV などの必要容量は変わります。

[本家 Strata の ncx](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/nemochonk/ncx) の利用頻度表に従って 28 × 512 個の専門家を優先順に並べ、up と down を対にして RX、RTX、RAM に一度ずつ割り当てます。表示する `prior_share` は本家の事前分布に占める割合で、対象プロンプトでの実測ヒット率は未確認です。派生版では分布が変わる可能性があります。利用頻度表のライセンスは [MIT](../LICENSES/MIT.txt) です。

## GPU がなくてもできる検査

リポジトリ直下で実行します。CMake、C++23、Ninja、pkg-config、libpcre2-dev が必要です。MODEL は手元の完全なファイルを指定します。モデルの取得や書き換えは行いません。

```bash
MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf
B=build-nano-kfd
cmake -S engine/src/kfd_native -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" -j 4 --target strata-nemochonk-kfd nano_board \
  test_nemochonk test_nemochonk_fold test_nano_expert test_nano_board
ctest --test-dir "$B" --output-on-failure
"$B/strata-nemochonk-kfd" --model "$MODEL" --rx-only
"$B/strata-nemochonk-kfd" --model "$MODEL" --host-check 4
```

`--host-check` は指定ブロックの ID 0〜9 の重みを読み、固定 BF16 入力で計算します。Wave32 と同じ加算順を CPU で再現し、別の逆量子化処理と FP64 累積を使った結果と比較します。固定係数で合算した 768 要素も検査します。選択 ID と係数は検査用で、モデルが実際に選んだルーティング結果ではありません。

対象は 40 ブロックの単一ファイルで、専門家の対応形式は IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、MXFP4 です。Unsloth UD-IQ3_XXS のヘッダーは読めますが、専門家に Q3_K と Q2_K が混在するため KFD 検査は停止します。内蔵 MTP、別配布の MTP、画像プロジェクターは対象外です。

## 実機の数値照合

AMDGPU 対応 Clang、LLD、CUDA の nvcc を使います。必要なら CLANG、LLD、NVCC を絶対パスで指定します。スワップを無効にし、他のモデルをアンロードします。AMD 側はオフライン HSACO を読み、KFD から PM4 で投入します。NVIDIA 側は CUDA Driver API で cubin を読み込みます。

```bash
bash engine/src/kfd_native/nano_expert_build.sh "$B/kernels" both
"$B/test_nano_board" "$B/kernels/nano_expert.hsaco"
for which in 0 top10; do
  "$B/nano_board" --model "$MODEL" --block 4 --expert "$which" \
    --hsaco "$B/kernels/nano_expert.hsaco" --cubin "$B/kernels/nano_expert.cubin" || break
done
```

最初の検査は同じ専門家を両方のカードで個別に計算します。次は上表の既定予算で ID 0〜9 の処理を分担し、RTX の担当分と RX の担当分を並行して実行します。RX は検査用の重みをホスト共有メモリ（GTT）から読みます。RAM 割り当て分も RX が担当し、ホストで元の選択順に合算します。各行と合算後の結果で許容差は `1e-5 + 1e-4 × |参照値|`。両方のカードを使えない場合や数値不一致は失敗です。検査には初期化と重みの読み込みが含まれるため、所要時間を推論速度に換算しないでください。

次の実機検証はこの 2 コマンドと本家 ncx の同じ入力での中間値照合です。GPU 常駐化、GDP・DSA と全層の接続、logits と実テキストの検証後に、同一 GGUF で単体と混成を交互に比較します。KLD ≤ 0.006、Needle 3/3、安定性、意図しない SSD 利用と swap が 0 B の場合だけ高速化を採用します。
