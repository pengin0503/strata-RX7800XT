# Q8 PLEの既存fitを二次精緻化する案（不採用）

本線 30e5bd8110b21dd8b5b6501cbe355b1515afb0f5 の q8_0-project-fit を対照とした。既存の32値ブロック・FP16スケール・int8コードを変えず、逆順に1回だけ近傍を探索した。候補ごとに FP32 / BF16-RNE の raw・K・V の6 SSEが一つも増えない場合だけ進み、相対改善率の和で候補を比較。最後にシリアライズされる値を復元して再確認した。元の136 B/行は同じ。エンジン・エンコーダへの実装は行っていない。

[frozen-rule.txt](frozen-rule.txt) に先に固定した条件を保存した。校正チャネルは過去と同一 K/V 各512列（転置前は出力行）、校正の動作確認には過去の512 PLE行のみを使用。6シャード384行と非重複の出力チャネルは本候補の固定後に一度だけ全件評価した。384行は過去のv1評価パネルとの比較用であり、本研究全体で初めて使用するデータという意味ではない。ルールファイルの評価前SHA-256: 48e65f3182a74e07705b28d937c5f88de967afae153ad34e4decb0492820d7fd。

| 384行全件 | 既存v1 SSE | 候補SSE | SSE減少率 |
|---|---:|---:|---:|
| FP32 raw | .07118981 | .07096930 | 0.3098% |
| FP32 未使用 K | .01257650 | .01256185 | 0.1165% |
| FP32 未使用 V | .01612117 | .01610821 | 0.0804% |
| BF16-RNE raw | .07728014 | .07667199 | 0.7869% |
| BF16-RNE 未使用 K | .01363654 | .01357793 | 0.4299% |
| BF16-RNE 未使用 V | .01742913 | .01734303 | 0.4940% |

71/384行のシリアライズ済み表現が変わった。校正全6 SSEでは悪化0行。未使用 K/V の個別SSEは FP32 で31/31行、BF16で27/28行が増加し、ヘッド14の BF16 K 合計は0.56%悪化した。採用閾値（未使用K/V各0.10%以上改善、かつ最低1指標1.0%以上改善）を両方とも満たさなかった。閾値の緩和、パネル除外、追試からの方式選択はしていない。実モデルの出力・長文品質・GPU速度は評価していない。

## 再現

既存の [projection fit 資料](https://github.com/pengin0503/strata-RX7800XT/blob/30e5bd8110b21dd8b5b6501cbe355b1515afb0f5/docs/research/swift_ple_projection_fit_2026_12_15.md) と [weight-only fit 資料](https://github.com/pengin0503/strata-RX7800XT/blob/c5021102aa1e71172a285acd1843225dafaccba7/docs/research/swift_ple_q8_fit_2026_12_15.md) にある固定リビジョンとHTTP 206範囲だけを使用する。全モデルは不要。後者の上から4行を ple.0.bin ～ ple.3.bin、下4行を held.5.bin / held.63.bin / held.79.bin / held.127.bin とする。前者の新規6パネルを r2/fresh.<n-gram shard>.bf16 とし、K/Vの4範囲は r2/key.<0〜3>.<0=校正,1=未使用>.bf16 および r2/value.<0〜3>.<0=校正,1=未使用>.bf16 とする。各ファイルの期待サイズは、PLE行が16,384 B、K/Vチャネル範囲が524,288 B。スクリプトはファイルを読み取るだけで量子化済みモデルを出力しない。

```sh
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
python3 docs/research/swift_ple_projection_refine_2026_12_15/replay.py \
  --data /PATH/TO/SLICES --panel calibration
python3 docs/research/swift_ple_projection_refine_2026_12_15/replay.py \
  --data /PATH/TO/SLICES --panel holdout
```

未使用384行のペイロードSHA-256（順序不変）:

- v1: b9e31ef67934fb25217ee889a40513d3cada03e4740f630ad7e9e3c4d4f48f42
- 候補: 144831eac452736352763419e331b4fd6f90e48d38c5d6ea3e5b1668be7512d2
