# 量子化候補の選定と最適化の品質ゲート

参照したのは [OptiQ](https://github.com/srose69/optiq) の、実際の入力で層の出力を比べ、誤差の大きいトークンも評価するという考え方。Strata の GGUF リーダーと既存の KLD 計算を使った独立実装で、OptiQ のコード、データ、探索器は含まない。[ライセンス](https://github.com/srose69/optiq/blob/main/LICENSING.md) 参照。

## 1. どのテンソルにビットを使うか

同じモデルの異なる量子化ファイルを用意する。分割 GGUF はそれぞれ指定のテンソルを含むシャードを渡す。NumPy とリポジトリ内の gguf-py を使用する。

```bash
python3 tools/quant_tail.py --reference ref.gguf \
  --candidate q4.gguf --candidate q6.gguf --candidate q8.gguf \
  --tensor token_embd.weight --tokens-file calibration.ids --max-bytes 1200000000

python3 tools/quant_tail.py --reference ref.gguf \
  --candidate q4.gguf --candidate q6.gguf \
  --tensor blk.12.attn_output.weight --activations attn_output_input.npy \
  --max-tail 0.08
```

- 埋め込みは空白またはカンマ区切りの ID 列から行を引く。同じ ID の出現回数を維持する。
- 射影は参照モデルで当該行列に**実際に渡した入力**を浮動小数点の `[トークン数, 入力幅]` で保存して渡す。例えば PyTorch では対象の Linear の forward pre-hook で `x = args[0].detach().float().cpu()`、`np.save(path, x.reshape(-1, x.size(-1)).numpy())` とする。複数回呼ばれる場合はサンプルを結合する。一般の残差ダンプをそのまま使うと正規化やゲートが欠ける。Strata 本体への収集フック追加は不要で、ツール自身は入力を収集しない。
- MoE は `--expert 7` のように対象を指定し、その expert に届いた入力だけを使う。容量は全 expert 込みのテンソル本体。選定結果はその expert に限る。ルーティング変更や expert 間の誤差相殺は捉えない。
- 候補と参照の出力差の L2 ノルムを位置ごとに求め、参照出力の L2 ノルムの二乗平均平方根で割る。全位置で共通の尺度を使い、無信号の参照はエラーにする。上位 1% 平均、上位 10% 平均、全体 RMS の順で小さい方を優先し、同点なら小さいテンソルを選ぶ。`--max-bytes` はサイズ上限。`--max-tail` を指定すると上位 1% 平均が上限以下の中で最小容量を優先する。数値は使用例で、モデル固有の推奨値ではない。
- JSON の `selected` はそのテンソルの採用候補ファイル。GGUF の書き換えやランタイムへの自動適用は行わない。候補なしは null と終了値 1、入力エラーは 2。テンソル名・形状・アーキテクチャが一致しても、同じ学習済み重みから作られたかは別途確認する。

## 2. 推論の分布が変わる位置を検出する

量子化選定用と検証用のデータは分ける。最適化の A/B は重みを、量子化の比較は実行設定を固定する。日本語・コード・推論など同じケース名を全候補に用意する。比較する各行について語彙の順序と入力履歴が同じことが前提。ダンプには履歴が含まれない。

```bash
python3 tools/verify_kld_gate.py --format headered --baseline ref/ \
  --candidate q4=q4/ --candidate q6=q6/ --out-json quality.json \
  --max-tv-cvar-1 0.02 --max-confident-flips 0 --fail-on-reject
```

`strata generate` の非投機経路では、共通の `--tokens-file case.ids --max-new 1 --dump-logits ref/ja.logits` を使い、各候補も出力先だけ変えて同じ入力で測定する。参照モデルが生成した回答上で比較する場合は、先に参照だけを greedy 生成し、その標準出力から以下のように case.ids を作れる。

```bash
awk '/^prompt  :/ {for (i=3;i<=NF;i++) print $i}
     /^output  :/ {for (i=3;i<NF;i++) print $i}' ref-generation.log > case.ids
```

1 回分の完全な出力を使う。最後の回答トークンは予測対象なので入力から除く。プロンプト末尾の行が回答の最初の予測で、レポートはプロンプト内の行も含む。候補ごとに自由生成すると、最初の分岐以降は同じ条件で比較できない。長い系列では同じ `--logits-stride` で間引けるが、未観測位置は保証できない。1 行だけのダンプでは両方の上位平均がその 1 行の値になる。追加上限を使う場合、ヘッダーなし入力には `--format raw --vocab-size N` が必要。投機実行の LOGS/SLOG は対象外。

- 既定は各ケースの最大 KLD で合否を決める。追加上限はそれぞれ明示した場合だけ適用する。上の値は例。まず上限なしで現行版の反復測定と既知の劣化例を比較し、独立の検証前に上限を固定する。
- TV は全語彙の確率差の絶対値和の半分。CVaR 1% と 10% は TV が大きい側の平均で、境界位置は割合に応じて重み付けする。150 行の 1% なら最大値と次点の半分を足して 1.5 で割る。
- 参照の 1 位と 2 位の確率差が 5 ポイント以上の位置で 1 位が入れ替わると confident flip と数える。これは本ツールの定義。最初の逆転（確信度を問わない）と最大 TV の行番号は 0 始まり。
- `summary.quality_ranking` は通過候補を、確信度の高い逆転の総数、ケース別 CVaR 1% の最大値、同 10%、全逆転数、平均 KLD、最大 KLD、名前の順で並べる。ケースの反復数が揃わない場合は null。1 件でも棄却されれば `--fail-on-reject` で終了値 1 になる。

いずれも参照への忠実度の指標。実タスクの正解率・速度・メモリと [採用条件](../AGENTS.md) を別に確認する。KLD 単独より良い選定ができるかは、同じ容量条件で両方式が異なる候補を選んだケースを保留データと実機で比較する。

参照回答の再生、A/A のばらつき、信頼区間、速度・容量を含む Pareto 比較は [品質診断ツール](QUALITY_ADVISOR.md) で自動化できる。Native IQ の投機実行にも対応する。
