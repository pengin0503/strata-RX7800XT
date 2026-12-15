# Swift Qwen4 の推論レベルを、モデルのテンプレートどおりに渡す

公開 Swift Qwen4 IQ3_XXS の tokenizer は `qwen4`、chat template の
対応レベルは off / low / high / xhigh、未指定は high。
従来の Qwen3.8 互換変換は high を xhigh に変え、medium を未サポートの
まま渡していた。medium を既定値にした場合も、API で生成前に失敗する。
このテンプレートでだけ、medium をモデル本来の既定 high として扱う。
明示した high と xhigh は別のまま。旧テンプレートや
pretokenized ID を直接渡すネイティブ実行の既定動作は変えない。

CI 用の小さな合成テンプレートとは別に、次の手順で同じ HTTP テストを
公開モデルの実語彙・実テンプレートで流せる。モデル重みの取得は不要。
OpenAI Chat/Responses と Anthropic Messages がエンジンに渡すプロンプトを
模擬エンジンで確認する。モデルが生成した回答の品質や GPU 性能の評価ではない。

```bash
sha=6e756eda6afacf513878395e435ba72364288f1d
base=https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF
file=Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
header=$(mktemp)
trap 'rm -f "$header"' EXIT
curl -fLS --max-filesize 11006688 --range 0-11006687 \
  "$base/resolve/$sha/$file?download=true&header_bytes=11006688" -o "$header"
echo "d2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61  $header" | sha256sum -c
STRATA_TEST_SWIFT_QWEN4_HEADER="$header" python3 -B -m unittest terminal.serve.test_effort_paths
```
