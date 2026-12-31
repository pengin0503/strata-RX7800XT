# Mistral 5 Nano 95BをStrata Desktopで開く

Strata Desktopの**カスタムモデルAPI**に、同じPCで実際のGGUFを読み込んだ `llama-server` を接続します。Qwen4 Swiftのネイティブ設定はそのままです。NanoのGGUFをStrataの「ローカルモデルとしてインポート」する方法ではありません。

重みのダウンロードを待つ間は、[Nanoのカーネルだけを実機で検査](NEMOCHONK_BOARD_NO_WEIGHTS.md)できます。

## 用意するもの

- [NemoChonk対応を含むllama.cpp](https://github.com/ggml-org/llama.cpp/pull/35028) の `llama-server`。RX 7800 XTで使うなら、Ubuntuで [HIP対応ビルド](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/docs/build.md#hip) を用意します。gfx1101を明示する場合は `-DGGML_HIP=ON -DGPU_TARGETS=gfx1101` を指定します。
- そのビルドで読み込める**入手済みのNano GGUF**。分割版は全シャードを同じフォルダーに置き、先頭の `-00001-of-XXXXX.gguf` を指定します。全シャードを正しい名前のシンボリックリンクで並べる方法も使えます。ランチャーはモデルのダウンロードや変換を行いません。将来のSwift GGUFも、その量子化形式をllama.cppが読めることが条件です。

## 起動と接続

先にQwen4をアンロードし、VRAMとRAMを空けます。Strataリポジトリを開いた端末で次を実行してください。

```bash
python3 scripts/nemochonk_desktop_real.py \
  --llama-server /absolute/path/to/llama-server \
  --model /absolute/path/to/NemoChonk-Nano.gguf
```

1. `llama-server` のモデル読み込みが終わるまで待ちます。
2. Desktopで **設定 → モデル → モデルプロバイダーを追加 → カスタムモデルAPI** を開きます。
3. 表示名に「Mistral 5 Nano」、ベースURLに `http://127.0.0.1:18088/v1`、プロトコルに **OpenAI Chat Completions**、推論形式に **プロバイダーの既定値（Provider default）** を選びます。APIキーは空欄で構いません。
4. **利用可能なモデルを取得**して `nemochonk-nano-95b` を追加し、適用します。チャットのモデル一覧から選択します。

サーバーはこのPCからだけアクセスできます。終了は起動した端末で Ctrl+C。ポートが使用中なら `--port` を指定し、Desktop側も同じ番号にします。

初回は2,048トークン・同時実行1件で開始します。VRAMへの配置量は `--gpu-layers`（既定はllama.cppの自動設定）、最初の何GGUFブロックのMoE重みをCPUに置くかは `--cpu-moe-layers` で調整できます。スワップが有効な場合は起動しません。**Nano 95Bが手元のVRAM＋RAMに収まることや、RX 7800 XT／RTX 3060での速度は未確認です。** まずテキストで確認し、長文・画像・内蔵MTP・混在GPUはこの手順の検証対象外です。旧ネイティブサーバーのデモ応答やメモリ試算は実推論の根拠にできません。

## 実機でモードを切り替える

モデルを読み込む前に、同じバイナリから使用可能なGPUを確認できます。

```bash
python3 scripts/nemochonk_desktop_real.py \
  --llama-server /absolute/path/to/llama-server --list-devices
```

- RX 7800 XTだけで試すときは、表示されたIDを `--device` に指定します（例は実機の列挙結果に置き換えてください）。
- 2枚とも同じバイナリで見える場合だけ `--device ID1 --device ID2 --tensor-split 16,12` を選べます。連続したレイヤーを分ける設定で、比率は相対値です。VRAMを一つに見せたり、AMDとNVIDIA間の直接転送を保証したりするものではありません。
- [llama.cpp #35052](https://github.com/ggml-org/llama.cpp/pull/35052) 以降と、MTPテンソルを内蔵したGGUFの両方が揃えば `--builtin-mtp` で試せます。最初はオフのまま動作確認し、同じモデル・プロンプトで個別に比較してください。別のドラフトモデルは読み込みません。

起動後に、ローカルの実モデル出力を計測できます。SSEが途中で切れた、トークン数が取れない、またはスワップを確認できない試行は成功になりません。HTTPだけではGPU配置は検証できないため、サーバーの起動ログも合わせて残してください。初回と反復のTTFTは常に分けて表示します。キャッシュ倍率は、同じ入力長で初回ミス・反復ヒットを確認できた場合だけ表示します。キャッシュのトークン数が取れない場合は、ミスではなく未確認です。

```bash
python3 tools/bench_nemochonk_rx7800xt.py --strict-live \
  --base-url http://127.0.0.1:18088/v1 --model nemochonk-nano-95b \
  --effort low --runs 3 --max-tokens 256
```

## 接続のスモークテスト

入手済みの小さなテキストGGUFで、本物のllama.cppの重み読み込みから、Desktopホスト経由のモデル一覧取得・チャット出力まで確認できます。テストが使うプロファイルは一時ディレクトリです。NanoのGPU性能を測るものではありません。

```bash
STRATA_NANO_TEST_LLAMA_SERVER=/absolute/path/to/llama-server \
STRATA_NANO_TEST_GGUF=/absolute/path/to/small-text.gguf \
node --test app/host/tests/nemochonk-desktop-live.test.mjs
```

### Optional memory controls

On a compatible llama-server, `--kv-type q8_0` sets both K and V to Q8_0
(`f16`, `bf16` and `q4_0` are also accepted). Use the same model and prompt
to compare quality with the default; support depends on the server/backend.
To bound prompt workspace independently of the total context, for example,
pass `--ctx 8192 --prefill-batch 512 --prefill-ubatch 64`. The second
batch is the physical microbatch, not a limit on the number of generated
tokens. Both controls are opt-in; no change to swap or SSD policy.
Split GGUF inputs are checked as one tensor directory before the server
starts. Select the first shard, with all siblings in the same directory.
