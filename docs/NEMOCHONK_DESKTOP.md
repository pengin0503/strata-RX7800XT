# Mistral 5 Nano 95BをStrata Desktopで開く

Strata Desktopの**カスタムモデルAPI**に、同じPCで実際のGGUFを読み込んだ `llama-server` を接続します。Qwen4 Swiftのネイティブ設定はそのままです。NanoのGGUFをStrataの「ローカルモデルとしてインポート」する方法ではありません。

## 用意するもの

- [NemoChonk対応を含むllama.cpp](https://github.com/ggml-org/llama.cpp/pull/35028) の `llama-server`。RX 7800 XTで使うなら、Ubuntuで [HIP対応ビルド](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/docs/build.md#hip) を用意します。gfx1101を明示する場合は `-DGGML_HIP=ON -DGPU_TARGETS=gfx1101` を指定します。
- そのビルドで読み込める**入手済みのNano GGUF**。分割版は全シャードを同じフォルダーに置き、先頭の `-00001-of-XXXXX.gguf` を指定します。ランチャーはモデルのダウンロードや変換を行いません。将来のSwift GGUFも、その量子化形式をllama.cppが読めることが条件です。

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

## 接続のスモークテスト

入手済みの小さなテキストGGUFで、本物のllama.cppの重み読み込みから、Desktopホスト経由のモデル一覧取得・チャット出力まで確認できます。テストが使うプロファイルは一時ディレクトリです。NanoのGPU性能を測るものではありません。

```bash
STRATA_NANO_TEST_LLAMA_SERVER=/absolute/path/to/llama-server \
STRATA_NANO_TEST_GGUF=/absolute/path/to/small-text.gguf \
node --test app/host/tests/nemochonk-desktop-live.test.mjs
```
