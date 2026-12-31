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

初回は2,048トークン・同時実行1件で開始します。VRAMへの配置量は `--gpu-layers`（既定はllama.cppの自動設定）、最初の何GGUFブロックのMoE重みをCPUに置くかは `--cpu-moe-layers` で調整できます。使用中のスワップがある場合は起動しません。設定済みでも使用量がゼロなら起動でき、計測中のページングは厳格ベンチで検出します。これはOS全体のスワップ禁止を強制する機能ではありません。**Nano 95Bが手元のVRAM＋RAMに収まることや、RX 7800 XT／RTX 3060での速度は未確認です。** まずテキストで確認し、長文・画像・内蔵MTP・混在GPUの実機速度・品質は未検証です。旧ネイティブサーバーのデモ応答やメモリ試算は実推論の根拠にできません。

## 実機でモードを切り替える

モデルを読み込む前に、同じバイナリから使用可能なGPUを確認できます。

```bash
python3 scripts/nemochonk_desktop_real.py \
  --llama-server /absolute/path/to/llama-server --list-devices
```

- RX 7800 XTだけで試すときは、表示されたIDを `--device` に指定します（例は実機の列挙結果に置き換えてください）。
- 2枚とも同じバイナリで見える場合だけ `--device ID1 --device ID2 --tensor-split 16,12` を選べます。連続したレイヤーを分ける設定で、比率は相対値です。VRAMを一つに見せたり、AMDとNVIDIA間の直接転送を保証したりするものではありません。Gen3 x4 OCuLinkではレイヤー境界で転送する方式を優先し、層ごとの他GPUとの往復は増やさないようにします。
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


## 実機に合わせた配置の事前確認

同じローカルバイナリが両方のGPUを列挙する場合、空きVRAMからレイヤー
分割の相対比を算出できます。次は **起動しない** コマンドです。IDは実際の
`--list-devices` 出力に置き換えます。

```bash
python3 scripts/nemochonk_desktop_real.py \
  --llama-server /absolute/path/to/llama-server \
  --model /absolute/path/to/Nano.gguf \
  --device ROCm0 --device CUDA0 --auto-split --reserve-mib 2048 \
  --fixed-placement --gpu-layers all --plan
```

ここでの予約量は比率計算だけで、VRAMの上限を強制するものではありません。
JSONの `argv` は実際の起動オプション、`exact_wire_extent` は既知の
ワイヤー型のテンソル範囲を検査できたかどうかです。新しい型は格納位置を
検査した上で、実際のデコーダ対応をバックエンドに委ねます。モデル名・
量子化名による固定リストは用いません。`--plan` を外すと実行します。
`--fixed-placement` は対応ビルドに `--fit off` を渡し、自動配置変更を
無効にするための明示オプションです。`--no-mmap` は通常のファイル
マッピングを避けて全重みの読み込みを先行させたい場合だけ選びます。
RAM容量不足が起きやすくなるため、既定ではありません。CUDA unified memory
への環境変数による暗黙フォールバックはランチャーが除去します。

ネイティブ Strata は AMD KFD / NVIDIA CUDA を優先し続けます。この外部
llama-server 経路は実モデルを早期に利用する選択肢です。上流 v0.2.48 NCX の
単一CUDA/HIP実行・同一CUDAランタイム内のpeer分割やVMMは、異種KFD/CUDA間の
直接転送を保証するものではないため代用として起動しません。

短時間の比較では `--strict-live --stop-on-invalid` で、ストリームやスワップ
証拠を欠く最初の試行で停止します。長文は `--prompt-file prompt.txt` を指定し、
複数構成で同一入力にする場合は同じ `--comparison-id` と seed を使います。
構成を切り替える際はサーバーを再起動し、初回のキャッシュミスを確認してください。
JSONの `request_sha256` で実際の要求が一致したか比較できます。
サーバー固有の prefill/decode 時間が返り、トークンカウントが整合する場合
だけサーバー側速度を記録します。SSEクライアントの受信速度、全処理速度とは
別の値です。GPU配置・モデル実体・品質はHTTP応答だけでは証明されません。
