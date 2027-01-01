# RX 7800 XT 1 枚で Glimmer を検証する

ここでは Muse Glimmer 1.5 30B の IQ3_S と DFlash-2 INT4 Q4_K を使う。対象は Ubuntu 24.04、Radeon RX 7800 XT（`gfx1101`）、ネイティブ KFD 実行。ROCm は GPU コードの事前コンパイルに使う。

| 目的 | 参照先 |
| --- | --- |
| デスクトップで Glimmer を起動する | [モデル選択、256K と 32K、チャット](bench-results/kfd-desktop-prefill-20261227/README.md) |
| すぐにビルドして確認する | [CPU テスト](#host)・[実機向けビルド](#build)・[会話の再利用](#chat-reuse) |
| 変更前後で速度とメモリを比べる | [同じ条件で測る](#compare)・[結果の読み方](#interpret) |
| GPU に置くデータと CPU との転送を確認する | [1 枚と 2 枚の違い](#gpu-residency) |
| 変更点を追う | [KV 書き込みと圧縮](#kv-dispatch)・[今回の検証範囲](#evidence)・[次の作業](NEXT_ACTION.md) |
| 過去の実機データを調べる | [1 枚の測定記録](bench-results/kfd-history-vocabulary-20261225/README.md)・[2 枚の測定記録 (2026-12-29 `RotG4:k5v4` + `65/35` LM-Head + `--gpu2` RTX 3060)](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229)・[棄却した実験](RX7800XT_REJECTED_EXPERIMENTS_SSOT.md) |

<a id="chat-reuse"></a>

## 長い会話の続きを送る・末尾を書き直す

<a id="vram-budget"></a>

### 画面出力と VRAM 上限

KFD の直接起動とデスクトップ起動は、`STRATA_HIP_SAFE_CAP_MIB`、`STRATA_VRAM_CAP_MIB`、旧名の `STRATA_SAFE_HIP_CAP_MIB` のうち、指定された最小値を使う。指定できるのは 1〜15,872 の整数 MiB。空文字を含む不正値は起動エラーになる。デスクトップでは、使用中のモデルを停止する前に検査する。

選択した RX の DRM コネクタのうち仮想 `Writeback*` を除いて接続中または状態不明なら、上限を 15,360 MiB に絞る。仮想 Writeback は実画面ではないため、状態が `unknown` でも上限を絞らない。iGPU 側の画面は対象外。DRM の対応関係を取得できず RX から映像を出している場合は、`STRATA_DGPU_DISPLAY=1` または `STRATA_OS_PROFILE=linux_rocm_display` を指定する。起動ログの `[KFD] VRAM budget` は、この上限から起動前に使用中の VRAM を差し引いた値。

起動時は重みの並べ替え用の 128 MiB を解放してから本体の KV を確保する。たとえば 32K・PF512 の FP16 構成では、グローバル 416 MiB と SWA 97.5 MiB がこの一時領域と同時に存在しなくなる。起動後の KV 容量は変わらない。ボード全体のピークはドラフトモデルや他の確保にも依存する。

KFD 本体をビルドしてデスクトップから起動すると、通常の `--serve` で自動的に有効になる。行並列 Prefill と、標準の DFlash-2 Tree16 またはドラフト無効の組み合わせが対象。サーバーを起動したまま、同じ会話で末尾だけを修正して再送する。

- `[KFD SERVE]` のログに `swa_retained_prefix` と出たら、2,048 トークンの窓を越えた履歴から `reused=` の分だけ計算を省いている。再処理の長さは `prompt - reused`。一致はトークン ID で判定し、次の出力を得るため最低 1 トークンを処理する。
- 本体は再開位置で、ドラフトは新しい入力の末尾で必要な履歴がそろっているかを調べる。パディングによる上書きや以前の編集も考慮する。どちらかが欠けたら先頭から計算する。過去の別の会話に切り替えた場合も再利用は保証されない。
- GPU の履歴領域は追加しない。通常の追記は従来の `strict_append` 経路を使う。線形 DFlash-2 と Tree32 では巻き戻しの対象を広げない。

### 圧縮 KV のまま直前の入力を編集する

`--kv-2bit` で圧縮経路に入ったサーバーでも、再開時に必要な FP16 の行が残っていれば `compressed_retained_prefix` と表示する。圧縮の単位は 64 行。現在の圧縮済みブロック数が、保存済みの長さと最初に再計算する行の両方から求めた数に一致することが必要。以前の圧縮ブロックの復元は行わない。

例として、8,192 トークンを保持した状態で末尾 2 トークンを差し替えると、他の履歴条件も満たす場合は 8,190 トークンを再利用できる。65 トークン前からの変更は境界を越えるため先頭から計算する。実機では同じ長さの入力で両方を試し、毎回サーバーを起動し直した場合と出力を比べる。圧縮自体の精度検証は引き続き必要。

### 同じ質問で回答を再生成する

32K、PF512、標準の Tree16 と 48K のドラフト語彙では、初回の入力処理後に空く一時領域をドラフトの計算にも使う。並行処理が読む先頭 16 行と、前のターンから保持するデータは共有しない。起動ログの `draft_rows=2304 shared_tap_bytes=7766016` がこの構成の目印。約 7.41 MiB を共有し、ドラフトの履歴を 2,064 行から 2,304 行に増やす。追加の 240 行は約 4.69 MiB なので、計算上の予約量は差し引き約 2.72 MiB 減る。共有に収まらない作業領域は個別に確保する。

たとえば 8,192 トークンの同じ入力を再送すると、直前に確定した回答が 256 トークン以内で必要な履歴が残っていれば最後の 1 トークンから再開できる。257 トークンならこの構成では全文を処理する。これは CPU での判定試験で確認した境界。実機では同じ入力の新規送信、再生成、末尾修正を順に試し、ログの再利用数と新規プロセスでの回答、VRAM ピーク、スワップを比較する。

### 別の会話から元の長文に戻る（実験機能）

[Enigma LABZ の live-fork](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/muse-glimmer-1.5-30b/citri/live-fork.patch) を参考にした。KFD では離れた長文の KV を 1 件だけ、プロセス内の GPU からアクセスできるシステム RAM（GTT）に残す。既定は無効。RX 7800 XT 1 枚、FP16 の行並列 Prefill、Tree16 またはドラフト無効の `--serve` が対象。モデルの再起動で履歴は消える。

デスクトップまたは KFD サーバーを起動するシェルで指定する。設定可能な範囲は 0〜1,024 MiB。通常の起動手順は同じ。

```bash
export STRATA_KFD_CHAT_CACHE_MIB=576
```

- 長文 A → 別の質問 B → A に追記、の順に同じプロセスに送る。A が 4,096 トークン以上で、B に GPU 上の履歴を再利用できないときに保存を試す。短い会話でより長い保存済み履歴を追い出さない。設定上限に収まらない場合は通常の Prefill に戻る。
- 全体参照層は使用済み行、直近参照層とドラフトはリング全体を保存する。32K・PF512・Tree16 では 97.5 + 45 + 13 × 使用済みトークン数 / 1,024 MiB。8,192 トークンで転送は片道 246.5 MiB。GTT は最初の保存時に設定上限と全 KV 容量の小さい方まで一括確保する。この構成の最大は 558.5 MiB。入力 ID の管理用 RAM は別途必要。
- ログの `parked` と `restored` に転送量が出る。復元は 2,048 トークン以上の一致があり、GPU 上の履歴より多く再利用できるときだけ。`parked_chat` の `prefill` は復元時間込み。全履歴が一致しても最後の 1 トークンは再処理する。
- 実機では未設定の対照と同じ A・B・追記を使い、各回答の一致、B の保存コスト、A に戻ったときの初回応答、GTT と VRAM のピーク、スワップ 0 を確認する。転送タイムアウト時は不完全な KV の使用を避けるためサーバーを停止する。無効化は `unset STRATA_KFD_CHAT_CACHE_MIB` の後に再起動する。

参考先の [96K の会話を切り替えた記録](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/muse-glimmer-1.5-30b/citri/branch.jsonl) は RX 7900 XTX 24 GB・Citri・異なる KV 形式での結果。KFD での転送時間と出力一致は実機確認待ち。

### 短い追記と 1 トークンずつの生成

[Enigma LABZ の Glimmer](https://github.com/jarojarojaro-jaro/enigma-labz/tree/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/muse-glimmer-1.5-30b) では、入力に合わせて Attention の分割数を調整している。KFD では計算順を保つため分割数を固定し、参照先がまだ存在しない分割は重みの和に 0 だけを書いて終了する。結合時は和が 0 の分割を読み飛ばす。`glimmer_attention_gfx1101` を[再ビルド](#build)すると Shared-Row 経路（1〜16 行）で自動的に使われる。

たとえば 32K・FP16 で履歴 240 トークンに 16 行を追加すると、64 トークン単位で使う分割は 4 個。52 層で省ける中間書き込みは `(39 × 12 + 13 × 60) × 16 行 × 32 ヘッド × 129 要素 × 4 B` で約 314.4 MiB。これは命令上の書き込み量の試算で、VRAM の確保量は変わらない。実際のメモリ転送量と速度差は未測定。全体参照層の KV が圧縮されている場合、その層は別経路を通る。

- ROCm 7.2.4 のオフライン検査では Attention の 38 カーネルが Wave32・scratch 0 B。対象カーネルは変更前後とも VGPR 174、SGPR 74、LDS 10,688 B。実機では 64・1,024・2,048・4,096 トークン前後で出力一致と処理時間を比較する。
- 次に比較する候補は Glimmer のドラフト分岐の深さと候補選択。Tree16 のままコードと日本語の会話で採択数と応答速度を分けて測る。[Qwen4 の 512 ブロック選択](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/qwen4-35b-a3b-sc117/citri/block-cutoff.patch) は疎な Attention 専用で、Glimmer の全体参照層には適用しない。

### 長文入力の DFlash-2

行並列 Prefill では、ドラフトが使う末尾 2,048 行にまったく掛からない最大幅のタイルで、本体の 5 層からの中間出力の取り出しを省く。参照範囲に一部でも掛かるタイルはそのまま残す。通常の生成と検証の経路は変わらない。

Q4_K の入力射影と各層の K/V ペア用カーネルを使える場合は、起動ログの `ctx_prefill_rows` に注目する。本体が処理を終えた作業領域を借り、32・64・128 行から収まる幅を選ぶ。128 行では 6.625 MiB を再利用する。必要なカーネルや空きがない場合と 32 行未満の端数は元の 16 行単位で処理する。

8,192 トークンの新規入力、PF512、Tree16、`ctx_prefill_rows=128` での計算例。

| 項目 | 変更前 | 変更後 |
| --- | ---: | ---: |
| 中間出力を取り出すタイル数 | 16 | 4 |
| ドラフトの入力射影を待つ回数 | 128 | 16 |
| ドラフトの入力処理で起動するカーネル数 | 1,024 | 688 |

前半 6,144 行で FP32 の読み出し 780 MiB と FP16 の書き込み 390 MiB を省く。後半は同じ順序で重みを積算する 32 行のカーネルを使い、16 行ごとの K/V 計算を維持する。数値はコマンドと配列サイズに基づく計算で、実際の VRAM 帯域や速度差は未測定。

実機では `BASE_REV=7e41bba33` を指定して[比較手順](#compare)を使う。短文のほか 2,047〜2,049 行、8K、途中からの追記を試し、処理時間・採択数・出力・VRAM・スワップを確認する。クラウドの ROCm 7.2.4 では対象の入力射影・正規化・KV 投影・格納は Wave32、scratch 0 B。既存の別の 131 カーネルで厳格検査に失敗しているため、実機用には ROCm 10.2 で再ビルドする。

<a id="gpu-residency"></a>

### GPU に置くデータと CPU に戻すデータ

RX 7800 XT の VRAM に重み、指定した長さの KV、ドラフト、作業領域が収まる場合は、まず `--gpu2 off` で測る。デスクトップの画面出力分も含めた[メモリ上限](#vram-budget)を守る。

| 構成 | GPU 側で行う処理 | ホスト側に残る処理 |
| --- | --- | --- |
| RX 7800 XT 単体 | 埋め込み、Attention、FFN、KV 更新、出力の最大値選択、DFlash-2 の候補生成 | 入出力、履歴照合、採択と停止判定、コマンド投入と完了確認 |
| RX 7800 XT と RTX 3060 | FFN の一部を RTX で並行実行し、RX で結果を合算 | 上記に加えて各層の入力と結果を共有メモリと CUDA 固定メモリ経由で中継 |

単体でもトークン ID、位置、採択ノード、完了通知などはホスト共有メモリ（GTT）を使う。2 枚では 52 層それぞれで中間データが PCIe を往復する。CUDA Graph を使ってもこの転送は残る。[2 GPU の検証手順](KFD_2GPU_RELAY.md)で同じモデル・KV 形式・入力長を揃え、初回応答と生成速度を分けて比較する。

**固定引数の配置**　起動ログの `Static kernargs in VRAM` は、生成・入力処理と検証・ドラフトの各グループで、VRAM に置いた引数レコード数と対象数を表示する。`bytes` は既存のコマンドバッファの空きに格納した量。実行中に書き換えるものは GTT に残し、空きに収まらない場合も元のアドレスを維持する。引数が指すバッファの配置は変わらない。

同じ実行ファイルで `--gtt-kernargs` の有無だけを変えると、この配置だけを比較できる。通常の 1 トークン生成、Tree16、長文 Prefill と末尾編集で出力、処理時間、ピーク VRAM を比べる。起動時の件数は PCIe の実転送量や速度改善を表すものではない。

<a id="kv-dispatch"></a>

### 生成中の KV 書き込みと長文の圧縮

[実機向けビルド](#build)で実行ファイルと Attention HSACO を両方更新し、起動ログで次の値を確認する。古い HSACO では対応する処理だけ従来の起動回数に戻る。

| 起動ログ | 対象 | 従来 | 更新後 |
| --- | --- | ---: | ---: |
| `Target KV commit dispatches` | Tree16・Tree32 で採択した経路を本体の全 52 層に書く処理 | 52 | 1 |
| `Global KV eviction dispatches` | 64 行を圧縮して保存する処理（全体参照 13 層の K と V） | 26 | 1 |

ドラフト側の KV 更新は別に行う。圧縮時は次の書き込みと同じキューに順番に送り、GPU 内で同期する。圧縮用のコマンドは既存のバッファに収めるため、専用の 64 KiB の VRAM 確保が不要になる。

例として、`--serve --gpu2 off --ctx 262144 --kv-2bit --dflash2 tree` で `cold_stream=1` を確認し、新規に 8,192 トークンを入力する。先頭 64 行と直近 2,048 行を除く 6,080 行は 95 ブロックになる。入力中の圧縮カーネルは 2,470 回から 95 回になり、圧縮だけの CPU 待ちが 95 回減る。これはコードから算出した回数で、実機での時間短縮は未測定。単発入力が FP16 の予算内に収まると圧縮は起きない。

`BASE_REV=1f3603cdc` で[変更前後を比較](#compare)する。通常の FP16 では SWA の折り返しと Tree32 の 16 番以降のノード採択、圧縮時は Tree16 で 2,112・2,113 行の境界、8K 入力、末尾の編集後の追記を試す。出力と採択数の一致、Prefill 時間、生成速度、ピーク VRAM を確認する。採用条件は KLD ≤ 0.006、Needle 3/3、スワップと意図しない SSD 退避がともに 0 B。ROCm 7.2.4 のオフライン検査では Attention の 41 カーネルが Wave32・scratch 0 B。実機用の ROCm 10.2 での再検査が必要。

<a id="host"></a>

## CPU テスト

リポジトリのルートで実行する。CMake 3.22 以降、C++23 コンパイラ、`pkg-config` と `libpcre2-dev` が必要。Linux の KFD、DRM の開発用ヘッダーがない環境では実行ファイルが `[SKIP]` で終了することがある。HTTP の試験はループバックで待ち受ける。

KFD は対象 GGUF が `tokenizer.ggml.pre=llama4` を指定したとき、CLI、バッチ、サーバーの全経路で BPE の前に既存の llama4 分割を適用する。未指定や他の指定は従来どおり。以前のバイナリとは入力 ID が変わり得る。実用評価では入力文を固定し、演算の KLD を比較するときは入力 ID も照合する。

`llama4` では 1 回の入力内で BPE 作業領域を使い回す。PCRE2 の JIT が使えない場合は通常のマッチングを使う。`bench_host_pipeline` の `llama4/mixed` は日本語・コード・絵文字を混ぜた入力を測る。

- AMD EPYC 9V74 の 1 コア、GCC 14.2、`-O3 -march=native`、約 256 KiB、合成語彙 268 件で変更前後を交互に各 5 回測定した。混在入力のトークン化の中央値は 24.28 → 7.68 ms。出力ベクトルの容量を再利用した状態で、1 回あたりの C++ `operator new` 呼び出しは 87,385 → 4 回。PCRE2 内部の C の確保は含まない。
- 別途、特殊トークン、不正 UTF-8、長い単語を含む 12,012 件で変更前後の ID 列が一致した。混在入力を文字列に戻す時間は同じ計測で 0.82 → 0.95 ms、関数を分離した 3 回の中央値で 1.05 → 1.07 ms。GPU 上の生成速度と初回応答時間は未測定。

```bash
cmake -S engine/src/kfd_native -B build-kfd-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-kfd-native -j4 --target strata-glimmer-kfd \
  test_kfd_native_cxx23 test_kfd_wave_abcd_ports bench_host_pipeline bench_prefix_reuse
./build-kfd-native/test_kfd_native_cxx23
./build-kfd-native/test_kfd_wave_abcd_ports
python3 -m unittest discover -s tests -p 'test_kfd*py'
python3 tools/kfd_unified_bench.py --self-test
./build-kfd-native/bench_host_pipeline
./build-kfd-native/bench_prefix_reuse
```

<a id="build"></a>

## 実機向けビルド

実機の標準構成は [ROCm 10.2](../AGENTS.md) と `/dev/kfd`。先に `bash tools/ROCM-ENV-DOCTOR-LINUX.sh` で GPU とツールチェーンを確認する。以下の Bash コマンドは同じシェルで実行する。

```bash
unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP
export STRATA_HIP_SAFE_CAP_MIB=15872  # RX 7800 XT で画面出力する場合は 15360
swapon --show
export ROCM_PATH=/opt/rocm/core-10.2  # 実際の SDK の場所に合わせる
export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/llvm/bin:$PATH"

build_kfd_revision() {
  local tree="$1"
  cmake -S "$tree/engine/src/kfd_native" -B "$tree/build-kfd-native" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_KFD_ENABLE_CUDA_SM86=OFF &&
  cmake --build "$tree/build-kfd-native" -j4 --target strata-glimmer-kfd &&
  cmake -S "$tree/engine/src/kfd_native" -B "$tree/build-kfd-native-hsaco" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_OFFLINE_HSACO=ON &&
  cmake --build "$tree/build-kfd-native-hsaco" -j4 --target glimmer_hsaco_offline
}
build_kfd_revision "$PWD"
```

`glimmer_hsaco_offline` の完了を確認する。`.hsaco` ファイルはリソース検査に失敗した場合も残り得る。`STRICT_GFX1101_FAIL` があればビルドを止め、コンパイラのバージョンと失敗したシンボルを記録する。今回の圧縮 KV 修正を反映するにはバイナリと HSACO の両方の更新が必要。

<a id="compare"></a>

## 同じ条件で測る

変更前のリビジョンを別ディレクトリにチェックアウトし、両方の実行ファイルを**新しい計測ツール**から呼ぶ。モデルの保存先、画面出力の有無と VRAM 上限を両方で揃える。スワップと意図しない SSD 退避は 0 B が条件。

```bash
BASE_TREE="$(mktemp -d)/base"
git worktree add --detach "$BASE_TREE" "${BASE_REV:-f2310fb92}" && build_kfd_revision "$BASE_TREE"
```

両方のビルドが通ったら次を実行する。`--card auto` は KFD から `gfx1101` の DRM カードを探す。候補が一意でない場合は `--card card0` など実機のカード番号を指定する。

```bash
MODEL_DIR="$HOME/muse-glimmer-1.5"
MODEL="$MODEL_DIR/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf"
DRAFT="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
OUT="$(mktemp -d)"
printf 'Reports in %s\n' "$OUT"
common=(--model "$MODEL" --draft-model "$DRAFT" --gpu2 off --card auto
        --ctx 4096 --dflash2 tree --variant prefill512 --include-wrap
        --max-vram-mib "$STRATA_HIP_SAFE_CAP_MIB")

bench_kfd_revision() {
  local tree="$1" dest="$2"
  shift 2
  python3 tools/kfd_unified_bench.py "${common[@]}" \
    --binary "$tree/build-kfd-native/strata-glimmer-kfd" \
    --hsaco-dir "$tree/build-kfd-native-hsaco/hsaco" \
    --output "$dest" "$@"
}
bench_kfd_revision "$BASE_TREE" "$OUT/base.json" &&
bench_kfd_revision "$PWD" "$OUT/candidate.json" --baseline-json "$OUT/base.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/base.json" "$OUT/candidate.json"
```

- 標準は固定 4 件、チャット 6 件、短い Needle 3 件の計 13 件。`--include-wrap` で SWA の折り返しを加えた 14 件になる。`--isolated` は 1 件ずつプロセスを起動するため、短い入力に応じた KV 確保量の確認にも使える。
- `--serve-bench` を両方に足すと、3 ターンの初回応答時間（TTFT）、配信間隔、再利用トークン数も測る。配信間隔は SSE チャンク単位。1 チャンクに複数トークンが入る場合がある。
- 速度比較は A→B と B→A で順番を入れ替えて繰り返し、各 JSON を別名で保存する。短い入力では PF512 を指定しても小さいタイルが選ばれる。新規 8K の速度は [長文用の手順](bench-results/kfd-split-attention-20261224/README.md) で別に測る。

<a id="interpret"></a>

## 結果の読み方

| 確認する値 | 判定 |
| --- | --- |
| `fixed_aggregate` / `chat_aggregate` | 各段階の合計トークン数を合計秒数で割った速度を比較する。起動と重みの転送は実行ログの `load+repack+IB` で別に見る。 |
| `hash_parity_ok` | `--baseline-json` でモデル 2 本、入力、予算、全ケースの出力テキストを照合する。古い JSON やモデル変更を含む `--compare-ab` は参考比較に使う。 |
| `vram_ok` / `swap_ok` | ボードのサンプルピークが上限以内で、`pswpin` と `pswpout` の増分がともに 0。未取得は失敗。短いピークの見逃しと他プロセスの影響に注意する。 |
| `needle_ok` / `kl_ok` | Needle は 3/3 を要求する。KL は `--probe-dir` に専用の `runner` と対応 HSACO を用意した場合だけ測る。`null` は未測定。既定は完全一致、許容差を使う場合は `--kl-tol 0.006` 以下。 |

ベンチでは[通常起動時の上限](#vram-budget)と `--max-vram-mib` の小さい方を子プロセスと合否判定に使う。JSON の `max_vram_mib` で確認できる。

出力ハッシュが違うときは `baseline_hash_mismatches` のケースから確認する。特に日本語と多言語では、バッチとサーバーがリクエストごとにドラフト語彙を更新する。採用前に [実験手順](ARCHITECTURE_EXPERIMENT_PROTOCOL.md) に従い、実機で KLD、実際の回答、長文の再現性、連続実行、SSD 退避を確認する。短い Needle の合格だけでは長文の精度は分からない。

`--dflash2 tree32` は上位ノードを採用したときだけ追加の 16 行を計算する。`--kv-2bit` で圧縮領域に達する場合は `off`、`tree`、`tree-chain` が対象で、Tree32 と検証リプレイは非対応。`--ctx 4096` の試験だけでは圧縮領域の検証にはならない。

### 固定バッチの FP16 KV を入力に合わせる

`--fit-batch-kv` は、処理する JSONL が決まっているときに使う。`--ctx` は受け付ける最大長のまま、予約するグローバル KV の行数だけを実際のバッチに合わせる。通常の `--batch-jsonl` とサーバーは従来どおり全長を予約する。`--isolated`、`--serve-bench`、`--kv-2bit` とは併用できない。

各ケースについて、チャット整形と BOS を含む入力長に `max_tokens - 1` を足す。最初の出力は Prefill で得られる。線形 DFlash-2 で追加生成する場合は先読み用にさらに 15 行を確保する。ケースごとの合計の最大値を 16 行単位で切り上げ、`--ctx` を上限にする。小さいバッチはトークン化したデータを再利用する。保持量が 16 MiB を超えると入力を巻き戻し、各ケースの長さを再検査するため、シークできるファイルを指定する。

[実機記録の 14 件](bench-results/kfd-desktop-prefill-20261227/README.md)の入力長と出力予算を CPU で再生した結果。最長 2,132 トークンに出力分 31 行を加えると 2,163 行で、予約は 2,176 行になる。

| `--ctx` | 通常のグローバル KV | `--fit-batch-kv` |
| ---: | ---: | ---: |
| 32,768 | 416 MiB | 27.625 MiB |
| 262,144 | 3,328 MiB | 27.625 MiB |

表は 13 層 × K/V 2 本 × 256 要素 × FP16 2 バイト × 予約行数の計算値。モデル全体のピーク VRAM は実測が必要。空いた領域に LM ヘッドの高速化用バッファが入る場合や、2 枚構成で FFN の配置が変わる場合がある。長文を全長で収容できるか測るときはこのオプションを外す。

単体 RX の比較例。上の `bench_kfd_revision` を定義した同じシェルで実行する。レポートの `ctx` は入力上限、`batch_kv.live_rows` と `batch_kv.fp16_rows` は最大使用予定行数と予約行数を示す。

```bash
bench_kfd_revision "$PWD" "$OUT/full32.json" --ctx 32768 &&
bench_kfd_revision "$PWD" "$OUT/fit32.json" --ctx 32768 --fit-batch-kv --baseline-json "$OUT/full32.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/full32.json" "$OUT/fit32.json"
```

### 単体 RX で短い入力の Prefill を比較する

`--wmma-tail` は実機検証用のオプション。通常の分割を既定とする。FP16 KV、Tree16、PF64 以上で、最後に 33〜63 行または 80〜127 行が残ると、それぞれ 64 行または 128 行の WMMA 処理にまとめる。タイル全体がグローバル KV と SWA の空き範囲に収まる場合に限る。LM ヘッドは最後の実トークンを読み、ドラフトの履歴には実トークンだけを入れる。

[既存の単体 RX 記録](bench-results/kfd_unified_pf512_2026_12_24.json) の 13 件の入力長を CPU 上で再計算した。PF512、文脈長 4,096、バッチ実行で、11 件の分割が変わる。モデルを通す回数は合計 41 → 19 回、パディング込みの総行数は 2,445 → 2,712 行。51 トークンでは 32 + 16 + 1 + 1 + 1 が 64 行 1 回になる。処理行数が増えるため、速度や出力品質は実機で確認する。単発実行では幅を広げる分だけ作業領域が増える場合がある。

上の `bench_kfd_revision` を定義したシェルで、同一バイナリと同一 HSACO を使う。

```bash
bench_kfd_revision "$PWD" "$OUT/split.json" &&
bench_kfd_revision "$PWD" "$OUT/wmma-tail.json" --wmma-tail --baseline-json "$OUT/split.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/split.json" "$OUT/wmma-tail.json"
```

出力一致、Needle 3/3、全語彙 KLD ≤ 0.006、スワップ 0 と VRAM 上限を確認してから、固定長とチャットの Prefill 時間、Decode 速度を比較する。KLD は対応するプローブを別途用意する。サーバーでの追加確認では、短い入力とタイル幅ちょうどの入力を交互に試す。

<a id="ffn-review"></a>

## FFN と DFlash-2 の検証

比較元は `f2310fb92`。実機では[ビルド](#build)と[比較](#compare)を順に実行する。以前の比較を再現する場合は開始前に `BASE_REV=ef15fc3d5` を指定する。

- **混合量子化**　Gate と Up を別々に計算する層で Down が IQ3_S または IQ3_XXS の場合、SiLU の FP16 出力から INT8 とスケールを生成する。Verify16 と Tree32 をそれぞれ確認する。以前は FP32 の中間値を誤読し得たため、この構成で出力が変わる場合はスカラー経路を参照する。
- **計算量**　短い行の分離経路では SiLU と FP16 変換を統合し、該当層ごとにカーネル起動とバリアを各 1 回削減した。1 枚構成で次の射影がすべて K 量子化なら、正規化後の INT8 生成も省く。IQ3 を含む層では引き続き生成する。
- **読み込み**　同じ世代の本体とドラフトを使い、Q4_K と Q8_0 の両方でテンソル形状と型の検査、起動時間、採択率を確認する。起動時の `mem_info_vram_used` が取得できない場合は停止する。外部使用量は起動後も変わるため、別途ボード全体のピークを確認する。

クラウドでは Xeon Platinum 8573C の 1 コアで GCC 14.2 `-O3 -march=native`、`bench_host_pipeline` の 256 KiB 入力を交互に 7 回測定した。トークン列から文字列への一括変換の中央値は ASCII で 1,114 → 541 µs、混在テキストで 2,003 → 986 µs。チェックサムは一致した。SSE の中央値は 186 → 197 µs で、この試行では改善していない。

オフラインの Clang 19.1.7 では、比較元にも宣言の `alignas` の位置だけを直して同じ条件でコンパイルした。PF128 の Q4_K 同士の融合カーネルは 33,748 → 32,692 バイト、スレッドごとのスクラッチは 656 → 604 バイト。DFlash-2 の同じ 66 カーネルで両方とも厳格検査に失敗した。新しい正規化カーネル 5 本はすべてスクラッチ 0 B、LDS 32 KiB。クラウドの生成物は実機で使わず、ROCm 10.2 でホストと HSACO を再ビルドする。

厳格検査を通過後、上記の比較で使った変数と、512 トークン以上でコンテキストに収まる同一の入力ファイルを使う。各リビジョンのプロファイルで `post_attn_norm`、`post_ffn_norm` と FFN の時間を比較する。

```bash
for tree in "$BASE_TREE" "$PWD"; do
  "$tree/build-kfd-native/strata-glimmer-kfd" --gpu2 off \
    --hsaco-dir "$tree/build-kfd-native-hsaco/hsaco" --model "$MODEL" \
    --dflash2-model "$DRAFT" --dflash2 tree --ctx 4096 --prefill512 \
    --prompt-file "${PROMPT_FILE:?Set PROMPT_FILE}" --max-tokens 128 --profile-pf --profile-v16
done
```

<a id="evidence"></a>

## 今回の検証範囲

`ef15fc3d5` からの変更。下表は RX 7800 XT の推論実測には含めない。

| 項目 | 変更前 | 変更後 | 根拠 |
| --- | ---: | ---: | --- |
| UTF-8 デコード、ASCII | 1.993 ms | 0.863 ms | CPU ベンチ中央値 |
| UTF-8 デコード、日本語・絵文字・コード混在 | 2.603 ms | 1.535 ms | CPU ベンチ中央値 |
| PF512、Tree16、作業バッファとツリー用 KV | 259.63 MiB | 176.71 MiB | 静的計算、層により FFN を別々に計算 |
| 同条件で全層の広い FFN が融合可能 | 259.63 MiB | 110.09 MiB | 静的計算、下記の追加削減を含む |
| PF512 の追加コマンド領域 | 4 MiB | 2.5 MiB | 512 KiB × 5 本 |
| 短い単発入力のグローバル FP16 KV | 52 MiB | 2.64 MiB | 13 層 × K/V × 256 要素 × 2 B × 208 行 |
| 同じ入力の SWA 用 FP16 KV | 97.50 MiB | 7.92 MiB | 39 層 × K/V × 256 要素 × 2 B × 208 行 |
| 同じ入力のドラフト用 FP16 KV | 40.31 MiB | 4.06 MiB | 5 層 × K/V × 1,024 要素 × 2 B × 208 行 |

CPU 試験は AMD EPYC 9V74 の 1 コアに固定し、GCC 14.2 で `-O3 -march=native`、256 KiB、合成語彙 268 件、変更前後を交互に 5 回ずつ実行した。各出力のチェックサムは一致した。

短い単発入力の例はコンテキスト 4,096、PF512 指定、Tree16、BOS 込みで入力 16、最大出力 193。最初の出力は入力処理で得られるため、必要な行数は 16 + 193 − 1 = 208。上表の 3 種類の KV の合計は 189.81 MiB から 14.63 MiB になる。線形投機では最後の未確定書き込みに備えて別に最大 15 行分を見込む。

静的計算は `H=6656`、`I=19968`、`Q=4096`、`KV=256`、52 層、語彙 202048、WMMA、FP16 post-norm、非圧縮、各バッファを 4 KiB に切り上げた値。重み、画面表示、ヘッド候補の絞り込み、他のキャッシュなどを含むボード全体のピークは別途測定する。バッチとサーバーは次の入力に備えてコンテキスト全体の容量を確保する。

オフライン検証では AMD ROCm 7.2.4 の clang 22 で変更前後の 5 本をコンパイルし、全 765 カーネルのリソース情報が一致した。同環境では両方で DFlash-2 の同じ 137 件に非ゼロの private segment があり、厳格検査は失敗した。変更した `tree_kv_compact_accepted_kernel` は 0 B。標準環境の ROCm 10.2 での検査と実機検証は未実施。

<a id="review-20261227"></a>

## 2026-12-27 のレビューと引き継ぎ

比較元は `a4a1957c9`。RX 7800 XT 実機での速度、精度、安定性、メモリのピークは未測定。

- 8,192 トークンの新規入力では、末尾 2,048 行に必要なドラフト射影を 16 行単位で 512 回から 128 回へ削減した。行並列のツリー処理では射影と書き込みを ACE の同じコマンドにまとめた。ターゲットの全行は引き続き処理する。5 層のタップ変換は既存の vec4 カーネルへ変更。CPU で 33,845,760 要素の配置と FP16 変換の一致を確認した。
- 全層の広い FFN を融合できる PF512 では、FP16 作業領域が計算上 19.5 MiB から 6.5 MiB になる。52 層の連続した正規化テンソルだけを CPU 上で再現すると、同じ 5,591,040 B の SDMA 転送命令が 312 件から 52 件に減った。
- Xeon 8573C の 1 コア、GCC 14.2、`-O3 -march=native`、変更前後を交互に各 5 回測った中央値。256 KiB の日本語・コード混在入力でチャット解析は 609 → 277 µs、通常の補完は 403 → 273 µs。SSE の 4,096 チャンク整形は 2,878 → 203 µs。通信時間は含まない。チェックサムは一致した。同じ比較で CPU のトークンから文字列への変換は ASCII 716 → 1,174 µs、混在入力 1,421 → 2,055 µs に悪化した。トークナイザー本体に変更はなく、原因は未確認。単独のベンチで再測定する。
- 配信速度は入力処理で得た最初の 1 トークンを除外する。使用量には含める。起動時間は `load_repack_ib_s` で別に比較する。改行を含む旧形式の単発出力ハッシュは再取得する。
- Glimmer 130 件、CLI 自己診断 20 件、KFD Wave 30 件、KFD ネイティブ試験、Python の KFD 関連 39 件とベンチ自己診断が通過した。全体 CI は変更前に 19 ゲート通過、Python が失敗 72 件とエラー 3 件、Node が失敗 7 件。変更後の全体 CI は未実施。

実機では[比較手順](#compare)の比較元を `a4a1957c9` に変え、同じモデルとプロンプトで再ビルドして比較する。特に 2,048 行の前後、8K、短い端数、会話の追記、Tree32 の上位分岐を優先する。採用前に KLD ≤ 0.006、Needle 3/3、安定性、VRAM 上限、スワップと意図しない退避が 0 B であることを確認する。


### 実測前に確認できるベンチの判定

`tools/kfd_unified_bench.py --self-test` は重み・GPUなしで動く。実機レポートでは
`timings_ok` が全ケースの prefill/decode の件数・時間・速度を確認する。
`--include-wrap` では、SWA 2,048トークン境界を実際に超え、最終回答が合言葉と一致した場合だけ
`wrap_ok` が通る。品質不合格のレポートも診断用には保存されるが、終了値は1となる。

任意の `--probe-dir` は独立した tree16 用の診断実行で、通常実行バイナリの logits ではない。
実行可能な `runner`・プローブ HSACO・NumPy、各ケースの16個の強制IDを**計測前**に確認する。
参照側・候補側とも本試験で指定した target/draft、ctx、shortlist、VRAM 上限を使う。
プローブを指定しない `kl_ok: null` は未計測であり、合格を意味しない。

全プロセスの出力トークン/Jには、各要求で prefill が生成した先頭1トークンも含む。
decode 速度の分子には含めない。旧レポートはこの区別を記録していないため、
新旧の出力トークン/Jの差は表示しない（同じ条件で計った J 自体は比較可能）。

### 短い最終タイルとドラフト用中間出力の A/B

- `STRATA_KFD_SHORT_PREFILL_LAST_LM=1`: 8/16 行の最終 Prefill タイルでは最後の有効行だけを LM head に渡す。パディング行を答えに使わない。分割 LM の CUDA 側も同じ行を使う。kernarg preload 時は従来経路。
- `STRATA_KFD_SKIP_EXPIRED_TAPS=1`: DFlash が全行を破棄できるタイルについて、小さいタイルや scalar でも中間出力の取得を省く。保存するシステムプロンプトの境界と、保持するドラフトウィンドウは変更しない。

どちらも既定 OFF。実機で同じ重み・入力・生成条件を使い、各スイッチを個別に OFF/ON 比較する。最終タイルの端数 (8/16 幅)、checkpoint をまたぐ非終端 8 行、scalar、2GPU 分割 LM を含めた照合と、通常の長さでの出力一致・速度確認が必要。ホスト試験は実機の代替ではない。
