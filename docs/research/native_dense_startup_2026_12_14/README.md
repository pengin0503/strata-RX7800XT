# NativeDense 起動時のメモリ確保と先読みを減らす

Swift の公開ヘッダーから作った 40 層の合成 GGUF で、[NativeDense](../../../engine/src/core/native_dense.cpp) の変更前後を比較した。**単一ファイルを全層ロードしたときの C++ のメモリ確保は 711 回から 211 回に減った。** 層を二分して別々にロードすると、担当外の層への先読み指示もなくなった。容量の見積もりと転送要求は同じだった。

これは Linux 上で CPU が行う処理を数えた結果。RX 7800 XT での起動時間、推論速度、実際のディスク読み出し量は測っていない。

## 結果

|対象|数えたもの|変更前|変更後|
|---|---|---:|---:|
|1 ファイル・全層ロード|メモリ確保の回数|711|211|
|同上|確保要求の累計バイト数|1,180,224|1,153,854|
|1 ファイル・全 820 区間の容量計算|メモリ確保の回数|144,300|820|
|2 ファイル・全 820 区間の容量計算|メモリ確保の回数|145,120|73,380|
|2 ファイル・前半と後半を別々にロードした合計|`mmap` の回数|4|2|
|同上|先読み指示の回数|460|230|
|同上|先読み指示の累計バイト数|1,840,381,952|920,190,976|

- `alloc` と `bytes` はスカラー版 `operator new` の呼び出し回数と要求サイズの合計。ピーク RAM 使用量ではない。先読みは `advise_willneed` に渡した範囲を数えた。**全層を一度にロードする場合は、変更前後とも 230 回、920,190,976 バイト**。
- `weight_bytes_for` で 40 層の空でない連続区間をすべて調べた。通常の起動で 820 回計算するという意味ではない。変更前後 × 1/2 ファイルの 4 通りで、全 820 個の見積もりがバイト単位で一致した。ファイルを開いて同一性を確認する処理は残り、1 ファイルで 820 回、2 ファイルで 1,640 回と変わらなかった。
- 全層の必要容量は 1,207,959,552 バイト。前半 610,271,232、後半 597,688,320 バイトで、各ロードの確保計上額と一致した。CPU から GPU への転送要求は全層で 250 回、942,473,216 バイト。前半 125 回、482,082,816 バイトと後半 125 回、460,390,400 バイトの合計も同じ。容量計算には確保単位への切り上げなどが入るため、転送サイズとは異なる。

## 入力と計測範囲

公開第 1 シャードの 911 テンソルから、[既存の分割規則](../../../terminal/tools/qwen4_split_gguf.py) で本体 1,021 テンソルの名前・型・寸法を作った。MTP 層と PLE テーブルは含めない。全層を 1 ファイルに入れる配置と、層 0〜19 と層番号のない行を 1 本目、層 20〜39 を 2 本目に入れる配置を用意した。後者は実験用で、公開版のファイル分割とは異なる。

[計測コード](replay.cpp) はヘッダーを一度読んでから `served_names`、容量計算、`load` を別々に数える。重み表は形状のみで、重み本体は読み込まない。BF16 の K/V 変換にはスパースファイルのゼロを使う。HIP API は 1 バイトの仮領域を返し、コピー要求を数えるだけでデータを転送しない。別の[小規模テスト](../../../engine/tests/native_dense_staging_test.cpp)では、合成データを CPU 上で実際にコピーし、解放の順序や PLE キーの切り替えを確認する。

## 再現方法

Linux x86-64、Bash、Python 3.9 以上、CMake 3.24 以上、g++（計測時は 14.2.0）、GNU ld、dpkg-deb を使う。標準ライブラリなどの違いで確保回数は変わり得る。比較元の Git コミット `3ec95f657dec25409aea7805a0c7048e5a41f5b7` が必要。比較対象はこの資料を追加した時点の `native_dense.cpp`（Git blob `4a066a36f3d1864a3a836901ddfca5c48eac7a88`）。それ以外は両者とも同じチェックアウトを使う。

以下の 3 ファイルを別途用意し、対応する環境変数にローカルのパスを設定する。このディレクトリに重み、ヘッダー、SDK は含まれない。

- `HEADER`: [固定版 Swift GSQ-RCO IQ3_XXS の第 1 シャード](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) の先頭 **11,006,688 バイトだけ**でよい。HTTP Range で取得する場合は `bytes=0-11006687`。すでにファイルがある場合はそのまま指定できる。[生成スクリプト](build-shape.py) が先頭部分の SHA-256 を確認する。
- `HIP_DEB`: [AMD hip-dev 7.1](https://repo.radeon.com/rocm/apt/7.1/pool/main/h/hip-dev/hip-dev_7.1.25424.70100-20~24.04_amd64.deb)
- `HSA_DEB`: [AMD hsa-rocr-dev 7.1](https://repo.radeon.com/rocm/apt/7.1/pool/main/h/hsa-rocr-dev/hsa-rocr-dev_1.18.0.70100-20~24.04_amd64.deb)

リポジトリのルートで実行する。SDK は一時ディレクトリに展開するだけで、インストールしない。合成 GGUF の論理サイズは合計約 30 GB なので、スパースファイル対応の場所を `TMPDIR` に使う。合成 GGUF は推論には使えない。

```bash
(
    set -euo pipefail
    d=docs/research/native_dense_startup_2026_12_14
    work=$(mktemp -d)
    echo "出力先: $work"
    printf '%s  %s\n' e0b6ff8b3338cca4bfc7a39ba5c5e7c00b061f938ec350fe94cacb5242a0a47b "$HIP_DEB" | sha256sum -c -
    printf '%s  %s\n' dcd460b579c9d073e9d4ab85a5a07a78913f90a5c7df2f3ce77e0d7eb2de065e "$HSA_DEB" | sha256sum -c -
    dpkg-deb -x "$HIP_DEB" "$work/sdk"
    dpkg-deb -x "$HSA_DEB" "$work/sdk"
    python3 "$d/build-shape.py" "$HEADER" "$work"
    bash "$d/compile-hip.sh" "$work"
    bash "$d/bench.sh" "$work"
)
```

[compile-hip.sh](compile-hip.sh) は本番のホスト側コードを HIP ヘッダーでコンパイルする。GPU コードのビルドや実行はしない。[bench.sh](bench.sh) は書き込み直後のヘッダーを再利用しない制約に合わせて 3 秒待ち、4 通りの結果を比較する。末尾の `All four 820-entry price arrays match.` は配列同士と固定 SHA-256 の両方が一致したことを示す。出力の `base` は変更前、`current` は変更後、末尾の `-0` は 1 ファイル、`-1` は 2 ファイルを表す。
