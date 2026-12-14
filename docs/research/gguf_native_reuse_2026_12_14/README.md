# GGUFロード刷新 2: 検証済みの分割情報を再利用する (2026-12-14)

基準: `f2459a12ae4355137b600bbd5c5cd802f7ef76ee`。
[前回の名前の単一所有](../gguf_directory_reform_2026_12_14/README.md)に続き、同じモデルを起動時に何度も開く処理を調べた。
**2分割の合成モデルと別ファイルのPLEを使ったCPU再生では、計測区間の `mmap` は初回11→5回、同一プロセスの2回目は11→2回。**
これは物理ディスクの読み込み量や実機での起動時間ではない。

## 変更点

- `--native` の最初のシャードを開いた時点で、既知だがこの経路では動かせないモデルファミリーを拒否する。従来のエラー順を維持し、判定のためだけの再オープンをなくした。分割ファイルの存在確認は従来どおり先に行う。
- `GgufModel` 全体を起動後まで保持すると重みのマッピングやファイル記述子が残る。そこで、分割メタデータとテンソル名の重複を検証した後、シャード順にヘッダーの弱参照だけを残す。読み直す際は毎回ファイルを開き、開いた記述子のサイズ・デバイス・inode・更新時刻・変更時刻を使って既存のパス別キャッシュを照合する。**すべてのヘッダーの所有者が順序も含め一致した場合だけ**、横断索引を再構築せず各シャードの索引から目的の1件を探す。
- `NativeEmbed`、`NativeHead`、ヘッド復元では、アーキテクチャ、型、形状、読み出し範囲を検査する。別の埋め込みやヘッドの指定には事前検証を流用しない。ヘッドはGPUメモリ確保前に必要なマッピングを解決する。転送が完了するまでファイルの所有者を破棄しない。
- Linuxで `Mapping::OnPayload` を指定した場合、キャッシュヒット時だけ最初のペイロード参照までマッピングを遅らせる。再オープンせず、照合済みのファイル記述子からマップする。Denseの対象名列挙・ステージの容量見積もりには重み本体が不要。実際のDenseアップロードは従来どおり。
- PLEが元のモデルと同じファイルなら、別名やシンボリックリンク経由でもDenseに追加する要否を調べるためだけの再オープンをしない。独立したファイルの場合は、テーブル専用かどうかを従来どおり判定する。PLEの行読み込み方式は変更していない。

**キャッシュ無効時**: `STRATA_GGUF_HEADER_CACHE=0` ではヘッダーを毎回解析し、弱参照による分割検証の再利用も遅延マップも行わない。ファミリー検査の統合と冗長なPLE確認の除去は有効。直近の書き込み、ファイル差し替え、キャッシュ追い出し、パス表記やシャード順の変更でも、照合に失敗すれば全体を再検証する。

## 計測範囲と結果

Debian 13、GCC 14.2、`q4_lite`。2シャード・2,000テンソルの合成モデル。埋め込みは1枚目、出力ヘッドは2枚目。各Q8_0行列は2048×4、8,704バイト。
[プローブ](probe.cpp)は起動前のモデル確認・PLE照会・形状確認の順序を模し、実際の `NativeEmbed::load`、`NativeDense::served_names`、`NativeHead::load` を呼ぶ。
GPUランタイムとカーネルはCPUの代役を使用し、非同期コピーをストリーム同期まで遅らせる。各区間で `open` と `close`、`mmap` と `munmap` の回数が一致し、転送完了前にマッピングを解除していないことを確認した。埋め込み・出力ヘッド・復元したヘッドは全バイトを照合した。

| 条件 | open | mmap 初回 | mmap 2回目 | 2回目の operator new |
| --- | ---: | ---: | ---: | ---: |
| 独立したPLEファイル | 11→10 | 11→5 | 11→2 | 6,113→2,111 |
| モデル内のPLE | 11→9 | 11→4 | 11→2 | 6,113→2,110 |
| 独立したPLE、ヘッダーキャッシュ無効 | 11→10 | 11→10 | 11→10 | 36,265→33,247 |

上表は[実行結果](samples.txt)の `plus_head` までの累計。各ケースは別プロセスで、初回はヘッダーキャッシュが空、2回目はそのプロセス内で再実行した。OSのページキャッシュは落としていない。GNU ldの `--wrap` でプローブから直接呼ぶ関数を数えたもので、システム全体のI/Oではない。割り当て回数はプローブ自身の検査分も含み、標準ライブラリやパス長で変わる。最大RSSではない。

- キャッシュ有効時、ヘッド復元1回の追加分は `open` 2→2回、`mmap` 2→1回。2層×PLEキー有無の4通りの容量見積もりは、`open` 8→8回、`mmap` 8→0回。カウントに重み転送やストレージの実効帯域の意味はない。
- `gguf_split_test` では、別名、順序違い、部分集合、同サイズの差し替え、開いた後でのリネームと参照の寿命、別シャードの重複名、未対応ファミリーのエラー順を確認。キャッシュ有効・無効ともASan/UBSanで通過。実行環境の制約でLeakSanitizerのみ無効。
- CMakeの `gguf_reader_test`、`gguf_split_test`、`gguf_geometry_test`、`model_family_test` は4/4成功。別途CPUで直接ビルドした `ple_reader_test --selftest` はファイル分類8件、8形式、並行読取9構成を通過。

## 再現手順

Linux、GNU ld、G++、CMake 3.24以上、Git、HIP 7.1のヘッダーを使用。基準コミットを含むチェックアウトのルートで実行する。
[再生スクリプト](replay.sh)は基準の変更対象ソースだけを `git show` で取り出し、同じプローブを基準・変更後の両方に対してビルドする。基準の `native_dense.cpp` は単体では `OnDevice` の宣言が不足するため、基準だけコンパイラオプションで宣言ヘッダーを補う。変更後はソースが直接インクルードする。

```bash
bash docs/research/gguf_native_reuse_2026_12_14/replay.sh /opt/rocm/include --objects
```

`--objects` は任意。実際のHIPヘッダーで `generate.cpp`、`native_head.cpp`、`native_dense.cpp` をホストのオブジェクトにコンパイルする。モデルやGPUランタイムは不要。実験時はAMD公式の [Noble amd64 パッケージ一覧](https://repo.radeon.com/rocm/apt/7.1/dists/noble/main/binary-amd64/Packages.gz)から下記を取得し、SHA-256を照合した。どちらも `dpkg-deb -x` で同じ一時ディレクトリに展開し、その下の `opt/rocm-7.1.0/include` を指定した。システムへのインストールはしていない。

| 開発ヘッダー | SHA-256 |
| --- | --- |
| [hip-dev 7.1.25424.70100-20](https://repo.radeon.com/rocm/apt/7.1/pool/main/h/hip-dev/hip-dev_7.1.25424.70100-20~24.04_amd64.deb) | `e0b6ff8b3338cca4bfc7a39ba5c5e7c00b061f938ec350fe94cacb5242a0a47b` |
| [hsa-rocr-dev 1.18.0.70100-20](https://repo.radeon.com/rocm/apt/7.1/pool/main/h/hsa-rocr-dev/hsa-rocr-dev_1.18.0.70100-20~24.04_amd64.deb) | `dcd460b579c9d073e9d4ab85a5a07a78913f90a5c7df2f3ce77e0d7eb2de065e` |

CPUテストを個別に再現する場合は、リポジトリのルートで以下を実行する。PLE自己テストは通常GPUターゲットの一部なので、ここではCPU向けに直接コンパイルする。

```bash
set -eu
r=$(mktemp -d "${TMPDIR:-/tmp}/gguf-tests.XXXXXXXX")
cmake -S engine -B "$r" -DSTRATA_BUILD_TESTS=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_KV_FP8=OFF -DSTRATA_NATIVE_EXPERTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$r" -j2 --target gguf_reader_test gguf_split_test gguf_geometry_test model_family_test
ctest --test-dir "$r" -R '^(gguf_reader_test|gguf_split_test|gguf_geometry_test|model_family_test)$' --output-on-failure
g++ -DSTRATA_GGUF_MAIN_DISABLED -std=c++20 -O1 -g0 -pthread -I"$r/strata_geometry" -Iengine/include -I. \
  -ffunction-sections -fdata-sections -Wl,--gc-sections engine/src/ngram/{ple_reader_test,ple_reader}.cpp \
  engine/src/kernels/ngram.cpp engine/src/artifact/{dequant,gguf_reader}.cpp \
  engine/src/platform/{direct_file,memory,io_priority}.cpp -o "$r/ple_test"
"$r/ple_test" --selftest --dir "$r"
g++ -std=c++17 -O1 -g0 -I"$r/strata_geometry" -Iengine/include -Wall -Wextra -Werror \
  -fno-omit-frame-pointer -fsanitize=address,undefined engine/tests/core/gguf_split_test.cpp -o "$r/split_san"
for cache in 1 0; do
  STRATA_GGUF_HEADER_CACHE=$cache ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$r/split_san"
done
```

**未確認**: CLI全体の起動、シャード探索、Dense本体の転送、実モデルのロード時間、SSDの実I/O、ピークRAM/VRAM、TTFT、推論速度。HIPホストのコンパイルはGPU命令の生成・逆アセンブル、エンジンの最終リンク、RX 7800 XTでの実行の代わりにはならない。実機では同一のSwift資産とPLE設定で起動・最初の応答・定常推論を分け、KLD、Needle、安定性、意図しないスピルとスワップの有無を別に確認する。
