# 複数 GPU の自動分割時に、パックの容量表を一度だけ解析する

[分割探索](../../engine/src/program/generate.cpp)のうち、**後段 GPU に残す重みと、先頭 GPU から除く重みの容量計算**が対象。合成した 40 層・1,021 行のパックで、2 枚構成を模した計算の中央値は 55.93 ms から 2.22 ms に短縮した。実機の起動時間ではない。**RX 7800 XT 単体ではこの探索を通らない。**

## 到達条件と計測範囲

- 基準は `280f8fa691139810df3ecaf2551f7c8fc95a8dce`。複数 GPU を用いる `--serve --layer-split auto` で、探索時に `trim`、`late_weights`、`split_auto` がすべて真で、除外する重みが先頭・後段で一致する場合だけ使う。明示した分割、早期に固定された分割、分割取り消し、トリム無効は対象外。
- 比較したのは [C++ テスト](../../engine/tests/split_pool_index_test.cpp)が出力する `legacy` と `prefix`。前者は従来の行名分類と本番の `WeightTable::pool_bytes`、後者は本番の [SplitPoolIndex](../../engine/src/core/weights.cpp)。分割候補の作成、プロファイルの評価、GGUF の投影行列の見積もり、GPU メモリ確保・転送は計測外。ファイルは毎回作成し、直後に読む。実際の Swift パックや GPU は使わない。
- 40 層で最初の探索をすべて実行すると、後段の異なる区間は 2 枚で 38、3 枚で 740。`carve_memo` が同一区間の再計算を防ぐ。既定の「カードを減らした場合」の助言も含め、[without_first](../../engine/include/strata/program/split_rules.hpp) に分割位置の例 19 と 12/26 を渡す。2 枚なら [0,40)、3 枚なら [0,26)、[0,0)、[0,40) が加わる。合計はそれぞれ 39、743 区間。これとは別に、先頭 GPU から各層を一つずつ外した 40 通りを比較する。全起動に共通の回数ではない。

## 結果

Linux x86-64、g++ 14.2.0、tmpfs。各組を交互に 6 回実行した。容量の配列と各層の行名・順番はすべて一致した。

|構成の例|実装|index.txt の open 回数|解析に渡した行数|ホスト経過時間の中央値（最小〜最大、ms）|
|---|---|---:|---:|---:|
|2 枚|従来|119|121,618|55.93（49.49〜106.37）|
|2 枚|今回|80|1,022|2.22（1.56〜3.80）|
|3 枚|従来|1,527|1,560,594|690.30（622.75〜837.65）|
|3 枚|今回|784|1,022|6.82（5.95〜15.45）|

行数は成功した `fgets` の回数で、ヘッダー 1 行を含む。**読み直しは残る**。毎回ファイルを開き直し、`fread` で内容を比較するため、更新日時とサイズが同じでも変更を検出できる。表は物理ディスクの読み出し量ではない。再利用するのは解析結果で、ファイル確認まで定数時間になるわけではない。

## 正しさの条件

除外対象を除き、元と同じく各行を個別にアラインメント単位へ切り上げてから層別の累積和を取る。`blk.` 以外と名前に `ple` を含む行は全区間に残す。後段ではルーターを特別扱いしない。除外集合が空なら後段はヘッダー値を使い、先頭のトリム計算はそれでも行ごとの合計を使う。容量 0 の除外行でもこの区別は必要。

ファイルの不一致、1 MiB 超、重複名、想定外の行・ヘッダー、範囲外の層、切り上げや合計のオーバーフローなどでは従来の処理に戻す。合計があふれても、その行を除けば成功する候補まで失敗させない。探索後に表を破棄し、実際のロードは従来通りに容量を確認する。`NativeDense::weight_bytes_for`、HC-Q8、PLE のロード、投影行列の確保単位は変更しない。

## 再現

リポジトリのルートから Bash で実行。CMake 3.24 以上、GNU ld、g++ を使う。

```bash
set -euo pipefail
work=$(mktemp -d)
cmake -S engine -B "$work/host" -DSTRATA_CHECKS_ONLY=HOST -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_ENABLE_KV_FP8=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/host" -j2
ctest --test-dir "$work/host" --output-on-failure -j2

src=(-Iengine/tests/weight_staging_mock -Iengine/include
     engine/tests/split_pool_index_test.cpp engine/src/core/weights.cpp)
g++ -std=c++17 -O2 -Wall -Wextra -DSPLIT_POOL_COUNTERS "${src[@]}" \
    -Wl,--wrap=fopen,--wrap=fgets -o "$work/counter"
unset STRATA_TEST_PREFIX_FIRST
for i in 1 2 3; do
    "$work/counter"
    STRATA_TEST_PREFIX_FIRST=1 "$work/counter"
done
g++ -std=c++17 -O1 -g -Wall -Wextra -fno-omit-frame-pointer \
    -fsanitize=address,undefined -no-pie "${src[@]}" -o "$work/san"
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$work/san"
```

今回の構成でホストテスト 51/51、追加テストの ASan / UBSan は合格。ptrace 下で LeakSanitizer は動作しないため、リーク検査は未実施。

HIP のホスト側 2 ファイルについても、[前回の検証](native_dense_startup_2026_12_14/README.md)と同じ hip-dev / hsa-rocr-dev 7.1 を使い、以下でオブジェクトを作成した。上の `work` を引き継ぎ、`HIP_DEB` と `HSA_DEB` に各ファイルのパスを指定する。

```bash
dpkg-deb -x "$HIP_DEB" "$work/sdk"
dpkg-deb -x "$HSA_DEB" "$work/sdk"
for file in engine/src/core/weights.cpp engine/src/program/generate.cpp; do
    g++ -std=c++20 -O1 -g0 -Wno-unused-result -D__HIP_PLATFORM_AMD__=1 \
        -DSTRATA_USE_HIP=1 -DSTRATA_HAVE_QWEN35=1 -DSTRATA_KV_FP8=0 \
        -DSTRATA_HIP_ARCHS='"gfx1101"' -DSTRATA_WMMA_GFX11=1 -DSTRATA_VERSION='"0.1.72"' \
        -I"$work/host/strata_geometry" -Iengine/include/strata/hip_compat -Iengine/include -I. \
        -isystem "$work/sdk/opt/rocm-7.1.0/include" -include engine/include/strata/hip_compat/cuda_runtime.h \
        -c "$file" -o "$work/$(basename "$file" .cpp).o"
done
```

GPU 版のリンク・実行、起動時間、推論速度、KLD、Needle、RAM/VRAM ピーク、スピルは未測定。実機で検証するなら、同じモデルと GPU 構成で両版に `--serve --layer-split auto --trim-stage-weights` を指定し、決定した分割位置、各ステージの見積もりと実使用量の警告、起動時間を比べる。異なる GPU バックエンドを混在させられることを示すテストではない。
