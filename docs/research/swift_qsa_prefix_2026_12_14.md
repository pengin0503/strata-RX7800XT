# Swift 長文生成: QSA 選択の下位桁を確定前に省く

**既定 OFF、RX 7800 XT での時間・品質は未測定。** 変更前は `784aba7b`。速度比較の相手は同じ実行ファイルの既存 Wave32 FoldRelay + packed scan であり、低速な参照版ではない。

## どこを変えたか

- HIP では [select_long_on()](../../engine/src/core/verify_helpers.inl) が false。[通常の検証窓](../../engine/src/core/verify_record_qsa.inl) は `qsa_block_scores` → `qsa_block_topk`。[`verify_init.inl`](../../engine/src/core/verify_init.inl) の固定行幅は `max_cells / 4 + 2`。40,960 セルなら 10,242 ブロックで、[`register<11>`](../../engine/src/kernels/cuda/qsa_select.cu) の範囲に入る。
- `STRATA_QSA_PREFIX=1` でのみ有効。gfx1101 Wave32、ブロック幅 4、K=2,048、出力幅 2,051、行幅 8,192～11,264、ブロック数未指定、1～8 行が条件。検証窓以外でもこの条件に合う呼び出しは対象。ブロック数を渡す prefill は対象外。`STRATA_TOPK_OLD` は値を問わず存在すれば参照版が優先。
- グラフに固定するのは容量。実際のセル数・完成ブロック数・選択幅は毎回デバイス上の step から読む。2,051 セル以下なら従来と同じ恒等選択。投機棄却後の巻き戻しに対して前回の境界や候補を使い回さない。スコア演算、KV、MTP、生成上限は変更しない。
- 従来から各行のキーはレジスタに一度読む。分割して再統合する方式では追加のカーネル起動や作業領域が生じるため、今回は単一 CTA の中で処理を減らした。

## 選択が変わらない理由

[実装](../../engine/src/kernels/cuda/qsa_select_topk_kernels.cuh) は既存の 8 bit ごとの重み付きヒストグラムで、境界バケットを決めたスレッドが次のどちらかなら、桁と同じ共有ワードに停止ビットを立てる。

1. **バケットの合計が 4 セル以下**。空でないブロックは末尾の最大 1 個を除き必ず 4 セル。したがって境界には有効ブロックが 1 個しかない。途中まで採るときも同じブロックの先頭から採ればよい。例えば 4 + 1 は 2 ブロックなので停止不可。
2. **バケット全体が残り枠と同数**。内部の順位に関係なく全セルを採る。

既存バリアの後に CTA 全体で同じ停止判定を行う。[未処理の下位ビットを 0 と 1 で埋めた閉区間](../../engine/include/strata/kernels/qsa_prefix.hpp) を作り、上端より大なら確定、区間内なら同順位として、カウントと書き出しの両方で使う。同順位の低い ID 優先・時系列順を維持し、上端 `0xffffffff` でも加算しない。どちらの条件にも合わなければ 4 桁を処理する。

行内は 45,056 セル以下なので 32 bit、行間オフセットは 64 bit のまま。確定数は 2,051 未満で packed scan の下位 12 bit から桁上がりしない。1 桁省くとヒストグラムの初期化・更新・集約と CTA バリア 3 回が不要になる。境界の同点が多いと省けず、分岐や区間判定の負荷で逆転し得る。

## GPU なしでの確認

```bash
cmake -S engine -B build-host -DSTRATA_CHECKS_ONLY=HOST -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_KV_FP8=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-host --target qsa_prefix_test
ctest --test-dir build-host -R '^qsa_prefix_test$' -V
python3 -B -m unittest tools.test_bench_swift_q4lite tests.test_bench_swift_long
```

[CPU 検査](../../engine/tests/qsa_prefix_test.cpp) は同じ停止判定と packed scan のモデルを、独立の安定ソート＋セル展開と比較。小規模 34,816 条件、末尾 0～3 セル、符号付きゼロ、NaN、無限大、隣接キー、逆順、巻き戻し、パディングを検査した。ASan/UBSan でも一致。32K からの 8 区間 × 4 行で、合成した連続的なスコアは 128 → 96 桁、丸めたスコアと全同点は各 128 → 128 桁。これはヒストグラム反復数であり、実モデルの分布でも速度向上率でもない。

`qsa_select.cu` 全体を Debian Clang 19.1.7、[AMD HIP / HSA 7.1 ヘッダー](gguf_native_reuse_2026_12_14/README.md)、[LLVM 19 用に AMD 6.3 の device libs](https://repo.radeon.com/rocm/apt/6.3/pool/main/r/rocm-device-libs/rocm-device-libs_1.0.0.60300-39~24.04_amd64.deb) でオフラインコンパイルした。実運用 ROCm のビルドやデバイスリンクの代用ではない。

```bash
# SDK=/path/to/rocm-7.1.0  BITCODE=/path/to/rocm-6.3.0/amdgcn/bitcode
flags=(-std=c++20 -x hip --offload-arch=gfx1101 --rocm-path="$SDK" --hip-path="$SDK"
       --rocm-device-lib-path="$BITCODE" -mno-wavefrontsize64 -O3 -DNDEBUG -DSTRATA_USE_HIP=1
       -DSTRATA_HAVE_QWEN35=1 -DSTRATA_KV_FP8=0 -DSTRATA_HIP_ARCHS='"gfx1101"' -DSTRATA_WMMA_GFX11=1
       -Ibuild-host/strata_geometry -Iengine/include/strata/hip_compat -Iengine/include -I. -isystem "$SDK/include")
clang++-19 "${flags[@]}" --cuda-device-only -S engine/src/kernels/cuda/qsa_select.cu -o build-host/qsa.s
grep -A12 -E '\.size.*block_topk_reg_kernelILi11' build-host/qsa.s
```

| LLVM のカーネル情報 | 通常の `register<11>` | prefix |
|---|---:|---:|
| codeLenInByte | 18,900 | 11,776 |
| VGPR / SGPR | 68 / 54 | 63 / 61 |
| LDS bytes / CTA | 32,908 | 32,908 |
| ScratchSize | 0 | 0 |

この条件では通常の 1 スレッドあたり最大 11 ブロック版の関数本体は変更前と機械語まで一致した。別サイズの版やエンジン全体のバイナリ一致を意味しない。静的コード長や VGPR 数から実行時間は求められない。HIP コンパイラのホスト側が Wave64 を仮定する問題も修正し、実際のデバイス側 Wave64 指定は引き続きコンパイル時に拒否することを確認した。

## 実機で比較する手順

HIP gfx1101 / q4_lite で `qsa_topk_parity` と `strata` を用意する。まず前者で参照版との全選択 ID 一致を確認する。`--selftest` は容量 40,960 の 2,054 / 32,771 / 40,960 セルを含む。比較対象の速度は各実行の **dispatched** 同士とし、参照版比は使わない。

```bash
unset STRATA_TOPK_OLD
for x in 0 1; do
  STRATA_QSA_PREFIX=$x build-swift-gfx1101/qsa_topk_parity --selftest || exit 1
done
# common は docs/SWIFT_LONG_AB.md の配列 (max-context 40960)
args=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata"
      --arm qsa-prefix --repeats 4 --out results/swift-qsa-prefix)
python3 tools/bench_swift_long.py "${args[@]}" --dry-run
python3 tools/bench_swift_long.py "${args[@]}"
```

[長文 A/B](../SWIFT_LONG_AB.md) は A=0 / B=1。各 B プロセスの選択ログと行幅を照合し、A にも出た場合や B に出なかった場合は打ち切る。ログはホスト側の経路選択（グラフ記録を含む）であり、実行回数や停止回数の証明ではない。別の GPU トレースで通常版と `block_topk_reg_kernel<11, true>` の実行・総時間を照合すること。短文では恒等選択が多く、選択ログがあっても桁数削減は起きないことがある。

採用には JA / Code 非劣化、32K + 2K / 8K での反復可能な非トレース時間短縮、終盤 1K ごとの低下なし、全生成 ID 一致が必要。prefill と TTFT は別に確認する。8 位置の KL ≤ 0.006 は予備検査で、別途コーパス KL、Needle 3/3、長時間安定性、RAM / VRAM ピーク、意図しない退避と swap がないことを確認するまで既定値を変えない。
