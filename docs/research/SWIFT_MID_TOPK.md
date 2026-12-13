# Swift GGUF: T2-4 中間層 Top-K（実験用、既定 OFF）

`strata` の q4_lite / gfx1101 で **ターゲットの出力を変える** 比較用実装。単一 GPU、部分常駐、通常の非バッチ verify window、GPU hit plan（`STRATA_VERIFY_DEVICE_HITS=1`、`--pcie-frac 0`）に限定する。全常駐、ホスト計画、複数 GPU、バッチ、パイプライン、prefill、ドラフタ、`strata-mix` は対象外。IQ3_XXS というファイル名ではなく形状（40 層、hidden 2048、FF 512、256 experts、K=8）で判定する。次の設定は Swift 専用の比較プロセスだけに渡す。

- A: 両方の `STRATA_SWIFT_TOPK_*` を未設定。
- B1: `STRATA_SWIFT_TOPK_MASS=0.92`。上位 8 件の重み和の 92% 以上を保つ最小の K（5〜8）。閾値は 0.92 以上 1 未満。
- B2: `STRATA_SWIFT_TOPK_MID=6`。固定 6 件。
- 併用・不正値は無効。別の剪定（cold dynamic、tail skip、decoupled K1/K2）は使わない。プロセスごとに起動し直す。

A/B とも同じ Swift Heretic IQ3_XXS、PLE Q8_0 direct、同じ MTP・語彙・常駐プロフィール・メモリ上限・プロンプトを使い、同じ device-hit 設定にする。B で標準エラーに `experimental Swift top-k layers 6..33` がなければ当該グラフは比較対象外。別走の `STRATA_ROUTE_DUMP` なら、各 expert の rows 合計で実際の計画行数を確認できる（B2 正常時は中間層が 6 × token 数、境界層は 8 × token 数）。`--dump-routing` の ID は元の 8 件のままなので削減の証拠にはならない。

## 処理と検証

層 0〜5 と 34〜39 は従来通り。6〜33 では既存の hit plan 内で各行の順位を保持し、選んだ重みの和が元の和に戻るよう再正規化。切った末尾だけ重みを 0 にし、GPU の計画とホストの重複集約の**前**にその行を除く。同じ expert が他の token で必要な場合は残す。重み付き doorbell で GPU の判定を共有し、既存の skipped 行処理で CPU の再使用バッファをゼロ埋めする。追加の GPU 起動・新規デバイスバッファは不要。ただし重みと入力の転送、同期、再正規化の負荷もある。行数の削減を実測速度に換算しない。

```sh
cmake -S engine -B build-host -DSTRATA_CHECKS_ONLY=HOST
cmake --build build-host --target swift_mid_topk_test
ctest --test-dir build-host -R '^swift_mid_topk_test$' --output-on-failure

# gfx1101: q4_lite HIP、STRATA_BUILD_TESTS=ON のビルドで実施
cmake --build build-hip --target hip_swift_mid_topk
ctest --test-dir build-hip -R '^hip_swift_mid_topk$' --output-on-failure
```

HIP テストは合成入力で全 hit・全 miss・混在に切り替え、同一グラフを再実行して重みと計画全体をホスト参照と照合する。対象 GPU 不在は skip であり合格ではない。採用にはこれに加え、実機で同一入力列に対する verify の固定ベースライン比 KLD ≤ 0.006、32K Needle 3/3、意図しない spill 0、JA / Code の反復速度測定が必要。未測定の場合は既定 K=8 のままにする。
