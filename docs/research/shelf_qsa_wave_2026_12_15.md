# Shelf → Swift: QSA の候補を捨てずに加算をまとめる

基準 `d1b83bf8`。**既定 OFF、RX 7800 XT 実測なし。** Shelf の [Wave32 同一 bin 集約](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/src/shelf/kernels/optimized/qsa.hip#L1062-L1107) の発想を、Strata の重み付き 8 bit radix 用に再設計した。元の 11/11/10 bit の選択や近似的な候補短縮は移植していない。

## 適用範囲と正確性

[検証窓](../../engine/src/core/verify_record_qsa.inl) から [通常の top-k](../../engine/src/kernels/cuda/qsa_select.cu) へ。HIP では [select_long_on](../../engine/src/core/verify_helpers.inl) が false で、別の multi-CTA 実装にある先頭一致集約はこの経路に効かない。新経路は `STRATA_QSA_PREFIX=1` **かつ** `STRATA_SHELF_QSA_WAVE=1` の時だけ。gfx1101 Wave32、実ブロック数指定なし、1～8 行、幅 4、K=2,048、出力容量 2,051、固定行幅 8,192～11,264 ブロックという [prefix](swift_qsa_prefix_2026_12_14.md) の条件を引き継ぐ。`STRATA_TOPK_OLD` が存在すれば参照版優先。短い全件採用行は集約前に恒等選択を返す。

- [先頭桁のみ](../../engine/src/kernels/cuda/qsa_select_topk_kernels.cuh)、各 wave の lane 0 にある先頭 2 キーの大きい方の上位 8 bit 付近から、連続する 3 bin を選ぶ。窓の先頭を 0～253 に制限。外側の bin は元の重みを加算するだけ。窓は候補の順位や採否に関与しない。
- 空きレーンは 0 を寄与。各レーンは自分の有効区間内の**完成ブロック本数**を [10 bit × 3](../../engine/include/strata/kernels/qsa_prefix.hpp) で数える。各桁は最大 32 × 11 = 352 本で桁上がりしない。セル数 1,408 を先に詰めると壊れるため、全 32 レーンの整数 butterfly 和を取ってから各桁を 4 倍する。空きレーンも必ず和に参加し、分岐中の ballot は使わない。
- 末尾は 0 なら無視、1～3 セルなら独立加算。同じ bin に重なるため集約分の書き戻しも atomic。各 bin の総数は一致し、その後の下位桁、同点時の低 ID 優先と時系列出力は共通。NaN 最下位・±0 同順位・無限大の扱いも元の order_key のまま。グラフ再生ごとの step から処理し、棄却後や巻き戻し前の順位・集約を再利用しない。

## オフライン検査

`qsa_prefix_test` で通常集計と全 256 bin、独立の安定ソートと全 ID・余白を比較。小規模 34,816 条件、0/255 端、満杯 352 本、同点、部分末尾、非有限、巻き戻しを含む。32K から 8 区間 × 4 行での **CPU モデルの論理的 atomicAdd 回数** は次のとおり。測定時間でも、GPU 命令発行数でもない。

| 合成キー | 先頭桁 prefix → 集約 | 全桁 prefix → 集約 |
|---|---:|---:|
| 4 頭 ReLU | 294,912 → 49,364 | 363,078 → 117,530 |
| 丸めた ReLU | 294,912 → 49,314 | 369,243 → 123,645 |
| 全同点 | 294,912 → 1,004 | 1,179,648 → 885,740 |
| 一様な 32 bit 順序キー | 294,912 → 292,847 | 296,135 → 294,070 |

[前回のオフライン手順](swift_qsa_phases_2026_12_14.md) の Clang 19.1.7 + gfx1101 で prefix → 集約は VGPR 63、SGPR 61、LDS 32,908 B/CTA、scratch 0、LLVM Occupancy 16 のまま。codeLenInByte は 11,776 → 12,916。既存 register 5 種（11 通常・prefix、19、33、66）は同一条件で ELF の各 .text セクションが変更前とバイト一致。直接の全員一致試作と 8 レーン閾値の試作はそれぞれ VGPR 90、89 で不採用。実行時は追加の判定と DPP 和があり、特に散らばったキーでは遅くなり得る。

## 固定 shortlist を採用しなかった理由

[Shelf の設定](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/include/shelf/kernels/optimized/qsa.h#L43-L54) と [到達条件](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/src/shelf/inference/execution/qsa_dispatch.hip#L27-L39) では通常 147,456 ブロックから。Swift の 32K～40K は 8,192～10,240 完成ブロック。以下は仮に閾値を下げた場合の検査で、Shelf 実行結果ではない。Strata の [既存 two-pass](../../engine/src/kernels/cuda/qsa_select_two_pass.cuh) は CUDA の TF32 再計算用で HIP は無効。比較相手は通常の FP32 multi scorer + register 版。

- 16 ブロックを 1 群、512 群、q=(1,1) とする。先頭 256 群は (1,0) と (0,1) を交互に、残りは (0.625,0.625) を並べる。他成分・他の頭はゼロ。[λ=.5 の粗い点](https://github.com/kusuriya-labs/shelf/blob/c65c1d1f1742e2f9f0ad2819a6e0222a2dd54578/src/shelf/kernels/optimized/qsa.hip#L1606-L1638) は 1.50 対 1.25 だが実際は 1.00 対 1.25。上位 256 群に絞ると真の勝者がすべて消える。厳密な箱の上界でも 2 対 1.25 なので、固定数による選別は不正確。
- 厳密化するなら FP32 の各成分の最小・最大を保持し、q の符号に従って端点を選ぶ。有限・途中 overflow なし・同じ丸めと同じ積和の順序なら単調性で上界になる。十分な実セルを正確に採点した下限と比べ、**厳密に下回る群だけ**を除外する。同点、非有限・範囲外、未完成群、加点のある末尾は正確に再評価。巻き戻し・復元で変わる群は再構築する必要がある。
- [再現スクリプト](shelf_qsa_screen.py) は 4 頭 × 128 の FP32、乗算と加算を個別に丸める CPU 検査。HIP の FMA や Shelf の BF16 を模擬したものではない。独立キーで上位 513 ブロック中 300 しか固定 shortlist に残らない。真の閾値を既知とする理想条件と、上界上位 64 群を先に採点する場合を比較した。

| 合成分布 | 除外群 / 512（理想・64 群先行） | 先頭桁の加算回数（32/24/16/8 レーン一致・今回の集約） |
|---|---:|---:|
| 独立 | 0 / 0 | 8,192 / 8,192 / 7,083 / 5,620 / 1,415 |
| 群中心 + 0.4 × 雑音 | 0 / 0 | 8,192 / 8,169 / 6,910 / 5,457 / 1,625 |
| 同 0.05 | 272 / 272 | 8,192 / 8,051 / 6,559 / 5,331 / 1,620 |
| 同 0.005 | 465 / 448 | 8,192 / 8,146 / 6,557 / 5,359 / 1,809 |

各群の両端点を 1 回読み、元のキーと同じ大きさと仮定しても、読出量を減らすには 512 × 2 ÷ 16 = 64 群を**超えて**省く必要がある。粗点計算・追加起動・複数行でのキー共有・再構築は別負担。実際の連続 16 ブロックが強く相関する証拠がないので、本体には入れない。

## 再現と実機判定

```bash
# Python + NumPy、HOST の q4_lite ビルド
python3 -B docs/research/shelf_qsa_screen.py
cmake --build build-host --target qsa_prefix_test
ctest --test-dir build-host -R '^qsa_prefix_test$' -V
python3 -B -m unittest tools.test_bench_swift_q4lite tests.test_bench_swift_long tests.test_profile_swift_qsa
# HIP gfx1101、STRATA_BUILD_TESTS=ON
cmake --build build-swift-gfx1101 --target qsa_topk_parity strata
unset STRATA_TOPK_OLD
for x in 0 1; do
  STRATA_QSA_PREFIX=1 STRATA_SHELF_QSA_WAVE=$x build-swift-gfx1101/qsa_topk_parity --selftest || exit 1
done
# common は docs/SWIFT_LONG_AB.md の配列。arm ごとに別の新規出力先を使う
base=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata" --arm shelf-qsa-wave --repeats 4)
python3 tools/bench_swift_long.py "${base[@]}" --out results/swift-wave --dry-run
python3 tools/bench_swift_long.py "${base[@]}" --out results/swift-wave
python3 tools/profile_swift_qsa.py "${base[@]}" --reference-suite results/swift-wave/suite.json \
  --side B --max-new 8192 --out results/rocprof-wave-B-8192
```

**GPU parity の PASS だけでは不足。** 他 GPU や未対応条件では従来版に戻る。A の `gfx1101 prefix register<11> selected stride=10242` と B の `gfx1101 shelf-wave register<11> selected stride=10242` の両方を確認。ホストの選択ログだけでも実行証明にはならない。A/B × 2K/8K の [別プロセス診断](swift_qsa_phases_2026_12_14.md) では A=`block_topk_reg_kernel<11,true>`、B=`block_topk_shelf_wave_kernel` を照合し、同期付き時間を性能値に混ぜない。通常版対 prefix は別に `--arm qsa-prefix`。短文 JA・Code 非劣化、32K + 2K / 8K の非トレース速度、終盤の低下、prefill・TTFT、全生成 ID・サンプル logits 一致、コーパス KL ≤ 0.006、Needle 3/3、安定性、RAM/VRAM、意図しない退避と swap なしを確認するまで既定を変えない。
