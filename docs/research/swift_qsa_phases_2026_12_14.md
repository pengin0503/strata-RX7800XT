# Swift 32K + 2K / 8K: QSA の作業量と投機の採択率を分けて見る

**RX 7800 XT 実機では未計測。** 既定のスコア計算のコンパイラ対策、[選択の早期終了](swift_qsa_prefix_2026_12_14.md)（既定 OFF）、同期を入れる診断は別物。各々の効果を分離する。

## 1. 共有キーをプライベートメモリに書かせない

[通常のデコード](../../engine/src/kernels/cuda/qsa_select.cu)では行数が 1～8、実ブロック数の指定なしで `block_scores_multi_kernel` を使う。[本体](../../engine/src/kernels/cuda/qsa_select_scores_warp.cuh)は末尾用 `kd` と完成ブロック用 `kp` を読み込んで使い回すが、両方の変数と行別モードの参照先を lvalue のまま選ぶと、Clang が変数をメモリに置いて選択後のポインタから読み直していた。共有キーの候補を `float4(kd)` / `float4(kp)` の**値**にする。型変換、再量子化、加算順やカーネル起動の変更はない。独立行のキーは従来どおり各行のポインタから読み、共有キーと混ぜない。

`b9d701c01` のスコアラーと、この変更だけを加えたものを [同じオフライン条件](swift_qsa_prefix_2026_12_14.md)（Clang 19.1.7、HIP 7.1 ヘッダー、LLVM 19 用 6.3 device libs、gfx1101）で比較。前ページの `flags` に CMake の gfx11 オプションを追加する。

```bash
flags+=(-mllvm -amdgpu-dpp-combine=true -mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false)
clang++-19 "${flags[@]}" --cuda-device-only -S engine/src/kernels/cuda/qsa_select.cu -o build-host/qsa.s
grep -A18 -E '\.size.*block_scores_multi_kernel' build-host/qsa.s
```

| multi の静的出力 | 変更前 | 変更後 |
|---|---:|---:|
| ScratchSize / lane (B) | 48 | 0 |
| scratch_store_b128 / flat_load_b128 の命令箇所 | 4 / 1 | 0 / 0 |
| codeLenInByte | 2,224 | 2,152 |
| next_free_vgpr / VGPRBlocks | 39 / 4 | 43 / 5 |
| SGPR / LDS (B/CTA) / LLVM Occupancy | 28 / 16,512 / 14 | 28 / 16,512 / 14 |

静的な 4 箇所が必ず 4 回実行される意味ではない。VGPR の割当単位は増える。コンパイラの Occupancy が同値でも、実効占有率や速度は分からない。別経路の slots は ScratchSize 48→0、slot_groups_multi は 176→144 で残る。全カーネルの scratch 消滅やホストへの退避削減を示すものではない。

- 一時 CPU 検査: 新旧のキー選択式を実際の HIP `float4` で、独立した配列添字の参照値と 16 B 単位で照合。共有・独立それぞれ完成 42,469,184、末尾 11,520、合計 84,961,408 ベクトルが一致。1～8 行、末尾 0～3 セル、±0、NaN、±∞ 込み。ASan/UBSan で共有キーの逆転と独立行の取り違えを注入するとどちらも不一致。最初の積から書き出しまでの正規化した LLVM IR も一致。実機の浮動小数点結果の保証ではない。
- 実機では `STRATA_BUILD_TESTS=ON` の HIP ビルドで下記を実行。独立の実ブロック数指定 warp 版と全スコアをビット比較し、参照 top-k と ID の順序・余白を検査する。ハッシュや推論結果だけで代替しない。追加の `QSA_BENCH_DECODE=check` はベンチのみ。速度はこのモードで測らない。

```bash
cmake --build build-swift-gfx1101 --target qsa_select_bench
(
  unset STRATA_SCORES_MULTI STRATA_SCORES_HALVE STRATA_QSA_ROWS STRATA_QSA_INDEXER_INT8 STRATA_TOPK_OLD STRATA_QSA_PREFIX
  for ctx in 11 2051 32768 32771 40960; do
    for t in {1..8}; do
      QSA_BENCH_DECODE=check build-swift-gfx1101/qsa_select_bench "$ctx" "$t" 1 40960 || exit 1
    done
  done
)
```

スコア計算の速度比較は**この 1 行だけが違う**ビルドを用い、[別バイナリ A/B](../SWIFT_LONG_AB.md#comparing-two-revisions-instead-of-two-settings) で行う。`--arm` は併用しない。単独カーネルの補助計測は各ビルドで `QSA_BENCH_DECODE=1 …/qsa_select_bench 40960 3 100 40960`。これは長文の実効速度ではない。

## 2. 別プロセスで、どこで時間が増えたか調べる

[計測ツール](../../tools/profile_swift_qsa.py) は Linux / HIP、単一 gfx1101、Swift native、`--max-context 40960` が条件。`--arm qsa-prefix` では **同じ**スコアラーのまま A=通常 top-k、B=早期終了を比較する。[別の `--arm shelf-qsa-wave`](shelf_qsa_wave_2026_12_15.md) では A=早期終了、B=早期終了＋先頭桁集約。[長文手順](../SWIFT_LONG_AB.md#run) の `common` を設定し、変更後の同一ビルド・同一ファイル・同一環境で完走した `suite.json` を使う。出力先は毎回新規。古い suite や別ホストのコピー、未測定の plan は不可。

```bash
base=("${common[@]}" --binary "$PWD/build-swift-gfx1101/strata" --arm qsa-prefix --repeats 4)
# 未取得の場合のみ。通常の短文対照・長文計測。rocprofv3 で包まない。
python3 tools/bench_swift_long.py "${base[@]}" --out results/swift-prefix-control
# まず 2K の A を確認。十分な空き容量がある場合のみ、B と 8K も同様に実行。
profile() {
  python3 tools/profile_swift_qsa.py "${base[@]}" \
    --reference-suite results/swift-prefix-control/suite.json --side "$1" --max-new "$2" \
    --out "results/swift-rocprof-$1-$2" "${@:3}"
}
profile A 2048 --dry-run
profile A 2048
# profile B 2048
# profile A 8192
# profile B 8192
```

- [AMD rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-rocprofv3.html) と [ROCTx](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-rocprofiler-sdk-roctx.html) の `librocprofiler-sdk-roctx.so.1` が必要。通常実行には不要。外から ROCPROF 設定を継承しない。ツールが通常の長文 trace と同じコマンドを再構成し、`--marker-trace --kernel-trace --memory-copy-trace --output-format csv` を指定。提示された JSON 内のコマンドを実行する仕組みではない。
- ログに入出力 ID が残る。CSV は数百万行・GiB 単位になり得る。空き容量、RAM と swap を確認し、複数プロファイルを並列実行しない。診断の標準出力と `phases.json` のみで概要を確認できる。分析は CSV を逐次処理し、時刻端点は 1 イベント計 8 B の整数配列に分割保存。追加で辞書、追跡 ID ビットマップ、約 67 ms ごとの整列領域が必要。収集ツール自体や CSV の消費量とは別。
- 照合するのはバイナリ・入力ハッシュ、ファイル属性、設定、GPU 表示、8 位置 KL、全出力 ID のダイジェスト。単一バイナリ方式では PLE・MTP の全バイトを再ハッシュしない。長さ不足、EOS 早期終了、幅縮小、実行失敗、swap 使用時などは不採用。診断は 1 時間でタイムアウトし、再試行時は別ディレクトリを使う。

### 範囲と判定

[生成ループ](../../engine/src/program/generate.cpp) は初回 1 トークンを TTFT として除外。診断に限り開始前と各区間末尾（最終含む）にデバイスを同期する。2K なら 3 回、8K なら 9 回。1,024 トークンの境界をまたぐ採択は分割せず、実際の `first_token..last_token` で記録する。各回の [ver.run](../../engine/src/core/verify.cpp) は元々終了前に同期するので、内側の ROCTx 範囲には追加の待ちを置かない。

- 同一ディレクトリ内の `<pid>_{marker_api,kernel,memory_copy}_trace.csv` のみ。処理対象 PID、実行ごとの印、マーカースレッド、ラウンド・生成済み数・幅 T・suffix 区分を突き合わせる。グラフの Correlation_Id 一致だけや時刻の部分的な重なりだけでは帰属させない。グリッドは work-item 数として検査。
- 1 回につき trunk 10 層 × T 行の register 版 top-k、INT8 KV append、attention の chunk と merge、top-k 起動数と同数の multi scorer を要求。集計が合わない、境界をまたぐ、別デバイス、曖昧なマーカー、欠けたドメインや未対応スキーマは報告を作らない。検証外の draft attention などは `other`。コピーは方向別で、H2D 全部を KV とみなさない。全 SDK イベントの無欠損までは証明しない。収集側の欠落警告があれば破棄する。
- `observed_union_ns` は観測したカーネル・コピー区間の和集合、各分類の `union_ns` はその分類内の和集合、`solo_ns` は他分類と重ならなかった時間。**分類の和を経過時間にしない**。差分を GPU の空転や短縮可能時間と決めつけない。未観測の分類は 0 とは限らない。`dispatch_resources` はスコア・選択の `Scratch_Size` と `VGPR_Count` の報告値で、転送量ではない。
- `observed_us_per_token` が増えたら、まず `verify_us_per_row` と `tokens_per_round`、MTP と suffix の採択率を分けて確認する。行あたり一定で 1 ラウンドの出力が減ったなら、スコア計算を変えるより採択率を先に疑う。採択率は選んだ提案に対するもの。末尾の採択数は出力上限で切られる前の数。候補なしは null。

`python3 -B -m unittest tests.test_profile_swift_qsa` は実機を模擬した CSV で重複時間、別 PID、欠損、誤ったグリッドやリソース、逆順到着、出力の一致を確認。別の合成 8K 例で末尾 8,192 までの 8 区間を確認した。実機の記録ではない。**この診断は加速判定に使わない**。採用判断には通常の非トレース A/B、短文 JA / Code 非劣化、長文の prefill・TTFT・終盤の確認、全生成 ID、コーパス KL ≤ 0.006、Needle 3/3、安定性、RAM / VRAM ピーク、意図しない退避・swap なしが別途必要。
