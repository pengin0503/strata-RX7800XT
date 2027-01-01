# RX 7800 XT と RTX 3060 の FFN 転送を検証する

> **2026-12-29 実機検証済みステータス（Active 2-GPU Hetero）:** RX 7800 XT（`gfx1101` 16 GB, headless `15,872 MiB`）+ RTX 3060（`sm_86` 12 GB, OCuLink PCIe Gen3 x4, `--gpu2`）構成は現役の本番経路。2026-12-29 実測で **256K Needle 3/3 (`104.59 tok/s`)**・**`65/35` Vocab-Parallel LM-Head (`KL=0`, `-33.5%`, `-368.5 MiB` AMD VRAM)**・**CUDA `sm_86` 68 カーネル全本レジスタスピル `0 B`** を達成済み（詳細は [`RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229`](RX7800XT_MEASURED_LEDGER.md#hetero-2gpu-20261229)）。以下の各節は個別コミット時点のオフライン検査ログを履歴として保持しています。

Tree16 と作業領域、RTX の Q5_K の比較元は `3a84f60e9`。**変更後の速度と出力品質は未測定**。実機では PCIe Gen3 x4 の条件、モデルとドラフト、画面出力、分割数を揃える。過去の PF128 と Q6_K の比較元は `0e927b8d1`、CUDA 出力と読み込みは `5bd37eb21`、転送経路全体は `01d8b7687`。

## Citri の処理記録と Top-16 を取り入れた変更

比較元は `53f7e5939`。Strata の Native KFD と CUDA を使い、Vulkan の依存は追加していない。以下はオフライン検査の結果で、GPU 実行時間と品質は未測定。

- `094cfca5d` は [Citri の Top-16](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/e320c2e/shaders/dflash2_top16.comp) を参考に、各順位の結果をレジスタに保持し、最後に 16 レーンでまとめて書き込む。各分割で有効な ID は重複しないので、最終集約では値と ID だけを渡す。スコア降順、同点は ID 昇順を維持する。Clang 19 の gfx1101 で集約のコードは 3,684 → 3,032 B、VGPR 36 → 25、LDS 192 → 128 B、静的な `ds_load` 命令は 20 → 2 個。前段の vec4 は VGPR が 31 → 33 または 47 → 49。両段ともスクラッチ 0 B、コンパイラの occupancy は 16。ファイル全体の厳格検査は前後とも同じ 59 件で不合格。実機用には ROCm 10.2 で再ビルドし、厳格検査を通す。
- `3d3d4f16b` は [Citri のコマンド再利用](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/e320c2e/src/compute.c#L32) を参考に、RTX の固定バッファへの転送、FFN 計算、結果の転送を層ごとに 1 個の CUDA Graph に記録する。起動ログの `graph_rows` は通常の逐次生成で 1、Tree16 で 16、Tree32 で 32。行数、精度、スケール配置が異なる処理やイベント計測、分割転送は従来どおり。GTT とのコピーは記録の外で行う。Graph の準備に失敗した場合は `--gpu2-no-graph` で直接実行できる。CUDA 13.2 では全 59 カーネルのスピルは 0 B。Graph 自体のメモリは重みなどの確保量に含まれないため、RTX のピークも測る。

## Enigma LABZ を参考にした変更

[Glimmer の候補選択](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/muse-glimmer-1.5-30b/citri/draft-tree.patch) と [作業領域・量子化の最適化](https://github.com/jarojarojaro-jaro/enigma-labz/blob/bebeba92868bd5a2f0094da0a951d9b2ed88c6d4/OPTIMIZATIONS.md#muse-glimmer-15-30b) を参考にした。以下は Strata のオフライン比較。参照先の RX 7900 XTX の速度は別環境での実測。

- `1c5e7b498` では Tree16 の候補を 16 レーンで順位付けし、各親の未採用の先頭だけを比較する。履歴コピーは下位候補も選べる。Clang 19 の対象カーネルはコード 19,596 → 11,716 B、LDS 2,836 → 2,524 B、VGPR 65 → 84、スクラッチ 0 B。ファイル全体の厳格検査は変更前後とも同じ 59 件で不合格。ROCm 10.2 で再ビルドし、`--profile-df2` の `sel_walk`、採択数、生成速度、出力一致をコードと日本語で比較する。
- `1985185e6` では Attention と FFN の一時領域を PM4 同期の前後で共用する。[既存の分割](bench-results/kfd-desktop-prefill-20261227/README.md) に合わせ、全層の広い Gate・Up が融合し、Shared-Row が 64 分割なら、対象領域の計算値は PF512・RTX 29 ブロックで 61.5625 → 28.3125 MiB、PF128・48 ブロックで 27.5 → 18.5 MiB。実機ではピーク VRAM と 1・8・16 行の端数処理を確認する。
- RTX は Q5_K の上位ビットを 4 個まとめて展開し、Q4_K は直接シフトする。CUDA 13.2 の sm_86 で Q5_K を含む 13 カーネルの `.text` 合計は 652,800 → 577,792 B。全 59 カーネルでスピル 0 B。RTX 側の差を切り分ける場合は `BASE_REV=1985185e6` とし、Q5_K を使う層がベンチに含まれることを確認する。

## PF128 と Q6_K のオフライン検査

RX の PF128 ではコンパイラの命令並べ替えを射影で 2 タイルごと、Gate・Up で 4 タイルごとに区切った。Clang 19 の gfx1101 出力で次の 10 本はすべてスクラッチ 0 B。LDS は各 16 KiB のままで、WMMA とブロック同期の命令数も変わらない。

| 対象 | VGPR の変化 | 変更前のスクラッチ（B） |
| --- | --- | --- |
| Gate・Up（Q4/Q4、Q4/Q5、Q5/Q4、Q5/Q5） | 各 256 → 235、240、240、244 | 604、432、448、20 |
| 射影 128 スレッド（Q4、Q5、Q6） | 各 256 → 175、180、189 | 64、76、148 |
| 射影 256 スレッド（Q4、Q5、Q6） | 190 → 163、187 → 168、238 → 177 | 各 0 |

RX の PF128 と RTX の Q6_K では 4 個の符号を 32 ビット単位で展開する。小さい RX タイルは従来の展開を維持する。CPU で上下の全バイト対 × 4 グループ × 4 位置を従来の式と照合した。CUDA 13.2 の sm_86 で Q6_K の 1 行、2〜16 行、17〜32 行、33〜64 行用カーネルはそれぞれ 66 → 66、92 → 69、120 → 120、140 → 140 レジスタ。実機では特に PF512 の Gate・Up と Down、Verify16、1 行のレイテンシを比較する。

同じ順で CUDA バイナリの各カーネルの `.text` は 12,928 → 9,856 B、25,856 → 21,248 B、30,720 → 24,704 B、41,088 → 35,072 B。これは静的なコードサイズで、実行時間は別途測る。RX 側だけの差を切り分けるには `BASE_REV=8a26eeadd` を指定する。

## RTX 側の変更と検証範囲

- `ef740401d` で Gate と Up の積を FP16 で消費する場合はレジスタから 2 列ずつ直接出力する。INT8 で消費する場合は入力用の共有メモリを再利用し、16 行ごとに繰り返していたワープ間の受け渡しをまとめる。64 行のタイルでは最終入力の読み取り完了から出力までのブロック同期が FP16 で 8 → 0 回、INT8 で 8 → 2 回になる。
- CUDA 13.2 の PTX で、64 行の Q6_K と IQ3_S の Down は出力形式ごとにストア命令が 16 → 8 個。FP16 は 32 ビット、FP32 は 2 要素のベクトルにまとめた。これは静的な命令数で、書き込むバイト数は同じ。sm_86 の全 59 カーネルでスピルは 0 B。IQ3_S の Down は 64 行で 100 → 94 レジスタ、共有メモリは 20,480 B のまま。
- `8e0806517` で RTX の重み読み込み用の固定ホストメモリを 4 MiB × 2 にした。GPU への転送中に次の行を詰め、再利用前に CUDA イベントで完了を確認する。以前はテンソルの最大サイズに応じて確保し、分割数 20 の Q4_K で 18.28 MiB、Q6_K で 26.66 MiB 必要だった。小さい分割では 8 MiB を下回る場合もあった。転送回数が増えるため起動時間を比較する。新しい `repack=` は CPU のコピーも含むため、前後の比較には `load+repack+IB` を使う。
- CPU テストでは部分タイルの全出力先、共有メモリの並び、転送完了を遅らせたバッファ再利用と失敗時の中断を確認する。実機ベンチの固定メモリ経路と本番経路は CUDA カーネルを共有する。計算自体の検査には CPU 参照値と変更前のリビジョンを併用する。

## 転送量とメモリ

[RX 単体との比較](KFD_RX7800XT.md#gpu-residency)では、FFN を何ブロック RTX に割り当てても、分割が有効な各層で隠れ幅 H 全体が転送対象になる。H=6,656 のとき、1 行あたりの入力は INT8 の 6,656 B と FP32 スケールの 832 B。戻りは FP16 で 13,312 B、FP32 で 26,624 B になる。

| 52 層すべてに送る処理 | RTX からの戻り | RTX 側の送受信量の合計 |
| --- | --- | ---: |
| 1 トークン生成 | FP32 | 1.69 MiB |
| Tree16 の検証 1 回 | FP16 | 16.50 MiB |
| Tree32 の検証 1 回 | FP16 | 33.01 MiB |
| 512 行の Prefill 1 回 | FP16 | 528.13 MiB |

表は `(入力 + 戻り) × 行数 × 52` の計算値。RX と GTT の間の読み書き、ホスト内のコピー、同期や PCIe の制御情報は含まない。最終層の FFN を省くタイルなら 51 層で計算する。Tree16 の 1 出力トークンあたりの負担を求めるには、検証 1 回あたりの量を実際の平均採択数で割る。

- RTX に送る INT8 入力とスケールを連結し、64 行以下の各チャンクで H2D の発行を 2 回から 1 回にした。転送バイト数は同じ。52 層を通る Verify16 で 52 回、PF512 で 416 回の発行を省く。複数チャンクでは前の出力を戻す間に次の入力を転送できる。
- 入力ミラーは従来どおり GTT に行優先で書く。Gate と Up がともに K 量子化ならそのまま RTX で読める。IQ3 を含む場合は CPU で 4×4 ブロックごとに転置する。GTT を CUDA に直接登録せず、通常の CUDA 固定メモリを経由する。
- H=6656、PF512 で、使用しない FP16 入力と重複する戻り領域を各 2 スロットから除いた。GTT の必要量は計算上 26 MiB 減る。重みの読み込みも Down の各行から AMD と NVIDIA の転送バッファへ直接コピーする。
- RX の次の射影が FP16 のみを読む場合に限り、RX 用の INT8 とスケールの書き込みを省く。全 52 層の 2 箇所とも該当する Verify16 なら論理書き込み量が 11.88 MiB 減る。RTX 向けミラーは保持する。

## クラウドで再現できる検査

```bash
cmake -S engine/src/kfd_native -B build-kfd-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-kfd-native -j4 --target bench_hetero_relay test_kfd_native_cxx23 test_kfd_wave_abcd_ports
./build-kfd-native/test_kfd_native_cxx23
./build-kfd-native/test_kfd_wave_abcd_ports
./build-kfd-native/bench_hetero_relay
```

Xeon Platinum 8573C、GCC 14.2、`-O3 -march=native`、1 コア固定。通常の RAM を繰り返し使い、順番を入れ替えて 3 回の予熱後に 9 回測定した。表はチャンクごとの中央値（µs）。GTT、PCIe、GPU の実行時間は含まない。

| 行数 | 旧方式 | K 量子化 | IQ3 |
| ---: | ---: | ---: | ---: |
| 1 | 0.065 | 0.066 | 0.067 |
| 16 | 4.866 | 3.512 | 3.849 |
| 32 | 9.688 | 6.346 | 7.653 |
| 64 | 33.585 | 12.627 | 18.129 |

CUDA 13.2 の sm_86 ビルドで 59 カーネルのスタックとスピルは 0 B。Clang 19 で生成した gfx1101 の 2 GPU 用正規化カーネル 6 本は各 29 VGPR、LDS 32,768 B、スクラッチ 0 B。ローカル INT8 を省く 3 本ではバイトストアとスケールのストアが消えた。`glimmer_dflash2_gfx1101.hip` 全体の厳格検査ではスクラッチ条件の違反が 66 件から 59 件に減ったが、まだ不合格。実機用には ROCm 10.2 で再ビルドし、厳格検査を通す。

## 実機の比較手順

リポジトリのルートで [環境変数とスワップ](KFD_RX7800XT.md#build) を確認し、CUDA 13.2 の `nvcc` も PATH に入れる。ヘッドレス時の上限は 15,872 MiB、RX から画面出力する場合は 15,360 MiB。モデルと同じ世代のドラフトを使い、`MODEL` と `DRAFT` に絶対パスを設定する。実行ファイルと HSACO は必ず同じリビジョンの組を使う。

```bash
BASE_TREE="$(mktemp -d)/base"
OUT="$(mktemp -d)"
git worktree add --detach "$BASE_TREE" "${BASE_REV:-53f7e5939}"
build_dual_kfd() {
  cmake -S "$1/engine/src/kfd_native" -B "$1/build-dual" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_KFD_ENABLE_CUDA_SM86=ON -DSTRATA_BUILD_OFFLINE_HSACO=ON &&
  cmake --build "$1/build-dual" -j4 --target strata-glimmer-kfd bench_cuda_ffn_sm86 glimmer_hsaco_offline
}
build_dual_kfd "$BASE_TREE" && build_dual_kfd "$PWD"
```

両方のビルドと厳格検査が通ったら、まず RTX 単体で代表的な Gate、Up、Down の組を検証する。下記の 20 は RTX 単体の例。Q4_K_M と IQ3_S でそれぞれ実行する。

```bash
./build-dual/bench_cuda_ffn_sm86 --self-test  # GPU・モデル不要。CPU の FP16 丸めを検査
./build-dual/bench_cuda_ffn_sm86 -m "$MODEL" --split-blocks 20
```

新しいベンチの第 4 節では、1 行 FP32 と 16・32 行 FP16 で入力を変えながら直接実行と Graph の出力を毎回バイト単位で照合する。2 回の予熱後、実行順を交互に入れ替えた 9 回のホスト間遅延の中央値を比較する。

CPU 参照値とのコサイン類似度（64 行まで、0.9999 以上）に加え、1、2、16、17、32、33、64、65、145、512 行で従来の分割転送と FP16・FP32 の出力がバイト単位で一致することを確認する。さらに全要素で FP32 出力を CPU で最近接偶数丸めした結果と FP16 出力を照合し、非有限値も失敗扱いにする。PF512 の時間はホスト上のコピーから最終チャンクの回収までを含む。

```bash
compare_dual_kfd() {
  local tree="$1" dest="$2"
  shift 2
  python3 tools/kfd_unified_bench.py --binary "$tree/build-dual/strata-glimmer-kfd" \
    --hsaco-dir "$tree/build-dual/hsaco" --model "$MODEL" --draft-model "$DRAFT" \
    --gpu2 cuda --ffn-split-nv "${K:-0}" --card auto --ctx "${CTX:-4096}" --dflash2 tree \
    --variant "${PF:-prefill512}" --include-wrap --max-vram-mib "$STRATA_HIP_SAFE_CAP_MIB" \
    --output "$dest" "$@"
}
compare_dual_kfd "$BASE_TREE" "$OUT/base.json" &&
compare_dual_kfd "$PWD" "$OUT/new.json" --baseline-json "$OUT/base.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/base.json" "$OUT/new.json"
```

差を切り分けるには、上記の比較と同じ設定で新バイナリの直接実行も測る。旧版と直接実行の差は RX の変更、直接実行と Graph の差は RTX の記録再生に対応する。RX 側は別途ランナーの `--profile-df2` で `topk_part+merge` を確認する。

```bash
compare_dual_kfd "$PWD" "$OUT/direct.json" --gpu2-no-graph --baseline-json "$OUT/base.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/base.json" "$OUT/direct.json" &&
python3 tools/kfd_unified_bench.py --compare-ab "$OUT/direct.json" "$OUT/new.json"
```

- 初回は自動分割。両方の `gpu2_plans` で分割数と Verify の戻り精度を照合し、以降は両方に収まる同じ分割数を `K` に指定する。別の出力先で順序を入れ替えて再測定する。両方に `--gpu2-fp32-d2h` を加えた比較も行う。
- [判定基準](KFD_RX7800XT.md#interpret) に従い、出力ハッシュ、Needle 3/3、VRAM、スワップと意図しない SSD 退避 0 B、長文での安定性を確認する。このコマンドだけでは KLD は未測定。対応する 2 GPU の logits で KLD ≤ 0.006 を別途確認し、実測値を `tools/agy_kld_regression_guard.py` に渡す。
- `--compare-ab` の GPU 消費エネルギーと出力トークン/J は、モデル読み込み、プリフィル、デコードを含むプロセス全体のボード電力から推定する。実行モード、入力、モデル、出力ハッシュが一致し、両方に計測値があるときだけ差分を表示する。GPU の分割数と精度は別途 `gpu2_plans` で照合する。

### 新モデル・量子化の配置を短時間でスクリーニングする

KFD が実際にロードできるモデル・ドラフトの組で、同じプロンプト・生成条件・ビルドを固定して RX 単体と RX+CUDA のレポートを採る。未対応のモデルを KFD 対応にする機能ではない。従来の自由比較（異種モデルを含む）と、配置だけを変える比較を分ける：

```sh
python3 tools/kfd_unified_bench.py --compare-ab rx.json rx-cuda.json --require-matched-speed
```

固定長とチャットそれぞれの Prefill / Decode を生のトークン数・時間から再集計する。対にならない場合は理由を JSON で返し、倍率は出さず終了 1。旧レポートは新しい証拠を含まないのでこのモードでは比較できない。実際のトークン数・順番・出力、フル SHA（binary/model/draft/HSACO）、実行モード・共通設定、起動前の PCI BDF・ドライバ・リンク（ブリッジを含む）、VRAM・スワップを照合する。CUDA 指定が単体にフォールバックした場合も速くなったとは数えない。PCI 記録は起動前の観測で、負荷中の転送帯域の測定ではない。比較可能であっても、ばらつき・長文・品質を含む昇格判定は別。1回の結果から自動選択・既定ONにはしない。

ボードループと KFD ベンチは、ローカルファイルの完全な SHA-256 を共通化。同じ先頭4MiBの別量子化を混同しない。初回は全体を1回読み、以後、デバイス・inode・サイズ・mtime/ctime(ns) が一致する間はメタデータだけ読む。一時ディレクトリに置くユーザー専用キャッシュはハッシュのみで、重み・推論結果・速度を再利用しない。変更時刻が信頼できないファイルシステムでは両ランナーの `--no-sha-cache` を使う。全体照合直後はOSのページキャッシュが温まる場合があり、そのロード時間をストレージのコールドスタートとみなさない。分割GGUFは既知のシャード命名規則に従い全シャードを記録する。外部プラグインは自動同定しない。

#### 配置候補が多数ある場合の短時間探索

`kfd_quick_search.py` は、現在のKFDエンジンで実行可能なモデルに対してのみ、既存の単一ロード計測を逐次呼び出します。最初の操作は `--plan` で、候補とロード回数をGPUなしで確認できます。

```sh
python3 tools/kfd_quick_search.py --binary build-kfd-native-hsaco/strata-glimmer-kfd \
  --hsaco-dir build-kfd-native-hsaco/hsaco --depth-json docs/bench-results/kfd-depth-20261224/results.json \
  --model /path/model.gguf --draft-model /path/draft.gguf \
  --splits off,auto,18,22 --rounds 2 --output-dir /path/new-screen-directory --plan
```

GPUが不要な間に同じコマンドの `--plan` を `--prepare` に置き換えると、実行ファイル、HSACO、全モデル/ドラフトシャード、指定プロンプトを事前確認し、既存の完全SHAキャッシュを温められる。GPUを開かず、計測値や資格証明は生成しない。実行直前にもファイル同一性を再検証する。CPU/ストレージ競合を避けるため、時間測定中は事前読み込みをしない。

多数の候補を試す場合は任意で `--rounds 5 --screen-rounds 2 --domination-margin 0.05` を追加できる。最初の2回は全候補を新しい基準と比較し、全ての短文/指定長文の軸で他候補の観測最小値が自身の最大値を5%超上回った場合だけ、残りの探索を保留する。基準・速度の交差する候補・ばらつきが重なる候補は残す。10フラグ中8案が明確に劣る模擬試験では共有基準込み55→31ロード（24回減）。これはGPU時間の実測ではない。保留した条件と各試行の元レポートへの参照を `summary.json` に残し、保留候補に完全計測の倍率を付けない。通常は全候補を計測し、採用のための全品質条件は不変。

`RUN-FAST-BOARD-LOOP-LINUX.sh` は各完了アームのコンパクトな観測と出自を `board-progress-*.jsonl` へ同期記録する。途中停止でも完了アームの診断ログが残るが、未完成ペアの速度比較や再実行時の測定値の流用はしない。タイムアウトや中断時は、子GPUプロセスを所有するランナーにも終了処理をさせる。

実行時は `--plan` を外す。固定・チャット各2本（UTF-8入力長の最短・最長を選択）、既存Needle全3本を使用し、各試行の起動・ロード1回は維持する。通常の13ケースに対し7ケース（必要なら `--include-wrap` で8ケース）。生成上限や context は変更しない。候補ごとに実際のCUDA配置を確認し、欠測・実行失敗・出力や比較条件の不一致を検出したら後続の試行を停止。任意の重み付き合計によるランキングは避け、各測定軸の中央値・最小倍率・最大倍率と、全軸で他候補に支配されない候補群を保存する。既存のfullレポートとの同一ワークロード比較は拒否される。これらは試行箇所の優先順位付けだけであり、長文・速度・品質のフル資格検証を省かず、昇格や自動設定変更もしない。

短時間探索は `--fail-fast` を利用する。初回の基準試行が通ったら、同一探索で得られた出力ハッシュを後続試行の負の判定に再利用する。既にJSONLへflushされたケースで出力、順序、生成件数、時間、Needle/wrap、VRAM/スワップに異常を認めたら、残るケースを待たず対象プロセスを止める。短いケースが次の監視周期までに終了する場合など、停止で必ず時間が削減されるとは限らない。異なる入力条件の基準レポートは重みの全体照合より前に拒否される。通常の全件計測と全体の最終ゲートは維持する。汎用ベンチではファイル名や量子化ラベルに関係なく実際のSHAを記録する。歴史的な固定重みを再現する専用レシピは明示的に `--expected-model-sha256 pinned` / `--expected-draft-sha256 pinned` を使う。任意の実SHAも指定可能で、分割GGUFは全シャードの順序付きダイジェストを照合する。`--variant prefill128` 等も全配置に同一設定で適用可能。

短文の探索を残したまま長文入力・長い思考の配置も比較するには、
同じ `--long-prompt-file`（UTF-8ファイル、最大4本）と
`--long-max-new`（出力上限、既定129）を両ランナーに追加できる。
`--screen` でも既存7ケースを削らず、指定長文をすべて追加してモデルロードは
各試行1回のまま。入力の内容・出力上限が異なるレポートは比較不可。
厳格比較は元の短文固定ケースの集計 `short_fixed` と各追加ケースの
`long_case_rates` を別記し、quick searchのPareto判定もそれらを独立の軸にする。
長文という名前だけで実際に特定のトークン数があるとはみなさない。
モデルが処理したPrefill/Decodeトークン数と正しい出力を各レポートで確認し、
長文のEOSが早すぎてdecode観測がなければ倍率は認定しない。

#### Several independent runtime flags against one fresh baseline

`kfd_quick_search.py --flags FLAG_A,FLAG_B,... --gpu2 cuda --ffn-split-nv 22`
uses the same explicit model/draft/binary/HSACO/ctx/prompt options as the placement
search, but fixes placement and changes exactly one listed runtime flag per
candidate. `--plan` reports the model-load upper bound before board work.
For N flags and R rounds the upper bound is (N+1)R loads, instead of 2NR;
each round has its own fresh all-OFF baseline. An OFF receipt with zero or
unobserved eligible work removes that flag from this screen before a candidate
model load is attempted. Other already-qualified environment options remain
fixed, and receipt instrumentation is identical across all arms. An ON no-op
without a receipt cannot acquire a speed ratio. Genuine quality, timing or
safety failures stop the search.

Example flags are `STRATA_GLIMMER_DF2_SORTED_MERGE`, `STRATA_KFD_PF_CU_TAIL`,
`STRATA_CUDA_SM86_FUSE_Q45_M1`, `STRATA_CUDA_SM86_CP_ASYNC_MT1`, and
`STRATA_CUDA_SM86_FUSE_Q6_GU`, and `STRATA_CUDA_SM86_ROW_SCALE_NATIVE` (with its matching R7 producer binary). Select only the flags relevant to the current
GPU placement. PF candidates need PF128+ and an actual long prompt;
the CUDA candidates need a matching real kernel shape/quantization. The
underlying reports preserve per-flag completed-operation receipts, actual
short/long token counts and output hashes. Candidate order alternates by round,
but the shared baseline is always first: this is a screening optimization, not
an independent ABBA qualification, and it never promotes or combines flags.
