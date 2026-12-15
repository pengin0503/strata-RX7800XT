# Strata v0.2.30 → v0.2.31: Linux / gfx1101 エンジンの選択移植

比較元は [Niko1221/Strata](https://github.com/Niko1221/Strata)。フォークの基準は `d86fe4f281d085704700cd47b05a2ccdc1a505f0`。
対象は `engine/` と `tests/`。Swift Qwen4 の native GGUF 経路を優先し、製品版のバージョンやモデル形式は変えない。

## 1. [v0.2.29 → v0.2.30](https://github.com/Niko1221/Strata/compare/v0.2.29...v0.2.30)

`3f72fa282` → `68d642db5`。変更パス290件のうち、上流で新規かつフォークにないもの117、上流では既存だがフォークにないもの95、旧版と同一8、旧版・新版のどちらとも異なるもの70、新版と完全一致0。これはファイル全体の比較で、機能の重複は別途判定した。

**採用: [5173db096](https://github.com/Niko1221/Strata/commit/5173db096514d9b23c640440b30371eca68e6cc1) の HIP 弾性 K/V 初期化順。**
上流での障害報告は R9700 / gfx1201。隣接する V スケールのマッピングより先に K スケールを書き始めると、マッピング API が成功しても書き込みで失敗する場合があった。本機種で同じ障害が出たという意味ではない。

- フォークでは上流の `layer.cpp` が分割済み。`layer_qsa_kv_grow.inl` に切り出した `pool_grow` で、1プールの全配列をマップしてアクセス権を設定してから、新規チャンクだけゼロにする。フォークの連続領域のまとめ書き、非同期ストリーム、成功時の呼び出し側の同期は維持。CUDA は従来通り配列ごと。
- マップ途中で失敗した場合、実際に残った新規領域のみクリアしてから戻る。書き込みの発行に失敗した場合は先に発行した分を待ち、失敗分と未発行分をアンマップして再試行に備える。後続のホスト確保に失敗したときも解放前に待つ。ドライバ自体が同期やアンマップに失敗した場合の復旧は検証していない。
- `layer.cpp` の標準 C++ ビルドを妨げていた名前空間内のヘッダー取り込みをファイル先頭へ移し、ローカルクラス `PlePinRing` のスロット数を値が同じで基底型が `size_t` の列挙定数にした。
- `generate.cpp` の `--kv-grow` / `STRATA_KV_GROW` で、単一 GPU、VMM 対応、プロファイルと有効なエキスパートキャッシュあり、K/V は全て VRAM、リモートなし、`resident_cpu_experts` 無効、バッチ・VRAM 弾性・ピアなしが条件。通常の固定 K/V やストリーミング K/V に効果を外挿しない。

| ほかの変更 | 判断 |
|---|---|
| `9c872600c` gfx11 WMMA auto | 実装済み。フォークの `qsa_prompt_attn_wmma.cuh` は gfx11 の融合許可時に auto 判定（既定は64クエリ以上、cap 下限0）を持ち、`gfx11_extra.hpp` 側で強制有効にもできる。上流の一括スイッチは追加しない。 |
| `04bc7e159` SpecMoEOff++、`c19bed9bd` / `29529a224` PLE | 256行スタック処理は下記の比較で不採用。後者がガードする IQ4_NL 用の raw batch API とその呼び出し側はフォークにない。Swift Q8_0 の `gather_batch` に不要。 |
| `9f2622842` 定数 LUT 分岐の排除 | 上流で新設した定数 LUT を別カーネルにする変更。フォークの `q4_moe_kernels.cuh` は共有テーブル経路で、その分岐自体がない。 |
| `ba3f128c5`、`6bd3ed374`、`371b2ac15`、`e875091b8`、`78c384e0a`、`f02b12965`、`12a9fc29c`、`badbb4de8`、`a3362f0b6` | 単体版 q4lite のストリームパック、グラフ、投機、MoE、数値モードとその修正。native GGUF の同名処理と別で、前提になるデータ表現やカーネルを導入しない。NVIDIA 向け既定値も対象外。 |
| `167e597dc`、`0053c807e` と後続のビルド分離 | Q4S v6 の CPU 配置・キャッシュ・GPU・MTP 一式。既存 Swift の GGUF と異なるため保留。Mac 形式の変更 `2a68dc2ca` は上流自身が `9cb39c023` で撤回。 |
| `0a3511b4f`、`916715005`、`067400028` | QSA の候補共有・圧縮やクラスタリング、追加グラフと混合形式向けカーネル。既存の選択処理・メモリ配置と競合するため移植せず。選択結果を変え得る経路には別途品質評価が必要。 |
| `44b637336`、`89fb25d6b`、`3b4c803c4` | 分散通信・複数カード、別スロットのデコードを挟むバッチ配信、キャッシュ変換。単独の長文処理の修正ではない。 |
| その他 | SYCL・Metal・Windows・他モデル固有の変更、関連パッケージとテスト、バージョン更新はこの経路に持ち込まない。 |

## 2. [v0.2.30 → v0.2.31](https://github.com/Niko1221/Strata/compare/v0.2.30...v0.2.31)

`68d642db5` → `53f58154d`。`engine/` と `tests/` の差は **`engine/CMakeLists.txt` の 0.1.79 → 0.1.80 のみ**。
[016dcec2c](https://github.com/Niko1221/Strata/commit/016dcec2c1cb037ae10bc955468cd8e092900df0) の画像要求待機は `terminal/serve/server.py` とそのテストだけ。エンジン変更として数えない。

## 検証

- 実際の `pool_grow` と `VmmRange::map_range` を使い、ドライバとストリームだけ模擬した。INT8 の4配列で、最初のゼロ書き込み発行までにマップ済みのチャンクは **2/6 → 6/6**、この配置で書き込みは4回のまま。成長後の既存データ、不変時の再呼び出し、部分マップ・アクセス拒否・発行失敗と再試行を検査。Release のホストテスト52/52、対象テストの ASan / UBSan が通過。
- GCC 14.2、ROCm 7.1 の HIP / HSA ヘッダーで `layer.cpp`、`vmm.cpp`、`vmm_test.cpp`、`kv_grow_refused_test.cpp` をホストオブジェクトにコンパイル。GPU 用テストでは非ゼロの K/V を縮小し、回収したハンドルを同じプールへ戻す。上書き前に各チャンク先頭を最大64 B 読み、保持領域と再割り当て領域を区別する。ホストの代役で、再利用領域の消し忘れと既存 V スケールの破壊を個別に注入し、どちらも検出した。
- **GPU 実行なし**。RX 7800 XT 実機での起動成功率・速度・品質・消費メモリは未測定。実機では通常の HIP テストビルドから `kv_grow_refused_test` を反復実行する。終了77はスキップ。空き VRAM を使い切る `--full-card` は不要。

```bash
set -eu
work=$(mktemp -d)
cmake -S engine -B "$work/host" -DSTRATA_CHECKS_ONLY=HOST -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_KV_FP8=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/host" -j3
ctest --test-dir "$work/host" --output-on-failure -j2
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie \
  -Iengine/include engine/tests/kv_pool_grow_test.cpp -o "$work/kv-san"
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$work/kv-san"
```

ROCm 7.1 のヘッダーを用いたホスト側だけの確認（上記の `work` を引き継ぐ）。これは GPU バイナリのリンクやデバイス側のコンパイルではない。

```bash
sdk="${ROCM_PATH:-/opt/rocm}/include"
flags=(
    -std=c++20 -O1 -g0 -Wno-unused-result -D__HIP_PLATFORM_AMD__=1
    -DSTRATA_USE_HIP=1 -DSTRATA_HAVE_QWEN35=1 -DSTRATA_KV_FP8=0
    -DSTRATA_HIP_ARCHS='"gfx1101"' -DSTRATA_WMMA_GFX11=1 -DSTRATA_VERSION='"0.1.72"'
    -I"$work/host/strata_geometry" -Iengine/include/strata/hip_compat -Iengine/include -I.
    -isystem "$sdk" -include engine/include/strata/hip_compat/cuda_runtime.h
)
for i in engine/src/core/{layer,vmm}.cpp engine/tests/core/{kv_grow_refused_test,vmm_test}.cpp; do
  g++ "${flags[@]}" -c "$i" -o "$work/$(basename "$i").o"
done
nm -uC "$work/"*.cpp.o | grep -E 'hipMem(Map|SetAccess|setAsync)'
```

## 256行 PLE を既定にしなかった理由

`PleReader::issue` は入力行数が64以下ならスタック上でソートし、それ以上なら再利用可能なハッシュ表でページをまとめる。
[上流の q4_lite](https://github.com/Niko1221/Strata/commit/c19bed9bdffafe2aa6c3159cc031518e8eb99cac) に合わせて閾値のみ256にした対照と比較した。
変化するのは65～256行の分岐。16ヘッド × 4トークン以下なら元から64行以内で、長いプリフィルの256行超も同じ分岐。実際にどの頻度で通るかは未計測。

| 256行の配置 | 最初の scalar new 回数 | 要求バイト数 | 反復時の issue CPU 時間 (µs) | 模擬読み出し回数 |
|---|---:|---:|---:|---:|
| 別ページ | 4 → 2 | 48,128 → 27,648 | 7.990 → 8.250 | 256 → 256 |
| 4ページを共有 | 33 → 4 | 34,680 → 4,016 | 4.444 → 8.348 | 4 → 4 |
| 同上、隣接ページ統合あり | 33 → 5 | 34,680 → 5,920 | 4.821 → 8.621 | 3 → 3 |

左が現状、右が256行案。GCC のスタック使用量推定も 2,400 → 8,544 B。初回の要求量が減っても、ページ共有時の反復処理に不利だったため既定値もフラグも変更しない。
[生データ](ple_samples.tsv) は、実際のリーダーに模擬ファイル（Q8_0 相当136 B/行、QD64、行キャッシュなし、呼び出し元スレッド）を接続し、1回目に出力バイトを検証後、2,000回の平均を交互順で7組測ったもの。表は各条件の中央値。
時間は `CLOCK_THREAD_CPUTIME_ID` による計時自体を含み、`collect` は含まない。SSD・GPU の性能やモデル全体の速度を示す値ではない。

リポジトリ直下で再現する。基準時点のヘッダーと GCC 14 / Linux x86-64 を使用。作業ツリーのソースは書き換えない。

```bash
set -eu
work=$(mktemp -d)
base=d86fe4f281d085704700cd47b05a2ccdc1a505f0
probe=docs/research/strata_v0230_v0231_engine_port/ple_verify_window_probe.cpp
git show "$base:engine/src/ngram/ple_reader.cpp" > "$work/reader64.cpp"
sed 's/kStackMisses = 64;/kStackMisses = 256;/' "$work/reader64.cpp" > "$work/reader256.cpp"
for k in 64 256; do
  g++ -std=c++17 -O3 -pthread -fstack-usage -Iengine/include -Wl,--wrap=_Znwm \
    "$probe" "$work/reader$k.cpp" -o "$work/probe$k"
done
for i in {1..7}; do
  order='64 256'; if (( i % 2 == 0 )); then order='256 64'; fi
  for k in $order; do "$work/probe$k" > "$work/run$k-$i.log"; done
done
grep 'PleReader::Ticket strata::ngram::PleReader::issue' "$work"/probe*-reader*.su
for k in 64 256; do
  for p in '0 pair=0' '1 pair=0' '1 pair=1'; do
    grep -h "^n=256 shared=$p " "$work"/run"$k"-*.log | sort -t= -k8,8n | sed -n 4p
  done
done
```

<details>
<summary>上流タグ差分と基準コミットのファイル単位の照合方法</summary>

`upstream` は上流タグを含むローカル Git リポジトリのパス。

```bash
set -eu
work=$(mktemp -d)
base=d86fe4f281d085704700cd47b05a2ccdc1a505f0
for pair in 'v0.2.29 v0.2.30' 'v0.2.30 v0.2.31'; do
  git -C "$upstream" diff --raw --no-abbrev $pair -- engine tests |
    while read -r oldmode newmode old new status path; do
      if ! local_id=$(git rev-parse --verify --quiet "$base:$path"); then
        if [[ "$status" = A ]]; then kind=new; else kind=absent; fi
      elif [[ "$local_id" = "$new" ]]; then kind=same
      elif [[ "$local_id" = "$old" ]]; then kind=old
      else kind=diverged
      fi
      echo "$kind $path"
    done | tee "$work/${pair##* }.txt" | cut -d' ' -f1 | sort | uniq -c
done
```

</details>
