# RX 7800 XT / Linux: 共通 GPU 転送の実機 A/B

**状態: UNMEASURED。** これは再現手順。CPU モックの呼び出し回数は実機の速度、VRAM 使用量、品質の証拠ではない。
測定結果は既存の [台帳](../RX7800XT_MEASURED_LEDGER.md) に記録する。

## 比較対象を固定

- 元の Round 3 `f462cd4920a03788528a8c882fbbbbc4e0f8a5f5` → 実装一式 `c30d09ab24dd483b5680f672794dde1520efbda5`。#29 統合後は `a56fe2c074cf783d2b02727f2ce4d234d6be2b8d` → 統合済み候補の完全 SHA で**別の組**にする。両側で同じ測定ツール（`0d8d57b1` 以降）を使う。
- 共通部分だけなら `8e09a084` → `fa40cf5b`（重みの staging）、`fa40cf5b` → `cff07dc2`（再充填）、`cff07dc2` → `c30d09ab`（隣接出力のまとめ転送）。旧版と新版で異なるフラグを比較しない。戻す時は旧バイナリ・設定に切り替える。
- [Linux 手順](../AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md)に従い、同一ホスト・ROCm・Release オプションで、各 SHA・モデル形状ごとに別ディレクトリで `strata` をビルド。対象が gfx1101 と確認できた時だけ実行。単一 GPU、同じ電力・温度条件、GPU 予約量、KV、PLE 配置、ヘッド、日本語修正、LoRA、プロンプト、生成条件を固定。過去の Windows 数値とは混ぜない。
- 実在する対応モデルを **A の量子化 2 種類と別ファミリ B の 1 種類以上**で比較する。各組で同じ GGUF 全シャード、pack、profile、トークン列のハッシュを使用。別ファミリのローダーが `WeightTable::load` を通らない場合は対照でしかない。未対応モデルや未発火の経路は結果に算入しない。

## native pack 用スクリーン

リポジトリのルートから Bash で実行する。汎用ハーネスの `-m/-n/--max-ctx/--prompt-file` は
[generate.cpp](../../engine/src/program/generate.cpp) の CLI ではないので、以下は **native pack + 静的 expert profile** が既に動作する環境向けの引数変換例（GPU 実測前）。
`--tokens-file` はモデルに合うカンマ区切りトークン ID（例: 4096 個）。生テキストではない。
別 CLI（例: qwen35moe 自動分岐）には流用せず、そのエンジンが受け付ける引数と出力を確認する。

各組で次の変数に絶対パスを設定する: `BASE` / `NEW`（各バイナリ）、`MODEL`（先頭 GGUF）、`PACK`（ディレクトリ）、
`PROFILE`（モデル用の順位表）、`IDS`。別ファイルの PLE / 出力ヘッド / MTP が必要なら `PLE` / `HEAD_GGUF` / `MTP` も設定。
`CAP_MIB` はヘッドレスなら 15872、画面駆動時は 15360。実行前に既存の通る設定と照合する。
ログにはプロンプトと出力 ID が残る。非公開の実行可能な一時領域を使い、実行時のスクリプトと出力を保存する。既定は表示のみ。実測時だけ `EXECUTE=1` にして同じブロックを実行する。

```bash
(
set -euo pipefail
umask 077
: "${BASE:?}" "${NEW:?}" "${MODEL:?}" "${PACK:?}" "${PROFILE:?}" "${IDS:?}" "${CAP_MIB:?}"
[[ "$CAP_MIB" == 15360 || "$CAP_MIB" == 15872 ]]
export PACK PROFILE CAP_MIB PLE HEAD_GGUF MTP
out=$(mktemp -d "${TMPDIR:-/tmp}/gfx1101-ab.XXXXXXXX")
echo "$out"
cat > "$out/native" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
[[ $# == 10 && $1 == -m && $3 == -n && $5 == --max-ctx &&
   $7 == --vram-reserve-mib && $9 == --prompt-file ]] || exit 2
[[ -x "$REAL_BIN" && -s "$PACK/index.txt" && -s "$PROFILE" && -s "${10}" ]] || exit 2
export STRATA_HIP_SAFE_CAP_MIB="$CAP_MIB"
extra=()
[[ -z "${PLE:-}" ]] || extra+=(--ple-gguf "$PLE")
[[ -z "${HEAD_GGUF:-}" ]] || extra+=(--native-head-gguf "$HEAD_GGUF")
[[ -z "${MTP:-}" ]] || extra+=(--mtp "$MTP")
printf 'binary=%s cap=%s prefetch=%s\n' "$REAL_BIN" "$CAP_MIB" "${STRATA_UNIVERSAL_ASYNC_PREFETCH:-unset}" >&2
exec "$REAL_BIN" --native "$2" --pack "$PACK" --tokens-file "${10}" --max-new "$4" \
  --max-context "$6" --vram-reserve-mib "$8" --greedy --spec 2 --prefill 2048 \
  --expert-profile "$PROFILE" --expert-cache auto "${extra[@]}"
WRAPPER
chmod 700 "$out/native"
mode=(--dry-run)
if [[ ${EXECUTE:-0} == 1 ]]; then mode=(); fi
i=0
for arm in BASE NEW NEW BASE; do
  i=$((i+1))
  export REAL_BIN="${!arm}"
  echo "$arm $REAL_BIN"
  bash tools/BENCH-UNIVERSAL-MODEL-AGNOSTIC-AB-LINUX.sh "${mode[@]}" \
    --bin "$out/native" --model "$MODEL" --prompt-file "$IDS" \
    --max-ctx 8192 --gen-tokens 128 --vram-reserve-mib "${RESERVE_MIB:-1024}" \
    --flag STRATA_UNIVERSAL_ASYNC_PREFETCH=1 --output "$out/$i-$arm/report.md"
done
)
```

- ハーネスは継承した `STRATA_*` を消す。例のラッパーで cap を両側に復元している。他にも必須設定がある場合は同じ値を両側に明記する。`STRATA_REFILL_BLOCKING` は **0 でも有効**なので未設定にする。
- 各プロセスは新規。ABBA を温度・負荷を揃えて反復し、**同じ arm 名同士を別ビルド間で比較**。各レポートの Delta は同一ビルド内での OFF → ON にすぎない。常時有効の重み変更は BaselineOff 同士、再充填の実装差は ON 同士で比較する。OFF（未設定）で従来の legacy stream 経路に戻る。
- 生ログの `weights loaded from` と `lent slots refilled`（件数も）を別々に確認。前者は 0.1 秒単位で丸められる。必要なら別採取の ROCm トレースで転送バイト数、回数、イベント、ストリーム待ちを照合。成功したプロセスでも貸出・再充填がなければこの経路は未測定。再充填なしの dense モデル、非所有デバイスの legacy fallback にはリング改善を帰属させない。52 MiB はホスト側リング単独の上限で、総 VRAM の削減値ではない。
- 32 GB RAM での試行は SwapTotal=0 を前提とし、zram を含む swap 有効時は実行前に中止。swappiness は変更しない。実行中のホスト全体の pswpin/out 増加、または対象プロセスの VmSwap が 1 KiB でもあれば失敗。対象の PID は `timeout` ではなく、上記ラッパーが `exec` した `REAL_BIN` の実体と照合する。確認不能は UNMEASURED。SwapPss はページテーブル走査の負荷があるため通常は未測定。別の診断試行でのみ `STRATA_BENCH_SWAP_PSS=1` を付ける。
- これらは観測値で、他プロセスの影響やサンプル間の短い変動は区別できない。KV の暗黙退避を禁止する試行では `STRATA_ZERO_SSD_PASS=1` または `STRATA_ALLOW_SSD_KV_SPILL=0` により常駐サーバーの会話キャッシュの SSD 層も無効化する。`--conversation-spill-mib` の正値は競合して起動エラー。指定した PLE の読込みや利用者の明示的な SAVE は別扱い。
- 最初の cold load は別記録。warm 比較は常駐条件をそろえ、`pgmajfault` はホスト全体の major fault で swap 専用ではないため、他プロセスや意図した PLE SSD 読込の影響を切り分ける。各 arm で別プロセスを起動するので、warm は OS ページキャッシュ等の状態であり常駐サーバーの warm TTFT ではない。失敗した arm を PASS に書き換えず、混入を除いた組を再測定。swap、KV 退避、想定外の RAM/SSD spill を別途確認。

## 採用条件と旧スライスの切り分け

`SCREENED` は decode、prefill、直接観測した TTFT、ピーク VRAM と簡易 I/O 判定の入口のみ。
dry-run の数値はサンプル。実機ログの `output  :` の生成 ID 列・採用数、採用トークン/s、prefill tok/s、TTFT、p50/p95、RAM / VRAM ピークを両側で保存し、連続負荷と再ロードで安定性を確認する。
直接測れない値は **UNMEASURED**。速度だけで採用せず、同条件の ΔKLD ≤ 0.006、Needle 3/3、品質（日本語・LoRA 含む）、意図しない spill なし、CI 成功をすべて要求する。

### 品質は別の実行で測定

- native pack の最初の検証窓は `STRATA_DUMP_FIRST_LOGITS` による raw float32 出力を使用（ラッパー内で各 arm ごとに**新しい別パス**を指定）。語彙数 × 4 バイト、書込み成功、同一入力と同じ出力ヘッドを確認する。例: `python3 tools/verify_kld_gate.py --format raw --vocab-size "$VOCAB" --baseline "$REF_LOGITS" --candidate "candidate=$NEW_LOGITS" --fail-on-reject`。既定の厳しい 0.005 を緩めない。最初の 1 行は prefill の診断用で、複数プロンプト・生成中の検証を代替しない。
- Needle は別の長文脈試行。対応する Qwen 系の例: `python3 tools/bilingual_needle_512k_suite.py --ctx 262144 --seed 42 --output "$PROMPT"` で問題を作り、両実機ビルドで実際に推論し、モデルの**応答のみ**をそれぞれ `python3 tools/bilingual_needle_512k_suite.py --ctx 262144 --seed 42 --verify-file "$RESPONSE"` に渡す。トークン化後の実長と切り詰めなしを確認する。入力・正解の混入、未対応コンテキスト、`--verify-file` なしの自己検証、`LINUX-LONGCTX-NEEDLE-BENCH.sh` の実行予定や swap 記録だけでは合格にならない。

### 他経路の試行

- QSA の MALL hint は `--flag STRATA_UNIVERSAL_KV_MALL_HINT=1` に**置き換えて**独立に試す。該当カーネル使用を確認する。
- MIX は別バイナリ。`tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh --help` の `--baseline-bin` / `--bin` / `--ids-file` / `--model` を使い、`STRATA_HIPBLASLT_ALGO_CACHE=1` は同じフラグ同士で比較。CPU ルーティングの combine / scatter で未使用データを作らず必要な配列だけを転送する変更と、完全融合時の未使用バッファを省く **既定 OFF** の `STRATA_MIX_PF_COMPACT_WORKSPACE=1` は別試行にし、後者の有無を別途記録する。C=2048、fused + combine のモック上の差（LoRA なし 216.0625 MiB、あり 80.0625 MiB）は要求バイト差であり実測 VRAM ではない。

## 別試験: 常駐サーバーのプロンプト転送（既定 OFF、GPU 実測なし）

これは H2D ではなく Python → 子プロセスの標準入力。両方を同じ版にし、通常の
起動コマンドの先頭に A は `env -u STRATA_PROMPT_SUFFIX`、B は
`env STRATA_PROMPT_SUFFIX=1` を付けて毎回再起動する。A で元に戻る。
`--batch` を外し、B のエンジンの `READY <ctx> stop hold holdb` に `idsuffix1` があることを確認。
旧エンジン、画像、分離 prefill、バッチは従来形式。単一の信頼された FIFO 専用。

- 4,096 個以上かつ交渉済み上限以下の整数 ID で、直前の入力全体と先頭が完全一致するときだけ
  `GEN … @連番:前の連番:総数:追加ID列` を送る。初回・不一致では前の連番が 0 で全 ID。
  生成した回答を暗黙には含めない。エンジンは全 ID を復元して従来の文脈・KV 判定へ渡す。
  従来の上限は 524,288 ID（各側 2 MiB）。新旧両側が `READY` の `idwirecap1=N` を
  解釈できる場合のみ、エンジンの設定文脈以内で最大 1,048,576 ID（各側 4 MiB）まで使う。
  ミラーは常駐1プロセスにつき1件で、処理中の一時領域・モデル・KVは別。
  中断後は全送信。相手が生成開始前に当該連番の欠落を明示した場合のみ従来形式で 1 回再送。
- 同じモデル・固定 seed と上限で、文脈に収まる長い入力→末尾に 32 ID 追加→
  先頭 1 ID 変更を同じプロセスに送り、全出力 ID・再利用数・初トークンまでの時間・
  RSS を A/B 比較する。完全一致しない場合は比較と複製の分だけ遅くなり得るので、
  初回・連続ヒット・不一致を別集計し、実際のヒット率でも判定する。
  バイト数だけ測り、プロンプト内容は記録しない。速度と品質の採否基準は上記と同じ。

### 同じ長文からの分岐・短縮（idprefix2、既定 OFF、実機未測定）

対象は上記と同じ単独のテキスト FIFO。まず比較元
`0100a988b4483026e7cb5576d9ffe272e5624944` と新版を両方の転送スイッチなしで比較し、
同じ履歴を復元したときの採用位置、出力 ID、TTFT、RSS を照合する。新版では有効な最長候補を先に探し、
より長くない退避履歴を調べない。長さや端点の一致だけで再利用せず、ID 全体と画像・制御条件を検証する。
検証済み入力もプリフィルと生成中に 1 本のベクトルで共有する。解析中の一時領域や KV が消えるわけではない。

次は**同じ新版**で、通常のサーバー起動コマンドの前に以下を付け、毎回再起動する。
既存の swap 禁止・暗黙の退避禁止条件は両側で維持する。

- A: `env -u STRATA_PROMPT_PREFIX STRATA_PROMPT_SUFFIX=1`
- B: `env STRATA_PROMPT_SUFFIX=1 STRATA_PROMPT_PREFIX=1`

B は READY に `idsuffix1 idprefix2` が両方あるときのみ有効。長い共通部分 P を含む
「P＋末尾 32 ID → P＋別の末尾 32 ID → P のみ → P＋1 ID → 先頭を変更」を順に送り、
改行込みの GEN バイト数と初回・分岐時・不一致時の処理時間を比較する。P は 4,096 ID 以上で、
全入力は READY で交渉できた上限（未交渉なら 524,288 ID）以下とし、生成余地を含めて文脈内に収める。
合成の917,504 IDを使った子プロセス試験では、先頭917,503 IDが一致する2回目の
トークンペイロードは、旧形式の6,422,522バイトから20バイトになった。初回は全送信。
これはパイプ内のバイト数で、実機のネイティブ文脈上限、GPU転送量、TTFT、推論速度の実証ではない。

B では直前の入力と完全一致した先頭 4,096 ID 以上を残し、
`^連番:前の連番:総数:残す数:変更後の末尾ID列` を送れる。短縮時は末尾が空。
末尾への単純な追記は従来の `@` 形式。中断・再起動後や短い一致は全送信。
同一連番の明示的な欠落応答が最初に来た場合に限り、従来の全 ID 形式で 1 回再送する。
**転送削減は KV の再利用や GPU プリフィルの高速化を保証しない**。A の環境変数で分岐を無効にできる。

## 別試験: 同一スロットの連続行をまとめる（HIP、既定 OFF、実機未測定）

対象は Linux / Ryzen 7 9700X / RAM 32 GB / RX 7800 XT 16 GB。上記の単発 greedy
ハーネスでは発火しない。まず ROCm 10.2 の gfx1101 Release ビルドで、同じ logits
から 1 行ずつ選ぶ場合とまとめて選ぶ場合のトークン ID を照合する。
`BUILD` は既にこの構成で初期化した CMake ディレクトリ。OS 設定は変更しない。

```bash
set -euo pipefail
awk '$1=="SwapTotal:" && $2=="0" && $3=="kB" {ok=1} END {exit !ok}' /proc/meminfo
export STRATA_ZERO_SSD_PASS=1 STRATA_ALLOW_SSD_KV_SPILL=0
export STRATA_OLD_SAMPLER=0 STRATA_SAMPLER_ONE_BLOCK=0
unset STRATA_SPEC_GUMBEL STRATA_VERIFY_ROCTX STRATA_SLOT_SAMPLE_RUNS
cmake -S engine -B "${BUILD:?}" -DSTRATA_BUILD_TESTS=ON
cmake --build "$BUILD" --target strata sampler_parity --parallel 4
"$BUILD/sampler_parity" --slot-runs
```

合格は終了 0 かつ `0 mismatches`（16 行ビルドなら語彙 2 種 × 乱数方式 2 種 × 履歴 2 種 × 16 = 128 ID）。
終了 2 は未測定。OS swap 禁止と意図したストレージ配置は別。上の環境変数は暗黙の会話キャッシュ退避を止める。
明示 SAVE や選んだ配置は可。例えば PLE は既存の `--ple-io ram` / `mmap` / `direct` を両側で固定し、SSD を強制しない。

1. 同じバイナリで、実績のある native 起動引数を Bash 配列 `args` に入れる。
   単一 GPU、`--serve --batch 2 --batch-mtp --spec 2 --mtp "$MTP"` を含め、LM head LoRA なし。
   先に各スロットの文脈が収まることを確認。A は `STRATA_SLOT_SAMPLE_RUNS=0 "$BUILD/strata" "${args[@]}"`、
   B は 1 に替え、A→B→B→A と再起動。戻すには未設定にする。
2. READY 後に標準入力へ `BGEN 0 128 temperature=0.7 top_k=20 seed=53 <カンマ区切りの同じ入力ID列>` を 1 行送る。
   初回 `T` と `BADM 0 1`、継続 `BT 0`、`BDONE 0` を記録し、完了まで stdin を閉じない。終了は `QUIT`。
   MTP 無効の警告、短すぎる出力、未発火は比較対象外。生成 ID 全列・採用数を先に照合する。
   プロファイラなしで上記の速度・品質条件、各試行前後の `SwapTotal=0`、`/proc/vmstat` の
   `pswpin` / `pswpout` 差分ゼロ、実プロセスの `/proc/<PID>/status` の `VmSwap=0 kB` を確認。
   `VmHWM` は共有・ファイルマップ分を含み、最終ピークを取り逃し得る。汎用ハーネスでは
   同じ status 読込から `peak_process_rss_kib` として別記（欠落時 null、VRAM とは別）。
3. **発火確認だけ別実行**。A/B ごとに新しい出力先を使い、同じ BGEN を送る。

```bash
trace=$(mktemp -d)
STRATA_VERIFY_ROCTX=1 STRATA_SLOT_SAMPLE_RUNS=1 \
  rocprofv3 --marker-trace --hip-trace --kernel-trace --output-format rocpd \
  -d "$trace" -- "$BUILD/strata" "${args[@]}"
find "$trace" -name '*results.db'
```

対象 PID の ROCpd DB で次を実行する（同一 GPU、同期窓のみ）。B で `grid_y > 1` が観測され、
A では 1 の場合にまとめ処理を確認できる。空結果は未測定。

```sql
SELECT k.pid, k.grid_y, count(*) AS launches
FROM kernels k JOIN regions s ON s.pid=k.pid AND s.nid=k.nid AND s.guid=k.guid
  AND k.start>=s.start AND k.end<=s.end
JOIN regions w ON w.pid=s.pid AND w.tid=s.tid AND w.nid=s.nid AND w.guid=s.guid
  AND s.start>=w.start AND s.end<=w.end
WHERE s.category='MARKER_CORE_RANGE_API' AND w.category=s.category
  AND w.name='strata.batch.window' AND s.name='strata.batch.sample'
  AND instr(k.name,'sampler_split_part_kernel')>0
GROUP BY k.pid,k.grid_y;
```

外側は同期バッチのグラフ投入直前から結果回収まで、内側は履歴準備・サンプリング・同期を含むホスト区間。
`hipStreamSynchronize` の待ち時間は GPU 実行と重なり得る。検証末尾からサンプラー先頭までを求めるには
同じ窓の HIP API と `graph_launches` / `kernels` をプロセス・デバイス・キュー・`corr_id` 等で一意に対応付け、
グラフの dispatch 数も照合して GPU 時刻で引く。途中の転送・別のカーネル・他キューの活動を除外できなければ
GPU 空転とみなさない。対応が曖昧なら **UNMEASURED**。トレースの時間を速度向上の根拠にしない。

## 別試験: 既に direct を選んだ PLE の隣接ページ（既定 OFF、実機未測定）

`STRATA_PLE_PAIR_PAGES=1` は同一チケットで必要な隣接ページだけを、既存の 8 KiB 枠内で
1 リクエストにまとめる。配置やキャッシュ容量は変更しない。読み直すページが減る場合もあるが、
疎な入力では変化せず、結合する行の管理コストや I/O 並列度の低下で遅くなる可能性もある。
`STRATA_STRICT_ZERO_SSD=1` や RAM 常駐を選んだ運用ではこの試験を行わない。

実機で既に用意した `ple_reader_test` と、合成表を書き込める専用の空ディレクトリ
`SCRATCH`（Direct I/O 対応、約 60 MB の空き）で、上記 swap 事前確認後に実行する。

```bash
(
for pair in 0 1; do
  STRATA_PLE_PAIR_PAGES=$pair "$BUILD/ple_reader_test" --selftest --dir "${SCRATCH:?}" || exit 1
done
)
```

両方で 90 / 110 バイト行のバイト照合と要求数の検査が成功してから、実際に使う同じ
`--ple-io direct` 構成で上の環境変数だけを 0→1→1→0 と切り替え、cold と warm を分ける。
SSD 読込回数・バイト数・collect 待ち時間と、採用速度・品質・RAM を比較する。
`dedup_rows` は従来通り先頭ページの重複数で、隣接ページの統合回数ではない。未設定で元に戻る。

## 別試験: 常駐時のペナルティ履歴（既定は起動時に確保、実機未測定）

同じ `--serve` 構成・上記 swap 禁止条件で、`STRATA_LAZY_PENALTY_HISTORY=0` と
`STRATA_LAZY_PENALTY_HISTORY=1` を別起動で比較する。1 では初めて履歴が必要な
リクエストまで、ホスト・デバイス双方のステージング確保を遅らせ、その後は再利用する。
両側それぞれ 4096 × 窓上限 × 4 バイト（8 行で 128 KiB、16 行で 256 KiB）の**要求量**。
該当リクエストが来ない時だけ節約でき、RSS や使用 VRAM がその量だけ減る保証はない。

READY 後、同じモデルの入力 ID で次の各行を順番に送り、毎回 DONE まで待つ。最後に 1 行目を再送する。

```text
GEN 128 temperature=0.7 seed=53 <入力ID列>
GEN 128 temperature=0.7 seed=53 penalty_last_n=64 penalty_freq=0.1 <入力ID列>
GEN 128 temperature=0.7 seed=53 penalty_last_n=4096 penalty_freq=0.1 <入力ID列>
```

各行の生成 ID、起動時メモリ、初回・再利用時の TTFT と採用速度を比較。遅延確保は最初の
ペナルティ付き要求で待ちやメモリ不足が起こり得る。確保・転送失敗時は履歴を省略せず停止する。
常にペナルティを使う場合や起動時に容量を確定したい場合は未設定に戻す。

## 追加 25 項目の切り分け（比較元 `310e886591c4949f89faf204ddbc6a64077d6274`、実機未測定）

まず旧版と新版を**追加スイッチなし**で比較する。下の番号は作業の対応表で、速度向上の件数ではない。

| 経路 | 変更点 | 確認する条件 |
|---|---|---|
| 常駐サーバー | 1 保持列、2 入場時の履歴、3 複数生成区間、4 未使用の出力記録、5 反復判定の集計、6 復旧プロンプト | 長文の継続・中断・再入場、推論の反復と復旧時に ID と停止理由を照合 |
| ループ検出・トークナイザー | 7 期限外の位置を破棄、8 UTF-8 バイト変換、9 ID の直接追記、10 デコードの一時領域、11 完全一致、12 件数照会、13 通常テキスト範囲の比較 | 日本語・特殊記号・長文で初回／再利用の ID、文字列、時間、RSS |
| ネイティブ | 14 チェックポイントのゼロ埋め削減、15 不要な確定表の書込み削減、16 標準入力、17 差分 ID 追記 | 保存・復元、複数コマンド、長文の同一接頭辞。17 は既存の `STRATA_PROMPT_SUFFIX=1` を両側で設定 |
| 検証窓 | 18 確定表のコピー統合、19 入力コピー統合と有効行だけの位置転送、20 スロットの重複検査、21 同期実行時の履歴参照 | 18・19 は下の個別試験。20・21 はスロット入替、同一スロットの連続行、異なる履歴長を混ぜる。非同期の履歴は従来どおり所有 |
| PLE 使用時のみ | 22 除数ごとの逆数再利用、23 ページ索引、24 キャッシュ初期書込み、25 連続した同一行の重複更新削減 | 23～25 は direct のみ。65 行以上の読込み、重複行、空／満杯のキャッシュで内容・読込量・待ち時間を比較 |

18・19・24 はそれぞれ既定 OFF。上記の既知の起動引数 `args` を使い、**一つずつ**、同一バイナリで
A→B→B→A と再起動する。OS swap 無しを確認してから実行し、設定は変更しない。

```bash
export STRATA_ZERO_SSD_PASS=1 STRATA_ALLOW_SSD_KV_SPILL=0
unset STRATA_BATCH_COMMIT_MULTI STRATA_VERIFY_INPUT_MULTI STRATA_PLE_LAZY_ROW_CACHE
unset STRATA_MTP_MULTI_COPY STRATA_BATCH_SELF_COMMIT
flag=STRATA_VERIFY_INPUT_MULTI  # または STRATA_BATCH_COMMIT_MULTI / STRATA_PLE_LAZY_ROW_CACHE
arm=0                         # A=0, B=1
env "$flag=$arm" "$BUILD/strata" "${args[@]}"
```

- 18: 同じ検証窓で **2 スロット以上**を同時に動かす（上記 BGEN を 0 と 1 に送る）。
  確定グラフの対象が U スロットなら、コピー呼出しは U 回から最大 8 スロットごとに 1 回。
- 19: 同じ窓幅で比較。入力コピーは通常 3→1 回、分岐時はトークンを分岐前に残し 3→2 回。
  位置配列は未使用の末尾を除くが、KV または索引のヘッド数が通常のヘッド数を超える場合は全幅を維持。
  18・19 とも `STRATA_MTP_MULTI_COPY=0` なら無効。別途上記 ROCpd で同じ PID・グラフ内の
  `copy_i32_from_mapped_kernel` と `copy_from_mapped_multi_kernel` の件数と `grid_y` を比較する。
  他の MTP コピーとの区別がつかない、または発火しない場合は未測定のままにする。
- 24: もともと direct を使い、行キャッシュが有効な場合だけ試す。起動直後と長時間の読込み後の
  RSS・初回待ち時間を分ける。行の初回書込みで RSS が増えるため、**全容量が埋まる前提**で RAM を確保。
  キャッシュ容量・ストレージ配置は変えない。使わないモデルのために SSD 配置を追加する必要はない。

速度の採否はプロファイラーなしの測定と上記品質条件で決める。新スイッチは未設定で元に戻る。

## Verify ヘッドの融合と split top-k の分離（比較元 `d7376b1`、既定 OFF）

### モデルなしで先に検証

通常のエンジンと別のビルドディレクトリを使う。`HOST` は C++17 と Threads のみ。
`GFX1101` は通常の ROCm 10.2 開発環境（hipBLAS を含む）を使うが、HIP でコンパイルするのは
`verify_kernels.cu` と `sampler.cu` のみ。リポジトリのルートで実行する。

```bash
set -euo pipefail
awk '$1=="SwapTotal:" && $2=="0" && $3=="kB" {ok=1} END {exit !ok}' /proc/meminfo
export STRATA_ZERO_SSD_PASS=1 STRATA_ALLOW_SSD_KV_SPILL=0
cmake -S engine -B build-head-host -DSTRATA_CHECKS_ONLY=HOST -DCMAKE_BUILD_TYPE=Release
cmake --build build-head-host --target strata_head_host_checks -j4
ctest --test-dir build-head-host -L head_host --output-on-failure

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake -S engine -B build-head-hip -DSTRATA_CHECKS_ONLY=GFX1101 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH"
cmake --build build-head-hip -j4
python3 tools/gfx1101_head_resources.py build-head-hip --llvm-bin "$ROCM_PATH/lib/llvm/bin"
export STRATA_OLD_SAMPLER=0 STRATA_SAMPLER_ONE_BLOCK=0
unset STRATA_SPEC_GUMBEL
# 直接実行して SKIP を成功と取り違えない。終了 2 は未測定。
STRATA_VERIFY_FUSED_GUARD=1 build-head-hip/guarded_head_parity
for plain in 0 1; do
  STRATA_SAMPLER_PLAIN=$plain build-head-hip/sampler_parity --slot-runs
done
```

`ctest --test-dir build-head-hip -L head_device -V` では以下の greedy 3 件も実行する。
HOST 全体は `cmake --build build-head-host -j4 && ctest --test-dir build-head-host -L hardware_free`（検証時 25/25 合格）。
ホスト検査は全対応語彙幅の分割と合成 880 行の照合。実機検査は 1/16 行でグラフ 1 ノードの反復、
旧 2 カーネルと CPU 正解の ID・全 16 フラグ（同値、NaN、±Inf、全無効、正常復帰）、
split の k=1/20/64 の全候補 ID と logit ビットを比較する。デバイスなしの SKIP は合格ではない。

### Swift T1-2: greedy 単独の比較（gfx1101、既定 OFF）

```bash
for multi in 0 1; do
  STRATA_ARGMAX_MULTI=$multi STRATA_MULTI_BLOCK_ARGMAX=1 STRATA_SAMPLER_PLAIN=0 \
    build-head-hip/greedy_split_parity "$multi"
done
STRATA_ARGMAX_MULTI=1 STRATA_MULTI_BLOCK_ARGMAX=0 build-head-hip/greedy_split_parity 0
```

`STRATA_ARGMAX_MULTI=1` は `sample_tokens` の greedy（例: 非投機生成の `--stream-token`）専用。
語彙 248320 なら 61 ブロックで走査し、1 Wave32 で候補を統合する。起動は 1→2 なので、
有効時の `gfx1101 split greedy active` ログを確認し、同一入力・設定で 0/1 の ID と時間を比較する。
明示ストリームなし、グラフ記録中、履歴ペナルティ・バイアスあり、語彙 4097～262144 または
1～64 行の範囲外、`STRATA_MULTI_BLOCK_ARGMAX=0` なら従来の単一ブロックに戻る。
通常の Swift 投機検証はすでに多ブロックの `argmax_rows` 等を使うため、この比較には含めない。

### それぞれ単独で A/B

通常の Release `strata` と動作確認済みの起動引数を用い、A は両変数 0、B は一方だけ 1。
毎回プロセスを再起動し、A→B→B→A。未設定に戻せば両方解除。プロファイラは計時と別に使う。

- `STRATA_VERIFY_FUSED_GUARD=1`: NaN ガード有効で実体のある logits に多ブロック argmax が走る場合。
  語彙 4096～524288。直接 ID を出す bitplane や分割ヘッド専用処理は対象外。
  `guarded_argmax_rows_kernel` 発火を確認。語彙 248320 では 64 CTA/行、起動 2→1、
  別の全走査 993280 B/行を省く（論理読出しであり、VRAM の実測転送量ではない）。
  融合版は VGPR/SGPR/LDS(B) が 11/25/260、旧 argmax は 7/22/260、旧検査は 7/18/256。
- `STRATA_SAMPLER_PLAIN=1`: 通常の非 greedy split、履歴ペナルティなし、logit bias なし。
  例は上記 BGEN の temperature=0.7、top_k=20、seed=53。連続行にも適用可。
  キャプチャ中・旧方式・単一ブロック・分割上限超過・scratch 不足の代替経路と、
  spec 専用サンプラ・coupled draft は対象外。`sampler_split_part_kernel_plain` 発火を確認。
  既存の汎用版 100/27/2592 → 今回の汎用版 100/28/2592、専用版 78/18/2080。
  宣言引数領域は汎用 384 B、専用 32 B。候補選択後のマージと乱数処理は共通。

上の数値は ROCm 10.2 gfx1101 Release コードオブジェクトの静的値で、全 5 種 Wave32、spill・private は 0。
監査ツールの第 1 引数に通常の単一構成ビルド先を渡せば製品側も確認できる。
実効速度と実機同値性は未測定。未発火は未測定とし、同条件の出力 ID、accepted decode、prefill、
TTFT、メモリ、無 swap・意図しない退避なし、KLD ≤ 0.006、Needle 3/3、安定性を確認するまで既定にしない。

## GDN コミットの Wave32 化・畳み込み履歴の融合（比較元 `37e1129`、両方とも既定 OFF）

GDN の採用済みトークンを状態へ反映する処理だけが対象。出力を生成する verify、GDN を持たない
モデル、複数スロットをまとめた `gdn_step_norm_groups` には適用しない。上記 `HOST` と `GFX1101`
のディレクトリを構成済みとして、Linux / RX 7800 XT / RAM 32 GB で次を実施する。

```bash
set -euo pipefail
awk '$1=="SwapTotal:" && $2=="0" && $3=="kB" {ok=1} END {exit !ok}' /proc/meminfo
export STRATA_ZERO_SSD_PASS=1 STRATA_ALLOW_SSD_KV_SPILL=0
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake --build build-head-host --target strata_gdn_host_checks -j4
ctest --test-dir build-head-host -L gdn_host --output-on-failure
cmake --build build-head-hip --target gdn_rolling_parity -j4
python3 tools/gfx1101_head_resources.py build-head-hip --llvm-bin "$ROCM_PATH/lib/llvm/bin" --gdn
for route in layers step split fused; do
  build-head-hip/gdn_rolling_parity "$route"
done
# 任意。上記 4 件がすべて終了 0 の場合のみ。
build-head-hip/gdn_rolling_parity fused --bench
```

- ホスト検査は剰余・グループ順の 2 配列で各 11,136 列×接頭長の組をビット比較。
  履歴 3 語、余剰スレッド、異常な stride、重なり、整数上限も検査する。全 HOST は今回 27 件。
- `gdn_device` の 4 件は実際の HIP グラフを旧版と新版で別々にキャプチャし、ノードの種類・個数と
  カーネルの切り替えを検査。T=1/8/9/16 の各 0～T 行と最後の 0 行で再生し、全状態・履歴・
  パディングをビット比較。融合時は 1 ノード、スレッド数を 1 超えた場合は 2 ノードに戻ることを確認。
  デバイスなしは終了 2 / SKIP で未測定。上のコマンドは失敗時に中断する。
- `--bench` はモデル不要の合成試験。K 16 ヘッド、V 48 ヘッド、16 層、T=16、keep=1/2/4/8/16。
  同じバッファと初期状態から各グラフを 16 回連続再生し、ウォームアップ後に順序を入れ替えて
  9 組の HIP イベント時間（µs/再生）と中央値を出す。リセット・転送・照合は計時外。
  各組の最終状態が有限かつ旧版と一致しなければ時間は報告しない。ホスト投入待ちも含み得る
  グラフの指標であり、実際の推論速度ではない。

### 通常のエンジンでの比較

同一の Release バイナリ・モデル・プロンプト・採用行数でプロセスを再起動して比較する。
`STRATA_COMMIT_BATCH=1 STRATA_GDN_COMMIT_SPLIT=1 STRATA_GDN_SPLIT=0 STRATA_DBG_GDN=0`
を固定し、次の 2 変数だけを変える。履歴融合には全層まとめ処理と、状態・履歴・入力の範囲が
独立で、畳み込みチャネル数が V ヘッド数×512 以内という条件が必要。満たさなければ従来どおり分離する。

|条件|STRATA_GDN_ROLLING_COMMIT|STRATA_GDN_FUSE_HISTORY|全層コミットのトレース|
|---|---|---|---|
|A|0|0|履歴 + `gdn_step_commit_layers_kernel`|
|B|1|0|履歴 + `gdn_rolling_commit_kernel<true>`|
|C|1|1|`gdn_fused_commit_kernel` のみ|

A→B→B→A、B→C→C→B の順で比較し、計時とは別のトレースで発火を確認する。戻すには両方未設定で再起動。
層別なら `STRATA_COMMIT_BATCH=0`、旧 split replay の検証ならさらに `STRATA_GDN_SPLIT=1` を固定し、
それぞれ A と B だけを比較。実際の性能と実機同値性は未測定。上記の品質・無 swap・安定性の条件は変えない。

### ROCm 10.2 gfx1101 Release の静的資源（VGPR / SGPR / LDS バイト）

- 全層の状態カーネル 142/29/1024 → 78/55/512。C でも 78/55/512。層別 143/19/1024 → 78/54/512。
  旧 split の 8 行上限 164/46/1024、16 行上限 201/54/1024 → ともに 78/54/512。
  すべて Wave32、上限 128 スレッド、private と spill は 0。
- 次の 1 行だけを先読みし、波内の K を lane から直接読む。状態の行アドレス 32 個を毎反復に
  持ち越さないよう、書き戻し列に同じ値を入出力する空の `+v` asm を使う。asm 自体は命令を発行しないが、
  アドレス再計算や SGPR 増加のコストがある。占有率や速度向上をこの数値だけから推定しない。
