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
`--batch` を外し、B のエンジンが `READY <ctx> stop hold holdb idsuffix1` を返すことを確認。
旧エンジン、画像、分離 prefill、バッチは従来形式。単一の信頼された FIFO 専用。

- 4,096〜524,288 個の整数 ID で直前の入力全体と先頭が完全一致するときだけ
  `GEN … @連番:前の連番:総数:追加ID列` を送る。初回・不一致では前の連番が 0 で全 ID。
  生成した回答を暗黙には含めない。エンジンは全 ID を復元して従来の文脈・KV 判定へ渡す。
  両側で直近の入力を最大各 2 MiB 保持する（処理中の一時領域は別）。
  中断後は全送信。相手が生成開始前に当該連番の欠落を明示した場合のみ従来形式で 1 回再送。
- 同じモデル・固定 seed と上限で、文脈に収まる長い入力→末尾に 32 ID 追加→
  先頭 1 ID 変更を同じプロセスに送り、全出力 ID・再利用数・初トークンまでの時間・
  RSS を A/B 比較する。完全一致しない場合は比較と複製の分だけ遅くなり得るので、
  初回・連続ヒット・不一致を別集計し、実際のヒット率でも判定する。
  バイト数だけ測り、プロンプト内容は記録しない。速度と品質の採否基準は上記と同じ。
