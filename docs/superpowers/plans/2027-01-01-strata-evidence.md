# KFD 比較と投機統計 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 異なる仕事量の速度差を採用根拠に使わせず、確定出力あたりのコストを追えるようにする。

**Architecture:** 受信順の生レコードを検査し、同じ比較条件から各指標の比較可否を導出する。旧形式は読取り可能とし不足項目を unknown として扱う。

**Tech Stack:** Python unittest、JSONL、C++ KFD host tests

**Spec:** [推論エンジンの設計と作業分担](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)

## Global Constraints

- [AGENTS.md](../../../AGENTS.md) に従い RX gfx1101 と RTX sm_86 の `--gpu2` を維持。swap と意図しない SSD 退避は 0 B。
- 既定の高速経路を保つ。新たな高速化の採用条件は ΔKLD ≤ 0.005（上限 0.006）、Needle 3/3、安定性、同条件の実機改善。
- 行番号は `28bcb38d2`。関数と条件で再定位する。テスト名と追加インターフェースは設計案。既存の同等処理を優先し、単体試験用に本体の判定を複製しない。

## Review Focus

- B1　同じ文字列・同じ件数でも一方の理由が欠落すれば比較不能。
- B2　基準値0、欠損、非有限値は差分なしで Markdown を生成できる。
- B3　chat が途中 stop した短い応答は正常。
- B4　古いログの文字列比較は残し、ID 一致の判定だけ unknown にする。
- B5　出力1023件の後に4件確定しても両区間の合計が全体と一致する。

## 変更範囲と検証コマンド

`tools/kfd_unified_bench.py` を行番号の基準とし、`tools/kfd_placement_screen.py` と条件を共有。BENCH は `tests/test_kfd_unified_bench.py`、`tests/test_kfd_placement_screen.py`、`tests/test_kfd_early_stop.py`。KF は `engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp`。C++ 出力は同ディレクトリの親の `strata_glimmer_kfd.cpp` と `kfd_http_server.hpp`。旧サンプル、内蔵 self-test、Markdown の互換性も確認する。

リポジトリ直下で各記号のコマンドを実行する。既存ビルドを再利用する。

```bash
# BENCH
python3 -B -m unittest discover -s tests -p 'test_kfd_*.py'
# KF
cmake --build build-kfd-native --target test_kfd_wave_abcd_ports -j 4 && build-kfd-native/test_kfd_wave_abcd_ports
```

---

### B1　終了理由が異なる配置を同等扱い　7×7=49

ホスト再現。placement_screen:105–121、unified:628–649,747,1197–1217、C++:6253,6395。

- [ ] `BENCH` の `test_finish_scope` に反例を追加。placement の `a,b=report(),report()` で `a['chat'][0]['finish_reason']='stop'`、b は `'length'`。`matched_placement_screen(a,b)['comparable']` が True。正常対照では全行に終了理由を補う。
- [ ] 修正前に `BENCH` で上記の差を確認。同じ文字列・同じ件数でも一方の理由が欠落すれば比較不能。 この対照も追加する。
- [ ] `termination_signature(rows)` を共通化。順序付きで ID・実入力数・実 decode 数・終了理由を含める。孤立実行でも `Finish` と rounds を解析。raw は明示的に記録するか、固定長達成を確認できる場合だけ区別して導出。
- [ ] `BENCH` を再実行。stop/length は理由付きで除外、欠落は unknown、全条件一致の対照は2倍を維持。比較不能でも生結果を残す。
- [ ] 差分とテスト結果を確認し、B1 の関連ファイルだけをコミット単位にする。

### B2　異なる workload に速度差を表示　7×7=49

ホスト再現。1134–1195,1228–1255,1288–1314。B1 の判定を共有。

- [ ] `BENCH` の `test_unmatched_has_no_delta` に反例を追加。同じ `report()` 2つで b の `workload_sha256='b'*64`。`fixed_aggregate.decode_summed_tok_s` を80と8000に設定。`compare_ab_reports` が workload_match=False でも fixed decode に +9900% を返す。
- [ ] 修正前に `BENCH` で上記の差を確認。基準値0、欠損、非有限値は差分なしで Markdown を生成できる。 この対照も追加する。
- [ ] 比較対象ごとに必須条件を宣言。モデル・入力・モード・出力・終端・実行順を照合し、生の件数と時間の合計から再計算。対象の変更軸だけ許す。energy・relay は共通条件に各固有の測定範囲を加える。
- [ ] `BENCH` を再実行。不一致なら `delta_pct=None` と理由を返し、表は N/A。集計値だけを変更しても差は0%。同一入力で時間半減なら +100%。
- [ ] 差分とテスト結果を確認し、B2 の関連ファイルだけをコミット単位にする。

### B3　通常の batch で順序入替や不足を見逃す　7×5=35

静的追跡。835,1980,2149–2155,2204。

- [ ] `BENCH` の `test_batch_sequence_and_counts` に反例を追加。`[A,B]` を `[B,A]` で返す。別入力は fixed max_tokens=129 で decode_tok=127/129。通常経路が辞書で期待順に復元し件数差を見逃す条件を検査。
- [ ] 修正前に `BENCH` で上記の差を確認。chat が途中 stop した短い応答は正常。 この対照も追加する。
- [ ] `validate_case(expected,observed,index)` を早期監視と最終読込で共有。辞書化前に順序と一意性を照合。初回予測を除く定義で固定長は128、chat は上限内かつ理由と整合。未完走は部分結果で保存。
- [ ] `BENCH` を再実行。通常・早期停止・isolated の各方式で同じ長さ規則。重複、過剰、欠落、順序違いは順位対象外。
- [ ] 差分とテスト結果を確認し、B3 の関連ファイルだけをコミット単位にする。

### B4　テキスト一致をトークン列一致と誤認　7×5=35

静的追跡。722,1071、C++:6254,6392–6396。

- [ ] `BENCH` の `test_text_vs_token_identity` に反例を追加。同じ可視語の後に異なる非表示特殊 ID を置く。`include_special=false` で同じ文字列、別ケースは25語目だけ異なる。CLI は先頭24件しか記録しない。
- [ ] 修正前に `BENCH` で上記の差を確認。古いログの文字列比較は残し、ID 一致の判定だけ unknown にする。 この対照も追加する。
- [ ] ベンチ指定時だけ完全な `gen.gen_ids` を機械可読で出力。両方式で同一順序・特殊語込み・各 ID を uint32 little-endian として既存の SHA-256 ライブラリへ入力し、件数と方式も保存。通常の HTTP 本文には追加しない。
- [ ] `BENCH` を再実行。BENCH と KF で text_match=true、token_match=false。件数不足を検出。厳密な ID 一致が必要なゲートは unknown で通さない。
- [ ] 差分とテスト結果を確認し、B4 の関連ファイルだけをコミット単位にする。

### B5　強制出力を投機の採択数に算入　6×5=30

静的追跡。C++:5580–5590,5778–5801,6246–6254、unified:1197。A1 の終端数を利用。

- [ ] `KF` の `forced_tokens_excluded` に反例を追加。初回1、検証2 round の確定3+2、forced 4。`sp_n=gen_ids.size()-1` から 4.5 tok/round、検証由来は2.5。
- [ ] 修正前に `KF` で上記の差を確認。出力1023件の後に4件確定しても両区間の合計が全体と一致する。 この対照も追加する。
- [ ] `rounds,proposed,verified,accepted,emitted,forced,first` を別集計。初回を含む出力 index で1024件ずつ分割し、境界の件数は1+3に分ける。時間・round は完了側へ一度だけ帰属し跨ぎを明記。重なる GPU 時間の和を wall としない。
- [ ] `KF` を再実行。KF と BENCH で初回1＋通常5＋強制4=10、採択平均2.5、実 decode は9。0 round は率不明。区間ごとの件数・総時間・round の総和が元に戻る。
- [ ] 差分とテスト結果を確認し、B5 の関連ファイルだけをコミット単位にする。

### B1・B2 の結合試験　比較対象が異なる時の電力と転送

ホストで `tests/test_kfd_placement_screen.py` の `report()` と `compare_ab_reports` を直接使用。既存の比較で、配置比較の対象外になった組にもエネルギーとバイト数の増減が付く。

- [ ] 両側全行を finish_reason=stop とし、各側で `n=sum(decode_tok+1)` を再計算する。3行なら15。各側の `process_energy` は `summarize_process_energy` に output_tokens=n と gpu_energy_j_estimate=10/20 の1レコードを渡す。`relay_receipts["batch"]` は scope=batch、measurement=logical_completed_payload_not_physical_link、output_tokens=n、completed_nv_h2d_bytes=100n/200n。終端や順序を変えてもハッシュは同じにする。
- [ ] 各行は独立して初期化。順序変更は両側に ID=another の fixed 行を追加、挿入位置だけ0/1とする。受信順を保存する B3 と接続。

|変更点|現行 placement comparable|現行 process J と H2D B/語の差分|修正後の両差分|
|---|---|---|---|
|なし|true|ともに +100%|ともに +100%|
|候補の chat だけ length|true|ともに +100%|終了理由差で対象外|
|候補の chat の decode_tok が4→5|false|ともに +100%|実行量差で対象外|
|single_load で fixed 内の順が逆|false|ともに +100%|実行順差で対象外|

- [ ] `hash_parity_ok` は全行で true になる。ハッシュ一致の意味はそのままにし、比較対象に応じて B1 の署名を使う。バッチ全体を対象にする指標は全 suite を照合。比較できる項目ごとに元の数値、差分、理由を返す。独立した isolated の各ケースは ID で対応させる。配置専用の全条件を一般 A/B に持ち込まない。G3 の区間転送とプロセス全体の転送も別々に比較する。

### B6　RTX 電力の欠測で観測済みの VRAM まで失う　5×4=20

`tools/kfd_unified_bench.py:255–276,377–408,502–514,738,1107,1247–1251,2188` と `tools/kfd_placement_screen.py:105`。単一ボードの合成出力を既存関数に入力して再現。実機の NVML バージョン不一致によるコマンド全体の失敗は別で、今回の変更で復旧するものではない。

- [ ] BENCH の `test_nv_memory_without_power` で `subprocess.run` の戻り値を `CompletedProcess([],0,"3336, N/A","")` に置換。現行は None。電力が0でも同様。対照の `3336, 80` は (3336,80)。
- [ ] placement の既存2倍速の例に両側の同じ終了理由を加え、候補の実測欄に上の取得結果、`hetero_nv_vram_mib` に3100を設定。現在は sampled が None、旧互換の candidate peak が3100、placement が false。修正後は sampled が3336で他条件一致なら速度比較が成立。W・J・tok/J は欠測のまま。全行の実測が必要な既存比較に確保量を代入しない。
- [ ] 1回の問合せを維持し、単一 GPU と確認後に列ごとに解析。VRAM は有限かつ非負、W は有限かつ正。0 MiB は正のピークの証拠にはしない。電力の時系列には欠測を残す。VRAM のみ不明で W が来る逆方向もテスト。異常終了・タイムアウト・複数 GPU は引き続き帰属不明。
- [ ] `tests/test_kfd_unified_bench.py:119–133` の旧キー互換と Markdown 表示を維持。全体が取れない場合は配置の観測不足を明記し、推論結果と各プロセスの生の時間は残す。新しい常駐監視や NVML 起動条件は不要。
