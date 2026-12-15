# Swift 全域レビュー後の修正・検証

起点: `rx7800xt-opt` の `f91d42801c00ed7668fc4ac51c970f6f1c1c65d8`。前回レビュー対象 `056ee11a` からコードの変更はなく、追加は外部エンジン比較の文書のみ。対象は native `strata` の Swift Qwen4 40-layer / `q4_lite`。通常の Q8_0 Direct PLE、Q4_0/Q4_0 MTP、INT8 KV を基準とし、mix-s の記録には読み替えない。

## 変更の要点

| 領域 | 主な変更 | ここで確認できた範囲 |
| --- | --- | --- |
| Native 検証 | PLE 失敗時に取り残された GPU 側の待機を解除。PLE 待ちと expert 処理の時間を分離。長文の streamed KV は選択ページが収まる検証グループに分け、bitplane の logits は毎リプレイで必要時に再生成。 | inline/worker 実行・長いウィンドウ・再利用のホスト回帰。実コードの抽出＋模擬カーネルで800リプレイ・7,616グループ配置を確認。HIP の実際のグラフ実行は未測定。 |
| Expert データ | 失敗した GPU フェンスを成功扱いしない。単発・全常駐時は不要なランキングを省く。Swift resident routing は rank 7/8（1始まり）の上限を別々に扱い、順位別に有資格の候補を見落とさない。 | 2つの候補が rank 8 の上限より高い反例を再現、修正後は4,000行のホスト対照で検証。 |
| PLE・pack | Direct PLE の完了分をまとめて再投入。pack の再利用／再開は SHA-256 と確定済みデータを照合。CP2 は Swift の 128 要素行を直接読み、明示 opt-in 時のみ使用。 | 4,109行の模擬 I/O で投入回数 3,861→129、データ一致。合成40層の expert 変更で、旧 pack と fresh pack の相違1,024 Bを検出し、新 pack は fresh と一致。 |
| 計測 | Swift の T=5 suffix trace に対応。LOGS の最終ウィンドウ欠落・古い pack・順位が同じ profile・効かなかった arm を区別。prefill の expert 読みは起動と PLE を含めず表示。 | 合成のネイティブ出力、GGUF pack と小さな exec fixture。standalone KLD は speculative LOGS を未処理の f32 と誤解せず、明示的に拒否する。 |
| Terminal / アプリ | Swift native trunk を legacy Swift 1.5 と区別して手動起動に渡す。待機中キャンセルと回答速度表示を修正。アプリは起動時エラー、Swift 明示指定の誤配信、応答終端・設定の扱いを修正。ローカル会話を固定40メッセージで黙って削らない。 | 実ヘッダー検査、模擬エンジン、ローカルの HTTP Host テスト。GPUと GUI 実機での性能測定はなし。 |
| CI / インストーラ | HOST の q4_lite が指定された形状を実際に使うよう変更。Linux のゲートが廃止済み Windows 実行部品に依存しないよう修正。Node 同梱取得はピンがないアーカイブを拒否。 | q4_lite 40層の静的チェック、旧 Windows テレメトリのオフライン再生、ネットワークなしのインストーラ回帰。 |

CP2 の実行時検査はファイルのスタンプと形状を照合する。完全なダイジェストの再照合は変換時または変換ツールの `--verify` を使い、起動ごとに元の巨大な PLE を読み直すわけではない。上書き再パックは expert/dense/index の照合で、既存 tokenizer・MTP の由来を保証しない。tokenizer が異なる派生では pack 先を分ける。通常は Q8_0 のまま。CP2 は非可逆の試験モードで自動選択しない。読み込み前に expert 配置用の予算も差し引くため、32 GB では容量不足として拒否する場合がある。

K8V4 の古い保存データは V の量子化方式を識別できないため、誤った解釈での復元を拒否する。ファイルの削除や自動移行はしない。INT8 など識別可能な既存形式の指紋は変えない。

## 今回採らなかった高速化

- **PLE 行ハッシュの連続計算**: ハッシュ関数を16Kチャンク単位にまとめる実験では、独立した剰余オラクルに対し 3×16,384×16 = 786,432 行番号が一致した。Cloud の EPYC 9V45 / GCC 14.2、101回の交互測定では汎用 `-O3` で 388→163 µs、`-O3 -march=native` で 162→172 µs。最速側の既存コードを上回れず、採用していない。ここでの対象は行番号計算だけで SSD、転送、推論を含まない。
- バイト数やCPU側の呼び出し回数が減っても実機性能の改善とは判定しない。A/Bでは事前に仮説ごとの実行経路を確認する。

## 実機での確認順

1. [Linux の事前確認](../NEXT_ACTION.md#pre-flight-verification-commands-linux-strata)に沿い、動作条件と使う2つのビルドの SHA を記録する。表示ありは 15,360 MiB、15,872 MiB は条件確認済みの headless のみ。Swap は無効。Q8_0 Direct PLE は意図したI/Oとして測り、expert spillと混同しない。
2. 同じ Swift GGUF・pack・PLE・MTP・95,324 ID のサブセット・プロファイルを使う。新しい pack は [Swift A/B の準備](../SWIFT_Q4LITE_AB.md#run) を参照。古い pack を名前・サイズだけで使い回さない。セットアップに要した時間を生成性能に混ぜない。
3. まず短い日本語とコード、次に 16K prefill、32K Needle 3/3。最後に 32K 入力＋2K/8K 生成を比較する。8K 生成は `--max-context` を少なくとも 40,960 にし、同じ出力予算を保つ。prefill 実時間・TTFT・短文 tok/s・長文の1K区間ごとの tok/s は別欄に取る。
4. 同じ条件で少なくとも3対を交互に取り、中央値・範囲・ピーク RAM/VRAM・安定性を比較する。通常は INT8 で、streamed KV・bitplane head・CP2 は必要な opt-in だけ個別に検証する。品質は greedy ID、KLD ≤0.006、Needle 3/3。短いログ検査は長いコーパス品質の代用ではない。
5. PLE の比較では、最終の tok/s だけでなく decode から切り分けた prefill/TTFT、Direct 側の実I/Oとexpert側の spill を併記する。模擬 submit 回数を実機の syscall、SSD帯域、tok/s と同じ欄に記入しない。

## 検証結果（Dotクラウド）

- 通常 CPU CMake: 225成功、3スキップ、通常失敗0。Swift **q4_lite** の HOST: 49/49。
- RX 7800 XT 向け hardware-free の統合ゲートは `--strict` で10/10。内訳の root Python は905件（通常失敗0、18スキップ、既知失敗9）、root ESM は147件成功。GPU実測用のゲートは含まない。
- Terminal の HTTP / batch / stream 回帰: 505件成功。モデル取り込みは実 GGUF のヘッダーと合成 payload で判定を確認。Linuxからの Windows Git Bash 固有2試験は変更前のクリーンな版でも失敗。Terminal の全ての配布・他OSテストが成功したわけではない。
- KLD / Swift A/B / プロファイル収集 / ROCm判定 / Day0 / pack の統合対象: 108件成功。CP2 変換＋実ホスト PleTable の6件、manifest の null キー回帰と PR19 reader/PLE も成功。
- アプリの有界フルスイート: 修正前2,627件で失敗119・中断9、修正後2,648件で成功2,430・失敗71・中断0・スキップ147。失敗テスト名の比較で新規失敗なし。フルスイート自体はまだ全緑ではない。
- 非GPU環境での ASan/UBSan、mock runtime 構成別構文確認は追加で実施。ROCm libs を用いた実HIPビルドや、デバイスのグラフ実行を置き換える結果ではない。

## 再実行できるホスト検証

```sh
python3 tools/check --only cmake-cpu --strict
cmake -S engine -B /tmp/strata-swift-host -DSTRATA_CHECKS_ONLY=HOST \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_KV_FP8=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/strata-swift-host --parallel 2
ctest --test-dir /tmp/strata-swift-host --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'
python3 tools/ci_hardware_free_all.py --quick --strict
```

実行環境は Dot の Linux クラウド。Codex / ChatGPT Work への委譲なし。RX 7800 XT、ROCm ランタイムを使った GPU 推論の、速度、出力品質、ピークメモリ、ストレージ測定値は未取得。
