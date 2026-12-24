# Swift 目標との差と調査再開点（2026-12-15、中断時点）

[第一目標](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)・[今回の数値とログ抜粋](../bench-results/swift-goal-gap-20261215.json)・[前回の配置比較](../bench-results/swift-cap-20261215.json)。実装変更なし。abbb1cadd に対応する前回の final バイナリを使用。採用判定ではない。

## まず確定出力の差を調べる

コード生成256トークン。通常と投機を通常→投機、投機→通常、通常→投機の順で比較。各方式内では3回とも出力ハッシュが同一だが、方式間では毎回 **126トークン目** で分岐。初めの8行のKLDだけでは検出できない。次回は同じ125トークンの履歴まで確定行を対応付け、126行目までのKLD、上位2候補の差、最初のlogits差、棄却後のGDN・KV状態を調べる。分岐後を同一履歴として比較しない。原因未確定。

|実測条件|実測 tok/s|目標|必要な変化|
|---|---:|---:|---|
|通常、短文|75.28（75.09–75.69）|260|13.28 → 3.85 ms/token。約71%削減|
|投機、短文|126.87（125.85–127.42）|1,000|約18.86 ms/round、256/107=2.39確定/round。現採択なら2.39 ms以内|
|新規8K、2回のみ|2,161.44、2,156.30|12,000|約3.80秒 → 0.683秒。約82%削減|

## どこに時間を使っているか

- **投機**。spec1 は初回を除く106回で2案ずつ提示。第1案91/106、第2案59/91。幅5の確保と実際の幅3を区別する。全3行が確定しても現在のラウンド時間なら約159 tok/s。MTPは約1.7 ms。採択改善だけでは届かず、検証時間と読出し量を同時に減らす必要がある。
- **検証**。trace3 の幅3、106回平均のGPU区間合計21.15 ms。GDN/QSA合算で waitB 4.061、HC両側の正規化・down・up 3.266、VRAM hits 2.723、PCIe grp 0.745 ms。1層のユニークexpertは平均16.53（行別の新規8.00、4.74、3.78）。同じ重みを複数行で再利用する余地がある。waitB は [実装](../../engine/src/core/verify_record_post.inl) 上、待機と転送準備を含み得る。ホストの wait for rings と加算しない。内蔵計測は一部の並列化・融合を止め、103.26 tok/sまで低下した。区間を通常実行の短縮可能時間とみなさない。
- **8K**。diag8 のGPUタイムライン3,795 ms中、MoE gate/up 775、down 315、逆量子化198、HC関連1,127、GDN関連642 ms。HC injectだけで413 ms、down+SiLUの421 msに近い。次回は既存 STRATA_PF_HCDOWN と STRATA_PF_HC_FUSE を個別に比較。対象区間が消えても別区間への移動を差し引き、全体時間と同一履歴のKLDを測る。MoE行列積とHC全体が仮に無料でも1,578 ms残る。GDNと残りの処理も対象。
- **配置と長文**。7,400/10,240枠、固定RAM 7.61 GiB。8Kで1,953枠を一時借用。前回の8,480枠でも全常駐には約1,985 MiB追加が必要（均等層配分、元の重み量から計算）。さらに1MのINT8主KVだけで10.31 GiB。GGUFの qwen4exp.context_length は1,048,576だが実用動作は未確認。重みの重複と一時領域、KVの熱い部分と古い部分を別々に予算化する。PLEの起動プローブと実リクエストを混同しない。diag8 のPLE統計は136,544行、10,067読出し、42.5 MB。反復の多い入力なので実文書で再測定する。

## 再現条件と残件

[前回のCLIと入力生成](../RX7800XT_MEASURED_LEDGER.md#2026-12-15--swift-per-layer-expert-cache-under-the-linux-display-cap)を基に Linux display 15360 MiB、Swift IQ3_XXS、direct PLE Q8_0、INT8 KV、greedy。全条件で --expert-cache 6500（層別換算7400）、--pcie-frac 1、--lookup-max-t 0、--adapt-every 0、--adapt-swaps 0、STRATA_PREFILL_CPU_SHARE=0。通常はMTPと語彙引数を外し --spec 5 --suffix-draft 0 --mtp-max-t 1、投機は前回同様。fresh8 は前回のneedle入力先頭8193 IDで8192行をprefill、64生成。検索品質用ではない。trace3 は STRATA_VERIFY_PROFILE=1、STRATA_ROUTE_STATS=1、STRATA_SPEC_T_CYCLE=3、STRATA_SPEC_TRACE、diag8 は STRATA_PREFILL_TIMING=1 と --stats。診断は速度集計外。

swapは設定あり、使用と入出力は0。完了分はexpertファイル読出し0。rocprofv3未実施。8Kの3回目は中断により集計外。幅別oracle、HC比較、長文・24時間安定性、実用品質評価は未実施。
