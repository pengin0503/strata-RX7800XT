# RX 7800 XT 理論限界 — 第一目標とアーキテクチャ刷新方針

- 日付: 2026-12-15
- 状態: 方針・設計仮説。実装・新規実機測定ではない。
- 対象: Ubuntu / ROCm 10.2 / gfx1101 / Ryzen 7 9700X / 32 GiB RAM / 単一 RX 7800 XT 16 GiB。
- 目的: Qwen4-35B-A3B Swift を最初の実証対象に、モデル・量子化名に依存しない推論基盤を設計し直す。第一目標は通常260 / 投機1,000 / Prefill12,000 tok/s・ネイティブ1M context、および現行モデルを上回る実用推論品質の共同最大化。理論仮定に基づく研究目標であり、達成保証・実測値ではない。

## 1. 開発思想

既存設計を守ること自体を目標にしない。局所的な改善が繰り返し数%にとどまる場合、個々の実装でなく演算分割、依存関係、データ表現、メモリ所有権、実行方式という前提を疑う。必要なら破壊的変更、旧経路の置換、全面的な書き直しを行う。破壊は目的でなく、不要な仕事を消すための手段である。

既存の優れた実装は再利用する。互換性維持のためだけに重複した経路を増設しない。共通経路まで無効化する必要はない。gfx1101 を最優先し、CUDA 専用最適化・Windows 対応は本件の対象外。品質、正しさ、安定性、意図しない SSD spill ゼロ、再現可能な測定と Git rollback は維持する。新しい管理機構や候補数の増加自体を成果としない。

## 2. 根拠と現状

出典: [Swift 12/13 実機プロファイル](https://github.com/pengin0503/strata-RX7800XT/blob/ba6b03a057274f3520138962ca73ff81ccd87398/docs/research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md#0-%E6%9C%80%E6%96%B0%E3%81%AE-rocprofv3-%E3%83%9C%E3%83%88%E3%83%AB%E3%83%8D%E3%83%83%E3%82%AF%E5%86%85%E8%A8%B3ee5cd1799-decode-29-rounds)、[測定台帳](../RX7800XT_MEASURED_LEDGER.md)、[NEXT_ACTION](../NEXT_ACTION.md)。

測定基準は ee5cd1799、Swift GSQ-RCO IQ3_XXS 14.47 GiB、PLE Q8_0 direct、MTP Q4 expert、spec3、Linux display cap 15360 MiB、定格 auto。IQ4 本体の速度を測った値ではない。

| ワークロード | Decode tok/s |
|---|---:|
| 短文日本語（95K draft vocab） | 113.13 |
| コード（95K draft vocab） | 154.77 |
| コード（別の64K draft vocab） | 156.20 |
| 32K needle 後 | 150.97 |

短文の報告ラウンド時間は約14.24 ms。95K と64Kの結果を同一条件の改善として扱わない。最新コードの性能は再測定が必要。

| カーネル群 | GPU 時間 / round |
|---|---:|
| HC BF16 up/down | 2.129 ms（約680 MB/round と報告） |
| 密行列 MMVQ | 2.016 ms（206 dispatch/round） |
| Routed MoE expert | 1.756 ms |
| Router/QSA 射影 | 1.146 ms |
| Target lm_head | 0.914 ms |
| GDN | 0.770 ms |
| MTP lm_head | 0.664 ms |
| 同期・commit 周辺 | 0.551 ms |
| MoE routing | 0.246 ms |

カーネル時間は重なり得るため合計は critical path ではない。報告上の bytes は最新の実測 DRAM counter と同一視しない。HC/MMVQ の比重が大きく、router のみを最適化する余地は限定的。MTP 採択差、VRAM 圧迫による常駐率低下、ホスト待ちの影響は新しいトレースで因果を確かめる。過去の設計資料では Swift の decode host stall は 0.04 ms/round とされ、現時点で PCIe/SSD 待ちを主因と断定しない。

## 3. 唯一の第一目標 — 理論限界を目指す性能仕様

**所有者の決定 (2026-12-15): 最終目標は、いかなる場合も第一目標とする。** Phase、段階目標、中間到達点、低い代替目標を設けない。測定や実装を小さく分けることは許すが、数値目標を下げたり、部分的な改善を達成・終了条件としたりしない。旧150/200–250、200/400等は現行目標ではない。過去の実測台帳と失敗記録は歴史的証拠として保持する。理論値は仮定を明示して更新し、より高い限界が裏付けられたら追求する。未達・物理的制約は正直に報告し、測定や品質判定を改変しない。

単一要求、定格 RX 7800 XT、32 GiB host RAM、Ubuntu、Swift の基準品質を維持した条件。速度は確定した出力のみ、prefill はキャッシュ無しの新規入力のみを数える。目標値は未実証であって性能保証ではない。量子化名に依存しない設計を原則とする。

| 指標 | 第一目標 |
|---|---:|
| 通常 decode (非投機、batch=1、短文) | 260 tok/s (3.846 ms/token) |
| 投機 decode (単一要求、短文、確定出力) | 1,000 tok/s (1 ms/token) |
| Prefill (新規入力、8K) | 12,000 tok/s |
| ネイティブ context (入力+出力の合計) | 1,048,576 tokens |
| 連続実運用 | 24時間以上、性能・品質・メモリ安定 |

### 3.1 ハードウェア資源の理論値と条件付き Roofline

- RX 7800 XT: 16 GiB GDDR6、256-bit × 19.5 Gbps = 624 GB/s (十進)、64 MiB MALL、60 CU、Wave32、定格。公称 FP32 37.3 TFLOPS、FP16 74.6 TFLOPS、INT8 74.6 TOPS、INT4 149 TOPS を演算方式別の参考ピークとして扱う。実カーネルで到達できる実効値・命令対応は ISA と計測で確認する。出典: [AMD RX 7800 XT 製品仕様](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html)。
- DDR5-5600 dual-channel 理論帯域: 5.6 GT/s × 8 B × 2 = 89.6 GB/s。PCIe 4.0 x16 の符号化後理論片方向: 16 GT/s × 128/130 × 16 / 8 = 31.51 GB/s (実効はプロトコル等で低下、リンク幅・速度を実機確認)。SSD の実効上限は機種・I/O サイズ・QD・温度次第のため未確定。
- 40層 × 256 routed experts × 3 × 2048 × 512 = 約32.212B routed parameters、8/256選択で約1.007B/token。共有 expert、HC、Attention、LM head、PLE 等を別に扱う。全体平均 bpw を活性重みにそのまま適用しない。
- 通常 decode の仮定: HC 0.68 GB、LM head 0.42 GB、routed 0.36–0.38 GB、その他0.90–1.50 GB/token。合計2.36–2.98 GB/token。前二者は旧プロファイルの round 値から仮定したもので、single-token DRAM counter の実測ではない。100%帯域で約209–264 tok/s、代表2.67 GBでは234 tok/s。80%帯域で約168–212 tok/s。260 tok/s は624/260=2.400 GB/token 以下、実効550–600 GB/sなら2.115–2.308 GB/token以下が必要 (追加時間ゼロの場合)。旧推定370 tok/s (3B×4.5bit) は追加テンソル等を省いた参考値。正確な物理限界ではない。
- Prefill の仮定: 活性3B × 2 FLOP = 6 GFLOP/token の行列仕事だけなら FP16 74.6 TFLOPS / 6 GFLOP = 12,433 tok/s。50/70/80/90%で6,217/8,703/9,947/11,190 tok/s。全て同じ演算数の INT4 に写せるという非現実的な上限仮定では149 TOPS / 6 GOP = 24,833 tok/s (INT8なら12,433)。これは実モデル全体の性能上限の証明ではない。GDN、QSA、HC、dequant、routing、cache misses、PLE、転送、同期を含め、実際の操作数と校正値で更新する。INT4経路の性能可能性も追求するが品質維持が条件。
- 複数資源の roofline: time >= max(DRAM bytes / calibrated DRAM rate, ops / calibrated compute rate, PCIe bytes / calibrated PCIe rate, ...)。逐次依存する非重複部分は加算。ピーク値・重みファイルサイズ・カーネル時間の総和を実測 critical path と混同しない。

### 3.2 投機 decode の理論モデル

幅 w は検証対象行数（必ず確定する1行を含む）。条件付き採択率 p が各段一定と仮定すると平均確定数 A = sum(p^i, i=0..w-1)。実際には各段の条件付き確率を計測し積で評価する。共通重み2.3 GB、routed0.37 GB/token、均等かつ独立な8/256 expert選択と理想的な重み共有を仮定: B(w)=2.3+0.37×32×(1-(31/32)^w) GB。T=1000×B/(624×帯域利用率)+追加ms。速度=1000×A/T。追加時間にはドラフト、状態更新、演算、転送、同期の非重複費用を入れる。実際の route 相関・キャッシュ・再読出し・拒否・演算増加により変動する。

| w | B (GB/round, 概算) | 理想 T (ms) | 全採択・帯域100%・追加ゼロ時 tok/s |
|---:|---:|---:|---:|
| 1 | 2.67 | 4.28 | 234 |
| 2 | 3.03 | 4.85 | 412 |
| 4 | 3.71 | 5.95 | 672 |
| 8 | 4.96 | 7.94 | 1,007 |
| 16 | 7.02 | 11.24 | 1,423 |

w=8、p=0.90、帯域80%、追加2.5msでA=5.695、T≈12.43ms、約458 tok/s。1,000 tok/sには T(ms) <= A が必要。w=8 の全採択・100%帯域の場合でも追加時間予算は約0.06 msに過ぎないため、単なるMTP調整ではなく共通/route重み読出し削減、より長い候補列、並列/block drafting、効率的な検証・commit・rollbackなど構造改革が必要。w=16の1,422は更に強い仮定の試算であり、現行実装やモデルが対応できることを意味しない。

### 3.3 全コンテキスト長の第一目標 (tok/s)

各行は同時に追求する目標で、順番に達成する段階ではない。Prefill は各長さの全新規入力の平均。Decode は当該履歴長での単一要求の持続速度、出力用の枠を確保する (1M の行は上限直前までの入力)。同一品質、同一 sampling、JA/code/reasoningを独立に測定。これらの長文値は roofline から厳密に導いたものではなく、長文の劣化を抑える未実証の設計目標。

| Context | Prefill | 通常 decode | 投機 decode | 全入力 prefill 理想所要秒 (概算) |
|---:|---:|---:|---:|---:|
| 8,192 | 12,000 | 260 | 1,000 | 0.68 |
| 32,768 | 11,000 | 250 | 950 | 2.98 |
| 65,536 | 10,000 | 240 | 900 | 6.55 |
| 131,072 | 9,000 | 230 | 800 | 14.56 |
| 262,144 | 8,000 | 210 | 700 | 32.77 |
| 524,288 | 7,000 | 180 | 550 | 74.90 |
| 1,048,576 | 6,000 | 150 | 400 | 174.76 |

1M は Qwen4 のネイティブ対応上限として扱い、使用 GGUF の metadata、position/indexer実装、長文評価で検証する。2M 以上は容量試算のみであり、モデルの品質を保証しない。1Mに到達しても上限を入力だけで使い切って生成できると誤認しない。1K新規入力に12,000 tok/sが成立すれば0.085sだが短い入力では固定費用・TTFTを別計測する。

### 3.4 容量上限とメモリ効率の第一目標

40層中30 GDN、10 QSA。メインKVを10層分、INT8=1,056 B/cell/layer、K8V4=816、Q4_64=544 として計算 ([Swift KV資料](https://github.com/pengin0503/strata-RX7800XT/blob/fc902d6b50ee1da7f896dda8b787819f1fbd66c3/docs/research/SWIFT_KV_HOT_WINDOW.md)、[移植設計](https://github.com/pengin0503/strata-RX7800XT/blob/ba6b03a057274f3520138962ca73ff81ccd87398/docs/research/STRATA_SWIFT_Q4LITE_CROSS_PORT_DESIGN_2026_12_13.md))。MTP/GDN/indexer/allocator/padding/VRAM cache は別枠。Q4_64全面適用は容量比較の仮定であり、現行の cold prompt 実装と同一ではない。

| Context | INT8 | K8V4 | Q4_64 |
|---:|---:|---:|---:|
| 8K | 82.5 MiB | 63.75 MiB | 42.5 MiB |
| 32K | 330 MiB | 255 MiB | 170 MiB |
| 64K | 660 MiB | 510 MiB | 340 MiB |
| 128K | 1.289 GiB | 0.996 GiB | 0.664 GiB |
| 256K | 2.578 GiB | 1.992 GiB | 1.328 GiB |
| 512K | 5.156 GiB | 3.984 GiB | 2.656 GiB |
| 1M | 10.313 GiB | 7.969 GiB | 5.313 GiB |
| 2M (容量のみ) | 20.625 GiB | 15.938 GiB | 10.625 GiB |

容量上限は available_KV_bytes / (10 × bytes_per_cell_per_layer) で求める。例えばメインKV専用に8 GiB確保できれば INT8約813,440、K8V4約1,052,688、Q4_64約1,579,032 cells (概算)。これは総RAMをKVとして使える意味ではない。旧mix-sの1M容量で119.84 tok/sは歴史的記録であり、1M全入力やSwiftの実測ではない。

| 指標 | 第一目標 |
|---|---:|
| VRAM cap | headless 15.50 GiB / display 15.00 GiB (既存安全枠) |
| 推論プロセスのhost RAM (32K / 128K / 1M) | ≤12 / 15 / 24 GiB、重複計上しない |
| Expert VRAM常駐率 | 100% (重みと実アクセスの両方を計測) |
| 長時間の実効GDDR6帯域 (帯域律速経路) | 550–600 GB/s (88–96%)、公称624へ接近 |
| GPU critical path の回避可能な待機割合 | ≤5% |
| CPU露出待ち、PLE露出待ち | 各≤0.01 ms/round |
| 不要なGPU→CPU同期 | 0回 |
| 意図しないSSD spill・swap | 0 B |
| 定常推論に伴う不要なSSD書き込み | 0 B |

14.47 GiBのSwift本体とMTP、KV、workspaceを同時に収容する難しさは実際の allocation lifetime と placement で確認。RAMはOS分の余白を確保、VRAM capを勝手に緩和しない。メモリ削減や無意味な転送の消去を優先し、ストレージ容量の強制上限だけで解決しない。

### 3.5 PLE・品質・安定性の第一目標

既存の PLE Q8_0 Direct I/O の報告97,000 rows/s。16 rows/token が毎回独立物理読出しなら6,062.5 tok/s。12,000 tok/sには192,000 logical rows/sが必要。200,000–400,000 logical rows/s (12,500–25,000 tok/s相当) を目標とし、上限側を追う。Q8_0 16×136=2176 B/token の生データ量なら12,000 tok/sで26.112 MB/s、ただし4 KiBランダムページを毎行読めば192,000 IOPS、786.432 MB/s。キャッシュ、同一ページ共有、先読みで物理I/Oを削減し、logical rows/s と physical IOPS、bytes/s、p95/p99 を区別する。SSDモデル不明につき物理IOPS上限を捏造しない。頻繁なPLEはRAM、低頻度はSSDで意図的非同期読出し、Q8以上の品質、BF16も帯域・容量・品質を比較する。

品質は速度のために緩めない。厳密な変更では既存意味論/状態 parity (ビット一致を目指す)、KLD ≤0.006、needle 3/3は既存最低ゲート、1Mで複数位置・複数needle・推論・日本語・コード・数学・agentの held-out 品質を検証する。投機では正確な target distribution/greedy output、採択・棄却・rollbackを保持。長文生成 (2K/8K/32K/128K output、容量内) も速度の時系列を記録。24時間以上の安定運用、メモリリーク0、OOMによる異常停止0、意図しないspill/swap0、熱/電力も測定。測定不足や単独kernelの勝ちを全体の達成として報告しない。

### 3.6 品質向上も第一目標 — 速度との共同最適化 (所有者の決定)

品質を維持するだけでは不十分。速度、メモリ効率、モデルの実用的な知能を同時に最大化する。最終性能目標は一切引き下げず、現行 Swift と比べて推論品質を改善することも第一目標に含める。低い段階目標を設けない。モデルのサイズや学習資源に依存する品質上限は現時点で算出できないため、根拠のない AA/SWE-bench スコアや正答率の目標を捏造しない。実測で基準を確定し、品質の改善可能性を継続して探索する。

**区別すべき3種類の品質:**
- 実行忠実度: 同じ重み・量子化・サンプリングで、エンジンが意図したモデルを正しく実行すること。厳密経路の parity、KV/GDN/PLE/LoRA/ルータの状態整合性、現行 KLD ≤0.006 等を維持・改善。
- 量子化・状態表現の忠実度: 同一の未量子化または高精度 source を参照し、量子化/低精度KV/PLE/HC 等の情報損失を回復する。参照モデルへの KLD、perplexity、top-k一致等を改善する。ただし分布一致だけを知能向上と呼ばない。
- 実用知能: 現行 Swift を固定基準に、実タスクの正答率・成功率・信頼性を向上させる。高精度 source の品質を参照しつつ、学習・補正・モデル改善によりそれを上回る可能性も探索する。高精度 source は知能の絶対上限ではない。

| 領域 | 改善対象・候補（効果は未実測） | 評価 |
|---|---|---|
| 精度回復 | tensor/layer/expert 感度に基づく混合精度、誤差補正、再量子化、量子化認識蒸留 | 同一VRAM予算で高精度sourceへのKL・タスク正答率 |
| PLE | Q8→BF16、感度・頻度・再利用性を考慮した配置、誤差の少ない圧縮 | 日英知識・多言語・長文・速度・RAM/SSD I/O |
| 数値計算 | 累積誤差、正規化、GDN状態、attention/indexer、KV・HC・router の精度配分 | 長い生成での誤差推移、参照出力、実タスク |
| LoRA/蒸留 | target品質回復LoRA、既存Multi/Super-LoRAの干渉評価・統合、教師蒸留、同サイズでの能力改善 | held-out 対照、アダプタ個別/統合/除去、過学習・退行 |
| 推論品質 | sampler、思考制御、文脈利用、ツール呼び出し・出力検証の改善 | 同じトークン・時間・メモリ予算で成功率、失敗率、解決時間 |
| 長文 | 1Mで情報保持・複数箇所の関係推論・長いコード編集、GDN/KVの劣化抑制 | 複数位置/距離の検索、分散情報統合、生成末尾の品質 |
| 投機 | 正確な target verification とドラフト予測精度改善 | target分布維持、採択数・確定速度。ドラフト改善単体をtarget知能向上と数えない |

評価は日本語/英語、数学・論理、コード生成/修正（実行テスト）、エージェントタスク（成功率・不必要な操作・自律性）、長文検索と複数情報の統合、指示遵守、根拠のない断定、出力形式など。利用可能な公開評価と実用途の held-out を併用し、汚染/リーク・採点偏りを点検する。基準・候補のモデル/量子化/LoRA hash、プロンプト、seed、sampling、reasoning budget、実効計算量・時間・RAM/VRAMを記録。複数seedと paired 結果、標本数・ばらつき/信頼区間、分野別の退行を示す。総合点だけで特定能力の劣化を隠さない。AA等の外部スコアは同一評価条件が用意できた場合のみ比較する。

実行等価変更と意図的なモデル品質変更は別実験。既存 runtime の KLD/needle/安定性/zero-spill ゲートは変更しない。新しい target weights/LoRA/蒸留/sampling の場合、旧targetとlogitsが変わること自体は改善の否定にも証明にもならない。各targetの参照実行に対し既存忠実度ゲートを満たし、旧targetとの差は独立の品質評価として扱う。量子化では同じ source への忠実度も比較する。投機では選択した target の意味論を保持する。ゲートを通す目的で参照や評価条件をすり替えない。

品質改善は速度が向上しなくても、同等の速度・資源予算と安定性で再現可能なら採用候補になる。逆に速度向上だけで品質低下を正当化しない。品質向上に追加コストが伴う候補は Pareto 曲線（品質、tok/s、TTFT、time-to-correct-solution、RAM/VRAM、電力/SSD I/O）で報告し、自動的に既定化・第一目標を下げない。より良い設計で両者の同時達成を追求する。ハードウェアの制約で実現できないことは明示するが、低い代替目標を作らない。

## 4. 刷新する設計（優先順は暫定、最新測定で更新）

| 優先 | 領域 | 再設計 |
|---|---|---|
| S | HC | Up/Down と後続演算をまとめ、重み・activation の再読出しを削減。Wave32 向けレイアウトと重み保持。選択的 Q8/Q6 は品質検証付きの別実験。 |
| S | MMVQ | 演算を独立した小 GEMV の集合として扱う設計を見直す。複数射影で activation 量子化と読出しを共有し、結果の直接消費、不要な中間バッファと launch の削減を狙う。 |
| S | 投機 decode | 採択長/round と検証時間を同時最適化。既存 MTP 蒸留・語彙改善、動的深度、適応的候補検証、採択済み中間値再利用を検証。ターゲット分布・サンプリング意味論を維持。 |
| A | GPU 実行基盤 | verify→commit→draft のデバイス常駐実行を探る。依存 DAG、graph、バッファ寿命を一体で扱い、ホスト往復と redundant work を消す。常駐 kernel は占有率や同期安全性込みで比較。 |
| A | メモリ基盤 | VRAM/RAM/PLE placement と workspace を統一した予算で決める。転送を隠すだけでなく削減し、expert hit/miss の露出時間を測定。prefill scratch と decode の常駐重みの競合を解消。 |
| A | 長文 | QSA 選択→attention→出力、GDN の rollback/commit、KV cache の hot/cold placement を統合的に検討。32K/128K/256K で token 当たりの仕事量を追跡。 |
| B | 個別 kernel | VGPR/LDS/spill/occupancy と実効帯域を計測し、上記の構造改革後に残る支配コストを詰める。 |

API/tokenizer/startup/prefill の改善には独立した価値があるが、定常 decode の第一目標の達成として計上しない。既存の実装済み候補、棄却記録、PR の未計測変更を調査して重複を避ける。特定の量子化専用のリライトを共通化と誤称しない。別形式へは operation/shape/layout/capability による dispatch と検証済み fallback を使う。

## 5. 実行と受入

1. 最新 HEAD の同一 Swift artifact、PLE/MTP、語彙、サンプラー、文脈、power、実メモリ配置を固定し、JA/code/32K の paired baseline を採取する。通常 decode と MTP/suffix を分離する（native IQ の spec1 制約を尊重）。
2. 既存 rocprofv3 と [Swift measured campaign](https://github.com/pengin0503/strata-RX7800XT/blob/638da44739cf5fe0b6c636945015b30bb0e1aef6/docs/research/SWIFT_MEASURED_CAMPAIGN_2026_12_14.md) を利用。実際に通る dispatch、critical path、DRAM bytes、PCIe bytes、expert miss、GPU/CPU 待ち、確定数、採択深度、draft/verify/commit 時間、peak VRAM/RAM を記録。帯域・演算は実測校正率との比較を優先する。
3. 最大の露出コストを消す設計案を実装する。既存コードの削除・置換も可。小さな修正の羅列に戻らない。同種の退行やレビュー指摘が反復するなら設計・所有権・不変条件そのものを見直す。
4. [実験プロトコル](../ARCHITECTURE_EXPERIMENT_PROTOCOL.md) に従い、同一条件で原則3回以上交互 A/B、median/range、KLD <= 0.006、needle 3/3、安定性、意図しない spill/swap 0 を確認。厳密変更は parity、量子化など品質変更は追加の held-out 品質評価、投機変更は確定出力/分布と rollback を検証。意図的 PLE I/O と spill を分離する。
5. 優位性が確認できた設計を統合し、不要になった旧実装を撤去する。測定台帳と NEXT_ACTION を更新し、残る critical path を再計測する。性能向上が止まった時は原因と制約を示し、目標値を達成済みとして扱わない。

関連: [次期ロードマップ](https://github.com/pengin0503/strata-RX7800XT/blob/670bc951904955d4fa722acc853513f170d437fb/docs/research/SWIFT_NEXT_OPTIMIZATION_ROADMAP_2026_12_13.md)、[Astra 137案レビュー](https://github.com/pengin0503/strata-RX7800XT/blob/91752e665b424aa60a2de54eb24e391f07e4d120/docs/research/SWIFT_ASTRA_137_CANDIDATE_REVIEW_2026_12_14.md)。本資料はこれらの追加候補集ではなく、局所最適化から構造改革へ移行するための優先順位と判定原則を定める。

2026-12-15 更新（品質向上の共同第一目標を含む）は文書のみ。新規 GPU 測定、コード実装、性能向上の実証は行っていない。旧ファイル名は既存リンク保全のため保持した。本文の第一目標が優先される。


実装と検証結果は[測定台帳のハードウェア未計測欄](../RX7800XT_MEASURED_LEDGER.md#2026-12-15-architecture-implementations--hardware-free-evidence-only)を参照。この仕様の数値・品質ゲート・第一目標は変更しない。実機未計測の候補は既定化しない。
