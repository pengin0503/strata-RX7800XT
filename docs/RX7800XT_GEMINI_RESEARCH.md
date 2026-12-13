# Gemini Deep Research レポート — Strata × RX 7800 XT / Windows 11 最適化マップ

- **出典**: Gemini Deep Research（pen が 2026-12-02 に取得）。原文 PDF は `docs/research/Strata_Windows_11_AMD.pdf`
- **位置づけ**: このフォーク（`rx7800xt-opt`）の今後の実装候補バックログ。agy 実装ランの入力として保存したもので、**まだ何も実装していない**
- **注意**: レポート内の数値・主張には未検証のものが含まれる。実装に着手する前に、必ず一次情報（該当 issue・PR・コード）で裏取りすること。カーネル変更は出力パリティ検証（`--selfcheck` と同一プロンプトの一致確認）を必須とする。特に 0.1.71 CUDA の IQ3_S プリフィル移植は Issue #7616（GSQ-RCO IQ3_S の文字化け）の教訓どおり、ロジックの模倣だけで済ませないこと
- **現在のフォークとの関係（2026-12-02 時点）**:
  - Stage 1〜3 は実装済み（fused SWA prefill / IQ3_S LDS LUT / FP8 KV / Prefill MoE LDS / Split-KV 等）。KV は fp8 で運用し selfcheck 通過・実測済みなので、レポートの INT8 KV 案は「fp8 の代替候補」として扱い、現行を壊してまで入れ替えない
  - Issue #6748（zero-copy mmap）・#7561（VRAM 予約ノブ）・#7578（iGPU ガード）は採用済み。#7620 は設計メモ済み
  - レポートの「RAM ハイブリッド／オフロード系は切り捨て」は、#6748 の opt-in mmap やプロンプト状態のホスト RAM 保持（#7620/#7621 系）と部分的に競合する。採用時に個別判断すること
  - gfx1101 専用 hipBLASLt 表の生成は別ブリーフで準備済み（PC 側で `terminal/tools/hip/build_windows.bat` を使う作業）
- **優先度の目安**: 末尾の「実装優先度と期待効果の総合マトリクス」（Phase 1〜3）に従う。Persistent Megakernel と INT4 WMMA は高難度・高リスクなので最後尾

---

以下、レポート全文（PDF からのテキスト抽出）。

---

StrataにおけるNVIDIA専用機能のAMD移植
マップとRX 7800 XT・Inkling 2 Mini特化の
新規最適化技術
2026年11月末〜12月初頭時点のStrata（アプリ・Terminal 0.2.23〜0.2.24、Inklingエンジン 0.1.70
〜0.1.71）において、NVIDIA（CUDA）向けには実装済みである一方、AMD（HIP）特にRDNA 3（
gfx1101 / RX 7800 XT）かつWindows 11環境では未実装・未整備となっている主要機能は大きく11
領域に分かれます。具体的には、NVIDIA限定で配信された strata-inkling 0.1.71 の高速化群（
IQ3_S プリフィル大幅高速化、アトミックレス決定的MoEリダクション、自動コンテキスト一部RAMオ
フロード）、CUDA仮想メモリ（VMM）によるゼロコピー動的KV拡張（#6770）、デフォルトFP8 KV
キャッシュおよびハードウェアFP8デコード（HIP側は gfx12 限定）、COMPACT /
COMPACT_HYBRID および --fast-kernels（HIP側はRadeon AI PRO R9700 / gfx1201 限定）、
Windows環境で安定稼働するグラフキャプチャ（hipGraph）、ピン留めエキスパートキャッシュ（
#7100）、そして gfx1101 用のデフォルト最適化プロファイル（arch_default_env と専用 hipBLASLt
チューニングテーブル）などが該当します。
さらに、最適化対象の Inkling 2 Mini（総26.4B / 活性3.4B、中間12層を3回ループする論理48層構
造）と、Windows 11 + Ryzen 7 9700X（Zen 5 / AVX-512対応）+ DDR5-32GB + Radeon RX
7800 XT（gfx1101 / 16 GB GDDR6 / 64 MB Infinity Cache） という固定構成には、上流の汎用実
装では拾いきれていない独自最適化の余地が大きく残されています。StrataのIssue #6442 におけ
る初期検証報告では、Inkling 2 Miniのデコードはメモリ帯域ではなく1トークンあたり約1,200回に及
ぶカーネル起動オーバーヘッドに律速される点が指摘されており、Windows 11のWDDM環境下に
おける hipGraph のクラッシュ問題 と相まって、60 CU固定のPersistent Megakernel（持続型メガ
カーネル）やオペレータ融合の実装効果が極めて高くなります。
本レポートでは、まずターゲット環境のハードウェア特性と16 GB VRAM収支を定量整理した上で、
パート1で「NVIDIA実装済み・AMD（gfx1101 / Windows 11）未実装の11領域」を移植指針付きで網
羅し、パート2で「Windows 11限定・Linuxツール完全非依存で新規実装できる17の独自最適化技
術」をレイヤー別に提示します。なお、上流Strata 0.2.24 のリリースノートやパフォーマンス文書で
も、Windows向けHIPパッケージは実モデルでの事前稼働検証が完了していない旨が明記されてい
るため、Windows固有のWDDM制約・TheRockホイール・AMD Radeon GPU Profiler（RGP）を前
提とした実戦的な開発・検証フローもあわせて整理しています。

ターゲット環境のボトルネック整理：Inkling 2 Mini ×
Windows 11 × RX 7800 XT / 9700X
実装優先度を正確に見極めるには、モデル構造と固定ハードウェア制約の交点を把握しておく必要
があります。Thinking Machines Labが2026年11月21日に公開したInkling 2 Miniは、24層（幅
hidden_size = 2304）を6層×4ブロックに分割し、中央の2ブロック（0始まりで層6〜17、1始まりで層7
〜18）を共有重みで3回反復実行することで論理48層相当の計算を行うLooped MoE Transformer
です。各層は128エキスパート中トップ8活性（共有エキスパートなし、moe_intermediate_size =
1152、ループ込みの実効活性パラメータは5.4B）で、公式チェックポイントは層0〜19が4-bitの
NVFP4、層20〜23が8-bitのMXFP8、その他パラメータがBF16で構成されます。アテンションは
num_attention_heads = 24、num_key_value_heads = 8（3:1 GQA）、head_dim = 128 であり、
StrataのIssue #6442 での構造整理によれば20層のスライディングウィンドウ注意（ウィンドウ長

1,024）と4層のグローバル全注意に加え、ロジットソフトキャップおよび過去ブロック出力を学習ゲー
トで合成するAttention Residualsを備えます。
構成要素                      主要仕様・特性                      最適化上の決定的な制約・強み
GPU（RX 7800 XT / gfx1101） 60 CU（3,840 SP）、16 GB        Wave32 / Wave64両対応。技術
                          GDDR6（256-bit / 624 GB/s）、 リファレンス（zolotukhin.ai）によ
                          64 MB Infinity Cache、4 MB L2 れば、INT4 WMMA（1,024
                          、128 KB LDS/WGP（64 KB/CU ops/clk/CU、理論値約130.5〜
                          ）                            149.3 TOPS）が
                                                       FP16/BF16/INT8（512
                                                       ops/clk/CU、約65.3〜74.7
                                                       TFLOPS）の2倍。ハードウェア
                                                       FP8は非搭載（HIPのHW FP8デ
                                                       コードは gfx12 限定）。
CPU（Ryzen 7 9700X）        Zen 5世代、AVX-512対応            24 GB未満のGPU環境でCPUオ
                                                       フロードされるVisionエンコーダ
                                                       や、SQ-20 v2等のハイブリッド実
                                                       行時に発生するコールドエキス
                                                       パート演算をAVX-512で高速化
                                                       可能。
メモリ（DDR5-32GB）            システムRAM 32 GB                Windows 11のOS常駐分を除く
                                                       と実効空き容量に余裕が少なく、
                                                       SQ-20 v2（19.37 GB）の全エキ
                                                       スパートをRAM複製しつつOS稼
                                                       働させる運用は極めてタイト。
OS（Windows 11 / WDDM）     WDDMによるプロセス単位                バジェット超過時は共有システム
                          VRAMバジェット管理、Linuxツー RAMへサイレントページングが
                          ル使用不可                        発生し速度が崩壊。hipGraph は
                                                       Windowsドライバでクラッシュ報
                                                       告あり。計測はRGP/RDPを使
                                                       用。
モデル（Inkling 2 Mini）       総26.4B / 活性3.4B（ループ込 初期検証報告ではデコード時約
                          5.4B）、論理48層、128E Top-8、 1,200カーネル起動/tokenの起
                          DFlash 2（0.55 GB）、Vision v2（ 動律速。ループ3パスそれぞれ
                          0.64 GB）                     が独立KVキャッシュを持つため
                                                       長文脈時にVRAMを強く圧迫。
ここで、Strata 0.2.23 以降で提供されている5種類のInkling 2 Miniビルドと、RX 7800 XTの16 GB
VRAM上限との収支関係を整理します。
上図のモデル容量に加え、Inkling 2 MiniのKVキャッシュ消費量を構造仕様から算術的に見積もっ
ておく必要があります。num_key_value_heads = 8、head_dim = 128 より、1論理層・1トークンあた
りのKとVの合計要素数は 8 × 128 × 2 = 2,048 要素です。したがってFP16（2バイト）では1論理層あ
たり 4 KiB/token、8-bit（FP8またはINT8、1バイト）では 2 KiB/token となります。ここで、4つのグ
ローバル注意層が6層ブロックごとに均等配置され（外層ブロックに2層＋3回ループする中央ブロッ
クに2層×3＝計8論理グローバル層）、残り40論理層がウィンドウ長1,024のスライディングウィンドウ
（SWA）として固定リングバッファ化されたと仮定した場合の理論試算を以下に示します（なお、厳密
なグローバル層のインデックス配置は実チェックポイントの config.json における layer_types 定義
に依存するため、実装着手前に実ファイルでの確認が必須です）。

KV保持方式（理論 SWA固定バッファ（ グローバル層増加 32K文脈時の合計 128K文脈時の合
試算）            40論理層×1,024） 分（8論理層仮定）                   計
FP16＋SWAリング 約160 MiB        32 KiB/token  約1.16 GiB     約4.16 GiB
バッファ
8-bit＋SWAリング 約80 MiB        16 KiB/token  約0.58 GiB     約2.08 GiB
バッファ
FP16・全48論理層 ―（全層伸長）         192 KiB/token 6.00 GiB      24.00 GiB
フル保持（非リン
グ）
この試算から、SQ-15（14.35 GB）に DFlash 2（0.55 GB）を加えた 14.90 GB 構成では、16 GB物
理VRAMからWindows 11のWDDM予約分を差し引いたわずかな残余枠の中でKVキャッシュとスク
ラッチ領域を賄わなければならないことが分かります。一方で GSQ-RCO IQ3_S（11.43 GB）や
SQ-10（10.47 GB）なら3〜4 GB超の余裕が生まれ、KVの8-bit化とSWAリングバッファ化を組み合
わせれば単体GPU上での128K級コンテキスト運用も現実的になります。

パート1：StrataでNVIDIA向けに実装済みだがAMD（特にRX
7800 XT / Windows 11）で未実装・未整備の機能一覧
Strata 0.2.23〜0.2.24 のリリースノートおよび開発履歴を精査すると、NVIDIAとの機能差は単純な「
CUDA対HIP」の二項対立ではなく、(A) 全AMD未実装（CUDA専有）、(B) AMDではRDNA 4（
gfx1201 / Radeon AI PRO R9700）限定でRDNA 3（gfx1101）未対応、(C) Linux HIP前提で
Windows 11 WDDMでは未検証・不安定・未実装 の3層構造になっていることが分かります。まず
全体の機能パリティと、gfx1101 固有のチューニングだけでもどれだけ性能が伸びるかを示す既存
実測データを俯瞰します。
以下、上図にまとめたギャップを構成する11の領域について、NVIDIA側の実装内容、AMD（
gfx1101 / Windows 11）側の現状、および自力移植時の具体方針を詳述します。

1. strata-inkling 0.1.71 のNVIDIA限定エンジン最適化群（全AMD未実装）
2026年11月28日に配信された strata-inkling 0.1.71 はNVIDIAエンジン専用のアップデートであり、
AMD・Intel・Macは 0.1.70 に据え置かれました。この差分にはInkling 2 Miniの性能と品質に直結す
る4つの重要機能が含まれています。
第一に、GSQ-RCO IQ3_S 専用プリフィルカーネルの大幅高速化です。リリースノート上の4Kプロン
プト計測値では、RTX 4090で 1,360 → 3,721 tok/s（約2.7倍）、DGX Sparkで 753 → 1,450 tok/s
（約1.9倍）、RTX A6000で 315 → 1,887 tok/s（約6.0倍）、Olares Oneで 1,088 → 2,395 tok/s（約
2.2倍）に達しています。16 GB VRAMのRX 7800 XTにとって IQ3_S（11.43 GB）は全常駐と長文脈
を両立しやすい最有力ビルドの一つであり、CUDA側の IQ3_S プリフィルカーネルをHIP（gfx1101）
へ移植するリターンは極めて大きいです。
第二に、アトミック演算を使わない決定的（Deterministic）高速プリフィルMoEリダクションです。コ
ミット inkling2(cuda): the fast prefill reduces the MoE output without atomi... により、長文ドキュメ
ントで再起動後も完全一致する出力（RTX 5090で17/17文書、DGX Sparkで16/16文書が3回の再
起動で一致）を、5090で3.5〜5.4%のプリフィル速度低下（Sparkでは低下なし）のみで実現していま
す（旧アトミック高速経路は STRATA_INK_5090_PF_ATOMIC=1 で切替可能）。RDNA 3でもグ
ローバルFP32アトミック加算の競合は非決定性とスループット低下の双方を招くため、トークン順の
決定論的2段リダクション（またはLDS内整列リダクション）へ置き換える移植は品質と速度の両面で
有効です。

第三に、シングルユーザ高速化（RTX 5090で短文1.11倍・長文1.21倍）およびマルチリクエスト待機
短縮です。第四に、モデル全常駐を維持するための自動コンテキスト一部RAMオフロード（NVIDIA
側では24 GBカード向けに実装）があります。これはまさに16 GB VRAMのRX 7800 XTで SQ-15（
14.35 GB）をVRAMから追い出さずに長文脈を維持するための機構そのものであり、16 GB閾値へ
拡張してHIP側へ移植すべき機能です。

2. CUDA仮想メモリ（VMM）によるゼロコピー動的KVキャッシュ拡張（#6770）
Strata 0.2.24 の #6770 では、NVIDIA環境において単一リクエストのKVキャッシュをCUDA Virtual
Memory Management（cuMemCreate / cuMemMap）でメモリコピーなしに段階的拡張し、ドラフター
読み込み後の残余VRAMに応じてコンテキスト上限を自動決定する仕組みが導入されました（
--kv-prealloc で起動時一括マップも可能）。Windows上のRTX 5070（SQ-10、--kv fp8 --kv-offload
off、32,700トークン入力）での検証では、コピーなしで 8,192 → 40,960 トークンへキャッシュが拡張
されています。
一方、AMD HIP側では旧来のエラスティックKV経路向けにROCm 6+用の
hipMemAddressReserve / hipMemCreate（STRATA_HIP_VMM）コードこそ存在するものの、ドキュ
メント上でもWindowsエンジンおよびAMDカードでの動作は未検証と明記されており、一部環境で
はHIP VMMでページフォルトが多発する報告（Issue #3358）もあります。したがって、まずWindows
11 WDDMのHIPランタイム上で hipMemAddressReserve 系の単体プローブを実行し、正常稼働す
れば #6770 の動的KV拡張を移植、WDDM制約で非対応または低速であれば後述するブロック
テーブル型（チャンク単位のページドKV）によるゼロコピー動的確保を独自実装するのが堅実です。

3. デフォルトFP8 KVキャッシュ（--kv auto）とハードウェアFP8デコード（#7111
は gfx12 限定）
0.2.24 でNVIDIAカードはInkling 2 MiniのKVキャッシュがデフォルト FP8（--kv auto）となり、キャッ
シュ占有量を半減させた上でRTX 5070 12 GB（SQ-20 v2、Windows）の4K文書デコードを 37.5 →
46.3 tok/s、コードを 50.5 → 60.5 tok/s へ引き上げました。FP8ハードウェアを持たないRTX A6000
でも速度低下は0.9〜2.3%に抑えられています。
対照的にAMDはデフォルト FP16 のまま（16同時リクエスト以上で初めてFP8へ自動切替）であり、
さらに 0.2.24 でマージされた #7111（HIPハードウェアFP8 KVデコード）は gfx12（RDNA 4）専用 で
す。RDNA 3（gfx1101）にはFP8演算器がないため 、gfx1101 向けに軽量なビット演算FP8逆量子化
カーネルを実装するか、あるいはハードウェア親和性の高い整数ベース（グループ64アフィンINT8）
KVデコードカーネルを実装して --kv auto の標準挙動を書き換える必要があります。

4. COMPACT / COMPACT_HYBRID 経路とFast Mode（--fast-kernels）の
gfx1101 展開
NVIDIA側（特にRTX 50系 / sm_120）には、COMPACT および全常駐KV保持を行う
COMPACT_HYBRID（#7499）、Fast Mode（
STRATA_INK_SM120、ビット互換維持の
STRATA_INK_SM120_EXACT=1、グローバル注意出力
のFP32加算 #7368）が実装されており、16 GB RTX 50カードでのSQ-15コンテキスト確保（S_K エ
キスパートとの組み合わせ課題を含む）も活発に改善されています。
AMD側にも 0.2.24 でオプトインの --fast-kernels（STRATA_INK_FAST_KERNELS=1、テスト5プロ
ンプトでデコード+23〜55%・最大170.0 tok/s、文書プリフィル4,383 tok/s、ただし出力文言はわずか
に変化）やマルチスロットデコード行最適化（inkling2(hip): R9700 multi-slot decode rows）が導入さ

れましたが、対象は Radeon AI PRO R9700（gfx1201） に限定されています。docs/AMD_HIP.md
によれば、gfx1201 と gfx1100 系は基本カーネル構成（Wave32、64 KiB LDS/ワークグループ、
signed dot4命令、100 MHzウォールクロック）を多く共有しているため、R9700向け --fast-kernels
のWMMAレジスタ配置差分（後述のRDNA 3特有のレーン複製規則 ）を吸収するだけで、gfx1101
でも高い移植効果が期待できます。あわせて COMPACT_HYBRID のメモリレイアウト思想をHIPへ
移植すれば、RX 7800 XTでの SQ-15 全常駐余力を底上げできます。

5. Windows 11におけるグラフキャプチャ（cudaGraph 相当の hipGraph）と
パイプライン検証
NVIDIA版Strataはデコード・検証ウィンドウのカーネル起動コストを削減するため、cudaGraph を広
範に活用しています。8トークン単位の検証ウィンドウごとのグラフ化、各ウィンドウ直後に走る保存・
コミットグラフ（exec_bm_ / commit_bm_、src/core/verify.cpp）、さらにパイプライン化投機実行（
STRATA_PIPED_MTP、PR #4121）における3種のグラフ実行体キャプチャ が組み込まれていま
す。
ところがWindows 11のAMD環境では、Strataやllama.cppを一切含まないわずか40行の最小HIPプ
ログラムでも hipGraph がドライバレベル（Windows 11 26300、ドライバ 32.0 系）でクラッシュする現
象（Issue #1898）が報告されています。また他のAMD HIP推論エンジン（hipfire）でも、CPUフォール
バックやパスバックを含む経路では hipGraph が無効化される制約が確認されています。Inkling 2
Miniの約1,200カーネル起動/token を抑え込むには、最新のWindows TheRock / Adrenalinドライ
バ上で hipGraph のクラッシュ解消有無を再検証しつつ、パート2で詳述する Persistent
Megakernel によってグラフAPIそのものに依存せず起動回数を抜本削減する設計が本命になりま
す。

6. オプトイン・ピン留めエキスパートキャッシュ（#7100）とホストKVピン留め制
御
0.2.24 の #7100 でCUDA向けにオプトインのピン留め（Pinned）エキスパートキャッシュが追加され
ました。またホスト側KVコピーのピン留め手順についても、CUDA側では
STRATA_KV_HOST_REGISTER=1/0 で
cudaHostRegister と cudaHostAlloc の優先順を明示制御できます。HIP側ではブロッキング転送用
に再利用可能な単一のピン留めステージングバッファこそ整備されていますが、#7100 相当のピン
留めエキスパートキャッシュと、Windows WDDMのページロック上限を考慮した動的ピン留め制御
は未整備です。

7. gfx1101 専用 arch_default_env、キャリブレーション自動化、および
hipBLASLt チューニングテーブル
NVIDIA側では自動キャリブレーションや、アーキテクチャ別のインターリーブ小バッチMatVecテーブ
ル（engine/src/kernels/cuda/native_mmvq.cu の kIlRows_* 等）、世代別最適化スイッチ（Turing向
け STRATA_SM75_PERF、Volta向け STRATA_PF_WMMA など） が整備されています。
一方、AMD側ではセットアップが自動チューニングを提供せず、さらにRDNA 3（gfx1100 / gfx1101）
は arch_default_env に行自体が存在しないため、すべてのプロンプト／デコード高速化スイッチが
デフォルトOFFで出荷されている ことがIssue #5459 で指摘されています。パッケージ付属の
hipBLASLt テーブルも gfx1100 や gfx1151 向けであり、gfx1101（60 CU）には最適化されていませ
ん。実際、RX 7800 XT実機を用いたIssue #4925 の報告（Linux / OCuLink Gen4 x4環境、Strata
v0.2.9 / engine 0.1.55、hipBLASLt 1.2.0、速度計測のみ・出力正誤未検証）では、tune_hipblaslt で

gfx1101 専用テーブルを作成し STRATA_HIP_WMMA=1・STRATA_PF_GEMM=1・
STRATA_PF_SWITCH_MIN_T=4096 を適用しただけで、4Kプロンプトが+38%（405→559 tok/s
）、16K/32Kプロンプトが+88%（451→846 / 449→845 tok/s）、エージェントデコードが+11%（
52.7→58.7 tok/s）、チャットデコードが46.5→49.3 tok/s へ向上しました。重要なのは、WMMA＋
PF_GEMM単体では4Kプロンプトが逆に低下（405→359 tok/s）したのに対し、専用 hipBLASLt
テーブルを加えた瞬間に全サイズで最速へ転じた点です。Windows 11のTheRock付属 hipBLASLt
バージョン上でInkling 2 Miniの実形状（hidden=2304, moe_inter=1152, heads=24/8 等）を網羅し
た gfx1101 専用テーブルと arch_default_env 行を登録することは、最も再現性が高く即効性のある
第一歩です。

8. ストリーム優先度制御と非同期サイドストリーム（
STRATA_MTP_SIDE_STREAM 等）
docs/BATCHING.md によれば、バッチ処理や投機実行の並列ストリーム制御でCUDAは優先度付
きストリームを用いる一方、HIPはデフォルトのストリーム優先度のまま据え置かれています。また
STRATA_MTP_SIDE_STREAM（ドラフト用サイドストリーム）もHIPでは gfx103x 以外デフォルト
OFFです。CUDA側ではプリフィル時のルーティング計算・転送を分離する
STRATA_PREFILL_ROUTED_STREAM=1 のプロファイリングも進められています。RDNA 3の非
同期コンピュートキューを活用し、hipStreamCreateWithPriority と独立ストリームでDFlash 2ドラフ
ト・KV転送・エキスパート演算を重ねる余地が残っています。

9. Inkling VisionエンコーダのGPU最適化（inkling_image_max_mp と
Tiled ViT #7112）
Inkling 2 Mini固有のマルチモーダル設定 inkling_image_max_mp はCUDAとCPUでは 0.8 がデ
フォルトですが、HIPではOFFです。さらに 0.2.24 で追加された #7112（HIP Tiled ViT Full Attention
）は gfx12 限定 となっています。24 GB未満のGPUでは画像リーダーがCPU側で動作する標準仕
様のため、Vision v2（0.64 GB）をGPU側へ載せるならTiled ViTの gfx1101 対応を、CPU側で回す
ならパート2のRyzen 7 9700X向けAVX-512最適化を選択することになります。

10. 量子化カーネル群のデフォルト有効化・検証遅れ（MMQ、EXPDEC、
REFILL_PARTS、Q4_K Down等）
HIPバックエンドでは複数の量子化・再充填カーネルがオプトインまたは別アーキテクチャ限定の検
証に留まっています。具体的には、HIP MMQがランタイムオプトイン（CUDAは標準採用）、ビット一
致エキスパート逆量子化 STRATA_EXPDEC=1 がHIPでオプトイン、GGUFから4 MBの中間コピー
を省いてキャッシュスロットへ直接再充填する STRATA_REFILL_PARTS=1 が gfx1151 のみ計測、
チャンク化プリフィルGDN（gfx1101 を受け入れるコードはあるが速度・数値検証は gfx1151 のみ）
といった未検証の空白が散在します。また最新PR #7617（オープン中）として int8 エキスパートカー
ネルの Q4_K down形式高速化（Ornith Q4_K_Mプロンプト+66〜91%）も提案されており、こうした
最新カーネルの gfx1101 追従が必要です。（なお他モデルではTencent Hy4-FlashのGGUF実行も
NVIDIA限定でAMDビルド未対応ですが、Inkling 2 Mini特化では対象外となります。）

11. Windows 11環境におけるGPUテレメトリとメモリマッピング機能の欠落
Windows 11固有の機能差として、AMD版StrataのライブMonitorはGPU負荷・VRAM・温度・電力の
取得を Linux sysfs に依存 しており、Windows 11では機能しません。同様に、省RAM環境でエキ

スパート領域を読み取り専用マッピングする STRATA_ARENA_MMAP=1 はLinux限定であり、
Windows側にあるのはGPUアップロード後にファイルバックページを解放する
STRATA_FILE_RELEASE=1 のみです。

パート2：Windows 11 × 9700X × DDR5-32GB × RX 7800
XT限定で新規実装できるInkling 2 Mini特化技術
ここからは、NVIDIAからの移植にとどまらず、「Inkling 2 Mini（3パス・ループ型MoE）× Windows
11 × Ryzen 7 9700X × DDR5-32GB × RX 7800 XT（
gfx1101）」という固定ターゲットだからこそ成立する
新規・独自最適化技術を体系的に提示します。まず、モデル構造とハードウェア記憶階層をどう対応
させるかの全体設計を示します。
以下、5つの領域に分けて計17の新規実装技術を提示します。いずれもLinux専用ツールやLinux固
有APIを使わず、Windows 11上で単独開発・検証できる設計としています。

領域A：約1,200カーネル起動/tokenの壁とWindows WDDM hipGraph 制約
を突破する技術
1. gfx1101（60 CU）固定のPersistent Megakernel（持続型デコード・モノカーネル）

Inkling 2 Miniのデコードはメモリ帯域ではなく、3パス・ループに伴う 1トークンあたり約1,200回の
カーネル起動 が主要ボトルネックになると初期検証（Issue #6442）で報告されています。さらに
Windows 11ではWDDMのサブミッションオーバーヘッドが大きく、hipGraph もクラッシュ報告が残り
ます。これを根本解決するのが、lightseek の公式レシピが gfx950 で導入した
--decode-monokernel（1〜8リクエストのデコードで各層を持続型カーネルとして実行する方式） の
設計思想を、RX 7800 XTの60 CU（または120ワークグループ＝2 WG/CU）へ完全特化して新規実
装するPersistent Megakernel です。
具体的には、固定グリッド数で単一の持続型カーネルを起動し、グローバルメモリ上のアトミックカウ
ンタによる軽量スピンバリアでワークグループ間を同期しながら、1層分（あるいはループ6層ブロック
丸ごと）の「RMSNorm → QKV投影 → RoPE → SWA/GQAアテンション → O投影＋Attention
Residualゲート → Router Top-8 → 8エキスパートMoE」をホストへ一切戻さずにGPU内部で連続
実行します。これにより1トークンあたりのWDDMディスパッチ回数を約1,200回から数十回（極限で
は1回）へ激減させ、hipGraph の不安定さも完全に回避できます。なおWindowsのWDDMにはタイ
ムアウト検出（TDR）があるため、持続カーネルの実行時間はTDR上限を超えない粒度（例：1トーク
ンまたは1ブロック単位）に区切る設計が安全です。

2. Inkling 2 Mini固有演算（Attention Residuals・Softcap・SwiGLU）の極限カーネル融
合

RDNA 3/4の最適化ガイド（zolotukhin.ai）では、要素演
算やリダクション（RMSNorm＋MULやSoftmax等）を単体カーネルで発行せず直前の行列積・
WMMAエピローグへ融合することで、グローバルメモリ往復を省き大規模モデルで1トークンあたり
約500 µs規模のレイテンシ削減が可能とされています 。Inkling 2 Mini特有の Attention Residuals
（過去ブロック出力の読み込みと学習ゲートによる加重合成） をO投影およびMoE Down投影のエピ
ローグへ融合し、Logit Softcapping をアテンションスコア計算と最終LMヘッド内に直接埋め込みま
す。さらに RMSNorm＋次層入力のオンザフライ量子化 を1パス化することで、論理48層分の

VRAM読み書き回数を大きく削れます。

3. デバイス側間接ディスパッチとゼロ同期Top-8ルーティング

MoEのルーター出力（選択された8エキスパートIDとゲート重み）をホスト側へリードバックすると、
Windows WDDMのコマンドキューが毎回ストールします。ルーターカーネル内で選択された8エキス
パートIDをデバイス側の小型バッファへ直接書き込み、後続のMoEカーネルがそのID配列をスカ
ラーレジスタ（SGPR、CUあたり32 KB利用可能 ）経由で読んでウェイトポインタを動的解決する完全
デバイス完結型ルーティングを構築すれば、トークン生成中のCPU-GPU同期点を最終トークンサン
プリング時の1箇所のみに絞れます。

領域B：RX 7800 XT（gfx1101）のシリコン特性を極限まで絞り出す技術
4. Wave64デコード（DMMV）× Wave32プリフィル（WMMA）の完全分離コンパイル

RDNA 4（gfx1201）はWMMAがWave32専用であるのに対し、RDNA 3（gfx1101）はWMMAを含め
Wave32・Wave64の双方に対応します 。技術リファレンス（zolotukhin.ai）のチューニング指針では、
メモリ帯域律速なデコードの行列ベクトル積（DMMV）は Wave64の方が高速 であり、計算律速なプ
リフィルのWMMA行列積は Wave32が最適 とされています （ただしDMMVのWave64優位は主に
RDNA 4での計測知見をRDNA 3へ展開した指針であるため、実機 gfx1101 Windows上でのA/B検
証を前提とします）。デコード用翻訳単位（-mwavefrontsize64）とプリフィル用翻訳単位（
-mno-wavefrontsize64）を分離コンパイルし、全カーネルで __launch_bounds__ を厳密指定して
VGPR ≤ 96/スレッド（最大オキュパンシ16 waves/SIMD維持） および LDS ≤ 16 KB/ワークグルー
プ（4 WG/CU維持）、さらに32バンク競合を避ける LDS行末+1要素パディング を徹底します 。

5. RDNA 3の「2倍速INT4 WMMA（理論約149 TOPS）」を活かしたNVFP4プリフィル／検証
カーネル

RX 7800 XTのシリコン上で見落とされがちな最大の強みは、INT4 WMMA（I4 × I4 → I32、
16×16×16タイル）が1,024 ops/clk/CU（ブースト時約149.3 TOPS、ゲームクロック時約130.5
TOPS） と、FP16 / BF16 / INT8 WMMA（512 ops/clk/CU、約65.3〜74.7 TFLOPS）のちょうど2倍
の理論スループットを持つ点です 。しかもInkling 2 Miniは、3回ループする中間12層を含む全20層
（層0〜19）がネイティブ4-bit（NVFP4 / SF4） で学習・提供されています。
プリフィルおよび8トークン検証ウィンドウにおいて、活性化ベクトルをグループ単位で対称INT4へ動
的量子化できる層（または高速近似オプトインモード）へRDNA 3のINT4 WMMA命令を適用すること
で、プリフィルの演算上限を理論上最大2倍まで引き上げられます。実装時はRDNA 3特有の
WMMAレジスタ配置規則（Wave32ではレーン0〜15のデータをレーン16〜31へ、Wave64ではレー
ン32〜47および48〜63へ複製する仕様 ）をLDSまたはレーンシャッフルで最小コスト化して組み込
みます。

6. 64 MB Infinity Cache常駐制御とNon-Temporalロードによるキャッシュ汚染防止

RX 7800 XTの 64 MB Infinity Cache（キャッシュライン64 B、L2は4 MB・128 B）は、624 GB/sの
GDDR6帯域を超える実効帯域を引き出す要です 。Inkling 2 Miniの1エキスパート重みは 2304 ×
1152 × 3 ≒ 7.96M パラメータであり、4-bit量子化＋スケール係数込みで約0.55 B/paramと見積も
ると1エキスパート約4.4 MB、1層の活性8エキスパート合計で約35 MB、中間12層全体では約420
MBとなります。したがって全ループ層をキャッシュに収めることはできませんが、実行中レイヤーの
SWA KVキャッシュ（8-bit時わずか2 MiB/論理層）および密アテンション重み、さらに DFlash 2の4

〜8トークン検証で複数トークンから共有参照される単一エキスパート（約4.4 MB） は64 MB Infinity
Cacheへ完全に収まります。
ここで効くのが、検証フェーズでトークン順ではなくエキスパートID順にグルーピングして1エキスパー
トをキャッシュ内で一気に消化するスケジューリングと、1回しか実行されない外層（層0〜5、18〜23
）のエキスパート読み込みにストリーミング／Non-Temporalロードヒントを付与する実装です。これ
により外層のコールド重みが64 MB Infinity Cache内のホットなSWA KVキャッシュや密重みを追い
出すキャッシュスラッシングを抑制できます。

7. gfx1101 専用グループ64・アフィンINT8および非対称 K8V4 KVキャッシュ＋SWAリング
バッファ

ハードウェアFP8を持たない gfx1101 で、Strataの実験的 --kv k8v8 におけるクラッシュ報告（
0xC0000005） を踏まえつつ高信頼・高速な量子化KVを新規実装する場合、FP8のソフトウェアビッ
ト展開よりも head_dim方向グループ64のアフィンINT8（Apple Silicon向け実装 inkling2-mlx で
もフルアテンションKVで採用実績あり） が合理的です。1グループ64要素×1バイト＝ちょうど64 B と
なり、RDNA 3のL0ベクタキャッシュおよびInfinity Cacheの64 Bラインサイズへ完全に整合してメモ
リコアレッシング効率が最大化します 。さらにRDNA 3が備えるsigned dot4命令 と組み合わせるこ
とで、低オーバーヘッドな量子化アテンション内積が書けます。
加えて、アテンション重み計算で感度が高いKeyを8-bit、比較的量子化耐性が高いValueを4-bitとす
る 非対称 K8V4 KVキャッシュ（FP16比62.5%削減）をグローバル注意4層（論理8層）へ適用し、残
り20層（論理40層）のSWA層を1,024トークン固定リングバッファとして確保すれば、SQ-15 常駐環
境でも長文脈時のVRAM圧迫を劇的に緩和できます。

領域C：Looped Transformer（Inkling 2 Mini）固有のアルゴリズム最適化技
術
#### 8. ループ間KVキャッシュ共有（--inkling2-loop-share-cache 相当）および選択的パス共有
Looped Transformerの構造的課題である「反復回数に比例したKVキャッシュ膨張」に対し、
lightseek の公式レシピには中間コアの3パス間でKVキャッシュを共有する
--inkling2-loop-share-cache オプションが存在します 。またInkling 2 Miniを題材に挙げた論文TALA
（Token-Anchored Latent Attention）でも、ストレージ圧迫下において初期ループのKVが後続ルー
プで広く再利用される性質が報告されています。Strataの strata-inkling に全パス共有モードおよび
品質劣化を抑える選択的共有モード（例：SWA層のみPass 2とPass 3のKVを共有、またはグローバ
ル層のみ独立保持）をオプトイン実装すれば、VRAM消費とアテンション帯域の両方を大幅に圧縮で
きます。

9. 動的ループ回数制御（Adaptive Early-Exit / --inkling2-loop-num-passes N）

Inkling 2 Miniは標準で中間コアを3パス実行しますが、lightseek のレシピではループ回数を可変に
する --inkling2-loop-num-passes N が用意されています（ドラフター併用時はチェックポイント規定
回数のみ許可される制約あり）。これを拡張し、Pass 2終了時の隠れ状態の相対変化量やルーター
エントロピーが閾値以下の平易なトークンに限ってPass 3をスキップするトークン単位Early-Exit（あ
るいは低思考設定 thinking_effort=0 時の2パス固定モード）を実装すれば、中間12層1パス分の計
算量とカーネル起動回数を直接 約25%（論理48層→36層）削減 できます。

10. ループ3倍重み付けエキスパート常駐プランナー（SQ-20 v2 / UD-Q4_K_XL 16 GBハイ

ブリッド特化）

Issue #6442 で指摘されている通り、Inkling 2 Miniの中間12層（層6〜17）のエキスパートは1トーク
ンあたり最大3回参照される一方、外層（層0〜5、18〜23）は1回しか参照されません。最高品質の
SQ-20 v2（19.37 GB）や UD-Q4_K_XL（17.63 GB）を16 GB VRAM＋32 GB RAMのハイブリッドで
運用する場合、全層均一のヒット率プロファイルではなく、中間12層のエキスパート価値に3.0倍の重
み係数を掛けてVRAMへ100%優先ピン留めし、VRAMから溢れる約4〜5 GB分をすべて外層の
コールドエキスパートのみへ押し出す専用配置アルゴリズムを実装します。これによりPCIe転送と
CPUオフロード頻度を構造的下限近くまで抑えられます。

11. パス間・ドラフター連動エキスパートプリフェッチ

ハイブリッド実行時、DFlash 2ドラフターが提案した次候補トークン列、あるいはPass 1〜2のルー
ティング傾向をもとに、後続の外層（層18〜23）で活性化が見込まれるコールドエキスパートを先読
みし、GPUがアテンション演算を行っている裏側で非同期ストリーム（hipMemcpyAsync）によるPCIe
DMA転送をオーバーラップさせることで、オフロード由来のストールを隠蔽します。

領域D：DFlash 2投機的デコードの検証フェーズ・コンテキスト再利用最適化
12. 8-Wave Grouped MoE（#7009）のDFlash 2検証ウィンドウ（4〜8トークン）への適用

Strata 0.2.24 の #7009 でHIP向けに小チャンクプリフィル用のオプトイン8-wave Grouped MoEが
追加されました。Issue #6442 の計測によれば、Inkling 2 Miniの8トークン検証は1層あたり約40個
の異なるエキスパートに触れるため、通常トークン11 msに対し 約33 ms（約3倍） を要しています。
これをエキスパートごとの細切れカーネルで実行するのではなく、検証ウィンドウの4〜8トークンをエ
キスパートIDでソート・バケット化し、単一のGrouped MoE（Wave32 WMMA＋8-waveディスパッ
チ）カーネルで一括消化する実装へ統合することで、検証レイテンシと起動オーバーヘッドを同時に
圧縮できます。

13. テキスト種別・文脈長に応じた動的ドラフト長（Adaptive --spec）コントローラ

Strataのリリース解説にあるInkling向けDFlash 2の初期ベンチマーク（RTX 5090およびRTX 5060
Ti、11月26日計測）では、36セル中24セルで高速化した一方、5セルで同等、7セルでは通常デコー
ドより低速化しています。また他モデル（Qwen3.8-Flash-Next）の観測でも、テキスト種別による受容
率の大きな開き（コード約75〜82%対一般英語約61%）や、25K以上の長文脈におけるDFlash 2の
利得低下 が確認されています。直近16ステップの移動平均受容率とコンテキスト長から損益分岐点
を常時計算し、ドラフト長を動的に0〜8の範囲で伸縮（赤字区間では自動一時停止）する軽量コント
ローラをサーバループへ組み込めば、あらゆるワークロードでDFlash 2の正の利得だけを引き出せ
ます。

14. 32 GB DDR5ピン留め領域へのプロンプトKVスナップショット保存（#7621 の独自発展）

オープン中のIssue #7621（別リクエストを挟んでもスロットのプロンプト状態をホストRAMに保持する
提案） を発展させ、コーディングエージェント（Claude CodeやCodex CLI等）で反復送信される巨大
なシステムプロンプトやリポジトリ文脈の 8-bit量子化KVキャッシュをDDR5-32GBのピン留め領域
へスナップショット保存 します。RX 7800 XTはPCIe 4.0 x16接続であるため、ピン留めメモリからの
非同期DMA復元であれば1 GiB規模のKVキャッシュでも数十ミリ秒オーダーでVRAMへ書き戻すこ

とが理論上可能であり、数秒〜数十秒かかる再プリフィルを劇的に短縮できます。

領域E：Ryzen 7 9700X（Zen 5 AVX-512）× DDR5-32GB × Windows 11特
化技術
15. Zen 5 AVX-512専用エキスパート／Vision／Co-Prefillカーネルと物理コア固定

Ryzen 7 9700X（Zen 5）はAVX-512をサポートしており、Windows 11環境でMSVC（/arch:AVX512）
またはClang-CL（-march=znver5）を用いてCPUパスをネイティブ特化ビルドする価値は高いです。
実際、StrataのWindows実測報告でも、パッケージ版CPU Visionリーダー（16.43–17.00 s）に対して
ネイティブCPUビルドは平均 14.6 s まで短縮しています。具体的には、ハイブリッド実行時のSF4 /
MX8 / IQ3_Sコールドエキスパート演算および24 GB未満GPUでCPU配置されるVision v2（0.64
GB） をZen 5 AVX-512カーネルへ書き換え、さらに mlx-dspark が採用している CPU Co-Prefill の
設計を取り入れて長文プリフィル時の外層コールド計算をCPU側へ並列分散します。あわせて、メモ
リ帯域律速なCPU MoE演算では論理スレッド過剰投入がキャッシュ競合を起こしやすいため、
Windows APIの SetThreadAffinityMask を用いて物理コア単位（SMT除外）へワーカーを固定する
制御を組み込みます。

16. Windows 11ネイティブメモリ管理（DXGI WDDMバジェット監視・2 MB Large Pages・
Direct Async I/O）

Linux限定の STRATA_ARENA_MMAP=1 が使えないWindows 11環境では、Win32およびDirectX
系APIを直接活用する独自実装が極めて有効です。第一に、WindowsのWDDMはプロセス単位の
VRAM予算（Budget）を超過すると無言で共有システムRAMへのページングを開始し速度を崩壊さ
せるため、KVキャッシュ拡張やエキスパート確保の直前にDXGIの
IDXGIAdapter3::QueryVideoMemoryInfo で実測の Budget - CurrentUsage を監視し、安全マージ
ンの手前で確実に頭打ちまたはKVオフロードへ切り替えるガードを実装します。第二に、32 GB
DDR5上のピン留めKVスナップショットや転送ステージング領域を
VirtualAlloc(MEM_LARGE_PAGES)（2 MBラージページ、要
SeLockMemoryPrivilege 付与）＋ hipHostRegister
で確保し、DMA・CPU双方のTLBミスを削減します。第三に、Win32のオーバーラップ非同期Direct
I/O（FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED）と既存の
STRATA_FILE_RELEASE=1 を組み合わせることで、ファイルシステムキャッシュによる32 GB
RAMの圧迫と初回ロード時のOSフリーズ を防ぎつつNVMe SSDから高速ストリーミングを行いま
す。

17. Ryzen 7 9700X内蔵GPU（iGPU）への画面出力分離とADLXによるWindowsネイティブ
Monitor統合

Issue #514 ではAMD iGPUをCPUオフロード先の演算デバイスとして使う案が議論されています
が、デスクトップ版Ryzen 7 9700Xの極小規模なiGPUで推論演算を行うのはAVX-512に対して優位
性が乏しく、さらに複数GPUファミリ混在時のHIPパッケージ／ビルド制約 も招きます。
その代わり、Windows 11のディスプレイ出力およびDWM（デスクトップウィンドウマネージャー）・ブ
ラウザ描画をすべて9700XのiGPU側（マザーボード映像出力）へ逃がし、RX 7800 XTを画面非接
続の推論専用カードとして運用する構成は実務上の効果が非常に大きいです。これにより、OSやブ
ラウザが消費していたWDDM上のVRAM（数百MB〜1 GB超になり得る領域）を丸ごと SQ-15 のKV
キャッシュ枠へ回収でき、長文プリフィル時の画面カクつきやTDRリスクも抑えられます。さらに、

Linux sysfs 依存でWindowsでは動作しないStrataのライブMonitor を、AMDのWindows公式
ADLX SDK で置き換えれば、実VRAM占有・クロック・電力・温度をリアルタイム監視しながら最適
化ループを回せます。

実装優先度と期待効果の総合マトリクス
| 優先度 | 対象技術（移植 / 新規） | 主な改善領域 | 実装難易度 | Windows 11固有リスクと対策 | |
:--- | :--- | :--- | :--- | :--- | | 最優先（Phase 1） | gfx1101 専用 hipBLASLt 表＋arch_default_env 登
録（移植） | プリフィル大幅高速化（Linux参考値 +38〜88%） | 低 | 低。Windows版TheRock付属
hipBLASLt バージョンと完全一致させること。 | | 最優先（Phase 1） | 9700X iGPU画面分離＋DXGI
WDDMバジェット監視（新規） | WDDM消費VRAM回収、サイレントページング防止 | 低 | 低。SQ-15
（14.35 GB）の安定運用に直結。 | | 最優先（Phase 1） | グループ64アフィンINT8 KV＋SWAリング
バッファ（新規） | KV容量 -50%、長文デコード高速化 | 中 | 低。64 Bキャッシュライン整合により
gfx1101 で高効率動作。 | | 高（Phase 2） | strata-inkling 0.1.71 の IQ3_S プリフィル＆決定的MoE
リダクション（移植） | IQ3_S プリフィル大幅高速化、再現性確保 | 中 | 低。RDNA 3のLDSリダクショ
ンでグローバルアトミック競合を排除。 | | 高（Phase 2） | R9700 --fast-kernels の gfx1101 移植＋
Wave64/Wave32分離（移植＋新規） | デコード高速化（R9700参考値 +23〜55%） | 中〜高 | 中。
RDNA 3特有のWMMAレーン複製とVGPR≤96制御の厳密検証が必要 。 | | 高（Phase 2） |
8-Wave Grouped MoEのDFlash 2検証拡張＋動的ドラフト長（新規） | 投機検証レイテンシ圧縮、赤
字ケース自動回避 | 中〜高 | 低。コード／文章／長文脈での逆転現象を自動回避。 | | 中〜高（
Phase 3） | 60 CU特化 Persistent Megakernel＋Attention Residuals/Softcap融合（新規） | 起動律
速（約1,200回/token）解消、hipGraph 非依存化 | 高 | 中。WDDM TDR回避のため1カーネル実行
時間を安全枠内に収める粒度設計が必要。 | | 中（Phase 3） | ループ間KV共有＋動的ループ回数
（Early-Exit）＋3倍重み付け配置（新規） | VRAM大幅節約 / デコード計算約25%削減 | 中 | 低。出
力品質への影響があるためオプトインフラグ化し回帰テスト必須。 | | 中（Phase 3） | INT4 WMMA
（理論約149 TOPS）NVFP4プリフィルカーネル（新規） | プリフィル演算上限最大2倍 | 高 | 低。量子
化誤差と出力パリティの検証が必須。 | | 中（Phase 3） | Zen 5 AVX-512冷エキスパート/Vision＋2
MB Large Pages＋Direct I/O＋KVスナップショット（新規） | ハイブリッド速度、初回起動安定化、
TTFT短縮 | 中 | 低。SQ-20 v2 運用やマルチターンTTFT短縮に有効。 |

Windows 11環境での開発・ビルド・計測ワークフロー（Linux
ツール完全非依存）
Windows 11上でStrataのHIPエンジンを自力改変・計測する際は、Linux限定ツール（rocprof、
roctracer、ROCprofiler-SDK、memfd、sysfs 等）を一
切使わない完全Windowsネイティブな開発ループを組みます。
  1.​ ビルドパイプライン（管理者権限不要）：Visual Studio 2022 Build Tools（C++ワークロード）、
      Python、Gitを準備し、リポジトリ内の terminal\tools\hip\build_windows.bat を使用します。こ
      のスクリプトはAMDの TheRockホイール からWindows向けROCm環境を .rocm-win へ自動
      展開してビルドするため、煩雑な手動HIP SDK設定が不要です。環境変数
      STRATA_HIP_ARCHS="gfx1101" を指定してRX 7800 XT単一ターゲットでビルド時間を短
      縮し、単体テストも terminal\tools\hip\build_windows.bat tests でビルドします。CPUカーネル
      にはZen 5向けAVX-512コンパイルフラグを追加します。
  2.​ GPUプロファイリング（rocprof の完全代替）：Windows 11でHIPコンピュートを解析できる公
      式ツールとして、AMD Radeon GPU Profiler（RGP） および Radeon Developer Panel（
      RDP） を使用します。RGPはWindows 11上でHIPカーネルのイベントタイムライン、ウェーブフ
      ロント占有率（Occupancy）、バリア・フェンス待ち、非同期コンピュートキュー稼働状況、さらに

      ISAビューでの命令単位タイミング まで可視化できます。これにより、Persistent Megakernel
      導入前後のWDDMカーネル起動ギャップやVGPR過多によるOccupancy低下を実機ベース
      で定量検証できます。
  3.​ エンドツーエンド検証と回帰テストの鉄則：Strataのパフォーマンス指針が明記している通り、
      マイクロカーネル単体の高速化だけでは実推論の高速化を保証しません（特にWMMA単体
      導入で4Kプロンプトが低下したIssue #4925 や、Linuxの+36〜50%報告とは逆に別環境でデ
      コード-18%となったIssue #1141 の実例があります）。またInkling 2 Miniは
      reasoning_effort="none" 指定時でも内部的に
      100〜200トークンの <|content_thinking|> を出力してサーバ側で破棄する挙動があるため、
      短い max_tokens 設定のベンチマークでは空出力となり失敗します。変更ごとに必ず800トー
      クン以上の上限を設けたエンドツーエンド計測（TTFT、4K/16K/32Kプリフィル、コード／文章
      デコード）と出力パリティ検証をセットで実行してください。

さらに踏み込んだ実装設計に向けた確認事項（ご質問）
ここまでの全体マップをもとに、特定のカーネル設計や具体的なC++/HIPコードレベルのパッチ方針
へ踏み込むにあたり、以下の点をお聞かせいただけますと、ご自身の環境と目的に完全合致した実
装プランへ絞り込むことができます。
 1.​ 主戦場とするInkling 2 Miniの量子化ビルドはどれですか？（16 GB VRAMギリギリに収める
     SQ-15 [14.35 GB]、余裕を持って長文脈・高速化を狙う GSQ-RCO IQ3_S [11.43 GB] や
     SQ-10 [10.47 GB]、あるいは32 GB RAMとのハイブリッド前提の SQ-20 v2 [19.37 GB] のい
     ずれを最優先されるかで、KV圧縮とオフロード設計の優先順位が大きく変わります。）
 2.​ 想定しているコンテキスト長と利用形態はどちらですか？（例：単一ユーザでの対話・コーディ
     ングエージェント利用で32K〜128KのTTFT・デコードレイテンシを最速化したいのか、それと
     も複数スロット並列のスループットも重視されるのか。）
 3.​ ビット完全一致（Bitwise Exact）へのこだわりと、近似高速化の許容範囲はどの程度です
     か？（--fast-kernels、アフィンINT8 / K8V4 KVキャッシュ、INT4 WMMA近似、ループ間KV共
     有、Early-Exitなど、わずかに出力トークンが変わり得る高速化をどこまで許容されますか？）
 4.​ DFlash 2ドラフターおよびVision v2（画像入力）は常用されますか？（画像入力を使わない
     場合は0.64 GBとCPU実装工数を丸ごと省略でき、DFlash 2を常用する場合は検証ウィンド
     ウのGrouped MoE最適化と動的ドラフト長制御が最優先になります。）
 5.​ 現在のWindows 11上の開発環境（Adrenalinドライババージョン、TheRockホイール／HIP
     SDKのバージョン、Visual Studio 2022 / Clang-CLの有無、すでにStrataのソースビルドが
     通っているか）はどこまで整っていますか？
 6.​ ディスプレイ出力をRyzen 7 9700X内蔵GPU側へ移すことは物理的に可能ですか？（マザー
     ボード側の映像出力へ逃がせる場合、RX 7800 XTのWDDMオーバーヘッドとTDR制約を大
     幅に緩和した前提でメモリ計画とPersistentカーネルを組めます。）
 7.​ 最初に手を付けたい領域に希望はありますか？（例：まず確実に効果が出る gfx1101
     hipBLASLt チューニングと 0.1.71 移植から着手するか、それとも最初から60 CU特化の
     Persistent Megakernelやグループ64アフィンINT8 KVカーネルの設計へ踏み込みたいか。）

引用文献

1. Releases · Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/releases 2.
[Benchmark] RX 7800 XT over OCuLink, 12900, 64GB 4800 #4925,
https://github.com/Niko1221/Strata/issues/4925 3. [Engine] gfx1100 defaults row
(STRATA_TSUM=1) from paired, https://github.com/Niko1221/Strata/issues/5459 4. Windows +

Radeon AI PRO R9700 (gfx1201): first request ... - GitHub,
https://github.com/Niko1221/Strata/issues/1898 5. [Engine] Inkling-2-Mini support (looped MoE
from Thinking Machines), https://github.com/Niko1221/Strata/issues/6442 6. AMDの次世代
APU/CPU/SoCについて語ろう 311世代, https://egg.5ch.net/test/read.cgi/jisaku/1719048089 7.
News Archive - TechPowerUp, https://www.techpowerup.com/news-archive?month=0724 8.
AMD_HIP_PERFORMANCE.md - Niko1221/Strata - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/AMD_HIP_PERFORMANCE.md 9. Inkling 2
Mini - API 料金とベンチマーク - OpenRouter,
https://openrouter.ai/ja/thinkingmachines/inkling-2-mini 10. inkling-2-mini/json - Ollama,
https://ollama.com/library/inkling-2-mini:latest/blobs/16d87b9bffa9 11. Inkling 2 Mini - Hugging
Face, https://huggingface.co/docs/transformers/ja/model_doc/inkling2_loop 12.
Inkling-2-Mini-oQ2.5e-mtp config.json 逐行详解：128 个MoE 专家,
https://blog.csdn.net/gitblog_01114/article/details/171194379 13. config.json ·
thinkingmachines/Inkling-2-Mini at main - Hugging Face,
https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json 14.
Strata/docs/PREFILL_HEAD_ALIAS.md at main - Niko1221 - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/PREFILL_HEAD_ALIAS.md 15.
Strata/docs/MODELS.md at main · Niko1221/Strata - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md 16. GitHub - Niko1221/Strata:
Qwen3.8-Flash-Next on any consumer, https://github.com/niko1221/strata 17. [Engine] Random
Xid 13 "illegal instruction" crashes on RTX 2080 Ti,
https://github.com/Niko1221/Strata/issues/4190 18. Strata/docs/DETAILS.md at main ·
Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md 19.
Strata-rdna3/docs/DETAILS.md at main - GitHub,
https://github.com/nicejunjie/Strata-rdna3/blob/main/docs/DETAILS.md 20. vmm_test memory
fault on gfx1011 (BC-160) with ROCm 7.14, https://github.com/Niko1221/Strata/issues/3358 21.
Issues · Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/issues 22. Commits ·
Niko1221/Strata · GitHub, https://github.com/Niko1221/Strata/commits 23.
Strata/docs/AMD_HIP.md at main - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/AMD_HIP.md 24.
Strata/docs/BATCHING.md at main - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/BATCHING.md 25. engine exits (code 1)
with "parallel": 4 on UD-IQ4_XS, RTX 3090 24, https://github.com/Niko1221/Strata/issues/997
26. the save/deferred-commit graph execs bypass the 64-graph LRU,
https://github.com/Niko1221/Strata/issues/4391 27. hipfire/docs/CONFIG.md at master - GitHub,
https://github.com/warpfront/hipfire/blob/master/docs/CONFIG.md 28.
Strata/docs/OLDER_GPUS.md at main · Niko1221/Strata - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/OLDER_GPUS.md 29.
Strata/docs/MMVQ_IL_TABLE.md at main - Niko1221 - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/MMVQ_IL_TABLE.md 30. the prompt's
experts on FP16 tensor cores (2026-10-07) - GitHub,
https://github.com/Niko1221/Strata/blob/main/bench/results/2026-10-07-v100-prompt-experts/R
EADME.md 31. Strata/docs/STRIX_HALO.md at main · Niko1221/Strata - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/STRIX_HALO.md 32. [Other] nsys 2025.1.3
report converter crashes with ... - GitHub, https://github.com/Niko1221/Strata/issues/5524 33.
Strata/docs/QUANTS.md at main - Niko1221 - GitHub,
https://github.com/Niko1221/Strata/blob/main/docs/QUANTS.md 34.
Strata/docs/EXPERTDEC.md at main - Niko1221 - GitHub,

https://github.com/Niko1221/Strata/blob/main/docs/EXPERTDEC.md 35. Strataレビュー：ゲーミ
ングPCで125Bモデルを動かす, https://www.promptquorum.com/ja/power-local-llm/strata-review
36. Pull requests · Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/pulls 37.
Quorafind/inkling2-mlx: Inkling 2 Mini on Apple silicon with ... - GitHub,
https://github.com/Quorafind/inkling2-mlx 38. Breaking the KV Cache Bottleneck in Looped
Transformers with, https://www.alphaxiv.org/abs/2611.39694 39. GitHub -
nicejunjie/Strata-rdna3: Private Strata customizations for,
https://github.com/nicejunjie/Strata-rdna3 40. [suggestion] Support Dflash · Issue #4770 ·
Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/issues/4770 41. Strata - Local
LLM Inference Engine - EveryDev.ai, https://www.everydev.ai/tools/strata 42. [Engine] Optional
benchmark-based autotuning for prefill ring size,
https://github.com/Niko1221/Strata/issues/6020 43. 0.2.0-beta hip-rdna3 package vs 0.1.44.1,
and the GPU ... - GitHub, https://github.com/Niko1221/Strata/issues/3383 44. GitHub -
ARahim3/mlx-dspark: Up to 4× faster LLM decoding on, https://github.com/ARahim3/mlx-dspark
45. 「Strata」を試す - Zenn, https://zenn.dev/kun432/scraps/a39d0fae80b903 46. Feature
Request: use AMD iGPU instead of CPU for offloading #514,
https://github.com/Niko1221/Strata/issues/514 47. Intel Arc A770 Support · Issue #692 ·
Niko1221/Strata - GitHub, https://github.com/Niko1221/Strata/issues/692 48. [Feature]: an AMD
card as an expert helper beside an NVIDIA card,
https://github.com/Niko1221/Strata/issues/3127 49. AMD HIP applications profiling tools on
Windows? - Reddit,
https://www.reddit.com/r/GraphicsProgramming/comments/1cckysf/amd_hip_applications_profili
ng_tools_on_windows/ 50. The AMD Radeon™ GPU Profiler (RGP) | GPUOpen Manuals,
https://gpuopen.com/manuals/rgp_manual/ 51. GPUOpen-Tools/radeon_gpu_profiler: Radeon
GPU Profiler (RGP, https://github.com/GPUOpen-Tools/radeon_gpu_profiler 52.
radeon_gpu_profiler/docs/source/index.rst at master - GitHub,
https://github.com/GPUOpen-Tools/radeon_gpu_profiler/blob/master/docs/source/index.rst 53.
Windows AMD: prebuilt HIP zip running a model on a discrete card,
https://github.com/Niko1221/Strata/issues/1141
