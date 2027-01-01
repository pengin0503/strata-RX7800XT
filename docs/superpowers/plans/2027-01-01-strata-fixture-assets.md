# 射影・FFN の数値照合と再利用 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**目的**　新しい重みを受け取ったときに、既に検証した演算、差が残る演算、追加で試す形状を分ける。既存の GGUF の読込条件・実行条件は変えない。

**構成**　基準 `c7a475265`。C++23 の合成試験、KFD、CUDA、Python 3 の実行と集計。[実測値と再現コマンド](../../bench-results/native-block32-20270101/README.md)・[共通化設計](../../MODEL_DEDUP_ARCHITECTURE.md)・[対象機と採用条件](../../../AGENTS.md)。S×F は各1〜10、F は該当する検証経路での遭遇見込み。V1 は現在の標準試験4形式で必発。実際の推論の誤答率は不明。

## 分担と検証

V1 は KFD、V3 はデバイス同定、V5 は計画表から独立に着手できる。実行器は V2、数値ログは V6 → V4 の順で統合。V5 の結合は V4 の後。以下の回帰試験を変更前後に実行。実機ではリンク先の同一入力で比較し、合成試験とモデルの品質・速度を別に記録する。

```bash
python3 -B -m unittest discover -s tests -p 'test_*model_fixture.py'
python3 -B -m unittest discover -s tests -p 'test_model_kernel_plan.py'
python3 -B -m unittest discover -s tests -p 'test_model_fixture_devices.py'
cmake --build build-kfd-native --target test_kfd_q8_projection_fixture_ref bench_kfd_q8_projection bench_cuda_q8_ffn_sm86 -j 3
build-kfd-native/test_kfd_q8_projection_fixture_ref
```

### V1　RX の CPU 照合とカーネル間の比較を分ける　7×10=70

[比較と即時終了](../../../engine/src/kfd_native/bench/bench_kfd_q8_projection.cpp#L154) でビット比較と数値比較が一つの条件に入り、Q4_0 の先頭失敗は表示上3値とも 0.3125。後続ケースを検証できない。[参照の整数和](../../../engine/src/kfd_native/bench/q8_projection_fixture_ref.hpp#L105) は 1/64 単位で正確。repack の全バイト照合後、4形式の M=1、S=1 で M16/M32 は 320/320 一致、CPU と 157/320 不一致。Q4_0 で X[1] のゼロの符号だけを変えると 80/80 列が変化した。単純な和の順序だけでは説明できない。

- [ ] ホスト試験に n=0,1 の2列を加える。d=0.25、コードは k=0 が7、k=1 は順に8と7、残り8。X[0]=−0.5、X[1]=±0、残り+0。CPU は両方とも 0x3e000000。GPU は [sign.csv](../../bench-results/native-block32-20270101/sign.csv) の plus と flip1 で両列の差が逆転。k=2 だけの変更を対照に使う。観測された誤差を期待値にはしない。
- [ ] ベンチで非有限、未書込、旧新ビット差、CPU 数値差を独立に数える。符号付きゼロ同士は数値一致とし、ビット差も残す。先頭位置、両ビット列、絶対差と相対 L2 を M/S/split/行別に記録。既存の厳密判定と失敗終了を保つ。診断時のみ正常に完了した dispatch の数値差を集計し続ける。
- [ ] 既存の [復号](../../../engine/src/glimmer/hip/glimmer_block32_dequant_frag.inl#L1) 直後と [WMMA](../../../engine/src/glimmer/hip/glimmer_block32_tile16_projection.inl#L27) の各 K16 直後、係数適用前後の値を診断専用ビルドで採取。X と重みの半精度ビット、lane 交換前後を保存。Q8_0 の旧側は [別実装](../../../engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip#L15262)。最初の差が入力ならパックとロード、積和なら同一断片の単命令試験、後段なら倍率と softcap を切り分ける。計測用ビルドでも最小反例が残ることを確認する。
- [ ] 既存の M/S、端数列、M1 direct、融合 GU を各々独立に検証。1バイトの差、1列未書込、片方だけの差がそれぞれ検出されること。全体一律の許容差、全入力のゼロ正規化、形式単位の無効化をこの観測からは導けない。

### V2　一つの数値差で他の形式と GPU の観測も欠落　6×7=42

[KFD](../../../tools/kfd_model_fixture.py#L199) と [CUDA](../../../tools/native_cuda_model_fixture.py#L195) は一度 rc が立つと残りを未実行とし、[両 GPU のループ](../../../tools/native_both_model_fixture.py#L103) も同じ。通常の完全判定では妥当。診断では RX の差が RTX 全64組の成功を隠す。今回は各プロセスを独立に起動して確認した。

- [ ] `tests/test_native_both_model_fixture.py` で「KFD の完了済み数値不一致 → 別形式と CUDA 成功」と「実行中の swap 変化 → 後続起動なし」を対にする。既存の `test_global_swap_change_stops_second_gpu` を維持する。
- [ ] V1 の型付き結果を使い、診断時は合計失敗と後続実行の可否を別変数にする。独立した数値差だけ別プロセスで続行。タイムアウト、デバイス変化、成果物変更、swap 変化、原因不明の異常終了は既存の中断を保持する。
- [ ] CUDA の失敗バッチは各組の完了を推測せず、必要な組だけ単独で再測定。集約 rc は失敗のまま、未実行・再利用・今回の成功を分ける。不完全なバッチを成功キャッシュへ書かない。

### V3　NVML の障害で実行可能な CUDA と RX の照合が止まる　7×6=42

[デバイス照合](../../../tools/strata_mixed_native_config.py#L128) は nvidia-smi に依存。[両 GPU](../../../tools/native_both_model_fixture.py#L74) では RX 実行前に呼ぶ。実機では `Failed to initialize NVML: Driver/library version mismatch`。同時期に CUDA ドライバで PCI と UUID が一致し、直接実行に成功した。

- [ ] `tests/test_model_fixture_devices.py` に両方成功、NVML 不通、列挙順逆転、同一 UUID で異なる PCI、対象不在を追加。NVML 不通だけなら明示した実機を選べることを確認する。
- [ ] [既存 Driver API](../../../tools/gen3_cuda_link_probe.py#L32) の列挙を共有し UUID、正規化済み PCI、SM、VRAM を取得。[実行側](../../../engine/src/kfd_native/cuda_ffn_sm86.cu#L3544) との照合を起動前後・再利用時に共通化。デバイス番号を固定しない。両方の情報が衝突したら再利用せず原因を表示。電力など取得できない値は不明とする。
- [ ] まず合成試験に適用し、既存の配置選択と単独 KFD を保つ。複合実行の一方に同定情報がない場合にも、独立に完了した方の結果を記録可能にする。

### V4　試した幅と実際に選ばれた最適化を識別する　6×5=30

[既定の行集合](../../../tools/native_cuda_model_fixture.py#L22) と [末尾マーカー](../../../tools/native_cuda_model_fixture.py#L104) のため [wide](../../../engine/src/kfd_native/bench/bench_cuda_q8_ffn_sm86.cpp#L26) の成功ログは幅128/256とも None。現行の通常用判定は正しい。share は argv に残るが [環境構築](../../../tools/native_cuda_model_fixture.py#L160) でカウンタ用変数も外れる。要求のみからカーネル選択を証明できない。

- [ ] 通常、share、wide128、wide256 の同じ4組を試験にする。通常の35行、wide の47行を版と要求別に厳密照合。行の入替、異なる幅、末尾欠落、別 UUID を取り違えない。通常の既存証跡は保持する。
- [ ] [比較対象](../../../engine/src/kfd_native/bench/bench_cuda_q8_ffn_sm86.cpp#L210) を幅64と同じ幅の非圧縮に分ける。幅と I から E=幅×I、削減 B=9E+E/8 を各組で再計算。対照との出力一致と割当差を独立に残す。
- [ ] 選択調査時だけ実行器から `STRATA_CUDA_SM86_RECEIPTS=1` を設定し、[カウンタ](../../../engine/src/kfd_native/cuda_ffn_sm86.cu#L79) を対照と候補の差分で取得。合計しかない旧結果は組別に分配しない。未計測・eligible=0・selected=0 を区別。選択なしでも数値一致は報告する。

### V5　同一形式の別形状で再利用する試験範囲を特定する　6×6=36

[KFD](../../../tools/kfd_model_fixture.py#L64) は K%256、N%16、[CUDA](../../../tools/native_cuda_model_fixture.py#L31) は H/I の256整列を見て候補を集める。実行した固定値はそれぞれ 1024×80 と 512×256。現行の未実行表示は正しい。異なる寸法のうち、次にどれを試せばよいかを求める部分が残る。

- [ ] 同じ wire で K/N=1024/80 と 1024/96、H/I=512/256 と 2048/1024、Gate と Up のみ交換、同一テンソルの別名、未分類行を [既存グループ](../../../tools/model_kernel_plan.py#L67) から入力。別名だけを統合する。
- [ ] 数値照合の単位に演算、役割順、物理レイアウトと stride、入出力型、実寸、M、split、端数、融合の意味、backend と実行物を保持。既存の証跡照合を活用し、固定試験の成功を実寸へ転記しない。
- [ ] 未検証の寸法を出現数と対象バイトで並べ、既存演算の実寸照合を先行。同じ境界条件を代表試験で絞った後も未実行の寸法を表示。実測で不足した箇所だけ専用化を検討する。

### V6　CUDA の数値行が壊れても集計が成功する　6×3=18

[数値行抽出](../../../tools/native_cuda_model_fixture.py#L73) は完全に一致した行だけを数える。実機の先頭8組の stdout をメモリ上で複製し、正しい最初の行の前に `block32 i8 M=1 truncated` を挿入しても8組成功。別の複製で全行の3指標を0にしても8組成功。[C++ 比較](../../../engine/src/kfd_native/bench/bench_cuda_q8_ffn_sm86.cpp#L122) も両側全ゼロなら通る。実測した通常64組の max_ref はすべて正。実ログの破損は未観測。

- [ ] `tests/test_native_cuda_model_fixture.py` の `batch_log` から上の2変種と、無関係な情報行を加えた対照を作る。既存の NaN・重複・順序・UUID 検査も残す。
- [ ] 数値用接頭辞を持つ行を全て消費し、文法不一致を行単位で報告。この非ゼロ合成入力の参照が全ゼロなら試験データの異常として検出。ゼロが正しい専用対照や実モデルの出力とは分ける。
- [ ] 変種の再利用を見送り、不足分だけ実行。通常64組と V4 の4組で数値の再読込を検証する。
