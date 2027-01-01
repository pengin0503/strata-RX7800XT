# GGUF の物理形式と役割別復号の共通化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新しい量子化が一部の重みに入った時に、既存の読み出し・復号・投影を個別に再利用する。

**Architecture:** `terminal/tools/gguf_reader.py` が物理形式、`engine/include/strata/quant/gguf_wire_layout.hpp` が生成先。テンソルの実バイト範囲から役割ごとに行を切り出し、復号・積和・GPU 配置は各消費側で解決する。既存の R22/R23 の実行計画は比較対照に使う。

**Tech Stack:** C++20 ホスト試験、Python 3、NumPy、GGUF v3。

**Spec:** [共通受入れ設計](../specs/2026-12-31-generic-local-intake.md)・[共通化方針](../../MODEL_DEDUP_ARCHITECTURE.md)・[モデル開放方針](../../../.agents/rules/model-openness.md)

## Global Constraints

- 基準 `c7a475265`。S は影響、F は対象経路内の遭遇見込み。各 1〜10 の推定。ホストの小例で確認した範囲を各項に記す。実モデルの頻度・GPU 精度・速度は未測定。
- 名称やモデル全体の量子化ラベルで経路を決めない。既存の正しい経路と [AGENTS.md](../../../AGENTS.md) の条件を維持。未対応演算は該当実装だけ見送り、互換実装または利用可能な信頼済みローカルエンジンを明示する。暗黙の CPU 代替・再量子化をしない。
- 以下はリポジトリ直下から実行。Q1・Q2 は同じローダーを順次変更。Q3 → Q4、Q5 は独立。各 ID ごとに修正前後の試験結果と対象差分を一組にする。

## Review Focus

- Q1　同じ 18 B でも復号値が異なる。
- Q1　Gate と Up の行幅が違うと 2 番目の expert の開始位置も変わる。
- Q2　物理長が既知でも GPU 演算がない場合に、次の行や expert と混同しない。
- Q3・Q4　生バイトの往復、F32 復号、積和の有無は独立に確認する。
- Q5　整列のための末尾ゼロが欠けた重みの代わりに読まれない。

## 検証コマンド

H は Q1・Q2 の新規ホスト試験。試験ファイルのみ追加した段階から使う。P は Q3〜Q5 の既存試験で、基準では生成差分なし、27 件成功。C は実装時の C++ 回帰試験。

```bash
# H
g++ -std=c++20 -Iengine/include -Iengine/src engine/tests/quant/expert_wire_roles_test.cpp \
    engine/src/quant/{dequant,isa,types}.cpp -o /tmp/strata-expert-wire && /tmp/strata-expert-wire
# P
python3 -B tools/sync_gguf_wire_registry.py --check
python3 -B -m unittest terminal.tools.test_strata_gguf_core terminal.tools.test_strata_gguf
# C
cmake --build engine/build/cpu-check --target gguf_reader_test prepared_wire_ops_test -j2
ctest --test-dir engine/build/cpu-check -R '^(gguf_reader_test|prepared_wire_ops_test)$' --output-on-failure
g++ -std=c++20 -Iengine/include -Iengine/src engine/tests/quant/ink_gguf_transcode_test.cpp \
    engine/src/inkling2/inkling2_loop.cpp engine/build/cpu-check/libstrata_quant.a \
    -pthread -o /tmp/strata-expert-transcode && /tmp/strata-expert-transcode
```

---

### Q1　分離された Gate と Up の符号化を維持する　9×4=36

`engine/src/inkling2/ink_gguf_loader.h` の `GgufAdapter::LayerExpertMeta` は幅を別々に持つが型は `gu_type` 一つ。ホストでメタデータを組み、`native_expert_view` → `gguf_dequant_row_f32` を確認した。実ファイルからの全モデル起動は未確認。`engine/src/qwen35/q36_engine_model.cuh:274` は異型を明示的に見送る。同じ入力に対し `engine/src/kfd_native/ffn_execution_plan.hpp::local_ffn` は両型を保持できる。

- [ ] H に `split_gate_up_wire_identity` を追加。H=I=256、Gate/Up/Down の ID を 2/20/8、各行 144/144/272 B、各 scale を 1 とする。先頭ブロックは `00 3c` とゼロ 16 B。Up 単独復号は −127、Gate は −8。`local_ffn(2,20,8,256,256,Owner::Amd)` と Cuda で両 wire が保持されることも検査。
- [ ] H で現行 `view.hdr.gu_type` による Up 復号が −8 になることを再現。次は Up を 8 に替え、expert 1 の Up は `up_base + 256*272`、Gate は `gu_base + 256*144` と照合。
- [ ] `engine/include/strata/quant/sk_codecs.hpp` のホスト用 `GgufExpertView` に独立した Up 型を保持。未指定時のみ Gate と同型。ID 0 は F32 なので未指定値に使わない。上記ローダーでは `ti_up->type` を保存し、Up の scale 読込条件にも使う。融合入力は同型のまま。
- [ ] `engine/src/inkling2/inkling2_loop.cpp` の `eval_inkling2_expert_batch`・`expert_m1_gu_rows` で両役の `gguf_dot_for` を個別解決。入力の量子化は形式と実際の算術が一致するときだけ共有する。旧 32 B ヘッダーの ABI は維持。`read_expert_body`、`ink_gguf_transcode.h`、前記 CUDA ローダーの単一型実装に異型を渡さない。互換な別投影の有無を確認し、無ければこの経路で不足する役と演算を返す。
- [ ] H を再実行し、異型 2 例と同型・融合の旧配置が一致。実装時は `engine/tests/quant/ink_gguf_transcode_test.cpp` にも全行と分割行の出力照合を追加。個別の既存演算で作った対照と同じ順序で比較する。新規の共通関数を追加する場合は [共通化方針 §7](../../MODEL_DEDUP_ARCHITECTURE.md) に登録。

### Q2　物理範囲の判定から旧演算の型集合を外す　8×4=32

`engine/include/strata/artifact/gguf_reader.hpp` の `GgufFile::tensor_data` と `GgufModel::in_bounds` は参照するサイズ関数が違う。実ファイルで前者は成功、後者は false。後者の結果だけでは実際の実行可否は分からない。

- [ ] H に `wire_span_without_kernel` を追加。Q3 の 6 B ファイルを `GgufModel::open` で開き、`tensor_data` 成功かつ `in_bounds(t,0)` 真を期待。末尾を 1 B 短くしたものとブロック未満の行 `Q4_K [128,2]` は範囲外。
- [ ] H で上記の不一致を確認。さらに `TensorInfo{"x",{256,2,2},41,0}` の `tensor_wire_payload_bytes` は 144、`tensor_payload_bytes` は 0、`prepare_f32_row_decoder(Type::Q1_0,256).row_bytes()` は 36。現行ローダーの `tensor_payload_bytes / 2` では両 expert の先頭が同じになる。
- [ ] `in_bounds` と `engine/src/kernels/ngram.cpp:935` の先行テンソル範囲判定を `tensor_wire_payload_bytes` に統一。後者は先行 ID 43 の長さが 32/33 B、対象の offset が 32 なら隣接/重複。未知長は従来の扱いを保つ。`block_geometry`、旧サイズ関数、GPU 能力表は広げない。
- [ ] Q1 のローダーで役ごとに物理長・行数・expert 数から stride を照合してから view を発行。Q1_0 の上例は 72 B。CPU を明示した経路の `gguf_dot_for` は既存 dot または有効な prepared decoder で選択。単に物理長の分かった型を実行済みにしない。
- [ ] H を再実行。ID 15/25/34/35/41 で同形状の 1 行が 292/512/54/66/36 B、全体は各 4 行。43 は物理範囲のみ成功。既存の `engine/src/artifact/gguf_reader_test.cpp` の旧演算集合の検査も維持。

### Q3　変換ツールの物理表を生成対象に含める　7×4=28

`terminal/tools/gguf_reader.py` は ID 43 を 1 要素 1 B と認識する。`terminal/tools/strata_gguf.py::GGUFReader._build_tensors` は同じ小型ファイルで `43 is not a valid GGMLQuantizationType`。現行の表照合は両側にある項目だけ比較している。

- [ ] `terminal/tools/test_strata_gguf.py` の `Tables` に `test_wire_roundtrip_without_decoder` を追加。ヘッダーは `struct.pack("<4sIQQQ1sIQQIQ",b"GGUF",3,1,0,1,b"x",2,3,2,43,0)`、32 B 境界までゼロ、その後 `b"abcdef"`。両リーダーで 6 B、NumPy shape は (2,3)、再出力後も ID・全バイト一致を期待。
- [ ] P で 43 だけが物理表から欠けることを確認。`terminal/tools/test_strata_gguf_core.py` の独立した仕様値に 43 と (1,1) を追加。固定の 42 件という検査は生成元の物理エントリー集合との全件照合に替える。
- [ ] `tools/sync_gguf_wire_registry.py::generated_files` の既存 `entries` から `terminal/tools/strata_gguf_core.py` の enum と `GGML_QUANT_SIZES` を生成。配布時の単体 import を維持。物理長が未定義の名前は推測しない。型 43 は uint8 のまま往復する。
- [ ] `python3 -B tools/sync_gguf_wire_registry.py` 後に P。既存 Q4_K、Q1_0 と独自高 ID 149 も往復し、43 に F32 復号能力を付与しない。生成済み他言語の表に不要な差分がないことを確認。

### Q4　CPU で復号済みの五形式を変換時の照合に使う　6×4=24

`engine/src/quant/dequant.cpp::prepare_f32_row_decoder` と `terminal/tools/strata_quants.py::dequantize` に同じ 101 ブロックずつを渡した。下記 5 形式は C++ 成功、Python は `NotImplementedError`。新規 GPU カーネルの必要性を示す結果ではない。

- [ ] `terminal/tools/test_strata_gguf.py` に外部ライブラリ不要の `test_prepared_wire_values` を追加。Q1_0 は先頭 3 B が `00 3c 81` で 0・7 番が +1、他は −1。Q8_1 は FP16 の 2、補助和 2 B、int8 の 32 個。Q8_K は FP32 の 2、int8 の 256 個、補助和 32 B。両者とも先頭コード −128/127 で −256/254、補助和変更で不変。I8 と I16 は符号付き両端値。
- [ ] P で未実装の 5 件を確認。上記値は `engine/tests/quant/prepared_wire_ops_test.cpp` にも置き、C++ の独立した既存復号で照合。
- [ ] `strata_quants.py` の `BLOCK` は Q3 の `GGML_QUANT_SIZES` から導出し、実装可否は `_DEQ` に残す。`_bits` と `_f16` を再利用。Q1_0 は符号選択、Q8 系は scale と符号付き値だけ、整数は little-endian の直接展開。既存のチャンク処理を使う。
- [ ] P で 2 行・奇数 offset・末尾 1 B 不足・符号付きゼロを確認。既存の凍結データを上書きしない。IQ 系の非有限 scale は C++ と NumPy の既存処理に差があるため、全形式の非有限値一致は主張しない。

### Q5　書き出す前に量子化行の実長を照合する　9×2=18

`terminal/tools/strata_gguf.py::GGUFWriter.add_tensor_info` で `raw_shape` と実バイト数が独立して通る。17 B の入力から整列ゼロを含む 18 B が読め、19 B なら末尾が欠落した。

- [ ] `terminal/tools/test_strata_gguf.py::Container` に `test_raw_shape_before_write` を追加。`add_tensor("u",np.full(n,0x77,np.uint8),raw_shape=(1,18),raw_dtype=2)` の n=17,19 は登録前に ValueError、18 は GGUF shape [32,1] で全バイト一致。
- [ ] P で現行の異常 2 例が成功扱いになることを確認。ID 20 も同じ長さで同様に検査。
- [ ] `add_tensor_info` は既存の形状変換後に `math.prod(quant_shape_to_byte_shape(tensor_shape,dtype))` と `tensor_nbytes` を比較。整列分は含めない。外部入力の次元を Python int に直し、固定幅整数の積の折返しを防ぐ。
- [ ] P で正しい reshape、複数行、非連続入力、通常の浮動小数点を確認。不一致時は `self.tensors` と既存出力ファイルが不変。

## 完了確認

- [ ] Q1・Q2・Q4 で C を実行し、CTest 2 件と `ink_gguf_transcode_test: ALL PASS` を確認。全体は `python3 -B tools/ci_hardware_free_all.py --quick --changed-only`。ホストでの読み出し・復号一致から GPU 実行や高速化を推定しない。
