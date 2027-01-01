# 将来の GGUF で再利用できる演算を層ごとに見つける Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新しいモデルで既存の投影・正規化・FFN・ルーターをどこまで使えるかを、未解決の処理と一緒に初回読込時に示す。

**Architecture:** 実在するテンソルから薄いアダプターが層ごとの役割と演算順を復元する。投影は同じ入力表現と出力配置なら既存のバインダーへ渡し、後続の状態更新や非線形演算は個別に照合する。トークンごとの再判定は加えない。

**Tech Stack:** GGUF v3、C++23、Node.js、KFD と CUDA の既存実行計画

**Spec:** [共通取込](../specs/2026-12-31-generic-local-intake.md)・[共通化設計](../../MODEL_DEDUP_ARCHITECTURE.md)・[R22](../../research/RX7800XT_RTX3060_EXECUTION_PLAN_R22_2027_01_01.md)・[R23](../../research/RX7800XT_RTX3060_ENGINE_ARCH_R23_2027_01_01.md)

## Global Constraints

- 基準は `c7a475265`。以下は将来の組合せに向けた設計。既存モデルは差を一つずつ変えられる対照に使う。S×F は[採点基準](../../research/ENGINE_WORKER_DESIGN_2027_01_01.md)による推定。
- [モデル開放方針](../../../.agents/rules/model-openness.md)に従い、型やモデル名の登録を求めない。未知の意味は該当演算だけ未解決とし、既存の互換経路、導入済みで信頼できるローカルエンジンの候補を残す。
- [AGENTS.md](../../../AGENTS.md)の実機条件を維持。Swift・Glimmer の既存バインド、CUDA の `--gpu2`、明示したデバイスを保持する。CPU 参照は試験専用。新規高速化は実機採用まで既定 OFF。

## Review Focus

- D1　同じ名前・同じ行列形でも SWA、全域注意、再帰の状態更新を区別する。
- D2　意味が同じ別表記を受け取り、二つの候補が競合したら判別根拠を残す。
- D3　FFN の連結順と活性化が異なるとき、再利用できる投影を残す。
- D4　選択に使う値と加重和に使う値を分け、未知のバイアス位置を既定値に化けさせない。
- D5　見慣れない層番号・接尾辞・分割位置でも実物の形と識別子を追える。

## 実装範囲と照合

`engine/include/strata/common/model_recipe.hpp` に共有する意味だけを追加し、`engine/include/strata/core/family_layout.hpp` の `layer_tensors` と `check_gguf_layout` に接続する。D1〜D3 の MF は `engine/tests/core/model_family_test.cpp`、実ファイル作成は同階層の `gguf_fixture.hpp`。D4 と D5 は独立。新しい共有処理は共通化設計 §7 に記載する。各項目の Red と Green で同じコマンドを実行する。

```bash
T=$(mktemp -d)
# MF
g++ -std=c++23 -O0 -Iengine/include -Iengine/src engine/tests/core/model_family_test.cpp -o "$T/mf" && "$T/mf"
# NE
g++ -std=c++23 -O0 -Iengine/include -Iengine/src -Iengine/src/nemochonk engine/src/nemochonk/tests/test_gguf_upstream_schema.cpp -o "$T/ne" && "$T/ne"
# JS
node --test app/host/tests/local-models.test.mjs
```

未知の接頭辞でも、D5 の観測結果から実名と候補役割を対応付ける。D1〜D4 の最終照合には C++ 側が同一成果物の全 shard から読んだ寸法・実際の物理形式・メタデータを使う。既存の専用ローダーが扱わない組合せでも、部分的な演算の候補を報告する。

調査時に既存 MF は `ALL PASSED`、NE は `PASS: test_gguf_upstream_schema`。以下の反例は別の一時プログラムで再現した。新しい試験名・関数は提案。GPU の誤実行や処理時間を観測したものではない。

---

### D1　同名同形の QKV 投影を共有し、SWA と再帰を区別する　9×5=45

`family_layout.hpp:99–131,161–179`。1層・周期8の密な注意で `layer_kind(g,0)==Gdn`、`g.n_gdn_layers()==1`。一方 `engine/src/plamo3/plamo3_config.hpp::is_full_attn(0)` は false で、その層は局所注意。現行の専用テンソル表はこの共通判定を迂回する。次のアダプターがそのまま共通判定を使う場合に誤る。

- [ ] MF に `same_qkv_different_consumers` を追加。隠れ幅256、Q 2頭、KV 1頭、頭幅64なら Q/K/V 幅は128/64/64。別の再帰層は状態幅64、K 1頭、V 2頭、畳み込み入力幅256。両方の `attn_qkv.weight` が `[256,256]`、後段はそれぞれ `SlidingWindow` と `Gdn` と検査する。
- [ ] Red で上記の誤分類を確認。8層目の全域注意、局所と全域が非周期に並ぶ明示列、従来の GDN 3層＋注意1層、独立した MTP 末尾を対照に加える。
- [ ] `engine/include/strata/core/geometry.hpp` と `family_layout.hpp` で周期の用途を区別し、`resolve_attention(const ModelGeometry&, int64_t layer) -> std::optional<common::AttentionKind>` を追加。層別指定があれば優先し、局所幅・RoPE の範囲と基数・Q/K 正規化・ゲート・状態の形式はアダプターが渡す。GDN 数は実際の再帰層から数える。既存の定数式の経路を保ち、明示列は観測済みの層数で扱う。未知の組合せで `LayerBlockRecipe` の初期値を答えにしない。
- [ ] Green で各層種別と数を照合。別の演算試験で `engine/include/strata/common/gfx1101_projection.hpp::bind_row_projection` に検証済み Tile16、wire 12、N=K=256、M=1、模擬 `bank.q4k=7` を渡す。両方で同じ投影候補7、後段は片方だけ畳み込み。raw と未解決シンボルではこの候補なし。診断には層・入力役割・投影・後段の不足を別々に出す。

### D2　正規化の別表記を処理順に基づいて解決する　8×4=32

同梱の `engine/third_party/strata-llama/src/models/plamo3.cpp:50–53,150–170` は接尾辞を渡さず、同じツリーの `llama-arch.cpp:458,462,1016` から `post_attention_norm` と `post_ffw_norm` が得られる。共通表は `attn_post_norm.weight` と `ffn_post_norm.weight` を要求する。別名を全モデルに広げると残差の加算前後を取り違え得る。

- [ ] MF の `post_norm_role_aliases` に D1 の密な1層、FF幅128、語彙4、埋め込み共有を用意。F32 で大域2本、層内10本を独立に記述し、上記の接尾辞なし2本を入れる。既存表から正解を生成しない。
- [ ] Red で `geometry_from_gguf` が成功し、`check_gguf_layout` が `missing blk.0.attn_post_norm.weight` を返すことを確認。調査時に2本だけ既存名へ差し替えた対照は成功。
- [ ] `family_layout.hpp` に `resolve_role(const GgufModel&, std::span<const std::string> names) -> std::vector<std::string>` を置き、同じ演算順のレシピが宣言した別名だけを全 shard で照合。照合済みの実名を範囲検査、`named` と消費側で共有する。双方が存在し意味を一意に決められなければ、新しい自動対応だけを保留する。
- [ ] Green で両表記それぞれ12本を照合。幅255、欠落、競合、残差加算後に正規化する別レシピを区別する。分割にまたがる正常例と従来の完全なテンソル表も通す。

### D3　結合 FFN の出力順に合わせて既存 SwiGLU を使う　9×4=36

`family_layout.hpp:128` の `ffn_up.weight` は幅2F。別々の Gate と Up を持つ `engine/src/glimmer/glimmer_e2e_runner.cpp` や、偶奇で分ける形式もある。`engine/src/plamo3/plamo3_gfx1101_kernels.hpp::ref_swiglu_packed_f32` で差を確認した。

- [ ] MF の `ffn_split_and_interleaved` で Gate=[1,2]、Up=[−1,3] を別々、前半・後半、偶数・奇数の3通りから読み、全て `[-0.731059,5.28478]` に絶対誤差 1e-5 で一致させる。
- [ ] Red で `[1,-1,2,3]` を直接 packed 参照に渡すと `[1.46212,-0.806824]`。逆順、GeGLU、順序不明を加え、同じ個数での誤採用を検出する。
- [ ] `model_recipe.hpp` に `GateUpOrder` と `gate_up_views(GateUpOrder, uint64_t width) -> std::optional<GateUpViews>` を追加。出力要素単位で各入力の元テンソル番号、開始、歩幅、長さを持つ。2F の算術と実範囲を検査し、アダプターが定義した順を使う。重みの量子ブロックにこの歩幅を適用しない。
- [ ] `family_layout.hpp` の FFN 役割解決に接続。前半 Gate・後半 Up で SwiGLU の場合に既存 packed 演算を選ぶ。分離型は既存の分離入力演算へ。偶奇型は歩幅を扱える実装だけを候補にし、非対応なら不足演算を出す。Green で3通りの参照値、異なる行を含む2行入力、融合不可でも投影が残ることを照合する。

### D4　MoE の選択バイアスをスキーマから演算まで維持する　9×4=36

`engine/src/nemochonk/` の `nemochonk_gguf_upstream_schema.hpp:84` は `Invalid=0, Logit=1, Score=2`、`nemochonk_wide_residual_shortcut.hpp:184` は `Logit=0, Score=1`。同一名前空間のため同じ翻訳単位で定義が衝突する。整数1で橋渡ししても意味が反転する。

- [ ] NE に両方を include し、`router_semantics_round_trip` を追加。スキーマの検証結果から `UpstreamRouterConfig` を作り、logits=[1,0]、bias=[0,0.5]、top_k=1、正規化あり、倍率1で `route_top10_upstream` を呼ぶ。
- [ ] Red で `multiple definition` を確認。参照側単体では logit が ID 0、score が ID 1、重みはともに1。
- [ ] `engine/include/strata/common/model_recipe.hpp` にスキーマの列挙と文字列変換を集約し、両ヘッダーは既存名で委譲。既存の外部表現には明示的に変換する。未知値を score に流さず、選択関数・バイアス位置・正規化・倍率が一致する場合にのみ当該ルーターを再利用する。選択と集約の演算順を保つ。
- [ ] Green で両 ID を検査。top_k=2 の重みは元の sigmoid を合計で割った値、同点は小さい ID 優先、未解決位置は参照候補なし。別の FFN や共有 expert の解決に波及しないことも照合する。

### D5　新しい層と役割を既存プロファイルの範囲外でも観測する　6×6=36

`app/host/server/gguf.mjs:133` の `nativeRoles` は既存プロファイル用の抜粋。小型 GGUF で `blk.51.attn_q.weight` は1件、層52、層0の `attn_qkv.weight` と `ffn_gate_up_exps.weight` は各0件。53層宣言の別ファイルでも、任意の新役割を足した5本中1本だけを保持した。取込自体は成功する。この抜粋を新規モデル全体の演算一覧に転用すると欠落する。

- [ ] JS の `app/host/tests/local-models.test.mjs` で `writeRawGGUF` を使い、未知の接頭辞、53層宣言、上記4件に任意の新しい役割を加える。各形状・型・実名が1回だけ観測されることを検査。
- [ ] Red で既存抜粋のみでは1件。初回とキャッシュ済みの両方、2 shard の後半だけにある役割も確認する。
- [ ] `readGGUF(file,names,observe)` に任意の `observe({name,type,shape})` を追加し、既存の先頭ディレクトリ走査に接続。再走査時は呼ばない。`app/host/server/local-models.mjs::inspectGgufSet` で観測時だけ集計キャッシュを外し、再帰的な別名解決と各 shard に中継。呼出側は shard 識別子も付け、全体の整合・同一性確認後にだけ結果を公開する。
- [ ] Green で5件を照合。順序が異なるディレクトリの再走査で重複せず、後半破損時は部分結果を公開しない。通常プレビューで全形状を保持せず、既存の高速経路選択は不変。層数宣言だけの領域確保、JS 側での演算可否の再実装を避ける。

## 実装後の判定

- [ ] 各変更ごとに対応する試験、`python3 tools/check_kernel_dedup.py`、同 `--check-env-hygiene`、`python3 tools/ci_hardware_free_all.py --quick --changed-only` を実行。既存成功例と新規候補数、未解決の層・役割・理由を記録する。
- [ ] 新しい組合せを実行する際は同じ重み・トークナイザー・入力位置で最初の相違層、出力 ID、参照 logits を照合。認識、実行可能、初回正答、実測高速を別々に記録する。実機では物理 GPU と実際の呼出経路を確認し、同じ短文・長文の実入力長、TTFT、prefill、後半 decode、品質と安定性を比較。未測定欄は不明とする。
