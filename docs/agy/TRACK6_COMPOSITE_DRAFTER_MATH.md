# Track 6 実装ブループリント: 複合ドラフタ（MTP + Auto-SAM/suffix-v3 + DFlash2）コストモデル & `<think>` ループ防止

- **最終更新**: `2026-12-10`
- **対象ノード**: `N9_TRACK6_COMPOSITE_DRAFTER_AND_THINK_GUARD`
- **対象ファイル**: `engine/src/core/mtp.cpp`, `dflash2.cpp`, `verify.cpp`, `engine/src/spec/draft_policy.cpp`, `suffix_drafter.cpp`, `terminal/serve/thinking_budget_v2.py`

---

## 1. 複合ドラフタの採算（Break-Even）コストモデル

検証ステップ長 $K$、平均トークン受理率 $\alpha$ に対する 1 ステップあたりの期待受理トークン数：

$$E[\tau(K, \alpha)] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

ドラフト生成コスト $C_{\text{draft}}(K)$ とターゲット並列検証コスト $C_{\text{verify}}(K)$（ベースライン 1 トークン復号コスト $C_1$ で正規化）に対する正味高速化倍率：

$$S(K, \alpha) = \frac{E[\tau(K, \alpha)]}{C_{\text{draft}}(K) + C_{\text{verify}}(K)}$$

### 1.1 RX 7800 XT 向け動的ルーティング方針（`draft_policy.cpp`）
- **優先順位（低コスト順）**:
  1. **Auto-SAM / `suffix-v3`**: ホスト CPU/軽量ルックアップで $C_{\text{draft}} \approx 0$。コード補完・反復文・JSON 編集で高ヒット時は最優先採用。
  2. **MTP（Native Multi-Token Prediction）**: 追加 VRAM ほぼゼロ・軽量ヘッドで $C_{\text{draft}}$ が小さい。日本語・通常会話（ベースライン `97.41 tok/s`）の主力。
  3. **DFlash2**: 長い検証窓で威力を発揮するが、受理率 $\alpha$ が低い局面（高エントロピー日本語生成など）では $C_{\text{verify}}(K)$ 増大が赤字になりやすい。`rocm_verify_window_profiler.py` の実測カーブに基づき、**移動平均受理率 $\hat{\alpha}$ が採算ラインを下回ったら自動で $K$ を縮退（例: `K=6 -> 3 -> 1`）**させる。

---

## 2. `temperature > 0` 時の厳密なロスレス Rejection Sampling（`verify.cpp`）

サンプリング時（`temperature > 0`）に貪欲一致だけで受理すると出力分布が歪むため、以下の標準 Speculative Decoding ロスレス受理規則を厳守する：

1. 各ドラフト位置 $i = 1 \dots K$ について、ドラフト確率 $q_i(x_i)$ とターゲット確率 $p_i(x_i)$ を取得。
2. $r \sim U(0, 1)$ を引き、$r \le \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$ なら受理して次へ進む。
3. 最初に棄却された位置 $j$ では、残差分布
   $$p'_j(x) = \text{norm}\left(\max\left(0, p_j(x) - q_j(x)\right)\right)$$
   から 1 トークンをリサンプリングしてステップを終了する。
4. 全 $K$ トークン受理時は、ボーナス位置 $K+1$ を $p_{K+1}$ から通常サンプリングする。

---

## 3. `<think>` ループ防止ステートマシン（`thinking_budget_v2.py`）

長文思考や日本語推論で `<think>` ブロックが自己反復ループに陥るケースを防止する：

- **検知条件（OR）**:
  1. `<think>` 内の直近 128 トークンで、長さ 12–24 トークンの n-gram が **3 回以上連続反復**
  2. 思考トークン数が `thinkBudget`（Desktop スライダー設定値 `256–4096`）の上限に到達
- **安全回復アクション**:
  1. 強制停止せず、自然な締めトークン（`\n</think>\n`）を 1 回だけ注入して回答フェーズへ遷移させる
  2. KV / GDN 状態はそのまま整合性を保ち、`+512` / `2x` 延長ボタン押下時は次ターンまたは継続生成で予算を引き上げる
- **検証コマンド**: `python3 tools/rocm_verify_window_profiler.py` + `python3 tools/think_budget_sweep.py`
