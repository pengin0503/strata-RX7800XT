# RX 7800 XT (gfx1101) ステートレス・リレー最適化プレイブック

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 当時の提案として保存。記載の変更禁止パスは現在無効、エンジン凍結パスは設けない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

## 目的

Paradigm の Swarm Scaling Laws（ステートレスなコードのみのリレーで単一エージェントの局所解固着を打破する手法）と、超高速な検証フィードバックループの考え方を、`strata-RX7800XT`（`rx7800xt-opt`）の C++ / KFD Native / デスクトップ結合開発に適用するための運用手順書です。

- **本命（GPU / KFD カーネル層）**: 言語往復リライト（Rust ↔ Blood 等）ではなく、**C++ / KFD のまま「1〜2秒の単体検証ハーネス」＋「ステートレス書き直しリレー」**を回す。
- **補助（CPU 状態機械・スケジューラ層）**: 必要に応じて Blood / Rust の型検査・プロパティベーステスト・モデル検査でエッジケースを潰し、検証済み設計を本番コードへ反映する。

---

## 1. 本命: C++ / KFD Native 向けステートレス・リレー最適化

### Step 1: 検証ループを 1〜2 秒のマイクロハーネス化する

30B モデルのフル推論を毎回回すと反復速度が落ち、エージェントの試行回数が稼げません。最適化に入る前に、以下を 1 コマンド（数秒以内）で完結する単体ハーネスを用意します。

1. **差分ビルド**（対象カーネル／単体テストバイナリのみ）
2. **厳密パリティ検証**（リファレンス実装との数値一致チェック: FP16 / IQ3_S / KV-2bit 等の許容誤差）
3. **単体マイクロベンチ＋PM4 プロファイル取得**（帯域・実行時間・レジスタ/占有率ボトルネックの定量出力）

### Step 2: 局所解に入ったら会話履歴を捨ててリレーする

同じセッションで 2〜3 回試行して実測値が伸びなくなったら、そのセッションを続けず **ステートレス・リレー** に切り替えます。

- **引き継がないもの**: 失敗した試行錯誤の会話履歴・途中の推論ログ（局所解への固着原因になるため）。
- **引き継ぐもの（最小リレーパケット）**:
  1. 対象ファイルと現行実装（または対象関数）
  2. ハード制約（`gfx1101` / 16 GB VRAM / 15,872 MiB 上限 / ROCm 10.2 / 0-HIP・0-ROCr KFD Native）
  3. **変更禁止パス**: `engine/include/strata/`、`engine/src/{mix,split,inkling2}/`
  4. 現行ベースライン実測値と PM4 プロファイル上のボトルネック
  5. 1〜2 秒で回るパリティ検証＋マイクロベンチの実行コマンド
  6. 既知の棄却実験リスト（`docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md` の該当項目）

### Step 3: 言語往復の代わりに「最適化の視点」を往復させる

Rust ↔ Blood の往復が効くのは「別の表現制約に強制変換することで既存構造への執着を切る」ためです。GPU カーネルでは言語を変える代わりに、リレーごとに以下の 2 視点を交互に当てます。

- **Pass A（アルゴリズム・データレイアウト視点）**:
  - タイル形状、Split-K、演算融合（Gate+Up+SiLU 等）、SWAR パッキング、メモリアクセスのコアレッシング見直し。
- **Pass B（RDNA3 / gfx1101 ハードウェア制約視点）**:
  - VGPR / SGPR 圧迫の削減、Wave32 占有率、LDS バンクコンフリクト回避、WMMA 命令スケジューリング、PM4 ディスパッチオーバーヘッド削減。

### Step 4: 採用・棄却の記録ルール

- **パリティ 100% 合格を絶対条件**とし、パリティを壊す高速化は採用しない。
- 有意な改善が出たら `docs/RX7800XT_MEASURED_LEDGER.md` に実測値を記録する。
- 効果が出なかった／悪化したアプローチは `docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md` に追記し、次のリレーでの再試行を防ぐ。

---

## 2. 補助: CPU 側ロジックへの Blood / Rust 検証の限定適用

Blood はプレアルファ段階の CPU / WASM 向け言語であり、AMDGPU / KFD カーネル本体には適用できません。適用対象は以下の **CPU 側の複雑な状態遷移・データ構造** に限定します。

- 投機的デコードのツリー管理（`--dflash2 tree32` 系の木探索・検証ロジック）
- KV キャッシュのページ／ブロック管理
- デスクトップホスト（`app/host/server/`）のプロセス起動・状態遷移・モデル検出ロジック

### 運用方針

1. 本番ランタイムへ直接組み込まず、**仕様検証用の軽量プロトタイプ**としてのみ使う。
2. モデル検査やプロパティベーステストで到達可能な異常状態・エッジケースを網羅的に洗い出す。
3. 不変条件が確認できたロジックだけを本番の C++ / Node.js 実装へ反映する。

---

## 3. ステートレス・リレー用ハンドオフテンプレート

別セッションまたは別モデル（GPT-6.3 Astra 等）へ渡す際は、以下をそのまま埋めて渡します。

```markdown
# Stateless Relay Packet

## Target
- File / Kernel: <対象ファイル・関数名>
- Goal: <例: PF64 実行時間を X ms -> Y ms 未満に短縮、パリティ維持>

## Hard Constraints
- Target GPU: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM, 15,872 MiB cap, Linux ROCm 10.2)
- Runtime: KFD Native (0-HIP / 0-ROCr)
- Forbidden paths (DO NOT MODIFY):
  - `engine/include/strata/`
  - `engine/src/mix/`
  - `engine/src/split/`
  - `engine/src/inkling2/`

## Current Baseline & Bottleneck
- Baseline metric: <現行の実測値>
- PM4 / Profiler finding: <帯域律速 / LDS競合 / VGPR圧 / ディスパッチ律速など>

## Relay Perspective for This Turn
- Focus: <Pass A: アルゴリズム・レイアウト再設計 / Pass B: RDNA3 ハードウェア制約最適化>
- Instruction: 既存実装の微修正に固執せず、制約とパリティを満たす範囲で構造から書き直してよい。

## Fast Verification Command (Must Pass)
- Parity + Micro-bench: `<1〜2秒で終わる検証コマンド>`

## Do Not Repeat (Rejected Experiments)
- <`docs/RX7800XT_REJECTED_EXPERIMENTS_SSOT.md` から該当する失敗済みアプローチを2〜3行抜粋>
```
