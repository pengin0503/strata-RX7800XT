# Desktop Model Picker Implementation Plan

> **For agentic workers**　Use superpowers:executing-plans or superpowers:subagent-driven-development.

**Goal**　一覧で選んだモデルをそのまま読み込み、新しいチャットで使う。

**Architecture**　ホストが既存のメタデータ検査で読み込み先と候補を返し、画面が候補に対応する設定を表示する。専用起動と汎用の準備処理はそれぞれ既存の実装を使う。

**Tech Stack**　Node 24、React、TypeScript、Tauri、Linux KFD

**Spec**　[モデル選択画面の統合](../specs/2026-12-27-desktop-model-picker-design.md)

## Global Constraints

モデルと個人設定を保護する。2枚構成は256K、単体は32K。通常のチャットは明示操作で開く。

## Review Focus

名前変更済みの GGUF、複数の本体が入ったフォルダー、後半のない分割ファイル、選択変更中の古い応答、起動済みモデルと選択中のモデルの違いを確認する。

### 1. 判定と一覧

- [ ] app/host/tests/desktop-model-picker.test.mjs にメタデータ、分割、ドラフト、破損、複数候補と汎用フォールバックのテストを追加し、Node で失敗を確認する。
- [ ] app/host/server/desktop-model-picker.mjs に desktopModels(items) と previewDesktopModel(path, nativePreview) を実装する。index-routes-core.mjs と rx7800xt/router.mjs で専用判定と一覧を接続する。単体の Glimmer は実パスを返し、候補が複数なら選択肢を返す。
- [ ] Node テストと実 GGUF で専用判定と既存形式を確認しコミットする。

### 2. 読み込みとチャット

- [ ] app/host/src/components/NativeLocalModel.tsx と GlimmerLocalCard.tsx の旧画面で選択した IQ3_S が拒否される状況を配布ホストで確認する。
- [ ] 一覧、対応する設定、読み込み操作を統合する。応答の順序を保護し、日本語の案内は一度だけにする。起動中は実ファイルを表示し、切替、停止と新しい会話の操作を提供する。
- [ ] 型検査、ビルド、Node 回帰テスト、配布ホストのセルフテスト、実機での選択・読み込み・チャット・停止、狭い画面を確認する。結果と変更をコミットする。
