# Glimmer Desktop Prefill Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal**　デスクトップで Glimmer の 256K と短文向け設定を選んでチャットできるようにする。

**Architecture**　KFD がタイルの選択と実設定の報告を担当する。アプリはサーバーを起動し、応答をもとにチャット接続とモデル画面を更新する。

**Tech Stack**　C++23、ROCm 10.2、PCRE2、Node 24、React、Tauri

**Spec**　[設計と採用条件](../specs/2026-12-27-desktop-prefill-design.md)

## Global Constraints

実機は Linux ヘッドレス。RX 15872 MiB、スワップ 0 B、Needle 3/3、同じ入力の KLD ≤ 0.006。CUDA Graph は実験に限定する。

## Review Focus

- 短い余りで不要な切り上げを避ける。
- 同じ幅で最後の行が変わっても正しく予測する。
- KV 容量不足や圧縮時の既存経路を維持する。
- 配布ディレクトリからの起動で HSACO を見つける。
- 起動に失敗したプロセスを稼働中と表示しない。

### 1. KFD

- [x] engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp に 365 行、257 行、容量不足と状態 JSON のテストを追加し失敗を確認。
- [x] kfd_pf64_prefill.hpp で幅と容量から最終タイルを決定。strata_glimmer_kfd.cpp では GTT の最終射影アドレスを毎回更新し、kfd_http_server.hpp の状態に実設定を含める。
- [x] CMake の test_kfd_wave_abcd_ports と test_kfd_native_cxx23、実機の 26 境界と実用 12 件、全語彙と Needle を実行し、条件を通った変更をコミット。

### 2. Desktop

- [x] app/host/tests/glimmer-launcher-rx7800xt.test.mjs でパッケージ起動、接続情報、異常終了を再現。
- [x] app/host/server/glimmer-launcher.mjs で実行ファイルと HSACO を解決し、実設定で接続を登録。app/host/src/components/GlimmerLocalCard.tsx に稼働状態を反映。
- [x] Node テスト、npm run typecheck、npm run build を実行。配布用ホストを更新し、隔離したデータ領域でチャットと停止を確認。記録と短縮 CI を確認しコミット。

[実機結果と確認範囲](../../bench-results/kfd-desktop-prefill-20261227/README.md)
