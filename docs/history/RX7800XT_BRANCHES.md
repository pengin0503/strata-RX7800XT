# RX 7800 XT 旧ブランチの履歴索引

既定ブランチ `rx7800xt-opt` の統合直前のコミットは `bcab60a988d8b161fcfe9371c948b0633c69af91`。
下記の全先端を Git の祖先として保存した。統合時のファイル変更はこの索引のみ。
実験コードの有効化や性能の再検証は行っていない。

件数は統合直前の既定ブランチから到達できなかったコミット数。系列間の重複を除くと合計 298 件。

| 旧ブランチ | 最終コミット | 件数 | 主な内容 |
| --- | --- | ---: | --- |
| `arch/decode200-wave1-wave2` | [36528fc07f](https://github.com/pengin0503/strata-RX7800XT/tree/36528fc07f2bae594959390a4b494e2fb4d5badf) | 1 | Decode200 Wave 1/2 の GDN、MoE、KV と検証ツール。現行側でも同じ領域が大幅に変更されている。 |
| `codex/nemochonk-kfd-mixed` | [78a9d7aef0](https://github.com/pengin0503/strata-RX7800XT/tree/78a9d7aef01e0df80eb19858216fce8636999562) | 10 | NemoChonk Nano の GGUF ブロック寸法・範囲検査、40 ブロックの対応付け、RX と RTX の専門家配置。docs/NEMOCHONK_KFD.md を参照。現行の HiSparse KV 拡張は別系統。 |
| `feat/rx7800xt-gemma4-opt` | [54afac9812](https://github.com/pengin0503/strata-RX7800XT/tree/54afac9812b1227f67d61a44ef0db8eb92f86fb4) | 8 | Gemma 4 の head512 attention、KV リング、PLE、MoE と実行スクリプト。docs/README-GEMMA4-RX7800XT.md を参照。 |
| `feat/rx7800xt-minicpm5-opt` | [363032fc27](https://github.com/pengin0503/strata-RX7800XT/tree/363032fc275a9204b4a9e39adb16a85272ee533e) | 25 | MiniCPM5 の WMMA、専門家の配置、階層型 KV、投機実行。docs/MINICPM5_RUNTIME_WIRING_GUIDE.md を参照。 |
| `feat/rx7800xt-nextgen-consolidated` | [6966cdc825](https://github.com/pengin0503/strata-RX7800XT/tree/6966cdc825d912c929c44cfdadfed9032a4b7eef) | 5 | Glimmer カーネル、ReasoningGuard、アプリ連携と Lean 証明。既定側にも同名の実装と後続修正がある。 |
| `main` | [8db8753d55](https://github.com/pengin0503/strata-RX7800XT/tree/8db8753d55850a1e36cf61db19faf8f08fa90f30) | 10 | 旧上流の Inkling 0.1.71 向け CUDA・RTX 5090 最適化、スケジューラ、設定登録。 |
| `perf/consolidated-host-opt` | [7f0c44c703](https://github.com/pengin0503/strata-RX7800XT/tree/7f0c44c7038c80528365b804bfc61bccd5c69151) | 0 | ホスト最適化。統合前から既定ブランチの祖先。 |
| `phone/20261215-candidate` | [60088a6bfc](https://github.com/pengin0503/strata-RX7800XT/tree/60088a6bfcd1131bf21a0064f27a6f528cefccfd) | 1 | Swift の端末上の検証記録のみ。GPU 実測なし。 |
| `sync-engine-gfx1101` | [d1c309c7f4](https://github.com/pengin0503/strata-RX7800XT/tree/d1c309c7f4b9decaef077de32be983ab61caf815) | 194 | 単独構成の Sync エンジン。両 sync-opt 系列の共通祖先。 |
| `sync-opt/all` | [14d327c062](https://github.com/pengin0503/strata-RX7800XT/tree/14d327c062a2268825b687f189968bf1d538871f) | 236 | Sync の RDNA3 実装、TQ LUT、Looped アダプターの統合版。ルート直下に独自のビルド構成がある。 |
| `sync-opt/gfx1101-v2` | [2273c911ca](https://github.com/pengin0503/strata-RX7800XT/tree/2273c911ca9baced1a8e773d43a89c905f75fa3b) | 195 | Sync 系列独自の patches/gfx1101_v2_batch1.patch。sync-opt/all の先端には含まれないコミット。 |
| `verify/wave10-to-wave15-rx7800xt` | [51694fa0e7](https://github.com/pengin0503/strata-RX7800XT/tree/51694fa0e71ec5016d34bae1b425fd81004df5f3) | 1 | Qwen4 の bench-results/run_opt_sweep_all.py と sweep_all_ARMS.md。旧構成向けの計測手順。 |

## 旧版の確認

履歴全体を取得したクローンで、旧先端を直接指定できる。以下は NemoChonk の例。
統合後の HEAD では旧先端も祖先になるため、分岐後の差分には統合前の SHA を指定する。

```sh
git show 78a9d7aef0:docs/NEMOCHONK_KFD.md
git diff --stat bcab60a988...78a9d7aef0
git archive --format=tar -o nemochonk-source.tar 78a9d7aef0
```

旧ブランチ名を参照していた外部連携では、現行版には `rx7800xt-opt`、旧版の固定参照には表のリンク先の SHA を使う。
