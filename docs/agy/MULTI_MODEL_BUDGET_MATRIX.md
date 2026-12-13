# RX 7800 XT (16 GiB VRAM + 32 GB DDR5-5600) マルチモデル予算・適用マトリクス

- **最終更新**: `2026-12-10`
- **目的**: 主力の `Qwen4-35B-A3B-mix-s` に加え、ユーザーが将来利用予定の **次期 `Qwen4-Flash`（MoE）** および **27B Dense クラス** を RX 7800 XT（Display 安全天井 `14,848 MiB` / iGPU ケーブル差替 Headless `15,360 MiB`）＋ 32 GB DDR5-5600 でどう収めるかの物理予算整理。

## 1. モデル別 VRAM / RAM / 0-SSD 設計マトリクス

| モデル区分 | 推奨量子化・サイズ目安 | 配置戦略（16 GiB VRAM + 32 GB RAM） | `0-SSD` 方針 | 期待帯域・ボトルネック |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B-mix-s`（主力）** | `MIX1` (`12.44 GiB`) + `Q5_1` PLE (`14.31 GiB`) | 重み 100% VRAM 常駐 + PLE RAM 常駐 + `k8v4` KV | **厳守** | 16K prefill（現行 `1,788.6 tok/s`）が最大ボトルネック |
| **将来 `Qwen4-Flash`（MoE・RAM 収容版）** | 総容量 `<= ~40–42 GiB` 級の低ビット量子化 | 共有層・Attn/GDN・KV・高頻度エキスパートを VRAM (`<= 14.5 GiB`)、残りの冷エキスパートを DDR5-5600 RAM (`<= 26 GiB`) | **原則維持**（RAM 収容時） | DDR5-5600 帯域（~70 GB/s）＋ PCIe Gen4 x16（`iommu=pt`＋2 MiB THP が直結） |
| **将来 `Qwen4-Flash`（超大型・RAM 超過時）** | 総容量 `> 44 GiB`（初期高ビット版等） | 共有層＋KV を VRAM、残りは `mmap` / NVMe ストリーミング | **実用緩和（許容）** | NVMe 読出・キャッシュヒット率（`M3`） |
| **27B Dense クラス（例: 27B 密モデル）** | **`~3.2–3.5 bpw`（`10.8–12.2 GiB`）必須** | **100% VRAM 常駐** + `k8v4` KV（残り `2.6–4.0 GiB`） | **厳守** | 624 GB/s GDDR6 帯域支配（実効 ~35–42 tok/s、投機込み ~55–75 tok/s） |
| **27B Dense（`Q4_K_M` `~15.5–16.5 GiB`）** | VRAM 超過（部分 RAM オフロード発生） | 非推奨（Dense は全層毎トークン通過するため RAM 落ちで ~10–15 tok/s へ急落） | 厳守可だが低速 | DDR5/PCIe 律速 |

## 2. 将来 `Qwen4-Flash` にそのまま効く現行 Ubuntu 最適化

- **`iommu=pt` + 2 MiB HugePages (`THP`)**: `Qwen4-Flash` で冷エキスパートを 32 GB DDR5 RAM に置くハイブリッド構成になった場合、PCIe DMA 遅延と TLB ミス削減がそのまま decode 速度に直結する。
- **ケーブル差し替え Headless（`+512 MiB`）**: `14,848 -> 15,360 MiB` へ安全天井が広がると、27B Dense（`~12.2 GiB`）や `Qwen4-Flash` の VRAM 常駐エキスパート枠・長文脈 KV 枠に直接余裕が生まれる。
