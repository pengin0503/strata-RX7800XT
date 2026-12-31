# RDNA3 + Ampere 外部高速経路の組合せ・実機採否

狙いは2つの外部エンジンを別々に起動することではなく、既存Strataの実行契約へ互換な技術を集約し、同じモデルをRX 7800 XT（gfx1101/Wave32/60 CU/16 GiB）とRTX 3060（sm_86/28 SM/12 GiB）の各カードで効率よく分担すること。外部の24 GiBカードを前提とした最大常駐率や速度は保証しない。Gen3 x4の実効約3.2 GB/sは別々のVRAM間の転送予算であり、VRAM帯域の合算やAMD↔NVIDIA P2Pを仮定しない。

移植元の固定SHA、ライセンス、既存技術との重複、非互換のため見送った機能は以下の設計に記録した。

- [RDNA3: Scoria・RDNA-FAST・Caminus・hipEngine](../superpowers/specs/2026-12-31-rdna3-scoria-adaptation.md)
- [Ampere: llamAmpere・ZeusLLM・basalt-ampere・Marlin](AMPERE_RTX3060_EXTERNAL_REUSE_2026_12_31.md)

## 配線済み候補の実機比較順

候補はすべて既定OFF。対象バイナリ、同一モデル/量子化、drafter、prompt、ctx、出力上限、GPU分担、samplingを固定。既存の最速実測設定を対照にし、KLD/確定トークン/Needle/長文品質とスワップ・意図しないSSD spill 0を先に検査する。個々のARMの計測結果がない段階で組合せを昇格しない。

| 経路 | 実際に適用する候補 | 比較対象 |
|---|---|---|
| Glimmer KFD DFlash2（RX） | `STRATA_GLIMMER_DF2_SORTED_MERGE=1` | 既存Top16 merge、同一の候補ID・スコア、verify latency |
| Glimmer KFD PF128（RX） | `STRATA_KFD_PF_CU_TAIL=1` | 同一形状の既存narrow/wide WMMA、短文/長文PF |
| Glimmer KFD CUDA FFN（RTX） | `STRATA_CUDA_SM86_FUSE_Q45_M1=1` | 混合Q4_K/Q5_K M1、投機なしのdecodeと転送待ち |
| Glimmer KFD CUDA FFN（RTX） | `STRATA_CUDA_SM86_CP_ASYNC_MT1=1` | 同じMT=1 FP16入力、Verify16/32・PF shape、spill/occupancy |
| HIP native（RX） | `STRATA_RDNA_FAST_MMVQ_ROWS1=1` | 対応する低列Q4_0/Q5_0/IQ4/Q8のみの既存2-row launch |
| HIP CUDA PLE（RTX） | `STRATA_CUDA_SM86_PLE_COMPACT=1` | mixed resident/locked tailのみ、raw/F32品質、転送bytes・PF/Decode |
| CUDA DFlash2 drafter（RTX） | `STRATA_CUDA_SM86_DF2_PACKET=1` | H2D 3→1・D2H 2→1、payload・selector・graph同等、短文/長文のround latency |

Glimmer KFD系の単独フラグ比較に配置専用の `--require-matched-speed` を使わない（環境フラグ同一性を要求するため）。DFlash2 sorted merge は再ビルドしたKFDバイナリで、同じ全条件のA/B両方に `--observe-flag STRATA_GLIMMER_DF2_SORTED_MERGE` を追加してOFF=0／ON=1で計測し、下記で確認する。

```sh
python3 tools/kfd_unified_bench.py --compare-ab A.json B.json --require-flag-speed STRATA_GLIMMER_DF2_SORTED_MERGE
```
この比較は他の環境変数全部・バイナリ/HSACO/重み・実配置・フラグ・トークン/品質・投機ラウンド数に加え、成功したneural IB数が同一であること、ON側だけ実行採用されたことを要求する。起動時 active ログやCopyOnlyだけでは不可。PF_CU_TAILも同じ方法（フラグ名を `STRATA_KFD_PF_CU_TAIL` に変更）で比較可能。成功したGPUフェンス・実際の全IB/KV-only prefix/実省略範囲を照合し、OFFとONの実eligible projection数の一致とONのみ採用を要求する。短文だけではPF128が選ばれないことがあるため `--variant prefill128 --long-prompt-file /path/long.txt --long-max-new 129` 等で実際に長い入力を加え、短文・長文の別々の速度を比較する。CUDA FUSE_Q45_M1、CP_ASYNC_MT1、FUSE_Q6_GU も対応する実行receiptを持つR6 CUDAビルドで同じ単一フラグ比較を行う。観測時のみ `STRATA_CUDA_SM86_RECEIPTS=1` を両側へ設定する。1プロセス1行の `[STRATA FLAG] <NAME> selected=<successful executions> eligible=<opportunities>` を要求し、成功グラフ再生を含む実行のみ、単なる構築は数えない。旧バイナリや欠測・eligible不一致に対して倍率を出さない。個別の勝ち候補だけを後で組み合わせる。候補すべてをONにしただけで性能が加算されるとはみなさない。HIP native/GGUF系ではMMVQ・PLEとCUDA drafterのうち、同じ実行経路に存在するものだけを同様に比較する。DFlash2 packetも他の高速化から独立に比較してから組み合わせる。FFNカーネルとPLEカーネルを違うモデル/バックエンドで測った速度は合算しない。測定の段階は既存board loop（smoke→短いA/B→full qualification）を使用し、フルビルド/本物のGPU速度は所有者の実機で確認する。
