# External references (performance-first)

調査日: 2026-12-26。互換性・手軽さ重視のものは除外し、性能の天井で選んだものだけを載せる。
リポジトリ名と主な有用点のみ。詳細は各リポジトリを直接調査すること。

## Multi-GPU inference (performance)

- turboderp-org/exllamav3 — 消費者向け tensor parallel / expert parallel、EXL3、CPU expert offload。native backend は P2P なしでホストメモリ経由 reduce。CUDA と ROCm (RDNA wave32) の両方の素材が同一リポジトリにある。2x3060 実測で TP decode は layer split 比 1.66 倍。
- theroyallab/tabbyAPI — ExLlamaV3 の公式サーバー。
- phoenixhaxor/exllamav3-rocm-moe — RDNA3 向け ExLlamaV3 ROCm MoE offload フォーク。
- Niko1221/Strata — 上流。layer split、Main/Helper 役割、カード別 expert cache、2 枚目を expert coprocessor にする peer mode の実測。
- sgl-project/sglang — MoE expert parallel、prefill/decode 分離、RadixAttention の大規模実測。
- ModelTC/LightLLM — DeepSeek/Qwen MoE 特化。DeepEP/DeepGEMM、fused MoE Triton、TP/DP/EP。
- InternLM/lmdeploy — TurboMind (FasterTransformer 系 C++/CUDA)。mixed-precision pipeline、custom all-reduce。
- kvcache-ai/ktransformers — MoE expert 配置・deferral・CPU/GPU 協調。SGLang 統合で複数 GPU attention + expert parallel。
- NVIDIA/TensorRT-LLM — 単一リクエスト latency の参照材料 (NVIDIA 専用)。
- vllm-project/vllm — serving throughput 型。ROCm AITER attention の AMD 側カーネル材料。

## RDNA3 / gfx1101 optimization

- StillDeadcode/radiance — libr3d: gfx11 専用 WMMA カーネルライブラリ。16x128 retile、w2a8/w4a16/w5a16/w8a8/mxfp4a8 量子化 GEMM、grouped MoE、VGPR 予算 shape 別 autotune、tune cache。
- dai8647/RedStrata — RX 7800 XT 実機の最適化集。v_dot2_f32_bf16 + LDS LUT (MoE kernel -26.7%)、split_hot 3-kernel 化、gfx1101 hipBLASLt calibration。
- TwelveNights/SageAttention-rocm — INT8 QK + FP16 PV 手書き HIP attention。7800 XT 実測 53-56 TFLOP/s。
- Comfy-Org/comfy-kitchen — hipBLAS 非依存の WMMA 量子化 GEMM 群、AWQ GEMV、fused RMSNorm+RoPE。
- jdominick05/caminus — 単一 persistent launch decode megakernel、register 予算付き persistent module、PCIe P2P tensor parallel。AGPL (再実装材料)。
- Azcar15/Arcan — 4-launch persistent megakernel、zero spill、Infinity Cache (MALL) tuning、2 段 LM head。
- BlivionIaG/hix2 — ROCm runtime なし /dev/kfd 直叩き、AQL graph、decode megakernel、P2P TP。
- charlie12345/ROCmFPX-Engine — pre-swizzled 量子化形式、RCCL tensor parallel (RDNA3 未実測)。
- amarbarosys/mojo-baro — Mojo 製 RDNA3 カーネル群、persistent megakernel verify window、launch gap 計測記録。

## Notes

- 配布パッケージ同梱の hipBLASLt tuning table に gfx1101 用が無い (gfx1100/gfx1151 のみ)。自前 calibration で二桁 % の差が出た実測あり。
- Strata PR #313 (RDNA3 WMMA prefill) は calibrated hipBLASLt table 比 prefill +10-27%。
- decode に WMMA を使うと長文脈で VEC/TILE に負ける実測あり。prefill は WMMA、decode は dot2/GEMV 系。
- llama.cpp 系は評判のため候補の中心に置かない (pen 方針、2026-12-26)。
