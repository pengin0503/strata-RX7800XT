# Strata 100% Model-Agnostic Universal Profiles A/B Benchmark Report

- **Timestamp (UTC)**: `20261212T095754Z`
- **GPU Topology**: `Single-GPU (RX 7800 XT 16 GiB)`
- **Detected dGPUs**: `1`
- **Binary**: `/home/pengin0503/Strata/build-linux-gfx1101/strata`
- **Model**: `/home/pengin0503/models/Qwen4-35B-A3B-PR20/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf`
- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`, `STRATA_ALLOW_SSD_KV_SPILL=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset
- **Model-Agnostic Scope**: Dense / MoE / Hybrid GGUF (ZERO MoE/GDN/MLA/Softcap flags)

| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD PASS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BaselineOff` | ERR(2) | N/A | baseline | N/A | baseline | N/A | baseline | 849.0 | baseline | FAIL(in=0,out=0,maj=69,env=FAIL(SwapTotal=8388604kB)) |
| `UniversalFast` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 849.0 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `UniversalLongCtx` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 710.7 | -16.29% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
