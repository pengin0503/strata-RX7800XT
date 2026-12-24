# Strata SOTA Profiles A/B Benchmark Report

- **Timestamp (UTC)**: `20261212T100343Z`
- **Binary**: `/home/pengin0503/Strata/build-linux-gfx1101/strata`
- **Model**: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix`
- **Detected dGPUs**: `1`
- **Enforced Invariants**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_ZERO_SSD_PASS=1`, `STRATA_GDN_LINEAR_ONLY=1`

| Arm | Status | Decode (tok/s) | Decode Delta | Prefill (tok/s) | Prefill Delta | TTFT (ms) | TTFT Delta | Peak VRAM (MiB) | VRAM Delta | 0-SSD Check |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BaselineOff` | ERR(2) | N/A | baseline | N/A | baseline | N/A | baseline | 588.5 | baseline | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtLowLatency` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800Xt1MContext` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtLoraBoost` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `AgenticToolCallJson` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800XtWave6Max` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
| `Rx7800Xt1MWave6Ultra` | ERR(2) | N/A | N/A | N/A | N/A | N/A | N/A | 588.5 | 0.00% | FAIL(in=0,out=0,maj=0,env=FAIL(SwapTotal=8388604kB)) |
