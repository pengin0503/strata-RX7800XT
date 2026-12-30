---
name: linux-power-cost
description: >
  Measure RX 7800 XT (gfx1101) and Ryzen 7 9700X power draw, thermal safety limits,
  and 31 JPY/kWh electricity cost (JPY/hour, JPY/1M tokens, tok/J) on Ubuntu 24.04.5 LTS
  + ROCm 10.2 using amd-smi --json/--csv and lm-sensors (sensors -j).
  消費電力、温度監視、サーマルゲート、電気代計算（31円/kWh）、tok/J 効率計測に使用。
---

# Linux Power, Thermal & Electricity Cost (`linux-power-cost`)

Use this skill whenever measuring wall power, thermal safety headroom, or `31 JPY/kWh`
inference cost on Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`gfx1101` + Ryzen 7 9700X).

## Thermal Safety Gate Ceilings (Hard Limits)

- **Ryzen 7 9700X (`k10temp`)**: `Tctl <= 90.0°C` ($T_{\text{jMax}} = 95\,^\circ\text{C}$)
- **9700X iGPU (`gfx1036`, display)**: `edge <= 80.0°C`
- **RX 7800 XT (`gfx1101`, headless compute)**: `edge <= 85.0°C`, `junction <= 105.0°C`, `mem <= 95.0°C`

Any reading above these limits causes `tools/rocm_power_thermal_cost.py` to exit with code `2`.

## Workflow

1. **Live Telemetry + Cost Report (default `31 JPY/kWh`, `65 W` system overhead)**:
   ```bash
   python3 tools/rocm_power_thermal_cost.py --live --tok-s <measured_tok_s> --jpy-per-kwh 31
   ```
2. **Offline / CI Dry-Run or Saved Capture**:
   ```bash
   amd-smi metric --json > /tmp/amd_smi.json
   sensors -j > /tmp/sensors.json
   python3 tools/rocm_power_thermal_cost.py \
     --amd-smi-json /tmp/amd_smi.json \
     --sensors-json /tmp/sensors.json \
     --tok-s <measured_tok_s> --jpy-per-kwh 31 --format markdown
   ```
3. **Log Results with Strict OS Tagging**:
   Always tag measurements as `[Linux-ROCm10.2-headless]` (`15872 MiB`) or
   `[Linux-ROCm10.2-display]` (`15360 MiB` fallback). For 2-GPU `--gpu2` runs, also log RTX 3060 (`sm_86`) power/VRAM via `nvidia-smi`.

## Guardrails

- Never run `amdgpu-install` or set `HSA_OVERRIDE_GFX_VERSION`.
- Never modify `engine/src/q4lite/*.cu` as part of telemetry runs.
