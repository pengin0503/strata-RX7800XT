---
name: linux-profile
description: Profile AMD Radeon RX 7800 XT (gfx1101) HIP kernels on Ubuntu 24.04.5 LTS with ROCm 10.2 using Linux-native rocprofv3 kernel traces, llvm-objdump/readelf VGPR and flat-scratch spill audits, amd-smi and sysfs hwmon telemetry, and 31 JPY/kWh power-efficiency analysis.
---

# Linux ROCm 10.2 GPU Profiling (`gfx1101` / RX 7800 XT)

Use this skill on **Ubuntu 24.04.5 LTS + ROCm 10.2** (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`) to run the 4 Linux-native profiling workflows unavailable on Windows 11 WDDM.

## Prerequisites & Guardrails

```bash
export PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH"
rocminfo | grep -E "Name:|Marketing Name:"   # Expect gfx1101 / AMD Radeon RX 7800 XT
swapon --show                                 # Must be empty (strict 0-SSD invariant)
```

- Active target is **Ubuntu 24.04.5 LTS Linux-only** (`gfx1101` headless + RTX 3060 12 GB `sm_86` `--gpu2` 2-GPU hetero; profile RTX 3060 side via `nvidia-smi`/`nsys`).
- Linux VRAM ceiling: **`15872 MiB`** (`15.50 GiB`, active headless default with 9700X iGPU display) or `15360 MiB` (`15.00 GiB`, display-attached fallback).
- Runtime invariants: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_DRIVE_TEMP` unset.

## 1. Kernel Hotspot Breakdown (`rocprofv3`)

Replaces Win11's opaque `wait for rings` (~11.86–12.01 ms/round) with per-kernel GPU timings across all 40 layers of **Qwen4-35B-A3B** (GDN, QSA, MoE experts, `lm_head` + GPU LoRA, MTP) and **16K prefill**.

### Decode Verify Window Trace

```bash
OUT_DIR="build/profiles/$(date +%Y%m%d_%H%M%S)_decode"
mkdir -p "$OUT_DIR"

rocprofv3 \
  --kernel-trace --hip-trace --scratch-memory-trace --stats \
  --output-format csv pftrace \
  -d "$OUT_DIR" -o qwen4_decode -- \
  <strata_decode_cmd>
```

### 16K Prefill Trace

```bash
OUT_DIR="build/profiles/$(date +%Y%m%d_%H%M%S)_prefill16k"
mkdir -p "$OUT_DIR"

rocprofv3 \
  --kernel-trace --stats \
  --output-format csv pftrace \
  -d "$OUT_DIR" -o qwen4_prefill16k -- \
  <strata_prefill_16k_cmd>
```

### Optional Hardware PMC Counters on RDNA3 (`gfx1101`)

RDNA3 gates perfmon clocks in `auto` mode. Temporarily switch DPM level only for PMC collection, then restore:

```bash
CARD=/sys/class/drm/card1/device   # Verify card0 vs card1 via vendor 0x1002
echo profile_standard | sudo tee "$CARD/power_dpm_force_performance_level"
# run rocprofv3 with -i counters.yaml ...
echo auto | sudo tee "$CARD/power_dpm_force_performance_level"
```

### Hotspot Triage Checklist

1. Sort `*_kernel_stats.csv` by `TotalDurationNs` descending and bucket kernels into **GDN**, **QSA**, **MoE experts**, **`lm_head` + GPU LoRA**, and **MTP**.
2. Compare per-round sum against the **11.86–12.01 ms/round** baseline and verify **MTP <= 3.0 ms/round**.
3. Confirm `*_scratch_memory_trace.csv` has **0** unexpected scratch allocations/spills.
4. Open `*.pftrace` in Perfetto UI to inspect launch bubbles or host-sync gaps.

## 2. VGPR & Flat-Scratch Register Spill Audit

Enforces the **`0 B` flat-scratch spill invariant** on `gfx1101` (Wave32, 60 CUs).

### Compile-Time Spill Check

Add `-Rpass-analysis=regalloc` to HIP/clang++ kernel builds and verify zero spill/reload diagnostics for hot kernels:

```bash
cmake -B build-rocm -DCMAKE_HIP_FLAGS="-Rpass-analysis=regalloc"
cmake --build build-rocm -j"$(nproc)" 2>&1 | grep -iE "spill|reload|scratch" || echo "PASS: 0 compile-time spills"
```

### Binary / `.co` ELF & ISA Inspection

```bash
TARGET="build-rocm/<kernel_or_binary>"   # .co, .so, or ELF with embedded offload bundle

# 1. Check AMDHSA kernel metadata (private_segment_fixed_size must be 0)
readelf -n "$TARGET" | grep -E "amdhsa\.kernels|\.name:|private_segment_fixed_size|vgpr_count|sgpr_count"

# 2. Disassemble gfx1101 ISA and fail on any scratch_load / scratch_store
llvm-objdump --disassemble --mcpu=gfx1101 "$TARGET" > /tmp/gfx1101.isa
grep -nE "scratch_(load|store)" /tmp/gfx1101.isa || echo "PASS: 0 B flat-scratch spill"
```

- **Hard gate**: `private_segment_fixed_size == 0` and zero `scratch_load_*` / `scratch_store_*` instructions in GDN, QSA, MoE, `lm_head` + LoRA, and MTP kernels.
- Watch `vgpr_count` on Wave32: crossing occupancy thresholds degrades latency hiding across the 60 CUs.

## 3. Live Power, Clock, VRAM & Thermal Telemetry

Record synchronized GPU telemetry alongside every benchmark run.

### Option A: Strata Linux Telemetry Watcher (Preferred)

```bash
TELEM_CSV="build/profiles/telem_$(date +%Y%m%d_%H%M%S).csv"
bash tools/ROCM-TELEMETRY-WATCH-LINUX.sh "$TELEM_CSV" &
WATCH_PID=$!
# ... run benchmark ...
kill -INT "$WATCH_PID" && wait "$WATCH_PID" 2>/dev/null || true
```

### Option B: Live `amd-smi` Monitor & Direct `hwmon` Readout

```bash
# Interactive live view (power, temp, clocks, VRAM, util)
amd-smi monitor -p -t -c -v -u

# One-shot sysfs hwmon snapshot (zero ROCm daemon overhead)
CARD=$(grep -l 0x1002 /sys/class/drm/card*/device/vendor | head -n1 | xargs dirname)
HWMON=$(echo "$CARD"/hwmon/hwmon*)
awk '{printf "PPT: %.1f W\n", $1/1e6}' "$HWMON/power1_average"
awk '{printf "Vdd: %d mV\n", $1}' "$HWMON/in0_input"
awk '{printf "Junction: %.1f C\n", $1/1000}' "$HWMON/temp2_input"
awk '{printf "VRAM: %d MiB\n", $1/1048576}' "$CARD/mem_info_vram_used"
```

### Hardware Guardrails

- **PPT**: ~`212 W` target envelope; flag sustained throttling.
- **Voltage**: ~`1050 mV` cap.
- **VRAM**: must stay within `15872 MiB` (active headless default; `15360 MiB` display-attached fallback) on RX 7800 XT, and within `12 GB` safe headroom on RTX 3060 (`sm_86`) for `--gpu2` runs.
- **Thermals**: monitor `temp2_input` (junction) for clock droop under sustained decode/prefill.

## 4. Power-Efficiency & JPY Cost Report (`31 JPY/kWh`)

Feed the captured telemetry CSV and benchmark throughput (`tok/s`) into the analyzer:

```bash
python3 tools/rx7800xt_power_efficiency_analyzer.py \
  --telemetry "$TELEM_CSV" \
  --tok-s <measured_tok_per_sec> \
  --rate-jpy-kwh 31
```

Reference formulas for manual verification:
- `tok/J = tok_s / avg_power_W`
- `JPY / 1M tokens = (1_000_000 / tok_s / 3600) * (avg_power_W / 1000) * 31`

### Reporting Output

Always record in the run summary:
- OS & stack (`Ubuntu 24.04.5 LTS`, `ROCm 10.2`, display-attached vs headless)
- Top 5 kernels (`ms/round` and `%` of decode verify or 16K prefill)
- Flat-scratch spill status (`0 B` PASS/FAIL)
- Avg/peak PPT (`W`), peak VRAM (`MiB` vs `15360`/`15872 MiB` cap), peak junction (`°C`)
- Throughput (`tok/s`), efficiency (`tok/J`), and cost (`JPY / 1M tokens` at `31 JPY/kWh`)
