---
name: linux-igpu-headless
description: Configure, verify, and benchmark headless Radeon RX 7800 XT (gfx1101) compute with Ryzen 7 9700X iGPU (gfx1036) display offload on Ubuntu 24.04.5 LTS / ROCm 10.2 (15872 MiB safe cap). Trigger whenever working on iGPU, headless, 15872, 9700X, dual-GPU pinning, VRAM reclamation, or ヘッドレス, ディスプレイ移行, iGPU出力, デュアルGPU setups and benchmarks.
---

# Linux iGPU Display + Headless RX 7800 XT (`gfx1101`) Workflow

Use this workflow when configuring, verifying, or benchmarking `pengin0503/Strata` on Ubuntu 24.04.5 LTS (ROCm 10.2) with monitor output moved to the Ryzen 7 9700X iGPU (`gfx1036`) and the Radeon RX 7800 XT (`gfx1101`) dedicated exclusively to headless compute.

## References

- Wiring, BIOS iGPU/UMA configuration, and thermal/fan-curve details: `docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`
- Measured benchmark ledger (strictly OS/profile-separated): `docs/RX7800XT_MEASURED_LEDGER.md`

## Step-by-Step Workflow

### 1. Load & Verify Headless Environment Profile

Run the detection helper in the active shell and confirm both exported variables:

```bash
eval "$(bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh --eval)"
printf 'PROFILE=%s CAP=%s\n' "$STRATA_OS_PROFILE" "$STRATA_HIP_SAFE_CAP_MIB"
```

Required values:
- `STRATA_OS_PROFILE=linux-headless`
- `STRATA_HIP_SAFE_CAP_MIB=15872`

If `STRATA_OS_PROFILE` resolves to `linux-display` (`15360`), stop and check physical display cabling and compositor attachment before benchmarking.

### 2. Confirm Strict `gfx1101` Pinning (Exclude `gfx1036` iGPU)

Confirm `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` pin **strictly** to `gfx1101` (RX 7800 XT) and never expose the Ryzen 7 9700X 2-CU RDNA 2 iGPU (`gfx1036`):

```bash
printf 'HIP=%s ROCR=%s\n' "${HIP_VISIBLE_DEVICES:-<unset>}" "${ROCR_VISIBLE_DEVICES:-<unset>}"
rocminfo | grep -E 'Name:\s+gfx|Marketing Name:'
```

Do not launch compute or inference workloads if `gfx1036` is visible or device pinning is unset.

### 3. Verify Headless Idle VRAM Floor on RX 7800 XT

Verify desktop compositor VRAM usage on RX 7800 XT is `0 MiB` (or strictly `< 64 MiB` kernel floor) via sysfs `mem_info_vram_used` and `amd-smi`:

```bash
for d in /sys/class/drm/card*/device; do
  [ -f "$d/mem_info_vram_used" ] || continue
  printf '%s: %d MiB / %d MiB\n' "$d" \
    "$(( $(cat "$d/mem_info_vram_used") / 1048576 ))" \
    "$(( $(cat "$d/mem_info_vram_total") / 1048576 ))"
done
amd-smi list
amd-smi process
```

Abort and inspect compositor GPU assignment if the 16 GiB `gfx1101` device reports `>= 64 MiB` idle VRAM or active display/compositor processes.

### 4. Confirm Host DDR5 Capacity & `0-SSD` Swap Invariant

Verify the 9700X BIOS UMA buffer did not starve the 32 GB DDR5 host RAM and that swap is strictly `0 B` (`0-SSD`):

```bash
free -h
swapon --show
```

Required checks:
- `free -h` shows `>= 30 GiB` total RAM (`Mem:` total).
- `Swap:` is `0B` and `swapon --show` produces no output.

### 5. Record Measurements Under `[Linux-ROCm10.2-headless]` Only

Log all headless results exclusively under the `[Linux-ROCm10.2-headless]` tag in `docs/RX7800XT_MEASURED_LEDGER.md`. Never conflate headless numbers with display-attached Linux or Windows profiles:

| Ledger Tag | Profile | Safe VRAM Cap |
| :--- | :--- | ---: |
| `[Linux-ROCm10.2-headless]` | Ubuntu 24.04.5 LTS (9700X iGPU display, headless `gfx1101`) | `15872 MiB` |
| `[Linux-ROCm10.2-display]` | Ubuntu 24.04.5 LTS (`gfx1101` driving display) | `15360 MiB` |
| `[Linux-ROCm10.2-headless]` + `--gpu2` | Ubuntu 24.04.5 LTS (`gfx1101` headless + RTX 3060 12 GB `sm_86` OCuLink Gen3 x4) | `15872 MiB` + `12 GB` (`28 GB` total) |

### 6. Consult the Headless Guide for Hardware/BIOS/Thermal Details

For motherboard DisplayPort/HDMI cabling, BIOS Primary Video Device and UMA Frame Buffer Size tuning, or headless thermal/fan-curve management, refer to `docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`.
