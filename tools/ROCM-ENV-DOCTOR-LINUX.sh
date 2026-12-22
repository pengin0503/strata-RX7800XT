#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata ROCm 10.2 Ubuntu 24.04.5 LTS Environment Doctor
# Checks 7 Dual-OS / 0-SSD / apt ROCm 10.2 invariants with CI-safe simulation.
# ==============================================================================

JSON_MODE=0
SIMULATE=""

usage() {
  cat <<'EOF'
Usage: tools/ROCM-ENV-DOCTOR-LINUX.sh [OPTIONS]

Verifies Ubuntu 24.04.5 LTS + apt ROCm 10.2 health for RX 7800 XT (gfx1101).

Options:
  --json               Emit structured JSON output
  --simulate-healthy   Simulate all 7 checks passing (CI-safe, exit 0)
  --simulate-broken    Simulate broken env (amdgpu-install + HSA_OVERRIDE + swap, exit 2)
  --help, -h           Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) JSON_MODE=1; shift ;;
    --simulate-healthy) SIMULATE="healthy"; shift ;;
    --simulate-broken) SIMULATE="broken"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

declare -a CHECK_NAMES=()
declare -a CHECK_PASSED=()
declare -a CHECK_DETAILS=()
PASSED_COUNT=0
FAILED_COUNT=0

add_check() {
  local name="$1" ok="$2" detail="$3"
  CHECK_NAMES+=("${name}")
  CHECK_PASSED+=("${ok}")
  CHECK_DETAILS+=("${detail}")
  if [[ "${ok}" == "1" ]]; then
    PASSED_COUNT=$((PASSED_COUNT + 1))
  else
    FAILED_COUNT=$((FAILED_COUNT + 1))
  fi
}

if [[ "${SIMULATE}" == "healthy" ]]; then
  add_check "os_ubuntu_2404" 1 "Ubuntu 24.04.5 LTS detected (simulated)"
  add_check "rocm_apt_packages" 1 "amdrocm10.2-gfx1101 + amdrocm-core-sdk10.2-gfx1101 present; amdgpu-install absent (simulated)"
  add_check "gpu_gfx1101_present" 1 "RX 7800 XT gfx1101 (0x747e) detected; iGPU gfx1036 display separated (simulated)"
  add_check "forbidden_env_unset" 1 "HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES unset (simulated)"
  add_check "zero_ssd_swap" 1 "vm.swappiness=0 and active swap=0 (simulated)"
  add_check "win_models_ro_mount" 1 "/mnt/win-k-models mounted read-only (ro) (simulated)"
  add_check "telemetry_tools" 1 "amd-smi and sensors available in PATH (simulated)"
elif [[ "${SIMULATE}" == "broken" ]]; then
  add_check "os_ubuntu_2404" 1 "Ubuntu 24.04.5 LTS detected (simulated)"
  add_check "rocm_apt_packages" 0 "Forbidden amdgpu-install detected (simulated)"
  add_check "gpu_gfx1101_present" 1 "RX 7800 XT gfx1101 detected (simulated)"
  add_check "forbidden_env_unset" 0 "HSA_OVERRIDE_GFX_VERSION is set (simulated)"
  add_check "zero_ssd_swap" 0 "Active swap > 0 violates 0-SSD invariant (simulated)"
  add_check "win_models_ro_mount" 0 "/mnt/win-k-models not mounted ro (simulated)"
  add_check "telemetry_tools" 1 "amd-smi and sensors available (simulated)"
else
  if [[ -r /etc/os-release ]] && grep -q 'VERSION_ID="24.04"' /etc/os-release; then
    add_check "os_ubuntu_2404" 1 "Ubuntu 24.04.x confirmed"
  else
    add_check "os_ubuntu_2404" 0 "Not running Ubuntu 24.04.x"
  fi

  if command -v dpkg-query >/dev/null 2>&1 \
     && dpkg-query -W -f='${Status}' amdrocm10.2-gfx1101 2>/dev/null | grep -q "install ok installed" \
     && dpkg-query -W -f='${Status}' amdrocm-core-sdk10.2-gfx1101 2>/dev/null | grep -q "install ok installed" \
     && ! dpkg-query -W -f='${Status}' amdgpu-install 2>/dev/null | grep -q "install ok installed"; then
    add_check "rocm_apt_packages" 1 "apt ROCm 10.2 packages installed without amdgpu-install"
  else
    add_check "rocm_apt_packages" 0 "Missing apt ROCm 10.2 packages or amdgpu-install present"
  fi

  if grep -qs '0x747e' /sys/class/drm/card*/device/device 2>/dev/null \
     || (command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -q 'gfx1101'); then
    add_check "gpu_gfx1101_present" 1 "RX 7800 XT (gfx1101 / 0x747e) detected"
  else
    add_check "gpu_gfx1101_present" 0 "RX 7800 XT (gfx1101 / 0x747e) not detected"
  fi

  if [[ -z "${HSA_OVERRIDE_GFX_VERSION:-}" && -z "${GPU_MAX_HW_QUEUES:-}" ]]; then
    add_check "forbidden_env_unset" 1 "HSA_OVERRIDE_GFX_VERSION and GPU_MAX_HW_QUEUES are unset"
  else
    add_check "forbidden_env_unset" 0 "HSA_OVERRIDE_GFX_VERSION or GPU_MAX_HW_QUEUES is set"
  fi

  swappiness="$(cat /proc/sys/vm/swappiness 2>/dev/null || echo 60)"
  swap_total="$(awk '/^SwapTotal:/ {print $2+0}' /proc/meminfo 2>/dev/null || echo 1)"
  has_zram_swap=0
  has_disk_swap=0
  if [[ -r /proc/swaps ]]; then
    if awk 'NR>1 && $1 ~ /^\/dev\/zram/ {found=1} END {exit !found}' /proc/swaps 2>/dev/null; then
      has_zram_swap=1
    fi
    if awk 'NR>1 && $1 !~ /^\/dev\/zram/ {found=1} END {exit !found}' /proc/swaps 2>/dev/null; then
      has_disk_swap=1
    fi
  fi
  if [[ "${has_zram_swap}" -eq 1 && "${has_disk_swap}" -eq 0 ]]; then
    if [[ "${swappiness}" =~ ^[0-9]+$ ]] && (( swappiness >= 100 )); then
      add_check "zero_ssd_swap" 1 "zram-only swap with vm.swappiness=${swappiness} >= 100 (RedStrata#1 TTM-safe)"
    else
      add_check "zero_ssd_swap" 0 "zram-only swap with vm.swappiness=${swappiness} < 100 (TTM stall risk; set >= 100)"
    fi
  elif [[ "${swappiness}" == "0" && "${swap_total}" == "0" ]]; then
    add_check "zero_ssd_swap" 1 "vm.swappiness=0 and SwapTotal=0 (0-SSD OK)"
  else
    add_check "zero_ssd_swap" 0 "vm.swappiness=${swappiness}, SwapTotal=${swap_total} kB (expected 0/0 for disk swap or >=100 for zram-only)"
  fi

  if awk '$2 == "/mnt/win-k-models" && $4 ~ /(^|,)ro(,|$)/ {found=1} END {exit !found}' /proc/mounts 2>/dev/null; then
    add_check "win_models_ro_mount" 1 "/mnt/win-k-models mounted read-only (ro)"
  else
    add_check "win_models_ro_mount" 0 "/mnt/win-k-models not mounted read-only"
  fi

  if command -v amd-smi >/dev/null 2>&1 && command -v sensors >/dev/null 2>&1; then
    add_check "telemetry_tools" 1 "amd-smi and sensors available in PATH"
  else
    add_check "telemetry_tools" 0 "amd-smi or sensors missing from PATH"
  fi
fi

STATUS="HEALTHY"
EXIT_CODE=0
if [[ "${FAILED_COUNT}" -gt 0 ]]; then
  STATUS="UNHEALTHY"
  EXIT_CODE=2
fi

if [[ "${JSON_MODE}" -eq 1 ]]; then
  python3 - "${STATUS}" "${PASSED_COUNT}" "${FAILED_COUNT}" "${#CHECK_NAMES[@]}" \
    "${CHECK_NAMES[@]}" "${CHECK_PASSED[@]}" "${CHECK_DETAILS[@]}" << 'PYEOF'
import json, sys
status = sys.argv[1]
passed = int(sys.argv[2])
failed = int(sys.argv[3])
n = int(sys.argv[4])
names = sys.argv[5 : 5 + n]
oks = sys.argv[5 + n : 5 + 2 * n]
details = sys.argv[5 + 2 * n : 5 + 3 * n]
payload = {
    "status": status,
    "passed": passed,
    "failed": failed,
    "checks": [
        {"name": nm, "passed": ok == "1", "detail": dt}
        for nm, ok, dt in zip(names, oks, details)
    ],
}
print(json.dumps(payload, indent=2))
PYEOF
else
  printf 'ROCm 10.2 Environment Doctor — Status: %s (%s passed, %s failed)\n' "${STATUS}" "${PASSED_COUNT}" "${FAILED_COUNT}"
  for i in "${!CHECK_NAMES[@]}"; do
    tag="PASS"
    [[ "${CHECK_PASSED[$i]}" == "0" ]] && tag="FAIL"
    printf '  [%s] %s: %s\n' "${tag}" "${CHECK_NAMES[$i]}" "${CHECK_DETAILS[$i]}"
  done
fi

exit "${EXIT_CODE}"
