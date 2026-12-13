#!/usr/bin/env bash
# DETECT-GFX1101-HEADLESS-LINUX.sh
# Detect AMD Radeon RX 7800 XT (gfx1101) vs Ryzen 7 9700X iGPU (gfx1036) on
# Ubuntu 24.04.5 LTS + apt ROCm 10.2, determine whether any display is attached
# to the RX 7800 XT (linux-headless vs linux-display), and emit safe Strata
# environment variables.

set -euo pipefail

readonly SCRIPT_NAME="$(basename "$0")"
readonly HEADLESS_CAP_MIB=15872
readonly DISPLAY_CAP_MIB=15360
readonly TARGET_GFX="gfx1101"
readonly IGPU_GFX="gfx1036"
readonly RX7800XT_PCI_DEVICE="0x747e"
readonly AMD_PCI_VENDOR="0x1002"
readonly DRM_SYSFS_DIR="${STRATA_DRM_SYSFS_DIR:-/sys/class/drm}"

MODE="summary"
SIMULATE_TOPOLOGY="auto"

usage() {
  cat <<EOF
Usage: ${SCRIPT_NAME} [OPTIONS]

Detect AMD Radeon RX 7800 XT (${TARGET_GFX}) vs Ryzen 7 9700X iGPU (${IGPU_GFX})
on Linux + ROCm, check whether a monitor is connected to the RX 7800 XT, and
emit safe environment variables for Strata and benchmark scripts.

Options:
  --eval                                Print shell export/unset lines suitable for:
                                          eval "\$(bash tools/${SCRIPT_NAME} --eval)"
  --json                                Print machine-readable JSON detection output
  --simulate-topology {auto,headless,display}
                                        Override hardware probing (default: auto)
                                          auto     - probe rocminfo and sysfs DRM
                                          headless - simulate RX 7800 XT at GPU 0 with
                                                     iGPU driving display (15872 MiB cap)
                                          display  - simulate monitor attached to
                                                     RX 7800 XT (15360 MiB cap)
  -h, --help                            Show this help message and exit

Hard Invariants Enforced in --eval:
  STRATA_HIP_SAFE_CAP_MIB               15872 (linux-headless) or 15360 (linux-display)
  STRATA_OS_PROFILE                     linux-headless or linux-display
  HIP_VISIBLE_DEVICES                   gfx1101 GPU index (when detected)
  ROCR_VISIBLE_DEVICES                  gfx1101 GPU index (when detected)
  STRATA_HC_Q8                          0
  STRATA_KV_FP8                         0
  Unset                                 GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION,
                                        STRATA_DRIVE_TEMP
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval)
      MODE="eval"
      shift
      ;;
    --json)
      MODE="json"
      shift
      ;;
    --simulate-topology)
      if [[ $# -lt 2 ]]; then
        printf 'Error: --simulate-topology requires an argument (auto, headless, display)\n' >&2
        exit 2
      fi
      SIMULATE_TOPOLOGY="$2"
      shift 2
      ;;
    --simulate-topology=*)
      SIMULATE_TOPOLOGY="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Error: unknown option: %s\n' "$1" >&2
      printf 'Run "%s --help" for usage.\n' "${SCRIPT_NAME}" >&2
      exit 2
      ;;
  esac
done

case "${SIMULATE_TOPOLOGY}" in
  auto|headless|display) ;;
  *)
    printf 'Error: invalid --simulate-topology value "%s" (expected: auto, headless, display)\n' "${SIMULATE_TOPOLOGY}" >&2
    exit 2
    ;;
esac

PROFILE="linux-display"
SAFE_CAP_MIB="${DISPLAY_CAP_MIB}"
GFX1101_INDEX=""
HIP_VISIBLE=""
ROCR_VISIBLE=""
HEADLESS="false"
SIMULATED="false"
IGPU_DETECTED="false"

probe_rocminfo() {
  if ! command -v rocminfo >/dev/null 2>&1; then
    return 0
  fi

  local rocm_out
  if ! rocm_out="$(rocminfo 2>/dev/null)"; then
    return 0
  fi

  local parsed
  parsed="$(
    printf '%s\n' "${rocm_out}" | awk -v target="${TARGET_GFX}" -v igpu="${IGPU_GFX}" '
      function flush_agent() {
        if (in_agent && dev_type == "GPU") {
          if (agent_name == target && gfx_idx == -1) {
            gfx_idx = gpu_count
          }
          if (agent_name == igpu) {
            has_igpu = 1
          }
          gpu_count++
        }
      }
      BEGIN {
        in_agent = 0
        gpu_count = 0
        gfx_idx = -1
        has_igpu = 0
        agent_name = ""
        dev_type = ""
        saw_name = 0
      }
      /^[[:space:]]*Agent[[:space:]]+[0-9]+[[:space:]]*$/ {
        flush_agent()
        in_agent = 1
        agent_name = ""
        dev_type = ""
        saw_name = 0
        next
      }
      in_agent && !saw_name && /^[[:space:]]*Name:[[:space:]]*/ {
        val = $0
        sub(/^[[:space:]]*Name:[[:space:]]*/, "", val)
        gsub(/[[:space:]]+$/, "", val)
        agent_name = val
        saw_name = 1
        next
      }
      in_agent && /^[[:space:]]*Device Type:[[:space:]]*/ {
        val = $0
        sub(/^[[:space:]]*Device Type:[[:space:]]*/, "", val)
        gsub(/[[:space:]]+$/, "", val)
        dev_type = val
        next
      }
      END {
        flush_agent()
        printf "%d %d\n", gfx_idx, has_igpu
      }
    '
  )"

  local found_idx found_igpu
  read -r found_idx found_igpu <<< "${parsed}"

  if [[ "${found_idx:-"-1"}" =~ ^[0-9]+$ ]]; then
    GFX1101_INDEX="${found_idx}"
    HIP_VISIBLE="${found_idx}"
    ROCR_VISIBLE="${found_idx}"
  fi

  if [[ "${found_igpu:-"0"}" == "1" ]]; then
    IGPU_DETECTED="true"
  fi
}

probe_drm_headless() {
  if [[ ! -d "${DRM_SYSFS_DIR}" ]]; then
    return 0
  fi

  local card_dir card_name vendor_file device_file vram_file
  local vendor_id device_id vram_bytes
  local exact_card=""
  local largest_amd_card=""
  local largest_amd_vram=-1

  shopt -s nullglob
  for card_dir in "${DRM_SYSFS_DIR}"/card[0-9]*; do
    card_name="$(basename "${card_dir}")"
    [[ "${card_name}" =~ ^card[0-9]+$ ]] || continue

    vendor_file="${card_dir}/device/vendor"
    device_file="${card_dir}/device/device"
    [[ -r "${vendor_file}" && -r "${device_file}" ]] || continue

    vendor_id="$(tr '[:upper:]' '[:lower:]' < "${vendor_file}" | tr -d '[:space:]')"
    device_id="$(tr '[:upper:]' '[:lower:]' < "${device_file}" | tr -d '[:space:]')"

    [[ "${vendor_id}" == "${AMD_PCI_VENDOR}" ]] || continue

    if [[ "${device_id}" == "${RX7800XT_PCI_DEVICE}" ]]; then
      exact_card="${card_dir}"
      break
    fi

    vram_file="${card_dir}/device/mem_info_vram_total"
    vram_bytes=0
    if [[ -r "${vram_file}" ]]; then
      vram_bytes="$(tr -d '[:space:]' < "${vram_file}")"
      [[ "${vram_bytes}" =~ ^[0-9]+$ ]] || vram_bytes=0
    fi

    if (( vram_bytes > largest_amd_vram )); then
      largest_amd_vram="${vram_bytes}"
      largest_amd_card="${card_dir}"
    fi
  done

  local target_card="${exact_card:-${largest_amd_card}}"
  if [[ -z "${target_card}" ]]; then
    shopt -u nullglob
    return 0
  fi

  local target_card_name
  target_card_name="$(basename "${target_card}")"

  local status_file conn_status
  local connected_count=0
  local connector_count=0

  for status_file in "${target_card}/${target_card_name}"-*/status; do
    [[ -r "${status_file}" ]] || continue
    connector_count=$((connector_count + 1))
    conn_status="$(tr '[:upper:]' '[:lower:]' < "${status_file}" | tr -d '[:space:]')"
    if [[ "${conn_status}" == "connected" ]]; then
      connected_count=$((connected_count + 1))
    fi
  done
  shopt -u nullglob

  if (( connected_count == 0 && connector_count > 0 )); then
    HEADLESS="true"
    PROFILE="linux-headless"
    SAFE_CAP_MIB="${HEADLESS_CAP_MIB}"
  else
    HEADLESS="false"
    PROFILE="linux-display"
    SAFE_CAP_MIB="${DISPLAY_CAP_MIB}"
  fi
}

case "${SIMULATE_TOPOLOGY}" in
  headless)
    SIMULATED="true"
    HEADLESS="true"
    PROFILE="linux-headless"
    SAFE_CAP_MIB="${HEADLESS_CAP_MIB}"
    GFX1101_INDEX="0"
    HIP_VISIBLE="0"
    ROCR_VISIBLE="0"
    IGPU_DETECTED="true"
    ;;
  display)
    SIMULATED="true"
    HEADLESS="false"
    PROFILE="linux-display"
    SAFE_CAP_MIB="${DISPLAY_CAP_MIB}"
    GFX1101_INDEX="0"
    HIP_VISIBLE="0"
    ROCR_VISIBLE="0"
    IGPU_DETECTED="false"
    ;;
  auto)
    SIMULATED="false"
    probe_rocminfo
    probe_drm_headless
    ;;
esac

emit_eval() {
  printf 'export STRATA_HIP_SAFE_CAP_MIB=%s\n' "${SAFE_CAP_MIB}"
  printf 'export STRATA_OS_PROFILE=%s\n' "${PROFILE}"
  if [[ -n "${GFX1101_INDEX}" ]]; then
    printf 'export HIP_VISIBLE_DEVICES=%s\n' "${HIP_VISIBLE}"
    printf 'export ROCR_VISIBLE_DEVICES=%s\n' "${ROCR_VISIBLE}"
  fi
  printf 'export STRATA_HC_Q8=0\n'
  printf 'export STRATA_KV_FP8=0\n'
  printf 'unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP\n'
}

emit_json() {
  local json_gfx_idx="null"
  local json_hip="null"
  local json_rocr="null"

  if [[ -n "${GFX1101_INDEX}" ]]; then
    json_gfx_idx="${GFX1101_INDEX}"
    json_hip="\"${HIP_VISIBLE}\""
    json_rocr="\"${ROCR_VISIBLE}\""
  fi

  printf '{\n'
  printf '  "profile": "%s",\n' "${PROFILE}"
  printf '  "safe_cap_mib": %s,\n' "${SAFE_CAP_MIB}"
  printf '  "gfx1101_index": %s,\n' "${json_gfx_idx}"
  printf '  "hip_visible_devices": %s,\n' "${json_hip}"
  printf '  "rocr_visible_devices": %s,\n' "${json_rocr}"
  printf '  "headless": %s,\n' "${HEADLESS}"
  printf '  "simulated": %s,\n' "${SIMULATED}"
  printf '  "igpu_detected": %s\n' "${IGPU_DETECTED}"
  printf '}\n'
}

emit_summary() {
  printf 'profile=%s\n' "${PROFILE}"
  printf 'safe_cap_mib=%s\n' "${SAFE_CAP_MIB}"
  printf 'gfx1101_index=%s\n' "${GFX1101_INDEX:-none}"
  printf 'hip_visible_devices=%s\n' "${HIP_VISIBLE:-unset}"
  printf 'rocr_visible_devices=%s\n' "${ROCR_VISIBLE:-unset}"
  printf 'headless=%s\n' "${HEADLESS}"
  printf 'simulated=%s\n' "${SIMULATED}"
  printf 'igpu_detected=%s\n' "${IGPU_DETECTED}"
}

case "${MODE}" in
  eval)
    emit_eval
    ;;
  json)
    emit_json
    ;;
  summary)
    emit_summary
    ;;
esac
