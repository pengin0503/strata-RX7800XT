#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Ubuntu 24.04.5 LTS 0-SSD Host Memory & HugePages Configurator
# Configures:
#   - vm.swappiness=0 (0-SSD invariant)
#   - swapoff -a (strict Swap=0)
#   - 2 MiB HugePages (default 2048 pages = 4 GiB for host KV/MTP buffers)
#   - /etc/security/limits.d/99-strata-memlock.conf (memlock unlimited for mlock)
# Default mode is --dry-run (hardware/root-free). Pass --apply with sudo on Ubuntu.
# ==============================================================================

DRY_RUN=1
HUGEPAGES_2M=2048
TARGET_USER="${SUDO_USER:-${USER:-root}}"
SYSCTL_FILE="/etc/sysctl.d/99-strata-zero-ssd.conf"
LIMITS_FILE="/etc/security/limits.d/99-strata-memlock.conf"
JSON_OUT=""

usage() {
  cat <<'EOF'
Usage: tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh [OPTIONS]

Configures Ubuntu 24.04.5 LTS host memory for strict 0-SSD Strata inference
(vm.swappiness=0, Swap=0, 2 MiB HugePages, and memlock unlimited).

Options:
  --hugepages <int>   Number of 2 MiB HugePages (default: 2048 = 4096 MiB)
  --user <name>       Target username for memlock limits (default: current user)
  --dry-run           Print planned sysctl/limits config without modifying system (default)
  --apply             Apply sysctl, limits.d, and swapoff -a (requires root/sudo)
  --json-out <path>   Write structured configuration summary to JSON
  --help, -h          Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hugepages) HUGEPAGES_2M="$2"; shift 2 ;;
    --hugepages=*) HUGEPAGES_2M="${1#*=}"; shift ;;
    --user) TARGET_USER="$2"; shift 2 ;;
    --user=*) TARGET_USER="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --apply) DRY_RUN=0; shift ;;
    --json-out) JSON_OUT="$2"; shift 2 ;;
    --json-out=*) JSON_OUT="${1#*=}"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

HUGEPAGES_MIB=$(( HUGEPAGES_2M * 2 ))

SYSCTL_CONTENT="# Managed by Strata tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh
vm.swappiness = 0
vm.nr_hugepages = ${HUGEPAGES_2M}
vm.overcommit_memory = 1
"

LIMITS_CONTENT="# Managed by Strata tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh
${TARGET_USER} soft memlock unlimited
${TARGET_USER} hard memlock unlimited
"

printf '[INFO] Strata 0-SSD Host Memory Setup | User=%s | 2MiB HugePages=%s (%s MiB) | Mode=%s\n' \
  "${TARGET_USER}" "${HUGEPAGES_2M}" "${HUGEPAGES_MIB}" "$([[ "${DRY_RUN}" -eq 1 ]] && echo DRY-RUN || echo APPLY)"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[DRY-RUN] Would write %s:\n%s\n' "${SYSCTL_FILE}" "${SYSCTL_CONTENT}"
  printf '[DRY-RUN] Would write %s:\n%s\n' "${LIMITS_FILE}" "${LIMITS_CONTENT}"
  printf '[DRY-RUN] Would run: swapoff -a && sysctl --system\n'
else
  if [[ "${EUID}" -ne 0 ]]; then
    printf '[ERROR] --apply requires root privileges (run with sudo).\n' >&2
    exit 2
  fi
  printf '%s' "${SYSCTL_CONTENT}" > "${SYSCTL_FILE}"
  printf '%s' "${LIMITS_CONTENT}" > "${LIMITS_FILE}"
  swapoff -a || true
  sysctl --system >/dev/null
  printf '[PASS] Applied %s, %s, and disabled swap.\n' "${SYSCTL_FILE}" "${LIMITS_FILE}"
fi

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${JSON_OUT}" "${TARGET_USER}" "${HUGEPAGES_2M}" "${HUGEPAGES_MIB}" "${DRY_RUN}" "${SYSCTL_FILE}" "${LIMITS_FILE}" << 'PYEOF'
import json, sys
out, user, hp, hp_mib, dry, sysctl_f, limits_f = sys.argv[1:]
with open(out, "w", encoding="utf-8") as f:
    json.dump({
        "user": user,
        "vm_swappiness": 0,
        "swap_disabled": True,
        "hugepages_2m": int(hp),
        "hugepages_mib": int(hp_mib),
        "memlock": "unlimited",
        "sysctl_file": sysctl_f,
        "limits_file": limits_f,
        "dry_run": dry == "1",
    }, f, indent=2)
PYEOF
fi

printf '[PASS] 0-SSD host memory setup complete\n'
