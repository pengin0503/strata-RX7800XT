#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Strata Ubuntu 24.04.5 LTS Telemetry & Build Dependency Checker
# Verifies amd-smi, sensors (lm-sensors), rocprofv3 (rocprofiler-sdk),
# cmake, ninja, and ccache, and emits an exact apt one-liner if any are missing.
# ==============================================================================

JSON_MODE=0
SIMULATE_ALL_PRESENT=0

usage() {
  cat <<'EOF'
Usage: tools/CHECK-TELEMETRY-DEPS-LINUX.sh [OPTIONS]

Checks Ubuntu 24.04.5 LTS telemetry/profiling/build CLI dependencies:
  amd-smi, sensors (lm-sensors), rocprofv3 (rocprofiler-sdk), cmake, ninja, ccache.

Options:
  --json                 Emit JSON report
  --simulate-all-present Hardware-free CI mode simulating all tools present
  --help, -h             Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) JSON_MODE=1; shift ;;
    --simulate-all-present) SIMULATE_ALL_PRESENT=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf '[ERROR] Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

python3 - "${JSON_MODE}" "${SIMULATE_ALL_PRESENT}" << 'PYEOF'
import json, shutil, sys

json_mode = sys.argv[1] == "1"
sim = sys.argv[2] == "1"

deps = [
    ("amd-smi", "amdrocm10.2-gfx1101"),
    ("sensors", "lm-sensors"),
    ("rocprofv3", "rocprofiler-sdk"),
    ("cmake", "cmake"),
    ("ninja", "ninja-build"),
    ("ccache", "ccache"),
]

results = []
missing_pkgs = []
for cmd, pkg in deps:
    found = True if sim else (shutil.which(cmd) is not None)
    results.append({"command": cmd, "apt_package": pkg, "present": found})
    if not found and pkg not in missing_pkgs:
        missing_pkgs.append(pkg)

install_cmd = f"sudo apt-get update && sudo apt-get install -y {' '.join(missing_pkgs)}" if missing_pkgs else ""
payload = {
    "all_present": len(missing_pkgs) == 0,
    "dependencies": results,
    "missing_apt_packages": missing_pkgs,
    "install_hint": install_cmd,
}

if json_mode:
    print(json.dumps(payload, indent=2))
else:
    print(f"Telemetry & Build Dependencies: {'PASS' if payload['all_present'] else 'MISSING_DEPS'}")
    for r in results:
        print(f"  - {r['command']:10s} ({r['apt_package']}): {'OK' if r['present'] else 'MISSING'}")
    if install_cmd:
        print(f"Install hint: {install_cmd}")
PYEOF
