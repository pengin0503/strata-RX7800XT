#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh
# One-command bootstrap for a freshly cloned Strata repo on Ubuntu 24.04.5 LTS
# at ANY local path (e.g., ~/Strata, /opt/Strata, /srv/Strata).
# Target: pengin0503/Strata (AMD Radeon RX 7800 XT / gfx1101, dual-boot Win11+Ubuntu)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOME_DIR="${HOME:-}"
HANDOFF_PATH=""
MODE="dry-run"

usage() {
  cat <<'EOF'
Usage: tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh [OPTIONS]

One-command bootstrap for a freshly cloned Strata repository on Ubuntu 24.04.5 LTS
at any local clone directory (e.g., ~/Strata or /opt/Strata).

Modes (mutually exclusive; default: --dry-run):
  --dry-run                Read-only mode (DEFAULT). Prints every step that would
                           run, executes read-only checks only, and exits 0 cleanly
                           even in hardware-free CI environments.
  --apply                  Executes safe local setup:
                             1. chmod +x on tools/*LINUX*.sh & tools/agy_context_pack.py
                             2. bash tools/SETUP-AGY-LINUX.sh --install-global-pointer
                                  --repo-dir "$REPO_DIR" --home-dir "$HOME_DIR"
                             3. python3 tools/agy_context_pack.py --write-handoff
                                  --handoff-path "$HANDOFF_PATH"

Options:
  --repo-dir <dir>         Path to local Strata repository (default: auto-detected
                           from this script's location).
  --home-dir <dir>         Target home directory for ~/.gemini/AGENTS.md pointer
                           (default: $HOME; overrideable for safe testing).
  --handoff-path <path>    Destination path for cold-start handoff Markdown
                           (default: <repo-dir>/.strata-local/AGY_LAST_HANDOFF.md).
  -h, --help               Show this help message and exit.
EOF
}

log_step() {
  printf '\n=== [%s] %s ===\n' "$1" "$2"
}

log_info() {
  printf '[INFO] %s\n' "$*"
}

log_plan() {
  printf '[DRY-RUN] Would run: %s\n' "$*"
}

log_ok() {
  printf '[OK] %s\n' "$*"
}

log_warn() {
  printf '[WARN] %s\n' "$*"
}

require_arg_value() {
  local flag="$1"
  if [[ $# -lt 2 || -z "$2" ]]; then
    printf 'Error: %s requires a non-empty argument.\n' "$flag" >&2
    exit 2
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run)
        MODE="dry-run"
        shift
        ;;
      --apply)
        MODE="apply"
        shift
        ;;
      --repo-dir)
        require_arg_value "$1" "${2:-}"
        REPO_DIR="$2"
        shift 2
        ;;
      --repo-dir=*)
        REPO_DIR="${1#*=}"
        if [[ -z "$REPO_DIR" ]]; then
          printf 'Error: --repo-dir requires a non-empty argument.\n' >&2
          exit 2
        fi
        shift
        ;;
      --home-dir)
        require_arg_value "$1" "${2:-}"
        HOME_DIR="$2"
        shift 2
        ;;
      --home-dir=*)
        HOME_DIR="${1#*=}"
        if [[ -z "$HOME_DIR" ]]; then
          printf 'Error: --home-dir requires a non-empty argument.\n' >&2
          exit 2
        fi
        shift
        ;;
      --handoff-path)
        require_arg_value "$1" "${2:-}"
        HANDOFF_PATH="$2"
        shift 2
        ;;
      --handoff-path=*)
        HANDOFF_PATH="${1#*=}"
        if [[ -z "$HANDOFF_PATH" ]]; then
          printf 'Error: --handoff-path requires a non-empty argument.\n' >&2
          exit 2
        fi
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        printf 'Error: Unknown option: %s\n' "$1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ ! -d "$REPO_DIR" ]]; then
    printf 'Error: Repository directory does not exist: %s\n' "$REPO_DIR" >&2
    exit 2
  fi
  REPO_DIR="$(cd "$REPO_DIR" && pwd)"

  if [[ -z "$HANDOFF_PATH" ]]; then
    HANDOFF_PATH="${REPO_DIR}/.strata-local/AGY_LAST_HANDOFF.md"
  fi
}

step_repo_and_branch() {
  log_step "STEP 1/5" "Repository Path & Branch Detection"
  log_info "Mode: ${MODE}"
  log_info "Repository directory: ${REPO_DIR}"
  log_info "Target home directory: ${HOME_DIR:-<unset>}"
  log_info "Handoff output path: ${HANDOFF_PATH}"

  local branch="unknown (git unavailable or not a git checkout)"
  local commit="unknown"

  if command -v git >/dev/null 2>&1 && git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    branch="$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "detached")"
    commit="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
  fi

  log_info "Git branch: ${branch}"
  log_info "Git HEAD: ${commit}"
}

step_preflight_audit() {
  log_step "STEP 2/5" "Read-Only Preflight Audit (tools/SETUP-AGY-LINUX.sh --check-only)"

  local setup_script="${REPO_DIR}/tools/SETUP-AGY-LINUX.sh"
  if [[ ! -f "$setup_script" ]]; then
    log_warn "Audit script not found: ${setup_script}"
    return 0
  fi

  log_info "Running: bash \"${setup_script}\" --check-only --repo-dir \"${REPO_DIR}\""
  local rc=0
  bash "$setup_script" --check-only --repo-dir "$REPO_DIR" || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    log_ok "Preflight audit completed cleanly (exit 0)."
  else
    log_warn "Preflight audit exited with status ${rc} (continuing in ${MODE} mode)."
  fi
}

step_detect_headless() {
  log_step "STEP 3/5" "RX 7800 XT Headless vs Display Probe (gfx1101)"

  local detect_script="${REPO_DIR}/tools/DETECT-GFX1101-HEADLESS-LINUX.sh"
  if [[ ! -f "$detect_script" ]]; then
    log_info "Optional probe not present: ${detect_script}"
    log_info "Profile reference: linux-headless = 15872 MiB (via Ryzen 7 9700X iGPU display) | linux-display = 15360 MiB (RX 7800 XT driving display)."
    return 0
  fi

  log_info "Running: bash \"${detect_script}\" --json"
  local probe_json=""
  local probe_rc=0
  probe_json="$(bash "$detect_script" --json 2>/dev/null)" || probe_rc=$?

  if [[ "$probe_rc" -ne 0 || -z "$probe_json" ]]; then
    log_warn "Headless detector returned exit=${probe_rc} or empty JSON (expected in hardware-free CI)."
    log_info "Profile reference: linux-headless = 15872 MiB (via 9700X iGPU) | linux-display = 15360 MiB."
    return 0
  fi

  if command -v python3 >/dev/null 2>&1; then
    local parsed_summary=""
    parsed_summary="$(python3 - "$probe_json" <<'PY' 2>/dev/null || true
import json
import sys

raw = sys.argv[1]
data = json.loads(raw)

profile = (
    data.get("profile")
    or data.get("os_profile")
    or data.get("mode")
    or data.get("detected_profile")
)
headless = data.get("headless")
if headless is None:
    headless = data.get("is_headless")

vram_mib = (
    data.get("safe_cap_mib")
    or data.get("vram_cap_mib")
    or data.get("safe_vram_mib")
    or data.get("vram_mib")
)

if not profile and isinstance(headless, bool):
    profile = "linux-headless" if headless else "linux-display"

if profile == "linux-headless":
    cap = vram_mib if vram_mib is not None else 15872
    print(f"Detected RX 7800 XT mode: linux-headless ({cap} MiB via 9700X iGPU)")
elif profile == "linux-display":
    cap = vram_mib if vram_mib is not None else 15360
    print(f"Detected RX 7800 XT mode: linux-display ({cap} MiB)")
else:
    print(f"Detector JSON received (profile={profile!r}, vram_mib={vram_mib!r})")
PY
)"
    if [[ -n "$parsed_summary" ]]; then
      log_ok "$parsed_summary"
    else
      log_info "Detector raw output: ${probe_json}"
    fi
  else
    log_info "Detector raw output: ${probe_json}"
  fi
}

step_local_setup() {
  log_step "STEP 4/5" "Local Bootstrap Actions (${MODE})"

  local setup_script="${REPO_DIR}/tools/SETUP-AGY-LINUX.sh"
  local context_pack_script="${REPO_DIR}/tools/agy_context_pack.py"

  local shopt_nullglob_was_set=0
  if shopt -q nullglob; then
    shopt_nullglob_was_set=1
  fi
  shopt -s nullglob
  local linux_scripts=("${REPO_DIR}"/tools/*LINUX*.sh)
  if [[ "$shopt_nullglob_was_set" -eq 0 ]]; then
    shopt -u nullglob
  fi

  local chmod_targets=("${linux_scripts[@]}")
  if [[ -f "$context_pack_script" ]]; then
    chmod_targets+=("$context_pack_script")
  fi

  if [[ "$MODE" == "dry-run" ]]; then
    if [[ ${#chmod_targets[@]} -gt 0 ]]; then
      log_plan "chmod +x on ${#chmod_targets[@]} file(s) (tools/*LINUX*.sh & tools/agy_context_pack.py)"
    else
      log_plan "chmod +x on tools/*LINUX*.sh & tools/agy_context_pack.py (no matching files found)"
    fi
    log_plan "bash \"${setup_script}\" --install-global-pointer --repo-dir \"${REPO_DIR}\" --home-dir \"${HOME_DIR}\""
    log_plan "python3 \"${context_pack_script}\" --repo \"${REPO_DIR}\" --write-handoff --handoff-path \"${HANDOFF_PATH}\""
    log_info "Dry-run complete: no files were modified. Re-run with --apply to execute these steps."
    return 0
  fi

  if [[ -z "$HOME_DIR" ]]; then
    printf 'Error: HOME directory is not set. Pass --home-dir <dir> with --apply.\n' >&2
    exit 2
  fi

  if [[ ${#chmod_targets[@]} -gt 0 ]]; then
    chmod +x "${chmod_targets[@]}"
    log_ok "Marked ${#chmod_targets[@]} script(s) executable (tools/*LINUX*.sh & tools/agy_context_pack.py)."
  else
    log_warn "No matching tools/*LINUX*.sh or tools/agy_context_pack.py files found for chmod +x."
  fi

  if [[ ! -f "$setup_script" ]]; then
    printf 'Error: Required script not found: %s\n' "$setup_script" >&2
    exit 1
  fi
  bash "$setup_script" --install-global-pointer --repo-dir "$REPO_DIR" --home-dir "$HOME_DIR"
  log_ok "Installed/updated global pointer at ${HOME_DIR}/.gemini/AGENTS.md"

  if [[ ! -f "$context_pack_script" ]]; then
    printf 'Error: Required script not found: %s\n' "$context_pack_script" >&2
    exit 1
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    printf 'Error: python3 is required for --apply to run tools/agy_context_pack.py.\n' >&2
    exit 1
  fi
  python3 "$context_pack_script" --repo "$REPO_DIR" --write-handoff --handoff-path "$HANDOFF_PATH"
  log_ok "Wrote cold-start handoff to ${HANDOFF_PATH}"
}

step_next_command_and_reminders() {
  log_step "STEP 5/5" "Next Command & Hard Linux Safety Reminders"

  printf '\nStart a zero-history Google Antigravity (agy) session with this 1-line command:\n'
  printf '  bash tools/SETUP-AGY-LINUX.sh --print-prompt\n\n'

  printf 'CRITICAL UBUNTU 24.04.5 LTS SAFETY REMINDERS:\n'
  printf '  - NEVER use amdgpu-install! Install/manage ROCm 10.2 strictly via apt (sudo apt install amdrocm10.2-gfx1101).\n'
  printf '  - Keep /mnt/win-k-models mounted strictly read-only (ro) via tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh — never write to Windows K:\\Models from Linux.\n'
  printf '  - Keep 0-SSD invariants active (vm.swappiness=0, active swap = 0) and never mix Windows 11 and Linux numeric profiles.\n'
}

main() {
  parse_args "$@"
  step_repo_and_branch
  step_preflight_audit
  step_detect_headless
  step_local_setup
  step_next_command_and_reminders
}

main "$@"
