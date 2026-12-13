#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# tools/SETUP-AGY-LINUX.sh
# Bootstrap & preflight audit for Google Antigravity (agy) on Ubuntu 24.04.5 LTS
# Target: pengin0503/Strata (AMD Radeon RX 7800 XT / gfx1101, dual-boot Win11+Ubuntu)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOME_DIR="${HOME:-}"

MODE="check-only"
STRICT=0

POINTER_START="<!-- STRATA-RX7800XT-POINTER-START -->"
POINTER_END="<!-- STRATA-RX7800XT-POINTER-END -->"

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

usage() {
  cat <<'EOF'
Usage: tools/SETUP-AGY-LINUX.sh [OPTIONS]

Bootstrap and preflight audit helper for Google Antigravity (agy) on Ubuntu 24.04.5 LTS
with zero prior chat history.

Modes (mutually exclusive; default: --check-only):
  --check-only               Read-only preflight audit (makes no changes). Default mode.
  --print-prompt             Print a ready-to-paste Japanese cold-start prompt for a fresh
                             agy chat on Ubuntu 24.04.5 LTS (includes output of
                             `python3 tools/agy_context_pack.py --compact` when available).
  --install-global-pointer   Create/update `<home>/.gemini/AGENTS.md` idempotently with a
                             concise pointer block to this Strata repo and its `.agents/`
                             rules/skills.

Options:
  --repo-dir <dir>           Path to local Strata repository (default: auto-detected).
  --home-dir <dir>           Override target home directory for --install-global-pointer
                             (default: $HOME; useful for safe testing).
  --strict                   In --check-only mode, exit non-zero if any [WARN] occurs.
  -h, --help                 Show this help message and exit.
EOF
}

log_pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf '[PASS] %s\n' "$*"
}

log_warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf '[WARN] %s\n' "$*"
}

log_fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf '[FAIL] %s\n' "$*"
}

log_info() {
  printf '[INFO] %s\n' "$*"
}

require_arg_value() {
  local flag="$1"
  if [[ $# -lt 2 || -z "$2" ]]; then
    printf 'Error: %s requires a non-empty directory argument.\n' "$flag" >&2
    exit 2
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --check-only)
        MODE="check-only"
        shift
        ;;
      --print-prompt)
        MODE="print-prompt"
        shift
        ;;
      --install-global-pointer)
        MODE="install-global-pointer"
        shift
        ;;
      --repo-dir)
        require_arg_value "$1" "${2:-}"
        REPO_DIR="$2"
        shift 2
        ;;
      --home-dir)
        require_arg_value "$1" "${2:-}"
        HOME_DIR="$2"
        shift 2
        ;;
      --strict)
        STRICT=1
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

  if [[ -d "$REPO_DIR" ]]; then
    REPO_DIR="$(cd "$REPO_DIR" && pwd)"
  fi
}

check_repo_files() {
  log_info "Checking Strata repository governance files in: ${REPO_DIR}"

  local required_files=(
    "AGENTS.md"
    ".agents/rules/dual-os-invariants.md"
    ".agents/rules/gfx1101-kernels.md"
  )

  local rel
  for rel in "${required_files[@]}"; do
    if [[ -f "${REPO_DIR}/${rel}" ]]; then
      log_pass "Found required file: ${rel}"
    else
      log_fail "Missing required file: ${rel}"
    fi
  done

  local skill_files=()
  local shopt_nullglob_was_set=0
  if shopt -q nullglob; then
    shopt_nullglob_was_set=1
  fi
  shopt -s nullglob
  skill_files=("${REPO_DIR}"/.agents/skills/*/SKILL.md)
  if [[ "$shopt_nullglob_was_set" -eq 0 ]]; then
    shopt -u nullglob
  fi

  if [[ ${#skill_files[@]} -gt 0 ]]; then
    local skill_names=()
    local sf
    for sf in "${skill_files[@]}"; do
      skill_names+=("$(basename "$(dirname "$sf")")")
    done
    log_pass "Found ${#skill_files[@]} agent skill(s) under .agents/skills/*/SKILL.md: ${skill_names[*]}"
  else
    log_fail "No .agents/skills/*/SKILL.md files found under ${REPO_DIR}/.agents/skills/"
  fi

  if [[ -f "${REPO_DIR}/tools/agy_context_pack.py" ]]; then
    log_pass "Found context packer: tools/agy_context_pack.py"
  else
    log_info "Optional helper not found: tools/agy_context_pack.py"
  fi
}

check_rocm() {
  log_info "Checking ROCm 10.2 toolchain (RX 7800 XT / gfx1101). Use apt packages only. Never use amdgpu-install."

  if command -v hipcc >/dev/null 2>&1; then
    local hipcc_path
    hipcc_path="$(command -v hipcc)"
    log_pass "hipcc available: ${hipcc_path}"
  else
    log_warn "hipcc not found in PATH. Install ROCm 10.2 via apt (amdrocm10.2-gfx1101) — NEVER use amdgpu-install."
  fi

  if command -v rocminfo >/dev/null 2>&1; then
    local rocminfo_path
    rocminfo_path="$(command -v rocminfo)"
    log_pass "rocminfo available: ${rocminfo_path}"
  else
    log_warn "rocminfo not found in PATH. Install ROCm 10.2 via apt (amdrocm10.2-gfx1101) — NEVER use amdgpu-install."
  fi

  if command -v dpkg >/dev/null 2>&1; then
    if dpkg -l amdrocm10.2-gfx1101 2>/dev/null | awk '$1 == "ii" {found=1} END {exit !found}'; then
      log_pass "dpkg package installed: amdrocm10.2-gfx1101"
    else
      log_warn "dpkg package amdrocm10.2-gfx1101 is not installed. Use 'sudo apt install amdrocm10.2-gfx1101' — NEVER use amdgpu-install."
    fi
  else
    log_info "dpkg not available on this host; skipping amdrocm10.2-gfx1101 package check (reminder: NEVER use amdgpu-install)."
  fi
}

check_models_mount() {
  local mount_dir="/mnt/win-k-models"
  log_info "Checking Windows K:\Models read-only mount: ${mount_dir}"

  local is_mounted=0
  local mount_opts=""

  if [[ -r /proc/mounts ]]; then
    mount_opts="$(awk -v target="$mount_dir" '$2 == target {print $4; exit}' /proc/mounts 2>/dev/null || true)"
    if [[ -n "$mount_opts" ]]; then
      is_mounted=1
    fi
  elif command -v mountpoint >/dev/null 2>&1 && mountpoint -q "$mount_dir" 2>/dev/null; then
    is_mounted=1
  fi

  if [[ "$is_mounted" -eq 1 ]]; then
    if [[ ",${mount_opts}," == *",ro,"* ]]; then
      log_pass "${mount_dir} is mounted read-only (ro)"
    else
      log_warn "${mount_dir} is mounted without read-only (ro) option (opts: ${mount_opts:-unknown}). Remount read-only using tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh."
    fi
  else
    log_warn "${mount_dir} is not mounted. Run tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh to mount Windows K:\Models read-only."
  fi
}

check_zero_ssd_swap() {
  log_info "Checking 0-SSD invariants (vm.swappiness=0 and active swap=0)"

  local swappiness=""
  if [[ -r /proc/sys/vm/swappiness ]]; then
    swappiness="$(tr -d '[:space:]' < /proc/sys/vm/swappiness)"
  elif command -v sysctl >/dev/null 2>&1; then
    swappiness="$(sysctl -n vm.swappiness 2>/dev/null | tr -d '[:space:]' || true)"
  fi

  if [[ -z "$swappiness" ]]; then
    log_info "Unable to read vm.swappiness on this host."
  elif [[ "$swappiness" == "0" ]]; then
    log_pass "vm.swappiness is 0 (0-SSD invariant satisfied)"
  else
    log_warn "vm.swappiness is ${swappiness} (expected 0 for strict 0-SSD invariant: sudo sysctl -w vm.swappiness=0)"
  fi

  if [[ -r /proc/swaps ]]; then
    local active_swaps
    active_swaps="$(awk 'NR > 1 && NF > 0 {count++} END {print count + 0}' /proc/swaps)"
    if [[ "$active_swaps" -eq 0 ]]; then
      log_pass "Active swap devices: 0 (strict 0-SSD invariant satisfied)"
    else
      log_warn "Active swap detected (${active_swaps} device(s)). Disable swap (sudo swapoff -a) for strict 0-SSD invariant."
    fi
  else
    log_info "Unable to inspect /proc/swaps on this host."
  fi
}

check_agy_cli() {
  log_info "Checking Google Antigravity CLI availability in PATH"

  local found=0
  if command -v agy >/dev/null 2>&1; then
    log_pass "Found 'agy' CLI: $(command -v agy)"
    found=1
  fi
  if command -v antigravity >/dev/null 2>&1; then
    log_pass "Found 'antigravity' CLI: $(command -v antigravity)"
    found=1
  fi
  if [[ "$found" -eq 0 ]]; then
    log_warn "Neither 'agy' nor 'antigravity' CLI found in PATH."
  fi
}

run_check_only() {
  log_info "=== Strata Linux (Ubuntu 24.04.5 LTS) Antigravity Preflight Audit ==="
  check_repo_files
  check_rocm
  check_models_mount
  check_zero_ssd_swap
  check_agy_cli
  log_info "Preflight summary: pass=${PASS_COUNT}, warn=${WARN_COUNT}, fail=${FAIL_COUNT}"

  if [[ "$FAIL_COUNT" -gt 0 ]]; then
    exit 1
  fi
  if [[ "$STRICT" -eq 1 && "$WARN_COUNT" -gt 0 ]]; then
    exit 1
  fi
  exit 0
}

run_print_prompt() {
  local context_pack=""
  if command -v python3 >/dev/null 2>&1 && [[ -f "${REPO_DIR}/tools/agy_context_pack.py" ]]; then
    context_pack="$(cd "$REPO_DIR" && python3 "${REPO_DIR}/tools/agy_context_pack.py" --compact 2>/dev/null || true)"
  fi

  cat <<EOF
あなたは Ubuntu 24.04.5 LTS 上で起動した Google Antigravity (agy) の新規セッションです。過去のチャット履歴はゼロの状態からコールドスタートします。

まず最初に以下を実行・確認してください:
1. /session-resume を実行し、リポジトリ直下の AGENTS.md を必ず全文確認する。
2. .agents/rules/dual-os-invariants.md と .agents/rules/gfx1101-kernels.md、および .agents/skills/ 配下の関連スキルを読み込む。
3. ローカルリポジトリパス: ${REPO_DIR}

厳守すべき Linux (Ubuntu 24.04.5 LTS / AMD Radeon RX 7800 XT / gfx1101) 不変条件:
- ROCm 10.2 は apt パッケージ (amdrocm10.2-gfx1101) 経由で管理する。amdgpu-install は絶対に使用しない。
- Windows NTFS 共有モデル (/mnt/win-k-models) は必ず読み取り専用 (ro) でマウントし、書き込みを行わない (未マウント時は tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh を参照)。
- 厳格な 0-SSD 不変条件を守る (vm.swappiness=0、アクティブスワップ 0、SSD オフロードや不要なディスク書き込みを避ける)。
- Windows 11 プロファイルと Linux プロファイルの数値設定・パラメータを混在させない。

確認が完了したら、現在のブランチ・最新コミット・環境ステータス (tools/SETUP-AGY-LINUX.sh --check-only の結果) を簡潔に報告し、次の作業指示を待ってください。
EOF

  if [[ -n "$context_pack" ]]; then
    printf '\n--- BEGIN COMPACT CONTEXT PACK (tools/agy_context_pack.py --compact) ---\n'
    printf '%s\n' "$context_pack"
    printf -- '--- END COMPACT CONTEXT PACK ---\n'
  fi
}

build_pointer_block() {
  cat <<EOF
${POINTER_START}
## Strata (RX 7800 XT / gfx1101) — Ubuntu 24.04.5 LTS Local Repo Pointer

- **Local Repository**: \`${REPO_DIR}\`
- **Primary Entrypoint**: Read \`${REPO_DIR}/AGENTS.md\` and run \`/session-resume\` on every fresh session.
- **Rules**:
  - \`${REPO_DIR}/.agents/rules/dual-os-invariants.md\`
  - \`${REPO_DIR}/.agents/rules/gfx1101-kernels.md\`
- **Skills**: \`${REPO_DIR}/.agents/skills/\`
- **Hard Linux Invariants**:
  - ROCm 10.2 via \`apt\` (\`amdrocm10.2-gfx1101\`) only — **never** use \`amdgpu-install\`.
  - Mount Windows \`K:\Models\` strictly read-only at \`/mnt/win-k-models\` (\`tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh\`).
  - Strict 0-SSD invariant: \`vm.swappiness=0\` and active swap \`0\`.
${POINTER_END}
EOF
}

run_install_global_pointer() {
  if [[ -z "$HOME_DIR" ]]; then
    printf 'Error: HOME directory is not set. Pass --home-dir <dir>.\n' >&2
    exit 2
  fi

  local gemini_dir="${HOME_DIR}/.gemini"
  local target_file="${gemini_dir}/AGENTS.md"

  mkdir -p "$gemini_dir"

  local block_tmp=""
  local out_tmp=""
  block_tmp="$(mktemp)"
  out_tmp="$(mktemp)"
  trap 'rm -f "${block_tmp:-}" "${out_tmp:-}"' RETURN

  build_pointer_block > "$block_tmp"

  if [[ ! -f "$target_file" ]]; then
    cp "$block_tmp" "$out_tmp"
  elif grep -Fqx "$POINTER_START" "$target_file" && grep -Fqx "$POINTER_END" "$target_file"; then
    awk -v start="$POINTER_START" -v end="$POINTER_END" -v block_file="$block_tmp" '
      BEGIN {
        in_block = 0
        replaced = 0
      }
      $0 == start && !replaced {
        in_block = 1
        replaced = 1
        while ((getline line < block_file) > 0) {
          print line
        }
        close(block_file)
        next
      }
      in_block {
        if ($0 == end) {
          in_block = 0
        }
        next
      }
      { print }
    ' "$target_file" > "$out_tmp"
  else
    cp "$target_file" "$out_tmp"
    if [[ -s "$out_tmp" ]]; then
      printf '\n' >> "$out_tmp"
    fi
    cat "$block_tmp" >> "$out_tmp"
  fi

  mv "$out_tmp" "$target_file"
  rm -f "$block_tmp"
  log_pass "Updated global Antigravity pointer: ${target_file}"
}

main() {
  parse_args "$@"

  case "$MODE" in
    check-only)
      run_check_only
      ;;
    print-prompt)
      run_print_prompt
      ;;
    install-global-pointer)
      run_install_global_pointer
      ;;
    *)
      printf 'Error: Unsupported mode: %s\n' "$MODE" >&2
      exit 2
      ;;
  esac
}

main "$@"
