#!/usr/bin/env bash
# Zero-CLI GUI Installer & Maintenance Wizard for Strata RX 7800 XT
# Target: Ubuntu 24.04.5 LTS + ROCm 10.2 + AMD Radeon RX 7800 XT (16 GB, gfx1101)
#
# Provides a friendly Japanese GUI wizard using zenity (fallback: kdialog -> terminal -> noninteractive)
# for:
#   (a) Applying .patch.gz / .patch files with pre-flight `git apply --check`
#   (b) Running tools/RX7800XT-LINUX-ONECLICK-SETUP.sh & registering the desktop launcher
#   (c) Configuring AMDGPU TTM 85% pages_limit and video/render GPU groups via pkexec
#   (d) Launching the Desktop App via tools/LAUNCH-TAURI-DESKTOP-LINUX.sh
#
# Supports --self-test and --dry-run for headless CI verification without X11/Wayland/sudo/pkexec.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${STRATA_REPO_ROOT:-${DEFAULT_REPO_ROOT}}"

DRY_RUN=0
SELF_TEST=0
ACTION=""
UI_BACKEND=""
FORCE_UI=""
PATCH_FILE_ARG=""

# ------------------------------------------------------------------
# Core RX 7800 XT / ROCm 10.2 invariants (always enforced)
# ------------------------------------------------------------------
enforce_strata_env() {
  unset GPU_MAX_HW_QUEUES || true
  unset HSA_OVERRIDE_GFX_VERSION || true
  unset STRATA_DRIVE_TEMP || true
  unset PAL_DISABLE_SDMA || true

  export STRATA_KV_FP8=0
  export STRATA_NO_ARENA_THP=1
  export STRATA_RX7800XT_AUTO_OPT=1
}

enforce_strata_env

# Cleanup registry for temporary files
TMP_FILES=()
cleanup() {
  local f
  for f in "${TMP_FILES[@]:-}"; do
    [[ -n "${f}" && -e "${f}" ]] && rm -f "${f}" || true
  done
}
trap cleanup EXIT

usage() {
  cat <<'EOF'
Usage: STRATA-RX7800XT-GUI-INSTALLER.sh [OPTIONS]

Zero-CLI GUI wizard for Strata RX 7800 XT (Ubuntu 24.04.5 LTS + ROCm 10.2).

Options:
  --repo-root <dir>     Path to strata-RX7800XT repository root
  --action <name>       Run a single action: menu | patch | setup | ttm | launch
  --patch-file <path>   Pre-select a .patch.gz or .patch file for --action patch
  --ui <backend>        Force UI backend: auto | zenity | kdialog | terminal | noninteractive
  --dry-run             Preview actions, commands, and TTM 85% config without making changes
  --self-test           Run headless self-tests (no X11/Wayland/sudo/pkexec required)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root)
      [[ $# -ge 2 ]] || { echo "[strata-gui-installer] ERROR: --repo-root requires a value." >&2; exit 2; }
      REPO_ROOT="$2"
      shift 2
      ;;
    --repo-root=*)
      REPO_ROOT="${1#*=}"
      shift
      ;;
    --action)
      [[ $# -ge 2 ]] || { echo "[strata-gui-installer] ERROR: --action requires a value." >&2; exit 2; }
      ACTION="$2"
      shift 2
      ;;
    --action=*)
      ACTION="${1#*=}"
      shift
      ;;
    --patch-file)
      [[ $# -ge 2 ]] || { echo "[strata-gui-installer] ERROR: --patch-file requires a value." >&2; exit 2; }
      PATCH_FILE_ARG="$2"
      shift 2
      ;;
    --patch-file=*)
      PATCH_FILE_ARG="${1#*=}"
      shift
      ;;
    --ui)
      [[ $# -ge 2 ]] || { echo "[strata-gui-installer] ERROR: --ui requires a value." >&2; exit 2; }
      FORCE_UI="$2"
      shift 2
      ;;
    --ui=*)
      FORCE_UI="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[strata-gui-installer] ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -d "${REPO_ROOT}" ]]; then
  REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"
fi

# ------------------------------------------------------------------
# UI backend detection: zenity -> kdialog -> terminal -> noninteractive
# ------------------------------------------------------------------
detect_ui_backend() {
  if [[ -n "${FORCE_UI}" && "${FORCE_UI}" != "auto" ]]; then
    printf '%s\n' "${FORCE_UI}"
    return 0
  fi

  local has_display=0
  if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then
    has_display=1
  fi

  if [[ "${has_display}" == "1" ]] && command -v zenity >/dev/null 2>&1; then
    printf 'zenity\n'
  elif [[ "${has_display}" == "1" ]] && command -v kdialog >/dev/null 2>&1; then
    printf 'kdialog\n'
  elif [[ -t 0 && -t 1 ]]; then
    printf 'terminal\n'
  else
    printf 'noninteractive\n'
  fi
}

UI_BACKEND="$(detect_ui_backend)"

# ------------------------------------------------------------------
# UI helper wrappers
# ------------------------------------------------------------------
APP_TITLE="Strata RX 7800 XT かんたんインストーラー"

ui_info() {
  local text="$1"
  case "${UI_BACKEND}" in
    zenity)
      zenity --info --title="${APP_TITLE}" --width=480 --text="${text}" 2>/dev/null || true
      ;;
    kdialog)
      kdialog --title "${APP_TITLE}" --msgbox "${text}" 2>/dev/null || true
      ;;
    *)
      printf '[INFO] %s\n' "${text}"
      ;;
  esac
}

ui_error() {
  local text="$1"
  case "${UI_BACKEND}" in
    zenity)
      zenity --error --title="${APP_TITLE}" --width=500 --text="${text}" 2>/dev/null || true
      ;;
    kdialog)
      kdialog --title "${APP_TITLE}" --error "${text}" 2>/dev/null || true
      ;;
    *)
      printf '[ERROR] %s\n' "${text}" >&2
      ;;
  esac
}

ui_confirm() {
  local text="$1"
  case "${UI_BACKEND}" in
    zenity)
      zenity --question --title="${APP_TITLE}" --width=480 \
        --ok-label="実行する" --cancel-label="キャンセル" --text="${text}" 2>/dev/null
      ;;
    kdialog)
      kdialog --title "${APP_TITLE}" --yesno "${text}" 2>/dev/null
      ;;
    terminal)
      local ans=""
      printf '%s [y/N]: ' "${text}"
      read -r ans || return 1
      [[ "${ans}" =~ ^[Yy]$ ]]
      ;;
    *)
      return 1
      ;;
  esac
}

ui_select_patch_file() {
  if [[ -n "${PATCH_FILE_ARG}" ]]; then
    printf '%s\n' "${PATCH_FILE_ARG}"
    return 0
  fi

  case "${UI_BACKEND}" in
    zenity)
      zenity --file-selection \
        --title="適用するパッチ (.patch.gz / .patch) を選択" \
        --file-filter="Strata パッチ (*.patch.gz *.patch) | *.patch.gz *.patch" \
        --file-filter="すべてのファイル | *" 2>/dev/null || true
      ;;
    kdialog)
      kdialog --title "適用するパッチ (.patch.gz / .patch) を選択" \
        --getopenfilename "${HOME}" "*.patch.gz *.patch | Strata パッチ" 2>/dev/null || true
      ;;
    terminal)
      local p=""
      printf 'パッチファイル (.patch.gz または .patch) のパスを入力: ' >&2
      read -r p || true
      printf '%s\n' "${p}"
      ;;
    *)
      printf '\n'
      ;;
  esac
}

ui_run_with_progress() {
  local message="$1"
  local log_file="$2"
  shift 2

  case "${UI_BACKEND}" in
    zenity)
      (
        set +e
        "$@" >"${log_file}" 2>&1
        rc=$?
        echo "${rc}" > "${log_file}.rc"
        exit "${rc}"
      ) | zenity --progress --pulsate --auto-close --no-cancel \
        --title="${APP_TITLE}" --width=480 --text="${message}" 2>/dev/null || true
      local rc=1
      if [[ -r "${log_file}.rc" ]]; then
        rc="$(tr -d '[:space:]' < "${log_file}.rc")"
        rm -f "${log_file}.rc"
      fi
      return "${rc:-1}"
      ;;
    kdialog)
      local dbus_ref=""
      dbus_ref="$(kdialog --title "${APP_TITLE}" --progressbar "${message}" 0 2>/dev/null || true)"
      set +e
      "$@" >"${log_file}" 2>&1
      local rc=$?
      set -e
      if [[ -n "${dbus_ref}" ]] && command -v qdbus >/dev/null 2>&1; then
        qdbus ${dbus_ref} close >/dev/null 2>&1 || true
      fi
      return "${rc}"
      ;;
    *)
      printf '[RUN] %s\n' "${message}"
      set +e
      "$@" >"${log_file}" 2>&1
      local rc=$?
      set -e
      cat "${log_file}"
      return "${rc}"
      ;;
  esac
}

ui_choose_action() {
  case "${UI_BACKEND}" in
    zenity)
      zenity --list \
        --title="${APP_TITLE}" \
        --text="実行したい操作を選んで「OK」を押してください（ターミナル操作は不要です）:" \
        --width=680 --height=360 \
        --radiolist \
        --column="選択" --column="ID" --column="メニュー" \
        FALSE "patch"  "(a) パッチ (.patch.gz / .patch) を選んで自動適用" \
        TRUE  "setup"  "(b) ワンクリック構築 & デスクトップアイコン作成" \
        FALSE "ttm"    "(c) TTM 85% 上限 & GPU権限をGUIで自動設定" \
        FALSE "launch" "(d) Strata RX 7800 XT デスクトップアプリを起動" \
        --hide-column=2 --print-column=2 2>/dev/null || true
      ;;
    kdialog)
      kdialog --title "${APP_TITLE}" \
        --radiolist "実行したい操作を選んでください:" \
        "patch"  "(a) パッチ (.patch.gz / .patch) を選んで自動適用" off \
        "setup"  "(b) ワンクリック構築 & デスクトップアイコン作成" on \
        "ttm"    "(c) TTM 85% 上限 & GPU権限をGUIで自動設定" off \
        "launch" "(d) Strata RX 7800 XT デスクトップアプリを起動" off 2>/dev/null || true
      ;;
    terminal)
      cat <<'EOF' >&2
============================================================
  Strata RX 7800 XT かんたんインストーラー
============================================================
  1) (a) パッチ (.patch.gz / .patch) を選んで自動適用
  2) (b) ワンクリック構築 & デスクトップアイコン作成
  3) (c) TTM 85% 上限 & GPU権限をGUIで自動設定
  4) (d) Strata RX 7800 XT デスクトップアプリを起動
  q) 終了
EOF
      local choice=""
      printf '番号を入力 [1-4/q]: ' >&2
      read -r choice || true
      case "${choice}" in
        1|a|A|patch)  printf 'patch\n' ;;
        2|b|B|setup)  printf 'setup\n' ;;
        3|c|C|ttm)    printf 'ttm\n' ;;
        4|d|D|launch) printf 'launch\n' ;;
        *)            printf '\n' ;;
      esac
      ;;
    *)
      printf '\n'
      ;;
  esac
}

# ------------------------------------------------------------------
# Core helpers: TTM 85% calculation & patch safety guard
# ------------------------------------------------------------------
compute_ttm_85_params() {
  local mem_total_kb="${1:-}"
  local page_size="${2:-}"

  if [[ -z "${mem_total_kb}" && -r /proc/meminfo ]]; then
    mem_total_kb="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)"
  fi
  if [[ -z "${page_size}" ]]; then
    page_size="$(getconf PAGE_SIZE 2>/dev/null || echo 4096)"
  fi

  if [[ ! "${mem_total_kb:-}" =~ ^[0-9]+$ || "${mem_total_kb:-0}" -le 0 ]]; then
    echo "ERROR: Invalid MemTotal KiB" >&2
    return 1
  fi
  if [[ ! "${page_size:-}" =~ ^[0-9]+$ || "${page_size:-0}" -le 0 ]]; then
    echo "ERROR: Invalid PAGE_SIZE" >&2
    return 1
  fi

  python3 - "${mem_total_kb}" "${page_size}" <<'PY'
import math, sys
mem_kb = int(sys.argv[1])
page_size = int(sys.argv[2])
mem_bytes = mem_kb * 1024
cap85_bytes = int(mem_bytes * 0.85)
pages_limit = cap85_bytes // page_size
gtt_mib = cap85_bytes // (1024 * 1024)
mem_gib = mem_bytes / (1024 ** 3)
cap85_gib = cap85_bytes / (1024 ** 3)
print(f"MEM_GIB={mem_gib:.2f}")
print(f"CAP85_GIB={cap85_gib:.2f}")
print(f"PAGES_LIMIT={pages_limit}")
print(f"GTT_MIB={gtt_mib}")
print(f"PAGE_SIZE={page_size}")
PY
}

# Inspect exactly the bytes that will be checked and applied. Keep the snapshot
# in the parent shell cleanup list; a subshell assignment would lose the trap.
prepare_plain_patch() {
  local input_path="$1" out_path="$2"
  if [[ "${input_path}" == *.gz ]]; then
    gzip -dc -- "${input_path}" > "${out_path}"
  else
    cat -- "${input_path}" > "${out_path}"
  fi
}

check_patch_evidence() {
  python3 "${SCRIPT_DIR}/ci_hardware_free_all.py" --repo-root "${REPO_ROOT}" --check-patch "$1"
}

# ------------------------------------------------------------------
# Action (a): Apply .patch.gz / .patch via GUI file chooser
# ------------------------------------------------------------------
action_apply_patch() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    cat <<EOF
[DRY-RUN] Action (a): パッチ (.patch.gz / .patch) を選んで自動適用
  - UI file filter : *.patch.gz *.patch
  - Safety guard   : preserve historical evidence; allow engine source/header changes
  - Pre-flight     : git -C "${REPO_ROOT}" apply --check <decompressed.patch>
  - Apply          : git -C "${REPO_ROOT}" apply <decompressed.patch>
EOF
    return 0
  fi

  if [[ ! -d "${REPO_ROOT}/.git" && ! -f "${REPO_ROOT}/.git" ]]; then
    ui_error "リポジトリが見つかりません（.git がありません）:\n${REPO_ROOT}"
    return 1
  fi

  local selected=""
  selected="$(ui_select_patch_file)"
  if [[ -z "${selected}" ]]; then
    ui_info "パッチ適用をキャンセルしました。"
    return 0
  fi
  if [[ ! -f "${selected}" || ! -r "${selected}" ]]; then
    ui_error "選択されたパッチファイルが読み込めません:\n${selected}"
    return 1
  fi

  local plain_patch=""
  plain_patch="$(mktemp /tmp/strata-patch-XXXXXX.patch)"
  TMP_FILES+=("${plain_patch}")
  if ! prepare_plain_patch "${selected}" "${plain_patch}"; then
    ui_error "パッチファイルの展開に失敗しました:\n${selected}"
    return 1
  fi

  local evidence_detail=""
  if ! evidence_detail="$(check_patch_evidence "${plain_patch}" 2>&1)"; then
    ui_error "証拠の保持を確認できないため、パッチを適用しません。\n\n${evidence_detail}"
    return 1
  fi

  local log_file
  log_file="$(mktemp /tmp/strata-patch-log-XXXXXX.txt)"
  TMP_FILES+=("${log_file}")

  if ! ui_run_with_progress "パッチの事前チェックを実行中 (git apply --check)..." "${log_file}" \
    git -C "${REPO_ROOT}" apply --check "${plain_patch}"; then
    local detail
    detail="$(head -n 20 "${log_file}" 2>/dev/null || true)"
    ui_error "事前チェックに失敗したため、リポジトリは変更していません。\n\nファイル: ${selected}\n\n${detail}"
    return 1
  fi

  if ! ui_run_with_progress "パッチを適用しています..." "${log_file}" \
    git -C "${REPO_ROOT}" apply "${plain_patch}"; then
    local detail
    detail="$(head -n 20 "${log_file}" 2>/dev/null || true)"
    ui_error "パッチ適用中にエラーが発生しました:\n\n${detail}"
    return 1
  fi

  ui_info "パッチを正常に適用しました！\n\nファイル: $(basename "${selected}")\nリポジトリ: ${REPO_ROOT}"
}

# ------------------------------------------------------------------
# Action (b): One-click setup & desktop icon registration
# ------------------------------------------------------------------
action_oneclick_setup() {
  local setup_script="${REPO_ROOT}/tools/RX7800XT-LINUX-ONECLICK-SETUP.sh"
  if [[ "${DRY_RUN}" == "1" ]]; then
    cat <<EOF
[DRY-RUN] Action (b): ワンクリック構築 & デスクトップアイコン作成
  - Script : bash "${setup_script}" --repo-root "${REPO_ROOT}" --dry-run
  - Env    : STRATA_KV_FP8=${STRATA_KV_FP8} STRATA_NO_ARENA_THP=${STRATA_NO_ARENA_THP} STRATA_RX7800XT_AUTO_OPT=${STRATA_RX7800XT_AUTO_OPT}
EOF
    if [[ -f "${setup_script}" ]]; then
      bash "${setup_script}" --repo-root "${REPO_ROOT}" --dry-run
    fi
    return 0
  fi

  if [[ ! -f "${setup_script}" ]]; then
    ui_error "セットアップスクリプトが見つかりません:\n${setup_script}"
    return 1
  fi

  local log_file
  log_file="$(mktemp /tmp/strata-setup-log-XXXXXX.txt)"
  TMP_FILES+=("${log_file}")

  if ! ui_run_with_progress "環境チェック・デスクトップアイコン登録を実行しています...\nしばらくお待ちください。" "${log_file}" \
    bash "${setup_script}" --repo-root "${REPO_ROOT}"; then
    local detail
    detail="$(tail -n 25 "${log_file}" 2>/dev/null || true)"
    ui_error "ワンクリック構築でエラーが発生しました。\n\n${detail}"
    return 1
  fi

  local summary
  summary="$(tail -n 12 "${log_file}" 2>/dev/null || true)"
  ui_info "ワンクリック構築 & デスクトップアイコン作成が完了しました！\n\n${summary}"
}

# ------------------------------------------------------------------
# Action (c): Configure AMDGPU TTM 85% pages_limit & GPU groups via pkexec
# ------------------------------------------------------------------
action_configure_ttm_and_gpu() {
  local target_user="${USER:-$(id -un)}"
  local ttm_kv=""
  ttm_kv="$(compute_ttm_85_params)" || {
    ui_error "メモリ容量の取得に失敗しました（/proc/meminfo）。"
    return 1
  }

  local MEM_GIB="" CAP85_GIB="" PAGES_LIMIT="" GTT_MIB="" PAGE_SIZE=""
  eval "${ttm_kv}"

  local current_ttm="未確認"
  if [[ -r /sys/module/ttm/parameters/pages_limit ]]; then
    current_ttm="$(tr -d '[:space:]' < /sys/module/ttm/parameters/pages_limit)"
  fi

  local modprobe_conf
  modprobe_conf="$(cat <<EOF
# Managed by Strata RX 7800 XT GUI Installer (85% pinned-RAM safety cap)
options ttm pages_limit=${PAGES_LIMIT}
options amdgpu gttsize=${GTT_MIB}
EOF
)"

  if [[ "${DRY_RUN}" == "1" ]]; then
    cat <<EOF
[DRY-RUN] Action (c): TTM 85% 上限 & GPU権限をGUIで自動設定 (pkexec)
  - Target user  : ${target_user} (groups: video,render)
  - System RAM   : ${MEM_GIB} GiB -> 85% cap: ${CAP85_GIB} GiB (page_size=${PAGE_SIZE})
  - Current TTM  : ${current_ttm}
  - New config   : /etc/modprobe.d/amdgpu-ttm.conf
${modprobe_conf}
  - Privilege    : pkexec bash <helper_script>  (no raw terminal sudo)
  - Post step    : update-initramfs -u (if installed)
EOF
    return 0
  fi

  if ! command -v pkexec >/dev/null 2>&1; then
    ui_error "pkexec（GUIパスワード入力ツール）が見つかりません。\nUbuntu パッケージ policykit-1 / pkexec を確認してください。"
    return 1
  fi

  if ! ui_confirm "以下のシステム設定を GUI パスワード確認 (pkexec) で適用しますか？\n\n・対象ユーザー: ${target_user} (video, render グループへ追加)\n・システム RAM: ${MEM_GIB} GiB\n・TTM 85% 上限: ${CAP85_GIB} GiB (pages_limit=${PAGES_LIMIT}, gttsize=${GTT_MIB} MiB)\n・現在の pages_limit: ${current_ttm}"; then
    ui_info "TTM 85% & GPU権限設定をキャンセルしました。"
    return 0
  fi

  local helper_script
  helper_script="$(mktemp /tmp/strata-ttm-helper-XXXXXX.sh)"
  TMP_FILES+=("${helper_script}")

  cat > "${helper_script}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cat > /etc/modprobe.d/amdgpu-ttm.conf <<'CONF'
${modprobe_conf}
CONF
chmod 0644 /etc/modprobe.d/amdgpu-ttm.conf
usermod -aG video,render "${target_user}"
if command -v update-initramfs >/dev/null 2>&1; then
  update-initramfs -u
fi
EOF
  chmod 0755 "${helper_script}"

  local log_file
  log_file="$(mktemp /tmp/strata-ttm-log-XXXXXX.txt)"
  TMP_FILES+=("${log_file}")

  if ! pkexec bash "${helper_script}" >"${log_file}" 2>&1; then
    local detail
    detail="$(tail -n 20 "${log_file}" 2>/dev/null || true)"
    ui_error "TTM 85% / GPU権限の設定がキャンセルされたか、エラーが発生しました。\n\n${detail}"
    return 1
  fi

  ui_info "TTM 85% 上限 (${CAP85_GIB} GiB) と GPU 権限 (video/render) の設定が完了しました！\n\n設定を完全に反映するため、一度 PC を再起動（または再ログイン）してください。"
}

# ------------------------------------------------------------------
# Action (d): Launch Strata RX 7800 XT Desktop App
# ------------------------------------------------------------------
action_launch_desktop() {
  local launcher="${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"
  if [[ "${DRY_RUN}" == "1" ]]; then
    cat <<EOF
[DRY-RUN] Action (d): Strata RX 7800 XT デスクトップアプリを起動
  - Launcher : bash "${launcher}" --dry-run
  - Enforced : STRATA_KV_FP8=${STRATA_KV_FP8} STRATA_NO_ARENA_THP=${STRATA_NO_ARENA_THP} STRATA_RX7800XT_AUTO_OPT=${STRATA_RX7800XT_AUTO_OPT}
EOF
    if [[ -f "${launcher}" ]]; then
      STRATA_KV_FP8=0 STRATA_NO_ARENA_THP=1 STRATA_RX7800XT_AUTO_OPT=1 \
        bash "${launcher}" --dry-run
    fi
    return 0
  fi

  if [[ ! -f "${launcher}" ]]; then
    ui_error "起動スクリプトが見つかりません:\n${launcher}"
    return 1
  fi

  local log_file
  log_file="$(mktemp /tmp/strata-launch-log-XXXXXX.txt)"
  TMP_FILES+=("${log_file}")

  if STRATA_KV_FP8=0 STRATA_NO_ARENA_THP=1 STRATA_RX7800XT_AUTO_OPT=1 \
     bash "${launcher}" >"${log_file}" 2>&1 & then
    local app_pid=$!
    sleep 1
    if kill -0 "${app_pid}" >/dev/null 2>&1; then
      ui_info "Strata RX 7800 XT デスクトップアプリを起動しました！\n(PID: ${app_pid})\n\n適用設定: STRATA_KV_FP8=0 / STRATA_NO_ARENA_THP=1 / STRATA_RX7800XT_AUTO_OPT=1"
      return 0
    fi
    wait "${app_pid}" || {
      local detail
      detail="$(tail -n 20 "${log_file}" 2>/dev/null || true)"
      ui_error "アプリの起動に失敗しました。\n\n${detail}"
      return 1
    }
  fi
}

# ------------------------------------------------------------------
# Headless --self-test suite (no X11/Wayland/sudo/pkexec needed)
# ------------------------------------------------------------------
run_self_test() {
  local failures=0
  pass() { printf '  [PASS] %s\n' "$1"; }
  fail() { printf '  [FAIL] %s\n' "$1" >&2; failures=$((failures + 1)); }

  echo "[strata-gui-installer] Running --self-test ..."

  # 1. Enforced invariants & forbidden env vars
  GPU_MAX_HW_QUEUES=1 HSA_OVERRIDE_GFX_VERSION=11.0.0 STRATA_DRIVE_TEMP=1 PAL_DISABLE_SDMA=1 \
    enforce_strata_env
  if [[ "${STRATA_KV_FP8:-}" == "0" && "${STRATA_NO_ARENA_THP:-}" == "1" && "${STRATA_RX7800XT_AUTO_OPT:-}" == "1" ]]; then
    pass "Enforced env invariants (STRATA_KV_FP8=0, STRATA_NO_ARENA_THP=1, STRATA_RX7800XT_AUTO_OPT=1)"
  else
    fail "Enforced env invariants mismatch"
  fi
  if [[ -z "${GPU_MAX_HW_QUEUES:-}" && -z "${HSA_OVERRIDE_GFX_VERSION:-}" && -z "${STRATA_DRIVE_TEMP:-}" && -z "${PAL_DISABLE_SDMA:-}" ]]; then
    pass "Forbidden env vars sanitized"
  else
    fail "Forbidden env vars were not unset"
  fi

  # 2. UI backend fallback detection
  local b_forced=""
  b_forced="$(FORCE_UI=zenity detect_ui_backend)"
  [[ "${b_forced}" == "zenity" ]] && pass "UI backend override (zenity)" || fail "UI backend override failed"
  local b_headless=""
  b_headless="$(DISPLAY="" WAYLAND_DISPLAY="" FORCE_UI="" detect_ui_backend < /dev/null)"
  if [[ "${b_headless}" == "noninteractive" || "${b_headless}" == "terminal" ]]; then
    pass "Headless UI fallback detected (${b_headless})"
  else
    fail "Unexpected headless UI backend: ${b_headless}"
  fi

  # 3. TTM 85% pages_limit math (64 GiB = 67108864 KiB, 4096 B pages -> 14260633 pages, 55705 MiB)
  local ttm_out=""
  ttm_out="$(compute_ttm_85_params 67108864 4096)"
  if grep -q '^PAGES_LIMIT=14260633$' <<< "${ttm_out}" && grep -q '^GTT_MIB=55705$' <<< "${ttm_out}"; then
    pass "TTM 85% calculation verified (64 GiB -> pages_limit=14260633, gttsize=55705 MiB)"
  else
    fail "TTM 85% calculation unexpected: ${ttm_out}"
  fi

  # 4. A native header edit is valid; deleting archived evidence is not.
  local tmp_dir
  tmp_dir="$(mktemp -d /tmp/strata-gui-selftest-XXXXXX)"
  local bad_patch="${tmp_dir}/bad.patch"
  cat > "${bad_patch}" <<'EOF'
diff --git a/PROGRESS.md b/PROGRESS.md
deleted file mode 100644
--- a/PROGRESS.md
+++ /dev/null
@@ -1 +0,0 @@
-evidence
EOF
  if check_patch_evidence "${bad_patch}" >/dev/null 2>&1; then
    fail "Evidence deletion was allowed"
  else
    pass "Protected evidence deletion blocked"
  fi

  local good_patch="${tmp_dir}/good.patch"
  cat > "${good_patch}" <<'EOF'
diff --git a/engine/include/strata/foo.h b/engine/include/strata/foo.h
--- a/engine/include/strata/foo.h
+++ b/engine/include/strata/foo.h
@@ -1 +1 @@
-old
+new
EOF
  local good_gz="${tmp_dir}/good.patch.gz" unpacked="${tmp_dir}/unpacked.patch"
  gzip -c "${good_patch}" > "${good_gz}"
  if prepare_plain_patch "${good_gz}" "${unpacked}" && check_patch_evidence "${unpacked}"; then
    mkdir -p "${tmp_dir}/repo/engine/include/strata"
    git -C "${tmp_dir}/repo" init -q
    printf 'old\n' > "${tmp_dir}/repo/engine/include/strata/foo.h"
    if git -C "${tmp_dir}/repo" apply --check "${unpacked}" && git -C "${tmp_dir}/repo" apply "${unpacked}" &&
       [[ "$(cat "${tmp_dir}/repo/engine/include/strata/foo.h")" == "new" ]]; then
      pass "Compressed header patch passed retention and git apply --check and was applied"
    else
      fail ".patch.gz header apply failed"
    fi
  else
    fail ".patch.gz unpack or retention check failed"
  fi
  rm -rf "${tmp_dir}"

  # 5. No raw sudo invocation anywhere in executable lines
  if grep -nE '^[[:space:]]*sudo([[:space:]]|$)' "${BASH_SOURCE[0]}" >/dev/null 2>&1; then
    fail "Found raw terminal sudo call in script"
  else
    pass "No raw terminal sudo calls (uses pkexec only)"
  fi

  if [[ "${failures}" -eq 0 ]]; then
    echo "[strata-gui-installer] SELF-TEST PASSED (0 failures)"
    return 0
  else
    echo "[strata-gui-installer] SELF-TEST FAILED (${failures} failures)" >&2
    return 1
  fi
}

# ------------------------------------------------------------------
# Main entrypoint
# ------------------------------------------------------------------
if [[ "${SELF_TEST}" == "1" ]]; then
  run_self_test
  exit $?
fi

if [[ "${DRY_RUN}" == "1" && -z "${ACTION}" ]]; then
  echo "============================================================"
  echo "  Strata RX 7800 XT GUI Installer — DRY RUN"
  echo "============================================================"
  echo "  REPO_ROOT              : ${REPO_ROOT}"
  echo "  UI_BACKEND             : ${UI_BACKEND}"
  echo "  STRATA_KV_FP8          : ${STRATA_KV_FP8}"
  echo "  STRATA_NO_ARENA_THP    : ${STRATA_NO_ARENA_THP}"
  echo "  STRATA_RX7800XT_AUTO_OPT: ${STRATA_RX7800XT_AUTO_OPT}"
  echo ""
  action_apply_patch
  echo ""
  action_oneclick_setup
  echo ""
  action_configure_ttm_and_gpu
  echo ""
  action_launch_desktop
  exit 0
fi

if [[ -z "${ACTION}" ]]; then
  if [[ "${UI_BACKEND}" == "noninteractive" ]]; then
    echo "[strata-gui-installer] No DISPLAY/WAYLAND_DISPLAY and non-interactive stdin."
    echo "  Run with --dry-run, --self-test, or --action <patch|setup|ttm|launch>."
    exit 0
  fi
  ACTION="$(ui_choose_action)"
fi

case "${ACTION}" in
  patch)
    action_apply_patch
    ;;
  setup)
    action_oneclick_setup
    ;;
  ttm)
    action_configure_ttm_and_gpu
    ;;
  launch)
    action_launch_desktop
    ;;
  "")
    exit 0
    ;;
  *)
    echo "[strata-gui-installer] ERROR: Unknown action: ${ACTION}" >&2
    exit 2
    ;;
esac
