#!/usr/bin/env bash
# All-in-one Linux setup script for Strata RX 7800 XT Desktop App (Ubuntu 24.04 + ROCm 10.2).
# Steps:
#   1. Check Linux environment (ROCm / hipcc, TTM pages_limit -> 85% pinned-RAM cap in GiB, node & python3).
#   2. Optionally run developer checks with --verify-repo (python3 tools/ci_hardware_free_all.py --quick).
#   3. Validate tools/LAUNCH-TAURI-DESKTOP-LINUX.sh and register XDG .desktop launcher via
#      tools/INSTALL-DESKTOP-LAUNCHER-LINUX.sh (forwarding --dry-run when requested).
#   4. Print a Japanese 3-step launch summary.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${STRATA_REPO_ROOT:-${DEFAULT_REPO_ROOT}}"
DRY_RUN=0
SKIP_BUILD=0
VERIFY_REPO=0

usage() {
  cat <<'EOF'
Usage: RX7800XT-LINUX-ONECLICK-SETUP.sh [OPTIONS]

All-in-one Linux setup for the Strata RX 7800 XT Desktop App (Ubuntu 24.04 + ROCm 10.2).

Options:
  --repo-root <dir>   Path to strata-RX7800XT repository root
  --skip-build        Skip checking for the optional desktop build
  --verify-repo       Also run the developer hardware-free quick suite (not required for XDG registration)
  --dry-run           Preview checks and forward --dry-run to installer without writing files
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root)
      [[ $# -ge 2 ]] || { echo "[rx7800xt-setup] ERROR: --repo-root requires a value." >&2; exit 2; }
      REPO_ROOT="$2"
      shift 2
      ;;
    --repo-root=*)
      REPO_ROOT="${1#*=}"
      shift
      ;;
    --verify-repo)
      VERIFY_REPO=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[rx7800xt-setup] ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# Linux-only guard.
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
if [[ "${OS_NAME}" != "Linux" ]]; then
  echo "[rx7800xt-setup] ERROR: This setup script supports Linux only (detected: ${OS_NAME})." >&2
  exit 1
fi

if [[ ! -d "${REPO_ROOT}" ]]; then
  echo "[rx7800xt-setup] ERROR: Repository root not found: ${REPO_ROOT}" >&2
  exit 1
fi
REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"

echo "============================================================"
echo "  Strata RX 7800 XT — Linux One-Click Setup (ROCm 10.2)"
echo "============================================================"
echo "  REPO_ROOT : ${REPO_ROOT}"
echo "  DRY_RUN   : ${DRY_RUN}"
echo "  SKIP_BUILD: ${SKIP_BUILD}"
echo ""

# ------------------------------------------------------------------
# Step 1: Check Linux environment (ROCm/hipcc, TTM 85% cap, node, python3)
# ------------------------------------------------------------------
echo "[Step 1/4] Linux 環境チェック"

ROCM_ROOT="${ROCM_PATH:-/opt/rocm}"
if command -v hipcc >/dev/null 2>&1; then
  HIPCC_VER="$(hipcc --version 2>/dev/null | head -n 1 || echo "detected")"
  echo "  [OK]   hipcc   : $(command -v hipcc) (${HIPCC_VER})"
else
  echo "  [WARN] hipcc   : 未検出（ROCm 10.2 を /opt/rocm にインストールしてください）"
fi

if [[ -d "${ROCM_ROOT}" ]]; then
  ROCM_VER="unknown"
  if [[ -r "${ROCM_ROOT}/.info/version" ]]; then
    ROCM_VER="$(tr -d '[:space:]' < "${ROCM_ROOT}/.info/version")"
  fi
  echo "  [OK]   rocm    : ${ROCM_ROOT} (version: ${ROCM_VER})"
else
  echo "  [WARN] rocm    : ${ROCM_ROOT} が見つかりません"
fi

TTM_PAGES_LIMIT_FILE="/sys/module/ttm/parameters/pages_limit"
if [[ -r "${TTM_PAGES_LIMIT_FILE}" ]]; then
  TTM_PAGES="$(tr -d '[:space:]' < "${TTM_PAGES_LIMIT_FILE}")"
  PAGE_SIZE="$(getconf PAGE_SIZE 2>/dev/null || echo 4096)"
  if [[ "${TTM_PAGES}" =~ ^[0-9]+$ && "${PAGE_SIZE}" =~ ^[0-9]+$ ]]; then
    TTM_INFO="$(TTM_PAGES="${TTM_PAGES}" PAGE_SIZE="${PAGE_SIZE}" python3 - <<'PY'
import os
pages = int(os.environ["TTM_PAGES"])
page_size = int(os.environ["PAGE_SIZE"])
total_gib = (pages * page_size) / (1024 ** 3)
cap85_gib = total_gib * 0.85
print(f"{total_gib:.2f} GiB -> 85% pinned-RAM cap: {cap85_gib:.2f} GiB")
PY
    )"
    echo "  [OK]   TTM     : pages_limit=${TTM_PAGES} (${TTM_INFO})"
  else
    echo "  [WARN] TTM     : pages_limit の値が数値ではありません (${TTM_PAGES})"
  fi
else
  echo "  [INFO] TTM     : ${TTM_PAGES_LIMIT_FILE} は読み取り不可または未公開です"
fi

if command -v node >/dev/null 2>&1; then
  echo "  [OK]   node    : $(node --version 2>/dev/null || echo "detected") ($(command -v node))"
else
  echo "  [WARN] node    : 未検出（デスクトップUIのビルド・起動に必要です）"
fi

if command -v python3 >/dev/null 2>&1; then
  echo "  [OK]   python3 : $(python3 --version 2>&1 || echo "detected") ($(command -v python3))"
else
  echo "  [ERROR] python3: 未検出（必須です）" >&2
  exit 1
fi
echo ""

# ------------------------------------------------------------------
# Step 2: Optional developer suite; it does not qualify a desktop install.
# ------------------------------------------------------------------
echo "[Step 2/4] 開発用チェック"
if [[ "${VERIFY_REPO}" == "1" ]]; then
  CI_SCRIPT="${REPO_ROOT}/tools/ci_hardware_free_all.py"
  if [[ ! -f "${CI_SCRIPT}" ]]; then
    echo "  [ERROR] Not found: ${CI_SCRIPT}" >&2
    exit 1
  elif [[ "${DRY_RUN}" == "1" ]]; then
    printf '  [DRY-RUN] Would run: python3 %q --quick\n' "${CI_SCRIPT}"
  else
    (cd "${REPO_ROOT}" && python3 tools/ci_hardware_free_all.py --quick)
    echo "  [OK]   開発用 quick 検証が成功しました。"
  fi
else
  echo "  [INFO] 開発用CIは未実行です（必要な場合は --verify-repo）。"
fi
echo ""

# ------------------------------------------------------------------
# Step 3: Validate launcher & register XDG .desktop app icon
# ------------------------------------------------------------------
echo "[Step 3/4] ランチャー検証・XDG デスクトップアイコン登録"
LAUNCHER="${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"
INSTALLER="${REPO_ROOT}/tools/INSTALL-DESKTOP-LAUNCHER-LINUX.sh"

if [[ ! -f "${LAUNCHER}" ]]; then
  echo "  [ERROR] Launcher not found: ${LAUNCHER}" >&2
  exit 1
fi
bash -n "${LAUNCHER}"
echo "  [OK]   Syntax verified: ${LAUNCHER}"

if [[ ! -f "${INSTALLER}" ]]; then
  echo "  [ERROR] Installer not found: ${INSTALLER}" >&2
  exit 1
fi
bash -n "${INSTALLER}"

if [[ "${SKIP_BUILD}" == "1" ]]; then
  echo "  [INFO] --skip-build 指定のため、ネイティブバイナリのビルド確認をスキップしました。"
else
  RELEASE_DIR="${REPO_ROOT}/app/desktop/src-tauri/target/release"
  if [[ -x "${RELEASE_DIR}/strata-desktop" || -x "${RELEASE_DIR}/strata" || -x "${RELEASE_DIR}/Strata" ]] \
     || command -v strata-desktop >/dev/null 2>&1; then
    echo "  [OK]   デスクトップアプリバイナリを検出しました。"
  else
    echo "  [INFO] 未ビルドの可能性があります。必要なら以下でビルドしてください:"
    echo "         bash \"${REPO_ROOT}/tools/BUILD-TAURI-DESKTOP-LINUX.sh\""
  fi
fi

INSTALL_ARGS=(--repo-root "${REPO_ROOT}")
if [[ "${DRY_RUN}" == "1" ]]; then
  INSTALL_ARGS+=(--dry-run)
fi
bash "${INSTALLER}" "${INSTALL_ARGS[@]}"
echo ""

# ------------------------------------------------------------------
# Step 4: Crystal-clear Japanese 3-step launch summary
# ------------------------------------------------------------------
echo "[Step 4/4] 完了！アプリ起動の3ステップ（Ubuntu）"
cat <<'EOF'
  1. Ubuntu のアプリケーションメニュー（Super キー）を開き、「Strata RX 7800 XT」をクリックして起動します。
  2. 画面内の「RX 7800 XT 最適化プリセット」ドロワーを開き、「モデル自動検出」ドロップダウンから使いたいモデルを選択します
     （ROCm / TTM 85% プリフライト表示が緑・OKになっていることもここで確認できます）。
  3. 用途に合うプリセットボタン（例: Qwen4-35B-A3B 262K 推奨 / NemoChonk-Nano-95B-A7B Compact 16GB ハイブリッド）を選び、
     1クリックで「適用してリロード」を押すとチャットを開始できます。
EOF
