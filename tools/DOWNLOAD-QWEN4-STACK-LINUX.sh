#!/usr/bin/env bash
# ==============================================================================
# DOWNLOAD-QWEN4-STACK-LINUX.sh
#
# Turnkey Hugging Face Model Stack Downloader for the Confirmed RX 7800 XT
# (16 GiB VRAM, gfx1101) + 32 GB DDR5 RAM Qwen4-35B-A3B Linux ROCm Stack:
#   1. Core model (IQ3_XXS, ~15.54 GB):
#        ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
#        -> Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
#   2. PLE n-gram table (Q5_1, ~15.36 GB):
#        Configurable via --ple-repo / --ple-file (or PLE_HF_REPO / PLE_HF_FILE)
#        -> ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
#   3. Japanese native output head (~397.85 MiB, optional via --skip-ja-head):
#        executionakata/Qwen4-35B-A3B-ja-kit
#        -> strata/output-head-ja-cond-a20-q6_k.gguf
#   4. Multilingual Fix LoRA (~17.67 MiB GGUF + PEFT, opt-in via --with-ja-lora):
#        LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
#        -> qwen4-35b-a3b-multilingual-fix.gguf + peft/
#
# Features:
#   - Auto-detects `hf` or `huggingface-cli`, with resumable `curl -L -C -` fallback
#   - Pre-flight free disk space check (>= 36 GB by default)
#   - Supports --models-dir, --dry-run, --skip-ja-head, --with-ja-lora
#   - Prints exact ready-to-copy AGY-VERIFY-RX7800XT-LINUX.sh and
#     SERVE-RX7800XT-LINUX.sh commands upon completion
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Defaults ---
MODELS_DIR="${STRATA_MODELS_DIR:-${HOME}/models/qwen4-35b-a3b}"
MIN_FREE_GB=36
DOWNLOADER_MODE="auto"
HF_REVISION="main"

CORE_REPO="${STRATA_CORE_HF_REPO:-ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF}"
CORE_FILE="${STRATA_CORE_HF_FILE:-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"

PLE_REPO="${PLE_HF_REPO:-${STRATA_PLE_HF_REPO:-}}"
PLE_FILE="${PLE_HF_FILE:-${STRATA_PLE_HF_FILE:-Qwen4-35B-A3B-engram-Q5_1.gguf_file}}"

JA_HEAD_REPO="${STRATA_JA_HEAD_HF_REPO:-executionakata/Qwen4-35B-A3B-ja-kit}"
JA_HEAD_FILE="${STRATA_JA_HEAD_HF_FILE:-strata/output-head-ja-cond-a20-q6_k.gguf}"

JA_LORA_REPO="${STRATA_JA_LORA_HF_REPO:-LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA}"
JA_LORA_GGUF_FILE="qwen4-35b-a3b-multilingual-fix.gguf"
JA_LORA_PEFT_CONFIG="peft/adapter_config.json"
JA_LORA_PEFT_WEIGHTS="peft/adapter_model.safetensors"

DRY_RUN=0
SKIP_JA_HEAD=0
WITH_JA_LORA=0
SKIP_SPACE_CHECK=0

if [[ -t 1 ]]; then
  C_CYAN='\033[0;36m'; C_GREEN='\033[0;32m'; C_YELLOW='\033[0;33m'
  C_RED='\033[0;31m';  C_GRAY='\033[0;90m';  C_BOLD='\033[1m'; C_RESET='\033[0m'
else
  C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''; C_GRAY=''; C_BOLD=''; C_RESET=''
fi

usage() {
  cat <<'EOF'
Usage: tools/DOWNLOAD-QWEN4-STACK-LINUX.sh [OPTIONS]

Turnkey Hugging Face downloader for the RX 7800 XT (16 GB VRAM) + 32 GB RAM
Qwen4-35B-A3B Strata Linux ROCm stack.

Target Stack:
  1. Core model (IQ3_XXS, ~15.54 GB):
     ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
       file: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
  2. PLE n-gram table (Q5_1, ~15.36 GB):
     Configurable via --ple-repo / --ple-file (or PLE_HF_REPO / PLE_HF_FILE)
       default local filename: ngram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
  3. Japanese native head (~397.85 MiB):
     executionakata/Qwen4-35B-A3B-ja-kit
       file: strata/output-head-ja-cond-a20-q6_k.gguf
  4. Multilingual Fix LoRA (opt-in via --with-ja-lora, ~17.67 MiB + PEFT):
     LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
       files: qwen4-35b-a3b-multilingual-fix.gguf, peft/adapter_config.json,
              peft/adapter_model.safetensors

Options:
  --models-dir DIR         Destination directory (default: $HOME/models/qwen4-35b-a3b)
  --ple-repo REPO          Hugging Face repo for Q5_1 PLE table (or set PLE_HF_REPO)
  --ple-file PATH          File path inside --ple-repo
                           (default: Qwen4-35B-A3B-engram-Q5_1.gguf_file)
  --core-repo REPO         Override core model HF repo
                           (default: ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  --core-file PATH         Override core model GGUF filename
                           (default: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)
  --ja-head-repo REPO      Override JA native head HF repo
                           (default: executionakata/Qwen4-35B-A3B-ja-kit)
  --ja-head-file PATH      Override JA native head file path
                           (default: strata/output-head-ja-cond-a20-q6_k.gguf)
  --ja-lora-repo REPO      Override Multilingual Fix LoRA HF repo
                           (default: LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
  --revision REV           Hugging Face git revision/branch (default: main)
  --downloader MODE        auto | hf | huggingface-cli | curl (default: auto)
  --min-free-gb N          Minimum required free disk space in GB (default: 36)
  --skip-space-check       Bypass the >= 36 GB free-space check
  --skip-ja-head           Skip downloading executionakata/Qwen4-35B-A3B-ja-kit
  --with-ja-lora           Also download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
  --dry-run                Validate environment, disk space, and print exact download
                           + verify/serve commands without downloading files
  -h, --help               Show this help message

Environment Variables:
  HF_TOKEN / HUGGING_FACE_HUB_TOKEN   Optional Hugging Face auth token (for gated/rate-limited repos)
  STRATA_MODELS_DIR                   Default value for --models-dir
  PLE_HF_REPO / PLE_HF_FILE           Default values for --ple-repo / --ple-file

Examples:
  # Dry-run with default directory
  ./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh --dry-run

  # Download full stack including Q5_1 PLE from your HF repo + JA LoRA
  ./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh \
    --models-dir "$HOME/models/qwen4-35b-a3b" \
    --ple-repo "your-org/Qwen4-35B-A3B-engram-Q5_1" \
    --ple-file "Qwen4-35B-A3B-engram-Q5_1.gguf_file" \
    --with-ja-lora
EOF
}

require_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo -e "${C_RED}Error: ${opt} requires a value.${C_RESET}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)        require_arg "$1" "$#"; MODELS_DIR="$2"; shift 2 ;;
    --ple-repo)          require_arg "$1" "$#"; PLE_REPO="$2"; shift 2 ;;
    --ple-file)          require_arg "$1" "$#"; PLE_FILE="$2"; shift 2 ;;
    --core-repo)         require_arg "$1" "$#"; CORE_REPO="$2"; shift 2 ;;
    --core-file)         require_arg "$1" "$#"; CORE_FILE="$2"; shift 2 ;;
    --ja-head-repo)      require_arg "$1" "$#"; JA_HEAD_REPO="$2"; shift 2 ;;
    --ja-head-file)      require_arg "$1" "$#"; JA_HEAD_FILE="$2"; shift 2 ;;
    --ja-lora-repo)      require_arg "$1" "$#"; JA_LORA_REPO="$2"; shift 2 ;;
    --revision)          require_arg "$1" "$#"; HF_REVISION="$2"; shift 2 ;;
    --downloader)        require_arg "$1" "$#"; DOWNLOADER_MODE="$2"; shift 2 ;;
    --min-free-gb)       require_arg "$1" "$#"; MIN_FREE_GB="$2"; shift 2 ;;
    --skip-space-check)  SKIP_SPACE_CHECK=1; shift ;;
    --skip-ja-head)      SKIP_JA_HEAD=1; shift ;;
    --with-ja-lora)      WITH_JA_LORA=1; shift ;;
    --dry-run)           DRY_RUN=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *)
      echo -e "${C_RED}Unknown option: $1${C_RESET}" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "${MIN_FREE_GB}" =~ ^[0-9]+$ ]] || [[ "${MIN_FREE_GB}" -lt 1 ]]; then
  echo -e "${C_RED}Error: --min-free-gb '${MIN_FREE_GB}' must be a positive integer.${C_RESET}" >&2
  exit 2
fi

case "${DOWNLOADER_MODE}" in
  auto|hf|huggingface-cli|curl) ;;
  *)
    echo -e "${C_RED}Error: invalid --downloader '${DOWNLOADER_MODE}' (expected auto|hf|huggingface-cli|curl).${C_RESET}" >&2
    exit 2
    ;;
esac

# Normalize trailing slash on MODELS_DIR (except root "/")
if [[ "${MODELS_DIR}" != "/" ]]; then
  MODELS_DIR="${MODELS_DIR%/}"
fi

# --- Resolved Local Paths ---
CORE_BASENAME="$(basename "${CORE_FILE}")"
PLE_BASENAME="$(basename "${PLE_FILE}")"
JA_HEAD_BASENAME="$(basename "${JA_HEAD_FILE}")"

CORE_LOCAL_DIR="${MODELS_DIR}"
CORE_LOCAL_PATH="${CORE_LOCAL_DIR}/${CORE_BASENAME}"

PLE_LOCAL_DIR="${MODELS_DIR}/ngram"
PLE_LOCAL_PATH="${PLE_LOCAL_DIR}/${PLE_BASENAME}"

JA_HEAD_LOCAL_DIR="${MODELS_DIR}/ja-kit"
JA_HEAD_LOCAL_PATH="${JA_HEAD_LOCAL_DIR}/${JA_HEAD_FILE}"

JA_LORA_LOCAL_DIR="${MODELS_DIR}/ja-lora"
JA_LORA_GGUF_LOCAL_PATH="${JA_LORA_LOCAL_DIR}/${JA_LORA_GGUF_FILE}"
JA_LORA_PEFT_DIR="${JA_LORA_LOCAL_DIR}/peft"

# --- Helper Functions ---
log_section() {
  echo -e "\n${C_CYAN}${C_BOLD}==> $*${C_RESET}"
}

log_info() {
  echo -e "${C_GRAY}[INFO]${C_RESET} $*"
}

log_ok() {
  echo -e "${C_GREEN}[OK]${C_RESET} $*"
}

log_warn() {
  echo -e "${C_YELLOW}[WARN]${C_RESET} $*"
}

log_err() {
  echo -e "${C_RED}[ERROR]${C_RESET} $*" >&2
}

resolve_downloader() {
  case "${DOWNLOADER_MODE}" in
    hf)
      if ! command -v hf >/dev/null 2>&1; then
        log_err "'hf' requested via --downloader hf, but not found in PATH."
        exit 1
      fi
      echo "hf"
      ;;
    huggingface-cli)
      if ! command -v huggingface-cli >/dev/null 2>&1; then
        log_err "'huggingface-cli' requested via --downloader huggingface-cli, but not found in PATH."
        exit 1
      fi
      echo "huggingface-cli"
      ;;
    curl)
      if ! command -v curl >/dev/null 2>&1; then
        log_err "'curl' requested via --downloader curl, but not found in PATH."
        exit 1
      fi
      echo "curl"
      ;;
    auto)
      if command -v hf >/dev/null 2>&1; then
        echo "hf"
      elif command -v huggingface-cli >/dev/null 2>&1; then
        echo "huggingface-cli"
      elif command -v curl >/dev/null 2>&1; then
        echo "curl"
      else
        log_err "None of 'hf', 'huggingface-cli', or 'curl' found in PATH."
        log_err "Install huggingface_hub CLI: pip install -U \"huggingface_hub[cli]\" (or install curl)."
        exit 1
      fi
      ;;
  esac
}

find_existing_ancestor() {
  local p="$1"
  while [[ ! -d "${p}" && "${p}" != "/" && "${p}" != "." ]]; do
    p="$(dirname "${p}")"
  done
  echo "${p}"
}

check_free_space() {
  if [[ ${SKIP_SPACE_CHECK} -eq 1 ]]; then
    log_warn "Skipping free-space check (--skip-space-check)."
    return 0
  fi

  local probe_dir
  probe_dir="$(find_existing_ancestor "${MODELS_DIR}")"

  local avail_kib
  avail_kib="$(df -Pk "${probe_dir}" | awk 'NR==2 {print $4}')"
  if [[ -z "${avail_kib}" ]] || ! [[ "${avail_kib}" =~ ^[0-9]+$ ]]; then
    log_warn "Could not determine free disk space on '${probe_dir}'."
    return 0
  fi

  # Use decimal GB (1000^3) to match HF file size notation (~15.54 + 15.36 + 0.42 GB)
  # and also display GiB for clarity.
  local avail_gb avail_gib
  avail_gb=$(( (avail_kib * 1024) / 1000000000 ))
  avail_gib=$(( avail_kib / 1048576 ))

  log_info "Disk probe target: ${probe_dir} -> ${avail_gb} GB (${avail_gib} GiB) free (required >= ${MIN_FREE_GB} GB)"

  if [[ "${avail_gb}" -lt "${MIN_FREE_GB}" ]]; then
    if [[ ${DRY_RUN} -eq 1 ]]; then
      log_warn "[DRY-RUN] Free disk space (${avail_gb} GB) is below required ${MIN_FREE_GB} GB."
      log_warn "[DRY-RUN] Real execution will abort unless you free space, change --models-dir, or pass --skip-space-check."
    else
      log_err "Insufficient free disk space on '${probe_dir}': ${avail_gb} GB available, need >= ${MIN_FREE_GB} GB."
      log_err "Free up space, point --models-dir to another volume, or pass --skip-space-check if files already exist."
      exit 1
    fi
  else
    log_ok "Free disk space check passed (${avail_gb} GB >= ${MIN_FREE_GB} GB)."
  fi
}

download_hf_file() {
  local label="$1"
  local repo="$2"
  local repo_file="$3"
  local local_dir="$4"
  local dest_path="$5"

  log_section "${label}"
  log_info "Repo      : ${repo} (rev: ${HF_REVISION})"
  log_info "Remote    : ${repo_file}"
  log_info "Local path: ${dest_path}"

  if [[ -f "${dest_path}" && -s "${dest_path}" ]]; then
    local existing_size
    existing_size="$(du -h "${dest_path}" | awk '{print $1}')"
    log_ok "Already present (${existing_size}): ${dest_path} (skipping download; delete file to re-fetch)."
    return 0
  fi

  local hf_url="https://huggingface.co/${repo}/resolve/${HF_REVISION}/${repo_file}"
  local token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"

  if [[ ${DRY_RUN} -eq 1 ]]; then
    case "${DOWNLOADER}" in
      hf)
        echo "  [DRY-RUN] mkdir -p \"${local_dir}\""
        echo "  [DRY-RUN] hf download \"${repo}\" \"${repo_file}\" --revision \"${HF_REVISION}\" --local-dir \"${local_dir}\""
        ;;
      huggingface-cli)
        echo "  [DRY-RUN] mkdir -p \"${local_dir}\""
        echo "  [DRY-RUN] huggingface-cli download \"${repo}\" \"${repo_file}\" --revision \"${HF_REVISION}\" --local-dir \"${local_dir}\""
        ;;
      curl)
        echo "  [DRY-RUN] mkdir -p \"$(dirname "${dest_path}")\""
        echo "  [DRY-RUN] curl -fL -C - --retry 3 --retry-delay 5 -o \"${dest_path}.part\" \"${hf_url}\" && mv -f \"${dest_path}.part\" \"${dest_path}\""
        ;;
    esac
    return 0
  fi

  mkdir -p "${local_dir}" "$(dirname "${dest_path}")"

  local cli_rc=0
  case "${DOWNLOADER}" in
    hf)
      if ! hf download "${repo}" "${repo_file}" --revision "${HF_REVISION}" --local-dir "${local_dir}"; then
        cli_rc=$?
        log_warn "'hf download' failed (exit ${cli_rc}); attempting curl -L -C - fallback..."
      fi
      ;;
    huggingface-cli)
      if ! huggingface-cli download "${repo}" "${repo_file}" --revision "${HF_REVISION}" --local-dir "${local_dir}"; then
        cli_rc=$?
        log_warn "'huggingface-cli download' failed (exit ${cli_rc}); attempting curl -L -C - fallback..."
      fi
      ;;
    curl)
      cli_rc=1
      ;;
  esac

  if [[ ${cli_rc} -ne 0 ]]; then
    if ! command -v curl >/dev/null 2>&1; then
      log_err "Download failed and 'curl' is not available for fallback."
      exit 1
    fi
    local part_path="${dest_path}.part"
    local -a curl_args=(-fL -C - --retry 3 --retry-delay 5 --progress-bar)
    if [[ -n "${token}" ]]; then
      curl "${curl_args[@]}" -K <(printf 'header = "Authorization: Bearer %s"\n' "${token}") -o "${part_path}" "${hf_url}"
    else
      curl "${curl_args[@]}" -o "${part_path}" "${hf_url}"
    fi
    mv -f "${part_path}" "${dest_path}"
  else
    # hf / huggingface-cli places nested files at ${local_dir}/${repo_file}.
    # If dest_path differs (e.g. flattened PLE filename), move/link cleanly.
    local hf_placed="${local_dir}/${repo_file}"
    if [[ "${hf_placed}" != "${dest_path}" && -f "${hf_placed}" && ! -e "${dest_path}" ]]; then
      mv "${hf_placed}" "${dest_path}"
    fi
  fi

  if [[ ! -s "${dest_path}" ]]; then
    log_err "Expected file missing or empty after download: ${dest_path}"
    exit 1
  fi

  local final_size
  final_size="$(du -h "${dest_path}" | awk '{print $1}')"
  log_ok "Downloaded (${final_size}): ${dest_path}"
}

# ==============================================================================
# Main Execution
# ==============================================================================

DOWNLOADER="$(resolve_downloader)"

log_section "Qwen4-35B-A3B RX 7800 XT (16 GB VRAM + 32 GB RAM) Model Stack Downloader"
log_info "Models directory : ${MODELS_DIR}"
log_info "Downloader       : ${DOWNLOADER} (fallback: curl -L -C -)"
log_info "Dry-run mode     : $([[ ${DRY_RUN} -eq 1 ]] && echo "YES" || echo "NO")"
log_info "Skip JA head     : $([[ ${SKIP_JA_HEAD} -eq 1 ]] && echo "YES" || echo "NO")"
log_info "Include JA LoRA  : $([[ ${WITH_JA_LORA} -eq 1 ]] && echo "YES" || echo "NO")"

check_free_space

# 1. Core Model (IQ3_XXS, ~15.54 GB)
download_hf_file \
  "1/4 Core Model (GSQ-RCO IQ3_XXS, ~15.54 GB)" \
  "${CORE_REPO}" \
  "${CORE_FILE}" \
  "${CORE_LOCAL_DIR}" \
  "${CORE_LOCAL_PATH}"

# 2. PLE n-gram table (Q5_1, ~15.36 GB)
PLE_DOWNLOADED_OR_PRESENT=0
if [[ -f "${PLE_LOCAL_PATH}" && -s "${PLE_LOCAL_PATH}" ]]; then
  log_section "2/4 PLE N-Gram Table (Q5_1, ~15.36 GB)"
  PLE_EXISTING_SIZE="$(du -h "${PLE_LOCAL_PATH}" | awk '{print $1}')"
  log_ok "Already present (${PLE_EXISTING_SIZE}): ${PLE_LOCAL_PATH}"
  PLE_DOWNLOADED_OR_PRESENT=1
elif [[ -n "${PLE_REPO}" ]]; then
  download_hf_file \
    "2/4 PLE N-Gram Table (Q5_1, ~15.36 GB)" \
    "${PLE_REPO}" \
    "${PLE_FILE}" \
    "${PLE_LOCAL_DIR}" \
    "${PLE_LOCAL_PATH}"
  PLE_DOWNLOADED_OR_PRESENT=1
else
  log_section "2/4 PLE N-Gram Table (Q5_1, ~15.36 GB) — Manual / Configurable Source"
  log_warn "No --ple-repo (or PLE_HF_REPO) specified and '${PLE_LOCAL_PATH}' does not exist yet."
  cat <<EOF

  Why this step is configurable:
    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ships BF16 (40.96 GB) and Q8_0 (21.76 GB)
    n-gram tables, whereas the confirmed 32 GB RAM full-RAM PLE configuration uses the
    compact Q5_1 PLE table (~15.36 GB / 14.31 GiB) so it fits alongside the OS & KV cache.

  Choose one of the following to provide the Q5_1 PLE file:
    (A) Re-run with your Hugging Face repo & filename:
        ./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh \\
          --models-dir "${MODELS_DIR}" \\
          --ple-repo "<hf-org-or-user>/<qwen4-ple-q5_1-repo>" \\
          --ple-file "${PLE_FILE}"

    (B) Copy from an existing Windows/local partition:
        mkdir -p "${PLE_LOCAL_DIR}"
        cp -v "/mnt/win_models/Qwen4-35B-A3B-GSQ-RCO/ngram/${PLE_BASENAME}" "${PLE_LOCAL_PATH}"

    (C) Or set environment variables before running:
        export PLE_HF_REPO="<hf-org-or-user>/<qwen4-ple-q5_1-repo>"
        export PLE_HF_FILE="${PLE_FILE}"
EOF
fi

# 3. Japanese Native Output Head (~397.85 MiB)
if [[ ${SKIP_JA_HEAD} -eq 1 ]]; then
  log_section "3/4 Japanese Native Output Head — Skipped (--skip-ja-head)"
else
  download_hf_file \
    "3/4 Japanese Native Output Head (executionakata/Qwen4-35B-A3B-ja-kit, ~397.85 MiB)" \
    "${JA_HEAD_REPO}" \
    "${JA_HEAD_FILE}" \
    "${JA_HEAD_LOCAL_DIR}" \
    "${JA_HEAD_LOCAL_PATH}"
fi

# 4. Optional Multilingual Fix LoRA (--with-ja-lora)
if [[ ${WITH_JA_LORA} -eq 1 ]]; then
  download_hf_file \
    "4/4 Multilingual Fix LoRA GGUF (LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA, ~17.67 MiB)" \
    "${JA_LORA_REPO}" \
    "${JA_LORA_GGUF_FILE}" \
    "${JA_LORA_LOCAL_DIR}" \
    "${JA_LORA_GGUF_LOCAL_PATH}"

  download_hf_file \
    "4/4 Multilingual Fix LoRA PEFT Config (for tools/convert_lmhead_lora.py)" \
    "${JA_LORA_REPO}" \
    "${JA_LORA_PEFT_CONFIG}" \
    "${JA_LORA_LOCAL_DIR}" \
    "${JA_LORA_PEFT_DIR}/adapter_config.json"

  download_hf_file \
    "4/4 Multilingual Fix LoRA PEFT Weights (for tools/convert_lmhead_lora.py)" \
    "${JA_LORA_REPO}" \
    "${JA_LORA_PEFT_WEIGHTS}" \
    "${JA_LORA_LOCAL_DIR}" \
    "${JA_LORA_PEFT_DIR}/adapter_model.safetensors"
else
  log_section "4/4 Multilingual Fix LoRA — Not Requested (pass --with-ja-lora to download)"
fi

# ==============================================================================
# Ready-to-Copy Next Commands
# ==============================================================================

log_section "Stack Summary & Ready-to-Copy Commands"

cat <<EOF
Resolved stack paths:
  Core model (IQ3_XXS) : ${CORE_LOCAL_PATH}
  PLE table  (Q5_1)    : ${PLE_LOCAL_PATH}$([[ ${PLE_DOWNLOADED_OR_PRESENT} -eq 0 ]] && echo "  [PENDING: configure --ple-repo or copy locally]")
EOF

if [[ ${SKIP_JA_HEAD} -eq 0 ]]; then
  echo "  JA native head       : ${JA_HEAD_LOCAL_PATH}"
else
  echo "  JA native head       : (skipped via --skip-ja-head)"
fi

if [[ ${WITH_JA_LORA} -eq 1 ]]; then
  echo "  JA LoRA (GGUF)       : ${JA_LORA_GGUF_LOCAL_PATH}"
  echo "  JA LoRA (PEFT dir)   : ${JA_LORA_PEFT_DIR}"
fi

cat <<EOF

# 1) Export stack environment variables (optional convenience):
export STRATA_MODEL_SHARD1="${CORE_LOCAL_PATH}"
export STRATA_PLE_Q51="${PLE_LOCAL_PATH}"
EOF

if [[ ${SKIP_JA_HEAD} -eq 0 ]]; then
  echo "export STRATA_NATIVE_HEAD_GGUF=\"${JA_HEAD_LOCAL_PATH}\""
fi

if [[ ${WITH_JA_LORA} -eq 1 ]]; then
  cat <<EOF

# Optional: convert LPFchan PEFT LoRA to Strata .lhl format:
python3 "${REPO_ROOT}/tools/convert_lmhead_lora.py" \\
  "${JA_LORA_PEFT_DIR}" \\
  --output "${JA_LORA_LOCAL_DIR}/multilingual-fix.lhl"
EOF
fi

cat <<EOF

# 2) Run 6-stage RX 7800 XT Linux ROCm verification (Antigravity / bare-metal):
./tools/AGY-VERIFY-RX7800XT-LINUX.sh \\
  --model-shard1 "${CORE_LOCAL_PATH}" \\
  --ple-path "${PLE_LOCAL_PATH}" \\
EOF

if [[ ${SKIP_JA_HEAD} -eq 0 ]]; then
  cat <<EOF
  --native-head-gguf "${JA_HEAD_LOCAL_PATH}" \\
  --use-full-ram-ple
EOF
else
  cat <<EOF
  --use-full-ram-ple
EOF
fi

cat <<EOF

# 3) Launch RX 7800 XT Linux ROCm server:
./tools/SERVE-RX7800XT-LINUX.sh \\
  --profile 256k-coding \\
  --model "${CORE_LOCAL_PATH}" \\
  --ngram "${PLE_LOCAL_PATH}"
EOF

if [[ ${SKIP_JA_HEAD} -eq 0 ]]; then
  cat <<EOF

# 3b) Launch Japanese-optimized server (output-head-ja-cond-a20-q6_k.gguf):
./tools/SERVE-RX7800XT-LINUX.sh \\
  --profile japanese-chat \\
  --model "${CORE_LOCAL_PATH}" \\
  --ngram "${PLE_LOCAL_PATH}" \\
  --native-head "${JA_HEAD_LOCAL_PATH}"
EOF
fi

echo ""
if [[ ${DRY_RUN} -eq 1 ]]; then
  log_ok "Dry-run complete. No files were downloaded."
else
  log_ok "Model stack download step complete."
fi
