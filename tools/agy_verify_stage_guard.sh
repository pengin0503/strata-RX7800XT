#!/usr/bin/env bash
# Sourced by AGY-VERIFY-RX7800XT-LINUX.sh. Only read device counters;
# never kill an active stage or force a device flush.
ssd_budget_start() {
  [[ -n "${SSD_WRITE_DEVICE}" ]] || return 0
  if [[ ${DRY_RUN} -eq 1 ]]; then
    printf '[DRYRUN] SSD write budget: %s / %s GiB (no counter access)\n' "${SSD_WRITE_DEVICE}" "${SSD_WRITE_BUDGET_GIB}"
    return 0
  fi
  local rc=0
  SSD_WRITE_BASELINE="$(python3 "${SCRIPT_DIR}/ssd_write_budget.py" "${SSD_WRITE_DEVICE}")" || rc=$?
  if [[ ${rc} -ne 0 || ! "${SSD_WRITE_BASELINE}" =~ ^[0-9]+$ ]]; then
    OVERALL_FAILED=1
    record_stage ssd_budget_start 'SSD write budget initial counter' FAIL 2 0 "${SSD_WRITE_DEVICE}: counter unavailable or invalid" ''
    return 2
  fi
}

ssd_budget_check() {
  local checkpoint="$1"
  [[ -n "${SSD_WRITE_DEVICE}" && ${DRY_RUN} -eq 0 ]] || return 0
  local rc=0 result status=PASS
  result="$(python3 "${SCRIPT_DIR}/ssd_write_budget.py" "${SSD_WRITE_DEVICE}" --baseline "${SSD_WRITE_BASELINE}" --budget-gib "${SSD_WRITE_BUDGET_GIB}" 2>&1)" || rc=$?
  printf '%s\n' "${result}"
  if [[ ${rc} -ne 0 ]]; then
    status=FAIL
    OVERALL_FAILED=1
  fi
  # Record every completed stage and any failing pre-stage check in the report.
  if [[ ${checkpoint} == after_* || ${rc} -ne 0 ]]; then
    record_stage "ssd_budget_${checkpoint}" 'SSD write budget' "${status}" "${rc}" 0 "${result//$'\n'/; }" ''
  fi
  return "${rc}"
}

run_stage_guarded() {
  local fn="$1" rc=0
  ssd_budget_check "before_${fn}" || return "$?"
  "${fn}" || rc=$?
  ssd_budget_check "after_${fn}" || return "$?"
  if [[ ${rc} -eq 0 ]]; then return 0; fi
  if [[ ${CONTINUE_ON_ERROR} -eq 1 ]]; then
    echo -e "  ${C_YELLOW}[WARN]${C_RESET} ${fn} failed (rc=${rc}); continuing due to --continue-on-error." >&2
    return 0
  fi
  return "${rc}"
}
