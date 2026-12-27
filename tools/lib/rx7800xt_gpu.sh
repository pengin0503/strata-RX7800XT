# Shared Linux ROCr pin for the RX 7800 XT launchers. The launcher must
# use one mask: after ROCr exposes only the chosen GPU, HIP calls it GPU 0.

strata_rx7800xt_rocminfo() {
  LC_ALL=C awk -v requested="${STRATA_RX7800XT_GPU_UUID:-}" '
    function usable_uuid(s) {
      return length(s) == 20 && s ~ /^GPU-[0-9a-fA-F]+$/ && s !~ /^GPU-0+$/
    }
    function flush(    id, known_wrong) {
      if (!agent || type != "GPU") return
      id = gpu++
      if (usable_uuid(uuid)) ++seen[tolower(uuid)]
      if (tolower(name) != "gfx1101") return
      known_wrong = model ~ /(^|[^[:alnum:]])(7700|7800m|7900m|radeon pro|w7700)([^[:alnum:]]|$)/
      if (known_wrong) return
      if (requested && (!usable_uuid(uuid) || tolower(uuid) != tolower(requested))) return
      ++num
      selectors[num] = uuid
      agents[num] = agent
      ordinals[num] = id
      if (model ~ /(^|[^[:alnum:]])7800[[:space:]]+xt([^[:alnum:]]|$)/) {
        ++exact
        exact_at = num
      }
    }
    /^[[:space:]]*Agent[[:space:]]+[0-9]+/ {
      flush()
      agent = "Agent " $2
      sub(/:$/, "", agent)
      name = ""; model = ""; type = ""; uuid = ""
      next
    }
    agent && /^[[:space:]]*Name:[[:space:]]*/ && !name { name = $2; next }
    agent && /^[[:space:]]*[Uu][Uu][Ii][Dd]:[[:space:]]*/ && !uuid { uuid = $2; next }
    agent && /^[[:space:]]*Marketing Name:[[:space:]]*/ {
      model = tolower($0)
      sub(/^[[:space:]]*marketing name:[[:space:]]*/, "", model)
      next
    }
    agent && /^[[:space:]]*Device Type:[[:space:]]*/ { type = $3; next }
    END {
      flush()
      if (requested) {
        if (!usable_uuid(requested) || num != 1 || seen[tolower(requested)] != 1) exit 1
        at = 1
      } else {
        if (exact == 1) at = exact_at
        else if (num == 1) at = 1
        else exit 1
      }
      u = selectors[at]
      # GPU-XX, zeros and duplicate UUIDs are not stable selectors.
      selector = usable_uuid(u) && seen[tolower(u)] == 1 ? u : ordinals[at]
      printf "%s|%s|%s\n", selector, ordinals[at], agents[at]
    }'
}

strata_rx7800xt_kfd() {
  local root="$1" dir props simd ver ordinal=0 count=0 match="" node=""
  [[ -d "$root" && -z "${STRATA_RX7800XT_GPU_UUID:-}" ]] || return 1
  while IFS= read -r dir; do
    [[ "${dir##*/}" =~ ^[0-9]+$ ]] || continue
    props="$dir/properties"
    # A missing node could shift the ordinal. Fail closed rather than guess.
    [[ -r "$props" ]] || return 1
    read -r simd ver < <(LC_ALL=C awk '
      $1 == "simd_count" { s = $2 }
      $1 == "gfx_target_version" { v = $2 }
      END { print s, v }' "$props") || return 1
    [[ "$simd" =~ ^[0-9]+$ ]] || return 1
    [[ "$simd" != 0 ]] || continue
    if [[ "$ver" == 110100 || "$ver" == 1101 ]]; then
      count=$((count + 1))
      match="$ordinal"
      node="${dir##*/}"
    fi
    ordinal=$((ordinal + 1))
  done < <(find "$root" -mindepth 1 -maxdepth 1 -type d | sort -V)
  [[ "$count" == 1 ]] || return 1
  printf '%s|%s|kfd-node-%s\n' "$match" "$match" "$node"
}

# Set selector/ordinal/label on success. Never let an inherited filter
# renumber discovery, and never second-guess a successful runtime listing
# with sysfs if the target is absent or ambiguous.
strata_rx7800xt_discover() {
  local mock_rocminfo="${1:-}" mock_kfd="${2:-}" raw row probe
  local -a command
  STRATA_RX7800XT_PIN_ERROR="no unambiguous gfx1101 (RX 7800 XT) found; refusing to fall back to iGPU. Check rocminfo, or disambiguate with STRATA_RX7800XT_GPU_UUID."
  if [[ -n "$mock_rocminfo" ]]; then
    [[ -r "$mock_rocminfo" ]] || return 1
    row="$(strata_rx7800xt_rocminfo < "$mock_rocminfo")" || return 1
    STRATA_RX7800XT_PIN_SOURCE="mock-rocminfo ($mock_rocminfo)"
  elif [[ -n "$mock_kfd" ]]; then
    row="$(strata_rx7800xt_kfd "$mock_kfd")" || return 1
    STRATA_RX7800XT_PIN_SOURCE="sysfs-kfd ($mock_kfd)"
  else
    probe="${ROCM_PATH:-/opt/rocm}/bin/rocminfo"
    [[ -x "$probe" ]] || probe="$(command -v rocminfo)" || probe=""
    command=(env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES
                 -u GPU_DEVICE_ORDINAL -u HSA_OVERRIDE_GFX_VERSION LC_ALL=C "$probe")
    if [[ -n "$probe" ]] && raw="$(timeout 8s "${command[@]}" 2>/dev/null)"; then
      row="$(strata_rx7800xt_rocminfo <<< "$raw")" || return 1
      STRATA_RX7800XT_PIN_SOURCE="rocminfo"
    else
      row="$(strata_rx7800xt_kfd /sys/class/kfd/kfd/topology/nodes)" || return 1
      STRATA_RX7800XT_PIN_SOURCE="sysfs-kfd"
    fi
  fi
  IFS='|' read -r STRATA_RX7800XT_PIN STRATA_RX7800XT_PIN_ORDINAL STRATA_RX7800XT_PIN_AGENT <<< "$row"
}

strata_rx7800xt_apply() {
  # On AMD HIP, CUDA_VISIBLE_DEVICES is also an alias. Leaving an inherited
  # CUDA UUID here can hide the AMD after ROCr has already selected it.
  unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
  export ROCR_VISIBLE_DEVICES="${STRATA_RX7800XT_PIN}"
  export STRATA_ENGINE_BACKEND=hip
}

# Tighten the detected budget without changing the physical display profile.
strata_rx7800xt_apply_budget() {
  local cap="$1" key value
  for key in STRATA_HIP_SAFE_CAP_MIB STRATA_VRAM_CAP_MIB STRATA_SAFE_HIP_CAP_MIB; do
    [[ -v "$key" ]] || continue
    value="${!key}"
    if [[ ! "$value" =~ ^[0-9]{1,7}$ ]] || (( 10#$value < 1 )); then
      printf 'Invalid %s. Expected a positive integer MiB budget.\n' "$key" >&2
      return 1
    fi
    if (( 10#$value < cap )); then
      cap=$((10#$value))
    fi
  done
  export STRATA_HIP_SAFE_CAP_MIB="$cap"
  export STRATA_VRAM_CAP_MIB="$cap"
}
