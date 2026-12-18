# RX 7800 XT Telemetry & Inference Output Metrics Map (Wave 3 / Track T4)

Audit of dead, idle-only, and missing telemetry across `tools/` plus exact stdout/stderr/JSON stat emitters across `engine/src/` so Phase 3B can wire zero-overhead live telemetry and accurate log parsing into `tools/rx7800xt_fast_board_loop.py` and `tools/ROCM-TELEMETRY-WATCH-LINUX.sh`.

---

## 1. Dead, Idle-Only, and Missing Telemetry Across `tools/`

### 1.1 `tools/rx7800xt_fast_board_loop.py`

| Metric / Field | Current State (Line Ref) | Defect / Root Cause | Phase 3B Fix |
| --- | --- | --- | --- |
| `gpu_busy_pct` / `gpu_occupancy_pct` | **Idle-only (~0%)** (`L591-603`, `L1041-1042`, `L1244`) | `SubprocessRunner.run_step()` runs `subprocess.run()` synchronously and calls `self._gpu_probe()` **once after process exit** (`L603`), when the GPU is already idle. | Spawn a lightweight background sampler thread (100–250 ms) around `subprocess.Popen` to record live `gpu_busy_pct` (mean/p50/max) while the child PID is alive. |
| `gtt_used_mib` / `gtt_total_mib` | **Missing** (`read_gpu_snapshot`, `L298-330`) | Only reads `mem_info_vram_total`, `mem_info_vram_used`, `gpu_busy_percent`. Silent VRAM→GTT spill is invisible. | Read `mem_info_gtt_used` and `mem_info_gtt_total` from the same `/sys/class/drm/cardN/device/` node; track peak GTT MiB per step. |
| `hwmon` temp / power / clocks / fan | **Missing** (`L298-330`) | Does not read `hwmon/hwmon*` or `pp_dpm_{sclk,mclk}`; thermal throttling or clock droop during A/B is undetected. | Read `temp1_input` (edge °C/1000), `temp2_input` (junction °C/1000), `power1_average` (fallback `power1_input`, µW→W), `fan1_input` (RPM) / `pwm1`, and active `*` line of `pp_dpm_sclk` / `pp_dpm_mclk`. |
| `pgmajfault_delta` | **Missing** (`read_swap_snapshot`, `L257-295`) | Reads `pswpin`/`pswpout` from `/proc/vmstat`, but omits `pgmajfault` (major page faults from disk/mmap). | Parse `pgmajfault` from `/proc/vmstat` pre/post step and emit `pgmajfault_delta` (mirrors `BENCH-SOTA-PROFILES-AB-LINUX.sh:L804`). |
| `process_max_rss_mib` | **Missing** (`L580-628`) | Never inspects child `/proc/<pid>/status` (`VmHWM`) or `os.wait4()` `ru_maxrss`. | Capture peak `VmHWM` (KiB→MiB) during live polling (and/or `ru_maxrss` via `os.wait4` on exit). |
| `edit_to_first_valid_result_s` | **Manual-only** (`L794`, `L1234-1242`, `L1429`) | Requires passing `--edit-timestamp <epoch>` manually; otherwise silently falls back to `first_valid_mono - loop_start_mono`. | When `--edit-timestamp` is omitted, auto-derive from the newest mtime of dirty git-tracked files (`git status --porcelain`), falling back to `git log -1 --format=%ct`. |
| `ttft_ms`, `prefill_tok_s`, `tpot_ms`, `mtp_accept_rate`, `hip_graph_hits` | **Not parsed** (`parse_strata_output`, `L379-415`) | Only parses generic `tok/s`, `ms/round`, `load`, `token_hash`, `kld`, `vram_free/peak`, `needle`. Misses `strata` `prefill ... (time to first token ...)` and `decode ... -> ... tok/s` lines (note: `_TOK_S_RE` requires `:` or `=` after `decode`, which does **not** match real `strata` output `decode 128 tokens in ... -> 42.10 tok/s`!). | Add exact per-binary parsers from Section 2; compute `tpot_ms = 1000.0 / decode_tok_s` (or `decode_ms / decode_tokens`) when not printed directly. |
| `--stats` in `FORBIDDEN_PROFILER_TOKENS` | **False-positive collision** (`L66`) | `FORBIDDEN_PROFILER_TOKENS` includes bare `"--stats"` (intended for `rocprof --stats`), which blocks `strata --stats` (a low-overhead post-run summary printer). Meanwhile, `STRATA_COMMIT_TIMING`, `STRATA_DRAFT_TIMING`, `STRATA_IO_STATS`, `STRATA_ROUTE_STATS`, `STRATA_MTP_PROFILE`, and `--stage-timing` are **missing** from the forbidden lists! | Allow `--stats` on `strata` binaries (only block `--stats` when paired with `rocprof`/`rocprofv3`), and add `--stage-timing` + all diagnostic `STRATA_*` timing env vars to `FORBIDDEN_PROFILER_*`. |

### 1.2 Other `tools/` Scripts

| Script | What It Currently Collects | Gaps / Defects |
| --- | --- | --- |
| `tools/ROCM-TELEMETRY-WATCH-LINUX.sh` | Live 1s poll (table/csv/jsonl): `vram_used/total_mib`, `gpu_busy_pct`, `sclk_mhz`, `mclk_mhz`, `temp_edge_c`, `temp_junction_c`, `power_w`, `mem_total/available/used_mib`, `swap_total/used_mib`, `zero_ssd_ok`. | Missing: `gtt_used_mib` / `gtt_total_mib` (`mem_info_gtt_used`), `fan_rpm` (`fan1_input`), `/proc/vmstat` deltas (`pswpin`, `pswpout`, `pgmajfault`), `/proc/diskstats` NVMe read/write KiB deltas, and optional `--pid <PID>` `VmRSS`/`VmHWM` tracking. |
| `tools/BENCH-WAVE-XY-AB-LINUX.sh` | 100 ms bash poll of `mem_info_vram_used` + `SwapUsed`; pre/post `/proc/diskstats` NVMe read sectors; parses `prefill` & `decode` `tok/s` (`L908-924`). | **Bug**: passes `--stage-timing` on timed A/B runs (forces `--no-capture` / disables fused fast paths; see §3). Missing: `gpu_busy_pct`, `gtt_used_mib`, hwmon temps/power/clocks, `pgmajfault`, `VmHWM`, `ttft_ms`, `mtp_accept_rate`. |
| `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` | 100 ms bash poll of `mem_info_vram_used` + `VmHWM` (`L971-997`); parses `prefill`, `ttft_ms`, `decode`, `R4 expert-cache hits` / `decode expert cache hit rate`, `KV streaming` (`L1139-1171`). | **Bug**: passes `--stage-timing` (`L911`) without `--no-capture` (exits rc=2 on real `strata`!). Missing: `gpu_busy_pct`, `gtt_used_mib`, hwmon temps/power/clocks, `pgmajfault`/`pswpin`/`pswpout`, `mtp_accept_rate`. |
| `tools/BENCH-SOTA-PROFILES-AB-LINUX.sh` | 100 ms poll of `mem_info_vram_used`; pre/post `/proc/vmstat` (`pswpin`, `pswpout`, `pgmajfault`) + `/proc/diskstats` NVMe write sectors (`L801-807`); parses `prefill`, `decode`, `ttft_ms` (`L836-852`). | Missing: `gpu_busy_pct`, `gtt_used_mib`, hwmon temps/power/clocks, `VmHWM`, NVMe read sectors, `mtp_accept_rate`, `hip_graph_hits`. |
| `tools/AGY-VERIFY-RX7800XT-LINUX.sh` | Orchestrator delegating Stage 5 to `BENCH-LONGCTX-RX7800XT-LINUX.sh` and summarizing `prefill_tps`, `decode_tps`, `peak_vram_mib` (`L1336-1345`). | Inherits all telemetry gaps from `BENCH-LONGCTX-RX7800XT-LINUX.sh`; does not surface `ttft_ms`, `gtt_used_mib`, `gpu_busy_pct`, or `mtp_accept_rate`. |
| `tools/RUN-NEMOCHONK-BOARD-LINUX.sh` | Preflight (`0` active swaps, `HSA_OVERRIDE_GFX_VERSION` unset) + `ctest -R '^nemochonk_board_(router|gdp|dsa)$'` (`L1-33`). | Functional kernel board test runner only; no hardware telemetry or inference throughput parsing. |

---

## 2. Exact Engine Output Patterns & Verified Regexes

All format strings below were verified directly against `engine/src/` at commit `90d708a`.

### 2.1 `strata` (Main Engine — `engine/src/program/generate.cpp`)

| Metric | Stream | Exact Format String & Source Line | Verified Regex |
| --- | --- | --- | --- |
| **Decode throughput & latency** | stdout | `%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n` (`"decode"`, `L27450`) | `^decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s` |
| **Prefill throughput & TTFT** | stdout | `%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n` (`"prefill"`, `L27453`) | `^prefill\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s(?:\s+\(time to first token\s+([\d.]+)\s+ms\))?` |
| **TPOT (derived / `--stats`)** | stdout | `%-24s %.3f ms/token (WALL CLOCK: embed, layers, head, sample)\n` (`"  per token"`, `L27515`, requires `--stats`) | `^\s*per token\s+([\d.]+)\s+ms/token` (fallback: `decode_ms / decode_tokens`) |
| **MTP Speculation accept rate** | stdout | `%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n` (`"speculation"`, `L27283`) | `^speculation\s+(\d+)\s+rounds\s+of\s+(\d+),\s+drafts\s+accepted\s+(\d+)\s+of\s+(\d+)\s+\(([\d.]+)\),\s+([\d.]+)\s+tokens\s+per\s+round` |
| **MTP Batch accept rate** (`--serve`) | stderr | `strata batch: MTP proposals accepted %lld of %lld (%.1f%%)\n` (`L19083`) | `strata batch:\s+MTP proposals accepted\s+(\d+)\s+of\s+(\d+)\s+\(([\d.]+)%\)` |
| **Serve request summary** | stderr | `... %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, ...` (`L25586`) | `(\d+)\s+generated\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s+drafts\s+accepted\s+(\d+)\s+of\s+(\d+)` |
| **Token HIP graph hits / calls** | stderr / stdout | `strata generate: token graph captured (48 layers, one launch per token)\n` (`L11821`)<br>`%-24s wait for rings %.3f  pool %.3f ms/token  (%lld flushes over %lld positions)\n` (`"  token graph"`, `L27576`, `--stats`) | `^\s*token graph\s+wait for rings\s+([\d.]+)\s+pool\s+([\d.]+)\s+ms/token\s+\((\d+)\s+flushes\s+over\s+(\d+)\s+positions\)` |
| **Expert cache hit rate** | stdout / stderr | `  R4 expert-cache hits   %lld of %lld = %.4f ...` (`L27562`, `--stats`)<br>`strata serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)` (`L25612`) | `R4 expert-cache hits\s+(\d+)\s+of\s+(\d+)\s+=\s+([\d.]+)` or `decode expert cache hit rate:\s+([\d.]+)%` |
| **KV streaming VRAM hit %** | stderr | `strata serve: KV streaming: %.2f%% of %llu block reads hit VRAM, ...` (`L25747`) | `KV streaming:\s+([\d.]+)%\s+of\s+(\d+)\s+block reads hit VRAM` |
| **Model weight load time** | stderr | `strata generate: %llu MiB of weights loaded from %s in %.1f s (...)` (`L6383`) | `strata generate:\s+(\d+)\s+MiB\s+of\s+weights\s+loaded\s+from\s+.+?\s+in\s+([\d.]+)\s+s` |
| **Output token IDs** | stdout | `output  : <id> <id> ...` (`L27446`) | `^output\s*:\s*(.+)$` |

### 2.2 `strata-q4-lite` (`engine/src/q4lite/q4_main.cpp`)

| Metric | Stream | Exact Format String & Source Line | Verified Regex |
| --- | --- | --- | --- |
| **Prefill & Plain Decode** | stdout | `prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n` (`L523`) | `^prompt\s+\d+\s+\((\d+)\s+tokens\):\s+prefill\s+([\d.]+)\s+s;\s+plain\s+decode\s+(\d+)\s+tokens\s+([\d.]+)\s+s\s+\(([\d.]+)\s+tok/s\)` |
| **MTP Spec Decode** | stdout | `  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s` (`L547`) | `^\s*spec\s+K=(\d+):\s+(\d+)\s+tokens,\s+(\d+)\s+rounds\s+\(([\d.]+)\s+tok/round\),\s+decode\s+([\d.]+)\s+s\s+\(([\d.]+)\s+tok/s;\s+verify\s+([\d.]+)\s+ms/round,\s+mtp\s+([\d.]+)\s+ms/round,\s+launch\s+([\d.]+)\s+ms/round\)` |
| **MTP Acceptance per step** | stdout | `  acceptance per step: step1 %.3f (%ld/%ld) ...` (`L551-552`) | `step(\d+)\s+([\d.]+)\s+\((\d+)/(\d+)\)` |
| **Multi-prompt Summary** | stdout | `SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step: ...` (`L571`) | `^SUMMARY:\s+(\d+)\s*/\s*(\d+)\s+prompts\s+identical;\s+plain\s+([\d.]+)\s+tok/s,\s+spec\s+K=(\d+)\s+([\d.]+)\s+tok/s\s+\(x([\d.]+)\);\s+([\d.]+)\s+tokens/round` |
| **Micro-bench decode / window** | stdout | `bench: plain decode step %.3f ms\n` (`L404`)<br>`bench: window N=%d: %.3f ms per window over %d windows (%d fully accepted)\n` (`L425`) | `^bench:\s+plain\s+decode\s+step\s+([\d.]+)\s+ms` / `^bench:\s+window\s+N=(\d+):\s+([\d.]+)\s+ms\s+per\s+window\s+over\s+(\d+)\s+windows\s+\((\d+)\s+fully\s+accepted\)` |
| **Output token IDs** | stdout | `ids: <id> <id> ...` (`L525`, `L555`) | `^ids:\s*(.+)$` |

### 2.3 `strata-q36` (`engine/src/qwen35/q36_engine.cu`)

| Metric | Stream | Exact Format String & Source Line | Verified Regex |
| --- | --- | --- | --- |
| **Bench rep (`--bench-pp`)** | stdout | `bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n` (`L452`) | `^bench\s+(\d+):\s+pp(\d+)\s+([\d.]+)\s+tok/s,\s+tg(\d+)\s+([\d.]+)\s+tok/s` |
| **Plain generate** | stderr | `strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n` (`L533`) | `^strata-q36:\s+prompt\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s+(\d+)\s+generated\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)` |
| **MTP generate** | stderr | `strata-q36: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: %lld of %lld accepted (%.0f%%)\n` (`L511-512`) | `^strata-q36:\s+prompt\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms,\s+(\d+)\s+generated\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\),\s+MTP\s+(\d+)\s+drafts:\s+(\d+)\s+of\s+(\d+)\s+accepted\s+\(([\d.]+)%\)` |
| **Output token IDs** | stdout | `gen: <id> <id> ...` (`L507`, `L529`) | `^gen:\s*(.+)$` |

### 2.4 `strata-nemochonk` (`engine/src/nemochonk/`)

| Metric | Channel | Exact Format / Schema & Source Line | Notes |
| --- | --- | --- | --- |
| **HTTP/SSE JSON `timings`** | HTTP JSON (`nemochonk_serve.hpp:L624-635`) | `{"ttft_first_token_ms":%.3f,"ttft_first_visible_answer_ms":%.3f,"total_ms":%.3f,"prompt_tokens":%u,"completion_tokens":%u,"mtp_draft_k":%u,"mtp_ema_accept_rate":%.4f}` | Parse JSON directly when benchmarking via HTTP/SSE; derive `tpot_ms = (total_ms - ttft_first_token_ms) / max(1, completion_tokens - 1)`. |
| **RDNA3 WMMA Warmup** | stdout (`nemochonk_main.cpp:L1780`) | `[strata-nemochonk] rdna3_wmma_warmup: warmed_up=%s tiles=%u elapsed_ms=%.3f ...` | Regex: `\[strata-nemochonk\]\s+rdna3_wmma_warmup:\s+warmed_up=(\w+)\s+tiles=(\d+)\s+elapsed_ms=([\d.]+)` |
| **CLI single-prompt gap** | — | `nemochonk_loop.cpp:L715-744` computes `prefill_ms`, `decode_ms`, `ttft_first_token_ms`, `mtp_total_accepted`, `mtp_final_ema_accept`, but `nemochonk_main.cpp` does not yet emit a CLI `prefill/decode tok/s` stdout summary line. | Parse HTTP JSON `timings` until CLI stdout summary is added. |

### 2.5 `strata-inkling` (`engine/src/inkling2/ink_main.cpp`)

| Metric | Stream | Exact Format String & Source Line | Verified Regex |
| --- | --- | --- | --- |
| **Bench summary** | stdout | `[bench] backend=%s format=%s parallel=%d gpus=%d kv=%s prompt=%d gen=%d \| prefill=%.1f ppts (%.2fs) \| decode=%.1f tps agg (%.1f tps/slot, %.2fs)\n` (`L338`) | `^\[bench\].*?prompt=(\d+)\s+gen=(\d+)\s+\|\s+prefill=([\d.]+)\s+ppts\s+\(([\d.]+)s\)\s+\|\s+decode=([\d.]+)\s+tps\s+agg\s+\(([\d.]+)\s+tps/slot,\s+([\d.]+)s\)` |
| **Logits FNV-1a hash** (`INK_LOGITS_HASH=1`) | stderr | `[logits-hash] step %d %016llx\n` (`L1327`) | `^\[logits-hash\]\s+step\s+(-?\d+)\s+([0-9a-fA-F]{16})` |

---

## 3. Telemetry Policy: Default-ON Zero-Overhead vs. Diagnostic/Profile-Stage-Only

### 3.1 Default-ON Zero-Overhead Telemetry (Safe for All Timed A/B & Qualify Runs)

These run **outside the GPU kernel hot path** (background Python/bash thread or post-exit log parsing) and introduce zero GPU synchronization or graph-capture perturbation:

1. **AMDGPU Sysfs Live Sampler (100–250 ms background thread while child PID is alive)**:
   - `/sys/class/drm/cardN/device/gpu_busy_percent` → `gpu_busy_pct` (mean, p50, max)
   - `/sys/class/drm/cardN/device/mem_info_vram_used`, `mem_info_vram_total` → `vram_used_mib` (peak, end), `vram_free_mib`
   - `/sys/class/drm/cardN/device/mem_info_gtt_used`, `mem_info_gtt_total` → `gtt_used_mib` (peak, end)
   - `/sys/class/drm/cardN/device/pp_dpm_sclk`, `pp_dpm_mclk` → active `*` clock (`sclk_mhz`, `mclk_mhz`)
   - `/sys/class/drm/cardN/device/hwmon/hwmon*/{temp1_input,temp2_input,power1_average,power1_input,fan1_input,pwm1}` → `temp_edge_c`, `temp_junction_c`, `power_w`, `fan_rpm`
2. **Host `/proc` & Process Resource Counters (pre/post + live poll)**:
   - `/proc/vmstat`: `pswpin`, `pswpout`, `pgmajfault` → `swap_delta_in`, `swap_delta_out`, `pgmajfault_delta`
   - `/proc/meminfo`: `SwapTotal`, `SwapFree`, `MemTotal`, `MemAvailable` → `swap_used_kb`, `ram_available_mib`
   - `/proc/<pid>/status`: `VmHWM` / `VmRSS` (or `os.wait4()` `ru_maxrss`) → `process_max_rss_mib`
   - `/proc/diskstats`: NVMe `sectors_read` (`$6`) and `sectors_written` (`$10`) deltas (× 512 B)
3. **Post-Run Stdout/Stderr/JSON Parsing**:
   - All patterns in Section 2 (`decode_tok_s`, `prefill_tok_s`, `ttft_ms`, `tpot_ms`, `mtp_accept_rate`, `hip_graph_hits`/flushes, `expert_hit_rate_pct`, `kv_vram_hit_pct`, `load_s`).
   - `strata --stats` (prints post-run host/counter summary without disabling HIP graphs or inserting GPU events).

### 3.2 Diagnostic / Profile-Stage-Only Timers (MUST NEVER Be Enabled in Timed A/B Runs)

These insert `hipEventRecord` synchronization points, execute hot-path syscalls, write disk traces, or **disable HIP graph capture / fused kernel fast paths**. They are allowed **only** in `--profile-stage` (`is_timed=False`) or standalone diagnostic runs:

| Flag / Env Var / Tool | Engine Location | Perturbation / Why Forbidden in Timed A/B |
| --- | --- | --- |
| `STRATA_COMMIT_TIMING=1` | `engine/src/core/verify_runtime.inl:L282-290`, `generate.cpp:L26863` | Inserts `hipEvent` pair around commit graph and disables batched/async commit fast path. |
| `STRATA_DRAFT_TIMING=1` | `engine/src/core/mtp_prefill_draft.inl:L492,585,702`, `mtp_batch_slots.inl:L472` | Inserts `hipEvent` pairs around every draft graph launch and disables MTP fast paths (`return -1` at `L585`). |
| `STRATA_MTP_PROFILE=1` | `engine/src/core/mtp_bind_record.inl:L3,22`, `mtp_load_bind.inl:L626`, `mtp_prefill_draft.inl:L585,701` | Records per-stage GPU stamps inside MTP round graphs and disables native expert fast paths. |
| `STRATA_IO_STATS=1` | `engine/src/core/expert_source_resident.inl:L613`, `generate.cpp:L27371` | Invokes `mincore()` syscall on every expert file read on the decode hot path. |
| `STRATA_ROUTE_STATS=1` / `1:layers` | `engine/src/core/verify_init.inl:L868`, `verify_record.inl:L955`, `generate.cpp:L27313-27325` | Allocates per-window routing stat buffers and triggers diagnostic readbacks. |
| `STRATA_VERIFY_PROFILE=1` | `engine/src/program/generate.cpp:L27313` | Records per-stage GPU events per verify window width. |
| `strata --stage-timing` | `engine/src/program/generate.cpp:L6235,6480,11129-11136` | Records GPU events inside every layer, **exits rc=2 unless `--no-capture` is also passed**, and disables fused/exact-Q8 HC fast paths (`!o.stage_timing`). |
| `STRATA_Q4_PROFILE=1` / `q4lite --profile` | `engine/src/q4lite/q4_main.cpp:L253,513-544` | Enables per-kernel GPU profiling in `q4lite` and MTP. |
| `STRATA_SPEC_TRACE`, `STRATA_ROUTE_DUMP`, `STRATA_LOGITS_DUMP`, `STRATA_DUMP_FIRST_LOGITS` | `verify.cpp:L793`, `expert_source_adapter.inl:L276`, `generate.cpp:L26639,26801` | Synchronizes and writes trace/logit dumps to disk (keep `STRATA_DUMP_FIRST_LOGITS` isolated to KLD-check runs, not pure throughput timing). |
| `rocprofv3`, `rocprof`, `omniperf`, `nsys`, `ncu`, `ROCPROFILER_*`, `HSA_TOOLS_LIB` | External profilers | Intercepts HIP/HSA dispatch queues; strictly confined to `--profile-stage`. |

---

## 4. Phase 3B Immediate Wiring Checklist

1. **`tools/rx7800xt_fast_board_loop.py`**:
   - Replace synchronous `subprocess.run()` + post-exit `gpu_probe()` in `SubprocessRunner.run_step()` with `subprocess.Popen` + a 100–250 ms daemon sampler thread recording live `gpu_busy_pct` (mean/max), `vram_used_mib` (peak), `gtt_used_mib` (peak), `hwmon` (`temp_edge_c`, `temp_junction_c`, `power_w`, `fan_rpm`), `sclk_mhz`/`mclk_mhz`, and child `VmHWM` (`process_max_rss_mib`).
   - Extend `SwapSnapshot` with `pgmajfault` from `/proc/vmstat` and emit `pgmajfault_delta`.
   - Extend `parse_strata_output()` with the verified Section 2 regexes for `strata`, `strata-q4-lite`, `strata-q36`, `strata-nemochonk` (JSON `timings`), and `strata-inkling` (`ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `tpot_ms`, `mtp_accept_rate`, `hip_graph_hits`).
   - Auto-populate `edit_timestamp` from newest dirty git file mtime (fallback `HEAD` commit timestamp) when `--edit-timestamp` is omitted.
   - Update `validate_no_profiler_in_timing()`: allow `strata --stats` (block `--stats` only under `rocprof*`), and add `--stage-timing`, `--profile`, `STRATA_COMMIT_TIMING`, `STRATA_DRAFT_TIMING`, `STRATA_MTP_PROFILE`, `STRATA_IO_STATS`, `STRATA_ROUTE_STATS`, `STRATA_VERIFY_PROFILE`, `STRATA_Q4_PROFILE` to the forbidden timing lists.
2. **`tools/ROCM-TELEMETRY-WATCH-LINUX.sh`**:
   - Add `gtt_used_mib` (`mem_info_gtt_used`), `fan_rpm` (`fan1_input`), `/proc/vmstat` deltas (`pswpin_delta`, `pswpout_delta`, `pgmajfault_delta`), `/proc/diskstats` NVMe read/write KiB deltas, and optional `--pid <PID>` `VmRSS`/`VmHWM` columns to table/csv/jsonl output.
3. **Follow-up cleanup for bash bench scripts**:
   - Remove `--stage-timing` from timed A/B invocations in `tools/BENCH-WAVE-XY-AB-LINUX.sh` and `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` (keep `--stats` only).
