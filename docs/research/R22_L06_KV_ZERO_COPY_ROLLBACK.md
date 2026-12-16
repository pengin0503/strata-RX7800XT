# R22 Lane 06: Paged KV-Cache Zero-Copy Block-Table Rollback & GDN State Snapshot Ring

- **Target**: `pengin0503/strata-RX7800XT` (AMD Radeon RX 7800 XT `gfx1101`, 16 GiB GDDR6 VRAM)
- **Track**: Track A Exact (`Delta-KLD = 0.0`)
- **Opt-In Gate**: Default-OFF (`STRATA_R22_ZERO_COPY_ROLLBACK=0`; enable with `STRATA_R22_ZERO_COPY_ROLLBACK=1`)
- **VRAM Safe-Cap Policy**: `STRATA_HIP_SAFE_CAP_MIB=15872` (headless) / `15360` (display), strict 0-SSD spill
- **Date**: 2026-12-16

## 1. Problem Statement

During speculative decoding with draft length $T \in [1, 6]$ on hybrid QSA + GDN architectures, every speculative rejection ($\text{accepted} < T$) in the baseline path incurs two unnecessary memory operations:

1. **GDN Recurrent State Rollback Memcpy**: Restoring the 60 MiB (`62,914,560` bytes) GDN recurrent state buffer from a backup copy on every rejection.
2. **KV-Cache Slot Copy / Zeroing**: Copying or zeroing the $T - \text{accepted}$ rejected token slots (`16,384` bytes/token default across QSA KV layers) before the next decode step.

On RX 7800 XT (`gfx1101`, 624 GB/s peak GDDR6 bandwidth), repeated 60 MiB device-to-device copies on rejection stalls the decode stream and wastes memory bandwidth while offering zero numerical benefit.

## 2. Design (`strata::memory::r22`)

Implemented in `engine/include/strata/memory/r22_kv_zero_copy_rollback.hpp`:

### 2.1 O(1) Paged KV Block-Table Rollback & Refcount Reclamation
- **Logical-to-Physical Block Table**: Sequences map logical token positions to fixed-size physical blocks (`block_tokens = 16`, `256 KiB` per block at `16 KiB/token`).
- **Checkpoint & O(1) Truncation**: `begin_speculative_step(draft_tokens)` captures `SpeculativeCheckpoint` (`committed_seq_len`, `committed_num_blocks`, `committed_gdn_ring_idx`, `committed_gdn_digest`). On `resolve_speculative_step(accepted)`, the logical length truncates to `committed_seq_len + accepted` and `block_table_` shrinks to `ceil(final_seq_len / block_tokens)` in O(1).
- **Zero Slot Copy / Zeroing**: Rejected slots inside the retained tail block become logically unreachable and are overwritten directly on the next decode step.
- **Refcounted Free-Block Reclamation & Prefix Cache**: Unneeded speculative tail blocks decrement their refcount and return to `free_list_` immediately upon reaching `refcount == 0`, with generation counters and an `in_free_list_` guard blocking double-frees. Full blocks pinned in the bounded LRU prefix cache (`refcount == 2` while also referenced by the active sequence) are never corrupted by speculative tail writes and are reclaimed only when both sequence and prefix references drop to zero.

### 2.2 O(1) GDN State Snapshot Ring
- Pre-allocates a ring of `gdn_ring_depth >= max_spec_tokens + 1` slots (`7` slots for $T = 1..6$, `420 MiB` total at `60 MiB`/slot).
- During speculative verification of $T$ draft tokens, step $k \in [1, T]$ writes its updated recurrent state into `gdn_ring[(committed_gdn_ring_idx + k) % gdn_ring_depth]`.
- On resolution with $\text{accepted} \in [0, T]$ tokens, `active_gdn_ring_idx` swaps in O(1) to `(committed_gdn_ring_idx + accepted) % gdn_ring_depth`. Both full rejection ($\text{accepted} = 0$) and partial acceptance ($0 < \text{accepted} < T$) restore the exact recurrent state with **0 bytes copied** and `Delta-KLD = 0.0`.

### 2.3 Strict VRAM Safe-Cap Accounting (0-SSD Spill)
- `PagedKvZeroCopyRollbackManager::evaluate_vram_budget(cfg)` accounts for:
  $$\text{Total VRAM} = \text{base\_reserved} + (\text{num\_physical\_blocks} \times \text{block\_tokens} \times \text{kv\_bytes\_per\_token}) + (\text{gdn\_ring\_depth} \times \text{gdn\_state\_bytes}) + \text{metadata}$$
- Enforces `Total VRAM <= safe_cap_mib * 1 MiB`, clamped to `15872 MiB` (headless) or `15360 MiB` (display). Configurations exceeding the safe cap fail closed with `InitStatus::VramSafeCapExceeded` (zero SSD spill).

## 3. Hard Invariants Compliance

| Invariant | Status | Implementation |
|---|---|---|
| Default-OFF opt-in | Verified | `ZeroCopyRollbackConfig::enabled = false`; `STRATA_R22_ZERO_COPY_ROLLBACK=0` default |
| Zero `static const ... std::getenv` | Verified | Dynamic `read_env_zero_copy_rollback_opt_in()` and `read_env_vram_safe_cap_mib()` |
| Zero raw `atoi(getenv(...))` | Verified | Exact `std::string_view` match and `std::strtoull` with `errno`/`endptr` validation |
| Zero DPP `bound_ctrl=false` | Verified | Host-side memory/ring control plane; no DPP ops |
| `alignas(16)` on structs | Verified | All 9 public structs annotated `alignas(16)` and checked via `static_assert` |

## 4. Verified Test & 10,000-Cycle Stress Results

Compiled and executed with:
```bash
g++ -std=c++20 -O2 -Wall -Wextra \
  -Iartifacts/r22_swarm/lane_06/engine/include \
  artifacts/r22_swarm/lane_06/engine/tests/r22_kv_zero_copy_rollback_test.cpp \
  -o /tmp/r22_l06_test && /tmp/r22_l06_test
```

| Metric | Verified Value |
|---|---|
| Compiler warnings (`-Wall -Wextra -O2`) | `0` |
| `alignas(16)` structs verified | `9 / 9` |
| Randomized stress cycles (`T = 1..6`, accept/reject/prefix-evict/reset) | `10,000` |
| Total rejections (`accepted < T`) | `7,370` |
| Total full accepts (`accepted == T`) | `2,630` |
| Prefix pins / prefix LRU evictions | `1,552` / `1,552` |
| Bytes memcpy eliminated per rejection (min / avg / max) | `62,930,944 B` / `62,953,790.45 B` (`60.04 MiB`) / `63,012,864 B` |
| Total bytes memcpy eliminated across 10,000 cycles | `463,969,435,648 B` (`432.11 GiB`) |
| Exact KV & GDN state mismatches (`Delta-KLD = 0.0`) | `0` |
| 10k-cycle block leak count | `0` |
| 10k-cycle double-free violation count | `0` |
