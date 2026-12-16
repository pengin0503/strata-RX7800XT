# R24 GPU-MCU Phase 2 — Lane 07: In-WGP Constrained Sampling

- **Repository**: `pengin0503/strata-RX7800XT`
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32, 64 KiB CTA-LDS cap)
- **OS / Runtime**: Ubuntu 24.04.5 LTS, ROCm 10.2
- **Namespace**: `strata::r24::gpu_mcu`
- **Header**: `engine/gpu_mcu/r24_in_wgp_constrained_sampling.hpp`
- **Test Suite**: `tests/r24_in_wgp_constrained_sampling_test.cpp`

## 1. Architecture Overview

Lane 07 implements a clean-room, header-only C++20 In-WGP Constrained Sampling engine designed to execute the full post-logit penalty, DRY n-gram suffix suppression, equivalence-class JSON DFA masking, and 8-wave Wave32 argmax reduction strictly inside a single RDNA3 Workgroup Processor (WGP) CTA without host round-trips on the happy path. Any budget, structural, hash-probe, DFA-reachability, or numerical fault fails closed (`fallback_to_host = true`, `selected_token = 0xFFFFFFFF`) with an explicit `SamplingFallbackReason`.

## 2. CTA-LDS Byte Budget (50 KiB / 64 KiB Cap)

All LDS allocations are statically checked by `SamplingLdsBudget` and materialized by `alignas(16) SamplingLdsArena` (`static_assert(sizeof(SamplingLdsArena) == 51200)` and `static_assert(kTotalBytes <= 65536)`):

| LDS Partition | Geometry | Exact Bytes | KiB | Purpose |
| :--- | :--- | ---: | ---: | :--- |
| History Ring | `3,072 × 4 B` (`uint32_t`) | 12,288 B | 12 KiB | Chronological token history window |
| Penalty Table | `512 × 4 B` (packed `tok\|cnt`) | 2,048 B | 2 KiB | Hot in-WGP token frequency entries |
| Compact JSON DFA Table | Header + transitions + reachability | 24,576 B | <= 24 KiB | Flat equivalence-class DFA & `min_tokens_to_accept` |
| DRY Open-Addressing Hash | `512 × 8 B` (`tok + max_len`) | 4,096 B | 4 KiB | Suffix match table (max 32 probes) |
| 8-Wave Reduction + Scratch | `256 × 8 B` + `6,144 B` scratch | 8,192 B | 8 KiB | Two-level Wave32 argmax reduction & scratch |
| **Total Allocated** | | **51,200 B** | **50 KiB** | Strictly within RDNA3 64 KiB CTA-LDS cap |
| **Reserved FSM Margin** | `65,536 - 51,200` | **14,336 B** | **14 KiB** | Headroom for persistent GPU-MCU FSM state |

> **O(1) Presence Bitset**: `PresenceBitset` (`8,192 × uint32_t = 32 KiB`) supports up to `262,144` vocab tokens in O(1) bit test/set and resides in WGP-accessible L2/HBM scratch so CTA-LDS remains strictly capped at 50 KiB.

## 3. Exact Penalty & Constraint Pipeline Order

Every candidate token `t` in `[0, vocab_size)` is processed in deterministic order (matching `CpuReferenceConstrainedSampler` bit-for-bit):

1. **Stage 1 — Repetition -> Presence -> Frequency**
   - **Repetition Penalty** (`repetition_penalty` in `(0.0, 10.0]`): if `presence_bitset.Test(t)` is true, `logit = (logit > 0) ? (logit / rep) : (logit * rep)`.
   - **Presence Penalty** (`presence_penalty` in `[-2.0, 2.0]`): if `presence_bitset.Test(t)` is true, `logit -= presence_penalty`.
   - **Frequency Penalty** (`frequency_penalty` in `[-2.0, 2.0]`): if `freq[t] > 0`, `logit -= frequency_penalty * float(freq[t])`.
2. **Stage 2 — DRY N-Gram Suffix Penalty**
   - Parallel scan of the staged history ring (up to `dry_penalty_last_n`, clamped to `3,072`) for historical suffix matches of length `len >= dry_allowed_length`.
   - Candidate next tokens `(tok, max_len)` are inserted into the 512-slot open-addressing `DryHashTable` (Murmur3 `fmix32` hash, linear probing capped at `kDryMaxProbes = 32`). Probe exhaustion fails closed with `kDryHashOverflow`.
   - For each matched token, subtracts `min(dry_penalty_cap, dry_multiplier * pow(dry_base, len - dry_allowed_length))`.
3. **Stage 3 — Equivalence-Class Compressed Flat JSON Object DFA**
   - Maps each token to a `uint16_t` equivalence class (`JsonTokenClass`: `{`, `}`, `"`, `:`, `,`, string char, number, literal, whitespace, invalid).
   - Evaluates `next_state = transitions[current_state * num_classes + token_class[t]]` directly from the LDS-resident DFA table (`<= 24 KiB`).
   - Applies the reachability filter `min_tokens_to_accept[next_state] <= (remaining_tokens - 1)` to guarantee the JSON object can always reach an accepting state before the token budget expires. Disallowed tokens are masked to `-infinity`.
4. **Stage 4 — Two-Level 8-Wave Wave32 Reduction**
   - Strided accumulation across 256 lanes (8 × Wave32), followed by intra-wave tree reduction (safe Wave32 shuffles; never disabling DPP bound control) and cross-wave reduction across 8 wave winners. Ties break deterministically in favor of the lowest `token_id`.

## 4. Fail-Closed Contract (`SamplingFallbackReason`)

| Enum Value | Code | Trigger Condition | Action |
| :--- | ---: | :--- | :--- |
| `kNone` | 0 | Sampling succeeded cleanly | Emit `selected_token`, `fallback_to_host = false` |
| `kLdsBudgetExceeded` | 1 | `51,200 + extra_fsm_lds_bytes > 65,536` | Fail closed (`fallback_to_host = true`) |
| `kDfaTableExceeded` | 2 | Serialized DFA exceeds `24,576 B` | Fail closed |
| `kDryHashOverflow` | 3 | DRY hash table full or probe chain `> 32` | Fail closed |
| `kDfaDeadEnd` | 4 | Invalid state, 0 remaining tokens, or 0 reachable DFA transitions | Fail closed |
| `kNoFiniteCandidates` | 5 | All allowed candidates are pre-masked `-inf` | Fail closed |
| `kInvalidPenaltyParam` | 6 | Any penalty parameter NaN/Inf or out of valid range | Fail closed |
| `kVocabOutOfRange` | 7 | `vocab_size == 0`, `> 262,144`, history token `>= vocab_size`, or short class table | Fail closed |
| `kHistoryCorrupt` | 8 | Invalid ring magic, `head >= 3,072`, `count > 3,072`, or non-zero reserved | Fail closed |
| `kNonFiniteLogit` | 9 | Raw logit is `NaN`/`+inf` or post-penalty arithmetic overflows | Fail closed |
| `kHostOverride` | 10 | `cfg.host_override == true` | Fail closed |

## 5. Hard Invariants

- **`alignas(16)`**: Enforced on `SamplingLdsBudget`, `SamplingLdsArena`, `PresenceBitset`, `DryHashTable`, `HistoryRingBuffer`, `CompactJsonDfaHeader`, `CompactJsonDfa`, `SamplingConfig`, and `SamplingResult`.
- **Zero Environment Lookups**: No `std::getenv` or `atoi` calls anywhere in the implementation; all runtime configuration flows explicitly through `SamplingConfig`.
- **Safe Wave32 Reductions**: Zero unguarded DPP operations; intra-wave reduction uses safe tree shuffles with deterministic tie-breaking.

## 6. Verification Summary

Compiled and executed on Debian/Ubuntu g++ (C++20):

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -I/working_dir/c_8b7d42dce979610d/artifacts/r24_swarm/lane_07 \
  tests/r24_in_wgp_constrained_sampling_test.cpp \
  -o /tmp/r24_lane07_test && /tmp/r24_lane07_test
```

- **Warnings**: `0`
- **Tests**: `7/7 PASSED` (LDS budget & alignment, Repetition/Presence/Frequency bit-exact parity, 262,144-vocab O(1) bitset & ring wrap-around, DRY suffix penalty scaling/cap parity, multi-step constrained flat JSON generation `{"a":"","b":42}`, all 11 fail-closed fallback reasons, and 8-wave deterministic tie-breaking).
