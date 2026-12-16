# R24 GPU-MCU Phase 3 (Track B Opt-In) — Lane 08: Autonomous Speculative Decoding Loop

**Repository:** `pengin0503/strata-RX7800XT`  
**Target Hardware:** AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32, 64 KiB CTA-LDS cap)  
**Target Environment:** Ubuntu 24.04.5 LTS, ROCm 10.2  
**Namespace:** `strata::r24::gpu_mcu`  
**Header:** `engine/gpu_mcu/r24_spec_autonomous_loop.hpp`  
**Test Suite:** `tests/r24_spec_autonomous_loop_test.cpp`

---

## 1. Architecture & Autonomous FSM

Lane 08 implements a clean-room C++20 header-only Phase 3 **Autonomous Speculative Decoding Loop** (`Draft -> Verify -> Accept`) that executes bursts of `1..256` rounds (default `8`) entirely on the GPU-MCU with **0 host roundtrips per round**.

### Control/Worker WGP Split (`gfx1101`)
- **Control WGP (`WGP 0`)**: Drives the autonomous FSM, evaluates draft HeadScreen margins, builds the Wave32 verify mini-tree (`kMaxTreeNodes = 32`, 1 lane per tree node), runs `ShadowNgramTable` ingestion during `bg0` concurrently with Worker Verify, executes exact acceptance + Top-2 rescue, and emits the `KvRescuePlan`.
- **Worker WGPs (`WGP 1..29`)**: Execute batched Target Verify across root + mini-tree nodes in a single fused forward pass.
- **LDS & Memory Footprint**:
  - Control state + verify tree descriptors (`32 × 32 B = 1,024 B`) + `KvRescuePlan` fit well under the 64 KiB CTA-LDS cap.
  - `ShadowNgramTable` uses `16,384 × 4 B` (64 KiB token ring) + `16,384 × 4 × 16 B` (1 MiB 4-way hash table) = **1,114,112 B (~1.06 MiB)**, fitting comfortably inside the RX 7800 XT's 64 MiB Infinity Cache.

### FSM State Transitions
1. `CHECK_COPY_MODE`: If `copy_mode` is active (triggered after 2 consecutive full-accept rounds) and `ShadowNgramTable` matches the current context suffix, skips draft HeadScreen completely (`full_skip`) and emits ring continuation tokens directly to Verify.
2. `DRAFT_STEP`: Runs draft steps up to `k_max`, applying **Dynamic K Early Cutoff**, **Shadow N-gram `replace`/`extend`**, and **Low-Margin Top-2 Mini-Tree** sibling emission.
3. `DISPATCH_VERIFY`: Worker WGPs evaluate root + all verify tree nodes in one forward pass.
4. `BG0_SHADOW_UPDATE`: Control WGP ingests the previous round's committed tokens into `ShadowNgramTable` concurrently with Worker Verify (zero critical-path latency).
5. `ACCEPT_AND_RESCUE`: Performs exact greedy or stochastic rejection verification, rescues Top-2 siblings on top-1 rejection when accepted, and commits `KvRescuePlan` (including exact `rescued_hidden_row`, compacted KV copies, and bonus/correction token metadata).
6. `BURST_COMPLETE`: Exits cleanly when `rounds_executed == clamped_burst_limit()`, EOS is emitted, or `max_new_tokens` is reached.

---

## 2. Integrated GPU-MCU Speculative Accelerators

### 2.1 Dynamic K Early Cutoff
At each draft step, HeadScreen computes top-1 and top-2 logits `(v1, v2)` and `margin = v1 - v2`:
- `margin < th1` (default `1.0`): immediate early cutoff; jumps directly to Target Verify (or invokes Shadow N-gram `extend`), eliminating wasted low-confidence draft steps.
- `th1 <= margin < th3` (default `3.0`): caps drafting at `k_mid` (default `3`).
- `margin >= th3`: drafts aggressively up to `k_max` (default `6`).

### 2.2 Verify-Shadow N-gram Table (`ShadowNgramTable`)
- **Structure**: 16,384-entry circular token ring + 16,384-bucket × 4-way LRU associative hash table indexing both 3-grams and 4-grams (4-gram preferred on lookup, 3-gram fallback, exact ring verification to guarantee zero hash-collision false positives).
- **Modes**:
  - `full_skip`: Active in `copy_mode` (after 2 consecutive full-accept rounds); skips draft HeadScreen completely.
  - `replace`: Overrides low-margin (`margin < ngram_replace_th`) draft predictions with verified n-gram history.
  - `extend`: Appends up to `ngram_max_extend` ring continuation tokens immediately after a Dynamic K early cutoff at zero extra draft cost.

### 2.3 Low-Margin Top-2 Mini-Tree Verify
- **Trigger**: `margin < top2_th` (default `1.5`) **and** `constrained_sampling == false`.
- **Tree Geometry**: Emits `tok2` as a sibling leaf sharing `parent_idx` and **identical `rope_pos`** with `tok1`, with a 32-bit causal `attn_mask` that excludes `tok1` and `tok1`'s descendants.
- **Exact Rescue**: If `tok1` rejects and `tok2` accepts, `KvRescuePlan` compacts `tok2`'s KV slot into the canonical sequence position and sets `rescued_hidden_row = tok2.verify_row`, preserving `tok2`'s already-computed next-step target logits for the bonus token.

---

## 3. Exact Mathematical Verification

- **Greedy Mode**: Every emitted token equals `argmax(target_logits)` at that exact prefix. Top-2 rescue succeeds if and only if `tok2 == argmax(target_logits)`.
- **Stochastic Mode (SpecInfer Multi-Branch Exact Rejection Sampling)**:
  - Branch 1 accepts `x1 ~ q1` with probability $\alpha_1 = \min(1, p(x_1)/q_1(x_1))$.
  - On rejection, residual target distribution is $p^{(1)}(x) = \max(0, p(x) - q_1(x)) / R_1$.
  - Branch 2 (Top-2 sibling `x2 ~ q2`, where $q_2(x) = q(x)/(1 - q(x_1))$ for $x \neq x_1$) accepts with probability $\alpha_2 = \min(1, p^{(1)}(x_2)/q_2(x_2))$.
  - On double rejection, fallback samples from $p^{(2)}(x) = \max(0, p^{(1)}(x) - q_2(x)) / R_2$.
  - Total marginal probability is identically $p(x)$ for every token $x$ (including deterministic one-hot Shadow N-gram proposals where $q(x) = \mathbf{1}[x = x_{\text{ng}}]$), achieving analytical $\text{KLD} < 10^{-12}$.

---

## 4. Hard Invariants Compliance

| Invariant | Verification |
| :--- | :--- |
| Track B opt-in default-OFF | `SpecAutonomousConfig::enable_track_b_spec_loop = false`; verified via unit test fallback check |
| `alignas(16)` ABI alignment | `static_assert(alignof(T) >= 16)` on all config, node, rescue, telemetry, PRNG, and n-gram structs |
| Zero static env caching / raw env integer parsing | `<cstdlib>` not included; grep audit clean |
| Zero unsafe DPP bound-control disablement | No unsafe DPP instructions; grep audit clean |

---

## 5. Verification Results (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`)

All 5 test suites compile with **0 warnings** and **PASS**:

| Test | Key Verified Metrics |
| :--- | :--- |
| **Test 1 — Hard Invariants** | Track B default-OFF verified; `burst_limit` clamped `[1..256]`; `ShadowNgramTable` footprint = `1,114,112 B` |
| **Test 2 — Dynamic K Early Cutoff** | Draft steps reduced `463 -> 231` (**50.1% saved**), `76` early cutoffs, `0` mismatches |
| **Test 3 — Shadow N-gram Table** | `full_skip`: **21/23 rounds (91.3%)**, `126` draft steps skipped; `replace`: `27` hits; `extend`: `27` hits (`107` tokens); 20k-token ring wrap-around `OK` |
| **Test 4 — Top-2 Mini-Tree & KV Rescue** | `77/146` rescues succeeded; throughput `2.05 -> 3.05 tok/round` (**+48.8%**); `constrained_sampling` guard = `0` branches; KV & hidden state bit-exact |
| **Test 5 — Greedy & Stochastic Parity** | Greedy 3,072 steps: **0 mismatches** (`6.05 tok/verify-round`, `0` host roundtrips); Analytical KLD: single=`1.56e-16`, top2=`1.77e-16`, one-hot=`2.04e-16` (`< 1e-12`); Live 100k MC KLD=`4.60e-05` (`11,321` Top-2 rescues) |
