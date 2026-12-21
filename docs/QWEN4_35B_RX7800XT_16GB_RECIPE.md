# Qwen4-35B-A3B on a Single RX 7800 XT 16 GB (ROCm 10.2 / `gfx1101`)

This recipe adapts the operational findings from
[`ouroborosofficial/qwen4-35b-16gb-recipe`](https://github.com/ouroborosofficial/qwen4-35b-16gb-recipe)
(originally measured on an NVIDIA RTX 5080 16 GB / Blackwell with upstream Basalt)
to a single **AMD Radeon RX 7800 XT 16 GB (`gfx1101`, Wave32, ROCm 10.2)** running
`strata-RX7800XT`.

> **Hardware honesty note:** Performance figures in the upstream recipe were measured
> on RTX 5080 16 GB (Blackwell NVFP4). No RX 7800 XT `tok/s` numbers are fabricated here;
> use `tools/qwen4_rx7800xt_recipe_bench.py` on your RX 7800 XT to record real measurements.

## 1. Blackwell -> RX 7800 XT (`gfx1101`) Translation Table

| Upstream RTX 5080 Recipe (`basalt_config.json`) | RX 7800 XT 16 GB Equivalent (`configs/qwen4_35b_rx7800xt_16gb.json`) | Rationale |
|---|---|---|
| `NVFP4` weights pack (`.basalt`) | `Q4_K_M` / `IQ4_XS` GGUF + `pack-trunk40` or `.mix` | `gfx1101` has no native FP4 tensor cores; use RDNA3 IQ/Q4/Q8 kernels (`SCR = 0 B`). |
| `"kv": "nvfp4"` (`7.0 KB/tok`) | **`--kv k5v4`** (`5.94 MiB/1K` ≈ `6.08 KB/tok`, Sink-16 BF16) | Avoids forbidden `fp8` (`STRATA_KV_FP8=0`), uses **less** VRAM than Blackwell `nvfp4`, and saves `> 1.4 GiB` vs `int8` at 262K. Fallback: `--kv k8v4`. |
| `"max-context": 262144` | `--max-ctx 262144` | Fits comfortably in 16 GB (`~1.52 GiB` at `k5v4` + `256 MiB` HIP headroom + `512 MiB` reserve leaves `> 12 GiB` for weights & hot experts). |
| `"ple-io": "direct"` | `--ple-io direct` (or `--ple-io auto`) | Streams the ~11.5 GB `per_layer_token_embd.weight` table from NVMe instead of pinning host RAM. |
| `"vision": "dynamic"` | `--vision-idle-s 120` + CPU vision reader (`< 24 GB` rule) | Zero persistent VRAM cost between media requests. |
| `"video-max-tokens": 4096` | `video_max_tokens: 4096` (`fps: 0.5` for screen recordings) | Preserves small screen text without blowing up visual token budgets. |
| Absent `drafter` (hybrid `dmtp` default) | Hybrid MTP + DFlash-2 / `--track14-composite-drafter` | Upstream showed pure MTP regressed on production-like sampled fixtures; keep hybrid drafting. |
| `"max-running": 8` (with 64K caveat) | **Depth-aware cap**: `8` slots (`<= 32K`), `4` slots (`64K`), `1` slot (`128K–256K`) | Enforced by `DepthAwareConcurrencyGuard` in `engine/src/mix/mix_vram_guard.hpp` so resident KV never starves hot MoE experts. |
| Stale deep-session wedge at ~1.4M cumulative KV | **`CumulativeKvSessionGuard` & `ServeCumulativeKvLedger`** | Proactively evicts the stalest deep prefix-cache session before admitting a new deep prompt (`default cap: 262,144` resident tokens). |

## 2. What NOT to Copy Blindly from RTX 5080 / Blackwell

1. **Do NOT enable `--kv fp8` or expect native `nvfp4`**: `STRATA_KV_FP8=0` is a hard invariant on `strata-RX7800XT`, and `gfx1101` lacks Blackwell FP4 hardware. Use `--kv k5v4` (or `--kv k8v4`).
2. **Do NOT switch KV to `int8` "for quality" on 16 GB**: At 262K tokens, `int8` consumes `~2.95 GiB` vs `~1.52 GiB` for `k5v4`, stealing `> 1.4 GiB` directly from the hot expert cache and hurting both decode bandwidth and concurrency.
3. **Do NOT force pure MTP drafting**: Keep hybrid drafting (`dmtp` / composite drafter) rather than forcing pure MTP.
4. **Do NOT run 8 concurrent 64K slots on 16 GB**: Upstream measured 8×64K aggregate throughput dropping *below* 4×64K because 540K resident KV tokens evict hot experts. Cap deep 64K concurrency to 4 slots.
5. **Do NOT raise `max-context` to 1M in multi-slot serving**: 1M is strictly a single-stream test mode; stale deep sessions left resident in the prefix cache can wedge subsequent requests unless `ServeCumulativeKvLedger` evicts them first.
6. **Do NOT ignore the host tier**: Like the upstream recipe, 16 GB Qwen4-35B-A3B relies on NVMe (`--ple-io direct`) and 32–48+ GiB host RAM for cold experts and PLE rows.

## 3. Recommended Launch Pattern (RX 7800 XT / Linux ROCm 10.2)

```sh
STRATA_NO_ARENA_THP=1 STRATA_KV_FP8=0 \
./build-rocm/strata-mix \
  --mix models/qwen4-35b-a3b.mix \
  --ple models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --ple-io direct \
  --kv k5v4 \
  --max-ctx 262144 \
  --serve
```

On Windows 11 (WDDM), raise `--vram-reserve-mib` to `1280` (vs `512` on Linux ROCm 10.2).

## 4. Two-Methodology Verification on RX 7800 XT

Following the upstream recipe's methodology, keep **fixture decode speed** (controlled content distributions for config A/B) separate from **end-to-end wall-clock speed** (includes TTFT and natural content variance):

```sh
# Hardware-free config & guard self-test
python3 tools/qwen4_rx7800xt_recipe_bench.py --self-test

# Live RX 7800 XT server sweep (shape + concurrency + depth)
python3 tools/qwen4_rx7800xt_recipe_bench.py \
  --url http://127.0.0.1:8080 \
  --model qwen4-rx7800xt \
  --out rx7800xt_qwen4_evidence.json
```

## 5. Formal Verification

The depth-aware concurrency non-starvation bound, cumulative resident KV eviction invariant,
and `k5v4` 262K headroom budget are formally verified in `proofs/lean/Qwen4RecipeRx7800xt.lean`
(6 theorems, 0 `sorry`, Lean 4.37.1).
