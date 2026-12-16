# R20 Lane 03: Exact Cross-Row MoE Expert Deduplication & Double-Buffered Async H2D DMA

- **Repository**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`)
- **Hardware Target**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB GDDR6, 624 GB/s, 64 MiB MALL, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`, Pillars #1, #2, #8)
- **Date**: 2026-12-16

## 1. Bottleneck Context

After R18, the #3 remaining decode bandwidth bottleneck is **Routed MoE FFN**:
- **Topology**: 40 layers x top-8 of 256 experts per token.
- **Traffic**: `378,404,864 B/token` (17.0% of post-R18 decode bandwidth; ~1.182 MB/expert average across 320 expert loads/token).
- **Problem**: During speculative decoding (`T >= 2`, e.g., `T = 2..8` verification rows), independent per-row MoE execution reloads shared expert weights from GDDR6/PCIe up to `T` times per layer. Furthermore, when full 256-expert layers exceed the 16 GiB VRAM budget, synchronous H2D fetches of cold experts stall `compute_stream`.

## 2. Architecture (`r20_moe_cross_row_dma.hpp`)

### 2.1 Exact Cross-Row Expert Deduplication (`build_cross_row_dedup_plan`)
- Operates on speculative windows `T >= 1` (`T x top_k`, `num_experts = 256`).
- Uses a stack-allocated 256-bit presence bitmask (`std::array<uint64_t, 4>`) with `std::countr_zero` bit-scanning to produce:
  1. `unique_experts`: strictly ascending unique expert IDs (`U <= min(256, T * K)`).
  2. `inverse_gather[row * K + slot] -> unique_idx`: exact inverse map satisfying `unique_experts[inverse_gather[r, s]] == routing[r, s]`.
  3. CSR forward buckets (`unique_offsets`, `unique_row_slots`): maps each `unique_idx` to all requesting `(row, slot)` pairs so weights are loaded once per unique expert.
- **Track A Exactness (`Delta-KLD = 0.0`)**:
  - Routing sets and routing weights are never modified.
  - Per-row weighted accumulation iterates strictly over `s = 0..K-1` in original slot order using `inverse_gather[r, s]`, preserving bit-identical FMA accumulation order.

### 2.2 Hot/Cold Partitioning & MALL-Friendly Ordering (`ExpertResidencyTable`)
- Deterministically partitions the 256 experts per layer into:
  - **Hot slots** (VRAM-resident, up to `hot_slot_capacity`): ranked by descending activation count with ascending `expert_id` tie-breaking, assigned contiguous `mall_slot_id in [0, hot_capacity)`.
  - **Cold experts** (host-pinned, PCIe-staged): fetched on demand into the staging ring.
- When `enable_mall_hot_ordering` is active, hot dispatches are sorted by ascending `mall_slot_id` so sequential VRAM reads stream contiguously through the 64 MiB MALL cache.

### 2.3 Double-Buffered 2-Stage Async H2D DMA Ring (`AsyncExpertDmaPlanner`)
- Separates execution across `compute_stream` (ID 0) and a dedicated `copy_stream` (ID 1) backed by a 2-stage ping-pong staging ring (`stage = layer_idx % 2`).
- **Overlap Pipeline**:

```text
Layer L-1 (compute_stream): [ GDN/QSA (L-1) ] ---> [ MoE FFN (L-1) ] --record(consumed[s])-->
Layer L   (copy_stream):    --wait(consumed[s])--> [ H2D Cold DMA (L) -> Stage s ] --record(ready[s])-->
Layer L   (compute_stream):                        [ GDN/QSA (L) ] --wait(ready[s])--> [ MoE FFN (L) ]
```

- **Wrap-Around Safety Invariant**:
  - Before `copy_stream` writes cold experts for layer `L` into `stage = L % 2`, it waits on `consumed_event` recorded by `compute_stream` after layer `L - 2` finishes MoE FFN.
  - `AsyncExpertDmaPlanner::plan_layer` enforces this structurally: attempting to reuse an in-flight stage before `mark_stage_consumed(stage, L - 2)` returns `wrap_around_blocked = true` and refuses to overwrite ring state.
  - Exceeding `max_cold_per_stage` flags `stage_overflow = true` cleanly instead of overflowing the staging buffer.

### 2.4 Hard Invariants
- **Zero `std::getenv` / `static const getenv` / `atoi(getenv)`**: all knobs live in `MoeCrossRowDmaConfig`.
- **Default-OFF**: `MoeCrossRowDmaConfig{}` initializes `enable_cross_row_dedup = false`, `enable_async_h2d_dma = false`, and `enable_mall_hot_ordering = false`.

## 3. Physical RX 7800 XT A/B Acceptance Gate

Before promoting Lane 03 from default-OFF to default-ON on `rx7800xt-opt`, the integrated HIP runtime patch must pass all three gates on physical RX 7800 XT (`gfx1101`, ROCm 10.2):

| Gate | Metric | Pass Criterion | Measurement Method |
| --- | --- | --- | --- |
| **Exactness (Track A)** | `Delta-KLD` & greedy token parity | `Delta-KLD == 0.0`, 100% bit-exact logits/tokens vs default-OFF baseline across `T = 1..8` | Deterministic greedy decode (`temp=0`, fixed prompt suite, 512+ tokens) |
| **Bandwidth & Latency** | MoE GDDR6 read bytes & decode `tok/s` | `>= 20%` MoE weight-byte reduction at `T = 4`, net decode `tok/s` gain `>= 3%` with `T >= 2` | `rocprofv3` memory counters (`TCC_EA_RDREQ`) + wall-clock `tok/s` (5 runs, median) |
| **DMA Overlap & Stability** | Exposed H2D stall & VRAM ceiling | Hidden DMA ratio `>= 70%` for cold-tier configs; peak VRAM `<= 15.2 GiB`; 0 ring hazards; `T = 1` regression `<= 0.5%` | `rocprofv3` hipMemcpyAsync vs kernel timeline + 40-layer stress soak |
