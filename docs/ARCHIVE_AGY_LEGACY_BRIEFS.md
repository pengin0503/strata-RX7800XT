# Archive: Legacy AGY Briefs & Superseded Execution Runbooks

<!-- docs-status: historical -->
> **履歴 / Historical reference.** 過去の統合記録と所在索引。旧ルール・旧優先順位は現在の指示ではない。 現行の作業選択は [NEXT_ACTION](NEXT_ACTION.md)、運用条件は [AGENTS](../AGENTS.md)。通常の再開時はこの資料を読む必要はありません。

> Consolidated in Track 9 of `s11p30` (2026-12-21) from **22 unreferenced `docs/AGY_*.md` files** (total **2,381 lines** removed).
>
> **Kept untouched (referenced externally):**
> - `docs/AGY_LAST_HANDOFF.md` — referenced by `tests/test_agy_context_pack.py` & `tests/test_agy_workspace_integrity.py`
> - `docs/AGY_LINUX_COLDSTART_PLAYBOOK.md` — referenced by `tests/test_agy_context_pack.py` & `tests/test_agy_workspace_integrity.py`
> - `docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md` — referenced by `tools/ANTIGRAVITY-ONECLICK-PROMPT.md:179`

---

## 1. Index of Consolidated Files (22 Files)

The individual links point to the verified [pre-consolidation commit](https://github.com/pengin0503/strata-RX7800XT/tree/8464dac3651035861aef1fd450d51e8ed6bf2404/docs), preserving the exact original file and relative link context.

| File | Lines | Date | Scope / Outcome |
| --- | ---: | --- | --- |
| [`AGY_BRIEF_CTX_BEYOND128K.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_CTX_BEYOND128K.md) | 113 | 2026-12-03 | Inkling context extension beyond 128K (192K/256K probe, RAM-resident KV authorised) |
| [`AGY_BRIEF_DSPARK_KV.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_DSPARK_KV.md) | 94 | — | Inkling 2 Mini KV residency & prefix-cache diagnosis |
| [`AGY_BRIEF_MAYAINK.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_MAYAINK.md) | 77 | — | MayaInk-AMD port candidates (`M-A`, `M-B`, `M-D-chunk` 4096 prefill A/B, `M-C` excluded) |
| [`AGY_BRIEF_PC_PHASE0_WAVE1.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_PHASE0_WAVE1.md) | 96 | 2026-12-04 | Qwen4-35B-A3B Phase 0 measurement pack + Wave 1 (`T9` hot-expert, `T10` PLE overlap, `5-4` streaming split) |
| [`AGY_BRIEF_PC_WAVE2.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE2.md) | 118 | 2026-12-04 | Wave 2: Step 0 `T9` debug, `W2-1` GDN chunked prefill, `W2-2` `wmma_gemm` v2, `W2-3` QSA Phase 1/2 |
| [`AGY_BRIEF_PC_WAVE3.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE3.md) | 126 | 2026-12-04 | Wave 3: MTP wiring (`mtp_rt.py`, `hc_head`, GDN partial rollback), expert cache, QSA Phase 2 |
| [`AGY_BRIEF_PC_WAVE4.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE4.md) | 103 | 2026-12-04 | Wave 4: `qwen4exp` MTP drafter path + logits parity + `generate.cpp` wiring + QSA Phase 2 |
| [`AGY_BRIEF_PC_WAVE5.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE5.md) | 109 | 2026-12-04 | Wave 5: MTP tuning, bulk switch sweep, hardcoded fallback fixes; adopted `STRATA_VERIFY_QDEDUP=1` |
| [`AGY_BRIEF_PC_WAVE6.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE6.md) | 71 | 2026-12-04 | Wave 6: `SPEC_PROB` + coupled-draft, `hip_unsloth_wmma` 128×128 GEMM, `STRATA_L2_PF` HIP port |
| [`AGY_BRIEF_PC_WAVE7.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE7.md) | 70 | 2026-12-04 | Wave 7: Desktop app Qwen4 registration, final timeboxed GDN items, long-ctx scope measurement |
| [`AGY_BRIEF_PC_WAVE8.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE8.md) | 64 | 2026-12-04 | Wave 8: 128K prefill breakdown (QSA Phase 2 go/no-go) + 256K finalization measurement |
| [`AGY_BRIEF_PC_WAVE9.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE9.md) | 89 | 2026-12-04 | Wave 9: MoE prefill dequant fusion audit & sweep, landed `w9_final` full suite baseline |
| [`AGY_BRIEF_PC_WAVE10.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE10.md) | 128 | 2026-12-05 | Wave 10: RAM reduction / zero-SSD, existing switch A/B, WMMA shadow fix, `--kv k8v4` gate, Step X upstream compare |
| [`AGY_BRIEF_PC_WAVE10_ADDENDUM.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE10_ADDENDUM.md) | 68 | 2026-12-05 | Wave 10 addendum: `--resident-experts` zero-code A/B + Step X upstream `q4-lite` same-machine comparison |
| [`AGY_BRIEF_PC_WAVE10_V7_ADDENDUM.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_PC_WAVE10_V7_ADDENDUM.md) | 44 | 2026-12-05 | Wave 10+ v7.0 addendum: Wave 4–7 audit corrections & PR `feat/qwen4-v7-master-wave10-plus` checklist |
| [`AGY_BRIEF_QWEN4_PORT.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_QWEN4_PORT.md) | 116 | 2026-12-04 | Initial Qwen4-35B-A3B port to Strata (`rx7800xt-opt`) referencing PR #7774 directly |
| [`AGY_BRIEF_ROTG4_MICROBENCH.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_ROTG4_MICROBENCH.md) | 153 | — | Standalone kill-gated HIP microbench for RotG4 KV reader on `gfx1101` (VRAM vs speed) |
| [`AGY_BRIEF_TWOTIER_KV.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_TWOTIER_KV.md) | 437 | 2026-12-04 | Two-tier KV cache (`kvq`) port: Stage 0 offline KLD, Stage 1 RAM exact tier, Stage 2 fused attn, Stage 3 async LRU |
| [`AGY_BRIEF_TWOTIER_KV_FOLLOWUP.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_BRIEF_TWOTIER_KV_FOLLOWUP.md) | 25 | 2026-12-04 | Follow-up: `kvq` coexistence with `STRATA_INK_RDNA3=1` + adoption measurement wiring |
| [`AGY_DAY0_MULTIMODEL_RUNBOOK_V8.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_DAY0_MULTIMODEL_RUNBOOK_V8.md) | 75 | — | Wave 8 Day-0 multi-model runbook (Qwen4-27B / Flash / 4B & 9B / Gemma 4 & 5) & quality gates |
| [`AGY_EXECUTION_RUNBOOK_V7_LOCAL_PC.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_EXECUTION_RUNBOOK_V7_LOCAL_PC.md) | 128 | 2026-12-05 | Legacy Windows 11 v7.0 execution runbook for Qwen4-35B-A3B (`w9_final` → Wave 10–15 → Phase Y/Z) |
| [`AGY_EXECUTION_RUNBOOK_WAVE13_BALANCED_AND_GEMMA4.md`](https://github.com/pengin0503/strata-RX7800XT/blob/8464dac3651035861aef1fd450d51e8ed6bf2404/docs/AGY_EXECUTION_RUNBOOK_WAVE13_BALANCED_AND_GEMMA4.md) | 77 | 2026-12-05 | Wave 13: `Balanced.strata` zero-SSD packing, Strata `0.1.74.1` AMD hardening, Desktop `v0.2.27`, Gemma 4 `26B-A4B-it` |

---

## 2. Timeline of Key Architectural Decisions

### 2026-12-03 — Inkling Context Beyond 128K
- Established RX 7800 XT (`gfx1101`, 16 GiB VRAM) headroom check before probing `196608` (192K) and `262144` (256K).
- RAM-resident KV authorised when post-192K VRAM headroom falls below `1 GiB`.
- Quantisation kept strictly gated against KLD regression.

### 2026-12-04 — Unification on `rx7800xt-opt` & Qwen4-35B-A3B Port
- Policy shift (`AGY_BRIEF_QWEN4_PORT.md`): moved Qwen4-35B-A3B port from Sync to Strata directly on unified branch **`rx7800xt-opt`** (not waiting for upstream merge; referencing PR #7774 diff).
- Two-tier KV (`kvq`) programme approved with amendment on `2026-12-04 09:38`; Stage 0 offline KLD evaluation separated from engine changes, followed by Stage 1–3 and `STRATA_INK_RDNA3=1` coexistence requirement.
- Standing execution rule across Waves 1–10: max 2 fix rounds per step/candidate; on budget exhaustion, record findings in `PROGRESS.md`, fail closed (leave feature OFF), and advance.

### 2026-12-04 — Qwen4-35B-A3B Waves 1 → 9 Progression
- **Phase 0 (`8d3cae8f`)**: zero-code measurement pack establishing baseline.
- **Wave 1**: `T9` hot-expert frequency profiling, `T10` PLE overlap, `5-4` streaming `qwen4_split_gguf.py` + MTP sidecar prep.
- **Wave 2 (`b6ae8a883`)**: `T9` runtime fix, `T7` GDN chunked prefill, `T5` `wmma_gemm` v2 Phase 1, `T6` QSA prefill fusion Phase 1.
- **Wave 3**: MTP sidecar tensor map, `mtp_rt.py` generalization for `qwen4exp`, expert cache port, `hc_head` frontend in `mtp.cpp`, partial GDN rollback.
- **Wave 4 (`eef5608f8`)**: dedicated `qwen4exp` MTP drafter + logits check + `generate.cpp` wiring.
- **Wave 5 (`75ca16733`)**: MTP tuning & bulk switch sweep; **adopted `STRATA_VERIFY_QDEDUP=1`** (pen decision 2026-12-04).
- **Wave 6 (`611b09175`)**: `SPEC_PROB` + coupled-draft, `hip_unsloth_wmma` 128×128 GEMM, `STRATA_L2_PF` HIP port.
- **Wave 7 (`55b59e6c7`)**: Desktop app Qwen4 registration, timeboxed GDN cleanup, long-ctx scope profiling.
- **Wave 8 (`6b3de3d19`)**: 128K prefill breakdown (QSA Phase 2 decision) and 256K measurement.
- **Wave 9 (`w9_final`)**: MoE prefill dequant-fusion audit, max 2 candidates, full-suite regression baseline.

### 2026-12-05 — Wave 10, Zero-SSD Shift & Multi-Model Runbooks
- **Wave 10**: shifted top priority to **RAM reduction & strict zero-SSD wear** (`--resident-experts`, zero silent `--mmap-experts` fallback), WMMA shadow fix, `--kv k8v4` isolated non-bit-exact gate, and Step X same-machine comparison against upstream `q4-lite`.
- **Wave 10+ v7.0 Addendum**: incorporated Wave 4–7 audit corrections on `rx7800xt-opt` / `feat/qwen4-v7-master-wave10-plus` (target ROCm 10.2.0).
- **Wave 13**: `Balanced.strata` zero-SSD packing, Strata `0.1.74.1` AMD hardening patches (all default-safe/fail-closed), Desktop app `v0.2.27` VRAM mutual exclusion, `gfx1101` kernel ports, and native Gemma 4 `26B-A4B-it` (`strata-poly`).
- **Platform transition**: older Windows 11 WDDM v7/v8 execution runbooks are superseded by the Linux-only **Ubuntu 24.04.5 LTS + ROCm 10.2** workflow documented in `docs/SESSION11_MASTER_RUNBOOK_JA.md` and `docs/AGY_LINUX_COLDSTART_PLAYBOOK.md`.

---

## 3. Superseded / Archived Key Details & Patterns

- **Microbenches & standalone probes**: `AGY_BRIEF_ROTG4_MICROBENCH.md` (kill-gated standalone HIP reader for RotG4 KV on `gfx1101`, value primarily VRAM savings rather than unproven speed) and `AGY_BRIEF_MAYAINK.md` (`M-A` small dot prefetch, `M-B` multi-block LM-head prefetch, `M-D` prefill chunk 4096 A/B; `M-C` excluded).
- **KV residency**: `AGY_BRIEF_DSPARK_KV.md` and `AGY_BRIEF_TWOTIER_KV*.md` established strict rule: never conflate VRAM savings with decode speedups; verify KLD before promoting non-bit-exact KV formats.
- **Day-0 multi-model gate (`AGY_DAY0_MULTIMODEL_RUNBOOK_V8.md`)**: verify local modules before downloading new weights (Qwen4-27B/Flash/4B/9B, Gemma 4/5); enforce quality gates and co-resident VRAM budgets before promoting any Day-0 quant.
- **Cross-wave standing invariants carried forward into Session 11**:
  - `STRATA_KV_FP8=0` and `STRATA_HC_Q8=0` remain locked OFF.
  - Greedy Token ID SHA-256 parity required for all bit-exact A/B promotions.
  - `SWAP_DELTA=(0, 0)` (zero swap/paging) enforced on every measured benchmark run.
  - Unmeasured GPU `tok/s` / `ms` figures must never be fabricated; cite `docs/RX7800XT_MEASURED_LEDGER.md` for historical baselines.

---

## 4. Historical Report References Cited by Archived Briefs

The following downstream result/research documents remain in `docs/research/` or `docs/` if present:
- `docs/research/qwen4-phase0-results.md` (`8d3cae8f`)
- `docs/research/qwen4-wave2-results.md` (`b6ae8a883`)
- `docs/research/qwen4-wave3-results.md`
- `docs/research/qwen4-wave4-results.md` (`eef5608f8`)
- `docs/research/qwen4-wave5-results.md` (`75ca16733`)
- `docs/research/qwen4-wave6-results.md` (`611b09175`)
- `docs/research/qwen4-wave7-results.md` (`55b59e6c7`)
- `docs/research/qwen4-wave8-results.md` (`6b3de3d19`)
- `docs/research/qwen4-wave10-addendum-results.md`
- `docs/research/qwen4-35b-a3b-rx7800xt-master-v7-2026-12-05.md`
- `docs/RX7800XT_MEASURED_LEDGER.md`
