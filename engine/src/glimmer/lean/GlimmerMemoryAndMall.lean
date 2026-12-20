/-
  GlimmerMemoryAndMall.lean
  Formal verification (pure Lean 4 core, no Mathlib, zero sorry, zero custom axioms)
  of the RX 7800 XT 16 GiB VRAM and 64 MiB MALL Infinity Cache invariants for
  Meta Muse Glimmer 1.5 30B.

  Exact constants mirrored from:
    - engine/src/glimmer/glimmer_config.hpp
    - engine/src/glimmer/glimmer_rx7800xt_guard.hpp
    - engine/src/glimmer/glimmer_turboquant_kv.hpp
    - engine/src/glimmer/glimmer_trellis_dequant.hpp
-/

namespace Glimmer

-- ============================================================================
-- Common unit & architecture constants (glimmer_config.hpp)
-- ============================================================================

def KiB : Nat := 1024
def MiB : Nat := 1024 * 1024
def GiB : Nat := 1024 * 1024 * 1024

def kNumLayers       : Nat := 52
def kNumSwaLayers    : Nat := 39
def kNumGlobalLayers : Nat := 13
def kGlobalPeriod    : Nat := 4
def kSwaWindow       : Nat := 2048
def kMaxContext      : Nat := 1048576

def kNumQHeads       : Nat := 32
def kNumKvHeads      : Nat := 2
def kHeadDim         : Nat := 128
def kHiddenSize      : Nat := 6656
def kIntermediateSize : Nat := 19968
def kQadGroupSize    : Nat := 256

theorem layer_partition_exact : kNumSwaLayers + kNumGlobalLayers = kNumLayers := by decide
theorem swa_window_pow2 : kSwaWindow = 2 ^ 11 := by decide
theorem hidden_qad_aligned : kHiddenSize % kQadGroupSize = 0 := by decide
theorem inter_qad_aligned : kIntermediateSize % kQadGroupSize = 0 := by decide

-- ============================================================================
-- Section 1: Exact 64 MiB MALL Partition Budget, Alignment & Disjointness
--            (glimmer_rx7800xt_guard.hpp)
-- ============================================================================

def kMallTotalBytes          : Nat := 64 * MiB
def kMallCacheLineBytes      : Nat := 256
def kMinSafetyGuardbandBytes : Nat := 2 * MiB
def kLoraSlotBytes           : Nat := 4 * MiB
def kRefusalControlVecDecBytes : Nat := 1360000
def kRefusalControlVecBinBytes : Nat := 1426064

def cvBytes     : Nat := 1572864   --  1.50 MiB: ControlVectorPinned
def loraBytes   : Nat := 8388608   --  8.00 MiB: ActiveLoraPingPong (2 x 4 MiB)
def sinkBytes   : Nat := 4718592   --  4.50 MiB: GlobalKvSinkPinned
def swaBytes    : Nat := 41943040  -- 40.00 MiB: SwaKvHotWindow
def dflashBytes : Nat := 8388608   --  8.00 MiB: DFlash2Scratch
def guardBytes  : Nat := 2097152   --  2.00 MiB: SafetyGuardband

/-- Exact 64 MiB MALL partition budget identity. -/
theorem mall_budget_exact :
    cvBytes + loraBytes + sinkBytes + swaBytes + dflashBytes + guardBytes = 64 * 1024 * 1024 := by
  decide

theorem mall_budget_eq_total :
    cvBytes + loraBytes + sinkBytes + swaBytes + dflashBytes + guardBytes = kMallTotalBytes := by
  decide

theorem mall_cv_fits_refusal_vec :
    kRefusalControlVecDecBytes ≤ cvBytes ∧ kRefusalControlVecBinBytes ≤ cvBytes := by
  decide

theorem mall_lora_two_slots : loraBytes = 2 * kLoraSlotBytes := by decide
theorem mall_guard_min : guardBytes ≥ kMinSafetyGuardbandBytes := by decide

/-- Half-open interval `[start, stop)` representing a contiguous MALL region. -/
structure MallInterval where
  start : Nat
  stop  : Nat
  deriving Repr, DecidableEq

def mallCvRegion     : MallInterval := { start := 0, stop := cvBytes }
def mallLoraRegion   : MallInterval := { start := mallCvRegion.stop, stop := mallCvRegion.stop + loraBytes }
def mallSinkRegion   : MallInterval := { start := mallLoraRegion.stop, stop := mallLoraRegion.stop + sinkBytes }
def mallSwaRegion    : MallInterval := { start := mallSinkRegion.stop, stop := mallSinkRegion.stop + swaBytes }
def mallDflashRegion : MallInterval := { start := mallSwaRegion.stop, stop := mallSwaRegion.stop + dflashBytes }
def mallGuardRegion  : MallInterval := { start := mallDflashRegion.stop, stop := mallDflashRegion.stop + guardBytes }

def mallRegions : List MallInterval :=
  [mallCvRegion, mallLoraRegion, mallSinkRegion, mallSwaRegion, mallDflashRegion, mallGuardRegion]

def MallInterval.nonEmpty (r : MallInterval) : Prop := r.start < r.stop
def MallInterval.aligned256 (r : MallInterval) : Prop :=
  r.start % kMallCacheLineBytes = 0 ∧ r.stop % kMallCacheLineBytes = 0
def MallInterval.disjoint (a b : MallInterval) : Prop :=
  a.stop ≤ b.start ∨ b.stop ≤ a.start

instance (r : MallInterval) : Decidable r.nonEmpty := inferInstanceAs (Decidable (r.start < r.stop))
instance (r : MallInterval) : Decidable r.aligned256 :=
  inferInstanceAs (Decidable (r.start % kMallCacheLineBytes = 0 ∧ r.stop % kMallCacheLineBytes = 0))
instance (a b : MallInterval) : Decidable (a.disjoint b) :=
  inferInstanceAs (Decidable (a.stop ≤ b.start ∨ b.stop ≤ a.start))

theorem mall_regions_end_exact : mallGuardRegion.stop = kMallTotalBytes := by decide

theorem mall_regions_nonempty : ∀ r ∈ mallRegions, r.nonEmpty := by
  decide

/-- Every partition start and end boundary is 256-byte cache-line aligned. -/
theorem mall_regions_aligned_256 : ∀ r ∈ mallRegions, r.aligned256 := by
  decide

theorem mall_boundaries_mod_256 :
    mallCvRegion.start % 256 = 0 ∧
    mallCvRegion.stop % 256 = 0 ∧
    mallLoraRegion.start % 256 = 0 ∧
    mallLoraRegion.stop % 256 = 0 ∧
    mallSinkRegion.start % 256 = 0 ∧
    mallSinkRegion.stop % 256 = 0 ∧
    mallSwaRegion.start % 256 = 0 ∧
    mallSwaRegion.stop % 256 = 0 ∧
    mallDflashRegion.start % 256 = 0 ∧
    mallDflashRegion.stop % 256 = 0 ∧
    mallGuardRegion.start % 256 = 0 ∧
    mallGuardRegion.stop % 256 = 0 := by
  decide

/-- Indexed accessor over the 6 MALL partitions. -/
def mallRegionAt : Fin 6 → MallInterval
  | ⟨0, _⟩ => mallCvRegion
  | ⟨1, _⟩ => mallLoraRegion
  | ⟨2, _⟩ => mallSinkRegion
  | ⟨3, _⟩ => mallSwaRegion
  | ⟨4, _⟩ => mallDflashRegion
  | ⟨5, _⟩ => mallGuardRegion

/-- All distinct pairs of MALL intervals `[start_i, stop_i)` are pairwise disjoint. -/
theorem mall_regions_pairwise_disjoint :
    ∀ i j : Fin 6, i ≠ j → (mallRegionAt i).disjoint (mallRegionAt j) := by
  decide

-- ============================================================================
-- Section 2: TurboQuant & KV Cache Compression Ordering and Exact MiB Identities
--            (glimmer_turboquant_kv.hpp)
-- ============================================================================

def blockTurbo3_0Bytes : Nat := 2 + 2 + 32 + 16  -- 52 B/head (3.25 bpw)
def blockTurbo4_0Bytes : Nat := 2 + 2 + 48 + 16  -- 68 B/head (4.25 bpw)

theorem turbo3_block_size : blockTurbo3_0Bytes = 52 := by decide
theorem turbo4_block_size : blockTurbo4_0Bytes = 68 := by decide

inductive KvCacheFormat where
  | FP16
  | Q8_0
  | K8V4
  | TURBO4_0
  | TURBO3_0
  deriving Repr, DecidableEq

def allKvFormats : List KvCacheFormat :=
  [.FP16, .Q8_0, .K8V4, .TURBO4_0, .TURBO3_0]

/-- Bytes per (K, V) pair for a single head (head_dim = 128). -/
def bytesPerKvPairPerHead : KvCacheFormat → Nat
  | .FP16     => 2 * kHeadDim * 2                -- 512 B
  | .Q8_0     => 2 * (4 * 34)                    -- 272 B
  | .K8V4     => (4 * 34) + (4 * 18)             -- 208 B
  | .TURBO4_0 => 2 * blockTurbo4_0Bytes          -- 136 B
  | .TURBO3_0 => 2 * blockTurbo3_0Bytes          -- 104 B

theorem kv_pair_bytes_exact :
    bytesPerKvPairPerHead .FP16 = 512 ∧
    bytesPerKvPairPerHead .Q8_0 = 272 ∧
    bytesPerKvPairPerHead .K8V4 = 208 ∧
    bytesPerKvPairPerHead .TURBO4_0 = 136 ∧
    bytesPerKvPairPerHead .TURBO3_0 = 104 := by
  decide

/-- Bytes per token across all 13 Global layers × 2 KV heads. -/
def bytesPerTokenAllGlobalLayers (fmt : KvCacheFormat) : Nat :=
  kNumGlobalLayers * kNumKvHeads * bytesPerKvPairPerHead fmt

/-- Total Global KV cache bytes for a given format and context length. -/
def totalGlobalKvBytes (fmt : KvCacheFormat) (ctx : Nat) : Nat :=
  ctx * bytesPerTokenAllGlobalLayers fmt

theorem kv_bytes_per_token_exact :
    bytesPerTokenAllGlobalLayers .FP16 = 13312 ∧
    bytesPerTokenAllGlobalLayers .Q8_0 = 7072 ∧
    bytesPerTokenAllGlobalLayers .K8V4 = 5408 ∧
    bytesPerTokenAllGlobalLayers .TURBO4_0 = 3536 ∧
    bytesPerTokenAllGlobalLayers .TURBO3_0 = 2704 := by
  decide

/-- Strict compression ordering for every positive context length `ctx > 0`. -/
theorem kv_compression_ordering (ctx : Nat) (h : ctx > 0) :
    totalGlobalKvBytes .TURBO3_0 ctx < totalGlobalKvBytes .TURBO4_0 ctx ∧
    totalGlobalKvBytes .TURBO4_0 ctx < totalGlobalKvBytes .K8V4 ctx ∧
    totalGlobalKvBytes .K8V4 ctx < totalGlobalKvBytes .Q8_0 ctx ∧
    totalGlobalKvBytes .Q8_0 ctx < totalGlobalKvBytes .FP16 ctx := by
  unfold totalGlobalKvBytes
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact Nat.mul_lt_mul_of_pos_left (by decide) h
  · exact Nat.mul_lt_mul_of_pos_left (by decide) h
  · exact Nat.mul_lt_mul_of_pos_left (by decide) h
  · exact Nat.mul_lt_mul_of_pos_left (by decide) h

-- Exact 131K (131072) MiB identities
def ctx131K : Nat := 131072
def ctx256K : Nat := 262144
def ctx512K : Nat := 524288

theorem kv_131k_turbo3_0_mib :
    totalGlobalKvBytes .TURBO3_0 ctx131K = 338 * MiB := by decide

theorem kv_131k_turbo4_0_mib :
    totalGlobalKvBytes .TURBO4_0 ctx131K = 442 * MiB := by decide

theorem kv_131k_k8v4_mib :
    totalGlobalKvBytes .K8V4 ctx131K = 676 * MiB := by decide

theorem kv_131k_q8_0_mib :
    totalGlobalKvBytes .Q8_0 ctx131K = 884 * MiB := by decide

theorem kv_131k_fp16_mib :
    totalGlobalKvBytes .FP16 ctx131K = 1664 * MiB := by decide

-- Exact 256K (262144) MiB identities
theorem kv_256k_exact_mib :
    totalGlobalKvBytes .TURBO3_0 ctx256K = 676 * MiB ∧
    totalGlobalKvBytes .TURBO4_0 ctx256K = 884 * MiB ∧
    totalGlobalKvBytes .K8V4 ctx256K = 1352 * MiB ∧
    totalGlobalKvBytes .Q8_0 ctx256K = 1768 * MiB ∧
    totalGlobalKvBytes .FP16 ctx256K = 3328 * MiB := by
  decide

-- Exact 512K (524288) MiB identities
theorem kv_512k_exact_mib :
    totalGlobalKvBytes .TURBO3_0 ctx512K = 1352 * MiB ∧
    totalGlobalKvBytes .TURBO4_0 ctx512K = 1768 * MiB ∧
    totalGlobalKvBytes .K8V4 ctx512K = 2704 * MiB ∧
    totalGlobalKvBytes .Q8_0 ctx512K = 3536 * MiB ∧
    totalGlobalKvBytes .FP16 ctx512K = 6656 * MiB := by
  decide

-- ============================================================================
-- Section 3: UInt64 Overflow-Freedom up to 1M Context (ctx ≤ 1048576)
-- ============================================================================

def uint64Max : Nat := 2 ^ 64 - 1

theorem kv_bytes_per_token_le_fp16 (fmt : KvCacheFormat) :
    bytesPerTokenAllGlobalLayers fmt ≤ bytesPerTokenAllGlobalLayers .FP16 := by
  cases fmt <;> decide

theorem total_global_kv_uint64_no_overflow (fmt : KvCacheFormat) (ctx : Nat)
    (hctx : ctx ≤ kMaxContext) :
    totalGlobalKvBytes fmt ctx ≤ uint64Max := by
  unfold totalGlobalKvBytes
  have h1 : bytesPerTokenAllGlobalLayers fmt ≤ 13312 := by
    cases fmt <;> decide
  have h2 : ctx ≤ 1048576 := hctx
  have h3 : ctx * bytesPerTokenAllGlobalLayers fmt ≤ 1048576 * 13312 :=
    Nat.mul_le_mul h2 h1
  have h4 : 1048576 * 13312 ≤ uint64Max := by decide
  exact Nat.le_trans h3 h4

theorem total_global_kv_lt_uint64_size (fmt : KvCacheFormat) (ctx : Nat)
    (hctx : ctx ≤ kMaxContext) :
    totalGlobalKvBytes fmt ctx < 2 ^ 64 := by
  have h := total_global_kv_uint64_no_overflow fmt ctx hctx
  unfold uint64Max at h
  omega

-- ============================================================================
-- Section 4: 0-SSD 16 GiB VRAM Feasibility Theorem (RX 7800 XT Desktop Budget)
-- ============================================================================

/-- SWA FP16 KV cache bytes across 39 SWA layers × 2 KV heads × 2048 window × 512 B. -/
def swaFp16KvBytes : Nat :=
  kNumSwaLayers * kNumKvHeads * kSwaWindow * bytesPerKvPairPerHead .FP16

theorem swa_fp16_kv_exact_mib : swaFp16KvBytes = 78 * MiB := by decide

-- Conservative integer-MiB ceilings for fractional GiB model weights:
--   11.29 GiB = 11.29 * 1024 = 11560.96 MiB ≤ 11561 MiB
--    1.48 GiB =  1.48 * 1024 =  1515.52 MiB ≤  1516 MiB
def magnitudeIq3XxsMibCeil : Nat := 11561
def dflash2Q4_0MibCeil     : Nat := 1516
def turbo3_0_131kKvMib     : Nat := 338
def swaFp16KvMib           : Nat := 78

def rx7800xtTotalMib       : Nat := 16384  -- 16 GiB
def wddmDesktopReserveMib  : Nat := 768    -- 0.75 GiB
def rx7800xtDesktopBudgetMib : Nat := 15616

theorem desktop_budget_exact :
    rx7800xtTotalMib - wddmDesktopReserveMib = rx7800xtDesktopBudgetMib := by decide

/-- Confirm conservative MiB ceilings strictly upper-bound exact decimal GiB values:
    11561 * 100 ≥ 1129 * 1024  and  1516 * 100 ≥ 148 * 1024. -/
theorem weight_mib_ceilings_sound :
    magnitudeIq3XxsMibCeil * 100 ≥ 1129 * 1024 ∧
    dflash2Q4_0MibCeil * 100 ≥ 148 * 1024 := by
  decide

def zeroSsdTotalMib : Nat :=
  magnitudeIq3XxsMibCeil + dflash2Q4_0MibCeil + turbo3_0_131kKvMib + swaFp16KvMib

theorem zero_ssd_total_mib_exact : zeroSsdTotalMib = 13493 := by decide

/-- 0-SSD 16 GiB VRAM feasibility theorem: fits strictly under 15,616 MiB with > 1,500 MiB margin. -/
theorem zero_ssd_vram_feasible :
    zeroSsdTotalMib < rx7800xtDesktopBudgetMib ∧
    rx7800xtDesktopBudgetMib - zeroSsdTotalMib > 1500 := by
  decide

theorem zero_ssd_vram_exact_margin :
    rx7800xtDesktopBudgetMib - zeroSsdTotalMib = 2123 := by decide

theorem zero_ssd_vram_feasible_bytes :
    magnitudeIq3XxsMibCeil * MiB +
      dflash2Q4_0MibCeil * MiB +
      totalGlobalKvBytes .TURBO3_0 ctx131K +
      swaFp16KvBytes +
      1500 * MiB < rx7800xtDesktopBudgetMib * MiB := by
  decide

-- ============================================================================
-- Section 5: Trellis Super-Block Layout Constants (glimmer_trellis_dequant.hpp)
-- ============================================================================

def kTrellisSuperBlockSize : Nat := 256
def blockIq2KtBytes : Nat := 4 + 64        -- 68 B
def blockIq3KtBytes : Nat := 4 + 64 + 32   -- 100 B
def blockIq4KtBytes : Nat := 128           -- 128 B
def blockIq3KsBytes : Nat := 2 + 4 + 64 + 32 -- 102 B

theorem trellis_block_sizes_exact :
    blockIq2KtBytes = 68 ∧
    blockIq3KtBytes = 100 ∧
    blockIq4KtBytes = 128 ∧
    blockIq3KsBytes = 102 := by
  decide

-- ============================================================================
-- Axiom verification audit (must show only standard Lean axioms, no sorryAx)
-- ============================================================================

#print axioms mall_budget_exact
#print axioms mall_regions_aligned_256
#print axioms mall_boundaries_mod_256
#print axioms mall_regions_pairwise_disjoint
#print axioms kv_compression_ordering
#print axioms kv_131k_turbo3_0_mib
#print axioms kv_131k_q8_0_mib
#print axioms kv_256k_exact_mib
#print axioms kv_512k_exact_mib
#print axioms total_global_kv_uint64_no_overflow
#print axioms total_global_kv_lt_uint64_size
#print axioms zero_ssd_vram_feasible
#print axioms zero_ssd_vram_feasible_bytes

end Glimmer
