/-
  StrataSpeedQualityS11P59Proofs.lean
  Wave s11p59: CPU-Resident token_embd Bounds & H2D Transfer Sizing,
  Batched M-Token GSQ-RCO GEMM Grid Geometry, HIP Graph Safety Predicate,
  Complete E2E Mixed-Qtype Dispatch Partition, and Preflight Env Recommendations
  for ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF on RX 7800 XT (gfx1101, 16 GiB).

  Pure Core Lean 4: 0 imports, 0 sorry, 0 admit, 0 axiom, 0 warnings.
  20 formal theorems covering all Wave s11p59 invariants.
-/

namespace StrataSpeedQualityS11P59

/-- Canonical GGML quantization types used in GSQ-RCO 14-type mixed precision. -/
inductive GgmlType14 : Type where
  | iq1_s   -- 19 (256, 50 B)
  | iq1_m   -- 29 (256, 56 B)
  | iq2_xxs -- 16 (256, 66 B)
  | q2_0    -- 42 (64,  18 B)
  | iq2_xs  -- 17 (256, 74 B)
  | iq2_s   -- 22 (256, 82 B)
  | q2_k    -- 10 (256, 84 B)
  | iq3_xxs -- 18 (256, 98 B)
  | iq3_s   -- 21 (256, 110 B)
  | q3_k    -- 11 (256, 110 B)
  | iq4_xs  -- 23 (256, 136 B)
  | q4_k    -- 12 (256, 144 B)
  | q5_k    -- 13 (256, 176 B)
  | q6_k    -- 14 (256, 210 B)
  deriving DecidableEq, Repr

/-- Complete list of all 14 GSQ-RCO types. -/
def allGsqRco14 : List GgmlType14 :=
  [ .iq1_s, .iq1_m, .iq2_xxs, .q2_0, .iq2_xs, .iq2_s, .q2_k,
    .iq3_xxs, .iq3_s, .q3_k, .iq4_xs, .q4_k, .q5_k, .q6_k ]

/-- E2E dispatch lane for each GSQ-RCO type. -/
inductive DispatchLane : Type where
  | uniformFastPath
  | wave32Mixed
  | nativeFallback
  deriving DecidableEq, Repr

/-- Total dispatch classifier covering all 14 GSQ-RCO types. -/
def classifyDispatch : GgmlType14 -> DispatchLane
  | .iq3_xxs => .uniformFastPath
  | .q4_k    => .uniformFastPath
  | .q2_0    => .wave32Mixed
  | .q2_k    => .wave32Mixed
  | .iq2_xxs => .wave32Mixed
  | .iq2_xs  => .wave32Mixed
  | .iq2_s   => .wave32Mixed
  | .iq1_s   => .wave32Mixed
  | .iq1_m   => .wave32Mixed
  | .iq4_xs  => .wave32Mixed
  | .iq3_s   => .nativeFallback
  | .q3_k    => .nativeFallback
  | .q5_k    => .nativeFallback
  | .q6_k    => .nativeFallback

/-- CPU-resident token_embd bounds guard: token_id must be strictly less than vocab V. -/
def tokenIdInBounds (tokenId vocabSize : Nat) : Bool :=
  tokenId < vocabSize

/-- FP32 H2D transfer size per token (hidden dim H * 4 bytes/float). -/
def h2dBytesPerToken (H : Nat) : Nat :=
  H * 4

/-- Total FP32 H2D transfer size for a batch of M tokens. -/
def h2dBatchBytes (M H : Nat) : Nat :=
  M * h2dBytesPerToken H

/-- Batched M-token GSQ-RCO GEMM grid X dimension: ceil(N / 4). -/
def gemmGridX (N : Nat) : Nat :=
  (N + 3) / 4

/-- Batched M-token GSQ-RCO GEMM grid Y dimension: M. -/
def gemmGridY (M : Nat) : Nat :=
  M

/-- Grid launch is within HIP dim3 safety limits (gridY <= 16 <= 65535, gridX <= 65535). -/
def gemmGridSafe (M N : Nat) : Bool :=
  (M <= 16) && (gemmGridX N <= 65535)

/-- HIP Graph capture safety predicate. -/
def graphCaptureAllowed (embdCpuResident isUniformIq3xxsQ4k : Bool) : Bool :=
  !embdCpuResident && isUniformIq3xxsQ4k

/-- Model embedding / qtype profile used by preflight env recommender. -/
structure PreflightProfile where
  embdIsBf16     : Bool
  hasMixedLowBit : Bool
  deriving DecidableEq, Repr

/-- Recommended env toggles emitted by preflight. -/
structure PreflightRecommendation where
  recommendEmbdCpu     : Bool
  recommendGsqRcoMixed : Bool
  deriving DecidableEq, Repr

/-- Preflight recommendation function. -/
def preflightRecommend (p : PreflightProfile) : PreflightRecommendation :=
  { recommendEmbdCpu := p.embdIsBf16,
    recommendGsqRcoMixed := p.hasMixedLowBit }

-- ============================================================================
-- Theorems 1-4: CPU-Resident token_embd Bounds Guard & H2D Transfer Sizing
-- ============================================================================

/-- Theorem 1: `tokenIdInBounds` accepts iff `tokenId < vocabSize`. -/
theorem token_embd_bounds_guard_iff (tokenId vocabSize : Nat) :
    tokenIdInBounds tokenId vocabSize = true <-> tokenId < vocabSize := by
  unfold tokenIdInBounds
  exact decide_eq_true_iff

/-- Theorem 2: For Muse Glimmer V=202,048, out-of-range IDs (V, V+1) are rejected and 0, V-1 accepted. -/
theorem token_embd_glimmer_vocab_endpoints :
    tokenIdInBounds 0 202048 = true /\
    tokenIdInBounds 202047 202048 = true /\
    tokenIdInBounds 202048 202048 = false /\
    tokenIdInBounds 202049 202048 = false := by
  decide

/-- Theorem 3: At H=6656, H2D transfer is exactly 26,624 B/token and 425,984 B for M=16. -/
theorem h2d_transfer_sizing_glimmer_h6656 :
    h2dBytesPerToken 6656 = 26624 /\
    h2dBatchBytes 16 6656 = 425984 := by
  decide

/-- Theorem 4: H2D batch transfer scales linearly with M (`h2dBatchBytes (M1 + M2) H = ...`). -/
theorem h2d_batch_bytes_linear (m1 m2 H : Nat) :
    h2dBatchBytes (m1 + m2) H = h2dBatchBytes m1 H + h2dBatchBytes m2 H := by
  unfold h2dBatchBytes
  exact Nat.add_mul m1 m2 (h2dBytesPerToken H)

-- ============================================================================
-- Theorems 5-8: Batched M-Token GSQ-RCO GEMM Grid Geometry
-- ============================================================================

/-- Theorem 5: `gemmGridX N = ceil(N / 4)` always covers N rows with strictly fewer than 4 wasted lanes. -/
theorem gemm_grid_x_covers_rows (N : Nat) :
    N <= gemmGridX N * 4 /\ gemmGridX N * 4 < N + 4 := by
  unfold gemmGridX
  omega

/-- Theorem 6: `gemmGridX` is exact when N is a multiple of 4. -/
theorem gemm_grid_x_exact_mult4 (k : Nat) :
    gemmGridX (4 * k) = k := by
  unfold gemmGridX
  omega

/-- Theorem 7: `gemmGridY M <= 16 <= 65535` (zero Y-dimension overflow) whenever `M <= 16`. -/
theorem gemm_grid_y_no_overflow (M : Nat) (hM : M <= 16) :
    gemmGridY M <= 16 /\ gemmGridY M <= 65535 := by
  unfold gemmGridY
  omega

/-- Theorem 8: Concrete Glimmer verify M=16, N=6656 grid is (1664, 16) and satisfies `gemmGridSafe`. -/
theorem gemm_grid_glimmer_h6656_safe :
    gemmGridX 6656 = 1664 /\
    gemmGridY 16 = 16 /\
    gemmGridSafe 16 6656 = true := by
  decide

-- ============================================================================
-- Theorems 9-12: HIP Graph Capture Safety Predicate
-- ============================================================================

/-- Theorem 9: `graphCaptureAllowed` holds iff `!embdCpuResident && isUniformIq3xxsQ4k`. -/
theorem graph_capture_allowed_iff (embdCpuResident isUniformIq3xxsQ4k : Bool) :
    graphCaptureAllowed embdCpuResident isUniformIq3xxsQ4k = true <->
      (embdCpuResident = false /\ isUniformIq3xxsQ4k = true) := by
  unfold graphCaptureAllowed
  cases embdCpuResident <;> cases isUniformIq3xxsQ4k <;> decide

/-- Theorem 10: CPU-resident `token_embd` unconditionally disables HIP Graph capture. -/
theorem graph_capture_blocked_when_embd_cpu (isUniform : Bool) :
    graphCaptureAllowed true isUniform = false := by
  cases isUniform <;> decide

/-- Theorem 11: Non-uniform mixed-qtype execution unconditionally disables HIP Graph capture. -/
theorem graph_capture_blocked_when_mixed_qtype (embdCpu : Bool) :
    graphCaptureAllowed embdCpu false = false := by
  cases embdCpu <;> decide

/-- Theorem 12: GPU-resident uniform IQ3_XXS/Q4_K permits HIP Graph capture. -/
theorem graph_capture_allowed_uniform_gpu :
    graphCaptureAllowed false true = true := by
  decide

-- ============================================================================
-- Theorems 13-16: Complete E2E Mixed-Qtype Dispatch Partition
-- ============================================================================

/-- Theorem 13: All 14 GSQ-RCO types are partitioned into uniformFastPath (2), wave32Mixed (8), nativeFallback (4). -/
theorem dispatch_partition_counts_2_8_4 :
    (allGsqRco14.filter (fun t => classifyDispatch t == .uniformFastPath)).length = 2 /\
    (allGsqRco14.filter (fun t => classifyDispatch t == .wave32Mixed)).length = 8 /\
    (allGsqRco14.filter (fun t => classifyDispatch t == .nativeFallback)).length = 4 := by
  decide

/-- Theorem 14: The three dispatch lane counts sum exactly to 14 (zero unhandled GSQ-RCO types). -/
theorem dispatch_partition_total_14 :
    (allGsqRco14.filter (fun t => classifyDispatch t == .uniformFastPath)).length +
    (allGsqRco14.filter (fun t => classifyDispatch t == .wave32Mixed)).length +
    (allGsqRco14.filter (fun t => classifyDispatch t == .nativeFallback)).length =
      allGsqRco14.length := by
  decide

/-- Theorem 15: Every GSQ-RCO type maps uniquely to exactly one dispatch lane. -/
theorem dispatch_partition_exhaustive (t : GgmlType14) :
    classifyDispatch t = .uniformFastPath \/
    classifyDispatch t = .wave32Mixed \/
    classifyDispatch t = .nativeFallback := by
  cases t <;> simp [classifyDispatch]

/-- Theorem 16: Uniform fast-path contains strictly IQ3_XXS and Q4_K. -/
theorem uniform_fast_path_iff (t : GgmlType14) :
    classifyDispatch t = .uniformFastPath <-> (t = .iq3_xxs \/ t = .q4_k) := by
  cases t <;> simp [classifyDispatch]

-- ============================================================================
-- Theorems 17-20: Preflight Environment Recommendation Invariants
-- ============================================================================

/-- Theorem 17: BF16 `token_embd` triggers `EMBD_CPU` recommendation regardless of quantization mix. -/
theorem preflight_bf16_recommends_embd_cpu (mixed : Bool) :
    (preflightRecommend { embdIsBf16 := true, hasMixedLowBit := mixed }).recommendEmbdCpu = true := by
  simp [preflightRecommend]

/-- Theorem 18: Mixed low-bit weights trigger `GSQ_RCO_MIXED` recommendation regardless of embd dtype. -/
theorem preflight_mixed_recommends_gsq_rco_mixed (bf16 : Bool) :
    (preflightRecommend { embdIsBf16 := bf16, hasMixedLowBit := true }).recommendGsqRcoMixed = true := by
  simp [preflightRecommend]

/-- Theorem 19: Uniform IQ3_XXS+Q4_K with non-BF16 embd recommends neither toggle. -/
theorem preflight_uniform_recommends_neither :
    preflightRecommend { embdIsBf16 := false, hasMixedLowBit := false } =
      { recommendEmbdCpu := false, recommendGsqRcoMixed := false } := by
  decide

/-- Theorem 20: Preflight recommendation matches both flags exactly (iff characterization). -/
theorem preflight_recommend_iff (p : PreflightProfile) :
    (preflightRecommend p).recommendEmbdCpu = p.embdIsBf16 /\
    (preflightRecommend p).recommendGsqRcoMixed = p.hasMixedLowBit := by
  simp [preflightRecommend]

end StrataSpeedQualityS11P59
