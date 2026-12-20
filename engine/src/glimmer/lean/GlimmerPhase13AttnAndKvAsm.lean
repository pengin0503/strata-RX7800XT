/-
  GlimmerPhase13AttnAndKvAsm.lean

  Pure Lean 4.37.1 verification module (zero Mathlib, zero sorry, zero custom axioms)
  for Meta Muse Glimmer 1.5 30B Phase 13 AVX-512 Attention, KV-cache & FWHT-128 invariants.
-/

namespace GlimmerPhase13AttnAndKvAsm

/-! ## Architectural & Model Constants -/

/-- AVX-512 ZMM register width in bits. -/
def zmmWidthBits : Nat := 512

/-- AVX-512 ZMM register width in bytes (64 bytes). -/
def zmmBytes : Nat := zmmWidthBits / 8

/-- Number of FP32 lanes per AVX-512 ZMM register (16). -/
def zmmFp32Lanes : Nat := zmmWidthBits / 32

/-- Number of BF16 lanes per AVX-512 ZMM register (32). -/
def zmmBf16Lanes : Nat := zmmWidthBits / 16

/-- Number of architectural ZMM registers in AVX-512 (zmm0..zmm31). -/
def archZmmRegs : Nat := 32

/-- Attention head dimension for Meta Muse Glimmer 1.5 30B. -/
def headDim : Nat := 128

/-- Number of query attention heads. -/
def numQHeads : Nat := 32

/-- Number of key/value attention heads. -/
def numKvHeads : Nat := 2

/-- Grouped-Query Attention (GQA) ratio (query heads per KV head). -/
def gqaRatio : Nat := 16

/-- Hidden dimension. -/
def hiddenDim : Nat := 6656

/-- FFN intermediate dimension. -/
def intermediateDim : Nat := 19968

/-- Vocabulary size. -/
def vocabSize : Nat := 202048

/-! ## 1. ZMM-Resident `head_dim=128` Register Pinning -/

/-- Number of ZMM registers required to pin one FP32 `head_dim=128` vector. -/
def pinnedHeadRegs : Nat := headDim / zmmFp32Lanes

/-- Remaining architectural ZMM registers free for K/V streaming, accumulators, and constants. -/
def freeZmmRegs : Nat := archZmmRegs - pinnedHeadRegs

theorem zmm_bytes_eq_64 : zmmBytes = 64 := rfl
theorem zmm_fp32_lanes_eq_16 : zmmFp32Lanes = 16 := rfl
theorem zmm_bf16_lanes_eq_32 : zmmBf16Lanes = 32 := rfl

theorem pinned_head_regs_eq_8 : pinnedHeadRegs = 8 := rfl

theorem pinned_covers_head_dim : pinnedHeadRegs * zmmFp32Lanes = headDim := rfl

theorem pinned_zero_spill : headDim % zmmFp32Lanes = 0 := rfl

theorem pinned_head_bytes_eq_512 : pinnedHeadRegs * zmmBytes = 512 := rfl

theorem free_zmm_regs_eq_24 : freeZmmRegs = 24 := rfl

theorem zmm_register_partition : pinnedHeadRegs + freeZmmRegs = archZmmRegs := rfl

theorem pinned_fits_in_arch : pinnedHeadRegs ≤ archZmmRegs := by decide

theorem register_pinning_invariant :
    pinnedHeadRegs = 8 ∧
    pinnedHeadRegs * zmmFp32Lanes = headDim ∧
    headDim % zmmFp32Lanes = 0 ∧
    freeZmmRegs = 24 ∧
    pinnedHeadRegs + freeZmmRegs = archZmmRegs :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ## 2. FWHT-128 7-Stage Butterfly -/

/-- Total butterfly stages for FWHT-128 (`2^7 = 128`). -/
def fwhtTotalStages : Nat := 7

/-- Intra-ZMM butterfly stages operating within 16 FP32 lanes (`2^4 = 16`). -/
def fwhtIntraZmmStages : Nat := 4

/-- Inter-ZMM butterfly stages operating across 8 pinned ZMM registers (`2^3 = 8`). -/
def fwhtInterZmmStages : Nat := 3

/-- Total add/sub operations across all 7 butterfly stages on a 128-element vector. -/
def fwhtTotalAddSubOps : Nat := fwhtTotalStages * headDim

theorem fwht_dim_pow2 : 2 ^ fwhtTotalStages = headDim := rfl

theorem fwht_intra_zmm_lanes : 2 ^ fwhtIntraZmmStages = zmmFp32Lanes := rfl

theorem fwht_inter_zmm_regs : 2 ^ fwhtInterZmmStages = pinnedHeadRegs := rfl

theorem fwht_stage_split : fwhtIntraZmmStages + fwhtInterZmmStages = fwhtTotalStages := rfl

theorem fwht_stage_factorization :
    2 ^ fwhtIntraZmmStages * 2 ^ fwhtInterZmmStages = 2 ^ fwhtTotalStages := rfl

theorem fwht_total_add_sub_ops_eq_896 : fwhtTotalAddSubOps = 896 := rfl

theorem fwht_intra_add_sub_ops_eq_512 : fwhtIntraZmmStages * headDim = 512 := rfl

theorem fwht_inter_add_sub_ops_eq_384 : fwhtInterZmmStages * headDim = 384 := rfl

theorem fwht_ops_partition :
    fwhtIntraZmmStages * headDim + fwhtInterZmmStages * headDim = fwhtTotalAddSubOps := rfl

theorem fwht_128_zero_spill_invariant :
    2 ^ fwhtTotalStages = headDim ∧
    2 ^ fwhtIntraZmmStages = zmmFp32Lanes ∧
    2 ^ fwhtInterZmmStages = pinnedHeadRegs ∧
    fwhtIntraZmmStages + fwhtInterZmmStages = fwhtTotalStages ∧
    fwhtTotalAddSubOps = 896 ∧
    pinnedHeadRegs ≤ archZmmRegs :=
  ⟨rfl, rfl, rfl, rfl, rfl, by decide⟩

/-! ## 3. GQA & KV-Cache Compression Byte Budgets -/

/-- Bytes for one `head_dim=128` vector in FP32 (4 bytes/elem). -/
def kvHeadBytesFp32 : Nat := headDim * 4

/-- Bytes for one `head_dim=128` vector in FP16/BF16 (2 bytes/elem). -/
def kvHeadBytesFp16Bf16 : Nat := headDim * 2

/-- Data bytes for one `head_dim=128` vector in Q8_0 (1 byte/elem, excluding scale). -/
def kvHeadBytesQ8Data : Nat := headDim

/-- Data bytes for one `head_dim=128` vector in 4-bit quantization (2 elems/byte). -/
def kvHeadBytes4Bit : Nat := headDim / 2

/-- Data bytes for one `head_dim=128` vector in TurboQuant 2-bit (4 elems/byte). -/
def kvHeadBytesTurboQuant2Bit : Nat := headDim / 4

theorem gqa_ratio_exact : numQHeads = gqaRatio * numKvHeads := rfl

theorem gqa_zero_remainder : numQHeads % numKvHeads = 0 := rfl

theorem kv_bytes_fp32_eq_512 : kvHeadBytesFp32 = 512 := rfl

theorem kv_bytes_fp16_bf16_eq_256 : kvHeadBytesFp16Bf16 = 256 := rfl

theorem kv_bytes_q8_data_eq_128 : kvHeadBytesQ8Data = 128 := rfl

theorem kv_bytes_4bit_eq_64 : kvHeadBytes4Bit = 64 := rfl

theorem kv_bytes_turboquant_2bit_eq_32 : kvHeadBytesTurboQuant2Bit = 32 := rfl

theorem kv_4bit_packing_exact : headDim % 2 = 0 := rfl

theorem kv_2bit_packing_exact : headDim % 4 = 0 := rfl

theorem kv_compression_fp16_bf16_2x : kvHeadBytesFp32 = 2 * kvHeadBytesFp16Bf16 := rfl

theorem kv_compression_q8_4x : kvHeadBytesFp32 = 4 * kvHeadBytesQ8Data := rfl

theorem kv_compression_4bit_8x : kvHeadBytesFp32 = 8 * kvHeadBytes4Bit := rfl

theorem kv_compression_turboquant_2bit_16x :
    kvHeadBytesFp32 = 16 * kvHeadBytesTurboQuant2Bit := rfl

theorem kv_cache_zmm_alignment :
    kvHeadBytesFp32 = 8 * zmmBytes ∧
    kvHeadBytesFp16Bf16 = 4 * zmmBytes ∧
    kvHeadBytesQ8Data = 2 * zmmBytes ∧
    kvHeadBytes4Bit = zmmBytes ∧
    2 * kvHeadBytesTurboQuant2Bit = zmmBytes :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem gqa_and_kv_budget_invariant :
    numQHeads = gqaRatio * numKvHeads ∧
    kvHeadBytesFp32 = 512 ∧
    kvHeadBytesFp16Bf16 = 256 ∧
    kvHeadBytesQ8Data = 128 ∧
    kvHeadBytes4Bit = 64 ∧
    kvHeadBytesTurboQuant2Bit = 32 ∧
    kvHeadBytesFp32 = 2 * kvHeadBytesFp16Bf16 ∧
    kvHeadBytesFp32 = 4 * kvHeadBytesQ8Data ∧
    kvHeadBytesFp32 = 8 * kvHeadBytes4Bit ∧
    kvHeadBytesFp32 = 16 * kvHeadBytesTurboQuant2Bit :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## 4. BF16<->FP32 32-Element ZMM Unrolling -/

/-- One ZMM register holds 32 BF16 values, corresponding to 2 ZMM registers of 16 FP32 values. -/
theorem bf16_to_fp32_pair_width : zmmBf16Lanes = 2 * zmmFp32Lanes := rfl

theorem hidden_unroll_32_exact : hiddenDim = 208 * zmmBf16Lanes := rfl

theorem hidden_unroll_32_zero_tail : hiddenDim % zmmBf16Lanes = 0 := rfl

theorem intermediate_unroll_32_exact : intermediateDim = 624 * zmmBf16Lanes := rfl

theorem intermediate_unroll_32_zero_tail : intermediateDim % zmmBf16Lanes = 0 := rfl

theorem vocab_unroll_32_exact : vocabSize = 6314 * zmmBf16Lanes := rfl

theorem vocab_unroll_32_zero_tail : vocabSize % zmmBf16Lanes = 0 := rfl

theorem bf16_fp32_unroll_zero_tail_invariant :
    zmmBf16Lanes = 2 * zmmFp32Lanes ∧
    hiddenDim = 208 * 32 ∧
    hiddenDim % 32 = 0 ∧
    intermediateDim = 624 * 32 ∧
    intermediateDim % 32 = 0 ∧
    vocabSize = 6314 * 32 ∧
    vocabSize % 32 = 0 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## 5. Axiom Audit -/

#print axioms register_pinning_invariant
#print axioms fwht_128_zero_spill_invariant
#print axioms gqa_and_kv_budget_invariant
#print axioms bf16_fp32_unroll_zero_tail_invariant

end GlimmerPhase13AttnAndKvAsm
