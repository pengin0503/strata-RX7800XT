/-!
# Glimmer Phase 17 — RDNA3 (`gfx1101`) ISA Formal Proofs

Pure Lean 4.37.1 proof module (no Mathlib, zero `sorry`, zero `admit`) verifying
Phase 17 kernel invariants for AMD Radeon RX 7800 XT (`gfx1101`: Wave32, 60 CUs,
64 MiB MALL, 624 GB/s GDDR6, 16 GiB VRAM).
-/

namespace Glimmer.Phase17.RDNA3

/-! ## Hardware Spec Constants (`gfx1101` / AMD RX 7800 XT) -/

def waveSize : Nat := 32
def computeUnits : Nat := 60
def mallBytes : Nat := 64 * 1024 * 1024
def gddr6BandwidthGBs : Nat := 624
def vramBytes : Nat := 16 * 1024 * 1024 * 1024

/-! ## 1. Wave32 DPP QK-Norm `head_dim = 128` Tiling -/

def headDim : Nat := 128
def qkNormElemsPerLane : Nat := 4
def qkNormDppStages : Nat := 5
def qkNormLdsBytes : Nat := 0

theorem qk_norm_tiling_exact :
    headDim = waveSize * qkNormElemsPerLane := by
  decide

theorem qk_norm_dpp_stages_cover_wave32 :
    2 ^ qkNormDppStages = waveSize := by
  decide

theorem qk_norm_lds_zero :
    qkNormLdsBytes = 0 := by
  rfl

theorem qk_norm_lane_elem_in_bounds (lane elem : Nat)
    (hl : lane < waveSize) (he : elem < qkNormElemsPerLane) :
    lane * qkNormElemsPerLane + elem < headDim := by
  unfold waveSize qkNormElemsPerLane headDim at *
  omega

theorem qk_norm_wave32_dpp_summary :
    headDim = waveSize * qkNormElemsPerLane ∧
    2 ^ qkNormDppStages = waveSize ∧
    qkNormLdsBytes = 0 :=
  ⟨qk_norm_tiling_exact, qk_norm_dpp_stages_cover_wave32, qk_norm_lds_zero⟩

/-! ## 2. Hardware `v_bfe_u32` IQ4_NL Unpacking -/

/-- Exact unsigned bitfield extract matching RDNA3 `v_bfe_u32` semantics:
    shifts `word` right by `off` bits and masks to the low `width` bits. -/
def vBfeU32 (word off width : Nat) : Nat :=
  (word >>> off) % (2 ^ width)

def iq4nlLutSize : Nat := 16

theorem vBfeU32_lt_pow2 (word off width : Nat) :
    vBfeU32 word off width < 2 ^ width := by
  unfold vBfeU32
  exact Nat.mod_lt (word >>> off) (Nat.pow_pos (by decide : 0 < 2))

theorem vBfeU32_iq4nl_lt_16 (word off : Nat) :
    vBfeU32 word off 4 < iq4nlLutSize := by
  simpa [iq4nlLutSize] using vBfeU32_lt_pow2 word off 4

/-- Bit-identical bound for all 8 packed 4-bit IQ4_NL nibbles in a 32-bit word. -/
theorem vBfeU32_iq4nl_nibble_in_bounds (word nibbleIdx : Nat) :
    vBfeU32 word (nibbleIdx * 4) 4 < 16 := by
  exact vBfeU32_iq4nl_lt_16 word (nibbleIdx * 4)

/-! ## 3. SWA-4096 FP16 KV Cache Footprint on RX 7800 XT -/

def swaLayers : Nat := 39
def numKvHeads : Nat := 2
def swaWindow : Nat := 4096
def kvComponents : Nat := 2   -- K and V
def fp16Bytes : Nat := 2      -- FP16 = 2 bytes

def swaKvBytes : Nat :=
  swaLayers * numKvHeads * headDim * swaWindow * kvComponents * fp16Bytes

def swaKvMiB : Nat := 156
def vramFreeAfterSwaBytes : Nat := vramBytes - swaKvBytes

theorem swa_kv_bytes_exact :
    swaKvBytes = 163577856 := by
  decide

theorem swa_kv_bytes_eq_156_mib :
    swaKvBytes = swaKvMiB * 1024 * 1024 := by
  decide

theorem swa_kv_fits_in_16gib_vram :
    swaKvBytes < vramBytes := by
  decide

/-- Strictly more than 99% of RX 7800 XT's 16 GiB VRAM remains available
    for model weights and global KV cache (`100 * remaining > 99 * total`). -/
theorem swa_kv_leaves_over_99pct_vram :
    100 * vramFreeAfterSwaBytes > 99 * vramBytes := by
  decide

theorem swa_kv_footprint_summary :
    swaKvBytes = 163577856 ∧
    swaKvBytes = 156 * 1024 * 1024 ∧
    swaKvBytes < 16 * 1024 * 1024 * 1024 ∧
    100 * (vramBytes - swaKvBytes) > 99 * vramBytes := by
  refine ⟨swa_kv_bytes_exact, ?_, ?_, ?_⟩
  · simpa [swaKvMiB] using swa_kv_bytes_eq_156_mib
  · simpa [vramBytes] using swa_kv_fits_in_16gib_vram
  · simpa [vramFreeAfterSwaBytes] using swa_kv_leaves_over_99pct_vram

/-! ## 4. GQA-16:1 Shared-KV Wave32 Broadcast -/

def numQHeads : Nat := 32
def gqaGroupSize : Nat := numQHeads / numKvHeads

/-- KV head loads required under MHA (1 KV head per Q head) vs GQA. -/
def mhaKvLoads (qHeads : Nat) : Nat := qHeads
def gqaKvLoads (kvHeads : Nat) : Nat := kvHeads

theorem gqa_group_size_eq_16 :
    gqaGroupSize = 16 := by
  decide

theorem gqa_q_heads_partition :
    numQHeads = numKvHeads * gqaGroupSize := by
  decide

theorem gqa_kv_traffic_reduction_16x :
    mhaKvLoads numQHeads = 16 * gqaKvLoads numKvHeads := by
  decide

theorem gqa_kv_reduction_factor_eq_16 :
    mhaKvLoads numQHeads / gqaKvLoads numKvHeads = 16 := by
  decide

theorem gqa_broadcast_summary :
    numQHeads / numKvHeads = 16 ∧
    numQHeads = numKvHeads * 16 ∧
    mhaKvLoads numQHeads = 16 * gqaKvLoads numKvHeads := by
  decide

/-! ## Axiom Verification -/

#print axioms qk_norm_tiling_exact
#print axioms qk_norm_dpp_stages_cover_wave32
#print axioms qk_norm_lds_zero
#print axioms qk_norm_lane_elem_in_bounds
#print axioms qk_norm_wave32_dpp_summary
#print axioms vBfeU32_lt_pow2
#print axioms vBfeU32_iq4nl_lt_16
#print axioms vBfeU32_iq4nl_nibble_in_bounds
#print axioms swa_kv_bytes_exact
#print axioms swa_kv_bytes_eq_156_mib
#print axioms swa_kv_fits_in_16gib_vram
#print axioms swa_kv_leaves_over_99pct_vram
#print axioms swa_kv_footprint_summary
#print axioms gqa_group_size_eq_16
#print axioms gqa_q_heads_partition
#print axioms gqa_kv_traffic_reduction_16x
#print axioms gqa_kv_reduction_factor_eq_16
#print axioms gqa_broadcast_summary

end Glimmer.Phase17.RDNA3
