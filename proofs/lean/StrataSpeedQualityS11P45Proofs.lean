-- StrataSpeedQualityS11P45Proofs.lean
-- Formal Lean 4 invariants for Wave s11p45 (RX 7800 XT gfx1101, ROCm 10.2):
--   1. vLLM PR #76050 padded block-scale power-of-2 scaling invariants
--      (general properties + concrete Muse-Glimmer-1.5-30B NVFP4 18 KiB vs DFlash-2 FP8 128 KiB)
--   2. Glimmer Q4_0 global KV cache invariants
--      (72 B/head, 288 B/tok/layer vs Q8_0 544 B/tok/layer, 3744 vs 7072 B/tok across 13 layers,
--       4-bit nibble pack/unpack bijection, and 4x32=128 group coverage)
--   3. Residual+RMSNorm+Q8_1 fusion launch-reduction and memory-traffic savings invariants
--
-- Pure Core Lean 4: 0 imports, 0 sorry, 0 admit, 0 axiom.

namespace StrataSpeedQualityS11P45

/-! ## 1. vLLM PR #76050 Padded Block-Scale Invariant -/

/-- Predicate asserting `n` is a power of two (`n = 2^k` for some `k : Nat`). -/
def isPow2 (n : Nat) : Prop := ∃ k : Nat, n = 2 ^ k

/-- Iterative power-of-2 scaling helper matching `_largest_padded_block_scale(page_size, max_page_size)`. -/
def largestPaddedBlockScaleGo (page_size max_page_size scale fuel : Nat) : Nat :=
  match fuel with
  | 0 => scale
  | fuel' + 1 =>
    if 2 * scale * page_size ≤ max_page_size then
      largestPaddedBlockScaleGo page_size max_page_size (2 * scale) fuel'
    else
      scale

/-- Formalization of `_largest_padded_block_scale(page_size, max_page_size)`. -/
def largestPaddedBlockScale (page_size max_page_size : Nat) : Nat :=
  largestPaddedBlockScaleGo page_size max_page_size 1 max_page_size

/-- Loop invariant for `largestPaddedBlockScaleGo`:
    preserves `scale ≥ 1`, `isPow2 scale`, and `scale * page_size ≤ max_page_size`. -/
theorem largestPaddedBlockScaleGo_spec
    (page_size max_page_size scale fuel : Nat)
    (hge : 1 ≤ scale)
    (hpow : isPow2 scale)
    (hfit : scale * page_size ≤ max_page_size) :
    let res := largestPaddedBlockScaleGo page_size max_page_size scale fuel
    1 ≤ res ∧ isPow2 res ∧ res * page_size ≤ max_page_size := by
  induction fuel generalizing scale with
  | zero =>
    exact ⟨hge, hpow, hfit⟩
  | succ fuel' ih =>
    dsimp [largestPaddedBlockScaleGo]
    split
    · next hdouble =>
      apply ih (2 * scale)
      · omega
      · rcases hpow with ⟨k, hk⟩
        refine ⟨k + 1, ?_⟩
        rw [hk, Nat.pow_succ, Nat.mul_comm]
      · exact hdouble
    · exact ⟨hge, hpow, hfit⟩

/-- Main soundness theorem for `largestPaddedBlockScale`:
    whenever `page_size ≤ max_page_size`, the returned scale satisfies
    `scale ≥ 1`, `isPow2 scale`, and `scale * page_size ≤ max_page_size`. -/
theorem largestPaddedBlockScale_sound
    (page_size max_page_size : Nat)
    (h_le : page_size ≤ max_page_size) :
    let scale := largestPaddedBlockScale page_size max_page_size
    1 ≤ scale ∧ isPow2 scale ∧ scale * page_size ≤ max_page_size := by
  apply largestPaddedBlockScaleGo_spec
  · omega
  · exact ⟨0, rfl⟩
  · simpa using h_le

/-- Doubling maximality of `largestPaddedBlockScaleGo` when fuel suffices. -/
theorem largestPaddedBlockScaleGo_maximal
    (page_size max_page_size scale fuel : Nat)
    (hscale : 1 ≤ scale)
    (hp : 0 < page_size)
    (hfuel : max_page_size < scale * page_size + fuel) :
    let res := largestPaddedBlockScaleGo page_size max_page_size scale fuel
    max_page_size < 2 * res * page_size := by
  induction fuel generalizing scale with
  | zero =>
    dsimp [largestPaddedBlockScaleGo]
    have hmul : 2 * scale * page_size = scale * page_size + scale * page_size := by
      rw [Nat.mul_assoc, Nat.two_mul]
    omega
  | succ fuel' ih =>
    dsimp [largestPaddedBlockScaleGo]
    split
    · next hdouble =>
      apply ih (2 * scale) (by omega)
      have hpos : 0 < scale * page_size := Nat.mul_pos (by omega) hp
      have hmul : 2 * scale * page_size = scale * page_size + scale * page_size := by
        rw [Nat.mul_assoc, Nat.two_mul]
      omega
    · next hnot =>
      omega

/-- Alignment preservation: if `align ∣ page_size`, then `align ∣ scale * page_size`. -/
theorem padded_block_preserves_alignment
    (align page_size scale : Nat)
    (halign : align ∣ page_size) :
    align ∣ scale * page_size := by
  rcases halign with ⟨k, hk⟩
  refine ⟨scale * k, ?_⟩
  rw [hk, Nat.mul_left_comm]

/-- Concrete Muse-Glimmer-1.5-30B NVFP4 (`18 KiB`) vs DFlash-2 FP8 (`128 KiB`):
    - `largestPaddedBlockScale 18 128 = 4`
    - `4` is a power of 2 (`2^2 = 4`)
    - `4 * 18 = 72 ≤ 128` and `8 * 18 = 144 > 128`
    - waste drops from `128 - 18 = 110 KiB` to `128 - 72 = 56 KiB` (`54 KiB` saved per slot)
    - effective logical pages per 128 KiB slot increases `1 -> 4` (4x). -/
theorem glimmer_nvfp4_vs_dflash2_fp8_padded_scale :
    let page_size := 18
    let max_page_size := 128
    let scale := largestPaddedBlockScale page_size max_page_size
    let padded_bytes := scale * page_size
    let waste_before := max_page_size - page_size
    let waste_after := max_page_size - padded_bytes
    scale = 4 ∧
    isPow2 scale ∧
    padded_bytes = 72 ∧
    padded_bytes ≤ max_page_size ∧
    2 * scale * page_size = 144 ∧
    2 * scale * page_size > max_page_size ∧
    waste_before = 110 ∧
    waste_after = 56 ∧
    waste_after < waste_before ∧
    waste_before - waste_after = 54 := by
  dsimp only
  have hs : largestPaddedBlockScale 18 128 = 4 := by decide
  rw [hs]
  refine ⟨rfl, ⟨2, rfl⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-! ## 2. Glimmer Q4_0 Global KV Cache Invariants -/

/-- Exact Q4_0 byte layout per head (`head_dim=128`, 4 groups of 32 elems,
    2 B FP16 scale + 16 B packed nibbles = 18 B/group, 72 B/head) and comparison
    against Q8_0 (136 B/head) across 4 heads/tok/layer (2 KV heads × K,V) and 13 global layers. -/
theorem glimmer_q4_0_global_kv_bytes :
    let groups_per_head := 4
    let scale_bytes := 2
    let nibble_bytes_head := 64
    let q4_bytes_per_head := groups_per_head * scale_bytes + nibble_bytes_head
    let q4_bytes_per_group := 18
    let q8_bytes_per_head := groups_per_head * 34
    let kv_heads_times_2 := 4
    let global_layers := 13
    let q4_tok_layer := kv_heads_times_2 * q4_bytes_per_head
    let q8_tok_layer := kv_heads_times_2 * q8_bytes_per_head
    let q4_total_tok := global_layers * q4_tok_layer
    let q8_total_tok := global_layers * q8_tok_layer
    q4_bytes_per_head = 72 ∧
    groups_per_head * q4_bytes_per_group = q4_bytes_per_head ∧
    q4_tok_layer = 288 ∧
    q8_tok_layer = 544 ∧
    q4_total_tok = 3744 ∧
    q8_total_tok = 7072 ∧
    q8_total_tok - q4_total_tok = 3328 ∧
    q4_total_tok * 100 < 53 * q8_total_tok ∧
    q8_total_tok * 100 > 188 * q4_total_tok ∧
    17 * q4_total_tok = 9 * q8_total_tok := by
  dsimp only
  omega

/-- 4-bit nibble pack/unpack round-trip (pack then unpack) on `Nat` (`lo, hi < 16`). -/
theorem q4_0_nibble_unpack_pack (lo hi : Nat)
    (hlo : lo < 16) (hhi : hi < 16) :
    let packed := lo + hi * 16
    packed < 256 ∧ packed % 16 = lo ∧ packed / 16 = hi := by
  dsimp only
  omega

/-- 4-bit nibble pack/unpack round-trip (unpack then pack) on `Nat` (`b < 256`). -/
theorem q4_0_nibble_pack_unpack (b : Nat) (hb : b < 256) :
    let lo := b &&& 0xF
    let hi := b >>> 4
    lo < 16 ∧ hi < 16 ∧ (lo ||| (hi <<< 4)) = b := by
  dsimp only
  have hlo : b &&& 0xF < 16 := by
    have hlt : ∀ n : Nat, (n &&& 15) < 16 := by
      intro n
      have hsub : n &&& 15 ≤ 15 := Nat.and_le_right
      omega
    exact hlt b
  have hhi : b >>> 4 < 16 := by
    rw [Nat.shiftRight_eq_div_pow]
    omega
  refine ⟨hlo, hhi, ?_⟩
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_or, Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h : i < 4
  · have hf : (i ≥ 4) = False := by simp [Nat.not_le_of_gt h]
    have h15 : Nat.testBit 15 i = true := by
      match i with
      | 0 => decide
      | 1 => decide
      | 2 => decide
      | 3 => decide
    simp [hf, h15]
  · have hge : 4 ≤ i := Nat.le_of_not_lt h
    have h15 : Nat.testBit 15 i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 15 < 2 ^ 4) (Nat.pow_le_pow_right (by omega) hge))
    have hidx : 4 + (i - 4) = i := by omega
    simp [hge, h15, hidx]

/-- 32-dim group coverage across `head_dim = 128`:
    4 disjoint exhaustive groups of 32 elements cover every `e < 128`. -/
theorem q4_0_group_coverage_128 (g1 g2 e : Nat)
    (_hg1 : g1 < 4) (_hg2 : g2 < 4) (he : e < 128) :
    let groups := 4
    let group_elems := 32
    let head_dim := 128
    let owner := e / group_elems
    groups * group_elems = head_dim ∧
    owner < groups ∧
    owner * group_elems ≤ e ∧
    e < (owner + 1) * group_elems ∧
    (g1 ≠ g2 → ¬ (g1 * group_elems ≤ e ∧ e < (g1 + 1) * group_elems ∧
                  g2 * group_elems ≤ e ∧ e < (g2 + 1) * group_elems)) := by
  dsimp only
  omega

/-! ## 3. Residual+RMSNorm+Q8_1 Fusion / Launch-Reduction Invariants -/

/-- Launch count reduction per norm site (3 -> 1) and across `sites` norm sites. -/
theorem res_rmsnorm_q8_1_launch_reduction (sites : Nat) (hs : 1 ≤ sites) :
    let unfused := 3 * sites
    let fused := 1 * sites
    unfused = 3 * fused ∧
    fused < unfused ∧
    unfused - fused = 2 * sites := by
  dsimp only
  omega

/-- Memory traffic savings per fused `Residual+RMSNorm+Q8_1` site:
    eliminating the intermediate residual read and normalized activation round-trip
    saves `3 * n * elem_bytes` bytes (with residual writeback) or `4 * n * elem_bytes`
    bytes (when residual is consumed in-place without writeback). -/
theorem res_rmsnorm_q8_1_memory_traffic_savings
    (n elem_bytes q_bytes : Nat) (hn : 0 < n) (hb : 0 < elem_bytes) :
    let unfused := 7 * n * elem_bytes + q_bytes
    let fused_keep_res := 4 * n * elem_bytes + q_bytes
    let fused_drop_res := 3 * n * elem_bytes + q_bytes
    fused_keep_res < unfused ∧
    unfused - fused_keep_res = 3 * n * elem_bytes ∧
    fused_drop_res < fused_keep_res ∧
    unfused - fused_drop_res = 4 * n * elem_bytes := by
  dsimp only
  have hpos : 0 < n * elem_bytes := Nat.mul_pos hn hb
  have h7 : 7 * n * elem_bytes = 7 * (n * elem_bytes) := Nat.mul_assoc 7 n elem_bytes
  have h4 : 4 * n * elem_bytes = 4 * (n * elem_bytes) := Nat.mul_assoc 4 n elem_bytes
  have h3 : 3 * n * elem_bytes = 3 * (n * elem_bytes) := Nat.mul_assoc 3 n elem_bytes
  rw [h7, h4, h3]
  omega

end StrataSpeedQualityS11P45
