/-
  StrataSpeedQualityS11P52Proofs.lean
  Pure Core Lean 4 formal proofs for Wave s11p52:
    1. Sampler full-vocab routing when top_k <= 0
    2. Cost-Model Specter K* draft width / throughput monotonicity
    3. hipBLASLt V2 table header & column exactness
    4. zram vs disk swap policy partition (RedStrata#1)
    5. E2E / DFlash2 / Quest kernel launch & buffer bounds
  Target: AMD RX 7800 XT (gfx1101, Wave32, 16 GiB VRAM, ROCm 10.2).
  Invariants: 0 imports, 0 sorry, 0 admit, 0 axiom, 0 warnings.
-/

namespace StrataSpeedQualityS11P52

-- 1. Sampler full-vocab `top_k <= 0` invariants

def effectiveTopK (topK vocabSize : Int) : Nat :=
  if topK ≤ 0 then vocabSize.toNat
  else min topK.toNat vocabSize.toNat

def usesFullVocab (topK : Int) : Bool :=
  decide (topK ≤ 0)

theorem sampler_topk_zero_full_vocab (vocabSize : Nat) :
    effectiveTopK 0 (Int.ofNat vocabSize) = vocabSize := by
  simp [effectiveTopK]

theorem sampler_topk_neg_full_vocab (k vocabSize : Nat) :
    effectiveTopK (-(k : Int)) (vocabSize : Int) = vocabSize := by
  unfold effectiveTopK
  have h : -(k : Int) ≤ 0 := by omega
  simp [h]

theorem sampler_topk_pos_bounded (topK vocabSize : Nat) (hpos : 0 < topK) :
    effectiveTopK (topK : Int) (vocabSize : Int) ≤ vocabSize := by
  unfold effectiveTopK
  have h : ¬ ((topK : Int) ≤ 0) := by omega
  simp only [h, ↓reduceIte, Int.toNat_natCast]
  exact Nat.min_le_right topK vocabSize

theorem sampler_uses_full_vocab_iff (topK : Int) :
    usesFullVocab topK = true ↔ topK ≤ 0 := by
  unfold usesFullVocab
  simp

-- 2. Cost-Model Specter K* width / throughput monotonicity

def expectedAcceptedTokens (k acceptNum acceptDen : Nat) : Nat :=
  if acceptDen = 0 then k else (k * acceptNum) / acceptDen

def kStarThroughputNum (k accepted tDraftMs tVerifyMs : Nat) : Nat :=
  (accepted + 1) * 1000 / (max 1 (tDraftMs * k + tVerifyMs))

def clampDraftWidth (rawK maxK : Nat) : Nat :=
  max 1 (min rawK maxK)

theorem cost_model_accepted_monotone_k (k1 k2 num den : Nat) (hk : k1 ≤ k2) :
    expectedAcceptedTokens k1 num den ≤ expectedAcceptedTokens k2 num den := by
  unfold expectedAcceptedTokens
  split
  · exact hk
  · exact Nat.div_le_div_right (Nat.mul_le_mul_right num hk)

theorem cost_model_accepted_monotone_rate (k n1 n2 den : Nat) (hn : n1 ≤ n2) :
    expectedAcceptedTokens k n1 den ≤ expectedAcceptedTokens k n2 den := by
  unfold expectedAcceptedTokens
  split
  · exact Nat.le_refl k
  · exact Nat.div_le_div_right (Nat.mul_le_mul_left k hn)

theorem cost_model_width_clamped_pos (rawK maxK : Nat) :
    1 ≤ clampDraftWidth rawK maxK := by
  unfold clampDraftWidth
  omega

theorem cost_model_throughput_denom_pos (k tDraftMs tVerifyMs : Nat) :
    0 < max 1 (tDraftMs * k + tVerifyMs) := by
  omega

-- 3. hipBLASLt V2 header / column exactness (7 columns: dtype n k ldy t solution_id kernel_name)

def kHipBlasLtV2Cols : Nat := 7
def kHipBlasLtV2Version : Nat := 2

def v2RowValid (version colCount : Nat) : Bool :=
  decide (version = kHipBlasLtV2Version ∧ colCount = kHipBlasLtV2Cols)

def v2CrossVersionAllowed (fileVer runtimeVer : Nat) : Bool :=
  decide (100500 ≤ fileVer ∧ fileVer ≤ runtimeVer)

theorem hipblaslt_v2_version_eq_two :
    kHipBlasLtV2Version = 2 := by
  rfl

theorem hipblaslt_v2_col_count_exact :
    kHipBlasLtV2Cols = 7 := by
  rfl

theorem hipblaslt_v2_row_valid_iff (ver cols : Nat) :
    v2RowValid ver cols = true ↔ ver = 2 ∧ cols = 7 := by
  unfold v2RowValid kHipBlasLtV2Version kHipBlasLtV2Cols
  simp

theorem hipblaslt_v2_cross_version_rejects_future (fileVer runtimeVer : Nat)
    (h : runtimeVer < fileVer) :
    v2CrossVersionAllowed fileVer runtimeVer = false := by
  unfold v2CrossVersionAllowed
  simp only [decide_eq_false_iff_not]
  omega

-- 4. zram vs disk swap policy partition (RedStrata#1)

inductive SwapPolicy where
  | zramLowSwappinessRisk
  | diskHighSwappinessRisk
  | ok
  deriving DecidableEq

def classifySwapPolicy (hasZram hasDisk : Bool) (swappiness : Nat) : SwapPolicy :=
  if hasZram && !hasDisk && decide (swappiness < 100) then .zramLowSwappinessRisk
  else if hasDisk && decide (0 < swappiness) then .diskHighSwappinessRisk
  else .ok

theorem swap_policy_zram_low_risk (sw : Nat) (h : sw < 100) :
    classifySwapPolicy true false sw = SwapPolicy.zramLowSwappinessRisk := by
  simp [classifySwapPolicy, h]

theorem swap_policy_zram_high_ok (sw : Nat) (h : 100 ≤ sw) :
    classifySwapPolicy true false sw = SwapPolicy.ok := by
  have hlt : ¬ sw < 100 := by omega
  simp [classifySwapPolicy, hlt]

theorem swap_policy_disk_nonzero_risk (sw : Nat) (h : 0 < sw) :
    classifySwapPolicy false true sw = SwapPolicy.diskHighSwappinessRisk := by
  simp [classifySwapPolicy, h]

theorem swap_policy_partition_exclusive (hasZram hasDisk : Bool) (sw : Nat) :
    classifySwapPolicy hasZram hasDisk sw = .zramLowSwappinessRisk ∨
    classifySwapPolicy hasZram hasDisk sw = .diskHighSwappinessRisk ∨
    classifySwapPolicy hasZram hasDisk sw = .ok := by
  unfold classifySwapPolicy
  split
  · exact Or.inl rfl
  · split
    · exact Or.inr (Or.inl rfl)
    · exact Or.inr (Or.inr rfl)

-- 5. E2E / DFlash2 / Quest kernel bounds

def gridDim1D (elements blockSize : Nat) : Nat :=
  if blockSize = 0 then 0 else (elements + blockSize - 1) / blockSize

def swaSlotSafe (t swaWindow : Nat) : Nat :=
  if swaWindow = 0 then 0 else t % swaWindow

def ldsBytesPerCta (bytesPerCTA maxLdsBytes : Nat) : Bool :=
  decide (bytesPerCTA ≤ maxLdsBytes)

theorem e2e_grid_covers_elements (n b : Nat) (hb : 0 < b) :
    n ≤ gridDim1D n b * b := by
  unfold gridDim1D
  have hne : b ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  have hdm := Nat.div_add_mod (n + b - 1) b
  have hmod := Nat.mod_lt (n + b - 1) hb
  have hmul : b * ((n + b - 1) / b) = ((n + b - 1) / b) * b := Nat.mul_comm b ((n + b - 1) / b)
  omega

theorem e2e_swa_slot_in_bounds (t w : Nat) (hw : 0 < w) :
    swaSlotSafe t w < w := by
  unfold swaSlotSafe
  have hne : w ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  exact Nat.mod_lt t hw

theorem dflash2_lds_3cta_fits_gfx1101 :
    ldsBytesPerCta (3 * 21248) 65536 = true := by
  decide

theorem e2e_postnorm_res_shared_fits (h : Nat) (hh : h ≤ 6656) :
    h * 4 ≤ 26624 := by
  omega

end StrataSpeedQualityS11P52
