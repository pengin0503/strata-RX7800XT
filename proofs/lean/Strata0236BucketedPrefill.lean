-- Strata0236BucketedPrefill.lean
-- Pure Lean 4 core formal proofs for Track 3:
--   1. bucket_covers_m_and_mult16: for 1 <= m <= 128, selected bucket B satisfies m <= B and B % 16 = 0
--   2. bucket_waste_bounded: wasted padding B - m < 32 across all buckets (1 <= m <= 128)
--   3. density_slots_clamped: per-layer allocation never exceeds max_experts_per_layer

namespace Strata0236

/-- Mirrors `strata::hip_gfx1101::select_prefill_token_bucket` returning integer bucket capacity. -/
def selectBucket (m : Nat) : Nat :=
  if m ≤ 16 then 16
  else if m ≤ 32 then 32
  else if m ≤ 64 then 64
  else if m ≤ 96 then 96
  else 128

/-- For any `1 ≤ m ≤ 128`, the selected WMMA token bucket covers `m` and is a multiple of 16. -/
theorem bucket_covers_m_and_mult16 (m : Nat) (_h1 : 1 ≤ m) (h2 : m ≤ 128) :
    m ≤ selectBucket m ∧ selectBucket m % 16 = 0 := by
  unfold selectBucket
  split
  · constructor <;> omega
  · split
    · constructor <;> omega
    · split
      · constructor <;> omega
      · split
        · constructor <;> omega
        · constructor <;> omega

/-- For any `1 ≤ m ≤ 128`, wasted token padding `B - m` is strictly less than 32. -/
theorem bucket_waste_bounded (m : Nat) (h1 : 1 ≤ m) (h2 : m ≤ 128) :
    selectBucket m - m < 32 := by
  unfold selectBucket
  split
  · omega
  · split
    · omega
    · split
      · omega
      · split
        · omega
        · omega

/-- Single-layer clamped allocation update used in iterative water-filling & Hamilton rounding. -/
def clampAlloc (current add cap : Nat) : Nat :=
  if current + add ≤ cap then current + add else cap

/-- Per-layer allocation never exceeds `max_experts_per_layer`. -/
theorem density_slots_clamped (current add max_experts_per_layer : Nat) :
    clampAlloc current add max_experts_per_layer ≤ max_experts_per_layer := by
  unfold clampAlloc
  split
  · assumption
  · exact Nat.le_refl max_experts_per_layer

end Strata0236
