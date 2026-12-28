-- Formal invariants for Citri-inspired RX 7800 XT (gfx1101) ports.
-- Pure Lean 4 Core (0 external imports, 0 sorry, 0 axiom).

namespace StrataCitriPorts

-- 1. INT8 WMMA 64x64x128 LDS bounds (<= 32,768 B) and INT32 group-fold non-overflow
def int8LdsNormal : Nat := 9216 + 256 + 1024
def int8LdsSwiglu : Nat := int8LdsNormal + 2048
def gfx1101LdsCap : Nat := 32768

theorem int8_lds_normal_fits : int8LdsNormal ≤ gfx1101LdsCap := by decide
theorem int8_lds_swiglu_fits : int8LdsSwiglu ≤ gfx1101LdsCap := by decide

-- Max |sum_{k=0}^{255} q_k * c_k| for q, c in [-128, 127] is 256 * 128 * 128 = 4,194,304 < 2^31
theorem int8_group_fold_no_i32_overflow : 256 * 128 * 128 < 2147483648 := by decide

-- 2. Q4_K uniform 16-row strips (528 words/group = 132 B/256w) vs AoS (576 words/group = 144 B/256w)
def q4kStripGroupWords : Nat := 512 + 16
def q4kAosGroupWords : Nat := 576

theorem q4k_strips_strictly_smaller : q4kStripGroupWords < q4kAosGroupWords := by decide
theorem q4k_strips_bytes_per_row : q4kStripGroupWords * 4 = 16 * 132 := by decide

-- 3. Citri :compact tile sizes (exact 0 B overhead, 4 B aligned)
def compactTileBytes (nblk blkBytes : Nat) : Nat := nblk * blkBytes

theorem compact_q4k_16b_aligned : compactTileBytes 4 144 % 16 = 0 := by decide
theorem compact_q5k_16b_aligned : compactTileBytes 4 176 % 16 = 0 := by decide
theorem compact_q8_16b_aligned : compactTileBytes 32 34 % 16 = 0 := by decide
theorem compact_iq4xs_16b_aligned : compactTileBytes 4 136 % 16 = 0 := by decide
theorem compact_iq3s_4b_aligned : compactTileBytes 4 110 % 4 = 0 := by decide
theorem compact_q6k_4b_aligned : compactTileBytes 4 210 % 4 = 0 := by decide

-- 4. DFlash-2 PR #25 piecewise-linear verification cost monotonicity (Nat-scaled)
def swaClamp (pos window : Nat) : Nat := if pos < window then pos else window

def verifyCost (base full slide window pos : Nat) : Nat :=
  base + full * pos + slide * swaClamp pos window

theorem swaClamp_mono {p1 p2 w : Nat} (h : p1 ≤ p2) :
    swaClamp p1 w ≤ swaClamp p2 w := by
  unfold swaClamp
  split <;> split <;> omega

theorem verify_cost_mono {base full slide w p1 p2 : Nat} (h : p1 ≤ p2) :
    verifyCost base full slide w p1 ≤ verifyCost base full slide w p2 := by
  unfold verifyCost
  have h1 : full * p1 ≤ full * p2 := Nat.mul_le_mul_left full h
  have h2 : slide * swaClamp p1 w ≤ slide * swaClamp p2 w :=
    Nat.mul_le_mul_left slide (swaClamp_mono h)
  omega

-- 5. SWA 2-run ring position reconstruction modulo ring
def positionOf (slot last ring : Nat) : Nat :=
  let lr := last % ring
  let base := last - lr
  if slot ≤ lr then slot + base else slot + base - ring

theorem positionOf_le_last_when_in_first_run {slot last ring : Nat} (h : slot ≤ last % ring) :
    positionOf slot last ring ≤ last := by
  unfold positionOf
  simp [h]
  have hmod : last % ring ≤ last := Nat.mod_le last ring
  omega

-- 6. Async snapshot StagingOwner absorbing failure state
inductive StagingOwner where
  | idle
  | gpuWriting
  | hostCopying
  | failed
  deriving DecidableEq

def canTransition : StagingOwner → StagingOwner → Bool
  | .failed, .failed => true
  | .failed, _ => false
  | .idle, .gpuWriting => true
  | .idle, .failed => true
  | .gpuWriting, .hostCopying => true
  | .gpuWriting, .idle => true
  | .gpuWriting, .failed => true
  | .hostCopying, .idle => true
  | .hostCopying, .failed => true
  | _, _ => false

theorem staging_failed_is_absorbing (to : StagingOwner) :
    canTransition .failed to = true → to = .failed := by
  cases to <;> decide

theorem staging_no_concurrent_gpu_write_from_host_copy :
    canTransition .hostCopying .gpuWriting = false := by decide

-- 7. Infinity Cache (MALL) X-Group Swizzle Bijection (general for all X, R, G > 0)
-- Maps linear tile index t = x + X*y in [0, X*R) into column-banded groups of width G
-- so all R row-blocks reuse each G-wide column strip inside the 64 MiB RDNA3 MALL.
def mallSwizzleX (X R G t : Nat) : Nat :=
  let j := t / (G * R)
  let u := t % (G * R)
  let w := min G (X - j * G)
  j * G + u % w

def mallSwizzleY (X R G t : Nat) : Nat :=
  let j := t / (G * R)
  let u := t % (G * R)
  let w := min G (X - j * G)
  u / w

def mallUnswizzle (X R G x y : Nat) : Nat :=
  let j := x / G
  let w := min G (X - j * G)
  j * (G * R) + y * w + x % G

private theorem mall_jG_lt_X (X R G t : Nat) (ht : t < X * R) :
    (t / (G * R)) * G < X := by
  cases Nat.lt_or_ge ((t / (G * R)) * G) X with
  | inl hlt => exact hlt
  | inr hge =>
    have h1 : X * R ≤ (t / (G * R)) * G * R := Nat.mul_le_mul_right R hge
    have h2 : (t / (G * R)) * G * R = (G * R) * (t / (G * R)) := by
      rw [Nat.mul_assoc, Nat.mul_comm (t / (G * R)) (G * R)]
    have h3 : (G * R) * (t / (G * R)) ≤ t := Nat.mul_div_le t (G * R)
    omega

private theorem mall_w_pos (X R G t : Nat) (hG : 0 < G) (ht : t < X * R) :
    0 < min G (X - (t / (G * R)) * G) := by
  have hj := mall_jG_lt_X X R G t ht
  exact Nat.lt_min.mpr ⟨hG, Nat.sub_pos_of_lt hj⟩

private theorem mall_u_lt_wR (X R G t : Nat) (hR : 0 < R) (hG : 0 < G) (ht : t < X * R) :
    t % (G * R) < min G (X - (t / (G * R)) * G) * R := by
  have hGR : 0 < G * R := Nat.mul_pos hG hR
  have hmod : t % (G * R) < G * R := Nat.mod_lt t hGR
  have hdiv : t = (G * R) * (t / (G * R)) + t % (G * R) := (Nat.div_add_mod t (G * R)).symm
  have hmul : (G * R) * (t / (G * R)) = (t / (G * R)) * G * R := by
    rw [Nat.mul_comm (G * R), Nat.mul_assoc]
  by_cases hle : G ≤ X - (t / (G * R)) * G
  · rw [Nat.min_eq_left hle]
    exact hmod
  · have hlt : X - (t / (G * R)) * G ≤ G := Nat.le_of_not_le hle
    rw [Nat.min_eq_right hlt]
    rw [Nat.sub_mul]
    omega

private theorem mul_add_div_right_lt {q d r : Nat} (hd : 0 < d) (hr : r < d) :
    (q * d + r) / d = q := by
  rw [Nat.mul_comm q d, Nat.mul_add_div hd, Nat.div_eq_of_lt hr, Nat.add_zero]

private theorem mul_add_mod_right_lt {q d r : Nat} (hr : r < d) :
    (q * d + r) % d = r := by
  rw [Nat.mul_comm q d, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]

theorem mall_swizzle_bounds {X R G t : Nat} (hR : 0 < R) (hG : 0 < G) (ht : t < X * R) :
    mallSwizzleX X R G t < X ∧ mallSwizzleY X R G t < R := by
  unfold mallSwizzleX mallSwizzleY
  dsimp only
  have hw_pos : 0 < min G (X - (t / (G * R)) * G) := mall_w_pos X R G t hG ht
  have hu_lt : t % (G * R) < min G (X - (t / (G * R)) * G) * R := mall_u_lt_wR X R G t hR hG ht
  have hx : (t / (G * R)) * G + (t % (G * R)) % min G (X - (t / (G * R)) * G) < X := by
    have h1 : (t % (G * R)) % min G (X - (t / (G * R)) * G) < min G (X - (t / (G * R)) * G) :=
      Nat.mod_lt (t % (G * R)) hw_pos
    have h2 : min G (X - (t / (G * R)) * G) ≤ X - (t / (G * R)) * G := Nat.min_le_right _ _
    have hj : (t / (G * R)) * G < X := mall_jG_lt_X X R G t ht
    omega
  have hy : (t % (G * R)) / min G (X - (t / (G * R)) * G) < R := Nat.div_lt_of_lt_mul hu_lt
  exact ⟨hx, hy⟩

theorem mall_unswizzle_swizzle_id {X R G t : Nat} (hG : 0 < G) (ht : t < X * R) :
    mallUnswizzle X R G (mallSwizzleX X R G t) (mallSwizzleY X R G t) = t := by
  unfold mallUnswizzle mallSwizzleX mallSwizzleY
  dsimp only
  have hw_pos : 0 < min G (X - (t / (G * R)) * G) := mall_w_pos X R G t hG ht
  have hrm_lt_w : (t % (G * R)) % min G (X - (t / (G * R)) * G) < min G (X - (t / (G * R)) * G) :=
    Nat.mod_lt _ hw_pos
  have hrm_lt_G : (t % (G * R)) % min G (X - (t / (G * R)) * G) < G :=
    Nat.lt_of_lt_of_le hrm_lt_w (Nat.min_le_left G _)
  have hx_div := mul_add_div_right_lt (q := t / (G * R)) hG hrm_lt_G
  have hx_mod := mul_add_mod_right_lt (q := t / (G * R)) hrm_lt_G
  rw [hx_div, hx_mod]
  have hwm : (t % (G * R)) / min G (X - (t / (G * R)) * G) * min G (X - (t / (G * R)) * G) +
      (t % (G * R)) % min G (X - (t / (G * R)) * G) = t % (G * R) := by
    rw [Nat.mul_comm ((t % (G * R)) / _)]
    exact Nat.div_add_mod (t % (G * R)) _
  have htot : (t / (G * R)) * (G * R) + t % (G * R) = t := by
    rw [Nat.mul_comm (t / (G * R)) (G * R)]
    exact Nat.div_add_mod t (G * R)
  omega

theorem mall_swizzle_unswizzle_id {X R G x y : Nat}
    (hG : 0 < G) (hx : x < X) (hy : y < R) :
    mallSwizzleX X R G (mallUnswizzle X R G x y) = x ∧
    mallSwizzleY X R G (mallUnswizzle X R G x y) = y := by
  unfold mallSwizzleX mallSwizzleY mallUnswizzle
  dsimp only
  have hx_eq : (x / G) * G + x % G = x := by
    rw [Nat.mul_comm (x / G) G]
    exact Nat.div_add_mod x G
  have hr_lt_G : x % G < G := Nat.mod_lt x hG
  have hr_lt_rem : x % G < X - (x / G) * G := by omega
  have hr_lt_w : x % G < min G (X - (x / G) * G) := Nat.lt_min.mpr ⟨hr_lt_G, hr_lt_rem⟩
  have hw_pos : 0 < min G (X - (x / G) * G) := Nat.lt_of_le_of_lt (Nat.zero_le _) hr_lt_w
  have hw_le_G : min G (X - (x / G) * G) ≤ G := Nat.min_le_left G _
  have hrem_lt_GR : y * min G (X - (x / G) * G) + x % G < G * R := by
    have h1 : y * min G (X - (x / G) * G) + x % G < (y + 1) * min G (X - (x / G) * G) := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have h2 : (y + 1) * min G (X - (x / G) * G) ≤ R * min G (X - (x / G) * G) :=
      Nat.mul_le_mul_right _ hy
    have h3 : R * min G (X - (x / G) * G) ≤ R * G := Nat.mul_le_mul_left R hw_le_G
    rw [Nat.mul_comm G R]
    omega
  have hGR_pos : 0 < G * R := Nat.mul_pos hG (Nat.lt_of_le_of_lt (Nat.zero_le y) hy)
  have ht_div : ((x / G) * (G * R) + y * min G (X - (x / G) * G) + x % G) / (G * R) = x / G := by
    have hassoc : (x / G) * (G * R) + y * min G (X - (x / G) * G) + x % G =
        (G * R) * (x / G) + (y * min G (X - (x / G) * G) + x % G) := by
      rw [Nat.mul_comm (x / G) (G * R), Nat.add_assoc]
    rw [hassoc, Nat.mul_add_div hGR_pos, Nat.div_eq_of_lt hrem_lt_GR, Nat.add_zero]
  have ht_mod : ((x / G) * (G * R) + y * min G (X - (x / G) * G) + x % G) % (G * R) =
      y * min G (X - (x / G) * G) + x % G := by
    have hassoc : (x / G) * (G * R) + y * min G (X - (x / G) * G) + x % G =
        (G * R) * (x / G) + (y * min G (X - (x / G) * G) + x % G) := by
      rw [Nat.mul_comm (x / G) (G * R), Nat.add_assoc]
    rw [hassoc, Nat.mul_add_mod, Nat.mod_eq_of_lt hrem_lt_GR]
  rw [ht_div, ht_mod]
  have hy_mod : (y * min G (X - (x / G) * G) + x % G) % min G (X - (x / G) * G) = x % G := by
    rw [Nat.mul_comm y _, Nat.mul_add_mod, Nat.mod_eq_of_lt hr_lt_w]
  have hy_div : (y * min G (X - (x / G) * G) + x % G) / min G (X - (x / G) * G) = y := by
    rw [Nat.mul_comm y _, Nat.mul_add_div hw_pos, Nat.div_eq_of_lt hr_lt_w, Nat.add_zero]
  rw [hy_mod, hy_div]
  exact ⟨hx_eq, rfl⟩

-- 8. Spill-Aware Optional Head-Screen Admission Policy (2-GPU HeteroSplitPlan)
-- Admits the 502 MiB 3-bit LM-Head screen iff reserving it adds zero extra NV FFN blocks.
def admitHeadScreen (okNo okHs : Bool) (kNo kHs : Nat) : Bool :=
  okHs && (!okNo || decide (kHs ≤ kNo))

def chosenSplitBlocks (okNo okHs : Bool) (kNo kHs : Nat) : Nat :=
  if admitHeadScreen okNo okHs kNo kHs then kHs else kNo

theorem chosen_split_never_exceeds_no_hs (okHs : Bool) (kNo kHs : Nat) :
    chosenSplitBlocks true okHs kNo kHs ≤ kNo := by
  unfold chosenSplitBlocks admitHeadScreen
  cases okHs with
  | false => simp
  | true =>
    simp only [Bool.not_true, Bool.false_or, Bool.true_and]
    by_cases h : kHs ≤ kNo
    · simp [h]
    · simp [h]

theorem admit_hs_implies_zero_extra_ffn_spill (okHs : Bool) (kNo kHs : Nat)
    (h : admitHeadScreen true okHs kNo kHs = true) :
    kHs ≤ kNo := by
  unfold admitHeadScreen at h
  cases okHs with
  | false => simp at h
  | true =>
    simp only [Bool.not_true, Bool.false_or, Bool.true_and, decide_eq_true_eq] at h
    exact h

theorem admit_hs_preserves_free_win (kNo kHs : Nat) (h : kHs ≤ kNo) :
    admitHeadScreen true true kNo kHs = true := by
  unfold admitHeadScreen
  simp [h]

end StrataCitriPorts
