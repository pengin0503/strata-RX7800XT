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

-- 9. RotG4:k5v4 Cooperative Multi-Q / Multi-Row / Split-K Decode Invariants
-- Guarantees exact KV-head grouping, 0-bank-conflict 8 KiB LDS layout, and Split-K partitioning.
theorem rotg4_qgrp4_same_kvh {bx q : Nat} (hbx : bx < 8) (hq : q < 4) :
    (bx * 4 + q) / 16 = bx / 4 ∧ bx * 4 + q < 32 := by
  omega

theorem rotg4_qgrp4_bijection {qh : Nat} (hqh : qh < 32) :
    (qh / 4) * 4 + qh % 4 = qh ∧ qh / 4 < 8 ∧ qh % 4 < 4 := by
  omega

theorem rotg4_coop_lds_fits_32kib :
    16 * 4 * 32 * 4 = 8192 ∧ (8 * 4 * 32 * 4) * 2 = 8192 ∧ 8192 ≤ 32768 := by
  decide

theorem rotg4_coop_wave_token_partition_4w8 {w j : Nat} (hw : w < 4) (hj : j < 2) :
    w * 2 + j < 8 := by
  omega

theorem rotg4_coop_wave_token_inv_4w8 {t : Nat} (ht : t < 8) :
    (t / 2) * 2 + t % 2 = t ∧ t / 2 < 4 ∧ t % 2 < 2 := by
  omega

theorem rotg4_coop_wave_token_partition_4w {w j : Nat} (hw : w < 4) (hj : j < 4) :
    w * 4 + j < 16 := by
  omega

theorem rotg4_coop_wave_token_inv_4w {t : Nat} (ht : t < 16) :
    (t / 4) * 4 + t % 4 = t ∧ t / 4 < 4 ∧ t % 4 < 4 := by
  omega

theorem rotg4_coop_wave_token_partition_8w {w j : Nat} (hw : w < 8) (hj : j < 2) :
    w * 2 + j < 16 := by
  omega

theorem rotg4_coop_wave_token_inv_8w {t : Nat} (ht : t < 16) :
    (t / 2) * 2 + t % 2 = t ∧ t / 2 < 8 ∧ t % 2 < 2 := by
  omega

theorem rotg4_coop_lds_zero_bank_conflict (t e lane : Nat) (hlane : lane < 32) :
    ((t * 4 + e) * 32 + lane) % 32 = lane := by
  omega

theorem rotg4_row_tile_cover {R rblk row : Nat} (hrblk : 0 < rblk) (hrow : row < R) :
    row / rblk < (R + rblk - 1) / rblk ∧
    (row / rblk) * rblk + row % rblk = row ∧
    row % rblk < rblk := by
  have hlt_mod : row % rblk < rblk := Nat.mod_lt row hrblk
  have hdiv_mod : (row / rblk) * rblk + row % rblk = row := by
    rw [Nat.mul_comm (row / rblk) rblk]
    exact Nat.div_add_mod row rblk
  have hmul_le : (row / rblk + 1) * rblk ≤ R + rblk - 1 := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have hdiv_lt : row / rblk < (R + rblk - 1) / rblk := by
    have h1 : (row / rblk + 1) * rblk / rblk ≤ (R + rblk - 1) / rblk :=
      Nat.div_le_div_right hmul_le
    rw [Nat.mul_div_cancel (row / rblk + 1) hrblk] at h1
    omega
  exact ⟨hdiv_lt, hdiv_mod, hlt_mod⟩

def splitBeg (B S s : Nat) : Nat := (s * B) / S
def splitEnd (B S s : Nat) : Nat := ((s + 1) * B) / S

theorem rotg4_splitk_partition_bounds {B S s : Nat} (hS : 0 < S) (hs : s < S) :
    splitBeg B S s ≤ splitEnd B S s ∧
    splitEnd B S s ≤ B ∧
    splitBeg B S 0 = 0 ∧
    splitEnd B S (S - 1) = B ∧
    splitEnd B S s = splitBeg B S (s + 1) := by
  unfold splitBeg splitEnd
  have h1 : s * B ≤ (s + 1) * B := Nat.mul_le_mul_right B (Nat.le_succ s)
  have h2 : (s + 1) * B ≤ S * B := Nat.mul_le_mul_right B hs
  have hle1 : (s * B) / S ≤ ((s + 1) * B) / S := Nat.div_le_div_right h1
  have hle2 : ((s + 1) * B) / S ≤ (S * B) / S := Nat.div_le_div_right h2
  have hSB : (S * B) / S = B := Nat.mul_div_cancel_left B hS
  have hS1 : S - 1 + 1 = S := Nat.sub_add_cancel hS
  refine ⟨hle1, ?_, ?_, ?_, rfl⟩
  · omega
  · simp
  · rw [hS1, hSB]

def rotg4SplitCount (rows : Nat) : Nat :=
  if rows = 1 then 32 else if rows ≤ 16 then 16 else if rows ≤ 64 then 4 else 0

theorem rotg4_splitk_scratch_bound (rows : Nat) (hpos : 0 < rows) (hmax : rows ≤ 64) :
    rows * 32 * rotg4SplitCount rows ≤ 8192 ∧ rotg4SplitCount rows > 0 := by
  unfold rotg4SplitCount
  by_cases h1 : rows = 1
  · simp [h1]
  · by_cases h16 : rows ≤ 16
    · simp [h1, h16]; omega
    · simp [h1, h16, hmax]; omega

-- 10. 65/35 Vocabulary-Parallel 202K Q6_K LM-Head Split Invariants (Pillar 2C)
-- Guarantees exact disjoint partition, tile alignment (AMD 128, NV 32, DF2 16),
-- VRAM reclamation (>368 MiB), and exact associativity/tie-break of argmax merge (KL = 0).
def lmVTotal : Nat := 202048
def lmVAmd   : Nat := 131328
def lmVNv    : Nat := 70720

theorem vocab_split_exact_partition :
    lmVAmd + lmVNv = lmVTotal ∧
    lmVAmd % 128 = 0 ∧
    lmVNv % 32 = 0 ∧
    lmVAmd % 16 = 0 := by
  decide

theorem vocab_split_7030_partition :
    141440 + 60608 = lmVTotal ∧
    141440 % 128 = 0 ∧
    60608 % 32 = 0 ∧
    141440 % 16 = 0 := by
  decide

theorem vocab_split_disjoint_cover {id : Nat} (hid : id < lmVTotal) :
    (id < lmVAmd ∧ ¬(lmVAmd ≤ id)) ∨
    (lmVAmd ≤ id ∧ id - lmVAmd < lmVNv ∧ lmVAmd + (id - lmVAmd) = id) := by
  unfold lmVTotal lmVAmd lmVNv at *
  omega

theorem vocab_split_vram_reclaim :
    lmVNv * 5460 = 386131200 ∧ 386131200 ≥ 368 * 1024 * 1024 := by
  decide

-- Lexicographic argmax pair (value desc, index asc) modelled over Int x Nat
def argmaxBetter (a b : Int × Nat) : Bool :=
  decide (a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2))

def argmaxMerge (a b : Int × Nat) : Int × Nat :=
  if argmaxBetter a b then a else b

theorem argmax_merge_comm {a b : Int × Nat} (hne : a.2 ≠ b.2) :
    argmaxMerge a b = argmaxMerge b a := by
  unfold argmaxMerge argmaxBetter
  by_cases h1 : a.1 > b.1
  · have h2 : ¬(b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 < a.2)) := by omega
    simp [h1, h2]
  · by_cases h2 : b.1 > a.1
    · have h3 : ¬(a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)) := by omega
      simp [h2, h3]
    · have heq : a.1 = b.1 := by omega
      by_cases hlt : a.2 < b.2
      · have hgt : ¬(b.2 < a.2) := by omega
        simp [heq, hlt, hgt]
      · have hgt : b.2 < a.2 := by omega
        simp [heq, hlt, hgt]

theorem argmax_merge_assoc (a b c : Int × Nat) :
    argmaxMerge (argmaxMerge a b) c = argmaxMerge a (argmaxMerge b c) := by
  unfold argmaxMerge argmaxBetter
  by_cases hab : a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2) <;>
  by_cases hbc : b.1 > c.1 ∨ (b.1 = c.1 ∧ b.2 < c.2) <;>
  by_cases hac : a.1 > c.1 ∨ (a.1 = c.1 ∧ a.2 < c.2) <;>
  simp [hab, hbc, hac] <;> omega

-- 11. RTX 3060 12 GB VRAM Resident / Tiered Qwen4 PLE Engine Invariants (Stage 1)
-- Proves 100% IQ4_NL residency inside RTX 3060 free VRAM with >= 512 MiB headroom,
-- exact disjoint VRAM/Host/Zero-fill tiering, 16-bit/32-bit block scale alignment,
-- Q8_0 host RAM relief (<= 10 GiB vs 20.27 GiB), and chunked gather coverage.
def qwen4PleRows   : Nat := 160003086
def rtx3060FreeMiB : Nat := 12157

theorem cuda_ple_iq4nl_fits_rtx3060 :
    qwen4PleRows * 72 = 11520222192 ∧
    qwen4PleRows * 72 + 1024 * 1024 * 1024 ≤ rtx3060FreeMiB * 1024 * 1024 := by
  decide

theorem cuda_ple_row_byte_alignment :
    72 % 2 = 0 ∧ 90 % 2 = 0 ∧
    96 % 4 = 0 ∧ 120 % 4 = 0 ∧
    136 % 2 = 0 ∧ 170 % 2 = 0 ∧
    88 % 2 = 0 ∧ 110 % 2 = 0 := by
  decide

theorem cuda_ple_tiered_partition_exact {total vram r : Nat} (hle : vram ≤ total) :
    (r < vram ∧ r < total) ∨
    (vram ≤ r ∧ r < total ∧ r - vram < total - vram ∧ vram + (r - vram) = r) ∨
    (total ≤ r) := by
  omega

theorem cuda_ple_q8_tiered_ram_relief :
    let vramBudget := 11264 * 1024 * 1024
    let vramRows := vramBudget / 136
    let hostRows := qwen4PleRows - vramRows
    vramRows ≤ qwen4PleRows ∧
    hostRows * 136 ≤ 10240 * 1024 * 1024 ∧
    vramRows * 136 ≤ vramBudget := by
  decide

theorem cuda_ple_chunk_cover {n chunk off : Nat} (hchunk : 0 < chunk) (hoff : off < n) :
    let cnt := min chunk (n - off)
    0 < cnt ∧ off + cnt ≤ n ∧ cnt ≤ chunk := by
  dsimp only
  omega

-- 12. RTX 3060 Resident DFlash2 Q8 + RX 7800 XT 10,240/10,240 All-Resident Invariants (Stage 2A)
-- Proves DFlash2 Q8 (pack + 95K Q6_K head + ring/workspaces ~720 MiB) fits inside the
-- 2,048 MiB RTX 3060 reserve (leaving >= 1,280 MiB for future 248K LM-Head 65/35 split),
-- Q6_K sm_86 draft head SMEM (7 * 64 * 36 B = 16,128 B) fits <= 48 KiB sm_86 SMEM,
-- and reclaiming DFlash2 from RX 7800 XT guarantees 10,240/10,240 expert residency with >1 GiB free.
theorem cuda_df2_fits_rtx3060_reserve :
    let reserveMiB := 2048
    let packMiB    := 515
    let head95kMiB := 154
    let ringWsMiB  := 55
    let totalDf2   := packMiB + head95kMiB + ringWsMiB
    totalDf2 ≤ reserveMiB ∧ reserveMiB - totalDf2 ≥ 1280 := by
  decide

theorem cuda_df2_q6k_head_smem_fit :
    let maxDrafts := 7
    let q8BlocksPerRow := 2048 / 32
    let q8BlockBytes := 36
    maxDrafts * q8BlocksPerRow * q8BlockBytes = 16128 ∧
    maxDrafts * q8BlocksPerRow * q8BlockBytes ≤ 49152 := by
  decide

theorem cuda_df2_q6k_planar_alignment (nb : Nat) :
    let oQh := ((nb * 128 + 255) / 256) * 256
    let oSc := ((oQh + nb * 64 + 255) / 256) * 256
    let oD  := ((oSc + nb * 16 + 255) / 256) * 256
    oQh % 256 = 0 ∧ oSc % 256 = 0 ∧ oD % 256 = 0 ∧
    nb * 128 ≤ oQh ∧ oQh + nb * 64 ≤ oSc ∧ oSc + nb * 16 ≤ oD := by
  dsimp only
  omega

theorem cuda_df2_offload_rx7800xt_all_resident :
    let rx7800xtBudgetMiB := 15872
    let trunkAndKvMiB     := 3180
    let experts10240MiB   := 11548
    trunkAndKvMiB + experts10240MiB + 1024 ≤ rx7800xtBudgetMiB := by
  decide

-- 13. RTX 3060 2-Bit Screened Draft Head & Decoupled Low-VGPR MoE N64/N16 Invariants (Stage 2B)
theorem cuda_df2_hs2_vram_fits_reserve :
    let reserveMiB := 2048
    let packMiB    := 515
    let head95kMiB := 154
    let hs2MiB     := 55
    let ringWsMiB  := 55
    let totalDf2   := packMiB + head95kMiB + hs2MiB + ringWsMiB
    totalDf2 ≤ reserveMiB ∧ reserveMiB - totalDf2 ≥ 1269 := by
  decide

theorem cuda_df2_hs2_smem_fit :
    let maxDrafts := 7
    let wordsPerLane := 16
    let lanes := 32
    let smemBytes := maxDrafts * wordsPerLane * lanes * 4
    smemBytes = 14336 ∧ smemBytes * 2 ≤ 49152 := by
  decide

theorem cuda_df2_hs2_bucket_preserves_argmax {n_cand idx : Nat} (h : idx < n_cand) :
    let b := idx % 256
    b < 256 ∧ b + 256 * (idx / 256) = idx ∧ b + 256 * (idx / 256) < n_cand := by
  dsimp only
  omega

theorem gu_n64_down_n16_decoupled_cover :
    let nEmbd := 2048
    let nFf   := 512
    let blk   := 32
    let sub16 := 16
    nEmbd / blk = 64 ∧ nFf / blk = 16 ∧
    sub16 * 4 = 64 ∧ sub16 * 1 = 16 ∧
    64 / 8 = 8 ∧ 16 / 8 = 2 := by
  decide

end StrataCitriPorts
