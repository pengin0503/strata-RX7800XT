/-!
# Glimmer Phase 8: FFN 78-Block Sparsity Bitmask Soundness & Tiled LM-Head Argmax Preservation

Pure Lean 4.37.1 core module (no Mathlib, zero `sorry`, zero custom `axiom`, zero warnings).

Constants verified against `glimmer_config.hpp`:
* `intermediateSize = 19968` (`kIntermediateSize`)
* `qkK              = 256`   (`kQadGroupSize`)
* `ffnNumBlocks     = 78`    (`19968 / 256`)
* `vocabSize        = 202048` (`kVocabSize`)
* `draftBlockSize   = 16`    (`DFlash2Config::kBlockSize`)
-/

namespace GlimmerPhase8

/-! ## Architecture Constants -/

def ffnIntermediate : Nat := 19968
def qkK : Nat := 256
def ffnNumBlocks : Nat := 78
def vocabSize : Nat := 202048
def fp32Bytes : Nat := 4
def draftBlockSize : Nat := 16

/-! ## Part 1: FFN 78-Block Sparsity Bitmask Soundness -/

theorem ffn_block_coverage : ffnNumBlocks * qkK = ffnIntermediate := by
  decide

theorem ffn_mask_capacity : 2 * 64 ≥ ffnNumBlocks := by
  decide

theorem ffn_mask_word_in_bounds (b : Nat) (hb : b < ffnNumBlocks) : b / 64 < 2 := by
  unfold ffnNumBlocks at hb
  omega

theorem ffn_mask_bit_in_bounds (b : Nat) : b % 64 < 64 := by
  omega

theorem ffn_mask_safe_indexing (b : Nat) (hb : b < ffnNumBlocks) :
    b / 64 < 2 ∧ b % 64 < 64 :=
  ⟨ffn_mask_word_in_bounds b hb, ffn_mask_bit_in_bounds b⟩

theorem ffn_mask_roundtrip (b : Nat) : (b / 64) * 64 + (b % 64) = b := by
  omega

theorem ffn_mask_injective (b₁ b₂ : Nat)
    (hword : b₁ / 64 = b₂ / 64) (hbit : b₁ % 64 = b₂ % 64) : b₁ = b₂ := by
  omega

/-- Sum of `f i` for `i ∈ [start, start + len)`. -/
def rangeSum (f : Nat → Int) (start : Nat) : Nat → Int
  | 0 => 0
  | len + 1 => f start + rangeSum f (start + 1) len

theorem rangeSum_add (f : Nat → Int) (start m n : Nat) :
    rangeSum f start (m + n) = rangeSum f start m + rangeSum f (start + m) n := by
  induction m generalizing start with
  | zero =>
    simp [rangeSum]
  | succ m ih =>
    have h1 : m + 1 + n = (m + n) + 1 := by omega
    rw [h1]
    simp only [rangeSum]
    rw [ih (start + 1)]
    have h2 : start + 1 + m = start + (m + 1) := by omega
    rw [h2]
    omega

theorem rangeSum_zero_of_all_zero (f : Nat → Int) (start len : Nat)
    (hzero : ∀ i, start ≤ i → i < start + len → f i = 0) :
    rangeSum f start len = 0 := by
  induction len generalizing start with
  | zero => rfl
  | succ len ih =>
    simp only [rangeSum]
    have hhead : f start = 0 := hzero start (by omega) (by omega)
    have htail : rangeSum f (start + 1) len = 0 :=
      ih (start + 1) (fun i hi1 hi2 => hzero i (by omega) (by omega))
    rw [hhead, htail]
    rfl

theorem rangeSum_congr (f g : Nat → Int) (start len : Nat)
    (heq : ∀ i, start ≤ i → i < start + len → f i = g i) :
    rangeSum f start len = rangeSum g start len := by
  induction len generalizing start with
  | zero => rfl
  | succ len ih =>
    simp only [rangeSum]
    rw [heq start (by omega) (by omega)]
    rw [ih (start + 1) (fun i hi1 hi2 => heq i (by omega) (by omega))]

/-- Dot product restricted to super-block `b` of width `qkK = 256`. -/
def blockDot (w x : Nat → Int) (b : Nat) : Int :=
  rangeSum (fun i => w i * x i) (b * qkK) qkK

/-- Full dot product summed over blocks `[0, numBlocks)`. -/
def totalDot (w x : Nat → Int) (numBlocks : Nat) : Int :=
  rangeSum (fun b => blockDot w x b) 0 numBlocks

/-- Sparse dot product skipping blocks where `active b = false`. -/
def filteredDot (w x : Nat → Int) (active : Nat → Bool) (numBlocks : Nat) : Int :=
  rangeSum (fun b => if active b then blockDot w x b else 0) 0 numBlocks

/-- Flat elementwise dot product equals the sum of per-block dot products. -/
theorem flatDot_eq_blockSum (w x : Nat → Int) (start numBlocks : Nat) :
    rangeSum (fun i => w i * x i) (start * qkK) (numBlocks * qkK) =
      rangeSum (fun b => blockDot w x b) start numBlocks := by
  induction numBlocks generalizing start with
  | zero =>
    simp [rangeSum]
  | succ numBlocks ih =>
    have hsplit : (numBlocks + 1) * qkK = qkK + numBlocks * qkK := by
      simp [Nat.succ_mul, Nat.add_comm]
    rw [hsplit, rangeSum_add]
    have hnext : start * qkK + qkK = (start + 1) * qkK := by
      simp [Nat.succ_mul]
    rw [hnext, ih (start + 1)]
    simp [rangeSum, blockDot]

theorem flatDot_eq_totalDot_ffn (w x : Nat → Int) :
    rangeSum (fun i => w i * x i) 0 ffnIntermediate = totalDot w x ffnNumBlocks := by
  have h := flatDot_eq_blockSum w x 0 ffnNumBlocks
  simpa [totalDot, ffn_block_coverage] using h

/-- If every activation in block `b` is zero, then `blockDot w x b = 0`. -/
theorem blockDot_zero_of_block_zero (w x : Nat → Int) (b : Nat)
    (hx : ∀ i, b * qkK ≤ i → i < (b + 1) * qkK → x i = 0) :
    blockDot w x b = 0 := by
  apply rangeSum_zero_of_all_zero
  intro i hi1 hi2
  have hupper : i < (b + 1) * qkK := by
    have : (b + 1) * qkK = b * qkK + qkK := by simp [Nat.succ_mul]
    omega
  rw [hx i hi1 hupper]
  simp

/-- Zero-block skip equivalence: skipping inactive blocks that are identically zero
    yields the exact same dot product as the dense computation. -/
theorem totalDot_eq_filteredDot (w x : Nat → Int) (active : Nat → Bool) (numBlocks : Nat)
    (hskip : ∀ b, b < numBlocks → active b = false →
      ∀ i, b * qkK ≤ i → i < (b + 1) * qkK → x i = 0) :
    totalDot w x numBlocks = filteredDot w x active numBlocks := by
  unfold totalDot filteredDot
  apply rangeSum_congr
  intro b _hb1 hb2
  have hb : b < numBlocks := by omega
  cases hact : active b with
  | true =>
    simp
  | false =>
    simp [blockDot_zero_of_block_zero w x b (hskip b hb hact)]

/-- FFN 78-block specialization connecting the flat `19968`-element dot product
    to the bitmask-filtered block dot product. -/
theorem ffn_zero_block_skip_equivalence (w x : Nat → Int) (active : Nat → Bool)
    (hskip : ∀ b, b < ffnNumBlocks → active b = false →
      ∀ i, b * qkK ≤ i → i < (b + 1) * qkK → x i = 0) :
    rangeSum (fun i => w i * x i) 0 ffnIntermediate =
      filteredDot w x active ffnNumBlocks := by
  rw [flatDot_eq_totalDot_ffn, totalDot_eq_filteredDot w x active ffnNumBlocks hskip]

/-! ## Part 2: Tiled LM-Head Top-K Global Argmax Preservation -/

def numTiles (T : Nat) : Nat := (vocabSize + T - 1) / T

theorem logits_buffer_bytes : vocabSize * fp32Bytes = 808192 := by
  decide

theorem dflash_block_logits_bytes : draftBlockSize * vocabSize * fp32Bytes = 12931072 := by
  decide

theorem numTiles_pos (T : Nat) (hT : T > 0) : numTiles T > 0 := by
  unfold numTiles vocabSize
  have h1 : 202048 + T - 1 ≥ T := by omega
  exact Nat.div_pos h1 hT

theorem tile_coverage (T : Nat) (hT : T > 0) : numTiles T * T ≥ vocabSize := by
  unfold numTiles
  have hmod := Nat.div_add_mod (vocabSize + T - 1) T
  have hrem : (vocabSize + T - 1) % T < T := Nat.mod_lt _ hT
  have hmul : T * ((vocabSize + T - 1) / T) = ((vocabSize + T - 1) / T) * T := Nat.mul_comm _ _
  omega

/-- Every token `v < 202048` belongs to a unique tile `t < numTiles T`
    with tile interval `[t * T, (t + 1) * T)`. -/
theorem vocab_token_unique_tile (T v : Nat) (hT : T > 0) (hv : v < vocabSize) :
    ∃ t, t < numTiles T ∧ (t * T ≤ v ∧ v < (t + 1) * T) ∧
      (∀ t', (t' * T ≤ v ∧ v < (t' + 1) * T) → t' = t) := by
  refine ⟨v / T, ?_, ?_, ?_⟩
  · have hcov : v < numTiles T * T := Nat.lt_of_lt_of_le hv (tile_coverage T hT)
    exact (Nat.div_lt_iff_lt_mul hT).mpr hcov
  · constructor
    · exact Nat.div_mul_le_self v T
    · have hmod := Nat.div_add_mod v T
      have hrem : v % T < T := Nat.mod_lt v hT
      have h1 : (v / T + 1) * T = T * (v / T) + T := by
        rw [Nat.succ_mul, Nat.mul_comm]
      omega
  · intro t' ⟨hlo, hhi⟩
    have hge : t' ≤ v / T := (Nat.le_div_iff_mul_le hT).mpr hlo
    have hlt : v / T < t' + 1 := (Nat.div_lt_iff_lt_mul hT).mpr hhi
    omega

theorem vocab_tile_local_offset (T v : Nat) (hT : T > 0) :
    v % T < T ∧ (v / T) * T + v % T = v := by
  constructor
  · exact Nat.mod_lt v hT
  · have h := Nat.div_add_mod v T
    rw [Nat.mul_comm] at h
    exact h

/-- Associative maximum operation on `Option Int` (with `none` as identity). -/
def maxOpt : Option Int → Option Int → Option Int
  | none, b => b
  | a, none => a
  | some x, some y => some (if x ≥ y then x else y)

theorem maxOpt_none_left (b : Option Int) : maxOpt none b = b := rfl

theorem maxOpt_none_right (a : Option Int) : maxOpt a none = a := by
  cases a <;> rfl

theorem maxOpt_comm (a b : Option Int) : maxOpt a b = maxOpt b a := by
  cases a with
  | none =>
    simp [maxOpt_none_left, maxOpt_none_right]
  | some x =>
    cases b with
    | none =>
      simp [maxOpt_none_left, maxOpt_none_right]
    | some y =>
      simp only [maxOpt]
      by_cases h1 : x ≥ y
      · by_cases h2 : y ≥ x
        · have : x = y := by omega
          simp [this]
        · simp [h1, h2]
      · have h2 : y ≥ x := by omega
        simp [h1, h2]

theorem maxOpt_assoc (a b c : Option Int) :
    maxOpt (maxOpt a b) c = maxOpt a (maxOpt b c) := by
  cases a with
  | none => simp [maxOpt_none_left]
  | some x =>
    cases b with
    | none => simp [maxOpt_none_left, maxOpt_none_right]
    | some y =>
      cases c with
      | none => simp [maxOpt_none_right]
      | some z =>
        simp only [maxOpt]
        by_cases hxy : x ≥ y <;> by_cases hyz : y ≥ z <;> by_cases hxz : x ≥ z <;>
          simp [hxy, hyz, hxz] <;> omega

/-- Maximum of a list of `Int` scores. -/
def listMaxOpt (xs : List Int) : Option Int :=
  xs.foldr (fun x acc => maxOpt (some x) acc) none

theorem listMaxOpt_cons (x : Int) (xs : List Int) :
    listMaxOpt (x :: xs) = maxOpt (some x) (listMaxOpt xs) := rfl

/-- Associative maximum theorem: `max (a ++ b) = max (max a) (max b)`. -/
theorem listMaxOpt_append (a b : List Int) :
    listMaxOpt (a ++ b) = maxOpt (listMaxOpt a) (listMaxOpt b) := by
  induction a with
  | nil =>
    simp [listMaxOpt, maxOpt_none_left]
  | cons x xs ih =>
    rw [List.cons_append, listMaxOpt_cons, listMaxOpt_cons, ih, maxOpt_assoc]

/-- Reducing per-tile maxima produces the exact global maximum of the flattened logits. -/
theorem listMaxOpt_flatten (tiles : List (List Int)) :
    listMaxOpt tiles.flatten =
      tiles.foldr (fun t acc => maxOpt (listMaxOpt t) acc) none := by
  induction tiles with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.flatten_cons, List.foldr_cons, listMaxOpt_append, ih]

/-- Every element in `xs` is bounded above by `listMaxOpt xs`. -/
theorem mem_le_listMaxOpt (xs : List Int) (x : Int) (hx : x ∈ xs) :
    ∃ m, listMaxOpt xs = some m ∧ m ≥ x := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
    rw [listMaxOpt_cons]
    cases hx with
    | head =>
      cases hys : listMaxOpt ys with
      | none =>
        exact ⟨x, by simp [maxOpt], by omega⟩
      | some m =>
        refine ⟨if x ≥ m then x else m, by simp [maxOpt], ?_⟩
        split <;> omega
    | tail _ hmem =>
      obtain ⟨m, hm, hge⟩ := ih hmem
      rw [hm]
      refine ⟨if y ≥ m then y else m, by simp [maxOpt], ?_⟩
      split <;> omega

/-- If `listMaxOpt xs = some m`, then `m` is attained by some element of `xs`. -/
theorem listMaxOpt_mem (xs : List Int) (m : Int) (hm : listMaxOpt xs = some m) :
    m ∈ xs := by
  induction xs generalizing m with
  | nil =>
    simp [listMaxOpt] at hm
  | cons y ys ih =>
    rw [listMaxOpt_cons] at hm
    cases hys : listMaxOpt ys with
    | none =>
      rw [hys] at hm
      simp [maxOpt] at hm
      subst hm
      exact List.mem_cons_self
    | some m' =>
      rw [hys] at hm
      simp [maxOpt] at hm
      by_cases hcmp : y ≥ m'
      · simp [hcmp] at hm
        subst hm
        exact List.mem_cons_self
      · simp [hcmp] at hm
        subst hm
        exact List.mem_cons_of_mem y (ih m' hys)

/-- Global argmax preservation across tiled logits: reducing per-tile maxima
    yields a score `m` that belongs to some tile and dominates every token score. -/
theorem tiled_lm_head_global_max_preserved (tiles : List (List Int))
    (hnonempty : tiles.flatten ≠ []) :
    ∃ m,
      tiles.foldr (fun t acc => maxOpt (listMaxOpt t) acc) none = some m ∧
      m ∈ tiles.flatten ∧
      (∀ s ∈ tiles.flatten, m ≥ s) := by
  have hflat : tiles.foldr (fun t acc => maxOpt (listMaxOpt t) acc) none =
      listMaxOpt tiles.flatten := (listMaxOpt_flatten tiles).symm
  cases hmax : listMaxOpt tiles.flatten with
  | none =>
    cases hlist : tiles.flatten with
    | nil => exact absurd hlist hnonempty
    | cons x xs =>
      have ⟨m, hm, _⟩ := mem_le_listMaxOpt (x :: xs) x List.mem_cons_self
      rw [hlist] at hmax
      rw [hmax] at hm
      cases hm
  | some m =>
    refine ⟨m, by rw [hflat, hmax], listMaxOpt_mem tiles.flatten m hmax, ?_⟩
    intro s hs
    obtain ⟨m', hm', hge⟩ := mem_le_listMaxOpt tiles.flatten s hs
    rw [hmax] at hm'
    injection hm' with heq
    rw [heq]
    exact hge

end GlimmerPhase8
