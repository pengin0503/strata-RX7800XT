/-
  GlimmerSpeculativeAndSampler.lean
  Pure Lean 4 core formal verification (NO Mathlib, ZERO sorry, ZERO custom axiom)
  Target model: Meta Muse Glimmer 1.5 30B (vocab_size = 202048)
  Verifies:
    1. DFlash-2 lossless speculative decoding distribution preservation
       (exact discrete integer mass identity)
    2. DFlash-2 emission & CoW KV rollback bounds (draft_len ≤ 15, block M ≤ 16)
    3. GPU zero-sync sampler OOV-freedom (eliminating vLLM GHSA-8wr5-jm2h-8r4f -1 crash)
       and 68-byte D2H PCIe transfer savings contract (M=1 and M=16)
-/

namespace GlimmerSpeculativeAndSampler

-- ============================================================================
-- Architecture Constants (matching glimmer_config.hpp,
-- glimmer_dflash2_speculative.hpp, glimmer_gpu_sampler.hpp)
-- ============================================================================

def vocabSize : Nat := 202048
def maxDraftTokens : Nat := 15
def maxBlockTokens : Nat := 16
def fp32Bytes : Nat := 4
def d2hPayloadBytes : Nat := maxBlockTokens * fp32Bytes + 4   -- 68 B
def d2hActiveBytes : Nat := d2hPayloadBytes + 4                -- 72 B
def m1RawLogitsBytes : Nat := vocabSize * fp32Bytes            -- 808192 B
def m16RawLogitsBytes : Nat := maxBlockTokens * m1RawLogitsBytes -- 12931072 B

theorem constants_match_spec :
    vocabSize = 202048 ∧
    maxDraftTokens = 15 ∧
    maxBlockTokens = 16 ∧
    d2hPayloadBytes = 68 ∧
    d2hActiveBytes = 72 ∧
    m1RawLogitsBytes = 808192 ∧
    m16RawLogitsBytes = 12931072 := by
  decide

-- ============================================================================
-- Helper: Finite Summation over Fin V (Pure Lean 4 Core)
-- ============================================================================

def listSum {α : Type} (l : List α) (f : α → Nat) : Nat :=
  l.foldr (fun x acc => f x + acc) 0

theorem listSum_nil {α : Type} (f : α → Nat) :
    listSum ([] : List α) f = 0 := rfl

theorem listSum_cons {α : Type} (x : α) (xs : List α) (f : α → Nat) :
    listSum (x :: xs) f = f x + listSum xs f := rfl

theorem listSum_add {α : Type} (l : List α) (f g : α → Nat) :
    listSum l (fun x => f x + g x) = listSum l f + listSum l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [listSum_cons, ih]
    omega

theorem listSum_congr {α : Type} (l : List α) (f g : α → Nat)
    (h : ∀ x, f x = g x) :
    listSum l f = listSum l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [listSum_cons, h x, ih]

def finSum {V : Nat} (f : Fin V → Nat) : Nat :=
  listSum (List.finRange V) f

theorem finSum_add {V : Nat} (f g : Fin V → Nat) :
    finSum (fun x => f x + g x) = finSum f + finSum g :=
  listSum_add (List.finRange V) f g

theorem finSum_congr {V : Nat} (f g : Fin V → Nat) (h : ∀ x, f x = g x) :
    finSum f = finSum g :=
  listSum_congr (List.finRange V) f g h

-- ============================================================================
-- 1. Lossless Speculative Decoding Distribution Preservation
--    (Exact Discrete Integer Mass Identity, Leviathan et al. 2023)
-- ============================================================================

/-- Accepted probability mass for token x under target p and draft q. -/
def acc {V : Nat} (p q : Fin V → Nat) (x : Fin V) : Nat :=
  Nat.min (p x) (q x)

/-- Residual target probability mass for token x after rejection. -/
def res {V : Nat} (p q : Fin V → Nat) (x : Fin V) : Nat :=
  p x - Nat.min (p x) (q x)

/-- Rejected draft probability mass for token x. -/
def rej {V : Nat} (p q : Fin V → Nat) (x : Fin V) : Nat :=
  q x - Nat.min (p x) (q x)

/-- Total rejection mass R = ∑ (q(x) - min(p(x), q(x))). -/
def totalRej {V : Nat} (p q : Fin V → Nat) : Nat :=
  finSum (rej p q)

theorem acc_add_res {V : Nat} (p q : Fin V → Nat) (x : Fin V) :
    acc p q x + res p q x = p x :=
  Nat.add_sub_of_le (Nat.min_le_left (p x) (q x))

theorem acc_add_rej {V : Nat} (p q : Fin V → Nat) (x : Fin V) :
    acc p q x + rej p q x = q x :=
  Nat.add_sub_of_le (Nat.min_le_right (p x) (q x))

theorem sum_acc_add_sum_res {V : Nat} (p q : Fin V → Nat) :
    finSum (acc p q) + finSum (res p q) = finSum p := by
  rw [← finSum_add]
  exact finSum_congr _ p (acc_add_res p q)

theorem sum_acc_add_totalRej {V : Nat} (p q : Fin V → Nat) :
    finSum (acc p q) + totalRej p q = finSum q := by
  unfold totalRej
  rw [← finSum_add]
  exact finSum_congr _ q (acc_add_rej p q)

/-- Exact residual-rejection mass conservation: ∑ res(x) = R. -/
theorem sum_res_eq_totalRej {V Z : Nat} (p q : Fin V → Nat)
    (hp : finSum p = Z) (hq : finSum q = Z) (_hZ : Z > 0) :
    finSum (res p q) = totalRej p q := by
  have h1 : finSum (acc p q) + finSum (res p q) = Z := by
    rw [sum_acc_add_sum_res, hp]
  have h2 : finSum (acc p q) + totalRej p q = Z := by
    rw [sum_acc_add_totalRej, hq]
  omega

/-- Combined lossless speculative decoding theorem:
    (a) Total residual target mass equals total rejection mass R.
    (b) For every token x, acc(x) + res(x) = p(x), preserving target mass exactly. -/
theorem lossless_speculative_decoding {V Z : Nat} (p q : Fin V → Nat)
    (hp : finSum p = Z) (hq : finSum q = Z) (hZ : Z > 0) :
    finSum (res p q) = totalRej p q ∧
    ∀ x : Fin V, acc p q x + res p q x = p x :=
  ⟨sum_res_eq_totalRej p q hp hq hZ, acc_add_res p q⟩

-- ============================================================================
-- 2. DFlash-2 Emission & CoW Rollback Bounds
-- ============================================================================

def emittedTokens (accepted : Nat) : Nat := accepted + 1

def rollbackCount (draft_len accepted : Nat) : Nat := draft_len - accepted

theorem dflash2_emitted_bounds (draft_len accepted : Nat)
    (hd : draft_len ≤ maxDraftTokens)
    (ha : accepted ≤ draft_len) :
    1 ≤ emittedTokens accepted ∧
    emittedTokens accepted ≤ draft_len + 1 ∧
    draft_len + 1 ≤ maxBlockTokens := by
  unfold emittedTokens maxDraftTokens maxBlockTokens at *
  omega

theorem dflash2_rollback_bound (draft_len accepted : Nat)
    (hd : draft_len ≤ maxDraftTokens)
    (_ha : accepted ≤ draft_len) :
    rollbackCount draft_len accepted ≤ maxDraftTokens := by
  unfold rollbackCount maxDraftTokens at *
  omega

theorem dflash2_emitted_add_rollback (draft_len accepted : Nat)
    (ha : accepted ≤ draft_len) :
    emittedTokens accepted + rollbackCount draft_len accepted = draft_len + 1 := by
  unfold emittedTokens rollbackCount
  omega

theorem dflash2_emission_and_cow_rollback (draft_len accepted : Nat)
    (hd : draft_len ≤ 15)
    (ha : accepted ≤ draft_len) :
    1 ≤ emittedTokens accepted ∧
    emittedTokens accepted ≤ draft_len + 1 ∧
    draft_len + 1 ≤ 16 ∧
    draft_len - accepted ≤ 15 := by
  unfold emittedTokens
  omega

-- ============================================================================
-- 3. GPU Zero-Sync Sampler OOV-Freedom & 68-Byte D2H Contract
-- ============================================================================

/-- Clamps an arbitrary signed token ID into [0, vocab - 1], eliminating
    vLLM GHSA-8wr5-jm2h-8r4f OOV (-1) GPU indexing crashes. -/
def clamp_token_id (raw : Int) (vocab : Nat) (_h : vocab > 0) : Nat :=
  if raw < 0 then 0
  else
    let n := raw.toNat
    if n < vocab then n else vocab - 1

theorem clamp_token_id_in_bounds (raw : Int) (vocab : Nat) (h : vocab > 0) :
    0 ≤ clamp_token_id raw vocab h ∧ clamp_token_id raw vocab h < vocab := by
  unfold clamp_token_id
  split
  · omega
  · dsimp only
    split <;> omega

theorem clamp_token_id_neg_one_safe (vocab : Nat) (h : vocab > 0) :
    clamp_token_id (-1) vocab h = 0 ∧ clamp_token_id (-1) vocab h < vocab := by
  unfold clamp_token_id
  simp [h]

theorem clamp_token_id_preserves_valid (raw : Int) (vocab : Nat) (h : vocab > 0)
    (h0 : 0 ≤ raw) (h1 : raw < vocab) :
    clamp_token_id raw vocab h = raw.toNat := by
  unfold clamp_token_id
  have hnlt : ¬ raw < 0 := by omega
  have htoNat : raw.toNat < vocab := by omega
  simp [hnlt, htoNat]

theorem clamp_token_id_glimmer_vocab (raw : Int) :
    0 ≤ clamp_token_id raw vocabSize (by decide) ∧
    clamp_token_id raw vocabSize (by decide) < vocabSize :=
  clamp_token_id_in_bounds raw vocabSize (by decide)

theorem d2h_savings_m1 :
    m1RawLogitsBytes / d2hPayloadBytes ≥ 11885 := by
  decide

theorem d2h_savings_m16 :
    m16RawLogitsBytes / d2hPayloadBytes ≥ 190162 := by
  decide

theorem d2h_savings_exact :
    (808192 / 68 ≥ 11885) ∧ (12931072 / 68 ≥ 190162) := by
  decide

end GlimmerSpeculativeAndSampler
