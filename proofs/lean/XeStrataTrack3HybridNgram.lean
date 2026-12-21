/-
  track3_lean_theorems.lean
  Pure Lean 4 Core formal verification (NO Mathlib, ZERO sorry, ZERO custom axiom)
  Models Track 3 HybridNgramControl state machine (engine/src/spec/hybrid_ngram_ctrl.hpp):
    1. pause_iff_two_misses
    2. no_probe_while_paused
    3. pause_bounded_termination
    4. shadow_resume_clears_state
    5. discretize_bounds_and_bucket
-/

namespace Track3HybridNgram

def kPauseRounds : Nat := 16
def kMissStreakToPause : Nat := 2

structure CtrlState where
  copyStreak : Nat := 0
  missStreak : Nat := 0
  cooldown : Nat := 0
  shadowLen : Nat := 0
  shadowHitStreak : Nat := 0
  shadowResumes : Nat := 0
  deriving Repr, DecidableEq

def paused (s : CtrlState) : Bool :=
  s.cooldown > 0

def shouldProbeCopy (s : CtrlState) (copyMatch : Nat) (_copyContiguous : Bool) : Bool :=
  if copyMatch == 0 then false else s.cooldown == 0

def observeCopyMiss (s : CtrlState) : CtrlState :=
  let nextMiss := s.missStreak + 1
  if nextMiss >= kMissStreakToPause then
    { s with
      copyStreak := 0,
      missStreak := nextMiss,
      cooldown := kPauseRounds,
      shadowLen := 0,
      shadowHitStreak := 0 }
  else
    { s with
      copyStreak := 0,
      missStreak := nextMiss }

def observeNeural (s : CtrlState) : CtrlState :=
  if s.cooldown > 0 then
    let c := s.cooldown - 1
    if c == 0 then
      { s with
        cooldown := 0,
        missStreak := 0,
        shadowLen := 0,
        shadowHitStreak := 0,
        copyStreak := 0 }
    else
      { s with cooldown := c, copyStreak := 0 }
  else
    { s with copyStreak := 0 }

def observeNeuralN : Nat → CtrlState → CtrlState
  | 0, s => s
  | n + 1, s => observeNeuralN n (observeNeural s)

def applyShadowResume (s : CtrlState) : CtrlState :=
  { s with
    cooldown := 0,
    missStreak := 0,
    shadowLen := 0,
    shadowHitStreak := 0,
    shadowResumes := s.shadowResumes + 1 }

/-- Theorem 1: Starting from an unpaused state, a 0-accept copy round enters pause
    iff the resulting missStreak reaches at least 2 (kMissStreakToPause). -/
theorem pause_iff_two_misses (s : CtrlState) (h_unpaused : s.cooldown = 0) :
    (observeCopyMiss s).cooldown > 0 ↔ (observeCopyMiss s).missStreak ≥ kMissStreakToPause := by
  unfold observeCopyMiss kMissStreakToPause kPauseRounds
  by_cases h : s.missStreak + 1 ≥ 2
  · simp [h]
  · simp [h, h_unpaused]

/-- Theorem 2: While paused (cooldown > 0), shouldProbeCopy strictly returns false
    regardless of match length or contiguity (no cooldown bypass). -/
theorem no_probe_while_paused (s : CtrlState) (copyMatch : Nat) (copyContig : Bool)
    (h_paused : s.cooldown > 0) :
    shouldProbeCopy s copyMatch copyContig = false := by
  unfold shouldProbeCopy
  split
  · rfl
  · simp [Nat.ne_of_gt h_paused]

/-- Helper: stepping observeNeural preserves cooldown decrement by 1 while > 0. -/
theorem observeNeural_cooldown_step (s : CtrlState) :
    (observeNeural s).cooldown = s.cooldown - 1 := by
  unfold observeNeural
  by_cases h : s.cooldown > 0
  · simp only [h, ite_true]
    by_cases h0 : s.cooldown - 1 = 0
    · simp [h0]
    · simp [h0]
  · simp only [h, ite_false]
    omega

/-- Theorem 3: Pause terminates deterministically within kPauseRounds neural steps. -/
theorem observeNeuralN_cooldown (n : Nat) (s : CtrlState) :
    (observeNeuralN n s).cooldown = s.cooldown - n := by
  induction n generalizing s with
  | zero => simp [observeNeuralN]
  | succ k ih =>
    simp only [observeNeuralN, ih, observeNeural_cooldown_step]
    omega

theorem pause_bounded_termination (s : CtrlState) (h_bound : s.cooldown ≤ kPauseRounds) :
    (observeNeuralN kPauseRounds s).cooldown = 0 := by
  rw [observeNeuralN_cooldown]
  omega

/-- Theorem 4: Shadow-match early resume clears cooldown, missStreak, shadowLen,
    shadowHitStreak, and increments shadowResumes by exactly 1. -/
theorem shadow_resume_clears_state (s : CtrlState) :
    let s' := applyShadowResume s
    s'.cooldown = 0 ∧
    s'.missStreak = 0 ∧
    s'.shadowLen = 0 ∧
    s'.shadowHitStreak = 0 ∧
    s'.shadowResumes = s.shadowResumes + 1 := by
  simp [applyShadowResume]

/-- Discrete WMMA bucket ladder for RX 7800 XT DFlash-2: {0, 4, 7, 11, 15}. -/
def isWmmaBucket (x : Nat) : Prop :=
  x = 0 ∨ x = 4 ∨ x = 7 ∨ x = 11 ∨ x = 15

def discretizeWmma (raw cap : Nat) : Nat :=
  let r := Nat.min raw cap
  if r ≥ 15 then 15
  else if r ≥ 11 then 11
  else if r ≥ 7 then 7
  else if r ≥ 4 then 4
  else 0

/-- Theorem 5: discretizeWmma is bounded by min(raw, cap) and always lands on a valid WMMA bucket. -/
theorem discretize_bounds_and_bucket (raw cap : Nat) :
    discretizeWmma raw cap ≤ Nat.min raw cap ∧
    isWmmaBucket (discretizeWmma raw cap) := by
  unfold discretizeWmma isWmmaBucket
  by_cases h15 : Nat.min raw cap ≥ 15
  · simp [h15]
  · by_cases h11 : Nat.min raw cap ≥ 11
    · simp [h15, h11]
    · by_cases h7 : Nat.min raw cap ≥ 7
      · simp [h15, h11, h7]
      · by_cases h4 : Nat.min raw cap ≥ 4
        · simp [h15, h11, h7, h4]
        · simp [h15, h11, h7, h4]

end Track3HybridNgram
