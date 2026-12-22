/-!
  StrataSpeedQualityS11P47Proofs.lean
  Formal verification module for Wave s11p47 & v0.2.37 ported invariants.
  Pure Core Lean 4 (0 imports, 0 sorry, 0 admit, 0 axiom).
-/

namespace StrataSpeedQualityS11P47

/-! ## 1. Q4_K K-Phase Staggering Permutation Bijection -/

def q4kPhaseMap (nb kb0 step : Nat) : Nat :=
  (kb0 + step) % nb

def q4kPhaseInv (nb kb0 kb : Nat) : Nat :=
  (kb + (nb - kb0 % nb)) % nb

def q4kPhaseFin (nb : Nat) (hnb : 0 < nb) (kb0 : Nat) (step : Fin nb) : Fin nb :=
  ⟨q4kPhaseMap nb kb0 step.val, Nat.mod_lt _ hnb⟩

def q4kPhaseInvFin (nb : Nat) (hnb : 0 < nb) (kb0 : Nat) (kb : Fin nb) : Fin nb :=
  ⟨q4kPhaseInv nb kb0 kb.val, Nat.mod_lt _ hnb⟩

/-- Every staggered K-block index stays within `[0, nb)`. -/
theorem q4k_phase_bounds (nb kb0 step : Nat) (hnb : 0 < nb) :
    0 ≤ q4kPhaseMap nb kb0 step ∧ q4kPhaseMap nb kb0 step < nb := by
  exact ⟨Nat.zero_le _, Nat.mod_lt _ hnb⟩

/-- Left inverse on `Fin nb`: `inv (map step) = step`. -/
theorem q4k_phase_left_inv (nb kb0 : Nat) (hnb : 0 < nb) (step : Fin nb) :
    q4kPhaseInvFin nb hnb kb0 (q4kPhaseFin nb hnb kb0 step) = step := by
  apply Fin.ext
  change ((kb0 + step.val) % nb + (nb - kb0 % nb)) % nb = step.val
  have hlt_r : kb0 % nb < nb := Nat.mod_lt kb0 hnb
  have hstep : step.val < nb := step.isLt
  have hsum : ((kb0 + step.val) % nb + (nb - kb0 % nb)) % nb =
      (kb0 + step.val + (nb - kb0 % nb)) % nb := by
    rw [Nat.mod_add_mod]
  rw [hsum]
  have hsplit : kb0 = nb * (kb0 / nb) + kb0 % nb := (Nat.div_add_mod kb0 nb).symm
  have hrearr : kb0 + step.val + (nb - kb0 % nb) = step.val + (kb0 / nb + 1) * nb := by
    have hmul : (kb0 / nb + 1) * nb = nb * (kb0 / nb) + nb := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  rw [hrearr, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hstep]

/-- Right inverse on `Fin nb`: `map (inv kb) = kb`. -/
theorem q4k_phase_right_inv (nb kb0 : Nat) (hnb : 0 < nb) (kb : Fin nb) :
    q4kPhaseFin nb hnb kb0 (q4kPhaseInvFin nb hnb kb0 kb) = kb := by
  apply Fin.ext
  change (kb0 + (kb.val + (nb - kb0 % nb)) % nb) % nb = kb.val
  have hlt_r : kb0 % nb < nb := Nat.mod_lt kb0 hnb
  have hkb : kb.val < nb := kb.isLt
  have hsum : (kb0 + (kb.val + (nb - kb0 % nb)) % nb) % nb =
      (kb0 + (kb.val + (nb - kb0 % nb))) % nb := by
    rw [Nat.add_mod_mod]
  rw [hsum]
  have hsplit : kb0 = nb * (kb0 / nb) + kb0 % nb := (Nat.div_add_mod kb0 nb).symm
  have hrearr : kb0 + (kb.val + (nb - kb0 % nb)) = kb.val + (kb0 / nb + 1) * nb := by
    have hmul : (kb0 / nb + 1) * nb = nb * (kb0 / nb) + nb := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  rw [hrearr, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hkb]

/-- Injectivity: distinct steps visit distinct K-blocks. -/
theorem q4k_phase_injective (nb kb0 : Nat) (hnb : 0 < nb) (s1 s2 : Fin nb)
    (h : q4kPhaseFin nb hnb kb0 s1 = q4kPhaseFin nb hnb kb0 s2) : s1 = s2 := by
  have := congrArg (q4kPhaseInvFin nb hnb kb0) h
  rwa [q4k_phase_left_inv, q4k_phase_left_inv] at this

/-- Surjectivity: every K-block `kb : Fin nb` is visited by some step. -/
theorem q4k_phase_surjective (nb kb0 : Nat) (hnb : 0 < nb) (kb : Fin nb) :
    ∃ step : Fin nb, q4kPhaseFin nb hnb kb0 step = kb := by
  exact ⟨q4kPhaseInvFin nb hnb kb0 kb, q4k_phase_right_inv nb kb0 hnb kb⟩

/-- Full bijection on `Fin nb`: injective and surjective. -/
theorem q4k_phase_bijective (nb kb0 : Nat) (hnb : 0 < nb) :
    (∀ s1 s2 : Fin nb, q4kPhaseFin nb hnb kb0 s1 = q4kPhaseFin nb hnb kb0 s2 → s1 = s2) ∧
    (∀ kb : Fin nb, ∃ step : Fin nb, q4kPhaseFin nb hnb kb0 step = kb) :=
  ⟨q4k_phase_injective nb kb0 hnb, q4k_phase_surjective nb kb0 hnb⟩

/-- Every K-block `kb : Fin nb` is visited at exactly one step. -/
theorem q4k_phase_visited_once (nb kb0 : Nat) (hnb : 0 < nb) (kb : Fin nb) :
    ∃ step : Fin nb, q4kPhaseFin nb hnb kb0 step = kb ∧
      ∀ s' : Fin nb, q4kPhaseFin nb hnb kb0 s' = kb → s' = step := by
  refine ⟨q4kPhaseInvFin nb hnb kb0 kb, q4k_phase_right_inv nb kb0 hnb kb, ?_⟩
  intro s' hs'
  exact q4k_phase_injective nb kb0 hnb s' _ (by rw [hs', q4k_phase_right_inv])

/-! ## 2. Single-Launch Verify Split-K Ticket Slot Indexing & Self-Rearming Counter -/

def verifyHeads : Nat := 32

def ticketSlot (m h : Nat) : Nat :=
  m * verifyHeads + h

def nextSplitCounter (nSplits old : Nat) : Nat :=
  if old + 1 = nSplits then 0 else old + 1

def replaySplitCounter (nSplits : Nat) : Nat → Nat → Nat
  | 0, cur => cur
  | n + 1, cur => replaySplitCounter nSplits n (nextSplitCounter nSplits cur)

/-- Slot index is strictly bounded by `M * 32` when `m < M` and `h < 32`. -/
theorem ticketSlot_bounded (M m h : Nat) (hm : m < M) (hh : h < verifyHeads) :
    ticketSlot m h < M * verifyHeads := by
  unfold ticketSlot verifyHeads at *
  have hmul : (m + 1) * 32 ≤ M * 32 := Nat.mul_le_mul_right 32 hm
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Slot indexing `(m, h) ↦ m * 32 + h` is injective on `h < 32`. -/
theorem ticketSlot_injective (m1 h1 m2 h2 : Nat)
    (hh1 : h1 < verifyHeads) (hh2 : h2 < verifyHeads)
    (heq : ticketSlot m1 h1 = ticketSlot m2 h2) : m1 = m2 ∧ h1 = h2 := by
  unfold ticketSlot verifyHeads at *
  omega

/-- Row index `m` is uniquely recovered by integer division by `32`. -/
theorem ticketSlot_recover_row (m h : Nat) (hh : h < verifyHeads) :
    ticketSlot m h / verifyHeads = m := by
  unfold ticketSlot verifyHeads at *
  omega

/-- Head index `h` is uniquely recovered by modulo `32`. -/
theorem ticketSlot_recover_head (m h : Nat) (hh : h < verifyHeads) :
    ticketSlot m h % verifyHeads = h := by
  unfold ticketSlot verifyHeads at *
  omega

/-- Final arrival (`old = nSplits - 1`) resets the self-rearming counter to `0`. -/
theorem splitCounter_self_rearm_resets (nSplits : Nat) (hn : 0 < nSplits) :
    nextSplitCounter nSplits (nSplits - 1) = 0 := by
  unfold nextSplitCounter
  have h : nSplits - 1 + 1 = nSplits := by omega
  simp [h]

/-- Non-final arrivals advance the counter by `1`. -/
theorem splitCounter_nonfinal_increments (nSplits old : Nat) (hlt : old < nSplits - 1) :
    nextSplitCounter nSplits old = old + 1 := by
  unfold nextSplitCounter
  have h : old + 1 ≠ nSplits := by omega
  simp [h]

private theorem replaySplitCounter_succ_right (nSplits m cur : Nat) :
    replaySplitCounter nSplits (m + 1) cur =
      nextSplitCounter nSplits (replaySplitCounter nSplits m cur) := by
  induction m generalizing cur with
  | zero => rfl
  | succ m' ih => exact ih (nextSplitCounter nSplits cur)

private theorem replaySplitCounter_add (nSplits a b cur : Nat) :
    replaySplitCounter nSplits (a + b) cur =
      replaySplitCounter nSplits b (replaySplitCounter nSplits a cur) := by
  induction a generalizing cur with
  | zero => simp [replaySplitCounter]
  | succ a' ih =>
    rw [Nat.succ_add]
    exact ih (nextSplitCounter nSplits cur)

/-- After `k` arrivals from `0` with `k < nSplits`, the counter equals `k`. -/
theorem splitCounter_replay_prefix (nSplits k : Nat) (hk : k < nSplits) :
    replaySplitCounter nSplits k 0 = k := by
  induction k with
  | zero => rfl
  | succ n ih =>
    rw [replaySplitCounter_succ_right, ih (by omega)]
    exact splitCounter_nonfinal_increments nSplits n (by omega)

/-- Full cycle self-rearm: `nSplits` arrivals from `0` reset the counter to `0`. -/
theorem splitCounter_full_cycle_resets (nSplits : Nat) (hn : 0 < nSplits) :
    replaySplitCounter nSplits nSplits 0 = 0 := by
  have hpos : nSplits - 1 + 1 = nSplits := by omega
  have hcur := replaySplitCounter_succ_right nSplits (nSplits - 1) 0
  rw [hpos] at hcur
  rw [hcur, splitCounter_replay_prefix nSplits (nSplits - 1) (by omega)]
  exact splitCounter_self_rearm_resets nSplits hn

/-- Back-to-back cycles stay cleanly aligned: `2 * nSplits` arrivals reset to `0`. -/
theorem splitCounter_two_cycles_reset (nSplits : Nat) (hn : 0 < nSplits) :
    replaySplitCounter nSplits (nSplits + nSplits) 0 = 0 := by
  rw [replaySplitCounter_add]
  rw [splitCounter_full_cycle_resets nSplits hn]
  exact splitCounter_full_cycle_resets nSplits hn

/-! ## 3. BF16 Selector Default VRAM Threshold -/

def bf16MinVramGiB : Nat := 16
def rx7800xtVramGiB : Nat := 16

def bf16SelectorEnabled (vramGiB : Nat) : Bool :=
  decide (vramGiB ≥ bf16MinVramGiB)

/-- BF16 selector is enabled iff `vramGiB ≥ 16`. -/
theorem bf16Selector_enabled_iff (vramGiB : Nat) :
    bf16SelectorEnabled vramGiB = true ↔ vramGiB ≥ bf16MinVramGiB := by
  unfold bf16SelectorEnabled
  simp

/-- Monotonicity: any GPU with at least as much VRAM as an enabled GPU stays enabled. -/
theorem bf16Selector_monotone (v1 v2 : Nat) (hle : v1 ≤ v2)
    (h1 : bf16SelectorEnabled v1 = true) : bf16SelectorEnabled v2 = true := by
  rw [bf16Selector_enabled_iff] at *
  omega

/-- RX 7800 XT (16 GiB) qualifies for the BF16 selector default. -/
theorem rx7800xt_bf16_enabled : bf16SelectorEnabled rx7800xtVramGiB = true := by
  decide

/-- Strictly below 16 GiB disables the BF16 selector by default. -/
theorem below_16gb_bf16_disabled (vramGiB : Nat) (hlt : vramGiB < bf16MinVramGiB) :
    bf16SelectorEnabled vramGiB = false := by
  unfold bf16SelectorEnabled
  simp
  omega

/-! ## 4. 8-Way LRU PLE Cache & AMDGPU TTM / Cgroup Host Pin Ceiling -/

def pleWays : Nat := 8

def pleSetIndex (numSets key : Nat) : Nat :=
  key % numSets

def pleSlotIndex (setIdx way : Nat) : Nat :=
  setIdx * pleWays + way

/-- PLE cache set index is always in `[0, numSets)`. -/
theorem ple_set_index_bounded (numSets key : Nat) (hs : 0 < numSets) :
    pleSetIndex numSets key < numSets :=
  Nat.mod_lt key hs

/-- Flattened 8-way cache slot index is strictly bounded by `numSets * 8`. -/
theorem ple_slot_bounded (numSets setIdx way : Nat)
    (hs : setIdx < numSets) (hw : way < pleWays) :
    pleSlotIndex setIdx way < numSets * pleWays := by
  unfold pleSlotIndex pleWays at *
  have hmul : (setIdx + 1) * 8 ≤ numSets * 8 := Nat.mul_le_mul_right 8 hs
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

/-- Distinct `(setIdx, way)` pairs map to distinct 8-way cache slots. -/
theorem ple_slot_injective (s1 w1 s2 w2 : Nat)
    (hw1 : w1 < pleWays) (hw2 : w2 < pleWays)
    (heq : pleSlotIndex s1 w1 = pleSlotIndex s2 w2) : s1 = s2 ∧ w1 = w2 := by
  unfold pleSlotIndex pleWays at *
  omega

def hostPinCeiling (tierCap cgroupCap ttmCap : Nat) : Nat :=
  Nat.min tierCap (Nat.min cgroupCap ttmCap)

/-- Effective host pin ceiling never exceeds the tier cap. -/
theorem hostPinCeiling_le_tier (tierCap cgroupCap ttmCap : Nat) :
    hostPinCeiling tierCap cgroupCap ttmCap ≤ tierCap :=
  Nat.min_le_left _ _

/-- Effective host pin ceiling never exceeds the cgroup cap. -/
theorem hostPinCeiling_le_cgroup (tierCap cgroupCap ttmCap : Nat) :
    hostPinCeiling tierCap cgroupCap ttmCap ≤ cgroupCap :=
  Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)

/-- Effective host pin ceiling never exceeds the AMDGPU TTM cap. -/
theorem hostPinCeiling_le_ttm (tierCap cgroupCap ttmCap : Nat) :
    hostPinCeiling tierCap cgroupCap ttmCap ≤ ttmCap :=
  Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)

/-- Effective host pin ceiling is bounded above by all three caps simultaneously. -/
theorem hostPinCeiling_le_all (tierCap cgroupCap ttmCap : Nat) :
    hostPinCeiling tierCap cgroupCap ttmCap ≤ tierCap ∧
    hostPinCeiling tierCap cgroupCap ttmCap ≤ cgroupCap ∧
    hostPinCeiling tierCap cgroupCap ttmCap ≤ ttmCap :=
  ⟨hostPinCeiling_le_tier _ _ _,
   hostPinCeiling_le_cgroup _ _ _,
   hostPinCeiling_le_ttm _ _ _⟩

/-- Ceiling monotonicity: raising any subset of caps cannot lower the effective ceiling. -/
theorem hostPinCeiling_monotone (t1 t2 c1 c2 m1 m2 : Nat)
    (ht : t1 ≤ t2) (hc : c1 ≤ c2) (hm : m1 ≤ m2) :
    hostPinCeiling t1 c1 m1 ≤ hostPinCeiling t2 c2 m2 := by
  unfold hostPinCeiling
  refine Nat.le_min.mpr ⟨?_, Nat.le_min.mpr ⟨?_, ?_⟩⟩
  · exact Nat.le_trans (Nat.min_le_left _ _) ht
  · exact Nat.le_trans (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)) hc
  · exact Nat.le_trans (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)) hm

/-! ## 5. SuffixDrafter O(n) Reset Bound & Thinking-Budget Token Monotonicity -/

def suffixResetWork (dirtySlots : Nat) : Nat := dirtySlots

def suffixResetLinearBound (n : Nat) : Nat := n

/-- Resetting at most `n` dirty suffix slots performs `O(n)` (`≤ n`) work. -/
theorem suffixReset_linear_bound (dirtySlots n : Nat) (hdirty : dirtySlots ≤ n) :
    suffixResetWork dirtySlots ≤ suffixResetLinearBound n :=
  hdirty

/-- Composed dirty-slot resets stay within `O(n)` when total dirty count `≤ n`. -/
theorem suffixReset_sum_linear_bound (d1 d2 n : Nat) (h : d1 + d2 ≤ n) :
    suffixResetWork d1 + suffixResetWork d2 ≤ suffixResetLinearBound n :=
  h

def thinkEosBanned (budget tokensUsed : Nat) : Bool :=
  decide (tokensUsed < budget)

def nextThinkTokens (tokensUsed step : Nat) : Nat :=
  tokensUsed + step

def softBudgetRemaining (budget tokensUsed : Nat) : Nat :=
  budget - tokensUsed

/-- Thinking token usage is monotonically non-decreasing across generation steps. -/
theorem thinkTokens_monotone (tokensUsed step : Nat) :
    tokensUsed ≤ nextThinkTokens tokensUsed step := by
  unfold nextThinkTokens
  omega

/-- Remaining soft thinking budget is monotonically non-increasing as tokens grow. -/
theorem softBudgetRemaining_antitone (budget t1 t2 : Nat) (hle : t1 ≤ t2) :
    softBudgetRemaining budget t2 ≤ softBudgetRemaining budget t1 := by
  unfold softBudgetRemaining
  omega

/-- While strictly below budget, `think_eos_ban` remains active. -/
theorem thinkEos_ban_active_below_budget (budget tokensUsed : Nat) (h : tokensUsed < budget) :
    thinkEosBanned budget tokensUsed = true := by
  unfold thinkEosBanned
  simp [h]

/-- Once token count reaches or exceeds budget, `think_eos_ban` is released. -/
theorem thinkEos_ban_released_at_budget (budget tokensUsed : Nat) (h : budget ≤ tokensUsed) :
    thinkEosBanned budget tokensUsed = false := by
  unfold thinkEosBanned
  simp
  omega

/-- Monotonicity of EOS release: once budget is reached, adding tokens never re-bans EOS. -/
theorem thinkEos_ban_release_monotone (budget t1 t2 : Nat) (hle : t1 ≤ t2)
    (hrel : thinkEosBanned budget t1 = false) :
    thinkEosBanned budget t2 = false := by
  unfold thinkEosBanned at *
  simp at *
  omega

/-! ## 6. `exp2f` Hoisted RoPE Frequency Identity -/

/-- Natural-number identity: `2 * d / 128 = d / 64`. -/
theorem rope_freq_nat_div (d : Nat) : 2 * d / 128 = d / 64 := by
  omega

/-- Signed exponent identity for non-negative pair index `d`: `-(2 * d / 128) = -(d / 64)`. -/
theorem rope_freq_int_neg_div (d : Nat) :
    -(((2 * d : Nat) : Int) / 128) = -((d : Int) / 64) := by
  omega

/-- Truncating integer division identity for all `d : Int`: `-(tdiv (2 * d) 128) = tdiv (-d) 64`. -/
theorem rope_freq_int_tdiv (d : Int) :
    -(Int.tdiv (2 * d) 128) = Int.tdiv (-d) 64 := by
  have h1 : Int.tdiv (2 * d) 128 = Int.tdiv d 64 := by
    cases d with
    | ofNat n =>
      show Int.ofNat (2 * n / 128) = Int.ofNat (n / 64)
      exact congrArg Int.ofNat (rope_freq_nat_div n)
    | negSucc n =>
      have hneg : 2 * Int.negSucc n = Int.negSucc (2 * n + 1) := by
        show -(Int.ofNat (2 * (n + 1))) = -(Int.ofNat (2 * n + 1 + 1))
        have hn : 2 * (n + 1) = 2 * n + 1 + 1 := by omega
        rw [hn]
      rw [hneg]
      show -(Int.ofNat ((2 * n + 1 + 1) / 128)) = -(Int.ofNat ((n + 1) / 64))
      have hd : (2 * n + 1 + 1) / 128 = (n + 1) / 64 := by omega
      rw [hd]
  have h2 : Int.tdiv (-d) 64 = -(Int.tdiv d 64) := Int.neg_tdiv d 64
  rw [h1, h2]

/-- Exact exponent simplification on aligned head-dim multiples `d = 64 * k`. -/
theorem rope_freq_exact_exponent (k : Nat) :
    -(((2 * (64 * k) : Nat) : Int) / 128) = -(k : Int) := by
  omega


/-! ## 7. v0.2.37 #10402: 2 MiB VMM Boundary Bounce Chunking -/

def vmmPageSize : Nat := 2097152 -- 2 MiB = 2^21

def vmmPageMask : Nat := vmmPageSize - 1 -- 0x1FFFFF = 2^21 - 1

def vmmRoom (addr : Nat) : Nat :=
  vmmPageSize - (addr &&& vmmPageMask)

def bounceChunk (addr rem : Nat) : Nat :=
  Nat.min rem (vmmRoom addr)

/-- Bitmask with `2^21 - 1` equals modulo `2 MiB`. -/
theorem vmm_and_mask_eq_mod (addr : Nat) :
    addr &&& vmmPageMask = addr % vmmPageSize := by
  have hp : vmmPageSize = 2 ^ 21 := by decide
  have hm : vmmPageMask = 2 ^ 21 - 1 := by decide
  rw [hp, hm]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow]
  by_cases h : i < 21 <;> simp [h]

/-- Distance to the next 2 MiB VMM boundary is always in `[1, 2 MiB]`. -/
theorem vmm_room_bounds (addr : Nat) :
    0 < vmmRoom addr ∧ vmmRoom addr ≤ vmmPageSize := by
  unfold vmmRoom
  rw [vmm_and_mask_eq_mod]
  have hlt : addr % vmmPageSize < vmmPageSize :=
    Nat.mod_lt addr (by decide : 0 < vmmPageSize)
  omega

/-- For any positive remaining length, the bounce chunk satisfies `0 < n ≤ min(rem, 2 MiB)`. -/
theorem bounce_chunk_bounds (addr rem : Nat) (hrem : 0 < rem) :
    0 < bounceChunk addr rem ∧ bounceChunk addr rem ≤ Nat.min rem vmmPageSize := by
  unfold bounceChunk
  have ⟨hpos, hle⟩ := vmm_room_bounds addr
  refine ⟨?_, ?_⟩
  · exact Nat.lt_min.mpr ⟨hrem, hpos⟩
  · exact Nat.le_min.mpr ⟨Nat.min_le_left _ _, Nat.le_trans (Nat.min_le_right _ _) hle⟩

/-- A bounce chunk never crosses a 2 MiB VMM page boundary: its first and last byte share the same 2 MiB page. -/
theorem bounce_chunk_no_cross (addr rem : Nat) (hrem : 0 < rem) :
    (addr + bounceChunk addr rem - 1) / vmmPageSize = addr / vmmPageSize := by
  have ⟨hpos, _⟩ := bounce_chunk_bounds addr rem hrem
  have hle_room : bounceChunk addr rem ≤ vmmRoom addr := Nat.min_le_right _ _
  have hmod_lt : addr % vmmPageSize < vmmPageSize :=
    Nat.mod_lt addr (by decide : 0 < vmmPageSize)
  have hroom_eq : vmmRoom addr = vmmPageSize - addr % vmmPageSize := by
    unfold vmmRoom
    rw [vmm_and_mask_eq_mod]
  have hsplit : addr = vmmPageSize * (addr / vmmPageSize) + addr % vmmPageSize :=
    (Nat.div_add_mod addr vmmPageSize).symm
  unfold vmmPageSize at *
  omega

/-- When `rem ≥ vmmRoom addr`, the chunk ends cleanly on the next 2 MiB boundary (`% 2 MiB = 0`). -/
theorem bounce_chunk_aligns_next_boundary (addr rem : Nat) (hge : vmmRoom addr ≤ rem) :
    (addr + bounceChunk addr rem) % vmmPageSize = 0 := by
  unfold bounceChunk
  have hmin : Nat.min rem (vmmRoom addr) = vmmRoom addr := Nat.min_eq_right hge
  rw [hmin]
  have hroom_eq : vmmRoom addr = vmmPageSize - addr % vmmPageSize := by
    unfold vmmRoom
    rw [vmm_and_mask_eq_mod]
  rw [hroom_eq]
  have hmod_lt : addr % vmmPageSize < vmmPageSize :=
    Nat.mod_lt addr (by decide : 0 < vmmPageSize)
  unfold vmmPageSize at *
  omega

/-- Each non-empty bounce step strictly decreases remaining bytes, guaranteeing loop termination. -/
theorem bounce_chunk_progress (addr rem : Nat) (hrem : 0 < rem) :
    rem - bounceChunk addr rem < rem := by
  have ⟨hpos, _⟩ := bounce_chunk_bounds addr rem hrem
  omega

/-! ## 8. v0.2.37 #10487: Rootful Container Drop-Cache Guard Predicate -/

def skipDrop (underPressure tightLimit : Bool) : Bool :=
  !underPressure && !tightLimit

def shouldDrop (underPressure tightLimit : Bool) : Bool :=
  underPressure || tightLimit

/-- Guard rule: when neither under pressure nor under a tight limit, cache drop is skipped. -/
theorem skip_drop_iff (underPressure tightLimit : Bool) :
    skipDrop underPressure tightLimit = true ↔ underPressure = false ∧ tightLimit = false := by
  unfold skipDrop
  cases underPressure <;> cases tightLimit <;> decide

/-- Direct implication: `!under_pressure ∧ !tight_limit → skip_drop`. -/
theorem no_pressure_no_limit_skips_drop (underPressure tightLimit : Bool)
    (hp : underPressure = false) (hl : tightLimit = false) :
    skipDrop underPressure tightLimit = true := by
  rw [skip_drop_iff]
  exact ⟨hp, hl⟩

/-- Complementarity: `skip_drop` is the exact boolean negation of `should_drop` (De Morgan). -/
theorem skip_drop_eq_not_should_drop (underPressure tightLimit : Bool) :
    skipDrop underPressure tightLimit = !shouldDrop underPressure tightLimit := by
  unfold skipDrop shouldDrop
  cases underPressure <;> cases tightLimit <;> rfl

/-- Safety: if either memory pressure or a tight container limit holds, cache drop is never skipped. -/
theorem pressure_or_limit_forbids_skip (underPressure tightLimit : Bool)
    (h : underPressure = true ∨ tightLimit = true) :
    skipDrop underPressure tightLimit = false := by
  unfold skipDrop
  cases underPressure <;> cases tightLimit <;> simp_all

end StrataSpeedQualityS11P47
