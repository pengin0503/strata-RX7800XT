/-!
  StrataSpeedQualityS11P48Proofs.lean
  Formal Lean 4 verification invariants for Wave s11p48 (RX 7800 XT gfx1101):
    1. IQ3_XXS / Q4_K K-phase staggering bijection (`(kb0 + step) % nb`)
    2. Dedicated `d_verify_splitk_tickets_` non-aliasing & slot-bound invariants
       (512 slots, 2048 B, disjoint from `d_q8_splitk_ws_`)
    3. Adaptive draft width (`B8` / `B16`) x Split-K single-launch grid bounds
    4. `POST /tokenize` & `/detokenize` input-cap and roundtrip length bounds

  Pure Core Lean 4: zero imports, fully proved, zero warnings.
-/

namespace StrataSpeedQualityS11P48

/-! ## 1. IQ3_XXS / Q4_K K-Phase Staggering Bijection -/

/-- Staggered K-block index at iteration `step` starting from phase offset `kb0`. -/
def kPhaseIdx (nb kb0 step : Nat) : Nat :=
  (kb0 + step) % nb

/-- Exact inverse mapping K-block index `kb` back to the iteration step that visits it. -/
def kPhaseInv (nb kb0 kb : Nat) : Nat :=
  (kb + (nb - kb0 % nb)) % nb

/-- 1. Every staggered K-block index stays within `[0, nb)` for `nb > 0`. -/
theorem k_phase_in_bounds (nb kb0 step : Nat) (hnb : 0 < nb) :
    kPhaseIdx nb kb0 step < nb := by
  exact Nat.mod_lt _ hnb

/-- 2. Left inverse: `kPhaseInv nb kb0 (kPhaseIdx nb kb0 step) = step` for `step < nb`. -/
theorem k_phase_left_inv (nb kb0 step : Nat) (hnb : 0 < nb) (hstep : step < nb) :
    kPhaseInv nb kb0 (kPhaseIdx nb kb0 step) = step := by
  unfold kPhaseInv kPhaseIdx
  have hlt_r : kb0 % nb < nb := Nat.mod_lt kb0 hnb
  have hsum : ((kb0 + step) % nb + (nb - kb0 % nb)) % nb =
      (kb0 + step + (nb - kb0 % nb)) % nb := by
    rw [Nat.mod_add_mod]
  rw [hsum]
  have hsplit : kb0 = nb * (kb0 / nb) + kb0 % nb := (Nat.div_add_mod kb0 nb).symm
  have hmul : (kb0 / nb + 1) * nb = nb * (kb0 / nb) + nb := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
  have hrearr : kb0 + step + (nb - kb0 % nb) = step + (kb0 / nb + 1) * nb := by
    omega
  rw [hrearr, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hstep]

/-- 3. Right inverse: `kPhaseIdx nb kb0 (kPhaseInv nb kb0 kb) = kb` for `kb < nb`. -/
theorem k_phase_right_inv (nb kb0 kb : Nat) (hnb : 0 < nb) (hkb : kb < nb) :
    kPhaseIdx nb kb0 (kPhaseInv nb kb0 kb) = kb := by
  unfold kPhaseIdx kPhaseInv
  have hlt_r : kb0 % nb < nb := Nat.mod_lt kb0 hnb
  have hsum : (kb0 + (kb + (nb - kb0 % nb)) % nb) % nb =
      (kb0 + (kb + (nb - kb0 % nb))) % nb := by
    rw [Nat.add_mod_mod]
  rw [hsum]
  have hsplit : kb0 = nb * (kb0 / nb) + kb0 % nb := (Nat.div_add_mod kb0 nb).symm
  have hmul : (kb0 / nb + 1) * nb = nb * (kb0 / nb) + nb := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
  have hrearr : kb0 + (kb + (nb - kb0 % nb)) = kb + (kb0 / nb + 1) * nb := by
    omega
  rw [hrearr, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hkb]

/-- 4. Bijection theorem: `(kb0 + step) % nb` visits every block in `0..nb-1` exactly once
    (injective on `[0, nb)` and every `kb < nb` has a unique preimage `step < nb`). -/
theorem k_phase_visits_every_block_once (nb kb0 : Nat) (hnb : 0 < nb) :
    (∀ s1 s2 : Nat, s1 < nb → s2 < nb →
      kPhaseIdx nb kb0 s1 = kPhaseIdx nb kb0 s2 → s1 = s2) ∧
    (∀ kb : Nat, kb < nb →
      ∃ step : Nat, step < nb ∧ kPhaseIdx nb kb0 step = kb ∧
        ∀ s' : Nat, s' < nb → kPhaseIdx nb kb0 s' = kb → s' = step) := by
  have hinj : ∀ s1 s2 : Nat, s1 < nb → s2 < nb →
      kPhaseIdx nb kb0 s1 = kPhaseIdx nb kb0 s2 → s1 = s2 := by
    intro s1 s2 hs1 hs2 heq
    have := congrArg (kPhaseInv nb kb0) heq
    rwa [k_phase_left_inv nb kb0 s1 hnb hs1, k_phase_left_inv nb kb0 s2 hnb hs2] at this
  refine ⟨hinj, ?_⟩
  intro kb hkb
  have hstep_lt : kPhaseInv nb kb0 kb < nb := Nat.mod_lt _ hnb
  have hhit : kPhaseIdx nb kb0 (kPhaseInv nb kb0 kb) = kb :=
    k_phase_right_inv nb kb0 kb hnb hkb
  refine ⟨kPhaseInv nb kb0 kb, hstep_lt, hhit, ?_⟩
  intro s' hs' hhit'
  exact hinj s' (kPhaseInv nb kb0 kb) hs' hstep_lt (by rw [hhit', hhit])

/-! ## 2. Dedicated `d_verify_splitk_tickets_` Non-Aliasing & Slot-Bound Invariants -/

def kMaxVerifyRows : Nat := 16
def kVerifyHeads : Nat := 32
def kVerifyTicketSlots : Nat := 512
def kTicketElemBytes : Nat := 4
def kVerifyTicketBytes : Nat := 2048

def ticketSlot (row head : Nat) : Nat :=
  row * kVerifyHeads + head

def nextTicketCount (nSplits old : Nat) : Nat :=
  if old + 1 = nSplits then 0 else old + 1

/-- 5. Dedicated `d_verify_splitk_tickets_` footprint is exact: 16 rows × 32 heads = 512 slots,
    512 × 4 bytes = 2048 bytes. -/
theorem verify_tickets_footprint_exact :
    kMaxVerifyRows * kVerifyHeads = kVerifyTicketSlots ∧
      kVerifyTicketSlots * kTicketElemBytes = kVerifyTicketBytes ∧
      kVerifyTicketBytes = 2048 := by
  decide

/-- 6. Every `(row, head)` with `row < 16` and `head < 32` maps injectively to a ticket slot
    `< 512` whose 4-byte word lies strictly inside the 2048-byte `d_verify_splitk_tickets_` buffer. -/
theorem verify_ticket_slot_bounded_and_injective (r1 h1 r2 h2 : Nat)
    (hr1 : r1 < kMaxVerifyRows) (hh1 : h1 < kVerifyHeads)
    (_hr2 : r2 < kMaxVerifyRows) (hh2 : h2 < kVerifyHeads) :
    let s1 := ticketSlot r1 h1
    let s2 := ticketSlot r2 h2
    s1 < kVerifyTicketSlots ∧
      s1 * kTicketElemBytes + kTicketElemBytes ≤ kVerifyTicketBytes ∧
      (s1 = s2 → r1 = r2 ∧ h1 = h2) := by
  unfold ticketSlot kMaxVerifyRows kVerifyHeads kVerifyTicketSlots kTicketElemBytes kVerifyTicketBytes at *
  dsimp only
  omega

/-- 7. Non-aliasing: whenever the 2048-byte `d_verify_splitk_tickets_` allocation and
    `d_q8_splitk_ws_` are non-overlapping intervals, no ticket byte address aliases any
    Q8 split-K workspace byte address. -/
theorem verify_tickets_disjoint_from_q8_splitk_ws
    (ticketBase wsBase wsBytes tAddr wAddr : Nat)
    (hdisj : ticketBase + kVerifyTicketBytes ≤ wsBase ∨ wsBase + wsBytes ≤ ticketBase)
    (ht : ticketBase ≤ tAddr ∧ tAddr < ticketBase + kVerifyTicketBytes)
    (hw : wsBase ≤ wAddr ∧ wAddr < wsBase + wsBytes) :
    tAddr ≠ wAddr := by
  unfold kVerifyTicketBytes at hdisj ht
  omega

/-- 8. Self-rearming ticket counter stays strictly within `[0, nSplits)` and wraps to `0`
    on the final (`nSplits`-th) split arrival. -/
theorem verify_tickets_rearm_cycle_exact (nSplits old : Nat)
    (hn : 0 < nSplits) (hold : old < nSplits) :
    nextTicketCount nSplits old < nSplits ∧
      (old + 1 = nSplits → nextTicketCount nSplits old = 0) ∧
      (old + 1 < nSplits → nextTicketCount nSplits old = old + 1) := by
  unfold nextTicketCount
  split <;> omega

/-! ## 3. Adaptive Draft Width (`B8` / `B16`) x Split-K Single-Launch Grid Bounds -/

def kDraftWidthB8 : Nat := 8
def kDraftWidthB16 : Nat := 16

def isAdaptiveDraftWidth (w : Nat) : Prop :=
  w = kDraftWidthB8 ∨ w = kDraftWidthB16

/-- 9. Both adaptive draft widths (`B8` = 8, `B16` = 16) fit inside the 512-slot
    `d_verify_splitk_tickets_` buffer (`B8` uses 256 slots = 1024 B, `B16` uses 512 slots = 2048 B). -/
theorem adaptive_draft_width_b8_b16_bounds (w : Nat) (hw : isAdaptiveDraftWidth w) :
    kDraftWidthB8 ≤ w ∧
      w ≤ kDraftWidthB16 ∧
      w * kVerifyHeads ≤ kVerifyTicketSlots ∧
      w * kVerifyHeads * kTicketElemBytes ≤ kVerifyTicketBytes := by
  unfold isAdaptiveDraftWidth kDraftWidthB8 kDraftWidthB16 kVerifyHeads kVerifyTicketSlots kTicketElemBytes kVerifyTicketBytes at *
  cases hw with
  | inl h => subst h; omega
  | inr h => subst h; omega

/-- 10. Single-launch adaptive draft-width × Split-K grid index
    `cta = (split * w + row) * 32 + head` stays strictly within `nSplits * w * 32`
    and uniquely recovers `(split, row, head)` via div/mod. -/
theorem splitk_single_launch_grid_bounds
    (w nSplits split row head : Nat)
    (hw : isAdaptiveDraftWidth w)
    (hsplit : split < nSplits)
    (hrow : row < w)
    (hhead : head < kVerifyHeads) :
    let cta := (split * w + row) * kVerifyHeads + head
    cta < nSplits * w * kVerifyHeads ∧
      cta % kVerifyHeads = head ∧
      (cta / kVerifyHeads) % w = row ∧
      (cta / kVerifyHeads) / w = split := by
  unfold isAdaptiveDraftWidth kDraftWidthB8 kDraftWidthB16 kVerifyHeads at *
  dsimp only
  cases hw with
  | inl h =>
    subst h
    have hmul : (split + 1) * 8 ≤ nSplits * 8 := Nat.mul_le_mul_right 8 hsplit
    rw [Nat.add_mul, Nat.one_mul] at hmul
    have hmul2 : (split * 8 + row + 1) * 32 ≤ (nSplits * 8) * 32 :=
      Nat.mul_le_mul_right 32 (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hmul2
    omega
  | inr h =>
    subst h
    have hmul : (split + 1) * 16 ≤ nSplits * 16 := Nat.mul_le_mul_right 16 hsplit
    rw [Nat.add_mul, Nat.one_mul] at hmul
    have hmul2 : (split * 16 + row + 1) * 32 ≤ (nSplits * 16) * 32 :=
      Nat.mul_le_mul_right 32 (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hmul2
    omega

/-- 11. Split-K ceiling chunk partition covers every K-block `kb < nb` in a unique split
    `s = kb / chunk < nSplits` with zero gaps and zero overlaps. -/
theorem splitk_chunk_partition_complete (nb nSplits kb : Nat)
    (hn : 0 < nSplits) (hkb : kb < nb) :
    let chunk := (nb + nSplits - 1) / nSplits
    let owner := kb / chunk
    0 < chunk ∧
      nb ≤ nSplits * chunk ∧
      owner < nSplits ∧
      owner * chunk ≤ kb ∧
      kb < (owner + 1) * chunk := by
  dsimp only
  have hdm : nSplits * ((nb + nSplits - 1) / nSplits) +
      (nb + nSplits - 1) % nSplits = nb + nSplits - 1 :=
    Nat.div_add_mod (nb + nSplits - 1) nSplits
  have hmod : (nb + nSplits - 1) % nSplits < nSplits :=
    Nat.mod_lt (nb + nSplits - 1) hn
  have hcov : nb ≤ nSplits * ((nb + nSplits - 1) / nSplits) := by
    omega
  have hpos : 0 < (nb + nSplits - 1) / nSplits := by
    have h1 : 1 ≤ (nb + nSplits - 1) / nSplits :=
      (Nat.le_div_iff_mul_le hn).2 (by omega)
    omega
  have hkb_lt : kb < nSplits * ((nb + nSplits - 1) / nSplits) :=
    Nat.lt_of_lt_of_le hkb hcov
  have howner : kb / ((nb + nSplits - 1) / nSplits) < nSplits := by
    rw [Nat.div_lt_iff_lt_mul hpos]
    exact hkb_lt
  have hkb_dm : ((nb + nSplits - 1) / nSplits) * (kb / ((nb + nSplits - 1) / nSplits)) +
      kb % ((nb + nSplits - 1) / nSplits) = kb :=
    Nat.div_add_mod kb ((nb + nSplits - 1) / nSplits)
  have hkb_mod : kb % ((nb + nSplits - 1) / nSplits) < (nb + nSplits - 1) / nSplits :=
    Nat.mod_lt kb hpos
  have hlo : (kb / ((nb + nSplits - 1) / nSplits)) * ((nb + nSplits - 1) / nSplits) ≤ kb := by
    have hcomm : (kb / ((nb + nSplits - 1) / nSplits)) * ((nb + nSplits - 1) / nSplits) =
        ((nb + nSplits - 1) / nSplits) * (kb / ((nb + nSplits - 1) / nSplits)) :=
      Nat.mul_comm _ _
    omega
  have hhi : kb < (kb / ((nb + nSplits - 1) / nSplits) + 1) * ((nb + nSplits - 1) / nSplits) := by
    have hsucc : (kb / ((nb + nSplits - 1) / nSplits) + 1) * ((nb + nSplits - 1) / nSplits) =
        (kb / ((nb + nSplits - 1) / nSplits)) * ((nb + nSplits - 1) / nSplits) +
        (nb + nSplits - 1) / nSplits := by
      rw [Nat.add_mul, Nat.one_mul]
    have hcomm : (kb / ((nb + nSplits - 1) / nSplits)) * ((nb + nSplits - 1) / nSplits) =
        ((nb + nSplits - 1) / nSplits) * (kb / ((nb + nSplits - 1) / nSplits)) :=
      Nat.mul_comm _ _
    omega
  exact ⟨hpos, hcov, howner, hlo, hhi⟩

/-- 12. Fused single-launch Split-K (1 launch/layer) strictly saves `nLayers` kernel launches
    per verify step compared to two-pass Split-K + separate reduce (2 launches/layer). -/
theorem splitk_single_launch_saves_launches (nLayers : Nat) (hL : 0 < nLayers) :
    let singlePass := nLayers * 1
    let twoPass := nLayers * 2
    singlePass < twoPass ∧ twoPass - singlePass = nLayers := by
  dsimp only
  omega

/-! ## 4. `POST /tokenize` & `/detokenize` Input-Cap and Roundtrip Length Bounds -/

def kHttpMaxBodyBytes : Nat := 4194304
def kMaxTokenizeOutput : Nat := 1048576

/-- 13. `POST /tokenize` input-cap enforcement prevents `uint32_t` length overflow and bounds
    null-terminated allocation to `4,194,305` bytes. -/
theorem tokenize_input_cap_enforced (inputLen maxBytes : Nat)
    (hcap : inputLen ≤ maxBytes) (hmax : maxBytes ≤ kHttpMaxBodyBytes) :
    inputLen ≤ kHttpMaxBodyBytes ∧
      inputLen < 2^32 ∧
      inputLen + 1 ≤ kHttpMaxBodyBytes + 1 := by
  unfold kHttpMaxBodyBytes at *
  omega

/-- 14. `POST /tokenize` output token count stays bounded by `min inputLen maxTokens` whenever
    each emitted token covers at least 1 input byte and output is capped by `maxTokens`. -/
theorem tokenize_output_token_bound (inputLen tokCount maxTokens : Nat)
    (hbytes : tokCount ≤ inputLen)
    (hmaxTok : tokCount ≤ maxTokens)
    (hcap : inputLen ≤ kHttpMaxBodyBytes) :
    tokCount ≤ Nat.min inputLen maxTokens ∧
      tokCount ≤ kHttpMaxBodyBytes ∧
      tokCount * 4 ≤ 4 * maxTokens := by
  dsimp only [Nat.min_def, kHttpMaxBodyBytes] at *
  split <;> omega

/-- 15. `POST /detokenize` input-cap enforcement: at most `1,048,576` tokens (4 B each) fits
    within the 4 MiB HTTP body limit with zero `uint32_t` overflow. -/
theorem detokenize_input_cap_enforced (tokCount : Nat) (hcap : tokCount ≤ kMaxTokenizeOutput) :
    tokCount * 4 ≤ kHttpMaxBodyBytes ∧
      tokCount * 4 < 2^32 ∧
      kMaxTokenizeOutput * 4 = kHttpMaxBodyBytes := by
  unfold kMaxTokenizeOutput kHttpMaxBodyBytes at *
  omega

/-- Total byte length of a list of tokenized byte chunks. -/
def chunkTotalLen : List (List Nat) → Nat
  | [] => 0
  | c :: cs => c.length + chunkTotalLen cs

/-- Concatenate tokenized byte chunks back into the flat byte stream (model of `/detokenize`). -/
def detokenizeChunks : List (List Nat) → List Nat
  | [] => []
  | c :: cs => c ++ detokenizeChunks cs

/-- 16. Exact roundtrip length conservation for `POST /tokenize` + `/detokenize`:
    detokenizing a list of non-empty token byte chunks yields exact length equal to the
    sum of chunk lengths, and the token count never exceeds the total byte length. -/
theorem tokenize_detokenize_roundtrip_length_bound (chunks : List (List Nat))
    (hnonempty : ∀ c ∈ chunks, 1 ≤ c.length) :
    (detokenizeChunks chunks).length = chunkTotalLen chunks ∧
      chunks.length ≤ (detokenizeChunks chunks).length := by
  induction chunks with
  | nil => simp [detokenizeChunks, chunkTotalLen]
  | cons c cs ih =>
    have hc : 1 ≤ c.length := hnonempty c (by simp)
    have hcs : ∀ x ∈ cs, 1 ≤ x.length := fun x hx => hnonempty x (by simp [hx])
    have ⟨ih_eq, ih_le⟩ := ih hcs
    simp only [detokenizeChunks, chunkTotalLen, List.length_append, List.length_cons]
    omega

end StrataSpeedQualityS11P48
