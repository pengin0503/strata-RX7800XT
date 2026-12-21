/-
  Track 5 Lean 4 Formal Verification (pure core Lean 4; zero sorry, zero warnings, zero extra axioms)
  Verified properties for RDNA3 (gfx1101, RX 7800 XT) 32 MiB Infinity Cache (MALL)
  2D tile swizzle (`swizzle_mall_tile_2d`) and exact inverse (`unswizzle_mall_tile_2d`).
-/

namespace Rx7800xtMallSwizzle

/-- Effective height of a strip starting at `firstPidM`, clamped for tail groups. -/
def groupSizeM (firstPidM tilesM groupM : Nat) : Nat :=
  min (tilesM - firstPidM) groupM

/-- Forward 2D MALL strip swizzle: maps `linearId ∈ [0, tilesM * tilesN)` to `(tileM, tileN)`. -/
def swizzle (linearId tilesM tilesN groupM : Nat) : Nat × Nat :=
  let numInGroup := groupM * tilesN
  let groupId := linearId / numInGroup
  let firstPidM := groupId * groupM
  let gSize := groupSizeM firstPidM tilesM groupM
  let localId := linearId % numInGroup
  (firstPidM + (localId % gSize), localId / gSize)

/-- Inverse 2D MALL strip swizzle: maps `(tileM, tileN)` back to `linearId`. -/
def unswizzle (tileM tileN tilesM tilesN groupM : Nat) : Nat :=
  let groupId := tileM / groupM
  let firstPidM := groupId * groupM
  let gSize := groupSizeM firstPidM tilesM groupM
  let mInGroup := tileM % groupM
  let numInGroup := groupM * tilesN
  groupId * numInGroup + tileN * gSize + mInGroup

private theorem first_pid_lt_tiles_m
    (linearId tilesM tilesN groupM : Nat)
    (hl : linearId < tilesM * tilesN) :
    (linearId / (groupM * tilesN)) * groupM < tilesM := by
  have hle : (linearId / (groupM * tilesN)) * (groupM * tilesN) ≤ linearId :=
    Nat.div_mul_le_self linearId (groupM * tilesN)
  have hmul : (linearId / (groupM * tilesN)) * groupM * tilesN < tilesM * tilesN := by
    have : (linearId / (groupM * tilesN)) * groupM * tilesN =
           (linearId / (groupM * tilesN)) * (groupM * tilesN) :=
      Nat.mul_assoc _ _ _
    omega
  exact Nat.lt_of_mul_lt_mul_right hmul

private theorem group_size_pos
    (linearId tilesM tilesN groupM : Nat)
    (hg : 0 < groupM) (hl : linearId < tilesM * tilesN) :
    0 < groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM := by
  have hfirst : (linearId / (groupM * tilesN)) * groupM < tilesM :=
    first_pid_lt_tiles_m linearId tilesM tilesN groupM hl
  unfold groupSizeM
  exact Nat.lt_min.mpr ⟨Nat.sub_pos_of_lt hfirst, hg⟩

private theorem local_id_lt_group_area
    (linearId tilesM tilesN groupM : Nat)
    (hg : 0 < groupM) (hn : 0 < tilesN) (hl : linearId < tilesM * tilesN) :
    let numInGroup := groupM * tilesN
    let firstPidM := (linearId / numInGroup) * groupM
    let gSize := groupSizeM firstPidM tilesM groupM
    linearId % numInGroup < gSize * tilesN := by
  dsimp only
  have hnum_pos : 0 < groupM * tilesN := Nat.mul_pos hg hn
  have hmod_lt : linearId % (groupM * tilesN) < groupM * tilesN :=
    Nat.mod_lt linearId hnum_pos
  have hdiv_mod : (linearId / (groupM * tilesN)) * (groupM * tilesN) +
      linearId % (groupM * tilesN) = linearId := by
    have h := Nat.div_add_mod linearId (groupM * tilesN)
    rw [Nat.mul_comm] at h
    exact h
  unfold groupSizeM
  by_cases hfull : groupM ≤ tilesM - (linearId / (groupM * tilesN)) * groupM
  · rw [Nat.min_eq_right hfull]
    exact hmod_lt
  · have htail : tilesM - (linearId / (groupM * tilesN)) * groupM ≤ groupM := by omega
    rw [Nat.min_eq_left htail]
    have hfirst : (linearId / (groupM * tilesN)) * groupM < tilesM :=
      first_pid_lt_tiles_m linearId tilesM tilesN groupM hl
    have hsplit : (linearId / (groupM * tilesN)) * groupM * tilesN +
        (tilesM - (linearId / (groupM * tilesN)) * groupM) * tilesN = tilesM * tilesN := by
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hfirst)]
    have hassoc : (linearId / (groupM * tilesN)) * groupM * tilesN =
        (linearId / (groupM * tilesN)) * (groupM * tilesN) :=
      Nat.mul_assoc _ _ _
    omega

/-- Bounds theorem: `swizzle` always outputs `tileM < tilesM` and `tileN < tilesN`,
    including for non-divisible tail groups. -/
theorem swizzle_bounds
    (linearId tilesM tilesN groupM : Nat)
    (_hm : 0 < tilesM) (hn : 0 < tilesN) (hg : 0 < groupM)
    (hl : linearId < tilesM * tilesN) :
    (swizzle linearId tilesM tilesN groupM).1 < tilesM ∧
    (swizzle linearId tilesM tilesN groupM).2 < tilesN := by
  unfold swizzle
  dsimp only
  have hfirst : (linearId / (groupM * tilesN)) * groupM < tilesM :=
    first_pid_lt_tiles_m linearId tilesM tilesN groupM hl
  have hgpos : 0 < groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM :=
    group_size_pos linearId tilesM tilesN groupM hg hl
  constructor
  · have hmod : linearId % (groupM * tilesN) %
        groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM <
        groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM :=
      Nat.mod_lt _ hgpos
    have hle_rem : groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM ≤
        tilesM - (linearId / (groupM * tilesN)) * groupM :=
      Nat.min_le_left _ _
    omega
  · have harea : linearId % (groupM * tilesN) <
        groupSizeM ((linearId / (groupM * tilesN)) * groupM) tilesM groupM * tilesN :=
      local_id_lt_group_area linearId tilesM tilesN groupM hg hn hl
    exact Nat.div_lt_of_lt_mul harea

/-- Bounds theorem for the inverse: `unswizzle` always maps valid `(tileM, tileN)` back into
    `[0, tilesM * tilesN)`. -/
theorem unswizzle_bounds
    (tileM tileN tilesM tilesN groupM : Nat)
    (hmt : tileM < tilesM) (hnt : tileN < tilesN) (hg : 0 < groupM) :
    unswizzle tileM tileN tilesM tilesN groupM < tilesM * tilesN := by
  unfold unswizzle
  dsimp only
  let groupId := tileM / groupM
  let firstPidM := groupId * groupM
  let gSize := groupSizeM firstPidM tilesM groupM
  let mInGroup := tileM % groupM
  change groupId * (groupM * tilesN) + tileN * gSize + mInGroup < tilesM * tilesN
  have hdiv_mod : firstPidM + mInGroup = tileM := by
    have h := Nat.div_add_mod tileM groupM
    rw [Nat.mul_comm] at h
    exact h
  have hm_lt_g : mInGroup < groupM := Nat.mod_lt tileM hg
  have hm_lt_rem : mInGroup < tilesM - firstPidM := by omega
  have hm_lt_gsize : mInGroup < gSize :=
    Nat.lt_min.mpr ⟨hm_lt_rem, hm_lt_g⟩
  have hlocal_lt : tileN * gSize + mInGroup < gSize * tilesN := by
    have hstep : (tileN + 1) * gSize ≤ tilesN * gSize :=
      Nat.mul_le_mul_right gSize hnt
    have hcomm : tilesN * gSize = gSize * tilesN := Nat.mul_comm _ _
    have hadd : (tileN + 1) * gSize = tileN * gSize + gSize := Nat.succ_mul tileN gSize
    omega
  have hle_sum : firstPidM + gSize ≤ tilesM := by
    have hmin : gSize ≤ tilesM - firstPidM := Nat.min_le_left _ _
    omega
  have hgroup_bound : groupId * (groupM * tilesN) + gSize * tilesN ≤ tilesM * tilesN := by
    have hassoc : groupId * (groupM * tilesN) = firstPidM * tilesN :=
      (Nat.mul_assoc groupId groupM tilesN).symm
    rw [hassoc, ← Nat.add_mul]
    exact Nat.mul_le_mul_right tilesN hle_sum
  omega

/-- Left-inverse theorem: `unswizzle (swizzle linearId) = linearId`. -/
theorem unswizzle_swizzle
    (linearId tilesM tilesN groupM : Nat)
    (_hm : 0 < tilesM) (_hn : 0 < tilesN) (hg : 0 < groupM)
    (hl : linearId < tilesM * tilesN) :
    let coord := swizzle linearId tilesM tilesN groupM
    unswizzle coord.1 coord.2 tilesM tilesN groupM = linearId := by
  dsimp only [swizzle, unswizzle]
  let numInGroup := groupM * tilesN
  let groupId := linearId / numInGroup
  let firstPidM := groupId * groupM
  let gSize := groupSizeM firstPidM tilesM groupM
  let localId := linearId % numInGroup
  have hmod_lt_g : localId % gSize < groupM := by
    have hgpos : 0 < gSize := group_size_pos linearId tilesM tilesN groupM hg hl
    have h1 : localId % gSize < gSize := Nat.mod_lt localId hgpos
    have h2 : gSize ≤ groupM := Nat.min_le_right _ _
    omega
  have hgid_eq : (firstPidM + localId % gSize) / groupM = groupId := by
    have h1 : (localId % gSize + groupId * groupM) / groupM =
        (localId % gSize) / groupM + groupId := Nat.add_mul_div_right _ _ hg
    have h2 : (localId % gSize) / groupM = 0 := Nat.div_eq_of_lt hmod_lt_g
    have hswap : firstPidM + localId % gSize = localId % gSize + groupId * groupM :=
      Nat.add_comm _ _
    rw [hswap, h1, h2, Nat.zero_add]
  have hming_eq : (firstPidM + localId % gSize) % groupM = localId % gSize := by
    have h1 : (localId % gSize + groupId * groupM) % groupM =
        (localId % gSize) % groupM := Nat.add_mul_mod_self_right _ _ _
    have h2 : (localId % gSize) % groupM = localId % gSize := Nat.mod_eq_of_lt hmod_lt_g
    have hswap : firstPidM + localId % gSize = localId % gSize + groupId * groupM :=
      Nat.add_comm _ _
    rw [hswap, h1, h2]
  change (firstPidM + localId % gSize) / groupM * numInGroup +
      (localId / gSize) * groupSizeM ((firstPidM + localId % gSize) / groupM * groupM) tilesM groupM +
      (firstPidM + localId % gSize) % groupM = linearId
  rw [hgid_eq, hming_eq]
  change groupId * numInGroup + (localId / gSize) * gSize + (localId % gSize) = linearId
  have hlocal_recon : (localId / gSize) * gSize + (localId % gSize) = localId := by
    have h := Nat.div_add_mod localId gSize
    rw [Nat.mul_comm] at h
    exact h
  have hlin_recon : groupId * numInGroup + localId = linearId := by
    have h := Nat.div_add_mod linearId numInGroup
    rw [Nat.mul_comm] at h
    exact h
  omega

/-- Right-inverse theorem: `swizzle (unswizzle (tileM, tileN)) = (tileM, tileN)`. -/
theorem swizzle_unswizzle
    (tileM tileN tilesM tilesN groupM : Nat)
    (hmt : tileM < tilesM) (hnt : tileN < tilesN) (hg : 0 < groupM) :
    swizzle (unswizzle tileM tileN tilesM tilesN groupM) tilesM tilesN groupM =
      (tileM, tileN) := by
  dsimp only [swizzle, unswizzle]
  let numInGroup := groupM * tilesN
  let groupId := tileM / groupM
  let firstPidM := groupId * groupM
  let gSize := groupSizeM firstPidM tilesM groupM
  let mInGroup := tileM % groupM
  let localId := tileN * gSize + mInGroup
  have hdiv_mod : firstPidM + mInGroup = tileM := by
    have h := Nat.div_add_mod tileM groupM
    rw [Nat.mul_comm] at h
    exact h
  have hm_lt_g : mInGroup < groupM := Nat.mod_lt tileM hg
  have hm_lt_rem : mInGroup < tilesM - firstPidM := by omega
  have hm_lt_gsize : mInGroup < gSize :=
    Nat.lt_min.mpr ⟨hm_lt_rem, hm_lt_g⟩
  have hlocal_lt_num : localId < numInGroup := by
    have hg_le : gSize ≤ groupM := Nat.min_le_right _ _
    have hstep : (tileN + 1) * gSize ≤ tilesN * gSize :=
      Nat.mul_le_mul_right gSize hnt
    have hle_num : tilesN * gSize ≤ numInGroup := by
      have hcomm : tilesN * gSize ≤ tilesN * groupM := Nat.mul_le_mul_left tilesN hg_le
      have hswap : tilesN * groupM = numInGroup := Nat.mul_comm tilesN groupM
      omega
    have hadd : (tileN + 1) * gSize = tileN * gSize + gSize := Nat.succ_mul tileN gSize
    omega
  have hgid_eq : (groupId * numInGroup + localId) / numInGroup = groupId := by
    have hnum_pos : 0 < numInGroup := Nat.mul_pos hg (Nat.lt_of_le_of_lt (Nat.zero_le tileN) hnt)
    have h1 : (localId + groupId * numInGroup) / numInGroup =
        localId / numInGroup + groupId := Nat.add_mul_div_right _ _ hnum_pos
    have h2 : localId / numInGroup = 0 := Nat.div_eq_of_lt hlocal_lt_num
    rw [Nat.add_comm] at h1
    omega
  have hloc_eq : (groupId * numInGroup + localId) % numInGroup = localId := by
    have h1 : (localId + groupId * numInGroup) % numInGroup =
        localId % numInGroup := Nat.add_mul_mod_self_right _ _ _
    have h2 : localId % numInGroup = localId := Nat.mod_eq_of_lt hlocal_lt_num
    rw [Nat.add_comm] at h1
    omega
  have hgpos : 0 < gSize := Nat.lt_of_le_of_lt (Nat.zero_le mInGroup) hm_lt_gsize
  have hloc_mod : localId % gSize = mInGroup := by
    have h1 : (mInGroup + tileN * gSize) % gSize = mInGroup % gSize :=
      Nat.add_mul_mod_self_right _ _ _
    have h2 : mInGroup % gSize = mInGroup := Nat.mod_eq_of_lt hm_lt_gsize
    have hswap : localId = mInGroup + tileN * gSize := Nat.add_comm _ _
    rw [hswap, h1, h2]
  have hloc_div : localId / gSize = tileN := by
    have h1 : (mInGroup + tileN * gSize) / gSize = mInGroup / gSize + tileN :=
      Nat.add_mul_div_right _ _ hgpos
    have h2 : mInGroup / gSize = 0 := Nat.div_eq_of_lt hm_lt_gsize
    have hswap : localId = mInGroup + tileN * gSize := Nat.add_comm _ _
    rw [hswap, h1, h2, Nat.zero_add]
  have hlin_assoc : groupId * numInGroup + tileN * gSize + mInGroup =
      groupId * numInGroup + localId := Nat.add_assoc _ _ _
  change ((groupId * numInGroup + tileN * gSize + mInGroup) / numInGroup * groupM +
            (groupId * numInGroup + tileN * gSize + mInGroup) % numInGroup %
              groupSizeM ((groupId * numInGroup + tileN * gSize + mInGroup) / numInGroup * groupM) tilesM groupM,
          (groupId * numInGroup + tileN * gSize + mInGroup) % numInGroup /
            groupSizeM ((groupId * numInGroup + tileN * gSize + mInGroup) / numInGroup * groupM) tilesM groupM) =
         (tileM, tileN)
  rw [hlin_assoc, hgid_eq, hloc_eq]
  change (firstPidM + localId % gSize, localId / gSize) = (tileM, tileN)
  rw [hloc_mod, hloc_div, hdiv_mod]

/-- Injectivity of `swizzle` on `[0, tilesM * tilesN)`. -/
theorem swizzle_injective
    (a b tilesM tilesN groupM : Nat)
    (hm : 0 < tilesM) (hn : 0 < tilesN) (hg : 0 < groupM)
    (ha : a < tilesM * tilesN) (hb : b < tilesM * tilesN)
    (heq : swizzle a tilesM tilesN groupM = swizzle b tilesM tilesN groupM) :
    a = b := by
  have h1 := unswizzle_swizzle a tilesM tilesN groupM hm hn hg ha
  have h2 := unswizzle_swizzle b tilesM tilesN groupM hm hn hg hb
  rw [heq] at h1
  omega

/-- Surjectivity of `swizzle` onto `[0, tilesM) × [0, tilesN)`. -/
theorem swizzle_surjective
    (tileM tileN tilesM tilesN groupM : Nat)
    (hmt : tileM < tilesM) (hnt : tileN < tilesN) (hg : 0 < groupM) :
    ∃ linearId, linearId < tilesM * tilesN ∧
      swizzle linearId tilesM tilesN groupM = (tileM, tileN) := by
  refine ⟨unswizzle tileM tileN tilesM tilesN groupM, ?_, ?_⟩
  · exact unswizzle_bounds tileM tileN tilesM tilesN groupM hmt hnt hg
  · exact swizzle_unswizzle tileM tileN tilesM tilesN groupM hmt hnt hg

/-- Full bijection package combining bounds, left/right inverse, injectivity, and surjectivity. -/
theorem swizzle_is_bijection
    (tilesM tilesN groupM : Nat)
    (hm : 0 < tilesM) (hn : 0 < tilesN) (hg : 0 < groupM) :
    (∀ id < tilesM * tilesN,
      (swizzle id tilesM tilesN groupM).1 < tilesM ∧
      (swizzle id tilesM tilesN groupM).2 < tilesN) ∧
    (∀ a < tilesM * tilesN, ∀ b < tilesM * tilesN,
      swizzle a tilesM tilesN groupM = swizzle b tilesM tilesN groupM → a = b) ∧
    (∀ m < tilesM, ∀ n < tilesN,
      ∃ id < tilesM * tilesN, swizzle id tilesM tilesN groupM = (m, n)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro id hid
    exact swizzle_bounds id tilesM tilesN groupM hm hn hg hid
  · intro a ha b hb heq
    exact swizzle_injective a b tilesM tilesN groupM hm hn hg ha hb heq
  · intro m hm' n hn'
    exact swizzle_surjective m n tilesM tilesN groupM hm' hn' hg

/-- Concrete sanity checks for prime/non-divisible shapes including
    vocab sizes V = 202035 and V = 248320 (tile_n = 128). -/
theorem concrete_v202035_check :
    let tilesN := (202035 + 127) / 128  -- 1579
    let tilesM := 13
    let groupM := 4
    let c := swizzle (tilesM * tilesN - 1) tilesM tilesN groupM
    c.1 < tilesM ∧ c.2 < tilesN ∧
    unswizzle c.1 c.2 tilesM tilesN groupM = tilesM * tilesN - 1 := by
  decide

theorem concrete_v248320_check :
    let tilesN := (248320 + 127) / 128  -- 1940
    let tilesM := 17
    let groupM := 8
    let c := swizzle (tilesM * tilesN - 1) tilesM tilesN groupM
    c.1 < tilesM ∧ c.2 < tilesN ∧
    unswizzle c.1 c.2 tilesM tilesN groupM = tilesM * tilesN - 1 := by
  decide

end Rx7800xtMallSwizzle
