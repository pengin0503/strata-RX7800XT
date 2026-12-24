/-
  StrataPort0241Proofs.lean
  Hardware-free Lean 4 formal verification of key invariants ported from Strata 0.2.41
  onto pengin0503/strata-RX7800XT (base 2b98220d, RX 7800 XT gfx1101 / ROCm 10.2).
  Zero external imports, zero sorry / admit / axiom.
-/

namespace StrataPort0241

/-- Track 3 (#abc8b28a): NemoChonk GDP Householder-3 QKV projection dimensions. -/
def kGdpNumQkHeads : Nat := 24
def kGdpNumVHeads : Nat := 24
def kGdpQkDim : Nat := 128
def kGdpVDim : Nat := 64
def kGdpHouseholderOrder : Nat := 3

def kGdpQProjDim : Nat := kGdpNumQkHeads * kGdpQkDim
def kGdpKProjDim : Nat := kGdpHouseholderOrder * kGdpNumQkHeads * kGdpQkDim
def kGdpVProjDim : Nat := kGdpHouseholderOrder * kGdpNumVHeads * kGdpVDim
def kGdpQkvProjDim : Nat := kGdpQProjDim + kGdpKProjDim + kGdpVProjDim

theorem gdp_qkv_proj_dim_exact : kGdpQkvProjDim = 16896 := by rfl

theorem gdp_qkv_proj_dim_components :
    kGdpQProjDim = 3072 ∧ kGdpKProjDim = 9216 ∧ kGdpVProjDim = 4608 := by
  decide

theorem gdp_qkv_exceeds_old_buggy_width : kGdpQkvProjDim > 7680 ∧ kGdpQkvProjDim > 11264 := by
  decide

/-- Track 2 (#bdb4da43): CompactSam geometric capacity doubling stays bounded by max_cap. -/
def samNextCap (cap req maxCap : Nat) : Nat :=
  Nat.min maxCap (Nat.max (cap * 2) req)

theorem sam_next_cap_le_max (cap req maxCap : Nat) :
    samNextCap cap req maxCap ≤ maxCap := by
  unfold samNextCap
  exact Nat.min_le_left _ _

theorem sam_next_cap_covers_req (cap req maxCap : Nat) (h : req ≤ maxCap) :
    req ≤ samNextCap cap req maxCap := by
  unfold samNextCap
  apply Nat.le_min.mpr
  exact ⟨h, Nat.le_max_right _ _⟩

theorem sam_next_cap_doubles_when_below_max (cap req maxCap : Nat) (h : cap * 2 ≤ maxCap) :
    cap * 2 ≤ samNextCap cap req maxCap := by
  unfold samNextCap
  apply Nat.le_min.mpr
  exact ⟨h, Nat.le_max_left _ _⟩

/-- Track 2 (#55033e3b): 7 DFlash proposals yield exact 8-row verify width (0 waste rows). -/
def kHeadTileRows8 : Nat := 8
def kDraftK7 : Nat := 7

theorem dflash_7_proposals_exact_8_row_tile :
    kDraftK7 + 1 = kHeadTileRows8 ∧ (kDraftK7 + 1) % kHeadTileRows8 = 0 := by
  decide

/-- Track 3 (#10876): Fast-link (>= 20 GB/s) AMD HIP CPU-expert calibration policy. -/
structure CpuExpertPolicy where
  calibrate : Bool
  disableCpu : Bool
  deriving DecidableEq

def decideCpuExpertPolicy (linkGbps : Nat) (cpuExplicit envDisable : Bool) : CpuExpertPolicy :=
  if cpuExplicit || linkGbps < 20 then
    { calibrate := false, disableCpu := false }
  else if !envDisable then
    { calibrate := true, disableCpu := false }
  else
    { calibrate := false, disableCpu := true }

theorem fast_link_rx7800xt_calibrates_by_default :
    decideCpuExpertPolicy 24 false false = { calibrate := true, disableCpu := false } := by
  rfl

theorem fast_link_env_disable_turns_off_cpu :
    decideCpuExpertPolicy 24 false true = { calibrate := false, disableCpu := true } := by
  rfl

theorem policy_never_both_calibrates_and_disables (g : Nat) (e d : Bool) :
    ¬ ((decideCpuExpertPolicy g e d).calibrate = true ∧
       (decideCpuExpertPolicy g e d).disableCpu = true) := by
  unfold decideCpuExpertPolicy
  cases e <;> cases d <;> by_cases h : g < 20 <;> simp [h]

/-- Track 5 (#11104): Mid-PCIe (10..19 GB/s) requires 1.5x ratio (scaled by 10: 10*link >= 15*cpu). -/
def midPciePureDma (link10 cpu10 : Nat) : Bool :=
  decide (link10 * 10 ≥ 15 * cpu10)

theorem mid_pcie_competitive_cpu_stays_hybrid :
    midPciePureDma 127 110 = false := by
  decide

theorem mid_pcie_slow_cpu_switches_to_dma :
    midPciePureDma 135 50 = true := by
  decide

end StrataPort0241
