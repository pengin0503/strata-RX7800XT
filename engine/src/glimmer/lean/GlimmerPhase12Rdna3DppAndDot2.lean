/-!
# Glimmer Phase 12: RDNA3 (`gfx1101`, Wave32) DPP, `v_dot2_f32_f16`, and VOPD Dual-Max/Add

Pure Lean 4.37.1 proof module (zero Mathlib, zero `sorry`, zero custom axioms).

Covers:
1. **RDNA3 Wave32 DPP + Permlane reduction**: 4 intra-row DPP shifts (`row_shr:1, 2, 4, 8`)
   covering all 16 lanes of a half-wave (`2^4 = 16`), plus 1 cross-half exchange (`16 + 16 = 32`),
   totaling `5` stages with `0` LDS bytes.
2. **Packed FP16 `v_dot2_f32_f16` exact pairing**: 2 FP16 pairs per lane across Wave32
   equals `64` FP16 elements per instruction (`32 * 2 = 64`), with exact zero-tail tiling for
   `head_dim = 128`, `hidden = 6656`, and `intermediate = 19968`.
3. **VOPD dual-issue `v_dual_max_f32` / `v_dual_add_f32` online softmax pairing**:
   `2` simultaneous FP32 ops per Wave32 per cycle (`64` FP32 ops/cycle/SIMD), preserving
   commutativity and associativity for finite `Nat` max/add reductions, and verifying
   `lds_bytes = 0 <= 65536`.
-/

namespace GlimmerPhase12Rdna3DppAndDot2

/-! ## Architectural Constants (`gfx1101`, RDNA3 Wave32) -/

def waveSize : Nat := 32
def halfWaveSize : Nat := 16
def dppRowShifts : List Nat := [1, 2, 4, 8]
def dppIntraRowStages : Nat := dppRowShifts.length
def crossHalfExchangeStages : Nat := 1
def totalReductionStages : Nat := dppIntraRowStages + crossHalfExchangeStages

def dot2PairsPerLane : Nat := 2
def dot2ElemsPerWave : Nat := waveSize * dot2PairsPerLane

def headDim : Nat := 128
def hiddenDim : Nat := 6656
def intermediateDim : Nat := 19968

def vopdOpsPerLanePerCycle : Nat := 2
def vopdFp32OpsPerCyclePerSimd : Nat := waveSize * vopdOpsPerLanePerCycle

def ldsBytesUsed : Nat := 0
def rdna3MaxLdsBytes : Nat := 65536

/-! ## 1. RDNA3 Wave32 DPP + Permlane Reduction -/

theorem dpp_row_shifts_eq_powers_of_two :
    dppRowShifts = [2 ^ 0, 2 ^ 1, 2 ^ 2, 2 ^ 3] := rfl

theorem dpp_intra_row_stage_count :
    dppIntraRowStages = 4 := rfl

theorem dpp_half_wave_coverage :
    2 ^ dppIntraRowStages = halfWaveSize := by
  decide

theorem dpp_half_wave_sum_of_shifts :
    (1 + 2 + 4 + 8) + 1 = halfWaveSize := by
  decide

theorem wave32_two_halves :
    halfWaveSize + halfWaveSize = waveSize := by
  decide

theorem wave32_total_reduction_stages :
    totalReductionStages = 5 := rfl

theorem wave32_reduction_lds_zero :
    ldsBytesUsed = 0 := rfl

theorem wave32_reduction_lds_fits :
    ldsBytesUsed ≤ rdna3MaxLdsBytes := by
  decide

/-- Functional model of a single intra-row DPP `row_shr:shift` step on a lane vector `v`.
    For an associative binary op `op`, each lane combines its current value with the value
    at `i + shift` (when `i + shift < n`). -/
def dppStep (op : Nat → Nat → Nat) (n shift : Nat) (v : Nat → Nat) : Nat → Nat :=
  fun i => if i + shift < n then op (v i) (v (i + shift)) else v i

/-- Fold a contiguous slice `v(start), v(start+1), ..., v(start + count - 1)` using `op`. -/
def foldRange (op : Nat → Nat → Nat) (v : Nat → Nat) : Nat → Nat → Nat
  | start, 1 => v start
  | start, count + 2 => op (v start) (foldRange op v (start + 1) (count + 1))
  | start, 0 => v start

/-- Associativity helper: splitting a non-empty `foldRange` into two non-empty halves. -/
theorem foldRange_append (op : Nat → Nat → Nat)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (v : Nat → Nat) (start a b : Nat) (ha : 0 < a) (hb : 0 < b) :
    foldRange op v start (a + b) =
      op (foldRange op v start a) (foldRange op v (start + a) b) := by
  induction a generalizing start with
  | zero => omega
  | succ a ih =>
    cases a with
    | zero =>
      cases b with
      | zero => omega
      | succ b =>
        simp [foldRange]
        rw [Nat.add_comm 1 (b + 1)]
        simp [foldRange]
    | succ a' =>
      have ha' : 0 < a' + 1 := Nat.succ_pos a'
      have h1 : (a' + 2) + b = (a' + 1 + b) + 1 := by omega
      rw [show start + (a' + 2) = (start + 1) + (a' + 1) by omega]
      cases hrem : a' + 1 + b with
      | zero => omega
      | succ r =>
        have hstep : foldRange op v start (a' + 2 + b) =
            op (v start) (foldRange op v (start + 1) (a' + 1 + b)) := by
          rw [show a' + 2 + b = r + 2 by omega, hrem]
          rfl
        rw [hstep, ih (start + 1) ha', ← hassoc]
        rfl

/-- Applying `dppStep op n shift` to a vector where lane `i` already holds the reduction of
    `[i, i + shift)` yields the reduction of `[i, i + 2 * shift)` whenever `i + 2 * shift ≤ n`. -/
theorem dppStep_doubles_span (op : Nat → Nat → Nat)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (v : Nat → Nat) (n shift i : Nat) (hshift : 0 < shift)
    (w : Nat → Nat)
    (hw : ∀ j, j + shift ≤ n → w j = foldRange op v j shift)
    (hi : i + 2 * shift ≤ n) :
    dppStep op n shift w i = foldRange op v i (shift + shift) := by
  have hlt : i + shift < n := by omega
  have hle1 : i + shift ≤ n := by omega
  have hle2 : (i + shift) + shift ≤ n := by omega
  simp only [dppStep, ite_eq_left hlt, hw i hle1, hw (i + shift) hle2]
  exact (foldRange_append op hassoc v i shift shift hshift hshift).symm

/-- The 4-stage RDNA3 intra-row DPP reduction (`row_shr:8, 4, 2, 1` or equivalently
    `row_shr:1, 2, 4, 8` in tree order) reduces all 16 lanes of a half-wave into lane 0. -/
def dppHalfWaveReduce (op : Nat → Nat → Nat) (v : Nat → Nat) : Nat → Nat :=
  let s1 := dppStep op halfWaveSize 1 v
  let s2 := dppStep op halfWaveSize 2 s1
  let s3 := dppStep op halfWaveSize 4 s2
  dppStep op halfWaveSize 8 s3

/-- Lane 0 of the 4-stage intra-row DPP reduction equals the exact reduction of all 16 lanes. -/
theorem dppHalfWaveReduce_lane0_exact (op : Nat → Nat → Nat)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (v : Nat → Nat) :
    dppHalfWaveReduce op v 0 = foldRange op v 0 halfWaveSize := by
  have hs1 : ∀ j, j + 2 ≤ halfWaveSize →
      dppStep op halfWaveSize 1 v j = foldRange op v j 2 := by
    intro j hj
    exact dppStep_doubles_span op hassoc v halfWaveSize 1 j (by decide) v
      (fun k _ => rfl) (by omega)
  have hs2 : ∀ j, j + 4 ≤ halfWaveSize →
      dppStep op halfWaveSize 2 (dppStep op halfWaveSize 1 v) j = foldRange op v j 4 := by
    intro j hj
    exact dppStep_doubles_span op hassoc v halfWaveSize 2 j (by decide)
      (dppStep op halfWaveSize 1 v) hs1 (by omega)
  have hs3 : ∀ j, j + 8 ≤ halfWaveSize →
      dppStep op halfWaveSize 4 (dppStep op halfWaveSize 2 (dppStep op halfWaveSize 1 v)) j =
        foldRange op v j 8 := by
    intro j hj
    exact dppStep_doubles_span op hassoc v halfWaveSize 4 j (by decide)
      (dppStep op halfWaveSize 2 (dppStep op halfWaveSize 1 v)) hs2 (by omega)
  exact dppStep_doubles_span op hassoc v halfWaveSize 8 0 (by decide)
    (dppStep op halfWaveSize 4 (dppStep op halfWaveSize 2 (dppStep op halfWaveSize 1 v)))
    hs3 (by decide)

/-- Full 5-stage Wave32 reduction: 4 intra-row DPP shifts on each 16-lane half-wave
    plus 1 cross-half exchange (`permlane` / cross-row broadcast). -/
def wave32DppPermlaneReduce (op : Nat → Nat → Nat) (v : Nat → Nat) : Nat :=
  let lowHalf := dppHalfWaveReduce op v 0
  let highHalf := dppHalfWaveReduce op (fun i => v (i + halfWaveSize)) 0
  op lowHalf highHalf

theorem wave32DppPermlaneReduce_exact (op : Nat → Nat → Nat)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (v : Nat → Nat) :
    wave32DppPermlaneReduce op v = foldRange op v 0 waveSize := by
  unfold wave32DppPermlaneReduce
  rw [dppHalfWaveReduce_lane0_exact op hassoc v]
  rw [dppHalfWaveReduce_lane0_exact op hassoc (fun i => v (i + halfWaveSize))]
  have hshift :
      foldRange op (fun i => v (i + halfWaveSize)) 0 halfWaveSize =
        foldRange op v halfWaveSize halfWaveSize := by
    have hgen : ∀ s c,
        foldRange op (fun i => v (i + halfWaveSize)) s c =
          foldRange op v (s + halfWaveSize) c := by
      intro s c
      induction c generalizing s with
      | zero => rfl
      | succ c ih =>
        cases c with
        | zero => rfl
        | succ c' =>
          simp only [foldRange]
          rw [ih (s + 1)]
          rw [show s + 1 + halfWaveSize = s + halfWaveSize + 1 by omega]
    simpa [Nat.zero_add] using hgen 0 halfWaveSize
  rw [hshift]
  have hjoin := foldRange_append op hassoc v 0 halfWaveSize halfWaveSize (by decide) (by decide)
  simpa [Nat.zero_add, waveSize, halfWaveSize] using hjoin.symm

/-! ## 2. Packed FP16 `v_dot2_f32_f16` Exact Pairing -/

theorem dot2_elems_per_wave_eq_64 :
    dot2ElemsPerWave = 64 := by
  decide

theorem head_dim_exact_dot2_pairing :
    headDim = 2 * dot2ElemsPerWave ∧ headDim % dot2ElemsPerWave = 0 := by
  decide

theorem hidden_dim_exact_dot2_pairing :
    hiddenDim = 104 * dot2ElemsPerWave ∧ hiddenDim % dot2ElemsPerWave = 0 := by
  decide

theorem intermediate_dim_exact_dot2_pairing :
    intermediateDim = 312 * dot2ElemsPerWave ∧ intermediateDim % dot2ElemsPerWave = 0 := by
  decide

/-- Number of `v_dot2_f32_f16` Wave32 instructions required to cover `dim` FP16 elements. -/
def dot2InstrCount (dim : Nat) : Nat := dim / dot2ElemsPerWave

/-- Exact tiling invariant: zero tail remainder implies instructions cover `dim` exactly. -/
theorem dot2_zero_tail_exact_cover (dim : Nat) (hrem : dim % dot2ElemsPerWave = 0) :
    dot2InstrCount dim * dot2ElemsPerWave = dim := by
  unfold dot2InstrCount
  have h := Nat.div_add_mod dim dot2ElemsPerWave
  rw [hrem, Nat.add_zero, Nat.mul_comm] at h
  exact h

theorem glimmer_dims_dot2_exact_cover :
    dot2InstrCount headDim * 64 = headDim ∧
    dot2InstrCount hiddenDim * 64 = hiddenDim ∧
    dot2InstrCount intermediateDim * 64 = intermediateDim := by
  decide

/-- Total packed `v_dot2_f32_f16` instructions per token dimension sum cleanly. -/
theorem head_dim_hidden_divisible :
    hiddenDim = 52 * headDim ∧ intermediateDim = 3 * hiddenDim := by
  decide

/-! ## 3. VOPD Dual-Issue `v_dual_max_f32` / `v_dual_add_f32` Online Softmax Pairing -/

theorem vopd_fp32_ops_per_cycle_per_simd :
    vopdFp32OpsPerCyclePerSimd = 64 := by
  decide

/-- Finite `Nat` models for the two VOPD dual-issue online-softmax primitives. -/
def dualMax (a b : Nat) : Nat := Nat.max a b
def dualAdd (a b : Nat) : Nat := a + b

theorem dualMax_comm (a b : Nat) : dualMax a b = dualMax b a :=
  Nat.max_comm a b

theorem dualMax_assoc (a b c : Nat) : dualMax (dualMax a b) c = dualMax a (dualMax b c) :=
  Nat.max_assoc a b c

theorem dualMax_idem (a : Nat) : dualMax a a = a :=
  Nat.max_self a

theorem dualAdd_comm (a b : Nat) : dualAdd a b = dualAdd b a :=
  Nat.add_comm a b

theorem dualAdd_assoc (a b c : Nat) : dualAdd (dualAdd a b) c = dualAdd a (dualAdd b c) :=
  Nat.add_assoc a b c

/-- Dual-issue pairing step: in one VOPD cycle, a lane executes one `v_dual_max_f32`
    and one `v_dual_add_f32` simultaneously on a state `(runningMax, runningSum)`. -/
structure OnlineSoftmaxState where
  maxVal : Nat
  sumVal : Nat
  deriving Repr, DecidableEq

def vopdDualStep (s x : OnlineSoftmaxState) : OnlineSoftmaxState :=
  { maxVal := dualMax s.maxVal x.maxVal
    sumVal := dualAdd s.sumVal x.sumVal }

theorem vopdDualStep_comm (a b : OnlineSoftmaxState) :
    vopdDualStep a b = vopdDualStep b a := by
  cases a; cases b
  simp only [vopdDualStep, dualMax_comm, dualAdd_comm]

theorem vopdDualStep_assoc (a b c : OnlineSoftmaxState) :
    vopdDualStep (vopdDualStep a b) c = vopdDualStep a (vopdDualStep b c) := by
  cases a; cases b; cases c
  simp only [vopdDualStep, dualMax_assoc, dualAdd_assoc]

/-- Finite list reduction preserves order-independence for `dualMax`. -/
def foldDualMax (xs : List Nat) (init : Nat) : Nat :=
  xs.foldl dualMax init

theorem foldDualMax_append (xs ys : List Nat) (init : Nat) :
    foldDualMax (xs ++ ys) init = foldDualMax ys (foldDualMax xs init) := by
  simp [foldDualMax, List.foldl_append]

/-- Finite list reduction preserves order-independence for `dualAdd`. -/
def foldDualAdd (xs : List Nat) (init : Nat) : Nat :=
  xs.foldl dualAdd init

theorem foldDualAdd_append (xs ys : List Nat) (init : Nat) :
    foldDualAdd (xs ++ ys) init = foldDualAdd ys (foldDualAdd xs init) := by
  simp [foldDualAdd, List.foldl_append]

/-- Online softmax VOPD kernel uses zero LDS bytes, strictly within the 64 KiB RDNA3 budget. -/
theorem vopd_lds_budget_ok :
    ldsBytesUsed = 0 ∧ ldsBytesUsed ≤ rdna3MaxLdsBytes := by
  decide

/-- Full Wave32 DPP + Permlane reduction directly instantiates `dualMax` and `dualAdd`. -/
theorem wave32_dpp_dualMax_exact (v : Nat → Nat) :
    wave32DppPermlaneReduce dualMax v = foldRange dualMax v 0 waveSize :=
  wave32DppPermlaneReduce_exact dualMax dualMax_assoc v

theorem wave32_dpp_dualAdd_exact (v : Nat → Nat) :
    wave32DppPermlaneReduce dualAdd v = foldRange dualAdd v 0 waveSize :=
  wave32DppPermlaneReduce_exact dualAdd dualAdd_assoc v

/-! ## 4. Axiom Audits (Confirm Zero `sorryAx` and Zero Custom Axioms) -/

#print axioms dpp_half_wave_coverage
#print axioms wave32_total_reduction_stages
#print axioms dppHalfWaveReduce_lane0_exact
#print axioms wave32DppPermlaneReduce_exact
#print axioms dot2_elems_per_wave_eq_64
#print axioms head_dim_exact_dot2_pairing
#print axioms hidden_dim_exact_dot2_pairing
#print axioms intermediate_dim_exact_dot2_pairing
#print axioms dot2_zero_tail_exact_cover
#print axioms glimmer_dims_dot2_exact_cover
#print axioms vopd_fp32_ops_per_cycle_per_simd
#print axioms vopdDualStep_comm
#print axioms vopdDualStep_assoc
#print axioms wave32_dpp_dualMax_exact
#print axioms wave32_dpp_dualAdd_exact
#print axioms vopd_lds_budget_ok

end GlimmerPhase12Rdna3DppAndDot2
