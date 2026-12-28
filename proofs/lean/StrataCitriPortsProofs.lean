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

end StrataCitriPorts
