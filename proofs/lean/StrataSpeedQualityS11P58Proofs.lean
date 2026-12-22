/-
  StrataSpeedQualityS11P58Proofs.lean
  Wave s11p58: Full End-to-End GPU Wave32 GSQ-RCO Mixed-Precision Execution,
  Quantized LM-Head Fused Softcap+Argmax, Per-Tensor Tile16 Repack & Sibling Fusion
  Guards, and CPU-Resident BF16 token_embd 0-VRAM Wiring for
  ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF on RX 7800 XT (gfx1101, 16 GiB).

  Pure Core Lean 4: 0 imports, 0 sorry, 0 admit, 0 axiom, 0 warnings.
  20 formal theorems covering all Wave s11p58 invariants.
-/

namespace StrataSpeedQualityS11P58

/-- Canonical GGML quantization types used in GSQ-RCO 14-type mixed precision. -/
inductive GgmlType14 : Type where
  | iq1_s   -- 19 (256, 50 B)
  | iq1_m   -- 29 (256, 56 B)
  | iq2_xxs -- 16 (256, 66 B)
  | q2_0    -- 42 (64,  18 B)
  | iq2_xs  -- 17 (256, 74 B)
  | iq2_s   -- 22 (256, 82 B)
  | q2_k    -- 10 (256, 84 B)
  | iq3_xxs -- 18 (256, 98 B)
  | iq3_s   -- 21 (256, 110 B)
  | q3_k    -- 11 (256, 110 B)
  | iq4_xs  -- 23 (256, 136 B)
  | q4_k    -- 12 (256, 144 B)
  | q5_k    -- 13 (256, 176 B)
  | q6_k    -- 14 (256, 210 B)
  deriving DecidableEq, Repr

/-- Canonical GGML raw numeric ID for each of the 14 GSQ-RCO types. -/
def ggmlRawId : GgmlType14 -> Nat
  | .iq1_s   => 19
  | .iq1_m   => 29
  | .iq2_xxs => 16
  | .q2_0    => 42
  | .iq2_xs  => 17
  | .iq2_s   => 22
  | .q2_k    => 10
  | .iq3_xxs => 18
  | .iq3_s   => 21
  | .q3_k    => 11
  | .iq4_xs  => 23
  | .q4_k    => 12
  | .q5_k    => 13
  | .q6_k    => 14

/-- Complete list of all 14 GSQ-RCO types. -/
def allGsqRco14 : List GgmlType14 :=
  [ .iq1_s, .iq1_m, .iq2_xxs, .q2_0, .iq2_xs, .iq2_s, .q2_k,
    .iq3_xxs, .iq3_s, .q3_k, .iq4_xs, .q4_k, .q5_k, .q6_k ]

/-- The 8 newly added low-bit / mixed GSQ-RCO types dispatched by Wave32 HIP kernels. -/
def wave32Unified8 : List GgmlType14 :=
  [ .q2_0, .q2_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq1_s, .iq1_m, .iq4_xs ]

/-- Predicate: does `launch_gsq_rco_gemv_wave32` have a dedicated Wave32 HIP kernel? -/
def hasWave32GsqKernel : GgmlType14 -> Bool
  | .q2_0    => true
  | .q2_k    => true
  | .iq2_xxs => true
  | .iq2_xs  => true
  | .iq2_s   => true
  | .iq1_s   => true
  | .iq1_m   => true
  | .iq4_xs  => true
  | _        => false

/-- Per-tensor Tile16 SOA repack eligibility: ONLY IQ3_XXS (18) and Q4_K (12). -/
def tile16RepackEligible : GgmlType14 -> Bool
  | .iq3_xxs => true
  | .q4_k    => true
  | _        => false

/-- Per-tensor sibling fusion guard for FFN Gate+Up (both must be equal and IQ3_XXS=18). -/
def canFuseFfnGateUp (qGate qUp : Nat) : Bool :=
  (qGate == 18) && (qUp == 18)

/-- Per-tensor sibling fusion guard for Attention Q+Gate & K+V (Q==Gate==18, K==V==8). -/
def canFuseQkvGate (qQ qGate qK qV : Nat) : Bool :=
  (qQ == 18) && (qGate == 18) && (qK == 8) && (qV == 8)

/-- Align `x` up to a 128-byte boundary. -/
def align128 (x : Nat) : Nat :=
  ((x + 127) / 128) * 128

/-- Streaming load plan VRAM contribution of a tensor: 0 when `cpuResident = true`. -/
def tensorVramBytes (cpuResident : Bool) (repackedBytes : Nat) : Nat :=
  if cpuResident then 0 else repackedBytes

/-- LM-Head Wave32 tile count `ceil(V / tileN)`. -/
def lmheadTileCount (V tileN : Nat) : Nat :=
  (V + tileN - 1) / tileN

/-- LM-Head partial reduction buffer bytes (`M * numTiles * 8`). -/
def lmheadPartialBytes (M V tileN : Nat) : Nat :=
  M * lmheadTileCount V tileN * 8

/-- LM-Head full FP32 logits buffer bytes (`M * V * 4`). -/
def lmheadFullFp32Bytes (M V : Nat) : Nat :=
  M * V * 4

/-- Quantized LM-Head block bytes for Q4_K, IQ4_XS, IQ3_S, Q3_K. -/
inductive LmHeadQuant : Type where
  | q4_k
  | iq4_xs
  | iq3_s
  | q3_k
  deriving DecidableEq, Repr

def lmheadBlockBytes : LmHeadQuant -> Nat
  | .q4_k   => 144
  | .iq4_xs => 136
  | .iq3_s  => 110
  | .q3_k   => 110

def lmheadRowBytes (q : LmHeadQuant) (K : Nat) : Nat :=
  (K / 256) * lmheadBlockBytes q

/-- Strict exact-"1" opt-in parser (default OFF on None or any string other than "1"). -/
def parseStrictOptIn (envVal : Option String) : Bool :=
  match envVal with
  | some "1" => true
  | _        => false

-- ============================================================================
-- Theorems 1-4: Per-Tensor Mixed-Qtype Sibling Fusion Guards
-- ============================================================================

/-- Theorem 1: FFN Gate+Up fusion is allowed iff both gate and up are IQ3_XXS (18). -/
theorem fused_gate_up_iff (qGate qUp : Nat) :
    canFuseFfnGateUp qGate qUp = true <-> (qGate = 18 /\ qUp = 18) := by
  unfold canFuseFfnGateUp
  simp [Bool.and_eq_true, beq_iff_eq]

/-- Theorem 2: FFN Gate+Up fusion rejects mismatched quantization types (e.g. IQ3_XXS vs IQ2_S). -/
theorem fused_gate_up_rejects_mismatch :
    canFuseFfnGateUp 18 22 = false /\ canFuseFfnGateUp 22 18 = false /\ canFuseFfnGateUp 21 21 = false := by
  decide

/-- Theorem 3: QKV+Gate fusion is allowed iff Q=Gate=18 (IQ3_XXS) and K=V=8 (Q8_0). -/
theorem fused_qkv_gate_iff (qQ qGate qK qV : Nat) :
    canFuseQkvGate qQ qGate qK qV = true <-> (qQ = 18 /\ qGate = 18 /\ qK = 8 /\ qV = 8) := by
  unfold canFuseQkvGate
  simp [Bool.and_eq_true, beq_iff_eq, and_assoc]

/-- Theorem 4: QKV+Gate fusion rejects non-Q8_0 K or V projections (e.g. Q4_K or IQ4_XS). -/
theorem fused_qkv_gate_rejects_non_q8_kv :
    canFuseQkvGate 18 18 12 8 = false /\ canFuseQkvGate 18 18 8 23 = false := by
  decide

-- ============================================================================
-- Theorems 5-7: Per-Tensor Tile16 SOA Repack Eligibility
-- ============================================================================

/-- Theorem 5: Tile16 repack is enabled iff the tensor type is IQ3_XXS or Q4_K. -/
theorem tile16_repack_iff_iq3xxs_or_q4k (t : GgmlType14) :
    tile16RepackEligible t = true <-> (t = .iq3_xxs \/ t = .q4_k) := by
  cases t <;> simp [tile16RepackEligible]

/-- Theorem 6: Eligible Tile16 raw GGML type IDs are strictly 18 (IQ3_XXS) and 12 (Q4_K). -/
theorem tile16_repack_raw_ids :
    ggmlRawId .iq3_xxs = 18 /\ ggmlRawId .q4_k = 12 := by
  decide

/-- Theorem 7: Exactly 12 of the 14 GSQ-RCO types pass through Tile16 repack untouched. -/
theorem tile16_passthrough_count_12 :
    (allGsqRco14.filter (fun t => !tile16RepackEligible t)).length = 12 := by
  decide

-- ============================================================================
-- Theorems 8-9: Unified Wave32 GSQ-RCO Dispatch Completeness
-- ============================================================================

/-- Theorem 8: The unified Wave32 GSQ-RCO dispatcher covers exactly 8 low-bit/mixed types. -/
theorem wave32_unified_len_8 :
    wave32Unified8.length = 8 := by
  decide

/-- Theorem 9: Every type in `wave32Unified8` has `hasWave32GsqKernel = true` and `tile16RepackEligible = false`. -/
theorem wave32_unified_complete :
    wave32Unified8.all (fun t => hasWave32GsqKernel t && !tile16RepackEligible t) = true := by
  decide

-- ============================================================================
-- Theorems 10-11: Streaming Load Plan CPU-Resident token_embd & 128B Alignment
-- ============================================================================

/-- Theorem 10: CPU-resident token_embd contributes 0 B to GPU VRAM, preserving total VRAM = restVram. -/
theorem cpu_embd_vram_zero_and_total (embdBytes restVram : Nat) :
    tensorVramBytes true embdBytes = 0 /\
    tensorVramBytes true embdBytes + restVram = restVram := by
  simp [tensorVramBytes]

/-- Theorem 11: `align128 x` is always a multiple of 128 and satisfies `x <= align128 x < x + 128`. -/
theorem align128_preserves_mod_and_bound (x : Nat) :
    align128 x % 128 = 0 /\ x <= align128 x /\ align128 x < x + 128 := by
  unfold align128
  omega

-- ============================================================================
-- Theorems 12-13: LM-Head Wave32 Tile Count & Exact 32x Traffic Reduction
-- ============================================================================

/-- Theorem 12: For Muse Glimmer V=202,048 and tileN=64, `lmheadTileCount = 3157` (exact divisor). -/
theorem lmhead_wave32_tile_count_exact :
    lmheadTileCount 202048 64 = 3157 /\ 3157 * 64 = 202048 := by
  decide

/-- Theorem 13: Partial buffer is 404,096 B vs 12,931,072 B full FP32 logits (exact 32x reduction). -/
theorem lmhead_partial_bytes_and_32x_reduction :
    lmheadPartialBytes 16 202048 64 = 404096 /\
    lmheadFullFp32Bytes 16 202048 = 12931072 /\
    32 * lmheadPartialBytes 16 202048 64 = lmheadFullFp32Bytes 16 202048 := by
  decide

-- ============================================================================
-- Theorems 14-18: Quantized LM-Head Row Bytes & K%256==0 at H=6656
-- ============================================================================

/-- Theorem 14: IQ4_XS LM-Head row bytes at H=6656 is 3,536 B (26 * 136). -/
theorem lmhead_row_bytes_h6656_iq4_xs :
    lmheadRowBytes .iq4_xs 6656 = 3536 := by
  decide

/-- Theorem 15: IQ3_S LM-Head row bytes at H=6656 is 2,860 B (26 * 110). -/
theorem lmhead_row_bytes_h6656_iq3_s :
    lmheadRowBytes .iq3_s 6656 = 2860 := by
  decide

/-- Theorem 16: Q3_K LM-Head row bytes at H=6656 is 2,860 B (26 * 110). -/
theorem lmhead_row_bytes_h6656_q3_k :
    lmheadRowBytes .q3_k 6656 = 2860 := by
  decide

/-- Theorem 17: Q4_K LM-Head row bytes at H=6656 is 3,744 B (26 * 144). -/
theorem lmhead_row_bytes_h6656_q4_k :
    lmheadRowBytes .q4_k 6656 = 3744 := by
  decide

/-- Theorem 18: H=6656 is an exact multiple of 256 (26 super-blocks, remainder 0). -/
theorem lmhead_k256_exact_blocks :
    6656 % 256 = 0 /\ 6656 / 256 = 26 := by
  decide

-- ============================================================================
-- Theorems 19-20: Opt-In Default-OFF & Safe Fallback Invariants
-- ============================================================================

/-- Theorem 19: STRATA_GLIMMER_EMBD_CPU defaults OFF and only accepts exact "1". -/
theorem embd_cpu_opt_in_default_off :
    parseStrictOptIn none = false /\
    parseStrictOptIn (some "") = false /\
    parseStrictOptIn (some "0") = false /\
    parseStrictOptIn (some "true") = false /\
    parseStrictOptIn (some "1") = true := by
  decide

/-- Theorem 20: STRATA_GLIMMER_GSQ_RCO_MIXED defaults OFF and rejects truthy aliases ("yes", "2"). -/
theorem gsq_rco_mixed_opt_in_default_off :
    parseStrictOptIn none = false /\
    parseStrictOptIn (some "yes") = false /\
    parseStrictOptIn (some "2") = false /\
    parseStrictOptIn (some "1") = true := by
  decide

end StrataSpeedQualityS11P58
