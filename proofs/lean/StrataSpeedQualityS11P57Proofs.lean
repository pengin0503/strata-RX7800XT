-- Wave s11p57: Formal Verification of GSQ-RCO 14-Type Mixed-Precision GGUF Support
-- Target: ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF on RX 7800 XT (gfx1101, 16 GiB VRAM)
-- Pure Core Lean 4 (0 imports, 0 sorry, 0 admit, 0 axiom, 0 warnings).

namespace StrataSpeedQualityS11P57

inductive GsqType where
  | iq1_s
  | iq1_m
  | iq2_xxs
  | q2_0
  | iq2_xs
  | iq2_s
  | q2_k
  | iq3_xxs
  | iq3_s
  | q3_k
  | iq4_xs
  | q4_k
  | q5_k
  | q6_k
deriving DecidableEq, Repr

def gsqQk : GsqType → Nat
  | .q2_0 => 64
  | _     => 256

def gsqBlockBytes : GsqType → Nat
  | .iq1_s   => 50
  | .iq1_m   => 56
  | .iq2_xxs => 66
  | .q2_0    => 18
  | .iq2_xs  => 74
  | .iq2_s   => 82
  | .q2_k    => 84
  | .iq3_xxs => 98
  | .iq3_s   => 110
  | .q3_k    => 110
  | .iq4_xs  => 136
  | .q4_k    => 144
  | .q5_k    => 176
  | .q6_k    => 210

def allGsqTypes : List GsqType :=
  [ .iq1_s, .iq1_m, .iq2_xxs, .q2_0, .iq2_xs, .iq2_s, .q2_k,
    .iq3_xxs, .iq3_s, .q3_k, .iq4_xs, .q4_k, .q5_k, .q6_k ]

def gsqRowBytes (t : GsqType) (k : Nat) : Nat :=
  (k / gsqQk t) * gsqBlockBytes t

def embdVramBytes (cpuResident : Bool) (bytes : Nat) : Nat :=
  if cpuResident then 0 else bytes

def clampSoftcap (cap x : Int) : Int :=
  if x < -cap then -cap else if x > cap then cap else x

def resolveGsqRcoHip (envEnabled : Bool) : Bool :=
  false || envEnabled

-- 1. Exact IQ1_S block spec (qk=256, 50 B)
theorem gsq_iq1_s_spec : gsqQk .iq1_s = 256 ∧ gsqBlockBytes .iq1_s = 50 :=
  ⟨rfl, rfl⟩

-- 2. Exact IQ1_M block spec (qk=256, 56 B)
theorem gsq_iq1_m_spec : gsqQk .iq1_m = 256 ∧ gsqBlockBytes .iq1_m = 56 :=
  ⟨rfl, rfl⟩

-- 3. Exact IQ2_XXS block spec (qk=256, 66 B)
theorem gsq_iq2_xxs_spec : gsqQk .iq2_xxs = 256 ∧ gsqBlockBytes .iq2_xxs = 66 :=
  ⟨rfl, rfl⟩

-- 4. Exact Q2_0 block spec (qk=64, 18 B)
theorem gsq_q2_0_spec : gsqQk .q2_0 = 64 ∧ gsqBlockBytes .q2_0 = 18 :=
  ⟨rfl, rfl⟩

-- 5. Exact IQ2_XS block spec (qk=256, 74 B)
theorem gsq_iq2_xs_spec : gsqQk .iq2_xs = 256 ∧ gsqBlockBytes .iq2_xs = 74 :=
  ⟨rfl, rfl⟩

-- 6. Exact IQ2_S block spec (qk=256, 82 B)
theorem gsq_iq2_s_spec : gsqQk .iq2_s = 256 ∧ gsqBlockBytes .iq2_s = 82 :=
  ⟨rfl, rfl⟩

-- 7. Exact Q2_K block spec (qk=256, 84 B)
theorem gsq_q2_k_spec : gsqQk .q2_k = 256 ∧ gsqBlockBytes .q2_k = 84 :=
  ⟨rfl, rfl⟩

-- 8. Exact IQ4_XS block spec (qk=256, 136 B)
theorem gsq_iq4_xs_spec : gsqQk .iq4_xs = 256 ∧ gsqBlockBytes .iq4_xs = 136 :=
  ⟨rfl, rfl⟩

-- 9. Zero-tail divisibility across all Muse Glimmer 1.5-30B dimensions (6656, 19968, 4096, 256)
theorem gsq_glimmer_dims_mod_qk (t : GsqType) :
    6656 % gsqQk t = 0 ∧ 19968 % gsqQk t = 0 ∧ 4096 % gsqQk t = 0 ∧ 256 % gsqQk t = 0 := by
  cases t <;> decide

-- 10. All 14 GSQ-RCO block byte sizes are even (2-byte safe row alignment)
theorem gsq_block_bytes_even (t : GsqType) : gsqBlockBytes t % 2 = 0 := by
  cases t <;> decide

-- 11. Exact row division reconstructs K when K % qk == 0
theorem gsq_row_bytes_exact_div (t : GsqType) (k : Nat) (h : k % gsqQk t = 0) :
    (k / gsqQk t) * gsqQk t = k := by
  cases t <;> (simp [gsqQk] at h ⊢; omega)

-- 12. 14-type GSQ-RCO dispatch list has exact length 14
theorem gsq_dispatch_list_len_14 : allGsqTypes.length = 14 :=
  rfl

-- 13. Every GsqType is covered by the 14-type dispatch table
theorem gsq_dispatch_complete (t : GsqType) : t ∈ allGsqTypes := by
  cases t <;> simp [allGsqTypes]

-- 14. Every GSQ-RCO spec has strictly positive qk and block_bytes
theorem gsq_all_specs_nonzero (t : GsqType) : 0 < gsqQk t ∧ 0 < gsqBlockBytes t := by
  cases t <;> decide

-- 15. Every GSQ-RCO type yields strictly positive row_bytes at Glimmer hidden_size=6656
theorem gsq_row_bytes_nonzero_for_glimmer_hidden (t : GsqType) : 0 < gsqRowBytes t 6656 := by
  cases t <;> decide

-- 16. CPU-resident BF16 token_embd contributes exactly 0 bytes to GPU VRAM
theorem token_embd_cpu_resident_zero_vram (vramOther embdBytes : Nat) :
    embdVramBytes true embdBytes = 0 ∧ vramOther + embdVramBytes true embdBytes = vramOther :=
  ⟨rfl, by simp [embdVramBytes]⟩

-- 17. RX 7800 XT 16 GiB VRAM headroom for GSQ-RCO-IQ3_XXS (9.94 GB) + DFlash-2 Q4_K (1.65 GB)
theorem rx7800xt_16gib_vram_headroom :
    9940000000 + 1650000000 < 17179869184 ∧
    17179869184 - (9940000000 + 1650000000) = 5589869184 := by
  omega

-- 18. IQ4_XS / IQ3_S / Q3_K LM-Head K % 256 == 0 exact block count invariant
theorem lmhead_256_block_count_exact (t : GsqType) (K : Nat)
    (ht : t = .iq4_xs ∨ t = .iq3_s ∨ t = .q3_k) (hpos : 0 < K) (hmod : K % 256 = 0) :
    gsqQk t = 256 ∧ 256 * (K / 256) = K ∧ 1 ≤ K / 256 := by
  rcases ht with rfl | rfl | rfl <;>
    (have hdiv := Nat.div_add_mod K 256; exact ⟨rfl, by omega, by omega⟩)

-- 19. LM-Head softcap output is strictly bounded in [-cap, +cap] for cap >= 0
theorem lmhead_softcap_bounded (cap x : Int) (hcap : 0 ≤ cap) :
    -cap ≤ clampSoftcap cap x ∧ clampSoftcap cap x ≤ cap := by
  unfold clampSoftcap
  by_cases h1 : x < -cap <;> by_cases h2 : x > cap <;> simp [h1, h2] <;> omega

-- 20. Experimental GSQ-RCO HIP paths are strictly opt-in (default OFF)
theorem gsq_rco_hip_opt_in_default_off (hasEnvOne : Bool) :
    resolveGsqRcoHip hasEnvOne = hasEnvOne ∧ resolveGsqRcoHip false = false :=
  ⟨by cases hasEnvOne <;> rfl, rfl⟩

end StrataSpeedQualityS11P57
