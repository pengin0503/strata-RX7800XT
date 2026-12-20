/-!
# GlimmerQuantAndRepack

Machine-verified Lean 4 proofs (pure Lean 4 core — no Mathlib, zero `sorry`,
zero custom `axiom`) for Meta Muse Glimmer 1.5 30B quantization and repacking
invariants, matching:
  - `glimmer_turboquant_kv.hpp`
  - `glimmer_trellis_dequant.hpp`
  - `glimmer_weight_repacker.hpp`
-/

namespace GlimmerQuantAndRepack

/-!
## 1. TurboQuant 2-bit & 3-bit Packing Bijectivity
-/

/-- Pack four 2-bit Lloyd-Max indices (`Fin 4`) into a single byte (`UInt8`). -/
def pack4x2 (a b c d : Fin 4) : UInt8 :=
  UInt8.ofNat (a.val ||| (b.val <<< 2) ||| (c.val <<< 4) ||| (d.val <<< 6))

/-- Unpack a single byte (`UInt8`) into four 2-bit Lloyd-Max indices (`Fin 4`). -/
def unpack4x2 (x : UInt8) : Fin 4 × Fin 4 × Fin 4 × Fin 4 :=
  ( ⟨x.toNat &&& 3, Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , ⟨(x.toNat >>> 2) &&& 3, Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , ⟨(x.toNat >>> 4) &&& 3, Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , ⟨(x.toNat >>> 6) &&& 3, Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩ )

private theorem unpack4x2_pack4x2_aux :
    ∀ a b c d : Fin 4, unpack4x2 (pack4x2 a b c d) = (a, b, c, d) := by
  decide

/-- Exact round-trip bijectivity for 4x2-bit packing into `UInt8`. -/
theorem unpack4x2_pack4x2 (a b c d : Fin 4) :
    unpack4x2 (pack4x2 a b c d) = (a, b, c, d) :=
  unpack4x2_pack4x2_aux a b c d

/-- Eight 3-bit Lloyd-Max indices (`Fin 8`). -/
structure Vec8x3 where
  v0 : Fin 8
  v1 : Fin 8
  v2 : Fin 8
  v3 : Fin 8
  v4 : Fin 8
  v5 : Fin 8
  v6 : Fin 8
  v7 : Fin 8
  deriving DecidableEq, Repr

/-- Three packed bytes (`UInt8 × UInt8 × UInt8`). -/
structure Bytes3 where
  b0 : UInt8
  b1 : UInt8
  b2 : UInt8
  deriving DecidableEq, Repr

/-- Exact mirror of `pack_8x3bit` in `glimmer_turboquant_kv.hpp`. -/
def pack_8x3bit (v : Vec8x3) : Bytes3 :=
  let packed : UInt32 :=
    ((UInt32.ofNat v.v0.val &&& 0x7) <<< 0) |||
    ((UInt32.ofNat v.v1.val &&& 0x7) <<< 3) |||
    ((UInt32.ofNat v.v2.val &&& 0x7) <<< 6) |||
    ((UInt32.ofNat v.v3.val &&& 0x7) <<< 9) |||
    ((UInt32.ofNat v.v4.val &&& 0x7) <<< 12) |||
    ((UInt32.ofNat v.v5.val &&& 0x7) <<< 15) |||
    ((UInt32.ofNat v.v6.val &&& 0x7) <<< 18) |||
    ((UInt32.ofNat v.v7.val &&& 0x7) <<< 21)
  { b0 := UInt8.ofNat (packed &&& 0xFF).toNat
  , b1 := UInt8.ofNat ((packed >>> 8) &&& 0xFF).toNat
  , b2 := UInt8.ofNat ((packed >>> 16) &&& 0xFF).toNat }

/-- Exact mirror of `unpack_8x3bit` in `glimmer_turboquant_kv.hpp`. -/
def unpack_8x3bit (bs : Bytes3) : Vec8x3 :=
  let packed : UInt32 :=
    UInt32.ofNat bs.b0.toNat |||
    (UInt32.ofNat bs.b1.toNat <<< 8) |||
    (UInt32.ofNat bs.b2.toNat <<< 16)
  { v0 := ⟨((packed >>> 0) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v1 := ⟨((packed >>> 3) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v2 := ⟨((packed >>> 6) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v3 := ⟨((packed >>> 9) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v4 := ⟨((packed >>> 12) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v5 := ⟨((packed >>> 15) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v6 := ⟨((packed >>> 18) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩
  , v7 := ⟨((packed >>> 21) &&& 0x7).toNat, by
            rw [UInt32.toNat_and]
            exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)⟩ }

private theorem nat_and_seven (x : Nat) (hx : x < 8) : x &&& 7 = x := by
  have h : ∀ n : Fin 8, n.val &&& 7 = n.val := by decide
  exact h ⟨x, hx⟩

private theorem getLsbD_ge_32 (b : BitVec 32) {i : Nat} (hi : 32 ≤ i) :
    b.getLsbD i = false := by
  unfold BitVec.getLsbD
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le b.isLt (Nat.pow_le_pow_right (by decide) hi))

private theorem getLsbD_mask8_true {i : Nat} (hi : i < 8) : (0xFF#32).getLsbD i = true := by
  have h : ∀ k : Fin 8, (0xFF#32).getLsbD k.val = true := by decide
  exact h ⟨i, hi⟩

private theorem getLsbD_mask8_false {i : Nat} (hi : 8 ≤ i) : (0xFF#32).getLsbD i = false := by
  by_cases h32 : i < 32
  · have h : ∀ k : Fin 32, 8 ≤ k.val → (0xFF#32).getLsbD k.val = false := by decide
    exact h ⟨i, h32⟩ hi
  · exact getLsbD_ge_32 0xFF#32 (Nat.le_of_not_lt h32)

private theorem getLsbD_mask3_true {i : Nat} (hi : i < 3) : (7#32).getLsbD i = true := by
  have h : ∀ k : Fin 3, (7#32).getLsbD k.val = true := by decide
  exact h ⟨i, hi⟩

private theorem getLsbD_mask3_false {i : Nat} (hi : 3 ≤ i) : (7#32).getLsbD i = false := by
  by_cases h32 : i < 32
  · have h : ∀ k : Fin 32, 3 ≤ k.val → (7#32).getLsbD k.val = false := by decide
    exact h ⟨i, h32⟩ hi
  · exact getLsbD_ge_32 7#32 (Nat.le_of_not_lt h32)

private theorem pack8x3_reconstruct_bitvec (packed : BitVec 32)
    (hp : ∀ i, 24 ≤ i → packed.getLsbD i = false) :
    (packed &&& 0xFF#32) |||
    (((packed >>> 8) &&& 0xFF#32) <<< 8) |||
    (((packed >>> 16) &&& 0xFF#32) <<< 16) = packed := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
             BitVec.getLsbD_ushiftRight]
  by_cases h8 : i < 8
  · rw [getLsbD_mask8_true h8]
    simp [h8, hi, show ¬(16 ≤ i) by omega]
  · by_cases h16 : i < 16
    · rw [getLsbD_mask8_false (by omega), getLsbD_mask8_true (i := i - 8) (by omega)]
      simp [h8, h16, hi, show 8 + (i - 8) = i by omega]
    · by_cases h24 : i < 24
      · rw [getLsbD_mask8_false (by omega),
            getLsbD_mask8_false (i := i - 8) (by omega),
            getLsbD_mask8_true (i := i - 16) (by omega)]
        simp [h8, h16, hi, show 16 + (i - 16) = i by omega]
      · rw [hp i (by omega)]
        simp [getLsbD_mask8_false (i := i) (by omega),
              getLsbD_mask8_false (i := i - 8) (by omega),
              getLsbD_mask8_false (i := i - 16) (by omega)]

private theorem bitvec_extract_3bit
    (x0 x1 x2 x3 x4 x5 x6 x7 : BitVec 32)
    (h0 : ∀ i, 3 ≤ i → x0.getLsbD i = false)
    (h1 : ∀ i, 3 ≤ i → x1.getLsbD i = false)
    (h2 : ∀ i, 3 ≤ i → x2.getLsbD i = false)
    (h3 : ∀ i, 3 ≤ i → x3.getLsbD i = false)
    (h4 : ∀ i, 3 ≤ i → x4.getLsbD i = false)
    (h5 : ∀ i, 3 ≤ i → x5.getLsbD i = false)
    (h6 : ∀ i, 3 ≤ i → x6.getLsbD i = false)
    (h7 : ∀ i, 3 ≤ i → x7.getLsbD i = false) :
    let packed :=
      (x0 <<< 0) ||| (x1 <<< 3) ||| (x2 <<< 6) ||| (x3 <<< 9) |||
      (x4 <<< 12) ||| (x5 <<< 15) ||| (x6 <<< 18) ||| (x7 <<< 21)
    ((packed >>> 0) &&& 7#32 = x0) ∧
    ((packed >>> 3) &&& 7#32 = x1) ∧
    ((packed >>> 6) &&& 7#32 = x2) ∧
    ((packed >>> 9) &&& 7#32 = x3) ∧
    ((packed >>> 12) &&& 7#32 = x4) ∧
    ((packed >>> 15) &&& 7#32 = x5) ∧
    ((packed >>> 18) &&& 7#32 = x6) ∧
    ((packed >>> 21) &&& 7#32 = x7) ∧
    (∀ i, 24 ≤ i → packed.getLsbD i = false) := by
  have h0b : ∀ i, 3 ≤ i → x0.getLsbD i = false := h0
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      simp [hi, show i < 3 by omega, show i < 6 by omega, show i < 9 by omega,
            show i < 12 by omega, show i < 15 by omega, show i < 18 by omega,
            show i < 21 by omega]
    · rw [getLsbD_mask3_false (by omega), h0b i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (3 + i) = false := h0b (3 + i) (by omega)
      simp [show 3 + i < 32 by omega, show ¬(3 + i < 3) by omega,
            show 3 + i < 6 by omega, show 3 + i < 9 by omega,
            show 3 + i < 12 by omega, show 3 + i < 15 by omega,
            show 3 + i < 18 by omega, show 3 + i < 21 by omega,
            show 3 + i - 3 = i by omega]
      rw [show x0[3 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h1 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (6 + i) = false := h0b (6 + i) (by omega)
      simp [show 6 + i < 32 by omega, show ¬(6 + i < 3) by omega,
            show ¬(6 + i < 6) by omega, show 6 + i < 9 by omega,
            show 6 + i < 12 by omega, show 6 + i < 15 by omega,
            show 6 + i < 18 by omega, show 6 + i < 21 by omega,
            h1 (6 + i - 3) (by omega), show 6 + i - 6 = i by omega]
      rw [show x0[6 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h2 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (9 + i) = false := h0b (9 + i) (by omega)
      simp [show 9 + i < 32 by omega, show ¬(9 + i < 3) by omega,
            show ¬(9 + i < 6) by omega, show ¬(9 + i < 9) by omega,
            show 9 + i < 12 by omega, show 9 + i < 15 by omega,
            show 9 + i < 18 by omega, show 9 + i < 21 by omega,
            h1 (9 + i - 3) (by omega), h2 (9 + i - 6) (by omega),
            show 9 + i - 9 = i by omega]
      rw [show x0[9 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h3 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (12 + i) = false := h0b (12 + i) (by omega)
      simp [show 12 + i < 32 by omega, show ¬(12 + i < 3) by omega,
            show ¬(12 + i < 6) by omega, show ¬(12 + i < 9) by omega,
            show ¬(12 + i < 12) by omega, show 12 + i < 15 by omega,
            show 12 + i < 18 by omega, show 12 + i < 21 by omega,
            h1 (12 + i - 3) (by omega), h2 (12 + i - 6) (by omega),
            h3 (12 + i - 9) (by omega), show 12 + i - 12 = i by omega]
      rw [show x0[12 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h4 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (15 + i) = false := h0b (15 + i) (by omega)
      simp [show 15 + i < 32 by omega, show ¬(15 + i < 3) by omega,
            show ¬(15 + i < 6) by omega, show ¬(15 + i < 9) by omega,
            show ¬(15 + i < 12) by omega, show ¬(15 + i < 15) by omega,
            show 15 + i < 18 by omega, show 15 + i < 21 by omega,
            h1 (15 + i - 3) (by omega), h2 (15 + i - 6) (by omega),
            h3 (15 + i - 9) (by omega), h4 (15 + i - 12) (by omega),
            show 15 + i - 15 = i by omega]
      rw [show x0[15 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h5 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (18 + i) = false := h0b (18 + i) (by omega)
      simp [show 18 + i < 32 by omega, show ¬(18 + i < 3) by omega,
            show ¬(18 + i < 6) by omega, show ¬(18 + i < 9) by omega,
            show ¬(18 + i < 12) by omega, show ¬(18 + i < 15) by omega,
            show ¬(18 + i < 18) by omega, show 18 + i < 21 by omega,
            h1 (18 + i - 3) (by omega), h2 (18 + i - 6) (by omega),
            h3 (18 + i - 9) (by omega), h4 (18 + i - 12) (by omega),
            h5 (18 + i - 15) (by omega), show 18 + i - 18 = i by omega]
      rw [show x0[18 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h6 i (by omega)]; simp
  · apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
               BitVec.getLsbD_shiftLeft]
    by_cases h3i : i < 3
    · rw [getLsbD_mask3_true h3i]
      have hx0 : x0.getLsbD (21 + i) = false := h0b (21 + i) (by omega)
      simp [show 21 + i < 32 by omega, show ¬(21 + i < 3) by omega,
            show ¬(21 + i < 6) by omega, show ¬(21 + i < 9) by omega,
            show ¬(21 + i < 12) by omega, show ¬(21 + i < 15) by omega,
            show ¬(21 + i < 18) by omega, show ¬(21 + i < 21) by omega,
            h1 (21 + i - 3) (by omega), h2 (21 + i - 6) (by omega),
            h3 (21 + i - 9) (by omega), h4 (21 + i - 12) (by omega),
            h5 (21 + i - 15) (by omega), h6 (21 + i - 18) (by omega),
            show 21 + i - 21 = i by omega]
      rw [show x0[21 + i]'(by omega) = false by rwa [← BitVec.getLsbD_eq_getElem]]
      simp
    · rw [getLsbD_mask3_false (by omega), h7 i (by omega)]; simp
  · intro i hi
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
    simp [h0b i (by omega), h1 (i - 3) (by omega), h2 (i - 6) (by omega),
          h3 (i - 9) (by omega), h4 (i - 12) (by omega), h5 (i - 15) (by omega),
          h6 (i - 18) (by omega), h7 (i - 21) (by omega)]

private theorem bitvec_ofNat_lt8_ge3 (v : Fin 8) :
    ∀ i, 3 ≤ i → (BitVec.ofNat 32 v.val).getLsbD i = false := by
  intro i hi
  by_cases h32 : i < 32
  · have : ∀ (x : Fin 8) (k : Fin 32), 3 ≤ k.val →
        (BitVec.ofNat 32 x.val).getLsbD k.val = false := by decide
    exact this v ⟨i, h32⟩ hi
  · exact getLsbD_ge_32 (BitVec.ofNat 32 v.val) (Nat.le_of_not_lt h32)

private theorem uint32_and_7_of_fin8 (v : Fin 8) :
    UInt32.ofNat v.val &&& 0x7 = UInt32.ofNat v.val := by
  apply UInt32.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  change (v.val % 2 ^ 32) &&& 7 = v.val % 2 ^ 32
  rw [Nat.mod_eq_of_lt (by omega)]
  exact nat_and_seven v.val v.isLt

private theorem uint8_ofNat_uint32_toNat_mod (x : UInt32) :
    (UInt8.ofNat (x &&& 0xFF).toNat).toNat = (x &&& 0xFF).toNat := by
  have hmod : (UInt8.ofNat (x &&& 0xFF).toNat).toNat = (x &&& 0xFF).toNat % 256 := by
    rw [UInt8.toNat, UInt8.ofNat]
    exact BitVec.toNat_ofNat (x &&& 0xFF).toNat 8
  rw [hmod, UInt32.toNat_and]
  have hlt : x.toNat &&& (0xFF : UInt32).toNat < 256 :=
    Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
  exact Nat.mod_eq_of_lt hlt

/-- Exact left-inverse bijectivity for 8x3-bit packing into 3 bytes. -/
theorem unpack_8x3bit_pack_8x3bit (v : Vec8x3) :
    unpack_8x3bit (pack_8x3bit v) = v := by
  let x0 := BitVec.ofNat 32 v.v0.val
  let x1 := BitVec.ofNat 32 v.v1.val
  let x2 := BitVec.ofNat 32 v.v2.val
  let x3 := BitVec.ofNat 32 v.v3.val
  let x4 := BitVec.ofNat 32 v.v4.val
  let x5 := BitVec.ofNat 32 v.v5.val
  let x6 := BitVec.ofNat 32 v.v6.val
  let x7 := BitVec.ofNat 32 v.v7.val
  have ⟨e0, e1, e2, e3, e4, e5, e6, e7, hhi⟩ := bitvec_extract_3bit x0 x1 x2 x3 x4 x5 x6 x7
    (bitvec_ofNat_lt8_ge3 v.v0) (bitvec_ofNat_lt8_ge3 v.v1)
    (bitvec_ofNat_lt8_ge3 v.v2) (bitvec_ofNat_lt8_ge3 v.v3)
    (bitvec_ofNat_lt8_ge3 v.v4) (bitvec_ofNat_lt8_ge3 v.v5)
    (bitvec_ofNat_lt8_ge3 v.v6) (bitvec_ofNat_lt8_ge3 v.v7)
  let p_bv : BitVec 32 :=
    (x0 <<< 0) ||| (x1 <<< 3) ||| (x2 <<< 6) ||| (x3 <<< 9) |||
    (x4 <<< 12) ||| (x5 <<< 15) ||| (x6 <<< 18) ||| (x7 <<< 21)
  have hrec := pack8x3_reconstruct_bitvec p_bv hhi
  let p_u32 : UInt32 :=
    (UInt32.ofNat v.v0.val <<< 0) |||
    (UInt32.ofNat v.v1.val <<< 3) |||
    (UInt32.ofNat v.v2.val <<< 6) |||
    (UInt32.ofNat v.v3.val <<< 9) |||
    (UInt32.ofNat v.v4.val <<< 12) |||
    (UInt32.ofNat v.v5.val <<< 15) |||
    (UInt32.ofNat v.v6.val <<< 18) |||
    (UInt32.ofNat v.v7.val <<< 21)
  have hp_bv : p_u32.toBitVec = p_bv := rfl
  have hp_eq :
      ((UInt32.ofNat v.v0.val &&& 0x7) <<< 0) |||
      ((UInt32.ofNat v.v1.val &&& 0x7) <<< 3) |||
      ((UInt32.ofNat v.v2.val &&& 0x7) <<< 6) |||
      ((UInt32.ofNat v.v3.val &&& 0x7) <<< 9) |||
      ((UInt32.ofNat v.v4.val &&& 0x7) <<< 12) |||
      ((UInt32.ofNat v.v5.val &&& 0x7) <<< 15) |||
      ((UInt32.ofNat v.v6.val &&& 0x7) <<< 18) |||
      ((UInt32.ofNat v.v7.val &&& 0x7) <<< 21) = p_u32 := by
    simp only [uint32_and_7_of_fin8, p_u32]
  unfold unpack_8x3bit pack_8x3bit
  dsimp only
  rw [hp_eq]
  have hrepacked :
      UInt32.ofNat (UInt8.ofNat (p_u32 &&& 0xFF).toNat).toNat |||
      UInt32.ofNat (UInt8.ofNat ((p_u32 >>> 8) &&& 0xFF).toNat).toNat <<< 8 |||
      UInt32.ofNat (UInt8.ofNat ((p_u32 >>> 16) &&& 0xFF).toNat).toNat <<< 16 = p_u32 := by
    rw [uint8_ofNat_uint32_toNat_mod p_u32,
        uint8_ofNat_uint32_toNat_mod (p_u32 >>> 8),
        uint8_ofNat_uint32_toNat_mod (p_u32 >>> 16)]
    simp only [UInt32.ofNat_toNat]
    apply UInt32.eq_of_toBitVec_eq
    simpa [hp_bv] using hrec
  have hv_toNat : ∀ (w : Fin 8), (BitVec.ofNat 32 w.val).toNat = w.val := by
    intro w
    rw [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (Nat.lt_trans w.isLt (by decide : 8 < 2 ^ 32))
  cases v with
  | mk v0 v1 v2 v3 v4 v5 v6 v7 =>
    simp only [Vec8x3.mk.injEq, hrepacked]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · apply Fin.ext; exact (show ((p_bv >>> 0) &&& 7#32).toNat = v0.val by rw [e0]; exact hv_toNat v0)
    · apply Fin.ext; exact (show ((p_bv >>> 3) &&& 7#32).toNat = v1.val by rw [e1]; exact hv_toNat v1)
    · apply Fin.ext; exact (show ((p_bv >>> 6) &&& 7#32).toNat = v2.val by rw [e2]; exact hv_toNat v2)
    · apply Fin.ext; exact (show ((p_bv >>> 9) &&& 7#32).toNat = v3.val by rw [e3]; exact hv_toNat v3)
    · apply Fin.ext; exact (show ((p_bv >>> 12) &&& 7#32).toNat = v4.val by rw [e4]; exact hv_toNat v4)
    · apply Fin.ext; exact (show ((p_bv >>> 15) &&& 7#32).toNat = v5.val by rw [e5]; exact hv_toNat v5)
    · apply Fin.ext; exact (show ((p_bv >>> 18) &&& 7#32).toNat = v6.val by rw [e6]; exact hv_toNat v6)
    · apply Fin.ext; exact (show ((p_bv >>> 21) &&& 7#32).toNat = v7.val by rw [e7]; exact hv_toNat v7)

/-!
## 2. Trellis Integer-Only State Transition Exact Range (`ik_llama.cpp`)
-/

def kTrellisLcgMult : UInt32 := 0xCBAC1FED

def trellis_byte (m : UInt32) (shift : UInt32) : Int :=
  Int.ofNat ((m >>> shift) &&& 0xFF).toNat

/-- Exact mirror of the `dp4a` sum in `trellis_next_int` (`glimmer_trellis_dequant.hpp`). -/
def trellis_dp4a_sum (state : UInt32) : Int :=
  let m : UInt32 := state &&& 0x3F3F3F3F
  trellis_byte m 0 + trellis_byte m 8 + trellis_byte m 16 + trellis_byte m 24 - 126

/-- Exact mirror of `trellis_abs_i32` magnitude (`glimmer_trellis_dequant.hpp`). -/
def trellis_abs (v : Int) : Nat :=
  if v < 0 then (-v).toNat else v.toNat

/-- Exact mirror of `trellis_next_int` state update + output (`glimmer_trellis_dequant.hpp`). -/
def trellis_next_int (state : UInt32) : UInt32 × Int :=
  let s' : UInt32 := state * kTrellisLcgMult
  (s', trellis_dp4a_sum s')

private theorem getLsbD_mask3f_false_0 {i : Nat} (h6 : 6 ≤ i) (h8 : i < 8) :
    (0x3F3F3F3F#32).getLsbD i = false := by
  have h : ∀ k : Fin 8, 6 ≤ k.val → (0x3F3F3F3F#32).getLsbD k.val = false := by decide
  exact h ⟨i, h8⟩ h6

private theorem getLsbD_mask3f_false_8 {i : Nat} (h6 : 6 ≤ i) (h8 : i < 8) :
    (0x3F3F3F3F#32).getLsbD (8 + i) = false := by
  have h : ∀ k : Fin 8, 6 ≤ k.val → (0x3F3F3F3F#32).getLsbD (8 + k.val) = false := by decide
  exact h ⟨i, h8⟩ h6

private theorem getLsbD_mask3f_false_16 {i : Nat} (h6 : 6 ≤ i) (h8 : i < 8) :
    (0x3F3F3F3F#32).getLsbD (16 + i) = false := by
  have h : ∀ k : Fin 8, 6 ≤ k.val → (0x3F3F3F3F#32).getLsbD (16 + k.val) = false := by decide
  exact h ⟨i, h8⟩ h6

private theorem getLsbD_mask3f_false_24 {i : Nat} (h6 : 6 ≤ i) (h8 : i < 8) :
    (0x3F3F3F3F#32).getLsbD (24 + i) = false := by
  have h : ∀ k : Fin 8, 6 ≤ k.val → (0x3F3F3F3F#32).getLsbD (24 + k.val) = false := by decide
  exact h ⟨i, h8⟩ h6

private theorem getLsbD_63_true {i : Nat} (hi : i < 6) : (63#32).getLsbD i = true := by
  have h : ∀ k : Fin 6, (63#32).getLsbD k.val = true := by decide
  exact h ⟨i, hi⟩

private theorem masked_byte_le_63 (state : UInt32) (shift : UInt32)
    (hs : shift = 0 ∨ shift = 8 ∨ shift = 16 ∨ shift = 24) :
    (((state &&& 0x3F3F3F3F) >>> shift) &&& 0xFF).toNat ≤ 63 := by
  rcases hs with rfl | rfl | rfl | rfl
  · show (((state.toBitVec &&& 0x3F3F3F3F#32) >>> 0) &&& 0xFF#32).toNat ≤ 63
    let y : BitVec 32 := ((state.toBitVec &&& 0x3F3F3F3F#32) >>> 0) &&& 0xFF#32
    have hmask : y &&& 63#32 = y := by
      apply BitVec.eq_of_getLsbD_eq; intro i _hi
      simp only [y, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      by_cases h6 : i < 6
      · rw [getLsbD_63_true h6]; simp
      · by_cases h8 : i < 8
        · simp [getLsbD_mask3f_false_0 (by omega) h8]
        · simp [getLsbD_mask8_false (i := i) (by omega)]
    have hle : (y &&& 63#32).toNat ≤ 63 := by rw [BitVec.toNat_and]; exact Nat.and_le_right
    rw [hmask] at hle; exact hle
  · show (((state.toBitVec &&& 0x3F3F3F3F#32) >>> 8) &&& 0xFF#32).toNat ≤ 63
    let y : BitVec 32 := ((state.toBitVec &&& 0x3F3F3F3F#32) >>> 8) &&& 0xFF#32
    have hmask : y &&& 63#32 = y := by
      apply BitVec.eq_of_getLsbD_eq; intro i _hi
      simp only [y, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      by_cases h6 : i < 6
      · rw [getLsbD_63_true h6]; simp
      · by_cases h8 : i < 8
        · simp [getLsbD_mask3f_false_8 (by omega) h8]
        · simp [getLsbD_mask8_false (i := i) (by omega)]
    have hle : (y &&& 63#32).toNat ≤ 63 := by rw [BitVec.toNat_and]; exact Nat.and_le_right
    rw [hmask] at hle; exact hle
  · show (((state.toBitVec &&& 0x3F3F3F3F#32) >>> 16) &&& 0xFF#32).toNat ≤ 63
    let y : BitVec 32 := ((state.toBitVec &&& 0x3F3F3F3F#32) >>> 16) &&& 0xFF#32
    have hmask : y &&& 63#32 = y := by
      apply BitVec.eq_of_getLsbD_eq; intro i _hi
      simp only [y, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      by_cases h6 : i < 6
      · rw [getLsbD_63_true h6]; simp
      · by_cases h8 : i < 8
        · simp [getLsbD_mask3f_false_16 (by omega) h8]
        · simp [getLsbD_mask8_false (i := i) (by omega)]
    have hle : (y &&& 63#32).toNat ≤ 63 := by rw [BitVec.toNat_and]; exact Nat.and_le_right
    rw [hmask] at hle; exact hle
  · show (((state.toBitVec &&& 0x3F3F3F3F#32) >>> 24) &&& 0xFF#32).toNat ≤ 63
    let y : BitVec 32 := ((state.toBitVec &&& 0x3F3F3F3F#32) >>> 24) &&& 0xFF#32
    have hmask : y &&& 63#32 = y := by
      apply BitVec.eq_of_getLsbD_eq; intro i _hi
      simp only [y, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      by_cases h6 : i < 6
      · rw [getLsbD_63_true h6]; simp
      · by_cases h8 : i < 8
        · simp [getLsbD_mask3f_false_24 (by omega) h8]
        · simp [getLsbD_mask8_false (i := i) (by omega)]
    have hle : (y &&& 63#32).toNat ≤ 63 := by rw [BitVec.toNat_and]; exact Nat.and_le_right
    rw [hmask] at hle; exact hle

/-- Exact range proof for `trellis_dp4a_sum`: always within `[-126, +126]`. -/
theorem trellis_dp4a_sum_bounds (state : UInt32) :
    -126 ≤ trellis_dp4a_sum state ∧ trellis_dp4a_sum state ≤ 126 := by
  have h0 := masked_byte_le_63 state 0 (Or.inl rfl)
  have h1 := masked_byte_le_63 state 8 (Or.inr (Or.inl rfl))
  have h2 := masked_byte_le_63 state 16 (Or.inr (Or.inr (Or.inl rfl)))
  have h3 := masked_byte_le_63 state 24 (Or.inr (Or.inr (Or.inr rfl)))
  unfold trellis_dp4a_sum trellis_byte
  dsimp only
  change -126 ≤ ((((state &&& 0x3F3F3F3F) >>> 0) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 8) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 16) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 24) &&& 0xFF).toNat : Int) - 126 ∧
                ((((state &&& 0x3F3F3F3F) >>> 0) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 8) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 16) &&& 0xFF).toNat : Int) +
                ((((state &&& 0x3F3F3F3F) >>> 24) &&& 0xFF).toNat : Int) - 126 ≤ 126
  omega

/-- Magnitude bound: `trellis_abs (trellis_dp4a_sum state) ≤ 126`. -/
theorem trellis_abs_bound (state : UInt32) :
    trellis_abs (trellis_dp4a_sum state) ≤ 126 := by
  have ⟨hlo, hhi⟩ := trellis_dp4a_sum_bounds state
  unfold trellis_abs
  split <;> omega

/-- Combined state-transition bound for `trellis_next_int`. -/
theorem trellis_next_int_bounds (state : UInt32) :
    -126 ≤ (trellis_next_int state).2 ∧ (trellis_next_int state).2 ≤ 126 :=
  trellis_dp4a_sum_bounds (state * kTrellisLcgMult)

/-!
## 3. Wave32 AoS ↔ SoA Weight Repacking Index Bijection
-/

def kWaveSize : Nat := 32

/-- SoA index map for Wave32 repacking (`lanes = 32`). -/
def soa_idx (bytes_per_lane b lane j : Nat) : Nat :=
  (b * bytes_per_lane + j) * kWaveSize + lane

/-- Exact inverse mapping SoA linear index back to AoS `(b, lane, j)`. -/
def aos_coords (bytes_per_lane idx : Nat) : Nat × Nat × Nat :=
  let lane := idx % kWaveSize
  let q := idx / kWaveSize
  (q / bytes_per_lane, lane, q % bytes_per_lane)

/-- Strict upper bound: zero out-of-bounds accesses. -/
theorem soa_idx_lt {num_blocks bytes_per_lane b lane j : Nat}
    (hb : b < num_blocks) (hl : lane < kWaveSize) (hj : j < bytes_per_lane) :
    soa_idx bytes_per_lane b lane j < num_blocks * kWaveSize * bytes_per_lane := by
  unfold soa_idx kWaveSize at *
  have h1 : b * bytes_per_lane + j < num_blocks * bytes_per_lane := by
    have : (b + 1) * bytes_per_lane ≤ num_blocks * bytes_per_lane :=
      Nat.mul_le_mul_right bytes_per_lane hb
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have h2 : (b * bytes_per_lane + j + 1) * 32 ≤ num_blocks * bytes_per_lane * 32 :=
    Nat.mul_le_mul_right 32 h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  have h3 : num_blocks * bytes_per_lane * 32 = num_blocks * 32 * bytes_per_lane := by
    rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm bytes_per_lane 32]
  omega

/-- Exact left inverse: `aos_coords` recovers `(b, lane, j)` identically. -/
theorem aos_coords_soa_idx {bytes_per_lane b lane j : Nat}
    (hl : lane < kWaveSize) (hj : j < bytes_per_lane) :
    aos_coords bytes_per_lane (soa_idx bytes_per_lane b lane j) = (b, lane, j) := by
  unfold aos_coords soa_idx kWaveSize at *
  dsimp only
  have hmod32 : ((b * bytes_per_lane + j) * 32 + lane) % 32 = lane := by omega
  have hdiv32 : ((b * bytes_per_lane + j) * 32 + lane) / 32 = b * bytes_per_lane + j := by omega
  rw [hmod32, hdiv32]
  have hbpl_pos : 0 < bytes_per_lane := by omega
  have hdiv_b : (b * bytes_per_lane + j) / bytes_per_lane = b := by
    rw [Nat.mul_comm b bytes_per_lane, Nat.add_comm, Nat.add_mul_div_left _ _ hbpl_pos,
        Nat.div_eq_of_lt hj, Nat.zero_add]
  have hmod_j : (b * bytes_per_lane + j) % bytes_per_lane = j := by
    rw [Nat.mul_comm b bytes_per_lane, Nat.add_comm, Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt hj]
  rw [hdiv_b, hmod_j]

/-- Injectivity: zero aliasing / zero overwrite across distinct `(b, lane, j)`. -/
theorem soa_idx_injective {bytes_per_lane b1 lane1 j1 b2 lane2 j2 : Nat}
    (hl1 : lane1 < kWaveSize) (hj1 : j1 < bytes_per_lane)
    (hl2 : lane2 < kWaveSize) (hj2 : j2 < bytes_per_lane)
    (h : soa_idx bytes_per_lane b1 lane1 j1 = soa_idx bytes_per_lane b2 lane2 j2) :
    b1 = b2 ∧ lane1 = lane2 ∧ j1 = j2 := by
  have hinv := congrArg (aos_coords bytes_per_lane) h
  rw [aos_coords_soa_idx hl1 hj1, aos_coords_soa_idx hl2 hj2] at hinv
  simpa only [Prod.mk.injEq] using hinv

/-- Exact right inverse & surjectivity onto `[0, num_blocks * 32 * bytes_per_lane)`. -/
theorem soa_idx_aos_coords {num_blocks bytes_per_lane idx : Nat}
    (hbpl : 0 < bytes_per_lane)
    (hidx : idx < num_blocks * kWaveSize * bytes_per_lane) :
    let (b, lane, j) := aos_coords bytes_per_lane idx
    b < num_blocks ∧ lane < kWaveSize ∧ j < bytes_per_lane ∧
    soa_idx bytes_per_lane b lane j = idx := by
  unfold aos_coords soa_idx kWaveSize at *
  have hlane : idx % 32 < 32 := Nat.mod_lt idx (by omega)
  have hj : idx / 32 % bytes_per_lane < bytes_per_lane := Nat.mod_lt (idx / 32) hbpl
  have hq_lt : idx / 32 < num_blocks * bytes_per_lane := by
    have : idx < num_blocks * bytes_per_lane * 32 := by
      have heq : num_blocks * 32 * bytes_per_lane = num_blocks * bytes_per_lane * 32 := by
        rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm 32 bytes_per_lane]
      omega
    exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hb : idx / 32 / bytes_per_lane < num_blocks :=
    Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hrec : (idx / 32 / bytes_per_lane * bytes_per_lane + idx / 32 % bytes_per_lane) * 32 +
      idx % 32 = idx := by
    have hq_rec : idx / 32 / bytes_per_lane * bytes_per_lane + idx / 32 % bytes_per_lane =
        idx / 32 := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod (idx / 32) bytes_per_lane
    rw [hq_rec, Nat.mul_comm]; exact Nat.div_add_mod idx 32
  exact ⟨hb, hlane, hj, hrec⟩

/-!
## 4. Block Size Alignment Invariants (align-2 safe)
-/

def kBlockTurbo3_0Bytes : Nat := 52
def kBlockTurbo4_0Bytes : Nat := 68
def kBlockIq2KtBytes    : Nat := 68
def kBlockIq3KtBytes    : Nat := 100
def kBlockIq3KsBytes    : Nat := 102
def kBlockIq3XxsBytes   : Nat := 98
def kBlockQ3KBytes      : Nat := 110

theorem block_turbo3_0_even : kBlockTurbo3_0Bytes % 2 = 0 := by decide
theorem block_turbo4_0_even : kBlockTurbo4_0Bytes % 2 = 0 := by decide
theorem block_iq2_kt_even   : kBlockIq2KtBytes % 2 = 0    := by decide
theorem block_iq3_kt_even   : kBlockIq3KtBytes % 2 = 0    := by decide
theorem block_iq3_ks_even   : kBlockIq3KsBytes % 2 = 0    := by decide
theorem block_iq3_xxs_even  : kBlockIq3XxsBytes % 2 = 0   := by decide
theorem block_q3_K_even     : kBlockQ3KBytes % 2 = 0      := by decide

/-- All Glimmer quantized block formats are even-sized (align-2 safe). -/
theorem all_block_sizes_even :
    kBlockTurbo3_0Bytes % 2 = 0 ∧
    kBlockTurbo4_0Bytes % 2 = 0 ∧
    kBlockIq2KtBytes % 2 = 0 ∧
    kBlockIq3KtBytes % 2 = 0 ∧
    kBlockIq3KsBytes % 2 = 0 ∧
    kBlockIq3XxsBytes % 2 = 0 ∧
    kBlockQ3KBytes % 2 = 0 :=
  ⟨ block_turbo3_0_even, block_turbo4_0_even, block_iq2_kt_even
  , block_iq3_kt_even, block_iq3_ks_even, block_iq3_xxs_even
  , block_q3_K_even ⟩

end GlimmerQuantAndRepack
