-- Track 8: Pure Lean 4.37.1 Aliasing Safety & Packing Overflow Theorems
-- Zero `sorry`, zero extra axioms.

namespace Strata.Track8

/-- Half-open byte range [off, off + len) is disjoint from [off', off' + len'). -/
def DisjointBytes (a_off a_len b_off b_len : Nat) : Prop :=
  a_off + a_len ≤ b_off ∨ b_off + b_len ≤ a_off

/-- Half-open live-time interval [s, e) is disjoint from [s', e'). -/
def DisjointTime (a_s a_e b_s b_e : Nat) : Prop :=
  a_e ≤ b_s ∨ b_e ≤ a_s

/-- Theorem 1: When `!layer_lora`, every pair among `(moe_in, gu, hrot, dn_out)` is either
    disjoint in lifetime or disjoint in byte offset within the unioned scratch arena. -/
theorem dn_gu_union_disjoint_no_lora
    (gu_b dn_b moe_in_b hrot_b : Nat)
    (t0 t1 t2 t3 t4 t5 : Nat)
    (h01 : t0 ≤ t1) (h12 : t1 ≤ t2) (h23 : t2 ≤ t3) (h34 : t3 ≤ t4) (h45 : t4 ≤ t5) :
    -- offsets: gu=0, dn=0, moe_in=gu_b, hrot=gu_b
    -- lifetimes: moe_in=[t0,t2), gu=[t1,t3), hrot=[t3,t4), dn=[t4,t5)
    (DisjointTime t0 t2 t1 t3 ∨ DisjointBytes gu_b moe_in_b 0 gu_b) ∧
    (DisjointTime t0 t2 t3 t4 ∨ DisjointBytes gu_b moe_in_b gu_b hrot_b) ∧
    (DisjointTime t0 t2 t4 t5 ∨ DisjointBytes gu_b moe_in_b 0 dn_b) ∧
    (DisjointTime t1 t3 t3 t4 ∨ DisjointBytes 0 gu_b gu_b hrot_b) ∧
    (DisjointTime t1 t3 t4 t5 ∨ DisjointBytes 0 gu_b 0 dn_b) ∧
    (DisjointTime t3 t4 t4 t5 ∨ DisjointBytes gu_b hrot_b 0 dn_b) := by
  have _ := h01
  have _ := h12
  have _ := h45
  have h_gu_moe : DisjointBytes gu_b moe_in_b 0 gu_b := Or.inr (by omega)
  have h_moe_hrot : DisjointTime t0 t2 t3 t4 := Or.inl (by omega)
  have h_moe_dn : DisjointTime t0 t2 t4 t5 := Or.inl (by omega)
  have h_gu_hrot : DisjointBytes 0 gu_b gu_b hrot_b := Or.inl (by omega)
  have h_gu_dn : DisjointTime t1 t3 t4 t5 := Or.inl (by omega)
  have h_hrot_dn : DisjointTime t3 t4 t4 t5 := Or.inl (by omega)
  exact ⟨Or.inr h_gu_moe, Or.inl h_moe_hrot, Or.inl h_moe_dn,
         Or.inr h_gu_hrot, Or.inl h_gu_dn, Or.inl h_hrot_dn⟩

/-- Theorem 2: `p_hrot` at offset `gu_b` never aliases `p_gu` at offset `0`. -/
theorem hrot_gu_never_alias (gu_b hrot_b : Nat) :
    DisjointBytes 0 gu_b gu_b hrot_b := by
  exact Or.inl (by omega)

/-- Theorem 3: Every member of the union fits within `union_b = max dn_b (gu_b + max moe_in_b hrot_b)`. -/
theorem union_fits_arena (gu_b dn_b moe_in_b hrot_b : Nat) :
    let aux_b := max moe_in_b hrot_b
    let union_b := max dn_b (gu_b + aux_b)
    0 + dn_b ≤ union_b ∧
    0 + gu_b ≤ union_b ∧
    gu_b + moe_in_b ≤ union_b ∧
    gu_b + hrot_b ≤ union_b := by
  simp only [Nat.zero_add]
  omega

/-- Theorem 4: For `n_slots ≤ 128`, packed `(my_hi << 16) | my_lo` scan counts never overflow 16 bits. -/
theorem hi_lo_pack_no_overflow (tot_hi tot_lo n_slots : Nat)
    (h_slots : n_slots ≤ 128)
    (h_hi : tot_hi ≤ n_slots)
    (h_lo : tot_lo ≤ n_slots) :
    tot_hi < 65536 ∧ tot_lo < 65536 := by
  omega

end Strata.Track8
