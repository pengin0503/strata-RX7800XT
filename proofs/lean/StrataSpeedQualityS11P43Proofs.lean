-- StrataSpeedQualityS11P43Proofs.lean
-- Formal Lean 4 invariants for Wave s11p43 (RX 7800 XT gfx1101, ROCm 10.2):
--   1. KV split-K=4 partition soundness (nb32 = 208 = 4 * 52, zero gap/overlap)
--   2. SWA Flash2 BN=32 LDS budget (16,384 B/CTA, 4 CTAs/CU = 65,536 B <= 65,536 B)
--   3. DFlash-2 QKV Q4_K grid=192 bijection (0..127 -> Q, 128..159 -> K, 160..191 -> V at BN=32)
--   4. Q4_K double-buffered LDS budget (2 * 16 * 264 * 2 = 16,896 B <= 65,536 B)
--   5. O-proj Q8 wave subgroup soundness (head_dim=128, 4 elem/lane, 8 lanes/group -> 32-elem block, 128 blocks)
--   6. Global Q8 M=16 split-K=4 idle-logits scratch fit (540,672 B <= 808,192 B, 267,520 B headroom)
--   7. SWA ring slot wrap equivalence (tile_slot + off wrap == mod kv_cap)
--   8. SWA ring injectivity over window <= kv_cap (2048 live + 16 verify <= 2064)
--
-- Pure Core Lean 4: 0 imports, 0 sorry, 0 admit, 0 axiom.

namespace StrataSpeedQualityS11P43

/-- 1. KV split-K=4 partition soundness: `nb32 = 208` splits evenly across 4 chunks of 52
    with zero gap and zero overlap. -/
theorem kv_splitk4_partition_sound (s1 s2 b : Nat)
    (_hs1 : s1 < 4) (_hs2 : s2 < 4) (hb : b < 208) :
    let nb32 := 208
    let split_k := 4
    let chunk := 52
    let owner := b / chunk
    nb32 = split_k * chunk ∧
    nb32 % split_k = 0 ∧
    (owner < split_k ∧ owner * chunk ≤ b ∧ b < (owner + 1) * chunk) ∧
    (s1 ≠ s2 → ¬ (s1 * chunk ≤ b ∧ b < (s1 + 1) * chunk ∧
                  s2 * chunk ≤ b ∧ b < (s2 + 1) * chunk)) := by
  dsimp only
  omega

/-- 2. SWA Flash2 BN=32 LDS fit: 32 * 128 * 2 * 2 = 16,384 B/CTA, so 4 CTAs/CU exactly fill
    the 65,536 B LDS budget on gfx1101. -/
theorem swa_flash2_bn32_lds_fit :
    let cta_lds := 32 * 128 * 2 * 2
    let lds_cap := 65536
    cta_lds = 16384 ∧
    cta_lds ≤ lds_cap ∧
    4 * cta_lds = 65536 ∧
    4 * cta_lds ≤ lds_cap := by
  dsimp only
  omega

/-- 3. DFlash-2 QKV Q4_K grid=192 bijection at BN=32:
    CTAs 0..127 -> Q(4096), 128..159 -> K(1024), 160..191 -> V(1024), disjoint & exhaustive. -/
theorem df2_qkv_q4k_grid192_bijection (cta : Nat) (hcta : cta < 192) :
    let bn := 32
    let q_tiles := 128
    let k_tiles := 32
    let v_tiles := 32
    let is_q := cta < q_tiles
    let is_k := q_tiles ≤ cta ∧ cta < q_tiles + k_tiles
    let is_v := q_tiles + k_tiles ≤ cta ∧ cta < q_tiles + k_tiles + v_tiles
    q_tiles * bn = 4096 ∧
    k_tiles * bn = 1024 ∧
    v_tiles * bn = 1024 ∧
    q_tiles + k_tiles + v_tiles = 192 ∧
    (is_q ∨ is_k ∨ is_v) ∧
    ¬ (is_q ∧ is_k) ∧
    ¬ (is_q ∧ is_v) ∧
    ¬ (is_k ∧ is_v) ∧
    (if cta < 128 then cta * bn + bn ≤ 4096
     else if cta < 160 then (cta - 128) * bn + bn ≤ 1024
     else (cta - 160) * bn + bn ≤ 1024) := by
  dsimp only
  split
  · omega
  · split <;> omega

/-- 4. Q4_K double-buffered LDS fit: 2 * 16 * 264 * 2 = 16,896 B <= 65,536 B on gfx1101. -/
theorem q4k_double_buf_lds_fit :
    let cta_lds := 2 * 16 * 264 * 2
    let lds_cap := 65536
    cta_lds = 16896 ∧
    cta_lds ≤ lds_cap ∧
    3 * cta_lds = 50688 ∧
    3 * cta_lds ≤ lds_cap ∧
    4 * cta_lds > lds_cap := by
  dsimp only
  omega

/-- 5. O-proj Q8 wave subgroup soundness:
    head_dim=128, 4 elem/lane, 8 lanes/group -> 32-elem Q8 block, 4 blocks/head,
    4 * 32 = 128 blocks across 32 Q heads. -/
theorem oproj_q8_wave_subgroup_sound (head grp lane : Nat)
    (hhead : head < 32) (hgrp : grp < 4) (hlane : lane < 8) :
    let head_dim := 128
    let elem_per_lane := 4
    let lanes_per_group := 8
    let num_heads := 32
    let block_elems := lanes_per_group * elem_per_lane
    let blocks_per_head := head_dim / block_elems
    let total_blocks := blocks_per_head * num_heads
    let blk_idx := head * blocks_per_head + grp
    let elem_in_head := grp * block_elems + lane * elem_per_lane
    block_elems = 32 ∧
    blocks_per_head = 4 ∧
    total_blocks = 128 ∧
    blk_idx < 128 ∧
    elem_in_head + elem_per_lane ≤ head_dim ∧
    head * head_dim + elem_in_head + elem_per_lane ≤ num_heads * head_dim := by
  dsimp only
  omega

/-- 6. Global Q8 M=16 split-K=4 idle-logits scratch fit:
    524,288 B + 16,384 B = 540,672 B <= 202,048 * 4 = 808,192 B with 267,520 B headroom. -/
theorem global_q8_m16_splitk4_idle_logits_fit :
    let o_bytes := 4 * 16 * 32 * 128 * 2
    let ml_bytes := 4 * 16 * 32 * 8
    let total_used := o_bytes + ml_bytes
    let cap := 202048 * 4
    o_bytes = 524288 ∧
    ml_bytes = 16384 ∧
    total_used = 540672 ∧
    cap = 808192 ∧
    total_used ≤ cap ∧
    cap - total_used = 267520 := by
  dsimp only
  omega

/-- 7. Tile-offset ring wrap equals modulo when off < kv_cap. -/
theorem swa_tile_slot_wrap_eq_mod (tile_slot off kv_cap : Nat)
    (hs : tile_slot < kv_cap) (ho : off < kv_cap) :
    (if tile_slot + off ≥ kv_cap then tile_slot + off - kv_cap else tile_slot + off) =
      (tile_slot + off) % kv_cap := by
  split
  · next hge =>
      have hlt : tile_slot + off - kv_cap < kv_cap := by omega
      have hsum : (tile_slot + off - kv_cap) + kv_cap = tile_slot + off := by omega
      rw [← hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hlt, Nat.add_sub_cancel]
  · next hlt =>
      have hlt' : tile_slot + off < kv_cap := by omega
      exact (Nat.mod_eq_of_lt hlt').symm

/-- 8. SWA ring injectivity over any window of span < kv_cap. -/
theorem swa_ring_injective (p1 p2 kv_cap : Nat)
    (h_le : p1 ≤ p2) (h_span : p2 - p1 < kv_cap) :
    p1 % kv_cap = p2 % kv_cap → p1 = p2 := by
  intro hmod
  have h1 : p1 = kv_cap * (p1 / kv_cap) + p1 % kv_cap := (Nat.div_add_mod p1 kv_cap).symm
  have h2 : p2 = kv_cap * (p2 / kv_cap) + p2 % kv_cap := (Nat.div_add_mod p2 kv_cap).symm
  have hkv_pos : 0 < kv_cap := by omega
  have hq_le : p1 / kv_cap ≤ p2 / kv_cap := by
    apply (Nat.le_div_iff_mul_le hkv_pos).2
    exact Nat.le_trans (Nat.div_mul_le_self p1 kv_cap) h_le
  have hd : p2 - p1 = kv_cap * (p2 / kv_cap - p1 / kv_cap) := by
    rw [Nat.mul_sub_left_distrib]
    omega
  have hq : p2 / kv_cap - p1 / kv_cap = 0 := by
    match h : p2 / kv_cap - p1 / kv_cap with
    | 0 => rfl
    | k + 1 =>
      rw [h, Nat.mul_succ] at hd
      omega
  rw [hq, Nat.mul_zero] at hd
  omega

end StrataSpeedQualityS11P43
