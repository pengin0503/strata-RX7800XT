-- StrataSpeedQualityS11P44Proofs.lean
-- Formal Lean 4 invariants for Wave s11p44 (RX 7800 XT gfx1101, ROCm 10.2):
--   1. O-proj Q8 vec4 4-lane subgroup soundness (`gqa16_swa_verify_vec4_kernel`:
--      8 elems/lane, 4 lanes/group -> 32-elem Q8 block, 4 blocks/head, 128 blocks total)
--   2. PF64 KV BN=16 grid coverage (N=256, BN=16 -> grid=16, 4x WG count vs BN=64)
--   3. PF64 KV split-K=4 K-tile partition (K=6656, kBK=128 -> 52 = 4 * 13 tiles)
--   4. DFlash-2 KV commit grid=64 bijection (N_k=1024, N_v=1024, BN=32 -> 32 + 32 = 64 CTAs)
--   5. Q4_K QKV double-buffered LDS fit (`s_X[2][16][264]` FP16 = 16,896 B, 3 CTAs/CU = 50,688 B,
--      barriers 2 * nb -> nb)
--   6. Tree KV split-K=4 deterministic order & buffer fit (M <= 16, KV=256 -> 4*M*256*4 B <= 65,536 B)
--
-- Pure Core Lean 4: 0 imports, 0 sorry, 0 admit, 0 axiom.

namespace StrataSpeedQualityS11P44

/-- 1. O-proj Q8 vec4 4-lane subgroup soundness (`gqa16_swa_verify_vec4_kernel`):
    8 elems/lane, 4 lanes/group -> 32-elem Q8 block, 4 blocks/head, 128 blocks total
    across 32 heads, disjoint and exhaustive over all 4,096 output elements. -/
theorem oproj_q8_vec4_4lane_subgroup_sound
    (head grp lane e : Nat)
    (hhead : head < 32) (hgrp : grp < 4) (hlane : lane < 4) (he : e < 4096) :
    let head_dim := 128
    let num_heads := 32
    let elems_per_lane := 8
    let lanes_per_group := 4
    let block_elems := lanes_per_group * elems_per_lane
    let blocks_per_head := head_dim / block_elems
    let total_blocks := blocks_per_head * num_heads
    let blk_idx := head * blocks_per_head + grp
    let elem_in_head := grp * block_elems + lane * elems_per_lane
    let eh := e / head_dim
    let eg := (e % head_dim) / block_elems
    let el := (e % block_elems) / elems_per_lane
    let estart := eh * head_dim + eg * block_elems + el * elems_per_lane
    block_elems = 32 ∧
    blocks_per_head = 4 ∧
    total_blocks = 128 ∧
    blk_idx < 128 ∧
    elem_in_head + elems_per_lane ≤ head_dim ∧
    head * head_dim + elem_in_head + elems_per_lane ≤ num_heads * head_dim ∧
    (eh < num_heads ∧ eg < blocks_per_head ∧ el < lanes_per_group ∧
     estart ≤ e ∧ e < estart + elems_per_lane) := by
  dsimp only
  omega

/-- 1b. Pairwise disjointness of O-proj Q8 vec4 4-lane subgroup slices across all
    `(head, grp, lane)` tuples. -/
theorem oproj_q8_vec4_4lane_disjoint
    (h1 g1 l1 h2 g2 l2 : Nat)
    (_hh1 : h1 < 32) (hg1 : g1 < 4) (hl1 : l1 < 4)
    (_hh2 : h2 < 32) (hg2 : g2 < 4) (hl2 : l2 < 4)
    (hne : (h1, g1, l1) ≠ (h2, g2, l2)) :
    let s1 := h1 * 128 + g1 * 32 + l1 * 8
    let s2 := h2 * 128 + g2 * 32 + l2 * 8
    s1 + 8 ≤ s2 ∨ s2 + 8 ≤ s1 := by
  dsimp only
  have hor : h1 ≠ h2 ∨ g1 ≠ g2 ∨ l1 ≠ l2 := by
    by_cases hh : h1 = h2
    · by_cases hg : g1 = g2
      · by_cases hl : l1 = l2
        · exfalso; exact hne (by rw [hh, hg, hl])
        · exact Or.inr (Or.inr hl)
      · exact Or.inr (Or.inl hg)
    · exact Or.inl hh
  rcases hor with h | g | l <;> omega

/-- 2. PF64 KV `BN=16` grid coverage: `N=256`, `BN=16` -> `grid=16` exact disjoint
    and exhaustive coverage, `16 * 16 = 256`, and 4x WG count versus `BN=64`. -/
theorem pf64_kv_bn16_grid_coverage (cta1 cta2 j : Nat)
    (_hc1 : cta1 < 16) (_hc2 : cta2 < 16) (hj : j < 256) :
    let n := 256
    let bn := 16
    let grid := 16
    let grid_bn64 := 4
    let owner := j / bn
    grid * bn = n ∧
    grid_bn64 * 64 = n ∧
    grid = 4 * grid_bn64 ∧
    (owner < grid ∧ owner * bn ≤ j ∧ j < (owner + 1) * bn) ∧
    (cta1 ≠ cta2 → ¬ (cta1 * bn ≤ j ∧ j < (cta1 + 1) * bn ∧
                      cta2 * bn ≤ j ∧ j < (cta2 + 1) * bn)) := by
  dsimp only
  omega

/-- 3. PF64 KV split-K=4 K-tile partition: `K=6656`, `kBK=128` -> `52` K-tiles partitioned
    evenly across `split_k=4` (`13` tiles/split, `4 * 13 = 52`, zero gap and zero overlap). -/
theorem pf64_kv_splitk4_k_partition (s1 s2 t : Nat)
    (_hs1 : s1 < 4) (_hs2 : s2 < 4) (ht : t < 52) :
    let k_dim := 6656
    let k_bk := 128
    let num_tiles := k_dim / k_bk
    let split_k := 4
    let tiles_per_split := 13
    let owner := t / tiles_per_split
    k_dim % k_bk = 0 ∧
    num_tiles = 52 ∧
    num_tiles = split_k * tiles_per_split ∧
    num_tiles % split_k = 0 ∧
    (owner < split_k ∧ owner * tiles_per_split ≤ t ∧ t < (owner + 1) * tiles_per_split) ∧
    (s1 ≠ s2 → ¬ (s1 * tiles_per_split ≤ t ∧ t < (s1 + 1) * tiles_per_split ∧
                  s2 * tiles_per_split ≤ t ∧ t < (s2 + 1) * tiles_per_split)) := by
  dsimp only
  omega

/-- 4. DFlash-2 KV commit grid=64 bijection: `N_k=1024`, `N_v=1024`, `BN=32` ->
    CTAs `0..31` map to K, CTAs `32..63` map to V (`32 + 32 = 64`), disjoint and exhaustive. -/
theorem df2_kv_commit_grid64_bijection (cta : Nat) (hcta : cta < 64) :
    let n_k := 1024
    let n_v := 1024
    let bn := 32
    let k_tiles := n_k / bn
    let v_tiles := n_v / bn
    let is_k := cta < k_tiles
    let is_v := k_tiles ≤ cta ∧ cta < k_tiles + v_tiles
    k_tiles = 32 ∧
    v_tiles = 32 ∧
    k_tiles * bn = n_k ∧
    v_tiles * bn = n_v ∧
    k_tiles + v_tiles = 64 ∧
    (is_k ∨ is_v) ∧
    ¬ (is_k ∧ is_v) ∧
    (if cta < 32 then cta * bn + bn ≤ n_k else (cta - 32) * bn + bn ≤ n_v) := by
  dsimp only
  split <;> omega

/-- 4b. Element-level coverage of all 2,048 combined K+V outputs by 64 CTAs x 32 lanes. -/
theorem df2_kv_commit_grid64_elem_coverage (idx : Nat) (hidx : idx < 2048) :
    let cta := idx / 32
    let off := idx % 32
    cta < 64 ∧ off < 32 ∧ cta * 32 + off = idx := by
  dsimp only
  omega

/-- 5. Q4_K QKV double-buffered LDS fit: `s_X[2][16][264]` FP16 = `16,896 B <= 65,536 B`,
    3 CTAs/CU = `50,688 B <= 65,536 B` (4 CTAs/CU exceeds LDS), and barriers `2 * nb -> nb`. -/
theorem q4k_qkv_double_buf_lds_fit (nb : Nat) (hnb : nb ≥ 1) :
    let cta_lds := 2 * 16 * 264 * 2
    let lds_cap := 65536
    let barriers_before := 2 * nb
    let barriers_after := nb
    cta_lds = 16896 ∧
    cta_lds ≤ lds_cap ∧
    3 * cta_lds = 50688 ∧
    3 * cta_lds ≤ lds_cap ∧
    4 * cta_lds > lds_cap ∧
    barriers_after < barriers_before ∧
    barriers_before - barriers_after = nb := by
  dsimp only
  omega

/-- 6. Tree KV split-K=4 deterministic order & buffer fit: for `M <= 16` tree nodes and
    `KV = 256`, `4 * M * 256 * 4 B <= 65,536 B` (exact 64 KiB cap at `M = 16`), with
    non-overlapping strictly ordered partial-buffer slices for `s = 0, 1, 2, 3`. -/
theorem tree_kv_splitk4_det_order (m s1 s2 : Nat)
    (hm : m ≤ 16) (hs1 : s1 < 4) (_hs2 : s2 < 4) :
    let split_k := 4
    let kv := 256
    let elem_bytes := 4
    let buf_cap := 65536
    let partial_bytes := split_k * m * kv * elem_bytes
    partial_bytes ≤ buf_cap ∧
    (m = 16 → partial_bytes = buf_cap) ∧
    (s1 * m * kv * elem_bytes + m * kv * elem_bytes ≤ partial_bytes) ∧
    (m > 0 → s1 < s2 →
      s1 * m * kv * elem_bytes + m * kv * elem_bytes ≤ s2 * m * kv * elem_bytes) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · omega
  · intro heq; subst heq; omega
  · have hstep : s1 + 1 ≤ 4 := by omega
    calc
      s1 * m * 256 * 4 + m * 256 * 4 = (s1 + 1) * m * 256 * 4 := by
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.one_mul]
      _ ≤ 4 * m * 256 * 4 := by
        exact Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right 256 (Nat.mul_le_mul_right m hstep))
  · intro _ hlt
    have hstep : s1 + 1 ≤ s2 := by omega
    calc
      s1 * m * 256 * 4 + m * 256 * 4 = (s1 + 1) * m * 256 * 4 := by
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.one_mul]
      _ ≤ s2 * m * 256 * 4 := by
        exact Nat.mul_le_mul_right 4 (Nat.mul_le_mul_right 256 (Nat.mul_le_mul_right m hstep))

end StrataSpeedQualityS11P44
