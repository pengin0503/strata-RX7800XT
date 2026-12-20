/-!
# Glimmer Phase 9: FlashAttention-2 Prefill Tiling, SWA-4096 Bounds, and Hybrid RoPE/NoPE Partition

Pure Lean 4.37.1 core proof module (no Mathlib, no `sorry`, no custom `axiom`).
Verifies:
1. FlashAttention-2 tiled causal mask & SWA-4096 window bounds (`Br = 64`, `Bc = 64`, `chunk = 512`):
   - Exact tile partition of `[0, 512)` into `8` tiles with zero overlap and zero missed tokens.
   - Causal soundness of skipping key tiles `kj > qi`.
   - Exact `8 × 8` causal tile grid counts: `active = 36`, `skipped = 28`, `36 + 28 = 64` (exact 43.75% = `7/16`).
   - SWA-4096 tile bound: `4096 / 64 = 64`, so any query tile attends to at most `65` KV tiles regardless of context length.
2. Glimmer hybrid layer partition (`num_layers = 52`, matching `glimmer_config.hpp`):
   - `isGlobalLayer (l : Nat) : Bool := (l % 4 == 3)`
   - `isSwaLayer (l : Nat) : Bool := !isGlobalLayer l`
   - Mutual exclusion & exhaustiveness for all `l < 52`.
   - Exact counts over `List.range 52`: `39` SWA (RoPE) + `13` Global (NoPE) = `52`.
-/

namespace GlimmerPhase9

/-! ## Section 1: FlashAttention-2 Tiled Causal Mask & SWA-4096 Window Bounds -/

def Br : Nat := 64
def Bc : Nat := 64
def chunkSize : Nat := 512
def numTiles : Nat := chunkSize / Br
def swaWindow : Nat := 4096
def swaWindowTiles : Nat := swaWindow / Bc

/-- A token position `pos` lies inside tile `t` of width `tileW`. -/
def inTile (tileW t pos : Nat) : Prop :=
  t * tileW ≤ pos ∧ pos < (t + 1) * tileW

theorem chunk_div_Br : chunkSize / Br = 8 := by decide
theorem chunk_div_Bc : chunkSize / Bc = 8 := by decide
theorem chunk_mod_Br : chunkSize % Br = 0 := by decide
theorem numTiles_eq : numTiles = 8 := by decide
theorem swaWindow_div_Bc : swaWindow / Bc = 64 := by decide
theorem swaWindow_mod_Bc : swaWindow % Bc = 0 := by decide
theorem swaWindowTiles_eq : swaWindowTiles = 64 := by decide

/-- Zero missed tokens: every position in `[0, 512)` belongs to one of the `8` tiles `[0, 8)`. -/
theorem tile_cover_exhaustive (pos : Nat) (h : pos < chunkSize) :
    ∃ t, t < numTiles ∧ inTile Br t pos := by
  refine ⟨pos / Br, ?_, ?_, ?_⟩
  · unfold numTiles chunkSize Br at *; omega
  · unfold Br at *; omega
  · unfold Br at *; omega

/-- Every position in any tile `t < 8` stays strictly inside `[0, 512)`. -/
theorem tile_within_chunk (t pos : Nat) (ht : t < numTiles) (hp : inTile Br t pos) :
    pos < chunkSize := by
  unfold numTiles chunkSize Br inTile at *
  omega

/-- Zero overlap: any position belongs to at most one tile (unique tile index). -/
theorem tile_cover_unique (t₁ t₂ pos : Nat)
    (h₁ : inTile Br t₁ pos) (h₂ : inTile Br t₂ pos) : t₁ = t₂ := by
  unfold inTile Br at *
  omega

/-- Pairwise disjointness of distinct tiles of width `Br = 64`. -/
theorem tile_disjoint (t₁ t₂ pos : Nat) (hne : t₁ ≠ t₂)
    (h₁ : inTile Br t₁ pos) (h₂ : inTile Br t₂ pos) : False :=
  hne (tile_cover_unique t₁ t₂ pos h₁ h₂)

/-- Causal soundness: for any query tile `qi < 8` and key tile `kj < 8` with `kj > qi`,
    every query `q` in tile `qi` and every key `k` in tile `kj` satisfies `k > q`.
    Therefore skipping KV tiles with `kj > qi` is 100% causally sound. -/
theorem causal_skip_sound (qi kj q k : Nat)
    (_hqi : qi < numTiles) (_hkj : kj < numTiles) (hskip : kj > qi)
    (hq : inTile Br qi q) (hk : inTile Bc kj k) :
    k > q := by
  unfold inTile Br Bc at *
  omega

/-- All tile pairs `(qi, kj)` in the `8 × 8` causal tile grid. -/
def allTilePairs : List (Nat × Nat) :=
  (List.range numTiles).flatMap fun qi =>
    (List.range numTiles).map fun kj => (qi, kj)

def isActiveTile (p : Nat × Nat) : Bool := p.2 ≤ p.1
def isSkippedTile (p : Nat × Nat) : Bool := p.2 > p.1

def activeTileCount : Nat := (allTilePairs.filter isActiveTile).length
def skippedTileCount : Nat := (allTilePairs.filter isSkippedTile).length

theorem total_tile_count : allTilePairs.length = 64 := by decide
theorem active_tile_count : activeTileCount = 36 := by decide
theorem skipped_tile_count : skippedTileCount = 28 := by decide
theorem tile_grid_partition : activeTileCount + skippedTileCount = 64 := by decide

/-- Exact compute reduction ratio: `28 / 64 = 7 / 16 = 43.75%`. -/
theorem skip_ratio_exact_7_16 : skippedTileCount * 16 = 7 * allTilePairs.length := by decide
theorem skip_percent_times_100 : (skippedTileCount * 10000) / allTilePairs.length = 4375 := by decide

/-- A key tile `kj` overlaps the causal SWA-4096 window of some query `q` in tile `qi`. -/
def tileAttendedSwa (qi kj : Nat) : Prop :=
  ∃ q k, inTile Br qi q ∧ inTile Bc kj k ∧ k ≤ q ∧ q ≤ k + swaWindow

/-- Any attended KV tile for query tile `qi` lies in the contiguous index interval
    `[qi - 64, qi]` regardless of total context length. -/
theorem swa_attended_tile_range (qi kj : Nat) (h : tileAttendedSwa qi kj) :
    qi - swaWindowTiles ≤ kj ∧ kj ≤ qi := by
  rcases h with ⟨q, k, hq, hk, hcausal, hwin⟩
  rw [swaWindowTiles_eq]
  unfold inTile Br Bc swaWindow at *
  omega

/-- Number of KV tiles in `[qi - 64, qi]` is at most `65`, independent of `ctxLen`. -/
def swaCandidateTileCount (qi ctxLen : Nat) : Nat :=
  let numKvTiles := (ctxLen + Bc - 1) / Bc
  ((List.range numKvTiles).filter fun kj => (qi - swaWindowTiles ≤ kj) && (kj ≤ qi)).length

/-- Exact arithmetic bound: `qi - (qi - 64) + 1 ≤ 65` for every `qi : Nat`. -/
theorem swa_interval_width_le_65 (qi : Nat) :
    (qi + 1) - (qi - swaWindowTiles) ≤ 65 := by
  unfold swaWindowTiles swaWindow Bc
  omega

/-- Helper: length of a filtered sublist of `List.range n` retaining elements in `[lo, hi]`
    is bounded by `min n (hi + 1) - lo`. -/
private theorem range_filter_interval_le_aux (n lo hi : Nat) :
    ((List.range n).filter fun x => decide (lo ≤ x) && decide (x ≤ hi)).length ≤
      min n (hi + 1) - lo := by
  induction n with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    by_cases h : lo ≤ m ∧ m ≤ hi
    · have hfilt : List.filter (fun x => decide (lo ≤ x) && decide (x ≤ hi)) [m] = [m] := by
        simp [h.1, h.2]
      rw [hfilt, List.length_singleton]
      omega
    · have hfilt : List.filter (fun x => decide (lo ≤ x) && decide (x ≤ hi)) [m] = [] := by
        simp only [List.filter_cons, List.filter_nil]
        have : ¬(decide (lo ≤ m) && decide (m ≤ hi)) = true := by
          intro htrue
          simp only [Bool.and_eq_true, decide_eq_true_eq] at htrue
          exact h htrue
        simp [this]
      rw [hfilt, List.length_nil]
      omega

private theorem range_filter_interval_le (n lo hi : Nat) :
    ((List.range n).filter fun x => decide (lo ≤ x) && decide (x ≤ hi)).length ≤ (hi + 1) - lo := by
  have h := range_filter_interval_le_aux n lo hi
  omega

theorem swa_max_kv_tiles_le_65 (qi ctxLen : Nat) :
    swaCandidateTileCount qi ctxLen ≤ 65 := by
  unfold swaCandidateTileCount
  exact Nat.le_trans (range_filter_interval_le ((ctxLen + Bc - 1) / Bc) (qi - swaWindowTiles) qi)
    (swa_interval_width_le_65 qi)

/-! ## Section 2: Glimmer Hybrid 39 SWA (RoPE) + 13 Global (NoPE) Layer Partition -/

def numLayers : Nat := 52

def isGlobalLayer (l : Nat) : Bool := (l % 4 == 3)
def isSwaLayer (l : Nat) : Bool := !isGlobalLayer l

/-- Mutual exclusion & exhaustiveness: for every layer `l < 52`,
    `l` is an SWA (RoPE) layer iff it is not a Global (NoPE) layer. -/
theorem layer_partition_excl_exhaustive :
    ∀ l, l < numLayers → (isSwaLayer l = true ↔ isGlobalLayer l = false) := by
  intro l _hl
  unfold isSwaLayer
  cases isGlobalLayer l <;> simp

def swaLayerCount : Nat := ((List.range numLayers).filter isSwaLayer).length
def globalLayerCount : Nat := ((List.range numLayers).filter isGlobalLayer).length

theorem swa_layer_count_eq_39 : swaLayerCount = 39 := by decide
theorem global_layer_count_eq_13 : globalLayerCount = 13 := by decide
theorem layer_counts_sum_52 : swaLayerCount + globalLayerCount = 52 := by decide

end GlimmerPhase9
