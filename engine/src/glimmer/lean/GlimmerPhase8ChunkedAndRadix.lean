/-
  GlimmerPhase8ChunkedAndRadix.lean
  Pure Lean 4.37.1 core proof module (no Mathlib, zero sorry, zero custom axioms).

  Grounded in:
    - engine/src/glimmer/glimmer_config.hpp (kHiddenSize = 6656, kMaxContext = 1048576, kNumGlobalLayers = 13)
    - engine/src/glimmer/glimmer_prefix_radix_cache.hpp (kDefaultPageTokens = 64, ref_count pinning, LRU eviction)
-/

namespace GlimmerPhase8

/-! ## 1. Chunked Prefill Exact Partition & Bounded Scratchpad VRAM Ceiling -/

def chunkSize : Nat := 512
def hiddenSize : Nat := 6656
def fp16Bytes : Nat := 2
def maxContext : Nat := 1048576
def scratchpadCeilingBytes : Nat := chunkSize * hiddenSize * fp16Bytes

theorem scratchpad_ceiling_eq :
    512 * 6656 * 2 = 6815744 := by decide

theorem scratchpad_ceiling_def_eq :
    scratchpadCeilingBytes = 6815744 := by decide

theorem scratchpad_ceiling_lt_7MiB :
    scratchpadCeilingBytes < 7 * 1024 * 1024 := by decide

def numChunks (promptLen : Nat) : Nat :=
  (promptLen + 511) / 512

def chunkStart (c : Nat) : Nat :=
  c * 512

def chunkEnd (promptLen c : Nat) : Nat :=
  min promptLen ((c + 1) * 512)

def chunkTokens (promptLen c : Nat) : Nat :=
  chunkEnd promptLen c - chunkStart c

def tokenChunk (t : Nat) : Nat :=
  t / 512

def inChunk (promptLen c t : Nat) : Prop :=
  c * 512 ≤ t ∧ t < min promptLen ((c + 1) * 512)

theorem token_chunk_lt_num_chunks (promptLen t : Nat) (_hpos : 0 < promptLen) (ht : t < promptLen) :
    tokenChunk t < numChunks promptLen := by
  unfold tokenChunk numChunks
  omega

theorem token_in_own_chunk (promptLen t : Nat) (_hpos : 0 < promptLen) (ht : t < promptLen) :
    inChunk promptLen (tokenChunk t) t := by
  unfold inChunk tokenChunk
  omega

theorem token_chunk_unique (promptLen c₁ c₂ t : Nat)
    (h₁ : inChunk promptLen c₁ t) (h₂ : inChunk promptLen c₂ t) :
    c₁ = c₂ := by
  unfold inChunk at h₁ h₂
  omega

theorem chunked_prefill_exact_partition (promptLen t : Nat) (hpos : 0 < promptLen) (ht : t < promptLen) :
    ∃ c : Nat, c < numChunks promptLen ∧ inChunk promptLen c t ∧
      ∀ c' : Nat, inChunk promptLen c' t → c' = c := by
  refine ⟨tokenChunk t, token_chunk_lt_num_chunks promptLen t hpos ht,
    token_in_own_chunk promptLen t hpos ht, ?_⟩
  intro c' hc'
  exact token_chunk_unique promptLen c' (tokenChunk t) t hc'
    (token_in_own_chunk promptLen t hpos ht)

theorem chunk_tokens_le_chunk_size (promptLen c : Nat) :
    chunkTokens promptLen c ≤ 512 := by
  unfold chunkTokens chunkEnd chunkStart
  omega

theorem chunk_scratchpad_bytes_le_ceiling (promptLen c : Nat) :
    chunkTokens promptLen c * 6656 * 2 ≤ 512 * 6656 * 2 := by
  have h : chunkTokens promptLen c ≤ 512 := chunk_tokens_le_chunk_size promptLen c
  have h1 : chunkTokens promptLen c * 6656 ≤ 512 * 6656 := Nat.mul_le_mul_right 6656 h
  exact Nat.mul_le_mul_right 2 h1

theorem chunk_scratchpad_bytes_le_6815744 (promptLen c : Nat) :
    chunkTokens promptLen c * 6656 * 2 ≤ 6815744 := by
  have h := chunk_scratchpad_bytes_le_ceiling promptLen c
  rwa [scratchpad_ceiling_eq] at h

theorem chunk_scratchpad_bounded_1M (promptLen c : Nat)
    (_hctx : promptLen ≤ maxContext) (_hc : c < numChunks promptLen) :
    chunkTokens promptLen c * hiddenSize * fp16Bytes ≤ scratchpadCeilingBytes ∧
      scratchpadCeilingBytes < 7 * 1024 * 1024 := by
  exact ⟨chunk_scratchpad_bytes_le_ceiling promptLen c, scratchpad_ceiling_lt_7MiB⟩


/-! ## 2. RadixPrefixCache & Heavy-Hitter/Sink Page Compaction Safety -/

def pageTokens : Nat := 64
def sinkPages : Nat := 4

theorem sink_tokens_eq :
    sinkPages * pageTokens = 256 := by decide

structure PagePool where
  maxPages : Nat
  usedPages : Nat
  freePages : Nat
  deriving Repr, DecidableEq

def poolInvariant (p : PagePool) : Prop :=
  p.usedPages + p.freePages = p.maxPages

def allocPage (p : PagePool) : PagePool :=
  if p.freePages > 0 then
    { p with usedPages := p.usedPages + 1, freePages := p.freePages - 1 }
  else
    p

def evictPage (p : PagePool) : PagePool :=
  if p.usedPages > 0 then
    { p with usedPages := p.usedPages - 1, freePages := p.freePages + 1 }
  else
    p

theorem alloc_page_preserves_invariant (p : PagePool)
    (hinv : poolInvariant p) (hfree : p.freePages > 0) :
    poolInvariant (allocPage p) := by
  unfold allocPage poolInvariant at *
  simp [hfree]
  omega

theorem evict_page_preserves_invariant (p : PagePool)
    (hinv : poolInvariant p) (hused : p.usedPages > 0) :
    poolInvariant (evictPage p) := by
  unfold evictPage poolInvariant at *
  simp [hused]
  omega

theorem alloc_page_preserves_invariant_always (p : PagePool) (hinv : poolInvariant p) :
    poolInvariant (allocPage p) := by
  by_cases h : p.freePages > 0
  · exact alloc_page_preserves_invariant p hinv h
  · unfold allocPage
    simp [h]
    exact hinv

theorem evict_page_preserves_invariant_always (p : PagePool) (hinv : poolInvariant p) :
    poolInvariant (evictPage p) := by
  by_cases h : p.usedPages > 0
  · exact evict_page_preserves_invariant p hinv h
  · unfold evictPage
    simp [h]
    exact hinv

theorem alloc_then_evict_identity (p : PagePool) (hfree : p.freePages > 0) :
    evictPage (allocPage p) = p := by
  cases p with
  | mk maxP usedP freeP =>
    unfold allocPage evictPage
    dsimp at hfree ⊢
    simp [hfree]
    omega

theorem evict_then_alloc_identity (p : PagePool) (hused : p.usedPages > 0) :
    allocPage (evictPage p) = p := by
  cases p with
  | mk maxP usedP freeP =>
    unfold allocPage evictPage
    dsimp at hused ⊢
    simp [hused]
    omega

def canEvict (pageIdx refCount : Nat) : Prop :=
  pageIdx ≥ sinkPages ∧ refCount = 0

def canEvictB (pageIdx refCount : Nat) : Bool :=
  decide (pageIdx ≥ sinkPages) && (refCount == 0)

theorem canEvictB_iff_canEvict (pageIdx refCount : Nat) :
    canEvictB pageIdx refCount = true ↔ canEvict pageIdx refCount := by
  unfold canEvictB canEvict
  simp [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]

theorem global_sink_never_evicted (pageIdx refCount : Nat) (hsink : pageIdx < 4) :
    ¬ canEvict pageIdx refCount := by
  unfold canEvict sinkPages
  omega

theorem pinned_page_never_evicted (pageIdx refCount : Nat) (hpin : refCount > 0) :
    ¬ canEvict pageIdx refCount := by
  unfold canEvict
  omega

theorem guarded_evict_safety (pageIdx refCount : Nat) (h : canEvict pageIdx refCount) :
    pageIdx ≥ 4 ∧ refCount = 0 :=
  h

def evictPageGuarded (p : PagePool) (pageIdx refCount : Nat) : PagePool :=
  if canEvictB pageIdx refCount then evictPage p else p

theorem evict_page_guarded_preserves_invariant (p : PagePool) (pageIdx refCount : Nat)
    (hinv : poolInvariant p) :
    poolInvariant (evictPageGuarded p pageIdx refCount) := by
  unfold evictPageGuarded
  split
  · exact evict_page_preserves_invariant_always p hinv
  · exact hinv

theorem evict_page_guarded_noop_on_sink (p : PagePool) (pageIdx refCount : Nat)
    (hsink : pageIdx < 4) :
    evictPageGuarded p pageIdx refCount = p := by
  unfold evictPageGuarded
  cases hc : canEvictB pageIdx refCount with
  | false => rfl
  | true =>
    exact False.elim (global_sink_never_evicted pageIdx refCount hsink
      ((canEvictB_iff_canEvict pageIdx refCount).mp hc))

theorem evict_page_guarded_noop_on_pinned (p : PagePool) (pageIdx refCount : Nat)
    (hpin : refCount > 0) :
    evictPageGuarded p pageIdx refCount = p := by
  unfold evictPageGuarded
  cases hc : canEvictB pageIdx refCount with
  | false => rfl
  | true =>
    exact False.elim (pinned_page_never_evicted pageIdx refCount hpin
      ((canEvictB_iff_canEvict pageIdx refCount).mp hc))

end GlimmerPhase8
