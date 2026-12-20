/-!
  GlimmerPhase10PagedAndLora.lean

  Formal verification (pure Lean 4.37.1 core, zero Mathlib, zero `sorry`,
  zero custom `axiom`) of two Phase 10 memory-safety invariants for the
  Muse Glimmer 1.5 30B inference engine on AMD RDNA3 (RX 7800 XT / gfx1101):

  1. PagedAttention Block-Table Address Safety
     - `pageTokens = 64`, `maxPages = 2048`, `maxCtx = 131072`
     - `maxPages * pageTokens = 131072`
     - For any `pos < 131072`: `pos / 64 < 2048`, `pos % 64 < 64`,
       and `(pos / 64) * 64 + (pos % 64) = pos` (plus uniqueness).
     - For any `physPage < maxPages`, `offset < pageTokens`, `tokBytes > 0`,
       and `pageBytes = pageTokens * tokBytes`:
       `physPage * pageBytes + offset * tokBytes + tokBytes ≤ maxPages * pageBytes`.

  2. Multi-LoRA Batched SGMV Scratchpad Bounds
     - `maxAdapters = 64`, `maxRank = 64`, `maxBatch = 16`
     - `maxBatch * maxRank * 4 = 4096` (4 KiB)
     - `4096 * 16 = 65536` (fits inside 64 KiB RDNA3 LDS with 16× headroom)
     - For any `m ≤ 16`, `r ≤ 64`: `m * r * 4 ≤ 4096`.
-/

namespace GlimmerPhase10

/-! ## Section 1: PagedAttention Block-Table Address Safety -/

def pageTokens : Nat := 64
def maxPages   : Nat := 2048
def maxCtx     : Nat := 131072

/-- Total token capacity of the paged KV pool equals `maxCtx` (131,072). -/
theorem paged_capacity_eq_maxCtx : maxPages * pageTokens = maxCtx := by
  decide

/-- Logical page index is strictly within `[0, maxPages)` for any `pos < 131072`. -/
theorem logical_page_in_bounds (pos : Nat) (h : pos < maxCtx) :
    pos / pageTokens < maxPages := by
  unfold maxCtx pageTokens maxPages at *
  omega

/-- Intra-page token offset is strictly within `[0, pageTokens)`. -/
theorem page_offset_in_bounds (pos : Nat) :
    pos % pageTokens < pageTokens := by
  unfold pageTokens
  omega

/-- Exact reconstruction of token position from logical page and offset. -/
theorem logical_page_offset_reconstruct (pos : Nat) :
    (pos / pageTokens) * pageTokens + (pos % pageTokens) = pos := by
  unfold pageTokens
  omega

/-- Uniqueness of the `(logicalPage, offset)` decomposition. -/
theorem logical_page_offset_unique (p₁ p₂ o₁ o₂ : Nat)
    (ho₁ : o₁ < pageTokens) (ho₂ : o₂ < pageTokens)
    (heq : p₁ * pageTokens + o₁ = p₂ * pageTokens + o₂) :
    p₁ = p₂ ∧ o₁ = o₂ := by
  unfold pageTokens at *
  omega

/-- Combined PagedAttention logical address decomposition and bounds theorem. -/
theorem paged_logical_address_safe (pos : Nat) (h : pos < 131072) :
    pos / 64 < 2048 ∧ pos % 64 < 64 ∧ (pos / 64) * 64 + (pos % 64) = pos := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

/-- Physical byte address upper bound (zero out-of-bounds VRAM access). -/
theorem paged_physical_addr_in_bounds
    (physPage offset tokBytes pageBytes : Nat)
    (hPage : physPage < maxPages)
    (hOff : offset < pageTokens)
    (_hTok : tokBytes > 0)
    (hPageBytes : pageBytes = pageTokens * tokBytes) :
    physPage * pageBytes + offset * tokBytes + tokBytes ≤ maxPages * pageBytes := by
  have h1 : offset + 1 ≤ pageTokens := Nat.succ_le_of_lt hOff
  have h2 : offset * tokBytes + tokBytes ≤ pageBytes := by
    calc offset * tokBytes + tokBytes
        = offset * tokBytes + 1 * tokBytes := by simp
      _ = (offset + 1) * tokBytes := by rw [← Nat.add_mul]
      _ ≤ pageTokens * tokBytes := Nat.mul_le_mul_right tokBytes h1
      _ = pageBytes := hPageBytes.symm
  have h3 : physPage + 1 ≤ maxPages := Nat.succ_le_of_lt hPage
  calc physPage * pageBytes + offset * tokBytes + tokBytes
      = physPage * pageBytes + (offset * tokBytes + tokBytes) := by
          rw [Nat.add_assoc]
    _ ≤ physPage * pageBytes + pageBytes := Nat.add_le_add_left h2 _
    _ = physPage * pageBytes + 1 * pageBytes := by simp
    _ = (physPage + 1) * pageBytes := by rw [← Nat.add_mul]
    _ ≤ maxPages * pageBytes := Nat.mul_le_mul_right pageBytes h3

/-! ## Section 2: Multi-LoRA Batched SGMV Scratchpad Bounds -/

def maxAdapters : Nat := 64
def maxRank     : Nat := 64
def maxBatch    : Nat := 16
def fp32Bytes   : Nat := 4
def rdna3LdsBytes : Nat := 65536
def scratchpadBytes : Nat := maxBatch * maxRank * fp32Bytes

/-- Worst-case FP32 SGMV intermediate scratchpad is exactly 4,096 bytes (4 KiB). -/
theorem lora_scratchpad_eq_4096 : maxBatch * maxRank * 4 = 4096 := by
  decide

/-- 16× headroom inside the 64 KiB (65,536 B) RDNA3 LDS budget. -/
theorem lora_scratchpad_lds_headroom_16x : 4096 * 16 = 65536 := by
  decide

/-- Alias matching the named LDS constant. -/
theorem lora_scratchpad_fits_rdna3_lds :
    scratchpadBytes * 16 = rdna3LdsBytes := by
  decide

/-- Any active batch `m ≤ 16` and LoRA rank `r ≤ 64` fits within the 4 KiB scratchpad. -/
theorem lora_scratchpad_in_bounds (m r : Nat) (hm : m ≤ 16) (hr : r ≤ 64) :
    m * r * 4 ≤ 4096 := by
  have h1 : m * r ≤ 16 * 64 := Nat.mul_le_mul hm hr
  calc m * r * 4
      ≤ (16 * 64) * 4 := Nat.mul_le_mul_right 4 h1
    _ = 4096 := by decide

end GlimmerPhase10
