-- SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
-- SPDX-License-Identifier: LGPL-3.0-or-later
--
-- Pure Lean 4 core formalization of Track 5 (Strata 0.2.36 Fast Partial-MTP Budget & Ping-Pong Planner):
--   1. rx7800xt_16gib_uses_partial_mtp
--   2. partial_mtp_saves_vram
--   3. ping_pong_parity_distinct
--
-- Zero `sorry`, zero warnings, no external dependencies.

namespace Strata0236PartialMtp

/-- VRAM threshold in GiB separating Full-MTP (512 experts) from Fast Partial-MTP (Hot-64). -/
def fullMtpThresholdGiB : Nat := 22

/-- Default full MTP routed expert count. -/
def fullMtpExperts : Nat := 512

/-- Default Fast Partial-MTP resident hot expert count. -/
def partialMtpHotExperts : Nat := 64

/-- Strata 0.2.36 MTP expert count selector for a given VRAM budget in GiB. -/
def selectMtpExperts (vramGiB : Nat) : Nat :=
  if vramGiB >= fullMtpThresholdGiB then fullMtpExperts else partialMtpHotExperts

/-- RX 7800 XT (16 GiB < 22 GiB) selects Hot-64 Partial-MTP, and 64 < 512. -/
theorem rx7800xt_16gib_uses_partial_mtp :
    selectMtpExperts 16 = 64 ∧ 64 < 512 := by
  unfold selectMtpExperts fullMtpThresholdGiB fullMtpExperts partialMtpHotExperts
  decide

/-- Hot-64 strictly saves VRAM relative to full 512-expert MTP for any positive per-expert size. -/
theorem partial_mtp_saves_vram (expert_bytes : Nat) (h : expert_bytes > 0) :
    64 * expert_bytes < 512 * expert_bytes := by
  omega

/-- Consecutive ping-pong hipGraph steps always target distinct alternating buffers. -/
theorem ping_pong_parity_distinct (d : Nat) :
    (d % 2) ≠ ((d + 1) % 2) := by
  omega

end Strata0236PartialMtp
