/-
  Contracts of the streamed Swift QSA page scan and research candidates.
  Lean Core only. The properties apply to integer ranks/pages or exact integer
  scores. These are not a proof of HIP execution, FP32 ordering, or throughput.
-/

namespace Strata.Qsa

/-- Capacity test and production's conservative floor, in pages. -/
def rowsPerResolve (slots pageBound : Nat) : Nat := slots / pageBound

theorem capacity_iff (slots bound rows : Nat) (h : 0 < bound) :
    rows ≤ rowsPerResolve slots bound ↔ rows * bound ≤ slots := by
  exact Nat.le_div_iff_mul_le h

/-- Exact admission can never reject a batch whose summed upper bounds fit. -/
theorem exact_dominates_static (actual slots bound rows : Nat)
    (h : 0 < bound) (hactual : actual ≤ rows * bound)
    (hstatic : rows ≤ rowsPerResolve slots bound) : actual ≤ slots :=
  Nat.le_trans hactual ((capacity_iff slots bound rows h).mp hstatic)

/-- An overfull prefix cannot be repaired by appending rows to its union. -/
theorem overflow_sticky (before after slots : Nat)
    (hmono : before ≤ after) (hover : slots < before) : slots < after :=
  Nat.lt_of_lt_of_le hover hmono

/-- Endpoint reduction for a tile with at most one page transition.
The first page belongs here only when it starts inside this tile. -/
def pageAt (left right switch i : Nat) : Nat :=
  if i < switch then left else right

theorem endpoints_name_every_page (left right switch n i : Nat)
    (hs : 0 < switch) (hi : i < n) :
    pageAt left right switch i = pageAt left right switch 0 ∨
    pageAt left right switch i = pageAt left right switch (n - 1) := by
  by_cases h : i < switch
  · exact Or.inl (by simp [pageAt, h, hs])
  · have hr : ¬ n - 1 < switch := by omega
    exact Or.inr (by simp [pageAt, h, hr])

example : rowsPerResolve 4096 514 = 7 := by decide
example : rowsPerResolve 4112 514 = 8 := by decide



def addPage (p : Nat) (seen : List Nat) : List Nat :=
  if p ∈ seen then seen else p :: seen

theorem mem_addPage (p x : Nat) (seen : List Nat) :
    x ∈ addPage p seen ↔ x = p ∨ x ∈ seen := by
  unfold addPage
  split <;> simp_all

theorem nodup_addPage (p : Nat) (seen : List Nat) (hs : seen.Nodup) :
    (addPage p seen).Nodup := by
  unfold addPage
  split <;> simp_all

def pageUnionFrom (more seen : List Nat) : List Nat :=
  match more with
  | [] => seen
  | p :: tail => pageUnionFrom tail (addPage p seen)

theorem mem_pageUnionFrom (x : Nat) (more seen : List Nat) :
    x ∈ pageUnionFrom more seen ↔ x ∈ more ∨ x ∈ seen := by
  induction more generalizing seen with
  | nil => simp [pageUnionFrom]
  | cons p tail ih =>
    simp only [pageUnionFrom, ih, mem_addPage, List.mem_cons]
    exact ⟨fun h => h.elim (fun a => Or.inl (Or.inr a))
                 (fun h' => h'.elim (fun a => Or.inl (Or.inl a)) Or.inr),
           fun h => h.elim (fun h' => h'.elim (fun a => Or.inr (Or.inl a)) Or.inl)
                            (fun a => Or.inr (Or.inr a))⟩

theorem nodup_pageUnionFrom (more seen : List Nat) (hs : seen.Nodup) :
    (pageUnionFrom more seen).Nodup := by
  induction more generalizing seen with
  | nil => exact hs
  | cons p tail ih => exact ih _ (nodup_addPage p seen hs)

theorem pageUnionFrom_bounds (more seen : List Nat) :
    seen.length ≤ (pageUnionFrom more seen).length ∧
    (pageUnionFrom more seen).length ≤ seen.length + more.length := by
  induction more generalizing seen with
  | nil => simp [pageUnionFrom]
  | cons p tail ih =>
    have h := ih (addPage p seen)
    simp only [pageUnionFrom, List.length_cons]
    have hAdd : seen.length ≤ (addPage p seen).length ∧
        (addPage p seen).length ≤ seen.length + 1 := by
      unfold addPage
      split <;> simp
    omega

/-- The first endpoint names the left page; the second adds exactly the right
    page if there is a transition within the tile. -/
theorem endpoint_second_iff (left right switch n : Nat) (hne : left ≠ right)
    (hs : 0 < switch) (hn : 0 < n) :
    pageAt left right switch (n - 1) ≠ pageAt left right switch 0 ↔ switch < n := by
  by_cases h : n - 1 < switch
  · simp [pageAt, h, hs]
    omega
  · have hlt : switch < n := by omega
    simp [pageAt, h, hs, hne.symm, hlt]

/-- A tile scans at most two endpoint IDs; the rest need not be read. -/
theorem endpoint_reads_bound (groups tail : Nat) (ht : tail < 4) :
    2 * groups + min tail 2 ≤ 4 * groups + tail := by omega

example : 2 * (2051 / 4) + min (2051 % 4) 2 = 1026 := by decide
example : 2 * 2051 - 1 - 1026 = 3075 := by decide



/-- Rank of a page start around the only non-terminal partial page.
    The final page, even if incomplete, has the same start alignment. -/
def validStart (cut keep rank : Nat) : Prop :=
  (rank ≤ 4 * cut ∧ rank % 4 = 0) ∨
  (4 * cut + keep ≤ rank ∧ rank % 4 = keep)

theorem two_starts_force_tile_left (cut keep a b : Nat) (hk : 0 < keep ∧ keep < 4)
    (ha : validStart cut keep a) (hb : validStart cut keep b)
    (hab : a < b) (ht : a / 4 = b / 4) :
    a = 4 * cut ∧ b = 4 * cut + keep := by
  rcases ha with ha | ha <;> rcases hb with hb | hb <;> omega

theorem at_most_one_internal_start (cut keep first a b : Nat)
    (hk : 0 < keep ∧ keep < 4) (hf : first % 4 = 0)
    (ha : validStart cut keep a) (hb : validStart cut keep b)
    (haFirst : first < a) (hab : a < b) (hbEnd : b < first + 4) : False := by
  have ht : a / 4 = b / 4 := by omega
  have h := two_starts_force_tile_left cut keep a b hk ha hb hab ht
  omega

theorem full_page_alignment_one_start (a b : Nat) (ha : a % 4 = 0) (hb : b % 4 = 0)
    (ht : a / 4 = b / 4) : a = b := by omega



/-- Signed interval support for one indexer dimension, in exact integer arithmetic. -/
def support (q lo hi : Int) : Int :=
  if 0 ≤ q then q * hi else q * lo

theorem support_upper (q lo hi x : Int) (hl : lo ≤ x) (hh : x ≤ hi) :
    q * x ≤ support q lo hi := by
  unfold support
  split
  next h => exact Int.mul_le_mul_of_nonneg_left hh h
  next h => exact Int.mul_le_mul_of_nonpos_left (by omega) hl

def scoreHead (dims : List (Int × Int × Int × Int)) : Int :=
  match dims with
  | [] => 0
  | (q, _, _, x) :: rest => q * x + scoreHead rest

def upperHead (dims : List (Int × Int × Int × Int)) : Int :=
  match dims with
  | [] => 0
  | (q, lo, hi, _) :: rest => support q lo hi + upperHead rest

def validDims (dims : List (Int × Int × Int × Int)) : Prop :=
  ∀ d ∈ dims, d.2.1 ≤ d.2.2.2 ∧ d.2.2.2 ≤ d.2.2.1

theorem head_upper (dims : List (Int × Int × Int × Int)) (hv : validDims dims) :
    scoreHead dims ≤ upperHead dims := by
  induction dims with
  | nil => simp [scoreHead, upperHead]
  | cons d tail ih =>
    rcases d with ⟨q, lo, hi, x⟩
    have hd := hv (q, lo, hi, x) (List.mem_cons_self ..)
    have ht : validDims tail := fun a ha => hv a (List.mem_cons_of_mem _ ha)
    exact Int.add_le_add (support_upper q lo hi x hd.1 hd.2) (ih ht)

def scoreHeads : List (List (Int × Int × Int × Int)) → Int
  | [] => 0
  | head :: rest => max 0 (scoreHead head) + scoreHeads rest

def upperHeads : List (List (Int × Int × Int × Int)) → Int
  | [] => 0
  | head :: rest => max 0 (upperHead head) + upperHeads rest

theorem heads_upper (heads : List (List (Int × Int × Int × Int)))
    (hv : ∀ dims ∈ heads, validDims dims) : scoreHeads heads ≤ upperHeads heads := by
  induction heads with
  | nil => simp [scoreHeads, upperHeads]
  | cons head tail ih =>
    have h := head_upper head (hv head (List.mem_cons_self ..))
    have ht := ih (fun a ha => hv a (List.mem_cons_of_mem _ ha))
    have hm : max 0 (scoreHead head) ≤ max 0 (upperHead head) := by omega
    exact Int.add_le_add hm ht

theorem strict_bound_cannot_tie (heads : List (List (Int × Int × Int × Int))) (cutoff : Int)
    (hv : ∀ dims ∈ heads, validDims dims) (hp : upperHeads heads < cutoff) :
    scoreHeads heads < cutoff :=
  Int.lt_of_le_of_lt (heads_upper heads hv) hp


#print axioms capacity_iff
#print axioms exact_dominates_static
#print axioms overflow_sticky
#print axioms endpoints_name_every_page
#print axioms mem_pageUnionFrom
#print axioms nodup_pageUnionFrom
#print axioms pageUnionFrom_bounds
#print axioms endpoint_second_iff
#print axioms endpoint_reads_bound
#print axioms at_most_one_internal_start
#print axioms full_page_alignment_one_start
#print axioms strict_bound_cannot_tie

end Strata.Qsa
