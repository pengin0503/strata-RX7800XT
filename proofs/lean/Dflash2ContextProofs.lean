/- Abstract transaction model: a failed context transfer invalidates the
   pending log and cannot be mistaken for a later successful publication. -/
namespace Strata.Dflash2

inductive Context
  | idle
  | pending
  | failed
  deriving DecidableEq

def wait (state : Context) (syncSucceeded : Bool) : Context × Bool :=
  match state with
  | .idle => (.idle, false)
  | .failed => (.failed, false)
  | .pending => if syncSucceeded then (.idle, true) else (.failed, false)

theorem failed_wait_no_publication : wait .pending false = (.failed, false) := rfl

theorem no_success_after_failure (result : Bool) :
    wait .failed result = (.failed, false) := rfl

theorem publication_requires_pending_success (state : Context) (result : Bool)
    (published : (wait state result).2 = true) : state = .pending ∧ result = true := by
  cases state <;> cases result <;> simp_all [wait]

#print axioms failed_wait_no_publication
#print axioms no_success_after_failure
#print axioms publication_requires_pending_success

end Strata.Dflash2
