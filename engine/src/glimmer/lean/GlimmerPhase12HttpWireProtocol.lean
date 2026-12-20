namespace GlimmerPhase12HttpWireProtocol

/-!
# Glimmer Phase 12: HTTP/1.1 + SSE Wire Protocol Invariants

Pure Lean 4 (no Mathlib, no `sorry`, no custom axioms) formalization of:
1. Bounded Request Body Acceptance (`maxBodyBytes = 4 * 1024 * 1024 = 4194304`).
2. HTTP Chunked-Encoding / SSE Frame Termination (`n` data frames + 1 `[DONE]`).
3. Route Table Totality & Method Safety (`/v1/chat/completions`, `/v1/models`,
   `/health`, `/metrics`, unknown paths; `GET`, `POST`, other methods).
-/

/-! ## Section 1: Bounded Request Body Acceptance -/

def maxBodyBytes : Nat := 4 * 1024 * 1024

theorem maxBodyBytes_eq : maxBodyBytes = 4194304 := by
  rfl

def acceptRequest (contentLen : Nat) : Bool :=
  decide (contentLen ≤ maxBodyBytes)

def bodyStatus (contentLen : Nat) : Nat :=
  if acceptRequest contentLen then 200 else 413

theorem accepted_implies_bounded (contentLen : Nat)
    (h : acceptRequest contentLen = true) :
    contentLen ≤ 4194304 := by
  unfold acceptRequest at h
  rw [maxBodyBytes_eq] at h
  exact of_decide_eq_true h

theorem bounded_implies_accepted (contentLen : Nat)
    (h : contentLen ≤ 4194304) :
    acceptRequest contentLen = true := by
  unfold acceptRequest
  rw [maxBodyBytes_eq]
  exact decide_eq_true h

theorem oversized_rejected (contentLen : Nat)
    (h : contentLen > 4194304) :
    acceptRequest contentLen = false ∧ bodyStatus contentLen = 413 := by
  have hFalse : acceptRequest contentLen = false := by
    unfold acceptRequest
    rw [maxBodyBytes_eq]
    exact decide_eq_false (Nat.not_le_of_gt h)
  refine ⟨hFalse, ?_⟩
  unfold bodyStatus
  rw [hFalse]
  rfl

theorem boundary_exact_accepted :
    acceptRequest 4194304 = true ∧ bodyStatus 4194304 = 200 := by
  decide

theorem boundary_plus_one_rejected :
    acceptRequest 4194305 = false ∧ bodyStatus 4194305 = 413 := by
  decide

/-! ## Section 2: HTTP Chunked-Encoding / SSE Frame Termination -/

inductive SseFrame where
  | data (index : Nat)
  | done
  deriving DecidableEq, Repr

/-- Produces `n` indexed data frames followed by a single terminal `[DONE]` frame. -/
def makeDataFrames (n : Nat) : List SseFrame :=
  (List.range n).map SseFrame.data

def sseStream (n : Nat) : List SseFrame :=
  makeDataFrames n ++ [SseFrame.done]

def totalFrames (n : Nat) : Nat :=
  (sseStream n).length

def isDone : SseFrame → Bool
  | SseFrame.done => true
  | SseFrame.data _ => false

def countDone (frames : List SseFrame) : Nat :=
  frames.foldl (fun acc f => if isDone f then acc + 1 else acc) 0

def countDoneGo (acc : Nat) (frames : List SseFrame) : Nat :=
  frames.foldl (fun a f => if isDone f then a + 1 else a) acc

private theorem countDoneGo_append (acc : Nat) (xs ys : List SseFrame) :
    countDoneGo acc (xs ++ ys) = countDoneGo (countDoneGo acc xs) ys := by
  unfold countDoneGo
  exact List.foldl_append

private theorem countDoneGo_data_list (acc : Nat) (idxs : List Nat) :
    countDoneGo acc (idxs.map SseFrame.data) = acc := by
  induction idxs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    unfold countDoneGo
    simp [isDone]
    exact ih acc

theorem sseStream_length (n : Nat) :
    totalFrames n = n + 1 := by
  unfold totalFrames sseStream makeDataFrames
  simp [List.length_append, List.length_map, List.length_range]

theorem sseStream_nonempty (n : Nat) :
    totalFrames n ≥ 1 := by
  rw [sseStream_length]
  omega

/-- Strict progress: emitting any prefix of `k` frames (`k < totalFrames n`) leaves
strictly fewer remaining frames than before. -/
theorem sseStream_strict_progress (n k : Nat) (hk : k < totalFrames n) :
    totalFrames n - (k + 1) < totalFrames n - k := by
  omega

theorem sseStream_doneCount_eq_one (n : Nat) :
    countDone (sseStream n) = 1 := by
  change countDoneGo 0 (makeDataFrames n ++ [SseFrame.done]) = 1
  rw [countDoneGo_append]
  unfold makeDataFrames
  rw [countDoneGo_data_list]
  rfl

theorem sseStream_ends_with_done (n : Nat) :
    (sseStream n).getLast? = some SseFrame.done := by
  unfold sseStream
  simp

theorem sseStream_no_early_done (n : Nat) :
    countDone (makeDataFrames n) = 0 := by
  change countDoneGo 0 ((List.range n).map SseFrame.data) = 0
  exact countDoneGo_data_list 0 (List.range n)

/-! ## Section 3: Route Table Totality & Method Safety -/

inductive HttpMethod where
  | get
  | post
  | other
  deriving DecidableEq, Repr

inductive HttpPath where
  | chatCompletions
  | models
  | health
  | metrics
  | unknown
  deriving DecidableEq, Repr

inductive HttpStatus where
  | ok200
  | badRequest400
  | notFound404
  | methodNotAllowed405
  | payloadTooLarge413
  deriving DecidableEq, Repr

def HttpStatus.code : HttpStatus → Nat
  | .ok200 => 200
  | .badRequest400 => 400
  | .notFound404 => 404
  | .methodNotAllowed405 => 405
  | .payloadTooLarge413 => 413

def isValidHttpStatus (code : Nat) : Prop :=
  code = 200 ∨ code = 400 ∨ code = 404 ∨ code = 405 ∨ code = 413

def route (method : HttpMethod) (path : HttpPath) : HttpStatus :=
  match path, method with
  | .chatCompletions, .post => .ok200
  | .chatCompletions, _     => .methodNotAllowed405
  | .models, .get           => .ok200
  | .models, _              => .methodNotAllowed405
  | .health, .get           => .ok200
  | .health, _              => .methodNotAllowed405
  | .metrics, .get          => .ok200
  | .metrics, _             => .methodNotAllowed405
  | .unknown, _             => .notFound404

def dispatch (method : HttpMethod) (path : HttpPath) (contentLen : Nat) : HttpStatus :=
  if acceptRequest contentLen then
    route method path
  else
    .payloadTooLarge413

theorem route_status_valid (method : HttpMethod) (path : HttpPath) :
    isValidHttpStatus (route method path).code := by
  cases path <;> cases method <;> simp [route, HttpStatus.code, isValidHttpStatus]

theorem dispatch_total_valid_status (method : HttpMethod) (path : HttpPath) (contentLen : Nat) :
    isValidHttpStatus (dispatch method path contentLen).code := by
  unfold dispatch
  split
  · exact route_status_valid method path
  · simp [HttpStatus.code, isValidHttpStatus]

theorem get_chat_completions_is_405 :
    (route .get .chatCompletions).code = 405 := by
  rfl

def executesInference (method : HttpMethod) (path : HttpPath) (contentLen : Nat) : Bool :=
  decide (dispatch method path contentLen = .ok200 ∧ path = .chatCompletions)

theorem get_chat_completions_never_executes_inference (contentLen : Nat) :
    executesInference .get .chatCompletions contentLen = false := by
  unfold executesInference dispatch
  split
  · decide
  · decide

theorem oversized_never_executes_inference (method : HttpMethod) (path : HttpPath)
    (contentLen : Nat) (h : contentLen > 4194304) :
    executesInference method path contentLen = false ∧
    (dispatch method path contentLen).code = 413 := by
  have hRej := (oversized_rejected contentLen h).1
  refine ⟨?_, ?_⟩
  · unfold executesInference dispatch
    rw [hRej]
    simp
  · unfold dispatch
    rw [hRej]
    rfl

/-! ## Section 4: Axiom Audit -/

#print axioms accepted_implies_bounded
#print axioms oversized_rejected
#print axioms sseStream_nonempty
#print axioms sseStream_strict_progress
#print axioms sseStream_doneCount_eq_one
#print axioms route_status_valid
#print axioms dispatch_total_valid_status
#print axioms get_chat_completions_is_405
#print axioms get_chat_completions_never_executes_inference
#print axioms oversized_never_executes_inference

end GlimmerPhase12HttpWireProtocol
