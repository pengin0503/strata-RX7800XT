# KFD tree16 history and draft vocabulary

2026-12-25 · Starting point d354bb1b4 · Linux headless gfx1101

## Goal

Increase tokens committed per target pass on repeated text, code edits and
multilingual prompts. Keep target logits, target verification, EOS handling and
model files intact. No routing by input label, language, benchmark or model name.

## Approaches

The owner selected history first, then a separate sliced-head experiment.
The current shortlist only limits the ID range. Changing it first would make
history attribution difficult. A stronger constant weight already cost one
edit round. Replacing the full index with a dynamic automaton would add memory
and build work before we know if more matches help.

## Design

1. Adapt the committed-window search of [Chinook](https://github.com/danexpo/chinook/blob/c00a6c60608686ff01fb2aab0c6bedb198af410a/fn/runtime/ngram_lookup.h)
   and longest-match arbitration in [SAM-Decoding](https://github.com/hyx1999/SAM-Decoding/blob/aaf939819223147ce544e3a80f65758ac7758076/samd/draft.py).
   Retain the bounded online index and preferred verified distance. Track the
   common continuation of tied longest matches up to fifteen tokens. A shorter
   history cannot certify more tokens than it has. Incomplete scans cannot
   establish uniqueness. Use committed agreement at the same distance to
   justify deeper grafts. Back off on disagreement. Keep target verification
   for every token, including copy-only. Avoid skipping neural draft solely
   on a short initial match. No extra device round trip.
2. Independently adapt [BridgeSpec's sliced Q6_K head and ID mapping](https://github.com/kdheeraj-p/bridgespec/blob/2b846f2ff1eb95ac84e4b0488882b7e4066bff14/docs/architecture.md).
   Retain the contiguous frequent rows and give missing prompt IDs access to
   draft selection using existing weights. Map candidates to original IDs
   before selector scoring, history merge and verification. Deduplicate, check
   bounds, preserve full-vocabulary mode and avoid a per-round host transfer.
   The builder may choose tile packing or a supplemental projection after
   inspecting the existing layout. Keep the best validated combination.

## Acceptance

Test ambiguity, overlap, bounds, acceptance feedback, mapping and original ID
round trips on CPU. Compare matched target and draft files using the existing
PF64 tree16 suite, wrap, short Needle 3/3 and automatic-width practical pairs.
Include new Japanese, code, reasoning and ambiguous text. Repeat timings, count
rounds and assess task answers separately from text parity. Check aligned logits
over multiple rounds, KL at most 0.006, no swap or unintended spill, 15872 MiB
headless cap. Isolate and document regressions. Retain negative trials as
replay evidence, keep only justified gains in the active path. Other model
families, multi-device placement, training and KV formats are out of scope for
these two independent experiments.
