# Engine execution review, 2026-12-15

Baseline: rx7800xt-opt e8fa806e. This is a control-flow review, not a
throughput or model quality measurement. The native Swift GGUF path, separate
Q4 .strata service and optional multi-card sFNX engine are different paths.
The local fault tests used production host control with synthetic device
replies. They do not constitute GPU runs.

## Native

* A CUDA-only error constant in the launcher's redundant constructor catch
  broke HIP host compilation even when that branch never ran. The mock used
  to supply the missing name. Propagate the original thread creation exception
  before publishing a job. With pthread_create returning EAGAIN, 128 attempts
  propagated and 128 retries succeeded across fresh/reused launchers.
* GEN's eight-cell margin does not guarantee that an optional 16-row lookup
  fits. Restrict the policy's offer, including exploration/padding, before
  selection rather than silently returning a short response. Host reproduction:
  context 40968, position 40968 - 8 - remaining - 1, remaining 1..7;
  DraftPolicy(16), allowed widths 1..5 and 16, fixed cost table of sixteen
  10s, choose(3, room - 1, 64). Using room=16 overran in 6/7 cases;
  using verify_room had none. This is a policy probe, not seven generations.
* Reviewed the high-level prefill chunk setup, issuer, handoff and post paths.
  No independent defect was demonstrated there. No edits to GPU kernels,
  low-level PLE or concurrent prefill work.

## Q4

* The queued speculative refresh can consume another K-1 cells after a full
  accept. With K=1..8, N=K+1..16 and 1..32 cells left, N <= cells-2, 140
  of 1,884 former offers could overrun. Narrow or use plain decoding instead;
  check elastic storage before enqueue, not after provisional writes.
* One sampling configuration now carries phase IDs, temperatures and penalties
  across GEN, batch slots, prompt reuse and speculative-to-plain transitions.
  Host protocol probe: synthetic logits [1,1,1,1,-9,-9], prompt 3,4,
  seed=1, base/think/answer=0/1/0, boundary IDs 4/5. GEN emitted 001013102;
  parallel solo, BGEN and BCO+BGEN emitted nine zeros before, now all match
  GEN. Injecting a speculative 5 then falling back now gives 050000000.
  A device argmax of -1 no longer resamples stale prefill logits.
  Request sequencing for STOP needs a separate concurrent protocol test.

## Split

* Both model variants failed to compile because an unused timing guard referred
  to nonexistent Stats. Remove it, retaining the live GenStats accounting.
* With that build fix alone as control, run Session against a checking engine
  with ctx=32, 10..22 cells after prompt, max_new=cells-8, K=1..15,
  lookup=0, FNX_DRAFT_ADAPT=0, temperatures 0 and 1, seed 11. Target and
  draft return 17 or candidates (logit,id)=(1,17),(0,19),(-1,23).
  The old clamp was after the draft writes: 20/390 runs threw. All 390 now
  fit; output IDs matched all 370 previously valid runs. Keep in-bounds
  draft calls even when the next verify trims them, preserving RNG use.
* For a 5,000-byte cache with mock four-byte cells, two different 1,024-cell
  conversations and a refused restore previously left 8,192 bytes; now 4,096,
  with the live lane intact and all 1,024 cells reusable on retry. Interrupting
  the second segment after keep=512 under a 100-byte budget now retains zero
  checkpoint bytes rather than 2,048. These are fixture sizes, not VRAM.

Run the checked-in native boundary and sampling regressions without a GPU:

```sh
g++ -std=c++17 -O1 -g -Iengine/include -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  engine/tests/native_core_review_test.cpp -o /tmp/strata-native-review
UBSAN_OPTIONS=halt_on_error=1 /tmp/strata-native-review
```
