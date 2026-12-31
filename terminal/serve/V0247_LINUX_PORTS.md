# Strata 0.2.47 serving on the Linux fork

## Optional GPU image-reader parking

A run config with an **existing compatible elastic GPU reader** may set
`vision.elastic: true` and `vision.release_after_encode: true` (JSON
booleans). Keep the existing model, projector, executable, engine and GPU
selection. No global GPU placement or host/SSD storage policy is enabled.
The default remains the previous idle timeout. Release-after-encode borrows
the expert cache only for a picture turn, restores the requested or CLI reserve
afterward, and asks an own CUDA/HIP reader to park GPU allocations without
discarding its mapped projector. An older reader falls back to a process
stop. The next uncached image reloads the reader; when configured and
available, a CPU reader can handle a failed GPU reload. The reader process
can still use host RAM and the GPU runtime can retain bookkeeping memory;
zero measured idle VRAM and faster decoding are **not** promises.

`vision.elastic_mib` overrides the estimate. Without an override, the
opt-in path estimates the reserve from the projector file size and current
image token limit; it is a sizing heuristic rather than a fit guarantee.
Optionally set `vision.keep_if_fits: true` to avoid repeated reloads when
one unambiguously monitored card has the full expert cache and at least
the reader reserve plus 1024 MiB free. Missing or split-device telemetry
cannot qualify. Check latency, VRAM and output on your own board before
preferring it to the existing policy.

## Queue inspection

`GET /metrics` → `live.queue` shows up to 50 waiting request IDs, elapsed
wait and prompt sizes; `queue_omitted` counts the rest. A request's queue
record is removed on admission, cancellation or completion. Opt in to
`"caller_detail": true` to add a known client class, dialect and, when supplied,
a keyed opaque session hint in the request history/queue. Caller hints are
self-reported, not authentication. No extra client plugin is required.
This port does not scan other processes, hash prompts, collect cwd, or
show raw headers or client session IDs.
