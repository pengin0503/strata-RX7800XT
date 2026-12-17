# Swift host dispatch and L3 prefetch work reduction

These changes preserve routing, quantization, arithmetic, GPU launch configuration,
and expert order. The L3 changes affect the existing opt-in prefetch, not its
default. Counts are independent implementation changes, not A/B conditions.

## Decode dispatch

1. Reject an oversized routing window before multiplication or predictor work.
2. Defer CPU scratch setup until at least one route actually belongs to the CPU.
3. Size the job table from the CPU-routed entries, not the maximum verify window.
4. Size activation scratch only through the last token that needs it.
5. Allocate and fill the activation representation used by the active GU kernel.
6. Reuse one CPU-routing pass for the activation token mask and miss prefetch list.
7. Retire an already complete host-built GPU plan using its existing row counts.
8. Revisit only deferred CPU rows when a group of cold reads lands.
9. Settle consumed reads and detect pending/landed work in the same state pass.
10. Stop clearing completed job descriptors already reset on allocation or reuse.
11. Do not join measure-only cold reads twice.
12. Let the source initialize the pending states, not both caller and source.
13. Do not issue a prefetch for an invalid-only expert list.
14. Avoid an activation-phase clock read when nothing is quantized.
15. Start the cold-read wall timer only when the measure-only mode consumes it.
16. Use a fresh inline bitmap for Swift's eviction exclusions, with no cleanup sweep.
17. Initialize group-tail skip state only when tail skipping is enabled.
18. Let the dirty-index vector grow geometrically instead of reserving a few slots
    ahead of each small admission.

## Existing L3 prefetch

19. Skip the worker batch entirely when all next-layer experts are resident.
20. Publish one top-K vote result after every worker's disjoint logits arrive.
21. Resolve each selected RAM blob once, then share it with the row workers.
22. Final selection only sorts experts receiving positive votes.
23. Write scalar and SIMD logits straight into the shared strided output instead
    of staging and copying each worker's partial matrix.

Expert selection agrees for ties, signed zero, NaN, and infinity. A null blob
is still skipped. The final arriver acquires prior arrivals, then publishes the blob
pointers with a separate release/acquire; abort remains an escape for incomplete
batches. Cold rows retain their original relative order within each landing,
including repeated experts. The first pass still handles invalid rows, GPU
ownership, and any required host zeroing.

These reductions describe host work. On a host-built plan with all rows owned
by the GPU, both host row scans disappear. For eight L3 workers there is one
ranking pass and at most one blob lookup per pick, rather than eight. These are
operation counts, not measured end-to-end inference gains. RX 7800 XT output,
token rate, and ROCm runtime behavior still require real-board checks.
