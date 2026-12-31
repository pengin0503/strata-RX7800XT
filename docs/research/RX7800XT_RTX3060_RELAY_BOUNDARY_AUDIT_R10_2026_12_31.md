# Mixed-device relay runtime boundary audit

Independent runtime repairs (no mathematical or GPU kernel changes):

- Reject overflowing or invalid GTT exchange layouts before allocation: positive aligned H, positive row caps, checked byte arithmetic/alignment and host pointer range.
- Bind the selected SM86 device on the actual worker thread and handshake before accepting jobs. Report thread creation failure normally; no successful startup against an invalid/default CUDA device.
- Validate relay mode, row/layer caps, logical LM rows and offset without signed overflow. Preserve AMD-only logical logits requests when LM is not split; split LM handoff may only request actual full-layer, <=32-row jobs. Prevent sequence wrap and jobs after stop.
- Validate LM results before publishing or merging: both sides' actual vocabulary slices, completed successful matching job, exact row count and NaN rejection; preserve infinity ordering and lower-ID ties. Verify all rows before any token is changed. Legacy void merge API retained; checked merge used by caller to propagate invalid results.
- Bound the post-fence host wait; signal relay stop on timeout, prevent reuse, and stop before further queued layer work where possible. This does **not** claim cancellation of a driver-level GPU hang or already issued work.
- Publish successful-layer metrics atomically once per job, with counters reset on reinitialization. Failed layer work cannot masquerade as a measured completed layer; concurrent metric consumers no longer read torn fields.
- Validate generic strided weight upload address ranges and make CPU downward slicing transactional on allocation failure, including alias rejection and input borrowing an old output vector.

Host tests check malicious dimensions, integer wrap, malformed modes and LM offsets, actual slice identities, NaN/ties, raw upload guards and alias cases; existing relay memory-layout and split tests unchanged. CUDA-enabled Linux main syntax checks the implementation. Actual two-GPU execution/failure conditions and timing remain unmeasured in the Dot cloud.
