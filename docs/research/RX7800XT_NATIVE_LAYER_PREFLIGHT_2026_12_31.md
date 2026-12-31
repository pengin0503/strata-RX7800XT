# Native layer metadata admission before model VRAM upload

The old native adapter found and validated each target layer just before
uploading that layer. A late unsupported codec, incompatible matrix shape
or missing tensor could spend nearly a full model load before failing.
The heterogeneous budget pass also looked these tensors up independently
of actual upload.

Bind the immutable mapped tensor views for all layers first: six norm and
eight projection roles per layer. Validate the exact contracting/output
dimensions, wire-byte extent and admitted native codec (including the
separate Q4_0/Q8 capabilities) using the same projection contract as the
actual dispatch. Norm loads are F32 vectors, so their wire type/width/bytes
must match the kernel read extent; trailing singleton dimensions are
accepted. The output norm gets the same check. A malformed final layer
is rejected before the initial model embedding, staging buffers and weight
VRAM allocation. KFD driver/code-object loading and GGUF mapping/tokenizer
preparation precede this metadata gate; this is not a GPU-free model
compatibility proof.

Placement accounting and layer upload both consume the same bound views.
At 52 layers this retains 728 pointers (5,824 bytes on the Linux x64
target). Heterogeneous placement no longer repeats the 728 name lookups
over the same tensors. A valid model's payload and execution order are
unchanged; there is no new model or KV memory allocation, transfer, kernel
or precision change. A missing tensor, transpose, bad byte extent or
unadmitted codec cannot silently select another backend.

Tests use synthetic host views with a valid first and middle layer and
a broken final layer: transpose, short byte count, capability-disabled
Q4_0, missing payload/name, wrong norm dtype/width, and valid singleton
norm dimensions. The actual linked CLI and Linux host suites are checked
without downloading a model. Actual GPU/model speed remains unmeasured.
