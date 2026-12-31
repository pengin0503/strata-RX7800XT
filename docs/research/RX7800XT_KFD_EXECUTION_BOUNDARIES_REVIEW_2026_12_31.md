# R10 native KFD execution-boundary audit

The target remains gfx1101 Wave32 / AMDHSA COv5 native KFD. No default
GPU optimization flag was promoted. This is a host-side correctness and
robustness review; GPU output parity and inference speed are unmeasured.

## Findings and changes

1. Code-object header admission now validates the little-endian ELF64
   AMDHSA shared-object architecture and COv5 ABI version. Actual ROCm
   10.2 compiler output with `-mcode-object-version=5` reports ABI 3.
   COv6 is not interchangeable with COv5 implicit arguments.
2. PT_LOAD source ranges and segment alignment are validated before
   executable allocation.
3. Executable prefetch tail and image/page allocation arithmetic reject
   wraparound; returned allocation addresses must satisfy the requested
   alignment and representable span.
4. RELA table spans, record sizes, link type and symbol indices must
   belong to the actual section, not merely the overall file.
5. Relocations use defined unsigned modulo arithmetic (including negative
   addends), and support a true non-dereferencing NONE relocation; all
   writes must target a PT_LOAD memory span.
6. Symbol and string table record spans and linked section identity are
   validated; descriptors must be complete aligned file-backed objects.
7. Descriptor ISA entry offsets must be representable, aligned and
   inside a file-backed executable PT_LOAD, not an allocation padding hole.
8. Missing kernel descriptors are not reported as successfully loaded.
9. PM4 dispatch admission checks grid and workgroup geometry before
   writing implicit arguments.
10. PM4 entry address/Wave32 checks also cover synthetic descriptors and
    other callers that did not come through the ELF parser.
11. Host emitter checks descriptor kernarg extent, preload range,
    supported SGPR properties and user-data register capacity.
12. IB dispatch capacity is checked atomically before allocating a
    kernarg record or modifying command dwords; malformed calls return an
    error rather than relying on Release-disabled assertions.
13. Native block32 codec, direct M1 and fused gate/up operators are now
    associated with their specified module and exact symbol. A unique
    legacy mangled match is retained solely for the existing Q8 repacker.
    Older general symbol lookup order is unchanged.
14. An SDMA wait callback is not completion proof: the fence value itself
    must be observed before reusing either staging slot.
15. A timed-out copy-back retains its pending fence; subsequent upload or
    flush first waits for actual retirement, and a later observed fence
    permits recovery.
16. SDMA staging slots and fence must be distinct, nonempty and
    representable on both host and GPU.
17. Upload/copy-back addresses and extents are checked before staging or
    submitting (including overlap for direct device-to-device copy).
18. Repack chunk ceil division no longer risks `uint32_t` addition
    overflow on large valid dimensions.
19. Host-mutable kernarg pointers are typed and require the complete
    explicit/implicit record to fit before forming any field pointer.
    Exhaustion preserves failure behavior; resetting restores capacity.
20. Static kernarg relocation no longer considers unbuilt IB aliases
    reusable storage or moves arguments into overlapping live IB slices.
    One concrete case is hot64 + PF128: the unbuilt PF256 view shares the
    hot64 backing slice. Relocating to that empty view used to overwrite
    the first executable command packet. Overlap now retains safe GTT
    placement and never rewrites the active stream.

21. Replay/skip submissions use actual acquired ring occupancy before
    publishing any packet; paired submissions also check capacity when a
    read pointer is unavailable.
22. Replay and paired IB addresses, complete aligned lengths, declared
    storage extent and fence addresses are validated before queue writes.

Counts group independent fixes, not tests, predicates, files or moved
definitions. Evidence: host regression tests reproduce failures on the
prior implementation, then pass; ASan/UBSan targeted tests (LSan disabled
because this sandbox cannot perform its ptrace operation); build and
load/resolve every one of the fourteen actual production ROCm 10.2
gfx1101 HSACO files, 828 descriptors. All 828 have Wave32, user SGPR
properties 0x408, no preload; four quantization manifests, four M1 and
twelve GU symbols bind to the intended module (28 symbols in total).
The compiler emits pre-existing occupancy/unroll/compatibility warnings
from unchanged HIP source. No kernel source is modified by this review.
