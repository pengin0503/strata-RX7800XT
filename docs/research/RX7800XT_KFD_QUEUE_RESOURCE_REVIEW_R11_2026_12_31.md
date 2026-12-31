# R11 KFD queue, resource, and loader review

Baseline: `9f73996e1f65575fa548528eea84787805e62337`.
No HIP kernel code, default GPU optimization flag, model quantization,
sampling budget, SSD or swap behavior was changed. Real GPU execution
and performance remain unmeasured.

## 26 independent host-side correctness improvements

### Queue submission (5)

1. Single IB submissions validate the stream, its completion fence and
   actual ring space before writing any packet.
2. Standalone RELEASE_MEM validates its fence and available ring space.
3. ACE WAIT_REG_MEM + IB + RELEASE_MEM is validated atomically, including
   a nonzero wait value requiring a real, aligned wait address.
4. SDMA validates its byte-unit read cursor, packet count and available
   space before writing or ringing the doorbell. PM4 and SDMA use the
   appropriate DWORD and byte cursor units respectively.
5. A rejected SDMA staging/copy-back submission no longer consumes a
   sequence, changes slot ownership or increments telemetry. Pending
   bytes remain available for a later successful submit; callers
   propagate rejection instead of treating absent GPU work as success.
   DF2 asynchronous context submission records failures so draft/wait
   callers do not continue with stale context.

The old host model reproduced PM4 write 60→72 despite unread packets,
SDMA byte write 240→288 without occupancy checking, and a false submit
callback reporting success and sequence 1. The replacement refuses
those actions while valid packets and fence publication remain unchanged.

### Resource retirement (8)

6. GPU unmapping must succeed for the requested GPU before CPU address
   reservation restoration or BO release.
7. Restore of the CPU PROT_NONE reservation must succeed before VA reuse.
8. Driver FREE must succeed before dropping handle identity, charge and
   VA ownership. Confirmed release clears the object and is idempotent.
9. Queue destruction must succeed before doorbell or queue resources
   are released. A failed stop quarantines further buffer frees because
   a still-live queue can reference arbitrary allocations.
10. Failed retirement latches an error and disables new allocation
    rather than understating VRAM charge or recycling uncertain ranges.
11. Join snapshot workers and retire SDMA/compute/ACE queues before
    freeing their referenced shared, checkpoint and drafter buffers.
    Driver FDs close before the VA arena is discarded on teardown.
12. Preserve originating queue-create errno across cleanup calls.
13. Validate queue priority and the doorbell's mmap/window/alignment
    bounds rather than relying on malformed kernel return data.

The old unopened-driver fault injection (no device used) got EBADF yet
cleared a live buffer handle and marked a queue inactive. Tests inject
failure at each release stage and verify ownership, resume order and
quarantine independently.

### Hardware geometry and ledger (7)

14. Sysfs topology requires the numeric identity/CU fields. Known
    malformed, overflowing or conflicting duplicate fields do not
    masquerade as the requested gfx1101 device; unknown future fields are
    ignored.
15. Preserve actual numeric KFD node identity and use nonthrowing
    filesystem traversal with explicit enumeration errors.
16. CWSR allocation/ABI sizes reject invalid single-XCC geometry and
    overflow before any allocation. RX 7800 XT 60-CU CWSR size remains
    exactly 0x1b81000; the older zero/omitted num_xcc sentinel maps to 1.
17. Present GC/SDMA IP identities must be complete and compatible;
    absence of optional discovery retains the existing fallback.
18. Reject impossible VRAM arena capacities before altering the arena.
19. Reject unrecognized memory-domain identifiers instead of implicitly
    placing them in another partition.
20. Refuse impossible excessive ledger debits; do not erase another live
    allocation's VRAM charge. An existing regression deliberately relied
    on saturation-to-zero despite 4 MiB still live; it now validates
    retention and exact retirement.

### Code object and fixed mappings (6)

21. Opening a FIFO masquerading as an HSACO no longer blocks before
    regular-file validation.
22. Nonempty PT_LOAD virtual spans cannot overlap one another; empty
    spans no longer inflate executable-image allocation.
23. Duplicate descriptor names cannot create ambiguous kernel identity.
24. Invalid symbol-name bounds or terminators fail rather than silently
    skipping a malformed record.
25. A descriptor's declared section and file offset must agree with the
    actual loaded file-backed segment.
26. Even a failed MAP_FIXED mapping attempt must restore the PROT_NONE
    arena reservation prior to reuse, because MAP_FIXED can discard a
    previous reservation.

## Evidence

- Red cases were reproduced through actual host functions or explicit
  fault-injection boundaries, and tested under ASan/UBSan (LSan disabled
  because ptrace is unavailable in this environment).
- Reused the fourteen real ROCm 10.2 gfx1101 COv5 HSACO artifacts generated
  during R10; their HIP source is unchanged in the R11 baseline and this
  review. All fourteen load/resolve with 828 descriptors.
- All five changed model-free/board benchmark C++ translation units
  passed host syntax checking after queue result propagation.
- Native host focused suite reached 16/16 after changes to queue,
  resource retirement, topology and the corrected VRAM-ledger fixture.
  Re-run the same `check-kfd-host` target after applying the complete
  R11 patch set. Actual GPU queue behavior and inference speed require
  the user's RX 7800 XT hardware.
