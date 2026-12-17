# Native Swift mixed-stage capacity preflight

This CPU-only read-only tool prices an **exactly two-stage** plan for a
CUDA sm_86 card and a HIP gfx1101 card. A result is not a device probe,
a throughput estimate, or proof a mixed engine starts. In particular it
never enables GPU peer access, loads a weight, restores a session, or adds
the cards' VRAM into one usable pool.

```sh
python3 tools/swift_mixed_stage_plan.py docs/research/swift_mixed_stage_capacity_example.json
python3 tools/test_swift_mixed_stage_plan.py
```

The 16 GiB + 12 GiB example is **illustrative**, not observed free VRAM.
Its routed payloads are exact raw Swift IQ3_XXS roster byte counts (11.277
GiB altogether, before allocator padding); the free memory, other charges,
PCI addresses and SHA fields are demonstration inputs. Replace all those
fields with an audited per-runtime snapshot. In production, charge the
**total actual resident allocation** (including padding or any duplicate
representations), not raw file sizes.

- `prefix/suffix`: corresponding runtime's **independent** ordinal (both can
  be 0), the physical PCI address, total and current free VRAM, total
  card occupancy cap, additional reserve, role-specific fixed allocations
  and pinning allowance. Fixed bytes include embeddings/PLE on the prefix,
  head and optional drafter on the suffix, and each worker's scratch,
  runtime load and any replicated weights. The cap is not free memory:
  current occupancy is subtracted first.
- `layers`: 40 records in absolute layer order. Charge the same context
  and arithmetic assets, but report the actual local CUDA and HIP layouts
  separately. Include dense, fully resident routed experts, KV, and GDN
  state. No SSD or CPU expert spill is part of this gate. Layer 1 and PLE
  belong to the prefix. A manual cut still must pass both budgets.
- `model_sha256/session_sha256`: identity receipts for the exact model and
  immutable session settings, not proof the files were opened. The
  canonical input SHA-256 binds a result to that accounting snapshot.
- `host`: available RAM, untouched reserve and unassigned host pinning
  commitments. The native `shared_memfd_serial` plan charges one physical
  page-rounded six-slot region (two prompt, two verify, two ready-word
  pages), but charges the entire registration to **each worker**'s pinning
  allowance. The workers' existing GPU residual/scratch is in their fixed
  and layer inputs. `host_staged` instead charges two independent pinned
  landing pools plus CUDA and HIP device slabs. A verified GPU P2P route
  is not part of either plan.
- Exit 0: independent budgets admit the chosen layer range. Exit 2: malformed
  input. Exit 3: at least one budget did not fit. Failure never selects an
  active schedule. Automatic selection minimizes the more heavily loaded
  card's fraction of its independent budget; it does not predict t/s.

On hardware, bind the card PCI addresses to the runtime ordinals and
recheck budget immediately before INIT. Keep independently measured
boundaries for allocation, PCIe traffic/latency and quality. Start with
serial T=1, then exact fixed input/continuation, ragged tails, 32K Needle
and late-token timing. Abort on timeout/driver error and do not promote
a split based on this capacity arithmetic alone.
