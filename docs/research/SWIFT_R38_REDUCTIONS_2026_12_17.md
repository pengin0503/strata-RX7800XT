# Swift R38: less repeated work and faster test feedback

Starting point: [6b4b23430e13](https://github.com/pengin0503/strata-RX7800XT/commit/6b4b23430e13c88a5bc274969d68ce4a1a4605ab). Both target GitHub workflows were green at that revision.

## CPU and test loop

- **PLE:** one ordered cache/retired-page/in-flight lookup for the three direct-file planners, instead of three copies. Old/new replay compared 1,152 tickets and 2,012,064 requested rows: bytes, reads (file offset/size/order) and counters matched. The ≤64-request planner uses 1 KiB of sorting scratch instead of 2 KiB. A pinned CPU-only all-hit issue/collect microbenchmark had median 171.84→134.29 ns for 16 requests and 706.63→601.92 ns for 64. There were no SSD reads in that timing. This is not a disk or end-to-end inference benchmark.
- **Speculation policy:** ordinary and already-committed observations share acceptance accounting, but keep timed cost samples and untimed retry ages separate. The numeric-proposal winner now has one publication path. A bulk-copy experiment for suffix lookup was *not shipped*: long committed copies were faster on the host, but some pending-token workloads took longer. Preserve the old splitter and lookup implementation in those routes.
- **CI:** remove 113 repeated Python 3.12 invocations and 24 repeated Python 3.11 invocations inside their respective suites, not 137 distinct tests. Preserve the complete test discovery and cross-version checks. Compile the same 13 sanitizer binaries in parallel, execute them in source order unchanged. Dot-cloud build-plus-run wall time was 94.330→37.702 seconds, with identical 13 binary SHA-256s and 65 assertion lines. The local comparison disabled only the cloud-incompatible leak detector in both arms; the GitHub workflow does not disable it. Run all standalone HOST CTests with two jobs in CI, with no filter.


The matched HOST CTest comparison timed the **same** builds and all 123
tests of the base tree: serial 24.67→11.55 seconds with two jobs. This is
local CTest time, and is not additive with the sanitizer wall-clock result.

## RDNA3 trials and decode host work

- **Prefill `STRATA_PF_SWIFT_EMBED=1` (default off):** GGUF embedding into the four residual streams directly, changing the embedding stage from two launches to one and omitting 128 MiB of unique intermediate reads/writes per processed 8,192-token chunk (not equivalent to HBM bytes). Mode 2 is a separate opt-in for repeated IDs on a mapped table; see [the board gate](SWIFT_PREFILL_DIRECT_EMBED_2026_12_17.md). No change to mixed vendor, images, or other backends.
- **Decode `STRATA_SWIFT_QSA_SELF_NO_SNAPSHOT=1`** (default off, requires a Swift gfx1101 solo T=1 self-commit with `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_QFUSE=0`): skip 10 graph copy nodes and 30,720 logical bytes (read + write) of indexer backups that the self-committing replay does not consume. The chosen replay now carries its own commit mode; changing environment flags does not reinterpret an already-captured graph. Check for the post-success receipt `strata verify: Swift T=1 self-commit omitted 10 QSA tail copies`; isolate the flag in warm A/B, comparing exact returned IDs and late decode as well as short responses.
- **Host verifier:** the all-resident predicate only needs to know whether any expert slot has a negative marker. Optional hardware-dispatched AVX2 sign scan short-circuits once it sees one; the scalar path is unchanged on other machines. On the Dot cloud, a warm 40×256 all-resident scan measured 3,375→613 ns. This is a host microbenchmark, not RX decode or an estimate of complete token time.
