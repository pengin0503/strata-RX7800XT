# RTX3060 DFlash2 CUDA execution audit R10

Existing runtime, unchanged kernel arithmetic. Five independent mechanisms:
1. Draft and profiling reject a signed 32-bit overflow of any of the eight physical graph positions; the selector anchor is checked against its actual codebook vocabulary before kernels read it.
2. Graph creation validates selector fork/join and last launch status, handles recording exceptions and ends failed capture; recapture failure cannot be reported as a usable engine.
3. Submitted context/draft failures quarantine the engine and its pinned buffers/ring. A later successful status cannot validate a partially written ring.
4. Ring invalidation checks device/fence, discards pending old-epoch output, and resets tags on rollover without signed overflow.
5. Profiling rejects pending/unbound/invalid device work, initializes and cleans up only created events, checks each stage/elapsed duration/fence, and publishes no fabricated timing after failure.

Host C++23 verification: new position/anchor/epoch tests failed to compile before implementation, then full host verification executable passed. CUDA 13.2 nvcc SM86 dedicated backend TU: 35 kernels, zero spills; extracted cubin byte-identical to baseline SHA256 `7e1a4060a4444e2bb14fac827191707aa7a5a7f577f02eeda5ef60cf14ea2030`. No real GPU speed or injected CUDA-driver error outcomes measured. No new acceleration flag enabled.
