# RTX3060 FFN upload and relay ownership audit R11

Six independent fixes:
1. FFN layer and LM uploads prevalidate complete source pointer displacements against PTRDIFF_MAX, including original strided Down rows. Reject invalid row groups before scratch/weights allocation; staging helper uses the same contract.
2. Gate/Up/Down plus lazy intermediate resident bytes are checked cumulatively before charge/allocation.
3. Layer upload rollback or old-scratch release failure quarantines the engine. Other layers cannot reuse uncertain DMA staging after a failed fence.
4. LM upload scratch becomes engine-owned, retained if a fence or release fails; the previous fence/accounting is checked before rebinding. Incomplete weights never publish as ready.
5. Finalization validates all uploaded layers and replay shape before releasing staging, checks the device and final fence/release, and does not destroy uncertain graph ownership after a failed fence. A null capture graph cannot be instantiated.
6. The mixed-GPU coordinator rejects weight or LM upload after the worker exists, preventing graph/event/pointer mutation concurrent with the relay.

Model-free C++23 host RED→GREEN, including ptrdiff, resident-overflow and upload-phase regressions. CUDA-enabled KFD main syntax check passed. Actual SM86 CUDA13.2 target TU compiles 294 kernels (zero spills/errors/warnings in the initial verification). Host lifecycle changes, no real GPU/fault-injection measurements.
