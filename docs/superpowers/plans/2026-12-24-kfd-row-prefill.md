# KFD row-parallel prompt processing

The largest KL error was on forced row 11 after the first prediction. Test the approved independent-row design on the same 17 predictions per input. Preserve M=1 reduction order while placing workgroups for adjacent rows of the same weight tile next to each other. Keep packed scales in block-major order, all activations row-major. Process only complete blocks before SWA wrap and preserve the scalar tail. Do not promote without measured speed, logit, Needle and memory checks. Compare fresh raw prompts separately.
