# Mixed-GPU planner and actual CUDA kernel admission R11

Three independent changes:
1. One physical axis contract now drives both actual SM86 FFN initialization and mixed-GPU planning (256-element alignment, 65535 grid.y blocks, signed batch × width). The ordinary FFN split binary search and generic LM/FFN split candidate range stop at the real kernel capacity, never advertise impossible geometry merely because a synthetic VRAM budget happens to be generous. Normal 78-block measured routes are unchanged.
2. Invalid or overflowing intermediate scratch geometry returns a saturated non-fit reservation, not a wrapped small value. Existing legal scratch and nominal reserve formulas remain identical.
3. The LM upload planner limits complete source and stage extents to PTRDIFF_MAX, matching actual pointer-displacement admission in the upload implementation.

Model-free RED for the missing shared axis cap, then full C++23 KFD host GREEN including both huge-axis boundaries, explicit impossible and maximum-realizable split, LM extent overflow and intermediate accounting. Existing exhaustive small generic LM partition tests still pass. CUDA-enabled KFD main syntax check passed. GPU physical speed unmeasured; no new acceleration flags.
