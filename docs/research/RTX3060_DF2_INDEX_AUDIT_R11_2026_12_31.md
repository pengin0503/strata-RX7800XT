# RTX3060 DFlash2 DF2P index and opening audit R11

Six independent changes:
1. Replace unchecked locale-sensitive atoi/atof/sscanf narrowing with exact integral/floating parsing, rejecting overflow, partial tokens, zero/negative invalid extents, NUL/control bytes and invalid epsilon/theta.
2. Enforce the DF2P record grammar, unique keys/names, required end and no trailing records, bounded metadata and strict tap list. Unknown cfg keys remain accepted.
3. Check fixed physical block/conv-kernel settings and canonicalize the existing converter's `tap_kind=layer_input` to block-input. Reject conflicting/unknown explicit styles.
4. Validate aligned nonoverlapping tensor intervals and the opened file's extent before CUDA storage, avoid duplicating the interval/name scan, and release the raw text index before weight staging.
5. Fail explicitly requested CUDA device ordinals that are not available instead of silently using GPU 0.
6. Close partially constructed engine/streams/allocations with one RAII owner on every return/exception; no C++ allocation exception crosses the public open ABI; clear the caller's info on entry.

Model-free host RED (missing parser, then concrete alias assertion) -> full C++23 host GREEN, including malformed numeric/line/tap/extent samples and successful LF/CRLF records. CUDA 13.2 nvcc -std=c++20 -O3 --use_fast_math -arch=sm_86 dedicated backend compiles 35 kernels without warnings/errors/spills. No full-model/GPU runtime measurement.
