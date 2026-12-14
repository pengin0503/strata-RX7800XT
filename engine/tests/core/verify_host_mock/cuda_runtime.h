#pragma once
// Only this fixture's PRIVATE include path should ever resolve to this file.
#ifndef STRATA_VERIFY_HOST_MOCK
#error "verify_host_mock is not a CUDA runtime"
#endif

using cudaGraphExec_t = void*;
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess, cudaErrorInvalidValue, cudaErrorLaunchFailure, cudaErrorNotReady };
inline cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t) {
    return *static_cast<const cudaError_t*>(exec);
}
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaErrorNotReady; }
