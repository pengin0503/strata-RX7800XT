// GPU submission failures must be reported by the call that failed. The sticky
// last-error slot is thread-local and may be empty, or refer to an older kernel.
static bool pf_copy_ok(cudaError_t status, std::string& error, const char* op) {
    if (status == cudaSuccess) return true;
    error = std::string("prefill: ") + op + ": " + cudaGetErrorString(status);
    return false;
}

// Caller-owned staging buffers survive a request, but their contents do not.
// A failed record cannot protect the next write. Drain only on error; an issuer
// must already have joined before this guard runs.
struct PrefillCopyGuard {
    cudaStream_t compute, copy;
    cudaStream_t activation = nullptr;
    bool complete = false;
    ~PrefillCopyGuard() {
        if (complete) return;
        if (activation) (void) cudaStreamSynchronize(activation);
        (void) cudaStreamSynchronize(compute);
        (void) cudaStreamSynchronize(copy);
    }
};

// The stager's DMA watermark cannot advance until the host buffer has a fence.
// Early return leaves the watermark in place until finish() unblocks the pool.
template<class Ring>
static bool pf_submit_blob(Ring& m, size_t slot, const uint8_t* pinned, int job,
                           size_t bytes, bool record, std::string& error) {
    const uint8_t* src = job < 0 ? pinned : m.stager->wait(job);
    if (!src) {
        error = "prefill: expert staging failed before DMA";
        return false;
    }
    if (!pf_copy_ok(cudaMemcpyAsync(m.stage_dev[slot], src, bytes, cudaMemcpyHostToDevice, m.copy),
                    error, "expert H2D")) return false;
    if (job >= 0 && !pf_copy_ok(m.stager->issued_one(job, m.copy), error, "stager DMA fence")) return false;
    return !record || pf_copy_ok(cudaEventRecord(m.copied[slot], m.copy), error, "expert copied fence");
}
