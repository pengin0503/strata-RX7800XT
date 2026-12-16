#pragma once

#include <cstdint>

namespace strata::core {

// The prompt room may temporarily overwrite an immutable device expert bank.
// This key says which bank the saved pinned bytes represent, not whether the
// device currently contains those bytes. A failed transfer never sets a key.
class MtpExpertSnapshot {
public:
    enum Result { Failed, Copied, Reused };

    void invalidate() { base_ = nullptr; bytes_ = 0; }

    template<class CopyAndSync>
    Result ensure(bool reuse, const void* base, uint64_t bytes, CopyAndSync&& copy_and_sync) {
        if (!base || !bytes) return Failed;
        if (reuse && base_ == base && bytes_ == bytes) return Reused;
        invalidate();
        if (!copy_and_sync()) return Failed;
        base_ = base;
        bytes_ = bytes;
        return Copied;
    }

private:
    const void* base_ = nullptr;
    uint64_t bytes_ = 0;
};

} // namespace strata::core
