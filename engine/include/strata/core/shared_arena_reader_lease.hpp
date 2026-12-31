#pragma once
#include <atomic>
#include <cstdint>
#include <chrono>
#include <thread>
#if defined(__linux__)
#include <cerrno>
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::core {

// Existing shared arena ABI: 0 unclaimed, a PID loading, all-ones filled.
// Even another thread with the *same* PID must wait for the actual reader.
// A failed/throwing reader returns its claim before unmapping the state.
class SharedArenaReaderLease {
public:
    static constexpr uint64_t filled=~uint64_t{0};
    enum class Result { waiting, acquired, ready };
    enum class WaitOutcome { changed, notified, timeout, interrupted, portable };
    SharedArenaReaderLease(std::atomic<uint64_t>* state,uint64_t pid) : state_(state),pid_(pid) {}
    SharedArenaReaderLease(const SharedArenaReaderLease&)=delete;
    SharedArenaReaderLease& operator=(const SharedArenaReaderLease&)=delete;
    ~SharedArenaReaderLease() { relinquish(); }
    template<class Alive>
    Result try_claim(Alive&& alive,uint64_t& old_owner) {
        if(!state_ || !pid_ || pid_==filled) return Result::waiting;
        if(owned_) return Result::acquired;
        for(;;) {
            uint64_t cur=state_->load(std::memory_order_acquire);
            old_owner=cur;
            if(cur==filled) return Result::ready;
            if(cur==pid_ || (cur!=0 && alive(cur))) return Result::waiting;
            if(state_->compare_exchange_strong(cur,pid_,std::memory_order_acq_rel)) {
                owned_=true;
                return Result::acquired;
            }
        }
    }
    bool publish() {
        if(!owned_) return false;
        uint64_t expected=pid_;
        if(!state_->compare_exchange_strong(expected,filled,std::memory_order_acq_rel)) return false;
        owned_=false;
        wake_waiters();
        return true;
    }
    void relinquish() noexcept {
        if(owned_) {
            uint64_t expected=pid_;
            if(state_->compare_exchange_strong(expected,0,std::memory_order_acq_rel)) wake_waiters();
            owned_=false;
        }
    }
    // Followers usually wait just for a publication, not an arbitrary
    // 200 ms polling tick. Keep the bounded wait to handle killed owners
    // and older writers that do not send wakeups. The futex key is the
    // *shared* low word of the existing 64-bit PID/filled ABI.
    WaitOutcome wait_for_change(uint64_t previous,
                         std::chrono::milliseconds timeout=std::chrono::milliseconds(200)) const {
        if(!state_ || state_->load(std::memory_order_acquire)!=previous) return WaitOutcome::changed;
        if(timeout.count()<=0) return WaitOutcome::timeout;
#if defined(__linux__) && defined(SYS_futex) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if constexpr(std::atomic<uint64_t>::is_always_lock_free && sizeof(std::atomic<uint64_t>)==8) {
            const auto ms=timeout.count();
            const struct timespec ts{static_cast<time_t>(ms/1000),static_cast<long>((ms%1000)*1000000)};
            const long rc=::syscall(SYS_futex,reinterpret_cast<uint32_t*>(state_),FUTEX_WAIT,
                                    static_cast<uint32_t>(previous),&ts,nullptr,0);
            if(rc==0) return WaitOutcome::notified;
            if(errno==EAGAIN) return WaitOutcome::changed;
            if(errno==ETIMEDOUT) return WaitOutcome::timeout;
            if(errno==EINTR) return WaitOutcome::interrupted;
            // Blocked/unsupported futex (e.g. a restrictive sandbox):
            // retain the portable timed polling fallback below.
        }
#endif
        std::this_thread::sleep_for(timeout);
        return WaitOutcome::portable;
    }
private:
    void wake_waiters() noexcept {
#if defined(__linux__) && defined(SYS_futex) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if constexpr(std::atomic<uint64_t>::is_always_lock_free && sizeof(std::atomic<uint64_t>)==8)
            (void)::syscall(SYS_futex,reinterpret_cast<uint32_t*>(state_),FUTEX_WAKE,INT_MAX,nullptr,nullptr,0);
#endif
    }
    std::atomic<uint64_t>* state_;
    uint64_t pid_;
    bool owned_=false;
};

} // namespace strata::core
