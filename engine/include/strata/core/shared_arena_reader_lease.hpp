#pragma once
#include <atomic>
#include <cstdint>

namespace strata::core {

// Existing shared arena ABI: 0 unclaimed, a PID loading, all-ones filled.
// Even another thread with the *same* PID must wait for the actual reader.
// A failed/throwing reader returns its claim before unmapping the state.
class SharedArenaReaderLease {
public:
    static constexpr uint64_t filled=~uint64_t{0};
    enum class Result { waiting, acquired, ready };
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
        return true;
    }
    void relinquish() noexcept {
        if(owned_) {
            uint64_t expected=pid_;
            (void)state_->compare_exchange_strong(expected,0,std::memory_order_acq_rel);
            owned_=false;
        }
    }
private:
    std::atomic<uint64_t>* state_;
    uint64_t pid_;
    bool owned_=false;
};

} // namespace strata::core
