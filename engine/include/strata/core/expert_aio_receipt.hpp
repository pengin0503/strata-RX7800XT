#pragma once
// Exact completion checks for a wave of borrowed expert read destinations.
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
namespace strata::core {
// A failed destroy is NOT evidence of quiescence. Keep the context identity
// intact and let the caller fail closed rather than reuse the destinations.
template<class Context,class Destroy,class Error>
bool retire_expert_aio_context(Context& ctx,Destroy&& destroy,Error&& error) {
    if(!ctx)return true;
    long rc;
    do {rc=destroy(ctx);}while(rc<0 && error()==EINTR);
    if(rc!=0)return false;
    ctx=0;
    return true;
}

template<size_t Depth>
class ExpertAioWaveReceipt {
public:
    ExpertAioWaveReceipt(size_t base,size_t issued):base_(base),issued_(issued){}
    bool accept(uint64_t id,uintptr_t object,uintptr_t expected_object,int64_t result,int64_t extra,uint64_t requested) {
        if(issued_>Depth || id<base_ || id-base_>=issued_ || object!=expected_object || extra!=0 ||
           (result>=0 && uint64_t(result)>requested))return false;
        const auto slot=size_t(id-base_);
        if(seen_[slot])return false;
        seen_[slot]=true;
        ++completed_;
        return true;
    }
    bool complete()const{return completed_==issued_;}
private:
    size_t base_,issued_,completed_=0;
    std::array<bool,Depth> seen_{};
};
} // namespace strata::core
