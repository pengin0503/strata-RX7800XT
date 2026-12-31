#pragma once
// Owning CPU expert-fetch batches. No runtime or file format dependency.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif
namespace strata::core {
class FetchWorkerPool {
public:
    struct Batch {
        std::function<void()> fn;
        size_t to_claim = 0;
        alignas(64) std::atomic<size_t> remaining{0};
        alignas(64) std::atomic<bool> finished{false};
        std::mutex done_mu;
        std::condition_variable done_cv;
    };

    ~FetchWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            free_batches_.clear();
        }
        cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template<class Fn> std::shared_ptr<Batch> submit(size_t count, Fn&& fn) {
        if (count == 0) return nullptr;
        std::shared_ptr<Batch> b;
        size_t wake_count=0;
        bool wake_all=false;
        try {
            std::unique_lock<std::mutex> lk(mu_);
            if (quit_) return nullptr;
            if (!free_batches_.empty()) {
                b = std::move(free_batches_.back());
                free_batches_.pop_back();
            } else {
                lk.unlock();
                b = std::make_shared<Batch>();
                lk.lock();
                if (quit_) return nullptr;
            }
            ensure_workers_locked(count);
            if (workers_.empty()) {
                recycle_locked(b);
                return nullptr;
            }
            b->fn = std::forward<Fn>(fn);
            b->to_claim = count;
            b->remaining.store(count, std::memory_order_relaxed);
            b->finished.store(false, std::memory_order_relaxed);
            // Last potentially throwing step. A nullptr receipt means
            // no worker ever received this batch; caller can fill inline.
            queue_.push_back(b);
            wake_count=(std::min)(count,workers_.size());
            wake_all=wake_count==workers_.size() && wake_count>1;
        } catch (const std::bad_alloc&) { return nullptr; }
          catch (const std::length_error&) { return nullptr; }
        // Wake only as many workers as this batch can use, rather than
        // interrupting all dormant workers for a two- or three-expert layer.
        if(wake_all)cv_.notify_all();
        else for(size_t i=0;i<wake_count;++i)cv_.notify_one();
        return b;
    }

    static void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
        __builtin_ia32_pause();
#elif defined(_MSC_VER)
        _mm_pause();
#endif
#elif defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
    }

    static void wait(const std::shared_ptr<Batch>& b) {
        if (!b) return;
        if (b->finished.load(std::memory_order_acquire)) return;
        // Brief Zen 5 pause-spin avoids futex sleep/wake overhead when workers finish right after caller work().
        for (int spin = 0; spin < 64; ++spin) {
            if (b->finished.load(std::memory_order_acquire)) return;
            cpu_pause();
        }
        {
            std::unique_lock<std::mutex> lk(b->done_mu);
            b->done_cv.wait(lk, [&] { return b->finished.load(std::memory_order_acquire); });
        }
    }

    void wait_and_recycle(std::shared_ptr<Batch>& b) {
        if (!b) return;
        wait(b);
        b->fn = nullptr;
        if (b.use_count() == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            recycle_locked(b);
        }
        b.reset();
    }

    template<class Fn> bool start_async(const void* owner,size_t count,Fn&& fn) {
        if(!owner || !count)return false;
        // Owner directory is published before a worker can see borrowed
        // input. Reserve its capacity BEFORE submission; an OOM must never
        // orphan a running batch while its source is being closed/reused.
        std::lock_guard<std::mutex> lk(async_mu_);
        for(const auto& v:active_async_)if(v.first==owner)return false;
        try {
            if(active_async_.size()==active_async_.capacity()){
                const auto cap=active_async_.capacity();
                const auto max=active_async_.max_size();
                if(cap==max)return false;
                active_async_.reserve(cap>max/2?max:(std::max)(size_t(1),cap*2));
            }
        }
        catch(const std::bad_alloc&){return false;}
        catch(const std::length_error&){return false;}
        has_async_.store(true,std::memory_order_release);
        auto b=submit(count,std::forward<Fn>(fn));
        if(!b){if(active_async_.empty())has_async_.store(false,std::memory_order_release);return false;}
        active_async_.emplace_back(owner,std::move(b)); // reserved, noexcept ownership move
        return true;
    }

    bool wait_async(const void* owner) {
        if (!has_async_.load(std::memory_order_acquire)) return false;
        std::shared_ptr<Batch> b;
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            for(const auto& v:active_async_)if(v.first==owner){b=v.second;break;}
        }
        if(!b)return false;
        // Do not drop the owner while still waiting: a second waiter (e.g.
        // close) must also observe the same batch rather than false success.
        wait(b);
        bool removed=false;
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            for(size_t i=0;i<active_async_.size();++i)if(active_async_[i].first==owner && active_async_[i].second==b){
                if(i+1<active_async_.size())active_async_[i]=std::move(active_async_.back());
                active_async_.pop_back();removed=true;break;
            }
            if(active_async_.empty())has_async_.store(false,std::memory_order_release);
        }
        if(removed)wait_and_recycle(b); // only one waiter owns recycling
        return true;
    }

private:
    void recycle_locked(std::shared_ptr<Batch>& b) noexcept {
        if(quit_ || free_batches_.size()>=16)return;
        try {free_batches_.push_back(std::move(b));}catch(...){}
    }
    void ensure_workers_locked(size_t need) {
        const size_t target = std::min<size_t>(need, 64);
        while (workers_.size() < target) {
            try {
                workers_.emplace_back([this] { worker_loop(); });
            } catch (const std::exception&) {
                break;
            }
        }
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<Batch> b;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return quit_ || !queue_.empty(); });
                if (quit_ && queue_.empty()) return;
                b = queue_.front();
                if (--b->to_claim == 0) queue_.pop_front();
            }
            struct DoneGuard {
                Batch* b;
                ~DoneGuard() {
                    if (b->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        {
                            std::lock_guard<std::mutex> lk(b->done_mu);
                            b->finished.store(true, std::memory_order_release);
                        }
                        b->done_cv.notify_all();
                    }
                }
            } done_guard{b.get()};
            b->fn();
        }
    }

    alignas(64) std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Batch>> queue_;
    std::vector<std::shared_ptr<Batch>> free_batches_;
    std::vector<std::thread> workers_;
    bool quit_ = false;

    alignas(64) std::mutex async_mu_;
    std::vector<std::pair<const void*, std::shared_ptr<Batch>>> active_async_;
    alignas(64) std::atomic<bool> has_async_{false};
};


} // namespace strata::core
