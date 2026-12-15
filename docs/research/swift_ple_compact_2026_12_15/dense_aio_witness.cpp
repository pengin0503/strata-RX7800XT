#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <time.h>
extern "C" long __real_syscall(long n, ...);
static std::atomic<unsigned> setups{}, calls{};
static std::atomic<uint64_t> reads{};
extern "C" long __wrap_syscall(long n, ...) {
    va_list ap;
    va_start(ap,n);
    long result;
    switch (n) {
    case SYS_gettid:
        result=__real_syscall(n);
        break;
    case SYS_io_setup: {
        unsigned a=va_arg(ap,unsigned);
        auto b=va_arg(ap,aio_context_t*);
        result=__real_syscall(n,a,b);
        if (result==0) ++setups;
        break;
    }
    case SYS_io_destroy: {
        auto a=va_arg(ap,aio_context_t);
        result=__real_syscall(n,a);
        break;
    }
    case SYS_io_submit: {
        auto a=va_arg(ap,aio_context_t);
        auto b=va_arg(ap,long);
        auto c=va_arg(ap,struct iocb**);
        result=__real_syscall(n,a,b,c);
        ++calls;
        if (result > 0)
            for(long i=0;i<result;++i)
                if(c[i]->aio_lio_opcode==IOCB_CMD_PREAD) ++reads;
        break;
    }
    case SYS_io_getevents: {
        auto a=va_arg(ap,aio_context_t);
        auto b=va_arg(ap,long);
        auto c=va_arg(ap,long);
        auto d=va_arg(ap,struct io_event*);
        auto e=va_arg(ap,struct timespec*);
        result=__real_syscall(n,a,b,c,d,e);
        break;
    }
    default:
        std::fprintf(stderr,"uncovered direct syscall %ld\n",n);
        std::abort();
    }
    va_end(ap);
    return result;
}
struct Witness {
    ~Witness() {
        std::fprintf(stderr,"AIO witness setup=%u submit=%u accepted_pread=%llu\n",
          setups.load(),calls.load(),(unsigned long long)reads.load());
    }
} witness;
