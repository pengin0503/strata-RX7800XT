// Model-free, real AF_UNIX transport with delayed successful partial
// nonblocking operations. A peer making progress is not permission to
// exceed a finite frame deadline.
#include "strata/mixed_split/front_link.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <sys/socket.h>
#include <unistd.h>

namespace {
thread_local bool slow_send=false, slow_recv=false;
thread_local int sends=0, recvs=0;
void delay_progress() { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
void check(bool ok,const char* what) { if(!ok) { std::fprintf(stderr,"FAIL: %s\n",what); std::exit(1); } }
}
extern "C" ssize_t __real_send(int,const void*,size_t,int);
extern "C" ssize_t __wrap_send(int fd,const void* buf,size_t count,int flags) {
    if(slow_send) { ++sends; delay_progress(); count=std::min(count,size_t(1)); }
    return __real_send(fd,buf,count,flags);
}
extern "C" ssize_t __real_recvmsg(int,struct msghdr*,int);
extern "C" ssize_t __wrap_recvmsg(int fd,struct msghdr* msg,int flags) {
    if(!slow_recv) return __real_recvmsg(fd,msg,flags);
    ++recvs; delay_progress();
    const size_t n=msg->msg_iov[0].iov_len;
    msg->msg_iov[0].iov_len=std::min(n,size_t(1));
    const ssize_t rc=__real_recvmsg(fd,msg,flags);
    msg->msg_iov[0].iov_len=n;
    return rc;
}

int main() {
    using namespace strata::mixed_split;
    int fd[2];
    std::string err;
    Frame frame;
    frame.seq=123;
    check(::socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"socket for write");
    slow_send=true;
    check(!send_frame(fd[0],frame,-1,1,err) && err=="front link: timed out","partial write obeys absolute deadline");
    check(sends<=2,"writer stops despite successful progress");
    slow_send=false;
    ::close(fd[0]);::close(fd[1]);
    check(::socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"socket for read");
    check(send_frame(fd[0],frame,-1,1000,err),"queue complete frame");
    slow_recv=true;
    Frame got;
    check(recv_frame(fd[1],got,nullptr,1,err)==Recv::Error && err=="front link: timed out",
          "partial read obeys absolute deadline");
    check(recvs<=2,"reader stops despite successful progress");
    ::close(fd[0]);::close(fd[1]);
    std::printf("deadline_progress_test: partial send/read stop after %d/%d calls\n",sends,recvs);
}
