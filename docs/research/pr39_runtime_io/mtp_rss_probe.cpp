#include "strata/core/mtp_dense_io.hpp"
#include <cstdio>
#include <memory>
#include <sys/resource.h>
#include <sys/stat.h>
#include <vector>
int main(int argc,char** argv) {
 if(argc!=3) return 64;
 std::unique_ptr<FILE,int(*)(FILE*)> f(std::fopen(argv[1],"rb"),std::fclose);
 if(!f) return 8;
 struct stat st{}; if(fstat(fileno(f.get()),&st)) return 9;
 size_t n=(size_t)st.st_size,total=0,max_wait=0;
 uint64_t hash=1469598103934665603ull;
 auto upload=[&](const void* p,size_t off,size_t b) {
  if(off!=total) return false;
  total+=b;
  max_wait=std::max(max_wait,b);
  const uint8_t* x=static_cast<const uint8_t*>(p);
  for(size_t i=0;i<b;++i) {hash^=x[i];hash*=1099511628211ull;}
  return true;
 };
 std::string err; std::vector<uint8_t> baseline;
 if(argv[2][0]=='o') {baseline.resize(n); if(fread(baseline.data(),1,n,f.get())!=n || !upload(baseline.data(),0,n)) return 1;}
 else if(!strata::core::mtp_dense_io::read_chunks(f.get(),n,nullptr,upload,err)) return 2;
 struct rusage ru{}; getrusage(RUSAGE_SELF,&ru);
 std::printf("%s bytes=%zu chunk=%zu hash=%016llx rss_kib=%ld\n",argv[2],n,max_wait,(unsigned long long)hash,ru.ru_maxrss);
 return total==n ? 0:3;
}
