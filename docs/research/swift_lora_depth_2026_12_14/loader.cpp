// Offline reader probe. Reject sidecars that modify even one nibble, including with a new CRC.
#include "strata/core/mtp_distill.hpp"
#include "strata/kernels/mtp_q4_packed.hpp"
#include <fstream>
#include <iostream>
using namespace strata::core::mtp_distill;
int main(int argc, char** argv){
    if(argc!=4)return 2;
    std::ifstream f(argv[1],std::ios::binary);
    char tag[8];
    Header h;
    if(!f.read(tag,8) || std::memcmp(tag,"SMTPCAP1",8) || !f.read(reinterpret_cast<char*>(h.data()),20)
       || h[0]!=2048 || h[1]!=160 || h[2]!=248320)return 3;
    std::vector<int32_t> ids(h[1]);std::vector<uint8_t> base(h[1]*1152);
    if(!f.read(reinterpret_cast<char*>(ids.data()),ids.size()*4)
       || !f.read(reinterpret_cast<char*>(base.data()),base.size()) || h!=header(2048,h[2],ids,base)) return 4;
    std::vector<uint8_t> q=base;
    std::string err;
    if(!load(argv[2],h,q,err) || load(argv[3],h,base,err) || err.find("altered")==std::string::npos) return 5;
    unsigned touched=0,blocks=0;
    for(unsigned i=0;i<h[1];++i){
        uint8_t before[1152],after[1152];
        strata::kernels::mtp_q4_packed::pack_row(base.data()+1152*i,before);
        strata::kernels::mtp_q4_packed::pack_row(q.data()+1152*i,after);
        if(std::memcmp(before,after,1024))return 6;
        touched+=std::memcmp(before+1024,after+1024,128)!=0;
        for(int b=0;b<64;b++)blocks+=std::memcmp(before+1024+b*2,after+1024+b*2,2)!=0;
    }
    if(touched>8)return 7;
    std::cout<<touched<<" "<<blocks<<"\n";
}
