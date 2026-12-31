#include "strata/kernels/iq_format_contract.hpp"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
using namespace strata::kernels::iq_contract;
int main() {
    unsigned checks=0;
    auto check=[&](bool ok){++checks;if(!ok){std::fprintf(stderr,"check %u failed\n",checks);std::exit(1);}};
    for(int t=-1;t<256;++t) {
        const auto f=roles(t);
        bool gu=false,down=false,mv=false;
#define CASE_G(T) case T: gu=true;break;
        switch(t){ STRATA_GU_FMTS(CASE_G) }
#undef CASE_G
#define CASE_D(T) case T: down=true;break;
        switch(t){ STRATA_D_FMTS(CASE_D) }
#undef CASE_D
#define CASE_V(T) case T: mv=true;break;
        switch(t){ STRATA_MMVQ_FMTS(CASE_V) }
#undef CASE_V
        check(gu==f.gu && down==f.down && mv==f.mmvq);
        if (!f.embed) { check(row_bytes(t,256)==0); continue; }
        auto ref=strata::quant::type_info(t);
        check(ref!=nullptr && ref->bytes==row_bytes(t,ref->blck));
        check(row_bytes(t,-ref->blck)==0 && row_bytes(t,0)==0);
        if(ref->blck>1) check(row_bytes(t,ref->blck+1)==0);
        check(f.embed && ((!f.gu && !f.down) || f.dequant));
        check(embed_rows_grid(t, row_bytes(t,256), 65536, 256));
        check(embed_rows_grid(t, row_bytes(t,256), 1048576, 256));
        check(!embed_rows_grid(t, row_bytes(t,256)-1, 65536, 256));
        check(!embed_rows_grid(t, row_bytes(t,256), INT64_MAX, 256));
        check(rows16_grid(t,1,3,256,259)==(f.dequant && strata::kernels::dense_formats::get(t).expansion == strata::kernels::dense_formats::Expansion::flat));
        check(!rows16_grid(t,1,3,256,255));
        check(!rows16_grid(t,INT64_MAX,3,256,259));
        check(!rows16_grid(t,0,INT64_MAX,256,259));
        for(int d=0;d<150;++d) {
            auto df=roles(d);
            for(auto ff : {512,640}) {
                auto b=blob(t,d,2048,ff);
                const auto g=row_bytes(t,2048), dd=row_bytes(d,ff);
                const bool want=f.gu && df.down && g && dd;
                check(bool(b.bytes)==want);
                if(want) {
                    auto tail=(t==40||d==40)?16:0;
                    check(b.gu_row==g && b.d_row==dd && b.up_off==g*ff && b.down_off==2*g*ff &&
                        b.bytes==2*g*ff+dd*2048+tail && b.tail_off==(tail?b.bytes-tail:0));
                }
            }
        }
    }
    check(row_bytes(12,257)==0 && row_bytes(8,-32)==0);
    check(!blob(12,7,INT64_MAX-255,INT64_MAX).bytes && !blob(12,7,2048,INT64_MAX).bytes);
    check(!flat_grid(INT64_MAX-255,4) && !flat_grid(255,2) && flat_grid(256,4));
    std::printf("IQ format/role/blob: %u checks\n",checks);
}
