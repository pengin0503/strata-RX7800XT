// Read-only CPU oracle. phase_probe.py injects the actual emitter expressions below.
// Build via phase_probe.py --cpu (C++17). No GPU, ROCm or external weights required.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>
// INJECT_PROFILE
using namespace std;
constexpr int TK_T=1024, R=4, W=2051;
static_assert(sizeof(float)==4 && sizeof(int)==4);
using U=uint32_t;

float fp(U u){float v;memcpy(&v,&u,4);return v;}
U bits(float v){U u;memcpy(&u,&v,4);return u;}
#define __device__
#define __forceinline__ inline
#define __float_as_uint(v) bits(v)
// INJECT_KEY

// Native finite comparison (not the integer key code), NaN last, elder block first.
vector<int> oracle(const vector<U>& scores,int n,bool cells,U &threshold,int &above){
    const int count = cells ? n : (n+3)/4;
    vector<int> ix(count);iota(ix.begin(),ix.end(),0);
    auto block=[&](int i){return cells ? i/4 : i;};
    auto cmp=[&](int a,int b){
        float x=fp(scores[block(a)]),y=fp(scores[block(b)]);
        if(isnan(x)!=isnan(y))return !isnan(x);
        return isnan(x)||x==y ? a<b : x>y;
    };
    int need=min(W,n);
    partial_sort(ix.begin(),ix.begin()+min(count,need),ix.end(),cmp);
    vector<int> out;
    for(int i:ix){
        int root= cells ? i : 4*i, k= cells ? 1 : min(4,n-root);
        while(k-->0&&(int)out.size()<need)out.push_back(root++);
        if((int)out.size()==need) break;
    }
    threshold=order_key(fp(scores[out.back()/4]));
    above=0;
    for(int i:out)above+=order_key(fp(scores[i/4]))>threshold;
    sort(out.begin(),out.end());
    return out;
}

using Wave=array<int,32>;
Wave dpp(Wave v){
    const Wave src=v;
    for(int j:{1,2,4,8}){
        Wave prev=v;
        for(int l=0;l<32;++l)if((l&15)>=j)v[l]+=prev[l-j];
    }
    int carry=v[15];
    for(int l=16;l<32;++l)v[l]+=carry;
    int check=0;for(int l=0;l<32;++l){check+=src[l];assert(v[l]==check);}
    return v;
}

// Terminal exclusive offsets. Check every lane, even unused high threads.
using CTA=array<int,TK_T>;
CTA echo(const CTA& packed){
    CTA result{};
    Wave totals{};
    for(int i=0;i<32;++i){
        Wave local;
        copy_n(packed.begin()+32*i,32,local.begin());
        auto incl=dpp(local);
        totals[i]=incl[31];
        for(int l=0;l<32;++l) result[32*i+l]=incl[l]-local[l];
    }
    int check=0;
    for(int i=0;i<32;++i){
        const auto z=dpp(totals); // in hardware each wave independently reads and scans
        for(int l=0;l<32;++l){
            int t=32*i+l;
            result[t]+=z[i]-totals[i];
            assert(result[t]==check);
            check+=packed[t];
        }
    }
    return result;
}

pair<U,int> threshold_of(const vector<U>& key,int n){
    const int nb=(int)key.size(),per=(nb+1023)/1024;
    U prefix=0;
    int above=0;
    for(int shift:{24,16,8,0}){
        const U mask=shift==24?0u:~U(0)<<(shift+8);
        int hist[32][256]={};
        for(int b=0;b<nb;++b){
            int weight=min(4,n-4*b);
            if(weight && (key[b]&mask)==(prefix&mask))
                hist[b/(32*per)][(key[b]>>shift)&255u]+=weight;
        }
        // Warps 0..7 reduce bins in descending order and prefix-scan before publishing.
        int found=0,next=0,winning=0,base=above;
        for(int w=0;w<8;++w){
            Wave bin{};
            for(int l=0;l<32;++l)for(int j=0;j<32;++j)
                bin[l]+=hist[j][255-32*w-l];
            Wave inc=dpp(bin);
            for(int l=0;l<32;++l)if(base+inc[l]-bin[l]<W && base+inc[l]>=W){
                ++found;
                next=base+inc[l]-bin[l];
                winning=255-w*32-l;
            }
            base+=inc[31];
        }
        assert(found==1);
        prefix|=U(winning)<<shift;
        above=next;
    }
    return {prefix,above};
}

int rec[3][256],cells[9][256],record_count;
struct LaneStats{uint64_t slots=0;int groups=0,full=0,unaligned=0;};
template<int PER,bool MASK>
void lane(const U* key,int b0,int b1,U thr,int n_kv,int above,int prior,int* out,
          int& expected,LaneStats& trace){
    const int n_bid=n_kv/4, width=W;
    auto weight=[&](int b)->int{return b<n_bid ? R : int(n_kv-n_bid*R);};
    auto block_excl_scan=[&](int v,int*,int&){
        if(prior<0)expected=v;
        else assert(v==expected);
        return prior;
    };
    int* s_warp=nullptr;
    if constexpr(MASK){
        // INJECT_MASK
    }else{
        // INJECT_DIRECT
    }
}
// Geometry, NOT transaction counters. A group is either 4 source cells or a short piece.
// Separate group classes, count 64-byte segments touched per modeled wave event.
// q=0,1,2 assumes a 64-byte aligned base, 2051-cell row pitch.
struct Foot {
    int last[2][3]={};
    void add(int start,int len,long long (&sum)[3]){
        int partial=(len<4);
        for(int q=0;q<3;++q){
            int a=(q*W+start)/16+1,b=(q*W+start+len-1)/16+1;
            sum[q]+=b-a+(last[partial][q]!=a);
            last[partial][q]=b;
        }
    }
};
struct Summary{
    long long n=0,live=0,ordered=0,groups=0,direct=0,runs=0,equal=0,
        full=0,unaligned=0,strict=0,maxruns=0,blocks=0,emit_slots=0;
    long long direct_segments[3]={},mask_segments[3]={},record_segments[3]={},mask_loses=0;
    void traffic(const vector<int>& ids,int per){
        long long old=direct_segments[0]-mask_segments[0];
        int prev=-1;
        Foot d[33],m[33],r[17];int n[32]={};
        for(int i=0;i<W;){
            int b=ids[i]/4,j=b%per,t=b/per,w=t/32;
            if(w!=prev){fill_n(d,33,Foot{});fill_n(m,33,Foot{});fill_n(n,32,0);prev=w;}
            int end=i+1;
            while(end<W&&ids[end]/4==b)++end;
            d[j].add(i,end-i,direct_segments);
            m[n[t%32]++].add(i,end-i,mask_segments);
            i=end;
        }
        for(int i=0;i<W;i+=4)r[i/128].add(i,min(4,W-i),record_segments);
        mask_loses+=(direct_segments[0]-mask_segments[0])<old;
    }
    void print(){
        cout<<"{\"rows\":"<<n<<",\"sparse_rows\":"<<live<<",\"ids\":"<<ordered
            <<",\"blocks_plus_sentinel\":"<<blocks<<",\"active_wave_j\":"<<direct
            <<",\"mask_wave_loops\":"<<runs<<",\"equal_work_rows\":"<<equal
            <<",\"reduced_work_rows\":"<<strict<<",\"max_iterations_single_wave\":"<<maxruns
            <<",\"selected_blocks\":"<<groups<<",\"full_blocks\":"<<full
            <<",\"full_unaligned_16\":"<<unaligned<<",\"full_emit_wave_slots\":"<<emit_slots
            <<",\"mask_worse_than_direct_64B_q0_rows\":"<<mask_loses;
        for(auto s:{make_pair("direct",direct_segments),make_pair("mask",mask_segments),make_pair("record",record_segments)})
            cout<<",\""<<s.first<<"_64B_q012\":["<<s.second[0]<<","<<s.second[1]<<","<<s.second[2]<<"]";
        cout<<"}";
    }
};
map<string,Summary> cases;
int cell_rows=0, dispatch_replays=0;
long long lane_checks=0, unrolled_id_checks=0;
set<int> periods;
set<int> row_mod4;
template<int PER>
void replay(const vector<U>& key,U threshold,int above,const vector<int>& gold,int n,Summary* sum){
    ++dispatch_replays;
    record_count=0;
    memset(rec,0xff,sizeof(rec));memset(cells,0xff,sizeof(cells));
    const int nb=(int)key.size(),per=(nb+1023)/1024;
    assert(per<=PER && (int)gold.size()==W);
    periods.insert(per);
    array<array<U,PER>,1024> keys{};
    CTA counts{};
    for(int t=0;t<TK_T;++t){
        int a=t*per,z=min(a+per,nb);
        auto& k=keys[t];
        for(int b=a;b<z;++b)k[b-a]=key[b];
        int g=0,e=0;
        for(int b=a;b<z;++b){
            int w=min(4,n-4*b);
            if(key[b]>threshold)g+=w;
            if(key[b]==threshold)e+=w;
        }
        int packed=0;
        LaneStats blank;
        lane<PER,true>(k.data(),a,z,threshold,n,above,-1,nullptr,packed,blank);
        assert((packed&4095)==g && (packed>>12)==e);
        counts[t]=packed;
    }
    const CTA before=echo(counts);
    const int off=4+(n%4);
    vector<int> m(W+16,-1),d(W+16,-1);
    int groups=0,cost=0,runs=0,total=0,full=0,unaligned=0,maxruns=0;
    for(int w=0;w<32;++w){
        int mx=0;uint64_t active=0;
        for(int l=0;l<32;++l){
            int t=32*w+l,a=t*per,z=min(nb,a+per);
            LaneStats tr,other;
            lane<PER,true>(keys[t].data(),a,z,threshold,n,above,before[t],m.data()+off,counts[t],tr);
            lane<PER,false>(keys[t].data(),a,z,threshold,n,above,before[t],d.data()+off,counts[t],other);
            assert(tr.slots==other.slots && tr.groups==other.groups && tr.full==other.full);
            assert(__builtin_popcountll(tr.slots)==tr.groups);
            active|=tr.slots;
            mx=max(mx,tr.groups);
            groups+=tr.groups;
            full+=tr.full;
            unaligned+=tr.unaligned;
            int g=counts[t]&4095,e=counts[t]>>12,q=W-above;
            assert(total==(before[t]&4095)+min(q,before[t]>>12));
            total+=g+min(e,max(0,q-(before[t]>>12)));
        }
        cost+=__builtin_popcountll(active);
        runs+=mx;
        assert(mx<=__builtin_popcountll(active));
        maxruns=max(maxruns,mx);
    }
    assert(total==W && m==d && groups>=513 && groups<=514);
    assert(full==512 && record_count==groups);
    vector<int> r(W+16,-1),c(W+16,-1);
    for(int t=0;t<1024;++t){
        {
            auto& hist=rec;int* out=r.data()+off;
            // INJECT_EXPAND
        }
        {
            auto& hist=cells;int* out=c.data()+off;
            // INJECT_CELL_EXPAND
        }
    }
    assert(r==m && c==m);
    for(int i=0;i<(int)m.size();++i)
        assert(m[i]==(i>=off && i<off+W ? gold[i-off] : -1));
    lane_checks+=TK_T;
    unrolled_id_checks+=W*4;
    if(sum){
        sum->traffic(gold,per);
        ++sum->live;
        sum->maxruns=max(sum->maxruns,(long long)maxruns);
        sum->groups+=groups;sum->full+=full;sum->direct+=cost;sum->runs+=runs;
        sum->equal+=cost==runs;sum->strict+=cost>runs;
        sum->blocks+=nb;sum->unaligned+=unaligned;
        sum->emit_slots+=32*per;
    }
}
void one(int n,const vector<U>& bits_in,string label,bool cells){
    assert(n>0 && n<=135167 && (int)bits_in.size()==n/4+1);
    auto& summary=cases[label];++summary.n;summary.ordered+=min(n,W);
    U cut;int above;
    auto gold=oracle(bits_in,n,false,cut,above);
    if(cells){
        int other;U second;
        auto reference=oracle(bits_in,n,true,second,other);
        assert(reference==gold && cut==second && above==other);
        ++cell_rows;
    }
    if(n<=W){
        for(int i=0;i<n;++i)assert(gold[i]==i);
        return;
    }
    vector<U> key;
    for(U b:bits_in)key.push_back(order_key(fp(b)));
    auto [threshold,a]=threshold_of(key,n);
    assert(a==above && cut==threshold);
    row_mod4.insert(n&3);
    const int nb=(int)key.size();
    replay<33>(key,cut,above,gold,n,&summary);
    if(nb<=8192)replay<8>(key,cut,above,gold,n,nullptr);
    if(nb<=11264)replay<11>(key,cut,above,gold,n,nullptr);
    if(nb<=19456)replay<19>(key,cut,above,gold,n,nullptr);
}
U fixture(int mode,int b,int nb,mt19937& rng){
    static constexpr U spec[]={0,0x80000000u,0x3f800000u,0xbf800000u,1,0x80000001u,0x7f800000u,
                              0xff800000u,0x7fc00000u,0x7f800001u,0x7fffffffu,0xffc00000u};
    switch(mode){
        case 11:{
            int p=(nb+1023)/1024,l=(b/p)%8,j=b%p;
            bool selected=(l==0&&j==0)||(l==1&&j<4)||(l>=2&&l<=4&&j==3);
            return bits(float(selected));
        }
        case 0:return bits(.25f);
        case 1:return b==nb-1?0x7f800000u:bits(float(b%8));
        case 2:return spec[(b+nb)%12];
        case 3:return 0x7fc00000u;
        case 4:return bits(float(b));
        case 5:return bits(float(-b));
        case 6:return rng();
        case 7:return (b==nb-1?0xff800000u:bits(float((b*37+3)%511)));
        case 8:return bits(float((b%33)==32?2:1));
        case 9:return b==nb-1 ? bits(1e9f) : bits(float(rng()%16));
        default:{
            float v=0;
            for(int i=0;i<4;++i)v+=max(0,int(rng()&65535)-32768)*(1.0f/32768);
            return b==nb-1?bits(v+1e9f):bits(v);
        }
    }
}
void make(int n,int mode,const string& label,bool cell=false){
    mt19937 rng(U(n)*1830679u+U(mode*13)+1007);
    vector<U> a(n/4+1);
    for(int b=0;b<(int)a.size();++b)a[b]=fixture(mode,b,(int)a.size(),rng);
    one(n,a,label,cell);
}
int main(){
    auto defaults=[](const char* device,bool legacy){
        for(const auto& kv:strata::core::gfx11_discrete_exact_env(device,legacy,false))
            if(kv.first=="STRATA_TOPK_REG_MIN_BLOCKS")return stoi(kv.second);
        return -1;
    };
    assert(defaults("gfx1101",false)==4096 && defaults("gfx1101:xnack-",false)==4096);
    assert(defaults("gfx1101",true)==-1 && defaults("gfx1151",false)==-1);
    for(int n:{1,29,2047,2048,2049,2050,2051,2052,2053,2054,2055,2056,2057,2058,2059,
               28668,28669,28670,28671,28672,32767,32768,32769,40959,40960,
               65535,65536,65537,65538,65539,131071,131072,135164,135165,135166,135167})
        for(int mode=0;mode<=10;++mode)make(n,mode,"boundaries",true);
    for(int p=1;p<=33;++p)
        for(int k=-1;k<=3;++k)
            if(4096*p+k<=135167)make(4096*p+k,8,"bit_32_and_per_changes",true);
    for(int i=0;i<8;++i)
        for(int j=0;j<16;++j)for(int t=0;t<4;++t){
            int n=32768+i*1024+64*j+t;
            make(n,10,"relu4_32k_bin_"+to_string(i));
            make(n,9,"plateau16_32k");
            make(n,0,"flat_32k");
            make(n,5,"front_contiguous_32k");
            make(n,11,"alignment_trap_32k");
        }
    for(int n=16129;n<=32767;n+=31)make(n,10,"prefill_gfx11_samples");
    for(int n=65536;n<73728;n+=61)make(n,10,"relu4_64k_samples");
    int n;
    while(cin>>n){
        assert(n>0 && n<=135167);
        vector<U> raw(n/4+1);for(auto &b:raw){cin>>b;assert(cin);}
        one(n,raw,"external",true);
    }
    assert(periods.size()==33 && row_mod4.size()==4);
    cout<<"{\"cell_oracle_rows\":"<<cell_rows<<",\"specialization_replays\":"<<dispatch_replays
        <<",\"packed_lane_checks\":"<<lane_checks<<",\"emit_id_checks\":"<<unrolled_id_checks
        <<",\"actual_per_count\":"<<periods.size()<<",\"fixtures\":{";
    int i=0;
    for(auto& [name,summary]:cases){if(i++)cout<<',';cout<<'\"'<<name<<"\":";summary.print();}
    cout<<"}}\n";
}

