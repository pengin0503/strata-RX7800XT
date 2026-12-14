// Cutline-12. Standalone CPU falsifier for three-row Wave32 index scoring.
// Dot / 6.3 Astra XHigh. Never linked to the engine. C++17, binary32 RN.
#include <algorithm>
#include <array>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
constexpr int D=128,H=4,T=3,K=513,W=2051;
using Key=array<float,D>; using Query=array<float,D*H>;
uint32_t rng=0xa35d0151;
uint32_t rnd(){ rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
float randn(){ int z=-6*1023; for(int i=0;i<12;i++) z+=rnd()&1023; return z*(1.f/1024.f); }
uint32_t bits(float a){uint32_t u;memcpy(&u,&a,4);return u;}
float real32(uint32_t u){float a;memcpy(&a,&u,4);return a;}
uint32_t ord(float a){if(isnan(a))return 0;uint32_t b=bits(a+0.f);return b>>31?~b:b|0x80000000U;}
float canon(const float* x,const float* y,bool fma,bool wrong=false){
    float s=0;
    for(int h=0;h<H;h++){
        float d[32];
        for(int i=0;i<32;i++){
            float v=x[i*4]*y[i*4];
            for(int j=i*4+1;j<i*4+4;j++)v=fma?fmaf(x[j],y[j],v):v+x[j]*y[j];
            d[i]=v;
        }
        if(wrong){for(int j=1;j<32;j++) d[0]+=d[j];}
        else {for(int step=16;step;step>>=1)for(int j=0;j<step;j++)d[j]+=d[j+step];}
        s+=d[0]>0?d[0]:0; x+=D;
    }return s;
}
bool ok(float v){return isfinite(v)&&(v==0.f||(abs(v)>=0x1p-60f&&abs(v)<=126*0x1p30f));}
template<size_t N>struct Limbs {
    int e=-30,r; int64_t norm=0,tail=0; array<int8_t,N> hi{},lo{};
    Limbs(const array<float,N>& x,int R):r(R){
        float v=0;for(float f:x){assert(ok(f));v=max(v,abs(f));}
        while(v>ldexpf(126.f,e))++e;
        assert(e<=30);
        for(size_t j=0;j<N;j++){
            int p=int(nearbyintf(ldexpf(x[j],-e)*R));
            // Mathematical floor, including negative input (offset is an integer).
            int a=(p+R/2+128*R)/R-128, b=p-R*a;
            assert(abs(a)<=126&&abs(b)<=R/2&&b<=127);
            hi[j]=a; lo[j]=b; norm+=abs(p); tail+=abs(b);
            assert(abs((double)x[j]*ldexp(1.,-e)*R-p)<=.5);
            if(R==16){int zz=(unsigned(b)&15)^8;assert(zz-8==b);}
        }
    }
};
long long ceildiv(long long x,long long y){return (x+y-1)/y;}
// Endpoint bins: positive binary32 high 16 bits. Floor both sides; equal bins overlap.
struct Box {float lo,hi,mid;};
Box integer_box(const Limbs<H*D>& q,const Limbs<D>& k,bool fourth){
    int R=q.r,C=k.r;
    int64_t S=0;
    for(int h=0;h<H;h++){
        int t=0,u=0,v=0,w=0;
        for(int i=0;i<D;i++){
            int j=h*D+i; t+=q.hi[j]*k.hi[i]; u+=q.lo[j]*k.hi[i];
            v+=q.hi[j]*k.lo[i]; w+=q.lo[j]*k.lo[i];
        }
        int64_t z=256LL*t+(256/R)*u+(256/C)*v;
        if(fourth)z+=256LL*w/(R*C); // toward zero, <1 per head extra
        S+=max<int64_t>(0,z);
    }
    int64_t a=(fourth||C==1)?0:q.tail*C;
    int64_t B=ceildiv(128*(a+q.norm+256),R*C)+ceildiv(512*k.norm,R*C)+4096+(fourth?4:0);
    assert(S+B<=INT32_MAX);
    if(C==16&&!fourth){
        uint32_t bq=ceildiv(128*(a+q.norm+256),R*C)+4096;
        uint32_t bk=ceildiv(512*k.norm,R*C);
        assert(bq<0x1000000u&&bk<0x1000000u);
        uint32_t qm=bq|(uint32_t(q.e+30)<<24),km=bk|(uint32_t(k.e+30)<<24);
        uint32_t b=(qm&0xffffffu)+(km&0xffffffu);
        uint32_t e=((qm>>24)+(km>>24)-68u)<<23;
        uint32_t lo=S>b ? (bits(float(S-b))+e-1)>>16:0;
        uint32_t hi=(bits(float(S+b))+e+1)>>16;
        assert(lo==(bits(nextafterf(ldexpf(float(max<int64_t>(S-B,0)),q.e+k.e-8),0.f))>>16));
        assert(hi==(bits(nextafterf(ldexpf(float(S+B),q.e+k.e-8),INFINITY))>>16));
    }
    int e=q.e+k.e-8;
    // Rounding inward risks wrong ties. Move by one ulp out for both endpoints.
    return {nextafterf(ldexpf(float(max<int64_t>(S-B,0)),e),0.f),
            nextafterf(ldexpf(float(S+B),e),INFINITY),ldexpf(float(S),e)};
}
template<size_t N> struct Half {
    array<float,N> val;double norm=0,err=0;
    Half(const array<float,N>& src){
        for(int h=0;h<int(N)/D;h++){
            double n=0,r=0;
            for(int j=h*D;j<(h+1)*D;j++){
                val[j]=float((_Float16)src[j]);assert(isfinite(val[j]));
                double x=src[j],e=x-val[j];n+=x*x;r+=e*e;
            }
            norm+=sqrt(n);err+=sqrt(r);
        }
    }
};
Box half_box(const Half<H*D>& q,const Half<D>& k){
    float s=canon(q.val.data(),k.val.data(),true);
    // Strong control: FP16 round-trip but F32 dot tree for both, NOT approximate WMMA.
    double b=(q.norm*k.err+q.err*(k.norm+k.err)+0x1p-19*(q.norm+q.err)*(k.norm+k.err));
    b=b*(1+0x1p-30)+0x1p-100;
    return {nextafterf(float(max(0.,s-b)),0.f),nextafterf(float(s+b),INFINITY),s};
}
vector<int> ids(const vector<float>& s,int n){
    int F=n/4,t=n%4;vector<int> ix(F+(t>0)),out; iota(ix.begin(),ix.end(),0);
    stable_sort(ix.begin(),ix.end(),[&](int a,int b){return ord(s[a])>ord(s[b]);});
    for(int b:ix){for(int c=0;c<(b==F?t:4);c++){out.push_back(4*b+c); if(int(out.size())==W)break;}
                   if(int(out.size())==W)break;}
    sort(out.begin(),out.end());return out;
}
template<class A>A kth(vector<A> x){nth_element(x.begin(),x.begin()+K-1,x.end(),greater<A>());return x[K-1];}
int64_t checked=0,wrong_dots=0,verified=0,half_checked=0;
// Optional real projection matrices. Hidden vectors and positions are test fixtures,
// not real Swift activations. Input file = k_gamma, k_proj(BF16), q_gamma, q_proj(BF16).
struct Project {
    using Tile=array<float,128>;
    using Basis=array<Tile,64>;
    struct Params{
        Tile gamma{}; array<Basis,H> b{};
        void read(istream& in,int heads){
            in.read((char*)gamma.data(),D*4);
            for(int h=0;h<heads;h++) for(int i=0;i<D;i++){
                uint16_t row[2048];in.read((char*)row,sizeof row);assert(in);
                for(int j=0;j<2048;j++){
                    // Every hidden dimension is nonzero. 64 independent block signs.
                    float x=real32(uint32_t(row[j])<<16);
                    b[h][j%64][i]+=(__builtin_parity(unsigned(j*0x9e3779b9u))?-x:x);
                }
            }
        }
    }q,k;
    explicit Project(const string& file) {
        ifstream s(file,ios::binary); assert(s);k.read(s,1);q.read(s,4);assert(s.peek()==EOF);
    }
    static void project(const Params& p,int heads,float* dest){
        fill_n(dest,D*heads,0.f);
        for(int j=0;j<64;j++){
            float sign=(rnd()>>31)?-1.f:1.f;
            for(int h=0;h<heads;h++)for(int i=0;i<D;i++)dest[h*D+i]+=sign*p.b[h][j][i];
        }
    }
    static void norm(float* d,const Tile& gamma,int pos){
        double r=0;
        for(int i=0;i<D;i++)r+=double(d[i])*d[i];
        float s=float(1./sqrt(r/D+1.e-6));
        for(int i=0;i<D;i++)d[i]=(s*d[i])*gamma[i];
        for(int i=0;i<32;i++){
            double theta=pos*pow(1e7,-i/32.);
            float a=d[i],b=d[i+32],c=float(cos(theta)),u=float(sin(theta));
            d[i]=a*c-b*u;d[i+32]=a*u+b*c;
        }
    }
    void make(int n,array<Query,T>& qs,vector<Key>& ks,Key& dead) const {
        rng=0x6a53b117;
        for(size_t b=0;b<ks.size();b++){
            Key y{};
            for(int c=0;c<4;c++){
                Key x;project(k,1,x.data());
                for(int i=0;i<D;i++){
                    float h=float((_Float16)x[i]);if(!b&&!c)dead[i]=h;
                    y[i]+=h;
                }
            }
            for(int i=0;i<D;i++)ks[b][i]=y[i]*.25f;
            norm(ks[b].data(),k.gamma,int(4*b));
        }
        norm(dead.data(),k.gamma,0);
        for(int t=0;t<T;t++){
            // Independent query draw, not a common hidden trace with the keys.
            project(q,H,qs[t].data());
            for(int h=0;h<H;h++)norm(qs[t].data()+h*D,q.gamma,n+t-1);
        }
    }
};
const Project* projection=nullptr;
struct Data {
    int n; array<Query,T> q; vector<Key> keys; Key dead;
    array<vector<float>,T> ref,alt;
    array<vector<int>,T> targets;
    Data(int N,const string& kind):n(N),keys((N+2)/4) {
        for(auto& row:q) for(float&x:row)x=randn();
        for(auto& k:keys)for(float&x:k)x=randn();
        for(float&x:dead)x=randn();
        if(kind=="cluster")for(auto&k:keys)for(int i=0;i<D;i++)k[i]=.75f*q[0][i]+k[i]*.125f;
        if(kind=="outlier"){for(int i=0;i<18;i++){keys[i][i]=ldexpf(1.f,10+i%5);}}
        if(kind=="shared"){q[1]=q[2]=q[0];}
        if(kind=="tie"){for(auto&k:keys)k=dead;}
        if(kind=="oneulp"){
            for(auto&r:q){r.fill(0);r[0]=1;}
            for(size_t i=0;i<keys.size();i++){keys[i].fill(0);keys[i][0]=real32(0x3f800000+(i%2));}
        }
        if(kind=="anti"){for(auto&r:q)r.fill(1);for(auto&k:keys)for(int i=0;i<64;i++){k[i+64]=-k[i];}}
        if(kind=="tail_loses"){
            for(auto&r:q){r.fill(0);r[0]=0x1p15f;}
            for(auto&k:keys){k.fill(0);k[0]=0x1p15f;} dead.fill(0);
        }
        if(projection)projection->make(n,q,keys,dead);
        for(int t=0;t<T;t++){
            int F=(n+t)/4;
            for(int i=0;i<=F;i++){
                auto x=q[t].data();auto y=i==F?dead.data():keys[i].data();float bias=i==F&&((n+t)&3)?1e9f:0;
                auto v=canon(x,y,true);ref[t].push_back(v+bias);alt[t].push_back(canon(x,y,false)+bias);
                if(i<F)wrong_dots+=(bits(v)!=bits(canon(x,y,true,true)));
            }
            targets[t]=ids(ref[t],n+t);
            if(kind=="tail_loses")assert(targets[t].back()<4*F);
        }
    }
};
struct Stats{
    int64_t rows=0,keys=0,orders=0,union16=0,uniExact=0,uniGlobal=0,oneside=0,replayed=0,over=0,lost=0,exactfp=0;
    void add(const Data& z,int R,int C,bool fourth=false){
        int fix=((z.n-1)/64)*16, nmax=int(z.keys.size());keys+=nmax;rows+=3;
        // Last incomplete tile and any newly completed group are always evaluated exactly.
        vector<int> u(fix),uw(fix),ug(fix),us(fix);
        int visits=0;
        vector<Limbs<D>> k; vector<Half<D>> hk;
        for(int i=0;i<fix;i++)if(R)k.emplace_back(z.keys[i],C);else hk.emplace_back(z.keys[i]);
        for(int t=0;t<T;t++){
            int F=(z.n+t)/4;orders+=F; assert(F>=K);
            Limbs<H*D>q(z.q[t],R?R:1);Half<H*D> hq(z.q[t]);
            vector<float>L,U,M;vector<unsigned>lo,hi; double E=0;
            for(int i=0;i<F;i++){
                auto v=z.ref[t][i];
                auto b=i>=fix?Box{v,v,v}:R?integer_box(q,k[i],fourth):half_box(hq,hk[i]);
                assert(b.lo<=v&&v<=b.hi);
                if(i<fix){
                    assert(b.lo<=z.alt[t][i]&&z.alt[t][i]<=b.hi);
                    if(R)checked+=2; else half_checked+=2;
                }
                L.push_back(b.lo);U.push_back(b.hi);M.push_back(b.mid);
                lo.push_back(bits(b.lo)>>16);hi.push_back(bits(b.hi)>>16);
                E=max({E,double(b.hi)-b.mid,double(b.mid)-b.lo});
            }
            auto pl=kth(lo),pu=kth(hi);float fl=kth(L),fu=kth(U),mc=kth(M);auto cut=kth(vector<float>(z.ref[t].begin(),z.ref[t].begin()+F));assert(fl<=cut&&cut<=fu&&pl<=pu);
            auto out=z.ref[t]; auto simple=z.ref[t];
            for(int i=0;i<fix;i++){
                simple[i]=M[i];
                if(hi[i]<pl)out[i]=-INFINITY;
                else if(lo[i]>pu)out[i]=numeric_limits<float>::max();
                else{u[i]=1;visits++;}
                if(U[i]>=fl&&L[i]<=fu)uw[i]=1;
                if(U[i]>=fl)us[i]=1;
                if(U[i]>=mc-E&&L[i]<=mc+E)ug[i]=1;
            }
            assert(ids(out,z.n+t)==z.targets[t]);verified++;
            if(ids(simple,z.n+t)!=z.targets[t])lost++;
        }
        int inc=nmax-fix;
        int a=accumulate(u.begin(),u.end(),inc);
        union16+=a;uniExact+=accumulate(uw.begin(),uw.end(),inc);
        uniGlobal+=accumulate(ug.begin(),ug.end(),inc);oneside+=accumulate(us.begin(),us.end(),inc);
        replayed+=visits+(z.n/4+(z.n+1)/4+(z.n+2)/4-3*fix);
        bool fail=a>1024;over+=fail;exactfp+=fail?nmax:a;
    }
    void print(const string& tag,string method,int bytes,int pass){
        // Unique cold payload, exact fallback plus 4 B per certified key. Not physical traffic or time.
        cout<<tag<<","<<method<<","<<rows<<","<<keys<<","<<orders<<","<<uniExact<<","<<union16<<","<<uniGlobal
            <<","<<oneside<<","<<replayed<<","<<over<<","<<lost<<","<<exactfp<<","
            <<bytes<<","<<pass<<"\n";
    }
};
void cases(const string& name,vector<int> ns){
    Stats a,b,c,d,e,f,g,h,i,j;
    for(int n:ns){
        Data z(n,name);a.add(z,1,1);b.add(z,256,1);c.add(z,256,16);d.add(z,256,256);
        e.add(z,256,16,true);f.add(z,0,0);
        g.add(z,256,2);h.add(z,256,4);i.add(z,256,8);j.add(z,256,32);
    }
    a.print(name,"HH",132,8);b.print(name,"HQ",132,16);c.print(name,"C12",196,24);
    g.print(name,"C9",148,24);h.print(name,"C10",164,24);i.print(name,"C11",180,24);j.print(name,"C13",212,24);
    d.print(name,"C16",260,24);e.print(name,"C12x",196,32);f.print(name,"half_tree",264,0);
}
int main(int argc,char**argv){
    static_assert(numeric_limits<float>::is_iec559);
    assert(fegetround()==FE_TONEAREST);
    cout<<"case,model,n_rows,full_keys,full_key_query,union_exact_endpoint,union_bin16,union_global,union_oneside,ambiguous_key_query,cap_fallback_triples,naive_changed_rows,union_after_cap,key_B,wmma_per16\n";
    if(argc==2){
        for(int i=3;i<40;i+=4){
            Project w(string(argv[1])+"/bl"+to_string(i));projection=&w;
            for(int n:{32769,40957})cases("L"+to_string(i)+"_"+to_string(n),{n});
            projection=nullptr;
        }
    }else {
        for(int b=0;b<8;b++){
            int n=32768+1024*b+508;
            cases("bin"+to_string(b),{n,n+1,n+2,n+3});
        }
        cases("16K",{16384,16385,16386,16387});cases("64K",{65536,65537,65538,65539});
        for(string name:{"shared","cluster","outlier","anti","tie","oneulp","tail_loses"})cases(name,{32769});
        cases("edge",{2052,2053,2054,2055,2056,2111,2112,2113,32766,32767,32830,32831,32832});
    }
    for(float x:{INFINITY,-INFINITY,NAN,0x1p-119f,0x1p39f})assert(!ok(x));
    cout<<"# checked_integer_both_trees="<<checked<<" checked_half_both_trees="<<half_checked
        <<" checked_id_rows="<<verified<<" alternative_accumulation_changed_scores="<<wrong_dots<<"\n";
}
