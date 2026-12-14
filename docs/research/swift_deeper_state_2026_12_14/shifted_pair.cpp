// CPU reference. C++17, -fno-fast-math -ffp-contract=off. No model data, no HIP timing.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstdlib>
using std::array;
using Vec=std::vector<float>;
constexpr int S=128,K=16,H=32,Q=K*S,V=H*S,C=2*Q+V,L=30,N=S*V;
struct Input {array<float,C> x; array<float,H> gate,beta;};
struct Log {array<float,V> d; array<float,H> g;};
struct Hist {array<float,C*3> x;};
static_assert(sizeof(Input)==(C+2*H)*4);
static_assert(sizeof(Log)==(V+H)*4);
static uint32_t rng=0x4274042;
static float rv(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(int(rng%2048)-1024)/8192.f;}
static Input row(){Input r;for(auto& x:r.x)x=rv();for(auto& x:r.gate)x=-std::abs(rv());for(auto& x:r.beta)x=.5f+rv();return r;}
#define test(b) do{if(!(b)){std::cerr << "failed line " << __LINE__ << ": " << #b << "\n"; std::exit(1);}}while(false)
static bool same(const Vec& a,const Vec& b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*4);}
static int key(int h,bool grouped){return grouped?h/2:h%K;}
// Baseline: linear row traversal within each 32-term group, followed by ordered left fold.
static void reference(Vec& m,const Input& t,bool grouped,float* y,Log* memo=nullptr){
  for(int h=0;h<H;h++){
    const int q=key(h,grouped)*S; const float g=std::exp(t.gate[h]);
    if(memo)memo->g[h]=g;
    for(int j=0;j<S;j++){
      const int c=h*S+j; float accum[4]={};
      for(int r=0;r<S;r++) accum[r/32]=std::fma(m[r*V+c],t.x[Q+q+r],accum[r/32]);
      const float kv=((accum[0]+accum[1])+accum[2])+accum[3];
      const float delta=(t.x[2*Q+c]-g*kv)*t.beta[h];
      if(memo)memo->d[c]=delta;
      float out[4]={};
      for(int r=0;r<S;r++){
        float& s=m[r*V+c];
        s=std::fma(g,s,t.x[Q+q+r]*delta);
        if(y)out[r/32]=std::fma(s,t.x[q+r],out[r/32]);
      }
      if(y)y[c]=((out[0]+out[1])+out[2])+out[3];
    }
  }
}
// Independent state-in-registers layout: one col per lane; 4 groups of 32 rows.
// A supplied factor may be used only on row zero. out points to CURRENT rows, excluding history.
static void window(Vec& m,const Input* rows,int n,bool grouped,int prior,float* out,
                   const Log* first=nullptr,Log* save=nullptr){
  test(n>=1&&n<=4&&prior>=0&&prior<=1);
  for(int h=0;h<H;h++){
    const int q=key(h,grouped)*S;
    for(int tile=0;tile<4;tile++)for(int lane=0;lane<32;lane++){
      const int col=h*S+tile*32+lane;float z[4][32];
      for(int a=0;a<4;a++)for(int r=0;r<32;r++)z[a][r]=m[(a*32+r)*V+col];
      for(int i=0;i<n;i++){
        const auto& t=rows[i];float g,d;
        if(i==0&&first){g=first->g[h];d=first->d[col];}
        else {
          g=std::exp(t.gate[h]);float sum[4]={};
          for(int a=0;a<4;a++)for(int r=0;r<32;r++)
            sum[a]=std::fma(z[a][r],t.x[Q+q+32*a+r],sum[a]);
          const float kv=sum[0]+sum[1]+sum[2]+sum[3];
          d=(t.x[2*Q+col]-g*kv)*t.beta[h];
        }
        if(i==0&&save){save->g[h]=g;save->d[col]=d;}
        float red[4]={}; const bool need=out&&i>=prior;
        for(int a=0;a<4;a++)for(int r=0;r<32;r++){
          auto& x=z[a][r];
          x=std::fma(g,x,t.x[Q+q+a*32+r]*d);
          if(need)red[a]=std::fma(x,t.x[q+a*32+r],red[a]);
        }
        if(need)out[(i-prior)*V+col]=red[0]+red[1]+red[2]+red[3];
      }
      for(int a=0;a<4;a++)for(int r=0;r<32;r++)m[(a*32+r)*V+col]=z[a][r];
    }
  }
}
static void conv(Hist& z,const Input& raw){
  std::memmove(z.x.data(),z.x.data()+C,2*C*sizeof(float));
  std::memcpy(z.x.data()+2*C,raw.x.data(),C*sizeof(float));
}
int main(){
  // Test the current and grouped head maps in otherwise identical full-sized layers.
  long long elems=0,pre=0,firsts=0,tails=0,conv_ex=0,negative=0;
  for(bool grouped:{false,true}){
    std::vector<Input> scratch(L*4+2);const Input sentinel=row();
    scratch.front()=scratch.back()=sentinel;
    for(int l=0;l<L;l++){
      auto buf=scratch.data()+1+4*l;
      for(int i=0;i<3;i++)buf[i]=row();
      if(l+1<L)buf[4]=sentinel;
      Vec m(N);for(auto& x:m)x=rv();
      const Input x=buf[0];
      Vec ref=m,discard=m;Log g0;
      reference(ref,x,grouped,nullptr,&g0);
      window(discard,buf,1,grouped,0,nullptr);
      test(same(discard,ref)); firsts+=N;
      // Anchor, abort/exit after one window, replay retained root from unmodified M.
      Vec exited=m;window(exited,buf,1,grouped,0,nullptr);
      test(same(exited,ref));tails+=N;
      auto y1=row(),y2=row(),y3=row();
      buf[1]=y1;buf[2]=y2;buf[3]=y3;
      test(!std::memcmp(&x,&buf[0],sizeof(Input)));
      test(!std::memcmp(&buf[4],&sentinel,sizeof(Input)));
      Vec scores(V*3);
      array<Vec,3> checkpoints;
      for(int i=0;i<3;i++){reference(ref,buf[i+1],grouped,scores.data()+V*i);checkpoints[i]=ref;}
      Log late;
      for(int route=0;route<3;route++){
        Vec tmp=m,got(3*V+2,-999.f);
        window(tmp,buf,4,grouped,1,got.data()+1,route==1?&g0:nullptr,route==2?&late:nullptr);
        test(got.front()==-999.f&&got.back()==-999.f);
        test(!std::memcmp(scores.data(),got.data()+1,sizeof(float)*V*3));
        pre+=3*V;
        if(route==2)test(!std::memcmp(&g0,&late,sizeof(Log)));
        for(int b=1;b<=3;b++){
          Vec published=m;
          window(published,buf,1+b,grouped,0,nullptr,route==0?nullptr:(route==1?&g0:&late));
          test(same(published,checkpoints[b-1]));elems+=N;
        }
      }
      // Correct count B for convolution, not B+1. Use synthetic raw channels, separate from normalized inputs.
      Hist hist{};for(auto& e:hist.x)e=rv();
      Input raw[4]={row(),row(),row(),row()};
      conv(hist,raw[0]);
      for(int b=1;b<=3;b++){
        Hist actual=hist,wrong=hist;
        for(int i=1;i<=b;i++)conv(actual,raw[i]);
        for(int i=0;i<=b;i++)conv(wrong,raw[i]);
        for(int j=0;j<3;j++){
          const float* src=j<3-b?hist.x.data()+(j+b)*C:raw[j+b-2].x.data();
          test(!std::memcmp(src,actual.x.data()+j*C,C*4));conv_ex+=C;
        }
        if(b==1){test(std::memcmp(&actual,&wrong,sizeof(Hist)));negative++;}
        else test(!std::memcmp(&actual,&wrong,sizeof(Hist))); // B>=2 masks the duplicate: the history is only three deep.
      }
      // Negative controls: lost row by resetting the write offset; stale U replayed after flush.
      Vec lost=m;window(lost,buf+1,1,grouped,0,nullptr);test(!same(lost,checkpoints[0]));negative++;
      Vec duplicate=discard;window(duplicate,buf,2,grouped,0,nullptr);test(!same(duplicate,checkpoints[0]));negative++;
    }
    test(!std::memcmp(&scratch.front(),&sentinel,sizeof(Input))&&!std::memcmp(&scratch.back(),&sentinel,sizeof(Input)));
  }
  std::cout<<"{\n  \"pairing_maps\": 2,\n  \"layers_per_map\": "<<L<<",\n  \"raw_shifted_scratch_B\": "<<L*sizeof(Input)
           <<",\n  \"optional_root_factors_B\": "<<L*sizeof(Log)<<",\n  \"first_row_elements\": "<<firsts
           <<",\n  \"explicit_exit_elements\": "<<tails<<",\n  \"three_route_current_pre_norm_elements\": "<<pre
           <<",\n  \"three_route_committed_elements\": "<<elems<<",\n  \"conv_history_elements\": "<<conv_ex
           <<",\n  \"negative_controls\": "<<negative<<"\n}\n";
}
