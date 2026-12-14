"""Source-checked gfx1101 Wave32 study of 4 IQ3_S calls/lane; no GPU launches."""
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
HASH={
'split':'c837ddb50000e952543be6c39ea8ff7bfde9203e3540fa575f680a83eef64dd0',
'vecdot':'670ee29e6d6ad5adcdc2ae7d1c3bc5b5adcdc74b279eba02fb51ca7382ceab15',
'rowdot':'2f24bcee452a9a959df324f382a2d29e8e7527b9c32172f8e10f38c3b45b62c1',
'lds_fused':'091e6489719ad2cbc9e84d30dba5388e4ca54f59e5192573a9b2a1d57a022f48'}
CXX=os.getenv('CXX','clang-19')
PREFIX=r"""
#define __device__ __attribute__((device))
#define __forceinline__ inline __attribute__((always_inline))
#define DEV __device__ __forceinline__
#define __uint_as_float(x) __builtin_bit_cast(float,(x))
#define __float_as_int(x) __builtin_bit_cast(int,(x))
#define __int_as_float(x) __builtin_bit_cast(float,(x))
#define __half2float(x) ((float)(x))
#define __low2float(x) ((float)__builtin_bit_cast(_Float16, (uint16_t)(x)))
#define __HIP_PLATFORM_AMD__ 1
#define STRATA_IQ3_SWAR_NEG 0
#define __shared__ __attribute__((shared))
#define U32(N) __attribute__((ext_vector_type(N)))
using uint32_t=unsigned; using uint16_t=unsigned short; using uint8_t=unsigned char;
using U=unsigned; using U2=U U32(2); using U4=U U32(4); using H4=uint16_t U32(4);
struct block_iq3_s{_Float16 d; uint8_t qs[64],qh[8],signs[32],scales[4];};
struct block_q8_1{U ds;int qs[8];};
static_assert(sizeof(block_iq3_s)==110 && sizeof(block_q8_1)==36);
struct int2{int x,y;};
DEV int2 make_int2(int x,int y){return {x,y};}
#define iq3s_grid nullptr
#define __vcmpne4(a,b) 0
#define __vsub4(a,b) 0
template<int T>struct Split;
#define ggml_cuda_dp4a iq_dp4a
#define iq3_swar_neg iq_sign_negate_4
"""
BODY=r"""
using S=Split<21>;
DEV U bits(U s){return ((s&15)*0x00204081u)&0x01010101u;}
DEV U mask(U s){return bits(s)*254;}
DEV U2 signs(U s){return U2{mask(s),mask(s>>4)};}
DEV S::W panel(const uint8_t* b,const U* grid,int wi,int r,int k,int j){
  if constexpr(RAW && !PAIR && !BXOR && !TINY)return S::load<true,SWAR>(b+r*WIDTH/8*110,k/8,2*(k%8),grid);
  U a,c,sg,xh,sc; float dw;
  if constexpr(RAW){
    const auto *blk=(const block_iq3_s*)b+r*(WIDTH/8)+k/8;
    a=get_int_b2(blk->qs,2*(k%8));c=get_int_b2(blk->qs,2*(k%8)+1);
    sg=get_int_b2(blk->signs,k%8);xh=blk->qh[k%8];dw=(float)blk->d;
    sc=(blk->scales[k%8/2]>>(4*(k%2)))&15;
  }else{
    U4 v=((const U4*)b)[wi+8192*(j>>1)];
    a=v[2*(j&1)];c=v[2*(j&1)+1];
    sg=((const U4*)(b+262144))[wi][j];
    xh=(((const U*)(b+393216))[wi]>>(8*j))&255;
    sc=(((const uint16_t*)(b+425984))[wi]>>(4*j))&15;
    dw=__low2float(((const H4*)(b+442368))[wi>>3][j]);
  }
  S::W w;
  #pragma unroll
  for(int i=0;i<8;i++){
    U v=i<4?a:c;
    U q=(v>>(9*(i&3)))&511;
    if constexpr(RAW||LOW8)q=((v>>(8*(i&3)))&255)|(((xh>>i)&1)<<8);
    else if((i&3)==3)q|=((xh>>(i<4?0:4))&15)<<5;
    U m;
    if constexpr(PAIR)m=((const U2*)(grid+512))[(sg>>(8*(i/2)))&255][i&1];
    else if constexpr(TINY)m=grid[512+((sg>>(4*i))&15)];
    else if constexpr(BXOR)m=mask(sg>>(4*i));
    else m=((sg>>i)&0x01010101u)*254;
    w.g[i]=(int)(grid[q]^m);
  }
  w.ls=1+2*sc; w.dw=dw; return w;
}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256,256)))
void bench(const uint8_t* __restrict__ b, const U* __restrict__ x,
           const U* __restrict__ tab, float* __restrict__ out){
 int t=__builtin_amdgcn_workitem_id_x(),i=__builtin_amdgcn_workgroup_id_x()*256+t,w=i>>5,l=i&31;
 constexpr int G=TINY?528:PAIR||(RAW&&!SWAR&&!BXOR)?1024:512;
 __shared__ __attribute__((aligned(16))) U g[G];
 __shared__ U xx[9*WIDTH*NC];
 g[t]=tab[t];g[t+256]=tab[t+256];
 if constexpr(TINY){if(t<16)g[512+t]=mask(t);}
 else if constexpr(PAIR)((U2*)(g+512))[t]=signs(t);
 else if constexpr(G==1024){g[512+t]=bits(t)*255;g[768+t]=bits(t>>4)*255;}
 for(int p=t;p<9*WIDTH*NC;p+=256)xx[p]=x[p];
 __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");
 __builtin_amdgcn_s_barrier();
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");
 const auto* sx=(const block_q8_1*)xx;
 float vals[4][NC];
 #pragma unroll
 for(int j=0;j<4;j++){
  int k=MODE==0?l+32*(j%2):MODE==1?l%16+(j&1)*32+(j>>1)*16:MODE==2?l%16:l%8+8*(j%2);
  int r=MODE==0?w/8*16+w%8+8*(j/2):MODE==1?w*2+l/16:MODE==2?w/8*64+2*(w%8)+l/16+16*j:
     w/8*64+4*(w%8)+l/8+32*(j/2);
  auto val=panel(b,g,i,r,k,j);
  #pragma unroll
  for(int c=0;c<NC;c++)vals[j][c]=0.0f+S::apply(val,sx+c*WIDTH+k/8*8,2*(k%8));
 }
 #pragma unroll
 for(int c=0;c<NC;c++){
  #pragma unroll
  for(int p=0;p<(MODE==1?1:MODE==2?4:2);p++){
    float value=0;
    if constexpr(MODE==0)value=iq_dpp_sum_f32<16>(vals[2*p][c]+vals[2*p+1][c]);
    if constexpr(MODE==1)value=iq_dpp_sum_f32<8>((vals[0][c]+vals[1][c])+(vals[2][c]+vals[3][c]));
    if constexpr(MODE==2)value=iq_dpp_sum_f32<8>(vals[p][c]);
    if constexpr(MODE==3)value=iq_dpp_sum_f32<4>(vals[p*2][c]+vals[p*2+1][c]);
    if(!(l%(MODE==0?32:MODE==3?8:16)))out[(i*NC+c)*4+p]=value;
  }
 }
}
"""
def source(root):
    def extract(name):
        blob=(root/'engine/src/kernels/cuda'/('iq_kernels_'+name+'.cuh')).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=HASH[name]:raise ValueError(name)
        return blob.decode().splitlines()
    v=extract('vecdot');s=extract('split');r=extract('rowdot');extract('lds_fused')
    return PREFIX+'\n'.join(v[9:15]+v[39:40]+v[45:59]+r[9:29]+s[349:404])+'\n'+BODY
def compile_body(body,mode,n,arm):
    flags=dict(RAW=arm.startswith('raw'),SWAR=arm=='raw_swar',LOW8=arm.startswith('low8'),
               TINY=arm.endswith('tiny'),PAIR=arm.endswith('pair'),BXOR=arm.endswith('bxor'))
    args=['-x','hip','-std=c++17','-O3','-ffp-contract=off','-nogpuinc','-nogpulib',
          '--cuda-device-only','--offload-arch=gfx1101','-S','-DMODE='+str(mode),'-DNC='+str(n),
          '-DWIDTH='+('64' if mode in (0,1) else '16')]+['-D%s=%d'%(k,int(v)) for k,v in flags.items()]
    def run(data,cmd):
        return subprocess.run([CXX,*cmd,'-o','-','-'],input=data,capture_output=False,stdout=subprocess.PIPE,check=True).stdout
    asm=run(body.encode(),args)
    obj=run(asm,['-x','assembler','--target=amdgcn-amd-amdhsa','-mcpu=gfx1101','-c'])
    src=asm.decode()
    lines=[line.split(';')[0].strip() for line in src.splitlines() if re.match(r'^\s*(?:s_|v_|ds_|global_|scratch_|flat_|buffer_)',line)]
    def count(s):return sum(x.startswith(s) for x in lines)
    def meta(n):return int(re.search(r'\.amdhsa_'+n+r'\s+(\d+)',src)[1])
    assert count('v_dot4_i32')==32*n and count('s_endpgm')==1
    return dict(lines=len(lines),valu=count('v_'),dot=count('v_dot4_i32'),global_load=count('global_load'),
                b128=count('global_load_b128'),lds_read=count('ds_load'),wait=count('s_waitcnt'),
                vgpr=meta('next_free_vgpr'),scratch=meta('private_segment_fixed_size'),lds=meta('group_segment_fixed_size'),
                elf_sha256=hashlib.sha256(obj).hexdigest())
def main():
    body=source(Path(sys.argv[1]))
    res={}
    for m,name in enumerate(['gu32','gu16','d16','d8']):
        for n in (1,3):
            res[name+'_'+str(n)]={a:compile_body(body,m,n,a) for a in
                ['raw_table','raw_swar','raw_bxor','raw_pair','raw_tiny','low8_pair','low8_plane','rail_bxor','rail_pair','rail_tiny','rail_plane']}
    print(json.dumps(dict(compiler=subprocess.check_output([CXX,'--version'],text=True).splitlines()[0],cases=res),sort_keys=True,indent=2))
if __name__=='__main__':main()
