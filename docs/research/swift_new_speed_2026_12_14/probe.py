#!/usr/bin/env python3
"""Offline gfx1101 Wave32 codegen probe. Does not load GPU code or time kernels."""
import hashlib,json,os,re,subprocess
CXX=os.environ.get("CXX","clang-19")
base=r'''
#define KERNEL extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(32,32)))
#define DEV __attribute__((device)) __attribute__((always_inline)) inline
#define TID __builtin_amdgcn_workitem_id_x()
using u=unsigned;
using v4=int __attribute__((ext_vector_type(4)));
using f4=float __attribute__((ext_vector_type(4)));
using v8=int __attribute__((ext_vector_type(8)));
DEV v8 mma(v4 a,v4 b,v8 c){
 return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c,false);
}
DEV u box(int s,u q,u k){
 u b=(q&0xffffffu)+(k&0xffffffu);
 u e=((q>>24)+(k>>24)-68u)<<23;
 u lo=(u)s>b ? (__builtin_bit_cast(u,float(s-b))+e-1)>>16 : 0;
 u hi=(__builtin_bit_cast(u,float(s+b))+e+1)>>16;
 return lo|(hi<<16);
}
'''
tile=r'''
using uv4=u __attribute__((ext_vector_type(4)));
DEV int pos(int x){return x>0?x:0;}
// A rows q0: 0,2,4,6; q1: 1,3,5,7; q2: 8,10,12,14. Others zero.
// 16 keys B per tile, both halfwaves access identical A and B locations.
KERNEL void panel(const v4* __restrict qa,const v4* __restrict qr,
                  const v4* __restrict kb,const v4* __restrict kr,
                  const u* __restrict mq,const u* __restrict mk,u* __restrict out) {
 u j=TID&15, p=TID>>4; v8 h={},r={};
 #pragma unroll
 for(int i=0;i<8;i++){
   v4 a=qa[16*i+j], b=kb[16*i+j];
   h=mma(a,b,h);
   if(MODE>0)r=mma(qr[16*i+j],b,r);
   if(MODE>1){
     v4 y=kr[16*(MODE==2?i/2:i)+j];
     if(MODE==2)y=((i&1)?y:__builtin_bit_cast(v4, __builtin_bit_cast(uv4,y)<<4))&int(0xf0f0f0f0u);
     r=mma(a,y,r);
   }
 }
 int c0=0,c1=0;
 #pragma unroll
 for(int l=0;l<4;l++){
   c0+=pos(h[l]*256+r[l]);
   c1+=pos(h[l+4]*256+r[l+4]);
 }
 out[p*16+j]=box(c0,mq[p],mk[j]);
 if(!p)out[32+j]=box(c1,mq[2],mk[j]);
}'''
direct=r'''
template<int L>DEV float swapx(float x){
 int i=__builtin_bit_cast(int,x);
 if constexpr (L==16)i=__builtin_amdgcn_permlanex16(i,i,0x76543210,0xfedcba98,false,false);
 else i=__builtin_amdgcn_mov_dpp(i,0x160+L,15,15,false);
 return __builtin_bit_cast(float,i);
}
DEV float rel(float x){return x>0.f?x:0.f;}
DEV float lane(float v,int l){return __builtin_bit_cast(float,__builtin_amdgcn_readlane(__builtin_bit_cast(int,v),l));}
KERNEL void one_key(const f4* __restrict q,const f4* __restrict k,float* __restrict out){
 int i=TID; f4 b=k[i];
 #pragma unroll
 for(int z=0;z<3;z++){
  float v[4];
  #pragma unroll
  for(int h=0;h<4;h++){
   f4 a=q[z*128+h*32+i];
   v[h]=b.x*a.x+b.y*a.y+b.z*a.z+b.w*a.w;
  }
  float s=0.0f;
  if(!MODE){
   #pragma unroll
   for(int h=0;h<4;h++){
    float a=v[h]; a+=swapx<16>(a); a+=swapx<8>(a); a+=swapx<4>(a); a+=swapx<2>(a); a+=swapx<1>(a);
    s+=rel(a);
   }
  }else{
   float a=(i&16?v[2]:v[0])+swapx<16>(i&16?v[0]:v[2]);
   float c=(i&16?v[3]:v[1])+swapx<16>(i&16?v[1]:v[3]);
   float d=(i&8?c:a)+swapx<8>(i&8?a:c);
   d+=swapx<4>(d);d+=swapx<2>(d);d+=swapx<1>(d);
   s=rel(d)+rel(lane(d,8))+rel(lane(d,16))+rel(lane(d,24));
  }
  if(i==0)out[z]=s;
 }
}'''
def call(args,inp):
 return subprocess.run([CXX,*args],input=inp,stdout=subprocess.PIPE,check=True).stdout
def emit(code,mode):
 asm=call(['-x','hip','-std=c++17','-O3','-nogpuinc','-nogpulib','--cuda-device-only','--offload-arch=gfx1101','-Werror','-S','-o','-','-'],(f'#define MODE {mode}\n'+base+code).encode())
 obj=call(['-x','assembler','--target=amdgcn-amd-amdhsa','-mcpu=gfx1101','-c','-o','-','-'],asm)
 st=asm.decode()
 ins=[line.split(';')[0].strip() for line in st.splitlines() if re.match(r'^\s*(?:s_|v_|ds_|global_|scratch_|flat_|buffer_)',line)]
 count=lambda name:sum(x.startswith(name) for x in ins)
 meta=lambda name:int(re.search(r'\.amdhsa_'+name+r'\s+(\d+)',st)[1])
 assert count("s_endpgm")==1
 return dict(keys_per_wave=16 if code==tile else 1,lines=len(ins),wmma=count('v_wmma_i32_16x16x16_iu8'),vgpr=meta("next_free_vgpr"),
             scratch=meta("private_segment_fixed_size"),load128=count('global_load_b128'),wait=count('s_waitcnt'),
             elf_hash=hashlib.sha256(obj).hexdigest())
result={key:emit(tile,j) for j,key in enumerate(['HH','HQ','C12','C16'])}
assert [result[k]['wmma'] for k in result]==[8,16,24,24]
result.update({key:emit(direct,j) for j,key in enumerate(['direct','rows'])})
result['compiler']=subprocess.check_output([CXX,"--version"],text=True).splitlines()[0]
print(json.dumps(result,indent=2,sort_keys=True))
