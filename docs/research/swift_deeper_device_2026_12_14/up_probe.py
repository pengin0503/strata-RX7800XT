#!/usr/bin/env python3
"""Offline gfx1101 HC up code-generation experiment. Never loads/launches a GPU kernel."""
import argparse,ctypes as C,hashlib,json,math,os,re,subprocess,sys
from pathlib import Path
PIN="099eee80e9d3d002dfaac272265cd6d15d55a1ab"
PINS={
'rdna_gr.cu':('engine/src/kernels/cuda/rdna_gr.cu','71b2ae533686d25655553339824213278fc6ece06bb0cb75c1815ad0cc5ff62b'),
'hip_wave32_primitives.cuh':('engine/include/strata/core/hip_wave32_primitives.cuh','98ab258ed0aa0c5ba09bbd72e924af51a888c82e6a2e02fa7a12f51857d92d7f'),
'q8_1_finite.hpp':('engine/include/strata/kernels/q8_1_finite.hpp','49741395b99a6890ec3e6f57baed3bbcc727f95781f01e6a84ff30bfccda1109'),
'fused_gr.hpp':('engine/include/strata/kernels/fused_gr.hpp','0793678298b861aa1f33b568a5309a8b24cdad6ea3683509579a57c77d47a2cf'),
'six_rail.py':('docs/research/six_rail_2026_12_14/six_rail.py','757a6223a494e089a9f7772ef982b733c7682bca900abee74a43c63ffa71bf4c'),
'rail_probe.py':('docs/research/swift_deep_device_2026_12_14/rail_probe.py','7a2fb3414572dafcf0fb9733f14438f0f29378974b5df5c61eed6dc25ae7d434')}
def h(data):return hashlib.sha256(data).hexdigest()
def extract(root):
    paths={}
    for name,(rel,checksum) in PINS.items():
        path=next((p for p in [root/rel,root/name] if p.is_file()),None)
        if path is None or h(path.read_bytes())!=checksum:raise ValueError('Missing or wrong version of '+name)
        paths[name]=path
    sys.path[:0]=[str(paths[p].resolve().parent) for p in ('rail_probe.py','six_rail.py')]
    global sr,v2
    import six_rail as sr,rail_probe as v2
    assert Path(sr.__file__).resolve()==paths['six_rail.py'].resolve() and Path(v2.__file__).resolve()==paths['rail_probe.py'].resolve()
    v2.sr=sr
    return {k:v.read_text() for k,v in paths.items() if not k.endswith('.py')}

# Header-free HIP probe: use actual T=3 RdnaGr by-value layout; only math/atomic/API shims.
SHIM=r'''
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(x) __attribute__((aligned(x)))
#define __launch_bounds__(a,b) __attribute__((amdgpu_flat_work_group_size(1,a))) __attribute__((amdgpu_waves_per_eu(b)))
typedef unsigned int uint32_t;typedef unsigned short uint16_t;typedef signed char int8_t;typedef unsigned char uint8_t;
using size_t=__SIZE_TYPE__;
namespace std {using size_t=::size_t;}
typedef unsigned uint4 __attribute__((ext_vector_type(4)));
typedef unsigned uint2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef _Float16 half2 __attribute__((ext_vector_type(2)));
#define make_uint4(a,b,c,d) ((uint4){a,b,c,d})
#define make_uint2(a,b) ((uint2){a,b})
#define make_half2(a,b) ((half2){a,b})
#define __float2half(a) ((_Float16)(a))
#define __ldg(p) (*(p))
#define isfinite __builtin_isfinite
#define copysignf __builtin_copysignf
#define fabsf __builtin_fabsf
#define fmaxf __builtin_fmaxf
#define roundf __builtin_roundf
#define rsqrtf __builtin_amdgcn_rsqf
#define fmaf __builtin_fmaf
#define __expf(x) __builtin_exp2f((x)*1.4426950408889634f)
#define __float2int_rn(x) ((int)__builtin_rintf(x))
#define __float_as_int(x) __builtin_bit_cast(int,(x))
#define __int_as_float(x) __builtin_bit_cast(float,(x))
#define __uint_as_float(x) __builtin_bit_cast(float,(x))
struct single_dim { int x; };
#define threadIdx (single_dim{(int)__builtin_amdgcn_workitem_id_x()})
#define blockIdx (single_dim{(int)__builtin_amdgcn_workgroup_id_x()})
#define __threadfence() __builtin_amdgcn_fence(__ATOMIC_SEQ_CST,"agent")
#define __syncthreads() do {__builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup");}while(0)
#define atomicAdd(p,v) __atomic_fetch_add(p,v,__ATOMIC_RELAXED)
#define atomicExch(p,v) __atomic_exchange_n(p,v,__ATOMIC_RELAXED)
#define STRATA_HIP_DEVICE_GFX11 1
#define STRATA_HIP_DEVICE_GFX12 0
constexpr int N=2048,HC=4,LR=256,PR=260,UP_K=8,UC=16,TH=256,kFusedGrMaxT=8;
constexpr size_t kGfx1101MaxLdsBytes=65536;
constexpr float kGrSubnormalFloor=1.17549435e-38f;
'''
def part(s,x,y):
    return s[s.index(x):s.index(y,s.index(x)+len(x))]
def prefix(files,barrier):
    gr=files['rdna_gr.cu']
    wave=files['hip_wave32_primitives.cuh']
    q8=files['q8_1_finite.hpp']
    args=files['fused_gr.hpp']
    barrier_body=part(wave,'__device__ __forceinline__ void hip_lds_barrier()','// ----')
    return '\n'.join([SHIM,part(wave,'inline constexpr unsigned int kGfx11WaitcntLgkm0','// AMDGCN'),barrier_body,
        '#define STRATA_HIP_LDS_BARRIER() '+('hip_lds_barrier()' if barrier=='local' else '__syncthreads()'),
        part(args,'struct FusedGrArgs {','bool fused_gr_supported'),
        part(q8,'constexpr float kHalfMax','}  // namespace strata::kernels'),
        part(gr,'struct RdnaGr {','// Single fused pass over R'),
        part(gr,'struct RdnaQ81 {','template <int T, bool A8 = false>\n__global__'),
        part(gr,'template <int T, int UC_CUR, int TH_CUR>\n__device__ __forceinline__ void up_stream_body','template <int T>\nconstexpr int kUpStreamMinBlocks')])
def control(kind):
    n=128 if kind=='fine' else 256
    b={'stock':2,'stream':4,'fine':6}[kind]
    op={'stock':'up_body<3,false>(m,blockIdx.x);','stream':'up_stream_body<3,16,256>(m);','fine':'up_stream_body<3,8,128>(m);'}[kind]
    return f'extern "C" __global__ void __launch_bounds__({n},{b}) probe(RdnaGr m){{{op}}}\n'

PAIR_START=r'''
extern "C" __global__ void __launch_bounds__(256,2) probe(RdnaGr m) {
    constexpr int T=3;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][33];
    const int bx=blockIdx.x, t=threadIdx.x, q=t&3,c=t>>7,dd=(t>>2)&31,d=bx*32+dd,i=c*N+d;
    const uint4* a0=reinterpret_cast<const uint4*>(m.a[0].w_up) + (size_t)i*32+q;
    const uint4* a1=a0+4096*32;
'''
PRODUCER=r'''
    if(t<T*HC) {
        const int k=t/HC, cs=t%HC;
        float s=m.ss[k*8+2*cs]+m.ss[k*8+2*cs+1];
        float denom=fmaxf(s/(float)N+m.a[k].eps,kGrSubnormalFloor);
        rs[k][cs]=isfinite(denom)?rsqrtf(denom):0.0f;
        if(bx==0)m.a[k].rs[cs]=rs[k][cs];
    }
    STRATA_HIP_LDS_BARRIER();
#pragma unroll
    for(int k=0;k<3;++k){
        const float *p=m.part+k*8*PR+t;
        float s=0;
#pragma unroll
        for(int ch=0;ch<4;++ch)s=fmaf(rs[k][ch],p[2*ch*PR]+p[(2*ch+1)*PR],s);
        const float x=s/4.f;
        lo[k][t]=x/(1.f+__expf(-x));
        if(bx==0)m.a[k].lo[t]=lo[k][t];
    }
    if(t<12 && bx==0 && m.a[0].w_inject){
        int k=t/4;const float *p=m.part+k*8*PR+256+(t&3);float s=0;
#pragma unroll
        for(int ch=0;ch<4;++ch)s=fmaf(rs[k][ch],p[2*ch*PR]+p[(2*ch+1)*PR],s);
        m.a[k].inject_out[t&3]=s;
    }
    STRATA_HIP_LDS_BARRIER();
    float acc[6]={};
'''
POST=r'''
#pragma unroll
    for(int j=0;j<6;++j)acc[j]=wsum4_xor(acc[j]);
    if(q==0) {
#pragma unroll
        for(int y=0;y<2;++y){
            const int row=i+y*4096,ch=c+2*y;
            const float wn=__ldg(m.a[0].w_norm+row);
#pragma unroll
            for(int k=0;k<T;++k){
                const FusedGrArgs& a=m.a[k];
                float r=__ldg(a.R+row);
                if(a.apply){r=fmaf(a.bo_prev[d],2.0f*sigm(a.inj_prev[ch]/4.0f),r);a.R_out[row]=r;}
                g[k][ch][dd]=r*wn*rs[k][ch]*sigm(acc[k*2+y]);
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if(t<96){
        const int k=t>>5,col=t&31;
        float s=0;
#pragma unroll
        for(int ch=0;ch<4;++ch)s+=g[k][ch][col];
        const float xi=s/4.f;
        m.a[k].mixed[bx*32+col]=xi;
        if(m.a[0].q8_mixed!=nullptr){
            const float amax=wmax32(fabsf(xi));
            const float sum=wsum32_xor(xi);
            const float ds=q8_1_finite(amax/127.0f);
            RdnaQ81* block=reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed)+bx;
            block->qs[col]=q8_1_quant(xi,ds,amax);
            if(col==0)block->ds=q8_1_ds(ds,sum);
        }
    }
}
'''
def clang(code,strict=False):
    cp=subprocess.run([os.environ.get('CXX','clang-19'),'-x','hip','-std=c++17','-O3',*(['-ffp-contract=off'] if strict else []),'-nogpuinc','-nogpulib','--cuda-device-only','--offload-arch=gfx1101','-Werror','-S','-o','-','-'],input=code.encode(),capture_output=True)
    if cp.returncode:raise RuntimeError(cp.stderr.decode()[:3500])
    return cp.stdout.decode()

def pair_ref(early):
    loads='''
    uint4 xp[2][8];
#pragma unroll
    for(int u=0;u<8;++u){xp[0][u]=ntload(a0+4*u);xp[1][u]=ntload(a1+4*u);}
'''
    return PAIR_START+(loads if early else '')+PRODUCER+(loads if not early else '')+r'''
#pragma unroll
    for(int u=0;u<8;++u){
        const int j=(q+4*u)*8;
#pragma unroll
        for(int k=0;k<3;++k){
            const float4 x=*reinterpret_cast<const float4*>(&lo[k][j]);
            const float4 y=*reinterpret_cast<const float4*>(&lo[k][j+4]);
#pragma unroll
            for(int r=0;r<2;++r)acc[2*k+r]=dot8(xp[r][u],x,y,acc[2*k+r]);
        }
    }
'''+POST
def pair_asm(w,early=0,all_wait=False,holes=False):
    """Move first early tiles into the producer prologue through constrained C++ operands."""
    assert early in (0,w) and w in range(2,9)
    ir,_=v2.source(64,w)
    ops=ir.decode().split('asm sideeffect "')[1].split('","')[0].split(r'\0A')
    env=['    const uint32_t w0=(uint32_t)i*512+q*16,w1=w0+2097152u;',
         '    const uint32_t la=(uint32_t)(size_t)&lo[0][q*8];']
    decl=[];inp=[];out=[];clobber=[]
    for j in range(6):
        decl.append(f'    register float result{j} __asm__("v{j}");')
        out.append(f'"=&v"(result{j})')
    inp=['"s"(m.a[0].w_up)','"v"(w0)','"v"(w1)','"v"(la)']
    for j in range(2*early):
        env.append(f'    const uint4 pre{j}=ntload(a{j%2}+{4*(j//2)});')
    for j in range(8*early):
        decl.append(f'    register uint32_t d{j} __asm__("v{68+j}")=pre{j//4}[{j%4}];')
        inp.append(f'"+v"(d{j})')
    # +v is both input and output: place after the first six outputs.
    out+=inp[4:];inp=inp[:4]
    occupied={sr.xo(t,j) for t in range(3) for j in range(16)}
    spared=set(range(12,68))-occupied
    assert spared=={24,25,38,39,52,53,66,67}
    if holes=="trim":spared-={24,25}
    clobber=[f'"v{i}"' for i in range(6,68 if early else 68+8*w) if not holes or i not in spared]+['"s8"','"memory"']
    steps=[];vm=0;vw=0
    for line in ops:
        if line.startswith('global_store'):continue
        if line.startswith('global_load'):
            vm+=1
            if vm<=2*early:continue
        if line.startswith('s_waitcnt vmcnt'):
            vw+=1
            if vw<=early:continue
        if all_wait and line.startswith('s_waitcnt'):line=re.sub(r'\([0-9]+\)','(0)',line)
        line=re.sub(r'\$(\d+)',lambda m:'%'+str(len(out)+int(m.group(1))),line)
        steps.append(line)
    assert vm==16 and vw==8
    # Prevent any compiler VMEM from crossing opaque ASM without a complete boundary wait.
    steps.insert(0,'s_waitcnt vmcnt(0) lgkmcnt(0)')
    inline='    asm volatile(\n        "'+r'\n'.join(steps)+'"\n        : '+','.join(out)+'\n        : '+','.join(inp)+'\n        : '+','.join(clobber)+');'
    return PAIR_START+'\n'.join(env)+'\n'+PRODUCER+'\n'.join(decl)+'\n'+inline+'\n'+'\n'.join(f'    acc[{k}]=result{k};' for k in range(6))+'\n'+POST

def obj_from_asm(s):
    proc=subprocess.run([os.environ.get('CXX','clang-19'),'-x','assembler','--target=amdgcn-amd-amdhsa','-mcpu=gfx1101','-c','-o','-','-'],input=s.encode(),capture_output=True)
    if proc.returncode:raise RuntimeError(proc.stderr.decode()[:3000])
    return proc.stdout

def position(code,where='prologue',gates=False):
    """Three-way control: prologue, post-fold, same reordered producer without prefetch over activations."""
    if where!='prologue':
        loads='\n'.join(l for l in code.splitlines() if 'const uint4 pre' in l)
        for l in loads.splitlines():code=code.replace(l+'\n','')
        # Keep all three pre-SiLU x in VGPRs. The release/acquire barrier is not touched.
        a=code.index('    STRATA_HIP_LDS_BARRIER();')+len('    STRATA_HIP_LDS_BARRIER();')
        b=code.index('    STRATA_HIP_LDS_BARRIER();',a+1)
        body=code[a:b]
        x=body.index('        lo[k][t]=')
        y=body.index('    if(t<12 && bx==0',x)
        silu='''\n#pragma unroll
    for(int k=0;k<3;++k){
        const float x=prefold[k];
'''+body[x:y]
        folded='\n    float prefold[3];'+body[:x]+'''        prefold[k]=x;
    }
'''+body[y:]
        tie='    asm volatile("" : "+v"(prefold[0]),"+v"(prefold[1]),"+v"(prefold[2]) : : "memory");\n'
        new=folded
        if where=='mid':new+=tie+loads+'\n'+tie+silu
        elif where=='free':new+=loads+'\n'+silu
        elif where=='delayed':new+=tie+silu+loads+'\n'
        elif where=='reordered':new=loads+'\n'+folded+silu
        elif where=='fold_only':new=folded+silu;assert not loads
        else:raise ValueError(where)
        code=code[:a]+new+code[b:]
    if gates:
        code=code.replace('    __shared__ float rs[T][HC];','    __shared__ float rs[T][HC];\n    __shared__ float coef[T][HC];')
        code=code.replace('        if(bx==0)m.a[k].rs[cs]=rs[k][cs];','''        if(bx==0)m.a[k].rs[cs]=rs[k][cs];
        coef[k][cs]=m.a[k].apply?2.0f*sigm(m.a[k].inj_prev[cs]/4.f):0.0f;''')
        code=code.replace('2.0f*sigm(a.inj_prev[ch]/4.0f)','coef[k][ch]')
        if gates=='split':
            code=code.replace('        coef[k][cs]=m.a[k].apply?', '    }\n    if (t>=32 && t<44){int k=(t-32)>>2,cs=t&3;\n        coef[k][cs]=m.a[k].apply?')
    return code

def decode(asm):
    obj=obj_from_asm(asm)
    data=sr.code_section(obj)
    L=C.CDLL('libLLVM-19.so')
    for x in ['TargetInfo','Target','TargetMC','AsmPrinter','AsmParser','Disassembler']:
        getattr(L,'LLVMInitializeAMDGPU'+x)()
    P,B,I,U=C.c_void_p,C.c_char_p,C.c_int,C.c_uint64
    f=L.LLVMCreateDisasmCPU;f.argtypes=[B,B,P,I,P,P];f.restype=P
    ctx=f(b'amdgcn-amd-amdhsa',b'gfx1101',None,0,None,None)
    dec=L.LLVMDisasmInstruction;dec.argtypes=[P,B,U,U,P,U];dec.restype=C.c_size_t
    buf=C.create_string_buffer(256);out=[];pos=0
    while pos<len(data):
        n=dec(ctx,data[pos:],len(data)-pos,pos,buf,256)
        assert n
        pos+=n
        out.append(buf.value.decode().strip())
        if out[-1].startswith('s_endpgm'):break
    assert out[-1].startswith('s_endpgm')
    L.LLVMDisasmDispose.argtypes=[P];L.LLVMDisasmDispose(ctx)
    return out,pos,h(data[:pos])

def replay(ins,w,pre):
    """Check decoded FMAC paths using ordered independent VM and DS queues. No cycle prediction."""
    start=ins.index('s_mov_b32 s8, 0xffff0000')+1
    vq=[];lq=[];regs={};trace=[0]*6;dual=0;loads=0
    def issue(line,q,reg,entries):
        for j in range(4):
            regs[reg+j]=None
        q.append((reg,entries))
    def retire(q,count):
        while len(q)>count:
            reg,entries=q.pop(0)
            for j,value in enumerate(entries):regs[reg+j]=value
    def memory(s):
        nonlocal loads
        a=int(re.search(r'v\[(\d+):',s).group(1))
        off=int(re.search(r'offset:(\d+)',s).group(1)) if 'offset:' in s else 0
        if s.startswith('global_load'):
            tile=off//64; row=((a-68)//4)&1
            assert off%64==0 and a==68+8*(tile%w)+4*row
            issue(s,vq,a,[('raw',row,4*tile+j) for j in range(4)])
            loads+=1
        else:
            token=off//1024;tile=(off%1024)//128;z=off%128
            assert token<3 and z in (0,16)
            issue(s,lq,a,[('x',token,8*tile+z//4+j) for j in range(4)])
    for line in ins[:start]:
        if line.startswith('global_load_b128'):memory(line)
    assert loads==2*pre
    assert ins[start-2]=='s_waitcnt vmcnt(0) lgkmcnt(0)'
    retire(vq,0)
    for line in ins[start:]:
        if line.startswith(('global_load_b128','ds_load_b128')):
            memory(line);continue
        if line.startswith('s_waitcnt '):
            for name,n in re.findall(r'(vmcnt|lgkmcnt)\((\d+)\)',line):
                retire(vq if name=='vmcnt' else lq,int(n))
            continue
        if line.startswith('v_mov_b32_e32'):
            j=int(line.split(' v')[1].split(',')[0]);assert j<6 and line.endswith(', 0');regs[j]=('acc',0);continue
        updates={};dual+=int('::' in line)
        for op in line.split(' :: '):
            name,x,y,z=re.fullmatch(r'(\w+) v(\d+), (\w+), v(\d+)',op).groups()
            x=int(x);z=int(z)
            val=regs[z];assert val is not None,('LDS/VMEM not known ready',line)
            if 'fmac_f32' in name:
                y=int(y[1:]);j=trace[x]
                assert val==('x',x//2,j) and regs[y]==('w',x%2,j),('wrong input',line)
                assert regs[x]==('acc',j)
                trace[x]+=1;updates[x]=('acc',j+1)
            else:
                high='and_b32' in name
                assert high or 'lshlrev_b32' in name
                assert y==('s8' if high else '16') and val[0]=='raw'
                updates[x]=('w',val[1],val[2]*2+int(high))
        regs.update(updates)
        if trace==[64]*6:break
    assert trace==[64]*6 and loads==16 and dual==252 and not lq and not vq
    return dict(decoded_fmac=sum(trace),decoded_dual=dual,initial_weight_loads=2*pre)
def corruptions(ins):
    def fail(x):
        try:replay(x,4,4)
        except AssertionError:return 1
        raise AssertionError('fault missed')
    start=ins.index('s_mov_b32 s8, 0xffff0000')+1
    res={}
    for bad,prefix,new in [('lds','s_waitcnt lgkmcnt(6)','s_waitcnt lgkmcnt(63)'),('vmem','s_waitcnt vmcnt(4)','s_waitcnt vmcnt(63)'),
        ('token','v_dual_fmac_f32 v0, v6, v26','v_dual_fmac_f32 v0, v6, v27')]:
        x=ins.copy()
        i=next(i for i in range(start,len(x)) if x[i].startswith(prefix))
        x[i]=x[i].replace(prefix,new)
        res[bad]=fail(x)
    return res

def runway(asm,nloads):
    """Conservative CFG range. Stop on first vmcnt bound < initial outstanding weight batch."""
    ops=[];labels={}
    for raw in asm.splitlines():
        x=raw.strip().split(';')[0].strip()
        if x.startswith('.LBB') and x.endswith(':'):labels[x[:-1]]=len(ops)
        if x.startswith(('s_','v_','global_','ds_','scratch_','buffer_','flat_')):ops.append(x)
        if x.startswith('s_endpgm'):break
    ix=[i for i,l in enumerate(ops) if l.startswith('global_load_b128')]
    if len(ix)<nloads:return None
    start=ix[nloads-1]
    first=ix[0]
    prewait=sum(l.startswith('s_waitcnt vmcnt') for l in ops[first:start])
    until=next((i for i,l in enumerate(ops[start+1:],start+1) if l.startswith('s_waitcnt vmcnt')),None)
    answers=[]
    def walk(i,n,v,b=0):
        while i<len(ops):
            x=ops[i]
            mt=re.match(r's_waitcnt vmcnt\((\d+)\)',x)
            if mt and int(mt.group(1))<nloads:
                answers.append((n,v,int(mt.group(1)),b));return
            if x.startswith(('s_cbranch_','s_branch ')):
                dst=labels[x.split()[-1]]
                if dst<=i:raise ValueError('unexpected backward branch before first forcing wait')
                walk(dst,n+1,v,b)
                if x.startswith('s_branch '):return
            i+=1;n+=1;v+=int(x.startswith('v_'));b+=int(x=='s_barrier')
        raise ValueError('missing endpoint')
    walk(start+1,0,0)
    return dict(paths=len(answers),batch=nloads,vmwait_within_batch=prewait,linear_instructions_to_next_vmwait=until-start-1,inst_range=[min(x[0] for x in answers),max(x[0] for x in answers)],
                valu_range=[min(x[1] for x in answers),max(x[1] for x in answers)],
                vmcnt_bounds=sorted(set(x[2] for x in answers)),barriers_before_forcing=sorted(set(x[3] for x in answers)))
def logical(name):
    if name=='fine':return 256,128
    if name in ('stock','stream'):return 128,256
    return 64,256
def inspect(name,src,strict=False,w=0,pre=0,show=False):
    asm=clang(src,strict);ins,nb,digest=decode(asm)
    if show:print(asm,file=sys.stderr)
    def get(k):return int(re.search(r'\.'+k+r':\s+(\d+)',asm).group(1))
    stats={k:get(k) for k in ('vgpr_count','sgpr_count','sgpr_spill_count','vgpr_spill_count','private_segment_fixed_size','group_segment_fixed_size','wavefront_size','workgroup_processor_mode','max_flat_workgroup_size')}
    cta,n=logical(name);assert get('max_flat_workgroup_size')==n and get('wavefront_size')==32
    loaded=sum(l.startswith('global_load_b128') for l in ins)
    assert loaded==(8 if cta>64 else 16)
    bars=[i for i,l in enumerate(ins) if l=='s_barrier']
    assert len(bars)==(5 if cta>64 else 3)
    stats.update(code_sha256=digest,code_bytes=nb,all_static=len(ins),global_b128=loaded,
                 dpp=sum('row_xmask' in x for x in ins),vopd=sum('::' in x for x in ins),
                 valu=sum(x.startswith('v_') for x in ins),exp=sum(x.startswith('v_exp_f32') for x in ins),
                 barriers=len(bars),early_b128=[sum(x.startswith('global_load_b128') for x in ins[:k]) for k in bars[:2]],
                 vm0_before_barriers=[any(re.search(r'vmcnt\(0\)',x) for x in ins[max(0,k-4):k]) for k in bars[:2]],
                 waitcnt=sum(x.startswith('s_waitcnt ') for x in ins),vm0=sum('vmcnt(0)' in x for x in ins),
                 moves=sum(x.count('mov_b32') for x in ins if x.startswith('v_')))
    alloc=24*math.ceil(get('vgpr_count')/24)
    stats.update(wave_budget=min(16,1536//alloc),grid_wave32=cta*n//32,vgpr_alloc_est=alloc)
    if w:
        stats['runway']=runway(asm,2*w)
        stats['replay']=replay(ins,w,pre)
        # Decode remaining VMEM scheduling distances from the actual inlined body.
        begin=ins.index('s_mov_b32 s8, 0xffff0000')
        waits=[];last={};issue=0;tile=pre
        for line in ins[begin+1:]:
            if line.startswith('global_load_b128'):
                off=int(re.search(r'offset:(\d+)',line).group(1)) if 'offset:' in line else 0
                last[off//64]=issue
            if line.startswith('s_waitcnt vmcnt'):
                waits.append(issue-last[tile]);tile+=1
                if tile==8:break
            if line.startswith('v_') and not line.startswith('v_mov'):issue+=1
            if pre==8:break
        assert waits==v2.source(64,w)[1][pre:]
        stats['inner_weight_to_wait_valu']=waits
        if name=='mid4_split':stats['negative_checks']=corruptions(ins)
    return stats

def cpp_mid():
    code=pair_ref(True)
    a=code.index('    uint4 xp');b=code.index('    if(t<T*HC)')
    loads=code[a:b]
    marker='    const uint4 pre_marker={};'
    return position(code[:a]+marker+'\n'+code[b:],'mid','split').replace(marker,loads)

def settings():
    for name in ['stock','stream','fine']: yield name,control(name),0,0
    yield 'cpp_early',pair_ref(True),0,0
    yield 'cpp_late',pair_ref(False),0,0
    yield 'cpp_mid_split',cpp_mid(),0,0
    for w in range(2,9):
        if w in (2,4,8):yield 'late'+str(w),pair_asm(w),w,0
        yield 'open'+str(w)+'_split',position(pair_asm(w,w,holes=True),'mid','split'),w,w
        yield 'mid'+str(w)+'_split',position(pair_asm(w,w),'mid','split'),w,w
    for pos,g in [('prologue',False),('prologue','split'),('mid',False),('mid','same'),('delayed','split'),('free','split'),('reordered','split')]:
        yield pos+'4_'+(g or 'none'),position(pair_asm(4,4),pos,g),4,4
    for w in (3,6):
        yield 'trim'+str(w)+'_split',position(pair_asm(w,w,holes='trim'),'mid','split'),w,w
    yield 'trim6_fullwait',position(pair_asm(6,6,True,'trim'),'mid','split'),6,6
    yield 'open6_none',position(pair_asm(6,6,holes=True),'mid',False),6,6
    yield 'open6_free',position(pair_asm(6,6,holes=True),'free','split'),6,6
    yield 'open6_fullwait',position(pair_asm(6,6,True,True),'mid','split'),6,6
    yield 'mid4_fullwait',position(pair_asm(4,4,True),'mid','split'),4,4
    yield 'late4_split',position(pair_asm(4,0),'fold_only','split'),4,0
def main():
    if not __debug__:raise RuntimeError('Do not run under -O')
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,help='pinned repo root or directory of the six exact input files')
    p.add_argument('--show',help='only this case, writing listing on stderr')
    opt=p.parse_args()
    files=extract(opt.root)
    version=subprocess.check_output([os.environ.get('CXX','clang-19'),'--version'],text=True).splitlines()[0]
    out={'pin':PIN,'clang':version,'scope':'static full up HIP surrogate; no GPU execution or speed result'}
    for tag,barrier,strict in [('main','local',False),('contract_off','local',True),('strong_sync','full',False)]:
        rows={}
        for name,code,w,pre in settings():
            if opt.show and (name!=opt.show or tag!='main'):continue
            if tag!='main' and name not in ('stock','prologue4_split','mid4_split','mid8_split','open6_split','trim6_split'):continue
            try:
                row=inspect(name,prefix(files,barrier)+code,strict,w,pre,bool(opt.show))
            except Exception as ex: raise RuntimeError(tag+' '+name) from ex
            if name=='cpp_mid_split':row['runway']=runway(clang(prefix(files,barrier)+code,strict),16)
            rows[name]=row
        out[tag]=rows
    if not out['main']:p.error('unknown variant')
    if not opt.show:
        import itertools
        options=[]
        base=position(pair_asm(6,6),'mid','split')
        for sel in itertools.combinations([24,25,38,39,52,53,66,67],6):
            c=base
            for k in sel:c=c.replace(f'"v{k}",','')
            r=inspect('trim',prefix(files,'local')+c,w=6,pre=6)
            options.append([r['vgpr_count'],r['waitcnt'],r['valu'],r['code_bytes'],list(sel),r['code_sha256']])
        out['trim_sweep']=dict(columns=['vgpr','waitcnt','valu','bytes','released','text_hash'],rows=sorted(options))
        assert min(options)[-1]==out['main']['trim6_split']['code_sha256']
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
