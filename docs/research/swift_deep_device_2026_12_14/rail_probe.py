#!/usr/bin/env python3
"""SixRail v2, static gfx1101 code-generation probe. Not a runnable HC implementation."""
import argparse,hashlib,json,math,sys,re,struct,ctypes as C
from pathlib import Path
R=range
def source(d,mode):
    # d=32: down RW2, non-inject. d=64: up UC32 paired. Pointer already adjusted by slice / block.
    up=d==64;tiles=d//8
    head=['target triple = "amdgcn-amd-amdhsa"',
          'declare i32 @llvm.amdgcn.workitem.id.x()',
          'define amdgpu_kernel void @k(ptr addrspace(1) noalias %w, ptr addrspace(3) noalias %lo, ptr addrspace(1) noalias %out) #0 {',
          '%id=call i32 @llvm.amdgcn.workitem.id.x()',
          '%dst=mul i32 %id, 24',
          '%la=ptrtoint ptr addrspace(3) %lo to i32',
          '%sub=and i32 %id, '+str(3 if up else 31),
          '%ai=shl i32 %sub, 5',
          '%loaddr=add i32 %ai, %la',
          '%j=shl i32 %sub, 4',
          '%r=lshr i32 %id, '+str(2 if up else 5)]
    if up:
        head+=['%dc=and i32 %r, 31','%c=and i32 %r, 32','%co=shl i32 %c, 6','%row=or i32 %co, %dc','%base=shl i32 %row, 9']
    else: head+=['%base=shl i32 %r, 15']
    head+=['%w0=or i32 %base, %j','%w1=add i32 %w0, '+str(2097152 if up else 16384)]
    outs=[];wq=[];lq=[];reg={};ready={};vals=0;lead=[];live=[0]*6
    def loadw(u):
        for r in R(2):
            a=68+8*(u%mode)+4*r
            off=u*(64 if up else 512)
            outs.append(f'global_load_b128 v[{a}:{a+3}], $'+str(r+1)+f', $0 offset:{off} slc dlc')
            for b in R(4): reg[a+b]=('raw',r,4*u+b)
        wq.append(u)
        ready[u]=vals
    def loadx(u):
        for t in R(3):
            for half in R(2):
                a=sr.xo(t,u*8+4*half)
                off=(1024 if up else 4096)*t+(128 if up else 1024)*u+16*half
                outs.append(f'ds_load_b128 v[{a}:{a+3}], $3 offset:{off}')
                for b in R(4): reg[a+b]=('x',t,8*u+4*half+b)
        lq.append(u)
    def waitw(u):
        assert wq.pop(0)==u
        outs.append(f's_waitcnt vmcnt({len(wq)*2})')
        lead.append(vals-ready[u])
    def waitx(u):
        assert lq.pop(0)==u
        outs.append(f's_waitcnt lgkmcnt({len(lq)*6})')
    outs+=['s_mov_b32 s8, 0xffff0000']
    for u in R(mode):loadw(u)
    for u in R(2):loadx(u)
    for a in R(6): outs.append(f'v_mov_b32 v{a}, 0')
    waitw(0);waitx(0)
    for ip,p in enumerate(sr.packets(d)):
        if ip>=4 and (ip-4)%32==0:
            u=(ip-4)//32
            if u:
                # Do not overwrite the previous x tile before all 8 coordinates finish.
                if u+1<tiles:loadx(u+1)
                if u+mode-1<tiles:loadw(u+mode-1)
                waitx(u)
        if ip>=4 and (ip-4)%32==26:
            nxt=(ip-4)//32+1
            if nxt<tiles:waitw(nxt)
        pack=[]
        for op,dst,w,x in p:
            if op=='fmac_f32':
                j=live[dst]
                assert reg[w]==('fp',dst%2,j)
                assert reg[x]==('x',dst//2,j)
                live[dst]+=1
            else:
                j=ip//2 if ip<4 else (ip-4)//4+2
                r=dst%2;x=68+8*((j//8)%mode)+4*r+(j//2)%4
                assert reg[x]==('raw',r,j//2)
                reg[dst]=('fp',r,j)
            pack.append((op,dst,w,x))
        assert not sr.violations(pack)
        outs.append(sr.issue(pack))
        vals+=1
    assert live==[d]*6 and not lq and not wq
    outs+=['global_store_b128 $4, v[0:3], $5','global_store_b64 $4, v[4:5], $5 offset:16']
    clobber=','.join('~{v'+str(i)+'}' for i in R(68+8*mode))
    ir='call void asm sideeffect "'+r'\0A'.join(outs)+'","s,v,v,v,v,s,~{s8},~{memory},'+clobber+'"(ptr addrspace(1) %w, i32 %w0, i32 %w1, i32 %loaddr, i32 %dst, ptr addrspace(1) %out)'
    return '\n'.join(head+[ir,'ret void','}','attributes #0 = { nounwind "target-cpu"="gfx1101" "amdgpu-flat-work-group-size"="256,256" }']).encode(),lead

def assembly(blob):
    data=sr.code_section(sr.asm(blob,True))
    L=C.CDLL('libLLVM-19.so')
    P,B,I,U=C.c_void_p,C.c_char_p,C.c_int,C.c_uint64
    L.LLVMInitializeAMDGPUDisassembler()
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
    return out,pos,hashlib.sha256(data[:pos]).hexdigest()
def stats(ir,show=False):
    txt=sr.asm(ir)
    lines,bytes_,digest=assembly(ir)
    if show:print('\n'.join(lines),file=sys.stderr)
    tags=('vgpr_count','sgpr_count','sgpr_spill_count','vgpr_spill_count','private_segment_fixed_size','wavefront_size','workgroup_processor_mode')
    out={k:int(re.search(r'\.'+k+r':\s+(\d+)',txt).group(1)) for k in tags}
    cap=24*math.ceil(out['vgpr_count']/24)
    out.update(allocated_vgpr=cap,reg_limit_wave32=min(16,1536//cap),code_bytes=bytes_,text_sha256=digest)
    for tag in ('v_','ds_load_b128','global_load_b128','s_waitcnt','v_mov_b32','ds_load_b32','s_delay_alu'):
        out[tag]=sum(s.startswith(tag) for s in lines)
    out.update(dual=sum('::' in s for s in lines),fma=sum(s.count('fmac_f32')+s.count('fma_f32') for s in lines))
    return out
def lds_lookup(t,dual):
    # Exactly two packed words and the qh bits for one TG=21 or TG=18 group.
    # One component of Split<TG>::load only; one-channel store keeps all loads live.
    a=['target triple = "amdgcn-amd-amdhsa"','declare i32 @llvm.amdgcn.workitem.id.x()',
       'define amdgpu_kernel void @k(ptr addrspace(1) noalias readonly %q, ptr addrspace(3) noalias readonly %a, ptr addrspace(1) noalias %y) #0 {',
       '%id=call i32 @llvm.amdgcn.workitem.id.x()','%p=getelementptr <4 x i32>, ptr addrspace(1) %q, i32 %id',
       '%d=load <4 x i32>,ptr addrspace(1) %p,align 16']
    for k in R(4): a.append(f'%w{k}=extractelement <4 x i32> %d,i32 {k}')
    if dual:a+=['%bit=and i32 %w3,1','%book=mul i32 %bit,'+str(256 if t==18 else 512)]
    prev='0'
    for i in R(8):
        a+=[f'%sh{i}=lshr i32 %w{i//4},{8*(i%4)}',f'%idx{i}=and i32 %sh{i},255']
        idx=f'%idx{i}'
        if t==21:
            a+=[f'%h{i}=shl i32 %w2,{8-i}',f'%hi{i}=and i32 %h{i},256',f'%z{i}=or i32 %idx{i},%hi{i}']
            idx=f'%z{i}'
        if dual:
            a+=[f'%b{i}=add i32 %book,{idx}'];idx=f'%b{i}'
        a+=[f'%j{i}=getelementptr i32,ptr addrspace(3) %a,i32 {idx}',f'%v{i}=load i32, ptr addrspace(3) %j{i},align 4',f'%s{i}=xor i32 {prev},%v{i}']
        prev=f'%s{i}'
    a+=['%dst=getelementptr i32,ptr addrspace(1) %y,i32 %id',f'store i32 {prev},ptr addrspace(1) %dst,align 4','ret void','}','attributes #0 = { nounwind "target-cpu"="gfx1101" "amdgpu-flat-work-group-size"="256,256" }']
    return '\n'.join(a).encode()

def mapping():
    # Each useful up weight, producer, sum pair and outputs hit exactly once.
    orig=set();new=set();out=set();prod=set()
    for b in R(128):
        for tid in R(256):
            c,dd=divmod(tid>>2,16)
            for u in R(8):orig.add((2048*c+b*16+dd,4*u+(tid&3)))
    for b in R(64):
        for tid in R(256):
            for k in R(3):prod.add((b,k,tid))
            c,dd=divmod(tid>>2,32)
            for r in R(2):
                for u in R(8):new.add((2048*(2*r+c)+b*32+dd,4*u+(tid&3)))
            if tid<96:out.add((tid>>5,b*32+tid%32))
    assert orig==new and len(orig)==64*256*16
    assert len(out)==3*2048 and len(prod)==64*768
    return dict(useful_dot8=len(new),mixed_outputs=len(out),lo_producers=len(prod),inject_producers=12,
                partial_terms_old=128*780*8,partial_terms_new=(len(prod)+12)*8)
def main():
    global sr
    p=argparse.ArgumentParser()
    p.add_argument('orig',type=Path,help='directory with original six_rail.py')
    p.add_argument('--show',action='store_true')
    p.add_argument('--hc',help='optional 4524032-byte pinned public HC sample')
    opt=p.parse_args()
    sys.path.insert(0,str(opt.orig.resolve()))
    import six_rail as sr
    out=dict(note='CPU symbolic and LLVM gfx1101 STATIC probe, not occupancy or timings',map=mapping(),controls={},design={},braid={})
    for D in (32,64):
        for W in sorted(set((2,4,D//8))):
            ir,lead=source(D,W)
            vals=stats(ir,opt.show)
            assert vals['dual']==4*D-4 and vals['fma']==6*D and vals['global_load_b128']==D//4 and vals['ds_load_b128']==3*D//4
            out['design'][f'D{D}_W{W}']=dict(stats=vals,wait_lead_valu=lead)
    for t in [18,21]:
        for dual in [False,True]:
            ir=lds_lookup(t,dual)
            out['braid'][f'TG{t}_dual{int(dual)}']=stats(ir,opt.show)
    if opt.hc:out['hc']=sr.public_probe(opt.hc)
    for d,r in [(32,2),(64,1),(64,2)]:
        out['controls'][f'D{d}_R{r}']=stats(sr.ir_probe('bf16',3,r,d,d==64))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
