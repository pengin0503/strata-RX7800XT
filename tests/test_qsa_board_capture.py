"""Actual binary QSA dump framing, no GPU required."""
import pathlib, shutil, struct, subprocess, tempfile, unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
SOURCE=r'''
#include "pa_bench_capture.hpp"
#include <cstdio>
int main(int argc,char** argv) {
    if(argc!=2)return 2;
    strata::bench::QsaCapture c;
    std::string error;
    if(!strata::bench::read_qsa_capture(argv[1],3,262144,c,error)){
        std::fprintf(stderr,"%s\n",error.c_str());return 1;
    }
    std::printf("%d %d %d %d %d %d\n",c.layer,c.pos0,c.rows,c.cap,c.ids[0],c.steps[1]);
}
'''
@unittest.skipUnless(shutil.which("g++"),"requires host C++ compiler")
class QsaBoardCapture(unittest.TestCase):
    def test_capture_selects_actual_long_record_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t); src=root/"t.cpp";src.write_text(SOURCE)
            exe=root/"read"
            subprocess.run(["g++","-std=c++17","-I",str(ROOT/"engine/tests/cuda"),str(src),"-o",str(exe)],check=True)
            def record(layer,pos,ids,width=2):
                return struct.pack("<4i",layer,pos,1,2)+struct.pack("<2i",*ids)+struct.pack("<4i",pos,pos+1,(pos+1)//4,width)
            a=record(3,65535,[5,8]);b=record(3,262143,[7,262143]);c=record(4,262143,[4,9])
            file=root/"qsa.bin";file.write_bytes(a+b+c)
            def run(): return subprocess.run([str(exe),str(file)],capture_output=True,text=True)
            good=run();self.assertEqual(good.returncode,0,good.stderr)
            self.assertEqual(good.stdout.strip(),"3 262143 1 2 7 262144")
            for corrupt in (a+b[:-1],a+b+b,a+record(3,262143,[7,262144]),a+record(3,262143,[7,8],width=3)):
                file.write_bytes(corrupt)
                self.assertNotEqual(run().returncode,0)
    def test_q4_0_replay_wires_actual_capture_to_kernel_and_checks_reference(self):
        import os
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t)
            (root/"cuda_runtime.h").write_text(r"""
#pragma once
#include <cstdlib>
#include <cstring>
using cudaError_t=int;
using cudaStream_t=void*;
using cudaEvent_t=void*;
constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
inline const char* cudaGetErrorString(int){return "mock";}
template<class T> int cudaMalloc(T** p,size_t n){*p=(T*)std::malloc(n);return *p?0:1;}
inline int cudaMemcpy(void* d,const void* s,size_t n,int){std::memcpy(d,s,n);return 0;}
inline int cudaStreamCreate(cudaStream_t* p){*p=nullptr;return 0;}
inline int cudaEventCreate(cudaEvent_t* p){*p=nullptr;return 0;}
inline int cudaEventRecord(cudaEvent_t,cudaStream_t){return 0;}
inline int cudaEventSynchronize(cudaEvent_t){return 0;}
inline int cudaEventElapsedTime(float* p,cudaEvent_t,cudaEvent_t){*p=1;return 0;}
""")
            fake=root/"kernel.cpp"
            fake.write_text(r"""
#include "strata/kernels/qsa_prompt_attn.hpp"
#include <algorithm>
#include <cstdio>
namespace strata::kernels {
bool qsa_prompt_attn_batch(const float*,const QsaAttnPools& p,const int32_t* ids,
    const int32_t* steps,int64_t cap,const QsaShapes& s,float* out,int64_t n,void*,int64_t) {
    if(!p.k_q4||!p.v_q4||p.k_q||p.v_q||p.k_scale||p.v_scale||
       steps[0]!=3||steps[1]!=4||steps[2]!=4/s.idx_block||steps[3]!=4||
       n!=1||cap!=4||ids[3]!=3)return false;
    std::fill_n(out,n*s.n_head*s.head_dim,0.5f);return true;
}
}
""")
            exe=root/"pa"; src=ROOT/"engine/tests/cuda/pa_bench.cpp"
            subprocess.run(["g++","-std=c++17","-I",str(root),"-I",str(ROOT/"engine/include"),
                             str(src),str(fake),"-o",str(exe)],check=True)
            data=root/"capture";data.write_bytes(struct.pack("<12i",3,3,1,4,0,1,2,3,3,4,1,4))
            output=root/"ref"
            listing=subprocess.run([str(exe),str(data),"--list"],capture_output=True,text=True)
            self.assertEqual(listing.returncode,0,listing.stderr)
            self.assertIn("layer=3 pos0=3 rows=1 cap=4 end-position=4",listing.stdout)
            cmd=[str(exe),str(data),"1","--layer","3","--end-position","4","--kv","q4_0"]
            env={**os.environ,"PA_BENCH_OUT":str(output)}
            env.pop("PA_BENCH_REF",None)
            first=subprocess.run(cmd,env=env,capture_output=True,text=True)
            self.assertEqual(first.returncode,0,first.stderr)
            self.assertIn("screening only",first.stdout)
            env.pop("PA_BENCH_OUT");env["PA_BENCH_REF"]=str(output)
            second=subprocess.run(cmd+["--require-exact"],env=env,capture_output=True,text=True)
            self.assertEqual(second.returncode,0,second.stderr)
            self.assertIn("bit-exact=1",second.stdout)
            data.write_bytes(struct.pack("<12i",4,3,1,4,0,1,2,3,3,4,1,4))
            changed=cmd.copy();changed[changed.index("--layer")+1]="4"
            self.assertNotEqual(subprocess.run(changed+["--require-exact"],env=env,capture_output=True).returncode,0)
            data.write_bytes(struct.pack("<12i",3,3,1,4,0,1,2,3,3,4,1,4))
            payload=bytearray(output.read_bytes());payload[0]^=1;output.write_bytes(payload)
            self.assertNotEqual(subprocess.run(cmd+["--require-exact"],env=env,capture_output=True).returncode,0)
            output.write_bytes(payload[:-4])
            self.assertNotEqual(subprocess.run(cmd,env=env,capture_output=True).returncode,0)

if __name__=="__main__":unittest.main()
