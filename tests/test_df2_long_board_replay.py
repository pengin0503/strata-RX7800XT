"""CPU-only wiring test: real executable and mock CUDA ABI, never a GPU result."""
import pathlib
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
SOURCE=ROOT/"engine/src/core/bench_cuda_dflash2_sm86.cpp"
INCLUDE=ROOT/"engine/include"
FAKE=r"""
#include "strata/core/cuda_dflash2_sm86.h"
#include <cstdio>
#include <cstring>
extern "C" {
int strata_df2_cuda_selftest_q6k_head(int32_t, char*, size_t) {return 1;}
void* strata_df2_cuda_open(const StrataDf2CudaConfig*, StrataDf2CudaInfo* i, char*,size_t) {
    i->N=256;i->n_taps=1;i->window=2048;i->vocab=100;
    std::strcpy(i->device_name,"mock");return i;
}
int strata_df2_cuda_bind_head(void*,int32_t,const void*,int64_t,int64_t,const int32_t*,const float*,uint64_t*,char*,size_t){return 1;}
int strata_df2_cuda_context(void*,const float* p,int64_t n,int64_t pos,char*,size_t){
    std::printf("mock-context %lld %lld %.1f %.1f\n",(long long)pos,(long long)n,p[0],p[(n-1)*256]);return 1;
}
int strata_df2_cuda_draft_launch(void*,const float*,int32_t,int64_t pos,int32_t,const float*,char*,size_t){
    static bool first=true;if(first){std::printf("mock-draft %lld\n",(long long)pos);first=false;}return 1;
}
int strata_df2_cuda_draft_finish(void*,int32_t*,float*,char*,size_t){return 1;}
int strata_df2_cuda_get_stats(void*,StrataDf2CudaStats*){return 1;}
void strata_df2_cuda_close(void*){}
}
"""

@unittest.skipUnless(shutil.which("g++"),"requires host C++ compiler")
class LongBoardReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=pathlib.Path(cls.temp.name)
        cls.exe=cls.root/"bench"; cls.lib=cls.root/"mock.so"
        fake=cls.root/"fake.cpp";fake.write_text(FAKE)
        subprocess.run(["g++","-std=c++17","-I",str(INCLUDE),str(SOURCE),"-ldl","-o",str(cls.exe)],check=True)
        subprocess.run(["g++","-std=c++17","-I",str(INCLUDE),"-shared","-fPIC",str(fake),"-o",str(cls.lib)],check=True)
        cls.vocab=cls.root/"vocab.bin";cls.vocab.write_bytes(struct.pack("<i",42))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_bench(self,*args):
        return subprocess.run([str(self.exe),"--lib",str(self.lib),"--vocab",str(self.vocab),*args],
                              capture_output=True,text=True,timeout=10)

    def test_long_position_uses_real_ring_geometry_not_512(self):
        p=self.run_bench("--long-position","247999","--context-rows","2046","--iterations","1","--warmup","0")
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn("mock-context 245953 2046",p.stdout)
        self.assertIn("mock-draft 247999",p.stdout)
        self.assertIn("screening only",p.stdout)

    def test_captured_context_rows_preserve_values_and_absolute_positions(self):
        data=self.root/"taps.bin"
        def record(start,values):
            return struct.pack("<qq",start,len(values))+b"".join(struct.pack("<256f",*([v]*256)) for v in values)
        data.write_bytes(record(247994,[1,2,3])+record(247997,[4,5]))
        p=self.run_bench("--long-position","247999","--context-rows","4","--tap-dump",str(data),
                         "--iterations","1","--warmup","0")
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn("mock-context 247995 4 2.0 5.0",p.stdout)
        self.assertIn("mock-draft 247999",p.stdout)
        self.assertIn("captured",p.stdout)

    def test_incomplete_capture_never_launches_wrong_context(self):
        data=self.root/"truncated.bin"
        data.write_bytes(struct.pack("<qq",247995,4)+bytes(4*256*4-1))
        p=self.run_bench("--long-position","247999","--context-rows","4","--tap-dump",str(data))
        self.assertNotEqual(p.returncode,0)
        self.assertNotIn("mock-context",p.stdout)

    def test_stale_or_gapped_tap_capture_is_not_replayed(self):
        data=self.root/"invalid-tail"
        def rec(position,n):return struct.pack("<qq",position,n)+bytes(n*256*4)
        for raw in (rec(247994,2)+rec(247997,2),rec(247995,3),rec(247995,4)+rec(247999,1)):
            data.write_bytes(raw)
            result=self.run_bench("--long-position","247999","--context-rows","4","--tap-dump",str(data))
            self.assertNotEqual(result.returncode,0)
            self.assertNotIn("mock-context",result.stdout)

if __name__=="__main__":unittest.main()
