#!/usr/bin/env python3
"""Source-pinned HIP device-only (no ROCm runtime) study. No engine writes/launches."""
import argparse, collections, hashlib, json, os, re, struct, subprocess
from pathlib import Path

PIN = "857eb56dea5f883475bf240ec9ed34c955040cb9"
C, K, P, H = ("engine/src/kernels/cuda/", "engine/include/strata/kernels/",
              "engine/src/prefill/", "engine/include/strata/core/")
HASH = {
    K+"gfx_arch.hpp": "ec2e7e5c07efb5e2dea7120082151c9190684828e60630333c1558fd982f053e",
    H+"gfx11_extra.hpp": "063db52772f566b21548d5d80af80c64e887672e17a1a55649e502a7f11b8962",
    "engine/src/core/arch_defaults.cpp": "04b322b2a45a4ba2e7827a65b32db0dc40765fb9fd40bfb1289936dbb132946d",
    "engine/src/program/generate.cpp": "913a636300147471e0b804293abe84840d1f97fb42bebf0e82d595e0cc0a47fb",
    C+"qsa_select_topk_kernels.cuh": "4bcbe6056aacc0054ee71f9e8d0f36e5c8f068ba75178abdb2ba667bd3063680",
    C+"qsa_select_common.cuh": "5cd5e90a4d03ad7a7e21ab4d20aa7f1e6cf118ff711755a44a648f4e1b636982",
    C+"qsa_select.cu": "74cfc0fd1d7c47d98f85aa97505add7b821eec7c8fa8148aa2c1d2cfb8b75aee",
    K+"qsa.hpp": "4f7a2dd563be7d15ffb306a450fcc74f7abb5816fe82dda0ae221a17864e3a74",
    K+"qsa_select.hpp": "f4e21c5fcd938e82c018c8e0816324a3ea454723cec3e3a745b3bc8060c828a4",
    H+"hip_wave32_primitives.cuh": "98ab258ed0aa0c5ba09bbd72e924af51a888c82e6a2e02fa7a12f51857d92d7f",
    H+"geometry.hpp": "175775db467519ede2abf16deb923922264b85d1824631f4229ced24b33eff93",
    "engine/src/core/verify_record_qsa.inl": "3d1bd6640231a75c9e39da249c7bd8ae1e973633701def019613fa7a9fb2c91a",
    "engine/src/core/verify_init.inl": "53aa2a0efa25f82126188c6a6a66942b19c71fefd079c2294b0b14da07f6fe01",
    P+"prefill_run_qsa.inl": "0c0f5be50b18f350084c0523802cebb68a8e619c4400ff53977906aae2afb71f",
    P+"prefill_staging.inl": "946435438cb1448ae9b72d136d81a0ffbe156addecc7d2ea02541655e2499cb5",
    P+"prefill_init.inl": "01ede326633655049e80d8dba6b4b45e30d8896cd404f2cc978df5389aa7a592",
    "tools/bench_swift_q4lite.py": "73c8d8a575849a0de20063cf519dc8a6e3f86170d51da9e5defa77037ff90611"
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def extract(root):
    files = {}
    for rel, digest in HASH.items():
        name = Path(rel).name
        p = root/rel if (root/rel).is_file() else root/name
        data = p.read_bytes()
        if sha(data) != digest:
            raise ValueError("source changed: " + rel)
        files[name] = data.decode()
    return files

def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i+len(start))]

SHIM = r"""
#define __HIP_PLATFORM_AMD__ 1
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(a,b) __attribute__((amdgpu_flat_work_group_size(1,a)))
#define __float_as_uint(x) __builtin_bit_cast(unsigned, (x))
#define atomicAdd(p,v) __atomic_fetch_add(p,v,__ATOMIC_RELAXED)
#define STRATA_HIP_DEVICE_GFX11 1
#define STRATA_HIP_DEVICE_GFX12 0
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
struct coord { int x; };
#define threadIdx (coord{(int)__builtin_amdgcn_workitem_id_x()})
#define blockIdx (coord{(int)__builtin_amdgcn_workgroup_id_x()})
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32);
"""
PACK = r"""    int tot;
    const int counts = gt + (eq << 12);
    const int both = block_excl_scan(counts, s_warp, tot);
    const int ge = both & 4095;
    const int ee = both >> 12;
    const int budget = (int) eq_budget;
    const int before_eq = ee < budget ? ee : budget;
    const int room = budget - before_eq;
    const int my_eq = eq < room ? eq : room;
    int64_t wpos = ge + before_eq;
    int64_t eq_left = my_eq;
"""
# Special-purpose terminal scan. No writer touches the 32 totals afterwards.
ECHO = r"""    const int w = s_warp[lane];
    const int z = qsa_warp_incl_scan_i32(w, lane);
    return qsa_readlane(z - w, warp) + x - v;
}

"""
FOLD = r"""        int v = 0, x = 0;
        if (t < 256) {
            for (int w2 = 0; w2 < TK_T / 32; ++w2) v += hist[w2][255 - t];
"""
def source(files, per, opts):
    assert per in (8, 11, 19, 33)
    q = files["qsa_select_topk_kernels.cuh"]
    w = files["hip_wave32_primitives.cuh"]
    c = files["qsa_select_common.cuh"]
    h = files["qsa.hpp"]
    body = part(q, "template <int PER>", "// ---- a query with more blocks")
    body = body.replace("template <int PER>", 'constexpr int PER = %d;\nextern "C"' % per)
    body = body.replace("block_topk_reg_kernel(", "probe(")
    helper = part(q, "__device__ __forceinline__ int block_excl_scan(", "template <int PER>")
    if "pack" in opts:
        body = body.replace(part(body, "    int tot;", "#pragma unroll"), PACK)
        if "echo" in opts:
            helper = helper[:helper.index("    if (warp == 0) {")] + ECHO
        elif "last" in opts:
            helper = helper.replace("    STRATA_HIP_LDS_BARRIER();\n    return r;", "    return r;")
    if "fold" in opts:
        body = body.replace(part(body, "        if (t < 256)", "            x = qsa_warp"), FOLD)
    if "relay" in opts:
        body = body.replace("above = s_above;\n        STRATA_HIP_LDS_BARRIER();", "above = s_above;")
    body = emit(body, opts)
    if "trim" in opts:
        # Local indices only: 0<=b<33792, qi/stride/cap and global base offsets stay int64_t.
        body = body.replace("const int64_t n_kv", "const int n_kv")
        for s in ("nb", "per", "b0", "b =", "eq_budget", "wpos", "eq_left"):
            body = body.replace("int64_t " + s, "int " + s)
        body = body.replace("(int64_t) t * per", "t * per").replace("[&](int64_t b)", "[&](int b)")
    return "\n".join([
        SHIM,
        part(h, "enum QsaStep : int {", "/// " + chr(96) + "step" + chr(96) + " is"),
        part(c, "constexpr int IDX_DIM", "static_assert(IDX_DIM"),
        part(c, "__device__ __forceinline__ uint32_t order_key(", "__global__"),
        part(w, "inline constexpr unsigned int kGfx11WaitcntLgkm0", "// AMDGCN"),
        part(w, "__device__ __forceinline__ void hip_lds_barrier()", "// ----"),
        "#define STRATA_HIP_LDS_BARRIER() hip_lds_barrier()",
        part(q, "constexpr int TK_T", "__device__ __forceinline__ unsigned qsa_ballot("),
        part(q, "__device__ __forceinline__ int qsa_readlane(", "__device__ __forceinline__ int block_excl_scan("),
        helper, body])

CXX = os.environ.get("CXX", "clang-19")
def run(args, data):
    proc = subprocess.run([CXX,*args,"-o","-","-"], input=data, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode()[:4000])
    if proc.stderr and b"loop not unrolled" not in proc.stderr:
        raise RuntimeError(proc.stderr.decode())
    run.last_unroll_warnings = proc.stderr.count(b"loop not unrolled")
    return proc.stdout

def compile_hip(code):
    return run(["-x","hip","-std=c++17","-O3","-nogpuinc","-nogpulib","--cuda-device-only",
                "--offload-arch=gfx1101","-Werror","-Wno-error=pass-failed","-S"],code.encode()).decode()

def text_section(asm):
    obj = run(["-x","assembler","--target=amdgcn-amd-amdhsa","-mcpu=gfx1101","-c"],asm.encode())
    assert obj[:6] == b"\x7fELF\x02\x01"
    base = struct.unpack_from("<Q",obj,40)[0]
    stride,n,tab = struct.unpack_from("<HHH",obj,58)
    def sect(i):
        pos = base+i*stride
        name = struct.unpack_from("<I",obj,pos)[0]
        offset,length = struct.unpack_from("<QQ",obj,pos+24)
        return name,obj[offset:offset+length]
    names = sect(tab)[1]
    return next(data for i in range(n) for j,data in [sect(i)] if names[j:].startswith(b".text\0"))


GO_MASK = r"""
    using Bits = __typeof__(__builtin_choose_expr(PER <= 31, 0u, 0ull));
    const int valid = b0 < b1 ? (int)(b1-b0) : 0;
    const int tail = (int)(n_kv & 3);
    const Bits last = b0 <= n_bid && n_bid < b1 ? Bits(1) << (n_bid - b0) : 0;
    const Bits live = ((Bits(1) << valid) - 1) & ~(tail == 0 ? last : 0);
    Bits gm = 0, em = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        gm |= Bits(key[j] >  thr) << j;
        em |= Bits(key[j] == thr) << j;
    }
    gm &= live;
    em &= live;
    const int gt = 4 * __builtin_popcountll(gm) - ((gm & last) ? 4-tail : 0);
    const int eq = 4 * __builtin_popcountll(em) - ((em & last) ? 4-tail : 0);
"""
RUN_MASK = r"""
    Bits left = gm | (eq_left ? em : 0);
    while (left != 0) {
        const int j = __builtin_ctzll(left);
        const int b = (int)b0 + j;
        const int w = weight(b);
        const bool tie = ((em >> j) & 1) != 0;
        const int take = tie && w > eq_left ? (int)eq_left : w;
        if (tie) eq_left -= take;
        WRITE_GROUP
        left = (left & (left-1)) & (eq_left ? ~Bits(0) : gm);
    }
}
"""
RUN_DIRECT = r"""
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = (int)b0 + j;
        const int w = b < b1 ? weight(b) : 0;
        const int cut = w > eq_left ? (int)eq_left : w;
        const int take = key[j] > thr ? w : (key[j] == thr ? cut : 0);
        if (key[j] == thr) eq_left -= cut;
        if (take) {
            WRITE_GROUP
        }
    }
}
"""
WRITE = r"""
        const int x0 = b*4;
        if (take == 4) {
            const int seq[4] = {x0,x0+1,x0+2,x0+3};
            __builtin_memcpy(out+wpos,seq,16);
        } else {
            out[wpos] = x0;
            if (take >= 2) out[wpos+1] = x0+1;
            if (take == 3) out[wpos+2] = x0+2;
        }
        wpos += take;
"""
COUNTS = r"""    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int b = (int)b0 + j;
        const int w = b < b1 ? weight(b) : 0;
        gt += key[j] >  thr ? w : 0;
        eq += key[j] == thr ? w : 0;
    }
"""
HIST = r"""            const int b = (int)b0 + j;
            const int w = b < b1 ? weight(b) : 0;
            if (w && (key[j] & hi_mask) == (prefix & hi_mask))
                atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
"""
def emit(body, opts):
    if "compact" in opts:
        body = body.replace("    for (int shift = 24;", "#pragma unroll 1\n    for (int shift = 24;")
    if "limit" in opts:
        body = body.replace("#pragma unroll\n        for (int j = 0; j < PER;", "#pragma unroll 1\n        for (int j = 0; j < PER;")
    if "nobreak" in opts or "limit" in opts:
        start = body.index("            const int64_t b = b0 + j;")
        end = body.index("        STRATA_HIP_LDS_BARRIER();",start)
        gate = "            if (j >= per) break;\n" if "limit" in opts else ""
        body = body[:start] + gate + HIST + body[end:]
    if "direct" in opts or "mask" in opts:
        a = body.index("    int gt = 0, eq = 0;")
        b = body.index("    int tot;", a)
        mask = "mask" in opts
        body = body[:a] + (GO_MASK if mask else COUNTS) + body[b:]
        start = body.index("#pragma unroll",body.index("    int64_t eq_left ="))
        body = body[:start] + (RUN_MASK if mask else RUN_DIRECT).replace("WRITE_GROUP",WRITE)
    return stage(body,opts)

# Repurpose hist only after the last fold. No extra shared allocation.
STAGE = r"""
        const int slot = (wpos + 3) >> 2;
        const int delta = 4*slot - wpos;
        hist[slot >> 8][slot & 255] = (b << 4) | (delta << 2) | (4 - take);
        wpos += take;
"""
EXPAND = r"""
    if (t < 513) {
        const int r = hist[t >> 8][t & 255];
        const int delta = (r >> 2) & 3;
        const int src = 4*(r >> 4) + delta;
        const int rem = 4 - (r & 3) - delta;
        const int count = t==512 ? 3 : 4;
        int base = 0;
        if (rem < count) base = 4*(hist[(t+1) >> 8][(t+1) & 255] >> 4) - rem;
        int seq[4] = {src, (rem>1?src:base)+1, (rem>2?src:base)+2, (rem>3?src:base)+3};
        if (count == 4) __builtin_memcpy(out+4*t, seq, 16);
        else { out[2048]=seq[0]; out[2049]=seq[1]; out[2050]=seq[2]; }
    }
"""
CELL_STAGE = r"""
#pragma unroll
        for(int c=0;c<4;++c) if(c<take) {
            const int i=wpos+c;
            hist[i >> 8][i & 255] = 4*b+c;
        }
        wpos += take;
"""
CELL_EXPAND = r"""
    for(int j=t;j<2051;j+=1024) out[j]=hist[j >> 8][j & 255];
"""
def stage(body, opts):
    if not ("record" in opts or "cells" in opts):
        return body
    assert "pack" in opts and ("mask" in opts or "direct" in opts)
    w, final = (STAGE,EXPAND) if "record" in opts else (CELL_STAGE,CELL_EXPAND)
    assert WRITE in body
    return (body.replace(WRITE,w).rstrip()[:-1] + "    STRATA_HIP_LDS_BARRIER();\n" + final + "}\n")

def measure(asm,opts):
    unroll_warnings = run.last_unroll_warnings
    data = text_section(asm)
    def get(key):
        return int(re.search(r"^\s*\."+key+r":\s+(\d+)",asm,flags=re.M).group(1))
    assert get("max_flat_workgroup_size")==1024 and get("wavefront_size")==32
    lines = [x.strip().split(";")[0].strip() for x in asm.splitlines()]
    inst = [x for x in lines if re.match(r"^(?:[vs]|ds|flat|global|scratch|buffer)_",x)]
    n = collections.Counter(x.split()[0] for x in inst)
    per_digit = 5 - ("fold" in opts) - ("relay" in opts)
    n_emit = 6 if "pack" not in opts else 1 if "echo" in opts else 2 if "last" in opts else 3
    n_emit += int("record" in opts or "cells" in opts)
    static_bars = n["s_barrier"]
    assert static_bars in (per_digit+n_emit,4*per_digit+n_emit), static_bars
    return {"text_sha256":sha(data), "unroll_warnings":unroll_warnings,
            "text_bytes_incl_padding":len(data),
            "compiler_code_bytes":int(re.search(r"codeLenInByte = (\d+)",asm).group(1)),
            "instruction_lines":len(inst),
            "static_barriers":static_bars, "sparse_row_protocol_barriers":4*per_digit+n_emit,
            "vgpr":get("vgpr_count"), "sgpr":get("sgpr_count"),
            "vgpr_spill_count":get("vgpr_spill_count"),"sgpr_spill_count":get("sgpr_spill_count"),
            "private_bytes":get("private_segment_fixed_size"),"lds_bytes":get("group_segment_fixed_size"),
            "v_writelane":n["v_writelane_b32"], "v_readlane":n["v_readlane_b32"],
            "store_b128":n["global_store_b128"], "store_b32":n["global_store_b32"],
            "static_ds_add":n["ds_add_u32"],
            "store_b96":n["global_store_b96"], "store_b64":n["global_store_b64"],
            "indirect_vgpr":sum(v for k,v in n.items() if k.startswith("v_movrel")),
            "scratch_ops":sum(v for k,v in n.items() if k.startswith("scratch_")),
            "branches":sum(v for k,v in n.items() if "branch" in k)}

def host(files):
    # Share the exact key/count/write expressions with the HIP codegen experiment.
    c=files["qsa_select_common.cuh"]
    key=part(c,"__device__ __forceinline__ uint32_t order_key(", "__global__")
    s=Path(__file__).with_name("replay.cpp").read_text().replace("// INJECT_KEY",key)
    profile=part(files["gfx_arch.hpp"],"namespace strata::kernels {","}  // namespace strata::kernels")+"}\n"
    profile+=part(files["gfx11_extra.hpp"],"namespace strata::core {","inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(const char* gcn_arch, bool windows)")+"}\n"
    s=s.replace("// INJECT_PROFILE",profile)
    for how in ["direct","mask"]:
        body=source(files,33,["pack","echo","fold","relay","trim","nobreak","compact",how])
        segment=body[body.index("    const int eq_budget ="):].rstrip()
        assert segment.endswith("}")
        segment=segment[:-1].replace("__typeof__(__builtin_choose_expr(PER <= 31, 0u, 0ull))",
                                     "std::conditional_t<(PER <= 31),unsigned,unsigned long long>")
        segment=segment.replace("    const int ge =", "    if(prior<0) return;\n    const int ge =")
        mark="""        assert(take>0 && take<=4 && wpos>=0 && wpos+take<=W);
        ++trace.groups; trace.slots|=uint64_t(1)<<j;
        if(take==4){ ++trace.full; trace.unaligned+=(uintptr_t(out+wpos)%16)!=0; }
        if constexpr(MASK) {
            assert(((wpos+3)>>2)==record_count++);
            // The two stage alternatives are checked separately from direct writes.
            {
                auto& hist=rec;
                int backup=wpos;
                STAGE_RECORD
                wpos=backup;
            }
            {
                auto& hist=cells;
                int backup=wpos;
                STAGE_CELLS
                wpos=backup;
            }
        }
        """
        if how=="direct":
            mark=mark[:mark.index("if constexpr(MASK)")]
        else:
            mark=mark.replace("STAGE_RECORD",STAGE).replace("STAGE_CELLS",CELL_STAGE)
        segment=segment.replace("const int x0 = b*4;",mark+"const int x0 = b*4;")
        s=s.replace("// INJECT_"+how.upper(),segment)
    return s.replace("// INJECT_EXPAND",EXPAND).replace("// INJECT_CELL_EXPAND",CELL_EXPAND)

def cpu(files,args):
    import tempfile
    text=host(files)
    rows=[]
    if args.scores:
        for row in json.loads(args.scores.read_text()):
            n=row["n"]
            bits=row["fp32_bits"]
            if not (type(n) is int and 0<n<=135167 and len(bits)==n//4+1
                    and all(type(v) is int and 0<=v<2**32 for v in bits)):
                raise ValueError("row must have n and n//4+1 raw uint32 score bits")
            rows.append(" ".join(map(str,[n,*bits])))
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"check"
        flags=["-O2","-std=c++17","-fno-fast-math","-ffp-contract=off","-Wall","-Wextra",
               "-Werror","-Wno-unknown-pragmas"]
        if args.sanitize:
            flags += ["-fsanitize=undefined,address","-fno-sanitize-recover=all","-no-pie"]
        subprocess.run([os.environ.get("HOSTCXX","g++"),*flags,"-x","c++","-o",out,"-"],
                       input=text.encode(),check=True)
        env={k:v for k,v in os.environ.items() if not k.startswith("STRATA_")}
        data=json.loads(subprocess.check_output([out],input="\n".join(rows).encode(),env=env))
    data["generated_cpu_sha256"]=sha(text.encode())
    return data

def hazard(skip,stage_output,owner):
    # Within an epoch any waves may run in any order. Treat a wave's own accesses
    # as ordered (the original wave barrier after histogram clear is retained).
    seen={}
    phase=0
    first=None
    def access(name,wave,mode):
        nonlocal first
        for other,previous in seen.setdefault(name,{}).items():
            if other!=wave and "W" in (mode,previous) and first is None:
                first=name
        if mode=="W" or wave not in seen[name]:
            seen[name][wave]=mode
    def barrier():
        nonlocal phase
        if phase!=skip:
            seen.clear()
        phase+=1
    for _ in range(4):
        for w in range(32):
            access("hist"+str(w),w,"W")
        barrier()
        for w in range(8):
            for j in range(32):
                access("hist"+str(j),w,"R")
            access("s_warp"+str(w),w,"W")
        barrier()
        for w in range(8):
            for j in range(w):
                access("s_warp"+str(j),w,"R")
        access("digit_and_above",owner,"W")
        barrier()
        for w in range(32):
            access("digit_and_above",w,"R")
    for w in range(32):
        access("s_warp"+str(w),w,"W")
    barrier()
    for w in range(32):
        for j in range(32):
            access("s_warp"+str(j),w,"R")
    if stage_output:
        # A witness for reuse after the scan: wave 1 publishes the first record.
        access("hist0",1,"W")
        barrier()
        access("hist0",0,"R")
    return first,phase

def hazard_test():
    out={}
    for name,stage_output in (("echo",False),("staged",True)):
        n=13+int(stage_output)
        assert all(hazard(-1,stage_output,owner)==(None,n) for owner in range(8))
        errors=[hazard(i,stage_output,0)[0] for i in range(n)]
        assert all(errors)
        out[name]={"clean_owner_cases":8, "deleted_barrier_witnesses":errors}
    return out

def route(active,max_blocks,minimum=4096):
    counted=active>0
    reach=min(active,max_blocks) if counted else max_blocks
    if counted and reach<minimum:
        return "ref"
    if reach>33792 or (counted and reach>22528):
        return "wide"
    return "reg33"
def reach_model(minimum):
    out={}
    for prompt in (16384,32768,65536):
        for batch in (16,64,256):
            rows=collections.Counter()
            for chunk in range(0,prompt-1,16384):
                end=min(chunk+16384,prompt-1)
                for start in range(chunk,end,batch):
                    final=min(end,start+batch)
                    key=route(final//4+1,(prompt+8192+16)//4+2,minimum)
                    rows[key]+=final-start
            assert sum(rows.values())==prompt-1
            out[f"prompt_{prompt}_batch_{batch}"]=dict(rows)
    assert out["prompt_32768_batch_256"]["reg33"]==(16639 if minimum==4096 else 4351)
    assert [route(a,65538) for a in (4095,4096,22528,22529)]==["ref","reg33","reg33","wide"]
    assert [route(-1,m) for m in (33792,33793)]==["reg33","wide"]
    for p in (32768,65536):
        out[f"ideal_dense_positions_{p}"]=[
            dict(collections.Counter((n//4+1024)//1024 for n in range(p+1024*i,p+1024*(i+1))))
            for i in range(8)]
    return out

Q="pack fold relay echo trim compact nobreak"
ARMS={"stock":"","v3":"pack","fold":"pack fold","relay":"pack fold relay",
      "terminal2":"pack fold relay last","echo":"pack fold relay echo",
      "compact_control":"compact","compact_weighted":Q,"direct":Q+" direct",
      "mask":Q+" mask","mask_keep_break":"pack fold relay echo trim compact mask",
      "mask_auto":"pack fold relay echo trim nobreak mask",
      "mask_terminal2":"pack fold relay last trim compact nobreak mask",
      "mask_dyn":"pack fold relay echo trim compact limit mask",
      "mask_cells":Q+" mask cells","mask_record":Q+" mask record",
      "direct_record":Q+" direct record"}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--sanitize",action="store_true")
    ap.add_argument("--scores",type=Path)
    ap.add_argument("--show",nargs=2,metavar=("PER","ARM"))
    args=ap.parse_args()
    files=extract(args.root)
    if args.cpu:
        data=cpu(files,args)
        data.update({"hazards":hazard_test(),"gfx11_defaults":reach_model(4096),"kernel_fallback":reach_model(7168),"pin":PIN})
    elif args.show:
        per,name=args.show
        print(source(files,int(per),ARMS[name].split()))
        return
    else:
        data={"pin":PIN,"compiler":subprocess.check_output([CXX,"--version"],text=True).splitlines()[0],
              "arms":ARMS, "metrics":{}}
        for per in (8,11,19,33):
            result={}
            for name,flags in ARMS.items():
                if per in (8,19) and name not in ("stock","v3","direct","mask","mask_dyn","mask_record","mask_cells"):
                    continue
                opts=flags.split()
                code=source(files,per,opts)
                result[name]=measure(compile_hip(code),opts)
            data["metrics"][per]=result
    print(json.dumps(data,sort_keys=True,indent=2))
if __name__=="__main__":
    main()

