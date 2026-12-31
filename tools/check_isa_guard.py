#!/usr/bin/env python3
"""Check that no code reachable on an AVX2-only CPU can contain wider-ISA instructions (#795).

Strata compiles a few translation units for AVX-512 (expert.cpp, iq_avx512.cpp) and some for AVX2 + AVX-VNNI
(q2_avx2.cpp, iq_avx2.cpp); the engine picks them at run time.  Two things go wrong when that is done carelessly,
and both end in an illegal instruction on the CPU that lacks the feature:

  * a function that every CPU runs (a probe, a "supported?" helper, a startup flag) sits in a wide-ISA file, so the
    compiler may use the wide ISA in it;
  * an inline function or template instantiation (std::, a shared header) compiled in a wide-ISA file is emitted as a
    COMDAT / weak symbol, and the linker keeps THAT copy for every caller in the program.

The check disassembles a linked binary, finds every function that holds an AVX-512 (EVEX) or AVX-VNNI / VAES /
GFNI / SHA instruction, and fails unless the function is one of the kernels meant to be reached only behind a CPU
check: internal linkage (anonymous namespace) or a named public kernel entry point below, defined in a wide-ISA
object file, and not a weak / COMDAT symbol.  MSVC's own auto-vectorizer guard (`cmp [__isa_available], 6`) is accepted.

  Linux : check_isa_guard.py libstrata_kernels_cpu.a  (needs objdump and nm from binutils)
  Windows: check_isa_guard.py EXE --map EXE.map      (link with /MAP; needs `pip install capstone pefile`)

Exit 0 = clean, 1 = a violation, 77 = cannot run here (tools missing; ctest SKIP_RETURN_CODE).
"""
import argparse
import bisect
import re
import shutil
import subprocess
import sys

# Public functions of the wide-ISA files that are wide on purpose: every caller tests the CPU first
# (cpu_avx512_ok / cpu_avxvnni_ok), or reaches them only after cpu_require_expert_support().
WIDE_PUBLIC = {
    "nvfp4_512_gu_rows", "nvfp4_512_rows",   # NVFP4 (native_expert.cpp: both behind cpu_avx512_ok())
    "act_quant_q8_1", "q2_0_gguf_rows_multi", "s2_expert_vnni", "s2_expert_vnni_q", "s2_expert_gu_rows",
    "s2_expert_down_rows", "s2_expert_gu_rows_multi", "s2_expert_down_rows_multi", "s2_expert_vnni_multi",
    "s2_expert_scalar", "iq512_gu_rows", "iq512_rows", "iq256_gu_rows", "iq256_rows", "iq256_gu_rows_v",
    "iq256_rows_v", "iq4nl256_down_rows", "iq4nl256_down_rows_v", "q2_0_gguf_rows_multi_avx2",
    "q2_0_gguf_rows_multi_avx2_v", "q2_0_gguf_rows_multi_avx2_legacy", "q2_0_gguf_rows_multi_avx2_bitplane",
    "act_quant_q8_1_avx2", "q8k_quant_avx2", "kq256_gu_rows", "kq256_rows", "bf16_rows_dot_multi",
    "kq512_gu_rows", "kq512_rows",   # UD-Q4_K_XL's AVX-512 VNNI rows (native_expert.cpp: behind cpu_avx512_ok() and kq512_ok)
    "tq_rows_avx512", "q50_512_down_rows", "iq512_fused_gu_rows", "iq512_reference_gu_rows", "iq512x_rows",                        # trellis rows (tq_cpu.cpp: behind cpu_avx512_ok())
}
WIDE_OBJECTS = ("expert.cpp", "iq_avx512.cpp", "iq_avx2.cpp", "q2_avx2.cpp", "kq_avx2.cpp", "kq_avx512.cpp", "nvfp4_avx512.cpp", "tq_avx512.cpp")
# Also compiled above the baseline (AVX2/FMA for nvfp4_avx2, AVX for the older CPUs' rows) and reached only behind a CPU
# check.  STATIC INITIALISERS in any of these run on EVERY CPU at program start (#2324: nvfp4_avx2.cpp / nvfp4_avx512.cpp
# built a table in a constructor, the compiler used AVX/FMA for it, and a Westmere / Sandy Bridge Xeon died with an
# illegal instruction before main, with nothing in the log).  The initialisers must not exist: constexpr tables, or
# function-local statics read behind the CPU check.
INIT_FREE_OBJECTS = WIDE_OBJECTS + ("nvfp4_avx2.cpp", "kq_avx1.cpp", "q2_avx1.cpp", "iq_avx1.cpp")

# An instruction is "wide" if it is EVEX encoded (first byte 0x62 in 64-bit mode), or one of these VEX / legacy
# extensions that an AVX2 CPU may lack.  AVX-VNNI is VEX encoded (vpdpbusd, vpdpwssd ...).
WIDE_MNEMONIC = re.compile(r"^(vpdp|vgf2p8|vaes|vpclmul|sha(1|256)|vp2intersect|vpmadd52|vcvtne|vbcstnebf16|vsha512|vsm[34]|tdp|ldtilecfg)")
WIDE_OPERAND = re.compile(r"\bzmm|\bk[0-7]\b|[xy]mm(1[6-9]|2\d|3[01])\b|\{k[0-7]\}")
_MSVC_NAME_RE = re.compile(r"\?+(?:\$)?([^@$?]+)")
_ELF_ARGS_RE = re.compile(r"\(.*$")
_ELF_TMPL_RE = re.compile(r"<.*$")
_NM_OBJ_RE = re.compile(r"^(\S+\.o):$")
_NM_SYM_RE = re.compile(r"^[0-9a-f]+ ([A-Za-z]) (.*)$")
_DIS_OBJ_RE = re.compile(r"^(\S+\.o):\s+file format")
_DIS_FUNC_RE = re.compile(r"^(?:[0-9a-f]+ )?<(.*)>:$")
_CLONE_SUFFIX_RE = re.compile(r"( \[clone [^\]]*\])+$")
_PE_MAP_SYM_RE = re.compile(r"\s*0001:[0-9a-f]+\s+(\S+)\s+([0-9a-f]{16})\s+(?:f i|f)?\s*(\S+)\s*$")
_PE_MAP_ISA_RE = re.compile(r"\s*0003:[0-9a-f]+\s+__isa_available\s+([0-9a-f]{16})")
_PE_RIP_DISP_RE = re.compile(r"\[rip ([+-]) 0x([0-9a-f]+)\]")
_PE_STD_TMPL_RE = re.compile(r"std@@|\?\$")
SUBPROCESS_TIMEOUT_S = 300


_INSN_PREFIX = re.compile(r"^(?:\{(?:vex|vex2|vex3|evex|rex|rex2|disp8|disp32)\}|data16|addr32|rep|repe|repne|repz|repnz|lock)\s+", re.I)


def strip_insn_prefix(text: str) -> tuple[str, str]:
    """Strip GNU objdump encoding/repeat prefixes (e.g. `{vex} vpdpbusd`) and return (mnemonic, ops)."""
    s = text.strip()
    while True:
        m = _INSN_PREFIX.match(s)
        if not m:
            break
        s = s[m.end():].lstrip()
    parts = s.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


def is_wide(raw0, mnemonic, ops):
    return raw0 == 0x62 or WIDE_MNEMONIC.match(mnemonic) is not None or WIDE_OPERAND.search(ops) is not None


def object_source(obj: str) -> str:
    """Object paths and MSVC library:member names identify a single translation unit."""
    name = re.split(r"[:/\\]", obj)[-1]
    return re.sub(r"\.(?:o|obj)$", "", name)


def judge(name, obj, wide_text, guarded, weak, is_elf):
    """Returns None if this wide function is allowed, else the reason."""
    if guarded:
        return None
    if name.startswith("?"):                            # MSVC decorated: ?name@scope@...
        m = _MSVC_NAME_RE.match(name)
        base = m.group(1) if m else name
    else:                                               # demangled ELF names carry the argument list
        base = _ELF_ARGS_RE.sub("", name)
        base = _ELF_TMPL_RE.sub("", base).split("::")[-1]
    anon = ("(anonymous namespace)" in name) or ("?A0x" in name)
    if weak:
        return "weak / COMDAT symbol: the linker may pick this wide copy for every caller (ODR)"
    if obj is not None and object_source(obj) not in WIDE_OBJECTS:
        return "wide-ISA code outside the wide-ISA translation units (object %s)" % obj
    if anon or base in WIDE_PUBLIC:
        return None
    return "wide-ISA code in an unlisted public function"


# ---------------------------------------------------------------- ELF
def run_elf(path):
    """An archive (libstrata_kernels_cpu.a), an object or a linked binary.  Give it the archive: a linked binary also
    holds ggml-cpu, which a Linux source build compiles for the build machine (-march=native) on purpose."""
    for tool in ("objdump", "nm"):
        if shutil.which(tool) is None:
            print("check_isa_guard: %s not found" % tool)
            return 77
    try:
        nm = subprocess.run(
            ["nm", "-C", "--defined-only", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_S,
            check=True,
        ).stdout
    except subprocess.TimeoutExpired:
        print("check_isa_guard: nm timed out after %ds on %s" % (SUBPROCESS_TIMEOUT_S, path), file=sys.stderr)
        return 1
    except (subprocess.CalledProcessError, OSError) as exc:
        print("check_isa_guard: nm failed on %s: %s" % (path, exc), file=sys.stderr)
        return 1
    weak, obj = set(), None
    for line in nm.splitlines():
        m = _NM_OBJ_RE.match(line)
        if m:
            obj = m.group(1)
            continue
        m = _NM_SYM_RE.match(line)
        if m and m.group(2) and m.group(1) in "WVwu":
            weak.add((obj, m.group(2)))
    try:
        dis = subprocess.run(
            ["objdump", "-d", "-C", "-w", "--no-addresses", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_S,
            check=True,
        ).stdout
    except subprocess.TimeoutExpired:
        print("check_isa_guard: objdump timed out after %ds on %s" % (SUBPROCESS_TIMEOUT_S, path), file=sys.stderr)
        return 1
    except (subprocess.CalledProcessError, OSError) as exc:
        print("check_isa_guard: objdump failed on %s: %s" % (path, exc), file=sys.stderr)
        return 1
    obj, cur, wide, funcs, inits = None, None, {}, 0, {}
    for line in dis.splitlines():
        m = _DIS_OBJ_RE.match(line)
        if m:
            obj = m.group(1)
            continue
        m = _DIS_FUNC_RE.match(line.strip())
        if m:
            cur = m.group(1)
            funcs += 1
            continue
        if cur is None or "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        raw = parts[1].split()
        mnemonic, ops = strip_insn_prefix(parts[2])
        if not raw or not mnemonic:
            continue
        if is_wide(int(raw[0], 16), mnemonic, ops):
            e = wide.setdefault((obj, cur), [0, mnemonic])
            e[0] += 1
        # a static initialiser of a wide-ISA / older-CPU object: any VEX / EVEX encoding is an illegal instruction on a
        # CPU without AVX (or FMA, AVX2), and the initialiser runs before main
        if cur.startswith("_GLOBAL__sub_I_") and obj and object_source(obj) in INIT_FREE_OBJECTS and \
                (int(raw[0], 16) in (0xC4, 0xC5, 0x62) or (mnemonic.startswith("v") and mnemonic not in ("verr", "verw"))):
            e = inits.setdefault((obj, cur), [0, mnemonic])
            e[0] += 1
    bad = []
    for (obj, name), (n, first) in sorted(wide.items(), key=lambda kv: (kv[0][0] or "", kv[0][1])):
        # .isra / .part / .cold clones belong to the function they were split from
        root = _CLONE_SUFFIX_RE.sub("", name)
        is_weak = (obj, name) in weak or (obj, root) in weak
        why = judge(root, obj, "", False, is_weak, True)
        if why:
            bad.append((name, n, first, why + (" [%s]" % obj if obj else "")))
    for (o, name), (n, first) in sorted(inits.items()):
        bad.append((name, n, first, "static initialiser holding AVX-class instructions in a wide-ISA / older-CPU object: it "
                    "runs on every CPU at program start (#2324) [%s]" % o))
    return report(path, funcs, {k[1]: v for k, v in wide.items()}, bad)


# ---------------------------------------------------------------- PE
def run_pe(path, mapf):
    try:
        import pefile
        from capstone import Cs, CS_ARCH_X86, CS_MODE_64
    except ImportError:
        print("check_isa_guard: pip install capstone pefile to check a PE binary")
        return 77
    base_sym, isa_rva = {}, None
    try:
        pe = pefile.PE(path)
    except (OSError, pefile.PEFormatError) as exc:
        print("check_isa_guard: failed to open PE %s: %s" % (path, exc), file=sys.stderr)
        return 1
    try:
        image_base = pe.OPTIONAL_HEADER.ImageBase
        try:
            with open(mapf, "r", encoding="utf-8", errors="replace") as mf:
                map_lines = list(mf)
        except OSError as exc:
            print("check_isa_guard: failed to read map file %s: %s" % (mapf, exc), file=sys.stderr)
            return 1
        for line in map_lines:
                m = _PE_MAP_SYM_RE.match(line)
                if m:
                    rva = int(m.group(2), 16) - image_base
                    base_sym[rva] = (m.group(1), m.group(3))
                    continue
                m = _PE_MAP_ISA_RE.match(line)
                if m:
                    isa_rva = int(m.group(1), 16) - image_base
        starts = sorted(base_sym)
        text_sections = [s for s in pe.sections if s.Name.startswith(b".text")]
        if not text_sections:
            print("check_isa_guard: no .text section in PE binary %s" % path, file=sys.stderr)
            return 77
        text = text_sections[0]
        exc_entries = getattr(pe, "DIRECTORY_ENTRY_EXCEPTION", None) or []
        funcs = sorted((e.struct.BeginAddress, e.struct.EndAddress) for e in exc_entries)
        md = Cs(CS_ARCH_X86, CS_MODE_64)
        wide, nfun = {}, 0
        for b, e in funcs:
            if not (text.VirtualAddress <= b < text.VirtualAddress + text.Misc_VirtualSize):
                continue
            nfun += 1
            n, first, guarded = 0, None, False
            for ins in md.disasm(pe.get_data(b, e - b), b):
                if isa_rva is not None and "[rip" in ins.op_str:
                    m = _PE_RIP_DISP_RE.search(ins.op_str)
                    if m:                    # the function reads __isa_available: MSVC's own run-time guard for its vectorizer
                        disp = int(m.group(2), 16) * (1 if m.group(1) == "+" else -1)
                        guarded = guarded or ins.address + ins.size + disp == isa_rva
                if is_wide(ins.bytes[0], ins.mnemonic, ins.op_str):
                    n += 1
                    first = first or ins.mnemonic
            if n:
                # a cold chunk or funclet has no map entry: it belongs to the nearest symbol before it
                i = bisect.bisect_right(starts, b) - 1
                sym, obj = base_sym[starts[i]] if i >= 0 else ("?", "?")
                wide[(b, sym, obj)] = (n, first, guarded)
    finally:
        pe.close()
    bad = []
    for (b, sym, obj), (n, first, guarded) in sorted(wide.items()):
        why = judge(sym, obj.split(":")[-1], "", guarded, False, False)
        # an inline function defined in a header comes out of the map as `f i`; the wide-ISA files must have none
        in_wide_obj = any(o in obj for o in WIDE_OBJECTS)
        if why is None and in_wide_obj and not guarded and _PE_STD_TMPL_RE.search(sym) and not ("?A0x" in sym):
            why = "template / std:: instantiation inside a wide-ISA object (COMDAT: the linker may share it)"
        if why:
            bad.append((sym, n, first, why + " [rva %x, %s]" % (b, obj)))
    return report(path, nfun, {k[1]: v for k, v in wide.items()}, bad)


def report(path, nfun, wide, bad):
    print("check_isa_guard: %s: %s functions, %d hold wide-ISA instructions, %d not allowed"
          % (path, nfun, len(wide), len(bad)))
    for name, n, first, why in bad:
        print("  VIOLATION %s (%d wide instructions, first %s): %s" % (name[:160], n, first, why))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--map", help="MSVC linker map (PE)")
    a = ap.parse_args()
    try:
        with open(a.binary, "rb") as f:
            magic = f.read(4)
    except OSError as exc:
        print("check_isa_guard: cannot read %s: %s" % (a.binary, exc), file=sys.stderr)
        return 1
    if magic[:2] == b"MZ":
        if not a.map:
            print("check_isa_guard: a PE binary needs --map (link with /MAP)")
            return 77
        return run_pe(a.binary, a.map)
    if magic == b"\x7fELF" or magic == b"!<ar":
        return run_elf(a.binary)
    print("check_isa_guard: not a PE or ELF file")
    return 77


if __name__ == "__main__":
    sys.exit(main())
