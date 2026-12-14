#!/usr/bin/env python3
"""e00.py OUT.json [CUDA_HOME] - machine capability JSON: nvidia-smi links, e00_probe.cu results, RAM, NUMA, CPU (read-only)."""
from collections import Counter
import json, os, platform, re, subprocess, sys, tempfile

out = sys.argv[1]
ch = sys.argv[2] if len(sys.argv) > 2 else "/usr/local/cuda"
here = os.path.dirname(os.path.abspath(__file__))
w = tempfile.mkdtemp()


def sh(c, t=120):
    try:
        return subprocess.run(c, shell=False, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return str(e)


subprocess.run([f"{ch}/bin/nvcc", "-O2", "-std=c++17", f"{here}/e00_probe.cu", "-o", f"{w}/p", "-lpthread"], shell=False, check=True)
p = json.loads(sh([f"{w}/p"], 300))
p["host"] = platform.node()
p["nvidia_smi_pcie"] = sh([
    "nvidia-smi",
    "--query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,clocks.max.sm,display_active,memory.total,memory.used,driver_version",
    "--format=csv",
]).splitlines()
p["nvidia_topo"] = sh(["nvidia-smi", "topo", "-m"]).splitlines()
want = ("Model name", "Socket(s)", "Core(s) per socket", "Thread(s) per core", "NUMA node(s)", "L3 cache")
p["lscpu"] = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in sh(["lscpu"]).splitlines() if ":" in l and l.split(":", 1)[0].strip() in want}
with open("/proc/meminfo", encoding="utf-8") as mf:
    p["meminfo_gb"] = {l.split(":")[0]: int(l.split()[1]) // 1048576 for l in mf if l.split(":")[0] in ("MemTotal", "MemAvailable", "SwapTotal")}
dmi_lines = [l for l in sh(["sudo", "-n", "dmidecode", "-t", "memory"]).splitlines() if re.search(r"Speed:|Size: [0-9]", l)]
p["dimms"] = [f"{cnt:7d} {line}" for line, cnt in sorted(Counter(dmi_lines).items())]
p["numa"] = sh(["numactl", "-H"]).splitlines()[:8]
p["kernel"] = platform.release()
p["note"] = "read-only probe; IOMMU/ACS/clocks untouched"
with open(out, "w", encoding="utf-8") as of:
    json.dump(p, of, indent=1)
print("wrote", out)
