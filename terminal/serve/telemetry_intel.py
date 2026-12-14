"""Linux Intel Arc / Xe / i915 & Level Zero Sysman telemetry backend, split from serve/telemetry.py."""
from __future__ import annotations

import ctypes
import math
import os
import re
import sys
import time

_DRM_RESIDENT_MEM_RE = re.compile(r"drm-resident-(local|vram)\d+")


# ------------------------------------------------------------------------------------------------ Intel Arc
#: the cards setup names by PCI id (sycl/setup_intel.py INTEL_ARC; the same table as sycl/serve/xe_telemetry.py)
ARC_NAMES = {"e223": "Arc Pro B70", "e221": "Arc Pro B60", "e211": "Arc Pro B60", "e20b": "Arc B580", "e20c": "Arc B570",
             "e212": "Arc B50", "56a0": "Arc A770", "56a1": "Arc A750", "56a2": "Arc A580", "56a5": "Arc A380",
             "56a6": "Arc A310", "5690": "Arc A770M",
             # #6448: Panther Lake's GPU, built into the processor (not in setup's table); the ids as hwdata's pci.ids names them
             "b080": "Arc B390", "b082": "Arc B390", "b084": "Arc Pro B390", "b086": "Arc Pro B390",
             "b081": "Arc B370", "b083": "Arc B370", "b085": "Arc Pro B370", "b087": "Arc Pro B370"}


class _ZesPciAddress(ctypes.Structure):
    _fields_ = [("domain", ctypes.c_uint32), ("bus", ctypes.c_uint32), ("device", ctypes.c_uint32), ("function", ctypes.c_uint32)]


class _ZesPciSpeed(ctypes.Structure):
    _fields_ = [("gen", ctypes.c_int32), ("width", ctypes.c_int32), ("max_bandwidth", ctypes.c_int64)]


class _ZesPciProps(ctypes.Structure):    # zes_pci_properties_t
    _fields_ = [("stype", ctypes.c_uint32), ("pnext", ctypes.c_void_p), ("address", _ZesPciAddress), ("max_speed", _ZesPciSpeed),
                ("bw", ctypes.c_uint8), ("pkt", ctypes.c_uint8), ("replay", ctypes.c_uint8)]


class _ZesMemState(ctypes.Structure):    # zes_mem_state_t
    _fields_ = [("stype", ctypes.c_uint32), ("pnext", ctypes.c_void_p), ("health", ctypes.c_int32), ("free", ctypes.c_uint64),
                ("size", ctypes.c_uint64)]


class _ZesPciStats(ctypes.Structure):    # zes_pci_stats_t: monotonic counters, timestamp in microseconds
    _fields_ = [("timestamp", ctypes.c_uint64), ("replayCounter", ctypes.c_uint64), ("packetCounter", ctypes.c_uint64),
                ("rxCounter", ctypes.c_uint64), ("txCounter", ctypes.c_uint64), ("speed", _ZesPciSpeed)]


class _Zes:
    """#5988 (PR #5994, Rob Riggs): an Intel card's VRAM and PCIe counters through Level Zero's management API (sysman,
    libze_loader.so.1, installed with the GPU runtime), matched to the card by its PCI address so a PC with two Intel cards reports
    the one asked for. Runs as the calling user (xpu-smi stats reads the same API without root). The PCIe counters come from Intel
    PMT, whose sysfs node is root-only unless the host grants it: then sysman refuses and the reading is None, never a zero."""

    STYPE_PCI_PROPERTIES, STYPE_MEM_STATE = 0x2, 0x1E

    def __init__(self, pci, lib=None):
        self.lib, self.mems, self.dev = None, [], None
        try:
            self.lib = lib or ctypes.CDLL("libze_loader.so.1")
            if self.lib.zesInit(ctypes.c_uint32(0)) != 0:
                return
            n = ctypes.c_uint32(0)
            if self.lib.zesDriverGet(ctypes.byref(n), None) != 0 or n.value == 0:
                return
            drivers = (ctypes.c_void_p * n.value)()
            self.lib.zesDriverGet(ctypes.byref(n), drivers)
            for drv in drivers:
                m = ctypes.c_uint32(0)
                if self.lib.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(m), None) != 0:
                    continue
                devs = (ctypes.c_void_p * m.value)()
                self.lib.zesDeviceGet(ctypes.c_void_p(drv), ctypes.byref(m), devs)
                for dev in devs:
                    props = _ZesPciProps(stype=self.STYPE_PCI_PROPERTIES)
                    if self.lib.zesDevicePciGetProperties(ctypes.c_void_p(dev), ctypes.byref(props)) != 0:
                        continue
                    a = props.address
                    if f"{a.domain:04x}:{a.bus:02x}:{a.device:02x}.{a.function:x}" != pci:
                        continue
                    self.dev = ctypes.c_void_p(dev)
                    k = ctypes.c_uint32(0)
                    if self.lib.zesDeviceEnumMemoryModules(ctypes.c_void_p(dev), ctypes.byref(k), None) != 0:
                        continue
                    mods = (ctypes.c_void_p * k.value)()
                    self.lib.zesDeviceEnumMemoryModules(ctypes.c_void_p(dev), ctypes.byref(k), mods)
                    self.mems = list(mods)
        except (OSError, AttributeError, TypeError):
            self.mems = []

    def read(self):
        """(used, total) bytes over the card's memory modules, or (None, None) when sysman cannot say."""
        free = total = 0
        if self.lib is None or not self.mems:
            return None, None
        for mod in self.mems:
            st = _ZesMemState(stype=self.STYPE_MEM_STATE)
            try:
                if self.lib.zesMemoryGetState(ctypes.c_void_p(mod), ctypes.byref(st)) != 0:
                    return None, None
            except (OSError, AttributeError, TypeError):
                return None, None
            free += st.free
            total += st.size
        return (total - free, total) if total else (None, None)

    def integrated(self):
        """True for a GPU built into the processor, False for a card, None when sysman cannot say: zesDeviceGetProperties'
        core properties (ze_device_properties_t) carry ZE_DEVICE_PROPERTY_FLAG_INTEGRATED. Read from a raw buffer: stype
        0x1 at 0, the core's stype 0x3 at 16, its vendorId at 36 (checked to be Intel's, else the layout is not this one)
        and its flags at 44."""
        if self.lib is None or self.dev is None:
            return None
        buf = ctypes.create_string_buffer(4096)
        ctypes.c_uint32.from_buffer(buf, 0).value = 0x1           # ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES
        ctypes.c_uint32.from_buffer(buf, 16).value = 0x3          # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
        try:
            if self.lib.zesDeviceGetProperties(self.dev, buf) != 0:
                return None
        except (OSError, AttributeError, TypeError):
            return None
        if ctypes.c_uint32.from_buffer(buf, 36).value != 0x8086:
            return None
        return bool(ctypes.c_uint32.from_buffer(buf, 44).value & 0x1)

    def pci_stats(self):
        """(rx bytes, tx bytes, timestamp in us) of the card's PCIe link, or None (sysman refused or has none)."""
        if self.lib is None or self.dev is None:
            return None
        st = _ZesPciStats()
        try:
            if self.lib.zesDevicePciGetStats(self.dev, ctypes.byref(st)) != 0:
                return None
        except (OSError, AttributeError, TypeError):
            return None
        return st.rxCounter, st.txCounter, st.timestamp


class _Intel:
    """#5353: an Intel Arc card's readings from sysfs, for every route that starts serve/server.py (the packaged Terminal and app,
    the container), not only sycl/serve/server_intel.py. The discrete Intel cards in sysfs order (as setup numbers them): the xe
    driver's (a tile0 folder) and the i915 driver's (an Arc A-series has a hwmon; an integrated Intel GPU has neither, so a UHD
    iGPU beside the card is not taken for it). Temperature (xe's "pkg" sensor, else temp1), power (from the energy counter between
    two readings), power limit and the PCIe link are world-readable sysfs. #5988 (PR #5994, Rob Riggs): VRAM and PCIe traffic from
    Level Zero sysman (_Zes), and the load of the GPU clients this user can see in /proc/<pid>/fdinfo (the engine the server
    started: xe counts cycles, i915 nanoseconds), so no root and no helper service are needed. The card-wide load across other
    users' processes would need root: this is the engine's own load. A fresh /run/gpustat.json from the optional root sampler
    (sycl/tools/gpustat.py) still wins for load and VRAM. A reading no source gives is None, never a zero."""
    STAT = "/run/gpustat.json"

    def __init__(self, index=0, sysfs=None, stat=None, proc=None, zes=None):
        import glob
        root = sysfs or "/sys"
        self._proc = proc or "/proc"            # (attribute names as sycl/serve/xe_telemetry.py had them: tools/test_xe_telemetry.py sets them)
        self._stat_path = stat                  # None: STAT, read when used, so an instance can point STAT elsewhere
        self.dev = None
        cards = []
        for d in sorted(glob.glob(f"{root}/class/drm/card[0-9]*/device"), key=lambda p: int(re.sub(r"\D", "", p.split("/card")[-1]) or 0)):
            try:
                with open(f"{d}/vendor") as f:
                    if f.read().strip() != "0x8086":
                        continue
            except OSError:
                continue
            if os.path.isdir(f"{d}/tile0") or glob.glob(f"{d}/hwmon/hwmon*/name"):
                cards.append(os.path.realpath(d))
        if 0 <= index < len(cards):
            self.dev = cards[index]
        self.hwmon = None
        for n in sorted(glob.glob(f"{self.dev}/hwmon/hwmon*/name")) if self.dev else []:
            self.hwmon = os.path.dirname(n)
        self._e = None                          # (time, energy in uJ) of the last reading
        self.pci = os.path.basename(self.dev) if self.dev else ""   # "0000:03:00.0", as fdinfo's drm-pdev names it
        self.zes = zes if zes is not None else (_Zes(self.pci) if self.dev and sys.platform.startswith("linux") else None)
        self._busy_prev = {}                    # client id -> (busy, total) of the last read
        self._fd_mem = None                     # bytes the DRM clients this user can see hold on the card (fdinfo), last read
        self.driver = ("xe" if os.path.isdir(f"{self.dev}/tile0") else "i915") if self.dev else None
        self._pci = None                        # (rx bytes, tx bytes, ts us) of the last read
        # #6448: a GPU built into the processor (Level Zero's INTEGRATED flag) has no memory of its own: it shares the RAM.
        # A card, or sysman that cannot say (None), reads as before.
        self.integrated = bool(self.zes.integrated()) if self.zes is not None else False

    def ok(self):
        return self.dev is not None and sys.platform.startswith("linux")

    def _meminfo(self):
        """MemTotal, MemAvailable and GPUReclaim (the freed pages the GPU driver keeps pooled for its next allocation; a kernel
        that does not report them has no such line or 0, #2412) in bytes, from <proc>/meminfo; a missing one is 0."""
        out = {"MemTotal": 0, "MemAvailable": 0, "GPUReclaim": 0}
        try:
            with open(f"{self._proc}/meminfo", encoding="ascii", errors="replace") as fh:
                for line in fh:
                    k, _, v = line.partition(":")
                    if k in out:
                        parts = v.split()
                        if parts and parts[0].isdigit():
                            out[k] = int(parts[0]) * 1024
        except OSError:
            pass
        return out

    def shared_free(self):
        """#6448: what an integrated GPU can still take, in bytes: the RAM the system can still give (MemAvailable) plus the
        pages the GPU driver holds pooled (GPUReclaim). None when MemAvailable cannot be read."""
        m = self._meminfo()
        return (m["MemAvailable"] + m["GPUReclaim"]) if m["MemAvailable"] else None

    @staticmethod
    def _rd(p):
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            return None

    def _stat(self):
        try:
            import json
            with open(self._stat_path or self.STAT, encoding="utf-8") as f:
                st = json.load(f)
            if not isinstance(st, dict):
                return None
            ts = float(st.get("ts", 0))
            if not math.isfinite(ts):
                return None
            return st if time.time() - ts < 15 else None
        except (OSError, ValueError, TypeError):
            return None

    def name(self):
        st = self._stat()
        if (st or {}).get("name"):
            return st["name"]
        pid = (self._rd(f"{self.dev}/device") or "").lower().replace("0x", "")
        return "Intel " + ARC_NAMES.get(pid, "Arc GPU")

    def _link(self):
        """The link the card trained at: its own functions sit behind an internal x1 switch, so the first port up the path wider
        than x1; the max is what card AND slot allow (the root port caps it)."""
        gen = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}
        d, chain = self.dev, []
        while d and os.path.exists(f"{d}/current_link_speed"):
            chain.append(d)
            d = os.path.dirname(d)
        for p in chain:
            try:
                w = int(self._rd(f"{p}/current_link_width") or 0)
            except ValueError:
                w = 0
            if w > 1:
                g = lambda q, k: gen.get((self._rd(f"{q}/{k}_link_speed") or "").split(" ")[0])
                card, slot = g(p, "max"), g(chain[-1], "max")
                return g(p, "current"), min(x for x in (card, slot) if x) if (card or slot) else None, w
        return None, None, None

    def _busy(self):
        """#5988 (PR #5994): the load of the DRM clients on this card that this user can read in <proc>/<pid>/fdinfo, as a
        percentage between two reads. xe: render + compute cycles (per engine capacity) over the total cycles; i915: render +
        compute busy nanoseconds over the wall time. Only the card's own driver's clients count (one unit per reading). A client
        counts when it has an earlier reading and both of its counters moved forward; when no client does (all new, a reset, none),
        the load is unknown (None), never 0 % (GUI-1116's rules for #5994, 0f6994f52). A client open in several descriptors of
        one process counts once; an engine class with capacity 0 is left out."""
        import glob
        now, wall, mem, drivers = {}, time.monotonic_ns(), {}, {}
        for f in glob.glob(f"{self._proc}/[0-9]*/fdinfo/*"):
            try:
                with open(f, encoding="ascii", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if f"drm-pdev:\t{self.pci}" not in text:
                continue
            kv = {}
            for line in text.splitlines():
                k, _, v = line.partition(":")
                kv.setdefault(k, v.strip())
            cid, drv = kv.get("drm-client-id"), kv.get("drm-driver")
            try:
                if drv == "xe":
                    busy = 0.0
                    for e in ("rcs", "ccs"):
                        cap = int(kv.get(f"drm-engine-capacity-{e}") or 1)
                        if cap > 0:
                            busy += int(kv.get(f"drm-cycles-{e}", "0")) / cap
                    total = int(kv.get("drm-total-cycles-ccs") or kv.get("drm-total-cycles-rcs") or 0)
                elif drv == "i915":
                    busy = sum(int((kv.get(f"drm-engine-{e}") or "0 ns").split()[0]) for e in ("render", "compute"))
                    total = wall
                else:
                    continue
            except (ValueError, IndexError):
                continue
            if not cid:
                continue
            # one client per (process, client id), however many descriptors hold it: the process is the folder above fdinfo, read
            # with os.path (glob joins with the platform's separator, so a split on "/fdinfo/" kept the descriptor on Windows)
            key = (os.path.basename(os.path.dirname(os.path.dirname(f))), cid)
            drivers[key] = drv
            if total:
                now[key] = (busy, total)
            # the client's memory on this card (i915: drm-resident-local0, xe: drm-resident-vram0), "N KiB"; an integrated GPU has
            # no vram region, its clients' memory is in gtt and system (one region per buffer at a time, so the two add up)
            for k, v in kv.items():
                if _DRM_RESIDENT_MEM_RE.fullmatch(k) or (self.integrated and k in ("drm-resident-gtt", "drm-resident-system")):
                    parts = v.split()
                    if parts and parts[0].isdigit():
                        unit = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30}.get(parts[1] if len(parts) > 1 else "", 1)
                        mem[key + (k,)] = int(parts[0]) * unit
        # one driver per card; a reader without its card (a test) takes xe's clients when there are any
        want = self.driver or ("xe" if "xe" in drivers.values() else "i915")
        now = {c: v for c, v in now.items() if drivers.get(c) == want}
        mem = {c: v for c, v in mem.items() if drivers.get(c[:2]) == want}
        self._fd_mem = sum(mem.values()) if mem else None
        prev, self._busy_prev = self._busy_prev, now
        moved = [c for c in now if c in prev and now[c][1] > prev[c][1] and now[c][0] >= prev[c][0]]
        if not moved:
            return None
        used = sum(now[c][0] - prev[c][0] for c in moved)
        return max(0.0, min(100.0, 100.0 * used / max(now[c][1] - prev[c][1] for c in moved)))

    def read(self):
        out = {"util": None, "mem_used": None, "mem_total": None, "temp": None, "power": None, "power_limit": None}
        st = self._stat()
        if st:
            out["util"] = st.get("busy_pct")
            if st.get("vram_used_mb") is not None:
                out["mem_used"] = st["vram_used_mb"] * 2**20
                out["mem_total"] = st.get("vram_total_mb", 0) * 2**20 or None
            out["temp"] = st.get("temp_pkg")
            out["power"] = st.get("power_w")
            out["power_limit"] = st.get("power_cap_w")
        busy = self._busy()                     # read every time, so the next read has a span to compare
        if out["util"] is None:
            out["util"] = busy
        if out["mem_used"] is None:
            used, total = self.zes.read() if self.zes is not None else (None, None)
            if self.driver == "i915":
                # sysman on i915 (Arc A-series) reports the card's size but no use: free == size, so "used 0" while an engine holds
                # gigabytes (measured on an A750, p1006 11-16). The engine's own DRM clients' resident memory is the reading there.
                used = self._fd_mem
            if self.integrated:
                # #6448: sysman answers MemAvailable as the size and MemFree as free here, both moving with every program on
                # the computer. The size is the RAM; the use is what the GPU clients this user can see hold of it (fdinfo), which
                # on a laptop includes the desktop's own.
                used, total = self._fd_mem, (self._meminfo()["MemTotal"] or total)
            out["mem_used"], out["mem_total"] = used, total
        if self.hwmon:
            if out["temp"] is None:
                files = os.listdir(self.hwmon)
                # temp*_label only: an xe card labels its energy counter "pkg" as well (energy2_label, microjoules; #6243)
                src = next((lab[:-6] for lab in files if lab.startswith("temp") and lab.endswith("_label") and self._rd(f"{self.hwmon}/{lab}") == "pkg"), None)
                v = self._rd(f"{self.hwmon}/{src or 'temp1'}_input")
                out["temp"] = int(v) / 1000 if v and v.lstrip("-").isdigit() else None
            if out["power"] is None:
                e, t = self._rd(f"{self.hwmon}/energy1_input"), time.time()
                if e and e.isdigit():
                    if self._e and t > self._e[0] and int(e) >= self._e[1]:
                        out["power"] = (int(e) - self._e[1]) / 1e6 / (t - self._e[0])
                    self._e = (t, int(e))
            if out["power_limit"] is None:
                for cap in ("power1_cap", "power1_max"):   # xe / i915
                    v = self._rd(f"{self.hwmon}/{cap}")
                    if v and v.isdigit() and int(v) > 0:
                        out["power_limit"] = int(v) / 1e6
                        break
        out["pcie_gen"], out["pcie_gen_max"], out["pcie_width"] = self._link()
        out["pcie_rx_mb"] = out["pcie_tx_mb"] = None    # sysfs has no PCIe traffic counters; sysman has them when the host allows
        st = self.zes.pci_stats() if self.zes is not None else None
        prev, self._pci = self._pci, st
        if st and prev and st[2] > prev[2] and st[0] >= prev[0] and st[1] >= prev[1]:
            dt = (st[2] - prev[2]) / 1e6
            out["pcie_rx_mb"] = (st[0] - prev[0]) / dt / 2**20
            out["pcie_tx_mb"] = (st[1] - prev[1]) / dt / 2**20
        return out


