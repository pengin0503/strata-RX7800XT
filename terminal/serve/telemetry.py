"""serve/telemetry.py - hardware readings for the web app's Monitor tab (idea from PR #22 by code-martin).

A background thread samples once a second and keeps the last 60 readings of each series for the sparklines:
- GPU: NVIDIA's own NVML library (nvml.dll / libnvidia-ml.so.1, installed with every driver) through ctypes, so no
  pip package is needed: load, VRAM, temperature, power, PCIe link and throughput.  With the AMD backend (#301): the
  amdgpu driver's Linux sysfs files - load, VRAM, temperature and power; on Windows, for the Monitor, the driver's AMD Display
  Library (ADL2 PMLog, #4884).  On macOS (Metal backend): IOKit's
  IOAccelerator registry - load and VRAM; temperature and power from the HID sensors and IOReport's energy counter
  without root (AppleSensors, as Stats reads them; opt-in, only for the Monitor), and an Apple Silicon GPU sits on the die, so there is no PCIe link.
- CPU, RAM, disk: `psutil` when it is installed (setup installs it); without it the CPU and RAM readings fall back to
  the OS (Windows GlobalMemoryStatusEx / GetSystemTimes, Linux /proc) and the disk rate is absent.
Anything that cannot be read is None; nothing here can stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import math
import os
from strata_control import sysinfo
import re
import subprocess
import sys
import threading
import time

HISTORY = 60
# A GP100 (Pascal) reports PCIe traffic of just under 200 GiB/s now and then, even idle: 2^22 KB in NVML's 20 ms window,
# which reads like the counter stepping back and wrapping.  No link carries it (PCIe 6.0 x16 is under 120 GiB/s).
PCIE_KB_S_MAX = 150 << 20
_INV_MIB = 1.0 / (1024 * 1024)
_NVML_TEMP_GPU = ctypes.c_uint(0)
_NVML_PCIE_TX = ctypes.c_uint(0)
_NVML_PCIE_RX = ctypes.c_uint(1)


# ------------------------------------------------------------------------------------------------ NVML
class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = self.dev = None
        self._fns = {}
        self._fns_lib = None
        names = ["nvml.dll", os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                          "NVIDIA Corporation", "NVSMI", "nvml.dll")] if os.name == "nt" \
            else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        for n in names:
            try:
                self.lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if self.lib is None:
            return
        try:
            init = getattr(self.lib, "nvmlInit_v2", None) or self.lib.nvmlInit
            if init() != 0:
                self.lib = None
                return
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                try:
                    self.lib.nvmlShutdown()
                except (AttributeError, OSError):
                    pass
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    def ok(self):
        return self.lib is not None and self.dev is not None

    def close(self):
        lib, self.lib, self.dev = self.lib, None, None
        if lib is not None:
            try:
                lib.nvmlShutdown()
            except (AttributeError, OSError):
                pass

    def _fn(self, name):
        lib = self.lib
        if lib is None:
            return None
        if getattr(self, "_fns_lib", None) is not lib:
            self._fns = {}
            self._fns_lib = lib
        func = self._fns.get(name)
        if func is None and name not in self._fns:
            func = getattr(lib, name, None)
            self._fns[name] = func
        return func

    def _uint(self, fn, *args):
        func = self._fn(fn)
        if func is None:
            return None
        v = ctypes.c_uint()
        try:
            return v.value if func(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode("utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def read(self):
        out = {}
        u = self.Util()
        fn_util = self._fn("nvmlDeviceGetUtilizationRates")
        if fn_util is not None:
            try:
                if fn_util(self.dev, ctypes.byref(u)) == 0:
                    out["util"] = u.gpu
            except (AttributeError, OSError):
                pass
        m = self.Mem()
        fn_mem = self._fn("nvmlDeviceGetMemoryInfo")
        if fn_mem is not None:
            try:
                if fn_mem(self.dev, ctypes.byref(m)) == 0:
                    out["mem_used"], out["mem_total"] = m.used, m.total
            except (AttributeError, OSError):
                pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", _NVML_TEMP_GPU)          # NVML_TEMPERATURE_GPU
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle (power saving)
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        # the widest the card itself can go: read beside the negotiated width, so a card capped to x8 in a x16
        # slot, or trained down to x4 by the board, is visible as the gap instead of looking like an x8 card by choice
        out["pcie_width_max"] = self._uint("nvmlDeviceGetMaxPcieLinkWidth")
        out["pcie_rx_mb"] = self._pcie_mb(_NVML_PCIE_RX)                                 # NVML_PCIE_UTIL_RX_BYTES
        out["pcie_tx_mb"] = self._pcie_mb(_NVML_PCIE_TX)
        return out

    def _pcie_mb(self, counter):
        c_counter = counter if isinstance(counter, ctypes.c_uint) else ctypes.c_uint(counter)
        kb = self._uint("nvmlDeviceGetPcieThroughput", c_counter)                        # KB/s
        if kb is not None and kb > PCIE_KB_S_MAX:                                        # wrapped: the next read is good
            kb = self._uint("nvmlDeviceGetPcieThroughput", c_counter)
        return kb / 1024.0 if kb is not None and kb <= PCIE_KB_S_MAX else None


# ------------------------------------------------------------------------------------------------ AMD (Linux sysfs)
SYSFS = "/sys"
_PCIE_SPEED_TO_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
_NORM_CARD_RE = re.compile(r"[^a-z0-9]")
_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_VENDOR_KEYS = {"amd": ("advanced micro devices", "amd", "radeon"), "nvidia": ("nvidia",), "intel": ("intel",)}
_AMD_BACKENDS = frozenset(("amd", "hip", "rocm"))
_SUM_GPU_KEYS = ("mem_used", "mem_total", "power", "power_limit", "pcie_rx_mb", "pcie_tx_mb")
_AGG_GPU_KEYS = _SUM_GPU_KEYS + ("util", "temp")
_GPU_KEY_MAP = {
    k: "gpu_" + k for k in (
        "util", "mem_used", "mem_total", "temp", "power", "power_limit",
        "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max",
        "pcie_rx_mb", "pcie_tx_mb", "pcie_own_gen", "pcie_path",
    )
}
_HIST_KEYS = ("gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power", "gpu_pcie_rx_mb", "cpu", "ram_used",
              "disk_read_mb", "tok_s", "prefill_tok_s_mean")
_isfinite = math.isfinite


def amd_device_dir(index, sysfs=None):
    """The amdgpu sysfs folder (/sys/class/drm/renderD<N>/device) of the AMD GPU that HIP numbers `index`: the KFD
    topology's GPU nodes in order, the CPU nodes skipped, linked to their render node by drm_render_minor - the
    numbering setup's amd_gpus() and HIP_VISIBLE_DEVICES use.  Falls back to /sys/class/drm/card*/device when KFD
    topology is unavailable (e.g. containers).  None when there is no such card (or no amdgpu)."""
    root = sysfs or SYSFS
    base = os.path.join(root, "class", "kfd", "kfd", "topology", "nodes")
    gpus = []
    try:
        nodes = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        nodes = []
    for n in nodes:
        try:
            with open(os.path.join(base, n, "properties"), encoding="utf-8", errors="replace") as f:
                props = dict(line.strip().partition(" ")[::2] for line in f if line.strip())
            if int(props.get("gfx_target_version") or 0) == 0 or int(props.get("simd_count") or 0) == 0:
                continue
            gpus.append(props)
        except (OSError, ValueError):
            continue
    if gpus:
        if not 0 <= index < len(gpus) or not gpus[index].get("drm_render_minor"):
            return None
        dev = os.path.join(root, "class", "drm", "renderD" + gpus[index]["drm_render_minor"].strip(), "device")
        return dev if os.path.isdir(dev) else None
    drm = os.path.join(root, "class", "drm")
    try:
        entries = sorted(
            (e for e in os.listdir(drm) if e.startswith("card") and e[4:].isdigit()),
            key=lambda e: int(e[4:]),
        )
    except OSError:
        return None
    drm_devs = []
    for entry in entries:
        dev = os.path.join(drm, entry, "device")
        try:
            with open(os.path.join(dev, "vendor"), encoding="utf-8", errors="replace") as f:
                vendor = f.read().strip().lower()
        except OSError:
            continue
        if vendor == "0x1002" and os.path.isfile(os.path.join(dev, "mem_info_vram_total")):
            drm_devs.append(dev)
    return drm_devs[index] if 0 <= index < len(drm_devs) else None


class _Amd:
    """#301: an AMD card's readings from the amdgpu driver's sysfs files (Linux; no ROCm library needed), with _Nvml's
    interface: load (gpu_busy_percent), VRAM (mem_info_vram_used / _total), and from its hwmon folder the temperature
    (temp1_input, the edge sensor, m°C), power (power1_average or power1_input, µW) and its cap (power1_cap)."""

    def __init__(self, index=0, sysfs=None):
        self.dev = amd_device_dir(index, sysfs)
        self.hwmon = None
        self._cached_hops_dev = None
        self._cached_hops = None
        self._cached_hop_paths = None
        self._cached_paths_key = None
        self._cached_paths = None
        if self.dev:
            try:
                hw = sorted(os.listdir(os.path.join(self.dev, "hwmon")))
                self.hwmon = os.path.join(self.dev, "hwmon", hw[0]) if hw else None
            except OSError:
                pass

    def ok(self):
        return self.dev is not None

    @staticmethod
    def _int(path):
        try:
            with open(path, "rb") as f:
                return int(f.read().strip())
        except (OSError, ValueError, TypeError):
            return None

    def name(self):
        try:
            with open(os.path.join(self.dev, "product_name"), encoding="utf-8", errors="replace") as f:
                return f.read().strip() or "AMD Radeon"
        except (OSError, TypeError):
            return "AMD Radeon"

    @staticmethod
    def _gen(text):
        """The PCIe generation of a link-speed file's contents ("16.0 GT/s PCIe" -> 4), or None."""
        try:
            token = text.split(None, 1)[0] if isinstance(text, (bytes, bytearray, str)) else str(text).split(None, 1)[0]
            return _PCIE_SPEED_TO_GEN[float(token)]
        except (ValueError, TypeError, IndexError, KeyError):
            return None

    @staticmethod
    def _bdf(s):
        """True for a sysfs pci device name ("0000:03:00.0"); nothing is imported for it."""
        return len(s) == 12 and _BDF_RE.match(s) is not None

    @staticmethod
    def _read(d, name):
        try:
            with open(os.path.join(d, name), encoding="utf-8", errors="replace") as f:
                return f.read().strip()
        except (OSError, TypeError):
            return None

    def _hops(self):
        """The PCIe devices between the root port and this card, the card last: the sysfs path names every
        hop (a card behind a bridge chain has more than one; a directly attached card has one)."""
        if self._cached_hops is not None and self._cached_hops_dev == self.dev:
            return self._cached_hops
        out, prefix = [], []
        for part in os.path.realpath(self.dev or "").split("/"):
            prefix.append(part)
            if self._bdf(part):
                out.append("/".join(prefix))
        self._cached_hops_dev = self.dev
        self._cached_hops = out
        self._cached_hop_paths = tuple(
            (os.path.join(d, "max_link_speed"), os.path.join(d, "max_link_width")) for d in out
        )
        return out

    def _sysfs_paths(self):
        key = (self.dev, self.hwmon)
        if self._cached_paths is not None and self._cached_paths_key == key:
            return self._cached_paths
        own = self.dev or ""
        hw = self.hwmon
        paths = (
            os.path.join(own, "gpu_busy_percent"),
            os.path.join(own, "mem_info_vram_used"),
            os.path.join(own, "mem_info_vram_total"),
            os.path.join(own, "current_link_speed"),
            os.path.join(own, "current_link_width"),
            os.path.join(own, "max_link_width") if own else None,
            (
                os.path.join(hw, "temp1_input"),
                os.path.join(hw, "temp2_input"),
                os.path.join(hw, "power1_average"),
                os.path.join(hw, "power1_input"),
                os.path.join(hw, "power1_cap"),
            ) if hw else None,
        )
        self._cached_paths_key = key
        self._cached_paths = paths
        return paths

    def link(self):
        """The PCIe link the card actually gets: the **narrowest/slowest hop** between the root port and the card,
        from each hop's `max_link_speed` / `max_link_width` (the capability, so a power-saving downgrade or a Gen3
        slot cannot make it read low).  A card that is Gen4 on its own hop but sits behind a Gen3 root port really
        runs at Gen3, and that is the number a PCIe bandwidth budget needs.
        `pcie_own_gen` and `pcie_width_max` keep the card's own capability aside: the gap between the two numbers is
        what a user has to see (a x16 card that only reaches x8).

        The bottleneck is only claimed when **every** hop of the path could be read; `pcie_path` reports how many
        of them were ("4/4").  A kernel or a container that hides part of /sys/devices would otherwise drop the
        unreadable hops in silence and report the card's own Gen4 hop as the whole path - i.e. be optimistic
        exactly where it matters.  When the walk is incomplete the reading falls back to the card's own negotiated
        link and pcie_path says so."""
        hops = self._hops()
        # A refreshed topology provider can give a different hop list.
        # Never pair one generation's path identity with another's files.
        hop_paths = self._cached_hop_paths if hops is self._cached_hops else None
        if hop_paths is None:
            hop_paths = tuple((os.path.join(d, "max_link_speed"), os.path.join(d, "max_link_width")) for d in hops)
        gens, widths, read = [], [], 0
        for speed_p, width_p in hop_paths:
            try:
                with open(speed_p, "rb") as f:
                    g = self._gen(f.read())
            except (OSError, TypeError):
                g = None
            w = self._int(width_p)
            if g is not None and w is not None and w > 0:
                read += 1
                gens.append(g)
                widths.append(w)
        _, _, _, cur_speed_p, cur_width_p, max_width_p, _ = self._sysfs_paths()
        try:
            with open(cur_speed_p, "rb") as f:
                own_gen = self._gen(f.read())
        except (OSError, TypeError):
            own_gen = None
        whole = bool(hops) and read == len(hops)
        gen = min(gens) if (whole and gens) else own_gen
        own_width = self._int(cur_width_p)
        own_width = own_width if own_width is not None and own_width > 0 else None
        # The upstream path may be x16-capable but the actual OCuLink slot
        # can train at x4. A bandwidth estimate must respect both limits.
        width = min(widths) if whole and widths else own_width
        if own_width is not None and width is not None:
            width = min(width, own_width)
        # `pcie_width_max` is the card's own cap (its own hop, kept last by `_hops()`), where `pcie_width` above is
        # the narrowest hop of the whole path: a card that runs at x8 behind a x8 bridge, or in a slot the board
        # trained down, reads as the gap instead of looking like an x8 card by choice.  Same split as `pcie_own_gen`.
        cap = self._int(max_width_p) if max_width_p else None
        if cap is None and hop_paths:
            cap = self._int(hop_paths[-1][1])
        return {"pcie_gen": gen, "pcie_gen_max": gen, "pcie_own_gen": own_gen, "pcie_width": width,
                "pcie_width_max": cap, "pcie_path": "%d/%d" % (read, len(hops))}


    def read(self):
        busy_p, used_p, total_p, _, _, _, hw_paths = self._sysfs_paths()
        out = {"util": self._int(busy_p),
               "mem_used": self._int(used_p),
               "mem_total": self._int(total_p)}
        if hw_paths is not None:
            t1_p, t2_p, pavg_p, pin_p, pcap_p = hw_paths
            t = self._int(t1_p)
            if t is None:
                t = self._int(t2_p)
            out["temp"] = t / 1000.0 if t is not None else None
            p = self._int(pavg_p)
            if p is None:
                p = self._int(pin_p)
            out["power"] = p / 1e6 if p is not None else None
            cap = self._int(pcap_p)
            out["power_limit"] = cap / 1e6 if cap is not None else None
        out.update(self.link())
        return out




from serve.telemetry_amd_win import (  # noqa: E402, F401
    _Adl,
    _AdlSensor,
    _AmdWin,
    _adl_cards,
    _adl_link,
    _pick_card,
)
from serve.telemetry_apple import (  # noqa: E402, F401
    AppleSensors,
    SMC_GPU_KEYS,
    SMC_GPU_TIER_KEYS,
    _AppleNative,
    _Metal,
    _SMCKeyData,
    metal_working_set,
    smc_gpu_keys,
)
from serve.telemetry_intel import (  # noqa: E402, F401
    ARC_NAMES,
    _Intel,
    _Zes,
    _ZesMemState,
    _ZesPciAddress,
    _ZesPciProps,
    _ZesPciSpeed,
    _ZesPciStats,
)

_DM_LINK = None        # {DEV code: (current speed, current width, max speed, max width)} from Device Manager, once read
_DM_LINK_RETRY = 0.0   # a failed query is retried after this monotonic time, not on every 1-second sample
_DM_LINK_STARTED = False
_DM_LINK_LOCK = threading.Lock()


def _dm_link_map():
    """Every present display device's PCIe link from Device Manager's Plug-and-Play records, keyed by its DEV_xxxx code.  The
    first call starts the (seconds-long) query in a background thread and returns {}; a failed query is retried at most every
    60 s; {} off Windows or when unavailable."""
    global _DM_LINK, _DM_LINK_STARTED
    if _DM_LINK is not None:
        return _DM_LINK
    if os.name != "nt":
        _DM_LINK = {}
        return _DM_LINK
    if time.monotonic() >= _DM_LINK_RETRY:
        with _DM_LINK_LOCK:
            if _DM_LINK is None and not _DM_LINK_STARTED:
                _DM_LINK_STARTED = True
                threading.Thread(target=_dm_link_query, daemon=True, name="dm-link").start()
    return _DM_LINK if _DM_LINK is not None else {}


def _dm_link_query():
    """The Device Manager query behind _dm_link_map, in its own thread, with no console window (CREATE_NO_WINDOW)."""
    global _DM_LINK, _DM_LINK_RETRY, _DM_LINK_STARTED
    ps = ("Get-PnpDevice -Class Display -ErrorAction SilentlyContinue | Where-Object { $_.Status -ne 'Not Connected' } | "
          "ForEach-Object { $id = $_.InstanceId; if ($id -match 'DEV_([0-9A-Fa-f]{4})') { $dev = $matches[1] } else { return }; "
          "$v = foreach ($k in 'CurrentLinkSpeed','CurrentLinkWidth','MaxLinkSpeed','MaxLinkWidth') { "
          "(Get-PnpDeviceProperty -InstanceId $id -KeyName ('DEVPKEY_PciDevice_' + $k) -ErrorAction SilentlyContinue).Data }; "
          "Write-Output ('DEV_' + $dev + ' ' + ($v -join ' ')) }")
    try:
        done = subprocess.run(["powershell", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=20, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        _DM_LINK_RETRY = time.monotonic() + 60
        _DM_LINK_STARTED = False
        return
    m = {}
    for line in (done.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0].startswith("DEV_"):
            try:
                m[parts[0][4:].upper()] = tuple(int(x) for x in parts[1:])
            except ValueError:
                continue
    if not m and done.returncode != 0:
        _DM_LINK_RETRY = time.monotonic() + 60
        _DM_LINK_STARTED = False
        return
    _DM_LINK = m



def apple_sensors():
    """AppleSensors on macOS when STRATA_MACOS_SENSORS=1, else None: the sensors are private API, so they are opt-in and
    a Mac's Monitor is what it was without the variable."""
    if sys.platform != "darwin" or os.environ.get("STRATA_MACOS_SENSORS") != "1":
        return None
    return AppleSensors()



def gpu_reader(index=0, amd=False):
    """The card's readings: NVML (NVIDIA), the amdgpu sysfs files with the AMD backend (#301), or IOKit's
    IOAccelerator registry on macOS (Metal backend).  `amd` comes first: no Mac runs the HIP backend, and the
    tests' AMD trees are read on a Mac too.  On Linux without NVML, an Intel Arc card's sysfs readings (#5353)."""
    if amd:
        return _Amd(index)
    if sys.platform == "darwin":
        return _Metal(index)
    nv = _Nvml(index)
    if not nv.ok() and sys.platform.startswith("linux"):
        intel = _Intel(index)
        if intel.ok():
            return intel
    return nv


def monitor_reader(index=0, amd=False):
    """The Monitor's reader (Telemetry): gpu_reader's, except that with the AMD backend on Windows, where the amdgpu sysfs reader
    has nothing to read, the driver's ADL2 (#4884), and on a Mac the Apple Silicon temperature and power when STRATA_MACOS_SENSORS=1
    (AppleSensors: private calls, so only here, never in the server's VRAM checks or the drafter's sizing).  Every other caller keeps
    gpu_reader, so their decisions are unchanged."""
    g = gpu_reader(index, amd)
    if sys.platform == "darwin" and not amd and hasattr(g, "attach_sensors"):
        sensors = apple_sensors()                    # None unless STRATA_MACOS_SENSORS=1
        if sensors is not None:
            g.attach_sensors(sensors)
    if amd and os.name == "nt" and not g.ok():
        return _AmdWin(index)
    return g


_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def windows_display_adapters(vendor=None) -> list:
    """#1587: the display adapters Windows has drivers for, from the registry's display class (no subprocess, no vendor
    library): [{"name", "provider", "driver", "vram_bytes"}] in the class's order.  `vendor`: "amd", "nvidia" or
    "intel" keeps that vendor's cards.  [] off Windows or when nothing can be read."""
    if os.name != "nt":
        return []
    out = []
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as k:
                        def val(name, k=k):
                            try:
                                return winreg.QueryValueEx(k, name)[0]
                            except OSError:
                                return None
                        name = val("DriverDesc")
                        if not isinstance(name, str) or not name.strip():
                            continue
                        mem = val("HardwareInformation.qwMemorySize")
                        if mem is None:
                            mem = val("HardwareInformation.MemorySize")
                        if isinstance(mem, (bytes, bytearray)):
                            mem = int.from_bytes(bytes(mem[:8]), "little") if mem else None
                        out.append({"name": name.strip(), "provider": str(val("ProviderName") or ""), "driver": val("DriverVersion"),
                                    "vram_bytes": mem if isinstance(mem, int) and mem > 0 else None})
                except OSError:
                    continue
    except OSError:
        return []
    if vendor:
        keys = _VENDOR_KEYS[vendor]
        out = [a for a in out if any(s in (a["provider"] + " " + a["name"]).lower() for s in keys)]
    return out


_DX_ADAPTERS = r"SOFTWARE\Microsoft\DirectX"   # the adapter list Windows and Task Manager use: Description, VendorId, AdapterLuid


def _norm_card(name) -> str:
    return _NORM_CARD_RE.sub("", str(name).lower())


def _dx_amd_absent() -> set:
    """Normalized Descriptions of AMD adapters the DirectX adapter list knows but reports as not plugged in now
    (AdapterLuid 0; the app's own host reads the same key).  The display class keeps the driver key of a card that
    was taken out (#3892): measured on a 7900 XTX PC, a removed RX 9070 XT's key sat between the iGPU and the card
    and took a Monitor row.  A name counts as absent only when DirectX lists it with no live twin, so a name the
    list does not know at all is never filtered."""
    if os.name != "nt":
        return set()
    live, gone = set(), set()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DX_ADAPTERS) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(root, sub) as k:
                        desc = str(winreg.QueryValueEx(k, "Description")[0] or "")
                        vid = int(winreg.QueryValueEx(k, "VendorId")[0])
                        luid = winreg.QueryValueEx(k, "AdapterLuid")[0]
                except (OSError, TypeError, ValueError):
                    continue
                if isinstance(luid, (bytes, bytearray)):        # REG_QWORD or REG_BINARY; a Luid of 0 means the card is not there
                    luid = int.from_bytes(bytes(luid[:8]), "little")
                if vid == 0x1002:
                    (live if luid else gone).add(_norm_card(desc))
    except OSError:
        return set()
    return gone - live


def windows_amd_cards(adapters=None) -> list:
    """The AMD cards HIP runs on, as windows_display_adapters lists them.  A Ryzen's integrated Radeon is listed too,
    and size cannot tell it apart: 512 MiB on a Ryzen 5 7600, but exactly 2 GiB on a board carrying a 7900 XTX
    (gfx1036, measured) and 43 GiB on a Strix Halo - so like _adl_cards the driver name decides, an integrated Radeon
    being the one called "... Graphics"; an APU alone keeps it.  Driver keys of cards no longer plugged in (#3892)
    are left out when the DirectX adapter list reports that exact name as absent."""
    cards = windows_display_adapters("amd") if adapters is None else adapters
    gone = _dx_amd_absent()
    if gone:
        cards = [c for c in cards if _norm_card(c["name"]) not in gone] or cards
    discrete = [c for c in cards if "graphics" not in c["name"].lower()]
    return discrete or cards


def free_vram_mib(index=0, amd=False):
    """Free VRAM of a card in MiB, or None when it cannot be read.  An integrated Intel GPU (#6448) has no VRAM of its own: its
    free memory is what the system can still give it (_Intel.shared_free), not the size less what the engine's own clients hold."""
    g = gpu_reader(index, amd)
    try:
        if not g.ok():
            return None
        if isinstance(g, _Intel) and g.integrated:
            free = g.shared_free()
            return int(free >> 20) if free is not None else None
        r = g.read()
        if r.get("mem_total") is None or r.get("mem_used") is None:
            return None
        return max(0, int(r["mem_total"] - r["mem_used"])) >> 20
    finally:
        if hasattr(g, "close"):
            g.close()


def detect_all_gpus(sysfs=None) -> list[dict]:
    """Discover both AMD ROCm (sysfs) and NVIDIA CUDA (NVML or nvidia-smi fallback) GPUs without crashing on missing tools."""
    found: list[dict] = []
    if sys.platform.startswith("linux"):
        for i in range(16):
            g = _Amd(i, sysfs=sysfs)
            if not g.ok():
                break
            r = g.read()
            found.append({
                "backend": "hip", "vendor": "amd", "index": i, "name": g.name(),
                "mem_used": r.get("mem_used"), "mem_total": r.get("mem_total"),
            })
    nv_found = False
    for i in range(16):
        g = _Nvml(i)
        if not g.ok():
            break
        nv_found = True
        try:
            r = g.read()
            found.append({
                "backend": "cuda", "vendor": "nvidia", "index": i, "name": g.name(),
                "mem_used": r.get("mem_used"), "mem_total": r.get("mem_total"),
            })
        finally:
            g.close()
    if not nv_found:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=5,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 4:
                        continue
                    try:
                        idx = int(parts[0])
                        total_f = float(parts[2])
                        used_f = float(parts[3])
                        if not (math.isfinite(total_f) and math.isfinite(used_f)):
                            continue
                        total_b = int(total_f) * (1024 * 1024)
                        used_b = int(used_f) * (1024 * 1024)
                    except (ValueError, OverflowError):
                        continue
                    found.append({
                        "backend": "cuda", "vendor": "nvidia", "index": idx, "name": parts[1] or "NVIDIA GPU",
                        "mem_used": max(0, used_b), "mem_total": max(0, total_b),
                    })
        except (OSError, subprocess.SubprocessError):
            pass
    return found


def aggregate_vram_mib(devices: list[dict] | None = None, sysfs=None) -> dict[str, int]:
    """Aggregate total, used, and free VRAM (MiB) across heterogeneous AMD + NVIDIA GPUs."""
    devs = detect_all_gpus(sysfs=sysfs) if devices is None else devices
    total_b = 0
    used_b = 0
    for d in devs:
        if not isinstance(d, dict):
            continue
        mt = d.get("mem_total")
        mu = d.get("mem_used")
        if isinstance(mt, (int, float)) and not isinstance(mt, bool) and math.isfinite(float(mt)) and mt > 0:
            total_b += int(mt)
        if isinstance(mu, (int, float)) and not isinstance(mu, bool) and math.isfinite(float(mu)) and mu > 0:
            used_b += int(mu)
    return {
        "total_mib": total_b >> 20,
        "used_mib": used_b >> 20,
        "free_mib": max(0, total_b - used_b) >> 20,
    }


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_topology(root: str = "/sys/devices/system"):
    """(sockets, NUMA nodes) of this computer: how many CPU packages it has and how many memory nodes (None where it cannot be read).
    Linux reads /sys, Windows asks GetLogicalProcessorInformationEx / GetNumaHighestNodeNumber, macOS asks sysctl (Apple silicon and every Mac
    sold so far: one package, no NUMA)."""
    try:
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            needed = ctypes.c_ulong(0)
            kernel32.GetLogicalProcessorInformationEx(3, None, ctypes.byref(needed))          # RelationProcessorPackage
            buf = ctypes.create_string_buffer(needed.value)
            sockets = None
            if needed.value and kernel32.GetLogicalProcessorInformationEx(3, buf, ctypes.byref(needed)):
                sockets, offset = 0, 0
                while offset + 8 <= needed.value:
                    relationship = int.from_bytes(buf.raw[offset:offset + 4], "little")
                    size = int.from_bytes(buf.raw[offset + 4:offset + 8], "little")
                    if size <= 0:
                        break
                    sockets += 1 if relationship == 3 else 0
                    offset += size
            high = ctypes.c_ulong(0)
            numa = high.value + 1 if kernel32.GetNumaHighestNodeNumber(ctypes.byref(high)) else None
            return (sockets or None), numa
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.packages"], capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=5).stdout.strip()
            return (int(out) if out.isdigit() else 1), None
        import glob
        packages = set()
        for f in glob.glob(os.path.join(root, "cpu", "cpu[0-9]*", "topology", "physical_package_id")):
            try:
                with open(f, encoding="utf-8") as fh:
                    packages.add(fh.read().strip())
            except OSError:
                continue
        nodes = len(glob.glob(os.path.join(root, "node", "node[0-9]*")))
        return (len(packages) or None), (nodes or None)
    except Exception:                                        # noqa: BLE001 - a missing figure is shown as missing, never guessed
        return None, None


def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("model name") and ":" in line:
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return sysinfo.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        if os.name == "nt":
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value           # kernel time includes idle
            return None
        try:
            with open("/proc/stat", encoding="utf-8", errors="replace") as fh:
                f = [int(x) for x in fh.readline().split()[1:]]
            if len(f) < 5:
                return None
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] <= prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    class _MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    @classmethod
    def ram(cls):
        if os.name == "nt":
            m = cls._MS()
            m.dwLength = ctypes.sizeof(cls._MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys - m.ullAvailPhys, m.ullTotalPhys
            return None, None
        try:
            total = avail = None
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total = int(line.split(None, 2)[1]) * 1024
                        if avail is not None:
                            break
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split(None, 2)[1]) * 1024
                        if total is not None:
                            break
            if total is None or avail is None:
                return None, None
            return total - avail, total
        except (OSError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
# usable bandwidth of one lane per PCIe generation, GB/s (after the line code): only the ORDER matters here
PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}


def pcie_bottleneck(reads) -> dict | None:
    """The card whose PCIe link carries the least: lane rate of its generation x its width, all five fields from that ONE card (#5801 #5981),
    never a link put together from two cards.  The generation is the one the link can reach (pcie_gen_max; the current one when that is
    not reported), since NVML reports a lower one while a card is idle; the width is the negotiated one.  A card whose generation or
    width is unknown never wins.  None when no card reports both.  One card: that card."""
    best = None
    for index, r in reads:
        gen = r.get("pcie_gen_max")
        if gen is None:
            gen = r.get("pcie_gen")
        width = r.get("pcie_width")
        if gen not in PCIE_LANE_GBS or isinstance(width, bool) or not isinstance(width, (int, float)) or not _isfinite(width) or width <= 0:
            continue
        rate = PCIE_LANE_GBS[gen] * width
        if best is None or rate < best[0]:
            best = (rate, index, r)
    if best is None:
        return None
    _, index, r = best
    return {"card": index, "gen": r.get("pcie_gen"), "gen_max": r.get("pcie_gen_max"), "width": r.get("pcie_width"),
            "width_max": r.get("pcie_width_max")}


class Telemetry:
    ACTIVE_INTERVAL_S = 1.0
    IDLE_AFTER_S = 15.0
    IDLE_INTERVAL_S = 10.0
    def __init__(self, extra=None, gpu_index=0, gpu_indices=None, amd=False):
        """`extra()` -> dict of more series to record each second (the server's tok/s).  `gpu_index`: the card the
        engine runs on, numbered as nvidia-smi and NVML number them (by PCI bus); `gpu_indices`: all of them when
        the model is split across several (issue #112) - the gpu_* readings are then their total (memory, power,
        PCIe traffic), mean (load) or hottest (temperature), the PCIe link fields stay card 0's, gpu_pcie_bottleneck names the
        card with the slowest link (pcie_bottleneck), and "gpus" has each card's own, its link and its power limit included.  `amd`: the
        AMD backend's cards, numbered as HIP numbers them, read from sysfs (#301)."""
        self.extra = extra
        self.lock = threading.Lock()
        self.now: dict = {}
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=HISTORY))
        idx = list(gpu_indices) if gpu_indices else [gpu_index]
        readers = []
        for entry in idx:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
                entry_amd = entry[0].lower() in _AMD_BACKENDS
                readers.append((entry[1], monitor_reader(entry[1], entry_amd)))
            elif isinstance(entry, dict) and "index" in entry:
                entry_amd = str(entry.get("backend") or entry.get("vendor") or "").lower() in _AMD_BACKENDS
                readers.append((entry["index"], monitor_reader(entry["index"], entry_amd)))
            else:
                readers.append((entry, monitor_reader(entry, amd)))
        self.gpus = readers
        self.gpus = [(i, g) for i, g in self.gpus if g.ok()] or self.gpus[:1]
        self.gpu = self.gpus[0][1]
        self._gpu_names = [g.name() if g.ok() else None for _, g in self.gpus]
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        gpu_name = " + ".join(n or "?" for n in self._gpu_names) if self.gpu.ok() else None
        win_amd = None
        if gpu_name is None and amd and os.name == "nt":
            # #1587: no readings for an AMD card on Windows yet, but its name (and VRAM size) are in the registry, so the
            # dashboard and strata_bench do not call the run "CPU only".  The class order is taken as HIP's order.
            cards = windows_amd_cards()
            amd_idxs = [i for i, _ in readers if isinstance(i, int) and not isinstance(i, bool)]
            win_amd = [cards[i] for i in amd_idxs if 0 <= i < len(cards)] or cards[:1]
            gpu_name = " + ".join(c["name"] for c in win_amd) if win_amd else None
        # the macOS reader knows the device's working set (the VRAM budget of the unified memory); None elsewhere
        vram_total = None
        if win_amd is None and isinstance(self.gpu, _Metal) and self.gpu.ok():
            ws = metal_working_set()
            vram_total = ws >> 20 if ws else None
        self.static = {
            "gpu_name": gpu_name,
            "gpu_vram_total_mib": (sum(c["vram_bytes"] for c in win_amd) >> 20
                                   if win_amd and all(c["vram_bytes"] for c in win_amd) else vram_total),
            "gpu_count": len(self.gpus),
            # #1380: the AMD readings are the amdgpu driver's Linux sysfs files; a Windows AMD card has none yet, and the
            # dashboard said "not readable (NVML)" or showed empty tiles with no word why
            "gpu_note": ("no GPU load or VRAM readings for AMD cards on Windows yet (Linux reads them from the amdgpu "
                         "driver); the engine's own VRAM figures are in its log" if amd and not self.gpu.ok()
                         else getattr(self.gpu, "note", None)),
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "sockets": (topo := _cpu_topology())[0],
            "numa_nodes": topo[1],
            "psutil": self.ps is not None,
        }
        self._disk_prev = None
        self._stop = threading.Event()
        self._wake = threading.Condition()
        self._last_read = time.monotonic()
        self._idle_wait = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _disk(self):
        if not self.ps:
            return None, None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None, None
        if c is None:   # psutil found no disk (a gVisor container, Windows with its disk counters off)
            return None, None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes, c.write_bytes)
        if prev is None or t <= prev[0]:
            return None, None
        inv_dt_mib = _INV_MIB / (t - prev[0])
        return max(0, c.read_bytes - prev[1]) * inv_dt_mib, max(0, c.write_bytes - prev[2]) * inv_dt_mib

    @staticmethod
    def _reader_vendor_backend(reader):
        if isinstance(reader, _Amd):
            return "amd", "hip"
        if isinstance(reader, _Nvml):
            return "nvidia", "cuda"
        if isinstance(reader, _Metal):
            return "apple", "metal"
        return None, None

    def sample(self):
        s = {}
        if self.gpu.ok():
            reads = [(i, g.read()) for i, g in self.gpus]
            if len(reads) > 1:
                g = dict(reads[0][1])
                buckets = {k: [] for k in _AGG_GPU_KEYS}
                for _, r in reads:
                    for k, bucket in buckets.items():
                        val = r.get(k)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and _isfinite(val):
                            bucket.append(val)
                for k in _SUM_GPU_KEYS:
                    v = buckets[k]
                    g[k] = sum(v) if v else None
                u = buckets["util"]
                g["util"] = sum(u) / len(u) if u else None
                t = buckets["temp"]
                g["temp"] = max(t) if t else None
                # A link is not additive.  The top-level gpu_pcie_* fields stay card 0's reading (their meaning since #112); the card whose
                # link is the slowest is named apart in gpu_pcie_bottleneck below, and each card's own link is in "gpus".
                names = getattr(self, "_gpu_names", None)
                if names is None or len(names) != len(self.gpus):
                    names = [reader.name() for _, reader in self.gpus]
                    self._gpu_names = names
                gpu_list = []
                for (i, r), (_, reader), gname in zip(reads, self.gpus, names):
                    vendor, backend = self._reader_vendor_backend(reader)
                    gpu_list.append({
                        "index": i, "name": gname, "vendor": vendor, "backend": backend,
                        "util": r.get("util"), "mem_used": r.get("mem_used"),
                        "mem_total": r.get("mem_total"), "temp": r.get("temp"), "power": r.get("power"),
                        "power_limit": r.get("power_limit"),
                        "pcie_gen": r.get("pcie_gen"), "pcie_gen_max": r.get("pcie_gen_max"),
                        "pcie_width": r.get("pcie_width"), "pcie_width_max": r.get("pcie_width_max"),
                        "pcie_rx_mb": r.get("pcie_rx_mb"), "pcie_tx_mb": r.get("pcie_tx_mb"),
                        "pcie_own_gen": r.get("pcie_own_gen"), "pcie_path": r.get("pcie_path"),
                    })
                s["gpus"] = gpu_list
            else:
                g = reads[0][1]
            key_map = _GPU_KEY_MAP
            for k, v in g.items():
                s[key_map.get(k) or ("gpu_" + k)] = v
            s["gpu_pcie_bottleneck"] = pcie_bottleneck(reads)
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"], s["disk_write_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                pass
        return s

    def close(self):
        """Ends the sampler thread (a server that stops, a test's service): it used to run for the life of the process."""
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        for _, g in self.gpus:
            if hasattr(g, "close"):
                g.close()

    def _wait_next(self) -> None:
        with self._wake:
            if self._stop.is_set():
                return
            idle = (time.monotonic() - self._last_read) > self.IDLE_AFTER_S
            self._idle_wait = idle
            try:
                self._wake.wait(self.IDLE_INTERVAL_S if idle else self.ACTIVE_INTERVAL_S)
            finally:
                self._idle_wait = False

    def _loop(self):
        """One sample a second while monitored, backing off to 10 s when idle (>15 s without a reader).

        A failing sample must not end the thread: on a machine where the GPU/psutil source is not readable
        (a CI runner, a container without NVML) the first exception used to kill the sampler outright, so
        `GET /metrics` silently stopped updating and `test_responses.NoLeakedSampler` saw "the server did
        not start its hardware sampler" - the thread had started and died between two readings.
        """
        complained = False
        hist_pairs = None
        while not self._stop.is_set():
            try:
                s = self.sample()
            except Exception as e:                    # noqa: BLE001 - a monitor must outlive its source
                if not complained:                    # once, not once a second
                    print(f"[strata] metrics: a sample failed ({e}); the sampler keeps trying", flush=True)
                    complained = True
                self._wait_next()
                continue
            with self.lock:
                self.now = s
                if hist_pairs is None:
                    hist_pairs = tuple((k, self.hist[k]) for k in _HIST_KEYS)
                for k, dq in hist_pairs:
                    v = s.get(k)
                    dq.append((round(v, 2) if _isfinite(v) else None) if isinstance(v, float) else v)
            self._wait_next()

    def snapshot(self):
        self._last_read = time.monotonic()
        if self._idle_wait:
            with self._wake:
                if self._idle_wait:
                    self._wake.notify_all()
        with self.lock:
            return {"now": dict(self.now), "history": {k: list(v) for k, v in self.hist.items()},
                    "static": dict(self.static)}
