#!/usr/bin/env python3
"""Model-free pinned-host CUDA link calibration; no SDK or model download.

Measures an explicitly selected CUDA device's H2D/D2H and simultaneous
independent transfers. This is NOT AMD<->NVIDIA peer access, model speed, or
proof that an idle PCIe speed snapshot is the active bottleneck.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes as C
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time

MIB = 1 << 20
DEFAULT_SIZES = (4 << 10, 16 << 10, 64 << 10, 256 << 10, MIB, 4*MIB, 16*MIB)
BDF = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


class ProbeError(RuntimeError):
    pass


class CudaDriver:
    """Small, typed CUDA Driver API subset. No dependencies on torch/nvcc."""
    def __init__(self, library=None):
        try:
            self.lib = library if library is not None else C.CDLL("libcuda.so.1")
        except OSError as e:
            raise ProbeError("NVIDIA CUDA driver is not available") from e
        P, D, U, Z, I, F = C.c_void_p, C.c_uint64, C.c_uint, C.c_size_t, C.c_int, C.c_float
        signatures = {
            "cuInit": [U],
            "cuDriverGetVersion": [C.POINTER(I)],
            "cuDeviceGetCount": [C.POINTER(I)],
            "cuDeviceGet": [C.POINTER(I), I],
            "cuDeviceGetPCIBusId": [P, I, I],
            "cuDeviceGetName": [P, I, I],
            "cuDevicePrimaryCtxRetain": [C.POINTER(P), I],
            "cuDevicePrimaryCtxRelease_v2": [I],
            "cuCtxSetCurrent": [P],
            "cuMemGetInfo_v2": [C.POINTER(Z), C.POINTER(Z)],
            "cuMemAlloc_v2": [C.POINTER(D), Z],
            "cuMemFree_v2": [D],
            "cuMemHostAlloc": [C.POINTER(P), Z, U],
            "cuMemFreeHost": [P],
            "cuStreamCreate": [C.POINTER(P), U],
            "cuStreamSynchronize": [P],
            "cuStreamDestroy_v2": [P],
            "cuMemcpyHtoDAsync_v2": [D, P, Z, P],
            "cuMemcpyDtoHAsync_v2": [P, D, Z, P],
            "cuEventCreate": [C.POINTER(P), U],
            "cuEventRecord": [P, P],
            "cuEventElapsedTime": [C.POINTER(F), P, P],
            "cuEventDestroy_v2": [P],
        }
        self.fn = {}
        for name, args in signatures.items():
            try:
                fn = getattr(self.lib, name)
            except AttributeError as e:
                raise ProbeError(f"CUDA driver lacks {name}") from e
            fn.argtypes = args
            fn.restype = I
            self.fn[name] = fn
        self.call("cuInit", 0)

    def call(self, name, *args):
        rc = self.fn[name](*args)
        if rc:
            raise ProbeError(f"{name} failed (CUDA status {rc})")

    def devices(self):
        count, version = C.c_int(), C.c_int()
        self.call("cuDeviceGetCount", C.byref(count))
        self.call("cuDriverGetVersion", C.byref(version))
        out = []
        for i in range(count.value):
            dev = C.c_int()
            name, bus = C.create_string_buffer(128), C.create_string_buffer(32)
            self.call("cuDeviceGet", C.byref(dev), i)
            self.call("cuDeviceGetName", name, len(name), dev)
            self.call("cuDeviceGetPCIBusId", bus, len(bus), dev)
            out.append({"ordinal": i, "handle": dev.value,
                        "name": name.value.decode("utf-8", "replace"),
                        "pci_bdf": bus.value.decode("ascii").lower(),
                        "cuda_driver_version": version.value})
        return out

    @contextlib.contextmanager
    def context(self, dev):
        ctx = C.c_void_p()
        handle = dev["handle"]
        self.call("cuDevicePrimaryCtxRetain", C.byref(ctx), handle)
        try:
            self.call("cuCtxSetCurrent", ctx)
            yield
        finally:
            try:
                self.call("cuCtxSetCurrent", None)
            finally:
                self.call("cuDevicePrimaryCtxRelease_v2", handle)

    def memory_info(self):
        free, total = C.c_size_t(), C.c_size_t()
        self.call("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        return {"free_bytes": free.value, "total_bytes": total.value}

    @contextlib.contextmanager
    def host(self, size):
        p = C.c_void_p()
        self.call("cuMemHostAlloc", C.byref(p), size, 0)
        try:
            yield p.value
        finally:
            self.call("cuMemFreeHost", p)

    @contextlib.contextmanager
    def device(self, size):
        p = C.c_uint64()
        self.call("cuMemAlloc_v2", C.byref(p), size)
        try:
            yield p.value
        finally:
            self.call("cuMemFree_v2", p)

    @contextlib.contextmanager
    def stream(self):
        s = C.c_void_p()
        self.call("cuStreamCreate", C.byref(s), 1)  # nonblocking stream
        try:
            yield s
        finally:
            try:
                self.sync(s)
            finally:
                self.call("cuStreamDestroy_v2", s)

    @contextlib.contextmanager
    def event(self):
        e = C.c_void_p()
        self.call("cuEventCreate", C.byref(e), 0)
        try:
            yield e
        finally:
            self.call("cuEventDestroy_v2", e)

    def h2d(self, dst, src, n, stream):
        self.call("cuMemcpyHtoDAsync_v2", dst, src, n, stream)

    def d2h(self, dst, src, n, stream):
        self.call("cuMemcpyDtoHAsync_v2", dst, src, n, stream)

    def sync(self, stream):
        self.call("cuStreamSynchronize", stream)

    def record(self, event, stream):
        self.call("cuEventRecord", event, stream)

    def elapsed_ms(self, start, end):
        ms = C.c_float()
        self.call("cuEventElapsedTime", C.byref(ms), start, end)
        return float(ms.value)


def select_device(devices, selector):
    if not devices:
        raise ProbeError("no visible CUDA devices")
    if selector is None:
        if len(devices) != 1:
            raise ProbeError("several CUDA devices are visible; select --device ORDINAL or PCI BDF")
        return devices[0]
    sel = str(selector).lower()
    matches = [d for d in devices if str(d["ordinal"]) == sel or d["pci_bdf"] == sel]
    if len(matches) != 1:
        raise ProbeError(f"device {selector!r} was not uniquely visible")
    return matches[0]


def link_snapshot(bdf, sysfs=Path("/sys/bus/pci/devices")):
    """Negotiation state only. Idle link states may downshift."""
    if not BDF.fullmatch(bdf):
        return []
    def val(path):
        try:
            return path.read_text().strip()
        except OSError:
            return None
    try:
        p = (sysfs / bdf).resolve(strict=True)
    except OSError:
        return []
    return [{"bdf": hop.name, "speed": val(hop/"current_link_speed"),
             "width": val(hop/"current_link_width")} for hop in (p, *p.parents)
            if BDF.fullmatch(hop.name)]


def swap_snapshot(meminfo=Path("/proc/meminfo"), vmstat=Path("/proc/vmstat")):
    try:
        m = dict(re.findall(r"^(SwapTotal|SwapFree):\s+(\d+) kB$", meminfo.read_text(), re.M))
        v = dict(re.findall(r"^(pswpin|pswpout)\s+(\d+)$", vmstat.read_text(), re.M))
        if len(m) != 2 or len(v) != 2:
            return None
        total, free = int(m["SwapTotal"]), int(m["SwapFree"])
        if free > total:
            return None
        return {"used_kib": total-free, **{k:int(n) for k,n in v.items()}}
    except (OSError, ValueError):
        return None


def _median(values):
    return statistics.median(values)


def _rate(n, ms):
    return n / (ms * 1e6) if math.isfinite(ms) and ms > 0 else None


def _verify(ptr, size, value):
    # All bytes, not a sampled checksum. Outside the timed interval.
    # Chunk readback avoids a second full-size host allocation.
    for off in range(0, size, MIB):
        n = min(MIB, size-off)
        if C.string_at(ptr+off, n) != bytes([value])*n:
            raise ProbeError(f"transfer verification mismatch at chunk offset {off}")


def calibrate(driver, sizes=DEFAULT_SIZES, trials=5, *,
              batch_bytes=32*MIB, clock=time.perf_counter_ns):
    """Benchmark with two independent buffers and streams, verified after
    every trial. Both wall time and per-stream device-event time are reported.
    No kernel, weight loading or AMD transfer is included.
    """
    sizes = sorted(set(sizes))
    if not sizes or any(type(n) is not int or n <= 0 for n in sizes) or trials <= 0 or batch_bytes <= 0:
        raise ProbeError("positive sizes, trials and batch_bytes required")
    capacity = sizes[-1]
    rows = []
    with contextlib.ExitStack() as stack:
        hs = stack.enter_context(driver.host(capacity))
        hr = stack.enter_context(driver.host(capacity))
        dd = stack.enter_context(driver.device(capacity))
        ds = stack.enter_context(driver.device(capacity))
        a = stack.enter_context(driver.stream())
        b = stack.enter_context(driver.stream())
        sa = stack.enter_context(driver.event())
        ea = stack.enter_context(driver.event())
        sb = stack.enter_context(driver.event())
        eb = stack.enter_context(driver.event())
        C.memset(hs, 0x3C, capacity)
        C.memset(hr, 0xA7, capacity)
        driver.h2d(ds, hr, capacity, a)
        driver.sync(a)
        for n in sizes:
            # Bound queued submissions by meaningful transfer work, while
            # still taking several repeats for larger packets.
            reps = max(2, min(256, (batch_bytes+n-1)//n))
            data = {key: [] for key in ("h2d", "d2h", "duplex")}
            for trial in range(-1, trials):  # untouched first sample warms driver
                modes = ("h2d", "d2h", "duplex") if trial % 2 == 0 else ("duplex", "d2h", "h2d")
                for mode in modes:
                    tx, rx = mode != "d2h", mode != "h2d"
                    # Poison destinations before each run so a no-op copy
                    # cannot pass from an earlier correctly completed run.
                    if tx:
                        C.memset(hr, 0x53, n)
                        driver.h2d(dd, hr, n, a)
                        driver.sync(a)
                    if rx:
                        C.memset(hr, 0x53, n)
                    t0 = clock()
                    if tx:
                        driver.record(sa, a)
                    if rx:
                        driver.record(sb, b)
                    for _ in range(reps):
                        if tx:
                            driver.h2d(dd, hs, n, a)
                        if rx:
                            driver.d2h(hr, ds, n, b)
                    if tx:
                        driver.record(ea, a)
                    if rx:
                        driver.record(eb, b)
                    if tx:
                        driver.sync(a)
                    if rx:
                        driver.sync(b)
                    wall = (clock()-t0)/1e6
                    tx_ms = driver.elapsed_ms(sa, ea) if tx else None
                    rx_ms = driver.elapsed_ms(sb, eb) if rx else None
                    if wall <= 0 or not math.isfinite(wall):
                        raise ProbeError("invalid wall-clock timing")
                    if rx:
                        _verify(hr, n, 0xA7)
                    if tx:
                        driver.d2h(hr, dd, n, a)
                        driver.sync(a)
                        _verify(hr, n, 0x3C)
                    if trial >= 0:
                        data[mode].append((wall,tx_ms,rx_ms))
            for mode, samples in data.items():
                x = n*reps
                wall = _median([s[0] for s in samples])
                tx = _median([s[1] for s in samples]) if samples[0][1] is not None else None
                rx = _median([s[2] for s in samples]) if samples[0][2] is not None else None
                rows.append({"direction":mode,"bytes_per_copy":n,"copies_per_stream":reps,
                             "wall_ms":wall,"wall_gbps":_rate(x*(2 if mode=="duplex" else 1),wall),
                             "h2d_event_ms":tx,"d2h_event_ms":rx,
                             "h2d_event_gbps":_rate(x,tx) if tx is not None else None,
                             "d2h_event_gbps":_rate(x,rx) if rx is not None else None,
                             "wall_us_per_copy":wall*1000/reps})
        # Measure small fenced transfer latency (submit + completion),
        # independent from batched saturated bandwidth.
        lat = {}
        n = sizes[0]
        for label, stream, copy in (("h2d",a,lambda:driver.h2d(dd,hs,n,a)),
                                    ("d2h",b,lambda:driver.d2h(hr,ds,n,b))):
            vals = []
            for _ in range(max(5,trials)):
                t0 = clock()
                copy()
                driver.sync(stream)
                vals.append((clock()-t0)/1000)
            if label == "d2h":
                _verify(hr,n,0xA7)
            else:
                driver.d2h(hr,dd,n,a)
                driver.sync(a)
                _verify(hr,n,0x3C)
            lat[label+"_fenced_us"] = _median(vals)
        # Use the largest tested packets for achieved one-direction wall
        # rates. Never infer peak from PCIe link speed or duplex aggregate.
        profile = {label+"_gbps": _median([r["wall_gbps"] for r in rows
                    if r["direction"]==label][-min(3,len(sizes)):]) for label in ("h2d","d2h")}
        profile.update(lat, fenced_bytes=n, transport="pinned_host_cuda")
        return rows,profile


def profile_env(report, visible_bdfs):
    """Explicit application of a measured link-cost estimate, not model admission.
    Refuse only an invalid/ambiguous calibration; ordinary inference needn't use one.
    """
    if not isinstance(report,dict) or report.get("schema_version") != 1:
        raise ValueError("unknown link calibration report schema")
    if report.get("qualified") is not True or report.get("zero_swap_passed") is not True:
        raise ValueError("link calibration did not establish zero actual swap and verified copies")
    identity=report.get("identity")
    profile=report.get("profile")
    if not isinstance(identity,dict) or not isinstance(profile,dict) or profile.get("transport")!="pinned_host_cuda":
        raise ValueError("expected pinned-host CUDA measurement, not a peer or theoretical bandwidth")
    bdf=identity.get("pci_bdf")
    if (not isinstance(bdf,str) or not BDF.fullmatch(bdf) or
            list(visible_bdfs)!=[bdf]):
        raise ValueError("calibration device does not uniquely match this KFD relay's visible RTX device")
    # wall-clock fenced_us already includes the sample's DMA. The native
    # model separately charges payload bytes / directional GB/s on every
    # transfer. Pass only the residual setup+completion time, not both.
    packet=profile.get("fenced_bytes")
    if type(packet) is not int or not 0<packet<=2**64-1:
        raise ValueError("calibration missing valid fenced_bytes for its latency sample")
    values={}
    for key,env in (("h2d_gbps","STRATA_KFD_HETERO_NV_H2D_GBS"),
                    ("d2h_gbps","STRATA_KFD_HETERO_NV_D2H_GBS"),
                    ("h2d_fenced_us","STRATA_KFD_HETERO_NV_H2D_US"),
                    ("d2h_fenced_us","STRATA_KFD_HETERO_NV_D2H_US")):
        value=profile.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError(f"calibration {key} must be a measured positive finite value")
        if key.endswith("_fenced_us"):
            gbs=profile[key.split("_",1)[0]+"_gbps"]
            value=max(0.0, value - packet / gbs / 1000.0)
        values[env]=repr(float(value))
    values["STRATA_KFD_HETERO_GEN3_COST"]="1"
    return values


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".gen3-link-")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",help="CUDA ordinal or PCI BDF; required if multiple devices visible")
    p.add_argument("--list-devices",action="store_true")
    p.add_argument("--sizes",default=",".join(map(str,DEFAULT_SIZES)),help="comma-separated copy sizes in bytes")
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--batch-mib",type=int,default=32,help="approximate bytes per direction per timing trial in MiB")
    p.add_argument("--out",type=Path,help="optional small JSON report, no model storage")
    args=p.parse_args(argv)
    try:
        driver=CudaDriver()
        devices=driver.devices()
        if args.list_devices:
            print(json.dumps(devices,indent=2)); return 0
        selected=select_device(devices,args.device)
        sizes=sorted(set(int(n) for n in args.sizes.split(",")))
        if not sizes or sizes[0]<=0 or args.trials<=0 or args.batch_mib<=0:
            raise ProbeError("positive sizes, trials and batch-mib required")
        before=swap_snapshot()
        if before is None or before["used_kib"] != 0:
            raise ProbeError("zero actual swap use and paging evidence required for a board calibration")
        link_before=link_snapshot(selected["pci_bdf"])
        with driver.context(selected):
            mem=driver.memory_info()
            if 2*sizes[-1]>mem["free_bytes"]:
                raise ProbeError("insufficient actual device memory for two independent buffers")
            samples,profile=calibrate(driver,sizes,args.trials,batch_bytes=args.batch_mib*MIB)
            link_after=link_snapshot(selected["pci_bdf"])
        after=swap_snapshot()
        good_swap=after is not None and before==after
        report={"schema_version":1,"identity":{k:v for k,v in selected.items() if k!="handle"},
                "link_before":link_before,"link_after":link_after,"memory_before":mem,
                "samples":samples,"profile":profile,"swap_before":before,"swap_after":after,
                "zero_swap_passed":good_swap,"qualified":good_swap,
                "note":"Pinned host CUDA transfer only; not peer access, AMD relay, or model inference."}
        if args.out:
            write_report(args.out,report)
        print(json.dumps(report,indent=2,allow_nan=False))
        return 0 if good_swap else 2
    except (ProbeError,OSError,ValueError,OverflowError,AttributeError) as e:
        print(f"PCIe calibration unavailable: {e}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
