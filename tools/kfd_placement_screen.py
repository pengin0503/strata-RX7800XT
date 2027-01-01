"""Optional matched placement screening for existing KFD report pairs, not qualification."""
from __future__ import annotations
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import re

BDF = re.compile(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]")
DIGEST = re.compile(r"[a-f0-9]{64}")


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _link(path):
    width = _read(path/"current_link_width")
    return dict(bdf=path.name, speed=_read(path/"current_link_speed"),
                width=int(width) if width.isdigit() else None)


def _device(path):
    try:
        d = path.resolve(strict=True)
        return dict(**_link(d), vendor=_read(d/"vendor"), device=_read(d/"device"),
                    driver=(d/"driver").resolve(strict=True).name,
                    bridges=[_link(p) for p in d.parents if BDF.fullmatch(p.name)])
    except OSError:
        return None


def placement_context(card, flags, env, *, drm=Path("/sys/class/drm"), pci=Path("/sys/bus/pci/devices")):
    """Only identify hardware for the timed process; never start a GPU to query it."""
    nvidia = [_device(d) for d in sorted(pci.glob("*")) if _read(d/"vendor") == "0x10de"
              and _read(d/"class").startswith("0x03")]
    # Keep runtime options reproducible without putting environment values in reports.
    opts = {k: v for k, v in env.items() if k.startswith(("STRATA_", "CUDA_", "HIP_", "HSA_", "ROCR_", "GGML_", "NVIDIA_", "LD_"))
            or k in ("FULL_HEAD", "DRAFT_SEARCH", "GPU_MAX_HW_QUEUES")}
    return dict(amd=_device(drm/card/"device"), nvidia=nvidia, kernel=platform.release(),
                nv_driver=_read(Path("/sys/module/nvidia/version")) if nvidia else None,
                env_sha256=hashlib.sha256(json.dumps(opts,sort_keys=True).encode()).hexdigest(), flags=flags)


def zero_swap_used(meminfo=Path("/proc/meminfo")):
    fields = dict(re.findall(r"^(SwapTotal|SwapFree):\s+(\d+) kB$", _read(meminfo), re.M))
    return len(fields) == 2 and int(fields["SwapTotal"]) == int(fields["SwapFree"])


def _valid_link(link):
    return (isinstance(link,dict) and BDF.fullmatch(str(link.get("bdf")))
            and re.fullmatch(r"[1-9]\d*(?:\.\d+)? GT/s(?: PCIe)?", str(link.get("speed")))
            and type(link.get("width")) is int and 0 < link["width"] <= 32)


def _valid_device(dev, vendor, driver):
    return (_valid_link(dev) and dev.get("vendor") == vendor and dev.get("driver") == driver
            and re.fullmatch(r"0x[0-9a-f]{4}",str(dev.get("device")))
            and isinstance(dev.get("bridges"),list) and all(_valid_link(hop) for hop in dev["bridges"]))


def termination_signature(rows, mode):
    """Return an ordered run signature; isolated processes match by case instead."""
    signature = []
    seen = set()
    for row in rows:
        reason, cid = row.get("finish_reason"), row.get("id")
        pt, dt = row.get("prefill_tok"), row.get("decode_tok")
        if (not isinstance(cid,str) or not cid or cid in seen or
                not isinstance(reason,str) or not reason.strip() or
                type(pt) is not int or pt <= 0 or type(dt) is not int or dt < 0):
            return None
        seen.add(cid)
        signature.append((cid, pt, dt, reason))
    return sorted(signature) if mode == "isolated" else signature


def evaluate(base, cand, *, complete_timings, compare_case_hashes, aggregate_rates, suites, compare_token_receipts):
    """Compare only placement changes. Never auto-promote a measured ratio."""
    reasons = []
    def need(ok, message):
        if not ok and message not in reasons:
            reasons.append(message)
    def sha(v): return isinstance(v,str) and DIGEST.fullmatch(v)
    try:
        for side, rep in (("base",base),("candidate",cand)):
            hw=rep.get("placement_context") or {}
            nv=hw.get("nvidia")
            need(_valid_device(hw.get("amd"),"0x1002","amdgpu")
                 and isinstance(nv,list) and all(_valid_device(d,"0x10de","nvidia") for d in nv)
                 and (not nv or hw.get("nv_driver")) and hw.get("kernel") and sha(hw.get("env_sha256"))
                 and isinstance(hw.get("flags"),list) and hw["flags"], f"{side}: missing device, link, driver or options")
            need(rep.get("artifact_set_stable") is True, f"{side}: artifact identity missing or changed")
            need(rep.get("zero_swap_at_bounds") is True, f"{side}: swap usage missing or nonzero")
            hashes=rep.get("hashes") or {}
            need(all(sha(hashes.get(k)) for k in ("binary","model","draft_model"))
                 and hashes.get("hsaco") and all(sha(s) for s in hashes["hsaco"].values()),
                 f"{side}: incomplete artifact set")
            need(sha(rep.get("workload_sha256")), f"{side}: missing workload identity")
            gates=rep.get("gates") or {}
            need(all(gates.get(k) is True for k in ("timings_ok","vram_ok","swap_ok","needle_ok"))
                 and not any(v is False for v in gates.values()), f"{side}: failed or missing screening gate")
            rows=[r for suite in suites for r in rep.get(suite,[])]
            need(rep.get("fixed") and rep.get("chat") and rep.get("needle") and all(
                 complete_timings(r) and type(r.get("swap_delta")) is int and r["swap_delta"]==0
                 and _positive(r.get("peak_vram_mib")) for r in rows), f"{side}: missing timed case evidence")
            need(all(r.get("needle_ok") is True for r in rep.get("needle",[]))
                 and all(r.get("wrap_ok") is True for r in rep.get("wrap",[])), f"{side}: case quality receipt missing")
            mode=rep.get("execution_mode")
            need(mode in ("single_load","isolated"), f"{side}: unknown load mode")
            if rep.get("gpu2") != "off":
                plans=rep.get("gpu2_plans") or {}
                expected={"batch"} if mode=="single_load" else {r["id"] for r in rows}
                need(rep.get("gpu2") in ("cuda","auto") and isinstance(nv,list) and len(nv)==1
                     and set(plans)==expected and len(set(plans.values()))==1 and all(_cuda_split(v) for v in plans.values())
                     and all(_positive(r.get("peak_nv_vram_mib")) for r in rows),
                     f"{side}: ambiguous or unobserved CUDA placement/VRAM")
        for k in ("placement_context","execution_mode","hashes","workload_sha256"):
            need(base.get(k)==cand.get(k), f"different {k}")
        matches,bad=compare_case_hashes(base,cand)
        need(matches and not bad, "output/identity mismatch")
        for suite in suites:
            sa=termination_signature(base.get(suite,[]),base.get("execution_mode"))
            sb=termination_signature(cand.get(suite,[]),cand.get("execution_mode"))
            need(sa is not None and sa==sb, f"{suite}: order, actual token counts or finish reason missing/different")
        need(compare_token_receipts(base,cand,suites) is not False, "full generated IDs differ")
        rates={}
        long_rates={}
        if not reasons:
            for suite in ("fixed","chat"):
                a=aggregate_rates(base[suite]); b=aggregate_rates(cand[suite])
                rates[suite]={}
                for stage in ("prefill","decode"):
                    k=stage+"_summed_tok_s"
                    need(_positive(a[k]) and _positive(b[k]), f"{suite}: no positive {stage} rate")
                    if _positive(a[k]) and _positive(b[k]):
                        rates[suite][stage]=dict(baseline_tok_s=a[k],candidate_tok_s=b[k],
                                                 candidate_over_baseline=b[k]/a[k])
            # Don't allow a long prompt to hide a regression on the original
            # short fixed cases, or vice versa. Use raw time/token observations.
            aa=[r for r in base["fixed"] if r["id"].startswith("long_")]
            bb=[r for r in cand["fixed"] if r["id"].startswith("long_")]
            if aa:
                groups=[("short_fixed",[r for r in base["fixed"] if not r["id"].startswith("long_")],
                         [r for r in cand["fixed"] if not r["id"].startswith("long_")],rates)]
                by_id={r["id"]: r for r in bb}
                groups.extend((a["id"],[a],[by_id[a["id"]]],long_rates) for a in aa)
                for label, ar, br, dest in groups:
                    a,b=aggregate_rates(ar),aggregate_rates(br)
                    dest[label]={}
                    for stage in ("prefill","decode"):
                        k=stage+"_summed_tok_s"
                        need(_positive(a[k]) and _positive(b[k]),f"{label}: no positive {stage} rate")
                        if _positive(a[k]) and _positive(b[k]):
                            dest[label][stage]=dict(baseline_tok_s=a[k],candidate_tok_s=b[k],candidate_over_baseline=b[k]/a[k])
    except (TypeError,ValueError,KeyError,AttributeError,OverflowError):
        reasons.append("malformed or incomplete report")
    return dict(comparable=not reasons, reasons=reasons, rates=None if reasons else rates,
                long_case_rates=None if reasons else long_rates,release_gate_eligible=False)


def _positive(n):
    return type(n) in (int,float) and math.isfinite(n) and n>0


def _cuda_split(value):
    m = re.fullmatch(r"cuda (\d+)/(\d+) FP(?:16|32)", str(value))
    return m and 0 < int(m[1]) < int(m[2])
