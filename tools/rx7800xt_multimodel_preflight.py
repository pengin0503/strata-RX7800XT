#!/usr/bin/env python3
"""Day-0 RX 7800 XT (16 GiB VRAM + 32 GB DDR5-5600) Multi-Model Budget Preflight.

Grounded in docs/agy/MULTI_MODEL_BUDGET_MATRIX.md.
Evaluates VRAM, DDR5-5600 RAM, and 0-SSD invariants across Dual-OS profiles for:
  - Qwen4-35B-A3B-mix-s (primary production target)
  - Future Qwen4-Flash (MoE: RAM-fit <=42 GiB vs NVMe-streaming >44 GiB)
  - 27B Dense (~3.2-3.5 bpw 100% VRAM vs Q4_K_M rejection)
  - Custom model sizing via CLI flags
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from typing import Any

GIB_TO_MIB = 1024.0

OS_VRAM_PROFILES: dict[str, dict[str, Any]] = {
    "ubuntu_2404_display": {
        "label": "Ubuntu 24.04.5 LTS (Display)",
        "hard_cap_mib": 15360,
        "safe_ceiling_mib": 14848,
        "headroom_mib": 512,
    },
    "ubuntu_2404_headless": {
        "label": "Ubuntu 24.04.5 LTS (Headless iGPU Cable-Swap, +512 MiB)",
        "hard_cap_mib": 15872,
        "safe_ceiling_mib": 15360,
        "headroom_mib": 512,
    },
    "windows_11_wddm": {
        "label": "Windows 11 (WDDM)",
        "hard_cap_mib": 14848,
        "safe_ceiling_mib": 14336,
        "headroom_mib": 512,
    },
}

DEFAULT_SYSTEM_RAM_GIB = 32.0
USABLE_MODEL_RAM_CEILING_GIB = 26.0
MOE_NVME_STREAM_THRESHOLD_GIB = 44.0
DENSE_RECOMMENDED_MIN_GIB = 10.8
DENSE_RECOMMENDED_MAX_GIB = 12.2

SECONDARY_GPU_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"label": "None", "safe_ceiling_mib": 0, "physical_mib": 0, "arch": ""},
    "rtx3060_12g": {
        "label": "NVIDIA GeForce RTX 3060 12 GiB (CUDA sm_86)",
        "safe_ceiling_mib": 11264,
        "physical_mib": 12288,
        "arch": "sm_86",
    },
}


@dataclasses.dataclass(frozen=True)
class ModelBudgetProfile:
    name: str
    model_class: str  # "moe" or "dense"
    vram_weights_gib: float
    kv_cache_gib: float
    ram_weights_gib: float
    zero_ssd_policy: str  # "strict" | "prefer" | "nvme_streaming_allowed"
    quant_note: str


BUILTIN_PROFILES: dict[str, ModelBudgetProfile] = {
    "qwen4-35b-a3b-mix-s": ModelBudgetProfile(
        name="qwen4-35b-a3b-mix-s",
        model_class="moe",
        vram_weights_gib=12.44,
        kv_cache_gib=1.50,
        ram_weights_gib=14.31,
        zero_ssd_policy="strict",
        quant_note="MIX1 (12.44 GiB VRAM) + Q5_1 PLE (14.31 GiB RAM) + k8v4 KV",
    ),
    "qwen4-flash-moe-ramfit": ModelBudgetProfile(
        name="qwen4-flash-moe-ramfit",
        model_class="moe",
        vram_weights_gib=12.50,
        kv_cache_gib=1.50,
        ram_weights_gib=25.50,
        zero_ssd_policy="strict",
        quant_note="Total <=40-42 GiB MoE: shared/Attn/GDN/KV/hot experts in VRAM (<=14.5 GiB), cold experts in DDR5-5600 RAM (<=26 GiB)",
    ),
    "qwen4-flash-moe-nvme": ModelBudgetProfile(
        name="qwen4-flash-moe-nvme",
        model_class="moe",
        vram_weights_gib=12.50,
        kv_cache_gib=1.50,
        ram_weights_gib=34.00,
        zero_ssd_policy="nvme_streaming_allowed",
        quant_note="Total >44 GiB MoE: shared+KV in VRAM, cold experts via mmap/NVMe streaming (0-SSD relaxed)",
    ),
    "27b-dense-3bpw": ModelBudgetProfile(
        name="27b-dense-3bpw",
        model_class="dense",
        vram_weights_gib=11.50,
        kv_cache_gib=2.60,
        ram_weights_gib=0.0,
        zero_ssd_policy="strict",
        quant_note="~3.2-3.5 bpw (10.8-12.2 GiB) 100% VRAM resident + k8v4 KV",
    ),
    "27b-dense-q4km": ModelBudgetProfile(
        name="27b-dense-q4km",
        model_class="dense",
        vram_weights_gib=16.00,
        kv_cache_gib=1.50,
        ram_weights_gib=0.0,
        zero_ssd_policy="strict",
        quant_note="Q4_K_M (~15.5-16.5 GiB) overflows 16 GiB VRAM; Dense RAM offload stalls to ~10-15 tok/s",
    ),
}


@dataclasses.dataclass
class PreflightResult:
    status: str  # "PASS" | "PASS_WITH_NVME_STREAMING" | "REJECT"
    profile_name: str
    model_class: str
    os_profile: str
    vram_required_mib: int
    vram_safe_ceiling_mib: int
    vram_margin_mib: int
    ram_required_gib: float
    ram_usable_ceiling_gib: float
    total_footprint_gib: float
    zero_ssd_maintained: bool
    reasons: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _require_non_neg_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    fval = float(value)
    if fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return fval


def evaluate_budget(
    profile: ModelBudgetProfile,
    *,
    os_profile: str = "ubuntu_2404_display",
    system_ram_gib: float = DEFAULT_SYSTEM_RAM_GIB,
    allow_nvme_streaming: bool | None = None,
    secondary_gpu_vram_mib: int = 0,
) -> PreflightResult:
    if os_profile not in OS_VRAM_PROFILES:
        raise ValueError(
            f"Unsupported os_profile {os_profile!r}; expected one of {sorted(OS_VRAM_PROFILES)}"
        )
    if profile.model_class not in ("moe", "dense"):
        raise ValueError(
            f"Unsupported model_class {profile.model_class!r}; expected 'moe' or 'dense'"
        )
    if isinstance(system_ram_gib, bool) or not math.isfinite(system_ram_gib) or system_ram_gib <= 0:
        raise ValueError("system_ram_gib must be finite and positive")
    _require_non_neg_finite("vram_weights_gib", profile.vram_weights_gib)
    _require_non_neg_finite("kv_cache_gib", profile.kv_cache_gib)
    _require_non_neg_finite("ram_weights_gib", profile.ram_weights_gib)
    if isinstance(secondary_gpu_vram_mib, bool) or secondary_gpu_vram_mib < 0:
        raise ValueError("secondary_gpu_vram_mib must be a non-negative integer")

    os_spec = OS_VRAM_PROFILES[os_profile]
    vram_safe_ceiling_mib = int(os_spec["safe_ceiling_mib"]) + int(secondary_gpu_vram_mib)
    vram_required_mib = int(round((profile.vram_weights_gib + profile.kv_cache_gib) * GIB_TO_MIB))
    vram_margin_mib = vram_safe_ceiling_mib - vram_required_mib

    # Reserve ~6 GiB for OS/kernel/page-tables on 32 GiB hosts (26 GiB usable ceiling).
    usable_ram_ceiling_gib = max(0.0, round(system_ram_gib - 6.0, 2))
    total_footprint_gib = round(
        profile.vram_weights_gib + profile.kv_cache_gib + profile.ram_weights_gib, 2
    )

    nvme_allowed = (
        allow_nvme_streaming
        if allow_nvme_streaming is not None
        else (profile.zero_ssd_policy == "nvme_streaming_allowed")
    )

    reasons: list[str] = []
    recommendations: list[str] = []

    # 1. VRAM ceiling check (always mandatory for both Dense and MoE active set)
    if vram_margin_mib < 0:
        deficit_mib = -vram_margin_mib
        if profile.model_class == "dense":
            reasons.append(
                f"Dense model VRAM requirement ({vram_required_mib} MiB) exceeds "
                f"{os_profile} safe ceiling ({vram_safe_ceiling_mib} MiB) by {deficit_mib} MiB; "
                f"partial RAM offload on Dense models collapses throughput to ~10-15 tok/s."
            )
            recommendations.append(
                "Use ~3.2-3.5 bpw (10.8-12.2 GiB) quantization for 100% VRAM residency."
            )
        else:
            reasons.append(
                f"MoE VRAM active set ({vram_required_mib} MiB) exceeds "
                f"{os_profile} safe ceiling ({vram_safe_ceiling_mib} MiB) by {deficit_mib} MiB."
            )
        if os_profile != "ubuntu_2404_headless" and deficit_mib <= 512:
            recommendations.append(
                "Switching to ubuntu_2404_headless (iGPU cable-swap) unlocks +512 MiB safe VRAM ceiling (15,360 MiB)."
            )
        return PreflightResult(
            status="REJECT",
            profile_name=profile.name,
            model_class=profile.model_class,
            os_profile=os_profile,
            vram_required_mib=vram_required_mib,
            vram_safe_ceiling_mib=vram_safe_ceiling_mib,
            vram_margin_mib=vram_margin_mib,
            ram_required_gib=round(profile.ram_weights_gib, 2),
            ram_usable_ceiling_gib=usable_ram_ceiling_gib,
            total_footprint_gib=total_footprint_gib,
            zero_ssd_maintained=False,
            reasons=reasons,
            recommendations=recommendations,
        )

    # 2. Dense models must stay 100% VRAM resident (0 RAM weight offload)
    if profile.model_class == "dense" and profile.ram_weights_gib > 0.0:
        reasons.append(
            f"Dense model specifies {profile.ram_weights_gib:.2f} GiB RAM weight offload; "
            f"100% VRAM residency is required to preserve 624 GB/s GDDR6 decode bandwidth."
        )
        return PreflightResult(
            status="REJECT",
            profile_name=profile.name,
            model_class=profile.model_class,
            os_profile=os_profile,
            vram_required_mib=vram_required_mib,
            vram_safe_ceiling_mib=vram_safe_ceiling_mib,
            vram_margin_mib=vram_margin_mib,
            ram_required_gib=round(profile.ram_weights_gib, 2),
            ram_usable_ceiling_gib=usable_ram_ceiling_gib,
            total_footprint_gib=total_footprint_gib,
            zero_ssd_maintained=True,
            reasons=reasons,
            recommendations=["Re-quantize to ~3.2-3.5 bpw (10.8-12.2 GiB) with ram_weights_gib=0."],
        )

    # 3. RAM & 0-SSD boundary check (MoE cold experts / PLE)
    if profile.ram_weights_gib > usable_ram_ceiling_gib:
        if profile.model_class == "moe" and nvme_allowed:
            reasons.append(
                f"MoE cold weights ({profile.ram_weights_gib:.2f} GiB) exceed usable DDR5 RAM ceiling "
                f"({usable_ram_ceiling_gib:.2f} GiB; total {total_footprint_gib:.2f} GiB > "
                f"{MOE_NVME_STREAM_THRESHOLD_GIB:.0f} GiB threshold); relaxing 0-SSD to NVMe streaming."
            )
            recommendations.append(
                "Keep shared/Attn/GDN + KV in VRAM and enable mmap/NVMe streaming with cache-hit telemetry."
            )
            return PreflightResult(
                status="PASS_WITH_NVME_STREAMING",
                profile_name=profile.name,
                model_class=profile.model_class,
                os_profile=os_profile,
                vram_required_mib=vram_required_mib,
                vram_safe_ceiling_mib=vram_safe_ceiling_mib,
                vram_margin_mib=vram_margin_mib,
                ram_required_gib=round(profile.ram_weights_gib, 2),
                ram_usable_ceiling_gib=usable_ram_ceiling_gib,
                total_footprint_gib=total_footprint_gib,
                zero_ssd_maintained=False,
                reasons=reasons,
                recommendations=recommendations,
            )

        reasons.append(
            f"RAM footprint ({profile.ram_weights_gib:.2f} GiB) exceeds usable DDR5 RAM ceiling "
            f"({usable_ram_ceiling_gib:.2f} GiB) and strict 0-SSD is enforced."
        )
        recommendations.append(
            "Use a lower-bit quantization (<=40-42 GiB total) or pass --allow-nvme-streaming for MoE."
        )
        return PreflightResult(
            status="REJECT",
            profile_name=profile.name,
            model_class=profile.model_class,
            os_profile=os_profile,
            vram_required_mib=vram_required_mib,
            vram_safe_ceiling_mib=vram_safe_ceiling_mib,
            vram_margin_mib=vram_margin_mib,
            ram_required_gib=round(profile.ram_weights_gib, 2),
            ram_usable_ceiling_gib=usable_ram_ceiling_gib,
            total_footprint_gib=total_footprint_gib,
            zero_ssd_maintained=False,
            reasons=reasons,
            recommendations=recommendations,
        )

    # 4. Clean PASS with 0-SSD preserved
    reasons.append(
        f"Fits within {os_profile} safe VRAM ceiling ({vram_required_mib}/{vram_safe_ceiling_mib} MiB, "
        f"margin +{vram_margin_mib} MiB) and DDR5 RAM ceiling ({profile.ram_weights_gib:.2f}/{usable_ram_ceiling_gib:.2f} GiB) with strict 0-SSD."
    )
    if profile.model_class == "moe" and profile.ram_weights_gib > 0.0:
        recommendations.append(
            "Enable Ubuntu iommu=pt + 2 MiB THP to minimize PCIe DMA latency and TLB misses for RAM-resident experts/PLE."
        )
    if os_profile != "ubuntu_2404_headless":
        recommendations.append(
            "Optional: ubuntu_2404_headless (iGPU cable-swap) adds +512 MiB VRAM headroom for longer KV context."
        )
    if secondary_gpu_vram_mib > 0:
        recommendations.append(
            f"Heterogeneous multi-GPU pool (+{secondary_gpu_vram_mib} MiB secondary CUDA GPU, e.g. RTX 3060 sm_86): "
            f"pin HIP_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=0 (host-staged PCIe, no direct P2P)."
        )

    return PreflightResult(
        status="PASS",
        profile_name=profile.name,
        model_class=profile.model_class,
        os_profile=os_profile,
        vram_required_mib=vram_required_mib,
        vram_safe_ceiling_mib=vram_safe_ceiling_mib,
        vram_margin_mib=vram_margin_mib,
        ram_required_gib=round(profile.ram_weights_gib, 2),
        ram_usable_ceiling_gib=usable_ram_ceiling_gib,
        total_footprint_gib=total_footprint_gib,
        zero_ssd_maintained=True,
        reasons=reasons,
        recommendations=recommendations,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RX 7800 XT (16 GiB VRAM + 32 GB DDR5-5600) Multi-Model Budget Preflight"
    )
    p.add_argument(
        "--profile",
        choices=sorted(BUILTIN_PROFILES.keys()),
        default="qwen4-35b-a3b-mix-s",
        help="Built-in model profile from MULTI_MODEL_BUDGET_MATRIX.md",
    )
    p.add_argument(
        "--os-profile",
        choices=sorted(OS_VRAM_PROFILES.keys()),
        default="ubuntu_2404_display",
        help="Dual-OS VRAM safe ceiling profile",
    )
    p.add_argument(
        "--ram-gib",
        type=float,
        default=DEFAULT_SYSTEM_RAM_GIB,
        help="Total host DDR5 RAM in GiB (default: 32.0)",
    )
    p.add_argument(
        "--secondary-gpu-vram-mib",
        type=int,
        default=0,
        help="Optional secondary GPU safe VRAM ceiling in MiB (e.g. 11264 for RTX 3060 12 GiB CUDA sm_86)",
    )
    p.add_argument(
        "--secondary-gpu-preset",
        choices=sorted(SECONDARY_GPU_PRESETS.keys()),
        default="none",
        help="Optional secondary GPU preset (default: none; rtx3060_12g adds 11264 MiB safe CUDA cap)",
    )
    p.add_argument(
        "--model-class",
        choices=("moe", "dense"),
        default=None,
        help="Override model class for custom sizing",
    )
    p.add_argument(
        "--weights-gib",
        type=float,
        default=None,
        help="Override VRAM-resident weight size in GiB",
    )
    p.add_argument(
        "--kv-gib",
        type=float,
        default=None,
        help="Override VRAM KV cache budget in GiB",
    )
    p.add_argument(
        "--ple-ram-gib",
        type=float,
        default=None,
        help="Override RAM-resident PLE/cold-expert size in GiB",
    )
    p.add_argument(
        "--allow-nvme-streaming",
        action="store_true",
        default=None,
        help="Allow relaxing 0-SSD to NVMe streaming for >44 GiB MoE models",
    )
    p.add_argument(
        "--strict-zero-ssd",
        action="store_true",
        help="Enforce strict 0-SSD even on profiles that normally allow NVMe streaming",
    )
    p.add_argument(
        "--list-profiles",
        action="store_true",
        help="List all built-in matrix profiles and exit",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_profiles:
        items = [dataclasses.asdict(p) for p in BUILTIN_PROFILES.values()]
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
        else:
            for p in BUILTIN_PROFILES.values():
                print(f"{p.name:24s} [{p.model_class:5s}] {p.quant_note}")
        return 0

    base = BUILTIN_PROFILES[args.profile]
    profile = ModelBudgetProfile(
        name=base.name,
        model_class=args.model_class or base.model_class,
        vram_weights_gib=base.vram_weights_gib if args.weights_gib is None else args.weights_gib,
        kv_cache_gib=base.kv_cache_gib if args.kv_gib is None else args.kv_gib,
        ram_weights_gib=base.ram_weights_gib if args.ple_ram_gib is None else args.ple_ram_gib,
        zero_ssd_policy=base.zero_ssd_policy,
        quant_note=base.quant_note,
    )

    allow_nvme: bool | None = None
    if args.strict_zero_ssd:
        allow_nvme = False
    elif args.allow_nvme_streaming:
        allow_nvme = True

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    sec_mib = args.secondary_gpu_vram_mib
    if sec_mib == 0 and args.secondary_gpu_preset != "none":
        sec_mib = int(SECONDARY_GPU_PRESETS[args.secondary_gpu_preset]["safe_ceiling_mib"])

    res = evaluate_budget(
        profile,
        os_profile=args.os_profile,
        system_ram_gib=args.ram_gib,
        allow_nvme_streaming=allow_nvme,
        secondary_gpu_vram_mib=sec_mib,
    )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(f"[{res.status}] {res.profile_name} on {res.os_profile}")
        print(
            f"  VRAM: {res.vram_required_mib} / {res.vram_safe_ceiling_mib} MiB "
            f"(margin {res.vram_margin_mib:+d} MiB)"
        )
        print(
            f"  RAM:  {res.ram_required_gib:.2f} / {res.ram_usable_ceiling_gib:.2f} GiB "
            f"| 0-SSD: {'YES' if res.zero_ssd_maintained else 'NO'}"
        )
        for r in res.reasons:
            print(f"  - {r}")
        for rec in res.recommendations:
            print(f"  * {rec}")

    return 0 if res.status != "REJECT" else 2


if __name__ == "__main__":
    sys.exit(main())
