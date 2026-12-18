#!/usr/bin/env python3
"""0-SSD Future-Proof Quantization Planner & RX 7800 XT Roofline Estimator
for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

All architectural constants, quantization codec parameters, and packed-byte
calculations match `engine/src/nemochonk/nemochonk_config.hpp` and
`engine/src/nemochonk/nemochonk_quant_codec.hpp` byte-for-byte.

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Architectural constants (exact match to nemochonk_config.hpp)
# ---------------------------------------------------------------------------

MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview"
HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

NUM_SUBLAYERS = 72
NUM_GDP_LAYERS = 32
NUM_DSA_LAYERS = 8
NUM_MOE_LAYERS = 28
NUM_DENSE_LAYERS = 4
NUM_MTP_LAYERS = 1

DIM = 3072
HIDDEN_DIM = 12288
VOCAB_SIZE = 262144
TIED_EMBEDDINGS = False
MAX_POSITION_EMBEDDINGS = 1048576  # 1M tokens
ROPE_THETA = 10000.0
WIDE_RESIDUALS = 3
WIDE_RESIDUAL_RETENTION_INIT = 0.999

# GDP (Linear Attention) parameters
GDP_NUM_QK_HEADS = 24
GDP_NUM_V_HEADS = 24
GDP_QK_DIM = 128
GDP_V_DIM = 64
GDP_CONV_KERNEL = 4
GDP_HOUSEHOLDER_ORDER = 3

# DSA (Sparse-MQA Attention + FP8 Indexer) parameters
DSA_NUM_HEADS = 16
DSA_NUM_KV_HEADS = 1
DSA_HEAD_DIM = 256
DSA_TOP_K = 2048
DSA_INDEXER_HEADS = 4
DSA_INDEXER_HEAD_DIM = 128

# Exact FP8 KV + FP8 Indexer byte footprint per token:
# Per DSA layer: K(256B) + V(256B) + Indexer key(128B) = 640 B
# Across 8 DSA layers: 5,120 B = 5 KiB/token -> exact 5 GiB at 1M tokens.
DSA_FP8_KV_BYTES_PER_LAYER_PER_TOKEN = 2 * DSA_NUM_KV_HEADS * DSA_HEAD_DIM + DSA_INDEXER_HEAD_DIM  # 640
DSA_FP8_KV_BYTES_PER_TOKEN = NUM_DSA_LAYERS * DSA_FP8_KV_BYTES_PER_LAYER_PER_TOKEN  # 5120

# MoE (512 routed experts, top-10 + 1 shared expert, bottleneck latent)
MOE_NUM_ROUTED_EXPERTS = 512
MOE_TOP_K = 10
MOE_NUM_SHARED_EXPERTS = 1
MOE_EXPERT_HIDDEN_DIM = 4096
MOE_EXPERT_LATENT_DIM = 768
MOE_ROUTED_SCALE = 3.16
SQUARED_RELU_TANH_CLAMP = 16.0
SHORTCUT_MOE_POS1 = True

# Parameter count breakdown (raw counts, matching 95.2B total / 6.7B active)
TOTAL_PARAMS = 95_200_000_000
ACTIVE_PARAMS = 6_700_000_000
ROUTED_EXPERT_PARAMS = 72_352_000_000
TRUNK_AND_SHARED_PARAMS = TOTAL_PARAMS - ROUTED_EXPERT_PARAMS  # 22_848_000_000
PARAMS_PER_EXPERT_SLOT = ROUTED_EXPERT_PARAMS // MOE_NUM_ROUTED_EXPERTS  # 141_312_500

# Fixed-size recurrent state bytes per GDP layer (FP32 state + conv4 window)
GDP_STATE_BYTES_PER_LAYER = (
    GDP_NUM_V_HEADS * GDP_QK_DIM * GDP_V_DIM * 4 + GDP_CONV_KERNEL * DIM * 2
)  # 811_008 B
GDP_TOTAL_STATE_BYTES = NUM_GDP_LAYERS * GDP_STATE_BYTES_PER_LAYER  # 25_952_256 B (~24.75 MiB)

GIB = 1024 ** 3
MIB = 1024 ** 2
UINT64_MAX = (1 << 64) - 1

# Default runtime overheads (exact match to HeterogeneousQuantPlan in C++)
DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES = 1280 * MIB  # 1.25 GiB
DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES = 2048 * MIB   # 2.00 GiB

STANDARD_CONTEXT_LENGTHS: Tuple[int, ...] = (
    32768,
    131072,
    262144,
    524288,
    1048576,
)

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from _rx7800xt_common import (  # noqa: E402
    validate_finite_float as _validate_finite_float,
    validate_int as _validate_int,
)


def _parse_bool_token(raw: str, name: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "y", "safe"):
        return True
    if norm in ("0", "false", "no", "n", "unsafe"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


# ---------------------------------------------------------------------------
# Hardware profiles & residency budgets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    description: str
    gpu_name: str
    cpu_name: str
    vram_total_gib: float
    vram_usable_gib: float
    ram_total_gib: float
    ram_usable_gib: float
    vram_bw_gbps: float
    ram_bw_gbps: float
    vram_bw_efficiency: float = 0.78
    ram_bw_efficiency: float = 0.72

    @property
    def vram_budget_bytes(self) -> int:
        return int(round(self.vram_usable_gib * GIB))

    @property
    def ram_budget_bytes(self) -> int:
        return int(round(self.ram_usable_gib * GIB))

    @property
    def total_zero_ssd_budget_gib(self) -> float:
        return round(self.vram_usable_gib + self.ram_usable_gib, 4)


BUILTIN_HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "ubuntu_rocm102": HardwareProfile(
        name="ubuntu_rocm102",
        description="Ubuntu 24.04 + ROCm 10.2 (RX 7800 XT 16 GB + 32 GB DDR5-5600, Ryzen 7 9700X AVX-512)",
        gpu_name="AMD Radeon RX 7800 XT (gfx1101, 16 GB)",
        cpu_name="AMD Ryzen 7 9700X (Zen 5 AVX-512)",
        vram_total_gib=16.0,
        vram_usable_gib=14.5,
        ram_total_gib=32.0,
        ram_usable_gib=28.0,
        vram_bw_gbps=624.0,
        ram_bw_gbps=75.0,
        vram_bw_efficiency=0.78,
        ram_bw_efficiency=0.72,
    ),
    "windows_wddm": HardwareProfile(
        name="windows_wddm",
        description="Windows 11 WDDM (RX 7800 XT 16 GB + 32 GB DDR5-5600, desktop headroom)",
        gpu_name="AMD Radeon RX 7800 XT (gfx1101, 16 GB WDDM)",
        cpu_name="AMD Ryzen 7 9700X (Zen 5 AVX-512)",
        vram_total_gib=16.0,
        vram_usable_gib=13.2,
        ram_total_gib=32.0,
        ram_usable_gib=24.5,
        vram_bw_gbps=624.0,
        ram_bw_gbps=75.0,
        vram_bw_efficiency=0.74,
        ram_bw_efficiency=0.70,
    ),
}


@dataclass(frozen=True)
class ResidencyBudget:
    vram_budget_bytes: int
    ram_budget_bytes: int

    def __post_init__(self) -> None:
        _validate_int(self.vram_budget_bytes, "vram_budget_bytes", min_value=1, max_value=UINT64_MAX)
        _validate_int(self.ram_budget_bytes, "ram_budget_bytes", min_value=1, max_value=UINT64_MAX)

    @classmethod
    def from_profile(
        cls,
        profile: HardwareProfile,
        *,
        vram_gib_override: Optional[float] = None,
        ram_gib_override: Optional[float] = None,
    ) -> "ResidencyBudget":
        vram_gib = (
            _validate_finite_float(vram_gib_override, "vram_gib", strictly_positive=True)
            if vram_gib_override is not None
            else profile.vram_usable_gib
        )
        ram_gib = (
            _validate_finite_float(ram_gib_override, "ram_gib", strictly_positive=True)
            if ram_gib_override is not None
            else profile.ram_usable_gib
        )
        return cls(
            vram_budget_bytes=int(round(vram_gib * GIB)),
            ram_budget_bytes=int(round(ram_gib * GIB)),
        )


def resolve_hardware_profile(
    profile_name: str,
    *,
    vram_gib: Optional[float] = None,
    ram_gib: Optional[float] = None,
) -> Tuple[HardwareProfile, ResidencyBudget]:
    if profile_name not in BUILTIN_HARDWARE_PROFILES:
        valid = ", ".join(sorted(BUILTIN_HARDWARE_PROFILES.keys()))
        raise ValueError(f"Unknown hardware profile {profile_name!r}; expected one of: {valid}")
    base = BUILTIN_HARDWARE_PROFILES[profile_name]
    eff_vram = (
        _validate_finite_float(vram_gib, "vram_gib", strictly_positive=True)
        if vram_gib is not None
        else base.vram_usable_gib
    )
    eff_ram = (
        _validate_finite_float(ram_gib, "ram_gib", strictly_positive=True)
        if ram_gib is not None
        else base.ram_usable_gib
    )
    resolved = HardwareProfile(
        name=base.name,
        description=base.description,
        gpu_name=base.gpu_name,
        cpu_name=base.cpu_name,
        vram_total_gib=max(base.vram_total_gib, eff_vram),
        vram_usable_gib=eff_vram,
        ram_total_gib=max(base.ram_total_gib, eff_ram),
        ram_usable_gib=eff_ram,
        vram_bw_gbps=base.vram_bw_gbps,
        ram_bw_gbps=base.ram_bw_gbps,
        vram_bw_efficiency=base.vram_bw_efficiency,
        ram_bw_efficiency=base.ram_bw_efficiency,
    )
    return resolved, ResidencyBudget(resolved.vram_budget_bytes, resolved.ram_budget_bytes)


# ---------------------------------------------------------------------------
# Quantization codec registry & byte-exact C++20 parity math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantFormatSpec:
    name: str
    block_size: int = 32
    bits_per_weight_x1000: int = 0
    scale_bytes_per_block: int = 0
    alignment_bytes: int = 64
    supports_rdna3_gpu: bool = True
    supports_zen5_avx512: bool = True
    reasoning_quality_safe: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("QuantFormatSpec.name must be a non-empty string")
        _validate_int(self.block_size, "block_size", min_value=1, max_value=1 << 24)
        _validate_int(self.bits_per_weight_x1000, "bits_per_weight_x1000", min_value=1, max_value=64000)
        _validate_int(self.scale_bytes_per_block, "scale_bytes_per_block", min_value=0, max_value=1 << 20)
        _validate_int(self.alignment_bytes, "alignment_bytes", min_value=1, max_value=1 << 20)
        if not isinstance(self.supports_rdna3_gpu, bool):
            raise ValueError("supports_rdna3_gpu must be a bool")
        if not isinstance(self.supports_zen5_avx512, bool):
            raise ValueError("supports_zen5_avx512 must be a bool")
        if not isinstance(self.reasoning_quality_safe, bool):
            raise ValueError("reasoning_quality_safe must be a bool")

    @property
    def effective_bpw(self) -> float:
        return (self.bits_per_weight_x1000 / 1000.0) + (
            (self.scale_bytes_per_block * 8.0) / float(self.block_size)
        )


def packed_weight_bytes(num_params: int, spec: QuantFormatSpec) -> int:
    """Exact byte-for-byte port of `strata::nemochonk::packed_weight_bytes` in C++20."""
    _validate_int(num_params, "num_params", min_value=0, max_value=UINT64_MAX)
    if num_params == 0 or spec.block_size == 0:
        return 0

    bs = spec.block_size
    blocks = (num_params // bs) + (1 if (num_params % bs) != 0 else 0)
    padded_params = blocks * bs
    if padded_params > UINT64_MAX:
        raise OverflowError("u64 byte arithmetic overflow (padded_params)")

    milli_bits = padded_params * spec.bits_per_weight_x1000
    if milli_bits > UINT64_MAX:
        raise OverflowError("u64 byte arithmetic overflow (milli_bits)")

    payload_bytes = (milli_bits // 8000) + (1 if (milli_bits % 8000) != 0 else 0)
    scale_bytes = blocks * spec.scale_bytes_per_block
    if scale_bytes > UINT64_MAX or payload_bytes > UINT64_MAX - scale_bytes:
        raise OverflowError("u64 byte arithmetic overflow (total)")

    total = payload_bytes + scale_bytes
    if spec.alignment_bytes > 1:
        align = spec.alignment_bytes
        rem = total % align
        if rem != 0:
            pad = align - rem
            if total > UINT64_MAX - pad:
                raise OverflowError("u64 byte arithmetic overflow (alignment)")
            total += pad
    return total


def parse_custom_quant_spec(spec_str: str) -> QuantFormatSpec:
    """Parse `--custom-quant NAME:BPW[:BLOCK_SIZE[:SCALE_BYTES[:QUALITY_SAFE]]]`.

    Examples:
      - `Ternary_1_58b:1.58:64:0:false`
      - `FutureQ3_2b:3.20:64:0:true`
      - `NVFP4_Future:4.0:16:1:true`
      - `Dynamic2_8b:2.8`
    """
    if not isinstance(spec_str, str) or not spec_str.strip():
        raise ValueError("Custom quant spec must be a non-empty string")
    parts = [p.strip() for p in spec_str.split(":")]
    if len(parts) < 2 or len(parts) > 5:
        raise ValueError(
            f"Invalid --custom-quant format {spec_str!r}; "
            "expected NAME:BPW[:BLOCK_SIZE[:SCALE_BYTES[:QUALITY_SAFE]]]"
        )
    name = parts[0]
    if not name or any(ch.isspace() for ch in name):
        raise ValueError(f"Invalid custom quant name {name!r}")

    bpw = _validate_finite_float(float(parts[1]), "BPW", strictly_positive=True, max_value=32.0)
    bpw_x1000 = int(round(bpw * 1000.0))
    if bpw_x1000 <= 0:
        raise ValueError(f"BPW rounds to 0 milli-bits: {parts[1]!r}")

    block_size = 64
    if len(parts) >= 3 and parts[2] != "":
        try:
            block_size = int(parts[2])
        except ValueError as exc:
            raise ValueError(f"Invalid BLOCK_SIZE in {spec_str!r}") from exc
        _validate_int(block_size, "BLOCK_SIZE", min_value=1, max_value=1 << 24)

    scale_bytes = 0
    if len(parts) >= 4 and parts[3] != "":
        try:
            scale_bytes = int(parts[3])
        except ValueError as exc:
            raise ValueError(f"Invalid SCALE_BYTES in {spec_str!r}") from exc
        _validate_int(scale_bytes, "SCALE_BYTES", min_value=0, max_value=1 << 20)

    eff_bpw = (bpw_x1000 / 1000.0) + ((scale_bytes * 8.0) / float(block_size))
    if len(parts) == 5 and parts[4] != "":
        quality_safe = _parse_bool_token(parts[4], "QUALITY_SAFE")
    else:
        quality_safe = eff_bpw >= 2.6

    return QuantFormatSpec(
        name=name,
        block_size=block_size,
        bits_per_weight_x1000=bpw_x1000,
        scale_bytes_per_block=scale_bytes,
        alignment_bytes=64,
        supports_rdna3_gpu=True,
        supports_zen5_avx512=True,
        reasoning_quality_safe=quality_safe,
    )


class QuantCodecRegistry:
    """Built-in and extensible quantization codec registry matching C++20 `QuantCodecRegistry`."""

    def __init__(self) -> None:
        self._codecs: Dict[str, QuantFormatSpec] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        builtins = (
            # Trunk / high-precision formats
            QuantFormatSpec("BF16", 1, 16000, 0, 64, True, True, True),
            QuantFormatSpec("FP16", 1, 16000, 0, 64, True, True, True),
            QuantFormatSpec("MXFP8", 32, 8000, 1, 64, True, True, True),
            QuantFormatSpec("Q8_0", 32, 8000, 2, 64, True, True, True),
            # Native routed-expert format (4-bit codes + 1B E8M0 scale / 32 weights = 4.25 bpw)
            QuantFormatSpec("MXFP4", 32, 4000, 1, 64, True, True, True),
            # Sub-4-bit & 0-SSD-friendly quantization formats
            QuantFormatSpec("Q4_K_M", 256, 4850, 0, 64, True, True, True),
            QuantFormatSpec("BlockGTQ_3_5b", 64, 3500, 0, 64, True, True, True),
            QuantFormatSpec("IQ3_M", 256, 3660, 0, 64, True, True, True),
            QuantFormatSpec("IQ3_S", 256, 3440, 0, 64, True, True, True),
            QuantFormatSpec("IQ3_XS", 256, 3300, 0, 64, True, True, True),
            QuantFormatSpec("IQ3_XXS", 256, 3060, 0, 64, True, True, True),
            QuantFormatSpec("BlockGTQ_3_0b", 64, 3000, 0, 64, True, True, True),
            QuantFormatSpec("BlockGTQ_2_75b", 64, 2750, 0, 64, True, True, True),
            QuantFormatSpec("IQ2_M", 256, 2700, 0, 64, True, True, True),
            QuantFormatSpec("IQ2_S", 256, 2500, 0, 64, True, True, False),
            QuantFormatSpec("IQ2_XS", 256, 2310, 0, 64, True, True, False),
            QuantFormatSpec("IQ2_XXS", 256, 2063, 0, 64, True, True, False),
        )
        for spec in builtins:
            self.register_codec(spec)

    def register_codec(self, spec: QuantFormatSpec) -> None:
        self._codecs[spec.name] = spec

    def register_custom_spec(self, spec_str: str) -> QuantFormatSpec:
        spec = parse_custom_quant_spec(spec_str)
        self.register_codec(spec)
        return spec

    def load_json_registry(self, path: str | Path) -> List[QuantFormatSpec]:
        raw_text = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if isinstance(data, dict) and "codecs" in data:
            entries = data["codecs"]
        elif isinstance(data, list):
            entries = data
        else:
            raise ValueError("JSON registry must be a list of codec objects or {'codecs': [...]}")
        if not isinstance(entries, list):
            raise ValueError("JSON registry 'codecs' field must be a list")

        loaded: List[QuantFormatSpec] = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"Registry entry #{idx} must be a JSON object")
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Registry entry #{idx} missing valid 'name'")

            if "bits_per_weight_x1000" in entry:
                bpw_x1000 = _validate_int(
                    entry["bits_per_weight_x1000"],
                    f"{name}.bits_per_weight_x1000",
                    min_value=1,
                    max_value=64000,
                )
            elif "bits_per_weight" in entry or "bpw" in entry:
                raw_bpw = entry.get("bits_per_weight", entry.get("bpw"))
                bpw_f = _validate_finite_float(
                    raw_bpw, f"{name}.bits_per_weight", strictly_positive=True, max_value=32.0
                )
                bpw_x1000 = int(round(bpw_f * 1000.0))
                if bpw_x1000 <= 0:
                    raise ValueError(f"{name}.bits_per_weight rounds to 0 milli-bits")
            else:
                raise ValueError(
                    f"Registry entry {name!r} must provide 'bits_per_weight_x1000' or 'bits_per_weight'/'bpw'"
                )

            block_size = _validate_int(
                entry.get("block_size", 64), f"{name}.block_size", min_value=1, max_value=1 << 24
            )
            scale_bytes = _validate_int(
                entry.get("scale_bytes_per_block", 0),
                f"{name}.scale_bytes_per_block",
                min_value=0,
                max_value=1 << 20,
            )
            alignment_bytes = _validate_int(
                entry.get("alignment_bytes", 64),
                f"{name}.alignment_bytes",
                min_value=1,
                max_value=1 << 20,
            )
            supports_rdna3 = entry.get("supports_rdna3_gpu", True)
            supports_zen5 = entry.get("supports_zen5_avx512", True)
            quality_safe = entry.get("reasoning_quality_safe", True)
            if not isinstance(supports_rdna3, bool):
                raise ValueError(f"{name}.supports_rdna3_gpu must be a bool")
            if not isinstance(supports_zen5, bool):
                raise ValueError(f"{name}.supports_zen5_avx512 must be a bool")
            if not isinstance(quality_safe, bool):
                raise ValueError(f"{name}.reasoning_quality_safe must be a bool")

            spec = QuantFormatSpec(
                name=name.strip(),
                block_size=block_size,
                bits_per_weight_x1000=bpw_x1000,
                scale_bytes_per_block=scale_bytes,
                alignment_bytes=alignment_bytes,
                supports_rdna3_gpu=supports_rdna3,
                supports_zen5_avx512=supports_zen5,
                reasoning_quality_safe=quality_safe,
            )
            self.register_codec(spec)
            loaded.append(spec)
        return loaded

    def find(self, name: str) -> Optional[QuantFormatSpec]:
        return self._codecs.get(name)

    def require(self, name: str) -> QuantFormatSpec:
        spec = self.find(name)
        if spec is None:
            raise KeyError(f"Unknown quantization codec: {name!r}")
        return spec

    def list_names(self) -> List[str]:
        return sorted(self._codecs.keys())

    def all_specs(self) -> List[QuantFormatSpec]:
        return [self._codecs[name] for name in self.list_names()]


# ---------------------------------------------------------------------------
# Heterogeneous quantization plan & 0-SSD evaluator (byte-exact C++20 parity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeterogeneousQuantPlan:
    trunk_codec: str = "Q4_K_M"
    hot_expert_codec: str = "IQ3_XS"
    cold_expert_codec: str = "IQ3_XXS"
    hot_experts_per_layer: int = 32
    context_tokens: int = 131072
    fp8_dsa_kv: bool = True
    runtime_vram_overhead_bytes: int = DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES
    runtime_ram_overhead_bytes: int = DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES

    def __post_init__(self) -> None:
        _validate_int(self.hot_experts_per_layer, "hot_experts_per_layer", min_value=0)
        _validate_int(self.context_tokens, "context_tokens", min_value=0)
        _validate_int(
            self.runtime_vram_overhead_bytes,
            "runtime_vram_overhead_bytes",
            min_value=0,
            max_value=UINT64_MAX,
        )
        _validate_int(
            self.runtime_ram_overhead_bytes,
            "runtime_ram_overhead_bytes",
            min_value=0,
            max_value=UINT64_MAX,
        )


@dataclass(frozen=True)
class ZeroSsdPlanResult:
    valid: bool
    fits_vram: bool
    fits_ram: bool
    zero_ssd_feasible: bool
    reasoning_quality_warning: bool
    trunk_bytes: int
    dsa_kv_bytes: int
    gdp_state_bytes: int
    hot_expert_bytes: int
    cold_expert_bytes: int
    total_vram_bytes: int
    total_ram_bytes: int
    ssd_spill_bytes: int
    vram_headroom_bytes: int
    ram_headroom_bytes: int
    warnings: Tuple[str, ...] = ()
    error: str = ""


def _build_plan_warnings(
    plan: HeterogeneousQuantPlan,
    trunk_spec: QuantFormatSpec,
    hot_spec: QuantFormatSpec,
    cold_spec: QuantFormatSpec,
    zero_ssd_feasible: bool,
    ssd_spill_bytes: int,
) -> Tuple[str, ...]:
    warnings: List[str] = []
    used_codecs = [
        ("trunk", trunk_spec),
        ("hot_expert", hot_spec),
        ("cold_expert", cold_spec),
    ]
    if (
        trunk_spec.name == "IQ2_XXS"
        and hot_spec.name == "IQ2_XXS"
        and cold_spec.name == "IQ2_XXS"
    ):
        warnings.append(
            "QUALITY CLIFF: Uniform IQ2_XXS (~2.06 bpw) carries severe reasoning-loop and "
            "repetition-collapse risk on NemoChonk-Nano; upgrade trunk to >= IQ3_XS/BlockGTQ_3_0b "
            "and cold experts to >= IQ2_M/IQ3_XXS."
        )
    else:
        for role, spec in used_codecs:
            if not spec.reasoning_quality_safe:
                extra = (
                    " (known reasoning-loop cliff risk)"
                    if spec.name == "IQ2_XXS"
                    else " (sub-2.6 bpw reasoning degradation risk)"
                )
                warnings.append(
                    f"QUALITY WARNING: {role} codec {spec.name} ({spec.effective_bpw:.2f} bpw) "
                    f"is marked reasoning_quality_safe=false{extra}."
                )
    if not plan.fp8_dsa_kv:
        warnings.append(
            "MEMORY WARNING: FP16 DSA KV doubles KV footprint to 10 KiB/tok (10 GiB at 1M); "
            "enable FP8 DSA KV (5 KiB/tok, 5 GiB at 1M) for 0-SSD headroom."
        )
    if not zero_ssd_feasible:
        warnings.append(
            f"0-SSD VIOLATION: Plan spills {ssd_spill_bytes / GIB:.2f} GiB beyond VRAM+RAM budget."
        )
    return tuple(warnings)


def evaluate_zero_ssd_plan(
    reg: QuantCodecRegistry,
    plan: HeterogeneousQuantPlan,
    budget: ResidencyBudget,
) -> ZeroSsdPlanResult:
    """Exact byte-for-byte port of `strata::nemochonk::evaluate_zero_ssd_plan`."""
    if plan.hot_experts_per_layer > MOE_NUM_ROUTED_EXPERTS:
        return ZeroSsdPlanResult(
            valid=False,
            fits_vram=False,
            fits_ram=False,
            zero_ssd_feasible=False,
            reasoning_quality_warning=False,
            trunk_bytes=0,
            dsa_kv_bytes=0,
            gdp_state_bytes=GDP_TOTAL_STATE_BYTES,
            hot_expert_bytes=0,
            cold_expert_bytes=0,
            total_vram_bytes=0,
            total_ram_bytes=0,
            ssd_spill_bytes=0,
            vram_headroom_bytes=0,
            ram_headroom_bytes=0,
            error="hot_experts_per_layer exceeds 512 routed experts",
        )
    if plan.context_tokens > MAX_POSITION_EMBEDDINGS:
        return ZeroSsdPlanResult(
            valid=False,
            fits_vram=False,
            fits_ram=False,
            zero_ssd_feasible=False,
            reasoning_quality_warning=False,
            trunk_bytes=0,
            dsa_kv_bytes=0,
            gdp_state_bytes=GDP_TOTAL_STATE_BYTES,
            hot_expert_bytes=0,
            cold_expert_bytes=0,
            total_vram_bytes=0,
            total_ram_bytes=0,
            ssd_spill_bytes=0,
            vram_headroom_bytes=0,
            ram_headroom_bytes=0,
            error="context_tokens exceeds 1M max position embeddings",
        )

    trunk_spec = reg.find(plan.trunk_codec)
    hot_spec = reg.find(plan.hot_expert_codec)
    cold_spec = reg.find(plan.cold_expert_codec)
    if trunk_spec is None or hot_spec is None or cold_spec is None:
        return ZeroSsdPlanResult(
            valid=False,
            fits_vram=False,
            fits_ram=False,
            zero_ssd_feasible=False,
            reasoning_quality_warning=False,
            trunk_bytes=0,
            dsa_kv_bytes=0,
            gdp_state_bytes=GDP_TOTAL_STATE_BYTES,
            hot_expert_bytes=0,
            cold_expert_bytes=0,
            total_vram_bytes=0,
            total_ram_bytes=0,
            ssd_spill_bytes=0,
            vram_headroom_bytes=0,
            ram_headroom_bytes=0,
            error="unknown quantization codec in plan",
        )

    hot_count = plan.hot_experts_per_layer
    hot_params = PARAMS_PER_EXPERT_SLOT * hot_count
    cold_params = ROUTED_EXPERT_PARAMS - hot_params

    trunk_bytes = packed_weight_bytes(TRUNK_AND_SHARED_PARAMS, trunk_spec)
    hot_expert_bytes = packed_weight_bytes(hot_params, hot_spec)
    cold_expert_bytes = packed_weight_bytes(cold_params, cold_spec)

    kv_per_tok = DSA_FP8_KV_BYTES_PER_TOKEN if plan.fp8_dsa_kv else (DSA_FP8_KV_BYTES_PER_TOKEN * 2)
    dsa_kv_bytes = plan.context_tokens * kv_per_tok
    gdp_state_bytes = GDP_TOTAL_STATE_BYTES

    total_vram_bytes = (
        trunk_bytes
        + hot_expert_bytes
        + dsa_kv_bytes
        + gdp_state_bytes
        + plan.runtime_vram_overhead_bytes
    )
    total_ram_bytes = cold_expert_bytes + plan.runtime_ram_overhead_bytes

    fits_vram = total_vram_bytes <= budget.vram_budget_bytes
    fits_ram = total_ram_bytes <= budget.ram_budget_bytes
    zero_ssd_feasible = fits_vram and fits_ram
    ssd_spill_bytes = (
        (0 if fits_vram else (total_vram_bytes - budget.vram_budget_bytes))
        + (0 if fits_ram else (total_ram_bytes - budget.ram_budget_bytes))
    )
    reasoning_quality_warning = (
        (not trunk_spec.reasoning_quality_safe)
        or (not hot_spec.reasoning_quality_safe)
        or (not cold_spec.reasoning_quality_safe)
    )
    warnings = _build_plan_warnings(
        plan, trunk_spec, hot_spec, cold_spec, zero_ssd_feasible, ssd_spill_bytes
    )
    return ZeroSsdPlanResult(
        valid=True,
        fits_vram=fits_vram,
        fits_ram=fits_ram,
        zero_ssd_feasible=zero_ssd_feasible,
        reasoning_quality_warning=reasoning_quality_warning,
        trunk_bytes=trunk_bytes,
        dsa_kv_bytes=dsa_kv_bytes,
        gdp_state_bytes=gdp_state_bytes,
        hot_expert_bytes=hot_expert_bytes,
        cold_expert_bytes=cold_expert_bytes,
        total_vram_bytes=total_vram_bytes,
        total_ram_bytes=total_ram_bytes,
        ssd_spill_bytes=ssd_spill_bytes,
        vram_headroom_bytes=budget.vram_budget_bytes - total_vram_bytes,
        ram_headroom_bytes=budget.ram_budget_bytes - total_ram_bytes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Roofline tok/s estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RooflineEstimate:
    hot_hit_rate: float
    cold_miss_rate: float
    vram_read_bytes_per_tok: int
    ram_read_bytes_per_tok: int
    vram_time_ms: float
    ram_time_ms: float
    bottleneck: str
    base_tok_s: float
    mtp_k: int
    mtp_accept_rate: float
    mtp_speedup: float
    effective_tok_s: float
    ssd_spill_penalty_active: bool


def zipf_hot_expert_hit_rate(hot_experts_per_layer: int, skew_exponent: float = 0.55) -> float:
    """Power-law / Zipfian estimate of MoE routed-expert cache hit rate in [0.0, 1.0]."""
    _validate_int(hot_experts_per_layer, "hot_experts_per_layer", min_value=0, max_value=MOE_NUM_ROUTED_EXPERTS)
    _validate_finite_float(skew_exponent, "skew_exponent", strictly_positive=True, max_value=2.0)
    if hot_experts_per_layer <= 0:
        return 0.0
    if hot_experts_per_layer >= MOE_NUM_ROUTED_EXPERTS:
        return 1.0
    frac = hot_experts_per_layer / float(MOE_NUM_ROUTED_EXPERTS)
    return min(1.0, max(0.0, frac ** skew_exponent))


def compute_mtp_speedup(mtp_k: int, mtp_accept_rate: float = 0.65) -> float:
    """Estimate net decode throughput multiplier from built-in MTP drafter (K=0/1/2/...)."""
    _validate_int(mtp_k, "mtp_k", min_value=0, max_value=8)
    alpha = _validate_finite_float(mtp_accept_rate, "mtp_accept_rate", min_value=0.0, max_value=1.0)
    if mtp_k == 0:
        return 1.0
    expected_tokens = 1.0 + sum(alpha ** i for i in range(1, mtp_k + 1))
    verify_overhead = 1.0 + 0.08 * mtp_k
    return expected_tokens / verify_overhead


def estimate_roofline_tok_s(
    reg: QuantCodecRegistry,
    plan: HeterogeneousQuantPlan,
    eval_result: ZeroSsdPlanResult,
    profile: HardwareProfile,
    *,
    mtp_k: int = 1,
    mtp_accept_rate: float = 0.65,
    hot_hit_rate: Optional[float] = None,
) -> RooflineEstimate:
    """Memory-bandwidth roofline estimator separating RX 7800 XT VRAM vs DDR5-5600 cold reads."""
    if not eval_result.valid:
        raise ValueError(f"Cannot estimate roofline for invalid plan: {eval_result.error}")

    trunk_spec = reg.require(plan.trunk_codec)
    hot_spec = reg.require(plan.hot_expert_codec)
    cold_spec = reg.require(plan.cold_expert_codec)

    if hot_hit_rate is None:
        hit_rate = zipf_hot_expert_hit_rate(plan.hot_experts_per_layer)
    else:
        hit_rate = _validate_finite_float(hot_hit_rate, "hot_hit_rate", min_value=0.0, max_value=1.0)
    miss_rate = 1.0 - hit_rate

    # Active params per token: 6.7B total active = 10/512 routed experts (1.413125B) + 5.286875B trunk/shared.
    active_routed_params = PARAMS_PER_EXPERT_SLOT * MOE_TOP_K  # 1_413_125_000
    active_trunk_params = ACTIVE_PARAMS - active_routed_params  # 5_286_875_000

    active_trunk_bytes = packed_weight_bytes(active_trunk_params, trunk_spec)
    active_hot_full_bytes = packed_weight_bytes(active_routed_params, hot_spec)
    active_cold_full_bytes = packed_weight_bytes(active_routed_params, cold_spec)

    active_hot_bytes = int(round(active_hot_full_bytes * hit_rate))
    active_cold_bytes = int(round(active_cold_full_bytes * miss_rate))

    # DSA reads top-2048 sparse KV entries per layer + scans FP8 indexer keys across context.
    kv_per_tok = DSA_FP8_KV_BYTES_PER_TOKEN if plan.fp8_dsa_kv else (DSA_FP8_KV_BYTES_PER_TOKEN * 2)
    sparse_kv_read_bytes = min(plan.context_tokens, DSA_TOP_K) * kv_per_tok
    indexer_scan_bytes = plan.context_tokens * NUM_DSA_LAYERS * DSA_INDEXER_HEAD_DIM
    gdp_rw_bytes = GDP_TOTAL_STATE_BYTES * 2  # read + write recurrent state

    vram_read_bytes = active_trunk_bytes + active_hot_bytes + sparse_kv_read_bytes + indexer_scan_bytes + gdp_rw_bytes
    ram_read_bytes = active_cold_bytes

    eff_vram_bps = profile.vram_bw_gbps * 1e9 * profile.vram_bw_efficiency
    eff_ram_bps = profile.ram_bw_gbps * 1e9 * profile.ram_bw_efficiency

    vram_time_s = vram_read_bytes / eff_vram_bps
    ram_time_s = ram_read_bytes / eff_ram_bps
    total_time_s = vram_time_s + ram_time_s

    base_tok_s = 1.0 / total_time_s if total_time_s > 0.0 else 0.0
    mtp_speedup = compute_mtp_speedup(mtp_k, mtp_accept_rate)
    effective_tok_s = base_tok_s * mtp_speedup
    bottleneck = "ddr5_ram" if ram_time_s > vram_time_s else "vram"

    return RooflineEstimate(
        hot_hit_rate=hit_rate,
        cold_miss_rate=miss_rate,
        vram_read_bytes_per_tok=vram_read_bytes,
        ram_read_bytes_per_tok=ram_read_bytes,
        vram_time_ms=vram_time_s * 1000.0,
        ram_time_ms=ram_time_s * 1000.0,
        bottleneck=bottleneck,
        base_tok_s=base_tok_s,
        mtp_k=mtp_k,
        mtp_accept_rate=mtp_accept_rate,
        mtp_speedup=mtp_speedup,
        effective_tok_s=effective_tok_s,
        ssd_spill_penalty_active=not eval_result.zero_ssd_feasible,
    )


# ---------------------------------------------------------------------------
# Automatic 0-SSD optimizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizedPlanCandidate:
    plan: HeterogeneousQuantPlan
    evaluation: ZeroSsdPlanResult
    roofline: RooflineEstimate


def max_hot_experts_for_codecs(
    reg: QuantCodecRegistry,
    budget: ResidencyBudget,
    *,
    trunk_codec: str,
    hot_expert_codec: str,
    cold_expert_codec: str,
    context_tokens: int,
    fp8_dsa_kv: bool = True,
    runtime_vram_overhead_bytes: int = DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES,
    runtime_ram_overhead_bytes: int = DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES,
) -> Tuple[Optional[HeterogeneousQuantPlan], ZeroSsdPlanResult]:
    """Binary-search maximum `hot_experts_per_layer` in 0..512 that fits VRAM.

    Because `total_vram_bytes` is monotonically non-decreasing in `hot_experts_per_layer`
    and `total_ram_bytes` is monotonically non-increasing, the maximum VRAM-fitting hot
    expert count also minimizes DDR5 RAM usage.
    """
    _validate_int(context_tokens, "context_tokens", min_value=0, max_value=MAX_POSITION_EMBEDDINGS)

    def _eval(hot_n: int) -> Tuple[HeterogeneousQuantPlan, ZeroSsdPlanResult]:
        p = HeterogeneousQuantPlan(
            trunk_codec=trunk_codec,
            hot_expert_codec=hot_expert_codec,
            cold_expert_codec=cold_expert_codec,
            hot_experts_per_layer=hot_n,
            context_tokens=context_tokens,
            fp8_dsa_kv=fp8_dsa_kv,
            runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
            runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
        )
        return p, evaluate_zero_ssd_plan(reg, p, budget)

    p0, res0 = _eval(0)
    if not res0.valid or not res0.fits_vram:
        return None, res0

    lo, hi = 0, MOE_NUM_ROUTED_EXPERTS
    best_plan, best_res = p0, res0
    while lo <= hi:
        mid = (lo + hi) // 2
        pmid, rmid = _eval(mid)
        if rmid.fits_vram:
            best_plan, best_res = pmid, rmid
            lo = mid + 1
        else:
            hi = mid - 1

    if not best_res.zero_ssd_feasible:
        return None, best_res
    return best_plan, best_res


def find_best_zero_ssd_plan(
    reg: QuantCodecRegistry,
    profile: HardwareProfile,
    budget: ResidencyBudget,
    *,
    context_tokens: int = 131072,
    trunk_codec: Optional[str] = None,
    hot_expert_codec: Optional[str] = None,
    cold_expert_codec: Optional[str] = None,
    allow_quality_unsafe: bool = False,
    fp8_dsa_kv: bool = True,
    mtp_k: int = 1,
    mtp_accept_rate: float = 0.65,
    runtime_vram_overhead_bytes: int = DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES,
    runtime_ram_overhead_bytes: int = DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES,
) -> Optional[OptimizedPlanCandidate]:
    """Find the best 0-SSD plan maximizing hot_experts_per_layer and decode quality/speed.

    If `trunk_codec`, `hot_expert_codec`, or `cold_expert_codec` are specified, the search
    is constrained to those exact codecs. Otherwise, searches all compatible registered
    codecs (including any user-supplied `--custom-quant` or `--quant-registry-json` codecs).
    """
    _validate_int(context_tokens, "context_tokens", min_value=0, max_value=MAX_POSITION_EMBEDDINGS)

    all_specs = reg.all_specs()
    gpu_specs = [s for s in all_specs if s.supports_rdna3_gpu]
    cpu_specs = [s for s in all_specs if s.supports_zen5_avx512]

    trunk_candidates = [reg.require(trunk_codec)] if trunk_codec else gpu_specs
    hot_candidates = [reg.require(hot_expert_codec)] if hot_expert_codec else gpu_specs
    cold_candidates = [reg.require(cold_expert_codec)] if cold_expert_codec else cpu_specs

    if not allow_quality_unsafe:
        if trunk_codec is None:
            trunk_candidates = [s for s in trunk_candidates if s.reasoning_quality_safe]
        if hot_expert_codec is None:
            hot_candidates = [s for s in hot_candidates if s.reasoning_quality_safe]
        if cold_expert_codec is None:
            cold_candidates = [s for s in cold_candidates if s.reasoning_quality_safe]

    best: Optional[OptimizedPlanCandidate] = None
    best_key: Optional[Tuple[int, float, int, float, float]] = None

    for t_spec in trunk_candidates:
        # Fast pre-check: trunk + KV + GDP + runtime overhead must fit VRAM before testing hot/cold.
        kv_per_tok = DSA_FP8_KV_BYTES_PER_TOKEN if fp8_dsa_kv else (DSA_FP8_KV_BYTES_PER_TOKEN * 2)
        min_vram = (
            packed_weight_bytes(TRUNK_AND_SHARED_PARAMS, t_spec)
            + context_tokens * kv_per_tok
            + GDP_TOTAL_STATE_BYTES
            + runtime_vram_overhead_bytes
        )
        if min_vram > budget.vram_budget_bytes:
            continue

        for h_spec in hot_candidates:
            # Compute max hot experts once per (trunk, hot) pair since VRAM depends only on (trunk, hot).
            # Cold codec only affects RAM feasibility.
            for c_spec in cold_candidates:
                plan, res = max_hot_experts_for_codecs(
                    reg,
                    budget,
                    trunk_codec=t_spec.name,
                    hot_expert_codec=h_spec.name,
                    cold_expert_codec=c_spec.name,
                    context_tokens=context_tokens,
                    fp8_dsa_kv=fp8_dsa_kv,
                    runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
                    runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
                )
                if plan is None or not res.zero_ssd_feasible:
                    continue

                roof = estimate_roofline_tok_s(
                    reg,
                    plan,
                    res,
                    profile,
                    mtp_k=mtp_k,
                    mtp_accept_rate=mtp_accept_rate,
                )
                # Ranking tuple:
                # 1. Reasoning quality safe first
                # 2. Balanced throughput + trunk/cold precision preference:
                #    prefer higher hot_experts_per_layer, effective_tok_s, and trunk/cold bpw
                safe_flag = 0 if res.reasoning_quality_warning else 1
                # Score rewards hot experts + tok/s + trunk quality (capped near 4.85 bpw)
                quality_bonus = min(t_spec.effective_bpw, 4.85) * 2.0 + min(c_spec.effective_bpw, 4.25) * 1.5
                score = roof.effective_tok_s + quality_bonus + (plan.hot_experts_per_layer * 0.05)
                key = (
                    safe_flag,
                    round(score, 6),
                    plan.hot_experts_per_layer,
                    round(t_spec.effective_bpw, 4),
                    round(c_spec.effective_bpw, 4),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best = OptimizedPlanCandidate(plan=plan, evaluation=res, roofline=roof)

    return best


def operational_checklist() -> List[Dict[str, str]]:
    """Mandatory NemoChonk-Nano operational safety checklist (matching nemochonk_config.hpp)."""
    return [
        {
            "id": "qscale_weight_guard",
            "severity": "CRITICAL",
            "requirement": (
                "Do NOT multiply BF16 trunk weights by qscale_weight. "
                "NemoChonk qscale_weight is an E4M3 grid marker (max|W/scale|==448); "
                "use TrunkScaleMode::E4M3GridRoundOnly or PreConvertedDirect."
            ),
        },
        {
            "id": "sampling_defaults",
            "severity": "HIGH",
            "requirement": (
                "Set top_p=1.0, min_p=0.005, temperature=1.0. "
                "Setting top_p < 1.0 can trigger repetitive or infinite generation loops."
            ),
        },
        {
            "id": "reasoning_max_tokens",
            "severity": "HIGH",
            "requirement": (
                "Set max_tokens >= 4096 (especially at high/max reasoning effort) "
                "to avoid exhausting the token budget inside [THINK]."
            ),
        },
        {
            "id": "dsa_fp8_kv",
            "severity": "MEDIUM",
            "requirement": (
                "Keep FP8 DSA KV + FP8 Indexer enabled (640 B/layer/tok -> 5 KiB/tok -> "
                "exact 5.00 GiB at 1M context)."
            ),
        },
        {
            "id": "zero_ssd_residency",
            "severity": "MEDIUM",
            "requirement": (
                "Enforce 0-SSD spill (ssd_spill_bytes == 0): keep trunk + hot experts + "
                "DSA KV + GDP state in RX 7800 XT VRAM and cold experts in DDR5-5600 RAM."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Serialization & formatting
# ---------------------------------------------------------------------------


def _fmt_ctx(tokens: int) -> str:
    if tokens == 1048576:
        return "1M"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return str(tokens)


def _bytes_to_gib(num_bytes: int) -> float:
    return round(num_bytes / float(GIB), 4)


def build_report_dict(
    reg: QuantCodecRegistry,
    profile: HardwareProfile,
    budget: ResidencyBudget,
    *,
    contexts: Sequence[int],
    trunk_codec: Optional[str] = None,
    hot_expert_codec: Optional[str] = None,
    cold_expert_codec: Optional[str] = None,
    allow_quality_unsafe: bool = False,
    fp8_dsa_kv: bool = True,
    mtp_k: int = 1,
    mtp_accept_rate: float = 0.65,
    runtime_vram_overhead_bytes: int = DEFAULT_RUNTIME_VRAM_OVERHEAD_BYTES,
    runtime_ram_overhead_bytes: int = DEFAULT_RUNTIME_RAM_OVERHEAD_BYTES,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for ctx in contexts:
        cand = find_best_zero_ssd_plan(
            reg,
            profile,
            budget,
            context_tokens=ctx,
            trunk_codec=trunk_codec,
            hot_expert_codec=hot_expert_codec,
            cold_expert_codec=cold_expert_codec,
            allow_quality_unsafe=allow_quality_unsafe,
            fp8_dsa_kv=fp8_dsa_kv,
            mtp_k=mtp_k,
            mtp_accept_rate=mtp_accept_rate,
            runtime_vram_overhead_bytes=runtime_vram_overhead_bytes,
            runtime_ram_overhead_bytes=runtime_ram_overhead_bytes,
        )
        if cand is None:
            kv_per_tok = DSA_FP8_KV_BYTES_PER_TOKEN if fp8_dsa_kv else (DSA_FP8_KV_BYTES_PER_TOKEN * 2)
            rows.append(
                {
                    "context_tokens": ctx,
                    "context_label": _fmt_ctx(ctx),
                    "zero_ssd_feasible": False,
                    "dsa_kv_bytes": ctx * kv_per_tok,
                    "dsa_kv_gib": _bytes_to_gib(ctx * kv_per_tok),
                    "reason": (
                        "No 0-SSD plan fits within VRAM/RAM budget under current constraints"
                        + ("" if allow_quality_unsafe else " (try --allow-quality-unsafe or --custom-quant)")
                    ),
                }
            )
            continue

        p = cand.plan
        ev = cand.evaluation
        rf = cand.roofline
        rows.append(
            {
                "context_tokens": ctx,
                "context_label": _fmt_ctx(ctx),
                "zero_ssd_feasible": ev.zero_ssd_feasible,
                "plan": asdict(p),
                "memory": {
                    "trunk_bytes": ev.trunk_bytes,
                    "trunk_gib": _bytes_to_gib(ev.trunk_bytes),
                    "hot_expert_bytes": ev.hot_expert_bytes,
                    "hot_expert_gib": _bytes_to_gib(ev.hot_expert_bytes),
                    "cold_expert_bytes": ev.cold_expert_bytes,
                    "cold_expert_gib": _bytes_to_gib(ev.cold_expert_bytes),
                    "dsa_kv_bytes": ev.dsa_kv_bytes,
                    "dsa_kv_gib": _bytes_to_gib(ev.dsa_kv_bytes),
                    "gdp_state_bytes": ev.gdp_state_bytes,
                    "gdp_state_gib": _bytes_to_gib(ev.gdp_state_bytes),
                    "total_vram_bytes": ev.total_vram_bytes,
                    "total_vram_gib": _bytes_to_gib(ev.total_vram_bytes),
                    "total_ram_bytes": ev.total_ram_bytes,
                    "total_ram_gib": _bytes_to_gib(ev.total_ram_bytes),
                    "vram_headroom_bytes": ev.vram_headroom_bytes,
                    "vram_headroom_gib": _bytes_to_gib(ev.vram_headroom_bytes),
                    "ram_headroom_bytes": ev.ram_headroom_bytes,
                    "ram_headroom_gib": _bytes_to_gib(ev.ram_headroom_bytes),
                    "ssd_spill_bytes": ev.ssd_spill_bytes,
                },
                "roofline": {
                    "hot_hit_rate": round(rf.hot_hit_rate, 4),
                    "cold_miss_rate": round(rf.cold_miss_rate, 4),
                    "vram_read_bytes_per_tok": rf.vram_read_bytes_per_tok,
                    "ram_read_bytes_per_tok": rf.ram_read_bytes_per_tok,
                    "vram_time_ms": round(rf.vram_time_ms, 3),
                    "ram_time_ms": round(rf.ram_time_ms, 3),
                    "bottleneck": rf.bottleneck,
                    "base_tok_s": round(rf.base_tok_s, 2),
                    "mtp_k": rf.mtp_k,
                    "mtp_accept_rate": rf.mtp_accept_rate,
                    "mtp_speedup": round(rf.mtp_speedup, 3),
                    "effective_tok_s": round(rf.effective_tok_s, 2),
                },
                "reasoning_quality_warning": ev.reasoning_quality_warning,
                "warnings": list(ev.warnings),
            }
        )

    return {
        "model": MODEL_NAME,
        "architecture": {
            "total_params": TOTAL_PARAMS,
            "active_params": ACTIVE_PARAMS,
            "routed_expert_params": ROUTED_EXPERT_PARAMS,
            "trunk_and_shared_params": TRUNK_AND_SHARED_PARAMS,
            "num_sublayers": NUM_SUBLAYERS,
            "num_gdp_layers": NUM_GDP_LAYERS,
            "num_dsa_layers": NUM_DSA_LAYERS,
            "num_moe_layers": NUM_MOE_LAYERS,
            "num_dense_layers": NUM_DENSE_LAYERS,
            "num_mtp_layers": NUM_MTP_LAYERS,
            "moe_num_routed_experts": MOE_NUM_ROUTED_EXPERTS,
            "moe_top_k": MOE_TOP_K,
            "dsa_fp8_kv_bytes_per_token": DSA_FP8_KV_BYTES_PER_TOKEN,
            "gdp_total_state_bytes": GDP_TOTAL_STATE_BYTES,
        },
        "hardware_profile": {
            "name": profile.name,
            "description": profile.description,
            "gpu_name": profile.gpu_name,
            "cpu_name": profile.cpu_name,
            "vram_usable_gib": profile.vram_usable_gib,
            "ram_usable_gib": profile.ram_usable_gib,
            "total_zero_ssd_budget_gib": profile.total_zero_ssd_budget_gib,
            "vram_budget_bytes": budget.vram_budget_bytes,
            "ram_budget_bytes": budget.ram_budget_bytes,
            "vram_bw_gbps": profile.vram_bw_gbps,
            "ram_bw_gbps": profile.ram_bw_gbps,
        },
        "registered_codecs": [
            {
                "name": s.name,
                "block_size": s.block_size,
                "bits_per_weight_x1000": s.bits_per_weight_x1000,
                "scale_bytes_per_block": s.scale_bytes_per_block,
                "effective_bpw": round(s.effective_bpw, 4),
                "reasoning_quality_safe": s.reasoning_quality_safe,
            }
            for s in reg.all_specs()
        ],
        "plans": rows,
        "operational_checklist": operational_checklist(),
    }


def format_human_report(report: Dict[str, Any]) -> str:
    hp = report["hardware_profile"]
    lines: List[str] = []
    lines.append(f"=== {report['model']} | 0-SSD Quantization & RX 7800 XT Roofline Plan ===")
    lines.append(
        f"Profile: {hp['name']} | VRAM: {hp['vram_usable_gib']:.2f} GiB ({hp['vram_bw_gbps']:.0f} GB/s) "
        f"| RAM: {hp['ram_usable_gib']:.2f} GiB ({hp['ram_bw_gbps']:.0f} GB/s) "
        f"| Total 0-SSD Budget: {hp['total_zero_ssd_budget_gib']:.2f} GiB"
    )
    lines.append("")
    header = (
        f"{'Ctx':>5} | {'0-SSD':>5} | {'Trunk':<14} | {'HotExp':<14} | {'ColdExp':<14} | "
        f"{'Hot/512':>7} | {'VRAM GiB':>8} | {'RAM GiB':>7} | {'KV GiB':>6} | "
        f"{'Base t/s':>8} | {'MTP t/s':>7} | {'Warn':>4}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    all_warnings: List[str] = []
    for row in report["plans"]:
        ctx_lbl = row["context_label"]
        if not row["zero_ssd_feasible"]:
            lines.append(
                f"{ctx_lbl:>5} | {'NO':>5} | {'-':<14} | {'-':<14} | {'-':<14} | "
                f"{'-':>7} | {'-':>8} | {'-':>7} | {row['dsa_kv_gib']:>6.2f} | "
                f"{'-':>8} | {'-':>7} | {'FAIL':>4}"
            )
            all_warnings.append(f"[{ctx_lbl}] {row.get('reason', 'Infeasible')}")
            continue
        p = row["plan"]
        m = row["memory"]
        r = row["roofline"]
        warn_flag = "WARN" if row["reasoning_quality_warning"] else "OK"
        lines.append(
            f"{ctx_lbl:>5} | {'YES':>5} | {p['trunk_codec']:<14} | {p['hot_expert_codec']:<14} | "
            f"{p['cold_expert_codec']:<14} | {p['hot_experts_per_layer']:>7d} | "
            f"{m['total_vram_gib']:>8.2f} | {m['total_ram_gib']:>7.2f} | {m['dsa_kv_gib']:>6.2f} | "
            f"{r['base_tok_s']:>8.2f} | {r['effective_tok_s']:>7.2f} | {warn_flag:>4}"
        )
        for w in row.get("warnings", []):
            all_warnings.append(f"[{ctx_lbl}] {w}")

    if all_warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in all_warnings:
            lines.append(f"  - {w}")

    lines.append("")
    lines.append("Operational Checklist:")
    for item in report["operational_checklist"]:
        lines.append(f"  [{item['severity']}] {item['id']}: {item['requirement']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_context_arg(raw: str) -> int:
    tok = raw.strip().upper()
    if not tok:
        raise ValueError("Empty context length")
    if tok.endswith("M"):
        val = _validate_finite_float(float(tok[:-1]), "context", strictly_positive=True)
        out = int(round(val * 1024 * 1024))
    elif tok.endswith("K"):
        val = _validate_finite_float(float(tok[:-1]), "context", strictly_positive=True)
        out = int(round(val * 1024))
    else:
        out = int(tok)
    return _validate_int(out, "context_tokens", min_value=0, max_value=MAX_POSITION_EMBEDDINGS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "0-SSD Future-Proof Quantization Planner & RX 7800 XT Roofline Estimator "
            "for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)."
        )
    )
    parser.add_argument(
        "--profile",
        choices=sorted(BUILTIN_HARDWARE_PROFILES.keys()),
        default="ubuntu_rocm102",
        help="Hardware residency budget profile (default: ubuntu_rocm102).",
    )
    parser.add_argument("--vram-gib", type=float, default=None, help="Override usable VRAM budget in GiB.")
    parser.add_argument("--ram-gib", type=float, default=None, help="Override usable DDR5 RAM budget in GiB.")
    parser.add_argument(
        "--contexts",
        type=str,
        default="32K,128K,256K,512K,1M",
        help="Comma-separated context lengths (e.g. '32K,128K,256K,512K,1M' or '131072').",
    )
    parser.add_argument("--trunk-codec", type=str, default=None, help="Lock trunk codec name.")
    parser.add_argument("--hot-expert-codec", type=str, default=None, help="Lock VRAM hot-expert codec name.")
    parser.add_argument("--cold-expert-codec", type=str, default=None, help="Lock DDR5 cold-expert codec name.")
    parser.add_argument(
        "--custom-quant",
        action="append",
        default=[],
        metavar="NAME:BPW[:BLOCK_SIZE[:SCALE_BYTES[:QUALITY_SAFE]]]",
        help="Register a custom/future quantization codec (repeatable).",
    )
    parser.add_argument(
        "--quant-registry-json",
        type=str,
        default=None,
        help="Path to JSON file defining additional quantization codecs.",
    )
    parser.add_argument(
        "--allow-quality-unsafe",
        action="store_true",
        help="Allow quality-cliff codecs (e.g. IQ2_S/IQ2_XS/IQ2_XXS) in automatic optimization.",
    )
    parser.add_argument(
        "--fp16-dsa-kv",
        action="store_true",
        help="Use FP16 DSA KV (10 KiB/tok) instead of default FP8 DSA KV (5 KiB/tok).",
    )
    parser.add_argument("--mtp-k", type=int, default=1, help="MTP speculative draft depth K (0, 1, 2; default: 1).")
    parser.add_argument(
        "--mtp-accept-rate",
        type=float,
        default=0.65,
        help="Expected MTP token acceptance rate in [0.0, 1.0] (default: 0.65).",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON report.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        profile, budget = resolve_hardware_profile(
            args.profile, vram_gib=args.vram_gib, ram_gib=args.ram_gib
        )
        reg = QuantCodecRegistry()
        if args.quant_registry_json:
            reg.load_json_registry(args.quant_registry_json)
        for spec_str in args.custom_quant:
            reg.register_custom_spec(spec_str)

        contexts = [_parse_context_arg(tok) for tok in args.contexts.split(",") if tok.strip()]
        if not contexts:
            raise ValueError("At least one context length must be provided")

        report = build_report_dict(
            reg,
            profile,
            budget,
            contexts=contexts,
            trunk_codec=args.trunk_codec,
            hot_expert_codec=args.hot_expert_codec,
            cold_expert_codec=args.cold_expert_codec,
            allow_quality_unsafe=args.allow_quality_unsafe,
            fp8_dsa_kv=not args.fp16_dsa_kv,
            mtp_k=args.mtp_k,
            mtp_accept_rate=args.mtp_accept_rate,
        )
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        print(format_human_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
