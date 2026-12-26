"""Conservative T3-1 profile selection. Read-only; never changes GPU visibility."""
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys

DISPLAY_CAP_MIB = 15360
HEADLESS_CAP_MIB = 15872
STRIPPED_ENV_KEYS = frozenset({
    "GPU_MAX_HW_QUEUES",
    "HSA_OVERRIDE_GFX_VERSION",
    "AMD_SERIALIZE_KERNEL",
    "AMD_SERIALIZE_COPY",
    "HIP_LAUNCH_BLOCKING",
})
_RX7800XT_NAME_RE = re.compile(rb"(?:AMD )?Radeon RX 7800 XT", re.I)
_CARD_RE = re.compile(r"card[0-9]+")
_PCI_BDF_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
_WRITEBACK_RE = re.compile(r"-writeback-[0-9]+$", re.I)
_AMD_IGPU_DEVICE_IDS = frozenset({"0x164e", "0x13c0"})


def _load_hip_lib():
    last_err = None
    for candidate in ("libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"):
        try:
            return ctypes.CDLL(candidate)
        except OSError as exc:
            last_err = exc
    raise last_err


def _query_hip_zero():
    # Match strata's visible ordinal, not a DRM card number or a rocminfo agent
    # number. Stay out of the benchmark process: the HIP runtime can retain VRAM.
    hip = _load_hip_lib()
    hip.hipDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    hip.hipDeviceGetName.restype = ctypes.c_int
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    hip.hipDeviceGetPCIBusId.restype = ctypes.c_int
    name, pci = ctypes.create_string_buffer(256), ctypes.create_string_buffer(32)
    if (hip.hipDeviceGetName(name, len(name), 0) == 0
            and _RX7800XT_NAME_RE.fullmatch(name.value.strip())
            and hip.hipDeviceGetPCIBusId(pci, len(pci), 0) == 0):
        return pci.value.decode("ascii").strip().lower()
    return ""


def hip_zero():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("STRATA_") and k not in STRIPPED_ENV_KEYS}
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--hip-zero"],
                          capture_output=True, text=True, env=env, timeout=8, check=False)
    out = proc.stdout.strip().lower() if proc.returncode == 0 else ""
    return out or None


def _read(path):
    return path.read_text(encoding="ascii").strip().lower()


def _ports(card):
    # In /sys/class/drm the card is a symlink and connectors appear both
    # beneath it and as sibling symlinks. A partial view must not hide a port.
    # Ignore Linux DRM virtual Writeback-* connectors (always status="unknown").
    pattern = re.compile(re.escape(card.name) + r"-.+")
    paths = {p.resolve(strict=True) for root in (card, card.parent)
             for p in root.iterdir()
             if pattern.fullmatch(p.name) and not _WRITEBACK_RE.search(p.name)}
    return [(_read(p / "status"), _read(p / "enabled")) for p in paths]


def detect(drm=Path("/sys/class/drm")):
    def fallback(reason):
        return {"cap_mib": DISPLAY_CAP_MIB, "reason": reason}

    try:
        cards = [p for p in drm.iterdir() if _CARD_RE.fullmatch(p.name)
                 and _read(p / "device/vendor") == "0x1002"]
        rx = [p for p in cards if _read(p / "device/device") == "0x747e"]
        igpu = [p for p in cards if _read(p / "device/device") in _AMD_IGPU_DEVICE_IDS]
        if len(rx) != 1 or len(igpu) != 1:
            return fallback("expected one Navi 32 and one Raphael/Granite-Ridge iGPU")
        dev = rx[0] / "device"
        if _read(dev / "boot_vga") != "0" or int(_read(dev / "mem_info_vram_total")) < (HEADLESS_CAP_MIB << 20):
            return fallback("boot VGA or insufficient VRAM")
        ports = _ports(rx[0])
        if not ports or any(p != ("disconnected", "disabled") for p in ports):
            return fallback("dGPU display active, attached or unknown")
        if ("connected", "enabled") not in _ports(igpu[0]):
            return fallback("no active iGPU display")
        pci = dev.resolve(strict=True).name.lower()
        if not _PCI_BDF_RE.fullmatch(pci) or hip_zero() != pci:
            return fallback("visible HIP device 0 not confirmed as this RX 7800 XT")
        return {"cap_mib": HEADLESS_CAP_MIB, "reason": "iGPU display active; RX 7800 XT headless", "pci": pci}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return fallback("incomplete DRM or HIP information")


if __name__ == "__main__":
    if sys.argv[1:] == ["--hip-zero"]:
        try:
            print(_query_hip_zero())
        except (OSError, AttributeError, ValueError):
            sys.exit(1)
    else:
        print(detect()["cap_mib"])
