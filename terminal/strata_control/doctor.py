"""Read-only inventory of the components a saved run config needs."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from strata_control import sysinfo
import re
import shutil
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

from strata_control.profiles import read_run_config


PATH_FLAGS = {
    "--pack": "directory",
    "--native": "file",
    "--ple-gguf": "file",
    "--expert-profile": "file",
    "--mtp": "directory",
    "--control-vector-scaled": "file_with_scale",
}
MONITOR_TEXTUAL_VERSION = "8.2.8"


_COMPONENT_PATH_RE = (
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]shapes[/\\](?P<shape>[^/\\]+)[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]control)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
)


def _active_component_folder(root: Path) -> Path | None:
    try:
        data = json.loads((root / "active.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        for key in ("version", "active", "current", "primary"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                cand = root / val.strip()
                if cand.is_dir():
                    return cand
    return None


def _newest_component_folders(root: Path, *, prefer_backend: str | None = None) -> list[Path]:
    if not root.is_dir():
        return []
    try:
        from strata_control import engine_component
        ver_key = engine_component._version_key
    except Exception:                                    # noqa: BLE001
        ver_key = lambda s: (s,)                         # noqa: E731
    dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    backend = (prefer_backend or "").strip().lower()
    dirs.sort(key=lambda p: (bool(backend and backend in p.name.lower()), ver_key(p.name)), reverse=True)
    return dirs


def _rebase_component_path(raw: str, cfg: dict, active_engine_dir: Path | None = None) -> Path | None:
    """Resolve a path pointing into a pruned `components/engine/<ver>`, `components/shapes/<shape>/engine/<ver>`,
    or `components/control/<ver>` folder against the currently installed active component (#4891)."""
    if not isinstance(raw, str) or not raw:
        return None
    for idx, pattern in enumerate(_COMPONENT_PATH_RE):
        match = pattern.match(raw)
        if not match:
            continue
        root = Path(match.group("root"))
        rest = (match.group("rest") or "").lstrip("/\\")
        candidates: list[Path] = []
        if idx in (0, 1):                                # engine or shape engine
            if active_engine_dir is not None and active_engine_dir.is_dir():
                candidates.append(active_engine_dir)
            exe_raw = cfg.get("exe")
            if isinstance(exe_raw, str) and exe_raw:
                try:
                    from strata_control import engine_component
                    if engine_component.is_reference(exe_raw):
                        expanded = Path(engine_component.expand(exe_raw, cfg, full=False))
                        if expanded.parent.is_dir():
                            candidates.append(expanded.parent)
                except Exception:                        # noqa: BLE001
                    pass
            active = _active_component_folder(root)
            if active is not None:
                candidates.append(active)
            candidates.extend(_newest_component_folders(root, prefer_backend=cfg.get("backend")))
        else:                                            # control
            active = _active_component_folder(root)
            if active is not None:
                candidates.append(active)
            candidates.extend(_newest_component_folders(root))
            env_ctl = os.environ.get("STRATA_CONTROL_DIR")
            if env_ctl:
                p = Path(env_ctl)
                if p.is_dir():
                    candidates.append(p)
            here = Path(__file__).resolve().parents[1]
            if here.is_dir():
                candidates.append(here)
        seen: set[Path] = set()
        for base in candidates:
            if base in seen:
                continue
            seen.add(base)
            target = (base / rest) if rest else base
            if target.exists():
                return target
    return None


def _location(raw: str, cfg: dict, config_path: Path, *, active_engine_dir: Path | None = None) -> Path:
    from strata_control import engine_component
    if engine_component.is_reference(raw):
        try:
            return Path(engine_component.expand(raw, cfg, full=False))
        except engine_component.EngineMissing:
            return engine_component.engine_dir() / "(no engine for this PC)"     # reported as missing
    value = Path(raw).expanduser()
    if value.is_absolute():
        if not value.exists():
            rebased = _rebase_component_path(raw, cfg, active_engine_dir)
            if rebased is not None:
                return rebased
        return value
    cwd = cfg.get("cwd")
    if isinstance(cwd, str) and cwd:
        base = Path(cwd)
        if not base.exists():
            rebased_cwd = _rebase_component_path(cwd, cfg, active_engine_dir)
            if rebased_cwd is not None:
                base = rebased_cwd
    else:
        base = config_path.parent
    joined = base / value
    if not joined.exists():
        rebased = _rebase_component_path(str(joined), cfg, active_engine_dir)
        if rebased is not None:
            return rebased
    return joined


def _engine_integrity_failure(raw: str, cfg: dict) -> tuple[Path | None, str | None]:
    """(the installed engine's folder, the sentence `strata components engine` says) when the run config names the engine by reference and an installed package
    failed its integrity check (a changed file, a signature by a key this PC does not trust); (None, None) otherwise. Never raises."""
    try:
        from strata_control import engine_component
        if not engine_component.is_reference(raw):
            return None, None
        try:
            engine_component.expand(raw, cfg, full=False)
        except engine_component.EngineIntegrityError as exc:
            found, _ = engine_component.scan(exc.root)
            folder = max(found, key=lambda item: engine_component._version_key(item.version)).root if found else None
            return folder, str(exc)
    except Exception:                                    # noqa: BLE001 - the plain "missing" row stays
        pass
    return None, None


def _drafter_is_dflash2(cfg: dict) -> bool:
    """Does this run config's drafting choice mean DFlash2 on this computer (Auto included)? Never raises."""
    try:
        from strata_control import drafting
        backend, archs = drafting.hardware_for(cfg.get("backend"))   # #5109: the config's card family on a mixed NVIDIA + AMD computer
        return cfg.get("mtp") is not False and drafting.choice_of(cfg.get("drafting"), model_name=cfg.get("model_name"), backend=backend, archs=archs) == "dflash2"
    except Exception:                                    # noqa: BLE001 - unknown means the MTP, which stays required
        return False


def _drafter_needs_mtp(cfg: dict) -> bool:
    """Will a start of this run config load the MTP layer? Not when the saved Drafting choice is Off, and not when the choice means DFlash2 (Auto
    included). Only then is the --mtp folder a required file (0.2.15 release test: an app model saved with Off and no MTP folder was reported as missing
    "rt" after a restart and could not load). A config that switched the layer off by hand ("mtp": false) is unchanged. Never raises; unknown keeps it
    required."""
    try:
        from strata_control import drafting
        if drafting.normalize(cfg.get("drafting")) == "off":
            return False
    except Exception:                                    # noqa: BLE001 - unknown: decided below
        pass
    return not _drafter_is_dflash2(cfg)


def _item(name: str, path: Path, kind: str, *, required: bool = True) -> dict:
    try:
        if kind == "file":
            valid = path.is_file() and path.stat().st_size > 0
        else:
            valid = path.is_dir()
    except OSError:
        valid = False
    return {"name": name, "status": "ok" if valid else ("missing" if required else "optional_missing"),
            "path": str(path), "kind": kind, "required": required}


def _selected_indices(value: object) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts: object = value.split(",")
    elif isinstance(value, list):
        parts = value
    else:
        parts = [value]
    if not isinstance(parts, list) or not 1 <= len(parts) <= 64:
        raise ValueError("GPU selection must contain 1..64 numeric device indices")
    result = []
    for part in parts:
        if type(part) is int and 0 <= part <= 1023:
            result.append(part)
        elif isinstance(part, str) and re.fullmatch(r"[0-9]{1,4}", part.strip()) and int(part) <= 1023:
            result.append(int(part))
        else:
            raise ValueError("GPU selection must contain numeric device indices")
    if len(set(result)) != len(result):
        raise ValueError("GPU selection repeats a device index")
    return result


def _nvidia_cards() -> tuple[list[dict] | None, str | None]:
    """One bounded, read-only host query. It does not establish engine compatibility."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None, "nvidia-smi is not installed or is not on PATH"
    try:
        result = subprocess.run(
            [tool, "--query-gpu=index,name,uuid,memory.total,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None, "nvidia-smi could not complete within five seconds"
    if result.returncode != 0:
        return None, "nvidia-smi returned an error"
    if len(result.stdout) > 65536:
        return None, "nvidia-smi output exceeded the size limit"
    cards = []
    try:
        for row in csv.reader(io.StringIO(result.stdout)):
            if not row or all(not part.strip() for part in row):
                continue
            if len(row) != 5 or len(cards) >= 64:
                raise ValueError("invalid field count")
            index_raw, name, uuid, memory_raw, driver = [part.strip() for part in row]
            unified = memory_raw == "[N/A]" and sysinfo.machine().lower() in ("aarch64", "arm64")   # a DGX Spark's GB10: no separate graphics memory
            if not (re.fullmatch(r"[0-9]{1,4}", index_raw)
                    and (unified or re.fullmatch(r"[0-9]{1,9}", memory_raw))
                    and 0 <= int(index_raw) <= 1023 and (unified or int(memory_raw) > 0)
                    and 1 <= len(name) <= 128 and 1 <= len(uuid) <= 128
                    and 1 <= len(driver) <= 64
                    and all(part.isprintable() for part in (name, uuid, driver))):
                raise ValueError("invalid card fields")
            cards.append({"index": int(index_raw), "name": name, "uuid": uuid,
                          "memory_mib": None if unified else int(memory_raw), "driver_version": driver})
    except (csv.Error, ValueError):
        return None, "nvidia-smi returned an unrecognized card list"
    if not cards or len({card["index"] for card in cards}) != len(cards):
        return None, "nvidia-smi returned no cards or duplicate device indices"
    return cards, None


def _parse_vram_mib(value: object, unit: str = "") -> int | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(str(value).strip())
    except ValueError:
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    u = unit.strip().upper()
    if u in ("GB", "GIB"):
        return int(round(num * 1024))
    if u in ("B", "BYTES"):
        return int(num // (1024 * 1024)) or None
    if u in ("KB", "KIB"):
        return int(num // 1024) or None
    return int(round(num))


def _rocm_cards_from_amd_smi(tool: str) -> tuple[list[dict] | None, str | None]:
    try:
        result = subprocess.run(
            [tool, "static", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None, "amd-smi could not complete within five seconds"
    if result.returncode != 0:
        return None, "amd-smi returned an error"
    if len(result.stdout) > 65536:
        return None, "amd-smi output exceeded the size limit"
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None, "amd-smi returned invalid JSON"
    entries = data.get("gpu_data") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return None, "amd-smi returned an unrecognized card list"
    cards = []
    for pos, entry in enumerate(entries):
        if not isinstance(entry, dict) or len(cards) >= 64:
            continue
        raw_idx = entry.get("gpu", pos)
        if not isinstance(raw_idx, int) or isinstance(raw_idx, bool) or not 0 <= raw_idx <= 1023:
            continue
        asic = entry.get("asic") if isinstance(entry.get("asic"), dict) else {}
        vram = entry.get("vram") if isinstance(entry.get("vram"), dict) else {}
        drv = entry.get("driver") if isinstance(entry.get("driver"), dict) else {}
        name = str(asic.get("market_name") or asic.get("asic_name") or asic.get("subsystem_name") or "AMD GPU").strip()[:128]
        uuid = str(asic.get("guid") or asic.get("uuid") or entry.get("bdf") or f"amd-{raw_idx}").strip()[:128]
        driver = str(drv.get("version") or "rocm").strip()[:64]
        vram_size = vram.get("size")
        if isinstance(vram_size, dict):
            mem_mib = _parse_vram_mib(vram_size.get("value"), str(vram_size.get("unit") or "MB"))
        else:
            mem_mib = _parse_vram_mib(vram_size, "MB") if vram_size is not None else None
        cards.append({"index": raw_idx, "name": name or "AMD GPU", "uuid": uuid or f"amd-{raw_idx}",
                      "memory_mib": mem_mib, "driver_version": driver or "rocm"})
    if not cards or len({c["index"] for c in cards}) != len(cards):
        return None, "amd-smi returned no cards or duplicate device indices"
    return cards, None


def _rocm_cards_from_rocm_smi(tool: str) -> tuple[list[dict] | None, str | None]:
    try:
        result = subprocess.run(
            [tool, "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None, "rocm-smi could not complete within five seconds"
    if result.returncode != 0:
        return None, "rocm-smi returned an error"
    if len(result.stdout) > 65536:
        return None, "rocm-smi output exceeded the size limit"
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None, "rocm-smi returned invalid JSON"
    if not isinstance(data, dict):
        return None, "rocm-smi returned an unrecognized card list"
    parsed_entries = []
    for key, entry in data.items():
        if not isinstance(entry, dict):
            continue
        m = re.fullmatch(r"card([0-9]{1,4})", str(key).strip().lower())
        if not m:
            continue
        parsed_entries.append((int(m.group(1)), entry))
    parsed_entries.sort(key=lambda item: item[0])
    cards = []
    for idx, entry in parsed_entries:
        if len(cards) >= 64:
            break
        if not 0 <= idx <= 1023:
            continue
        name = str(entry.get("Card Series") or entry.get("Card Model") or entry.get("Marketing Name") or "AMD GPU").strip()[:128]
        uuid = str(entry.get("Unique ID") or entry.get("Serial Number") or f"amd-{idx}").strip()[:128]
        vram_raw = entry.get("VRAM Total Memory (B)")
        mem_mib = _parse_vram_mib(vram_raw, "B") if vram_raw is not None else None
        cards.append({"index": idx, "name": name or "AMD GPU", "uuid": uuid or f"amd-{idx}",
                      "memory_mib": mem_mib, "driver_version": "rocm"})
    if not cards or len({c["index"] for c in cards}) != len(cards):
        return None, "rocm-smi returned no cards or duplicate device indices"
    return cards, None


def _rocm_cards_from_sysfs(sysfs_root: str = "/sys/class/drm") -> tuple[list[dict] | None, str | None]:
    if not sys.platform.startswith("linux"):
        return None, "AMD sysfs inventory is only available on Linux"
    try:
        entries = sorted(Path(sysfs_root).glob("card[0-9]*"), key=lambda p: (len(p.name), p.name))
    except OSError:
        return None, "could not read /sys/class/drm"
    driver_ver = "amdgpu"
    try:
        ver_text = Path("/sys/module/amdgpu/version").read_text(encoding="utf-8", errors="replace").strip()
        if ver_text:
            driver_ver = ver_text[:64]
    except OSError:
        pass
    cards = []
    for card in entries:
        if "-" in card.name or len(cards) >= 64:
            continue
        dev = card / "device"
        try:
            if (dev / "vendor").read_text(encoding="utf-8", errors="replace").strip().lower() != "0x1002":
                continue
        except OSError:
            continue
        mem_mib: int | None = None
        try:
            vram_bytes = int((dev / "mem_info_vram_total").read_text(encoding="utf-8", errors="replace").strip(), 0)
            if vram_bytes > 0:
                mem_mib = vram_bytes // (1024 * 1024)
        except (OSError, ValueError):
            pass
        name = "AMD GPU"
        for fname in ("product_name", "device"):
            try:
                txt = (dev / fname).read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    name = txt[:128]
                    break
            except OSError:
                continue
        uuid = f"amd-{len(cards)}"
        try:
            uid = (dev / "unique_id").read_text(encoding="utf-8", errors="replace").strip()
            if uid:
                uuid = uid[:128]
        except OSError:
            pass
        cards.append({"index": len(cards), "name": name, "uuid": uuid,
                      "memory_mib": mem_mib, "driver_version": driver_ver})
    if not cards:
        return None, "no AMD GPUs found in /sys/class/drm"
    return cards, None


def _rocm_cards() -> tuple[list[dict] | None, str | None]:
    """Bounded, read-only AMD ROCm host query via amd-smi, rocm-smi, or Linux sysfs."""
    last_reason = "neither amd-smi nor rocm-smi is installed or on PATH"
    amd_smi = shutil.which("amd-smi")
    if amd_smi is not None:
        cards, reason = _rocm_cards_from_amd_smi(amd_smi)
        if cards is not None:
            return cards, None
        last_reason = reason or last_reason
    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi is not None:
        cards, reason = _rocm_cards_from_rocm_smi(rocm_smi)
        if cards is not None:
            return cards, None
        last_reason = reason or last_reason
    cards, reason = _rocm_cards_from_sysfs()
    if cards is not None:
        return cards, None
    return None, last_reason if (amd_smi or rocm_smi) else (reason or last_reason)


def _coexisting_gpu_info(primary_vendor: str) -> tuple[list[dict], list[dict]]:
    """Detect secondary-vendor GPUs in heterogeneous multi-GPU hosts (e.g. RX 7800 XT + RTX 3060)."""
    other_cards, _ = _nvidia_cards() if primary_vendor == "amd" else _rocm_cards()
    if not other_cards:
        return [], []
    other_label = "NVIDIA" if primary_vendor == "amd" else "AMD ROCm"
    total_mib = sum(c["memory_mib"] for c in other_cards if isinstance(c.get("memory_mib"), int))
    summary = ", ".join(f"{c['name']} ({c['memory_mib']} MiB)" if isinstance(c.get("memory_mib"), int) else c["name"] for c in other_cards)
    msg = f"coexisting {other_label} GPU(s) detected: {summary}" + (f" (total {total_mib} MiB)" if total_mib > 0 else "")
    return other_cards, [{"code": "HETEROGENEOUS_MULTI_GPU", "severity": "info", "message": msg}]


def _live_probe(cfg: dict, backend: str) -> tuple[dict, list[dict]]:
    try:
        selected = _selected_indices(cfg.get("gpu"))
    except ValueError as exc:
        return ({"status": "invalid_selection", "selected_indices": None, "cards": []},
                [{"code": "GPU_SELECTION_INVALID", "severity": "error", "message": str(exc)}])
    if backend == "cpu" and selected is None:
        return {"status": "not_applicable", "selected_indices": None, "cards": []}, []
    if backend == "hip":
        cards, reason = _rocm_cards()
        if cards is None:
            return ({"status": "unavailable", "selected_indices": selected, "cards": [], "reason": reason},
                    [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": "error", "message": reason}])
        available = {card["index"] for card in cards}
        missing = [index for index in selected or [] if index not in available]
        issues = ([{"code": "GPU_NOT_VISIBLE", "severity": "error", "message":
                    "selected AMD ROCm device indices are not visible: " + ", ".join(map(str, missing))}]
                  if missing else [])
        other_cards, hetero_issues = _coexisting_gpu_info("amd")
        issues.extend(hetero_issues)
        probe = {"status": "missing_selected" if missing else ("ok" if selected is not None else "selection_unverified"),
                 "selected_indices": selected, "cards": cards,
                 "scope": "host AMD ROCm card inventory only; engine execution, ROCm compatibility and topology unverified"}
        if other_cards:
            probe["coexisting_cards"] = other_cards
        return probe, issues
    if backend not in ("cuda", "cuda_or_cpu_unverified", "cpu"):
        return ({"status": "unverified", "selected_indices": selected, "cards": [],
                 "reason": f"{backend} device numbering needs a qualified live probe"},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": "error", "message":
                  f"{backend} device/driver verification is not implemented for this command"}])
    cards, reason = _nvidia_cards()
    if cards is None:
        severity = "error" if selected is not None or backend == "cuda" else "warning"
        return ({"status": "unavailable", "selected_indices": selected, "cards": [], "reason": reason},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": severity, "message": reason}])
    available = {card["index"] for card in cards}
    missing = [index for index in selected or [] if index not in available]
    issues = ([{"code": "GPU_NOT_VISIBLE", "severity": "error", "message":
                "selected NVIDIA device indices are not visible: " + ", ".join(map(str, missing))}]
              if missing else [])
    other_cards, hetero_issues = _coexisting_gpu_info("nvidia")
    issues.extend(hetero_issues)
    probe = {"status": "missing_selected" if missing else ("ok" if selected is not None else "selection_unverified"),
             "selected_indices": selected, "cards": cards,
             "scope": "host card inventory only; engine execution, CUDA compatibility and topology unverified"}
    if other_cards:
        probe["coexisting_cards"] = other_cards
    return probe, issues


def inspect(config_path: Path | None, *, profile_id: str | None = None, live: bool = False) -> dict:
    report = {"schema_version": 1, "profile": profile_id, "source_config": str(config_path) if config_path else None,
              "components": [], "issues": [], "backend": None, "devices_selected": None,
              "live_gpu_probe": None}
    components: list[dict] = report["components"]
    if config_path is None:
        report["issues"].append({"code": "PROFILE_NOT_SELECTED", "severity": "info",
                                 "message": "select a run config or saved profile for model-specific checks"})
        components.append({"name": "terminal_cli", "status": "ok", "kind": "python_module", "required": True})
        components.append(_monitor_component())
        if live:
            report["issues"].append({"code": "PROFILE_NOT_SELECTED_FOR_LIVE_PROBE", "severity": "error",
                                     "message": "select a profile to compare its chosen devices with the host"})
        report["ok"] = not live
        return report

    cfg = read_run_config(config_path)
    report["backend"] = cfg.get("backend") or "cuda_or_cpu_unverified"
    report["devices_selected"] = cfg.get("gpu")
    exe = _location(cfg["exe"], cfg, config_path)
    active_engine_dir = exe.parent if exe.is_file() else None
    components.append(_item("engine", exe, "file"))
    if components[-1]["status"] != "ok":                 # an installed engine that failed its integrity check is not "no engine for this PC": the same sentence and reason as `strata components engine`
        folder, why = _engine_integrity_failure(cfg["exe"], cfg)
        if why:
            components[-1]["reason"] = why
            if folder is not None:
                components[-1]["path"] = str(folder)
    if components[-1]["status"] == "ok" and os.name != "nt" and not os.access(exe, os.X_OK):
        components[-1]["status"] = "invalid"
        components[-1]["reason"] = "engine file is not executable"
    try:                                                 # (#5114) a local build added with `strata components add-build`: said, never hidden
        from strata_control import engine_component as _ec
        if _ec.read_manifest(exe.parent).local:
            components[-1]["local_build"] = True
            report["issues"].append({"code": "LOCAL_ENGINE_BUILD", "severity": "info",
                                     "message": "the engine is a local build from this computer, not signed by Strata "
                                                "(`strata components use newest` goes back to the released engines)"})
    except Exception:                                    # noqa: BLE001
        pass
    build = exe.parent / "BUILD.json"
    if build.is_file():
        try:
            value = json.loads(build.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                components[-1]["version"] = value.get("version")
        except (OSError, ValueError):
            components[-1]["build_metadata"] = "invalid"
    else:
        components[-1]["build_metadata"] = "unavailable"

    tokenizer = _location(cfg["tokenizer"], cfg, config_path, active_engine_dir=active_engine_dir)
    for child in ("vocab.json", "merges.txt", "token_type.json"):
        components.append(_item(f"tokenizer/{child}", tokenizer / child, "file"))

    args = cfg.get("args") or []
    for index, arg in enumerate(args):
        kind = PATH_FLAGS.get(arg)
        if kind is None:
            continue
        if index + 1 >= len(args):
            components.append({"name": arg, "status": "invalid", "kind": kind,
                               "required": True, "reason": "missing argument value"})
            continue
        raw = args[index + 1]
        if arg == "--mtp" and str(raw).isdigit():
            continue                                    # Qwen3.6: --mtp 2 is the draft depth, not a folder (#3298)
        if kind == "file_with_scale":
            candidate, separator, scale = raw.rpartition(":")
            if separator:
                try:
                    float(scale)
                    raw = candidate
                except ValueError:
                    pass
            kind = "file"
        # The MTP layer is one of two drafters, never both: a model whose drafter is DFlash2, or Off, has no layer on disk, and the run config keeps `--mtp <folder>`
        # for a later switch to the MTP. Its absence then does not make the model unusable (strata_control/drafting.py loads the drafter that is there).
        components.append(_item(arg.lstrip("-"), _location(raw, cfg, config_path, active_engine_dir=active_engine_dir), kind, required=not (arg == "--mtp" and not _drafter_needs_mtp(cfg))))

    vision = cfg.get("vision")
    if isinstance(vision, dict):
        for key in ("exe", "mmproj", "model"):
            raw = vision.get(key)
            if isinstance(raw, str) and raw:
                components.append(_item(f"vision/{key}", _location(raw, cfg, config_path, active_engine_dir=active_engine_dir), "file"))
            else:
                components.append({"name": f"vision/{key}", "status": "invalid", "kind": "file",
                                   "required": True, "reason": "missing path"})
    elif str(cfg.get("arch") or "").lower() in ("hy4flash", "inkling2_loop") and "--vision" in args:
        vi = args.index("--vision")
        if vi + 1 < len(args) and isinstance(args[vi + 1], str) and args[vi + 1] and not args[vi + 1].startswith("--"):
            components.append(_item("vision/mmproj", _location(args[vi + 1], cfg, config_path, active_engine_dir=active_engine_dir), "file"))

    components.append(_monitor_component())
    if cfg.get("backend") == "hip":
        driver_tool = shutil.which("amd-smi") or shutil.which("rocm-smi") or shutil.which("rocminfo")
    else:
        driver_tool = shutil.which("nvidia-smi")
    components.append({"name": "gpu_driver_probe", "status": "unverified", "kind": "external_tool",
                       "required": False, "tool": driver_tool,
                       "reason": "device/driver compatibility needs a live probe on the target host"})
    for item in components:
        if item["status"] in ("missing", "invalid") and item["required"]:
            report["issues"].append({"code": "COMPONENT_" + item["status"].upper(), "severity": "error",
                                     "component": item["name"], "message": item.get("reason") or "required component unavailable"})
    access = _device_access_issue(cfg.get("backend"))
    if access:
        report["issues"].append(access)
    cpu_pack = _cpu_pack_issue(cfg, config_path)
    if cpu_pack:
        report["issues"].append(cpu_pack)
    if live:
        report["live_gpu_probe"], live_issues = _live_probe(cfg, report["backend"])
        report["issues"].extend(live_issues)
    report["ok"] = not any(issue["severity"] == "error" for issue in report["issues"])
    report["integrity"] = "unverified_no_manifest_hashes"
    return report


def _device_access_issue(backend: str | None, dev_root: str = "/dev") -> dict | None:
    """Linux Intel (SYCL) and AMD (HIP) open the card through /dev/dri/renderD* (and /dev/kfd): a user outside the `render`
    group gets "No device of requested type available" from the engine, which names nothing to fix. None when it is fine,
    cannot apply (other OS, other backend) or there is no such device node at all."""
    if backend not in ("sycl", "hip") or not sys.platform.startswith("linux"):
        return None
    render_nodes = sorted(Path(dev_root, "dri").glob("renderD*"))
    blocked: list[Path] = []
    if render_nodes and not any(os.access(node, os.R_OK | os.W_OK) for node in render_nodes):
        blocked.extend(render_nodes)
    if backend == "hip":
        kfd = Path(dev_root, "kfd")
        if kfd.exists() and not os.access(kfd, os.R_OK | os.W_OK):
            blocked.append(kfd)
    if not blocked:
        return None
    return {"code": "GPU_DEVICE_ACCESS", "severity": "warning",
            "message": f"this user cannot open {', '.join(str(n) for n in blocked)}; the {backend} engine will not see the card. "
                       "Add the user to the `render` group (and `video` for some distributions), then log in again"}


AVX512_FULL = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"}   # what the Q2_0 pack's CPU kernel uses


def _cpu_flags(cpuinfo: str = "/proc/cpuinfo") -> set[str] | None:
    """The CPU feature flags on Linux; None where they cannot be read (other OS, no /proc)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        for line in Path(cpuinfo).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                return set(line.partition(":")[2].split())
    except OSError:
        return None
    return None


def _cpu_pack_issue(cfg: dict, config_path: Path, cpuinfo: str = "/proc/cpuinfo") -> dict | None:
    """The canonical Q2_0 pack (a --pack folder with index.txt and no native_experts.txt) has an AVX-512 CPU kernel; the engine stops at
    start on any other CPU with "this CPU cannot run the expert kernel". An i-quant, NVFP4 or Unsloth pack (native_experts.txt) runs on AVX2
    CPUs. None when it is fine, cannot apply (a pack of another engine, a CPU whose flags cannot be read) or there is no such pack."""
    args = cfg.get("args") or []
    if not isinstance(args, (list, tuple)):
        return None
    try:
        pack_idx = args.index("--pack")
    except ValueError:
        return None
    if pack_idx + 1 >= len(args):
        return None
    pack = _location(args[pack_idx + 1], cfg, config_path)
    if not (pack / "index.txt").is_file() or (pack / "native_experts.txt").exists() or (pack / "ds4.txt").exists():
        return None
    flags = _cpu_flags(cpuinfo)
    if flags is None or AVX512_FULL <= flags:
        return None
    return {"code": "CPU_PACK_NEEDS_AVX512", "severity": "warning",
            "message": f"{pack} is the pack for CPUs with AVX-512 (it has no native_experts.txt), and this CPU has no AVX-512 (Ryzen 3000-5000 and "
                       "Intel Core 12th-14th generation do not): the engine will stop at start. Run `strata setup` again; on this CPU it builds "
                       "the pack that runs on AVX2"}


def _monitor_component() -> dict:
    component = {"name": "monitor_tui", "kind": "python_module", "required": False,
                 "expected_version": MONITOR_TEXTUAL_VERSION}
    try:
        found = util.find_spec("textual")
    except (ImportError, ValueError):
        found = None
    if found is None:
        return {**component, "status": "optional_missing",
                "reason": "install the optional monitor dependency from requirements-monitor.txt"}
    try:
        version = metadata.version("textual")
    except metadata.PackageNotFoundError:
        return {**component, "status": "unverified",
                "reason": "Textual module is present but its installed version is unavailable"}
    if version != MONITOR_TEXTUAL_VERSION:
        return {**component, "status": "unverified", "version": version,
                "reason": f"interactive monitor was qualified with Textual {MONITOR_TEXTUAL_VERSION}"}
    return {**component, "status": "ok", "version": version,
            "check": "package_version_only"}
