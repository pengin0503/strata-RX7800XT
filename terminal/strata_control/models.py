"""Bounded, read-only discovery of setup-written local model run configs.

The setup installer writes strata-*.json beside setup.py. A configured model is
not automatically a compatible or loadable model: component presence and native
engine compatibility are reported separately.

Finding an existing install: a terminal archive is a new folder with no run configs in it. The places where Strata
installs keep run configs (the Terminal's own folder, the folders earlier installs remembered in the user's settings file,
and the desktop app's install folder, which the Terminal shares) are searched read-only by strata_control/discovery.py,
the same function the launch screens use; the first place that has any is the main one. Nothing is copied or moved:
the configs name their engine and model files by absolute path, so the old install and its data folder keep
serving the models.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
import struct
import sys
from collections import deque
from functools import lru_cache
from itertools import islice
from pathlib import Path

from strata_control import custom_models, discovery, strata_manifest
from strata_control.doctor import inspect as inspect_components
from strata_control import gguf_preflight, hy4_flash
from strata_control.gguf_preflight import inspect_metadata, real_model_file
from strata_control.profiles import ProfileError


ROOT = Path(__file__).resolve().parents[1]
# a dot is allowed inside the name (DeepSeek-V4.1-Flash: "deepseek-v4.1-flash-ist-das-2.00bpw"), never two in a row and never first
MODEL_ID = re.compile(r"[a-z0-9](?:[a-z0-9_-]|\.(?!\.)){0,127}\Z")
MAX_CONFIG_BYTES = 1024 * 1024
MAX_CONFIGS = 128
MAX_IMPORT_SHARDS = 99999  # five decimal digits in the GGUF split filename
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf\Z", re.I)
INKLING_ARCHS = frozenset({"inkling2", "inkling2_loop"})
PLAMO3_ARCHS = frozenset({"plamo3"})
STRATA_MAGIC = b"STRATA\x00\x01"
SUPPORTED_SELECTIONS = frozenset({"qwen/Q2_0", "qwen/IQ2_XS", "qwen/IQ3_XXS", "qwen/IQ3_S",
                                   "swift/IQ2_XS", "swift/IQ3_XXS", "swift/IQ3_S", "coder/IQ1_M",
                                   "unsloth/UD-IQ4_XS", "unsloth/UD-Q4_K_XL", "unsloth/UD-Q5_K_XL", "unsloth/UD-Q6_K_XL",
                                   # round 0214: Unsloth's v3.1 sets (revision d9620119); the v3.1 UD-IQ4_XS has its own name, its Hub file names are UD-IQ4_XS's with four shards
                                   "unsloth/UD-IQ1_M", "unsloth/UD-Q2_0", "unsloth/UD-IQ2_XS", "unsloth/UD-Q2_K_XL", "unsloth/UD-IQ3_XXS",
                                   "unsloth/UD-Q3_K_XL", "unsloth/UD-IQ4_XS-v31",
                                   "unsloth/Q8_0", "gyro/Gyro-S", "gyro/Gyro-M"})


def settings_path() -> Path:
    """The user's Strata settings file: the same place setup.py writes it (%APPDATA%/Strata/settings.json, or
    $XDG_CONFIG_HOME/strata/settings.json). The desktop app sets STRATA_SETTINGS_FILE to a file of its own (in its data folder), so it
    never reads an older command-line install's list of Strata folders."""
    return discovery.own_settings_file()


def remembered_installs() -> list[Path]:
    """Earlier Strata folders recorded in the settings file, newest first. Read-only; a missing or unreadable file
    is an empty list."""
    return discovery._installs_in(discovery._read_json(settings_path()))        # noqa: SLF001


def resolve_install(override: str | None = None) -> tuple[Path, str]:
    """(the main install folder, how it was found): explicit (an argument or STRATA_INSTALL_DIR), here (this folder has run
    configs), remembered (an earlier install from the settings file), app (the desktop app's install folder, shared with the
    Terminal) or default (the app's folder, with no model in it yet)."""
    raw = override or os.environ.get("STRATA_INSTALL_DIR")
    if raw is not None:
        path = Path(raw).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ProfileError("install directory must be an existing absolute directory", 5)
        return path.resolve(), "explicit"
    return discovery.find_install(here=ROOT)


def all_installs(override: str | None = None) -> list[tuple[Path, str]]:
    """Every folder with run configs, main one first: what `strata models list` shows and what the launch screens read."""
    if override or os.environ.get("STRATA_INSTALL_DIR") is not None:
        return [resolve_install(override)]
    found = [(p.path, p.source) for p in discovery.places(here=ROOT)]
    return found or [(discovery.app_install_dir(), "default")]


def install_dir(override: str | None = None) -> Path:
    return resolve_install(override)[0]


def _model_id(path: Path) -> str | None:
    if not path.name.startswith("strata-") or not path.name.endswith(".json") or \
            path.name.endswith(".shared-settings.json"):
        return None
    value = path.name[len("strata-"):-len(".json")]
    return value if MODEL_ID.fullmatch(value) else None


def _paths(directory: Path) -> list[tuple[str, Path]]:
    try:
        entries = [(name, path) for path in directory.iterdir() if (name := _model_id(path)) is not None]
    except OSError:
        raise ProfileError("cannot read installed model directory", 5) from None
    if len(entries) > MAX_CONFIGS:
        raise ProfileError("more than 128 model configs need inspection", 5)
    return sorted(entries, key=lambda item: item[0])


def _read(path: Path) -> tuple[bytes, dict]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if stat.S_ISLNK(path.lstat().st_mode):
            raise ProfileError("run config must not be a symlink", 5)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size > MAX_CONFIG_BYTES:
                raise ProfileError("run config must be a regular file under 1 MiB", 5)
            raw = stream.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ProfileError("run config exceeds 1 MiB", 5)
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, ProfileError):
            raise
        raise ProfileError("run config is unreadable or invalid JSON", 5) from None
    if not isinstance(value, dict) or not isinstance(value.get("exe"), str) or not value["exe"] or \
            not isinstance(value.get("tokenizer"), str) or not value["tokenizer"] or \
            not isinstance(value.get("args"), list) or \
            not all(isinstance(arg, str) for arg in value["args"]):
        raise ProfileError("run config lacks engine, tokenizer or string arguments", 5)
    return raw, value


def _short(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return "".join(char if char.isprintable() and char not in "\x1b\x7f" else " " for char in value)[:120]


def _arg(args: list[str], flag: str) -> str | None:
    try:
        index = args.index(flag)
        return args[index + 1] if index + 1 < len(args) else None
    except ValueError:
        return None


def _missing_parts(report: dict) -> list[dict]:
    """The required parts a model's run config names that are not there: {"part": the component, "file": its file or folder name,
    "status": "missing" | "invalid"}. The app names them so a person is not told only that "some files are missing" (#3478)."""
    found = []
    for item in report.get("components", []):
        if item.get("required") and item.get("status") in ("missing", "invalid"):
            where = item.get("path")
            found.append({"part": _short(item.get("name")), "file": _short(os.path.basename(str(where).rstrip("/\\"))) if where else None,
                          "status": item["status"]})
    return found[:12]


def context_flags(arch) -> tuple[str, ...]:
    """The flags a run config of this engine spells its context with, in the order they are tried (each engine spells it its own way).  The Qwen4-35B-A3B engine (`qwen4exp_q4_lite`) takes it three ways:
    `--max-ctx` (the .strata tiers, qwen4_family.STRATA_BUILD_FLAGS), `--max-context` (the GGUF builds and the main route) and `--ctx`; it was read as `--ctx` only, so the app saw no context for any of
    them and its Load model ran the whole setup again (W1-14: a re-run that also fetched a newer engine).  The ONE table of both readers (this file and tools/strata_mcp.py)."""
    if arch == "hy4-flash":
        return ("--context",)
    if arch == "ling32":
        return ("--ctx",)
    if arch == "qwen4exp_q4_lite":
        return ("--max-ctx", "--max-context", "--ctx")
    return ("--max-context",)


def context_word(cfg: dict, args=None) -> str | None:
    """The context a run config names, as the word in its args (None when it names none)."""
    args = args if args is not None else cfg.get("args")
    args = [str(x) for x in args] if isinstance(args, list) else []
    for flag in context_flags(cfg.get("arch")):
        word = _arg(args, flag)
        if word is not None:
            return word
    return None


def _summary(model_id: str, path: Path, raw: bytes, cfg: dict, report: dict) -> dict:
    context = context_word(cfg, cfg["args"])
    context_tokens = int(context) if isinstance(context, str) and 1 <= len(context) <= 8 and \
        context.isascii() and context.isdecimal() and 1 <= int(context) <= 16_777_216 else None
    backend = cfg.get("backend")
    row = {"id": model_id, "name": _short(cfg.get("model_name")) or model_id,
           "source_config": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
           "backend": _short(backend) if backend is not None else None,
           "context_tokens": context_tokens,
           "component_status": "present" if report["ok"] else "missing_or_invalid",
           "issue_codes": [item.get("code") for item in report["issues"]][:32],
           "missing": _missing_parts(report),
           "execution_compatibility": "unverified"}
    custom = custom_models.summary_fields(cfg)
    if custom:                                          # a custom build: the person's own name for it, and what it is run as
        row.update(custom)
        row["name"] = custom["display_name"]
        row["alias"] = _short(cfg.get("model_name"))
    return row


def _inspect_one(model_id: str, path: Path) -> tuple[dict, dict]:
    raw, cfg = _read(path)
    from strata_control import retired
    if retired.config_reason(cfg) or retired.config_file_reason(path):
        # DeepSeek: listed so the person sees it and where its files are, never inspected, started or written (strata_control/retired.py)
        report = {"ok": False, "issues": []}
        summary = _summary(model_id, path, raw, cfg, report)
        summary.update(component_status="retired", retired="deepseek", name=retired.title(cfg, path), retired_line=retired.row_line(cfg),
                       refusal=retired.refusal(cfg, retired.title(cfg, path)), execution_compatibility="retired")
        return summary, report
    try:
        report = inspect_components(path)
        after, _ = _read(path)
    except (OSError, ValueError):
        raise ProfileError("run config changed or became invalid during inspection", 6) from None
    if after != raw:
        raise ProfileError("run config changed during inspection; retry", 6)
    return _summary(model_id, path, raw, cfg, report), report


def list_installed(override: str | None = None) -> dict:
    places = all_installs(override)
    directory, source = places[0]
    models = []
    seen_ids: set[str] = set()
    for place, place_source in places:
        try:
            entries = _paths(place) if place.is_dir() else []
        except ProfileError as exc:
            models.append({"id": place.name, "install_dir": str(place), "component_status": "invalid", "error": str(exc),
                           "execution_compatibility": "unverified"})
            continue
        for model_id, path in entries:
            if model_id in seen_ids:
                continue                                   # the same model in a later place: the main one wins
            seen_ids.add(model_id)
            try:
                summary, _ = _inspect_one(model_id, path)
            except ProfileError as exc:
                summary = {"id": model_id, "source_config": str(path), "component_status": "invalid",
                           "error": str(exc), "execution_compatibility": "unverified"}
            summary["install_dir"] = str(place)
            summary["install_dir_source"] = place_source
            models.append(summary)
    return {"scope": "local_run_configs", "install_dir": str(directory), "install_dir_source": source,
            "install_dirs": [str(p) for p, _ in places],
            "models": models,
            "model_count": len(models), "discovery_limit": MAX_CONFIGS}


def inspect(model_id: str, override: str | None = None) -> dict:
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ProfileError("model ID must be a setup config name without a path")
    directory, path = None, None
    for place, _src in all_installs(override):
        try:
            choices = dict(_paths(place)) if place.is_dir() else {}
        except ProfileError:
            continue
        if model_id in choices:
            directory, path = place, choices[model_id]
            break
    if path is None:
        raise ProfileError(f"model {model_id!r} is not configured in this installation", 5)
    summary, report = _inspect_one(model_id, path)
    return {"scope": "local_run_config", "install_dir": str(directory), "model": summary,
            "components": report}


def _gguf_header(path: Path) -> dict:
    """The first bytes of one model file (a link to it is followed: Hugging Face cache snapshots and Ollama blobs are links)."""
    real = real_model_file(path)
    try:
        with gguf_preflight.open_regular(real) as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size < 8:
                raise ProfileError("GGUF shard is not a nonempty regular file", 5)
            header = stream.read(8)
            if not gguf_preflight._source_current(stream,path,gguf_preflight.GGUFFile._stamp(details)):
                raise ProfileError("GGUF changed during header inspection",5)
    except ProfileError:
        raise
    except (OSError,ValueError):
        raise ProfileError("GGUF shard is unreadable", 5) from None
    if header[:4] != b"GGUF":
        raise ProfileError("file does not begin with a GGUF header", 5)
    version = int.from_bytes(header[4:8], "little")
    if version not in (2, 3):
        raise ProfileError("GGUF header version is not recognized", 5)
    return {"name": path.name, "path": str(path), "bytes": details.st_size,
            "gguf_version": version}


@lru_cache(maxsize=1)
def _fingerprint_index(path: Path, identity: tuple[int, ...]) -> tuple[dict, dict]:
    """A preview can check hundreds of file sets. Rebuild on catalog replacement or edit, never cache a mutable selection."""
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict):
        return {}, {}
    by_names = {}
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection)
        expected = row.get("files") if isinstance(row, dict) else None
        if isinstance(expected, list) and expected:
            by_names.setdefault(frozenset(Path(name).name for name in expected), selection)
    return catalog, by_names


def _fingerprints() -> tuple[dict, dict]:
    path = ROOT / "data" / "gguf_fingerprints.json"
    try:
        info = path.stat()
        if info.st_size > 128 * 1024:
            raise ProfileError("model fingerprint catalog exceeds 128 KiB", 5)
        return _fingerprint_index(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except ProfileError:
        raise
    except (OSError, UnicodeError, ValueError):
        raise ProfileError("model fingerprint catalog is unavailable", 5) from None


def _candidate_selection(shards: list[Path]) -> dict | None:
    catalog, by_names = _fingerprints()
    selection = by_names.get(frozenset(item.name for item in shards))
    if selection is None:
        return None
    family, model = selection.split("/", 1)
    row = catalog[selection]
    expected_experts = row.get("expert_bytes")
    return {"family": family, "model": model, "basis": "known_shard_names_only",
            "expected_expert_types": sorted(expected_experts) if isinstance(expected_experts, dict) else [],
            "expected_tensor_count": row.get("tensors") if type(row.get("tensors")) is int else None,
            "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}


def _swift_native(shards: list[Path], tensors: int, experts: set[str]) -> dict | None:
    """Recognize the split Qwen4 Swift trunk, not Swift 1.5 (Qwen3.8).

    This is a read-only handoff, not a new catalog row. The native profile
    needs independently prepared sidecars; catalog setup searches the parent
    directory for an embedded PLE and can select different weights.
    """
    # qwen4_split_gguf: 911 directory entries - 30 MTP + 140 split rows.
    if len(shards) != 1 or tensors != 1021 or "IQ3_XXS" not in experts:
        return None
    path = shards[0]
    if (gguf_preflight.general_name(path) or "").casefold() != "swift":
        return None
    shapes = {}
    types = gguf_preflight.tensor_types(path, shapes=shapes)
    if (len(types) != tensors or "per_layer_token_embd.weight" in types or
            any(name.startswith("blk.40.") for name in types) or
            shapes.get("output.weight") != (2048, 248320) or shapes.get("token_embd.weight") != (2048, 248320)):
        return None
    for i in range(40):
        prefix = f"blk.{i}.ffn_"
        for role in ("gate", "up", "down"):
            name = prefix + role + "_exps.weight"
            expected = (512, 2048, 256) if role == "down" else (2048, 512, 256)
            if shapes.get(name) != expected or types[name] not in (16, 17, 18, 21, 22, 29):
                return None
        if types[prefix + "gate_exps.weight"] != types[prefix + "up_exps.weight"]:
            return None
    native = ["--native", str(path), "--pack", "PACK_DIR", "--ple-gguf", "PLE-Q8_0.gguf", "--ple-io", "direct",
              "--mtp", "MTP_Q4_DIR", "--mtp-draft-vocab", "DRAFT_VOCAB.bin", "--expert-profile", "PROFILE.bin"]
    check = ["python3", "tools/bench_swift_q4lite.py", "--binary", "Q4_LITE_BINARY", "--native", str(path),
             "--pack", "PACK_DIR", "--ple", "PLE-Q8_0.gguf", "--mtp", "MTP_Q4_DIR", "--vocab", "DRAFT_VOCAB.bin",
             "--profile", "PROFILE.bin", "--tokens", "PROMPT.ids", "--out", "RESULTS_DIR", "--arm", "guard", "--dry-run"]
    return {"family": "qwen4exp_q4_lite", "model": "IQ3_XXS", "model_id": "qwen4-swift-iq3-xxs",
            "basis": "swift_native_trunk", "launch_only": True, "expected_expert_types": sorted(experts),
            "expected_tensor_count": tensors, "native_args_hint": native, "preflight_args_hint": check,
            "handoff": "Swift Qwen4 (q4_lite) uses the native strata binary and separate Q8_0 PLE, not the "
                       "Swift 1.5 catalog installer. No sidecars have been checked. Replace the placeholders "
                       "with the matching files (docs/SWIFT_Q4LITE_AB.md).\nNative flags: " + shlex.join(native) +
                       "\nCheck from the repository root: " + shlex.join(check)}


def _candidate_by_header(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    """A file set whose NAME setup does not know (renamed, or downloaded elsewhere) but whose header is exactly a known one: the same tensor
    count, the same payload size and the same expert formats as a row of the fingerprint table."""
    try:
        catalog, _ = _fingerprints()
    except ProfileError:
        return None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or row.get("bytes") != payload:
            continue
        expected = row.get("expert_bytes")
        if not isinstance(expected, dict) or set(expected) != experts:
            continue
        family, model = selection.split("/", 1)
        return {"family": family, "model": model, "basis": "header_size_and_tensors",
                "expected_expert_types": sorted(expected), "expected_tensor_count": tensors,
                "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}
    return None


def _qwen36_candidate(shards: list[Path], issues: list[str], notes: list[str], *, types=None) -> dict | None:
    """A qwen35moe file set (#5869): every tensor's type checked against what the Qwen3.6 engine's loader takes (strata_control/q36_types.py);
    any tensor it would refuse makes the set unsupported (the existing words), otherwise family qwen36 at the size setup installs it as.
    An Ornith-1.5-35B file runs on the same engine path, so it is read as family ornith with its own sizes (strata_control/ornith_types.py)."""
    from strata_control import gguf_preflight, q36_types, ornith_types
    if types is None:
        types = {}
        try:
            for item in shards:
                local = gguf_preflight.tensor_types(item)
                if types.keys() & local.keys():
                    raise ProfileError("duplicate tensor across GGUF shards",5)
                types.update(local)
        except ProfileError as exc:
            issues.append(f"{shards[0].name}: {exc}")
            return None
    tensor_problems = q36_types.problems(types)
    # the family by the file's own name first: Ornith's files are the same architecture under their own names and sizes
    is_ornith = str(shards[0].name).lower().startswith("ornith-1.5-35b")
    table = ornith_types if is_ornith else q36_types
    family = table.FAMILY
    model, published = table.size_for(shards[0].name, types)
    if tensor_problems or len(shards) != 1:
        published = False
        advisory_parts = []
        if len(shards) != 1:
            advisory_parts.append(f"multi-shard ({len(shards)} shards)")
        if tensor_problems:
            advisory_parts.append(f"custom tensor types ({len(tensor_problems)} differ from stock)")
        notes.append(f"Custom {family} {model} build ({', '.join(advisory_parts)}); "
                     f"tensors differ from stock builds — verify output quality on load.")
    elif not published:
        notes.append(f"These files are not exactly a build Strata has tested; they have the layout of {family} "
                     f"{model}, so Strata uses them as that model. Check a few answers before you rely on them.")
    from tools.gguf_reader import GGML_TYPES
    experts = sorted({GGML_TYPES.get(t) or f"TYPE_{t}" for n, t in types.items() if n.endswith("_exps.weight") or ".experts." in n})
    candidate = {"family": family, "model": model, "basis": "qwen35moe_engine_types" if not published else "published_file_name",
                 "expected_expert_types": experts, "expected_tensor_count": len(types)}
    if tensor_problems:
        candidate["external_engine_candidate"] = True
        notes.append("Native tensor contract does not match; this is a structural candidate only. Validate a compatible engine before running.")
    else:
        candidate["setup_args_hint"] = ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]
    return candidate


def _inkling_build_for_bytes(total_bytes: int, name: str = "") -> str:
    """Map a local Inkling-2-Mini .strata or .gguf file size/name to the closest catalog build."""
    low = str(name or "").lower()
    if "sq-20" in low or "sq_20" in low or "sqv2-20" in low or "sqv2_20" in low:       # (0.2.23's file is Inkling-2-Mini-SQv2-20.strata)
        return "SQ-20"
    if "sq-15" in low or "sq_15" in low:
        return "SQ-15"
    if "sq-10" in low or "sq_10" in low:
        return "SQ-10"
    from strata_control import inkling_fit
    for b in inkling_fit.GGUF_ORDER:                    # every GGUF build the engine reads: the offered ones and the quants that are no longer offered
        if b.lower() in low:
            return b
    if total_bytes >= 17_000_000_000:
        return "SQ-20"
    if total_bytes >= 12_000_000_000:
        return "SQ-15"
    return "SQ-10"


def _inkling_candidate(shards: list[Path], total_bytes: int, observed_experts: set[str],
                       observed_tensor_count: int, model_dir: Path, notes: list[str]) -> dict:
    """An Inkling-2-Mini GGUF file set (both unsloth `inkling2` and ggml-org `inkling2_loop`)."""
    build = _inkling_build_for_bytes(total_bytes, shards[0].name)
    sidecar = model_dir / "dflash2.safetensors"
    if sidecar.is_file():
        notes.append("Found the Inkling-2-Mini DFlash 2 drafter (dflash2.safetensors) beside the model; Strata will use it.")
    elif any(p.is_file() and (p.name.lower().startswith("dspark") and p.name.lower().endswith(".gguf") or p.name.lower() == "mtp.safetensors")
             for p in model_dir.iterdir()):
        notes.append("Found an older DSpark drafter file beside the model; Strata 0.2.23 does not use it. Its one drafter is DFlash 2 (dflash2.safetensors); without that file the model runs with no drafter.")
    vision_strata = next((model_dir / n for n in ("Inkling-2-Mini-Vision-v2.strata", "Inkling-2-Mini-Vision.strata") if (model_dir / n).is_file()), None)
    if vision_strata is not None:
        notes.append(f"Found {vision_strata.name} beside the model; pictures will work.")
    target = str(shards[0]) if len(shards) == 1 else str(model_dir)
    return {"family": "inkling-2-mini", "model": build, "basis": "inkling2_gguf",
            "expected_expert_types": sorted(observed_experts),
            "expected_tensor_count": observed_tensor_count,
            "setup_args_hint": ["--family", "inkling-2-mini", "--model", build, "--gguf-dir", target]}


def _strata_header(path: Path) -> dict:
    """Validate the 8-byte STRATA v1.1 header of one local .strata model file."""
    real = real_model_file(path)
    try:
        with gguf_preflight.open_regular(real) as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_size < 32:
                raise ProfileError("STRATA file is not a nonempty regular file", 5)
            head = stream.read(16)
            if not gguf_preflight._source_current(stream,path,gguf_preflight.GGUFFile._stamp(details)):
                raise ProfileError("STRATA file changed during header inspection",5)
    except ProfileError:
        raise
    except (OSError,ValueError):
        raise ProfileError("STRATA file is unreadable", 5) from None
    if head[:len(STRATA_MAGIC)] != STRATA_MAGIC or len(head)<16:
        raise ProfileError("file does not begin with a STRATA v1.1 header", 5)
    return {"name": path.name, "path": str(path), "bytes": details.st_size, "strata_version": 1, "profile": struct.unpack_from("<H",head,12)[0]}


def _strata_role(path: Path) -> int | None:
    """Actual container profile; absence/corruption is left for full intake
    to report, never inferred from a marketing name."""
    try:
        return _strata_header(path)["profile"]
    except (ProfileError, OSError):
        return None


def _list_strata(folder: Path) -> tuple[list[Path], list[str]]:
    """(primary .strata model files, companion vision .strata names) in one folder."""
    models: list[Path] = []
    visions: list[str] = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                low = entry.name.lower()
                if not low.endswith(".strata"):
                    continue
                try:
                    is_file = entry.is_file()
                except OSError:
                    is_file = False
                if not is_file:
                    continue
                p=Path(entry.path)
                role=_strata_role(p)
                if role in (2,3):
                    if role==3:
                        visions.append(entry.name)
                    continue
                models.append(p)
    except OSError:
        raise ProfileError("cannot inspect model directory", 5) from None
    return sorted(models, key=lambda p: p.name), sorted(visions)


def _strata_build_for(family: str, total_bytes: int, name: str) -> str:
    """The closest published build of a .strata file of this family: by a size word in its name (sq-64 ...), else by size."""
    if family == "hy4-flash":
        from strata_control import hy4_fit
        low = str(name or "").lower().replace("_", "-")
        for build in hy4_fit.BUILDS:
            if build.lower() in low:
                return build
        return min(hy4_fit.BUILDS, key=lambda b: abs(float(hy4_fit.BUILDS[b]["file_gb"]) * 1e9 - total_bytes))
    return _inkling_build_for_bytes(total_bytes, name)


def _official_strata(family: str, name: str, total_bytes: int) -> bool:
    """A file Strata published: its exact name and its exact byte size (setup's own table). Anything else is a custom build."""
    if family == "hy4-flash":
        from strata_control import hy4_family
        return hy4_family.size_of(name) == total_bytes
    from strata_control import inkling_family
    row = getattr(inkling_family, "ALL_FILES", {}).get(name)
    return bool(row) and row[0] == total_bytes


def _official_inkling_gguf(name: str, total_bytes: int) -> bool:
    from strata_control import inkling_family
    row = getattr(inkling_family, "ALL_FILES", {}).get(name)
    return bool(row) and row[0] == total_bytes


def _custom_candidate_info(candidate: dict | None, *, official: bool, suggestion: str, kind: str) -> None:
    """Say on the candidate whether this is a custom build (files of a family Strata runs that Strata did not publish: a fine-tune, a merge, another
    maker's quantization) and what to call it. The family and size in `candidate` stay what Strata runs the files as (`base_family`, `base_model`)."""
    if candidate is None:
        return
    custom = not official
    candidate.update({"custom": custom, "base_family": candidate["family"], "base_model": candidate["model"],
                      "family_title": custom_models.DISPLAY_FAMILY.get(candidate["family"], candidate["family"]),
                      "suggested_label": custom_models.clean_label(suggestion, "Custom build"), "file_kind": kind})


def _strata_label(path: Path, info: dict) -> str:
    stem = re.sub(r"(?i)\.strata\Z", "", path.name)
    return info.get("name") or stem


def _plan_import_strata(path: Path, is_dir: bool) -> dict:
    """Inspect a local .strata model file (Inkling-2-Mini or HY-4 Flash, any file name) or a folder holding .strata files. The family comes from the file's own
    manifest (Section 0: `arch` / `model_type`; both header layouts, the 4 KiB one at 0x10 and the 16 KiB-aligned one at 0x20), never from the file name alone."""
    notes: list[str] = []
    issues: list[str] = []
    folder_holds: list[dict] = []
    if is_dir:
        shards, visions = _list_strata(path)
        if not shards:
            raise ProfileError("no GGUF or .strata model files found at the model import path", 5)
        if len(shards) > 1:
            issues.append("multiple_model_groups")
            for p in shards:
                fam = None
                try:
                    fam = strata_manifest.inspect(p)["family"]
                except (ValueError, OSError):
                    pass
                size = p.stat().st_size
                folder_holds.append({"file": p.name, "files": 1, "folder": str(path), "family": fam,
                                     "model": _strata_build_for(fam, size, p.name) if fam else None})
        model_dir = path
    else:
        if _strata_role(path) in (2,3):
            raise ProfileError("this header declares a picture reader or helper shard, not a model. Choose the model's own "
                               ".strata or .gguf file", 5)
        shards = [path]
        model_dir = path.parent
        visions = [c.name for c in model_dir.iterdir()
                   if c.is_file() and c.name.lower().endswith(".strata") and _strata_role(c)==3]
    files: list[dict] = []
    stamps={}
    for item in shards:
        try:
            before=gguf_preflight.GGUFFile._stamp(item.stat())
            info=_strata_header(item)
            if info["profile"] in (2,3):
                raise ProfileError("this header declares an auxiliary shard, not a model",5)
            if gguf_preflight.GGUFFile._stamp(item.stat())!=before:
                raise ProfileError("STRATA model changed during prefix inspection",5)
            stamps[item]=before
            files.append(info)
        except (ProfileError,OSError) as exc:
            issues.append(f"{item.name}: {exc}")
    total_bytes = sum(f["bytes"] for f in files)
    family: str | None = None
    identity: dict = {}
    if files and not issues and len(shards) == 1:
        try:
            identity = strata_manifest.inspect(shards[0])
            if gguf_preflight.GGUFFile._stamp(shards[0].stat())!=stamps[shards[0]]:
                raise ValueError("STRATA model changed during manifest inspection")
            if identity.get("profile") in (2,3) or identity.get("arch")=="inkling2_vision":
                raise ValueError("this .strata manifest declares an auxiliary shard, not a model")
            family = identity["family"]
            if family is None:
                family = "qwen"
                notes.append(f"Unrecognized .strata manifest in {shards[0].name}; treating as a custom model.")
            elif identity["guessed"]:
                notes.append(f"Strata could not unpack the description inside {shards[0].name} on this computer, so it took the model type from the file's "
                             f"name or size: {custom_models.DISPLAY_FAMILY[family]}. If that is wrong, the engine will say so when it loads.")
        except (ValueError, OSError) as exc:
            issues.append(f"{shards[0].name}: {exc}")
    candidate = None
    arch = None
    if family and not issues:
        if family in ("inkling-2-mini", "hy4-flash") and not identity.get("guessed"):
            build = _strata_build_for(family, total_bytes, shards[0].name)
            arch = "inkling2_loop" if family == "inkling-2-mini" else "hy4flash"
            basis = "inkling2_strata" if family == "inkling-2-mini" else "hy4_strata"
            official_strata = _official_strata(family, shards[0].name, total_bytes)
        else:
            build = "custom"
            arch = identity.get("arch") or "strata"
            basis = "custom_strata"
            official_strata = False
        candidate = {"family": family, "model": build, "basis": basis, "expected_expert_types": [], "expected_tensor_count": None}
        if basis == "custom_strata":
            candidate["requires_engine_validation"] = True
        else:
            candidate["setup_args_hint"] = ["--family", family, "--model", build, "--gguf-dir", str(shards[0])]
        _custom_candidate_info(candidate, official=official_strata,
                               suggestion=_strata_label(shards[0], identity), kind="strata")
    title = custom_models.DISPLAY_FAMILY.get(family or "", "the model")
    messages = list(notes)
    if folder_holds:
        names = [f"{h['family']} {h['model']} ({h['file']})" if h.get("model") else h["file"] for h in folder_holds[:8]]
        messages.append(f"The folder holds {len(folder_holds)} models: " + "; ".join(names) +
                        ". Choose the folder of the one you want, or type the path of its .strata or .gguf file.")
    projectors=[]
    if visions and family:
        for name in visions:
            try:
                reader=strata_manifest.inspect(model_dir/name)
                compatible=(reader.get("profile")==3 and reader.get("family")==family
                            and not reader.get("guessed") and (reader.get("manifest_read") or reader.get("read_by_engine")))
            except (OSError,ValueError):
                compatible=False
            message=(f"{name} declares a picture reader for {title}; engine compatibility is checked on load." if compatible
                     else f"{name} declares a picture reader profile, but compatibility with {title} is unverified.")
            projectors.append({"name":name,"status":"ok" if compatible else "unverified","pinned":False,"plain":message})
        messages.extend(p["plain"] for p in projectors)
    return {"source": str(path), "model_dir": str(model_dir), "scope": "local_gguf_candidate", "files": files,
            "file_count": len(files), "total_bytes": total_bytes, "file_kind": "strata",
            "custom": bool(candidate and candidate.get("custom")),
            "metadata": {"architecture": arch, "tokenizer_model": "gpt2", "tokenizer_tokens_present": True,
                         "tokenizer_merges_present": True, "strata_layout": identity.get("layout"),
                         "manifest_read": identity.get("manifest_read", False)} if arch else None,
            "candidate_selection": candidate,
            "plain_issues": list(dict.fromkeys(plain_issue(i) for i in issues)),
            "observed_expert_types": [], "observed_tensor_count": 0,
            "ignored_auxiliary_files": sorted(visions),
            "projectors": projectors,
            "messages": messages, "already_set_up": _already_set_up(shards, candidate),
            "reads_pictures": any(p["status"]=="ok" for p in projectors) and not issues,
            "folder_holds": folder_holds, "missing_shards": [],
            "file_set_status": "plausible" if not issues and candidate is not None else "invalid_or_incomplete",
            "issues": issues, "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
            "execution_compatibility": "unverified", "would_write": False,
            "notes": ["Local .strata file inspected read-only; no model is adopted or copied by this preview"]}


def known_set_by_header(first_shard: Any) -> str | None:
    """``family/model`` (``qwen/IQ3_S``, ``unsloth/UD-Q4_K_XL``) of the file set that starts at ``first_shard`` when its header is EXACTLY one row of data/gguf_fingerprints.json: the same tensor count,
    the same payload size and the same expert formats over every shard (the other shards are found beside the first by their ``-00001-of-0000N`` names). Never the layout guess of
    ``_candidate_by_layout``. None: no exact match, a shard missing, or a file that cannot be read."""
    try:
        path = Path(first_shard)
        match = SHARD.match(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= int(match.group(2)) <= total <= MAX_IMPORT_SHARDS:
                return None
            shards = [path.with_name(f"{match.group(1)}-{i:05d}{path.name[match.end(2):]}") for i in range(1, total + 1)]
            if not all(p.is_file() for p in shards):
                return None
        else:
            shards = [path]
        tensors = payload = 0
        experts: set[str] = set()
        for number, item in enumerate(shards):
            inspected = inspect_metadata(item)
            # the first shard names the architecture; a later shard of a split set (llama.cpp's gguf-split, Strata's own IQ3_S) carries tensors only: no architecture is no objection, another one is
            if inspected["architecture"] != "qwen4exp" and (number == 0 or inspected["architecture"] is not None):
                return None
            experts.update(inspected["expert_tensor_types"])
            tensors += inspected["tensor_count_scanned"]
            payload += int(inspected.get("payload_bytes_required") or 0)
        found = _candidate_by_header(shards, tensors, payload, experts)
        return f"{found['family']}/{found['model']}" if found else None
    except Exception:                         # noqa: BLE001 - a file that cannot be judged is not matched
        return None


def _candidate_by_layout(shards: list[Path], tensors: int, payload: int, experts: set[str]) -> dict | None:
    """A qwen4exp file set that is no build Strata has tested (a fine-tune, a K-quant mix from another maker) but has the layout of one
    (#3651 #3777): the closest row by expert formats, then by size. Strata uses the files as that model and says so; it never refuses a
    working file for not being on the list (recommend, never force)."""
    try:
        catalog, _ = _fingerprints()
    except ProfileError:
        return None
    best = None
    for selection in sorted(SUPPORTED_SELECTIONS):
        row = catalog.get(selection) if isinstance(catalog, dict) else None
        if not isinstance(row, dict) or row.get("tensors") != tensors or not isinstance(row.get("expert_bytes"), dict):
            continue
        have = set(row["expert_bytes"])
        union = have | experts
        score = (len(have & experts) / len(union)) if union else 0.0
        key = (-score, abs(int(row.get("bytes") or 0) - payload), selection)
        if score > 0 and (best is None or key < best[0]):
            best = (key, selection, have)
    if best is None:
        return None
    family, model = best[1].split("/", 1)
    return {"family": family, "model": model, "basis": "same_layout_other_build",
            "expected_expert_types": sorted(best[2] | experts), "expected_tensor_count": tensors,
            "setup_args_hint": ["--family", family, "--model", model, "--gguf-dir", str(shards[0].parent)]}


def _already_set_up(shards: list[Path], candidate: dict | None) -> dict | None:
    """Is this model already installed (a run config of any known install names the file) and what was prepared beside it (pack, draft
    layer, picture reader)? Read-only; None when the file set is not one Strata knows."""
    if not shards or candidate is None:
        return None
    first = shards[0]
    cfg = discovery.run_config_for(first, discovery.places(here=ROOT))
    beside = discovery.prepared_beside(first, discovery.remembered_data_dirs())     # the data folder in use too: a model folder outside it must not hide the draft layer setup wrote there
    if cfg is None and not any(beside.get(k) for k in ("pack", "mtp", "mmproj")):
        return {"config": None, "data_dir": str(beside["data_dir"]) if beside.get("data_dir") else None, "pack": None, "mtp": None, "mmproj": None}
    return {"config": str(cfg) if cfg else None, **{k: (str(v) if v else None) for k, v in beside.items()}}


#: the one sentence for a Hy4-Flash GGUF on a computer where the Hy4 GGUF engine does not exist (it is in the NVIDIA CUDA engines only)
HY4_GGUF_NEEDS_NVIDIA = "Hy4-Flash GGUF needs an NVIDIA GPU in this release"


def hy4_gguf_runs_here() -> bool:
    """Whether the Hy4-Flash GGUF engine can run on this computer: it is built into the NVIDIA (CUDA) engines only, so the computer's engine
    family must be CUDA. The family is read the way the engine choice reads it (display adapters, nvidia-smi, STRATA_ENGINE_BACKEND); a
    computer that cannot say is treated as not having it, because a candidate the installer then refuses is worse than a clear reason."""
    from strata_control import engine_component as ec
    try:
        return ec.detect_backend()[0] == "cuda"
    except Exception:                                    # noqa: BLE001 - a probe that fails means "not known to be NVIDIA"
        return False


ISSUE_WORDS = {
    "multiple_model_groups": "the folder holds more than one model",
    "incomplete_or_invalid_shard_set": "some parts of the model are missing",
    "unrecognized_or_unsupported_model_variant": "this is not a model size Strata knows",
    "unsupported_or_missing_architecture": "this model type is not supported by the Strata engine (add it as a Custom model API with llama-server instead)",
    "unsupported_or_incomplete_tokenizer_metadata": "the file has no usable tokenizer",
    "missing_or_unexpected_expert_quantization": "its quantization is not one Strata knows",
    "hy4_flash_gguf_needs_nvidia": HY4_GGUF_NEEDS_NVIDIA,
    "hy4_flash_gguf_needs_cuda13": hy4_flash.NO_GGUF_CUDA12,
}
# the checker's own sentences about one file, in words
_REASON_WORDS = (
    ("not a nonempty regular file", "the file is empty or is not a file"),
    ("unreadable", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("could not be read", "the file cannot be read (is it open in another program, or on a drive that is gone?)"),
    ("is missing", "the file is not there"),
    ("link to a file that is not there", "this is a shortcut to a file that is not there any more"),
    ("does not begin with a gguf header", "this is not a GGUF model file"),
    ("does not begin with a strata", "this is not a .strata model file"),
    ("strata header is not valid", "the .strata file's header is damaged or cut short (a download or copy that did not finish)"),
    ("strata manifest", "the description inside this .strata file cannot be read"),
    ("header version", "this GGUF is from a format Strata does not read"),
    ("requires gguf v3", "this GGUF is in an old format (version 2); Strata reads version 3"),
    ("metadata is truncated", "the file is cut short (a download or copy that did not finish)"),
    ("payload is shorter", "the file is shorter than its own header says (a download or copy that did not finish)"),
    ("exceeds the bounded inspection limit", "its header is larger than Strata reads"),
    ("too large to inspect", "its header is larger than Strata reads"),
    ("unsupported encoding or shape", "it stores weights in a format Strata does not read"),
    ("unsupported array type", "its header uses a type Strata does not read"),
    ("unsupported value type", "its header uses a type Strata does not read"),
    ("byte ranges overlap", "its header is damaged"),
    ("unsupported_architecture", "this model type is not supported by the Strata engine (add it as a Custom model API with llama-server instead)"),
    ("symlink", "this is a shortcut (symbolic link) that cannot be followed"),
)


def plain_issue(code: str) -> str:
    """One problem from the GGUF preview, in words, with the file's name when it is about one file
    (`file.gguf: GGUF shard is not a nonempty regular file`)."""
    code = str(code)
    if code in ISSUE_WORDS:
        return ISSUE_WORDS[code]
    name, sep, reason = code.partition(": ")
    if not (sep and name.lower().endswith((".gguf", ".strata"))):
        name, reason = "", code
    low = reason.lower()
    words = next((w for key, w in _REASON_WORDS if key in low), reason.replace("_", " "))
    return f"{name}: {words}" if name else words


def missing_words(missing: list | None) -> str:
    """"x-00002-of-00002.gguf is missing" for the shards of a split model that are not in the folder (#3478); "" when none are known."""
    names = [str(n) for n in missing or []]
    if not names:
        return ""
    if len(names) == 1:
        return f"{names[0]} is missing"
    if len(names) == 2:
        return f"{names[0]} and {names[1]} are missing"
    return f"{names[0]}, {names[1]} and {len(names) - 2} more files are missing"


def problem_words(issues: list, limit: int = 3, missing: list | None = None) -> str:
    """The problems of a file set as ONE sentence part, each said once: the same reason for several files names the files together
    ("a.gguf and b.gguf: the file is cut short"), a reason that was already given is not given again, and a long list is cut with a count.
    A folder that holds several models does not also say "not a size Strata knows"."""
    codes = [str(x) for x in issues or []]
    named = missing_words(missing)
    if named:                                                # the generic "some parts are missing" is replaced by the files
        codes = [x for x in codes if x != "incomplete_or_invalid_shard_set"]
    if "multiple_model_groups" in codes:
        codes = [x for x in codes if x != "unrecognized_or_unsupported_model_variant"]
    by_reason: dict[str, list[str]] = {}
    for code in codes:
        words = plain_issue(code)
        name, sep, reason = words.partition(": ")
        if sep and name.lower().endswith((".gguf", ".strata")):
            by_reason.setdefault(reason, []).append(name)
        else:
            by_reason.setdefault(words, [])
    parts = [named] if named else []
    for reason, names in by_reason.items():
        if not names:
            parts.append(reason)
        elif len(names) <= 2:
            parts.append(f"{' and '.join(names)}: {reason}")
        else:
            parts.append(f"{names[0]}, {names[1]} and {len(names) - 2} more files: {reason}")
    if len(parts) > limit:
        parts = parts[:limit] + [f"and {len(parts) - limit} more problem" + ("s" if len(parts) - limit > 1 else "")]
    return "; ".join(parts)


UNSUPPORTED_MODEL_TYPE = ("This model type isn't supported by the Strata engine. "
                          "Add it as a Custom model API (llama-server) instead.")
# The picture readers Strata ships a pinned copy of (setup downloads and checks one of these next to the model).
# (name, size in bytes) as setup.py pins them: setup would delete a file of that name with another size, so only an exact
# match is called "the official one".
PINNED_PROJECTORS = {"mmproj-qwen3.8-flash-next-bf16.gguf": 907543008, "mmproj-f16.gguf": 899283584}
OUR_PROJECTOR_TYPES = {"qwen3vl_merger"}


def _assess_projector(path: Path) -> dict:
    """What a picture-reader file (mmproj*.gguf) next to a model is, in words; never blocks the import."""
    try:
        size = path.stat().st_size
    except OSError:
        size = -1
    row = {"name": path.name, "status": "unreadable", "pinned": PINNED_PROJECTORS.get(path.name.lower()) == size}
    try:
        info = inspect_metadata(path)
    except ProfileError:
        row["plain"] = f"{path.name} could not be read as a picture reader, so it is not used."
        return row
    row["architecture"], row["projector_type"] = info["architecture"], info.get("projector_type")
    if info["architecture"] != "clip":
        row["status"] = "not_a_projector"
        row["plain"] = f"{path.name} is not a picture reader (mmproj) file, so it is not used."
    elif info.get("projector_type") not in OUR_PROJECTOR_TYPES:
        row["status"] = "unsupported"
        row["plain"] = (f"{path.name} reads pictures for a different kind of model. "
                        "Strata cannot use it; add that model as a Custom model API (llama-server) instead.")
    elif row["pinned"]:
        row["status"] = "ok"
        row["plain"] = f"{path.name} is the picture reader Strata uses for this model family; pictures will work."
    else:
        row["status"] = "other_name"
        row["plain"] = (f"{path.name} is a picture reader of the right kind but not the file Strata checks; "
                        "Strata uses the official one (mmproj-Qwen3.8-Flash-Next-BF16.gguf) and "
                        "downloads it when it is not in the folder.")
    return row


MAX_LISTED = 5000            # .gguf files looked at in one folder (the checker reads headers of the chosen set only)
MAX_TREE_DIRS = 300          # folders looked into when the picked folder holds no GGUF itself
TREE_DEPTH = 3
SKIP_DIRS = frozenset({"packs", "mtp", "engine", "node_modules", "windows", "program files", "program files (x86)",
                       "$recycle.bin", "system volume information", "appdata"})


DRAFT_LAYER = re.compile(r"mtp[-_][a-z0-9_.-]*\.gguf")
INKLING_AUX_GGUF = re.compile(r"(?:dspark|imatrix)[a-z0-9_.-]*\.gguf")


# Match a PLE table by token and suffix, not a substring such as "ple" in Apple.gguf.
PLE_TABLE = re.compile(r"(?:.*[-_.])?ple(?:[-_.](?:i?q[0-9][a-z0-9_.-]*|bf16|f16|f32|fp8))?\.gguf", re.I)


def is_primary_gguf(name: str) -> bool:
    low = name.lower()
    return (low.endswith(".gguf") and not low.startswith("mmproj") and not DRAFT_LAYER.fullmatch(low)
            and not INKLING_AUX_GGUF.fullmatch(low) and not PLE_TABLE.fullmatch(low))


def _primary_by_contents(path: Path) -> bool:
    """Only called for auxiliary-looking filenames. A renamed full model must
    not disappear from the picker; malformed helper files stay out."""
    try:
        metadata=inspect_metadata(path)
        arch=str(metadata.get("architecture") or "").lower()
        if arch in {"clip","mmproj","dflash","dflash2","mtp","draft"} or metadata.get("projector_type"):
            return False
        types=gguf_preflight.tensor_types(path)
        if not types:
            # Metadata-only first shards can represent a valid split model;
            # the normal set check still requires model tensors.
            return bool(arch and SHARD.fullmatch(path.name))
        return not all(re.fullmatch(r"(?:per_layer_token_embd(?:_norm)?\.weight|(?:blk\.\d+\.)?[^.]+\.lora_[ab])",name,re.I)
                       for name in types)
    except (ProfileError,OSError,ValueError):
        return False


def is_primary_gguf_file(path: Path) -> bool:
    return path.name.lower().endswith(".gguf") and (
        is_primary_gguf(path.name) or _primary_by_contents(path))

def _list_gguf(folder: Path) -> tuple[list[Path], list[str], bool]:
    """(model files, picture-reader file names, cut) of one folder. A link to a file counts (it is followed when read); a name that
    only ends in .gguf but is a folder does not."""
    shards: list[Path] = []
    readers: list[str] = []
    cut = False
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                low = entry.name.lower()
                if not low.endswith(".gguf"):
                    continue
                try:
                    is_file = entry.is_file()
                except OSError:
                    is_file = False
                # Keep a primary-looking broken link in the inspection set
                # so the planner can name the missing shards. It is never
                # admitted as a file: real_model_file still requires regular
                # contents before any read. Directory aliases stay folders.
                if not is_file and not (is_primary_gguf(low) and entry.is_symlink() and not entry.is_dir()):
                    continue
                if not is_primary_gguf(low) and not _primary_by_contents(Path(entry.path)):
                    if low.startswith("mmproj"):
                        readers.append(entry.name)
                    continue                          # A PLE table, drafter or imatrix is not a second model (#4693)
                if len(shards) >= MAX_LISTED:
                    cut = True
                    break
                shards.append(Path(entry.path))
    except OSError:
        raise ProfileError("cannot inspect GGUF directory", 5) from None
    return shards, readers, cut


def _folders_with_models(root: Path, *, require_complete: bool = False) -> list[Path]:
    """The folders under `root` (a Strata data folder, a whole Hugging Face repository, a drive's model folder) that hold model files,
    breadth first, `TREE_DEPTH` levels deep. A folder with models is not searched further."""
    found: list[Path] = []
    seen: set[str] = set()
    queue = deque([(root, 0)])
    truncated=False
    while queue and len(seen) < MAX_TREE_DIRS:
        folder, depth = queue.popleft()
        try:
            key = os.path.normcase(os.path.realpath(folder))
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        children = []
        child_cut=False
        # Bound actual queued directory entries, not merely the count of
        # directories eventually visited. Avoid retaining arbitrarily many
        # DirEntry objects while searching an enormous directory tree.
        remaining=max(0,MAX_TREE_DIRS-len(seen)-len(queue))
        try:
            with os.scandir(folder) as scan:
                for entry in scan:
                    low = entry.name.lower()
                    try:
                        if ((is_primary_gguf_file(Path(entry.path)) or low.endswith((".mix", ".mix1")) or
                             (low.endswith(".strata") and _strata_role(Path(entry.path)) not in (2,3)))
                                and (entry.is_file() or (is_primary_gguf(low) and entry.is_symlink() and not entry.is_dir()))):
                            found.append(folder)
                            break
                        if depth < TREE_DEPTH and not low.startswith(".") and low not in SKIP_DIRS and entry.is_dir():
                            if len(children)<remaining:
                                children.append(entry)
                            else:
                                child_cut=True
                    except OSError:
                        continue
                else:
                    # Sort directories only. A large folder of weights need not be buffered or sorted.
                    queue.extend((Path(e.path), depth + 1) for e in sorted(children, key=lambda e: e.name.lower()))
                    truncated |= child_cut
        except OSError:
            continue
    if require_complete and (truncated or queue):
        raise ProfileError("model directory inventory exceeded its search budget; choose a narrower folder or model file",5)
    return found


def _split_groups(shards: list[Path]) -> dict:
    """Model files by set: (name before -0000i-of-0000N, N) -> files. A file with no shard number is a set of its own."""
    groups: dict = {}
    for item in shards:
        match = SHARD.fullmatch(item.name)
        key = (match.group(1), int(match.group(3))) if match else (item.name, 1)
        groups.setdefault(key, []).append(item)
    return groups


def _known(members: list[Path]) -> dict | None:
    try:
        return _candidate_selection(sorted(members, key=lambda item: item.name))
    except ProfileError:
        return None


def _holds(groups_by_place: list) -> list[dict]:
    """What a folder (or several) holds, set by set, for the message that asks the person to point at one."""
    rows = []
    for place, members_by_key in groups_by_place:
        for key in sorted(members_by_key):
            members = sorted(members_by_key[key], key=lambda item: item.name)
            sel = _known(members)
            rows.append({"file": members[0].name, "files": len(members), "folder": str(place),
                         "family": sel["family"] if sel else None, "model": sel["model"] if sel else None})
    return rows


def absolute(picked: str) -> str:
    """The picked path as an absolute path, links left alone (a snapshot file in the Hugging Face cache keeps its model name)."""
    return os.path.abspath(os.path.expanduser(str(picked)))


def import_target(picked: str, plan: dict) -> str:
    """What to hand on as the person's model files: the file when they picked a file (a folder of several sizes needs the name), else the
    folder the model files are really in (they may have picked the folder above it)."""
    picked = absolute(picked)
    try:
        if Path(picked).is_file():
            return picked
    except OSError:
        pass
    return plan.get("model_dir") or picked


def own_path_problem(picked: str) -> tuple[str, str] | None:
    """(what is wrong, what to do) when the path a person gave for their own model files is not there or holds no model file, in plain
    words; None when there is something to look at. Said before anything is installed or downloaded, with the path the person typed."""
    path = Path(absolute(picked))
    kind = "file" if path.name.lower().endswith((".gguf", ".strata", ".mix", ".mix1")) else "folder"
    try:
        if not path.exists():
            if path.is_symlink():
                return (f"This {kind} is a shortcut to something that is not there any more: {path}.",
                        "Point it at the real folder, or at the .gguf or .strata file itself. Nothing was downloaded or changed.")
            return (f"This {kind} does not exist: {path}.",
                    "Check the spelling, and that the drive or folder is connected (in Docker or a virtual machine it has to be shared with it). "
                    "Nothing was downloaded or changed.")
        if path.is_dir() and not _folders_with_models(path,require_complete=True):
            return (f"There are no .gguf or .strata model files in {path}, nor in the folders inside it.",
                    "Point it at the folder that holds the model's .gguf or .strata files (names like ...-00001-of-00002.gguf), or at one of the files. "
                    "Nothing was downloaded or changed.")
    except (OSError,ProfileError):
        # A truncated inventory is not an empty folder. The authoritative
        # import planner will report the bounded-search problem.
        return None
    return None


def _list_mix(folder: Path) -> list[Path]:
    try:
        with os.scandir(folder) as scan:
            return sorted((Path(e.path) for e in scan if e.name.lower().endswith((".mix", ".mix1")) and e.is_file()),
                          key=lambda p: p.name.lower())
    except OSError:
        return []


def ple_tables(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if PLE_TABLE.fullmatch(p.name) and p.is_file()), key=lambda p: p.name.lower())


def _mix_header(path: Path) -> int:
    """Check only the physical MIX1 v1 prefix/extent, not a model graph."""
    real=real_model_file(path)
    try:
        with gguf_preflight.open_regular(real) as stream:
            info=os.fstat(stream.fileno())
            stamp=gguf_preflight.GGUFFile._stamp(info)
            head=stream.read(16)
            if info.st_size<248 or len(head)!=16:
                raise ProfileError("MIX1 file is shorter than its header",5)
            magic,version,size=struct.unpack("<4sIQ",head)
            if magic!=b"MIX1" or version!=1 or size!=info.st_size:
                raise ProfileError("MIX1 magic, version or declared file size is invalid",5)
            if not gguf_preflight._source_current(stream,path,stamp):
                raise ProfileError("MIX1 file changed during header inspection",5)
            return info.st_size
    except (OSError,ValueError) as exc:
        if isinstance(exc,ProfileError):
            raise
        raise ProfileError("MIX1 model file is unreadable",5) from None


def _plan_import_mix(path: Path, mix_files: list[Path], alternatives: list[dict] | None = None) -> dict:
    primary = mix_files[0]
    folder = primary.parent
    try:
        total_bytes = sum(p.stat().st_size for p in mix_files)
        ple_files = [p.name for p in ple_tables(folder)]
    except OSError:
        raise ProfileError("cannot inspect .mix model files", 5) from None
    ambiguous = len(mix_files) > 1 or bool(alternatives)
    issues = ["multiple_model_groups"] if ambiguous else []
    if not ambiguous:
        try:
            total_bytes=_mix_header(primary)
        except ProfileError as exc:
            issues.append(f"{primary.name}: {exc}")
    holds = []
    if ambiguous:
        holds = [{"file": p.name, "files": 1, "folder": str(p.parent), "family": "qwen36", "model": "UD-Q4_K_XL"}
                 for p in mix_files] + (alternatives or [])
        messages = [f"The folder holds {len(holds)} models: " + "; ".join(h["file"] for h in holds[:8]) +
                    ". Choose the .mix or .gguf file you want."]
    else:
        messages = [f"Detected .mix model: {primary.name}" + (f" (PLE: {ple_files[0]})" if ple_files else "")]
    candidate = {
        "family": "qwen36",
        "family_title": "Qwen4-35B-A3B (mix-s)",
        "model": "UD-Q4_K_XL",
        "custom": True,
        "suggested_label": primary.stem,
    }
    return {
        "source": str(path), "scope": "local_mix_candidate", "file_kind": "mix", "custom": not issues,
        "model_dir": str(folder),
        "file_count": len(mix_files),
        "total_bytes": total_bytes,
        "files": [p.name for p in mix_files],
        "metadata": {},
        "candidate_selection": None if issues else candidate,
        "plain_issues": [plain_issue(i) for i in issues],
        "observed_expert_types": [],
        "observed_tensor_count": 0,
        "ignored_auxiliary_files": ple_files,
        "projectors": [],
        "messages": messages,
        "already_set_up": None,
        "reads_pictures": False,
        "folder_holds": holds,
        "missing_shards": [],
        "file_set_status": "invalid_or_incomplete" if issues else "plausible",
        "issues": issues,
        "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
        "execution_compatibility": "unverified",
        "would_write": False,
        "notes": ["Local .mix file inspected read-only; no model is adopted or copied by this preview"],
    }


def plan_import(raw_path: str) -> dict:
    """Inspect a local candidate without copying, parsing tensors or adopting it.

    The picked path can be a .gguf file (any shard of a split set), the folder with the files, or a folder above it (a Strata data
    folder, a whole Hugging Face repository): the folder with the model is looked for, and when a folder holds several models
    the one Strata knows is used if it is the only one; with two it says which and asks for the file. The result's `model_dir`
    is the folder to hand to setup (--gguf-dir). Links to files and folders are followed."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise ProfileError("model import path must be absolute")
    try:
        details = path.stat()
    except OSError:
        raise ProfileError("model import path does not exist (or is a link to something that is gone)", 5) from None
    notes: list[str] = []
    folder_holds: list[dict] = []
    issues: list[str] = []
    missing_shards: list[str] = []
    if stat.S_ISDIR(details.st_mode):
        shards, ignored_auxiliary, cut = _list_gguf(path)
        if cut:
            raise ProfileError(f"GGUF directory inventory has too many files (limit {MAX_LISTED}); choose a specific model file",5)
        mix_here = _list_mix(path)
        if mix_here:
            return _plan_import_mix(path, mix_here, _holds([(path, _split_groups(shards))]))
        if not shards:
            strata_here, _ = _list_strata(path)
            if strata_here:
                return _plan_import_strata(path, is_dir=True)
            places = _folders_with_models(path,require_complete=True)
            if not places:
                raise ProfileError("no GGUF files found at the model import path (or in the folders inside it)", 5)
            scanned = []
            mixes = []
            for place in places:
                files, readers, truncated = _list_gguf(place)
                if files:
                    scanned.append((place, files, readers))
                    if truncated:
                        raise ProfileError(f"GGUF inventory has too many files in {place}; choose a specific model file",5)
                mixes.extend(_list_mix(place))
            if mixes:
                return _plan_import_mix(path, mixes, _holds([(p, _split_groups(f)) for p, f, _ in scanned]))
            if not scanned:
                return _plan_import_strata(places[0], is_dir=True)
            usable = [(place, files, readers, members) for place, files, readers in scanned
                      for _key, members in sorted(_split_groups(files).items(), key=lambda kv: kv[0]) if _known(members)]
            if len(usable) == 1:
                place, shards, ignored_auxiliary, members = usable[0]
                notes.append(f"The model files are in {place}.")
            else:
                place, shards, ignored_auxiliary = scanned[0]
                if len(usable) > 1 or len(scanned) > 1:
                    issues.append("multiple_model_groups")
                    folder_holds = _holds([(p, _split_groups(f)) for p, f, _r in scanned])
                else:
                    notes.append(f"The model files are in {place}.")
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith((".mix", ".mix1")):
        return _plan_import_mix(path, [path])
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith(".strata"):
        return _plan_import_strata(path, is_dir=False)
    elif stat.S_ISREG(details.st_mode) and path.name.lower().endswith(".gguf"):
        ignored_auxiliary = []
        try:                       # the picture reader that sits next to a chosen model file
            ignored_auxiliary = [c.name for c in path.parent.iterdir()
                                 if c.name.lower().startswith("mmproj") and c.name.lower().endswith(".gguf") and not is_primary_gguf_file(c)][:8]
        except OSError:
            pass
        if path.name.lower().startswith("mmproj") and not _primary_by_contents(path):
            raise ProfileError("this is a picture reader (mmproj), not a model. Choose the model's own "
                               ".gguf file; Strata finds the reader next to it", 5)
        if PLE_TABLE.fullmatch(path.name) and not _primary_by_contents(path):
            raise ProfileError("this is a PLE table, not a model. Choose the model's own .gguf or .mix file", 5)
        if (INKLING_AUX_GGUF.fullmatch(path.name.lower()) or DRAFT_LAYER.fullmatch(path.name.lower())) and not _primary_by_contents(path):
            raise ProfileError("this is a drafter or calibration file, not a model. Choose the model's own "
                               ".gguf file; Strata finds helper files next to it", 5)
        match = SHARD.fullmatch(path.name)
        if match:
            total = int(match.group(3))
            if not 1 <= total <= MAX_IMPORT_SHARDS:
                raise ProfileError("GGUF shard count must match its five-digit filename", 5)
            if not 1 <= int(match.group(2)) <= total:
                raise ProfileError("GGUF shard number is outside the declared set", 5)
            # The set of *observed* shards must not include generated names of absent siblings.
            # Probe present siblings in one directory walk rather than a stat
            # for every possible zero-padded index of an incomplete set.
            stem,suffix=match.group(1)+"-",path.name[match.end(2):]
            shards=[]
            with os.scandir(path.parent) as entries:
                for entry in entries:
                    name=entry.name
                    if not name.startswith(stem) or not name.endswith(suffix):
                        continue
                    number=name[len(stem):len(name)-len(suffix)]
                    if len(number)==5 and number.isascii() and number.isdigit() and 1<=int(number)<=total:
                        if entry.is_file() or name==path.name:
                            shards.append(Path(entry.path))
            if path not in shards:shards.append(path)
        else:
            shards = [path]
    else:
        raise ProfileError("model import needs a GGUF or .strata file or directory", 5)
    if not shards:
        raise ProfileError("no GGUF files found at the model import path", 5)
    shards.sort(key=lambda item: item.name)
    groups = _split_groups(shards)
    if len(groups) != 1 and "multiple_model_groups" not in issues:
        known_sets = [key for key, members in groups.items() if _known(members)]
        if len(known_sets) == 1:
            # one set in the folder is a model Strata knows: use it and say what else is there
            keep = known_sets[0]
            others = sorted(sorted(m, key=lambda x: x.name)[0].name for k, m in groups.items() if k != keep)
            shards = sorted(groups[keep], key=lambda item: item.name)
            notes.append("The folder also holds " + ", ".join(others[:6]) + (" and more" if len(others) > 6 else "") +
                         f"; Strata uses {shards[0].name} and leaves the others alone.")
            groups = {keep: shards}
        else:
            issues.append("multiple_model_groups")
            folder_holds = _holds([(shards[0].parent, groups)])
    if len(groups) == 1 and "multiple_model_groups" not in issues:
        (_, total), members = next(iter(groups.items()))
        found = {int(m.group(2)) for m in (SHARD.fullmatch(item.name) for item in members) if m} or {1}
        if total > MAX_IMPORT_SHARDS or len(members) != total or found != set(range(1, total + 1)):
            issues.append("incomplete_or_invalid_shard_set")
            sample = next((SHARD.fullmatch(item.name) for item in members if SHARD.fullmatch(item.name)), None)
            if sample and total <= MAX_IMPORT_SHARDS:        # #3478: name the files that are not there
                missing_shards = list(islice((f"{sample.group(1)}-{i:05d}{sample.string[sample.end(2):]}" for i in range(1, total + 1) if i not in found),128))
                if total-len(found)>len(missing_shards):
                    notes.append(f"{total-len(found)} shards are missing; the first {len(missing_shards)} are listed.")
    files = []
    source_stamps = {}
    source_inodes = set()
    for item in shards:
        try:
            try:
                stamp = gguf_preflight.GGUFFile._stamp(item.stat())
            except OSError:
                real_model_file(item)  # report a broken alias instead of a raw path errno
                raise
            file_info = _gguf_header(item)
            if gguf_preflight.GGUFFile._stamp(item.stat()) != stamp:
                raise ProfileError("GGUF changed during header inspection",5)
            if stamp[:2] in source_inodes:
                raise ProfileError("duplicate GGUF shard target",5)
            files.append(file_info)
            source_stamps[item] = stamp
            source_inodes.add(stamp[:2])
        except (ProfileError,OSError) as exc:
            issues.append(f"{item.name}: {exc}")
    metadata = None
    set_types = {} if len(shards)>1 else None
    declared_architecture = None
    declared_total = None
    observed_experts: set[str] = set()
    observed_tensor_count = 0
    observed_payload = 0
    # A missing sibling must not hide a damaged header on the shard the user did supply.
    if files and (not issues or (missing_shards and issues == ["incomplete_or_invalid_shard_set"])):
        for ordinal,item in enumerate(shards):
            try:
                inspected = inspect_metadata(item)
                if str(inspected.get("architecture") or "").lower() in {"clip","mmproj","dflash","dflash2","mtp","draft"}:
                    raise ProfileError("GGUF declares an auxiliary/projector architecture, not a standalone model",5)
                if not missing_shards and set_types is not None:
                    arch = inspected["architecture"]
                    if arch and declared_architecture and arch != declared_architecture:
                        raise ProfileError("GGUF model shards declare different architectures",5)
                    if arch:
                        declared_architecture = arch
                    # Each directory validated individually is not proof of a
                    # complete model set: duplicated tensor identities must fail.
                    split_fields={}
                    types = gguf_preflight.tensor_types(item,split_fields=split_fields)
                    if split_fields.get("split.no",ordinal)!=ordinal or split_fields.get("split.count",len(shards))!=len(shards):
                        raise ProfileError("GGUF shard metadata does not match its filename",5)
                    if "split.tensors.count" in split_fields:
                        total=split_fields["split.tensors.count"]
                        if type(total) is not int or not 0<total<=gguf_preflight.MAX_TENSORS:
                            raise ProfileError("GGUF declared tensor count is invalid",5)
                        if ordinal==0 or declared_total is None:
                            declared_total=total
                        elif total>declared_total:
                            raise ProfileError("GGUF shard declares a larger tensor count than the model set",5)
                    if len(types) != inspected["tensor_count_scanned"]:
                        raise ProfileError("GGUF directory count changed",5)
                    if len(set_types)+len(types) > gguf_preflight.MAX_TENSORS:
                        raise ProfileError("GGUF model set exceeds tensor inspection limit",5)
                    if any(name in set_types for name in types):
                        raise ProfileError("duplicate tensor across GGUF shards",5)
                    set_types.update(types)
                elif not missing_shards:
                    split_fields=gguf_preflight.validated_split_fields(item,source_stamps[item])
                    if split_fields.get("split.no",0)!=0 or split_fields.get("split.count",1)!=1:
                        raise ProfileError("GGUF declares missing sibling shards; select the complete named model set",5)
                    if "split.tensors.count" in split_fields and split_fields["split.tensors.count"]!=inspected["tensor_count_scanned"]:
                        raise ProfileError("GGUF shard does not match its declared tensor count",5)
            except (ProfileError,OSError) as exc:
                issues.append(f"{item.name}: {exc}")
                continue
            if missing_shards:
                continue
            if metadata is None:
                metadata = inspected
            observed_experts.update(inspected["expert_tensor_types"])
            observed_tensor_count += inspected["tensor_count_scanned"]
            observed_payload += int(inspected.get("payload_bytes_required") or 0)
    if not issues and declared_total is not None and observed_tensor_count!=declared_total:
        issues.append("GGUF model set does not match its declared tensor count")
    if not issues and metadata is not None and observed_tensor_count==0:
        # A metadata-only shard is valid within a tensor-bearing split set,
        # never as the complete model (including for external execution).
        issues.append("GGUF model set contains no tensors")
    q36_candidate = None
    inkling_candidate = None
    total_bytes = sum(item["bytes"] for item in files)
    model_dir = shards[0].parent
    if metadata is not None:
        arch = metadata["architecture"]
        if arch == "qwen35moe" and not issues:
            q36_candidate = _qwen36_candidate(shards, issues, notes, types=set_types)       # #5869: Qwen3.6-35B-A3B, the files its engine loads
        elif arch in INKLING_ARCHS and not issues:
            inkling_candidate = _inkling_candidate(shards, total_bytes, observed_experts, observed_tensor_count, model_dir, notes)
        tok_model = metadata.get("tokenizer_model")
        if not (isinstance(tok_model, str) and tok_model.strip()):
            notes.append("Tokenizer metadata is omitted; Strata will use an external or fallback tokenizer if needed.")
    is_inkling = metadata is not None and metadata["architecture"] in INKLING_ARCHS
    if is_inkling:
        projectors = []
        for vname in ("Inkling-2-Mini-Vision-v2.strata", "Inkling-2-Mini-Vision.strata"):          # 0.2.23's file, 0.2.22's file (the same weights)
            if (model_dir / vname).is_file():
                projectors.append({"name": vname, "status": "ok", "pinned": True,
                                   "plain": f"{vname} is the picture reader shard for Inkling-2-Mini; pictures will work."})
                break
        for n in sorted(ignored_auxiliary)[:8]:
            projectors.append({"name": n, "status": "ok", "pinned": False,
                               "plain": f"{n} is a picture reader next to Inkling-2-Mini; pictures will work."})
    else:
        projectors = [_assess_projector(model_dir / n) for n in sorted(ignored_auxiliary)[:8]]
    messages = list(notes)
    if folder_holds:
        several = len({h.get("folder") for h in folder_holds}) > 1
        names = [(f"{h['family']} {h['model']}" if h.get("model") else h["file"]) + (f" in {h['folder']}" if several else f" ({h['file']})")
                 for h in folder_holds[:8]]
        messages.append(f"The folder holds {len(folder_holds)} models: " + "; ".join(names) + (" and more" if len(folder_holds) > 8 else "") +
                        ". Choose the folder of the one you want, or type the path of its .gguf file.")
    if projectors:
        messages.extend(p["plain"] for p in projectors)
    native = (_swift_native(shards, observed_tensor_count, observed_experts)
              if metadata and metadata["architecture"] == "qwen4exp" and not issues else None)
    if native:
        messages.append(native["handoff"])
    candidate = native or q36_candidate or inkling_candidate or (_candidate_selection(shards) if not (metadata and metadata["architecture"] in ("qwen35moe", *INKLING_ARCHS)) else None)
    if metadata is not None and metadata["architecture"] == "hy_v4_flash":
        if observed_experts and observed_experts <= {"Q4_K", "Q6_K", "Q8_0", "BF16"} and "Q4_K" in observed_experts:
            hy4_model = "Q4_K_M"
        elif observed_experts and observed_experts <= {"Q4_K", "IQ2_XXS", "BF16"} and "IQ2_XXS" in observed_experts:
            hy4_model = "IQ2_AH"
        else:
            hy4_model = sorted(observed_experts)[0] if len(observed_experts) == 1 else "custom"
        candidate = {
            "family": "hy4-flash",
            "model": hy4_model,
            "basis": "hy4_flash_gguf",
            "expected_expert_types": sorted(observed_experts),
            "expected_tensor_count": observed_tensor_count,
            "setup_args_hint": ["--family", "hy4-flash", "--model", hy4_model, "--gguf-dir", str(shards[0].parent)],
        }
    if candidate is None and metadata is not None and not issues and metadata["architecture"] == "qwen4exp":
        candidate = _candidate_by_header(shards, observed_tensor_count, observed_payload, observed_experts)
        if candidate is None:
            candidate = _candidate_by_layout(shards, observed_tensor_count, observed_payload, observed_experts)
            if candidate is not None:
                messages.append(f"These files are not exactly a build Strata has tested; they have the layout of {candidate['family']} "
                                f"{candidate['model']}, so Strata uses them as that model. Check a few answers before you rely on them.")
    if "multiple_model_groups" in issues or "incomplete_or_invalid_shard_set" in issues:
        candidate = None                                  # nothing is chosen for the person
    extra_notes: list[str] = []
    if candidate is None and not issues:
        arch_raw = (metadata.get("architecture") if metadata else None) or ""
        if arch_raw == "qwen4exp":
            synth_family = "qwen"
        elif arch_raw == "qwen35moe":
            synth_family = "qwen36"
        elif arch_raw in INKLING_ARCHS:
            synth_family = "inkling-2-mini"
        elif arch_raw == "hy_v4_flash":
            synth_family = "hy4-flash"
        elif arch_raw in PLAMO3_ARCHS:
            synth_family = "plamo3-translate"
        elif arch_raw:
            synth_family = arch_raw
        else:
            synth_family = "qwen"
        synth_model = sorted(observed_experts)[0] if len(observed_experts) == 1 else "custom"
        candidate = {
            "family": synth_family,
            "model": synth_model,
            "basis": "custom_gguf",
            "expected_expert_types": sorted(observed_experts),
            "expected_tensor_count": observed_tensor_count,
            "external_engine_candidate": True,
        }
    elif candidate is not None and metadata is not None and candidate.get("basis") not in ("inkling2_gguf", "custom_gguf", "hy4_flash_gguf"):
        expected = set(candidate["expected_expert_types"])
        if expected and (not observed_experts or observed_experts - expected):
            advisory = (f"Custom expert quantization detected ({', '.join(sorted(observed_experts)) or 'none'}; "
                        f"expected {', '.join(sorted(expected))}); treating as a custom build.")
            extra_notes.append(advisory)
            messages.append(advisory)
            candidate["basis"] = "custom_expert_quant"
            candidate.pop("setup_args_hint", None)
            candidate["external_engine_candidate"] = True
    if candidate is not None and not native:
        basis = candidate.get("basis")
        official = basis in ("known_shard_names_only", "header_size_and_tensors", "published_file_name") or \
            (basis == "inkling2_gguf" and len(shards) == 1 and _official_inkling_gguf(shards[0].name, total_bytes))
        stem = SHARD.sub(lambda m: m.group(1) + ".gguf", shards[0].name)
        _custom_candidate_info(candidate, official=official, kind="gguf",
                               suggestion=gguf_preflight.general_name(shards[0]) or re.sub(r"(?i)\.gguf\Z", "", stem))
    for item, stamp in source_stamps.items():
        try:
            if gguf_preflight.GGUFFile._stamp(item.stat()) != stamp:
                raise OSError("identity changed")
        except OSError:
            issues.append(f"{item.name}: GGUF changed during model-set inspection")
    if issues:
        candidate = None
        if native and native["handoff"] in messages:
            messages.remove(native["handoff"])
        native = None
    return {"source": str(path), "model_dir": str(model_dir), "scope": "local_gguf_candidate", "files": files,
            "file_count": len(files), "total_bytes": total_bytes, "file_kind": "gguf",
            "custom": bool(candidate and candidate.get("custom")),
            "metadata": metadata, "candidate_selection": candidate,
            "plain_issues": list(dict.fromkeys((missing_words(missing_shards) if (i == "incomplete_or_invalid_shard_set" and missing_shards) else plain_issue(i)) for i in issues)),
            "observed_expert_types": sorted(observed_experts),
            "observed_tensor_count": observed_tensor_count,
            "ignored_auxiliary_files": sorted(ignored_auxiliary),
            "projectors": projectors, "messages": messages, "already_set_up": None if native else _already_set_up(shards, candidate),
            "reads_pictures": any(p["status"] in ("ok", "other_name") for p in projectors) and
            not any(i.endswith("unsupported_architecture") for i in issues),
            "folder_holds": folder_holds, "missing_shards": missing_shards,
            "file_set_status": "plausible" if not issues else "invalid_or_incomplete",
            "issues": issues, "adoption_status": "requires_architecture_quantization_tokenizer_and_engine_checks",
            "execution_compatibility": "unverified", "would_write": False,
            "notes": ["A known shard name is only a selection hint; it does not prove provenance or file integrity",
                      "Tensor directory, model-pack, engine version and hardware checks remain before adoption",
                      "No model is adopted or copied by this preview", *extra_notes]}
