"""The conversation cache budget on a PC with a lot of RAM (#7044).

The engine sizes the RAM that holds parked conversations itself when no `--conversation-cache-mib` is given: 40 % of the RAM that is
free once the model is loaded, at most 8192 MiB (engine/include/strata/core/conversation_memory.hpp, #3493).  One conversation above
about 490,000 tokens (about 16.7 KB a token on Qwen) never fits in 8 GiB, whatever the RAM, so an agent session that long reads its whole
prompt again on every turn.

This module lifts that cap on a PC that has the RAM, without an engine change: the same rule with the cap replaced by a share of the PC's
RAM, passed as the engine's own `--conversation-cache-mib` at the start (serve/server.py engine_args).  It only ever RAISES the budget:
whatever it cannot show to be above the engine's 8 GiB, it leaves to the engine (no flag), so a PC of 32 GiB or less, a model that fills the RAM,
an unreadable RAM figure and every explicit setting of the person behave as before.

  budget = min( 40 % of (free RAM now - the model's size - slack - the RAM floor),  25 % of the RAM of the PC,  128 GiB )

The free RAM is read before the model is loaded, so the model's file size (the most it can take) is taken off it; the engine's own gate
(`--conversation-cache-min-free-mib`, 2560 MiB) still refuses a park that would leave less than the floor free, whatever the budget.  Inside a
container the limit of its memory counts as the RAM (strata_control/cgroup_memory.py).

The model's size is the files the start names on `--native` and `--ple-gguf`, each distinct path counted once (relative paths are resolved
against the launch cwd).  A `--ple-gguf` n-gram table can be locked whole in RAM (`--ple-io ram`: mlock, never returned), so counting it as
free RAM over-commits the PC and can have the kernel OOM-kill the engine.  Split GGUF shards named by `--native` (or `--ple-gguf`) are summed
as one model.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)

ENGINE_AUTO_CAP_MIB = 8192        # the engine's own cap: nothing at or below it is worth a flag
SHARE_OF_FREE = 0.40              # the engine's share of the RAM left above its floor
SHARE_OF_TOTAL = 0.25             # never more than this share of the PC's RAM
CEILING_MIB = 131072              # 128 GiB
MODEL_SLACK_MIB = 4096            # K/V, scratch and the OS' share, beside the model file, when the engine's RAM use is estimated
DEFAULT_FLOOR_MIB = 2560          # the engine's --conversation-cache-min-free-mib default
STEP_MIB = 256


def budget_mib(total_mib: float, free_mib: float, model_mib: float, floor_mib: float = DEFAULT_FLOOR_MIB) -> int | None:
    """The budget in MiB when it is above what the engine picks on its own, else None (leave it to the engine)."""
    if not (math.isfinite(total_mib) and math.isfinite(free_mib) and math.isfinite(model_mib) and math.isfinite(floor_mib)):
        return None
    if total_mib <= 0 or free_mib <= 0:
        return None
    left = free_mib - max(0.0, model_mib) - MODEL_SLACK_MIB - max(0.0, floor_mib)
    if left <= 0 or not math.isfinite(left):
        return None
    mib = int(min(left * SHARE_OF_FREE, total_mib * SHARE_OF_TOTAL, CEILING_MIB))
    mib -= mib % STEP_MIB
    return mib if mib > ENGINE_AUTO_CAP_MIB else None


def _value(args: list, name: str) -> str | None:
    prefix = name + "="
    for i in range(len(args) - 1, -1, -1):
        tok = str(args[i])
        if tok == name and i + 1 < len(args):
            return str(args[i + 1])
        if tok.startswith(prefix):
            return tok[len(prefix):]
    return None


def _model_paths(raw: str, base: Path):
    """The file(s) one `--native` / `--ple-gguf` argument names, resolved against `base`."""
    p = Path(raw)
    if not p.is_absolute():
        p = base / p
    m = _GGUF_SHARD_RE.match(p.name)
    if m:
        stem, _idx_s, total_s, ext = m.groups()
        total_shards = int(total_s)
        if 1 <= total_shards <= 512:
            for shard_i in range(1, total_shards + 1):
                yield p.parent / f"{stem}-{shard_i:05d}-of-{total_shards:05d}{ext}"
            return
    yield p


def model_mib(args: list, *, cwd: str | os.PathLike | None = None) -> float:
    """The size in MiB of the trunk `--native` names plus a `--ple-gguf` n-gram table if one is named.
    Split GGUF shards are summed; each distinct resolved path counts once; relative paths resolve against `cwd`
    (the launch cwd when omitted); a file that cannot be read adds 0."""
    base = Path(cwd) if cwd is not None else Path(os.getcwd())
    total_bytes = 0
    seen: set[str] = set()
    args = list(args)
    for flag in ("--native", "--ple-gguf"):
        raw = _value(args, flag)
        if not raw:
            continue
        for p in _model_paths(raw, base):
            try:
                key = os.path.normcase(str(p.resolve()))
            except (OSError, RuntimeError):
                key = str(p)
            if key in seen:
                continue
            seen.add(key)
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
    return total_bytes / (1 << 20)


def wanted(args: list) -> bool:
    """False when the person set the cache themselves or turned conversation parking off (`--conversation-cache-mib`, `--prompt-cache 0`,
    `--conversation-cache-slots 0`): such a start is not touched."""
    if any(str(a) == "--conversation-cache-mib" or str(a).startswith("--conversation-cache-mib=") for a in args):
        return False
    for flag in ("--prompt-cache", "--conversation-cache-slots"):
        value = _value(args, flag)
        if value is not None and value.strip() in ("0", ""):
            return False
    return True


def host_ram_mib() -> tuple[float, float]:
    """(total, available) MiB of this PC's RAM, in a container its memory limit; (0, 0) when unknown."""
    try:
        from strata_control import split_engine
        total_gib, available_gib = split_engine.ram_gib()
        return total_gib * 1024.0, available_gib * 1024.0
    except Exception:  # noqa: BLE001 - an unreadable figure leaves the engine's own sizing
        return 0.0, 0.0


def args_with_budget(args: list, *, ram: tuple[float, float] | None = None, say=None,
                     cwd: str | os.PathLike | None = None) -> list:
    """`args` with `--conversation-cache-mib N` added when N is above the engine's 8 GiB and the start did not set it; else `args` as they are.
    `ram` is (total, available) MiB (tests; default: this PC).  `say` gets the one line that tells the person what was set.
    `cwd` resolves relative `--native` / `--ple-gguf` paths (default: the launch cwd)."""
    if os.environ.get("STRATA_NO_AUTO_CONVERSATION_CACHE") == "1" or not wanted(list(args)):
        return args
    total, free = ram if ram is not None else host_ram_mib()
    floor = _value(list(args), "--conversation-cache-min-free-mib")
    try:
        floor_mib = float(floor) if floor is not None else DEFAULT_FLOOR_MIB
    except ValueError:
        floor_mib = DEFAULT_FLOOR_MIB
    mib = budget_mib(total, free, model_mib(args, cwd=cwd), floor_mib)
    if mib is None:
        return args
    if say:
        say(f"conversation cache: {mib} MiB of this PC's {total / 1024:.0f} GiB of RAM (the engine alone stops at {ENGINE_AUTO_CAP_MIB} MiB); "
            "the engine still keeps its RAM floor free. `--conversation-cache-mib N` in the run config's args sets it, 0 turns it off")
    return [*args, "--conversation-cache-mib", str(mib)]
