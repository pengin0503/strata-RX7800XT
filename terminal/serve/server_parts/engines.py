"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the engines part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

from contextlib import nullcontext
import functools
import inspect
import json
import locale
import math
import mmap
import os
import queue
import re
import select
import signal
import time
import struct
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Iterator, Protocol
from strata_control import engine_component
from strata_control import reader_room
from strata_control import gpu_roles

from serve.server_parts.base import ENGINE_SILENCE_S
from serve.server_parts.engines_mix import (  # noqa: F401
    ByteTokenizer, is_mix_serve_config, matching_tokens, validate_resume_prefix_extension,
)


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""
    restarts = True        # the engine is gone, so the next request starts it again; False for an error raised while the engine is left running (#3961)


class EngineClosing(EngineDied):
    """#6055: the server stopped (or unloaded) the engine under a request it had already accepted, and the engine ended
    that request on the close's STOP before it finished.  The request failed; it did not end by itself: never a
    successful reply with no tokens and finish "length".  Nothing restarts the engine for it."""
    restarts = False


def died_note(e: Exception) -> str:
    """What an API error says about an EngineDied: the cause, and that the next request restarts the engine - only where it really is ended."""
    return f"{e}; the next request restarts it" if getattr(e, "restarts", True) else str(e)


class EngineStarting(RuntimeError):
    """The engine is (re)starting and has not said READY yet (#344): no context size to plan a request with - a 503,
    not a 400 about the prompt."""


class ClientGone(Exception):
    """#1999: the client hung up while its request was being prepared (an image URL downloading, a picture encoding or
    waiting for its turn): nothing is left to answer."""


class ServerStopping(RuntimeError):
    """The drain deadline (--shutdown-timeout) cancelled a request whose client may still be waiting for its answer."""


class ModelBusy(RuntimeError):
    """Explicit model controls must not interrupt active or queued requests."""


class QueueWaitExpired(RuntimeError):
    """An inference call waited too long for its first engine turn."""


class QueueCancelled(RuntimeError):
    """The client left before its first serial engine turn."""


class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""


class EngineNonFinite(ValueError):
    """#879: the engine's DONE (or a slot's BDONE) said `nonfinite`: a window's logits held a NaN or an infinity.  The
    engine wrote none of that window's tokens and drops every cached state that may carry the poison, so its next
    request reads the prompt from token 0.  Service.run sends a request that had produced nothing yet once more, and
    ends one that had started (as "length").  A ValueError, so a stream that has started reports it as an error event."""


class SessionRefused(ValueError):
    """Disk sessions: the engine refused or failed a SAVE / RESTORE and is still in step (`SERR <kind> <published>
    <reason>`).  `kind` is the engine's category - invalid (400), storage (507), memory (503), io (500); `published`:
    a save whose new file already replaced the old one before a later step (the folder flush) failed."""

    STATUS = {"invalid": 400, "storage": 507, "memory": 503, "io": 500}

    def __init__(self, kind: str, message: str, published: bool = False):
        super().__init__(message)
        self.kind = kind if kind in self.STATUS else "io"
        self.published = published

    @property
    def status(self) -> int:
        return self.STATUS[self.kind]


class EngineStuck(RuntimeError):
    """The engine process did not end after QUIT, terminate and kill: the server keeps it (and says so) rather than
    reporting its GPU and RAM as given back."""


HOOK_REASON_MAX = 300   # #5987: the most of a before_load command's own refusal line that goes into a 503


def hook_text(output) -> str:
    """A before_load command's output as text: UTF-8, else the system's own encoding (a Windows console tool writes its
    code page), never an error."""
    if not isinstance(output, bytes):
        return output or ""
    try:
        return output.decode("utf-8")
    except UnicodeDecodeError:
        return output.decode(locale.getpreferredencoding(False) or "utf-8", "replace")


def hook_reason(output, limit: int = HOOK_REASON_MAX, stderr=None) -> str:
    """#5987: the last non-empty line a before_load command wrote, made safe for an API message: control and format
    characters become spaces, runs of whitespace one space, at most `limit` characters ("..." marks a cut).  The two
    streams are read apart: the reason is stderr's last line, else stdout's - merged, their order depends on the
    command's buffering (a Python launcher's stdout to a pipe is flushed at its exit, after its stderr line).  "" when it
    wrote nothing."""
    for text in (stderr, output):
        for line in reversed(hook_text(text).splitlines()):
            if not line or line.isspace():
                continue
            s = " ".join("".join(" " if unicodedata.category(c)[0] == "C" else c for c in line).split())
            if s:
                return s if len(s) <= limit else s[:limit - 3].rstrip() + "..."
    return ""


def hook_echo(output, stream=None) -> None:
    """The before_load command's output, passed on to this server's own stdout (or `stream`: its stderr for the command's
    stderr), where it went before #5987 read it."""
    if not output:
        return
    lines = hook_text(output).splitlines()   # (a Windows command's \r\n would come out doubled through a text stream)
    if lines:
        print("\n".join(lines), file=stream or sys.stdout, flush=True)


class GpuBusy(RuntimeError):
    """The model is unloaded and the GPU has less free VRAM than min_free_vram_mib: something else (a game, another
    model server) is using it, so the engine is not started into the little that is left.  `retry_after`: seconds
    for the Retry-After header of the 503."""

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


# The page's only CSP directive: its preview frames (srcdoc) may not load any address. Other directives are left out
# on purpose: a frame made from srcdoc inherits the page's policy, and the opt-in "run scripts" preview needs its own inline script.
PAGE_CSP = "frame-src 'none'"


_UNLOAD_WAIT_FALSY = frozenset(("", "0", "false", "no", "off"))
_UNLOAD_WAIT_TRUTHY = frozenset(("1", "true", "yes", "on"))


def unload_wait(value, default: float) -> float:
    """#1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0 (answer "busy" at once, as before); 1 / true /
    yes: `default` seconds; a number of seconds above 1: that long (at most an hour)."""
    if value is None:
        return 0.0
    v = str(value).strip().lower()
    if v in _UNLOAD_WAIT_FALSY:
        return 0.0
    if v in _UNLOAD_WAIT_TRUTHY:
        return default
    try:
        val = float(v)
        if not math.isfinite(val):
            return default
        return min(3600.0, max(0.0, val))
    except ValueError:
        return default


ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")


_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs StrataEngine.__init__ again)


DRAFT_HEAD_FAIL = "the draft head does not fit"


DRAFT_HEAD_HINT = ("a smaller draft vocabulary needs less VRAM: --draft-vocab cyrillic (English, code and the Cyrillic "
                   "script) or --draft-vocab en (English and code, ~215 MiB less than the default). Start once with "
                   "it - START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                   "keeps it; or a smaller --context in setup.")


COMMIT_FAIL_HINT = ("Windows could promise only {left:.1f} GiB more memory (RAM + page file) while this start plans {planned:.1f} GiB "
                    "and keeps {floor:.1f} GiB free, so the engine may have run out of memory it can be given while RAM was still "
                    "free. A bigger page file helps: set it to \"System managed\" (System > About > Advanced system settings > "
                    "Performance > Advanced > Virtual memory), or start with a smaller context.")


def commit_failure_hint(text: str) -> str:
    """#5133 / #3725: a start that ended after the engine's own Windows commit-limit warning (#1607: "N GiB of it is left, but this
    run plans M GiB") is told the page file is the thing to change; "" when the start's log has no such warning."""
    from serve import commit_limit
    warned = commit_limit.commit_warning(text)
    if not warned:
        return ""
    return ". memory: " + COMMIT_FAIL_HINT.format(left=warned["left_gib"], planned=warned["planned_gib"], floor=warned["floor_gib"])


def start_failure_hint(log: str | None, offset: int) -> str:
    """#474: what to change when the engine stopped at the start because the MTP draft head did not fit the VRAM
    left: the engine's own `strata mtp:` lines after that failure (0.1.36+: what it needs, what is free, the smaller
    subsets), else the same advice in words for an older engine.  "" for any other failure: the log says why."""
    text = start_log_text(log, offset)
    if not text:
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return commit_failure_hint(text)
    said = [x.strip()[len("strata mtp: "):] for x in text.splitlines()
            if x.strip().startswith("strata mtp: ") and ("draft head over" in x or "hint:" in x)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)


def start_log_text(log: str | None, offset: int, limit: int = 1 << 20) -> str:
    """Everything this engine start has written to the log so far (at most `limit` bytes), "" when there is no log."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, offset))
            return f.read(limit).decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""


def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [x.rstrip() for x in lines if x.strip()][-n:]
    if not lines:
        return ""
    return "\nthe engine log's last lines:\n" + "\n".join("  " + x for x in lines)


# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)
_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero", 0xC0000096: "privileged instruction"}


def engine_exit_words(rc: int | None) -> str:
    """What a process's exit status says, in words: "killed by signal 4 (SIGILL, Illegal instruction)" (a negative status
    on Linux / macOS), a Windows NTSTATUS crash code, or "exit code N".  "" when there is no status."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"


_CRASH_SIGNALS = frozenset(int(getattr(signal, n))
                           for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                           if hasattr(signal, n))


def engine_crashed(rc: int | None) -> bool:
    """True when the engine process was ended by the system (an illegal instruction, a bad memory access, the
    out-of-memory killer, a missing DLL ...) rather than leaving by itself: nothing a second try fixes."""
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in _CRASH_SIGNALS
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000      # an NTSTATUS error code


def cpu_isa_words() -> tuple:
    """(text, missing): the CPU's model and which of AVX / AVX2 / FMA / F16C it reports (Linux: /proc/cpuinfo), and the
    ones of those it lacks.  ("", []) where it cannot be read."""
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return "", []
    model, flags = "", set()
    for line in text.splitlines():
        low = line.lower()
        if not model and low.startswith("model name"):
            model = line.split(":", 1)[1].strip()
        elif not flags and low.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
        if model and flags:
            break
    have = ", ".join(f"{f} {'yes' if f in flags else 'NO'}" for f in ("avx", "avx2", "fma", "f16c", "avx512f"))
    missing = [f for f in ("avx", "avx2", "fma", "f16c") if f not in flags]
    return f"{model or 'this CPU'} ({have})", missing


def start_exit_note(rc: int | None, exe=None) -> str:
    """The sentence the start error carries about how the engine process ended (the engine log is silent when the
    system ends it): "" without a status, else a line, with the CPU's AVX flags after an illegal instruction."""
    words = engine_exit_words(rc)
    if not words:
        return ""
    note = f"\nthe engine process ended: {words}"
    if sys.platform.startswith("linux"):
        try:                                        # systemd-oomd ended it (serve/oomd_pacer.py): say so in plain words
            from serve.oomd_pacer import killed_words
            note += killed_words(rc)
        except (ImportError, OSError, ValueError, RuntimeError):
            pass
    try:                                            # 0xC0000135: say which DLL (the loader prints nothing)
        from serve.loader_diag import missing_note
        note += missing_note(rc, exe)
    except (ImportError, OSError, ValueError, RuntimeError):
        pass
    if rc is not None and ((rc < 0 and os.name != "nt" and -rc == int(getattr(signal, "SIGILL", 4))) or
                           (rc & 0xFFFFFFFF) == 0xC000001D):
        isa, missing = cpu_isa_words()
        note += "\n  An illegal instruction: the engine ran an instruction this CPU cannot execute"
        if isa and missing:
            note += f" ({', '.join(m.upper() for m in missing)} missing; {isa})"
        elif isa:
            note += f"; the CPU reports AVX, AVX2, FMA and F16C ({isa}), so this is a bug in the engine"
        note += ".  Please report it with the CPU model (github.com/Niko1221/Strata/issues)."
    return note


def start_log_marks(log: str | None, offset: int) -> list:
    """The GPU runtime failure texts (TRANSIENT_START_MARKS) this start wrote to the log: what lets a retry notice say the
    GPU runtime failed.  [] when none, or no log."""
    text = start_log_text(log, offset, limit=64 * 1024)
    return [m for m in TRANSIENT_START_MARKS if m in text] if text else []


# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (STRATA_START_RETRIES, default 3; 0: never).
TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")


def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."


def conversation_slots(engine) -> int | None:
    """How many conversations the engine's cache holds: its --conversation-cache-slots argument, which is known
    before the engine has started (a lazy start has reported no INFO line yet), else the INFO line it reported."""
    args = engine.spawn[1] if hasattr(engine, "spawn") else ()
    try:
        i = args.index("--conversation-cache-slots")
        if i + 1 < len(args):
            return int(args[i + 1])
    except ValueError:
        pass
    slots = (getattr(engine, "info", None) or {}).get("conversation_cache_slots")
    return slots if isinstance(slots, int) and not isinstance(slots, bool) else None


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    mib_ok = isinstance(mib, int) and not isinstance(mib, bool)
    last = hist[-1] if hist else None
    return {"enabled": mib_ok and mib > 0, "budget_mib": mib if mib_ok else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}


_BTRACE = bool(os.environ.get("STRATA_BATCH_TRACE"))


def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)


# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267; a GPU wait on the host ran out and the window was discarded, #5160 - the Intel engine ends after it):
# the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished",
                  "ERR verify: the GPU stopped waiting")


_STAGE_PART_RE = re.compile(r"([0-9]{1,5})-([0-9]{1,5}) \(CUDA([0-9]{1,2})\)")
_EXPERT_CACHE_DEV_RE = re.compile(r"--expert-cache-device([123])")
_VISIBLE_DEVICES_RE = re.compile(r"[0-9]{1,5}(?:,[0-9]{1,5}){0,15}")
_BSTAT_RE = re.compile(r"BSTAT ([1-9][0-9]{0,8}) ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9}) ([1-9][0-9]{0,9})\r?\n?")
_PSTAT_RE = re.compile(r"PSTAT (?:[2-9]|1[0-6]) [1-9][0-9]{0,10}(?: (?:0|[1-9][0-9]{0,10})){2,16}\r?\n?")
_HIP_DEVICE_RE = re.compile(r"device\s+(\d+):\s*(.*)$")
_HIP_ARCH_RE = re.compile(r"arch\s+(gfx[0-9a-f]+)\s*,\s*([\d.]+)\s*GiB(.*)$")
_HIP_COMPILED_FOR_RE = re.compile(r"compiled for \(([^)]*)\)")
_ARCH_SPLIT_RE = re.compile(r"[;,\s]+")
_DIGITS_RE = re.compile(r"\d+")


def parse_engine_stage_line(line: str) -> list[dict] | None:
    """Accept only the engine's final, contiguous stage plan (inclusive layer ends)."""
    prefix = "strata serve: layer split: layers "
    suffix = ", one hand-off per window"
    if not line.startswith(prefix) or not line.rstrip("\r\n").endswith(suffix):
        return None
    body = line.rstrip("\r\n")[len(prefix):-len(suffix)]
    parts = body.split(", ")
    if not 2 <= len(parts) <= 16:
        return None
    stages, next_layer = [], 0
    for i, part in enumerate(parts):
        match = _STAGE_PART_RE.fullmatch(part)
        if match is None:
            return None
        first, last, ordinal = map(int, match.groups())
        if first != next_layer or last < first or last > 65535 or ordinal > 15:
            return None
        stages.append({"stage": i, "layer_start": first, "layer_end": last,
                       "engine_ordinal": ordinal})
        next_layer = last + 1
    return stages


def read_engine_stage_log(path: str | None, start: int, limit: int = 2 << 20) -> list[dict]:
    """Read this engine start only; oversized/unavailable logs leave placement unknown."""
    if not path or start < 0:
        return []
    try:
        with open(path, "rb") as source:
            source.seek(start)
            data = source.read(limit + 1)
    except OSError:
        return []
    if len(data) > limit:
        return []
    for line in reversed(data.decode("utf-8", errors="replace").splitlines()):
        stages = parse_engine_stage_line(line)
        if stages is not None:
            return stages
    return []


def helper_gpus(cfg: dict, env: dict | None) -> list[tuple[int, str]]:
    """The cards the engine uses beside the ones the config's "gpu" names - helper expert caches
    (--expert-cache-device1..3, CUDA1..3) and a peer tier (--peer-device N) - as (nvidia-smi number, role). The engine
    names them by CUDA ordinal; CUDA_VISIBLE_DEVICES with CUDA_DEVICE_ORDER=PCI_BUS_ID maps an ordinal to its card.
    Empty when that list is missing or ambiguous: the Monitor then shows the configured cards only, as before."""
    order = visible_device_order(env, cfg.get("backend"))
    if len(order) < 2:
        return []
    args = [str(a) for a in (cfg.get("args") or [])]
    found: list[tuple[int, str]] = []
    seen_gpus: set[int] = set()
    for i in range(len(args) - 1):
        a, value = args[i], args[i + 1]
        ordinal, role = None, None
        m = _EXPERT_CACHE_DEV_RE.fullmatch(a)
        if m and (value == "auto" or (value.isdigit() and int(value) > 0)):
            ordinal, role = int(m.group(1)), "helper cache"
        elif a == "--peer-device" and value.isdigit() and int(value) > 0:
            ordinal, role = int(value), "peer tier"
        if ordinal is not None and ordinal < len(order):
            gpu = order[ordinal]
            if gpu not in seen_gpus:
                seen_gpus.add(gpu)
                found.append((gpu, role))
    return found


def visible_device_order(env: dict | None, backend: str | None) -> list[int]:
    """Map engine ordinals to OS GPU indices only when the visibility list is unambiguous."""
    if backend not in (None, "cuda", "hip"):
        return []
    if backend != "hip" and (env or {}).get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return []
    name = "HIP_VISIBLE_DEVICES" if backend == "hip" else "CUDA_VISIBLE_DEVICES"
    value = (env or {}).get(name)
    if not isinstance(value, str) or not _VISIBLE_DEVICES_RE.fullmatch(value):
        return []
    devices = [int(part) for part in value.split(",")]
    return devices if all(0 <= device <= 65535 for device in devices) and len(set(devices)) == len(devices) else []


def monitored_gpu(cards: list[int], env: dict | None, backend: str | None) -> int:
    """The card the Monitor reads, numbered as the GPU readers number them (serve/telemetry.py: AMD in KFD order, NVIDIA by PCI bus).
    The config's own cards when it names any. Otherwise the card the engine's environment shows it first: an "Automatic" AMD start
    (hip_auto_devices) or the person's own HIP_VISIBLE_DEVICES runs the engine on card N while the Monitor used to read card 0, an idle
    card next to it (#4640). 0 when the environment does not say, or says it ambiguously (visible_device_order)."""
    if cards:
        return cards[0]
    order = visible_device_order(env, backend)
    return order[0] if order else 0


def parse_batch_window_sample(line: str) -> dict | None:
    """Read an opt-in engine BSTAT sample; rows are verifier work, not emitted tokens."""
    if len(line) > 80:
        return None
    match = _BSTAT_RE.fullmatch(line)
    if match is None:
        return None
    windows, rows, active, elapsed_ms = map(int, match.groups())
    if rows > windows * 8 or active > rows or elapsed_ms > 86_400_000:
        return None
    return {"windows": windows, "processed_rows": rows, "active_rows": active,
            "elapsed_ms": elapsed_ms}


def parse_stage_in_flight_sample(line: str) -> dict | None:
    """Read bounded PSTAT host scheduling spans; these are not GPU utilization."""
    if len(line) > 256 or _PSTAT_RE.fullmatch(line) is None:
        return None
    parts = line.strip().split(" ")
    stages, elapsed_us = int(parts[1]), int(parts[2])
    in_flight_us = [int(value) for value in parts[3:]]
    if len(in_flight_us) != stages or elapsed_us > 86_400_000_000 or \
            any(value > elapsed_us for value in in_flight_us):
        return None
    return {"elapsed_us": elapsed_us, "in_flight_us": in_flight_us}


class _RequestOwned:
    """#4451: a per-request control field of a --batch engine.  With batch slots several requests run on their own
    threads, and the control lines serve one at a time; a field every request writes (`_ctl_mode`, `_ctl_result`,
    `_yielded`, `_last_done`, `_ctl_erred`) must not be seen by another request that gets the lines next.  So each
    thread has its own copy; one request at a time, it is the one attribute as before."""

    def __init__(self, default=None):
        self.default = default

    def __set_name__(self, owner, name):
        self.name = name

    def _store(self, obj):
        d = obj.__dict__
        if d.get("batch"):
            tl = d.get("_own_tl")
            if tl is None:
                tl = threading.local()
                d["_own_tl"] = tl
            return tl.__dict__
        plain = d.get("_own_plain")
        if plain is None:
            plain = {}
            d["_own_plain"] = plain
        return plain

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return self._store(obj).get(self.name, self.default)

    def __set__(self, obj, value):
        self._store(obj)[self.name] = value


def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


def vision_log_size(log=None) -> int:
    """How long the encoder's stderr file is now (0 when there is none): a start reads only what it wrote after this."""
    try:
        name = getattr(log, "name", None)
        if not isinstance(name, (str, bytes, os.PathLike)):  # #6467: never pass an int fd from os.fdopen()
            return 0
        return os.path.getsize(name) if name else 0
    except (OSError, TypeError):
        return 0


def vision_log_tail(log=None, limit: int = 16384, since: int = 0) -> str:
    """The last `limit` bytes of the encoder's stderr file (`log` is the file object it was started with; "" when there
    is none or it cannot be read), but nothing from before `since` (the file's size when this start began: a log that several starts share)."""
    try:
        name = getattr(log, "name", None)
        if isinstance(name, (str, bytes, os.PathLike)) and name:  # #6467: open(int) would wrap and close the log fd
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(since, f.tell() - limit))
                return f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    return ""


# What the CUDA / HIP runtimes print when the reader has no code for the card it runs on (a binary built without that
# architecture: #3669, the Windows cuda12 package's reader on a Pascal card).
_VISION_ARCH_SIGNS = ("device kernel image is invalid", "no kernel image is available", "im2col failed",
                      "unsupported gpu architecture", "invalid device function", "unknown gpu architecture")


def vision_start_error(line: str, log=None, code: int | None = None, waited: float | None = None, strays=(), since: int = 0) -> str:
    """The message when the image encoder answered something other than READY.  #1445: a card in the Exclusive_Process
    compute mode (or one another process holds) refuses the encoder's CUDA context with "busy or unavailable"; that
    cause is named instead of leaving the user the first line of a traceback.  `log` is the encoder's stderr file, whose
    tail is searched too (the CUDA error is printed there).  An encoder that dies before it prints anything (#3645, #3444,
    #3669, #3697) used to give a blank sentence: now the last lines of its stderr, its exit status (`code`) and, for a
    kernel-image error, the card/architecture hint come with it.  `waited`: it said nothing for that many seconds.  `strays`: lines it printed on
    its output before it ended that were not an answer (a debugger's, a library's); they are searched for the causes below and named in the message."""
    text = line.strip()
    tail = vision_log_tail(log, since=since)
    both = (text + chr(10) + chr(10).join(strays) + chr(10) + tail).lower()
    if "busy or unavailable" in both:
        return ("the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) "
                "is/are busy or unavailable\"). This is usually the compute mode Exclusive_Process: only one process "
                "may use the card, and the engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode "
                "--format=csv; set it back with: sudo nvidia-smi -c DEFAULT (or run the encoder on another card). "
                "First line from the encoder: " + (text or "(none)"))
    lines = [x.strip() for x in tail.splitlines() if x.strip()]
    room = reader_room.find((text + chr(10) + chr(10).join(strays) + chr(10) + tail).splitlines())
    if room:                                           # a card another program filled: ggml's cudaMalloc line, then an abort the reader cannot answer for
        asked = (f" (it asked for {room.need_mib:.0f} MiB" + (f" on its card {room.device}" if room.device is not None else "") + ")") if room.need_mib else ""
        said = [text, *strays, *lines]
        evidence = (next((x for x in reversed(said) if "malloc failed" in x.lower()), None)
                    or next((x for x in reversed(said) if "failed to allocate" in x.lower()), text))
        return "the vision encoder did not start: the graphics card has no room for it" + asked + ". From the encoder: " + evidence.strip()[:300]
    if any(sign in both for sign in _VISION_ARCH_SIGNS):
        evidence = next((x for x in reversed(lines) if any(sign in x.lower() for sign in _VISION_ARCH_SIGNS)), text)
        return ("the vision encoder did not start: it has no code for this graphics card (a kernel-image error: the "
                "picture reader in this engine package was built for other card generations than yours). Update the "
                "engine, or read pictures on the CPU (Models, Read pictures, Image encoder device: CPU; or run setup "
                "again with --vision cpu). From the encoder: " + evidence[:300])
    if text:
        msg = "the vision encoder did not start: " + text
    elif waited is not None:
        msg = f"the vision encoder did not start: it said nothing for {waited:g} s (it never reported READY)"
    else:
        msg = "the vision encoder did not start: it ended without saying anything"
    extra = []
    if code is not None:
        words = engine_exit_words(code)
        if words:
            extra.append(words)
    if strays:
        extra.append("it also printed on its output: " + " | ".join(x[:120] for x in list(strays)[-3:]))
    shown = [x for x in lines[-3:] if x != text]
    if shown:
        extra.append("last lines of its log: " + " | ".join(x[:200] for x in shown))
    if extra:
        msg += " (" + "; ".join(extra) + ")"
    return msg


class VisionNoRoom(RuntimeError):
    """The picture reader could not start because its card has no room for it (`room`: strata_control.reader_room.NoRoom)."""

    def __init__(self, message: str, room):
        super().__init__(message)
        self.room = room


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    roles, _ = gpu_roles.saved_roles(cfg)       # "gpu_roles" (Main / Helper / Off per card) wins unless "gpu" was edited by hand
    if roles is not None:
        legacy = _gpu_numbers(cfg.get("gpu"))
        return legacy if legacy else gpu_roles.engine_order(roles)     # Main LAST; Off cards left out; [] when every card is Off
    return _gpu_numbers(cfg.get("gpu"))


def _gpu_numbers(g) -> list[int]:
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def gpu_roles_active(cfg: dict) -> bool:
    """True when the run settings carry usable "gpu_roles": the card order is the person's (Main last), never re-sorted by speed."""
    return gpu_roles.saved_roles(cfg)[0] is not None


def gpu_all_off(cfg: dict) -> bool:
    """Every card is set to Off ("gpu_roles" with no card on, or "gpu_none": true)."""
    roles, _ = gpu_roles.saved_roles(cfg)
    return roles is not None and not any(r != "off" for r in roles.values())


def card_roles_lines(cfg: dict) -> list[str]:
    """The plain lines printed at start: the roles (cards numbered as nvidia-smi numbers them), a hand-edited "gpu" that beat them, and the
    all-Off case.  SystemExit when every card is Off and the engine cannot start without one (the CUDA, HIP and SYCL engines)."""
    roles, problem = gpu_roles.saved_roles(cfg)
    out = [f"[strata] {problem}"] if problem else []
    if roles is None:
        return out
    if gpu_all_off(cfg):
        if cfg.get("backend") in ("cpu", "metal") or sys.platform == "darwin":
            out.append("[strata] every graphics card is Off: " + gpu_roles.CPU_ONLY_LINE)
            return out
        raise SystemExit("[strata] every graphics card is set to Off, and this engine cannot start without one. Turn a card on "
                         "(Main or Helper) in the app or with strata launch --gpu-roles.")
    word = {"main": "Main", "helper": "Helper", "off": "Off"}
    out.append("[strata] card roles: " + ", ".join(f"{word[r]} GPU {i}" for r in ("main", "helper", "off")
                                                    for i in sorted(roles) if roles[i] == r) + " (numbers as nvidia-smi gives them)")
    return out


def engine_binary(exe: str, cfg: dict | None = None) -> str:
    """The file that holds the engine's own option strings, for a feature check that reads it.  The Intel launcher
    (sycl/serve/strata-sycl.sh) is a shell script that runs its repo's STRATA_SYCL_BIN (default build-sycl-aot/strata)
    in a container, so the check reads that binary, not the script.  Any other `exe` is the engine itself."""
    text = str(exe or "")
    if engine_component.is_reference(text):
        try:
            resolved = engine_component.expand(text, cfg, full=False)
            if resolved:
                text = str(resolved)
        except Exception:  # noqa: BLE001 - unresolved component falls back cleanly
            pass
    p = Path(text)
    if p.name == "strata-sycl.sh":
        rel = ((cfg or {}).get("env") or {}).get("STRATA_SYCL_BIN") or os.environ.get("STRATA_SYCL_BIN") \
            or "build-sycl-aot/strata"
        b = p.resolve().parents[2] / rel
        if b.is_file():
            return str(b)
    return text


def engine_silence_s(cfg: dict) -> float:
    """#481: the config's "engine_silence_s" - seconds an engine may print nothing during a request before the server
    ends it (default ENGINE_SILENCE_S; 0 = wait forever).  ValueError for anything but a number >= 0."""
    v = cfg.get("engine_silence_s")
    if v is None:
        return ENGINE_SILENCE_S
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0 (0 = no limit), not {v!r}')
    return float(v)


def layer_split_value(cfg: dict) -> str:
    """#644: the config's "layer_split" as the engine's --layer-split value: "auto" (the default), or the FIRST LAYER of
    each later GPU's share - one rising number per GPU after the first, e.g. "24,36,42" for 4 GPUs (layers 0-23 on the
    first card, 24-35, 36-41, 42 to the end) - as a string or a JSON list ([24, 36, 42]).  ValueError with the format
    and an example for anything else, such as per-card layer counts ("24,16,12,12")."""
    v = cfg.get("layer_split")
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
        return "auto"
    n = len(gpu_list(cfg))
    items = v if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, (str, int)) else None
    vals = []
    for x in items or []:
        try:
            if isinstance(x, bool) or isinstance(x, float):
                raise ValueError
            vals.append(int(str(x).strip()))
        except ValueError:
            vals = None
            break
    want = max(n - 1, 1)
    example = ",".join(str(round(48 * (i + 1) / (want + 1))) for i in range(want))
    hint = (f'"layer_split" is the first layer of each later GPU, one rising number per GPU after the first '
            f'({want} for {n} GPUs), not a count of layers per card - e.g. "{example}" (or [{example.replace(",", ", ")}])'
            f' for an even share of 48 layers, or "auto" (the default) to place them by each card\'s free VRAM')
    if not vals:
        raise ValueError(f"{hint}; got {v!r}")
    if n > 1 and len(vals) != n - 1:
        raise ValueError(f"{hint}; got {len(vals)} number(s) ({v!r}) for {n} GPUs")
    if vals[0] < 2 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"{hint}; got {v!r}, which does not rise from 2 or more")
    return ",".join(str(x) for x in vals)


def layer_split_of(cfg: dict) -> bool:
    """Several GPUs in the config are a layer split, unless the args put the later card(s) to another use: with
    --peer-device the second card is an expert-cache tier, and the engine refuses that beside --layer-split (#665)."""
    return len(gpu_list(cfg)) > 1 and "--peer-device" not in cfg["args"]


def own_path_context_warning(cfg: dict, args: list, vram_mib: float | None) -> str | None:
    """The sentence for a Qwen3.6 start whose --max-context does not fit its one card (strata_control/own_path_fit.py, the rule setup's menu
    uses); None for any other model, a context that fits, or a card that is not known.  Nothing about the start changes."""
    try:
        from strata_control import custom_models, own_path_fit
        fit = custom_models.own_path_inputs(cfg) or own_path_fit.from_model_name(cfg.get("model_name"))      # a custom build: the closest published size's rule
        if not fit or not vram_mib or "--max-context" not in args:
            return None
        ctx = int(args[args.index("--max-context") + 1])
        return own_path_fit.warning(fit, float(vram_mib) / 1024, ctx, own_path_fit.MENU)
    except Exception:                                        # noqa: BLE001 - an estimate that fails says nothing; the engine still says what does not fit
        return None


PARALLEL_MAX = 8      # without a layer split the engine's batch window holds at most 8 rows (kVerifyNarrowT); --batch-mtp waves more through it


SPLIT_MAX_LANES = 8   # the all-cards split engine runs 1..8 lanes (strata_control/split_engine.py MAX_LANES)


def parallel_flag_conflicts(cfg: dict) -> bool:
    """`--parallel N` next to the saved engine args' own --batch/--slots is refused, except for the all-cards split engine's run config (split_config's
    "split_engine_note"): its --batch is its lane count, and "parallel" sets it (parallel_args). The app's Concurrent requests reaches the server this way."""
    args = cfg.get("args", [])
    return ("--batch" in args or "--slots" in args) and not cfg.get("split_engine_note")


def parallel_args(cfg: dict, args: list[str]) -> list[str]:
    """#465 (opt-in): "parallel": N in the config - up to N requests decode together in the engine's batch slots
    (--batch N); more wait their turn.  1 or absent: one request at a time, as before.  A value the engine cannot use
    is said and passed on: the engine warns and adjusts (recommend, never force)."""
    if cfg.get("split_engine_note") and "--batch" in args:
        # the all-cards split engine: its run config carries --batch N (its lanes); "parallel" (the Terminal's --parallel, the app's Concurrent requests) sets N
        n = cfg.get("parallel")
        if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
            idx = args.index("--batch")
            if idx + 1 < len(args):
                args[idx + 1] = str(min(n, SPLIT_MAX_LANES))
            else:
                args.append(str(min(n, SPLIT_MAX_LANES)))
        return []
    if cfg.get("arch") in ("inkling2_loop", "inkling2", "inkling2_loop_text"):
        # Inkling-2-Mini supports native 1..64 continuous batching (`--parallel 1|4|8|32|64`)!
        if "--parallel" in args or "--batch" in args or "--slots" in args:
            return []
        n = cfg.get("parallel")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 1:
            return []
        return ["--parallel", str(min(n, 64))]
    if "--batch" in args or "--slots" in args:
        return []
    n = cfg.get("parallel")
    if n is None or n is False:
        return []
    if isinstance(n, bool) or not isinstance(n, int):
        print(f'[strata] "parallel" must be a whole number of requests (2..{PARALLEL_MAX}), not {n!r}: ignored',
              flush=True)
        return []
    if n <= 1:
        return []
    # (on a layer split the pipelined groups each hold up to 8 slots - 16 in a HIP engine with wide windows - so more than 8 is
    # not a limit there: the engine says how many slots it runs, INFO batch_slots)
    if (n > PARALLEL_MAX and "--batch-mtp" not in args and os.environ.get("STRATA_BATCH_MTP", "0") in ("", "0")
            and not layer_split_of(cfg)):
        print(f'[strata] "parallel": {n} - the engine runs at most {PARALLEL_MAX} requests together; it will use '
              f"{PARALLEL_MAX}", flush=True)
    return ["--batch", str(n)]


_POOL_CORES_OK = re.compile(r"^[0-9]+(-[0-9]+(:[0-9]+)?)?(,[0-9]+(-[0-9]+(:[0-9]+)?)?)*$")


def pool_cores_args(cfg: dict, args: list[str]) -> list[str]:
    """Experimental, off by default: "pool_cores": "0,2,4,6" (or "2-14:2", or a list of numbers) in the config pins the CPU
    expert workers to exactly those logical processors (--pool-cores; docs/DETAILS.md, "Which logical processors the CPU
    workers use").  The engine warns about two entries on one core or the host's own and leaves out processors the process may
    not use; a text this cannot read is said here and ignored (recommend, never force).  An engine option already in the args wins."""
    value = cfg.get("pool_cores")
    if value is None or value is False or value == "" or value == []:
        return []
    if "--pool-cores" in args:
        return []
    if isinstance(value, list) and value and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        text = ",".join(str(v) for v in value)
    elif isinstance(value, str):
        text = value.replace(" ", "")
    else:
        text = ""
    if not _POOL_CORES_OK.match(text):
        print(f'[strata] "pool_cores" must be logical processor numbers like "0,2,4,6" or "2-14:2", not {value!r}: ignored '
              "(the CPU workers keep their default placement)", flush=True)
        return []
    return ["--pool-cores", text]


def profile_shape(path: str) -> tuple[int, int] | None:
    """An expert profile's (layers, experts per layer), from its header (tools/make_profile.py's format), or None
    when the file is missing, is not one or is shorter than the pairs its header promises."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    ver, nl, ne, _, n = struct.unpack("<5I", head[4:])
    if ver == 0 or nl == 0 or ne == 0 or n > nl * ne:
        return None
    return (nl, ne) if size >= 24 + 4 * n else None


def learned_profile_args(cfg: dict, args: list[str]) -> list[str]:
    """#477 (opt-in): "expert_profile_save": "<path>" in the config has the engine (0.1.36+) save what its adaptive
    tier learned there - on QUIT and every "expert_profile_save_every" minutes (10 by default, 0 = at QUIT only) -
    and the next start begins from it instead of the config's --expert-profile, when it is a profile of the same
    model (its header's layers and experts match); otherwise from the config's own, as before.  A relative path is
    the engine's (the config's "cwd").  Without the key, the arguments are the config's, unchanged."""
    save = cfg.get("expert_profile_save")
    if not isinstance(save, str) or not save.strip() or "--expert-profile-save" in args:
        return args
    args = args + ["--expert-profile-save", save]
    every = cfg.get("expert_profile_save_every")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and math.isfinite(every) and every >= 0:
        args += ["--expert-profile-save-every", str(every)]
    try:
        ep_idx = args.index("--expert-profile")
    except ValueError:
        ep_idx = -1
    if 0 <= ep_idx < len(args) - 1:
        i = ep_idx + 1
        here = cfg.get("cwd") or "."
        learned = profile_shape(save if os.path.isabs(save) else os.path.join(here, save))
        base = profile_shape(args[i] if os.path.isabs(args[i]) else os.path.join(here, args[i]))
        if learned is not None and learned == base:
            args[i] = save
    return args


DRAFT_COSTS_DEFAULT_PLATFORMS = ("darwin",)   # Metal: the taken-over table measured above live costs there (M5 Max: Q2_0 code +2.6 %, chat +2.4 %, JSON +0.2 %; IQ3_S +0.2 / +0.6 / +0.7 %)


def draft_costs_default(platform: str | None = None) -> bool:
    """Repeatable output (owner decision) is the default only where the table was measured at or above live costs: Metal.  On CUDA (RTX PRO 5000, IQ3_S: code
    -1.5 %, chat -1.5 %, JSON +1.9 % against live costs) and HIP the engine keeps live costs, as an engine started without --draft-costs does.  `"draft_costs": true`
    in a config turns the table on anywhere (tests and A/Bs), `"draft_costs": false` turns it off."""
    return (platform or sys.platform) in DRAFT_COSTS_DEFAULT_PLATFORMS


_engine_texts_lock = threading.Lock()
_engine_texts: dict = {}


def engine_has_text(exe: str, needle: bytes) -> bool | None:
    """Does the engine program contain `needle` (an option it knows)?  None when it cannot be read.  Read once per path, size and time."""
    try:
        st = os.stat(exe)
    except (OSError, ValueError):
        return None
    key = (str(exe), st.st_size, st.st_mtime_ns, needle)
    with _engine_texts_lock:
        if key in _engine_texts:
            return _engine_texts[key]
    try:
        with open(exe, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            result: bool | None = data.find(needle) >= 0
    except (OSError, ValueError):
        result = None
    with _engine_texts_lock:
        if len(_engine_texts) >= 256:
            _engine_texts.clear()
        _engine_texts[key] = result
    return result


def draft_costs_dir() -> Path:
    """Where the learned draft cost tables live: beside the saved tunings (strata_control/presets.py), in the user's Strata settings folder
    (%APPDATA%\\Strata\\draft-costs, ~/.config/strata/draft-costs), which the Windows uninstaller's "remove my data" deletes with them.
    STRATA_DRAFT_COSTS_DIR: another folder (tests and test jobs, which never write into a real settings folder)."""
    explicit = os.environ.get("STRATA_DRAFT_COSTS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    from strata_control import profiles
    return profiles.profile_dir().parent / "draft-costs"


def gpu_speed_scores(indices: list[int]) -> dict[int, float] | None:
    """Multiprocessors x max clock for each NVIDIA card, numbered as nvidia-smi numbers them (the CUDA driver API,
    which every driver ships: no toolkit needed); None when it cannot say for every one of them."""
    code = (
        "import ctypes,sys,os\n"
        "os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'\n"
        "lib=ctypes.CDLL('nvcuda.dll' if os.name=='nt' else 'libcuda.so.1')\n"
        "assert lib.cuInit(0)==0\n"
        "n=ctypes.c_int()\n"
        "assert lib.cuDeviceGetCount(ctypes.byref(n))==0\n"
        "for i in range(n.value):\n"
        "    d=ctypes.c_int()\n"
        "    assert lib.cuDeviceGet(ctypes.byref(d),i)==0\n"
        "    sm=ctypes.c_int(); mhz=ctypes.c_int()\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(sm),16,d)\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(mhz),13,d)\n"
        "    print(i,sm.value,mhz.value)\n")
    try:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=30, env=env)
        got = {}
        for line in r.stdout.splitlines():
            i, sm, khz = (int(x) for x in line.split())
            got[i] = float(sm) * float(khz)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return got if all(i in got and got[i] > 0 for i in indices) else None


def hip_speed_scores(indices: list[int], root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, float] | None:
    """AMD on Linux: SIMDs x max engine clock of each card, from the KFD topology (the order setup and the engine use
    for "gpu" there: the GPU nodes in node order).  None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted((int(n) for n in os.listdir(root) if n.isdigit()))
    except OSError:
        return None
    cards = []
    for n in nodes:
        try:
            with open(os.path.join(root, str(n), "properties")) as fh:
                props = {}
                for line in fh:
                    kv = line.split()
                    if len(kv) == 2:
                        props[kv[0]] = kv[1]
            simd, clk = int(props.get("simd_count", 0)), int(props.get("max_engine_clk_fcompute", 0))
        except (OSError, ValueError):
            continue
        if simd > 0:
            cards.append(float(simd) * float(clk or 1))
    got = dict(enumerate(cards))
    return got if all(i in got for i in indices) else None


def igpu_cards(indices: list[int], archs: dict[int, str] | None) -> set[int]:
    """The cards of `indices` that are integrated (their memory is the system RAM, and they usually draw the desktop)."""
    return {i for i in indices if archs and archs.get(i) in HIP_IGPU_ARCHS}


#: AMD chips that share the system memory (an iGPU): never preferred over a card that has memory of its own.
HIP_IGPU_ARCHS = engine_component.HIP_IGPU_ARCHS      # one list, also what the package choice counts (#6650)


def parse_hip_devices(text: str) -> list[dict]:
    """`strata-device --list-devices`: [{"index", "name", "arch", "vram_gb", "bus", "integrated", "cannot_run"}], numbered as the HIP runtime numbers them."""
    found: list[dict] = []
    for line in text.splitlines():
        s = line.strip()
        m = _HIP_DEVICE_RE.match(s)
        if m:
            found.append({"index": int(m.group(1)), "name": m.group(2).strip(), "arch": "", "vram_gb": 0.0, "bus": "", "integrated": False, "cannot_run": None})
            continue
        if not found:
            continue
        a = _HIP_ARCH_RE.match(s)
        if a and not found[-1]["arch"]:
            found[-1]["arch"], found[-1]["vram_gb"] = a.group(1), float(a.group(2))
            found[-1]["integrated"] = "integrated" in a.group(3)      # a newer engine says so itself
            p = re.search(r"\b(?:pci|bus)\s*:?\s*([0-9a-fA-F:.]+)", a.group(3), re.IGNORECASE)
            if p:
                found[-1]["bus"] = _norm_pci_bus(p.group(1))
        elif s.startswith("cannot run:"):
            found[-1]["cannot_run"] = s[len("cannot run:"):].strip()
        elif not found[-1]["bus"]:
            p = re.match(r"^(?:pci(?:\s+bus(?:\s+id)?)?|bus)\s*:?\s+([0-9a-fA-F:.]+)$", s, re.IGNORECASE)
            if p:
                found[-1]["bus"] = _norm_pci_bus(p.group(1))
    for d in found:
        d["integrated"] = d["integrated"] or d["arch"] in HIP_IGPU_ARCHS
    return found


def hip_no_card_message(devices: list[dict]) -> str:
    """The plain line when the engine has code for none of the computer's cards."""
    cards = ", ".join(f"{d['name'] or 'graphics card'} ({d['arch'] or 'unknown'}{', integrated' if d['integrated'] else ''})" for d in devices)
    built = next((m.group(1) for d in devices for m in [_HIP_COMPILED_FOR_RE.search(d["cannot_run"] or "")] if m), "")
    text = f"[strata] none of this computer's graphics cards has code in this Strata engine{f' (it is built for {built})' if built else ''}. Cards found: {cards}."
    note = engine_component.no_package_note([d["arch"] for d in devices])
    return text + (f" {note}" if note else "")


def pick_hip_devices(devices: list[dict]) -> tuple[list[int] | None, str | None]:
    """Which card an "Automatic" start runs on: (HIP_VISIBLE_DEVICES to set, or None to leave the runtime's own order; a plain problem or
    None).  Cards this engine has no code for are skipped, and so are integrated chips while a card of its own can run (#3203: a mini PC's
    Radeon 760M is HIP's device 0 and the engine died on it; the RX 6800 XT behind it was never tried).  When device 0 is already the right
    kind nothing changes."""
    if not devices:
        return None, None
    runnable = [d for d in devices if not d["cannot_run"]]
    if not runnable:
        return None, hip_no_card_message(devices)
    pool = [d for d in runnable if not d["integrated"]] or runnable
    if devices[0] in pool:
        # device 0 runs, as before; a card the engine has no code for is not shown to it at all (#6015: such a card visible to the engine
        # can stop it at start), and the order of the others is kept
        return ([d["index"] for d in runnable] if len(runnable) < len(devices) else None), None
    best = max(pool, key=lambda d: (round(d["vram_gb"]), -d["index"]))
    return [best["index"]], None


def _norm_pci_bus(bus: str) -> str:
    """Normalize a PCI bus ID (`00000000:03:00.0`, `0000:03:00.0`, `03:00.0`) to `dddd:bb:dd.f`, or `""`."""
    s = str(bus or "").strip().lower()
    m = re.fullmatch(r"(?:([0-9a-f]{1,8}):)?([0-9a-f]{1,2}):([0-9a-f]{1,2})(?:\.([0-9a-f]))?", s)
    if not m:
        return ""
    dom, bus_num, dev, fn = m.groups()
    return f"{int(dom or '0', 16):04x}:{int(bus_num, 16):02x}:{int(dev, 16):02x}.{int(fn or '0', 16):x}"


def _norm_hip_card_name(name: str) -> str:
    """Normalize a GPU display name (or `gpu_cards` entry like `RX 9060 XT|0000:03:00.0`) for OS-to-HIP matching."""
    n = str(name or "").split("|", 1)[0].strip()
    for junk in ("NVIDIA GeForce ", "NVIDIA ", "GeForce ", "AMD Radeon ", "AMD ", "Intel(R) ", "Intel "):
        if n.lower().startswith(junk.lower()):
            n = n[len(junk):]
            break
    n = re.sub(r"\((?:tm|r)\)|[™®]", "", n, flags=re.IGNORECASE)
    return " ".join(n.lower().split())


def _split_hip_card_entry(value: str) -> tuple[str, str]:
    """Split a `gpu_cards` entry (`name|bus`) into `(normalized_name, normalized_pci_bus)`."""
    parts = str(value or "").split("|", 1)
    return _norm_hip_card_name(parts[0]), (_norm_pci_bus(parts[1]) if len(parts) > 1 else "")


def explain_hip_device_map(indices: list[int], gpu_cards: dict | None, devices: list[dict]) -> tuple[list[int] | None, str | None]:
    """Translate OS/UI card indices (`gpu_cards`) to HIP runtime ordinals from `strata-device --list-devices`.
    Matches unique PCI bus IDs first when supplied by both sides, then unique normalized card names (never guessing on duplicate
    identities). Returns `(mapped_ordinals, ambiguity_reason)`."""
    if not indices or not isinstance(gpu_cards, dict) or not gpu_cards or not devices:
        return None, None
    os_cards: list[tuple[int, str, str, str]] = []
    for k, v in gpu_cards.items():
        try:
            os_idx = int(str(k).strip())
        except ValueError:
            continue
        raw = str(v or "").split("|", 1)[0].strip()
        want, bus = _split_hip_card_entry(str(v or ""))
        os_cards.append((os_idx, want, bus, raw))
    if not os_cards:
        return None, None
    os_cards.sort(key=lambda item: item[0])
    hip_devs = [
        (int(d["index"]), _norm_hip_card_name(str(d.get("name") or "")), _norm_pci_bus(str(d.get("bus") or d.get("pci_bus_id") or "")))
        for d in devices
        if "index" in d
    ]
    if not hip_devs:
        return None, None

    used_os: set[int] = set()
    used_hip: set[int] = set()
    os_to_hip: dict[int, int] = {}

    # Pass 1: unique PCI bus ID on both sides.
    os_bus_counts: dict[str, int] = {}
    for _, _, bus, _ in os_cards:
        if bus:
            os_bus_counts[bus] = os_bus_counts.get(bus, 0) + 1
    hip_bus_map: dict[str, list[int]] = {}
    for hip_idx, _, bus in hip_devs:
        if bus:
            hip_bus_map.setdefault(bus, []).append(hip_idx)
    for os_idx, _, bus, _ in os_cards:
        if bus and os_bus_counts.get(bus) == 1 and len(hip_bus_map.get(bus, ())) == 1:
            hip_idx = hip_bus_map[bus][0]
            if hip_idx not in used_hip:
                os_to_hip[os_idx] = hip_idx
                used_os.add(os_idx)
                used_hip.add(hip_idx)

    # Pass 2: unique normalized card name across remaining unmapped cards/devices.
    rem_os = [(os_idx, want, raw) for os_idx, want, _, raw in os_cards if os_idx not in used_os]
    rem_hip = [(hip_idx, dn) for hip_idx, dn, _ in hip_devs if hip_idx not in used_hip]
    os_name_counts: dict[str, int] = {}
    for _, want, _ in rem_os:
        if want:
            os_name_counts[want] = os_name_counts.get(want, 0) + 1
    hip_exact_map: dict[str, list[int]] = {}
    for hip_idx, dn in rem_hip:
        if dn:
            hip_exact_map.setdefault(dn, []).append(hip_idx)
    for os_idx, want, _ in rem_os:
        if want and os_name_counts.get(want) == 1 and len(hip_exact_map.get(want, ())) == 1:
            hip_idx = hip_exact_map[want][0]
            if hip_idx not in used_hip:
                os_to_hip[os_idx] = hip_idx
                used_os.add(os_idx)
                used_hip.add(hip_idx)

    # Pass 2b: unique 1-to-1 substring match among still-unmapped cards/devices.
    rem_os = [(os_idx, want, raw) for os_idx, want, _, raw in os_cards if os_idx not in used_os]
    rem_hip = [(hip_idx, dn) for hip_idx, dn, _ in hip_devs if hip_idx not in used_hip]
    sub_cands: dict[int, list[int]] = {}
    hip_claims: dict[int, int] = {}
    for os_idx, want, _ in rem_os:
        if not want:
            continue
        cands = [hip_idx for hip_idx, dn in rem_hip if dn and (want in dn or dn in want)]
        sub_cands[os_idx] = cands
        for hip_idx in cands:
            hip_claims[hip_idx] = hip_claims.get(hip_idx, 0) + 1
    for os_idx, want, _ in rem_os:
        cands = sub_cands.get(os_idx, [])
        if want and os_name_counts.get(want) == 1 and len(cands) == 1 and hip_claims.get(cands[0]) == 1:
            os_to_hip[os_idx] = cands[0]
            used_os.add(os_idx)
            used_hip.add(cands[0])

    if all(i in os_to_hip for i in indices):
        return [os_to_hip[i] for i in indices], None

    rem_os_by_idx = {os_idx: (want, raw) for os_idx, want, _, raw in os_cards if os_idx not in used_os}
    ambig: list[str] = []
    for i in indices:
        if i in os_to_hip or i not in rem_os_by_idx:
            continue
        want, raw = rem_os_by_idx[i]
        cands = sub_cands.get(i, [])
        if want and (os_name_counts.get(want, 0) > 1 or len(cands) > 1 or (len(cands) == 1 and hip_claims.get(cands[0], 0) > 1)):
            label = raw or want
            if label not in ambig:
                ambig.append(label)
    if ambig:
        return None, f"ambiguous duplicate card name ({', '.join(ambig)}) without PCI bus IDs from strata-device"
    return None, None


def map_hip_devices_by_cards(indices: list[int], gpu_cards: dict | None, devices: list[dict]) -> list[int] | None:
    """Translate OS/UI card indices (WMI/DXGI order in `gpu_cards`) to HIP runtime ordinals from `strata-device --list-devices`.
    Returns mapped HIP ordinals in the same stage order as `indices`, or None when any selected card cannot be uniquely matched."""
    return explain_hip_device_map(indices, gpu_cards, devices)[0]


def parallel_slots(cfg: dict) -> int:
    """How many batch slots the config asks for (0 = none): the args' own --batch/--slots/--parallel, else "parallel"."""
    args = cfg.get("args") or ()
    for k in ("--batch", "--slots", "--parallel"):
        try:
            i = args.index(k)
        except ValueError:
            continue
        try:
            return int(args[i + 1])
        except (IndexError, ValueError):
            return 0
    n = cfg.get("parallel")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 else 0


def _dir_writable(p: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=p):
            return True
    except OSError:
        return False


def sh_stream_warning(env: dict, cfg: dict) -> str | None:
    """#3895: the shared-expert fork (STRATA_SH_STREAM=1) together with KV streaming (--kv-resident) made one Windows RX 6900 XT fail on the first
    request ("verify: unspecified launch failure"); each alone, or Linux, did not. A warning, not a refusal: the person set the variable, the
    engine runs as asked, and the line says what to take out."""
    if os.name != "nt" or str(env.get("STRATA_SH_STREAM", "")).strip() in ("", "0"):
        return None
    if not any(str(a) == "--kv-resident" for a in (cfg.get("args") or ())):
        return None
    return ("[strata] WARNING: STRATA_SH_STREAM=1 with --kv-resident (KV streaming) failed on the first request on one Windows RX 6000 PC "
            "(\"verify: unspecified launch failure\", #3895). If the engine stops that way, take STRATA_SH_STREAM out of the config's env "
            "(AMD runs without it by default) or run without --kv-resident, and tell us the card and the driver.")


def card_note(cfg: dict, env: dict) -> str | None:
    """One plain line that ties the engine's own numbering to the person's: the engine counts the cards it is given from 0 ("GPU 0",
    "CUDA0" in its log), so a person who chose GPU 1 would read "GPU 0" and think the choice was lost.  Said only when the two differ
    (NVIDIA, numbered as nvidia-smi numbers them); None otherwise."""
    if cfg.get("backend") == "hip" or not gpu_list(cfg):
        return None
    mine = [x.strip() for x in str((env or {}).get("CUDA_VISIBLE_DEVICES", "")).split(",") if x.strip() != ""]
    if not mine or mine == [str(i) for i in range(len(mine))]:
        return None
    names = [f"CUDA{i}" for i in range(len(mine))]
    if len(mine) == 1:
        return f"[strata] running on GPU {mine[0]} (as nvidia-smi numbers it); the engine's log calls it GPU 0 / CUDA0"
    return (f"[strata] cards in stage order: GPU {', then GPU '.join(mine)} (as nvidia-smi numbers them); the engine's log calls them "
            f"{', '.join(names)} - the first runs the first layers and the picture reader, the last runs the head and the draft layer")


def build_arch_numbers(value) -> list[int]:
    """The CUDA architectures of a BUILD.json `archs` value as sorted numbers.  The Linux packages write ONE string ("60;61;70;75;80;86;120;89");
    other builds write a list ([75, 86], ["sm_75", "compute_89"]); "60,61 70" is read too.  A string used to be walked character by
    character, which said "built for sm_0, sm_1, sm_2 ..." on every Pascal card (0.2.16 retest, p1004)."""
    if value is None or value == "":
        return []
    parts = list(value) if isinstance(value, (list, tuple, set)) else _ARCH_SPLIT_RE.split(str(value))
    found = set()
    for part in parts:
        m = _DIGITS_RE.search(str(part))
        if m:
            found.add(int(m.group()))
    return sorted(found)


def engine_arch_note(cfg: dict, cards: dict[int, int] | None = None, built: dict | None = None) -> str | None:
    """#4662: a compiled engine holds code for the architectures it was built for (BUILD.json "archs"); on a card of another one a long prompt
    ends in "unspecified launch failure" (the kernels it needs are a trap there).  One plain line when a card this run uses is not covered
    (NVIDIA; a build with PTX also covers newer cards).  Said, never refused: the engine is started as asked.  `cards`: {nvidia-smi number:
    compute capability x 10}; `built`: the BUILD.json dict - both read here when not given.  None when everything is covered or unknown."""
    try:
        if cfg.get("backend") == "hip":
            return None
        if built is None:
            exe = cfg.get("exe")
            if not isinstance(exe, str) or engine_component.is_reference(exe):
                return None
            built = json.loads((Path(exe).parent / "BUILD.json").read_text(encoding="utf-8-sig"))
        archs = build_arch_numbers(built.get("archs"))
        if not archs:
            return None
        if cards is None:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"], capture_output=True, stdin=subprocess.DEVNULL, text=True,
                               errors="replace", timeout=10)
            cards = {int(i): int(round(float(c) * 10)) for i, c in (ln.split(",") for ln in (r.stdout or "").strip().splitlines())}
        used = gpu_list(cfg) or sorted(cards)
        archs_set = set(archs)
        max_arch = archs[-1]
        has_ptx = bool(built.get("ptx"))
        miss = sorted({cards[i] for i in used if i in cards and cards[i] not in archs_set and not (has_ptx and cards[i] > max_arch)})
        if not miss:
            return None
        names = ", ".join(f"sm_{m}" for m in miss)
        return (f"[strata] this engine was built for {', '.join(f'sm_{a}' for a in archs)}, but a graphics card in use is {names}: long prompts "
                "can stop with \"unspecified launch failure\". Update the engine (./setup.sh --update, or `strata update`) so it is built for every card in this PC.")
    except Exception:
        return None


def prepare_mix_serve_launch(
    cfg: dict,
    exe: str,
    base_env: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build sanitized ``strata-mix --serve`` args (without leading binary/--serve) and env."""
    from serve import mix_serve_adapter
    from serve.server_parts.engines_mix import apply_mix_track1_4_env, ensure_rocm_ld_library_path, _parse_track14_bool

    model_path = str(cfg.get("model") or cfg.get("mix_model") or "")
    ple_path = str(cfg.get("ple") or cfg.get("ple_path") or "")
    raw_ctx = cfg.get("n_ctx") or cfg.get("ctx") or cfg.get("max_context") or 32768
    n_ctx = 32768 if isinstance(raw_ctx, bool) else int(raw_ctx)
    kv_format = str(cfg.get("kv_format") or cfg.get("kv") or "auto")
    os_profile = str(
        cfg.get("os_profile")
        or ("win11-wddm" if sys.platform == "win32" else "linux-headless")
    )
    frspec_profile = str(cfg.get("frspec_profile") or "default")
    sampling = cfg.get("sampling") if isinstance(cfg.get("sampling"), dict) else {}
    raw_temp = sampling.get("temperature")
    if raw_temp is None:
        raw_temp = cfg.get("temperature")
    try:
        temperature = 0.6 if raw_temp is None or isinstance(raw_temp, bool) else float(raw_temp)
    except (TypeError, ValueError, OverflowError):
        temperature = 0.6
    if not math.isfinite(temperature) or temperature < 0.0:
        temperature = 0.6
    default_chunk = (
        4096
        if mix_serve_adapter.normalize_os_profile(os_profile) in ("linux-headless", "linux-display")
        else 2048
    )
    raw_chunk = cfg.get("prefill_chunk") or default_chunk
    requested_chunk = default_chunk if isinstance(raw_chunk, bool) else int(raw_chunk)
    raw_hip_graph = cfg.get("use_hip_graph")
    use_hip_graph = ((sys.platform != "win32") if raw_hip_graph is None
                     else _parse_track14_bool(raw_hip_graph, "use_hip_graph"))
    raw_loras = cfg.get("loras")
    if raw_loras is None:
        raw_loras = cfg.get("lora")
    if raw_loras is None and cfg.get("lora_path"):
        raw_loras = {
            "path": str(cfg.get("lora_path")),
            "scale": cfg.get("lora_scale", 1.0),
        }

    plan = mix_serve_adapter.build_mix_serve_plan(
        binary_path=exe,
        model_path=model_path,
        ple_path=ple_path,
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        frspec_profile=frspec_profile,
        temperature=temperature,
        enable_mtp_rejection_sampling=_parse_track14_bool(cfg.get("mtp_rejection_sampling", True), "mtp_rejection_sampling"),
        requested_prefill_chunk=requested_chunk,
        use_hip_graph=use_hip_graph,
        loras=raw_loras,
        base_env=base_env,
    )
    # StrataEngine prepends `[exe, "--serve", *args]`, so strip the leading binary and "--serve".
    args = list(plan.argv[2:])
    env = dict(plan.env)
    for k in plan.unset_env:
        env.pop(k, None)
    if isinstance(cfg.get("adaptive_spec_len"), bool):
        env["STRATA_ADAPTIVE_SPEC_LEN"] = "1" if cfg["adaptive_spec_len"] else "0"
    env = apply_mix_track1_4_env(cfg, env)
    env = ensure_rocm_ld_library_path(env, exe=exe)
    _record_mix_launch_loras(args, build_mix_lora_metadata(plan.loras))
    return args, env


_MIX_LAUNCH_LORAS_LOCK = threading.Lock()
_MIX_LAUNCH_LORAS_BY_ARGS: dict[tuple[str, ...], list[dict]] = {}


def _record_mix_launch_loras(args: list[str] | tuple[str, ...], loras: list[dict]) -> None:
    key = tuple(str(a) for a in args)
    with _MIX_LAUNCH_LORAS_LOCK:
        if len(_MIX_LAUNCH_LORAS_BY_ARGS) >= 64:
            _MIX_LAUNCH_LORAS_BY_ARGS.clear()
        _MIX_LAUNCH_LORAS_BY_ARGS[key] = [dict(item) for item in loras]


def build_mix_lora_metadata(loras: object) -> list[dict]:
    """Normalize configured LoRAs into runtime metadata dicts (index, path, scale, estimated_vram_mib)."""
    from serve import mix_serve_adapter

    specs = mix_serve_adapter.normalize_lora_specs(loras)
    out: list[dict] = []
    for idx, spec in enumerate(specs):
        est_mib = mix_serve_adapter.estimate_lora_vram_mib([spec])
        out.append(
            {
                "index": idx,
                "path": spec.path,
                "scale": float(spec.scale),
                "estimated_vram_mib": float(est_mib),
            }
        )
    return out


def extract_mix_loras_from_args(args: list[str] | tuple[str, ...] | None) -> list[dict]:
    """Extract configured LoRA metadata from ``strata-mix`` CLI arguments."""
    if not args:
        return []
    seq = [str(a) for a in args]
    with _MIX_LAUNCH_LORAS_LOCK:
        cached = _MIX_LAUNCH_LORAS_BY_ARGS.get(tuple(seq))
    if cached is not None:
        return [dict(item) for item in cached]

    raw_specs: list[dict] = []
    i = 0
    while i < len(seq):
        tok = seq[i]
        if tok == "--lora" and i + 1 < len(seq):
            path = seq[i + 1]
            scale = 1.0
            i += 2
            if i + 1 < len(seq) and seq[i] == "--lora-scale":
                try:
                    cand = float(seq[i + 1])
                    scale = cand if math.isfinite(cand) else 1.0
                except ValueError:
                    scale = 1.0
                i += 2
            raw_specs.append({"path": path, "scale": scale})
        elif tok == "--lora-scaled" and i + 2 < len(seq):
            path = seq[i + 1]
            try:
                cand = float(seq[i + 2])
                scale = cand if math.isfinite(cand) else 1.0
            except ValueError:
                scale = 1.0
            raw_specs.append({"path": path, "scale": scale})
            i += 3
        else:
            i += 1
    return build_mix_lora_metadata(raw_specs)


def validate_lora_scale_request(
    index: object,
    scale: object,
    lora_count: int | None = None,
) -> tuple[int, float]:
    """Validate runtime LoRA scale inputs hardware-free.

    Raises:
        ValueError: invalid type, negative index, non-finite scale, or invalid lora_count.
        IndexError: index >= lora_count when lora_count is provided.
    """
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"index must be an integer >= 0, got {index!r}")
    if index < 0:
        raise ValueError(f"index must be >= 0, got {index}")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"scale must be a finite number, got {scale!r}")
    try:
        scale_f = float(scale)
    except OverflowError:
        raise ValueError("scale must fit a finite engine float") from None
    if not math.isfinite(scale_f) or abs(scale_f) > 3.4028234663852886e38:
        raise ValueError(f"scale must be finite, got {scale!r}")
    if lora_count is not None:
        if isinstance(lora_count, bool) or not isinstance(lora_count, int) or lora_count < 0:
            raise ValueError(f"lora_count must be an integer >= 0, got {lora_count!r}")
        if index >= lora_count:
            raise IndexError(f"LoRA index {index} out of range (loaded={lora_count})")
    return index, scale_f


_LORA_IDX_ERR_MARKS = ("invalid lora idx", "invalid_lora_index", "invalid lora index", "out of range")


def _check_lora_cmd_response(line: str, cmd_name: str) -> str:
    text = (line or "").strip()
    if not text:
        raise RuntimeError(f"empty response from engine for {cmd_name}")
    if text.startswith("ERR"):
        msg = text[3:].strip() or f"engine refused {cmd_name} command"
        low = msg.lower()
        if any(m in low for m in _LORA_IDX_ERR_MARKS):
            raise IndexError(msg)
        raise ValueError(msg)
    return text


def _lora_ack_fields(line: str, command: str, names: tuple[str, ...]) -> tuple:
    """Native mix_main_serve.inl uses name=value; older engines use positions."""
    text = _check_lora_cmd_response(line, command)
    parts = text.split()
    if parts[:2] != ["OK", command]:
        raise RuntimeError(f"unexpected {command} response: {text!r}")
    args = parts[2:]
    try:
        if args and "=" in args[0]:
            fields = {}
            for arg in args:
                key, value = arg.split("=", 1)
                if key in fields:
                    raise ValueError
                fields[key] = value
            args = [fields[name] for name in names]
        if len(args) != len(names):
            raise ValueError
        indices = tuple(int(v) for v in args[:-1])
        scale = float(args[-1])
        if min(indices) < 0 or not math.isfinite(scale):
            raise ValueError
        return (*indices, scale)
    except (KeyError, ValueError):
        raise RuntimeError(f"malformed {command} response: {text!r}") from None


def parse_lora_scale_response(line: str) -> tuple[int, float]:
    return _lora_ack_fields(line, "LORA_SCALE", ("idx", "scale"))


def parse_lora_layer_mask_response(line: str) -> tuple[int, int, int, float]:
    values = _lora_ack_fields(line, "LORA_LAYER_MASK", ("idx", "start", "end", "scale"))
    if values[2] < values[1]:
        raise RuntimeError(f"invalid LORA_LAYER_MASK range: {line!r}")
    return values


_TASK_INTENT_ALIASES: dict[str, str] = {
    "default": "general",
    "chat": "general",
    "general": "general",
    "japanese": "general",
    "japanese_chat": "general",
    "code": "coding",
    "coding": "coding",
    "agent": "coding",
    "pi_coding": "coding",
    "stem": "stem",
    "math": "stem",
    "science": "stem",
    "reasoning": "stem",
    "logic": "stem",
    "vision": "vision",
    "multimodal": "vision",
    "image": "vision",
    "creative": "creative",
    "uncensored": "creative",
    "story": "creative",
    "writing": "creative",
    "roleplay": "creative",
}

_ROUTE_SCALE_PROFILES: dict[str, dict[str, float]] = {
    "general": {
        "japanese_fix": 1.0,
        "omp_v3": 0.8,
        "antislop_v2": 1.0,
        "swiftfly_2_0": 0.7,
        "stem_rft_v4": 0.5,
        "cot_compress_rft": 0.8,
        "uncensored_r2": 0.35,
        "pi_coding_070": 0.5,
    },
    "coding": {
        "japanese_fix": 0.95,
        "omp_v3": 0.65,
        "antislop_v2": 0.8,
        "swiftfly_2_0": 0.55,
        "stem_rft_v4": 0.55,
        "cot_compress_rft": 0.85,
        "uncensored_r2": 0.25,
        "pi_coding_070": 0.8,
    },
    "stem": {
        "japanese_fix": 0.95,
        "omp_v3": 0.85,
        "antislop_v2": 0.6,
        "swiftfly_2_0": 0.5,
        "stem_rft_v4": 0.75,
        "cot_compress_rft": 0.7,
        "uncensored_r2": 0.25,
        "pi_coding_070": 0.55,
    },
    "vision": {
        "japanese_fix": 1.0,
        "omp_v3": 0.6,
        "antislop_v2": 0.7,
        "swiftfly_2_0": 0.6,
        "stem_rft_v4": 0.0,
        "cot_compress_rft": 0.7,
        "uncensored_r2": 0.3,
        "pi_coding_070": 0.4,
    },
    "creative": {
        "japanese_fix": 1.0,
        "omp_v3": 0.6,
        "antislop_v2": 1.0,
        "swiftfly_2_0": 0.75,
        "stem_rft_v4": 0.25,
        "cot_compress_rft": 0.5,
        "uncensored_r2": 0.5,
        "pi_coding_070": 0.3,
    },
}

_CODING_KEYWORDS = (
    "```", "def ", "class ", "function ", "import ", "pytest", "unittest",
    "refactor", "debug", "compile", "typescript", "python", "rust", "c++",
    "sql", "git ", "コーディング", "コード", "バグ", "リファクタ", "実装",
)
_STEM_KEYWORDS = (
    "theorem", "proof", "integral", "derivative", "equation", "matrix",
    "physics", "chemistry", "calculate", "probability", "eigenvalue",
    "数学", "証明", "微分", "積分", "方程式", "物理", "化学", "推論",
)
_CREATIVE_KEYWORDS = (
    "story", "novel", "poem", "roleplay", "creative", "uncensored",
    "小説", "創作", "物語", "詩",
)


def _extract_message_text_and_images(messages: object) -> tuple[str, bool]:
    from serve.mix_serve_adapter import _extract_prompt_text_and_images
    text, images = _extract_prompt_text_and_images(messages)
    return text.lower() if not images else "", images


def classify_lora_task_intent(
    task_intent: str | None = None,
    *,
    messages: object = None,
    has_images: bool = False,
) -> tuple[str, bool]:
    """Resolve a canonical task intent and effective ``has_images`` flag."""
    # A caller-supplied image flag already settles the route's image guard.
    text, effective_images = ("", True) if has_images else _extract_message_text_and_images(messages)

    if task_intent is not None and str(task_intent).strip():
        raw = str(task_intent).strip().lower()
        canonical = _TASK_INTENT_ALIASES.get(raw, raw)
        if canonical not in _ROUTE_SCALE_PROFILES:
            canonical = "general"
        if effective_images and canonical == "general":
            canonical = "vision"
        return canonical, effective_images

    if effective_images:
        return "vision", True
    if any(kw in text for kw in _CODING_KEYWORDS):
        return "coding", False
    if any(kw in text for kw in _STEM_KEYWORDS):
        return "stem", False
    if any(kw in text for kw in _CREATIVE_KEYWORDS):
        return "creative", False
    return "general", False


_ENGINE_LORA_ROLE_MARKERS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("japanese-fix", "ja-fix", "os-ja", "heretic"), "japanese_fix"),
    (("antislop", "anti-slop"), "antislop_v2"),
    (("omp-v3",), "omp_v3"),
    (("swiftfly",), "swiftfly_2_0"),
    (("stem-rft", "stem-lora"), "stem_rft_v4"),
    (("cot-compress",), "cot_compress_rft"),
    (("uncensored-lora", "uncensored-r2", "openuncensored"), "uncensored_r2"),
    (("pi-lora", "pi-coding"), "pi_coding_070"),
)


def _identify_lora_role(path: str) -> str | None:
    low = os.path.basename(str(path)).lower().replace("_", "-")
    return next(
        (role for markers, role in _ENGINE_LORA_ROLE_MARKERS if any(m in low for m in markers)),
        None,
    )


def _sum_lora_vram_mib(items) -> float:
    return round(
        sum(float(item.get("estimated_vram_mib", 0.0)) for item in items if isinstance(item, dict)),
        2,
    )


def _route_snapshot(record: dict | None) -> dict | None:
    if record is None:
        return None
    return {**record, "changed_indices": record["changed_indices"].copy(), "scales": record["scales"].copy()}


class MixServeLoraSession:
    """Thread-safe runtime LoRA state and ``LORA_SCALE`` controller for ``strata-mix --serve``."""

    def __init__(
        self,
        loras: object = (),
        *,
        proc=None,
        lines=None,
        lock=None,
        exclusive_control=None,
        send_command=None,
        timeout: float = 30.0,
    ) -> None:
        self._loras: list[dict] = self._normalize_initial_loras(loras)
        self._lock = lock if lock is not None else threading.RLock()
        self._exclusive_control = exclusive_control
        self.proc = proc
        self.lines = lines
        self._send_command = send_command
        self.timeout = float(timeout)
        self._initial_scales: dict[int, float] = {
            item["index"]: float(item["scale"]) for item in self._loras
        }
        self._resolved_roles: tuple[str | None, ...] = tuple(
            item.get("role") or _identify_lora_role(item["path"]) for item in self._loras
        )
        self._cached_scales: dict[int, float] = dict(self._initial_scales)
        self._route_counts: dict[str, int] = {}
        self._last_route: dict | None = None
        self._total_route_calls: int = 0
        self._total_scale_commands_sent: int = 0
        self._total_cache_hits: int = 0
        self._layer_mask_commands_sent: int = 0
        self._layer_masks: dict[int, list[dict]] = {}

    @staticmethod
    def _normalize_initial_loras(loras: object) -> list[dict]:
        if isinstance(loras, list) and all(
            isinstance(item, dict)
            and "path" in item
            and "scale" in item
            and "estimated_vram_mib" in item
            for item in loras
        ):
            out = []
            for idx, item in enumerate(loras):
                entry = {
                    "index": idx,
                    "path": str(item["path"]),
                    "scale": float(item["scale"]),
                    "estimated_vram_mib": float(item["estimated_vram_mib"]),
                }
                if isinstance(item.get("role"), str) and item["role"].strip():
                    entry["role"] = item["role"].strip().lower()
                out.append(entry)
            return out
        return build_mix_lora_metadata(loras)

    @property
    def loras(self) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._loras]

    @property
    def estimated_vram_mib(self) -> float:
        with self._lock:
            return _sum_lora_vram_mib(self._loras)

    def list_loras(self) -> dict:
        """Return OpenAI-style list payload describing configured/active LoRAs."""
        with self._lock:
            items = [dict(item) for item in self._loras]
            return {
                "object": "list",
                "data": items,
                "count": len(items),
                "estimated_vram_mib": _sum_lora_vram_mib(items),
            }

    def _exchange_command(self, cmd: str, timeout: float) -> str:
        if self._send_command is not None:
            return str(self._send_command(cmd, timeout))
        proc = self.proc
        if proc is None:
            raise EngineDied("the engine is not running")
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            raise EngineDied("the engine is not running")
        stdin = getattr(proc, "stdin", None)
        if stdin is None:
            raise EngineDied("the engine stdin is not available")
        try:
            stdin.write(cmd + "\n")
            stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineDied(f"failed to send command to engine: {exc}") from exc

        cmd_verb = cmd.split(" ", 1)[0] or "LORA"
        if self.lines is not None:
            deadline = time.monotonic() + max(0.1, float(timeout))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EngineDied(f"the engine did not answer the {cmd_verb} command")
                try:
                    line = self.lines.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    continue
                if line is None:
                    raise EngineDied("the engine ended")
                if isinstance(line, bytes):
                    line = line.decode("utf-8", "replace")
                if str(line).strip():
                    return str(line)

        stdout = getattr(proc, "stdout", None)
        if stdout is None:
            raise EngineDied("the engine stdout is not available")
        if os.name != "nt":
            try:
                fd = stdout.fileno()
            except (AttributeError, OSError, ValueError):
                fd = None
            if isinstance(fd, int) and fd >= 0:
                raw_wait = float(timeout)
                eff_wait = max(0.1, raw_wait) if math.isfinite(raw_wait) else 0.1
                if hasattr(select, "poll"):
                    poller = select.poll()
                    poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
                    ready = poller.poll(int(eff_wait * 1000.0))
                else:
                    ready, _, _ = select.select([fd], [], [], eff_wait)
                if not ready:
                    raise EngineDied(f"the engine did not answer {cmd_verb} within {timeout:.1f}s")
        try:
            raw = stdout.readline()
        except (OSError, ValueError) as exc:
            raise EngineDied(f"failed to read response from engine: {exc}") from exc
        if not raw:
            raise EngineDied("the engine ended")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        return str(raw)

    def set_lora_scale(
        self,
        index: int,
        scale: float,
        *,
        timeout: float | None = None,
    ) -> dict:
        """Send ``LORA_SCALE <index> <scale>`` to ``strata-mix --serve`` and update tracked scale."""
        wait_s = self.timeout if timeout is None else float(timeout)
        with self._lock:
            idx, scale_f = validate_lora_scale_request(
                index,
                scale,
                lora_count=len(self._loras),
            )
            ctl_ctx = self._exclusive_control() if callable(self._exclusive_control) else nullcontext()
            with ctl_ctx:
                cmd = f"LORA_SCALE {idx} {scale_f:.9g}"
                response_line = self._exchange_command(cmd, wait_s)
            resp_idx, resp_scale = parse_lora_scale_response(response_line)
            if resp_idx != idx:
                raise RuntimeError(
                    f"LORA_SCALE response index mismatch: expected {idx}, got {resp_idx}"
                )
            self._loras[idx]["scale"] = resp_scale
            self._cached_scales[idx] = resp_scale
            self._total_scale_commands_sent += 1
            items = [dict(item) for item in self._loras]
            return {
                "status": "ok",
                "index": idx,
                "scale": resp_scale,
                "lora": dict(self._loras[idx]),
                "loras": items,
                "count": len(items),
                "estimated_vram_mib": _sum_lora_vram_mib(items),
            }


    @property
    def route_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._route_counts)

    @property
    def last_route(self) -> dict | None:
        with self._lock:
            return _route_snapshot(self._last_route)

    def get_lora_telemetry(self) -> dict:
        """Return runtime LoRA routing, cache-hit, layer-mask, and VRAM engineering telemetry."""
        with self._lock:
            items = [dict(item) for item in self._loras]
            metrics = _compute_lora_telemetry_metrics(items)
            return {
                **metrics,
                "adapter_count": len(items),
                "estimated_vram_mib": _sum_lora_vram_mib(items),
                "total_route_calls": self._total_route_calls,
                "total_scale_commands_sent": self._total_scale_commands_sent,
                "total_cache_hits": self._total_cache_hits,
                "layer_mask_commands_sent": self._layer_mask_commands_sent,
                "route_counts": dict(self._route_counts),
                "last_route": _route_snapshot(self._last_route),
                "layer_masks": {str(k): [dict(m) for m in v] for k, v in self._layer_masks.items()},
                "loras": items,
            }

    def apply_task_route(
        self,
        task_intent: str | None = None,
        has_images: bool = False,
        *,
        messages: object = None,
        timeout: float | None = None,
    ) -> dict:
        """Dynamically route LoRA scales for ``task_intent`` / ``has_images`` with scale-caching.

        Unchanged adapter scales send zero ``LORA_SCALE`` commands.
        """
        canonical_intent, effective_images = classify_lora_task_intent(
            task_intent,
            messages=messages,
            has_images=has_images,
        )
        profile = _ROUTE_SCALE_PROFILES.get(canonical_intent, _ROUTE_SCALE_PROFILES["general"])
        wait_s = self.timeout if timeout is None else float(timeout)

        with self._lock:
            commands_sent = 0
            cache_hits = 0
            changed_indices: list[int] = []

            resolved_roles = self._resolved_roles
            roles_valid = len(resolved_roles) == len(self._loras)
            for pos, item in enumerate(self._loras):
                idx = int(item["index"])
                role = item.get("role") or (resolved_roles[pos] if roles_valid else _identify_lora_role(item["path"]))
                if role is not None and role in profile:
                    target_scale = float(profile[role])
                else:
                    target_scale = float(self._initial_scales.get(idx, item["scale"]))

                # Vision safety invariant: STEM RFT is always bypassed when images are present.
                if effective_images and role == "stem_rft_v4":
                    target_scale = 0.0

                cached = self._cached_scales.get(idx, float(item["scale"]))
                if abs(target_scale - cached) <= 1e-6 and abs(target_scale - float(item["scale"])) <= 1e-6:
                    cache_hits += 1
                    continue

                ctl_ctx = self._exclusive_control() if callable(self._exclusive_control) else nullcontext()
                with ctl_ctx:
                    cmd = f"LORA_SCALE {idx} {target_scale:.9g}"
                    response_line = self._exchange_command(cmd, wait_s)
                resp_idx, resp_scale = parse_lora_scale_response(response_line)
                if resp_idx != idx:
                    raise RuntimeError(
                        f"LORA_SCALE response index mismatch: expected {idx}, got {resp_idx}"
                    )
                self._loras[idx]["scale"] = resp_scale
                self._cached_scales[idx] = resp_scale
                self._total_scale_commands_sent += 1  # retain acknowledged work if a later update fails
                commands_sent += 1
                changed_indices.append(idx)

            self._total_route_calls += 1
            self._total_cache_hits += cache_hits
            self._route_counts[canonical_intent] = self._route_counts.get(canonical_intent, 0) + 1

            items = [dict(item) for item in self._loras]
            scales = [float(item["scale"]) for item in items]
            route_record = {
                "task_intent": canonical_intent,
                "requested_intent": task_intent,
                "has_images": effective_images,
                "commands_sent": commands_sent,
                "cache_hits": cache_hits,
                "changed_indices": changed_indices,
                "scales": scales,
                "timestamp": time.time(),
            }
            self._last_route = _route_snapshot(route_record)

            return {
                "status": "ok",
                **route_record,
                "route_counts": dict(self._route_counts),
                "loras": items,
            }

    def apply_layer_mask(
        self,
        index: int,
        start_layer: int,
        end_layer: int,
        scale: float,
        *,
        timeout: float | None = None,
    ) -> dict:
        """Send ``LORA_LAYER_MASK <index> <start_layer> <end_layer> <scale>`` to ``strata-mix --serve``."""
        if isinstance(start_layer, bool) or not isinstance(start_layer, int) or start_layer < 0:
            raise ValueError(f"start_layer must be an integer >= 0, got {start_layer!r}")
        if isinstance(end_layer, bool) or not isinstance(end_layer, int) or not start_layer <= end_layer <= 2**31 - 1:
            raise ValueError(f"end_layer must be a signed 32-bit integer >= start_layer ({start_layer}), got {end_layer!r}")

        wait_s = self.timeout if timeout is None else float(timeout)
        with self._lock:
            idx, scale_f = validate_lora_scale_request(
                index,
                scale,
                lora_count=len(self._loras),
            )
            ctl_ctx = self._exclusive_control() if callable(self._exclusive_control) else nullcontext()
            with ctl_ctx:
                cmd = f"LORA_LAYER_MASK {idx} {start_layer} {end_layer} {scale_f:.9g}"
                response_line = self._exchange_command(cmd, wait_s)
            resp_idx, resp_start, resp_end, resp_scale = parse_lora_layer_mask_response(response_line)
            if resp_idx != idx:
                raise RuntimeError(
                    f"LORA_LAYER_MASK response index mismatch: expected {idx}, got {resp_idx}"
                )

            if (resp_start, resp_end) != (start_layer, end_layer):
                raise RuntimeError("LORA_LAYER_MASK response range mismatch")
            masks = [
                m
                for m in self._layer_masks.get(idx, [])
                if not (m["start_layer"] == resp_start and m["end_layer"] == resp_end)
            ]
            masks.append({
                "start_layer": resp_start,
                "end_layer": resp_end,
                "scale": resp_scale,
            })
            self._layer_masks[idx] = masks
            self._layer_mask_commands_sent += 1

            return {
                "status": "ok",
                "index": idx,
                "start_layer": resp_start,
                "end_layer": resp_end,
                "scale": resp_scale,
                "layer_masks": [dict(m) for m in masks],
            }


def is_mix_serve_engine(engine) -> bool:
    """Return True when ``engine`` is a ``strata-mix --serve`` engine/session."""
    if engine is None:
        return False
    if isinstance(engine, MixServeLoraSession):
        return True
    spawn = getattr(engine, "spawn", None)
    if isinstance(spawn, (tuple, list)) and spawn:
        if os.path.basename(str(spawn[0])).lower().startswith("strata-mix"):
            return True
    info = getattr(engine, "info", None)
    if isinstance(info, dict) and str(info.get("engine") or "").lower().startswith("strata-mix"):
        return True
    return False


_MIX_SESSION_INIT_LOCK = threading.Lock()


def get_mix_serve_lora_session(engine) -> MixServeLoraSession | None:
    """Return or lazily attach a ``MixServeLoraSession`` for a ``strata-mix --serve`` engine."""
    if engine is None:
        return None
    if isinstance(engine, MixServeLoraSession):
        return engine
    if not is_mix_serve_engine(engine):
        return None
    # A restarted StrataEngine retains Python attributes but starts with fresh
    # adapter weights. Never retarget a live session's command or reply stream.
    with _MIX_SESSION_INIT_LOCK:
        session = getattr(engine, "_mix_lora_session", None)
        proc = getattr(engine, "proc", None)
        lines = getattr(engine, "lines", None)
        if isinstance(session, MixServeLoraSession) and session.proc is proc and session.lines is lines:
            return session
        spawn = getattr(engine, "spawn", None)
        args = spawn[1] if isinstance(spawn, (tuple, list)) and len(spawn) > 1 else []
        initial_loras = getattr(engine, "loras", None)
        if initial_loras is None:
            initial_loras = extract_mix_loras_from_args(args)
        session = MixServeLoraSession(
            initial_loras,
            proc=proc,
            lines=lines,
            lock=getattr(engine, "_lock", None),
            exclusive_control=getattr(engine, "_exclusive_control", None),
        )
        try:
            engine._mix_lora_session = session
        except (AttributeError, TypeError):
            pass
    return session


def engine_list_loras(engine) -> dict:
    """Return the active engine's LoRA list payload (empty list when unsupported or none loaded)."""
    if engine is None:
        return {"object": "list", "data": [], "count": 0, "estimated_vram_mib": 0.0}
    if hasattr(engine, "list_loras") and callable(engine.list_loras):
        res = engine.list_loras()
        if isinstance(res, dict) and "data" in res:
            data = list(res.get("data") or [])
            return {
                "object": str(res.get("object") or "list"),
                "data": data,
                "count": int(res.get("count", len(data))),
                "estimated_vram_mib": round(
                    float(res.get("estimated_vram_mib", _sum_lora_vram_mib(data))),
                    2,
                ),
            }
        if isinstance(res, list):
            return {"object": "list", "data": res, "count": len(res), "estimated_vram_mib": _sum_lora_vram_mib(res)}
    session = get_mix_serve_lora_session(engine)
    if session is not None:
        return session.list_loras()
    return {"object": "list", "data": [], "count": 0, "estimated_vram_mib": 0.0}


@functools.lru_cache(maxsize=64)
def _adapter_kwarg_spec(target, bound: bool) -> tuple[bool, frozenset[str]] | None:
    try:
        params = inspect.signature(target).parameters
    except (ValueError, TypeError):
        return None
    items = list(params.items())
    if bound and items:
        items = items[1:]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for _, p in items)
    return has_var_kw, frozenset(name for name, _ in items)


def _call_adapter(method, *args, **kwargs):
    """Negotiate legacy signatures before dispatch. A TypeError inside a
    mutating callback must not cause a second command or drop the messages."""
    func = getattr(method, "__func__", None)
    bound = func is not None
    target = func if bound else method
    try:
        spec = _adapter_kwarg_spec(target, bound)
    except TypeError:
        try:
            params = inspect.signature(method).parameters
        except (ValueError, TypeError):
            return method(*args, **kwargs)
        spec = (any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()), frozenset(params))
    if spec is None:
        return method(*args, **kwargs)
    has_var_kw, param_names = spec
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in param_names}
    return method(*args, **kwargs)


def engine_set_lora_scale(
    engine,
    index: int,
    scale: float,
    *,
    timeout: float | None = None,
) -> dict:
    """Forward a validated runtime LoRA scale update to the active engine."""
    idx, scale_f = validate_lora_scale_request(index, scale)
    if engine is None:
        raise NotImplementedError("active engine does not support runtime LoRA scaling")
    if hasattr(engine, "set_lora_scale") and callable(engine.set_lora_scale):
        if timeout is None:
            return engine.set_lora_scale(idx, scale_f)
        return _call_adapter(engine.set_lora_scale, idx, scale_f, timeout=timeout)
    session = get_mix_serve_lora_session(engine)
    if session is not None:
        return session.set_lora_scale(idx, scale_f, timeout=timeout)
    raise NotImplementedError("active engine does not support runtime LoRA scaling")
def _compute_lora_telemetry_metrics(items: list[dict] | None) -> dict:
    """Compute primary engineering metrics for ``/v1/loras/telemetry`` via ``mix_serve_adapter``."""
    from serve import mix_serve_adapter

    os_profile = "win11-wddm" if sys.platform == "win32" else "linux-display"
    specs: list[dict] = []
    for item in items or []:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        spec_dict: dict = {
            "path": str(item["path"]),
            "scale": float(item.get("scale", 1.0)),
        }
        est = item.get("estimated_vram_mib")
        if isinstance(est, (int, float)) and not isinstance(est, bool) and math.isfinite(est) and est > 0:
            spec_dict["vram_mib"] = float(est)
        specs.append(spec_dict)
    m = mix_serve_adapter.compute_lora_synergy_metrics(specs, os_profile=os_profile)
    return {
        "lora_vram_mib": m["lora_vram_mib"],
        "q8_0_vram_mib": m["q8_0_vram_mib"],
        "q8_0_savings_mib": m["q8_0_savings_mib"],
        "q8_0_savings_pct": m["q8_0_savings_pct"],
        "vram_headroom_mib": m["vram_headroom_mib"],
        "interference_risk": m["interference_risk"],
        "recommended_method": m["recommended_method"],
        "recommended_out_dtype": m["recommended_out_dtype"],
        "fits_vram": m["fits_vram"],
        "warnings": list(m["warnings"]),
    }


def _empty_lora_telemetry(data: list[dict] | None = None, *, count: int = 0, estimated_vram_mib: float = 0.0) -> dict:
    items = list(data or [])
    return {
        **_compute_lora_telemetry_metrics(items),
        "adapter_count": count,
        "estimated_vram_mib": estimated_vram_mib,
        "total_route_calls": 0,
        "total_scale_commands_sent": 0,
        "total_cache_hits": 0,
        "layer_mask_commands_sent": 0,
        "route_counts": {},
        "last_route": None,
        "layer_masks": {},
        "loras": items,
    }


def engine_lora_telemetry(engine) -> dict:
    """Return runtime LoRA telemetry for the active engine."""
    if engine is None:
        return _empty_lora_telemetry()
    if hasattr(engine, "get_lora_telemetry") and callable(engine.get_lora_telemetry):
        raw = dict(engine.get_lora_telemetry())
        if "lora_vram_mib" not in raw or "interference_risk" not in raw:
            metrics = _compute_lora_telemetry_metrics(raw.get("loras"))
            for k, v in metrics.items():
                raw.setdefault(k, v)
        return raw
    session = get_mix_serve_lora_session(engine)
    if session is not None:
        return session.get_lora_telemetry()
    listed = engine_list_loras(engine)
    return _empty_lora_telemetry(
        listed.get("data", []),
        count=listed.get("count", 0),
        estimated_vram_mib=listed.get("estimated_vram_mib", 0.0),
    )


def engine_route_loras(
    engine,
    task_intent: str | None = None,
    *,
    messages: object = None,
    has_images: bool = False,
    timeout: float | None = None,
) -> dict:
    """Apply dynamic task-based LoRA scale routing to the active engine."""
    if engine is None:
        raise NotImplementedError("active engine does not support runtime LoRA routing")
    if hasattr(engine, "apply_task_route") and callable(engine.apply_task_route):
        return _call_adapter(engine.apply_task_route, task_intent, has_images=has_images,
                             messages=messages, timeout=timeout)
    session = get_mix_serve_lora_session(engine)
    if session is not None:
        return session.apply_task_route(
            task_intent,
            has_images=has_images,
            messages=messages,
            timeout=timeout,
        )
    raise NotImplementedError("active engine does not support runtime LoRA routing")


def engine_set_lora_layer_mask(
    engine,
    index: int,
    start_layer: int,
    end_layer: int,
    scale: float,
    *,
    timeout: float | None = None,
) -> dict:
    """Forward a validated ``LORA_LAYER_MASK`` command to the active engine."""
    if engine is None:
        raise NotImplementedError("active engine does not support runtime LoRA layer masking")
    if hasattr(engine, "apply_layer_mask") and callable(engine.apply_layer_mask):
        return _call_adapter(engine.apply_layer_mask, index, start_layer, end_layer, scale, timeout=timeout)
    session = get_mix_serve_lora_session(engine)
    if session is not None:
        return session.apply_layer_mask(index, start_layer, end_layer, scale, timeout=timeout)
    raise NotImplementedError("active engine does not support runtime LoRA layer masking")
