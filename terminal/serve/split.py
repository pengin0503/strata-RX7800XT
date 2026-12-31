"""Split serving: one engine reads the prompt, another makes the answer (issue #4000, idea and manual setup by @MarcoTool).

Two engines on the same PC, one card each, the same model files and the same session settings.  A long prompt is read by
the prefill engine, which saves the session (the engine's own session file: SAVE <path>) into RAM; the decode engine
restores it (RESTORE <path>) and makes the answer.  The server keeps its one HTTP front, its one Service and its one set of
endpoints; `SplitEngine` stands in for the engine, as `ReplicaEngine` does for replicas.

Opt-in, in the run config (nothing changes without it):

    "split_serve": {"prefill_gpu": 0, "decode_gpu": 1}

    prefill_gpu / decode_gpu   the card of each engine, numbered as nvidia-smi numbers them (required, different)
    min_prompt_tokens          hand a request over only when the decode engine would read at least this many new tokens
                               itself (default 2048); a shorter tail is read by the decode engine in place
    dir                        where the session files go (default /dev/shm only; no automatic disk fallback)
    shared_arena               true (default): one copy of the experts in RAM for both engines (Linux, a file in /dev/shm
                               when the experts fit there); false: each engine keeps its own copy; a path: that file
    prefill_args / decode_args extra engine arguments for one role (a bigger expert cache for the decode engine, say)

What must match between the two engines is what the session file checks (docs/SPLIT_SERVE.md): the model files, the engine
version, the backend, --kv, --max-context, --kv-resident, --mtp-window, the rope settings and the arithmetic switches.  They
start from one config, so they do.  Every failure on the way (a prefill engine that died, a refused file) is not an error
for the client: the decode engine reads the prompt itself, as it would without the option.

Honest limit of this first version: one request at a time (the Service's FIFO), one conversation resident on the decode
engine (a restore replaces what it held), no parallel slots (--batch), no layer split in an engine, no pictures (a request
with pictures goes to the decode engine alone).
"""
from __future__ import annotations

import copy
import math
import os
import shutil
import tempfile
import threading
import time

from serve.server_parts.engines_mix import matching_tokens
from serve.disk_watch import _mount_kind
from pathlib import Path

MIN_TOKENS = 2048                    # the decode engine's own tail below this is read in place
KNOWN_KEYS = frozenset({"prefill_gpu", "decode_gpu", "min_prompt_tokens", "dir", "shared_arena", "prefill_args", "decode_args"})
_KNOWN_KEYS_STR = ", ".join(sorted(KNOWN_KEYS))
_ROLE_STRIP_KEYS = frozenset({"split_serve", "hip_ordinal", "gpu_roles"})
_SPLIT_ERRORS: tuple | None = None
FORBIDDEN_ARGS = {                   # engine arguments that cannot be used in a split-serve engine, and why
    "--layer-split": "an engine of the split runs on one card",
    "--split-device": "an engine of the split runs on one card",
    "--peer-device": "session files do not support --peer-device",
    "--batch": "session files do not support --batch (parallel requests)",
    "--slots": "session files do not support parallel slots",
}
HEAL_COOLDOWN_S = 60.0               # a prefill engine that died is started again at most this often
HEARTBEAT_S = 5.0                    # a long file step sends a keep-alive this often


class SplitConfigError(ValueError):
    pass


def split_spec(cfg: dict) -> dict | None:
    """The checked "split_serve" section of the run config, or None when the option is off."""
    raw = cfg.get("split_serve")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise SplitConfigError('"split_serve" must be {"prefill_gpu": N, "decode_gpu": M}, not ' + repr(raw))
    unknown = sorted(set(raw) - KNOWN_KEYS)
    if unknown:
        raise SplitConfigError(f'"split_serve" has no key {unknown[0]!r} (keys: {_KNOWN_KEYS_STR})')
    cards = []
    for k in ("prefill_gpu", "decode_gpu"):
        v = raw.get(k)
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SplitConfigError(f'"split_serve" needs "{k}": the number of a card (0, 1, ...), not {v!r}')
        cards.append(v)
    if cards[0] == cards[1]:
        raise SplitConfigError(f'"split_serve": prefill_gpu and decode_gpu are both card {cards[0]}; each engine needs a '
                               "card of its own")
    out = {"prefill_gpu": cards[0], "decode_gpu": cards[1]}
    n = raw.get("min_prompt_tokens", MIN_TOKENS)
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise SplitConfigError(f'"split_serve": "min_prompt_tokens" must be a number of tokens (0 or more), not {n!r}')
    out["min_prompt_tokens"] = n
    d = raw.get("dir")
    if d is not None and (not isinstance(d, str) or not d.strip()):
        raise SplitConfigError(f'"split_serve": "dir" must be a folder name, not {d!r}')
    out["dir"] = d
    sa = raw.get("shared_arena", True)
    if not (isinstance(sa, bool) or (isinstance(sa, str) and sa.strip())):
        raise SplitConfigError(f'"split_serve": "shared_arena" must be true, false or a file name, not {sa!r}')
    out["shared_arena"] = sa
    for k in ("prefill_args", "decode_args"):
        a = raw.get(k, [])
        if not isinstance(a, list) or not all(isinstance(x, (str, int, float)) and not isinstance(x, bool) and (not isinstance(x, float) or math.isfinite(x)) for x in a):
            raise SplitConfigError(f'"split_serve": "{k}" must be a list of engine arguments')
        out[k] = [str(x) for x in a]
    return out


def check_cfg(cfg: dict, spec: dict) -> None:
    """Refuse (with the reason, in plain words) a config the split cannot run."""
    if cfg.get("replicas") not in (None, False):
        raise SplitConfigError('"split_serve" and "replicas" cannot be used together: both start engines on the cards')
    args = [str(a) for a in cfg.get("args") or []] + spec["prefill_args"] + spec["decode_args"]
    arg_flags = {a.partition("=")[0] for a in args}
    for flag, why in FORBIDDEN_ARGS.items():
        if flag in arg_flags:
            raise SplitConfigError(f'"split_serve" cannot be used with {flag} in the engine arguments: {why}')
    for i, a in enumerate(args):
        if ((a == "--prompt-cache" and i + 1 < len(args) and args[i + 1].strip() == "0") or
                (a.startswith("--prompt-cache=") and a.split("=", 1)[1].strip() == "0")):
            raise SplitConfigError('"split_serve" needs the conversation cache (--prompt-cache 1 or more): the session '
                                   "file is made from it")
    if cfg.get("batch") or cfg.get("parallel"):
        raise SplitConfigError('"split_serve" does not run parallel requests ("parallel"/"batch"): remove it')


def _suffixed(path, tag: str):
    if not isinstance(path, str) or not path:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{tag}{ext}"


def role_cfg(cfg: dict, spec: dict, role: str) -> dict:
    """The config of one engine of the split: its own card, log and learned-profile file; its role's extra arguments."""
    if role not in ("prefill", "decode"):
        raise SplitConfigError(f"unknown split role {role!r}")
    c = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in _ROLE_STRIP_KEYS}
    c["gpu"] = spec[f"{role}_gpu"]
    c["log"] = _suffixed(cfg.get("log"), role)
    if cfg.get("expert_profile_save"):
        c["expert_profile_save"] = _suffixed(cfg["expert_profile_save"], role)
    extra = spec[f"{role}_args"]
    if extra:
        c["args"] = list(c.get("args") or []) + extra
    return c


def _arg_value(args: list, flag: str):
    prefix = flag + "="
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if isinstance(a, str) and a.startswith(prefix):
            return a[len(prefix):]
    return None


def arena_path(cfg: dict, spec: dict) -> tuple[str | None, str]:
    """(file for --shared-expert-arena or None, a line for the log).  Only Linux can share the arena; the experts
    file must fit /dev/shm (a tmpfs is half of the RAM by default) unless the config names another file."""
    args = [str(a) for a in cfg.get("args") or []]
    if any(a == "--shared-expert-arena" or a.startswith("--shared-expert-arena=") for a in args):
        return None, "the config already names a shared expert arena"
    sa = spec["shared_arena"]
    if sa is False:
        return None, "shared_arena is off: each engine keeps its own copy of the experts in RAM"
    if os.name == "nt":
        return None, ("this OS cannot share the expert arena between two engines (Linux only): each engine keeps its own "
                      "copy of the experts in RAM, so the PC needs RAM for two")
    if isinstance(sa, str):
        abs_sa = os.path.abspath(sa)
        return abs_sa, f"shared expert arena in {abs_sa}"
    pack = _arg_value(args, "--pack")
    experts = os.path.join(pack, "experts.bin") if pack else None
    if not experts or not os.path.isfile(experts):
        return None, ("no experts.bin to size a shared arena from (a pack that reads the GGUF in place): each engine "
                      "keeps its own copy of the experts; name a file in \"shared_arena\" to share one")
    try:
        need = os.path.getsize(experts)
    except OSError:
        return None, ("cannot size experts.bin for a shared arena: each engine keeps its own copy of the experts")
    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
            and _mount_kind(Path("/dev/shm"))=="memory"):
        return None, ("/dev/shm is not writable RAM-backed storage: each engine keeps its own copy of the experts in RAM")
    try:
        free = shutil.disk_usage("/dev/shm").free
    except OSError:
        free = 0
    if free < need + (1 << 30):
        return None, (f"/dev/shm has {free / 2**30:.1f} GiB free and the experts are {need / 2**30:.1f} GiB: each engine "
                      "keeps its own copy of the experts in RAM (two copies). To share one copy name a file in "
                      "\"shared_arena\" (a file on disk works, it is written once) or make /dev/shm bigger")
    return f"/dev/shm/strata-split-arena-{os.getpid()}.bin", f"one shared expert arena in /dev/shm ({need / 2**30:.1f} GiB)"


def session_dir(spec: dict) -> str | None:
    d = spec.get("dir")
    if d:
        d = d.strip()
        os.makedirs(d, exist_ok=True)
        return tempfile.mkdtemp(prefix="strata-split-", dir=d)
    shm = "/dev/shm"
    try:
        if (os.name != "nt" and os.path.isdir(shm) and os.access(shm, os.W_OK)
            and _mount_kind(Path(shm))=="memory" and shutil.disk_usage(shm).free > 0):
            return tempfile.mkdtemp(prefix="strata-split-", dir=shm)
    except OSError:
        pass
    return None


def common_prefix(a, b) -> int:
    if type(a) in (list, tuple) and type(b) in (list, tuple):
        return matching_tokens(a, b, len(a))
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def _nonneg_float(v) -> float:
    if isinstance(v, bool) or v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) and f >= 0.0 else 0.0


def _nonneg_int(v) -> int:
    if isinstance(v, bool) or v is None:
        return 0
    try:
        n = int(v)
    except (TypeError, ValueError, OverflowError):
        return 0
    return n if n >= 0 else 0


class SplitEngine:
    """Stands in for one engine (the interface Service uses), over a prefill engine and a decode engine."""

    NOT_HERE = frozenset({"session_file", "vram", "ctl", "slot_cv"})  # not offered: one conversation file / VRAM resize / control line
    PROPAGATE = frozenset({"silence_s", "gpu_busy"})

    def __init__(self, prefill, decode, *, min_tokens: int = MIN_TOKENS, work_dir: str | None = None,
                 arena_file: str | None = None, say=print):
        d = self.__dict__
        d["prefill"], d["decode"] = prefill, decode
        d["cur"] = decode                      # the engine the request is on now (progress, last)
        d["min_tokens"] = int(min_tokens)
        d["work_dir"] = work_dir if work_dir is not None else session_dir({})
        d["arena_file"] = arena_file
        d["say"] = say
        d["held"] = []                         # the tokens the decode engine's session holds (an estimate: ids + answer)
        d["seq"] = 0
        d["heal_at"] = 0.0
        d["healing"] = False
        d["closed"] = False
        d["lock"] = threading.Lock()
        d["stats"] = {"requests": 0, "handed_over": 0, "fallbacks": 0, "short": 0, "bytes": 0, "prefill_ms": 0.0,
                      "save_ms": 0.0, "restore_ms": 0.0, "last": None}

    # ---- attribute plumbing
    def __getattr__(self, name):
        if name in self.NOT_HERE or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.decode, name)

    def __setattr__(self, name, value):
        if name in self.PROPAGATE:
            self.prefill.__setattr__(name, value)
            self.decode.__setattr__(name, value)
        else:
            self.__dict__[name] = value

    @property
    def last(self):
        return self.decode.last

    @last.setter
    def last(self, value):
        self.decode.last = value

    @property
    def progress(self):
        return self.cur.progress

    @property
    def prefill_tok_s_mean(self):
        return self.cur.prefill_tok_s_mean

    @property
    def reused(self):
        # #4636: the engine the request is on now. While the decode engine restores the hand-over's session (well under a second) cur is
        # already the decode engine, so the Monitor can show that engine's previous request for that moment; _hand_over is left as it is.
        return self.cur.reused

    @property
    def batch(self) -> int:
        return 0

    @property
    def max_context(self) -> int:
        # The decode engine can still serve a longer request by itself.
        return getattr(self.decode,"max_context",0) if self.decode.alive() else 0

    @property
    def unloaded(self) -> bool:
        return all(getattr(e, "unloaded", False) for e in (self.prefill, self.decode))

    @property
    def starting(self) -> bool:
        return not self.alive() and any(getattr(e, "starting", False) for e in (self.prefill, self.decode))

    @property
    def info(self) -> dict:
        i = dict(self.decode.info)
        i["split_serve"] = True
        i["split_prefill_alive"] = bool(self.prefill.alive())
        return i

    @info.setter
    def info(self, value):
        pass

    def alive(self) -> bool:
        return bool(self.decode.alive())

    def exit_code(self):
        return next((c for c in (e.exit_code() for e in (self.decode, self.prefill) if not e.alive()) if c is not None),
                    None)

    def death_note(self) -> str:
        return next((e.death_note() for e in (self.decode, self.prefill) if not e.alive()), "")

    def split_view(self) -> dict:
        """For /metrics: how the two engines are used."""
        s = dict(self.stats)
        s.update(prefill_alive=bool(self.prefill.alive()), decode_alive=bool(self.decode.alive()),
                 min_prompt_tokens=self.min_tokens)
        return s

    # ---- life cycle
    def restart(self, tries: int = 3):
        errors = {}
        for name, e in (("decode", self.decode), ("prefill", self.prefill)):      # one at a time: the arena fills once
            if e.alive():
                continue
            try:
                e.restart(tries)
            except BaseException as x:           # noqa: BLE001
                errors[name] = x
        if "decode" in errors:
            raise errors["decode"]
        for name, x in errors.items():
            self.say(f"[strata] the {name} engine of the split did not start ({x}); the other one serves")
        self.__dict__["held"] = []

    def unload(self):
        for e in (self.prefill, self.decode):
            e.unload()
        self.__dict__["held"] = []

    def close(self):
        with self.lock:
            self.__dict__["closed"] = True
        err = None
        for e in (self.prefill, self.decode):
            try:
                e.close()
            except BaseException as x:           # noqa: BLE001
                err = err or x
        if self.work_dir is not None:
            shutil.rmtree(self.work_dir, ignore_errors=True)
        if self.arena_file and self.arena_file.startswith("/dev/shm/strata-split-"):
            try:
                os.unlink(self.arena_file)       # RAM until it is gone
            except OSError:
                pass
        if err:
            raise err

    def heal(self) -> None:
        """Start a prefill engine that died again, in the background (the decode engine serves meanwhile)."""
        e = self.prefill
        with self.lock:
            now = time.monotonic()
            if self.closed or e.alive() or getattr(e, "unloaded", False) or getattr(e, "starting", False) or self.healing or now < self.heal_at:
                return
            self.__dict__["heal_at"] = now + HEAL_COOLDOWN_S
            self.__dict__["healing"] = True

        def run():
            try:
                self.say("[strata] split: the prefill engine had stopped; starting it again")
                e.restart()
                self.say("[strata] split: the prefill engine is running again")
            except BaseException as x:           # noqa: BLE001
                self.say(f"[strata] split: the prefill engine did not start again: {x}")
            finally:
                with self.lock:
                    self.__dict__["healing"] = False
        threading.Thread(target=run, daemon=True).start()

    # ---- the request
    def wants_handover(self, ids) -> tuple[bool, int]:
        """(hand the prompt to the prefill engine?, the tokens the decode engine would read itself)."""
        n = len(ids)
        if n < 2:
            return False, 0
        # Only the first n-1 tokens can be handed over. Use the same bounded
        # native equality walks as slot selection, not a Python loop per ID.
        need = (n - 1) - matching_tokens(self.held, ids, n - 1)
        cap = getattr(self.prefill, "max_context", 0)
        return need >= max(1, self.min_tokens) and (not cap or n <= cap) and self.prefill.alive(), need

    def _wait(self, fn):
        """Run a blocking engine call on a thread; yields None as a keep-alive while it runs.  -> its result."""
        box = {}

        def run():
            try:
                box["r"] = fn()
            except BaseException as e:           # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=run, daemon=True)
        th.start()
        try:
            while th.is_alive():
                th.join(HEARTBEAT_S)
                if th.is_alive():
                    yield None
        finally:
            # Closing a cancelled stream must not unlink its session file or
            # start another engine command while save/restore is still running.
            th.join()
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def _hand_over(self, ids, cancel, rec: dict):
        """Prefill engine reads the prompt, saves the session; the decode engine restores it.  Yields keep-alives.
        rec['ok'] is True when the decode engine now holds the prompt's first n-1 tokens."""
        global _SPLIT_ERRORS
        if _SPLIT_ERRORS is None:
            from serve.server import EngineDied, SessionRefused
            _SPLIT_ERRORS = (EngineDied, SessionRefused)
        EngineDied, SessionRefused = _SPLIT_ERRORS
        P, D = self.prefill, self.decode
        n = len(ids)
        self.__dict__["seq"] += 1
        path = os.path.join(self.work_dir, f"handover-{os.getpid()}-{self.seq}.session")
        rec.update(ok=False)
        t0 = time.monotonic()
        self.__dict__["cur"] = P
        try:
            try:
                for _ in P.generate(ids, 0, {}, cancel, prefill_only=True):
                    yield None
            except (EngineDied, ValueError) as e:
                self.say(f"[strata] split: the prefill engine failed ({e}); the decode engine reads the prompt itself")
                self.heal()
                return
            if cancel.is_set():
                return
            p_last = dict(P.last or {})
            rec["prefill_ms"] = (time.monotonic() - t0) * 1000.0
            rec["p_last"] = p_last
            try:
                saved = yield from self._wait(lambda: P.session_file("save", path))
                if cancel.is_set():
                    return
                # Never restore a session that the sender did not finish.
                if (not isinstance(saved,dict) or type(saved.get("tokens")) is not int or
                    saved["tokens"]!=n-1 or type(saved.get("bytes")) is not int or saved["bytes"]<=0):
                    self.say("[strata] split: missing or incomplete saved session; the decode engine reads the prompt itself")
                    return
                self.__dict__["cur"] = D
                restored = yield from self._wait(lambda: D.session_file("restore", path))
            except SessionRefused as e:
                self.say(f"[strata] split: the session file was refused ({e}); the decode engine reads the prompt itself")
                return
            except EngineDied as e:
                if not D.alive():
                    raise
                self.say(f"[strata] split: the prefill engine failed while saving ({e}); the decode engine reads the prompt "
                         "itself")
                self.heal()
                return
            if not isinstance(saved, dict) or not isinstance(restored, dict):
                self.say("[strata] split: the session file step returned no metadata; the decode engine reads the prompt itself")
                return
            save_ms = _nonneg_float(saved.get("ms"))
            restore_ms = _nonneg_float(restored.get("ms"))
            saved_bytes = _nonneg_int(saved.get("bytes"))
            restored_tokens = _nonneg_int(restored.get("tokens"))
            rec.update(save_ms=save_ms, restore_ms=restore_ms, bytes=saved_bytes,
                       tokens=restored_tokens, ok=(type(restored.get("tokens")) is int and restored_tokens==n-1
                           and type(restored.get("bytes")) is int and restored["bytes"]==saved_bytes))
            if not rec["ok"]:
                self.say(f"[strata] split: the decode engine restored {restored_tokens} tokens, not the {n - 1} the "
                         "prompt needs, or transfer counts differ; the decode engine verifies the session itself")
                # A partial restore is not a completed hand-over receipt;
                # the decode engine still validates its cache at admission.
        finally:
            self.__dict__["cur"] = D
            try:
                os.unlink(path)
            except OSError:
                pass

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        D = self.decode
        if cancel.is_set():
            return
        ids = list(ids)
        st = self.stats
        st["requests"] += 1
        rec: dict = {}
        use, need = (False, 0) if embeddings is not None or self.work_dir is None else self.wants_handover(ids)
        if not use:
            if embeddings is None and need >= max(1, self.min_tokens) and not self.prefill.alive():
                self.heal()
            else:
                st["short"] += 1
        else:
            yield from self._hand_over(ids, cancel, rec)
            if cancel.is_set():
                self.__dict__["held"] = []
                return
            if rec.get("ok"):
                st["handed_over"] += 1
                st["bytes"] += rec["bytes"]
                st["prefill_ms"] += rec["prefill_ms"]
                st["save_ms"] += rec["save_ms"]
                st["restore_ms"] += rec["restore_ms"]
                self.__dict__["held"] = ids[:-1]
            else:
                st["fallbacks"] += 1
        self.__dict__["cur"] = D
        produced: list[int] = []
        ok = False
        try:
            gen = D.generate(ids, max_new, sampling, cancel, embeddings=embeddings) if embeddings is not None \
                else D.generate(ids, max_new, sampling, cancel)
            for t in gen:
                if t is not None:
                    produced.append(t)
                yield t
            ok = True
        finally:
            # The last emitted token is not fed yet; image-bearing KV has a
            # different identity even when the placeholder token IDs match.
            # On cancel the backend may not have consumed the full prompt.
            if ok and not cancel.is_set() and embeddings is None:
                self.__dict__["held"] = (ids + produced[:-1]) if produced else ids[:-1]
            else:
                self.__dict__["held"] = []
            if rec.get("ok") and ok:
                self._account(ids, rec)

    def _account(self, ids, rec: dict) -> None:
        """The figures of the engine's last DONE, as the whole request: the prefill engine's read, the file steps and the
        decode engine's own start are the prompt time; what the prefill engine reused is the cached part."""
        D = self.decode
        last = dict(D.last or {})
        p = rec.get("p_last") or {}
        base_prompt_ms = _nonneg_float(last.get("prompt_ms"))
        total_prompt_ms = rec["prefill_ms"] + rec["save_ms"] + rec["restore_ms"] + base_prompt_ms
        reused = _nonneg_int(p.get("reused"))
        p_read = _nonneg_int(p.get("prompt_read")) if p.get("prompt_read") is not None else max(0, len(ids) - reused)
        last.update(prompt_ms=total_prompt_ms, reused=reused,
                    prompt_read=max(0, min(len(ids), p_read + _nonneg_int(last.get("prompt_read")))),
                    split_prefill_ms=round(rec["prefill_ms"], 1), split_save_ms=round(rec["save_ms"], 1),
                    split_restore_ms=round(rec["restore_ms"], 1), split_bytes=rec["bytes"])
        D.last = last
        self.stats["last"] = {k: last[k] for k in last if k.startswith("split_")}
        self.say(f"[strata] split: prompt {len(ids)} tokens read on the prefill card in {rec['prefill_ms'] / 1000:.1f} s, "
                 f"session {rec['bytes'] / 2**20:.0f} MiB saved in {rec['save_ms'] / 1000:.2f} s and restored in "
                 f"{rec['restore_ms'] / 1000:.2f} s; the decode card makes the answer")
