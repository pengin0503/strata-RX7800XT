"""Data-parallel replicas: N independent engines, each on its own group of cards, behind one server.

A model that fits two cards (IQ3_S on two R9700s) runs better as two 2-card engines than as one 4-card layer split:
the split runs one pipeline whose stages wait on each other, two replicas run two pipelines.  The server keeps its one
HTTP front, its one Service and its one set of endpoints; `ReplicaEngine` stands in for the engine and spreads the
requests over the replicas.

Opt-in, in the run config:

    "replicas": 2                                     the "gpu" list cut into 2 equal groups ([0,1] and [2,3])
    "replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}]  the groups named; an entry may add "env" and "args"

or `serve/server.py --replicas 2`.  Nothing changes without it.

On Linux an explicit HIP + CUDA list can run independent text requests:
`{"gpus":[0],"backend":"hip","exe":"build-hip/strata"}` and
`{"gpus":[0],"backend":"cuda","exe":"build-cuda/strata"}`.
The shared config supplies `cwd`, model, and tokenizer. The indices
are local to HIP/KFD or CUDA PCI-bus order, not to both cards at once.
Use a distinct executable for each replica (paths relative to `cwd`;
backend-resolved component references are also accepted). Each engine
must fit its own card and host-memory budget. No pooled VRAM, model
split, cross-vendor peer copy or shared host arena is enabled here.

Routing.  Each request goes to the replica with the lowest cost, cost = prompt tokens the replica would have to read
again (it holds the start of a conversation in its cache) + LOAD_TOKENS for every request already running there.  A
conversation's next turn therefore goes back to its replica, until that replica is so much busier than another that
reading the prompt again is cheaper than waiting.  What each replica holds is tracked as hashes of 64-token blocks of
the prompts and answers it served (the engine itself checks the real prefix, as it always does).

Host RAM.  Every engine keeps its own copy of the experts in RAM (about 47 GiB for Qwen3.8-Flash-Next IQ3_S), so two
replicas need two copies and four need four.  "replica_shared_arena": true (or STRATA_REPLICA_SHARED_ARENA=1; opt-in)
backs the experts' arena of all replicas with ONE shared memory object (the engine's --shared-expert-arena, MAP_SHARED):
the experts are in RAM once, whatever the number of replicas.  On Linux the object is a memfd the server creates
(os.memfd_create): it is not a file on a mount, so the size of /dev/shm does not limit it; the engines open it as
/proc/<server pid>/fd/<n>.  On Windows it is a named section (CreateFileMapping) the engines open by name.  Without memfd (an old kernel, a sandbox that refuses it) a file in /dev/shm is used instead.
The pack hash in the header refuses another model; the first engine to start reads the experts into it and the others
wait for it and skip the read (a state word in the header: nobody / a pid reading / filled; an engine whose reader died
takes the read over); the server closes the memfd (or unlinks the file) when it ends - an engine that still maps it
keeps its pages, the kernel frees them with the last mapping - and a /dev/shm file whose server is gone is removed at
the next start.  See shared_arena_plan.

CPU cores.  On Linux the replicas get disjoint physical cores (serve/cpu_affinity.py, from PR #1436 by agorevski), so
the host threads of the engines (the expert workers) do not compete.  "replica_cpus": false turns it off.
"""
from __future__ import annotations

import collections
import copy
import math
import os
import subprocess
import sys
import threading
import time

BLOCK = 64                          # tokens per hashed block of a prompt
LOAD_TOKENS = 3000                  # the cost of one request already running on a replica, in prompt tokens
INDEX_MAX = 262144                  # block hashes kept (about 17M tokens of prompts)
HEAL_COOLDOWN_S = 60.0              # a replica that died is started again at most this often
# X17 (upstream #8991): opt-in speed-weighted replica routing + unclaim of over-claimed reuse.  Default OFF.
SPEED_ROUTE = os.environ.get("STRATA_REPLICAS_SPEED_ROUTE") == "1"


class ReplicaConfigError(ValueError):
    pass


_BACKEND_ALIASES = {
    "amd": "hip", "rocm": "hip", "hip": "hip",
    "nvidia": "cuda", "cuda": "cuda",
    "intel": "sycl", "sycl": "sycl",
}


def _backend_key(raw) -> str:
    b = str(raw or "").strip().lower()
    return _BACKEND_ALIASES.get(b, b)


# In mixed mode these are set by the admission plan, not inherited masks
# that might intersect HIP's ordinal namespace after ROCR remaps it.
MIXED_VISIBILITY = frozenset({
    "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER", "GPU_DEVICE_ORDINAL", "STRATA_PRIMARY_DEVICE",
})
_MIXED_TOPOLOGY_FLAGS = frozenset({
    "--gpu", "--layer-split", "--split-device", "--peer-device", "--peer-gpu", "--split-skip-if-fits",
    "--pipeline-devices", "--prefill-pipe", "--shared-expert-arena", "--vision",
})
_MIXED_MODEL_FLAGS = frozenset({"--pack", "--native", "--model", "--ple-gguf", "--ple-file", "--model-gguf"})
_MIXED_BACKENDS = frozenset({"hip", "cuda"})
_MIXED_FORBIDDEN_CFG_KEYS = frozenset({
    "vision", "split_serve", "split_engine", "layer_split", "gpu_roles", "hip_ordinal", "replica_shared_arena",
})
_MIXED_FORBIDDEN_ENTRY_KEYS = frozenset({"gpu_roles", "hip_ordinal", "cwd", "layer_split", "split_serve"})
_TRUTHY_ENV = frozenset({"1", "true", "on", "yes"})
_REPLICA_STRIP_KEYS = frozenset({"replicas", "gpu_roles", "hip_ordinal"})
_REPLICA_OVERRIDE_KEYS = ("backend", "exe", "gpu_order", "gpu_roles", "lib_dirs")
_ENGINE_ERRORS: tuple | None = None


def mixed_backends(cfg: dict) -> bool:
    spec = cfg.get("replicas")
    if not isinstance(spec, list) or len(spec) < 2:
        return False
    default = _backend_key(cfg.get("backend"))
    return len({_backend_key(e["backend"]) if isinstance(e, dict) and e.get("backend") is not None else default
                for e in spec}) > 1


def validate_mixed_args(args):
    if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
        raise ReplicaConfigError("mixed replica arguments must be a list of strings")
    if any(a.partition("=")[0] in _MIXED_TOPOLOGY_FLAGS or a.startswith("--expert-cache-device") for a in args):
        raise ReplicaConfigError("mixed replicas cannot specify peer, split, shared-arena or vision flags")


def apply_mixed_visibility(env, backend: str, ordinal: int):
    """Replace process-local masks with one explicit backend-local hardware ordinal."""
    for key in MIXED_VISIBILITY:
        env.pop(key, None)
    if backend == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(ordinal)
    elif backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(ordinal)
    else:
        raise ReplicaConfigError(f"unsupported mixed replica backend: {backend!r}")


def _validate_entry_map(entry, key):
    value = entry.get(key)
    if value is not None and not isinstance(value, dict):
        raise ReplicaConfigError(f'replica "{key}" must be an object')
    return value or {}


def _validate_mixed(cfg, spec, groups):
    if not sys.platform.startswith("linux"):
        raise ReplicaConfigError("mixed HIP/CUDA replicas currently require Linux")
    if any(cfg.get(k) for k in _MIXED_FORBIDDEN_CFG_KEYS):
        raise ReplicaConfigError("mixed replicas are text-only, with independent device and host memory placement")
    validate_mixed_args(cfg.get("args"))
    if cfg.get("user_args") is not None:
        validate_mixed_args(cfg["user_args"])
    if not MIXED_VISIBILITY.isdisjoint(_validate_entry_map(cfg, "env")):
        raise ReplicaConfigError("mixed replica config must select cards with gpus, not env masks")
    for i, (entry, group) in enumerate(zip(spec, groups)):
        if (not isinstance(entry, dict) or not isinstance(entry.get("backend"), str)
                or _backend_key(entry["backend"]) not in _MIXED_BACKENDS):
            raise ReplicaConfigError(f"mixed replica {i} needs explicit HIP or CUDA backend")
        if len(group) != 1:
            raise ReplicaConfigError(f"mixed replica {i} needs exactly one backend-local GPU ordinal")
        exe = entry.get("exe")
        if not isinstance(exe, str) or not exe.strip() or "\0" in exe:
            raise ReplicaConfigError(f"mixed replica {i} needs an explicit executable path or component reference")
        if not _MIXED_FORBIDDEN_ENTRY_KEYS.isdisjoint(entry):
            raise ReplicaConfigError(f"mixed replica {i} cannot override cwd or device placement")
        if not MIXED_VISIBILITY.isdisjoint(_validate_entry_map(entry, "env")):
            raise ReplicaConfigError(f"mixed replica {i} must select its card with gpus, not env masks")
        args = entry.get("args", [])
        validate_mixed_args(args)
        if any(a.partition("=")[0] in _MIXED_MODEL_FLAGS for a in args):
            raise ReplicaConfigError(f"mixed replica {i} must use the shared model and tokenizer")


def gpu_groups(cfg: dict) -> list[list[int]]:
    """The cards of each replica, from the config's "replicas" (see the module doc); [] when there are none or one."""
    spec = cfg.get("replicas")
    if spec is None or spec is False:
        return []
    if isinstance(spec, bool) or (not isinstance(spec, (int, list))):
        raise ReplicaConfigError(f'"replicas" must be a number or a list of {{"gpus": [...]}}, not {spec!r}')
    if isinstance(spec, int):
        if spec < 0:
            raise ReplicaConfigError('"replicas" cannot be negative')
        if spec <= 1:
            return []
        cards = _cards(cfg.get("gpu"))
        if len(set(cards)) != len(cards):
            raise ReplicaConfigError(f"a card appears more than once: {cards}")
        if not cards:
            raise ReplicaConfigError(f'"replicas": {spec} needs the "gpu" list to cut into groups (e.g. "gpu": [0, 1, 2, 3])')
        if len(cards) % spec:
            raise ReplicaConfigError(f'"replicas": {spec} does not divide the {len(cards)} cards {cards} evenly: name the '
                                     f'groups ("replicas": [{{"gpus": [0, 1]}}, ...]) or change the count')
        n = len(cards) // spec
        return [cards[i * n:(i + 1) * n] for i in range(spec)]
    default_backend = _backend_key(cfg.get("backend"))
    groups = []
    tagged = []
    for e in spec:
        g = e.get("gpus") if isinstance(e, dict) else e
        cards_g = _cards(g)
        groups.append(cards_g)
        bk = _backend_key(e.get("backend")) if isinstance(e, dict) and e.get("backend") is not None else default_backend
        tagged.extend((bk, c) for c in cards_g)
    if any(not g for g in groups):
        raise ReplicaConfigError('every replica needs its cards: {"gpus": [0, 1]}')
    if len(set(tagged)) != len(tagged):
        raise ReplicaConfigError(f"a card is in two replicas: {groups}")
    if len(groups) < 2:
        return []
    if mixed_backends(cfg):
        _validate_mixed(cfg, spec, groups)
    return groups


def _cards(g) -> list[int]:
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    try:
        cards = [int(str(x).strip()) for x in items if str(x).strip() != ""]
        if any(not 0 <= card <= 65535 for card in cards):
            raise ValueError
        return cards
    except ValueError:
        raise ReplicaConfigError(f"cards must be nonnegative GPU ordinals, not {g!r}") from None


ARENA_PREFIX = "strata-replicas-"
_MEMFDS: dict = {}                   # the memfds this server created: path (/proc/<pid>/fd/<n>) -> fd
_MEMFDS_LOCK = threading.Lock()
ARENA_MIN_RAM = 8 << 30              # a memfd arena: at least this much free RAM to try (the engine reserves the real size)
ARENA_MIN_FREE = 8 << 30             # /dev/shm must have at least this much free to try (the engine reserves the real size)
ARENA_INCOMPATIBLE = ("--mmap-experts", "--resident-experts", "--shared-expert-arena", "--resident-budget-gib")
_ARENA_INCOMPATIBLE_SET = frozenset(ARENA_INCOMPATIBLE)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale_arenas(shm: str = "/dev/shm", uid: int | None = None) -> list[str]:
    """Remove the arena files of servers that no longer run (a killed server cannot unlink its own).  A file of a living
    server, or of another user, is never touched; a mapping an engine still holds stays valid either way."""
    if uid is None:
        uid = os.getuid() if hasattr(os, "getuid") else 0
    gone = []
    try:
        names = os.listdir(shm)
    except OSError:
        return gone
    head = f"{ARENA_PREFIX}{uid}-"
    for n in names:
        if not (n.startswith(head) and n.endswith(".bin")):
            continue
        try:
            pid = int(n[len(head):-4])
        except ValueError:
            continue
        if _pid_alive(pid):
            continue
        try:
            os.unlink(os.path.join(shm, n))
            gone.append(n)
        except OSError:
            pass
    return gone


def _free(path: str) -> int:
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize
    except OSError:
        return 0


def _mem_available() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def shared_arena_plan(cfg: dict, n_replicas: int, *, shm: str = "/dev/shm", platform: str | None = None,
                      environ=None, free_bytes=None, use_memfd: bool | None = None) -> tuple[str | None, str]:
    """(the file for --shared-expert-arena or None, a line for the log).  Opt-in: "replica_shared_arena": true (or
    STRATA_REPLICA_SHARED_ARENA=1).  Only on Linux (the engine's MAP_SHARED backing), for Qwen's arena (not
    the mapped or budgeted RAM modes, which have no arena), and with room in /dev/shm.  The engine checks the real
    size and reserves it before it loads (a tmpfs that is too small is an error at start, not a bus error later)."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    want = cfg.get("replica_shared_arena")
    if want is None:
        want = str(environ.get("STRATA_REPLICA_SHARED_ARENA", "")).strip().lower() in _TRUTHY_ENV
    if not want or n_replicas < 2:
        return None, ""
    if cfg.get("arch") == "hy4-flash":
        return None, "hy4-flash replicas use their own expert placement"
    if platform.startswith("win"):
        # a named pagefile-backed section the engines open by name (src/core/pinned.cu); it lives while any engine holds it
        name = f"Local{chr(92)}strata-replicas-{os.getpid()}"
        return f"win:{name}", (f"one shared expert arena for {n_replicas} replicas (a Windows section, {name}): "
                               "the experts are in RAM once")
    if not platform.startswith("linux"):
        return None, "shared expert arena: Linux and Windows only; each replica keeps its own copy of the experts in RAM"
    incompat = _ARENA_INCOMPATIBLE_SET
    spec = cfg.get("replicas")
    if (any(str(a) in incompat for a in (cfg.get("args") or ()))
            or (isinstance(spec, list) and any(str(a) in incompat for e in spec if isinstance(e, dict) for a in (e.get("args") or ())))):
        return None, "shared expert arena: this model/config has no private expert arena to share; each replica as before"
    if use_memfd is None:
        use_memfd = hasattr(os, "memfd_create") and str(cfg.get("replica_shared_arena")).lower() != "devshm"
    if use_memfd:
        avail = free_bytes if free_bytes is not None else _mem_available()
        if avail < ARENA_MIN_RAM:
            return None, (f"shared expert arena: only {avail / 2**30:.1f} GiB of RAM is free; each replica keeps its own "
                          "copy of the experts in RAM")
        try:
            fd = os.memfd_create("strata-replicas-arena", os.MFD_CLOEXEC)
        except OSError:
            fd = -1
        if fd >= 0:
            path = f"/proc/{os.getpid()}/fd/{fd}"
            with _MEMFDS_LOCK:
                _MEMFDS[path] = fd
            warn = ""
            try:                 # the arena once plus about 7 GB of private RAM per engine (measured); a warning, never a refusal
                from strata_control import replica_profile as _rp
                q = _rp.quant_of(cfg)
                if q:
                    need = _rp.ARENA_GB[q] + n_replicas * _rp.PER_REPLICA_GB
                    if avail / 2**30 < need + 4:
                        warn = (f" WARNING: about {need:.0f} GB are needed for {n_replicas} engines and {avail / 2**30:.0f} GB "
                                "are free: the last engine may not fit (fewer replicas, or the layer split, is safer)")
            except (ImportError, OSError, KeyError, ValueError, TypeError, AttributeError):
                pass
            return path, (f"one shared expert arena for {n_replicas} replicas (memory object of the server, not limited by "
                          f"the size of /dev/shm): the experts are in RAM once.{warn}")
    if not (os.path.isdir(shm) and os.access(shm, os.W_OK)):
        return None, f"shared expert arena: {shm} is not usable; each replica keeps its own copy of the experts in RAM"
    free = free_bytes if free_bytes is not None else _free(shm)
    if free < ARENA_MIN_FREE:
        return None, (f"shared expert arena: {shm} has only {free / 2**30:.1f} GiB free (a tmpfs is half the RAM by "
                      "default); each replica keeps its own copy of the experts in RAM")
    sweep_stale_arenas(shm)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    path = os.path.join(shm, f"{ARENA_PREFIX}{uid}-{os.getpid()}.bin")
    return path, f"one shared expert arena for {n_replicas} replicas ({path}): the experts are in RAM once"


def remove_arena(path: str | None) -> None:
    """Close the memfd / unlink the arena file (the server's end, or a start that fell back): engines that map it keep
    their pages."""
    if not path or path.startswith("win:"):      # (a Windows section goes with its last handle)
        return
    with _MEMFDS_LOCK:
        fd = _MEMFDS.pop(path, None)
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _suffixed(path, i: int):
    if not isinstance(path, str) or not path:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.r{i}{ext}"


def replica_cfg(cfg: dict, i: int, gpus: list[int]) -> dict:
    """The config of replica i: its own cards, log and learned-profile file; the entry's "env" and "args" added."""
    c = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in _REPLICA_STRIP_KEYS}
    spec = cfg.get("replicas")
    entry = spec[i] if isinstance(spec, list) and 0 <= i < len(spec) and isinstance(spec[i], dict) else {}
    c["gpu"] = gpus if len(gpus) > 1 else gpus[0]
    for key in _REPLICA_OVERRIDE_KEYS:
        if key in entry and entry[key] is not None:
            c[key] = copy.deepcopy(entry[key])
    if c.get("backend") is not None:
        c["backend"] = _backend_key(c["backend"])
    c["log"] = _suffixed(cfg.get("log"), i)
    if cfg.get("expert_profile_save"):
        c["expert_profile_save"] = _suffixed(cfg["expert_profile_save"], i)
    if entry.get("env"):
        c["env"] = {**(c.get("env") or {}), **{str(k): str(v) for k, v in entry["env"].items()}}
    if entry.get("args"):
        c["args"] = list(c.get("args") or []) + [str(x) for x in entry["args"]]
    return c


def cpu_sets(n: int, enabled: bool = True):
    """n disjoint sets of CPUs (whole physical cores, SMT siblings together), or None (off, not Linux, or the topology
    cannot be read: the engines then share the cores as they would without replicas)."""
    if not enabled or n < 2 or not hasattr(os, "sched_getaffinity"):
        return None
    try:
        from serve.cpu_affinity import partition_cpu_sets
        return partition_cpu_sets(n, set(os.sched_getaffinity(0)))
    except (ValueError, OSError, ImportError) as e:
        print(f"[strata] replicas: no separate CPU cores ({e})", flush=True)
        return None


class Router:
    """Which replica holds the start of a prompt: chained hashes of its 64-token blocks, each with the set of replicas
    that served it (a bit mask)."""

    def __init__(self, n: int, cap: int = INDEX_MAX):
        self.n, self.cap = n, cap
        self.blocks: collections.OrderedDict[int, int] = collections.OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def chain(ids, seed=0) -> list[int]:
        # At most one token block, not the entire (often 32K+) prompt, is
        # converted to a tuple. The chained hash is unchanged.
        h, out = seed, []
        for off in range(0, len(ids) - BLOCK + 1, BLOCK):
            h = hash((h, tuple(ids[off:off + BLOCK])))
            out.append(h)
        return out

    def matched(self, ids) -> list[int]:
        """Per replica: how many leading tokens it holds (a multiple of BLOCK)."""
        return self._matched_blocks(self.chain(ids))

    def _matched_blocks(self, hashes) -> list[int]:
        got = [0] * self.n
        alive, depth = (1 << self.n) - 1, 0
        with self.lock:
            for h in hashes:
                m = self.blocks.get(h, 0) & alive
                # Write each result once, when it falls out or at the end,
                # instead of updating every matching replica at every block.
                dropped = alive ^ m
                while dropped:
                    bit = dropped & -dropped
                    got[bit.bit_length() - 1] = depth
                    dropped ^= bit
                alive = m
                if not alive:
                    break
                depth += BLOCK
        while alive:
            bit = alive & -alive
            got[bit.bit_length() - 1] = depth
            alive ^= bit
        return got

    def note(self, r: int, ids) -> None:
        self._note_blocks(r, self.chain(ids))

    def _note_blocks(self, r: int, hashes) -> None:
        if not hashes:
            return
        bit = 1 << r
        blocks = self.blocks
        move_to_end = blocks.move_to_end
        cap = self.cap
        with self.lock:
            for h in hashes:
                prev = blocks.get(h)
                if prev is not None:
                    blocks[h] = prev | bit
                    move_to_end(h)
                else:
                    blocks[h] = bit
            while len(blocks) > cap:
                blocks.popitem(last=False)

    def forget(self, r: int) -> None:
        """Replica r lost its cache (it restarted)."""
        bit_mask = 1 << r
        inv_bit = ~bit_mask
        blocks = self.blocks
        with self.lock:
            to_del = []
            for h, m in blocks.items():
                if m & bit_mask:
                    nm = m & inv_bit
                    if nm:
                        blocks[h] = nm
                    else:
                        to_del.append(h)
            for h in to_del:
                del blocks[h]

    def unclaim(self, r: int, ids, kept: int) -> None:
        """X17: the engine reused fewer tokens than the router claimed for replica r; clear r's bit from the
        blocks past `kept` so the next request does not expect a cache hit that is not there."""
        self._unclaim_blocks(r, self.chain(ids), kept)

    def _unclaim_blocks(self, r, hashes, kept):
        first = max(0, int(kept)) // BLOCK
        if first >= len(hashes):
            return
        bit = 1 << r
        inv = ~bit
        with self.lock:
            for idx in range(first, len(hashes)):
                h = hashes[idx]
                m = self.blocks.get(h)
                if m is None:
                    continue
                nm = m & inv
                if nm:
                    self.blocks[h] = nm
                else:
                    del self.blocks[h]


class ReplicaEngine:
    """Stands in for one engine (the interface Service uses), over several."""

    NOT_HERE = frozenset({"session_file", "vram", "ctl", "slot_cv"})  # not offered: one conversation file / VRAM resize / control line
    PROPAGATE = frozenset({"silence_s", "gpu_busy"})

    def __init__(self, engines: list, load_tokens: int = LOAD_TOKENS):
        if len(engines) < 2:
            raise ValueError("ReplicaEngine needs two or more engines")
        d = self.__dict__
        d["engines"] = list(engines)
        d["router"] = Router(len(engines))
        d["load_tokens"] = load_tokens
        d["inflight"] = [0] * len(engines)
        d["run_locks"] = [threading.Lock() for _ in engines]    # an engine without batch slots: one request at a time
        d["lock"] = threading.Lock()
        d["tl"] = threading.local()
        d["healing"] = {}
        d["heal_at"] = [0.0] * len(engines)
        d["routed"] = [0] * len(engines)
        d["speeds"] = [None] * len(engines)   # X17: EMA of measured prefill tok/s
        d["speed_route"] = SPEED_ROUTE

    # ---- attribute plumbing
    @property
    def current(self):
        return getattr(self.tl, "cur", None) or self.engines[0]

    def __getattr__(self, name):
        if name in self.NOT_HERE or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.current, name)

    def __setattr__(self, name, value):
        if name in self.PROPAGATE:
            for e in self.engines:
                setattr(e, name, value)
        else:
            self.__dict__[name] = value

    @property
    def last(self):
        """The DONE figures of the calling thread's own request (#2892).  An unbatched engine has one shared `last`
        that the next request overwrites the moment the replica's lock is free, so generate() copies the figures of
        this caller's DONE while it still owns the replica; until the thread has had one, the engine's own object."""
        tl = self.tl
        if not hasattr(tl, "last"):
            tl.last = self.current.last
        return tl.last

    @last.setter
    def last(self, value):
        self.current.last = value
        self.tl.last = value

    @property
    def batch(self) -> int:
        """Parallel slots, in total: the Service lets this many requests run at once (it holds no FIFO).  An engine
        without slots counts one."""
        return sum(max(1, int(getattr(e, "batch", 0) or 0)) for e in self.engines)

    @property
    def waiting(self) -> int:
        return sum(int(getattr(e, "waiting", 0) or 0) for e in self.engines)

    @property
    def max_context(self) -> int:
        return min((e.max_context for e in self.engines if getattr(e, "max_context", 0) and e.alive()), default=0)

    @property
    def known_ctx(self) -> int:
        return min((x for e in self.engines if (x := getattr(e, "known_ctx", 0))), default=0)

    @property
    def unloaded(self) -> bool:
        return all(getattr(e, "unloaded", False) for e in self.engines)

    @property
    def starting(self) -> bool:
        return not self.alive() and any(getattr(e, "starting", False) for e in self.engines)

    @property
    def info(self) -> dict:
        i = dict(self.engines[0].info)
        i["replicas"] = len(self.engines)
        i["replicas_alive"] = sum(1 for e in self.engines if e.alive())
        return i

    @info.setter
    def info(self, value):
        pass

    @property
    def spawn(self):
        return self.engines[0].spawn

    @property
    def log_path(self):
        return self.engines[0].log_path

    @property
    def progress(self):
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.progress
        # #4636: the /metrics thread holds no tl.cur: read it off a replica with a request in flight (a finished one's value is stale)
        return next((e.progress for k, e in enumerate(self.engines) if self.inflight[k] and getattr(e, "progress", None)), None)

    @property
    def prefill_tok_s_mean(self):
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.prefill_tok_s_mean
        return next((e.prefill_tok_s_mean for k, e in enumerate(self.engines)
                     if self.inflight[k] and getattr(e, "prefill_tok_s_mean", None) is not None), None)

    @property
    def reused(self):
        """#4636: the running request's reused prefix: its own replica's, else one with a request in flight (never a finished one's)."""
        c = getattr(self.tl, "cur", None)
        if c is not None:
            return c.reused
        return next((e.reused for k, e in enumerate(self.engines) if self.inflight[k] and getattr(e, "reused", 0)), 0)

    @property
    def gen(self):
        """#4636: the serving replica's engine process generation; the /metrics thread has no serving replica, so none."""
        c = getattr(self.tl, "cur", None)
        return c.gen if c is not None else None

    def alive(self) -> bool:
        return any(e.alive() for e in self.engines)

    def exit_code(self):
        return next((c for c in (e.exit_code() for e in self.engines if not e.alive()) if c is not None), None)

    def death_note(self) -> str:
        return next((e.death_note() for e in self.engines if not e.alive()), "")

    def slots_view(self) -> list[dict]:
        with self.lock:
            inflight = list(self.inflight)
        out, base = [], 0
        for k, e in enumerate(self.engines):
            n = int(getattr(e, "batch", 0) or 0)
            view = e.slots_view() if n and hasattr(e, "slots_view") else \
                [{"slot": 0, "state": "busy" if inflight[k] else "idle", "held_tokens": 0}]
            for s in view:
                out.append({**s, "slot": base + s["slot"], "replica": k})
            base += max(1, n)
        return out

    def replica_view(self) -> list[dict]:
        """For /metrics: each replica's state, requests running, and requests routed to it so far."""
        with self.lock:
            inflight = list(self.inflight)
            routed = list(self.routed)
        return [{"replica": k, "alive": e.alive(), "running": inflight[k], "routed": routed[k],
                 "batch": int(getattr(e, "batch", 0) or 0)} for k, e in enumerate(self.engines)]

    # ---- life cycle
    def restart(self, tries: int = 3):
        dead = [k for k, e in enumerate(self.engines) if not e.alive()]
        errors: dict[int, BaseException] = {}

        def one(k):
            try:
                self.engines[k].restart(tries)
                self.router.forget(k)
            except BaseException as e:           # noqa: BLE001
                errors[k] = e
        ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in dead]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errors and not self.alive():
            raise next(iter(errors.values()))
        for k, e in errors.items():
            print(f"[strata] replica {k} did not start ({e}); the others serve", flush=True)

    def unload(self):
        for e in self.engines:
            e.unload()
        for k in range(len(self.engines)):
            self.router.forget(k)

    def close(self):
        err = None
        for e in self.engines:
            try:
                e.close()
            except BaseException as x:           # noqa: BLE001
                err = err or x
        arena = self.__dict__.pop("arena_file", None)
        remove_arena(arena)   # (an engine that still maps it keeps its pages)
        if err:
            raise err

    # ---- routing
    def route(self, ids) -> int:
        """The replica for this prompt (and its running count raised): lowest cost among the living ones."""
        k, _ = self._route_claim(len(ids), self.router.chain(ids))
        return k

    def _route_claim(self, n_ids, hashes):
        """Return the claim with the request, never in a shared per-replica slot."""
        got = self.router._matched_blocks(hashes)
        with self.lock:
            alive = [k for k, e in enumerate(self.engines) if e.alive()]
            if not alive:
                return -1, 0
            load_tokens = self.load_tokens
            inflight = self.inflight
            routed = self.routed
            if self.speed_route:
                # X17: divide unreused tokens by each replica's measured prefill speed (normalised to the
                # fastest known speed, so the cost stays in equivalent tokens); unmeasured replicas use 1.0.
                known = [s for s in self.speeds if isinstance(s, (int, float)) and s > 0 and math.isfinite(s)]
                ref = min(known) if known else None

                def cost(i):
                    s = self.speeds[i]
                    factor = (ref / s) if (ref and isinstance(s, (int, float)) and s > 0 and math.isfinite(s)) else 1.0
                    return (n_ids - got[i]) * factor + load_tokens * inflight[i]
            else:
                def cost(i):
                    return n_ids - got[i] + load_tokens * inflight[i]
            # the least loaded wins a tie of cost (equal cards, nothing cached): spread, do not pile on replica 0
            k = min(alive, key=lambda i: (cost(i), inflight[i], routed[i]))
            self.inflight[k] += 1
            self.routed[k] += 1
        if len(alive) < len(self.engines):
            self.heal()
        return k, got[k]

    def _learn_speed(self, k: int, last) -> None:
        """X17: moving average of the replica's measured prefill tok/s; cancelled, invalid or zero-work replies
        are excluded from the sample."""
        if not isinstance(last, dict) or (last.get("finish") or "") == "cancel":
            return
        ms, read = last.get("prompt_ms"), last.get("prompt_read")
        if read is None:
            pt, reused = last.get("prompt_tokens"), last.get("reused", 0)
            if isinstance(pt, (int, float)) and isinstance(reused, (int, float)):
                read = max(0.0, pt - reused)
        if (not isinstance(read, (int, float)) or not isinstance(ms, (int, float))
                or not math.isfinite(read) or not math.isfinite(ms) or read <= 0 or ms <= 0):
            return
        if isinstance(read, bool) or isinstance(ms, bool):
            return
        v = 1000.0 * read / ms
        if not math.isfinite(v):
            return
        old = self.speeds[k]
        self.speeds[k] = v if old is None else 0.7 * old + 0.3 * v

    def heal(self) -> None:
        """Start a replica that died again, in the background (the others keep serving)."""
        now = time.monotonic()
        to_start: list[int] = []
        with self.lock:
            for k, e in enumerate(self.engines):
                if e.alive() or getattr(e, "unloaded", False) or getattr(e, "starting", False) or self.healing.get(k):
                    continue
                if now < self.heal_at[k]:
                    continue
                self.heal_at[k] = now + HEAL_COOLDOWN_S
                self.healing[k] = True
                to_start.append(k)
        for k in to_start:
            def run(k=k):
                try:
                    print(f"[strata] replica {k} had stopped; starting it again", flush=True)
                    self.engines[k].restart()
                    self.router.forget(k)
                    print(f"[strata] replica {k} is running again", flush=True)
                except BaseException as x:       # noqa: BLE001
                    print(f"[strata] replica {k} did not start again: {x}", flush=True)
                finally:
                    with self.lock:
                        self.healing[k] = False
            threading.Thread(target=run, daemon=True).start()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        global _ENGINE_ERRORS
        if _ENGINE_ERRORS is None:
            # imported lazily: serve.server imports this module
            from serve.server import EngineDied, EngineNonFinite
            _ENGINE_ERRORS = (EngineDied, EngineNonFinite)
        EngineDied, EngineNonFinite = _ENGINE_ERRORS
        hashes = self.router.chain(ids)
        k, claimed = self._route_claim(len(ids), hashes)
        if k < 0:
            raise EngineDied("no replica is running; this request was not sent")
        e = self.engines[k]
        produced: list[int] = []
        held = False
        gen = None
        native_before = None
        nonfinite = False
        try:
            self.tl.cur = e
            _ = self.last                                     # the caller's figures exist before this request (#2892)
            selected = getattr(cancel, "_strata_replica_selected", None)
            if selected is not None:
                selected(k)
            self.router._note_blocks(k, hashes)
            if not int(getattr(e, "batch", 0) or 0):          # no slots: this replica takes one request at a time
                lock = self.run_locks[k]
                while not lock.acquire(timeout=0.25):
                    if cancel is not None and cancel.is_set():
                        return
                held = True
            native_before = e.last
            if embeddings is not None:
                gen = e.generate(ids, max_new, sampling, cancel, embeddings=embeddings)
            else:
                gen = e.generate(ids, max_new, sampling, cancel)
            for t in gen:
                if t is not None:
                    produced.append(t)
                yield t
        except EngineNonFinite:
            nonfinite = True
            raise
        finally:
            # #2892: the replica's pipe belongs to this request until its native exchange is over.  The child
            # generator sends STOP and reads to its DONE when it is closed; that has to happen HERE, before the lock is
            # given back - left to the garbage collector it ran after the next request had sent its GEN, and the two
            # read each other's tokens and DONE.  A close that fails (the engine never answered its STOP) ends the
            # replica: it is not handed on (heal() starts it again), and the error is not lost.
            try:
                if gen is not None:
                    try:
                        gen.close()
                    except BaseException:                     # noqa: BLE001 - the pipe cannot be trusted any more
                        self.quarantine(k)
                        raise
            finally:
                try:
                    # the figures of the DONE this caller's request read, copied while it still owns the replica; with
                    # no new DONE the caller's earlier object stays, so Service does not record an old result as new
                    done = None
                    if gen is not None and e.last is not native_before:
                        done = self.tl.last = dict(e.last)
                finally:
                    if held:
                        self.run_locks[k].release()
                    with self.lock:
                        self.inflight[k] -= 1
                        if self.speed_route and not nonfinite and not (cancel and cancel.is_set()):
                            self._learn_speed(k, done)
                    if nonfinite:                       # the engine dropped every cached conversation
                        self.router.forget(k)
                    elif produced:
                        # The prompt was already hashed on admission. Resume from
                        # its last complete block with only the unaligned tail
                        # and generated IDs (before unclaim, preserve LRU order).
                        tail = len(ids) - len(hashes) * BLOCK
                        complete = len(hashes)
                        if tail + len(produced) >= BLOCK:
                            more = list(ids[-tail:]) + produced if tail else produced
                            hashes.extend(self.router.chain(more, hashes[-1] if hashes else 0))
                        self.router._note_blocks(k, hashes)
                        del hashes[complete:]          # unclaim concerns only the input prompt
                    if (self.speed_route and not nonfinite and not (cancel and cancel.is_set())
                            and done is not None and type(done.get("reused")) is int and done["reused"] < claimed):
                        with self.lock:
                            if not self.inflight[k]:
                                self.router._unclaim_blocks(k, hashes, done["reused"])

    def quarantine(self, k: int) -> None:
        """A replica whose pipe could not be drained is out of the routing until it has been started again: its process
        is ended (nothing it still prints can reach a later request) and heal() restarts it."""
        e = self.engines[k]
        try:
            e.ended = True
        except AttributeError:
            pass
        proc = getattr(e, "proc", None)
        try:
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                try:
                    proc.wait(timeout=5)
                except (subprocess.TimeoutExpired, OSError, ValueError, AttributeError):
                    pass
                try:
                    from serve import lifeline
                    lifeline.release(proc)
                except (ImportError, OSError, AttributeError, ValueError):
                    pass
        except (OSError, AttributeError, ValueError):
            pass
        self.router.forget(k)
