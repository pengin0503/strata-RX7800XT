#!/usr/bin/env python3
"""Strata vs llama.cpp head-to-head (stream 1402-h).  Measurement only.

Both engines are driven through their OpenAI-compatible HTTP servers (/v1/chat/completions), with the same prompt
text, same sampler settings and the same GGUF.  Server-side timings (llama.cpp's names, which Strata's server also
emits) give prompt tok/s and decode tok/s; time to first token is the server's prompt_ms (non-streaming request,
so TTFT = prompt processing time).  Peak VRAM comes from ROCm/sysfs or nvidia-smi polling (minus the idle baseline),
RAM from the engine process tree (psutil RSS, which counts mmap'd file pages) and the system's used-memory delta.

    python bench_vs_llama.py prompts  --out DIR --tokenizer DIR --corpus FILE...     # build 4K / 32K prompt files
    python bench_vs_llama.py run      --machine CFG.json --out DIR --rounds N [--configs a,b] [--cells ...]
    python bench_vs_llama.py quality  --machine CFG.json --out DIR [--configs a,b]
    python bench_vs_llama.py summary  --out DIR

CFG.json: {"gguf": ..., "strata_cfg": ..., "llama_server": ..., "configs": [{"name","kind":"llama|strata","args":[...]}]}
Interleaving: engines cannot be loaded together (12 GB card, 64 GB RAM), so one ROUND runs every config once
(start, warm-up, cells, stop), and rounds alternate the config order.  Medians are taken over rounds.
The caller holds the machine's GPU lock.  Processes are stopped by PID only.
"""
import argparse, json, math, os, re, shutil, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

CELLS = [("4k", 4000, 2), ("32k", 32000, 1)]       # (name, prompt tokens, reps per round)
TEMPS = [0.0, 0.7]
GEN = 256
PORT = 8190

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


_CARD_NUM_RE = re.compile(r"card([0-9]+)")
_ROCM_SYSFS_CACHE = {}
_HAS_NVIDIA_SMI = None
_HAS_ROCM_SMI = None


def _resolve_rocm_sysfs_vram_path(idx):
    if idx in _ROCM_SYSFS_CACHE:
        return _ROCM_SYSFS_CACHE[idx]
    drm = Path("/sys/class/drm")
    target = None
    if drm.is_dir():
        amd_vram_files = []
        for p in drm.glob("card*/device/mem_info_vram_used"):
            m = _CARD_NUM_RE.fullmatch(p.parent.parent.name)
            if not m:
                continue
            try:
                vendor = (p.parent / "vendor").read_text(encoding="utf-8", errors="replace").strip().lower()
            except OSError:
                continue
            if vendor == "0x1002":
                amd_vram_files.append((int(m.group(1)), p))
        amd_vram_files.sort(key=lambda item: item[0])
        if amd_vram_files:
            target = amd_vram_files[idx][1] if 0 <= idx < len(amd_vram_files) else amd_vram_files[0][1]
    _ROCM_SYSFS_CACHE[idx] = target
    return target


def _rocm_vram_used_mib():
    """Read AMD ROCm VRAM usage in MiB via Linux sysfs (fast, no subprocess) or rocm-smi."""
    global _HAS_ROCM_SMI
    vis = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES")
    idx = 0
    if vis:
        try:
            idx = int(vis.split(",")[0].strip())
        except ValueError:
            idx = 0
    target = _resolve_rocm_sysfs_vram_path(idx)
    if target is not None:
        try:
            return int(target.read_text(encoding="utf-8").strip()) // (1024 * 1024)
        except (OSError, ValueError):
            _ROCM_SYSFS_CACHE.pop(idx, None)
    if _HAS_ROCM_SMI is None:
        _HAS_ROCM_SMI = shutil.which("rocm-smi") is not None
    if not _HAS_ROCM_SMI:
        return -1
    try:
        r = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout)
            if isinstance(data, dict):
                cards = []
                for key, card in data.items():
                    if isinstance(card, dict) and "VRAM Total Used Memory (B)" in card:
                        m = _CARD_NUM_RE.fullmatch(str(key).strip().lower())
                        cards.append((int(m.group(1)) if m else 10**9, card))
                cards.sort(key=lambda item: item[0])
                if cards:
                    chosen = cards[idx][1] if 0 <= idx < len(cards) else cards[0][1]
                    return int(chosen["VRAM Total Used Memory (B)"]) // (1024 * 1024)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    return -1


def _cuda_vram_used_mib():
    global _HAS_NVIDIA_SMI
    if _HAS_NVIDIA_SMI is None:
        _HAS_NVIDIA_SMI = shutil.which("nvidia-smi") is not None
    if not _HAS_NVIDIA_SMI:
        return -1
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if r.returncode == 0:
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if lines:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                idx = 0
                if vis:
                    try:
                        idx = int(vis.split(",")[0].strip())
                    except ValueError:
                        idx = 0
                val = lines[idx] if 0 <= idx < len(lines) else lines[0]
                return int(val.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return -1


def vram_used_mib():
    """Poll active GPU VRAM used in MiB (supports ROCm/AMD RX 7800 XT and CUDA/NVIDIA coexistence)."""
    prefer_rocm = bool(os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES"))
    if prefer_rocm:
        val = _rocm_vram_used_mib()
        if val >= 0:
            return val
        return _cuda_vram_used_mib()
    val = _cuda_vram_used_mib()
    if val >= 0:
        return val
    return _rocm_vram_used_mib()


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self._stop_evt = threading.Event()
        self.pid, self.vram, self.rss, self.sysused = pid, 0, 0, 0

    @property
    def stop(self):
        return self._stop_evt.is_set()

    @stop.setter
    def stop(self, value):
        if value:
            self._stop_evt.set()
        else:
            self._stop_evt.clear()

    def run(self):
        while not self._stop_evt.is_set():
            self.vram = max(self.vram, vram_used_mib())
            if psutil is not None:
                try:
                    p = psutil.Process(self.pid)
                    self.rss = max(self.rss, sum(c.memory_info().rss for c in [p] + p.children(recursive=True)))
                except psutil.Error:
                    pass
                self.sysused = max(self.sysused, psutil.virtual_memory().used)
            self._stop_evt.wait(1.0)


class Engine:
    def __init__(self, machine, cfg):
        self.m, self.cfg, self.proc, self.log, self.sampler = machine, cfg, None, None, None

    def command(self):
        c = self.cfg
        if c["kind"] == "llama":
            return [self.m["llama_server"], "-m", self.m["gguf"], "--port", str(PORT), "--host", "127.0.0.1",
                    "-np", "1", "--no-webui", "--jinja"] + c["args"]
        with open(self.m["strata_cfg"], encoding="utf-8-sig") as f:
            scfg = json.load(f)
        scfg["port"] = PORT
        scfg.pop("vision", None)
        args = [a for a in scfg["args"]]
        for k, v in c.get("override", {}).items():          # replace "--flag value" pairs
            if k in args:
                idx = args.index(k)
                if idx + 1 < len(args):
                    args[idx + 1] = v
                else:
                    args.append(v)
            else:
                args += [k, v]
        scfg["args"] = args + c["args"]
        if self.m.get("strata_exe"):
            scfg["exe"] = self.m["strata_exe"]
        p = Path(self.out) / ("strata-cfg-%s.json" % c["name"])
        p.write_text(json.dumps(scfg, indent=1), encoding="utf-8")
        return [sys.executable, str(Path(self.m["serve"]) / "server.py"), "--engine", "strata", "--config", str(p),
                "--port", str(PORT)]

    def start(self, out):
        self.out = out = str(Path(out).resolve())
        self.base_vram, self.base_used = max(0, vram_used_mib()), psutil.virtual_memory().used
        cmd = self.command()
        self.cmdline = " ".join(cmd)
        self.log = open(Path(out) / ("server-%s-%d.log" % (self.cfg["name"], int(time.time()))), "w", encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env=env, cwd=self.m.get("cwd"))
        self.t0 = time.time()
        self.sampler = Sampler(self.proc.pid)
        self.sampler.start()
        health = "http://127.0.0.1:%d/health" % PORT
        while time.time() - self.t0 < 1500:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited rc=%s (see %s)" % (self.proc.returncode, self.log.name))
            try:
                r = http(health, timeout=5)
                if r.get("status", "ok") == "ok":
                    break
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2)
        else:
            raise RuntimeError("server not ready in 1500 s")
        self.load_s = time.time() - self.t0

    def stop(self):
        if self.sampler is not None:
            self.sampler.stop = True
        if self.proc is not None:
            try:
                p = psutil.Process(self.proc.pid)
                kids = p.children(recursive=True)
                for c in kids + [p]:
                    try:
                        c.terminate()
                    except psutil.Error:
                        pass
                psutil.wait_procs(kids + [p], timeout=30)
                for c in kids + [p]:
                    try:
                        if c.is_running():
                            c.kill()
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            self.proc = None
            time.sleep(5)
        if self.sampler is not None:
            self.sampler.join(timeout=5)
            self.sampler = None
        if self.log is not None:
            try:
                self.log.close()
            finally:
                self.log = None

    def chat(self, prompt, temp, max_tokens=GEN, seed=1):
        body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": temp, "top_k": 20, "top_p": 0.95, "seed": seed, "stream": False,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        if temp == 0:
            body.pop("top_p", None)
            body.pop("top_k", None)
        t = time.time()
        r = http("http://127.0.0.1:%d/v1/chat/completions" % PORT, body)
        wall = time.time() - t
        tm = r.get("timings") or {}
        u = r.get("usage") or {}
        return {"wall_s": round(wall, 2), "prompt_n": tm.get("prompt_n", u.get("prompt_tokens")),
                "prompt_ms": tm.get("prompt_ms"), "prompt_tps": tm.get("prompt_per_second"),
                "pred_n": tm.get("predicted_n", u.get("completion_tokens")), "pred_tps": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                "text": (r["choices"][0]["message"].get("content") or "")}


def cmd_prompts(a):
    sys.path.insert(0, str(Path(a.repo) / "tools"))
    import strata_tokenizer as ST
    tp = Path(a.tokenizer)
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tp / "token_type.json").read_text(encoding="utf-8")))
    corpus = "\n\n".join(Path(f).read_text(encoding="utf-8", errors="replace") for f in a.corpus)
    print("corpus chars", len(corpus))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allids = tok.encode(corpus)
    print("corpus tokens", len(allids))
    for name, n, _ in CELLS:
        if len(allids) < n:
            raise SystemExit("corpus too small for %s" % name)
        (out / ("prompt-%s.txt" % name)).write_text(tok.decode(allids[:n]), encoding="utf-8")
        print(name, n, "tokens")


def load_prompt(out, name):
    return (Path(out) / ("prompt-%s.txt" % name)).read_text(encoding="utf-8")


def cmd_run(a):
    with open(a.machine, encoding="utf-8") as mf:
        m = json.load(mf)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cfgs = [c for c in m["configs"] if not a.configs or c["name"] in a.configs.split(",")]
    cells = [c for c in CELLS if not a.cells or c[0] in a.cells.split(",")]
    prompts = {c[0]: load_prompt(out, c[0]) for c in cells}
    for rnd in range(a.start_round, a.start_round + a.rounds):
        order = cfgs if rnd % 2 == 0 else cfgs[::-1]
        for cfg in order:
            eng = Engine(m, cfg)
            rec_path = out / "raw" / ("%s.jsonl" % cfg["name"])
            try:
                eng.start(str(out))
                eng.chat("Say hello.", 0.0, 16)                              # warm-up, discarded
                eng.chat(prompts["4k"][:6000] if "4k" in prompts else "hi", 0.0, 32)
                for cname, n, reps in cells:
                    for t in TEMPS:
                        for k in range(reps):
                            nonce = "[bench %s r%d %s t%.1f k%d %d]\n" % (cfg["name"], rnd, cname, t, k, time.time())
                            r = eng.chat(nonce + prompts[cname] + "\n\nSummarize the text above in three sentences.", t)
                            r.update(config=cfg["name"], round=rnd, cell=cname, temp=t, rep=k,
                                     vram_peak_mib=eng.sampler.vram, vram_base_mib=eng.base_vram,
                                     rss_peak_gib=round(eng.sampler.rss / 2**30, 2),
                                     sys_used_delta_gib=round((eng.sampler.sysused - eng.base_used) / 2**30, 2),
                                     load_s=round(eng.load_s, 1), cmd=eng.cmdline if (rnd == a.start_round and k == 0) else None)
                            r["text"] = r["text"][:300]
                            with open(rec_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(r) + "\n")
                            print(cfg["name"], rnd, cname, t, "pp %s tg %s draft %s/%s ttft %s" % (
                                r["prompt_tps"], r["pred_tps"], r["draft_acc"], r["draft_n"], r["prompt_ms"]), flush=True)
            except Exception as e:
                print("ERROR", cfg["name"], rnd, repr(e), flush=True)
                with open(out / "raw" / "errors.log", "a", encoding="utf-8") as f:
                    f.write("%s r%d %r\n" % (cfg["name"], rnd, e))
            finally:
                eng.stop()


QPROMPT = "Write a short story about a lighthouse keeper."


def cmd_quality(a):
    with open(a.machine, encoding="utf-8") as mf:
        m = json.load(mf)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cfgs = [c for c in m["configs"] if not a.configs or c["name"] in a.configs.split(",")]
    res = {}
    for cfg in cfgs:
        eng = Engine(m, cfg)
        try:
            eng.start(str(out))
            eng.chat("Say hello.", 0.0, 16)
            for q in (QPROMPT, "Write a Python function that parses a CSV file into a list of dicts, with tests."):
                r = eng.chat(q, 0.0, 200)
                res.setdefault(cfg["name"], []).append(r["text"])
        finally:
            eng.stop()
    (out / "raw" / "quality.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def cmd_summary(a):
    out = Path(a.out)
    rows = {}
    for f in sorted((out / "raw").glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"WARN: skipping malformed JSONL at {f}:{lineno}: {exc}", file=sys.stderr)
                    continue
                if not isinstance(r, dict):
                    continue
                rows.setdefault((r["config"], r["cell"], r["temp"]), []).append(r)
    def med(xs):
        clean = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
        return statistics.median(clean) if clean else float("nan")
    print("| config | ctx | temp | n | prompt tok/s | decode tok/s | TTFT s | draft acc | VRAM peak MiB (delta) | RSS GiB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (c, cell, t), rs in sorted(rows.items()):
        pp = [r["prompt_tps"] for r in rs if r.get("prompt_tps")]
        tg = [r["pred_tps"] for r in rs if r.get("pred_tps")]
        tt = [r["prompt_ms"] / 1000 for r in rs if r.get("prompt_ms")]
        da = [r["draft_acc"] / r["draft_n"] for r in rs if r.get("draft_n") and r.get("draft_acc") is not None]
        print("| %s | %s | %.1f | %d | %.1f | %.2f | %.2f | %s | %d (+%d) | %.1f |" % (
            c, cell, t, len(rs), med(pp), med(tg), med(tt), ("%.2f" % med(da)) if da else "-",
            max(r.get("vram_peak_mib", 0) for r in rs),
            max(0, max(r.get("vram_peak_mib", 0) - max(0, r.get("vram_base_mib", 0)) for r in rs)),
            max(r.get("rss_peak_gib", 0.0) for r in rs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prompts", "run", "quality", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--machine")
    ap.add_argument("--configs")
    ap.add_argument("--cells")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--tokenizer")
    ap.add_argument("--repo")
    ap.add_argument("--corpus", nargs="*")
    a = ap.parse_args()
    {"prompts": cmd_prompts, "run": cmd_run, "quality": cmd_quality, "summary": cmd_summary}[a.mode](a)
