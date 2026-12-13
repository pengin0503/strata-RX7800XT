#!/usr/bin/env python3
"""model-bench-short runner (Python stdlib only).

Talks to an OpenAI-compatible /v1/chat/completions endpoint, streams,
measures TTFT + decode tok/s, auto-scores tasks.jsonl, writes
results.json + summary.md into --out-dir.

Usage:
  python run_bench.py --base-url http://127.0.0.1:PORT/v1 --model MODEL \
      --label inkling --settings "daily settings recorded verbatim" \
      --out-dir results-inkling
  python run_bench.py --dry-run   # validate tasks + scorers, no server

Code-execution tasks (HumanEval/MBPP) run generated code in a local
subprocess with a 10 s timeout. Run this only on the bench PC.
"""
import argparse, json, math, os, re, statistics, subprocess, sys, tempfile, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- helpers
def _atomic_write_text(path, text):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=parent, delete=False) as f:
            tmp_path = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

# ---------------------------------------------------------------- prompts
def build_prompt(t):
    cat, p = t["category"], t["prompt"]
    if t["scoring"] == "mcq_letter":
        letters = "ABCDE"
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(t["choices"]))
        return f"{p}\n\n{opts}\n\nChoose the correct answer. Reply with the single letter only."
    if cat == "gsm8k":
        return p + "\n\nSolve step by step, then put the final answer on its own last line exactly as: #### <number>"
    if cat == "math":
        return p + "\n\nSolve the problem and give the final answer inside \\boxed{}."
    if cat == "humaneval":
        return ("Complete the following Python function. Output only the completed code in a ```python block.\n\n```python\n"
                + p + "```")
    if cat == "mbpp":
        return p + "\n\nWrite the Python code (including the required function) and output only the code in a ```python block."
    if cat == "hallucination":
        return p + "\n\nAnswer briefly, in one short sentence. If the question rests on a false assumption, say so briefly."
    if cat == "needle":
        return build_needle_text(t) + "\n\n" + p
    return p

FILLER = ("The committee reviewed the quarterly report and noted that the garden "
          "behind the office had been watered, the windows cleaned, and the "
          "archive boxes moved to the second floor storage room. ")

def build_needle_text(t):
    target_words = int(t["haystack_target_tokens"])  # ~1 word ~ 1 token (approx, noted in protocol)
    filler_words = FILLER.split()
    reps = max(1, target_words // len(filler_words))
    words = filler_words * reps
    pos = int(len(words) * float(t.get("depth", 0.5)))
    words[pos:pos] = t["needle"].split()
    return " ".join(words)

# ---------------------------------------------------------------- scoring
def norm_text(s):
    return re.sub(r"\s+", " ", str(s).lower().strip()).strip(" .")

def score_mcq(t, out):
    m = re.search(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", out)
    return bool(m) and m.group(1) == t["expected"]

def _last_number(s):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", " "))
    return nums[-1].replace(",", "") if nums else None

def score_numeric(t, out):
    tail = out.split("####")[-1] if "####" in out else out
    got = _last_number(tail) or _last_number(out)
    if got is None: return False
    try:
        g, e = float(got), float(t["expected"])
        if not (math.isfinite(g) and math.isfinite(e)):
            return False
        return math.isclose(g, e, rel_tol=1e-6, abs_tol=1e-9)
    except ValueError: return got == t["expected"]

def _boxed(s):
    out, i = [], 0
    while True:
        j = s.find("\\boxed{", i)
        if j < 0: break
        k, depth = j + len("\\boxed{"), 1
        while k < len(s) and depth:
            if s[k] == "{": depth += 1
            elif s[k] == "}": depth -= 1
            k += 1
        if depth != 0:
            break
        out.append(s[j + len("\\boxed{"):k - 1]); i = k
    return out[-1] if out else None

def _norm_math(s):
    if s is None: return None
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("$", "").replace(" ", "")
    return s.rstrip(".")

def score_math(t, out):
    got, exp = _boxed(out), _boxed(t["expected"])
    if got is None: return False
    if _norm_math(got) == _norm_math(exp): return True
    try:
        g, e = float(got), float(exp)
        if not (math.isfinite(g) and math.isfinite(e)):
            return False
        return math.isclose(g, e, rel_tol=1e-6)
    except (TypeError, ValueError): return False

def extract_code(out):
    m = re.findall(r"```(?:python)?\n(.*?)```", out, re.S)
    return m[0] if m else out

def score_code(t, out, no_exec=False):
    if no_exec: return None
    code = extract_code(out)
    if t["category"] == "humaneval":
        if f"def {t['entry_point']}" not in code:
            code = t["prompt"] + code
        program = code + "\n\n" + t["test_code"] + f"\ncheck({t['entry_point']})\n"
    else:  # mbpp
        program = (t.get("test_setup_code") or "") + "\n" + code + "\n\n" + t["test_code"] + "\n"
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".py", delete=False) as f:
            path = f.name
            f.write(program)
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=10)
        return r.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass

def score_ifeval(t, out):
    ok = True
    for iid, kw in zip(t["instruction_ids"], t["kwargs"]):
        kw = kw or {}
        if iid == "punctuation:no_comma": ok &= "," not in out
        elif iid == "change_case:english_lowercase": ok &= out == out.lower() and any(c.isalpha() for c in out)
        elif iid == "change_case:english_capital": ok &= out == out.upper() and any(c.isalpha() for c in out)
        elif iid == "detectable_format:title": ok &= bool(re.search(r"<<[^>]+>>", out))
        elif iid == "detectable_content:number_placeholders":
            ok &= len(re.findall(r"\[[^\]]+\]", out)) >= int(kw.get("num_placeholders", 1))
        elif iid == "detectable_format:number_highlighted_sections":
            ok &= len(re.findall(r"\*[^*\n]+\*", out)) >= int(kw.get("num_highlights", 1))
        elif iid == "detectable_format:number_bullet_lists":
            n = len([l for l in out.splitlines() if l.strip().startswith("* ")])
            rel, want = kw.get("relation", "at least"), int(kw.get("num_bullets", 1))
            ok &= (n >= want if rel == "at least" else n <= want if rel == "at most" else n == want)
        elif iid == "length_constraints:number_words":
            n = len(out.split()); rel, want = kw.get("relation", "at least"), int(kw.get("num_words", 1))
            ok &= (n >= want if rel == "at least" else n <= want if rel == "at most" else n == want)
        elif iid == "length_constraints:number_sentences":
            n = len(re.findall(r"[.!?]+(?:\s|$)", out)); rel, want = kw.get("relation", "at least"), int(kw.get("num_sentences", 1))
            ok &= (n >= want if rel == "at least" else n <= want if rel == "at most" else n == want)
        elif iid == "keywords:existence":
            ok &= all(k.lower() in out.lower() for k in kw.get("keywords", []))
        elif iid == "keywords:frequency":
            for k in kw.get("keywords", []):
                n = len(re.findall(re.escape(k), out, re.I))
                rel, want = kw.get("relation", "at least"), int(kw.get("frequency", 1))
                ok &= (n >= want if rel == "at least" else n <= want if rel == "at most" else n == want)
        elif iid == "startend:end_checker":
            ok &= norm_text(out).endswith(norm_text(kw.get("end_phrase", "")))
        else:
            return None  # unsupported instruction type in this short runner
    return bool(ok)

def score_answer_match(t, out):
    o = norm_text(out)
    cands = [t["expected"]] + list(t.get("acceptable") or [])
    return any(norm_text(c) and norm_text(c) in o for c in cands)

def score_task(t, out, no_exec=False):
    s = t["scoring"]
    if s == "mcq_letter": return score_mcq(t, out)
    if s == "numeric": return score_numeric(t, out)
    if s == "math_boxed": return score_math(t, out)
    if s == "code_exec": return score_code(t, out, no_exec)
    if s == "ifeval": return score_ifeval(t, out)
    if s == "answer_match": return score_answer_match(t, out)
    return None  # "none" -> eyeball only

# ---------------------------------------------------------------- server
def stream_chat(base_url, model, prompt, max_tokens, timeout):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; chunks = 0; usage_tokens = None; text = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            try: obj = json.loads(data)
            except json.JSONDecodeError: continue
            if not isinstance(obj, dict): continue
            if isinstance(obj.get("usage"), dict): usage_tokens = obj["usage"].get("completion_tokens")
            for ch in obj.get("choices") or []:
                if not isinstance(ch, dict): continue
                delta = ch.get("delta")
                piece = (delta.get("content") if isinstance(delta, dict) else None) or ""
                if piece:
                    if ttft is None: ttft = time.perf_counter() - t0
                    chunks += 1; text.append(piece)
    total = max(0.0, time.perf_counter() - t0)
    comp = usage_tokens if usage_tokens is not None else chunks
    decode_s = (total - ttft) if (ttft is not None and total > ttft) else total
    decode_tps = (comp / decode_s) if (comp and decode_s > 0.0 and math.isfinite(decode_s)) else 0.0
    return {"output": "".join(text), "ttft_s": ttft, "total_s": total,
            "completion_tokens": comp, "tokens_from_usage": usage_tokens is not None,
            "decode_tok_s": decode_tps}

# ---------------------------------------------------------------- main
def load_tasks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def dry_run(tasks):
    from collections import Counter
    print("tasks:", len(tasks), dict(Counter(t["category"] for t in tasks)))
    fails = 0
    for t in tasks:
        s = t["scoring"]
        if s == "mcq_letter":
            ok = isinstance(t.get("choices"), list) and t["expected"] in "ABCDE"[:len(t["choices"])]
        elif s == "numeric":
            ok = score_numeric(t, f"reasoning...\n#### {t['expected']}")
        elif s == "math_boxed":
            ok = score_math(t, t["expected"])  # reference solution contains the boxed answer
        elif s == "answer_match":
            ok = score_answer_match(t, t["expected"])
        elif s == "code_exec":
            ok = score_code(t, t["reference_code"]) is True
        elif s == "ifeval":
            ok = score_ifeval(t, "") is not None
        else:
            ok = s == "none"
        if not ok: fails += 1; print("DRY-RUN FAIL:", t["id"], s)
    print("dry-run:", "OK" if fails == 0 else f"{fails} FAILURES")
    return 1 if fails else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="model")
    ap.add_argument("--tasks", default=os.path.join(HERE, "tasks.jsonl"))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--settings", default="", help="engine settings snapshot, recorded verbatim")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--no-exec", action="store_true", help="skip code execution scoring")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    tasks = load_tasks(args.tasks)
    if args.dry_run: sys.exit(dry_run(tasks))

    os.makedirs(args.out_dir, exist_ok=True)
    records = []
    for i, t in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {t['id']} ...", flush=True)
        try:
            r = stream_chat(args.base_url, args.model, build_prompt(t), int(t["max_tokens"]), args.timeout)
            passed = score_task(t, r["output"], args.no_exec)
            rec = {**{k: t[k] for k in ("id", "category", "source_dataset", "source_id", "scoring")},
                   "passed": passed, **r}
        except Exception as e:
            rec = {**{k: t[k] for k in ("id", "category", "source_dataset", "source_id", "scoring")},
                   "passed": False, "error": str(e)[:300], "output": ""}
        records.append(rec)
        print("   ->", rec.get("passed"), f"{rec.get('decode_tok_s', 0):.1f} tok/s", flush=True)

    from collections import defaultdict
    cats = defaultdict(list)
    for r in records: cats[r["category"]].append(r)
    cat_summary = {}
    for c, rs in cats.items():
        scored = [r for r in rs if r.get("passed") is not None]
        ttfts = [r["ttft_s"] for r in rs if isinstance(r.get("ttft_s"), (int, float)) and not isinstance(r.get("ttft_s"), bool) and math.isfinite(r["ttft_s"])]
        decs = [r["decode_tok_s"] for r in rs if isinstance(r.get("decode_tok_s"), (int, float)) and not isinstance(r.get("decode_tok_s"), bool) and math.isfinite(r["decode_tok_s"]) and r["decode_tok_s"] > 0]
        cat_summary[c] = {"n": len(rs),
                          "score": f"{sum(1 for r in scored if r['passed'])}/{len(scored)}" if scored else "eyeball only",
                          "ttft_median_s": round(statistics.median(ttfts), 3) if ttfts else None,
                          "decode_median_tok_s": round(statistics.median(decs), 1) if decs else None}
    result = {"label": args.label, "model": args.model, "base_url": args.base_url,
              "settings_snapshot": args.settings, "categories": cat_summary, "records": records}
    _atomic_write_text(os.path.join(args.out_dir, "results.json"), json.dumps(result, ensure_ascii=False, indent=1))
    lines = [f"# model-bench-short results — {args.label}", "",
             f"Model: `{args.model}`  Endpoint: `{args.base_url}`", "",
             "Settings snapshot (verbatim):", "", "```", args.settings or "(not recorded)", "```", "",
             "| category | score | TTFT median (s) | decode median (tok/s) |",
             "|---|---|---|---|"]
    for c, s in cat_summary.items():
        lines.append(f"| {c} | {s['score']} | {s['ttft_median_s']} | {s['decode_median_tok_s']} |")
    lines += ["", "jp_chat outputs are NOT auto-scored — see results.json records for pen's eyeball review.", ""]
    _atomic_write_text(os.path.join(args.out_dir, "summary.md"), "\n".join(lines))
    print(json.dumps(cat_summary, ensure_ascii=False, indent=1))
    print("wrote", args.out_dir + "/results.json", "and summary.md")

if __name__ == "__main__":
    main()
