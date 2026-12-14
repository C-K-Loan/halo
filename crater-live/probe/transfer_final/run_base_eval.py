"""Frozen transfer benchmark for the BASE model, raw-completion mode. Stdlib client (+ reasoning-gym==0.1.25 only to GRADE the Reasoning Gym items). Talks to any vLLM
OpenAI-compatible server (/v1/completions); endpoint-agnostic (gpuhost, rented GPU, SSH tunnel). NOTHING here starts a server.

  run     --url http://HOST:8000 --model NAME --out DIR [--set 1275|750] [--temperature 0.6] [--concurrency 64] [--limit N] [--max-tokens N]
          prompt = crater15.base_wrapper.build_prompt_text(item prompt) = prompt + "\\n\\nReply:\\n" (one BOS is added by the server tokenizer, NO stop strings; the model ends its reply with EOS,
          finish_reason "stop"; "length" = cut at the cap). Raw replies go to DIR/raw_replies.jsonl (append, fsync) BEFORE any parsing. Resume = rerun the same command (done item ids are skipped).
          SIGTERM or a file DIR/STOP: no new requests, in-flight ones are abandoned (redone on resume), exit 0.
  grade   --out DIR [--set ...]      reads raw_replies.jsonl, scores, writes graded.json
  report  --out DIR [--set ...]      graded.json -> report.json + report.md (per dataset, tier, pooled, subsets A+B ("built 750") and C reported separately)
Settings as run_final.py: top_p 0.95, per-item seed (20261206 + crc32(id)) % 2**31, n = item k (8 for AMC23/AIME24), cap = item max_tokens (4096) unless --max-tokens.
TEMPERATURE and TOP_P: parameters, defaults 0.6 / 0.95 = run_final.py = SPIRAL evaluation sampling overrides the 0.7 in the decisions log; shown to the author before the transfer run)."""
import argparse, json, os, re, signal, sys, threading, time, urllib.request, zlib, hashlib
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, os.path.join(HERE, "..", "transfer_v3"), os.path.join(HERE, ".."), CRATER, os.path.join(CRATER, "..", "crater", "probe")): sys.path.insert(0, p)   # graders.py lives in crater/probe
from crater15 import base_wrapper
from crater15 import chat_mode   # optional chat mode (off unless CHAT_SYSTEM_FILE is set)
import mathcheck, physcheck, graders, nearcheck, scorer, make_manifest
SEED = 20261206; TOP_P = 0.95; DEFAULT_TEMP = 0.6
TIER = make_manifest.TIER; TIER_ORDER = ["Maths", "General", "Physics", "Near transfer"]

def load_set(which):
    """-> items with .origin (A/B/C file) and .tier. '1275' = A minus the 25 GSM8K drops + B + C; '750' = A + B exactly as stored (the built subset)."""
    if which == "1275": items = make_manifest.final_items()
    elif which == "750": items = make_manifest.load("items_A.jsonl") + make_manifest.load("items_B.jsonl")
    else: raise SystemExit("--set must be 1275 or 750")
    for i in items: i["origin"] = i["part"]; i["tier"] = TIER[i["source"]]
    return items

def verify_files(strict=True):
    m = json.load(open(os.path.join(HERE, "manifest_1275.json")))
    for p, d in m["files"].items():
        got = hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()
        if got != d["sha256"]:
            msg = f"sha256 mismatch for {p}: item files differ from manifest_1275.json"
            if strict: raise SystemExit(msg)
            print("WARNING", msg)

def item_seed(item, seed=SEED): return (seed + zlib.crc32(item["id"].encode())) % 2**31

def post(url, body, api_key=None, timeout=3600):
    h = {"Content-Type": "application/json"}
    if api_key: h["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + ("/v1/chat/completions" if "messages" in body else "/v1/completions"), json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)

def request_item(a, item):
    body = {"model": a.model, "prompt": base_wrapper.build_prompt_text(item["prompt"]), "n": item["k"], "temperature": a.temperature, "top_p": a.top_p,
            "max_tokens": a.max_tokens or item["max_tokens"], "seed": item_seed(item, a.seed)}
    if chat_mode.enabled(): body.pop("prompt"); body["messages"] = chat_mode.messages(item["prompt"])
    last = None
    for attempt in range(4):
        try: return body, post(a.url, body, a.api_key)
        except Exception as e:
            last = e; time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"{item['id']}: {last}")

def read_raw(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                try: r = json.loads(l)
                except ValueError: continue          # a torn last line after a hard kill: that item is simply redone
                out[r["id"]] = r
    return out

def cmd_run(a):
    os.makedirs(a.out, exist_ok=True); verify_files(not a.no_verify)
    cfg = {"temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "max_tokens_override": a.max_tokens, "model": a.model, "wrapper_sep": base_wrapper.SEP}
    if chat_mode.enabled(): cfg["chat_mode"] = "/v1/chat/completions, vendor system prompt chunks, answer=content"   # key only when set (old run_config files still resume)
    cp = os.path.join(a.out, "run_config.json")
    if os.path.exists(cp):
        old = json.load(open(cp))
        diff = {k: (old.get(k), v) for k, v in cfg.items() if k != "model" and old.get(k) != v}
        if diff and not a.force_config: raise SystemExit(f"resume with different settings refused: {diff} (same out dir must keep ONE setting; use a new --out, or --force-config)")
    else: json.dump(cfg, open(cp, "w"), indent=1)
    items = load_set(a.set); items.sort(key=lambda i: (-i["k"], i["id"]))        # long k=8 items first so the tail is short
    if a.limit and a.limit < len(items):
        step = len(items) / a.limit; items = [items[int(j * step)] for j in range(a.limit)]
    rawp = os.path.join(a.out, "raw_replies.jsonl"); done = read_raw(rawp); todo = [i for i in items if i["id"] not in done]
    print(f"{len(items)} items in set, {len(items) - len(todo)} already done, {len(todo)} to run, expected generations this session {sum(i['k'] for i in todo)}", flush=True)
    stop = threading.Event(); signal.signal(signal.SIGTERM, lambda *_: stop.set()); signal.signal(signal.SIGINT, lambda *_: stop.set())
    stopfile = os.path.join(a.out, "STOP"); lock = threading.Lock(); f = open(rawp, "a"); stats = {"prompt_tokens": 0, "completion_tokens": 0, "generations": 0, "items": 0, "errors": 0}; t0 = time.time(); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    def work(item):
        ts = time.time(); body, d = request_item(a, item)
        rec = {"id": item["id"], "k": item["k"], "request": {kk: body[kk] for kk in ("model", "n", "temperature", "top_p", "max_tokens", "seed")}, "prompt": body["prompt"] if "prompt" in body else body["messages"][-1]["content"],
               "replies": [({"text": c["text"], "finish_reason": c.get("finish_reason")} if "text" in c else {"text": chat_mode.choice_text(c)[0], "reasoning": chat_mode.choice_text(c)[1], "finish_reason": c.get("finish_reason")}) for c in d["choices"]], "usage": d.get("usage") or {}, "seconds": round(time.time() - ts, 2), "t_end": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock:
            f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())               # raw BEFORE parsing
            u = rec["usage"]; stats["prompt_tokens"] += u.get("prompt_tokens", 0); stats["completion_tokens"] += u.get("completion_tokens", 0); stats["generations"] += len(rec["replies"]); stats["items"] += 1
    ex = ThreadPoolExecutor(a.concurrency); pending = set(); it = iter(todo); nxt = 0; stopped = None; last_print = 0
    try:
        while True:
            while len(pending) < a.concurrency and not stop.is_set() and not os.path.exists(stopfile):
                try: item = next(it)
                except StopIteration: break
                pending.add(ex.submit(work, item))
            if not pending: break
            if stop.is_set() or os.path.exists(stopfile): stopped = "SIGTERM" if stop.is_set() else "STOP file"; break
            d, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for fu in d:
                if fu.exception(): stats["errors"] += 1; print("ERROR", fu.exception(), file=sys.stderr, flush=True)
            if time.time() - last_print > 30: last_print = time.time(); print(f"[{time.strftime('%H:%M:%S')}] items {stats['items']}/{len(todo)} gens {stats['generations']} out_tok {stats['completion_tokens']} errors {stats['errors']}", flush=True)
    finally:
        if stopped: ex.shutdown(wait=False, cancel_futures=True)
        else: ex.shutdown(wait=True)
        with lock: f.flush(); os.fsync(f.fileno())
        wall = time.time() - t0
        with open(os.path.join(a.out, "sessions.jsonl"), "a") as sf: sf.write(json.dumps({"started": started, "wall_seconds": round(wall, 1), **stats, "stopped_by": stopped, "set": a.set, "concurrency": a.concurrency}) + "\n")
    print(f"session done: {stats} wall {wall:.0f}s stopped_by={stopped}", flush=True)
    if stopped: print("stopped; rerun the same command to resume"); os._exit(0)
    if stats["errors"]: print(f"{stats['errors']} items failed; rerun the same command to retry them"); sys.exit(2)
    if not a.no_grade: cmd_grade(a); cmd_report(a)

# ---- grading (after the raw replies are on disk) ----
def score_one(item, reply):
    g = item["grader"]
    if g.startswith("phys_"): return physcheck.score(item, reply)
    if g == "rg_score": return nearcheck.score(item, reply)
    return mathcheck.score(item, reply)

def parsable(item, reply):
    b = graders.last_boxed(reply) if isinstance(reply, str) else None
    if b is None or not b.strip(): return False
    g = item["grader"]
    if g == "mcq_boxed": return bool(re.match(r"^\W*\(?([A-Ja-j])\)?(?:\W|$)", mathcheck.norm(b)))
    if g == "phys_mcq": return physcheck.letters(b) is not None
    if g == "phys_numeric": return physcheck.to_number(b) is not None
    return True

def cmd_grade(a):
    items = {i["id"]: i for i in load_set(a.set)}; raw = read_raw(os.path.join(a.out, "raw_replies.jsonl")); rows = []
    if any(i["grader"] == "rg_score" and i["id"] in raw for i in items.values()):
        try: import reasoning_gym  # noqa
        except ImportError: raise SystemExit("raw replies are safe in raw_replies.jsonl; install reasoning-gym==0.1.25 in this venv and run `grade` to score the Reasoning Gym items")
    for iid, r in raw.items():
        it = items.get(iid)
        if not it: continue
        texts = [c["text"] for c in r["replies"]]; s = [score_one(it, t) for t in texts]
        rows.append({"id": iid, "origin": it["origin"], "source": it["source"], "tier": it["tier"], "k": len(s), "scores": s, "pass": sum(s) / len(s), "cut": sum(c["finish_reason"] == "length" for c in r["replies"]),
                     "unparsed": sum(not parsable(it, t) for t in texts), "completion_tokens": r["usage"].get("completion_tokens", 0), "prompt_tokens": r["usage"].get("prompt_tokens", 0), "gold": it["answer"] if it["grader"] != "rg_score" else None})
    json.dump({"set": a.set, "temperature": json.load(open(os.path.join(a.out, "run_config.json")))["temperature"], "rows": rows}, open(os.path.join(a.out, "graded.json"), "w")); print("graded", len(rows), "items")

def stat(rows):
    b = scorer.boot([r["pass"] for r in rows]); g = sum(r["k"] for r in rows)
    b.update({"generations": g, "cut_share": round(sum(r["cut"] for r in rows) / g, 3), "unparsed_share": round(sum(r["unparsed"] for r in rows) / g, 3), "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / g, 1)}); return b

def macro(rows, key):
    import random
    by = {}
    for r in rows: by.setdefault(r[key], []).append(r["pass"])
    rng = random.Random(20261203); srcs = list(by.values()); bs = sorted(sum(sum(rng.choice(v) for _ in v) / len(v) for v in srcs) / len(srcs) for _ in range(2000))
    return {"mean": round(sum(sum(v) / len(v) for v in srcs) / len(srcs), 3), "lo": round(bs[50], 3), "hi": round(bs[1949], 3), "datasets": len(srcs)}

def cmd_report(a):
    G = json.load(open(os.path.join(a.out, "graded.json"))); rows = G["rows"]; items = load_set(a.set); exp = {}
    for i in items: exp.setdefault(i["source"], [0, 0]); exp[i["source"]][0] += 1; exp[i["source"]][1] += i["k"]
    sess = [json.loads(l) for l in open(os.path.join(a.out, "sessions.jsonl"))] if os.path.exists(os.path.join(a.out, "sessions.jsonl")) else []
    wall = sum(s["wall_seconds"] for s in sess); ctok = sum(s["completion_tokens"] for s in sess)
    R = {"set": a.set, "temperature": G["temperature"], "complete": len(rows) == len(items), "items_done": len(rows), "items_expected": len(items), "generations_done": sum(r["k"] for r in rows), "generations_expected": sum(i["k"] for i in items),
         "wall_seconds_all_sessions": round(wall, 1), "completion_tokens_all_sessions": ctok, "tokens_per_second": round(ctok / wall, 1) if wall else None, "sessions": len(sess)}
    R["pooled_all"] = stat(rows) if rows else None
    R["per_dataset"] = {s: {**stat([r for r in rows if r["source"] == s]), "items_expected": exp[s][0]} for s in exp if any(r["source"] == s for r in rows)}
    R["per_tier"] = {t: {"pooled_items": stat([r for r in rows if r["tier"] == t]), "macro_over_datasets": macro([r for r in rows if r["tier"] == t], "source")} for t in TIER_ORDER if any(r["tier"] == t for r in rows)}
    R["subsets"] = {name: stat([r for r in rows if r["origin"] in o]) for name, o in (("built 750 (items_A + items_B as stored)", ("A", "B")), ("items_C (near transfer + MATH-500 top-up)", ("C",))) if any(r["origin"] in o for r in rows)}
    json.dump(R, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    L = [f"# Transfer report: set {a.set}, temperature {R['temperature']}", "", f"Complete: {R['complete']} ({R['items_done']}/{R['items_expected']} items, {R['generations_done']}/{R['generations_expected']} generations). Wall (sum of sessions) {R['wall_seconds_all_sessions']} s, {R['tokens_per_second']} completion tokens/s.", "",
         "| group | mean | 95% CI | items | generations | cut at cap | no parsable answer | mean tokens |", "|---|---|---|---|---|---|---|---|"]
    def line(n, v): return f"| {n} | {v['mean']} | {v['lo']} to {v['hi']} | {v['items']} | {v['generations']} | {v['cut_share']} | {v['unparsed_share']} | {v['mean_completion_tokens']} |"
    for t, v in R["per_tier"].items(): L.append(line(f"TIER {t} (pooled items)", v["pooled_items"])); L.append(f"| TIER {t} (macro over datasets) | {v['macro_over_datasets']['mean']} | {v['macro_over_datasets']['lo']} to {v['macro_over_datasets']['hi']} | | | | | |")
    for s, v in R["per_dataset"].items(): L.append(line(s, v))
    for n, v in R["subsets"].items(): L.append(line("SUBSET " + n, v))
    if R["pooled_all"]: L.append(line("ALL pooled items", R["pooled_all"]))
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "grade", "report"]); ap.add_argument("--url", default=os.environ.get("VLLM_URL", "http://localhost:8000")); ap.add_argument("--model", default="mistralai/Ministral-3-3B-Base-2512")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY")); ap.add_argument("--out", required=True); ap.add_argument("--set", default="1275", choices=["1275", "750"])
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMP, help="ONE parameter. Default 0.6 = run_final.py = SPIRAL evaluation sampling overrides the 0.7 in the decisions log; the author sees it before the run)"); ap.add_argument("--top-p", type=float, default=TOP_P, help="default 0.95 = SPIRAL evaluation sampling"); ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=64); ap.add_argument("--limit", type=int, default=0, help="smoke: evenly spaced subset of N items"); ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-verify", action="store_true"); ap.add_argument("--no-grade", action="store_true"); ap.add_argument("--force-config", action="store_true")
    a = ap.parse_args(); {"run": cmd_run, "grade": cmd_grade, "report": cmd_report}[a.cmd](a)
if __name__ == "__main__": main()
