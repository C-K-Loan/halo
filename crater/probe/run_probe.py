"""Run the frozen reasoning-transfer probe set against an OpenAI-compatible server (SGLang/vLLM).

    python probe/run_probe.py --name qwen4b-base --model Qwen/Qwen3.5-4B --k 8
    python probe/run_probe.py --name qwen4b-sft  --model Qwen/Qwen3.5-4B:sft-lora ...   # LoRA name as the server exposes it

Per item: k samples at temperature > 0, pass rate = mean of graded passes.
Per ring and overall: mean over items, bootstrap 95% CI over items (the unit of independence).
Resumable: finished items are skipped. Output: probe/results/<name>.json
    python probe/run_probe.py --compare a b c     # table of ring means with CIs, paired delta vs the first
"""
import argparse, json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import graders

OUT = os.path.join(HERE, "results")
SEED = 20261202


def load_items():
    items = []
    for fn in ("probe_near.jsonl", "probe_mid_far.jsonl"):
        with open(os.path.join(HERE, fn)) as f:
            items += [json.loads(l) for l in f if l.strip()]
    return items


def passed(item, reply):
    """Score in [0,1] for one sample."""
    g = item["grader"]
    if g == "crater_shot":
        from crater.protocol import parse_action
        from crater.shots import score
        from crater.sim import State
        pos = {"state": item["state"], "best": item["best"], "oracle": item["oracle"], "id": item["id"]}
        row = score(pos, parse_action(State.from_dict(item["state"]), reply))
        return float(row["share"] >= 0.5)
    if g == "numeric" and item["ring"] == "near":
        return float(graders.grade_numeric(reply, item["answer"], rel_tol=item.get("tol_rel", 0.02)))
    r = graders.grade(item, reply)
    if isinstance(r, dict):
        return float(r["puzzle_correct"]) if "puzzle_correct" in r else float(bool(r["all"]))
    return float(bool(r))


def prompt_for(item):
    if item["grader"] == "crater_shot":
        from crater.protocol import RULES, observe
        from crater.sim import State
        return RULES, observe(State.from_dict(item["state"])) + ("\n" + item["prompt_extra"] if item.get("prompt_extra") else "")
    return None, item["prompt"]


def sample(url, model, system, user, k, max_tokens, temp):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    body = {"model": model, "messages": msgs, "n": k, "temperature": temp, "top_p": 0.95, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return [c["message"]["content"] or "" for c in json.load(r)["choices"]]


def boot(vals, n=2000, seed=SEED):
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n)]


def summarize(rows):
    out = {}
    for ring in ["near", "MID", "FAR", "GUARD", "ALL"]:
        v = [r["pass"] for r in rows if ring == "ALL" or r["ring"] == ring]
        if v:
            m, lo, hi = boot(v)
            out[ring] = {"mean": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "items": len(v)}
    return out


def run(a):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, a.name + ".json")
    done = {}
    if os.path.exists(path):
        done = {r["id"]: r for r in json.load(open(path))["rows"]}
    items = [i for i in load_items() if i["id"] not in done]

    def one(item):
        system, user = prompt_for(item)
        replies = sample(a.url, a.model, system, user, a.k, a.max_tokens, a.temp)
        scores = [passed(item, r) for r in replies]
        return {"id": item["id"], "ring": item["ring"], "source": item["source"], "k": a.k,
                "pass": sum(scores) / len(scores), "scores": scores, "sample": replies[0][:400]}

    with ThreadPoolExecutor(a.workers) as ex:
        for n, row in enumerate(ex.map(one, items), 1):
            done[row["id"]] = row
            if n % 10 == 0 or n == len(items):
                json.dump({"name": a.name, "model": a.model, "k": a.k, "temp": a.temp,
                           "rows": list(done.values()), "summary": summarize(list(done.values()))}, open(path, "w"))
                print(n, "/", len(items), flush=True)
    rows = list(done.values())
    json.dump({"name": a.name, "model": a.model, "k": a.k, "temp": a.temp, "rows": rows, "summary": summarize(rows)},
              open(path, "w"))
    print(json.dumps(summarize(rows)))


def compare(names):
    res = {n: {r["id"]: r["pass"] for r in json.load(open(os.path.join(OUT, n + ".json")))["rows"]} for n in names}
    base = res[names[0]]
    ring = {r["id"]: r["ring"] for r in json.load(open(os.path.join(OUT, names[0] + ".json")))["rows"]}
    print("ring".ljust(8) + "".join(n[:22].ljust(30) for n in names))
    for rg in ["near", "MID", "FAR", "GUARD", "ALL"]:
        ids = [i for i in base if rg == "ALL" or ring[i] == rg]
        line = rg.ljust(8)
        for n in names:
            m, lo, hi = boot([res[n][i] for i in ids if i in res[n]])
            cell = f"{m:.3f} [{lo:.3f},{hi:.3f}]"
            if n != names[0]:
                d, dlo, dhi = boot([res[n][i] - base[i] for i in ids if i in res[n]])
                cell += f" d{d:+.3f}{'*' if dlo > 0 or dhi < 0 else ''}"
            line += cell.ljust(30)
        print(line)
    print("* = paired-delta CI excludes 0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compare", nargs="+")
    a = ap.parse_args()
    compare(a.compare) if a.compare else run(a)
