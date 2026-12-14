"""transfer-final runner + report. Reuses transfer_v3/run_transfer.request (one server, one burst), mathcheck/physcheck scoring, scorer.boot.
  python3 run_final.py run    --url URL --models M1 M2 [--parts A B] [--temp 0.6] [--out-prefix X]     -> results/<model>-final.json
  python3 run_final.py floors --url URL --models base-0.6b [--caps 2048 4096]                          -> results/<model>-floors-cap<N>.json/.md: per source read, truncation rate and token histogram PER CAP (REPORTS every source, never drops one); then fix ONE cap per size in results/caps.json
  python3 run_final.py report RESULT.json                                                               -> per-part / per-source / per-type scores with bootstrap 95% CIs
  python3 run_final.py compare A.json B.json                                                            -> paired change B-A per part/source/type; flags a Part A drop beyond noise (forgetting check)
Per-item score = mean over its k generations (k=8 for AMC23/AIME24, 1 otherwise: pass@1 / avg@8). Temperature 0.6, top-p 0.95 (SPIRAL), thinking off; max_tokens: --max-tokens (ONE cap per model size: 4096 for 4B; 0.6B decided from the floors run at 2048 vs 4096), default the item value 4096.
Part B is reported three ways: per source, MICRO (all items equal), MACRO (mean of the four source scores = the headline); compare shows the same."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "transfer_v3"))
import mathcheck, physcheck, scorer
OUT = os.path.join(HERE, "results")
CHANCE = {"MMLU-Pro": 0.10, "JEEBench-physics": None, "PHYSICS-en": None}                 # mcq chance level is per item (1 / options); reported as the MCQ rows' floor

def load(parts=("A", "B")):
    out = []
    for p in parts:
        f = os.path.join(HERE, f"items_{p}.jsonl")
        if not os.path.exists(f): raise SystemExit(f"{f} missing: run load_items.py {p} (local-only file)")
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out

def score_one(item, reply):
    if item["grader"].startswith("phys_"): return physcheck.score(item, reply)
    if item["grader"] == "numeric_tol": return scorer.score_item(item, reply)            # Part C generator items (the author): tolerance dict {rel, abs}
    return mathcheck.score(item, reply)

def type_of(i): return i.get("qtype") or ("mcq" if i["grader"] == "mcq_boxed" else "numeric")

def probe(url, model, items, temp=0.6, seed=20261206, max_tokens=None):
    if max_tokens: items = [{**i, "max_tokens": max_tokens} for i in items]               # ONE cap per model size, set from the CLI
    import zlib, run_transfer as rt
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    with ThreadPoolExecutor(min(len(items), 256)) as ex: outs = list(ex.map(lambda it: rt.request(url, model, it, temp, (seed + zlib.crc32(it["id"].encode())) % 2**31), items))
    wall = time.time() - t0; rows = []; tok = {"prompt_tokens": 0, "completion_tokens": 0, "generations": 0, "truncated": 0}
    for it, (replies, cut, pt, ct) in zip(items, outs):
        s = [score_one(it, r) for r in replies]
        row = {"id": it["id"], "part": it["part"], "source": it["source"], "type": type_of(it), "k": len(s), "scores": s, "pass": sum(s) / len(s), "truncated": sum(cut), "completion_tokens": ct, "gold": it["answer"]}
        if it["part"] == "B": row["reply_tails"] = [r[-400:] for r in replies]                 # kept for the false-accept audit (audit_b.py)
        rows.append(row)
        tok["prompt_tokens"] += pt; tok["completion_tokens"] += ct; tok["generations"] += len(replies); tok["truncated"] += sum(cut)
    return {"probe_version": "transfer-final", "model": model, "temp": temp, "seed": seed, "max_tokens": max_tokens or "item default (4096)", "wall_seconds": round(wall, 1), "tokens": tok, "rows": rows}

def groups(rows):
    g = {"ALL": rows}
    for p in ("A", "B"): g[f"part {p}"] = [r for r in rows if r["part"] == p]
    for s in dict.fromkeys(r["source"] for r in rows): g[f"source {s}"] = [r for r in rows if r["source"] == s]
    for p in ("A", "B"):
        for t in sorted({r["type"] for r in rows if r["part"] == p}): g[f"part {p} / {t}"] = [r for r in rows if r["part"] == p and r["type"] == t]
    return {k: v for k, v in g.items() if v}

def macro_boot(per_source, n=2000, seed=20261203):
    """MACRO average = mean of the per-source means (each source weighs the same). CI: bootstrap items within each source, average the source means."""
    import random
    rng = random.Random(seed); srcs = [v for v in per_source.values() if v]
    if not srcs: return None
    bs = sorted(sum(sum(rng.choice(v) for _ in v) / len(v) for v in srcs) / len(srcs) for _ in range(n))
    m = sum(sum(v) / len(v) for v in srcs) / len(srcs)
    return {"mean": round(m, 3), "lo": round(bs[int(0.025 * n)], 3), "hi": round(bs[int(0.975 * n)], 3), "items": sum(len(v) for v in srcs), "sources": len(srcs)}

def b_macro(rows, key="pass"):
    return macro_boot({s: [r[key] for r in rows if r["source"] == s] for s in dict.fromkeys(r["source"] for r in rows if r["part"] == "B")})

def report(res):
    out = {}
    for k, rows in groups(res["rows"]).items():
        b = scorer.boot([r["pass"] for r in rows]); b["truncation_rate"] = round(sum(r["truncated"] for r in rows) / max(1, sum(r["k"] for r in rows)), 3); out[k] = b
    if "part B" in out:                                                           # Part B three ways: per source (above), MICRO (= 'part B', all items equal), MACRO (headline)
        out["part B micro"] = out.pop("part B"); out["part B MACRO (headline)"] = b_macro([r for r in res["rows"] if r["part"] == "B"])
    return out

def compare(a, b):
    ra = {r["id"]: r for r in a["rows"]}; out = {}
    for k, rows in groups(b["rows"]).items():
        d = [r["pass"] - ra[r["id"]]["pass"] for r in rows if r["id"] in ra]
        if d: out[k] = scorer.boot(d)
    bd = [{"source": r["source"], "part": "B", "d": r["pass"] - ra[r["id"]]["pass"]} for r in b["rows"] if r["part"] == "B" and r["id"] in ra]
    if bd:
        out["part B micro"] = out.pop("part B", None) or scorer.boot([x["d"] for x in bd]); out["part B MACRO (headline)"] = b_macro(bd, "d")
    for k in ("part A",):                                                                   # forgetting check: a drop whose whole CI is below 0
        if k in out and out[k]["hi"] < 0: out[k]["flag"] = "FORGETTING: shared-benchmark drop beyond noise"
    return out

def token_hist(res, edges=(128, 256, 512, 1024, 2048, 4096)):
    per = [r["completion_tokens"] / r["k"] for r in res["rows"]]          # mean completion tokens per generation of each item
    h = {f"<= {e}": sum(1 for x in per if x <= e and (i == 0 or x > edges[i - 1])) for i, e in enumerate(edges)}; h[f"> {edges[-1]}"] = sum(1 for x in per if x > edges[-1])
    return {"items_by_mean_tokens_per_generation": h, "mean": round(sum(per) / len(per), 1)}

def floors_md(rep, model):
    lines = [f"# Floors / ceilings: {model}", "", "| group | mean | 95% CI | items | truncated | read |", "|---|---|---|---|---|---|"]
    for k, v in rep.items():
        read = "AT FLOOR (CI top < 0.05): not readable" if v["hi"] < 0.05 else "AT CEILING (CI bottom > 0.95): not readable" if v["lo"] > 0.95 else "readable range" 
        if v["truncation_rate"] > 0.2: read += "; >20% of replies hit the token cap"
        lines.append(f"| {k} | {v['mean']} | {v['lo']} to {v['hi']} | {v['items']} | {v['truncation_rate']} | {read} |")
    return "\n".join(lines) + "\n"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "floors", "report", "compare"]); ap.add_argument("files", nargs="*")
    ap.add_argument("--url"); ap.add_argument("--models", nargs="*", default=[]); ap.add_argument("--parts", nargs="*", default=["A", "B"]); ap.add_argument("--temp", type=float, default=0.6); ap.add_argument("--out-prefix", default=""); ap.add_argument("--max-tokens", type=int, default=None, help="ONE cap for this model size (run); floors: use --caps"); ap.add_argument("--caps", type=int, nargs="*", default=[2048, 4096], help="floors: caps to compare, e.g. 2048 4096")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.cmd in ("run", "floors"):
        items = load(a.parts)
        for m in a.models:
            for cap in (a.caps if a.cmd == "floors" else [a.max_tokens]):
                res = probe(a.url, m, items, a.temp, max_tokens=cap); res["report"] = report(res); res["token_hist"] = token_hist(res)
                name = f"{a.out_prefix}{m.replace('/', '_')}-{'floors-cap%d' % cap if a.cmd == 'floors' else 'final'}"
                json.dump(res, open(os.path.join(OUT, name + ".json"), "w")); print(name, res["wall_seconds"], "s wall,", res["tokens"], res["token_hist"])
                if a.cmd == "floors": open(os.path.join(OUT, name + ".md"), "w").write(floors_md(res["report"], f"{m} at max_tokens {cap}") + "\nToken use per item (mean per generation): " + json.dumps(res["token_hist"]) + "\nWall seconds: %s. Fix ONE cap per model size from these tables and record it in results/caps.json.\n" % res["wall_seconds"])
    elif a.cmd == "report":
        print(json.dumps(report(json.load(open(a.files[0]))), indent=1))
    else:
        print(json.dumps(compare(json.load(open(a.files[0])), json.load(open(a.files[1]))), indent=1))

if __name__ == "__main__":
    main()
