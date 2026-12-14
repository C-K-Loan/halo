"""False-accept audit for Part B (free; do NOT run before the base-model floors run exists).
The leading-number rule can accept a right number with the wrong unit or the wrong quantity. Take 30 random Part B items marked correct on the floors run and list them for a hand / agent check.
  python3 audit_b.py sample results/<model>-floors-cap<N>.json     -> results/audit_B_sample.jsonl (id, gold, reply_tail) + results/audit_B_verdicts_TEMPLATE.json
  python3 audit_b.py score results/audit_B_verdicts.json            -> false-accept rate with Wilson 95% CI (verdict 'ok' vs 'wrong_unit' / 'wrong_quantity' / 'other')
Seed 20261206. A reply counts for an item if it was marked correct; the first correct generation's tail (last 400 chars) is shown. Auditors judge ONLY: is the boxed number the asked quantity in a compatible unit?"""
import json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - w) / d, 3), round((c + w) / d, 3)]
def sample(path, n=30):
    res = json.load(open(path)); rows = [r for r in res["rows"] if r["part"] == "B" and r["pass"] > 0]
    if len(rows) < n: print(f"only {len(rows)} correct Part B items (< {n}); listing all")
    pick = sorted(random.Random("20261206-audit").sample(rows, min(n, len(rows))), key=lambda r: r["id"]); os.makedirs(OUT, exist_ok=True); out = []
    for r in pick:
        j = next(i for i, s in enumerate(r["scores"]) if s > 0); out.append({"id": r["id"], "source": r["source"], "gold": r["gold"], "reply_tail": r["reply_tails"][j]})
    with open(os.path.join(OUT, "audit_B_sample.jsonl"), "w") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    json.dump({"model": res["model"], "verdicts": {o["id"]: {"verdict": "ok | wrong_unit | wrong_quantity | other", "note": ""} for o in out}}, open(os.path.join(OUT, "audit_B_verdicts_TEMPLATE.json"), "w"), indent=1)
    print(len(out), "items listed ->", os.path.join(OUT, "audit_B_sample.jsonl"))
def score(path):
    v = json.load(open(path))["verdicts"]; bad = [k for k, x in v.items() if x["verdict"] != "ok"]
    unknown = [k for k, x in v.items() if x["verdict"] not in ("ok", "wrong_unit", "wrong_quantity", "other")]
    if unknown: raise SystemExit(f"unfilled or invalid verdicts: {unknown[:5]}")
    print({"audited": len(v), "false_accepts": len(bad), "rate": round(len(bad) / len(v), 3), "wilson95": wilson(len(bad), len(v)), "ids": bad})
if __name__ == "__main__":
    {"sample": lambda: sample(sys.argv[2]), "score": lambda: score(sys.argv[2])}.get((sys.argv[1:] or [""])[0], lambda: sys.exit(__doc__))()
