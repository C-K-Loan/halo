#!/usr/bin/env python3
""" capped N1 training file. From sft_n1.jsonl (dataset order = type, game number, ply, round) keep, per type, the first N WHOLE games
(no game is split) where N is chosen so the cumulative row count is closest to the target (273; tie -> fewer rows). Writes sft_n1_273.jsonl + sft_n1_273.manifest.json.
  python3 -m crater15.cap_n1 [--target 273]"""
import sys, os, json, hashlib, collections, argparse
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DIRS = {"sim": "results/crater15_dataset", "alt": "results/crater15_dataset_alt"}

def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()

def cap(mode, target=273):
    d = os.path.join(ROOT, DIRS[mode]); src = os.path.join(d, "sft_n1.jsonl"); dst = os.path.join(d, "sft_n1_273.jsonl")
    rows = [json.loads(l) for l in open(src) if l.strip()]
    games = collections.OrderedDict()                       # (type, game) -> rows, in file order
    for r in rows: games.setdefault((r["meta"]["kind_id"], r["meta"]["game"]), []).append(r)
    keep, per_type, ngames, full_type = [], {}, {}, collections.Counter()
    for r in rows: full_type[r["meta"]["kind_id"]] += 1
    for t in sorted({k[0] for k in games}):
        gl = [v for k, v in games.items() if k[0] == t]
        best, cum, bn = (abs(0 - target), 0), 0, 0
        for i, g in enumerate(gl, 1):
            cum += len(g)
            if (abs(cum - target), cum) < best: best, bn, bcum = (abs(cum - target), cum), i, cum
        sel = gl[:bn]; per_type[t] = sum(len(g) for g in sel); ngames[t] = bn
        for g in sel: keep.extend(g)
    with open(dst + ".tmp", "w") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(dst + ".tmp", dst)
    lo, hi = target * 0.95, target * 1.05
    man = {"mode": mode, "rule": f"per type: first N whole games in dataset order, N = cumulative rows closest to {target} (tie: fewer); no game split",
           "source": os.path.relpath(src, ROOT), "source_sha256": sha(src), "output": os.path.relpath(dst, ROOT), "output_sha256": sha(dst),
           "rows": len(keep), "per_type": per_type, "games_per_type": ngames, "full_per_type": dict(sorted(full_type.items())), "target_per_type": target,
           "within_5pct_all": all(lo <= v <= hi for v in per_type.values()), "tolerance": [lo, hi],
           "row_ids_sha256": hashlib.sha256("\n".join(r["meta"]["row_id"] for r in keep).encode()).hexdigest(),
           "sft_steps_3_passes_batch32": -(-len(keep) // 32) * 3}
    json.dump(man, open(dst.replace(".jsonl", ".manifest.json"), "w"), indent=1)
    return man

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--target", type=int, default=273); a = ap.parse_args()
    for m in ("sim", "alt"):
        x = cap(m, a.target); print(m, x["rows"], x["per_type"], "within5%:", x["within_5pct_all"], "steps", x["sft_steps_3_passes_batch32"], x["output_sha256"][:12])
