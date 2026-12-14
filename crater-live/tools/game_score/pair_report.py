#!/usr/bin/env python3
"""One report line per model pair difference, paired interval, and the measured noise band next to it.
CPU only, stdlib. Units: transfer = item id -> pass rate (graded.json rows[].pass); games = map id -> mean score (games.jsonl rows map/score).
  python3 tools/game_score/pair_report.py noise --kind transfer|games --run1 DIR --run2 DIR [--out FILE]   # same model, two sampling seeds
  python3 tools/game_score/pair_report.py line  --kind transfer|games --name-a A --name-b B --a DIR --b DIR [--noise FILE | --noise-run1 DIR --noise-run2 DIR]
Noise band = difference of the two same-model runs (run1 - run2) and the SD: sd_two_runs = |diff|/sqrt(2) (sample SD of the two totals), sd_unit = SD of the per-unit differences.
 --a / --b may list SEVERAL run dirs separated by commas (transfer, two sampling seeds per model): the line is then the difference of the MEANS of the runs (paired interval over items), and the noise band is measured from each model\'s own two runs (--noise-run1 / --noise-run2). Games lines always print 'noise band: not measured (transfer only)'. Not measured yet (no file / dirs missing): the line prints 'noise band: not measured'. Base: results/noise_band/transfer_base_run2/ (graded.json) against the E0 transfer graded.json."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as ST

def transfer_units(d):
    g = json.load(open(os.path.join(d, "graded.json") if os.path.isdir(d) else d))
    return {r["id"]: float(r["pass"]) for r in g["rows"]}

def games_units(d):
    f = os.path.join(d, "games.jsonl") if os.path.isdir(d) else d
    return ST.by_map([json.loads(l) for l in open(f) if l.strip()])

def load_units(kind, d):
    """d = one run dir/file, or SEVERAL joined by commas transfer is run twice per model, the report uses the MEAN of the runs per unit over the units all runs share)."""
    f = {"transfer": transfer_units, "games": games_units}[kind]; parts = [x for x in str(d).split(",") if x]
    if len(parts) == 1: return f(parts[0])
    us = [f(x) for x in parts]; keys = set(us[0]).intersection(*us[1:])
    return {k: sum(u[k] for u in us) / len(us) for k in keys}

def n_runs(d): return len([x for x in str(d).split(",") if x])

def _rows(u): return [{"map": k, "score": v} for k, v in u.items()]

def paired(ua, ub, reps=10000, seed=1):
    """A minus B over the units both have, resampling units (maps for games, items for transfer)."""
    return ST.paired_bootstrap(_rows(ua), _rows(ub), reps, seed)

def noise_band(u1, u2):
    keys = sorted(set(u1) & set(u2)); n = len(keys)
    if n < 2: return None
    d = [u1[k] - u2[k] for k in keys]; m = sum(d) / n; diff = sum(u1[k] for k in keys) / n - sum(u2[k] for k in keys) / n
    sd_unit = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    return {"n": n, "diff": round(diff, 4), "sd_two_runs": round(abs(diff) / math.sqrt(2), 4), "sd_unit": round(sd_unit, 4)}

def noise_text(nb, kind="transfer"):
    if kind == "games": return "noise band: not measured (transfer only)"   # noise band scope = transfer data only
    if not nb: return "noise band: not measured"
    return f"noise band: seed-to-seed diff {nb['diff']:+.4f}, SD {nb['sd_two_runs']:.4f} (two runs; per-unit SD {nb['sd_unit']:.4f}, n={nb['n']})"

def pair_line(name_a, name_b, ua, ub, nb=None, reps=10000, kind="transfer"):
    r = paired(ua, ub, reps)
    if not r["maps"]: return f"{name_a} vs {name_b}: no common units | {noise_text(nb, kind)}"
    lo, hi = r["ci95"]; z = " (excludes 0)" if r["excludes_zero"] else ""
    return f"{name_a} vs {name_b}: diff {r['diff']:+.4f}, paired 95% CI [{lo:+.4f}, {hi:+.4f}]{z}, n={r['maps']} | {noise_text(nb, kind)}"

def try_noise(kind, run1, run2):
    try:
        if run1 and run2 and os.path.exists(run1) and os.path.exists(run2): return noise_band(load_units(kind, run1), load_units(kind, run2))
    except (OSError, KeyError, ValueError): pass
    return None

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    n = sp.add_parser("noise"); n.add_argument("--kind", required=True, choices=["transfer", "games"]); n.add_argument("--run1", required=True); n.add_argument("--run2", required=True); n.add_argument("--out")
    l = sp.add_parser("line"); l.add_argument("--kind", required=True, choices=["transfer", "games"]); l.add_argument("--name-a", required=True); l.add_argument("--name-b", required=True); l.add_argument("--a", required=True); l.add_argument("--b", required=True)
    l.add_argument("--noise"); l.add_argument("--noise-run1"); l.add_argument("--noise-run2"); l.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args(argv)
    if a.cmd == "noise":
        nb = try_noise(a.kind, a.run1, a.run2)
        if nb is None: print("noise band: not measured"); return 1
        if a.out: json.dump(nb, open(a.out, "w"), indent=1)
        print(noise_text(nb)); return 0
    nb = json.load(open(a.noise)) if a.noise and os.path.exists(a.noise) else try_noise(a.kind, a.noise_run1, a.noise_run2)
    line = pair_line(a.name_a, a.name_b, load_units(a.kind, a.a), load_units(a.kind, a.b), nb, a.reps, a.kind)
    print(line + (f" | runs averaged: {a.name_a} {n_runs(a.a)}, {a.name_b} {n_runs(a.b)}" if n_runs(a.a) > 1 or n_runs(a.b) > 1 else "")); return 0

if __name__ == "__main__": sys.exit(main())
