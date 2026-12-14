"""Statistics of the game-score harness (stdlib only). Score of a game for side A: win 1, draw 0.5, loss 0 (an invalid answer = loss for that side; both invalid = draw: decided by the engine's end record).
wilson(): Wilson score interval for a proportion of n games with `successes` = wins + 0.5 draws (slightly conservative with draws: says to report W/D/L beside it).
map_bootstrap(): resamples MAPS (clusters: the two seat orders of a map are one cluster) with replacement; CI = percentile interval of the mean score. paired_bootstrap(): two runs on the same maps, CI of the mean difference."""
from __future__ import annotations
import math, random

def wilson(successes, n, z=1.96):
    if n <= 0: return (None, None)
    p = successes / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))

def score_of(winner, side):
    """winner: None (draw) | 0 | 1 (seat index of the winner); side = seat of A."""
    return 0.5 if winner is None else 1.0 if winner == side else 0.0

def wdl(scores): return {"win": sum(s == 1.0 for s in scores), "draw": sum(s == 0.5 for s in scores), "loss": sum(s == 0.0 for s in scores)}

def summarize(scores, z=1.96):
    n = len(scores); c = wdl(scores)
    if not n: return {"n": 0, **c, "score": None, "win_rate": None, "wilson95": [None, None]}
    k = sum(scores)
    return {"n": n, **c, "score": round(k / n, 4), "win_rate": round(c["win"] / n, 4), "wilson95": [round(x, 4) for x in wilson(k, n, z)]}

def by_map(rows):
    """rows with 'map' and 'score' -> {map: mean score over its games}."""
    acc = {}
    for r in rows: acc.setdefault(r["map"], []).append(r["score"])
    return {m: sum(v) / len(v) for m, v in acc.items()}

def _pct(xs, q):
    xs = sorted(xs); i = q * (len(xs) - 1); lo = int(math.floor(i)); hi = min(lo + 1, len(xs) - 1); return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

def map_bootstrap(rows, reps=10000, seed=1, alpha=0.05):
    m = by_map(rows); keys = sorted(m); n = len(keys)
    if n == 0: return {"maps": 0, "mean": None, "ci95": [None, None]}
    rng = random.Random(seed); vals = [m[k] for k in keys]
    means = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps)]
    return {"maps": n, "mean": round(sum(vals) / n, 4), "ci95": [round(_pct(means, alpha / 2), 4), round(_pct(means, 1 - alpha / 2), 4)], "reps": reps, "seed": seed}

def paired_bootstrap(rows_a, rows_b, reps=10000, seed=1, alpha=0.05):
    """Mean score difference (A minus B) over the maps both runs played, resampling maps. rows: dicts with 'map' and 'score'."""
    ma, mb = by_map(rows_a), by_map(rows_b); keys = sorted(set(ma) & set(mb)); n = len(keys)
    if n == 0: return {"maps": 0, "diff": None, "ci95": [None, None]}
    d = [ma[k] - mb[k] for k in keys]; rng = random.Random(seed)
    means = [sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps)]
    lo, hi = _pct(means, alpha / 2), _pct(means, 1 - alpha / 2)
    return {"maps": n, "diff": round(sum(d) / n, 4), "ci95": [round(lo, 4), round(hi, 4)], "excludes_zero": lo > 0 or hi < 0, "reps": reps, "seed": seed}

def aggregate(rows, reps=10000, seed=1):
    """rows: per-game dicts with map, kind (T1..T8), seat (A's seat), score, end_kind, a_invalid, b_invalid, a_tokens_out, b_tokens_out, rounds."""
    sc = [r["score"] for r in rows]; out = {"games": len(rows), "overall": summarize(sc), "map_bootstrap": map_bootstrap(rows, reps, seed), "by_type": {}, "by_seat": {}, "end_kinds": {}}
    for k in sorted({r["kind"] for r in rows}): out["by_type"][k] = summarize([r["score"] for r in rows if r["kind"] == k])
    for s in (0, 1): out["by_seat"][f"A_as_seat_{s}"] = summarize([r["score"] for r in rows if r["seat"] == s])
    for r in rows: out["end_kinds"][r["end_kind"]] = out["end_kinds"].get(r["end_kind"], 0) + 1
    n = len(rows)
    if n:
        out["a_invalid_end_share"] = round(sum(bool(r.get("a_invalid")) for r in rows) / n, 4); out["b_invalid_end_share"] = round(sum(bool(r.get("b_invalid")) for r in rows) / n, 4)
        out["mean_rounds"] = round(sum(r["rounds"] for r in rows) / n, 2); out["draw_share"] = round(sum(r["score"] == 0.5 for r in rows) / n, 4)
    return out
