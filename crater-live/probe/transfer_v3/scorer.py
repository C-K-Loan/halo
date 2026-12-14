"""Code-only scorer for probe 'transfer-v3'. No model, no network.

    score_item(item, reply) -> float in [0,1]     T1/T2: last \\boxed{} number within tolerance; T3: mathcheck (boxed only); T4: the old graders, verbatim
    summarize(rows)         -> per-tier mean + bootstrap 95% CI over items, T1 by system (crater / si) and the PAIR difference
A row is {"id", "tier", "pair_id", "system", "scores": [per-sample 0/1], "pass": mean}. The unit of independence is the item
(T1: the pair for the pair statistics).  Probe version label: 'transfer-v3'; never table these with old N=100 rows."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import graders                                              # the existing probe's graders (T4 continuity)
import mathcheck                                            # T3: boxed-only extraction + robust math equivalence (SPIRAL-style)

VERSION = "transfer-v3"


def within(reply_value, answer, tol):
    if reply_value is None:
        return False
    return abs(reply_value - answer) <= max(tol["rel"] * abs(answer), tol["abs"])


def extract_number(reply):
    """The number in the last \\boxed{}; falls back to 'ANSWER:' lines (graders.extract_final). None if absent."""
    if not isinstance(reply, str):
        return None
    return graders.parse_number(graders.extract_final(reply))


def score_item(item, reply):
    if item["grader"] == "numeric_tol":
        return float(within(extract_number(reply), item["answer"], item["tolerance"]))
    if item["grader"] in ("math_equiv", "mcq_boxed"):
        return mathcheck.score(item, reply)
    r = graders.grade(item, reply)
    if isinstance(r, dict):
        return float(r["puzzle_correct"]) if "puzzle_correct" in r else float(bool(r["all"]))
    return float(bool(r))


def boot(vals, n=2000, seed=20261203):
    if not vals:
        return None
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return {"mean": round(m, 3), "lo": round(bs[int(0.025 * n)], 3), "hi": round(bs[int(0.975 * n)], 3), "items": len(vals)}


def summarize(rows):
    out = {"version": VERSION}
    for tier in ("T1", "T2", "T3", "T4"):
        v = [r["pass"] for r in rows if r["tier"] == tier]
        if v:
            out[tier] = boot(v)
    for sysname in ("crater", "si"):
        v = [r["pass"] for r in rows if r["tier"] == "T1" and r.get("system") == sysname]
        if v:
            out[f"T1-{sysname}"] = boot(v)
    pairs = {}
    for r in rows:
        if r["tier"] == "T1":
            pairs.setdefault(r["pair_id"], {})[r["system"]] = r["pass"]
    d = [p["crater"] - p["si"] for p in pairs.values() if "crater" in p and "si" in p]
    if d:
        out["T1-pair-diff(crater-si)"] = boot(d)                 # unit = the pair
    return out


def paired_change(rows_a, rows_b):
    """Per-tier mean change b - a over the items present in both, bootstrap CI over items."""
    a = {r["id"]: r for r in rows_a}
    out = {}
    for tier in ("T1", "T2", "T3", "T4"):
        d = [r["pass"] - a[r["id"]]["pass"] for r in rows_b if r["tier"] == tier and r["id"] in a]
        if d:
            out[tier] = boot(d)
    return out
