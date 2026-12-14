#!/usr/bin/env python3
"""Build the fixed Crater 1.5 EVALUATION map set: 30 maps per type T1..T8 = 240, ids 'T1-e01'..'T8-e30', never used for teacher data / SFT / question positions / self-play.
CPU only, no model call, deterministic.   python3 -m crater15.eval_maps build [--out DIR] | check
Per type: draw k = 0,1,2.. from the EVAL range (seed = 90,000,000 + 100000*n + k, n = 1..8), keep a seed iff
  (1) the start validity rule holds (dataset_maps.check_start: ground +-2 cols, >=6 from edge, worms >=16 apart, mines >=8 from worms, no instant-death probe),
  (2) its terrain is unused in the eval set so far, (3) it is NOT a near-duplicate of any training map (seed_guard.near_dup, or equal full hash across types).
Rejections are recorded (failures; redraws = near-duplicates of training maps, with the nearest training id and distance). Output: results/crater15_eval/manifest.json (+ README.md written by hand)."""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the crater dir (parent of crater15/), wherever the repo is checked out
from crater15 import dataset_maps as D, seed_guard as G, seed_ranges as R, par_sim as P

OUT = os.path.join(G.ROOT, "results", "crater15_eval")
PER_KIND = 30


def record(seed, gi, s):
    kid, kname = D.kind_of_seed(seed); start = {w.id: w.x for w in s.worms}
    return {"id": f"{kid}-e{gi:02d}", "kind_id": kid, "kind": kname, "game": gi, "map_seed": seed, "start": start, "ground": {w.id: s.heights[w.x] for w in s.worms},
            "wind_round1": P.wind_of(seed, 0), "mines": list(s.mines), "crates": list(s.crates), "terrain_hash": D.terrain_hash(s),
            "map_hash": G.full_hash(s.heights, s.mines, s.crates, start), "split": "eval", "heights": list(s.heights)}


def build(train=None):
    train = train if train is not None else json.load(open(G.TRAIN_MANIFEST))
    tmaps = G._maps(train); thash = G.training_set_hashes(train); tseeds = {g["map_seed"] for g in tmaps}
    games, fails, redraws, next_k, closest = [], {}, [], {}, {}
    for n in range(1, R.N_KINDS + 1):
        kid = f"T{n}"; k = 0; st = fails.setdefault(kid, {"drawn": 0, "invalid_start": 0, "by_reason": {}, "dup_in_eval": 0, "near_dup_of_train": 0})
        same = [g for g in tmaps if g["kind_id"] == kid]; mine = []; cl_train = 9e9; cl_eval = 9e9
        while len(mine) < PER_KIND:
            seed = R.eval_seed(n, k); k += 1; st["drawn"] += 1
            assert seed not in tseeds
            s, bad = D.describe(seed)
            if bad:
                st["invalid_start"] += 1
                for b in bad: st["by_reason"][b] = st["by_reason"].get(b, 0) + 1
                continue
            rec = record(seed, len(mine) + 1, s)
            if rec["terrain_hash"] in {g["terrain_hash"] for g in mine} or rec["map_hash"] in thash: st["dup_in_eval"] += 1; continue
            cmp = [(G.near_dup(rec, t), t) for t in same]; best = min(cmp, key=lambda c: c[0][1]); nd = [c for c in cmp if c[0][0]]
            if nd:
                st["near_dup_of_train"] += 1; (m, t) = min(nd, key=lambda c: c[0][1])[0][1], min(nd, key=lambda c: c[0][1])[1]
                redraws.append({"kind_id": kid, "redrawn_seed": seed, "near_dup_of_train": t["id"], "train_seed": t["map_seed"], "mae": round(m, 3)}); continue
            cl_train = min(cl_train, best[0][1])
            for g in mine: cl_eval = min(cl_eval, G.mae(rec["heights"], g["heights"]))
            mine.append(rec)
        games += mine; next_k[kid] = k; closest[kid] = {"closest_eval_to_train_mae": round(cl_train, 3), "closest_eval_to_eval_mae": round(cl_eval, 3)}
    m = {"schema": 1, "dataset": "crater15-eval-v1", "ids": "T<n>-e<NN>, 30 per type", "seed_ranges": {k: list(v) for k, v in R.RANGES.items()},
         "layout": "seed = 90,000,000 + 100000*n + k (n = type 1..8, k = draw counter)",
         "validity": {"min_dist": D.MIN_DIST, "min_mine_dist": D.MIN_MINE_DIST, "solid_radius": D.SOLID_R, "edge": D.EDGE, "instant_death_probe": "as dataset_maps.check_start"},
         "near_duplicate_rule": {"same_type_and_mae_le": G.MAE_NEAR, "mae_alone_exempt_types": list(G.MAE_ALONE_EXEMPT), "or_same_starts_within_cols": G.START_TOL, "and_mae_le": G.MAE_NEAR_SAMESTART, "mae": "mean |h_a-h_b| over the 120 columns", "plus": "equal full hash across types"},
         "map_hash": "sha256 of json {heights, mines (sorted), crates (sorted), start} (seed_guard.full_hash)",
         "kinds": D.KIND_IDS, "next_k": next_k, "failures": fails, "redraws": redraws, "closest": closest, "games": games}
    return m


def validate(m):
    assert len(m["games"]) == PER_KIND * R.N_KINDS
    seeds = [g["map_seed"] for g in m["games"]]; assert len(set(seeds)) == len(seeds) and all(R.in_range(s, R.EVAL) for s in seeds)
    assert len({g["map_hash"] for g in m["games"]}) == len(seeds)
    for g in m["games"]:
        s, bad = D.describe(g["map_seed"]); assert not bad, (g["id"], bad)
        assert list(s.heights) == g["heights"] and G.full_hash(s.heights, s.mines, s.crates, {w.id: w.x for w in s.worms}) == g["map_hash"] and P.wind_of(g["map_seed"], 0) == g["wind_round1"]
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("build", "check")); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    mp = os.path.join(a.out, "manifest.json")
    if a.cmd == "build":
        m = build(); validate(m); os.makedirs(a.out, exist_ok=True)
        tmp = mp + ".tmp"; json.dump(m, open(tmp, "w"), indent=1, sort_keys=True); os.replace(tmp, mp)
        print(mp, len(m["games"]), "maps; redraws", len(m["redraws"])); [print(k, v) for k, v in m["failures"].items()]; print(m["closest"])
    else: validate(json.load(open(mp))); print("eval manifest OK")


if __name__ == "__main__": main()
