#!/usr/bin/env python3
"""BUILD-TIME generator script (not part of the package): stored teacher games -> scenes -> crater_q rows -> train.jsonl / heldout.jsonl / manifest.json.
Training-range maps only; the evaluation guard (crater15/seed_guard.py, read only) is run on the scenes before generation and on the written files after.
Usage: nice python3 crater_q_build/build_dataset.py [--out DIR] [--train 6400] [--heldout 300] [--seed 1] [--limit-games N]   (CPU only; no model, no API)"""
import argparse, hashlib, json, os, sys, time
from collections import Counter
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crater_q                                                    # noqa: E402  (import-time engine check)
from crater_q import generate as G                                 # noqa: E402
from crater_q.data import counts                                   # noqa: E402
import scenes_src                                                  # noqa: E402
from crater15 import seed_guard, seed_ranges, seed_guard_unified as UG   # noqa: E402 ONE guard for the question set and the teacher export)


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write(rows, path):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "crater_q_dataset_v2"))
    ap.add_argument("--train", type=int, default=6400); ap.add_argument("--heldout", type=int, default=300)
    ap.add_argument("--actor-label", default="worm_id", choices=["worm_id", "player_letter"]); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--limit-games", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    scenes = scenes_src.load_scenes(limit=a.limit_games)
    seeds = {s["map_seed"] for s, _ in scenes}
    assert all(seed_ranges.in_range(s, seed_ranges.TRAIN_TEACHER) for s in seeds), "scene outside the TRAIN_TEACHER seed range"
    # eval-map leak check on EVERY scene (seeds, hashes, near-duplicates of eval maps); a map with any flagged scene is dropped as a whole (all its scenes, both modes)
    # the unified guard (struck list + map level on round 1 + scene level on every round) on the stored game records that feed the scenes
    flagged_by = {}
    for mode in ("simultaneous", "alternating"):
        for sd, fl in UG.flagged_seeds(UG.stored_games_by_seed(mode).values(), mode).items(): flagged_by.setdefault(sd, []).extend(fl)
    flagged = sorted(set(flagged_by) | {s["map_seed"] for s, _ in scenes if UG.is_struck(s["map_seed"])})
    dropped = {"maps": flagged, "scenes": sum(s["map_seed"] in set(flagged) for s, _ in scenes), "struck_list": sorted(UG.load_struck()), "guard": "crater15/seed_guard_unified.check_game"}
    scenes = [(s, g) for s, g in scenes if s["map_seed"] not in set(flagged)]
    seed_guard.assert_no_eval_leak([s for s, _ in scenes])
    seeds = {s["map_seed"] for s, _ in scenes}
    print("seed_guard: dropped near-duplicate-of-eval maps", dropped, flush=True)
    tr_seeds, ho_seeds = G.split_maps([(s["map_seed"], s["map_type"]) for s, _ in scenes], n_heldout=min(40, len(seeds) // 4 * 1), seed=a.seed)
    assert not set(tr_seeds) & set(ho_seeds)
    tr = [(s, g) for s, g in scenes if s["map_seed"] in set(tr_seeds)]; ho = [(s, g) for s, g in scenes if s["map_seed"] in set(ho_seeds)]
    print(f"scenes {len(scenes)} maps {len(seeds)} train maps/scenes {len(tr_seeds)}/{len(tr)} heldout {len(ho_seeds)}/{len(ho)}", flush=True)
    out = {}
    for name, sc, n, gseed in (("train", tr, a.train, a.seed * 1000 + 1), ("heldout", ho, a.heldout, a.seed * 1000 + 2)):
        t1 = time.time()
        rows, stats = G.generate(sc, n, gseed, split=name, actor_label=a.actor_label)
        p = os.path.join(a.out, f"{name}.jsonl"); write(rows, p)
        seed_guard.assert_no_eval_leak(p)
        r1 = sum(r["round"] == 0 for r in rows) / max(1, len(rows))
        out[name] = {"file": f"{name}.jsonl", "sha256": sha(p), "n": len(rows), "generator_seed": gseed, "seconds": round(time.time() - t1, 1), "round1_share": round(r1, 3),
                     "map_seeds": len({r["map_seed"] for r in rows}), "counts": counts(rows), "stats": stats}
        print(name, len(rows), out[name]["counts"]["by_family"], f"{time.time() - t1:.0f}s", flush=True)
    gold = json.load(open(os.path.join(ROOT, "crater_q", "golden.json")))
    man = {"schema": "crater_q dataset v2 (five families: shot_landing, damage, move_outcome, hit_column, reach_column)", "generator_seed": a.seed, "engine_files_sha256": gold["files"], "families": list(G.family_counts(a.train)),
           "shares": "v2: 35/24/19/13/9 (shot_landing/damage/move_outcome/hit_column/reach_column; goal-seeking 22 percent); v1 was 38.6/26.3/21.1/14.0 over four families, so the questions of the other families differ from v1", "train_maps": len(tr_seeds), "heldout_maps": len(ho_seeds), "heldout_map_seeds": ho_seeds, "actor_label": a.actor_label, "seed_guard_dropped": dropped, "struck_maps_sha256": sha(UG.STRUCK_PATH), "files": out, "total_seconds": round(time.time() - t0, 1)}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, sort_keys=True)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__": main()
