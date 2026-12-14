#!/usr/bin/env python3
"""Crater 1.5 teacher dataset: map/start generation with the START POSITION VALIDITY RULE, seed policy, manifest. CPU only, no model call.
  python3 -m crater15.dataset_maps build [--out DIR]     writes results/crater15_dataset/manifest.json (8 kinds x 10 games, fresh valid seeds)
  python3 -m crater15.dataset_maps check [--manifest F]  re-validates every game of a manifest and the seed policy
Design: results/crater15_dataset/DESIGN.md. Kind ids T1..T8 and the seed layout are fixed here (NUMBERING.md).

SEED LAYOUT. seed = BASE + 100000 * n + k  (n = kind number 1..7, k = draw counter inside that kind's block). BASE = TRAIN_BASE (50,000,000) for this
dataset, EVAL_BASE (90,000,000) is RESERVED for evaluation: nothing in this code ever draws from it. The kind of a game is forced from its seed
(kind_of_seed), so a seed fully determines map, kind, start positions, mines, crates and the wind of every round."""
from __future__ import annotations
import argparse, json, os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the crater dir (parent of crater15/), wherever the repo is checked out
from crater15 import par_sim as P
from crater import sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "results", "crater15_dataset")
KIND_IDS = {"T1": "hills", "T2": "valley", "T3": "ridge", "T4": "islands", "T5": "steps", "T6": "canyon", "T7": "cells", "T8": "pillars"}   # stable, NUMBERING.md
KIND_N = {k: i + 1 for i, k in enumerate(KIND_IDS)}
TRAIN_BASE, EVAL_BASE, BLOCK = 50_000_000, 90_000_000, 100_000
GAMES_PER_KIND = 10
N_KINDS = len(KIND_IDS)   # 8 with T8 pillars)
CAP = 25
# ---- start position validity rule (DESIGN.md) ----
MIN_DIST = 16          # columns between the two worms: > 2 x blast radius (6) + margin, so one blast never hits both worms, and > one walk (12)
MIN_MINE_DIST = 8      # columns from each worm to every mine: mine trip 1 + mine blast radius 5 + knock margin 2
SOLID_R = 2            # ground height > 0 on x-2..x+2 (no water, no hole right next to a worm)
EDGE = 6               # worms at least this far from the map edge (shoves and jumps)


def seed_for(n, k, base=TRAIN_BASE):
    assert 1 <= n <= N_KINDS and 0 <= k < BLOCK
    return base + BLOCK * n + k


def kind_of_seed(seed):
    """-> (kind id 'T1'.., kind name) for a seed laid out as above, else None."""
    for base in (TRAIN_BASE, EVAL_BASE):
        n, k = divmod(seed - base, BLOCK)
        if 1 <= n <= N_KINDS and 0 <= k < BLOCK: return f"T{n}", KIND_IDS[f"T{n}"]
    return None


def split_of_seed(seed):
    if TRAIN_BASE + BLOCK <= seed < TRAIN_BASE + (N_KINDS + 1) * BLOCK: return "train"
    if EVAL_BASE + BLOCK <= seed < EVAL_BASE + (N_KINDS + 1) * BLOCK: return "eval"
    return None


def make_state(seed, kind=None, cap=CAP, hp=P.HP):
    """Fresh 1v1 state on the default generator with the kind forced (par_sim.new_game rules: barrels removed, hp as given)."""
    kind = kind or kind_of_seed(seed)[1]
    with P.rules():
        if kind == "pillars":                                  # T8, opt-in kind (crater/pillars.py); sim.new_match is untouched
            from crater import pillars; s = pillars.gen_state(seed, max_turns=2 * cap)
        else: s = sim.new_match(seed, max_turns=2 * cap, worms_per_team=1, kind=kind)
    s.barrels = []
    for w in s.worms: w.hp = hp
    return s


_orig_new_game = P.new_game


def forced_new_game(seed, cap=P.CAP_ROUNDS, hp=P.HP):
    """Drop-in for par_sim.new_game: dataset seeds get their kind from the seed; any other seed is untouched (default generator)."""
    ks = kind_of_seed(seed)
    return make_state(seed, ks[1], cap, hp) if ks else _orig_new_game(seed, cap, hp)


# ---- validity checks ----
def _probe(s, wi, centers):
    """Apply bazooka-sized blasts centred on the ground at columns `centers` (and at the worm itself if 0) to a copy; worm wi must survive and not drown."""
    c = s.copy(); ev = P._ev(); h = c.heights
    with P.rules():
        P.blast_waves(c, [(x + 0.5, h[x] + 1.0, "bazooka", 0) for x in centers], ev)
    w = c.worms[wi]
    return w.alive and w.hp > 0 and not ev["drowned"], (w.hp if w.alive else 0)


def check_start(s):
    """Return the list of FAILED checks (empty = valid). Names: water, edge, min_dist, mine_near, instant_death."""
    bad = []; h = s.heights; xs = [w.x for w in s.worms]
    if len(xs) != 2: return ["two_worms"]
    for x in xs:
        if any(not (0 <= c < sim.W) or h[c] <= 0 for c in range(x - SOLID_R, x + SOLID_R + 1)): bad.append("water"); break
    if any(x < EDGE or x >= sim.W - EDGE for x in xs): bad.append("edge")
    if abs(xs[0] - xs[1]) < MIN_DIST: bad.append("min_dist")
    if any(abs(x - m) < MIN_MINE_DIST for x in xs for m in s.mines): bad.append("mine_near")
    # instant death by the ENGINE: two simultaneous bazooka blasts (the worst a first round can bring: both players shoot the same worm) at the worm, and shifted
    # 2 columns to each side (max knock-back toward water or off a cliff), including the mine chain and the fall; the worm must live and not drown.
    if "water" not in bad and "edge" not in bad:
        for wi, x in enumerate(xs):
            for centers in ([x, x], [x - 2, x - 2], [x + 2, x + 2]):
                ok, _ = _probe(s, wi, [min(max(c, 0), sim.W - 1) for c in centers])
                if not ok: bad.append("instant_death"); break
            if "instant_death" in bad: break
    return bad


def describe(seed):
    ks = kind_of_seed(seed); s = make_state(seed, ks[1]); bad = check_start(s)
    return s, bad


def terrain_hash(s): return hashlib.sha1(json.dumps(s.heights).encode()).hexdigest()[:12]


def game_record(seed, gi, s):
    kid, kname = kind_of_seed(seed)
    return {"id": f"{kid}-g{gi:02d}", "kind_id": kid, "kind": kname, "game": gi, "map_seed": seed,
            "start": {w.id: w.x for w in s.worms}, "ground": {w.id: s.heights[w.x] for w in s.worms}, "wind_round1": P.wind_of(seed, 0),
            "mines": list(s.mines), "crates": list(s.crates), "terrain_hash": terrain_hash(s), "heights": list(s.heights),
            "checks_passed": ["solid_ground", "not_in_water", "edge", f"min_dist>={MIN_DIST}", f"mine_dist>={MIN_MINE_DIST}", "no_instant_death"], "split": "train", "status": "active"}


def draw_valid(n, start_k, stats, used_hashes):
    """Next valid seed of kind n at or after draw counter start_k. Failed seeds are counted in stats[kind id]. -> (record_seed, k, state)."""
    kid = f"T{n}"; k = start_k
    while True:
        seed = seed_for(n, k); s, bad = describe(seed); k += 1
        st = stats.setdefault(kid, {"drawn": 0, "failed": 0, "by_reason": {}, "failed_seeds": []}); st["drawn"] += 1
        if not bad and terrain_hash(s) not in used_hashes: return seed, k, s
        st["failed"] += 1; st["failed_seeds"].append(seed)
        for b in (bad or ["duplicate_terrain"]): st["by_reason"][b] = st["by_reason"].get(b, 0) + 1


def check_seed_policy(train_seeds, eval_seeds=(), known_eval=()):
    """Raise ValueError if a training seed is outside the train range, an eval seed outside the eval range, or any seed is shared between the two sets / with known eval seeds."""
    train, ev, kn = set(train_seeds), set(eval_seeds), set(known_eval)
    for s in train:
        if split_of_seed(s) != "train": raise ValueError(f"training seed {s} is outside the train range {TRAIN_BASE + BLOCK}..{TRAIN_BASE + (N_KINDS + 1) * BLOCK - 1}")
    for s in ev:
        if split_of_seed(s) != "eval": raise ValueError(f"eval seed {s} is outside the eval range {EVAL_BASE + BLOCK}..{EVAL_BASE + (N_KINDS + 1) * BLOCK - 1}")
    both = train & (ev | kn)
    if both: raise ValueError(f"seed overlap between training and evaluation: {sorted(both)[:10]}")
    return True


def known_eval_seeds():
    """Seeds of the existing Crater 1 evaluation sets (map_gallery.json) so the dataset can never touch them."""
    p = os.path.join(os.path.dirname(HERE), "results", "micro", "map_gallery.json")
    if not os.path.exists(p): return []
    g = json.load(open(p)); return sorted({g["pos"][i]["seed"] for s in g["sets"] if s.get("split") == "eval" for i in s["ids"]})


def policy_block(): return {"train_range": [TRAIN_BASE + BLOCK, TRAIN_BASE + (N_KINDS + 1) * BLOCK - 1], "eval_range": [EVAL_BASE + BLOCK, EVAL_BASE + (N_KINDS + 1) * BLOCK - 1],
                            "layout": "seed = base + 100000*n + k (n = kind 1..8)", "rule": "training and evaluation seeds never share a seed; eval range is reserved and never drawn here; existing Crater 1 eval-set seeds are checked too"}


def validate_manifest(m):
    seeds = [g["map_seed"] for g in m["games"] if g.get("status") != "struck"]
    check_seed_policy(seeds, known_eval=known_eval_seeds() + list(m.get("eval_seeds", [])))
    if len(set(seeds)) != len(seeds): raise ValueError("duplicate seed in manifest")
    hs = [g["terrain_hash"] for g in m["games"] if g.get("status") != "struck"]
    if len(set(hs)) != len(hs): raise ValueError("a map is repeated (same terrain)")
    for g in m["games"]:
        if g.get("status") == "struck": continue
        s, bad = describe(g["map_seed"])
        if bad: raise ValueError(f"{g['id']} seed {g['map_seed']} fails: {bad}")
        if [w.x for w in s.worms] != list(g["start"].values()) or P.wind_of(g["map_seed"], 0) != g["wind_round1"] or terrain_hash(s) != g["terrain_hash"]: raise ValueError(f"{g['id']} manifest does not match the regenerated map")
    return True


def build_manifest(per_kind=GAMES_PER_KIND):
    stats, games, next_k = {}, [], {}
    for n in range(1, N_KINDS + 1):
        k = 0; used = set()
        for gi in range(1, per_kind + 1):
            seed, k, s = draw_valid(n, k, stats, used); used.add(terrain_hash(s)); games.append(game_record(seed, gi, s))
        next_k[f"T{n}"] = k
        stats[f"T{n}"].update(accepted=per_kind)
    m = {"schema": 1, "dataset": "crater15-teacher-v1", "teacher": "mistral-small-2603, reasoning none", "prompt": "templates/P1.txt (locked)", "round_cap": CAP,
         "validity": {"min_dist": MIN_DIST, "min_mine_dist": MIN_MINE_DIST, "solid_radius": SOLID_R, "edge": EDGE, "instant_death_probe": "2 bazooka blasts at the worm / at x-2 / at x+2 (engine blast_waves incl. mines, falls, drowning)"},
         "seed_policy": policy_block(), "kinds": KIND_IDS, "next_k": next_k, "failures": stats, "games": games, "retired": []}
    validate_manifest(m); return m


def extend_manifest(m, per_kind=30):
    """Additive: keep every existing game record untouched, draw fresh valid seeds from each kind's next_k until the kind has `per_kind` active games. Failures keep counting."""
    for n in range(1, N_KINDS + 1):
        kid = f"T{n}"; used = {g["terrain_hash"] for g in m["games"] if g["kind_id"] == kid and g.get("status") != "struck"}
        have = max([g["game"] for g in m["games"] if g["kind_id"] == kid] or [0]); k = m["next_k"][kid]
        while sum(g["kind_id"] == kid and g.get("status") != "struck" for g in m["games"]) < per_kind:
            seed, k, s = draw_valid(n, k, m["failures"], used); used.add(terrain_hash(s)); have += 1
            m["games"].append(game_record(seed, have, s)); m["failures"][kid]["accepted"] = m["failures"][kid].get("accepted", 0) + 1
        m["next_k"][kid] = k
    validate_manifest(m); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("build", "check", "extend")); ap.add_argument("--per-kind", type=int, default=30); ap.add_argument("--out", default=OUT_DIR); ap.add_argument("--manifest")
    a = ap.parse_args(); mp = a.manifest or os.path.join(a.out, "manifest.json")
    if a.cmd == "build":
        if os.path.exists(mp): raise SystemExit(f"{mp} exists: refusing to overwrite (move it away on purpose)")
        os.makedirs(os.path.dirname(mp), exist_ok=True); m = build_manifest(); json.dump(m, open(mp, "w"), indent=1)
        print(mp, len(m["games"]), "games"); [print(k, {x: v[x] for x in ("drawn", "failed", "by_reason")}) for k, v in m["failures"].items()]
    elif a.cmd == "extend":
        m = extend_manifest(json.load(open(mp)), a.per_kind); json.dump(m, open(mp, "w"), indent=1); print(mp, len(m["games"]), "games")
    else:
        m = json.load(open(mp)); validate_manifest(m); print("manifest OK", len(m["games"]), "games")


if __name__ == "__main__": main()
