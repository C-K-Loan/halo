"""Writes results/maps.json for the dashboard appendix: map kinds, tags, archetypes, and bot/LLM share by tag.

    python -m crater.maps_report
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

from .oracle import best_action
from .shots import HERE, RESULTS, SHOTS_VERSION, SUITES, build
from .sim import MAP_KINDS, RULES_VERSION, State, W, new_match
from .tags import flags, marks, tags

OUT = os.path.join(HERE, "results", "maps.json")
KIND_LINE = {
    "hills": "Rolling hills: gentle slopes, few obstacles, the easy default.",
    "valley": "A bowl: both sides sit on the rims, shots arc down into the middle.",
    "ridge": "A central ridge splits the map; shots across it need a lob.",
    "islands": "Land with holes of water; a worm knocked into a gap drowns.",
    "steps": "Flat terraces at different heights; big height differences between worms.",
    "canyon": "High plateaus either side of a deep trench; pits and cliffs.",
    "cells": "A row of 7 boxes: 3-wide walls about twice the floor height every 17 columns, one worm per cell; lob over or blast through.",
    "pillars": "Opt-in (T8): 2 to 4 tall narrow pillars (5-8 wide, 26-46 high) between the worms on low rolling ground; lob over or blast through.",
}
TAG_DEF = {
    "los-clear": "A straight line from shooter to nearest enemy touches no ground.",
    "los-blocked": "Terrain sits above the straight line to the nearest enemy.",
    "lob-needed": "Blocked, and the obstacle is 3+ above the higher worm: a high arc is required.",
    "wall-between": "Blocking obstacle of 3+ columns of height between the two.",
    "dist:near": "Nearest enemy 15 columns away or less.", "dist:mid": "16-34 columns away.", "dist:far": "35+ columns away.",
    "high-ground": "Shooter stands 4+ above the enemy.", "low-ground": "Shooter stands 4+ below the enemy.",
    "level-ground": "Height difference under 4.",
    "wind:calm": "Wind 0-2.", "wind:light": "Wind 3-6.", "wind:strong": "Wind 7-10.",
    "headwind": "Wind (over 2) blows against the shot direction.", "tailwind": "Wind (over 2) blows along the shot.",
    "shooter-in-pit": "Shooter is 4+ below the rims within 6 columns each side.",
    "enemy-in-pit": "Nearest enemy is in such a pit.",
    "friendly-fire-risk": "An own worm (shooter included) is within one blast (6) of the nearest enemy.",
    "water-near-target": "Water within 5 columns of the nearest enemy.",
    "multi-enemy-blast": "Two or more enemies within one blast of the nearest enemy.",
    "oracle-walks": "The oracle's best move includes a walk.", "oracle-jumps": "The oracle's best move includes a jump or flip.",
    "oracle-walks-and-jumps": "The oracle walks then jumps in the same turn.",
    "oracle-moves": "The oracle walks and/or jumps.",
    "must-move": "Oracle moves, and the best stay-put value is under half the best value.",
}
ARCH = [
    ("open duel", "Clear sight line, no pit, water or friendly worm near the target: a plain aiming test.",
     ["los-clear"], ["shooter-in-pit", "enemy-in-pit", "friendly-fire-risk", "water-near-target", "must-move", "kind:cells"], None),
    ("over the hill", "Terrain blocks the line; the shot must arc over a ridge.", ["los-blocked", "wall-between"], ["kind:cells"], None),
    ("walled cells", "Worms sit in walled cells; lob over or blast through.", ["kind:cells"], [], None),
    ("in a pit", "Shooter or target sits in a hole.", [], [], ["shooter-in-pit", "enemy-in-pit"]),
    ("crowded (friendly-fire risk)", "An own worm is inside the blast around the target.", ["friendly-fire-risk"], [], None),
    ("water edge", "Water next to the target.", ["water-near-target"], [], None),
    ("must move", "Standing still is poor; the oracle walks and/or jumps first.", ["must-move"], [], None),
    ("multi-target", "Two enemies in one blast.", ["multi-enemy-blast"], [], None),
    ("headwind gale", "Strong wind against the shot.", ["wind:strong", "headwind"], [], None),
    ("high ground", "Shooter well above the target.", ["high-ground"], [], None),
]
MARK_TYPES = {"los-blocked": "wall", "lob-needed": "wall", "wall-between": "wall", "shooter-in-pit": "pit",
              "enemy-in-pit": "pit", "water-near-target": "water", "friendly-fire-risk": "blast", "multi-enemy-blast": "blast"}


def strip(state: State) -> str:
    h = state.heights
    cols = [max(h[2 * i:2 * i + 2]) for i in range(W // 2)]
    top = max(max(cols), 1)
    rows = 4
    lines = []
    team = {w.x // 2: "AB"[w.team] for w in state.alive()}
    for r in range(rows, 0, -1):
        lim = top * r / rows
        lines.append("".join("#" if c >= lim - top / rows / 2 else " " for c in cols))
    # worms on a fifth line above the terrain
    lines.insert(0, "".join(team.get(i, " ") for i in range(W // 2)))
    return "\n".join(l.rstrip() for l in lines)


def sample(state: State, t: dict, only=None) -> dict:
    h = state.heights
    me = state.active()
    ms = marks(state, t)
    if only is not None:
        ms = [m for m in ms if m["type"] in only]
    if t.get("kind") == "cells" and (only is None or "wall" in only):
        runs, c = [], 0
        while c < W:                                   # one mark per intact wall (a run of tall columns)
            if h[c] >= 18:
                d = c
                while d + 1 < W and h[d + 1] >= 18:
                    d += 1
                if d - c >= 1:
                    runs.append((c, d))
                c = d
            c += 1
        ms = [{"x": (a + b) // 2, "h": h[(a + b) // 2], "type": "wall", "label": "cell wall"} for a, b in runs] + \
             [m for m in ms if m["type"] != "wall"]
    seen, uniq = set(), []
    for m in ms:                                       # no duplicate (type, x)
        if (m["type"], m["x"]) not in seen:
            seen.add((m["type"], m["x"]))
            uniq.append(m)
    ms = uniq
    return {"heights": h, "wind": state.wind,
            "worms": [{"x": w.x, "h": h[w.x], "team": w.team, "hp": w.hp, "id": w.id, "active": w is me} for w in state.worms],
            "marks": ms}


def _suite1_tags(p):
    s = State.from_dict(p["state"])
    stay = None
    import crater.oracle as o
    saved = o.JUMP_CHOICES
    o.JUMP_CHOICES = ()
    try:
        stay, _ = best_action(s, moves=(0,))
    finally:
        o.JUMP_CHOICES = saved
    t = tags(s, p["oracle"], p["best"], stay)
    return t, flags(t)


def load_suites():
    out = {}
    for sid in (2, 3, 4):
        out[sid] = build(sid, 20)
    s1 = build(1, 200)
    with Pool(12) as pool:
        res = pool.map(_suite1_tags, s1)
    for p, (t, f) in zip(s1, res):
        p["tags"], p["flags"] = t, f
    out[1] = s1
    return out


def main():
    suites = load_suites()
    kinds = []
    for k in MAP_KINDS + ("cells",):
        s = new_match(11, kind=k)
        kinds.append({"name": k, "line": KIND_LINE[k], "strip": strip(s)})
    cnt = {sid: Counter(f for p in ps for f in p["flags"]) for sid, ps in suites.items()}
    pool_pos = [(sid, p) for sid in (2, 3, 4, 1) for p in suites[sid]]

    def pick(pred):
        for sid, p in pool_pos:
            if pred(p["flags"]):
                return p
        return None

    names = sorted(set(cnt[1]) | set(cnt[2]) | set(cnt[3]))
    tag_rows = []
    for n in names:
        if n.startswith("oracle:") or n.startswith("kind:"):
            d = ("Oracle's best weapon is " + n[7:] + ".") if n.startswith("oracle:") else f"Terrain kind {n[5:]}."
        else:
            d = TAG_DEF.get(n, n)
        row = {"name": n, "def": d, "count_probe20": cnt[2][n], "count_special20": cnt[3][n], "count_suite1": cnt[1][n]}
        p = pick(lambda f, n=n: n in f)
        if p:
            st = State.from_dict(p["state"])
            row["sample"] = sample(st, p["tags"], {"target", MARK_TYPES[n]} if n in MARK_TYPES else {"target"})
            row["sample"]["id"] = p["id"]
        tag_rows.append(row)
    arch = []
    for name, line, req, exc, anyof in ARCH:
        def ok(f, req=req, exc=exc, anyof=anyof):
            return all(r in f for r in req) and not any(e in f for e in exc) and (not anyof or any(a in f for a in anyof))
        c = {sid: sum(ok(p["flags"]) for p in ps) for sid, ps in suites.items()}
        p = pick(lambda f, ok=ok: ok(f) and (name != "walled cells" or "wall-between" in f))   # target in another cell
        a = {"name": name, "line": line, "tags": req + (["any of: " + ", ".join(anyof)] if anyof else []),
             "count_probe20": c[2], "count_special20": c[3], "count_suite1": c[1]}
        if p:
            a["sample"] = sample(State.from_dict(p["state"]), p["tags"])
            a["sample"]["id"] = p["id"]
        arch.append(a)
    # share by tag per player, from stored shot results (suites 1-3), rows matched to positions by id
    index = {p["id"]: p for ps in suites.values() for p in ps}
    best_file = {}
    for path in glob.glob(os.path.join(RESULTS, "*-suite*-n*.json")):
        d = json.load(open(path))
        if not d.get("rows"):
            continue
        key = (d["name"], d["suite"])
        if key not in best_file or len(d["rows"]) > len(best_file[key]["rows"]):
            best_file[key] = d
    acc = defaultdict(lambda: defaultdict(list))
    for (name, _), d in best_file.items():
        for r in d["rows"]:
            p = index.get(r.get("id"))
            if p:
                for f in p["flags"]:
                    acc[name][f].append(r["share"])
    by_tag = {name: {f: {"share": round(sum(v) / len(v), 3), "n": len(v)} for f, v in sorted(fs.items())}
              for name, fs in sorted(acc.items())}
    note = {"suite_files": {"probe20": 2, "special20": 3, "suite1": 1}, "rules": RULES_VERSION, "shots": SHOTS_VERSION,
            "suite1_must_move": "suite 1 oracle is the stored best_action (walk OR jump); special20/probe20 also try walk+jump",
            "players_pooled_over": "all suites where the player has stored rows"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"note": note, "kinds": kinds, "tags": tag_rows, "archetypes": arch, "by_tag": by_tag}, open(OUT, "w"),
              separators=(",", ":"))
    print(OUT, len(kinds), len(tag_rows), len(arch), len(by_tag))
    for a in arch:
        print(a["name"], a["count_probe20"], a["count_special20"], a["count_suite1"], "sample" in a)


if __name__ == "__main__":
    main()
