#!/usr/bin/env python3
"""Per-step positions of both worms for the stored teacher games, by DETERMINISTIC REPLAY (crater15/par_sim.py, seed + logged actions), and the verification that the replay
reproduces every stored round (per-step x/hp, round end x/hp, damage, heights_mid). Also the per-shot DIRECT blast damage to the enemy (the shot's own blast, from the pre-blast
positions and ground of its step, same formula as par_sim.blast_many; mine chain waves are not attributed to a shot).
CPU only; no model, no API. Usage: python3 -m crater15.aim_replay [--out file.json]"""
from __future__ import annotations
import json, math, os, sys
from crater15 import par_sim as P, rubrics_extra as X
from crater.sim import BLASTS
from crater15 import dataset_maps as D, selfplay_kind as SK     # imported outside par_sim.rules() (selfplay_kind -> protocol needs the unpatched jump table)


def direct_damage(step, shot):
    """Direct blast damage of ONE fired shot of a stored/replayed step record on the enemy (0 if none)."""
    t = shot["team"]; e = 1 - t; ix, iy, how = shot["impact"]
    if how not in ("ground", "worm", "fuse", "collision"): return 0
    x = step["after_move"]["x"][e]
    if step["after_move"]["hp"][e] <= 0: return 0
    sp = BLASTS[shot["weapon"]]; h = step["heights_mid"]
    d = math.sqrt((x + 0.5 - ix) ** 2 + (h[x] + 1.0 - iy) ** 2)
    return max(1, round(sp["damage"] * (1.0 - d / sp["radius"]))) if d < sp["radius"] else 0


def positions_by_step(rec):
    """Round record (with 'steps') -> the logging field: {'start': {'x': [..], 'hp': [..]}, 'steps': [{'step': n, 'after_move': {'x','hp'}, 'after_blast': {'x','hp'}}]}."""
    return X.positions_by_step(rec)


def start_state(m, bad):
    """The game's start state regenerated from seed + kind (dataset_maps.make_state; for games whose start was redrawn, selfplay_kind.make_start); must equal the stored heights0 / mines0 / crates0 / worms0."""
    cap = m.get("cap", P.CAP_ROUNDS); want = (m["heights0"], m["mines0"], m["crates0"], [[w.id, w.x, w.hp] for w in []])
    got = lambda s: (s.heights[:], list(s.mines), list(s.crates), [[w.id, w.x, w.hp] for w in s.worms])
    cands = [lambda: D.make_state(m["map_seed"], m["kind"], cap), lambda: SK.make_start(m["map_seed"], m["kind"], cap)[0]]
    for c in cands:
        try: s = c()
        except BaseException as e: continue
        g = got(s)
        if g[0] == m["heights0"] and g[1] == m["mines0"] and g[2] == m["crates0"] and g[3] == m["worms0"]: return s
    bad.append((-1, "start state: no generator reproduces the stored heights0/mines0/crates0/worms0")); return cands[0]()


def replay_game(m):
    """-> (replayed rounds, [mismatch strings]). Replays from m['seed'], m['cap'] and each round's logged 'actions'; compares with the stored rounds."""
    g = P.Game(m["seed"], m.get("cap", P.CAP_ROUNDS)); bad = []; out = []
    g.s = start_state(m, bad)
    for i, sr in enumerate(m["rounds"]):
        rr = g.step([{"action": a} for a in sr["actions"]])
        if rr is None: bad.append((i, "replay ended (invalid) before stored round")); break
        out.append(rr)
        def cmp(name, a, b):
            if a != b: bad.append((i, f"{name}: stored {a} replay {b}"))
        cmp("start", sr["start"], rr["start"]); cmp("end", sr["end"], rr["end"]); cmp("damage", sr.get("damage"), rr.get("damage")); cmp("n_steps", len(sr["steps"]), len(rr["steps"]))
        for a, b in zip(sr["steps"], rr["steps"]):
            for k in ("start", "after_move", "end", "heights_mid"):
                cmp(f"step{a['step']}.{k}", a.get(k), b.get(k))
            for t in (0, 1):
                sa, sb = a["shots"][t], b["shots"][t]
                cmp(f"step{a['step']}.shot{t}.impact", (sa or {}).get("impact"), (sb or {}).get("impact"))
    if len(g.rounds) != len(m["rounds"]): bad.append((-1, f"round count stored {len(m['rounds'])} replay {len(g.rounds)}"))
    return out, bad


def run(paths=None, out=None):
    paths = paths or X.teacher_paths(); res = {"games": {}, "mismatch_rounds": {}, "n_games": 0, "n_rounds": 0, "bad_rounds": 0, "examples": []}
    for p in paths:
        m = json.load(open(p)); gid = m.get("id") or os.path.basename(p)[:-5]
        with P.rules(): rep, bad = replay_game(m)
        res["n_games"] += 1; res["n_rounds"] += len(m["rounds"]); br = sorted({i for i, _ in bad})
        if br:
            res["mismatch_rounds"][gid] = br; res["bad_rounds"] += len(br)
            if len(res["examples"]) < 8: res["examples"].append([gid, bad[0][0], bad[0][1][:300]])
    if out: json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    o = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    r = run(out=o); print({k: v for k, v in r.items() if k != "games"})
