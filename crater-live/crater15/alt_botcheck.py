"""CPU bot check of the alternating engine: scripted bots (policies.py) play whole alternating matches on the dataset maps (no model, no API). Reports per map type: games, ended, first-mover wins,
second-mover wins, draws, mean rounds, crashes. python3 -m crater15.alt_botcheck [--per-type 6] [--policy naive] [--noise 0] [--procs 4] [--out FILE.json]"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, parse, policies as Q, alt_sim as AS, dataset_maps as D
from crater15.alt_config import CFG, first_mover_for


def play_bot_game(seed, first, policy="naive", noise=0.0, order="fixed", cap=CFG.cap_rounds):
    """-> dict(summary). Bots answer in the compact grammar through parse.parse_reply, so the real parser/validator is exercised."""
    g = AS.AltGame(seed, cap, first=first); rngs = [random.Random(seed * 7 + t) for t in (0, 1)]; t0 = time.time()
    while not g.end:
        seat = g.mover()
        a, _fl = Q.choose_ordered(policy, g.s, seat, order, noise, rngs[seat])
        p = parse.parse_reply(g.view(seat), "\\boxed{" + parse.to_compact(a) + "}", grammar="compact")
        assert p["action"], (seed, seat, p)
        g.step_turn(p)
    e = g.end
    return {"seed": seed, "first": first, "kind": e["kind"], "winner": e["winner"], "round": e["round"], "turns": e["turns"], "hp": [w.hp for w in g.s.worms], "secs": round(time.time() - t0, 1),
            "first_won": None if e["winner"] is None else e["winner"] == first}


def _one(args):
    os.nice(10)
    try: return play_bot_game(*args)
    except Exception as ex: return {"seed": args[0], "first": args[1], "error": f"{type(ex).__name__}: {ex}"[:300]}


def run(per_type=6, policy="naive", noise=0.0, procs=4, manifest=None):
    m = json.load(open(manifest or CFG.sim_manifest)); jobs = []; types = {}
    for g in m["games"]:
        if g.get("status") != "active": continue
        n = int(g["kind_id"][1:]); types.setdefault(g["kind_id"], 0)
        if types[g["kind_id"]] >= per_type: continue
        types[g["kind_id"]] += 1; jobs.append((g["map_seed"], first_mover_for(g["game"], n), policy, noise, "fixed", CFG.cap_rounds, g["kind_id"]))
    with ProcessPoolExecutor(max_workers=procs) as ex: res = list(ex.map(_one, [j[:6] for j in jobs]))
    rows = {}
    for j, r in zip(jobs, res):
        r["type"] = j[6]; t = rows.setdefault(j[6], {"games": 0, "errors": 0, "first_wins": 0, "second_wins": 0, "draws": 0, "rounds": 0, "ends": {}})
        t["games"] += 1
        if "error" in r: t["errors"] += 1; continue
        t["ends"][r["kind"]] = t["ends"].get(r["kind"], 0) + 1; t["rounds"] += r["round"]
        if r["winner"] is None: t["draws"] += 1
        elif r["first_won"]: t["first_wins"] += 1
        else: t["second_wins"] += 1
    return {"policy": policy, "noise": noise, "rows": rows, "games": res}


def table(rep):
    L = [f"alternating bot check: policy {rep['policy']}, aim noise {rep['noise']}", f"{'type':5s}{'games':>6s}{'errors':>7s}{'first wins':>11s}{'second wins':>12s}{'draws':>6s}{'mean rounds':>12s}  first-mover win rate (decided)"]
    T = {"games": 0, "errors": 0, "first_wins": 0, "second_wins": 0, "draws": 0, "rounds": 0}
    for k, t in sorted(rep["rows"].items()):
        dec = t["first_wins"] + t["second_wins"]; ok = t["games"] - t["errors"]
        L.append(f"{k:5s}{t['games']:6d}{t['errors']:7d}{t['first_wins']:11d}{t['second_wins']:12d}{t['draws']:6d}{(t['rounds'] / ok if ok else 0):12.1f}  {t['first_wins']}/{dec} = {100 * t['first_wins'] / dec:.0f}%" if dec else f"{k:5s} no decided game")
        for x in T: T[x] += t[x]
    dec = T["first_wins"] + T["second_wins"]; ok = T["games"] - T["errors"]
    L.append(f"ALL  {T['games']:6d}{T['errors']:7d}{T['first_wins']:11d}{T['second_wins']:12d}{T['draws']:6d}{(T['rounds'] / ok if ok else 0):12.1f}  {T['first_wins']}/{dec} = {100 * T['first_wins'] / max(1, dec):.0f}%")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--per-type", type=int, default=6); ap.add_argument("--policy", default="naive"); ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out"); a = ap.parse_args()
    rep = run(a.per_type, a.policy, a.noise, min(a.procs, 6)); print(table(rep))
    if a.out: json.dump(rep, open(a.out, "w"), indent=1)
