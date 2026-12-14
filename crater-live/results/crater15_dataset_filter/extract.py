"""Part of filter_table.py (kept separate for speed): replay every kept game read-only and write one record per kept winner move. CPU only, no model/API call."""
import sys, os, json, math
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "results/crater15_dataset_alt/audit"))
from audit_common import *                       # alt_games, sim_games (read-only replay of calls.jsonl through the engines)
from crater15 import rubrics as R, alt_rubrics as AR2, rubrics_extra as RX

def far_class(impact, p0, pf, pe):
    """'noimpact' / 'neither' (> 15 columns from p0, pf and pe) / other, via rubrics_extra.classify_shot with static forced off (so a static enemy's far impacts count too)."""
    return RX.classify_shot(impact, p0, pf, pe, static=False)

def one_game(mode, g, sm, rep):
    if not sm.get("keep") or not sm["end"] or sm["end"].get("winner") is None: return None
    w = sm["end"]["winner"]; l = 1 - w; gm = rep["game"]; tid = g["kind_id"]
    acc = sorted([r for r in rep["parsed"] if r.get("accepted")], key=lambda r: (r.get("ply") or 0, r["round"], r["seat"]))
    if mode == "alt":
        recs = [(t["team"], AR2._pseudo(t), t) for t in gm.turns]; fm = gm.first
        wrows = [r for r in acc if r["seat"] == "AB"[w]]; idx = [i for i, (tm, _, _) in enumerate(recs) if tm == w]
    else:
        recs = [(s, rec, rec) for rec in gm.rounds for s in (0, 1)]
        amap = {(r["round"], r["seat"]): r for r in acc}
        wrows = [amap[(rd + 1, "AB"[w])] for rd in range(len(gm.rounds))]; idx = [2 * rd + w for rd in range(len(gm.rounds))]
    assert len(wrows) == len(idx), (g["id"], len(wrows), len(idx))
    assert len(wrows) == sm["kept_rows"], (g["id"], len(wrows), sm["kept_rows"])
    lself = 0; moves = []
    for team, rec, raw in recs:
        ob = R.own_blast(rec, team)
        if team == l and ob: lself += ob[1]
    for r, i in zip(wrows, idx):
        team, rec, raw = recs[i]; ob = R.own_blast(rec, team); sh = rec["shots"][team]
        fired = bool(sh and sh.get("fired")); sd = ob[1] if ob else 0; dealt = ob[0] if ob else 0
        out = far = False
        if fired:
            how = sh["impact"][2]; out = how in ("out", "timeout")
            e = 1 - team
            if mode == "alt":
                ex = sh.get("enemy_x", raw["end"]["x"][e]); far = far_class(sh["impact"], ex, ex, ex) == "neither"
            else:
                sp = RX.step_positions(rec); n = sh.get("step")
                if sp and n:
                    p0, mv, ends, pe_ = sp; far = far_class(sh["impact"], p0[e], mv[n - 1][e], pe_[e]) == "neither"
                else: far = None            # no per-step log: cannot classify -> kept
        if mode == "alt": role = "first" if team == fm else "second"
        else: role = "A1" if team == 0 else "B1"
        moves.append({"sd": sd, "dl": dealt, "hit": int(dealt > 0), "fired": int(fired), "out": int(out), "far": (None if far is None else int(far)), "first": (r["action"].get("order") or [None])[0],
                      "retried": int(r.get("attempt", 1) > 1), "role": role})
    dmg = [0, 0]; rem = [100, 100]
    for rec in (gm.turns if mode == "alt" else gm.rounds):
        for i, n in enumerate(("A1", "B1")):
            d = min(rec["damage"].get(n, 0), rem[i]); rem[i] -= d; dmg[i] += d
    ltot = dmg[l]; share = lself / ltot if ltot else 0.0
    return {"mode": mode, "id": sm["id"], "type": tid, "winner": w, "share": round(share, 4), "moves": moves}

def main():
    out = []; played = {"sim": {}, "alt": {}}
    for mode, it in (("alt", alt_games), ("sim", sim_games)):
        for g, sm, d, rep in it():
            played[mode][g["kind_id"]] = played[mode].get(g["kind_id"], 0) + 1
            if not rep["ok"]: print("ENGINE MISMATCH", mode, g["id"])
            x = one_game(mode, g, sm, rep)
            if x: out.append(x)
    json.dump({"games": out, "finished": played}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moves_cache.json"), "w"))
    for m in ("sim", "alt"):
        gs = [x for x in out if x["mode"] == m]; print(m, len(gs), sum(len(x["moves"]) for x in gs), played[m])
if __name__ == "__main__": main()
