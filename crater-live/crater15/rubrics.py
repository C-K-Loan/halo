#!/usr/bin/env python3
"""Crater 1.5 rubrics on ANY match record (dict with seed, cap, rounds, end; as written by record.py or built from a self-play log). CPU only, no model call.
The Crater 1 dashboard rubric (crater/rubric.py: score_turn / score_match, WEIGHTS) re-computed on a parallel-play trace, plus the agreed extras (hits, damage share, aim error,
self-damage, shot collisions, rounds where both lost hp). All INDICATIVE (tiny n). Adaptations for parallel play (also shown on the review page):
 oracle = naive oracle for the seat from the SAME pre-round state (it assumes a static enemy); its move is then played against the enemy's ACTUAL move.
 value of a move = hp the enemy lost that round (any source); hit = that is > 0. Aim error = columns from the impact to the enemy AFTER its move (60 = left the map).
 Self-damage (safe / hpkept / selfdmg_raw) = hp lost from the seat's own round alone (enemy replaced by a truly idle worm: walk 0, no shot; fix, the earlier 1-power lob hurt both worms).
 OWN-BLAST "hit" and the new "selfturn" / "owndealt"): per PLAYER-TURN (one seat in one round / one turn), counting only hp lost from the depth-0 blasts of the seat's OWN shot, on the pre-blast
 positions and terrain of that step (own_blast). hit = the enemy lost hp from the seat's own blast; selfturn = hp the seat lost from its own blast. "hitany" = the old definition (enemy lost hp from ANY source, incl.
 its own blast / fall / mine; marked 'any source (legacy)'). Rounds without step logs fall back to the legacy hit. Wasted ammo = limited weapon (grenade) fired and the enemy lost no hp.
 Combo = crater.oracle.combo_points on the round's damage / chain / drowned / fell / shoved / kills, attributed by worm id (both seats' shots share one damage dict)."""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IDLE = {"weapon": "bazooka", "angle": 90, "power": 1, "order": ["walk"], "move": 0}     # truly idle walk 0 columns, NO shot. The old IDLE (no order -> default shot) fired a 1-power lob onto the idler's own head
WEIGHTS = {"skill": 35, "accuracy": 20, "validity": 15, "safety": 15, "outcome": 15}     # = crater.rubric.WEIGHTS
EMAX, AMAX, HPB = 40.0, 5.0, 100.0                                                          # dashboard display caps (aim 40 cols, wasted ammo 5, hp budget 100)
LIMITED = ("grenade",)                                                                      # limited-ammo weapons allowed in Crater 1.5 (sim.WEAPONS ammo not None)


def new_tally():
    return dict(ownn=0, ownhits=0, owndealt=0, ownself=0, ownselfhits=0, rounds=0, shots=0, hits=0, dealt=0, oracle=0, aim=[], selfdmg=0, selfhits=0, wmatch=0, wn=0, wasted=0, combo=0, combo_best=0, calls=0, valid=0)


def combo_of(rec, t):
    """Style points for seat t in one round record (crater.oracle.combo_points on an event dict rebuilt from the record)."""
    from crater.oracle import combo_points
    ev = {"damage": rec.get("damage", {}), "chain": list(rec.get("move_chain", [])) + list(rec.get("shot_chain", [])), "drowned": rec.get("drowned", []),
          "fell": rec.get("fell", []), "shoved": rec.get("shoved", []), "kills": rec.get("kills", [])}
    return combo_points(ev, t)


def own_blast(rec, t):
    """-> (hp the enemy lost from seat t's own depth-0 blasts, hp seat t lost from them) in one round / turn record, or None when the record has no step logs.
    Blast damage by the engine formula on the pre-blast worm columns and ground of each step (as audit/s2_doublekills.analyse_step); hp is consumed blast by blast so overkill is not counted twice;
    a blast is attributed to every fired shot whose impact is within 0.06 of it (two coinciding impacts count for both). Mines, falls, water and chained (depth > 0) blasts are not counted."""
    import math
    from crater.sim import BLASTS
    steps = rec.get("steps")
    if not steps: return None
    dealt = own = 0
    for st in steps:
        sh = st.get("shots") or [None, None]; mine = sh[t] if len(sh) > t else None
        if not (mine and mine.get("fired")): continue
        xs, h = st["after_move"]["x"], st["heights_mid"]; rem = list(st["after_move"]["hp"])
        for cx, cy, kind, depth in st.get("shot_chain", []):
            if depth != 0: continue
            sp = BLASTS[kind]; per = []
            for i in (0, 1):
                d = math.hypot(xs[i] + 0.5 - cx, h[xs[i]] + 1.0 - cy)
                per.append(max(1, round(sp["damage"] * (1 - d / sp["radius"]))) if d < sp["radius"] else 0)
            per = [min(per[i], rem[i]) for i in (0, 1)]; rem = [rem[i] - per[i] for i in (0, 1)]
            if all(s_ and s_.get("fired") and abs(s_["impact"][0] - cx) < .06 and abs(s_["impact"][1] - cy) < .06 for s_ in [mine]):
                dealt += per[1 - t]; own += per[t]
    return dealt, own


def add_round(T, rec, t, oracle=None):
    """Add one resolved round for seat t. oracle = {"dmg", "weapon", "self"} (None: no oracle numbers)."""
    e = 1 - t; foe = "AB"[e] + "1"; sh = rec["shots"][t]; dealt = rec["damage"].get(foe, 0); w = rec["actions"][t]["weapon"]
    ob = own_blast(rec, t)
    if ob is not None: T["ownn"] += 1; T["ownhits"] += 1 if ob[0] > 0 else 0; T["owndealt"] += ob[0]; T["ownself"] += ob[1]; T["ownselfhits"] += 1 if ob[1] > 0 else 0
    T["rounds"] += 1; T["dealt"] += dealt; T["hits"] += 1 if dealt > 0 else 0
    if sh["fired"]:
        T["shots"] += 1; ix, iy, out = sh["impact"]
        T["aim"].append(60.0 if out in ("out", "timeout") else abs(ix - (rec["after_jump"]["x"][e] + 0.5)))
    if w in LIMITED and dealt <= 0: T["wasted"] += 1
    c = combo_of(rec, t); T["combo"] += c; T["combo_best"] = max(T["combo_best"], c)
    if oracle:
        T["oracle"] += oracle["dmg"]; T["selfdmg"] += oracle["self"]; T["selfhits"] += 1 if oracle["self"] > 0 else 0
        T["wn"] += 1; T["wmatch"] += 1 if oracle["weapon"] == w else 0


def oracle_round(g, acts, t):
    """For game g in its pre-round state: the naive oracle's move for seat t, its damage against the enemy's actual move, and seat t's own-shot-alone self-damage."""
    from crater15 import par_sim as P, policies as Q
    e = 1 - t; foe, me = "AB"[e] + "1", "AB"[t] + "1"
    with P.rules():
        best, _ = Q.choose("naive", g.s, t); a1 = list(acts); a1[t] = best
        dmg = P.resolve_round(g.s.copy(), a1)["damage"].get(foe, 0)
        a2 = list(acts); a2[e] = dict(IDLE); sd = P.resolve_round(g.s.copy(), a2)["damage"].get(me, 0)
    return {"dmg": dmg, "weapon": best["weapon"], "self": sd}


def _mean(x): return sum(x) / len(x) if x else None
def _acc(err): return None if err is None else 1 - min(max(err, 0.0), EMAX) / EMAX


def metrics(parts):
    """parts = [(tally, outcome)] for one seat or both seats pooled. outcome = 1 win / .5 draw / 0 loss / None (match not finished).
    -> {key: {"v": value or None, "n": sample size, ...}}. Every value is higher-is-better unless the key ends in _raw."""
    S = lambda k: sum(T[k] for T, _ in parts)
    rounds, shots, calls = S("rounds"), S("shots"), S("calls")
    aims = [a for T, _ in parts for a in T["aim"]]
    a1 = [a for T, _ in parts for a in T["aim"][:len(T["aim"]) // 2]]; a2 = [a for T, _ in parts if len(T["aim"]) // 2 for a in T["aim"][len(T["aim"]) // 2:]]    # dashboard: halves need >= 2 aims
    div = lambda a, b: a / b if b else None
    share = div(S("dealt"), S("oracle")); wn = S("wn")
    scores = []
    for T, oc in parts:
        if oc is None or not T["rounds"] or not T["calls"]: scores.append(None); continue
        sh = div(T["dealt"], T["oracle"]) or 0.0
        p = {"skill": min(1.0, sh), "accuracy": (T["ownhits"] if T["ownn"] == T["rounds"] else T["hits"]) / T["rounds"], "validity": T["valid"] / T["calls"], "safety": 1.0 - min(1.0, T["selfdmg"] / HPB), "outcome": oc}
        scores.append(sum(WEIGHTS[k] * p[k] for k in WEIGHTS))
    score = None if any(s is None for s in scores) or not scores else sum(scores) / len(scores)
    ammo_n = S("rounds")
    return {
        "share": {"v": share, "n": rounds, "t": f"{S('dealt')} of {S('oracle')} hp"},
        "weapon": {"v": div(S("wmatch"), wn), "n": wn},
        "hit": ({"v": div(S("ownhits"), rounds), "n": rounds, "t": f"{S('ownhits')}/{rounds} player-turns"} if S("ownn") == rounds else {"v": div(S("hits"), rounds), "n": rounds, "t": f"{S('hits')}/{rounds} rounds (any source, no step log)"}),
        "hitany": {"v": div(S("hits"), rounds), "n": rounds, "t": f"{S('hits')}/{rounds} player-turns"},
        "selfturn": {"v": div(S("ownself"), rounds) if S("ownn") == rounds else None, "n": rounds, "t": f"{S('ownself')} hp in {rounds} player-turns"},
        "owndealt": {"v": div(S("owndealt"), rounds) if S("ownn") == rounds else None, "n": rounds, "t": f"{S('owndealt')} hp in {rounds} player-turns"},
        "valid": {"v": div(S("valid"), calls), "n": calls, "t": f"{S('valid')}/{calls} answers"},
        "aim": {"v": _acc(_mean(aims)), "n": len(aims)},
        "safe": {"v": None if not wn else 1 - S("selfhits") / wn, "n": wn},
        "score": {"v": score, "n": rounds},
        "aim1": {"v": _acc(_mean(a1)), "n": len(a1)}, "aim2": {"v": _acc(_mean(a2)), "n": len(a2)},
        "hpkept": {"v": None if not wn else max(0.0, min(1.0, 1 - S("selfdmg") / HPB / len(parts))), "n": wn},
        "ammo": {"v": None if not ammo_n else 1 - min(S("wasted") / len(parts), AMAX) / AMAX, "n": ammo_n},
        "combo": {"v": S("combo") / len(parts) if rounds else None, "n": rounds},
        "combobest": {"v": max([T["combo_best"] for T, _ in parts]) if rounds else None, "n": rounds},
        "aim_raw": {"v": _mean(aims), "n": len(aims)}, "selfdmg_raw": {"v": S("selfdmg") if wn else None, "n": wn},
        "dealt_raw": {"v": S("dealt") if rounds else None, "n": rounds, "t": f"{S('dealt')} of {S('oracle')}"}, "hits_raw": {"v": S("hits") if rounds else None, "n": shots, "t": f"{S('hits')}/{shots}"},
        "wasted_raw": {"v": S("wasted") if rounds else None, "n": rounds},
    }


def match_rubrics(meta, oracle=True):
    from crater15 import par_sim as P
    g = P.Game(meta["seed"], meta.get("cap", P.CAP_ROUNDS)); rounds = meta["rounds"]
    T = {t: new_tally() for t in (0, 1)}; coll = both = 0
    for rec in rounds:
        acts = [dict(a) for a in rec["actions"]]
        coll += 1 if rec.get("collision") else 0; both += 1 if rec["damage"].get("A1", 0) > 0 and rec["damage"].get("B1", 0) > 0 else 0
        for t in (0, 1):
            add_round(T[t], rec, t, oracle_round(g, acts, t) if oracle else None); T[t]["calls"] += 1; T[t]["valid"] += 1      # recorded bot moves are legal
        if oracle: g.step([{"action": a, "invalid": None} for a in acts])
    return {"seats": T, "rounds": len(rounds), "collisions": coll, "both_hit": both, "end": meta.get("end")}
