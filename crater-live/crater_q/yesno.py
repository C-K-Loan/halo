""" YES/NO shot questions (coarse-answer mini set; NOT part of the v2 dataset, nothing in v2 changes).
Type 'enemy': "Does this shot damage <the other worm> (the enemy)?"  Type 'own': "... damage <the shooter> (its own worm)?"  Answer yes = the worm loses at least 1 HP from this one shot
(blast, mines it sets off, falls after a shove, drowning: the engine's own damage count, shot_with_blast). Same prompt frame as v2 (crater_q.prompts: intro, rules of the 'damage' family, SITUATION,
QUESTION, ANSWER FORMAT). The rule-text gaps found in (fall damage per unit, mine shove) are NOT fixed here.
Difficulty: CLEAR = yes: direct blast with the worm within 3 of the impact (damage >= 20) / no: shot leaves the map or impact >= 12 from the worm (two blast radii).
            CLOSE = yes: any other damage (edge of the radius, mine, shove, fall, drowning) / no: impact between 6 and 12 from the worm (just outside the radius).
Grader: class equality, last closed \\boxed{} (also \\boxed{\\text{Yes}}), case-insensitive yes/no; anything else, no box or a cut-off reply = 0."""
from __future__ import annotations
import math, random
from . import engine as E, prompts as PR, _parse as PA
from .families import _aim, _params

TYPES = ("enemy", "own")
CLEAR_YES_D, CLEAR_NO_D, RADIUS = 3.0, 12.0, 6.0
FORMAT = "\\boxed{yes} or \\boxed{no}. Only the last \\boxed{} counts."


def question(sc, p, kind) -> str:
    shooter = p["shooter"]; other = [i for i in E.IDS if i != shooter][0]; tgt = other if kind == "enemy" else shooter
    who = f"{PR.actor(tgt)} ({'the enemy of the shooter' if kind == 'enemy' else 'the shooter itself, its own worm'})"
    q = (f"{PR.actor(shooter)} fires {PR.shot_phrase(p['weapon'], p['angle'], p['power'], p.get('fuse'))}. Both worms stay where they are listed above. "
         f"Does this one shot cause damage to {who}? Count everything the shot causes: its blast, mines it sets off, falls after a shove, and drowning. "
         f"Answer yes if {PR.actor(tgt, False)} loses at least 1 HP because of this shot, no if it loses none.")
    return PR.compose("damage", sc, q, FORMAT, p["weapon"])


def classify(sc, p, kind):
    """-> dict(answer 'yes'|'no', cls 'clear'|'close', dmg, dist) or None (timeout). dist = impact to the worm's point (inf if the shot leaves the map)."""
    shooter = E.IDS.index(p["shooter"]); other = 1 - shooter; tgt = E.IDS[other if kind == "enemy" else shooter]
    s = E.make_state(sc); r = E.shot_with_blast(s, shooter, p["weapon"], p["angle"], p["power"], p.get("fuse") or 3)
    if r["outcome"] == "timeout": return None
    h, tx = sc["heights"], sc["start"][tgt]
    d = math.inf if r["outcome"] == "out" else math.hypot(r["x"] - (tx + 0.5), r["y"] - (h[tx] + 1.0))
    dmg = r["damage"][tgt]
    if dmg > 0: cls = "clear" if (d <= CLEAR_YES_D and dmg >= 20) else "close"
    else: cls = "clear" if d >= CLEAR_NO_D else "close"
    return {"answer": "yes" if dmg > 0 else "no", "cls": cls, "dmg": dmg, "dist": None if d == math.inf else round(d, 2), "outcome": r["outcome"]}


def _targeted_aim(rng, sc, shooter, kind):
    """extra aims so that every cell fills: own-worm shots (steep, short) and near-enemy shots."""
    w, wid = ("bazooka" if rng.random() < .6 or not sc["ammo"][E.IDS[shooter]].get("grenade", 0) else "grenade"), E.IDS[shooter]
    if kind == "own": a, pw = rng.randint(60, 120), rng.randint(5, 45)
    else: a, pw = _aim(rng, sc, shooter)[1:3]
    return w, a, pw, (rng.randint(1, 5) if w == "grenade" else None)


def build(scenes, seed=264, per_cell=6, tries=400):
    """scenes = list of scene dicts (held-out). -> (rows, report). 4 cells per type (yes/no x clear/close) x per_cell; each scene used at most once per type; fixed seed."""
    rnd = random.Random(seed); rows, rep = [], {}
    for kind in TYPES:
        need = {(a, c): per_cell for a in ("yes", "no") for c in ("clear", "close")}; used, got = set(), []
        for t in range(tries * len(scenes)):
            if not any(need.values()): break
            sc = scenes[rnd.randrange(len(scenes))]; sid = (sc["map_seed"], sc["round"])
            if sid in used: continue
            shooter = rnd.randrange(2)
            weapon, angle, power, fuse = _aim(rnd, sc, shooter) if rnd.random() < 0.5 else _targeted_aim(rnd, sc, shooter, kind)
            p = _params(sc, shooter, weapon, angle, power, fuse); c = classify(sc, p, kind)
            if not c or need.get((c["answer"], c["cls"]), 0) <= 0: continue
            need[(c["answer"], c["cls"])] -= 1; used.add(sid)
            reb = weapon == "grenade" and E.grenade_rebounds(sc, shooter, angle, power, fuse or 3)
            got.append({"family": "yesno", "type": kind, "answer": c["answer"], "cls": c["cls"], "dmg": c["dmg"], "dist": c["dist"], "params": p, "rebound": reb, "scene": sc,
                        "map_seed": sc["map_seed"], "round": sc["round"], "prompt": question(sc, p, kind)})
        rnd.shuffle(got)
        for i, r in enumerate(got): r["id"] = f"yn264-{kind}-{i:02d}"
        rows += got; rep[kind] = {"counts": {f"{a}/{c}": per_cell - n for (a, c), n in need.items()}, "short": {f"{a}/{c}": n for (a, c), n in need.items() if n}}
    return rows, rep


def grade(row, reply, finish=None) -> dict:
    """-> {"reward": 0|1, "parsed": 'yes'|'no'|None, "reason": str}"""
    if finish in PA.CUT: return {"reward": 0.0, "parsed": None, "reason": "cut off"}
    if not isinstance(reply, str): return {"reward": 0.0, "parsed": None, "reason": "no text"}
    boxes = PA.boxed_contents(reply)
    if not boxes: return {"reward": 0.0, "parsed": None, "reason": "no closed \\boxed{} answer"}
    b = boxes[-1].strip()
    if b.startswith("\\text{") and b.endswith("}"): b = b[6:-1].strip()
    b = b.lower()
    if b not in ("yes", "no"): return {"reward": 0.0, "parsed": None, "reason": f"box is not yes/no: {b[:30]!r}"}
    return {"reward": float(b == row["answer"]), "parsed": b, "reason": "right" if b == row["answer"] else "wrong"}
