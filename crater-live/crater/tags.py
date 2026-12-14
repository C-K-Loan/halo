"""Map-property tags of a shot position, computed from the state alone (plus the stored oracle answer).

    tags(state, oracle_action=None, best=None, stay=None) -> dict   raw numbers/flags
    flags(t) -> list of tag names (strings) for grouping results by map type
    marks(state, t) -> features of the position to draw (wall, pit, target, blast, water)
"""
from __future__ import annotations

from .sim import BLASTS, W

BLAST_R = BLASTS["bazooka"]["radius"]
PIT_DEPTH = 4
WALL_MIN = 3          # obstacle that must rise this far above the higher worm to count as blocking


def _pit(h, x):
    left = max(h[max(0, x - 6):x] or [h[x]])
    right = max(h[x + 1:x + 7] or [h[x]])
    return max(0, min(left, right) - h[x])


def _sight(h, a, b):
    """Tallest obstacle between columns a and b above the straight line between the two worms' heads."""
    lo, hi = sorted((a, b))
    best, col = 0.0, None
    for c in range(lo + 1, hi):
        t = (c - a) / (b - a)
        line = h[a] + 1 + t * (h[b] - h[a])
        over = h[c] - line
        if over > best:
            best, col = over, c
    return best, col


def tags(state, oracle_action=None, best=None, stay=None) -> dict:
    me = state.active()
    foes = state.alive(1 - state.team)
    h = state.heights
    t = {"kind": state.kind}
    if me is None or not foes:
        return t
    e = min(foes, key=lambda w: abs(w.x - me.x))
    over, col = _sight(h, me.x, e.x)
    between = h[min(me.x, e.x) + 1:max(me.x, e.x)] or [0]
    sign = 1 if e.x >= me.x else -1
    along = state.wind * sign
    friends = [w for w in state.alive(state.team)]
    t.update({
        "enemy": e.id, "dist": abs(e.x - me.x), "dh": h[e.x] - h[me.x],
        "los_blocked": over > 0, "obstacle": max(0, max(between) - max(h[me.x], h[e.x])),
        "obstacle_over_sight": round(over, 1), "obstacle_col": col,
        "lob_needed": over > 0 and max(between) - max(h[me.x], h[e.x]) >= WALL_MIN,
        "wind": state.wind, "wind_along": along,
        "shooter_pit": _pit(h, me.x), "enemy_pit": _pit(h, e.x),
        "own_in_blast": sum(1 for w in friends if abs(w.x - e.x) <= BLAST_R),
        "shooter_in_blast": abs(me.x - e.x) <= BLAST_R,
        "water_near_target": any(h[c] == 0 for c in range(max(0, e.x - 5), min(W, e.x + 6))),
        "enemies_in_blast": sum(1 for w in foes if abs(w.x - e.x) <= BLAST_R),
    })
    if oracle_action is not None:
        a = oracle_action
        t.update({"oracle_weapon": a.get("weapon"), "oracle_value": round(best, 1) if best is not None else None,
                  "oracle_walks": bool(a.get("move")), "oracle_jumps": bool(a.get("jump"))})
    if stay is not None:
        t["stay_value"] = round(stay, 1)
        moved = t.get("oracle_walks") or t.get("oracle_jumps")
        t["must_move"] = bool(moved and best and stay < 0.5 * best)
    return t


def flags(t: dict) -> list:
    """Tag names for grouping. Only tags that hold are listed."""
    if "dist" not in t:
        return ["kind:" + t["kind"]]
    f = ["kind:" + t["kind"],
         "dist:near" if t["dist"] <= 15 else "dist:far" if t["dist"] >= 35 else "dist:mid",
         "high-ground" if t["dh"] <= -4 else "low-ground" if t["dh"] >= 4 else "level-ground"]
    f.append("los-blocked" if t["los_blocked"] else "los-clear")
    if t["lob_needed"]:
        f.append("lob-needed")
    if t["obstacle"] >= WALL_MIN and t["los_blocked"]:
        f.append("wall-between")
    w = abs(t["wind"])
    f.append("wind:calm" if w <= 2 else "wind:strong" if w >= 7 else "wind:light")
    if w > 2:
        f.append("headwind" if t["wind_along"] < 0 else "tailwind")
    if t["shooter_pit"] >= PIT_DEPTH:
        f.append("shooter-in-pit")
    if t["enemy_pit"] >= PIT_DEPTH:
        f.append("enemy-in-pit")
    if t["own_in_blast"]:
        f.append("friendly-fire-risk")
    if t["water_near_target"]:
        f.append("water-near-target")
    if t["enemies_in_blast"] >= 2:
        f.append("multi-enemy-blast")
    if "oracle_weapon" in t:
        f.append("oracle:" + str(t["oracle_weapon"]))
        if t["oracle_walks"]:
            f.append("oracle-walks")
        if t["oracle_jumps"]:
            f.append("oracle-jumps")
        if t["oracle_walks"] and t["oracle_jumps"]:
            f.append("oracle-walks-and-jumps")
        if t["oracle_walks"] or t["oracle_jumps"]:
            f.append("oracle-moves")
    if t.get("must_move"):
        f.append("must-move")
    return f


def marks(state, t: dict) -> list:
    """Features to draw on the terrain: {x, h, type, label}."""
    if "dist" not in t:
        return []
    h = state.heights
    me = state.active()
    e = next(w for w in state.worms if w.id == t["enemy"])
    out = [{"x": e.x, "h": h[e.x], "type": "target", "label": "target " + e.id},
           {"x": e.x, "h": h[e.x], "type": "blast", "label": f"blast radius {BLAST_R:g}"}]
    if t["los_blocked"] and t["obstacle_col"] is not None:
        out.append({"x": t["obstacle_col"], "h": h[t["obstacle_col"]], "type": "wall", "label": "blocks line of sight"})
    for w, depth, name in ((me, t["shooter_pit"], "shooter"), (e, t["enemy_pit"], "enemy")):
        if depth >= PIT_DEPTH:
            out.append({"x": w.x, "h": h[w.x], "type": "pit", "label": f"{name} in a pit ({depth} deep)"})
    for c in range(max(0, e.x - 5), min(W, e.x + 6)):
        if h[c] == 0:
            out.append({"x": c, "h": 0, "type": "water", "label": "water"})
            break
    return out
