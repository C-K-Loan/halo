"""Question families (cut-down first version): shot_landing, damage, move_outcome, hit_column. For each: sample a hypothetical action on a scene, compute the engine answer,
compute difficulty axes, and run the SHORTCUT counterfactuals (re-run the engine with a factor removed; drop the question if the answer does not change under the family tolerance).

BANDS (documented, tunable): shot families: rank sum of three axes. wind (bazooka only; |wind| 0-2 -> 0, 3-6 -> 1, 7-10 -> 2; a grenade ignores wind so 0, but +1 for bounce physics),
  terrain between shooter and impact ('rise' = highest column top above the straight line shooter-ground -> impact-ground: <3 -> 0, 3-7 -> 1, >=8 -> 2),
  range (|impact - shooter| columns: <25 -> 0, 25-55 -> 1, >55 -> 2). Sum 0-1 easy, 2-3 medium, 4+ hard.
  move_outcome: number of rules that fired (fall, water, mine, crate, block, stopped): 1 easy, 2 medium, 3+ hard (0 = answer is plain arithmetic: dropped by the flat-world shortcut).
SHORTCUT FACTORS are only tested when the factor is ACTIVE in the question (wind |w| >= WIND_ACTIVE for a bazooka; rise >= RISE_ACTIVE): a calm, flat question has nothing to remove.
Stubs: families 4-9 of 29e 3d (ground, knock-back, bounces/apex, whole round, reach a column, avoid the shot) raise NotImplementedError in generate.py."""
from __future__ import annotations

from . import _parse as PA
from . import engine as E
from . import prompts as PR
from .tolerances import TOLERANCES, tol_for, values_ok

WIND_ACTIVE, RISE_ACTIVE = 3, 3
BAND_ORDER = ("easy", "medium", "hard")
PRESETS = ((45, 50), (45, 70), (45, 90), (60, 60), (30, 80), (60, 90), (75, 70))   # "trivial" bazooka settings (angle, power) tried by the hit_column filter, and mirrored


def band_of(total: int) -> str:
    return "easy" if total <= 1 else "medium" if total <= 3 else "hard"


def rank(v, cuts) -> int:
    return sum(v >= c for c in cuts)


def _line_rise(h, x0, x1):
    """Highest column top strictly between x0 and x1 above the straight line h[x0] -> h[x1] (0 if none)."""
    if abs(x1 - x0) < 2: return 0.0
    lo, hi = sorted((x0, x1))
    return max(0.0, max(h[c] - (h[x0] + (h[x1] - h[x0]) * (c - x0) / (x1 - x0)) for c in range(lo + 1, hi)))


def _flatten(h, x0, x1):
    h2 = list(h)
    if abs(x1 - x0) >= 2:
        lo, hi = sorted((x0, x1))
        for c in range(lo + 1, hi): h2[c] = int(round(h[x0] + (h[x1] - h[x0]) * (c - x0) / (x1 - x0)))
    return h2


def _aim(rng, sc, shooter):
    """A random shot: direction toward the enemy 60 percent of the time. -> (weapon, angle, power, fuse)."""
    wid = E.IDS[shooter]
    weapon = "grenade" if rng.random() < 0.3 and sc["ammo"][wid].get("grenade", 0) > 0 else "bazooka"
    right = sc["start"][E.IDS[1 - shooter]] > sc["start"][wid]
    if rng.random() < 0.6: angle = rng.randint(15, 85) if right else rng.randint(95, 165)
    else: angle = rng.randint(10, 170)
    return weapon, angle, rng.randint(20, 100), (rng.randint(1, 5) if weapon == "grenade" else None)


def _params(sc, shooter, weapon, angle, power, fuse):
    p = {"shooter": E.IDS[shooter], "weapon": weapon, "angle": angle, "power": power}
    if fuse is not None: p["fuse"] = fuse
    return p


def _shot_axes(sc, shooter, weapon, x, outcome, col):
    h, sx = sc["heights"], sc["start"][E.IDS[shooter]]
    cx = col if col != "out" else (0 if x < 0 else E.W - 1)
    rise = _line_rise(h, sx, cx)
    dist = abs(cx - sx)
    w = abs(sc["wind"])
    wr = rank(w, (3, 7)) if weapon == "bazooka" else 1
    return {"rise": round(rise, 1), "dist": dist, "wind": sc["wind"], "ranks": [wr, rank(rise, (3, 8)), rank(dist, (25, 56))]}, cx


def _shot_family(fam, sc, rng, answer_fn, hit_bias=False):
    """Shared sampler for shot_landing and damage. -> cand dict | None."""
    shooter = rng.randrange(2)
    tries = 25 if hit_bias else 6
    want_hit = rng.random() < 0.7
    for _ in range(tries):
        weapon, angle, power, fuse = _aim(rng, sc, shooter)
        s = E.make_state(sc)
        r = E.shot_with_blast(s, shooter, weapon, angle, power, fuse or 3)
        if r["outcome"] == "timeout": continue
        if hit_bias:
            near = r["col"] != "out" and min(abs(r["col"] - sc["start"][i]) for i in E.IDS) <= 7
            if near != want_hit: continue
        break
    else:
        return None
    p = _params(sc, shooter, weapon, angle, power, fuse)
    rebound = weapon == "grenade" and E.grenade_rebounds(sc, shooter, angle, power, fuse or 3)       # wall rebound -> band hard, wider tolerance
    truth = answer_fn(r)
    axes, cx = _shot_axes(sc, shooter, weapon, r["x"], r["outcome"], r["col"])
    cand = {"family": fam, "params": p, "truth": truth, "axes": axes, "band": "hard" if rebound else band_of(sum(axes["ranks"])), "tests": {}, "drop": None,
            "col": r["col"], "shooter": shooter, "rebound": rebound}
    spec = tol_for(fam, rebound)
    if weapon == "bazooka" and abs(sc["wind"]) >= WIND_ACTIVE:
        r2 = E.shot_with_blast(E.make_state(sc, wind=0), shooter, weapon, angle, power, fuse or 3)
        same = values_ok(spec, truth, answer_fn(r2))
        cand["tests"]["wind"] = same
        if same: cand["drop"] = cand["drop"] or "shortcut_wind"
    if axes["rise"] >= RISE_ACTIVE:
        r3 = E.shot_with_blast(E.make_state(sc, heights=_flatten(sc["heights"], sc["start"][E.IDS[shooter]], cx)), shooter, weapon, angle, power, fuse or 3)
        same = values_ok(spec, truth, answer_fn(r3))
        cand["tests"]["terrain"] = same
        if same: cand["drop"] = cand["drop"] or "shortcut_terrain"
    return cand


def _fmt(truth: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in truth.items())


# ----------------------------------------------------------------------------------------------------------------------- shot_landing
def landing_answer(r): return {"x": r["col"]}


def cand_shot_landing(sc, rng):
    c = _shot_family("shot_landing", sc, rng, landing_answer)
    if c is None: return None
    c["answer"] = _fmt(c["truth"])
    ex, sx, col = sc["start"][E.IDS[1 - c["shooter"]]], sc["start"][E.IDS[c["shooter"]]], c["col"]
    c["tol"] = tol_for("shot_landing", c["rebound"]); w = c["tol"]["within"]
    c["baselines"] = {"own": col != "out" and abs(col - sx) <= w, "enemy": col != "out" and abs(col - ex) <= w, "out": col == "out"}
    c["prompt"] = PR.q_shot_landing(sc, c["params"], w)
    return c


# ----------------------------------------------------------------------------------------------------------------------- damage
def damage_answer(r): return {"dmgA": r["damage"]["A1"], "dmgB": r["damage"]["B1"]}


def cand_damage(sc, rng):
    c = _shot_family("damage", sc, rng, damage_answer, hit_bias=True)
    if c is None: return None
    c["answer"] = _fmt(c["truth"])
    c["tol"] = tol_for("damage", c["rebound"]); w = c["tol"]["within"]
    c["baselines"] = {"zero": c["truth"]["dmgA"] <= w and c["truth"]["dmgB"] <= w}
    c["prompt"] = PR.q_damage(sc, c["params"], w)
    return c


# ----------------------------------------------------------------------------------------------------------------------- move_outcome
def _flat_world(sc, mover):
    """The same actions in a world without terrain, objects and blocking worm: the 'naive arithmetic' answer."""
    wid = E.IDS[mover]
    ground = sc["heights"][sc["start"][wid]]
    far = 0 if sc["start"][wid] >= 60 else E.W - 1
    st = dict(sc["start"]); st[E.IDS[1 - mover]] = far
    return E.make_state(sc, heights=[ground] * E.W, mines=[], crates=[], start=st)


def cand_move_outcome(sc, rng):
    mover = rng.randrange(2)
    wid = E.IDS[mover]
    target = rng.choices((1, 2, 3), weights=(40, 35, 25))[0]
    best = None
    for _ in range(40):
        shape = rng.choice(("w", "w", "j", "wj", "jw"))
        acts = []
        for ch in shape:
            if ch == "w": acts.append(("walk", rng.choice((-1, 1)) * rng.randint(1, 12)))
            else: acts.append(("jump", rng.choice((-1, 1))))
        r = E.move_actions(E.make_state(sc), mover, acts)
        n = len(r["flags"])
        if min(n, 3) == target:
            best = (acts, r); break
    if best is None: return None
    acts, r = best
    truth = {"x": r["x"], "hp": r["hp"]}
    cand = {"family": "move_outcome", "params": {"mover": wid, "actions": [[k, a] for k, a in acts]}, "truth": truth, "tests": {}, "drop": None,
            "axes": {"rules": sorted(r["flags"])}, "band": BAND_ORDER[min(len(r["flags"]), 3) - 1], "answer": _fmt(truth), "tol": tol_for("move_outcome")}
    if truth["x"] == sc["start"][wid] and truth["hp"] == sc["hp"][wid]:
        cand["drop"] = "do_nothing"
    f = E.move_actions(_flat_world(sc, mover), mover, acts)
    cand["tests"]["flat_world"] = (f["x"], f["hp"]) == (truth["x"], truth["hp"])
    if cand["tests"]["flat_world"]: cand["drop"] = cand["drop"] or "shortcut_flat_world"
    cand["baselines"] = {}
    cand["prompt"] = PR.q_move_outcome(sc, cand["params"])
    return cand


# ----------------------------------------------------------------------------------------------------------------------- hit_column
def cand_hit_column(sc, rng):
    shooter = rng.randrange(2)
    wid = E.IDS[shooter]
    for _ in range(12):
        weapon, angle, power, fuse = _aim(rng, sc, shooter)
        s = E.make_state(sc)
        x, y, o = E.shot(s, shooter, weapon, angle, power, fuse or 3)
        if o in ("ground", "worm", "fuse"): break
    else:
        return None
    col = E.col_of(x, o)
    sx = sc["start"][wid]
    ref = {"weapon": weapon, "angle": angle, "power": power}
    if fuse is not None: ref["fuse"] = fuse
    axes, cx = _shot_axes(sc, shooter, weapon, x, o, col)
    rebound = weapon == "grenade" and E.grenade_rebounds(sc, shooter, angle, power, fuse or 3)   # the reference grenade hits a wall (tag only; tolerance unchanged)
    cand = {"family": "hit_column", "params": {"shooter": wid, "target": col, "reference": ref}, "truth": {"target": col}, "axes": axes, "band": "hard" if rebound else band_of(sum(axes["ranks"])),
            "tests": {}, "drop": None, "baselines": {}, "rebound": rebound}
    ref_text = PA.to_compact(dict(ref, order=["shot"]))
    cand["answer"] = ref_text
    if abs(col - sx) <= 3: cand["drop"] = "too_close"
    # trivial settings: any preset (either direction) that already hits within 2 -> a model needs no reasoning
    for a, pw in PRESETS:
        for ang in (a, 180 - a):
            xx, yy, oo = E.shot(E.make_state(sc), shooter, "bazooka", ang, pw)
            if oo in ("ground", "worm", "fuse") and abs(E.col_of(xx, oo) - col) <= 2:
                cand["drop"] = cand["drop"] or "trivial_preset"; break
    spec = TOLERANCES["hit_column"]
    hit = lambda st: (lambda r: r[2] in ("ground", "worm", "fuse") and abs(E.col_of(r[0], r[2]) - col) <= spec["within"])(E.shot(st, shooter, weapon, angle, power, fuse or 3))
    if weapon == "bazooka" and abs(sc["wind"]) >= WIND_ACTIVE:
        same = hit(E.make_state(sc, wind=0)); cand["tests"]["wind"] = same
        if same: cand["drop"] = cand["drop"] or "shortcut_wind"
    if axes["rise"] >= RISE_ACTIVE:
        same = hit(E.make_state(sc, heights=_flatten(sc["heights"], sx, cx))); cand["tests"]["terrain"] = same
        if same: cand["drop"] = cand["drop"] or "shortcut_terrain"
    cand["tol"] = dict(tol_for("hit_column"), target=col, shooter=wid, **({"rebound": True} if rebound else {}))
    cand["prompt"] = PR.q_hit_column(sc, cand["params"])
    return cand


# ----------------------------------------------------------------------------------------------------------------------- reach_column 3b/3d row 13)
# Allowed answers (the game's compact move fields, no shot): ONE walk (|n| <= 12), ONE jump (left/right, 8 columns), in either order, one or two actions.
# SOLVABILITY: PLANS lists every allowed answer (24 walks, 2 jumps, 2 x 24 x 2 walk+jump / jump+walk); the engine table of the real scene says which end alive in which column.
# A target is always a column that at least one plan reaches, so every question has a solution; ANY plan the engine confirms is right (the reference is just one of them).
# DROPS (documented decision): (1) target == start (staying); (2) a SINGLE WALK alone already solves it in the real scene (trivial); (3) NAIVE PLAN WORKS: any plan that reaches the
# target in the FLAT world (no terrain, no mines, no crates, the other worm far away = the 'arithmetic' plan) also works in the real scene, i.e. the answer does not change when the
# terrain / mines / water in between are removed. Kept: only targets where every arithmetic plan fails in the real scene (or none exists), so terrain, mines, water, blocks decide.
WALKS = [n for n in range(-E.WALK_MAX, E.WALK_MAX + 1) if n]
JUMPS = (1, -1)
PLANS = ([(("walk", n),) for n in WALKS] + [(("jump", j),) for j in JUMPS] +
         [(("walk", n), ("jump", j)) for n in WALKS for j in JUMPS] + [(("jump", j), ("walk", n)) for j in JUMPS for n in WALKS])
DIST_CUTS = (9, 15)           # distance rank: <9 -> 0, 9-14 -> 1, >=15 -> 2
REACH_BAND_CUTS = (1, 2)      # rank sum (distance 0-2 + obstacle kinds 0-4): <=1 easy, 2 medium, >=3 hard (tuned on the eligible pool: about 36/37/27 percent)


def reach_table(state, mover):
    """{final column: [plan, ...]} over all allowed plans that leave the mover alive."""
    t = {}
    for plan in PLANS:
        r = E.move_actions(state, mover, list(plan))
        if r["hp"] > 0: t.setdefault(r["x"], []).append((plan, r["flags"]))
    return t


def _path_kinds(sc, x0, x1):
    """Obstacle kinds on the way from x0 to x1 (columns between, plus the target): wall (step up > 3), drop (fall > 6), mine, water."""
    h, lo, hi, d = sc["heights"], min(x0, x1), max(x0, x1), 1 if x1 > x0 else -1
    kinds = set()
    for c in range(x0, x1, d):
        step = h[c + d] - h[c]
        if step > 3: kinds.add("wall")
        if -step > 6: kinds.add("drop")
    if any(lo <= m <= hi for m in sc["mines"]): kinds.add("mine")
    if any(h[c] == 0 for c in range(lo, hi + 1)): kinds.add("water")
    return kinds


def _reach_pool(sc, mover, real, flat, sx):
    """Every reachable column with its drop reason (None = eligible): stay / single_walk (trivial) / shortcut_naive_plan (an arithmetic flat-world plan also works here)."""
    pool = {}
    for X, lst in real.items():
        solset = {p for p, _ in lst}
        if X == sx: pool[X] = "stay"
        elif any(len(p) == 1 and p[0][0] == "walk" for p in solset): pool[X] = "single_walk"
        elif any(p in solset for p, _ in flat.get(X, ())): pool[X] = "shortcut_naive_plan"
        else: pool[X] = None
    return pool


def _reach_axes(sc, sx, X):
    kinds = _path_kinds(sc, sx, X)
    ranks = [rank(abs(X - sx), DIST_CUTS), len(kinds)]
    return kinds, ranks, ("easy" if sum(ranks) <= REACH_BAND_CUTS[0] else "medium" if sum(ranks) <= REACH_BAND_CUTS[1] else "hard")


def cand_reach_column(sc, rng):
    """Sample a mover, build the engine table of ALL allowed plans, pick a target among the columns that survive the drop rules (weight 1 + rank sum, so harder questions are not starved).
    The share of reachable columns dropped per rule is reported in `pool` (the generator sums it into the stats)."""
    mover = rng.randrange(2)
    wid, sx = E.IDS[mover], sc["start"][E.IDS[mover]]
    real = reach_table(E.make_state(sc), mover)
    flat = reach_table(_flat_world(sc, mover), mover)
    pool = _reach_pool(sc, mover, real, flat, sx)
    cnt = {k: sum(v == k for v in pool.values()) for k in ("stay", "single_walk", "shortcut_naive_plan")}
    cnt["reachable"], cnt["eligible"] = len(pool), sum(v is None for v in pool.values())
    elig = sorted(X for X, v in pool.items() if v is None)
    if not elig: return {"drop": "no_eligible_target", "tests": {}, "pool": cnt}
    w = [1 + sum(_reach_axes(sc, sx, X)[1]) for X in elig]
    X = rng.choices(elig, weights=w)[0]
    lst = real[X]
    sols = sorted(lst, key=lambda pf: (len(pf[0]), rng.random()))
    ref, ref_flags = sols[0]
    kinds, ranks, band = _reach_axes(sc, sx, X)
    cand = {"family": "reach_column", "params": {"mover": wid, "target": X, "reference": E.compact_moves(ref)},
            "truth": {"target": X, "solutions": sorted(E.compact_moves(p) for p, _ in lst)},
            "axes": {"dist": abs(X - sx), "obstacles": sorted(kinds), "n_solutions": len(lst), "ref_flags": sorted(ref_flags), "ranks": ranks},
            "band": band, "tests": {}, "drop": None, "baselines": {}, "pool": cnt, "answer": E.compact_moves(ref)}
    cand["tol"] = dict(tol_for("reach_column"), target=X, mover=wid)
    cand["prompt"] = PR.q_reach_column(sc, cand["params"])
    return cand


BUILDERS = {"shot_landing": cand_shot_landing, "damage": cand_damage, "move_outcome": cand_move_outcome, "hit_column": cand_hit_column, "reach_column": cand_reach_column}
