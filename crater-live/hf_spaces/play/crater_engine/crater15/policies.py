"""Bot policies for Crater 1.5 (from results/micro/par.py, the prototype): `naive` = the plain oracle (enemy stays put),
`robust` = the predictor 'fix' (predict the enemy's move with the naive oracle on its own view, weight its reachable positions, dodge its predicted
impact). Both return a validated-shape action (never skip: a bot with no shot gets a plain fallback shot, flagged in the record by the caller)."""
from __future__ import annotations
import math, random
from . import par_sim as P
from crater import oracle
from crater.sim import BLASTS, THROWN, fly, jump, walk
from .par_sim import view

MOVES = (0, -P.WALK, P.WALK, -3, 3)
ALLOWED = P.ALLOWED


def naive(s, t):
    v, a = oracle.best_action(view(s, t), moves=MOVES, refine=True, use_special=True, allowed=ALLOWED); return dict(a)

def reach(v, t):
    """(final x, pre) for the worm of team t over the oracle's move set (stay included)"""
    me = v.worms[t]; out = [(me.x, {})]
    for m in MOVES:
        if not m: continue
        c = v.copy(); ev = {"damage": {}, "kills": [], "drowned": []}; walk(c, c.worms[t], m, ev)
        if ev["damage"] or c.worms[t].x == me.x or c.mines != v.mines: continue
        out.append((c.worms[t].x, {"move": m}))
    for j in P.JUMP_CHOICES:
        c = v.copy(); ev = {"damage": {}, "kills": [], "drowned": []}; k, sd = j.split("-"); jump(c, c.worms[t], k, 1 if sd == "right" else -1, ev)
        if ev["damage"] or c.worms[t].x == me.x or any(abs(c.worms[t].x - m) <= 1 for m in c.mines): continue
        out.append((c.worms[t].x, {"jump": j}))
    return out

def dmg(h, cx, cy, kind, x):
    sp = BLASTS[kind]; d = math.hypot(x + 0.5 - cx, h[x] + 1.0 - cy)
    return max(1, round(sp["damage"] * (1 - d / sp["radius"]))) if d < sp["radius"] else 0

def pen(d, hp): return 1.5 * (min(d, hp) + (30 if d >= hp else 0)) if d else 0.0
def gain(d, hp): return (min(d, hp) + (30 if d >= hp else 0)) if d else 0.0

def robust(s, t):
    v = view(s, t); me = v.worms[t]; op = v.worms[1 - t]; h = v.heights
    # predicted opponent = naive oracle on its own view
    vo = view(s, 1 - t); oa = naive(s, 1 - t); opp_pos = {x: 0.0 for x, _ in reach(vo, 1 - t)}
    qx, imp = op.x, None
    if oa["weapon"] in ("bazooka", "grenade"):
        c = vo.copy(); ev = {"damage": {}, "kills": [], "drowned": []}
        if oa.get("move"): walk(c, c.worms[1 - t], oa["move"], ev)
        if oa.get("jump"): k, sd = oa["jump"].split("-"); jump(c, c.worms[1 - t], k, 1 if sd == "right" else -1, ev)
        qx = c.worms[1 - t].x
        x, y, out = fly(c, c.worms[1 - t], oa["angle"], oa["power"], oa["weapon"], oa.get("fuse", 3))
        if out in ("ground", "worm", "fuse"): imp = (x, y, oa["weapon"])
    else: qx = op.x
    opp_pos.setdefault(qx, 0.0)
    rest = [x for x in opp_pos if x != qx]
    for x in opp_pos: opp_pos[x] = (0.5 / len(rest)) if rest and x != qx else (0.5 if rest else 1.0)
    ammo = v.ammo[t]; best = [0.0, {"weapon": "skip"}]
    def consider(score, act):
        if score > best[0]: best[:] = [score, act]
    def evalshot(base, bw, pre, weapon, a, p, f, risk):
        x, y, out = fly(base, bw, a, p, weapon, f)
        if out in ("out", "timeout"): return None
        pad = BLASTS[weapon]["radius"] + 1
        if not any(abs(q + 0.5 - x) <= pad for q in opp_pos): return None
        e = sum(w8 * gain(dmg(h, x, y, weapon, q), op.hp) for q, w8 in opp_pos.items())
        sc = e - pen(dmg(h, x, y, weapon, bw.x), me.hp) - risk - (2 if weapon == "grenade" else 0)
        act = {"weapon": weapon, "angle": a, "power": p, **pre}
        if weapon in THROWN: act["fuse"] = f
        return sc, act
    bases = []
    for x, pre in reach(v, t):
        c = v.copy()
        if pre.get("move"): walk(c, c.worms[t], pre["move"], {"damage": {}, "kills": [], "drowned": []})
        if pre.get("jump"): k, sd = pre["jump"].split("-"); jump(c, c.worms[t], k, 1 if sd == "right" else -1, {"damage": {}, "kills": [], "drowned": []})
        bases.append((c, pre))
    for c, pre in bases:
        bw = c.worms[t]; jumped = "jump" in pre
        risk = pen(dmg(h, imp[0], imp[1], imp[2], bw.x), me.hp) if imp else 0.0
        cands = [("bazooka", a, p, 3) for a in range(5, 180, 10 if jumped else 5) for p in range(10, 101, 10)]
        if not jumped and ammo.get("grenade", 0) > 0: cands += [("grenade", a, p, f) for a in range(10, 180, 10) for p in range(20, 101, 20) for f in (2, 3, 4)]
        top = [-1e9, None, None]
        for wp, a, p, f in cands:
            r = evalshot(c, bw, pre, wp, a, p, f, risk)
            if r:
                if r[0] > top[0]: top = [r[0], r[1], (c, bw, pre, risk)]
        if top[1]:
            a0 = top[1]; sc = top[0]; act = a0
            for a in range(max(0, a0["angle"] - 4), min(180, a0["angle"] + 4) + 1):
                for p in range(max(1, a0["power"] - 8), min(100, a0["power"] + 8) + 1, 2):
                    r = evalshot(c, bw, pre, a0["weapon"], a, p, a0.get("fuse", 3), risk)
                    if r and r[0] > sc: sc, act = r
            consider(sc, act)
        elif risk == 0.0 and not best[1].get("angle") and False: pass
    return dict(best[1])



def fallback(s, t):
    """No useful shot found: a plain bazooka lob towards the enemy (skip is not a legal move)."""
    me, op = s.worms[t], s.worms[1 - t]
    return {"weapon": "bazooka", "angle": 45 if op.x >= me.x else 135, "power": 60}


def _solo_to_shot(s, t, kinds, a):
    """A copy of the state with worm t after the actions of `a` named in `kinds` (walk/jump, in that order), enemy ignored: where it shoots from."""
    c = s.copy(); ev = {"damage": {}, "kills": [], "drowned": []}; w = c.worms[t]; c.worms[1 - t].hp = 0
    for k in kinds:
        if k == "walk" and a.get("move"): walk(c, w, a["move"], ev)
        if k == "jump" and a.get("jump"): kk, sd = a["jump"].split("-"); jump(c, w, kk, 1 if sd == "right" else -1, ev)
    c.worms[1 - t].hp = s.worms[1 - t].hp
    return c


def _aim_from(s, t, c):
    """Best plain shot (no move) for worm t standing as in state c; fallback shot if none."""
    v, a = oracle.best_action(view(c, t), moves=(0,), refine=True, use_special=False, allowed=ALLOWED)
    a = dict(a); a.pop("move", None); a.pop("jump", None)
    return a if a.get("weapon") in ALLOWED else fallback(c, t)


def choose_ordered(policy, s, t, mode, noise=0.0, rng=None):
    """Order-aware bots. mode: 'fixed' = move-then-shoot written out (walk, jump, shot), 'random' = a random order of the actions the base policy
    wants, the shot is re-aimed from where the worm will really stand when it fires (oracle, no move), 'scoot' = shoot first from the start position, then
    walk/jump to the reachable column farthest from the enemy. -> (action with 'order', flags)"""
    with P.rules():
        base, flags = choose(policy, s, t, 0.0, None)
        me, op = s.worms[t], s.worms[1 - t]
        if mode == "scoot":
            a = _aim_from(s, t, s); flags.append("shoot first, then scoot")
            far = max(reach(view(s, t), t), key=lambda r: abs(r[0] - op.x))
            order = ["shot"]
            if far[1]: a.update(far[1]); order.append("walk" if "move" in far[1] else "jump")
            a = oracle.noisy(a, rng, noise, noise) if noise and rng is not None else a
            a["order"] = order; return a, flags
        kinds = [k for k, f in (("walk", "move"), ("jump", "jump")) if base.get(f)] + ["shot"]
        if mode == "random": (rng or random).shuffle(kinds); flags.append("random order")
        before = [k for k in kinds[:kinds.index("shot")]]
        a = dict(base)
        if before != [k for k in kinds if k != "shot"] or set(before) != {k for k in kinds if k != "shot"}:     # not all moves precede the shot: aim from the real spot
            a = dict(_aim_from(s, t, _solo_to_shot(s, t, before, base)), **{f: base[f] for f in ("move", "jump") if base.get(f)}); flags.append("re-aimed for the order")
        if noise and rng is not None: a = oracle.noisy(a, rng, noise, noise); flags.append(f"aim noise sd {noise:g}")
        a["order"] = kinds; return a, flags


def choose(policy, s, t, noise=0.0, rng=None):
    """policy 'naive' | 'robust'; noise = aim sd (degrees and power points) as oracle.noisy. -> (action, flags)"""
    with P.rules():
        a = (naive if policy == "naive" else robust)(s, t)
        flags = []
        if a.get("weapon") not in ALLOWED: a = fallback(s, t); flags.append("fallback shot (policy found none)")
        if noise and rng is not None: a = oracle.noisy(a, rng, noise, noise); flags.append(f"aim noise sd {noise:g}")
        return a, flags
