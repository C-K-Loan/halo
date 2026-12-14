"""Search-based oracle: tries many shots through the simulator and keeps the best.

It is a strong one-turn player, not a perfect one: it looks one turn ahead on a
grid of shots and refines the best. `value` is the yardstick every other player
is scored against in the shot suite.
"""
from __future__ import annotations

import random

from .sim import (BEETLE_TIMER, BLASTS, JUMP_CHOICES, MOVE_MAX, THROWN, W, WEAPONS, State, apply_action,
                  beetle_path, fly, jump, walk)

KILL_BONUS = 30
OWN_WEIGHT = 1.5
# Scarce weapons are only picked when they beat the free options by this much. The value reported is not reduced.
RESERVE = {"airstrike": 8, "bouncer": 8, "beetle": 8, "cluster": 5, "grenade": 2}
COMBO_MIN_DAMAGE = 10   # a combo has to actually hurt
COMBO_VALUE = 12        # the showman's exchange rate: one combo point is worth this much damage


def value(before: State, after: State, team: int) -> float:
    """How good a turn was for `team`: enemy HP removed minus own HP lost."""
    v = 0.0
    for b, a in zip(before.worms, after.worms):
        lost = b.hp - a.hp
        if lost <= 0:
            continue
        dead = a.hp <= 0
        if b.team == team:
            v -= OWN_WEIGHT * lost + (KILL_BONUS * OWN_WEIGHT if dead else 0)
        else:
            v += lost + (KILL_BONUS if dead else 0)
    return v


def combo_points(ev: dict, team: int) -> int:
    """Style points for one turn. Zero for a plain hit; chains, multi-hits and knock-on effects score.

      2 x depth  for every barrel or mine set off (a link further down the chain is worth more)
      2          for every enemy hit beyond the first
      3 / 2 / 2  for every enemy drowned / dropped off a ledge / set on fire
      2          for every enemy shoved 3 columns or more
      2          for every kill, once anything above has scored
    A turn scores nothing if it takes less than COMBO_MIN_DAMAGE HP off the enemy, or costs your own team more
    HP than the enemy."""
    mine = "AB"[team]
    foe = lambda ids: [i for i in ids if not i.startswith(mine)]
    dmg = ev.get("damage", {})
    if sum(v for k, v in dmg.items() if k.startswith(mine)) > sum(v for k, v in dmg.items() if not k.startswith(mine)):
        return 0
    pts = 2 * sum(c[3] for c in ev.get("chain", []) if c[3] > 0 and c[2] in ("barrel", "mine"))
    pts += 2 * max(0, len(foe(dmg)) - 1)
    pts += 3 * len(foe(ev.get("drowned", []))) + 2 * len(foe(ev.get("fell", []))) + 2 * len(foe(ev.get("burned", [])))
    pts += 2 * len([1 for i, a, b in ev.get("shoved", []) if not i.startswith(mine) and abs(a - b) >= 3])
    if sum(v for k, v in dmg.items() if not k.startswith(mine)) < COMBO_MIN_DAMAGE:
        return 0                                   # fireworks that barely touch anybody are not a combo
    return pts + (2 * len(foe(ev.get("kills", []))) if pts else 0)


def evaluate(state: State, action: dict, combo: bool = False):
    """Value of playing `action` (already validated) in `state`. With combo=True returns (value, combo points)."""
    s = state.copy()
    ev = apply_action(s, action)
    v = value(state, s, state.team)
    return (v, combo_points(ev, state.team)) if combo else v


def _targets(state: State):
    return [w.x + 0.5 for w in state.alive()] + [x + 0.5 for x in state.barrels + state.mines]


def best_action(state: State, moves=(0, -MOVE_MAX, MOVE_MAX, -3, 3), refine: bool = True,
                use_special: bool = True, style: float = 0.0, trace=None, allowed=None):
    """Returns (value, action). Value 0 with a skip means nothing useful was found.
    `style` > 0 makes it a showman: each combo point counts as that much damage when choosing."""
    me = state.active()
    best = [0.0, 0.0, {"weapon": "skip"}]          # selection score, true value, action
    if me is None:
        return 0.0, best[2]
    ammo = state.ammo[state.team]
    in_set = (lambda w: True) if allowed is None else (lambda w: w in allowed)      # opt-in weapon set (crater.weaponset); None = every weapon, as before

    def consider(act):
        if style:
            v, c = evaluate(state, act, combo=True)
            score = v + style * c
        else:
            v = score = evaluate(state, act)
        score -= RESERVE.get(act["weapon"], 0)
        if trace is not None:                       # opt-in: every action the search evaluated, with its true value (map-archetype analysis)
            trace.append((v, dict(act)))
        if score > best[0]:
            best[:] = [score, v, act]

    def shots(base, pre, cands):
        w = base.active()
        if w is None or not w.alive:
            return
        marks = _targets(base)
        for weapon, angle, power, fuse in cands:
            x, _, outcome = fly(base, w, angle, power, weapon, fuse)
            pad = BLASTS[weapon]["radius"] + (9 if weapon == "cluster" else 1)
            if outcome in ("out", "timeout") or not any(abs(m - x) <= pad for m in marks):
                continue
            act = {"weapon": weapon, "angle": angle, "power": power, **pre}
            if weapon in THROWN:
                act["fuse"] = fuse
            consider(act)

    def bases():
        """Positions the worm can shoot from: (state copy after moving, the move fields)."""
        for move in moves:
            base = state.copy()
            if move:
                ev = {"damage": {}, "kills": [], "drowned": []}
                walk(base, base.active(), move, ev)
                if ev["damage"] or base.active().x == me.x or base.mines != state.mines:
                    continue                      # walking hurt us, was blocked, or would trip a mine
            yield base, ({"move": move} if move else {})
        if use_special:
            for j in JUMP_CHOICES:
                base = state.copy()
                ev = {"damage": {}, "kills": [], "drowned": []}
                kind, side = j.split("-")
                jump(base, base.active(), kind, 1 if side == "right" else -1, ev)
                w = base.active()
                if ev["damage"] or w.x == me.x or any(abs(w.x - m) <= 1 for m in base.mines):
                    continue
                yield base, {"jump": j}

    for base, pre in bases():
        jumped = "jump" in pre
        cands = [("bazooka", a, p, 3) for a in range(5, 180, 10 if jumped else 5) for p in range(10, 101, 10)] if in_set("bazooka") else []
        thrown = [t for t in (("grenade",) + (("cluster", "bouncer") if use_special else ())) if ammo.get(t, 0) > 0 and in_set(t)]
        if not jumped:
            for t in thrown:
                cands += [(t, a, p, f) for a in range(10, 180, 10) for p in range(20, 101, 20) for f in (2, 3, 4)]
        shots(base, pre, cands)
        if use_special and not jumped:
            w = base.active()
            if ammo.get("beetle", 0) > 0 and in_set("beetle"):
                for d in ("left", "right"):
                    for t in range(BEETLE_TIMER[0], BEETLE_TIMER[1] + 1):
                        cols, ok = beetle_path(base, w.x, 1 if d == "right" else -1, t)
                        if ok and any(abs(m - cols[-1]) <= 7 for m in _targets(base)):
                            consider({"weapon": "beetle", "dir": d, "timer": t, **pre})
            for d in ("left", "right"):
                if in_set("punch") and any(o is not w and 0 < (o.x - w.x) * (1 if d == "right" else -1) <= 2 for o in base.alive()):
                    consider({"weapon": "punch", "dir": d, **pre})
    if use_special and ammo.get("airstrike", 0) > 0 and in_set("airstrike"):
        for enemy in state.alive(1 - state.team):
            for off in (-2, 0, 2):
                t = enemy.x + off - round(state.wind * 0.3)
                if 0 <= t < W:
                    consider({"weapon": "airstrike", "target": t})
    act = best[2]
    if refine and act["weapon"] in ("bazooka", "grenade", "cluster", "bouncer"):
        base = state.copy()
        blank = {"damage": {}, "kills": [], "drowned": []}
        if act.get("move"):
            walk(base, base.active(), act["move"], blank)
        if act.get("jump"):
            kind, side = act["jump"].split("-")
            jump(base, base.active(), kind, 1 if side == "right" else -1, blank)
        pre = {k: act[k] for k in ("move", "jump") if k in act}
        shots(base, pre, [(act["weapon"], a, p, act.get("fuse", 3))
                          for a in range(max(0, act["angle"] - 4), min(180, act["angle"] + 4) + 1)
                          for p in range(max(1, act["power"] - 8), min(100, act["power"] + 8) + 1, 2)])
    return best[1], best[2]


def noisy(action: dict, rng: random.Random, angle_sd: float, power_sd: float) -> dict:
    """A human-like miss: jitter the aim of a ballistic shot."""
    if action["weapon"] not in ("bazooka", "grenade", "cluster", "bouncer"):
        return action
    out = dict(action)
    out["angle"] = min(180, max(0, round(action["angle"] + rng.gauss(0, angle_sd))))
    out["power"] = min(100, max(1, round(action["power"] + rng.gauss(0, power_sd))))
    return out
