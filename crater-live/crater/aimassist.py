"""Opt-in aim-assist for the shot benchmark (variant "aimassist").

The model names a weapon and an enemy worm; the simulator searches angle, power, fuse, direction and timer for that
weapon and plays the aim that does the most damage to THAT worm (own-team damage counts 1.5x against it, as in the
oracle). It never moves or jumps. Weapons with no aim (teleport, skip) are passed through as they are.
"""
from __future__ import annotations

import json
import re

from .oracle import OWN_WEIGHT
from .sim import BEETLE_TIMER, BLASTS, THROWN, W, State, apply_action, fly, jump, validate, walk

_JSON = re.compile(r"\{[^{}]*\}")


def _gain(state: State, act: dict, victim: str) -> float:
    s = state.copy()
    ev = apply_action(s, act)
    mine = "AB"[state.team]
    d = ev.get("damage", {})
    return d.get(victim, 0) - OWN_WEIGHT * sum(v for k, v in d.items() if k.startswith(mine))


def _named(state: State, raw: dict):
    enemies = state.alive(1 - state.team)
    t = raw.get("target")
    if isinstance(t, str):
        for e in enemies:
            if e.id.upper() == t.strip().upper():
                return e
    if isinstance(t, (int, float)) and enemies:
        return min(enemies, key=lambda e: abs(e.x - t))
    return None


def assist(state: State, text: str):
    """Returns (action, info). info = {"target": id or None}. The action is a validated, scorable action."""
    found = _JSON.findall(text) if isinstance(text, str) else []
    if not found:
        return {"weapon": "skip", "invalid": "no JSON object in the answer"}, {"target": None}
    try:
        raw = json.loads(found[-1])
    except ValueError:
        return {"weapon": "skip", "invalid": "JSON does not parse"}, {"target": None}
    if not isinstance(raw, dict):
        return {"weapon": "skip", "invalid": "action is not an object"}, {"target": None}
    plan = raw.get("plan") if isinstance(raw.get("plan"), str) else None
    weapon = raw.get("weapon")
    victim = _named(state, raw)
    info = {"target": victim.id if victim else None}

    def done(act):
        out = validate(state, act)
        if plan:
            out["plan"] = plan[:300]
        return out, info
    if weapon in ("teleport", "skip", None) or weapon not in BLASTS and weapon not in ("beetle", "airstrike", "punch"):
        return done({"weapon": weapon}) if weapon == "skip" else done(raw)
    if victim is None:
        return done({"weapon": "skip"}) if False else ({"weapon": "skip", "invalid": "no such enemy worm"}, info)
    probe = validate(state, {"weapon": weapon, **({"angle": 90, "power": 50} if weapon in ("bazooka", *THROWN) else {}),
                             **({"fuse": 3} if weapon in THROWN else {}), **({"dir": "left"} if weapon in ("beetle", "punch") else {}),
                             **({"timer": 3} if weapon == "beetle" else {}), **({"target": 0} if weapon == "airstrike" else {})})
    if probe.get("invalid"):
        return probe, info
    pre = {}
    if isinstance(raw.get("move"), int) and not isinstance(raw.get("move"), bool) and raw["move"]:
        pre["move"] = raw["move"]
    if isinstance(raw.get("jump"), str):
        pre["jump"] = raw["jump"]
    base = state
    if pre:
        v = validate(state, {"weapon": "skip", **pre})
        pre = {k: v[k] for k in ("move", "jump") if k in v}
        base = state.copy()
        blank = {"damage": {}, "kills": [], "drowned": []}
        if pre.get("move"):
            walk(base, base.active(), pre["move"], blank)
        if pre.get("jump"):
            kind, side = pre["jump"].split("-")
            jump(base, base.active(), kind, 1 if side == "right" else -1, blank)
        if base.active() is None or not base.active().alive:
            base, pre = state, {}
    me = base.active()
    best = [-1e9, {"weapon": weapon, **pre}]

    def consider(act):
        g = _gain(state, {**pre, **act}, victim.id)
        if g > best[0]:
            best[:] = [g, act]
    near = lambda x: abs(x - (victim.x + 0.5)) <= BLASTS[weapon]["radius"] + (9 if weapon == "cluster" else 1) if weapon in BLASTS else True
    if weapon == "bazooka" or weapon in THROWN:
        fuses = (3,) if weapon == "bazooka" else (2, 3, 4)
        angles = range(0, 181, 5 if weapon == "bazooka" else 10)
        powers = range(10, 101, 10 if weapon == "bazooka" else 20)

        def sweep(cands):
            for a, p, f in cands:
                x, _, out = fly(base, me, a, p, weapon, f)
                if out in ("out", "timeout") or not near(x):
                    continue
                consider({"weapon": weapon, "angle": a, "power": p, **({"fuse": f} if weapon in THROWN else {})})
        sweep((a, p, f) for a in angles for p in powers for f in fuses)
        if best[0] > -1e9:
            b = best[1]
            sweep((a, p, b.get("fuse", 3)) for a in range(max(0, b["angle"] - 5), min(180, b["angle"] + 5) + 1)
                  for p in range(max(1, b["power"] - 10), min(100, b["power"] + 10) + 1, 2))
    elif weapon == "beetle":
        for d in ("left", "right"):
            for t in range(BEETLE_TIMER[0], BEETLE_TIMER[1] + 1):
                consider({"weapon": "beetle", "dir": d, "timer": t})
    elif weapon == "airstrike":
        for t in range(max(0, victim.x - 12), min(W - 1, victim.x + 12) + 1):
            consider({"weapon": "airstrike", "target": t})
    elif weapon == "punch":
        for d in ("left", "right"):
            consider({"weapon": "punch", "dir": d})
    if best[0] <= -1e9:                     # no aim of this weapon reaches the named worm from here: a plain skip
        return done({"weapon": "skip"})
    return done({**pre, **best[1]})
