"""Weapon sets (opt-in; None = the full game, today's behaviour, byte for byte).

A weapon set restricts the game to some weapons: the rules text lists only them, the AMMO line shows only them, limited weapons outside the
set have 0 ammo, an action with any other weapon is INVALID (counts as skip), and the oracle searches only inside the set. "skip" is always allowed.
Ladder (research/experiments/24-weapon-ladder.md): W1 bazooka; W2 + grenade; W3 + teleport; W4 + bouncer; W5 + airstrike; W8 = the full game (None).
Custom sets: a comma list, e.g. "bazooka,grenade,bouncer"."""
from __future__ import annotations

FULL = ("bazooka", "grenade", "cluster", "bouncer", "beetle", "airstrike", "punch", "teleport")
LADDER = {"W1": ("bazooka",), "W2": ("bazooka", "grenade"), "W3": ("bazooka", "grenade", "teleport"),
          "W4": ("bazooka", "grenade", "teleport", "bouncer"), "W5": ("bazooka", "grenade", "teleport", "bouncer", "airstrike"), "W8": None}
SIMPLE = ("bazooka", "grenade", "bouncer")          # research's simple-set pick (teleport separate)


def resolve(spec):
    """None / '' / 'W8' / 'full' -> None (the full game). 'W1'..'W5' -> the ladder tuple. 'a,b,c' or a list -> that tuple (validated)."""
    if spec is None or spec == "" or spec in ("W8", "full"):
        return None
    if isinstance(spec, str) and spec in LADDER:
        return LADDER[spec]
    names = tuple(x.strip() for x in (spec.split(",") if isinstance(spec, str) else spec) if str(x).strip())
    bad = [n for n in names if n not in FULL]
    if bad or not names:
        raise ValueError(f"unknown weapon set {spec!r} (bad: {bad})")
    return None if set(names) == set(FULL) else tuple(n for n in FULL if n in names)


def tag(allowed) -> str:
    """Short label for file names and result rows ('W8' for the full game)."""
    if allowed is None:
        return "W8"
    for k, v in LADDER.items():
        if v is not None and tuple(v) == tuple(allowed):
            return k
    return "+".join(allowed)


def restrict_ammo(state, allowed) -> None:
    """In place: limited weapons outside the set get 0 ammo (bazooka, punch and skip are unlimited: they are refused by check())."""
    if allowed is None:
        return
    for bag in state.ammo:
        for name in list(bag):
            if name not in allowed:
                bag[name] = 0


def check(action, allowed):
    """None if the action is inside the set, else the reason string. skip is always fine."""
    if allowed is None or not isinstance(action, dict):
        return None
    w = action.get("weapon")
    return None if w == "skip" or w in allowed else f"weapon {w!r} is not in play"
