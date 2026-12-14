"""Hand-made maps (map editor backend). CPU only; nothing here changes sim.py, seeds or any existing behaviour.

SPEC (a JSON object):
  name         str, required, 1-40 chars [A-Za-z0-9 _.-], starting with a letter or digit (unique among `existing_names`)
  description  str, optional (<= 500 chars)
  tags         list of str, optional (free labels, each [a-z0-9:_-]{1,30}, <= 12)
  kind         optional, default "custom". One of "custom", "hills", "valley", "ridge", "islands", "steps", "canyon", "cells".
               "cells" = enclosed cells (walls >= CELL_WALL_H-2 high): tags/sampler treat it as `enclosed`.
  width        optional, must equal sim.W (120)
  terrain      ground height per column, heights 0..MAX_H (0 = water). One of
                 [h0, ..., h119]                                   full list (length 120)
                 {"points": [[x, h], ...]}                         linear between points, flat beyond the ends (x ascending)
                 {"segments": [{"from": a, "to": b, "h": h}, ...]} flat runs a..b inclusive; must cover 0..119 exactly once
                 {"rle": [[h, count], ...]}                        run-length; counts sum to 120
  worms        [{"team": 0|1, "x": col, "id": "A1" (optional), "hp": 1..100 (optional)}], 1-4 per team, both teams present.
               List order is kept (it is the State order); ids default to A1,A2,.. / B1,B2,.. in list order.
  objects      {"barrels": [x...], "mines": [x...], "crates": [x...]}  optional, columns on land
  wind         int -10..10, optional. The wind of TURN 0 (later turns follow sim.wind_for like every match). Realised through the seed:
               if no "seed" is given, the first seed >= CUSTOM_SEED_BASE whose turn-0 wind equals it is used.
  seed         optional int (exact round trips of sim.new_match states); if wind is also given it must agree with wind_for(seed, 0)
  gravity      optional float 1..30 (default 10)
  max_turns    optional int 2..200 (default 48)
  weapon_set   optional (crater.weaponset: "W1".."W5", "a,b,c" or list); default the full game

FUNCTIONS
  validate(spec, existing_names=()) -> {"ok": bool, "problems": [str], "warnings": [str]}
  from_spec(spec) -> sim.State   (full ammo, turn 0; raises ValueError listing the problems if the spec is invalid)
  to_spec(state, name=..., ...) -> spec  (inverse; from_spec(to_spec(s)).to_dict() == s.to_dict() for turn-0 states)
  describe(spec, deep=True) -> facts for the gallery
  to_position(spec) -> position dict in the shots/gallery format (+ "sample" = the maps-page drawing dict)
Custom maps are NOT used for training or evaluation."""
from __future__ import annotations

import re
import zlib

from .sim import (BLASTS, CELL_WALL_H, CELL_WALL_W, EXTRA_KINDS, MAP_KINDS, MAX_TURNS, MINE_TRIGGER, START_HP, TEAM_NAMES, WEAPONS, W,
                  GRAV, State, Worm, wind_for)

MAX_H = 64
CUSTOM_SEED_BASE = 2_000_000_000          # far above every suite seed (suite * 100003 + k stays below 1.1e9)
KINDS = ("custom",) + MAP_KINDS + EXTRA_KINDS + ("pillars",)   # "pillars" = T8, opt-in (crater/pillars.py)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,39}$")
TAG_RE = re.compile(r"^[a-z0-9:_\-]{1,30}$")
MIN_X, MAX_X = 2, W - 3
MAX_PER_TEAM = 4


# ---- terrain forms ---------------------------------------------------------
def expand_terrain(t) -> list:
    """Any terrain form -> list of W ints. Raises ValueError with a readable message."""
    if isinstance(t, list):
        return list(t)
    if not isinstance(t, dict) or len(t) != 1:
        raise ValueError("terrain must be a list of 120 heights or one of {points}, {segments}, {rle}")
    form, v = next(iter(t.items()))
    if form == "points":
        pts = [(p[0], p[1]) for p in v]
        if len(pts) < 1 or any(not isinstance(a, int) or not isinstance(b, (int, float)) for a, b in pts):
            raise ValueError("terrain.points needs [[x, h], ...] with integer x")
        if [a for a, _ in pts] != sorted({a for a, _ in pts}):
            raise ValueError("terrain.points x must be strictly ascending")
        out = []
        for c in range(W):
            if c <= pts[0][0]:
                out.append(pts[0][1])
            elif c >= pts[-1][0]:
                out.append(pts[-1][1])
            else:
                j = next(i for i in range(1, len(pts)) if pts[i][0] >= c)
                (x0, h0), (x1, h1) = pts[j - 1], pts[j]
                out.append(h0 + (h1 - h0) * (c - x0) / (x1 - x0))
        return [int(round(h)) for h in out]
    if form == "segments":
        out = [None] * W
        for s in v:
            a, b, h = s.get("from"), s.get("to"), s.get("h")
            if not all(isinstance(x, int) for x in (a, b, h)) or not 0 <= a <= b < W:
                raise ValueError(f"bad segment {s!r}: needs integer from <= to within 0..{W - 1} and integer h")
            for c in range(a, b + 1):
                if out[c] is not None:
                    raise ValueError(f"segments overlap at column {c}")
                out[c] = h
        if None in out:
            raise ValueError(f"segments leave column {out.index(None)} uncovered (must cover 0..{W - 1})")
        return out
    if form == "rle":
        out = []
        for h, n in v:
            if not isinstance(n, int) or n < 1:
                raise ValueError("terrain.rle counts must be positive integers")
            out += [h] * n
        if len(out) != W:
            raise ValueError(f"terrain.rle covers {len(out)} columns, need {W}")
        return out
    raise ValueError(f"unknown terrain form {form!r}")


def _isint(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _walls(h) -> list:
    """Runs of wall columns (>= CELL_WALL_H - 2), as (a, b) pairs, at least CELL_WALL_W wide."""
    runs, c = [], 0
    while c < W:
        if h[c] >= CELL_WALL_H - 2:
            d = c
            while d + 1 < W and h[d + 1] >= CELL_WALL_H - 2:
                d += 1
            if d - c + 1 >= CELL_WALL_W:
                runs.append((c, d))
            c = d
        c += 1
    return runs


def _cell_of(x: int, walls: list) -> int:
    return sum(1 for a, b in walls if b < x)


# ---- validate --------------------------------------------------------------
def _worms_of(spec) -> list:
    """[(id, team, x, hp)] with default ids filled in; only call on a structurally valid worms list."""
    seen = {0: 0, 1: 0}
    out = []
    for w in spec["worms"]:
        t = w["team"]
        seen[t] += 1
        out.append((w.get("id") or f"{TEAM_NAMES[t]}{seen[t]}", t, w["x"], w.get("hp", START_HP)))
    return out


def validate(spec, existing_names=()) -> dict:
    P, Wn = [], []
    if not isinstance(spec, dict):
        return {"ok": False, "problems": ["spec must be a JSON object"], "warnings": []}
    name = spec.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        P.append("name: 1-40 characters from letters, digits, space, _ . -, starting with a letter or digit")
    elif name in set(existing_names):
        P.append(f"name: {name!r} is already used by another custom map")
    if not isinstance(spec.get("description", ""), str) or len(spec.get("description", "")) > 500:
        P.append("description: text of at most 500 characters")
    tg = spec.get("tags", [])
    if not isinstance(tg, list) or len(tg) > 12 or any(not isinstance(x, str) or not TAG_RE.match(x) for x in tg):
        P.append("tags: at most 12 labels, each 1-30 characters from a-z 0-9 : _ -")
    if spec.get("kind", "custom") not in KINDS:
        P.append(f"kind: one of {', '.join(KINDS)}")
    if spec.get("width", W) != W:
        P.append(f"width: must be {W}")
    h = None
    if "terrain" not in spec:
        P.append("terrain: missing")
    else:
        try:
            h = expand_terrain(spec["terrain"])
        except (ValueError, TypeError, KeyError, IndexError) as e:
            P.append(f"terrain: {e}")
        if h is not None:
            if len(h) != W:
                P.append(f"terrain: {len(h)} heights, need {W}")
                h = None
            elif any(not _isint(v) or not 0 <= v <= MAX_H for v in h):
                P.append(f"terrain: every height must be an integer 0..{MAX_H} (0 = water)")
                h = None
    wind = spec.get("wind")
    if wind is not None and (not _isint(wind) or not -10 <= wind <= 10):
        P.append("wind: integer -10..10")
    if "seed" in spec and not _isint(spec["seed"]):
        P.append("seed: integer")
    elif _isint(wind) and -10 <= wind <= 10 and "seed" in spec and wind_for(spec["seed"], 0) != wind:
        P.append(f"wind: {wind} does not match seed {spec['seed']} (turn-0 wind is {wind_for(spec['seed'], 0)}); drop one of them")
    g = spec.get("gravity")
    if g is not None and (isinstance(g, bool) or not isinstance(g, (int, float)) or not 1 <= g <= 30):
        P.append("gravity: number 1..30")
    mt = spec.get("max_turns")
    if mt is not None and (not _isint(mt) or not 2 <= mt <= 200):
        P.append("max_turns: integer 2..200")
    if spec.get("weapon_set") not in (None, ""):
        from .weaponset import resolve
        try:
            resolve(spec["weapon_set"])
        except (ValueError, TypeError, AttributeError) as e:
            P.append(f"weapon_set: {e}")
    # worms
    ws = spec.get("worms")
    worm_ok = isinstance(ws, list) and ws and all(isinstance(w, dict) and w.get("team") in (0, 1) and _isint(w.get("x")) for w in ws)
    if not worm_ok:
        P.append("worms: a list of {team: 0|1, x: column, id?, hp?}")
    else:
        teams = [sum(w["team"] == t for w in ws) for t in (0, 1)]
        for t in (0, 1):
            if teams[t] == 0:
                P.append(f"worms: team {TEAM_NAMES[t]} has no worm (both teams are needed)")
            if teams[t] > MAX_PER_TEAM:
                P.append(f"worms: at most {MAX_PER_TEAM} worms per team")
        if teams[0] and teams[1] and teams != [3, 3]:
            Wn.append(f"{teams[0]} vs {teams[1]} worms: prompts, probes and baselines were built for 3 vs 3")
        ids = [i for i, *_ in _worms_of(spec)]
        for w, (wid, t, x, hp) in zip(ws, _worms_of(spec)):
            if not re.match(rf"^{TEAM_NAMES[t]}[1-9]$", str(wid)):
                P.append(f"worm {wid!r}: id must be {TEAM_NAMES[t]}1..{TEAM_NAMES[t]}9 for team {TEAM_NAMES[t]}")
            if not MIN_X <= x <= MAX_X:
                P.append(f"worm {wid}: x={x} outside {MIN_X}..{MAX_X}")
            elif h is not None and h[x] <= 0:
                P.append(f"worm {wid}: x={x} stands in water (height 0)")
            elif h is not None and h[x - 1] == 0 and h[x + 1] == 0:
                Wn.append(f"worm {wid}: x={x} stands on a one-column pillar surrounded by water")
            if not _isint(hp) or not 1 <= hp <= START_HP:
                P.append(f"worm {wid}: hp must be an integer 1..{START_HP}")
        if len(set(ids)) != len(ids):
            P.append("worms: ids must be unique")
        xs = sorted(x for _, _, x, _ in _worms_of(spec) if _isint(x))
        if len(set(xs)) != len(xs):
            P.append("worms: two worms share a column")
        elif any(b - a < 4 for a, b in zip(xs, xs[1:])):
            Wn.append("worms closer than 4 columns apart (generated maps keep 8)")
    # objects
    obj = spec.get("objects", {})
    cols = {}
    if not isinstance(obj, dict) or set(obj) - {"barrels", "mines", "crates"}:
        P.append("objects: {barrels: [x], mines: [x], crates: [x]}")
    else:
        lim = {"barrels": 12, "mines": 12, "crates": 6}
        for kind_, lst in obj.items():
            if not isinstance(lst, list) or any(not _isint(x) for x in lst):
                P.append(f"objects.{kind_}: list of integer columns")
                continue
            if len(lst) > lim[kind_]:
                P.append(f"objects.{kind_}: at most {lim[kind_]}")
            for x in lst:
                if not MIN_X <= x <= MAX_X:
                    P.append(f"{kind_[:-1]} at x={x}: outside {MIN_X}..{MAX_X}")
                elif h is not None and h[x] <= 0:
                    P.append(f"{kind_[:-1]} at x={x}: in water")
                if x in cols:
                    P.append(f"{kind_[:-1]} at x={x} overlaps a {cols[x][:-1]}")
                cols[x] = kind_
        if worm_ok:
            for _, _, wx, _ in _worms_of(spec):
                for x, k in cols.items():
                    if k == "mines" and _isint(wx) and abs(x - wx) <= MINE_TRIGGER:
                        P.append(f"mine at x={x} is within {MINE_TRIGGER} column of a worm (it would go off at once)")
                    elif _isint(wx) and x == wx:
                        P.append(f"{k[:-1]} at x={x} is on a worm's column")
    # cells
    if h is not None and spec.get("kind") == "cells":
        walls = _walls(h)
        if not walls:
            P.append(f"kind cells: no wall found (a wall is >= {CELL_WALL_W} columns at height >= {CELL_WALL_H - 2})")
        elif worm_ok:
            cells = {_cell_of(x, walls) for _, _, x, _ in _worms_of(spec) if _isint(x)}
            if len(cells) < 2:
                Wn.append("kind cells: all worms are in one cell, the map is not enclosed for anyone")
    return {"ok": not P, "problems": P, "warnings": Wn}


# ---- spec <-> State --------------------------------------------------------
def _seed_for(spec) -> int:
    if _isint(spec.get("seed")):
        return spec["seed"]
    wind = spec.get("wind")
    base = CUSTOM_SEED_BASE + (zlib.crc32(str(spec.get("name", "")).encode()) % 100000) * 1000
    if wind is None:
        return base
    return next(s for s in range(base, base + 1000) if wind_for(s, 0) == wind)


def from_spec(spec) -> State:
    v = validate(spec)
    if not v["ok"]:
        raise ValueError("invalid map spec: " + "; ".join(v["problems"]))
    h = expand_terrain(spec["terrain"])
    worms = [Worm(i, t, x, hp) for i, t, x, hp in _worms_of(spec)]
    ammo = [{k: s["ammo"] for k, s in WEAPONS.items() if s["ammo"] is not None} for _ in range(2)]
    o = spec.get("objects", {})
    return State(_seed_for(spec), h, worms, 0, [0, 0], ammo, [], spec.get("max_turns", MAX_TURNS), spec.get("gravity", GRAV),
                 sorted(o.get("barrels", [])), sorted(o.get("mines", [])), sorted(o.get("crates", [])), [], spec.get("kind", "custom"))


def to_spec(state: State, name="map", description="", tags=None, weapon_set=None) -> dict:
    """Spec of a turn-0 state (inverse of from_spec). The seed is kept so the State round-trips exactly."""
    spec = {"name": name, "description": description, "tags": list(tags or []), "kind": state.kind, "width": W,
            "terrain": list(state.heights),
            "worms": [{"team": w.team, "x": w.x, "id": w.id, "hp": w.hp} for w in state.worms],
            "objects": {"barrels": list(state.barrels), "mines": list(state.mines), "crates": list(state.crates)},
            "wind": state.wind, "seed": state.seed, "gravity": state.gravity, "max_turns": state.max_turns}
    if weapon_set:
        spec["weapon_set"] = weapon_set
    return spec


# ---- facts / position ------------------------------------------------------
def _descriptor(state: State) -> str:
    h = state.heights
    if state.kind == "cells":
        return f"enclosed cells ({len(_walls(h)) + 1} cells)"
    water = sum(1 for v in h if v == 0)
    bits = [state.kind if state.kind != "custom" else "custom terrain", f"height {min(v for v in h if v > 0) if any(h) else 0}-{max(h)}"]
    if water:
        bits.append(f"{water} water columns")
    return ", ".join(bits)


def _allowed(spec):
    from .weaponset import resolve
    return resolve(spec.get("weapon_set"))


def to_position(spec, deep=True) -> dict:
    """Position dict as crater.shots._position builds it ({id, state, best, oracle, tags, flags[, weapon_set]}), plus
    "sample" (the dict the maps page draws: heights, wind, worms, marks). Full ammo, turn 0, team A to act.
    best may be 0 (no scoring shot): then oracle is {}; the map is still drawable."""
    from .maps_report import sample
    from .oracle import best_action
    from .shots import analyse, stay_best
    from .tags import flags, tags
    state = from_spec(spec)
    allowed = _allowed(spec)
    if deep:
        best, act, stay = analyse(state, allowed)
    else:
        best, act = best_action(state) if allowed is None else best_action(state, allowed=allowed)
        stay = None
    pos = {"id": "custom:" + spec["name"], "state": state.to_dict(), "best": best, "oracle": act}
    if allowed is not None:
        pos["weapon_set"] = list(allowed)
    t = tags(state, act, best, stay)
    pos["tags"], pos["flags"] = t, flags(t)
    pos["sample"] = sample(state, t)
    pos["sample"]["id"] = pos["id"]
    return pos


def describe(spec, deep=True) -> dict:
    """Facts the gallery shows: descriptor, wind, worms, objects, tags (crater/tags.py flags), enclosed / must_move
    (as in sampler.py: enclosed = kind cells; must_move = the oracle's best needs a walk/jump), the oracle's best shot for team A
    at turn 1 and, with a weapon set, the set-oracle ceiling (best value inside the set)."""
    pos = to_position(spec, deep=deep)
    state = State.from_dict(pos["state"])
    t = pos["tags"]
    out = {"name": spec["name"], "descriptor": _descriptor(state), "kind": state.kind, "wind": state.wind, "gravity": state.gravity,
           "worms": {"A": sum(w.team == 0 for w in state.worms), "B": sum(w.team == 1 for w in state.worms)},
           "objects": {"barrels": len(state.barrels), "mines": len(state.mines), "crates": len(state.crates)},
           "tags": spec.get("tags", []), "flags": pos["flags"], "enclosed": state.kind == "cells", "must_move": bool(t.get("must_move")),
           "oracle": {"best_value": pos["best"], "action": pos["oracle"], "stay_value": t.get("stay_value")},
           "weapon_set": spec.get("weapon_set") or "W8"}
    if _allowed(spec) is not None:
        out["set_oracle_ceiling"] = pos["best"]
    return out
