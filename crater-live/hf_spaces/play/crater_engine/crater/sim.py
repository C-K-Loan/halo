"""Crater: a small deterministic turn-based artillery game.

Pure Python, no dependencies. Everything is derived from the match seed, so a
match replays exactly from (seed, list of actions).

Coordinates: x is a column in [0, W), y is height above the map floor.
A worm stands on top of its column: centre at (x + 0.5, heights[x] + 1.0).
A column with height 0 is water: a worm that ends up there drowns.
Barrels, mines and health crates stand on columns too.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

W = 120                 # map width in columns
GRAV = 10.0             # gravity, units / s^2
DT = 0.05               # physics step, s
VSCALE = 0.4            # launch speed per power point (power 100 -> 40 units/s)
WIND_ACC = 0.3          # horizontal acceleration per wind point
MAX_STEPS = 800         # projectile lifetime cap (40 s)
MOVE_MAX = 6            # columns a worm may walk per turn
CLIMB_MAX = 3           # highest step a worm can climb
JUMPS = {"jump": (4, 5), "flip": (2, 9)}   # name -> (columns travelled, height it can clear)
FALL_SAFE = 6           # drop with no damage
FALL_DMG = 3            # damage per unit of drop past FALL_SAFE
MAX_TURNS = 48          # total turns (24 per team)
START_HP = 100
WORMS_PER_TEAM = 3
RULES_VERSION = 2       # bump when a rule or constant changes: old matches no longer replay
TEAM_NAMES = ("A", "B")

# Anything that explodes. `knock` is how many columns a point-blank blast shoves a worm.
WEAPONS = {
    "bazooka":   {"damage": 40, "radius": 6.0, "crater": 4.0, "knock": 3, "ammo": None},
    "grenade":   {"damage": 40, "radius": 6.0, "crater": 4.0, "knock": 3, "ammo": 3},
    "cluster":   {"damage": 14, "radius": 4.0, "crater": 2.0, "knock": 2, "ammo": 2},
    "bouncer":   {"damage": 55, "radius": 8.0, "crater": 5.0, "knock": 5, "ammo": 1},
    "beetle":    {"damage": 50, "radius": 6.0, "crater": 4.0, "knock": 4, "ammo": 1},
    "airstrike": {"damage": 25, "radius": 4.0, "crater": 3.0, "knock": 2, "ammo": 1},
    "punch":     {"damage": 15, "knock": 8, "ammo": None},
    "teleport":  {"ammo": 1},
    "skip":      {"ammo": None},
}
HAZARDS = {
    "barrel": {"damage": 35, "radius": 7.0, "crater": 4.0, "knock": 5},
    "mine":   {"damage": 30, "radius": 5.0, "crater": 3.0, "knock": 4},
    "bomblet": {"damage": 18, "radius": 3.5, "crater": 2.0, "knock": 2},
}
BLASTS = {**{k: v for k, v in WEAPONS.items() if "radius" in v}, **HAZARDS}
THROWN = ("grenade", "cluster", "bouncer")          # bounce, fuse, ignore wind
BALLISTIC = ("bazooka",) + THROWN
BOUNCE = {"grenade": (0.4, 0.6), "cluster": (0.4, 0.6), "bouncer": (0.75, 0.9)}   # (vertical, horizontal) kept per bounce
FUSE_MIN, FUSE_MAX = 1, 5
AIRSTRIKE_OFFSETS = (-4, -2, 0, 2, 4)
BOMBLETS = ((-7.0, 7.0), (-3.5, 9.0), (0.0, 10.0), (3.5, 9.0), (7.0, 7.0))   # launch velocities of cluster bomblets
BEETLE_SPEED = 4        # columns per second of timer
BEETLE_TIMER = (1, 6)
PUNCH_REACH = 2
MINE_TRIGGER = 1        # a mine goes off when a worm stands this close
FIRE_SPREAD = 3         # a burst barrel sets this many columns alight on each side
FIRE_TURNS = 3          # how many turn-ends the fire burns
FIRE_DMG = 6
CRATE_HP = 25
CRATE_EVERY = 8         # a health crate drops every this many turns
MAP_KINDS = ("hills", "valley", "ridge", "islands", "steps", "canyon")
EXTRA_KINDS = ("cells",)   # opt-in only (new_match(kind="cells")); never drawn by default, so old seeds are unchanged
CELL_WIDTH = 17            # columns from one wall to the next on a "cells" map (7 cells)
CELL_WALL_W = 3            # wall thickness in columns
CELL_FLOOR = (7, 10)       # floor height range
CELL_WALL_H = 22           # wall top: about twice the floor, a high lob clears it


@dataclass
class Worm:
    id: str
    team: int
    x: int
    hp: int = START_HP

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class State:
    seed: int
    heights: list
    worms: list
    turn: int = 0
    cursor: list = field(default_factory=lambda: [0, 0])
    ammo: list = field(default_factory=list)
    log: list = field(default_factory=list)   # one event dict per finished turn
    max_turns: int = MAX_TURNS
    gravity: float = GRAV
    barrels: list = field(default_factory=list)   # columns
    mines: list = field(default_factory=list)     # columns
    crates: list = field(default_factory=list)    # columns
    fires: list = field(default_factory=list)     # [column, turn-ends left]
    kind: str = "hills"
    # Hidden-physics episodes (opt-in): None = the module constants VSCALE / WIND_ACC, so old states are unchanged.
    vscale: float | None = None
    wind_acc: float | None = None

    # ---- queries -------------------------------------------------------
    @property
    def team(self) -> int:
        return self.turn % 2

    @property
    def wind(self) -> int:
        return wind_for(self.seed, self.turn)

    def alive(self, team=None):
        return [w for w in self.worms if w.alive and (team is None or w.team == team)]

    def active(self):
        """The worm that acts this turn (None if the team is dead)."""
        mine = [w for w in self.worms if w.team == self.team]
        n = len(mine)
        for k in range(n):
            w = mine[(self.cursor[self.team] + k) % n]
            if w.alive:
                return w
        return None

    def team_hp(self, team: int) -> int:
        return sum(w.hp for w in self.worms if w.team == team and w.alive)

    def over(self) -> bool:
        return self.turn >= self.max_turns or not self.alive(0) or not self.alive(1)

    def winner(self):
        """0 or 1, or None for a draw / unfinished match."""
        if not self.over():
            return None
        a, b = self.team_hp(0), self.team_hp(1)
        return 0 if a > b else 1 if b > a else None

    def copy(self) -> "State":
        return State(self.seed, self.heights[:], [Worm(w.id, w.team, w.x, w.hp) for w in self.worms],
                     self.turn, self.cursor[:], [dict(a) for a in self.ammo], list(self.log),
                     self.max_turns, self.gravity, self.barrels[:], self.mines[:], self.crates[:],
                     [f[:] for f in self.fires], self.kind, self.vscale, self.wind_acc)

    def to_dict(self) -> dict:
        # a snapshot: nothing in it aliases the live state
        return {"seed": self.seed, "heights": list(self.heights),
                "worms": [[w.id, w.team, w.x, w.hp] for w in self.worms], "turn": self.turn,
                "cursor": list(self.cursor), "ammo": [dict(a) for a in self.ammo],
                "log": list(self.log), "max_turns": self.max_turns, "gravity": self.gravity,
                "barrels": list(self.barrels), "mines": list(self.mines), "crates": list(self.crates),
                "fires": [list(f) for f in self.fires], "kind": self.kind,
                **({"vscale": self.vscale} if self.vscale is not None else {}),
                **({"wind_acc": self.wind_acc} if self.wind_acc is not None else {})}

    @staticmethod
    def from_dict(d: dict) -> "State":
        return State(d["seed"], list(d["heights"]), [Worm(*w) for w in d["worms"]], d["turn"],
                     list(d["cursor"]), [dict(a) for a in d["ammo"]], list(d["log"]),
                     d["max_turns"], d["gravity"], list(d.get("barrels", [])), list(d.get("mines", [])),
                     list(d.get("crates", [])), [list(f) for f in d.get("fires", [])], d.get("kind", "hills"),
                     d.get("vscale"), d.get("wind_acc"))


def wind_for(seed: int, turn: int) -> int:
    return random.Random(seed * 1000003 + turn * 7919 + 17).randint(-10, 10)


def crate_drop(seed: int, turn: int) -> int:
    """Column where the crate of this turn lands (crates drop every CRATE_EVERY turns)."""
    return random.Random(seed * 7907 + turn * 104729 + 5).randint(3, W - 4)


# ---- map generation ------------------------------------------------------
def _terrain(rng: random.Random, kind: str) -> list:
    """Each map kind shapes a base curve; control points and noise sit on top, so no two seeds match."""
    step = rng.choice((5, 6, 8, 10, 12))
    lo, hi = rng.choice(((6, 20), (6, 34), (10, 30), (14, 40)))
    rough = rng.choice((0, 1, 1, 2))
    pts = [rng.randint(lo, hi) for _ in range(W // step + 2)]
    mid, half = rng.uniform(0.35, 0.65) * W, W / 2
    plateaus = [rng.randint(lo, hi) for _ in range(8)]
    plateau_w = rng.randint(10, 20)
    out = []
    for c in range(W):
        i, r = divmod(c, step)
        base = (pts[i] * (step - r) + pts[i + 1] * r) / step
        d = abs(c - mid) / half                       # 0 at the feature centre, about 1 at the edges
        if kind == "valley":
            base = 0.4 * base + 4 + 30 * d * d
        elif kind == "ridge":
            base = 0.4 * base + 4 + 30 * max(0.0, 1 - d * 2.2)
        elif kind == "steps":
            base = 0.25 * base + 0.75 * plateaus[(c // plateau_w) % len(plateaus)]
        elif kind == "canyon":
            base = 0.5 * base + (18 if d > 0.25 else -2)
        out.append(max(3, round(base) + rng.randint(-rough, rough)))
    if kind == "islands":
        for _ in range(rng.randint(2, 3)):
            a = rng.randint(12, W - 20)
            for c in range(a, a + rng.randint(3, 6)):
                out[c] = 0
    if kind == "cells":
        out = [min(max(h, CELL_FLOOR[0]), CELL_FLOOR[1]) for h in out]
        for c in range(CELL_WIDTH, W - CELL_WALL_W, CELL_WIDTH):
            top = CELL_WALL_H + rng.randint(-1, 1)
            for cc in range(c, c + CELL_WALL_W):
                out[cc] = top
    if rng.random() < 0.5:
        out.reverse()
    return out


def new_match(seed: int, max_turns: int = MAX_TURNS, gravity: float = GRAV,
              worms_per_team: int = WORMS_PER_TEAM, kind: str | None = None) -> State:
    rng = random.Random(seed)
    kind = kind or rng.choice(MAP_KINDS)
    heights = _terrain(rng, kind)
    land = [c for c in range(6, W - 6) if heights[c] > 0 and heights[c - 1] > 0 and heights[c + 1] > 0]
    # worm placement: mixed across the map, or one team per side
    n = 2 * worms_per_team
    sides = rng.random() < 0.5
    flip = rng.random() < 0.5
    xs = []
    for k in range(n):
        pool = land
        if sides:
            left = (k % 2 == 0) != flip
            pool = [c for c in land if (c < W // 2 - 4) == left and abs(c - W // 2) > 4]
        for _ in range(400):
            x = rng.choice(pool or land)
            if all(abs(x - o) >= 8 for o in xs):
                break
        xs.append(x)
    if kind == "cells":                       # one worm per cell, in the middle of it
        cells, start = [], 0
        for c in range(W + 1):
            if c == W or heights[c] >= CELL_WALL_H - 2:
                if c - start >= 6:
                    cells.append((start + c - 1) // 2)
                start = c + 1
            elif c > 0 and heights[c - 1] >= CELL_WALL_H - 2:
                start = c
        rng.shuffle(cells)
        xs = [x + rng.randint(-3, 3) for x in cells[:n]]
    worms = [Worm(f"{TEAM_NAMES[k % 2]}{k // 2 + 1}", k % 2, x) for k, x in enumerate(xs)]

    def scatter(count, taken, gap):
        got = []
        for _ in range(count * 30):
            if len(got) == count:
                break
            x = rng.choice(land)
            if all(abs(x - o) >= 4 for o in xs) and all(abs(x - o) >= gap for o in taken + got):
                got.append(x)
        return sorted(got)
    barrels = scatter(rng.randint(2, 6), [], 2)
    mines = scatter(rng.randint(1, 4), barrels, 2)
    crates = scatter(rng.randint(0, 2), barrels + mines, 2)
    ammo = [{k: v["ammo"] for k, v in WEAPONS.items() if v["ammo"] is not None} for _ in range(2)]
    return State(seed, heights, worms, 0, [0, 0], ammo, [], max_turns, gravity, barrels, mines, crates, [], kind)


# ---- physics ---------------------------------------------------------------
def launch_velocity(angle: int, power: int, vscale: float | None = None):
    """angle in whole degrees: 0 = right, 90 = straight up, 180 = left."""
    v = power * (VSCALE if vscale is None else vscale)
    rad = math.radians(angle)
    return round(v * math.cos(rad), 6), round(v * math.sin(rad), 6)


def trace(state: State, x: float, y: float, vx: float, vy: float, ax: float = 0.0, bounce=None,
          fuse: float = 3, shooter=None, path=None):
    """Trace a projectile from a point. Returns (x, y, outcome); outcome in
    'ground' | 'worm' | 'fuse' | 'out' | 'timeout'. Does not change the state.
    `bounce` is None for an impact weapon, or (vertical, horizontal) speed kept per bounce."""
    h = state.heights
    g = state.gravity
    if path is not None:
        path.append((x, y))
    targets = [(w, w.x + 0.5, h[w.x] + 1.0) for w in state.worms if w.alive]
    t = 0.0
    for _ in range(MAX_STEPS):
        vx += ax * DT
        vy -= g * DT
        nx, ny = x + vx * DT, y + vy * DT
        t += DT
        if path is not None:
            path.append((nx, ny))
        if nx < 0 or nx >= W:
            return nx, ny, "out"
        if bounce and t >= fuse:
            return nx, max(ny, 0.0), "fuse"
        c = int(nx)
        if not bounce:
            for w, wx, wy in targets:
                if (nx - wx) ** 2 + (ny - wy) ** 2 <= 1.0 and not (w is shooter and t < 0.4):
                    return nx, ny, "worm"
        if ny <= h[c]:
            if not bounce:
                return nx, max(ny, 0.0), "ground"
            if h[c] == 0:                          # sank
                return nx, 0.0, "out"
            if c != int(x) and y < h[c]:          # ran into the side of a column
                vx = -vx * 0.5
                nx, ny = x, y
            else:                                  # landed on top of a column
                vy = abs(vy) * bounce[0]
                vx *= bounce[1]
                ny = float(h[c])
                if vy < 1.0 and abs(vx) < 0.5:     # came to rest: wait for the fuse
                    return nx, ny, "fuse"
        x, y = nx, ny
    return x, y, "timeout"


def fly(state: State, shooter: Worm, angle: int, power: int, weapon: str, fuse: int = 3, path=None):
    """Trace a shot fired by `shooter`. See trace()."""
    vx, vy = launch_velocity(angle, power, state.vscale)
    thrown = weapon in THROWN
    return trace(state, shooter.x + 0.5, state.heights[shooter.x] + 1.5, vx, vy,
                 0.0 if thrown else state.wind * (WIND_ACC if state.wind_acc is None else state.wind_acc), BOUNCE.get(weapon), fuse, shooter, path)


def _hurt(w: Worm, dmg: int, ev: dict):
    if dmg <= 0 or not w.alive:
        return
    dmg = min(dmg, w.hp)
    w.hp -= dmg
    ev["damage"][w.id] = ev["damage"].get(w.id, 0) + dmg
    if w.hp <= 0 and w.id not in ev["kills"]:
        ev["kills"].append(w.id)


def _drown(w: Worm, ev: dict):
    if w.alive:
        _hurt(w, w.hp, ev)
        ev["drowned"].append(w.id)


def _note(ev: dict, key: str, wid: str):
    if wid not in ev.setdefault(key, []):
        ev[key].append(wid)


def _land(state: State, w: Worm, drop: int, ev: dict):
    """A worm arrives on its column after dropping `drop`: water, fall damage, crates."""
    if state.heights[w.x] == 0:
        _drown(w, ev)
        return
    if drop > FALL_SAFE:
        _hurt(w, FALL_DMG * (drop - FALL_SAFE), ev)
        _note(ev, "fell", w.id)
    if w.alive and w.x in state.crates:
        state.crates.remove(w.x)
        w.hp += CRATE_HP
        ev.setdefault("crates", []).append([w.id, w.x])


def _shove(state: State, w: Worm, dx: int, ev: dict):
    """Push a worm sideways one column at a time. Walls stop it; ledges and water do not."""
    h = state.heights
    step = 1 if dx > 0 else -1
    start = w.x
    for _ in range(abs(dx)):
        nx = w.x + step
        if nx < 0 or nx >= W:
            _drown(w, ev)                          # pushed off the map
            break
        if h[nx] - h[w.x] > CLIMB_MAX:
            break
        drop = h[w.x] - h[nx]
        w.x = nx
        _land(state, w, drop, ev)
        if not w.alive:
            break
    if w.x != start:
        ev.setdefault("shoved", []).append([w.id, start, w.x])


def _blast(state: State, cx: float, cy: float, kind: str, ev: dict):
    spec = BLASTS[kind]
    radius, crater = spec["radius"], spec["crater"]
    h = state.heights
    hits = []
    for w in state.alive():
        d = math.sqrt((w.x + 0.5 - cx) ** 2 + (h[w.x] + 1.0 - cy) ** 2)
        if d < radius:
            f = 1.0 - d / radius
            hits.append((w, max(1, round(spec["damage"] * f)), round(spec["knock"] * f)))
    old = h[:]
    for c in range(max(0, int(cx - crater)), min(W, int(cx + crater) + 1)):
        dx = c + 0.5 - cx
        if abs(dx) < crater:
            low = cy - math.sqrt(crater * crater - dx * dx)
            if h[c] > low:
                h[c] = max(0, math.floor(low))
    for w, dmg, _ in hits:
        _hurt(w, dmg, ev)
    for w in state.alive():                         # the ground under a worm may be gone
        if h[w.x] != old[w.x]:
            _land(state, w, old[w.x] - h[w.x], ev)
    for w, _, knock in hits:
        if w.alive and knock and w.x + 0.5 != cx:
            _shove(state, w, knock if w.x + 0.5 > cx else -knock, ev)
    for name in ("barrels", "mines", "crates"):     # anything on a sunk column is lost
        setattr(state, name, [x for x in getattr(state, name) if h[x] > 0])
    state.fires = [f for f in state.fires if h[f[0]] > 0]


def _mines_tripped(state: State) -> list:
    return [m for m in state.mines if any(abs(w.x - m) <= MINE_TRIGGER for w in state.alive())]


def explode(state: State, cx: float, cy: float, kind: str, ev: dict, depth: int = 0):
    """Set off a blast and everything it sets off in turn. Each blast is logged in ev['chain'] as
    [x, y, kind, depth]; depth 0 is the weapon itself, depth n was triggered by a depth n-1 blast."""
    queue = [(cx, cy, kind, depth)]
    h = state.heights
    while queue:
        cx, cy, kind, depth = queue.pop(0)
        ev.setdefault("chain", []).append([round(cx, 1), round(cy, 1), kind, depth])
        radius = BLASTS[kind]["radius"]
        _blast(state, cx, cy, kind, ev)
        if kind == "barrel":                        # burning fuel
            for c in range(max(0, int(cx) - FIRE_SPREAD), min(W, int(cx) + FIRE_SPREAD + 1)):
                if h[c] > 0:
                    state.fires = [f for f in state.fires if f[0] != c] + [[c, FIRE_TURNS]]
        for name in ("barrels", "mines"):
            near = [x for x in getattr(state, name)
                    if math.hypot(x + 0.5 - cx, h[x] + 1.0 - cy) < radius]
            near += [x for x in _mines_tripped(state) if x not in near] if name == "mines" else []
            for x in near:
                getattr(state, name).remove(x)
                queue.append((x + 0.5, h[x] + 1.0, name[:-1], depth + 1))


def _trip(state: State, ev: dict):
    """A worm moved: any mine it now stands next to goes off."""
    while True:
        tripped = _mines_tripped(state)
        if not tripped:
            return
        m = tripped[0]
        state.mines.remove(m)
        explode(state, m + 0.5, state.heights[m] + 1.0, "mine", ev, depth=1)


def walk(state: State, w: Worm, dx: int, ev: dict):
    h = state.heights
    step = 1 if dx > 0 else -1
    for _ in range(abs(dx)):
        nx = w.x + step
        if nx < 0 or nx >= W or h[nx] - h[w.x] > CLIMB_MAX:
            break
        drop = h[w.x] - h[nx]
        w.x = nx
        _land(state, w, drop, ev)
        if not w.alive or _mines_tripped(state):
            break
    ev["moved_to"] = w.x


def jump(state: State, w: Worm, kind: str, direction: int, ev: dict):
    """Leap over the columns in between. Stops short of anything taller than the jump clears."""
    h = state.heights
    dist, clear = JUMPS[kind]
    start, top = w.x, h[w.x] + clear
    x = start
    for k in range(1, dist + 1):
        nx = start + direction * k
        if nx < 0 or nx >= W or h[nx] > top:
            break
        x = nx
    if x != start:
        drop = h[start] - h[x]
        w.x = x
        _land(state, w, drop, ev)
    ev["moved_to"] = w.x


def beetle_path(state: State, x: int, direction: int, timer: int):
    """Columns a beetle visits. Returns (columns, alive): it turns round at walls and is lost in water."""
    h = state.heights
    cols = [x]
    for _ in range(timer * BEETLE_SPEED):
        nx = x + direction
        if nx < 0 or nx >= W:
            return cols, False
        if h[nx] - h[x] > CLIMB_MAX:
            direction = -direction
            continue
        x = nx
        cols.append(x)
        if h[x] == 0:
            return cols, False
    return cols, True


def fire(state: State, w: Worm, action: dict, ev: dict, paths=None):
    """`paths`, when a list, collects the flight points of every projectile (for replays)."""
    weapon = action.get("weapon", "skip")
    ev["weapon"] = weapon
    if weapon == "skip":
        return
    if not w.alive:                     # died while moving: no shot is fired
        ev["weapon"] = "skip"
        return
    ammo = state.ammo[w.team]
    if weapon in ammo:
        if ammo[weapon] <= 0:
            ev["invalid"] = f"no {weapon} left"
            ev["weapon"] = "skip"
            return
        ammo[weapon] -= 1
    h = state.heights

    def track():
        if paths is None:
            return None
        paths.append([])
        return paths[-1]
    if weapon == "teleport":
        w.x = action["target"]
        ev["moved_to"] = w.x
        _land(state, w, 0, ev)
        _trip(state, ev)
    elif weapon == "punch":
        d = 1 if action["dir"] == "right" else -1
        near = sorted((abs(o.x - w.x), o.id, o) for o in state.alive()
                      if o is not w and 0 < (o.x - w.x) * d <= PUNCH_REACH and abs(h[o.x] - h[w.x]) <= CLIMB_MAX)
        ev["punched"] = near[0][1] if near else None
        if near:
            o = near[0][2]
            _hurt(o, WEAPONS["punch"]["damage"], ev)
            if o.alive:
                _shove(state, o, d * WEAPONS["punch"]["knock"], ev)
            _trip(state, ev)
    elif weapon == "airstrike":
        drift = round(state.wind * 0.3)
        ev["impacts"] = []
        cols = [c for c in (action["target"] + off + drift for off in AIRSTRIKE_OFFSETS) if 0 <= c < W]
        ev["impacts"] = [[c + 0.5, float(h[c]), "ground"] for c in cols]     # all five land on the ground as it was
        top = max(h) + 14.0
        for x, y, _ in ev["impacts"]:
            p = track()
            if p is not None:
                p += [(x, top), (x, y)]
            explode(state, x, y, weapon, ev)
    elif weapon == "beetle":
        cols, ok = beetle_path(state, w.x, 1 if action["dir"] == "right" else -1, action["timer"])
        x = cols[-1]
        ev["beetle"] = cols
        ev["impacts"] = [[x + 0.5, h[x] + 1.0, "fuse" if ok else "out"]]
        if ok:
            explode(state, x + 0.5, h[x] + 1.0, weapon, ev)
    else:
        x, y, outcome = fly(state, w, action["angle"], action["power"], weapon, action.get("fuse", 3), track())
        ev["impacts"] = [[round(x, 2), round(y, 2), outcome]]
        if outcome in ("ground", "worm", "fuse"):
            explode(state, x, y, weapon, ev)
            if weapon == "cluster":
                for vx, vy in BOMBLETS:
                    bx, by, out = trace(state, x, max(y, h[int(x)]) + 0.6, vx, vy, path=track())
                    ev["impacts"].append([round(bx, 2), round(by, 2), out])
                    if out in ("ground", "worm"):
                        explode(state, bx, by, "bomblet", ev)


def _end_of_turn(state: State, ev: dict):
    """Fire burns whoever stands in it, then dies down. Health crates drop on a schedule."""
    burning = {f[0] for f in state.fires}
    for w in state.alive():
        if w.x in burning:
            _hurt(w, FIRE_DMG, ev)
            _note(ev, "burned", w.id)
    state.fires = [[x, t - 1] for x, t in state.fires if t > 1]
    if state.turn % CRATE_EVERY == CRATE_EVERY - 1:
        x = crate_drop(state.seed, state.turn)
        if state.heights[x] > 0 and x not in state.crates and x not in state.barrels and x not in state.mines \
                and all(w.x != x for w in state.alive()):
            state.crates.append(x)
            ev["crate_drop"] = x


def apply_action(state: State, action: dict, paths=None) -> dict:
    """Play one validated action for the active worm. Mutates the state and
    returns the event record (also appended to state.log)."""
    w = state.active()
    ev = {"turn": state.turn, "worm": w.id if w else None, "wind": state.wind,
          "action": action, "damage": {}, "kills": [], "drowned": []}
    if action.get("invalid"):
        ev["invalid"] = action["invalid"]
    if w is not None:
        if action.get("move"):
            walk(state, w, action["move"], ev)
            _trip(state, ev)
        if action.get("jump") and w.alive:
            kind, side = action["jump"].split("-")
            jump(state, w, kind, 1 if side == "right" else -1, ev)
            _trip(state, ev)
        fire(state, w, action, ev, paths)
        mine = [m for m in state.worms if m.team == w.team]
        state.cursor[w.team] = (mine.index(w) + 1) % len(mine)
    _end_of_turn(state, ev)
    state.turn += 1
    state.log.append(ev)
    return ev


JUMP_CHOICES = tuple(f"{k}-{s}" for k in JUMPS for s in ("left", "right"))


def validate(state: State, action) -> dict:
    """Turn anything into a legal action. Illegal input becomes a skip with an
    'invalid' reason, so a bad move costs the turn but never crashes a match."""
    def bad(why):
        return {"weapon": "skip", "invalid": why}
    if not isinstance(action, dict):
        return bad("action is not an object")
    weapon = action.get("weapon")
    if weapon not in WEAPONS:
        return bad(f"unknown weapon {weapon!r}")
    out = {"weapon": weapon}

    def integer(key, lo, hi, default=None):
        v = action.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v):
            raise ValueError(f"{key} must be a whole number")
        v = int(v)
        if not lo <= v <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        return v

    def side(key):
        v = action.get(key)
        if v not in ("left", "right"):
            raise ValueError(f'{key} must be "left" or "right"')
        return v
    try:
        move = integer("move", -MOVE_MAX, MOVE_MAX, 0)
        if move:
            out["move"] = move
        if action.get("jump") not in (None, "", "none"):
            if action["jump"] not in JUMP_CHOICES:
                raise ValueError(f"jump must be one of {', '.join(JUMP_CHOICES)}")
            out["jump"] = action["jump"]
        if weapon in BALLISTIC:
            out["angle"] = integer("angle", 0, 180)
            out["power"] = integer("power", 1, 100)
            if weapon in THROWN:
                out["fuse"] = integer("fuse", FUSE_MIN, FUSE_MAX, 3)
        elif weapon in ("airstrike", "teleport"):
            out["target"] = integer("target", 0, W - 1)
        elif weapon == "punch":
            out["dir"] = side("dir")
        elif weapon == "beetle":
            out["dir"] = side("dir")
            out["timer"] = integer("timer", *BEETLE_TIMER)
    except ValueError as e:
        return bad(str(e))
    if weapon in state.ammo[state.team] and state.ammo[state.team][weapon] <= 0:
        return bad(f"no {weapon} left")
    return out
