"""VENDORED COPY (crater_q): the Crater simulator (sim.py). Do NOT edit by hand: regenerate with crater_q_build/vendor_engine.py. assert_engine_ok() refuses a modified copy.
Original authors/code: the Crater project (crater/sim.py, crater15/par_sim.py, crater15/parse.py); logic copied verbatim except the listed edits.
Sources:
   crater/sim.py  sha256=829a0facc39ccf005030308cb7595b715bbb3f90e789fb1306422e8ecc60c471
Edits:
   - MOVE_MAX 6 -> 12 and JUMPS = one jump (8, 9): the Crater 1.5 rules that par_sim.rules() patches at runtime are baked in (no runtime patching, thread safe)
   - State gets wind_fixed (the scene's wind); wind_for(seed, turn) = wind_round(seed, turn // 2) as under rules(); State.to_dict/from_dict dropped
   - map generator (new_match, _terrain), explode/_blast/_trip, beetle/airstrike/punch/teleport/cluster code and apply_action dropped (unused by the question families)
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
MOVE_MAX = 12            # columns a worm may walk per turn
CLIMB_MAX = 3           # highest step a worm can climb
JUMPS = {"jump": (8, 9)}   # Crater 1.5 rules baked in (par_sim.rules()): one long jump, 8 columns, clears 9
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
    wind_fixed: int | None = None   # crater_q: the scene's wind of this round (None = derive from seed and turn)

    # ---- queries -------------------------------------------------------
    @property
    def team(self) -> int:
        return self.turn % 2

    @property
    def wind(self) -> int:
        return self.wind_fixed if self.wind_fixed is not None else wind_for(self.seed, self.turn)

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
                     [f[:] for f in self.fires], self.kind, self.vscale, self.wind_acc, self.wind_fixed)


def wind_round(seed: int, rnd: int) -> int:
    return random.Random(seed * 1000003 + rnd * 7919 + 17).randint(-10, 10)


def wind_for(seed: int, turn: int) -> int:
    """Crater 1.5: one wind per round, master turn = 2 x round (par_sim.rules() patch baked in)."""
    return wind_round(seed, turn // 2)


def crate_drop(seed: int, turn: int) -> int:
    """Column where the crate of this turn lands (crates drop every CRATE_EVERY turns)."""
    return random.Random(seed * 7907 + turn * 104729 + 5).randint(3, W - 4)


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



def _mines_tripped(state: State) -> list:
    return [m for m in state.mines if any(abs(w.x - m) <= MINE_TRIGGER for w in state.alive())]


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
