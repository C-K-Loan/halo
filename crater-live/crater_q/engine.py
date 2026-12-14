"""crater_q engine adapters: scene (JSON dict) -> vendored State, and the primitive runs the question families are built on.
Everything here uses ONLY the vendored copies (_sim, _par, _parse): no crater/ or crater15/ import, no sys.path edit, no file read.

Scene format (all JSON types; format 1):
  map_seed, map_type ("T1".."T8"), kind (hills, ...), mode ("simultaneous" | "alternating"), round (0-based index), wind (this round's wind, -10..10),
  heights (120 ints), mines (columns), crates (columns), start {"A1": x, "B1": x}, hp {"A1": hp, "B1": hp}, ammo {"A1": {"grenade": n}, "B1": {"grenade": n}}
The crate-drop schedule is not needed (no question runs an end-of-round); `map_seed` + `round` are kept in the scene as the key to it anyway."""
from __future__ import annotations

import json
from . import _par as P, _parse as PA, _sim as sim

W = sim.W
IDS = ("A1", "B1")
TEAM_OF = {"A1": 0, "B1": 1}
SCENE_KEYS = ("map_seed", "map_type", "kind", "mode", "round", "wind", "heights", "mines", "crates", "start", "hp", "ammo")


def load_scene(scene) -> dict:
    """Accept a dict or its JSON string (Halo context fields are strings)."""
    return json.loads(scene) if isinstance(scene, (str, bytes)) else scene


def make_state(scene, heights=None, wind=None, hp=None, start=None, mines=None, crates=None) -> sim.State:
    """Fresh State from a scene; the keyword arguments build counterfactual variants (terrain, wind, ...) without touching the scene."""
    sc = load_scene(scene)
    st, hps = start or sc["start"], hp or sc["hp"]
    worms = [sim.Worm(i, TEAM_OF[i], int(st[i]), int(hps[i])) for i in IDS]
    ammo = [{"grenade": int(sc["ammo"][i].get("grenade", 0))} for i in IDS]
    s = sim.State(int(sc["map_seed"]), list(heights if heights is not None else sc["heights"]), worms, 2 * int(sc["round"]), [0, 0], ammo, [], 10 ** 6,
                  sim.GRAV, [], list(sc["mines"] if mines is None else mines), list(sc["crates"] if crates is None else crates), [], sc.get("kind", "hills"))
    s.wind_fixed = int(sc["wind"] if wind is None else wind)
    return s


def col_of(x: float, outcome: str):
    """Answer column of an impact point: 'out' for a shot that left the map (or timed out), else the whole-number part of x."""
    if outcome in ("out", "timeout"): return "out"
    return max(0, min(W - 1, int(x)))


def shot(state, shooter: int, weapon: str, angle: int, power: int, fuse: int = 3, path=None):
    """-> (x, y, outcome). Same call as par_sim.resolve_round makes (sim.fly from where the shooter stands)."""
    return P.fly(state, state.worms[shooter], angle, power, weapon, fuse, path)


def shot_with_blast(state, shooter: int, weapon: str, angle: int, power: int, fuse: int = 3):
    """Fire and explode on a COPY, exactly as a round with one shooter would (blast_waves: mines in waves, knock-back, falls).
    -> dict(x, y, outcome, col, damage {id: hp lost}, x_end {id: x}, hp_end {id: hp})."""
    s = state.copy()
    x, y, out = P.fly(s, s.worms[shooter], angle, power, weapon, fuse)
    ev = P._ev()
    if out in ("ground", "worm", "fuse"): P.blast_waves(s, [(x, y, weapon, 0)], ev)
    return {"x": x, "y": y, "outcome": out, "col": col_of(x, out), "damage": {i: ev["damage"].get(i, 0) for i in IDS},
            "x_end": {w.id: w.x for w in s.worms}, "hp_end": {w.id: w.hp for w in s.worms}, "chain": len(ev.get("chain", []))}


def move_actions(state, mover: int, actions):
    """actions = [("walk", n) | ("jump", +1/-1), ...] run one per step, the other worm standing still (it still blocks its column).
    -> dict(x, hp, flags): flags = set of rules that fired (fall, water, mine, crate, block, stopped)."""
    s = state.copy()
    w = s.worms[mover]
    ev = P._ev()
    flags = set()
    mines0 = len(s.mines)
    for kind, arg in actions:
        if not w.alive: break
        mv = [None, None]
        mv[mover] = (kind, arg)
        x0 = w.x
        info = [None, None]
        if kind == "walk" and arg == 0: continue
        P.run_moves(s, mv, ev, info)
        before = len(ev.get("chain", []))
        P.trip_mines(s, ev)
        if info[mover] and info[mover].get("blocked"): flags.add("block")
        elif kind == "walk" and abs(w.x - x0) != abs(arg) and w.alive and len(ev.get("chain", [])) == before: flags.add("stopped")
        elif kind == "jump" and abs(w.x - x0) != P.JUMP_D and w.alive and len(ev.get("chain", [])) == before: flags.add("stopped")
    if ev.get("fell"): flags.add("fell")
    if ev["drowned"]: flags.add("water")
    if ev.get("crates"): flags.add("crate")
    if len(s.mines) != mines0 or ev.get("chain"): flags.add("mine")
    return {"x": w.x, "hp": w.hp, "flags": flags}


def parse_shot(scene, shooter: int, content: str):
    """Parse the box content of a goal answer with the vendored game grammar. -> (action | None, reason | None)."""
    s = make_state(scene)
    a, why, _ = PA.parse_order(P.view(s, shooter), content)
    if a is not None and a.get("order") != ["shot"]: return None, "only a shot is allowed (no walk, no jump)"
    return a, why


def run_goal_shot(scene, shooter: int, action: dict):
    """Run a validated shot of the scene's shooter. -> (x, y, outcome)."""
    s = make_state(scene)
    return shot(s, shooter, action["weapon"], action["angle"], action["power"], action.get("fuse", 3))


# ----------------------------------------------------------------------------------------------------------------------- reach_column a MOVE-only answer
import re as _re
_MOVE_TOK = _re.compile(r"^(walk|move|jump)=(.*)$")
WALK_MAX = P.WALK
SHOT_WORDS = ("bazooka", "grenade", "angle", "power", "fuse", "skip")


def parse_moves(content: str):
    """The game's compact move fields WITHOUT a shot: walk=<int, |n|<=12 (+ sign ok)> and/or jump=left|right (also jump=jump-left), each at most once, run in the order written.
    Same tolerance as the game's parse_order (case-insensitive, spaces/commas/semicolons between fields). A shot (bazooka/grenade/angle/power/fuse), JSON, braces or quotes are INVALID here.
    -> ([("walk", n) | ("jump", +1/-1), ...], None) or (None, reason)."""
    if any(c in content for c in "{}\"'"): return None, "answer must be plain fields: no braces or quotes, no JSON"
    toks = [t for t in _re.split(r"[\s,;]+", _re.sub(r"\s*=\s*", "=", content.lower().strip())) if t]
    if not toks: return None, "empty box"
    acts, seen = [], set()
    for t in toks:
        if any(t == w or t.startswith(w + "=") for w in SHOT_WORDS): return None, "a shot is not allowed in this answer (moves only)"
        m = _MOVE_TOK.match(t)
        if not m: return None, f"unknown token {t!r}"
        k, v = m.groups(); k = "walk" if k in ("walk", "move") else "jump"
        if k in seen: return None, f"duplicate action: {k} listed twice (at most one walk and one jump)"
        seen.add(k)
        if k == "walk":
            if not _re.match(r"^[+-]?\d+$", v): return None, f"walk must be a whole number, got {v!r}"
            n = int(v)
            if abs(n) > WALK_MAX: return None, f"walk over {WALK_MAX}"
            acts.append(("walk", n))
        else:
            side = v.replace("jump-", "")
            if side not in ("left", "right"): return None, f"jump must be left or right, got {v!r}"
            acts.append(("jump", 1 if side == "right" else -1))
    return acts, None


def compact_moves(actions) -> str:
    return " ".join(f"walk={a[1]:d}" if a[0] == "walk" else f"jump={'right' if a[1] > 0 else 'left'}" for a in actions)


def run_moves_goal(scene, mover: int, actions):
    """-> (final column, alive). Runs the actions in the vendored engine (the other worm stands still and blocks its column)."""
    r = move_actions(make_state(scene), mover, [tuple(a) for a in actions])
    return r["x"], r["hp"] > 0, r


# ----------------------------------------------------------------------------------------------------------------------- wall rebound)
def grenade_rebounds(scene, shooter: int, angle: int, power: int, fuse: int = 3, state=None) -> bool:
    """True if the grenade runs into the SIDE of a column (wall) before exploding. Read from the trajectory (engine `trace`): a grenade has no wind, so its horizontal speed only changes
    sign in the wall branch (`vx = -0.5 vx`); a bounce on top of a column keeps the sign. Detection = a step whose dx has the opposite sign of the first step's dx. Not a change of the engine."""
    s = state if state is not None else make_state(scene)
    path = []
    shot(s, shooter, "grenade", angle, power, fuse, path)
    d0 = 0.0
    for (x0, _), (x1, _) in zip(path, path[1:]):
        dx = x1 - x0
        if d0 == 0.0:
            d0 = dx; continue
        if dx * d0 < 0: return True
    return False
