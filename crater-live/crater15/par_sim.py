"""Crater 1.5 parallel-play engine. OPT-IN: nothing in crater/ is edited; this module wraps crater.sim at runtime.
Rules = Crater 1 + restricted actions (bazooka, grenade, walk <= 12, ONE long jump 8 columns clearing 9, no skip, no barrels) + 1 worm per team +
both players act in the same round (design: results/crater1-step0-prep.md, defaults approved by the author,.
NO SAME COLUMN: a walk/jump that would end on or pass the other worm's column (its position when the phase began) stops in the last free column before
it; if both would end in the same column both stop one short on their own side (a re-run with that column blocked); shoves obey the same rule.
SHOT COLLISION: both projectiles are traced on the same clock (path index = time step); the first step where they are within COLLIDE_R cells, both
explode at their midpoint (COLLIDE_R = None switches it off).
Round (ORDER version, parse both answers (an invalid one ends the match, round not played) -> up to 3 STEPS. Each player lists at most one walk,
one jump and one shot in ANY order ("order" field of the action); in step k both players' k-th action run together: movements first (each on the same pre-step
ground, no shared column, mines within 1 column of EITHER worm go off as one combined blast set), then the shots of this step fly from where the shooters now
stand over the same terrain (one clock per step: shots of different steps never meet) and ALL blasts of the step land together (damage summed from the pre-blast
positions and ground, craters unioned, knock-back = signed sum, falls once, mines in waves) BEFORE step k+1; a worm that died does nothing later; then crate
drop + cap check once per round. An action WITHOUT "order" = the fixed first version (step 1 walk, step 2 jump, step 3 shot; unused slots idle, skipped).
Details and decisions: ORDER_NOTES.md.
Master state: sim.State with turn = 2 x round (so `view(s, team)` = a copy whose team-to-move is `team` and whose wind is the round's wind).
`rules()` is a re-entrant context manager that patches sim at runtime (walk 12, one jump, one wind per round) and restores it on exit: use it around
any code that calls sim.validate / oracle / fly with these rules. Nothing is patched at import."""
from __future__ import annotations
import contextlib, math, os, sys

C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if C not in sys.path: sys.path.insert(0, C)
from crater import sim, oracle                                                   # noqa: E402
from crater.sim import BLASTS, THROWN, W, _end_of_turn, _hurt, _land, _mines_tripped, _shove, fly, jump, walk   # noqa: E402

WALK, JUMP_D, JUMP_C = 12, 8, 9
ALLOWED = ("bazooka", "grenade")
JUMP_CHOICES = ("jump-left", "jump-right")
CAP_ROUNDS = 25            # PROVISIONAL (the author decides after seeing a self-play); a parameter everywhere
HP = 100
COLLIDE_R = 1.0            # two shots that come this close (cells) in the same time step both explode there; None/0 = off
# invalid-answer payoffs (SPIRAL, per prep file line 11; spiral_env.py itself only has the 1/0.5/0 outcome). Both scales are written into every match result.
REWARD_SCALES = {"spiral": {"win": 1.0, "draw": 0.0, "loss": -1.0, "invalid": -1.5, "opp_of_invalid": 0.5},
                 "halo01": {"win": 1.0, "draw": 0.5, "loss": 0.0, "invalid": -0.25, "opp_of_invalid": 0.75}}
ORIG_WIND = sim.wind_for   # the unpatched function, taken at import
_depth = 0
_saved = None


@contextlib.contextmanager
def rules():
    """Patch sim for Crater 1.5 (re-entrant). Restores everything on exit."""
    global _depth, _saved
    if _depth == 0:
        _saved = (sim.MOVE_MAX, dict(sim.JUMPS), sim.JUMP_CHOICES, oracle.JUMP_CHOICES, sim.wind_for)
        sim.MOVE_MAX = WALK
        sim.JUMPS.clear(); sim.JUMPS["jump"] = (JUMP_D, JUMP_C)
        sim.JUMP_CHOICES = JUMP_CHOICES; oracle.JUMP_CHOICES = JUMP_CHOICES
        sim.wind_for = lambda seed, turn: ORIG_WIND(seed, turn // 2)          # master turn = 2 x round: one wind per round
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1
        if _depth == 0:
            sim.MOVE_MAX, jumps, sim.JUMP_CHOICES, oracle.JUMP_CHOICES, sim.wind_for = _saved
            sim.JUMPS.clear(); sim.JUMPS.update(jumps)


def wind_of(seed, rnd):
    return ORIG_WIND(seed, rnd)


def new_game(seed, cap=CAP_ROUNDS, hp=HP):
    """Fresh 1v1 state on the default generator (rng order untouched), barrels removed, hp as given."""
    s = sim.new_match(seed, max_turns=2 * cap, worms_per_team=1)
    s.barrels = []
    for w in s.worms: w.hp = hp
    return s


def view(s, team):
    """A copy in which `team` is the team to move (state.team, active(), validate, oracle all read it); wind = this round's wind."""
    v = s.copy(); v.turn = s.turn + team; v.max_turns = 10 ** 6
    return v


def round_of(s): return s.turn // 2


def _ev(): return {"damage": {}, "kills": [], "drowned": []}



# ---------------- movement that keeps the worms apart ----------------
def walk_b(state, w, dx, ev, blocked):
    """sim.walk, but never enters a column in `blocked`."""
    h = state.heights; step = 1 if dx > 0 else -1
    for _ in range(abs(dx)):
        nx = w.x + step
        if nx < 0 or nx >= W or nx in blocked or h[nx] - h[w.x] > sim.CLIMB_MAX: break
        drop = h[w.x] - h[nx]; w.x = nx; _land(state, w, drop, ev)
        if not w.alive or _mines_tripped(state): break
    ev["moved_to"] = w.x


def jump_b(state, w, kind, direction, ev, blocked):
    """sim.jump, but stops before any column in `blocked` (it may not pass over it either)."""
    h = state.heights; dist, clear = sim.JUMPS[kind]; start, top = w.x, h[w.x] + clear; x = start
    for k in range(1, dist + 1):
        nx = start + direction * k
        if nx < 0 or nx >= W or h[nx] > top or nx in blocked: break
        x = nx
    if x != start:
        drop = h[start] - h[x]; w.x = x; _land(state, w, drop, ev)
    ev["moved_to"] = w.x


def shove_b(state, w, dx, ev, blocked):
    """sim._shove, but stops before a column in `blocked`."""
    h = state.heights; step = 1 if dx > 0 else -1; start = w.x
    for _ in range(abs(dx)):
        nx = w.x + step
        if nx < 0 or nx >= W: sim._drown(w, ev); break
        if h[nx] - h[w.x] > sim.CLIMB_MAX or nx in blocked: break
        drop = h[w.x] - h[nx]; w.x = nx; _land(state, w, drop, ev)
        if not w.alive: break
    if w.x != start: ev.setdefault("shoved", []).append([w.id, start, w.x])


def shove_all(s, shoves, ev):
    """shoves = [(worm, dx)]. Blocked columns = the other worm's column before any shove; if both would end in one column, both stop short of it."""
    pos = {w.id: w.x for w in s.worms}
    def run(state, extra):
        evx = _ev()
        for w, dx in shoves:
            ww = next(o for o in state.worms if o.id == w.id)
            other = [pos[o.id] for o in state.worms if o.id != w.id and o.alive]
            shove_b(state, ww, dx, evx if state is not s else ev, set(other) | extra)
        return state
    dry = run(s.copy(), set())
    xs = [w.x for w in dry.worms if w.alive]
    extra = {xs[0]} if len(xs) == 2 and xs[0] == xs[1] else set()
    run(s, extra)

# ---------------- combined blasts ----------------
def blast_many(s, blasts, ev):
    """Apply several blasts as ONE event. blasts = [(cx, cy, kind, depth)]. Order independent: damage and knock are summed per worm from the pre-blast
    positions and ground, craters are unioned (min of the carved lows), falls are checked once, shoves applied in worm order."""
    h = s.heights; hits = {}
    for cx, cy, kind, depth in blasts:
        ev.setdefault("chain", []).append([round(cx, 1), round(cy, 1), kind, depth])
        sp = BLASTS[kind]
        for w in s.alive():
            d = math.sqrt((w.x + 0.5 - cx) ** 2 + (h[w.x] + 1.0 - cy) ** 2)
            if d < sp["radius"]:
                f = 1.0 - d / sp["radius"]; sg = 0 if w.x + 0.5 == cx else (1 if w.x + 0.5 > cx else -1)
                e = hits.setdefault(w.id, [w, 0, 0]); e[1] += max(1, round(sp["damage"] * f)); e[2] += sg * round(sp["knock"] * f)
    old = h[:]
    for cx, cy, kind, depth in blasts:
        cr = BLASTS[kind]["crater"]
        for c in range(max(0, int(cx - cr)), min(W, int(cx + cr) + 1)):
            dx = c + 0.5 - cx
            if abs(dx) < cr:
                low = cy - math.sqrt(cr * cr - dx * dx)
                if h[c] > low: h[c] = max(0, math.floor(low))
    order = [w.id for w in s.worms]
    ordered = sorted(hits.values(), key=lambda e: order.index(e[0].id))
    for w, dmg, _ in ordered: _hurt(w, dmg, ev)
    for w in s.alive():
        if h[w.x] != old[w.x]: _land(s, w, old[w.x] - h[w.x], ev)
    shove_all(s, [(w, kn) for w, _, kn in ordered if w.alive and kn], ev)
    s.mines = [x for x in s.mines if h[x] > 0]; s.crates = [x for x in s.crates if h[x] > 0]


def blast_waves(s, blasts, ev):
    """Blasts, then the mines they (or the shoved worms) set off as the next combined wave, until nothing more goes off."""
    h = s.heights
    while blasts:
        blast_many(s, blasts, ev)
        nxt = []; d = blasts[0][3] + 1
        near = [m for m in s.mines if any(math.hypot(m + 0.5 - cx, h[m] + 1.0 - cy) < BLASTS[k]["radius"] for cx, cy, k, _ in blasts)]
        near += [m for m in _mines_tripped(s) if m not in near]
        for m in near:
            s.mines.remove(m); nxt.append((m + 0.5, h[m] + 1.0, "mine", d))
        blasts = nxt


def trip_mines(s, ev):
    t = _mines_tripped(s)
    if t:
        bl = []
        for m in t: s.mines.remove(m); bl.append((m + 0.5, s.heights[m] + 1.0, "mine", 1))
        blast_waves(s, bl, ev)


# ---------------- one round ----------------
def _solo(s, t, fn):
    """Run fn(copy, worm, ev) on a copy where the other worm is ignored for mines (it still blocks its column: see fn)."""
    c = s.copy(); c.worms[1 - t].hp = 0; ev = _ev(); fn(c, c.worms[t], ev)
    return c, ev


def _merge(s, parts, ev):
    crates = list(s.crates)
    for t, (c, e) in enumerate(parts):
        w, cw = s.worms[t], c.worms[t]
        if w.alive: w.x = cw.x; w.hp = cw.hp
        for k, v in e["damage"].items(): ev["damage"][k] = ev["damage"].get(k, 0) + v
        ev["drowned"] += e["drowned"]; ev["kills"] += [k for k in e["kills"] if k not in ev["kills"]]
        for k in ("crates", "fell"):
            if e.get(k): ev.setdefault(k, []).extend(x for x in e.get(k, []) if x not in ev.get(k, []))      # (fix, a crate taken while walking was not reported)
    s.crates = [x for x in crates if all(x in c.crates for c, _ in parts)]


def _thin(path, step=2):
    pts = [(round(x, 2), round(y, 2)) for x, y in path]
    return [list(p) for p in (pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else []))]


def P_JUMP_D(): return JUMP_D


STEPS = 3
KINDS = ("walk", "jump", "shot")
LEGACY_ORDER = ("walk", "jump", "shot")


def plan_of(a):
    """The 3 step slots of an action: a list of 3 entries (None = idle). With an "order" field (list of walk/jump/shot) the actions run in that order
    from step 1 on, idle after. WITHOUT "order" (Crater 1.5 first version, old matches) the fixed slots walk | jump | shot apply: step 1 = walk, step 2 = jump,
    step 3 = shot, an unused slot is idle (so empty steps are skipped by resolve_round and the old engine's round is reproduced exactly)."""
    if a.get("order"): seq = list(a["order"])[:STEPS]
    else: seq = [("walk" if a.get("move") else None), ("jump" if a.get("jump") else None), "shot"]
    return seq + [None] * (STEPS - len(seq))


def _move_spec(a, kind):
    if kind == "walk": return ("walk", a.get("move", 0))
    return ("jump", 1 if a["jump"].endswith("right") else -1)


def run_moves(s, mv, ev, info):
    """One movement phase: mv[t] = None | ("walk", dx) | ("jump", +-1). Everybody moves from the same pre-phase ground; the other worm's column at the phase start
    blocks; if both would end in one column, both stop one short. Mines go off afterwards (caller). info[t] gets {"type","to","blocked"}."""
    start = [w.x for w in s.worms]

    def run_phase(extra):
        parts = []
        for t in (0, 1):
            m, w = mv[t], s.worms[t]
            if m is None or not w.alive or (m[0] == "walk" and not m[1]): parts.append((s.copy(), _ev())); continue
            blk = {start[1 - t]} | extra.get(t, set())
            if m[0] == "walk": fn = lambda c, ww, e, d=m[1], blk=blk: walk_b(c, ww, d, e, blk)
            else: fn = lambda c, ww, e, d=m[1], blk=blk: jump_b(c, ww, "jump", d, e, blk)
            parts.append(_solo(s, t, fn))
        return parts
    parts = run_phase({})
    xs = [parts[t][0].worms[t].x for t in (0, 1)]
    both_blocked = False
    if all(s.worms[t].alive for t in (0, 1)) and xs[0] == xs[1]:        # both would end in one column: both stop one short, on their own side
        parts = run_phase({0: {xs[0]}, 1: {xs[0]}}); both_blocked = True
    for t in (0, 1):
        m = mv[t]
        if m is None: continue
        info[t] = {"type": m[0], "blocked": False}
        if both_blocked: info[t]["blocked"] = True
        elif m[0] == "jump" or m[1]:                                       # stopped by the other worm's starting column
            d = m[1] if m[0] == "walk" else m[1]; ox = start[1 - t]; lim = abs(m[1]) if m[0] == "walk" else JUMP_D
            if (ox - start[t]) * d > 0 and abs(ox - start[t]) <= lim and parts[t][0].worms[t].x == ox - (1 if d > 0 else -1): info[t]["blocked"] = True
    _merge(s, parts, ev)
    for t in (0, 1):
        if info[t] is not None: info[t]["to"] = s.worms[t].x


def resolve_round(s, acts):
    """Play one round for two VALID actions (acts[team] = validated action dict). Mutates s, appends and returns the round record.
    A round = up to 3 steps; in step k both players' k-th action run at the same time: movements first (no-shared-column rule, mines), then the shots of this
    step are fired from where the shooters now stand and all blasts of the step land together, BEFORE step k+1 (see ORDER_NOTES.md)."""
    with rules():
        r = round_of(s); ev = _ev(); wind = wind_of(s.seed, r)
        plans = [plan_of(a) for a in acts]
        rec = {"round": r, "wind": wind, "actions": [dict(a) for a in acts], "order": [[k for k in p if k] for p in plans], "start": {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]},
               "mines_before": list(s.mines), "crates_before": list(s.crates), "heights_before": s.heights[:], "moves": [{}, {}], "steps": []}
        shots = [None, None]; move_chain, shot_chain = [], []; first_coll = None
        pos = lambda: {"x": [w.x for w in s.worms], "y": [s.heights[w.x] for w in s.worms]}      # LOGGING ONLY both worms' column and ground height now
        pbs = {"start": pos(), "steps": []}
        for k in range(STEPS):
            kinds = [plans[t][k] for t in (0, 1)]
            if not any(kinds): continue
            n = len(rec["steps"]) + 1; chain0 = len(ev.get("chain", [])); d0 = dict(ev["damage"]); k0 = list(ev["kills"]); sh0 = len(ev.get("shoved", [])); fe0 = list(ev.get("fell", []))
            st = {"step": n, "kinds": kinds, "start": {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]}, "moves": [None, None], "shots": [None, None]}
            mv = [None if kinds[t] not in ("walk", "jump") else _move_spec(acts[t], kinds[t]) for t in (0, 1)]
            if any(mv):
                info = [None, None]; run_moves(s, mv, ev, info); trip_mines(s, ev); st["moves"] = info
                for t in (0, 1):
                    if info[t]:
                        key = "move" if info[t]["type"] == "walk" else "jump"
                        rec["moves"][t][key + "_to"] = info[t]["to"]
                        if info[t]["blocked"]: rec["moves"][t][key + "_blocked"] = True
            st["after_move"] = {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]}
            pbs_step = {"step": n, "after_move": pos()}
            st["move_chain"] = list(ev.get("chain", []))[chain0:]; move_chain += st["move_chain"]
            st["heights_mid"] = s.heights[:]; st["mines_mid"] = list(s.mines); st["crates_mid"] = list(s.crates)
            blasts, paths = [], [None, None]
            for t in (0, 1):
                if kinds[t] != "shot": continue
                a, w = acts[t], s.worms[t]
                sh = {"team": t, "step": n, "weapon": a["weapon"], "angle": a["angle"], "power": a["power"], "fired": False}
                if "fuse" in a: sh["fuse"] = a["fuse"]
                if not w.alive: sh["why"] = "died before shooting"
                else:
                    if a["weapon"] in s.ammo[t]: s.ammo[t][a["weapon"]] -= 1
                    path = []
                    x, y, out = fly(s, w, a["angle"], a["power"], a["weapon"], a.get("fuse", 3), path)
                    sh.update(fired=True, from_=[w.x, s.heights[w.x]], impact=[x, y, out]); paths[t] = path
                st["shots"][t] = sh; shots[t] = sh
            coll = collide(paths[0], paths[1]) if COLLIDE_R else None          # both projectiles of THIS step on the same clock (index = time step)
            if coll:
                i, mx, my = coll; st["collision"] = {"step": i, "at": [round(mx, 2), round(my, 2)]}
                if first_coll is None: first_coll = st["collision"]
                for t in (0, 1):
                    paths[t] = paths[t][:i] + [(mx, my)]; st["shots"][t]["impact"] = [mx, my, "collision"]; st["shots"][t]["collided"] = True
            for t in (0, 1):
                sh = st["shots"][t]
                if sh and sh["fired"]:
                    x, y, out = sh["impact"]; sh["path"] = _thin(paths[t]); sh["impact"] = [round(x, 2), round(y, 2), out]
                    if out in ("ground", "worm", "fuse", "collision"): blasts.append((x, y, acts[t]["weapon"], 0))
            c1 = len(ev.get("chain", []))
            if blasts: blast_waves(s, blasts, ev)
            st["shot_chain"] = ev.get("chain", [])[c1:]; shot_chain += st["shot_chain"]
            st["damage"] = {i: v - d0.get(i, 0) for i, v in ev["damage"].items() if v - d0.get(i, 0)}
            st["kills"] = [x for x in ev["kills"] if x not in k0]
            if len(ev.get("shoved", [])) > sh0: st["shoved"] = ev["shoved"][sh0:]
            st["end"] = {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]}
            pbs_step["after_blast"] = pos(); pbs["steps"].append(pbs_step)
            st["heights_end"] = s.heights[:]; st["mines_end"] = list(s.mines); st["crates_end"] = list(s.crates)
            rec["steps"].append(st)
        rec["shots"] = [sh or {"team": t, "fired": False, "why": "no shot"} for t, sh in enumerate(shots)]
        if first_coll: rec["collision"] = first_coll
        rec["move_chain"], rec["shot_chain"] = move_chain, shot_chain
        # legacy aggregate fields (state before the first shot's step / after the last movement of the round)
        first_shot = min((st["step"] for st in rec["steps"] if any(x for x in st["shots"])), default=None)
        pre = next((st for st in rec["steps"] if st["step"] == first_shot), rec["steps"][-1]) if rec["steps"] else None
        wk = next((st for st in rec["steps"] if "walk" in st["kinds"]), None)
        rec["after_move"] = dict(wk["after_move"]) if wk else dict(rec["start"]); rec["after_jump"] = dict(pre["after_move"]) if pre else dict(rec["start"])
        rec["heights_mid"] = pre["heights_mid"] if pre else s.heights[:]; rec["mines_mid"] = pre["mines_mid"] if pre else list(s.mines)
        s.turn = r; _end_of_turn(s, ev); s.turn = 2 * (r + 1)
        rec["damage"] = dict(ev["damage"]); rec["kills"] = list(ev["kills"]); rec["drowned"] = list(ev["drowned"])
        for k in ("shoved", "fell", "crates", "crate_drop"):
            if k in ev: rec[k] = ev[k]
        rec["end"] = {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]}
        pbs["end"] = pos(); rec["positions_by_step"] = pbs
        rec["mines_after"] = list(s.mines); rec["crates_after"] = list(s.crates)
        rec["heights_after"] = s.heights[:]
        s.log.append({k: (v if k != "steps" else [{a: b for a, b in st.items() if not a.startswith(("heights_", "mines_", "crates_"))} for st in v])
                      for k, v in rec.items() if not k.startswith(("heights_", "mines_", "crates_"))})
        return rec


def collide(p0, p1, r=None):
    """First time step at which the two flights are within r cells (both still on the map): (index, mid x, mid y) or None. Paths are lists of (x, y) per step."""
    r = COLLIDE_R if r is None else r
    if not p0 or not p1: return None
    for i in range(min(len(p0), len(p1))):
        (x0, y0), (x1, y1) = p0[i], p1[i]
        if 0 <= x0 < W and 0 <= x1 < W and math.hypot(x0 - x1, y0 - y1) <= r:
            return i, (x0 + x1) / 2, (y0 + y1) / 2
    return None


def terrain_delta(a, b): return [[c, a[c], b[c]] for c in range(len(a)) if a[c] != b[c]]


class Game:
    """One match. step([p0, p1]) with p = {"action": validated dict or None, "invalid": reason or None}. self.end is set when the match is over."""
    def __init__(self, seed, cap=CAP_ROUNDS, hp=HP):
        with rules():
            self.s = new_game(seed, cap, hp)
        self.seed, self.cap, self.rounds, self.end = seed, cap, [], None

    def step(self, parsed):
        bad = [p.get("invalid") or (None if p.get("action") else "no action") for p in parsed]
        if any(bad):
            self.end = {"kind": "double_invalid" if all(bad) else "invalid", "invalid": bad, "round": round_of(self.s),
                        "winner": None if all(bad) else (1 if bad[0] else 0), "scores": [0, 0] if all(bad) else ([0, 1] if bad[0] else [1, 0])}
            self.end["rewards"] = {k: ([v["invalid"]] * 2 if all(bad) else [v["invalid"] if b else v["opp_of_invalid"] for b in bad]) for k, v in REWARD_SCALES.items()}
            return None
        rec = resolve_round(self.s, [p["action"] for p in parsed])
        self.rounds.append(rec)
        if self.s.over():
            a, b = self.s.worms
            if not a.alive and not b.alive: kind, win = "double_kill", None
            elif not a.alive or not b.alive: kind, win = "kill", (1 if not a.alive else 0)
            else:
                win = 0 if a.hp > b.hp else 1 if b.hp > a.hp else None
                kind = "cap" if win is not None else "cap_draw"
            self.end = {"kind": kind, "winner": win, "round": round_of(self.s),
                        "scores": [0.5, 0.5] if win is None else ([1, 0] if win == 0 else [0, 1])}
            self.end["rewards"] = {k: ([v["draw"]] * 2 if win is None else [v["win"], v["loss"]] if win == 0 else [v["loss"], v["win"]]) for k, v in REWARD_SCALES.items()}
        return rec
