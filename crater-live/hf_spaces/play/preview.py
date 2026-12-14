"""Live aim preview for the Space (no Gradio, no model call): the planned walk/jump, the shot from where it would be fired, with the REAL engine physics
(crater.sim.fly under par_sim.rules(), walk_b/jump_b for the movement). Assumes the model stays put (both sides move at the same time).
Angle convention of the engine: 0 = right, 90 = straight up, 180 = left."""
import math
import maps
from crater import sim
from crater15 import par_sim as P

R = {"bazooka": sim.BLASTS["bazooka"], "grenade": sim.BLASTS["grenade"]}


def _damage(spec, cx, cy, x, ground):
    d = math.sqrt((x + 0.5 - cx) ** 2 + (ground + 1.0 - cy) ** 2)
    return max(1, round(spec["damage"] * (1.0 - d / spec["radius"]))) if d < spec["radius"] else 0


def plan(game, seat, walk, jump, weapon, angle, power, fuse, shoot_first=False):
    """-> dict: from (column now), ghost (column after the planned moves), origin, notes, path, impact [x, y, outcome], blast (radius or 0), dmg_model, dmg_self.
    Mirrors resolve_round for a model that stays put: steps in the written order (walk, jump, shot; or shot first), mines go off after a move, a shot-first
    blast lands before the walk. The model's own column blocks walks and jumps."""
    s = game.s.copy(); w = s.worms[seat]; o = s.worms[1 - seat]; x0 = w.x; hp0 = w.hp
    notes = []; res = {}
    with P.rules():
        s.turn = 2 * P.round_of(game.s)                      # same wind as resolve_round
        ev = P._ev(); blocked = {o.x}; spec = sim.BLASTS[weapon]

        def shoot():
            ammo = s.ammo[seat].get(weapon)
            if ammo is not None and ammo <= 0: notes.append(f"no {weapon} left")
            path = []; x, y, out = sim.fly(s, w, int(angle), int(power), weapon, int(fuse), path)
            x, y = round(x, 2), round(y, 2); blast = spec["radius"] if out in ("ground", "worm", "fuse") else 0
            h = s.heights
            res.update(path=[tuple(q) for q in path], impact=[x, y, out], blast=blast, origin=(w.x + 0.5, h[w.x] + 1.5), wind=s.wind, shot_from=w.x,
                       dm=_damage(spec, x, y, o.x, h[o.x]) if blast else 0, hp_before=w.hp)
            if blast and shoot_first: P.blast_waves(s, [(x, y, weapon, 0)], ev)       # lands before the moves

        def mines(what):
            if s.mines and sim._mines_tripped(s):
                h0 = w.hp; P.trip_mines(s, ev); notes.append(f"a mine goes off after the {what}" + (f" (about {h0 - w.hp} damage to you)" if h0 > w.hp else ""))

        def moves():
            if walk:
                want = w.x + int(walk); P.walk_b(s, w, int(walk), ev, blocked)
                if w.x != want: notes.append(f"walk stops at x={w.x} (wanted {want}: " + ("the model stands next" if w.x + (1 if walk > 0 else -1) == o.x else "wall, steep slope or a mine") + ")")
                mines("walk")
            if jump in ("left", "right") and w.alive:
                before = w.x; P.jump_b(s, w, "jump", 1 if jump == "right" else -1, ev, blocked)
                if abs(w.x - before) < P.JUMP_D: notes.append(f"jump is short: {abs(w.x - before)} of {P.JUMP_D} columns (blocked)")
                mines("jump")
        if shoot_first: shoot(); moves()
        else: moves(); shoot()
        ghost = w.x
        if not w.alive: notes.append("you would not survive this")
    ds = _damage(spec, *res["impact"][:2], ghost, game.s.heights[ghost]) if res["blast"] and not shoot_first else 0
    x, y, out = res["impact"]
    return {"from": x0, "ghost": ghost, "origin": res["origin"], "notes": notes, "path": res["path"], "impact": res["impact"], "blast": res["blast"],
            "dmg_model": res["dm"], "dmg_self": ds, "model_x": o.x, "wind": res["wind"], "dist_model": round(abs(x - (o.x + 0.5)), 1), "angle": int(angle), "shot_from": res["shot_from"]}


def readout(pv):
    x, y, out = pv["impact"]
    if out == "out": land = "leaves the map (no blast)"
    elif not pv["blast"]: land = "no blast"
    else: land = f"lands at x={x:.1f}"
    s = f"**Preview** (if the model stays put at x={pv['model_x']}): {land}"
    if pv["blast"]: s += f", distance to model {pv['dist_model']:.1f}, expected damage to model {pv['dmg_model']}" + (f", to you {pv['dmg_self']}" if pv["dmg_self"] else "")
    s += f", wind {pv['wind']:+d}."
    if pv["notes"]: s += " Note: " + "; ".join(pv["notes"]) + "."
    return s
