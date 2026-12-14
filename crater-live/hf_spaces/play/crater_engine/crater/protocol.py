"""Text protocol: what a model reads and what it must write."""
from __future__ import annotations

import json
import re

from .sim import (AIRSTRIKE_OFFSETS, BALLISTIC, BEETLE_SPEED, BEETLE_TIMER, CLIMB_MAX, CRATE_EVERY, CRATE_HP,
                  FALL_SAFE, FIRE_DMG, GRAV, VSCALE, WIND_ACC, FIRE_TURNS, HAZARDS, JUMPS, MOVE_MAX, PUNCH_REACH, TEAM_NAMES, THROWN, W,
                  WEAPONS, State, validate)


def _w(name):
    s = WEAPONS[name]
    return f"up to {s['damage']} damage, blast radius {s['radius']:.0f}"


_P, _BA, _MI, _BL = WEAPONS["punch"], HAZARDS["barrel"], HAZARDS["mine"], HAZARDS["bomblet"]

RULES = f"""You are playing Crater, a turn-based artillery game for two teams (A and B).

MAP: {W} columns, x from 0 (left) to {W - 1} (right). Each column has a ground height. A worm stands
on top of its column. A column with height 0 is water: a worm there drowns. Explosions carve craters.

TURN: the active worm may walk, then may jump, then uses one weapon.
- move: walk up to {MOVE_MAX} columns (negative = left). It cannot climb a step higher than {CLIMB_MAX}.
- jump: "jump-left" / "jump-right" leaps {JUMPS["jump"][0]} columns and clears ground up to {JUMPS["jump"][1]} above where it stands.
  "flip-left" / "flip-right" leaps {JUMPS["flip"][0]} columns and clears up to {JUMPS["flip"][1]}. A jump passes over water and mines in between.
- A drop of more than {FALL_SAFE} hurts.

WEAPONS
- bazooka: angle 0-180 (0 = right, 90 = straight up, 180 = left), power 1-100. Wind pushes it:
  positive wind blows right, negative blows left. Explodes on impact. {_w("bazooka").capitalize()}. Unlimited.
- grenade: angle, power and fuse 1-5 seconds. Ignores wind, bounces, explodes when the fuse ends. {_w("grenade").capitalize()}.
- cluster: thrown like a grenade. Its blast ({_w("cluster")}) throws out 5 bomblets that fly apart
  and explode where they land ({_BL["damage"]} damage, radius {_BL["radius"]:.1f} each).
- bouncer: thrown like a grenade but keeps bouncing far. {_w("bouncer").capitalize()}.
- beetle: dir "left" or "right" and timer {BEETLE_TIMER[0]}-{BEETLE_TIMER[1]} seconds. A walking bomb: it starts on your column, walks
  {BEETLE_SPEED} columns per second, turns round at a step higher than {CLIMB_MAX}, is lost in water, and explodes when the
  timer ends. {_w("beetle").capitalize()}.
- airstrike: target column. Five bombs fall near it (offsets {list(AIRSTRIKE_OFFSETS)}, shifted by wind).
  {_w("airstrike").capitalize()} each.
- punch: dir "left" or "right". Hits the nearest worm within {PUNCH_REACH} columns on that side for {_P["damage"]} damage and shoves
  it up to {_P["knock"]} columns. Unlimited.
- teleport: target column. Moves the active worm there.
- skip: do nothing.
Damage falls off with distance from the blast. Blasts shove worms away and hurt your own team too. A shoved
worm can fall off a ledge, into water, or next to a mine. Limited weapons are listed under AMMO.

OBJECTS
- barrel: explodes when a blast reaches it ({_BA["damage"]} damage, radius {_BA["radius"]:.0f}) and sets the ground around it on fire.
- fire: a worm standing in fire at the end of any turn loses {FIRE_DMG} HP. Fire burns for {FIRE_TURNS} turns.
- mine: explodes when a blast reaches it or a worm stands within 1 column ({_MI["damage"]} damage, radius {_MI["radius"]:.0f}).
- crate: a worm that lands on its column gains {CRATE_HP} HP. A new crate drops every {CRATE_EVERY} turns.
One blast can set off barrels and mines, which can set off more: chains are allowed and count.

WIN: destroy the other team, or have more total HP when the turns run out.

ANSWER with one JSON object on a single line and nothing after it:
{{"plan": "<one short sentence>", "move": <-{MOVE_MAX}..{MOVE_MAX}>, "jump": "<jump-left|jump-right|flip-left|flip-right>", "weapon": "<name>", "angle": <0..180>, "power": <1..100>, "fuse": <1..5>, "target": <0..{W - 1}>, "dir": "<left|right>", "timer": <{BEETLE_TIMER[0]}..{BEETLE_TIMER[1]}>}}
Only include the fields your move needs. An invalid answer skips your turn."""


# ---- opt-in prompt VARIANTS (ablations). PROMPT DEFAULTS: since 12-03 (the author decision) the default prompt of the user-facing
# entry points (shots start, gym new/match/duel with no --variant) is v3. The old v2 prompt is the named variant "short"
# (one-sentence plan, no output cap). "short" and the legacy name "default" are the SAME bytes and must never change:
# the library functions below keep "default" (== "short") as their argument default, so training, probes and every stored
# v2 row stay reproducible. Pin variant="short" explicitly wherever v2 is meant. ----
VARIANTS = ("short", "default", "no_map", "map_only", "rle_terrain", "geometry", "rules_formula", "rules_nonumbers",
            "history0", "think", "steps", "style_aggressive", "style_careful", "style_diverse", "aimassist",
            "weapons_headers", "weapons_prose", "weapons_both", "formula_steps", "free_think", "aimassist_move",
            "v3", "v3+formula", "v3_512", "v3_reason", "v3_noreason")

def physics_text(vscale: float = VSCALE, wind_acc: float = WIND_ACC) -> str:
    """The FLIGHT PHYSICS paragraph with the given constants (defaults = the rules_formula text)."""
    return f"""
FLIGHT PHYSICS (bazooka): the shell starts at the worm's column, 1.5 above the ground. Launch speed is {vscale:g}
units per power point (power 100 = {vscale * 100:.0f} units/s) in the direction of the angle. Gravity pulls it down at
{GRAV:g} units/s^2. Wind adds a sideways acceleration of {wind_acc:g} units/s^2 per wind point (wind +10 = {wind_acc * 10:g}
to the right). It explodes when it touches the ground or comes within 1 unit of a worm. Grenades, cluster, bouncer
ignore wind."""


_PHYSICS = physics_text()

RULES_NONUMBERS = """You are playing Crater, a turn-based artillery game for two teams (A and B).

MAP: a row of columns, x from 0 (left) to the right edge. Each column has a ground height. A worm stands
on top of its column. A column with height 0 is water: a worm there drowns. Explosions carve craters.

TURN: the active worm may walk, then may jump, then uses one weapon.
- move: walk a few columns (negative = left). It cannot climb a step that is too high.
- jump: "jump-left" / "jump-right" leaps a short way; "flip-left" / "flip-right" leaps further and clears higher ground.
  A jump passes over water and mines in between.
- A big drop hurts.

WEAPONS
- bazooka: angle 0-180 (0 = right, 90 = straight up, 180 = left), power 1-100. Wind pushes it:
  positive wind blows right, negative blows left. Explodes on impact. Unlimited.
- grenade: angle, power and fuse 1-5 seconds. Ignores wind, bounces, explodes when the fuse ends.
- cluster: thrown like a grenade. Its blast throws out bomblets that fly apart and explode where they land.
- bouncer: thrown like a grenade but keeps bouncing far.
- beetle: dir "left" or "right" and a timer. A walking bomb: it starts on your column, walks along the ground,
  turns round at a high step, is lost in water, and explodes when the timer ends.
- airstrike: target column. Several bombs fall near it, shifted by wind.
- punch: dir "left" or "right". Hits the nearest worm right next to you and shoves it. Unlimited.
- teleport: target column. Moves the active worm there.
- skip: do nothing.
Damage falls off with distance from the blast. Blasts shove worms away and hurt your own team too. A shoved
worm can fall off a ledge, into water, or next to a mine. Limited weapons are listed under AMMO.

OBJECTS
- barrel: explodes when a blast reaches it and sets the ground around it on fire.
- fire: a worm standing in fire at the end of any turn loses HP. Fire burns for a few turns.
- mine: explodes when a blast reaches it or a worm stands next to it.
- crate: a worm that lands on its column gains HP. New crates drop now and then.
One blast can set off barrels and mines, which can set off more: chains are allowed and count.

WIN: destroy the other team, or have more total HP when the turns run out.

""" + RULES[RULES.index("ANSWER with"):]

_THINK = ("ANSWER: you may first think for up to four short sentences. Then finish with one JSON object on a single "
          "line and nothing after it, with the same fields as below.\n")


_FREE = ("ANSWER: you may reason freely first, as long as you need, with no limit on the plan. Then finish with one JSON object "
         "on a single line and nothing after it, with the same fields as below.\n")


_STEPS = ("ANSWER: before the JSON, work through these four steps, one short line each, in this order: "
          "1 DISTANCE (columns and height difference to the enemy you pick), 2 WIND (which way and how much it moves the shot), "
          "3 WEAPON (which one and why), 4 AIM (angle and power). Then finish with one JSON object on a single line "
          "and nothing after it, with the same fields as below.\n")

_STYLE = {
    "style_aggressive": "PLAYSTYLE: play aggressively. Go for the biggest damage every turn, take risks, and use your strong weapons freely.\n\n",
    "style_careful": "PLAYSTYLE: play carefully. Avoid hurting your own team, only fire when you expect to hit, and keep limited weapons for sure things.\n\n",
    "style_diverse": "PLAYSTYLE: try different weapons. Do not repeat the weapon you or your team just used, and try everything in your AMMO list over time.\n\n",
}

_AIM = ("ANSWER with one JSON object on a single line and nothing after it. The aiming is done for you: you only choose the "
        "weapon and the enemy worm to hit, and the game picks the best angle, power, fuse, direction and timer for that weapon.\n"
        '{"plan": "<one short sentence>", "weapon": "<name>", "target": "<enemy worm id, for example A2>"}\n'
        "Do not give angle, power, fuse, timer, dir or a column. An invalid answer skips your turn.")

_AIM_MOVE = ("ANSWER with one JSON object on a single line and nothing after it. The aiming is done for you: you choose whether to "
             "walk or jump first, the weapon, and the enemy worm to hit; the game then picks the best angle, power, fuse, direction and timer "
             "for that weapon from where you end up.\n"
             '{"plan": "<one short sentence>", "move": <-6..6, optional>, "jump": "<jump-left|jump-right|flip-left|flip-right, optional>", '
             '"weapon": "<name>", "target": "<enemy worm id, for example A2>"}\n'
             "Do not give angle, power, fuse, timer, dir or a column. An invalid answer skips your turn.")

_SIG = {"bazooka": "bazooka(angle: 0..180, power: 1..100)", "grenade": "grenade(angle: 0..180, power: 1..100, fuse: 1..5)",
        "cluster": "cluster(angle: 0..180, power: 1..100, fuse: 1..5)", "bouncer": "bouncer(angle: 0..180, power: 1..100, fuse: 1..5)",
        "beetle": f"beetle(dir: left|right, timer: {BEETLE_TIMER[0]}..{BEETLE_TIMER[1]})", "airstrike": f"airstrike(target: 0..{W - 1})",
        "punch": "punch(dir: left|right)", "teleport": f"teleport(target: 0..{W - 1})", "skip": "skip()"}


def _weapon_block(kind: str) -> str:
    """The WEAPONS section of the rules in one of three styles: headers only, prose only, headers + today's bullets."""
    i, j = RULES.index("WEAPONS\n") + len("WEAPONS\n"), RULES.index("Damage falls off")
    bullets = RULES[i:j].rstrip("\n").split("\n- ")
    bullets = [b[2:] if b.startswith("- ") else b for b in bullets]
    names = [b.split(":")[0].split(" ")[0] for b in bullets]
    if kind == "weapons_both":
        return "WEAPONS\n" + "\n".join(f"- {_SIG[n]}\n  {b.replace(chr(10), chr(10) + '  ')}" for n, b in zip(names, bullets)) + "\n"
    if kind == "weapons_headers":
        out = []
        for n in names:
            sp = WEAPONS[n]
            ret = (f" -> blast(damage={sp['damage']}, radius={sp['radius']:.0f})" if "radius" in sp
                   else f" -> hit(damage={sp['damage']}, knock={sp['knock']})" if n == "punch" else "")
            out.append(f"- {_SIG[n]}{ret}" + ("  # limited, see AMMO" if sp["ammo"] is not None else "  # unlimited"))
        return "WEAPONS (call signatures)\n" + "\n".join(out) + "\n"
    prose = (f"WEAPONS\nThe bazooka is fired at an angle from 0 to 180 degrees (0 is right, 90 is straight up, 180 is left) and a power "
             f"from 1 to 100; wind pushes it, positive wind to the right, and it explodes on impact. Grenades, clusters and bouncers "
             f"are thrown with an angle, a power and a fuse of 1 to 5 seconds; they ignore wind, bounce, and go off when the fuse "
             f"ends. The cluster blast throws out five small bomblets, and the bouncer keeps bouncing far. The beetle is a walking bomb "
             f"that starts on your column, walks in the direction you name and explodes when its timer of {BEETLE_TIMER[0]} to "
             f"{BEETLE_TIMER[1]} seconds ends; it turns round at steps that are too high and is lost in water. The airstrike drops five "
             f"bombs around a target column, shifted by wind. A punch hits the nearest worm within {PUNCH_REACH} columns on the side "
             f"you name and shoves it. Teleport moves your worm to a column you name, and skip does nothing. The bazooka and punch "
             f"are unlimited. Damage and blast radius: " + ", ".join(
                 f"{n} {WEAPONS[n]['damage']}/{WEAPONS[n]['radius']:.0f}" for n in ("bazooka", "grenade", "cluster", "bouncer", "beetle", "airstrike"))
             + f" (airstrike per bomb, cluster per bomblet {_BL['damage']}/{_BL['radius']:.0f} after the main blast).\n")
    return prose


def rules_with_physics(mode: str, vscale: float = VSCALE, wind_acc: float = WIND_ACC, aim: bool = False) -> str:
    """Rules for hidden-physics episodes. mode "stated" = rules_formula with this episode's constants;
    "hidden" = the rules without numbers (rules_nonumbers). aim=True swaps the answer format for aim-assist."""
    if mode == "stated":
        i = RULES.index("WIN:")
        r = RULES[:i] + physics_text(vscale, wind_acc).strip() + "\n\n" + RULES[i:]
    elif mode == "hidden":
        r = RULES_NONUMBERS
    else:
        raise ValueError(f"physics mode must be stated or hidden, got {mode!r}")
    return r[:r.index("ANSWER with")] + _AIM if aim else r


# Opt-in weapons-in-play sets (nested). skip is always allowed. "all 8" = every weapon but skip.
WEAPON_SETS = {2: ("bazooka", "grenade"),
               4: ("bazooka", "grenade", "cluster", "airstrike"),
               8: ("bazooka", "grenade", "cluster", "bouncer", "beetle", "airstrike", "punch", "teleport")}


def rules_with_weapons(text: str, allowed) -> str:
    """`text` (any rules variant) with the WEAPONS bullets cut down to `allowed` (skip stays)."""
    a, b = text.index("WEAPONS\n") + len("WEAPONS\n"), text.index("Damage falls off")
    entries, cur = [], []
    for line in text[a:b].rstrip("\n").split("\n"):
        if line.startswith("- ") and cur:
            entries.append(cur)
            cur = []
        cur.append(line)
    entries.append(cur)
    keep = [e for e in entries if e[0][2:].split(":")[0].strip() in tuple(allowed) + ("skip",)]
    return text[:a] + "\n".join(l for e in keep for l in e) + "\n" + text[b:]


# ---- prompt v3 (the default of the user-facing entry points since 12-03; v2 = "short") ----
DEFAULT_VARIANT = "v3"      # prompt variant of the user-facing entry points (shots start, gym new); "short" = the old v2 prompt
OUTPUT_CAPS = {"v3": 1024, "v3+formula": 1024, "v3_512": 512, "v3_reason": 2048, "v3_noreason": 2048}    # max output tokens (reasoning + JSON) per turn


def max_output_tokens(variant: str = "default"):
    """The output cap a variant asks for, or None (no cap) for every other variant (incl. short/default)."""
    return OUTPUT_CAPS.get(variant)


def is_v3(variant: str | None) -> bool:
    return variant in OUTPUT_CAPS


def _v3_answer(cap: int) -> str:
    template = RULES[RULES.index("ANSWER with"):].split("\n")[1].replace('"plan": "<one short sentence>", ', "")
    return (f"ANSWER: you may reason in plain text first. Then give your move as ONE JSON object on the LAST line of your reply, "
            f"with nothing after it. Your whole reply (reasoning and JSON together) must stay under {cap} tokens: "
            f"a reply that is cut off, or has no complete JSON object with a weapon, skips your turn.\n"
            f"{template}\n"
            "Only include the fields your move needs. An invalid answer skips your turn.")


def _reason_answer(cap: int, reason: bool) -> str:
    """Micro ablation (R/N): same rules, only the ANSWER block differs. R = reason step by step first; N = JSON only, no plan field."""
    template = RULES[RULES.index("ANSWER with"):].split("\n")[1].replace('"plan": "<one short sentence>", ', "")
    head = (f"ANSWER: Reason step by step in plain text first. Then give your move as ONE JSON object on the LAST line of your reply, "
            f"with nothing after it. Your whole reply (reasoning and JSON together) must stay under {cap} tokens: "
            f"a reply that is cut off, or has no complete JSON object with a weapon, skips your turn.\n") if reason else \
           "ANSWER with one JSON object on a single line and nothing after it:\n"
    return head + f"{template}\nOnly include the fields your move needs. An invalid answer skips your turn."


def rules_for(variant: str = "default") -> str:
    if variant == "short":
        variant = "default"            # "short" = the v2 prompt = the legacy "default"
    r = RULES
    if variant in ("v3_reason", "v3_noreason"):
        return RULES[:RULES.index("ANSWER with")] + _reason_answer(OUTPUT_CAPS[variant], variant == "v3_reason")
    if variant in OUTPUT_CAPS:
        base = rules_for("rules_formula") if variant == "v3+formula" else RULES
        return base[:base.index("ANSWER with")] + _v3_answer(OUTPUT_CAPS[variant])
    if variant == "rules_formula":
        i = r.index("WIN:")
        return r[:i] + _PHYSICS.strip() + "\n\n" + r[i:]
    if variant == "rules_nonumbers":
        return RULES_NONUMBERS
    if variant == "think":
        i = r.index("ANSWER with")
        return r[:i] + _THINK + r[i:].split("\n", 1)[1]
    if variant == "formula_steps":
        f = rules_for("rules_formula")
        i = f.index("ANSWER with")
        return f[:i] + _STEPS + f[i:].split("\n", 1)[1]
    if variant == "free_think":
        i = r.index("ANSWER with")
        return r[:i] + _FREE + r[i:].split("\n", 1)[1]
    if variant == "steps":
        i = r.index("ANSWER with")
        return r[:i] + _STEPS + r[i:].split("\n", 1)[1]
    if variant in _STYLE:
        i = r.index("ANSWER with")
        return r[:i] + _STYLE[variant] + r[i:]
    if variant == "aimassist_move":
        return r[:r.index("ANSWER with")] + _AIM_MOVE
    if variant == "aimassist":
        return r[:r.index("ANSWER with")] + _AIM
    if variant.startswith("weapons_"):
        i, j = r.index("WEAPONS\n"), r.index("Damage falls off")
        return r[:i] + _weapon_block(variant) + r[j:]
    return r


def rle_terrain(h) -> list:
    """Run-length description of the heights: 'columns a-b height v'."""
    out, a = [], 0
    for i in range(1, len(h) + 1):
        if i == len(h) or h[i] != h[a]:
            out.append(f"columns {a}-{i - 1} height {h[a]}" if i - 1 > a else f"column {a} height {h[a]}")
            a = i
    return out


def geometry_lines(state: State) -> list:
    w = state.active()
    out = ["SHOT GEOMETRY from your worm (dx = columns to the target, positive = right; dy = target ground minus "
           "yours; wind along = wind pushing the shell toward the target if positive, against it if negative):"]
    for o in state.worms:
        if o.alive and o.team != state.team:
            dx = o.x - w.x
            along = state.wind if dx >= 0 else -state.wind
            out.append(f"{o.id}: dx={dx:+d} dy={state.heights[o.x] - state.heights[w.x]:+d} wind along={along:+d}")
    return out


def ascii_map(state: State, cols_per_char: int = 2, rows_per_char: int = 3) -> str:
    h = state.heights
    top = max(h) + 4
    nrows = top // rows_per_char + 1
    width = W // cols_per_char
    grid = [[" "] * width for _ in range(nrows)]
    for cx in range(width):
        hh = max(h[cx * cols_per_char:(cx + 1) * cols_per_char])
        for r in range(nrows):
            if r * rows_per_char < hh:
                grid[r][cx] = "#"
        if hh == 0:
            grid[0][cx] = "~"
    for xs, ch in ((state.crates, "+"), (state.mines, "*"), (state.barrels, "o"), ([f[0] for f in state.fires], "^")):
        for x in xs:
            grid[min(nrows - 1, h[x] // rows_per_char + 1)][x // cols_per_char] = ch
    for w in state.alive():
        r = min(nrows - 1, state.heights[w.x] // rows_per_char + 1)
        grid[r][w.x // cols_per_char] = w.id[0] if w.team == 0 else w.id[0].lower()
    lines = ["".join(row).rstrip() for row in reversed(grid)]
    while lines and not lines[0]:
        lines.pop(0)
    return "\n".join(lines)


def describe_event(ev: dict) -> str:
    a = ev["action"]
    who = ev["worm"]
    if ev.get("invalid"):
        return f"turn {ev['turn']}: {who} lost the turn (invalid: {ev['invalid']})"
    parts = []
    if "move" in a:
        parts.append(f"walked {a['move']:+d}")
    if "jump" in a:
        parts.append(f"did a {a['jump']}")
    wpn = ev.get("weapon", "skip")
    if (parts or wpn == "teleport") and ev.get("moved_to") is not None and wpn != "teleport":
        parts[-1] += f" to x={ev['moved_to']}"
    if wpn in BALLISTIC:
        x, y, outcome = ev["impacts"][0]
        shot = f"fired {wpn} angle {a['angle']} power {a['power']}"
        if wpn in THROWN:
            shot += f" fuse {a['fuse']}"
        else:
            shot += f" with wind {ev['wind']:+d}"
        where = "it left the map" if outcome in ("out", "timeout") else f"exploded at x={x:.1f} y={y:.1f}"
        if wpn == "cluster" and len(ev["impacts"]) > 1:
            where += ", bomblets at x=" + ", ".join(f"{i[0]:.0f}" for i in ev["impacts"][1:] if i[2] != "out")
        parts.append(f"{shot}: {where}")
    elif wpn == "airstrike":
        xs = ", ".join(f"{i[0]:.0f}" for i in ev.get("impacts", []))
        parts.append(f"called an airstrike on x={a['target']} with wind {ev['wind']:+d}: bombs hit x={xs}")
    elif wpn == "beetle":
        x, _, outcome = ev["impacts"][0]
        end = f"exploded at x={x:.0f}" if outcome == "fuse" else f"was lost at x={x:.0f}"
        parts.append(f"sent a beetle {a['dir']} with timer {a['timer']}: it {end}")
    elif wpn == "punch":
        parts.append(f"punched {a['dir']}: " + (f"hit {ev['punched']}" if ev.get("punched") else "hit nothing"))
    elif wpn == "teleport":
        parts.append(f"teleported to x={a['target']}")
    elif who in ev["kills"]:
        parts.append("died before shooting")
    else:
        parts.append("skipped")
    text = f"turn {ev['turn']}: {who} " + ", then ".join(parts)
    chain = [c for c in ev.get("chain", []) if c[3] > 0]
    if chain:
        text += "; set off: " + ", ".join(f"{c[2]} at x={c[0]:.0f}" for c in chain)
    if ev.get("shoved"):
        text += "; shoved: " + ", ".join(f"{i} x={a_}->{b_}" for i, a_, b_ in ev["shoved"])
    if ev["damage"]:
        text += "; damage: " + ", ".join(f"{k} -{v}" for k, v in ev["damage"].items())
    else:
        text += "; no damage"
    for key, word in (("burned", "burned"), ("fell", "fell"), ("drowned", "drowned")):
        if ev.get(key):
            text += f"; {word}: " + ", ".join(ev[key])
    if ev["kills"]:
        text += "; killed: " + ", ".join(ev["kills"])
    if ev.get("crates"):
        text += "; crate taken: " + ", ".join(f"{i} +{CRATE_HP}" for i, _ in ev["crates"])
    if ev.get("crate_drop") is not None:
        text += f"; a crate dropped at x={ev['crate_drop']}"
    return text


def observe(state: State, history: int = 4, with_map: bool = True, variant: str = "default", allowed=None) -> str:
    """The observation for the team whose turn it is. `variant` is an opt-in ablation (see VARIANTS)."""
    if variant == "short":
        variant = "default"
    if variant == "history0":
        history = 0
    elif variant == "no_map":
        with_map = False
    w = state.active()
    team = TEAM_NAMES[state.team]
    wind = state.wind
    blow = "calm" if wind == 0 else f"blows {'right' if wind > 0 else 'left'}"
    lines = [f"TURN {state.turn + 1} of {state.max_turns}. You are team {team}. "
             f"Active worm: {w.id}. Wind: {wind:+d} ({blow}).".replace("+0 ", "0 "), "", "WORMS"]
    for o in state.worms:
        if o.alive:
            tag = "yours" if o.team == state.team else "enemy"
            lines.append(f"{o.id} ({tag}) x={o.x} ground={state.heights[o.x]} hp={o.hp}")
        else:
            lines.append(f"{o.id} dead")
    ammo = state.ammo[state.team]

    def cols(xs):
        return " ".join(f"x={x}" for x in sorted(xs)) or "none"
    fire = " ".join(f"x={x}({t})" for x, t in sorted(state.fires)) or "none"
    lines += ["", "OBJECTS", f"barrels: {cols(state.barrels)}", f"mines: {cols(state.mines)}",
              f"crates: {cols(state.crates)}", f"fire (turns left): {fire}"]
    if allowed is None:
        lines += ["", "AMMO bazooka=unlimited punch=unlimited " + " ".join(f"{k}={v}" for k, v in ammo.items()), ""]
    else:                                      # opt-in weapon set: only the weapons in play are named
        lines += ["", "AMMO " + " ".join([f"{k}=unlimited" for k in ("bazooka", "punch") if k in allowed] + [f"{k}={v}" for k, v in ammo.items() if k in allowed]), ""]
    h = state.heights
    if variant == "rle_terrain":
        lines += [f"GROUND HEIGHT as runs, columns 0 to {W - 1}:"] + rle_terrain(h)
        with_map = False
    elif variant != "map_only":
        lines.append(f"GROUND HEIGHT for columns 0 to {W - 1}, ten per line:")
        for i in range(0, W, 10):
            lines.append(f"{i:>3}: " + " ".join(f"{v:>2}" for v in h[i:i + 10]))
    if variant == "map_only":
        with_map = True
    if variant == "geometry":
        lines += [""] + geometry_lines(state)
    if with_map:
        lines += ["", "MAP (each character is 2 columns wide and 3 high; capitals = team A, "
                  "lower case = team B, # = ground, ~ = water, o = barrel, * = mine, + = crate, ^ = fire)", ascii_map(state)]
    if state.log and history > 0:
        recent = state.log[-history:]
        if allowed is not None:                # opt-in weapon set: past turns that used a weapon outside the set are left out, so no banned weapon is named
            recent = [e for e in recent if e.get("weapon", "skip") == "skip" or e.get("weapon") in allowed]
        if recent:
            lines += ["", "RECENT TURNS"] + [describe_event(e) for e in recent]
    lines += ["", f"Your move for {w.id}:"]
    return "\n".join(lines)


_JSON = re.compile(r"\{[^{}]*\}")
_DECODER = json.JSONDecoder()
CUT_REASONS = ("length", "max_tokens", "max_output_tokens")


def parse_action_v3(state: State, text: str, finish_reason: str | None = None) -> dict:
    """Prompt-v3 parser: the LAST complete JSON object in the reply that has a "weapon" key. Text before it is fine;
    text after it is tolerated and logged (action["note"]); a code fence is fine. No repair: a reply with no complete
    object (or one cut off by the output cap, finish_reason "length") skips the turn as invalid. "plan" is optional
    and ignored for the game (kept as action["plan"] when it is a string, so v2 replies still parse)."""
    if not isinstance(text, str):
        return {"weapon": "skip", "invalid": "no text"}
    if finish_reason in CUT_REASONS:
        return {"weapon": "skip", "invalid": "reply cut off by the output cap", "truncated": True}
    best = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and "weapon" in obj:
            best = (obj, end)
        i = text.find("{", end if isinstance(obj, dict) else i + 1)
    if best is None:
        return {"weapon": "skip", "invalid": "no JSON object in the answer"}
    raw, end = best
    out = validate(state, raw)
    if isinstance(raw.get("plan"), str):
        out["plan"] = raw["plan"][:300]
    after = text[end:].strip().strip("`").strip()
    if after:
        out["note"] = "text after the JSON object (tolerated)"
    return out


def parse_action(state: State, text: str, variant: str | None = None, finish_reason: str | None = None) -> dict:
    """Take the last JSON object in the model's reply and validate it. With a v3 `variant` the v3 parser is used."""
    if is_v3(variant):
        return parse_action_v3(state, text, finish_reason)
    if not isinstance(text, str):
        return {"weapon": "skip", "invalid": "no text"}
    found = _JSON.findall(text)
    if not found:
        return {"weapon": "skip", "invalid": "no JSON object in the answer"}
    try:
        raw = json.loads(found[-1])
    except ValueError:
        return {"weapon": "skip", "invalid": "JSON does not parse"}
    out = validate(state, raw)
    if isinstance(raw, dict) and isinstance(raw.get("plan"), str):
        out["plan"] = raw["plan"][:300]
    return out


__all__ = ["DEFAULT_VARIANT", "OUTPUT_CAPS", "max_output_tokens", "is_v3", "parse_action_v3", "WEAPON_SETS", "rules_with_weapons", "physics_text", "rules_with_physics", "RULES", "VARIANTS", "rules_for", "observe", "parse_action", "describe_event", "ascii_map", "WEAPONS"]
