"""Question prompts. Rule clauses are WORD-FOR-WORD the game's rules (crater15/wording.py RULES_FULL, formatted with the Crater 1.5 constants; a test checks every clause
is a substring of the formatted game text when the source tree is available). Each family uses only the clauses it needs. The state block copies crater15/prompt.state_parts
(height table, mines, crates) without the "yours/enemy" tags; no history, no ROUND counter, no move instruction. Every prompt says it is a QUESTION, not a move."""
from __future__ import annotations

from .engine import IDS, load_scene

ACTOR_LABEL = "worm_id"     # how question sentences name the acting worm: "worm_id" -> "Worm A1" (old), "player_letter" -> "Player A". Set by generate(actor_label=...).


def actor(i: str, cap: bool = True) -> str:
    """Label of worm id `i` ("A1") in a question sentence."""
    return (f"Player {i[0]}" if ACTOR_LABEL == "player_letter" else f"Worm {i}") if cap else (f"Player {i[0]}" if ACTOR_LABEL == "player_letter" else i)


INTRO_Q = ("You are answering a QUESTION about Crater, an artillery game. Two players, A and B, one worm each (worms A1 and B1). "
           "This is a question about the game, not a move.")
CLAUSES = {
    "MAP": ("MAP: 120 columns, x from 0 (left) to 119 (right). Each column has a ground height. A worm stands\n"
            "on top of its column. A column with height 0 is water: a worm there drowns. Explosions carve craters."),
    "BAZOOKA": ("- bazooka: angle 0-180 (0 = right, 90 = straight up, 180 = left), power 1-100. Wind pushes it:\n"
                "  positive wind blows right, negative blows left. Explodes on impact. Up to 40 damage, blast radius 6. Unlimited."),
    "GRENADE": "- grenade: angle, power and fuse 1-5 seconds. Ignores wind, bounces, explodes when the fuse ends. Up to 40 damage, blast radius 6. Limited: see AMMO.",
    "LEAVES": "A shot that leaves the map does no explosion and no damage.",
    "BLAST": ("Damage falls off with distance from the blast. Blasts shove worms away and hurt your own worm too. A shoved\n"
              "worm can fall off a ledge, into water, or next to a mine. A shot that leaves the map does no explosion and no damage."),
    "MINE": "- mine: explodes when a blast reaches it or ANY worm stands within 1 column, also while the worms are moving (30 damage, radius 5).",
    "CRATE": "- crate: a worm that lands on its column gains 25 HP.",
    "APART": ("Two worms never share a column: a walk or jump that would end on or pass the other worm's column stops in the last free column before it "
              "(the other worm counts where it stood when that step began); if both would end in the same column, both stop one column short."),
    "WALK": ("- walk: walk=<n>, up to 12 columns (negative = left). It cannot climb a step higher than 3. walk=0 is allowed and still uses a step.\n"
             "- jump: jump=left / jump=right leaps 8 columns and clears ground up to 9 above where it stands.\n"
             "  A jump passes over water and mines in between.\n"
             "  A walk or jump that is stopped early (map edge, wall, ledge, mine, other worm) just ends where it stopped; that is not an error."),
    "FALL": "- A drop of more than 6 hurts.",
}
EXTRA_CLAUSES = {   # NOT in the game's rules text: how the engine treats it checked in crater_q/_sim.py _land/walk/jump); not substring-tested against P1
    "CRATE_NOTE": ("  A crate is used up when it is taken. HP is not capped: a worm can end above 100 HP. A walk lands on every column it steps on, so walking over a crate's column\n"
                   "  takes the crate; a jump lands only on its last column, so a crate in a column it flies over stays there."),
}
RULE_CLAUSES = {   # family -> clause ids, in the order they are printed ("weapon" is BAZOOKA or GRENADE of the question)
    "shot_landing": ["MAP", "WEAPON", "LEAVES"],
    "damage": ["MAP", "WEAPON", "BLAST", "MINE", "FALL"],
    "move_outcome": ["MAP", "WALK", "APART", "FALL", "MINE", "CRATE", "CRATE_NOTE"],
    "hit_column": ["MAP", "BAZOOKA", "GRENADE", "LEAVES"],
    "reach_column": ["MAP", "WALK", "APART", "FALL", "MINE", "CRATE", "CRATE_NOTE"],
}
CLOSE = "Reason step by step, then give your answer as \\boxed{...}."
NOT_A_MOVE = "This is a question about the game, not a move."
NOT_A_MOVE_GOAL = "This is a question about the game, not a move: the shot you give is not played."
NOT_A_MOVE_MOVES = "This is a question about the game, not a move: the actions you give are not played."


def wind_text(w: int) -> str:
    return f"{w:+d}".replace("+0", "0") + (" (calm)" if w == 0 else f" (blows {'right' if w > 0 else 'left'})")


def state_block(scene) -> str:
    sc = load_scene(scene)
    h = sc["heights"]
    lines = [f"{i} x={sc['start'][i]} ground={h[sc['start'][i]]} hp={sc['hp'][i]}" for i in IDS]
    cols = lambda xs: " ".join(f"x={x}" for x in sorted(xs)) or "none"
    ammo = "; ".join(f"{i}: bazooka=unlimited grenade={sc['ammo'][i].get('grenade', 0)}" for i in IDS)
    ht = ["GROUND HEIGHT for columns 0 to 119, ten per line:"] + [f"{i:>3}: " + " ".join(f"{v:>2}" for v in h[i:i + 10]) for i in range(0, 120, 10)]
    return (f"Wind: {wind_text(sc['wind'])}.\n\nWORMS\n" + "\n".join(lines) + f"\n\nOBJECTS\nmines: {cols(sc['mines'])}\ncrates: {cols(sc['crates'])}\n\nAMMO {ammo}\n\n" + "\n".join(ht))


def rules_text(family: str, weapon: str | None = None) -> str:
    ids = [("BAZOOKA" if weapon == "bazooka" else "GRENADE") if c == "WEAPON" else c for c in RULE_CLAUSES[family]]
    return "RULES\n" + "\n".join(CLAUSES[c] if c in CLAUSES else EXTRA_CLAUSES[c] for c in ids)


def shot_phrase(weapon, angle, power, fuse=None) -> str:
    return f"a {weapon} with angle {angle} and power {power}" + (f" and fuse {fuse}" if weapon == "grenade" else "")


def compose(family, scene, question, answer_format, weapon=None, goal=False) -> str:
    parts = [INTRO_Q, rules_text(family, weapon), "SITUATION (all of it is as at the start of the round)\n" + state_block(scene), "QUESTION\n" + question,
             "ANSWER FORMAT\n" + answer_format, CLOSE + " " + (goal if isinstance(goal, str) else NOT_A_MOVE_GOAL if goal else NOT_A_MOVE)]
    return "\n\n".join(parts)


def plural(n, unit): return f"{n} {unit}" + ("s" if n != 1 else "")


def q_shot_landing(scene, p, within=1) -> str:
    q = (f"{actor(p['shooter'])} fires {shot_phrase(p['weapon'], p['angle'], p['power'], p.get('fuse'))}. Nobody walks or jumps first: both worms stand where they are listed above. "
         "Where does the shot explode? Give the column x of the explosion (the whole-number part of its x position, 0 to 119), or out if the shot leaves the map.")
    return compose("shot_landing", scene, q, "\\boxed{x=<integer 0-119>} or \\boxed{x=out}. Graded right if within " + plural(within, "column") + " of the true column (x=out must be exactly right). Only the last \\boxed{} counts.", p["weapon"])


def q_damage(scene, p, within=2) -> str:
    q = (f"{actor(p['shooter'])} fires {shot_phrase(p['weapon'], p['angle'], p['power'], p.get('fuse'))}. Both worms stay where they are listed above. "
         "How many HP does each worm lose because of this one shot? Count everything the shot causes: its blast (the shooter is hurt too), mines it sets off, falls after a shove, and drowning "
         "(a worm that drowns loses all its HP). A worm cannot lose more HP than it has. Give " + ("Player A's loss as dmgA and Player B's loss as dmgB." if ACTOR_LABEL == "player_letter" else "A1's loss as dmgA and B1's loss as dmgB."))
    return compose("damage", scene, q, "\\boxed{dmgA=<integer> dmgB=<integer>}. Graded right if each value is within " + str(within) + " HP of the true value (both must be). Only the last \\boxed{} counts.", p["weapon"])


def action_text(a) -> str:
    return f"walk={a[1]:d}" if a[0] == "walk" else f"jump={'right' if a[1] > 0 else 'left'}"


def q_move_outcome(scene, p) -> str:
    steps = ", then ".join(f"{k + 1}. {action_text(a)}" for k, a in enumerate(p["actions"]))
    other = [i for i in IDS if i != p["mover"]][0]
    q = (f"{actor(p['mover'])} does these actions, one after the other: {steps}. {actor(other)} stays where it is and nobody fires. "
         f"Where does {actor(p['mover'], False)} end up, and how many HP does it have then? Give its column x (0 to 119) and its HP.")
    return compose("move_outcome", scene, q, "\\boxed{x=<integer 0-119> hp=<integer>}. Graded right only if both x and hp are exact. Only the last \\boxed{} counts.")


def q_hit_column(scene, p) -> str:
    q = (f"{actor(p['shooter'])} will fire one shot from where it stands (no walk, no jump); the other worm does nothing. Give a shot whose explosion lands within 2 columns of column {p['target']} "
         f"(the explosion's column x must satisfy {p['target'] - 2} <= x <= {p['target'] + 2}; a shot that leaves the map is wrong). Use the wind and the ground shown above. "
         "Any shot that works is right. A grenade can only be used if its AMMO is more than 0.")
    fmt = ("\\boxed{bazooka angle=<0..180> power=<1..100>} or \\boxed{grenade angle=<0..180> power=<1..100> fuse=<1..5>}. One shot only, no walk, no jump, no JSON, no quotes, no curly braces "
           "inside the box, no spaces around =. Only the last \\boxed{} counts.")
    return compose("hit_column", scene, q, fmt, goal=True)


def q_reach_column(scene, p) -> str:
    other = [i for i in IDS if i != p["mover"]][0]
    q = (f"{actor(p['mover'])} wants to stand in column {p['target']} at the end of its moves. Give the actions that bring it there: at most one walk and at most one jump, run in the order you write them "
         f"(one or two actions). {actor(other)} stays where it is and nobody fires. The worm must still be alive and end in exactly column {p['target']} (not next to it). "
         "Use the ground, mines, water and the other worm shown above. Any sequence of actions that works is right.")
    fmt = ("\\boxed{walk=<-12..12>}, \\boxed{jump=left} / \\boxed{jump=right}, or two of them in the order they run, for example \\boxed{walk=7 jump=right}. Moves only: NO shot (no bazooka, grenade, angle, power), "
           "no JSON, no quotes, no curly braces inside the box, no spaces around =. A walk or a jump may be used at most once. Graded right only if the worm ends alive in exactly that column (exact, not within 1). Only the last \\boxed{} counts.")
    return compose("reach_column", scene, q, fmt, goal=NOT_A_MOVE_MOVES)


PROMPTS = {"shot_landing": q_shot_landing, "damage": q_damage, "move_outcome": q_move_outcome, "hit_column": q_hit_column, "reach_column": q_reach_column}
