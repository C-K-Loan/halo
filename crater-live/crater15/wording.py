"""Crater 1.5 prompt wording: STRINGS ONLY (no logic). Edit the sentences here; everything else (prompt.py) only fills them in.
Placeholders are {UPPERCASE} names (filled by prompt.fill) or {lowercase} fields of the round-result lines (filled by str.format in prompt.py).
Sections: A rule sentences (parallel play), B answer blocks, C instruction, D the 'previous round' result lines.
ORDER rule: (each player does at most one walk, one jump, one shot per round in a CHOSEN order; compact answers only). Rule-sentence wording follows crater1-step0-prep.md, 'Prompt impact'."""

# ---- C. fixed lines (SPIRAL wording, from crater/spiral_env.py, plus the the author instruction) -------------------------------------
GAME_LINE = "You are playing a two-player artillery game. Make valid moves to win."
INSTRUCTION = "Reason step by step, then give your move as \\boxed{...}."

# ---- A. rules ----------------------------------------------------------------------------------------------------------------
INTRO = "You are playing Crater, an artillery game. Two players, A and B, one worm each."

MAP = ("MAP: {MAP_W} columns, x from 0 (left) to {MAP_LAST} (right). Each column has a ground height. A worm stands\n"
       "on top of its column. A column with height 0 is water: a worm there drowns. Explosions carve craters.")

ROUND = ("ROUND: both players choose their moves at the same time and neither sees the other's choice. Each player may do at most one walk, one jump and one shot "
         "in a round, and chooses the ORDER of them (for example: shoot, then jump, then walk). A round has up to 3 steps. In step 1 both players' first actions happen at the same time, "
         "then in step 2 both players' second actions, then step 3. Inside one step: first all walks and jumps happen, then the shots of that step are fired from where the shooters now stand "
         "and the explosions of that step happen together, before the next step begins. A worm that dies does nothing in the later steps. A player who lists fewer than 3 actions does nothing "
         "in the remaining steps. Every move must contain exactly one shot.")
WORMS_APART = ("Two worms never share a column: a walk or jump that would end on or pass the other worm's column stops in the last free column before it "
               "(the other worm counts where it stood when that step began); if both would end in the same column, both stop one column short.")
SHOTS_COLLIDE = ("Shots fired in the same step can hit each other: if the two shots come within {COLLIDE_R} column of each other at the same moment, both explode at that point. "
                 "A shot flies and lands (a grenade's fuse runs out) inside its own step, so a shot fired in step 1 has already exploded before the enemy's step 2.")

ROUND_SHORT = ("RULES: both players choose at the same time and neither sees the other's choice. Each player may do at most one walk, one jump and one shot per round, in an order of "
               "their choice, up to 3 steps. In each step both players' next actions happen at the same time: first walks and jumps, then the shots of that step are fired from where "
               "the shooters now stand and their explosions happen together, before the next step. A worm that dies does nothing in later steps. Every move needs exactly one shot.")

# P1 FINAL no examples of any kind -> the full-rules ROUND sentence without the "(for example: shoot, then jump, then walk)" order example
ROUND_FULL = ROUND.replace(" (for example: shoot, then jump, then walk)", "")
assert ROUND_FULL != ROUND

RULES_FULL = INTRO + "\n\n" + MAP + """

""" + ROUND_FULL + " " + WORMS_APART + " " + SHOTS_COLLIDE + """
- walk: walk=<n>, up to {WALK_MAX} columns (negative = left). It cannot climb a step higher than {CLIMB_MAX}. walk=0 is allowed and still uses a step.
- jump: jump=left / jump=right leaps {JUMP_DIST} columns and clears ground up to {JUMP_CLEAR} above where it stands.
  A jump passes over water and mines in between.
  A walk or jump that is stopped early (map edge, wall, ledge, mine, other worm) just ends where it stopped; that is not an error.
- A drop of more than {FALL_SAFE} hurts.

WEAPONS
- bazooka: angle 0-180 (0 = right, 90 = straight up, 180 = left), power 1-100. Wind pushes it:
  positive wind blows right, negative blows left. Explodes on impact. Up to 40 damage, blast radius 6. Unlimited.
- grenade: angle, power and fuse 1-5 seconds. Ignores wind, bounces, explodes when the fuse ends. Up to 40 damage, blast radius 6. Limited: see AMMO.
Damage falls off with distance from the blast. Blasts shove worms away and hurt your own worm too. A shoved
worm can fall off a ledge, into water, or next to a mine. A shot that leaves the map does no explosion and no damage.

OBJECTS
- mine: explodes when a blast reaches it or ANY worm stands within 1 column, also while the worms are moving (30 damage, radius 5).
- crate: a worm that lands on its column gains 25 HP. A new crate drops every {CRATE_EVERY} rounds.

WIN: destroy the other worm, or have more HP after {ROUND_CAP} rounds (equal HP is a draw). If both worms die in the same round it is a draw."""

RULES_SHORT = INTRO + """

""" + ROUND_SHORT + " " + WORMS_APART + " " + SHOTS_COLLIDE + """
- walk: up to {WALK_MAX} columns (negative = left). It cannot climb a step higher than {CLIMB_MAX}.
- jump: jump=left or jump=right, leaps {JUMP_DIST} columns.
- bazooka: angle 0-180 (0 = right, 90 = straight up, 180 = left), power 1-100. Explodes on impact.
- grenade: angle, power and fuse 1-5 seconds. Bounces, explodes when the fuse ends. Limited: see AMMO.
- wind: pushes the bazooka: positive wind blows right, negative blows left. The grenade ignores wind.
- mines: a mine explodes when a blast reaches it or ANY worm stands within 1 column, also while the worms are moving.
- water: a column with height 0 is water: a worm there drowns.
- damage: falls off with distance from the blast. Blasts hurt your own worm too.
- win: destroy the other worm, or have more HP after {ROUND_CAP} rounds. If both worms die in the same round it is a draw."""

# P5 variant of the short rules: the jump line without the JSON name
RULES_SHORT_COMPACT = RULES_SHORT           # (same text now: jump is written jump=left / jump=right in the compact answer)

# P3 (no rules): the action list
ACTIONS = """ACTIONS (fields of your answer; each at most once, you choose their order)
- walk: walk=<-{WALK_MAX}..{WALK_MAX}>
- jump: jump=<left|right>
- bazooka: bazooka angle=<0..180> power=<1..100>
- grenade: grenade angle=<0..180> power=<1..100> fuse=<1..5>"""

# ---- B. answer blocks (compact only; the JSON answer was dropped in -----------------------------------------------------
ANSWER_COMPACT = """ANSWER: your final answer is up to three actions inside \\boxed{}, separated by spaces, written in the order you want them to happen:
walk=<-{WALK_MAX}..{WALK_MAX}>, jump=<left|right>, and bazooka angle=<0..180> power=<1..100> or grenade angle=<0..180> power=<1..100> fuse=<1..5>.
Use each action at most once (one walk, one jump, one shot). Exactly one shot (bazooka or grenade) is required. The actions run in the order written: step 1 is the first one, step 2 the second, step 3 the third.
No JSON, no quotes, no curly braces inside the box. Only the last \\boxed{} counts. A reply that is cut off, has no \\boxed{}, has no shot, uses an action twice, lists more than 3 actions, names
any weapon other than bazooka or grenade, has a value outside its range or list, has a number that is not whole, has any other word or anything else in the box (including < >, or spaces around =),
has a grenade without fuse or a bazooka with fuse, or fires a grenade when none is left (see AMMO) is an invalid move. An invalid move ends the match at once and counts as a loss with an extra penalty (worse than a normal loss).
Examples: \\boxed{bazooka angle=45 power=80} and \\boxed{walk=-3 jump=left grenade angle=60 power=70 fuse=3} and \\boxed{grenade angle=60 power=70 fuse=3 walk=8}"""
ANSWER_JSON = ANSWER_COMPACT          # kept as a name for the P1-P4 templates: they now show the compact answer too (the JSON object cannot express an order)

# P1c: compact answer, field spec only (NO example answers)
ANSWER_COMPACT_SPEC = ANSWER_COMPACT.split("\nExamples:")[0]

# ---- state block labels ---------------------------------------------------------------------------------------------------------
ROUND_LINE = "ROUND {round} of {cap}. You are team {team} (worm {worm}). Wind: {wind} ({blow})."
STATE_BLOCK = """{ROUND_LINE}

WORMS
{WORM_LINES}

OBJECTS
{OBJECTS}

AMMO {AMMO}

{HEIGHT_TABLE}"""
YOUR_MOVE = "Your move for {worm} (the enemy chooses at the same time):"
GEOMETRY = ("GEOMETRY to {enemy}: distance {dist} columns to the {side}; height difference {dh:+d} (enemy ground minus yours); "
            "straight line between the two column tops {los}.")

# ---- D. 'previous round' lines (history, written per STEP; both players see the same facts, you/enemy swap per seat) -------------
HIST_HEADER = "ROUND {round} of {cap} RESULT (both players chose at the same time, wind was {wind}; what happened, step by step)"
HIST_TITLE = "LAST {n} ROUNDS"          # shown above the history block when it holds more than one round: 'LAST 2 ROUNDS'
HIST_TITLE_ONE = "PREVIOUS ROUND"
STEP_HEAD = "Step {n}:"
LINE_YOU = "You ({worm}) {acts}."
LINE_ENEMY = "Enemy ({worm}) {acts}."
ACT_IDLE = "did nothing"
ACT_DEAD = "was already dead"
ACT_WALK = "walked {move:+d} to x={x}"
ACT_WALK_ASKED = " (asked {asked:+d})"
ACT_WALK0 = "stood still (walk 0) at x={x}"
ACT_JUMP = "jumped {side} to x={x}"
ACT_SHOT = "fired {weapon} angle {angle} power {power}{fuse}: exploded at x={ix:.1f} y={iy:.1f}, {dist} from {target}"
ACT_SHOT_FUSE = " fuse {fuse}"
ACT_SHOT_COLLIDED = "fired {weapon} angle {angle} power {power}{fuse}: it collided with the other shot in the air, both exploded at x={ix:.1f} y={iy:.1f}, {dist} from {target}"
ACT_BLOCKED = " (stopped short: the other worm's column)"
ACT_SHOT_LOST = "fired {weapon} angle {angle} power {power}{fuse}: it left the map"
ACT_NOSHOT = "died before shooting"
DIST = "{d:.1f} columns"
TARGET_YOU = "you"
LINE_STEP_DAMAGE = "Damage in this step: you took {you} ({yid} {yhp0} -> {yhp1}), enemy took {foe} ({fid} {fhp0} -> {fhp1})."
LINE_DAMAGE = "Damage in the round: you took {you} ({yid} {yhp0} -> {yhp1}), enemy took {foe} ({fid} {fhp0} -> {fhp1})."
LINE_SHOVED = "Shoved: {items}."
LINE_SETOFF = "Set off: {items}."
LINE_EXTRA = "{items}."
LINE_DIED_NONE = "Nobody died."
LINE_STEP_DIED_YOU = "You died in this step."
LINE_STEP_DIED_ENEMY = "Enemy died in this step."
LINE_STEP_DIED_BOTH = "Both worms died in this step."
LINE_DIED_BOTH = "Both worms died in this round: draw."
LINE_DIED_ENEMY = "Enemy died. You win."
LINE_DIED_YOU = "You died. You lose."
LINE_POS = "Positions now: {yid} x={yx}, {fid} x={fx}."
LINE_INVALID_YOU = "Your answer was invalid ({why}): the match ends and you lose it with the invalid-answer penalty."
LINE_INVALID_ENEMY = "The enemy's answer was invalid: the match ends and you win it."
LINE_INVALID_BOTH = "Both answers were invalid: the match ends and both lose with the invalid-answer penalty."
