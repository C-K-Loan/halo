"""Crater 1.5 prompt builder: every turn is a FRESH prompt = rules text + current state (height table only, no map) + last 2 rounds (both players' moves
and results) + instruction. The prompt comes from a TEMPLATE FILE (templates/P1.txt .. P5.txt; the author's own P1-P5 drop in) with {UPPERCASE}
placeholders; the sentences live in wording.py. Lines starting with '#' in a template are comments; '#% grammar=compact' selects the P5 answer parser.
Placeholders: GAME_LINE RULES_FULL RULES_SHORT RULES_SHORT_COMPACT ACTIONS ANSWER_JSON ANSWER_COMPACT INSTRUCTION YOUR_MOVE | STATE (= ROUND_LINE, WORMS, OBJECTS,
AMMO, height table) or its parts ROUND_LINE WORM_LINES OBJECTS AMMO HEIGHT_TABLE | HISTORY (last 2 rounds, empty in round 1) | GEOMETRY |
constants MAP_W MAP_LAST WALK_MAX CLIMB_MAX JUMP_DIST JUMP_CLEAR FALL_SAFE ROUND_CAP CRATE_EVERY | legacy names of the alternating-turn templates:
TURN_LINE (=ROUND_LINE) ACTIVE (=worm id) LAST_SHOT_AND_HISTORY (=HISTORY) TURN_CAP (=ROUND_CAP) INSTRUCTION. Unknown placeholders are left as they are
(missing_placeholders() lists them)."""
from __future__ import annotations
import os, re
from . import par_sim as P, wording as W
from crater import sim

HERE = os.path.dirname(os.path.abspath(__file__))
PH = re.compile(r"\{([A-Z][A-Z_0-9]*)\}")
HISTORY_ROUNDS = 2
DEFAULT_TEMPLATE = os.path.join(HERE, "templates", "P2.txt")


def fill(text, vals): return PH.sub(lambda m: str(vals[m.group(1)]) if m.group(1) in vals else m.group(0), text)


def load_template(path):
    """-> (text, meta). Comment lines ('#...') dropped; '#% key=value' lines go to meta."""
    meta, out = {}, []
    for l in open(path).read().split("\n"):
        if l.startswith("#%"):
            k, _, v = l[2:].strip().partition("="); meta[k.strip()] = v.strip()
        elif not l.startswith("#"): out.append(l)
    return "\n".join(out).strip("\n"), meta


def consts(cap):
    return {"MAP_W": sim.W, "MAP_LAST": sim.W - 1, "WALK_MAX": P.WALK, "CLIMB_MAX": sim.CLIMB_MAX, "JUMP_DIST": P.JUMP_D, "JUMP_CLEAR": P.JUMP_C,
            "FALL_SAFE": sim.FALL_SAFE, "ROUND_CAP": cap, "TURN_CAP": cap, "CRATE_EVERY": sim.CRATE_EVERY, "COLLIDE_R": f"{P.COLLIDE_R:g}" if P.COLLIDE_R else "0"}


def _cols(xs): return " ".join(f"x={x}" for x in sorted(xs)) or "none"


def state_parts(s, seat, cap):
    """Observation blocks for `seat` at the start of round round_of(s) (nobody's choice is visible)."""
    r = P.round_of(s); wind = P.wind_of(s.seed, r); me = s.worms[seat]
    blow = "calm" if wind == 0 else f"blows {'right' if wind > 0 else 'left'}"
    wl = []
    for o in s.worms:
        tag = "yours" if o.team == seat else "enemy"
        wl.append(f"{o.id} ({tag}) x={o.x} ground={s.heights[o.x]} hp={o.hp}" if o.alive else f"{o.id} dead")
    ammo = "bazooka=unlimited " + " ".join(f"{k}={v}" for k, v in s.ammo[seat].items() if k in P.ALLOWED)
    h = s.heights
    ht = [f"GROUND HEIGHT for columns 0 to {sim.W - 1}, ten per line:"] + [f"{i:>3}: " + " ".join(f"{v:>2}" for v in h[i:i + 10]) for i in range(0, sim.W, 10)]
    return {"ROUND_LINE": W.ROUND_LINE.format(round=r + 1, cap=cap, team=sim.TEAM_NAMES[seat], worm=me.id, wind=f"{wind:+d}".replace("+0", "0"), blow=blow),
            "WORM_LINES": "\n".join(wl), "OBJECTS": f"mines: {_cols(s.mines)}\ncrates: {_cols(s.crates)}", "AMMO": ammo, "HEIGHT_TABLE": "\n".join(ht), "ACTIVE": me.id}


def geometry_line(s, seat):
    me, en = s.worms[seat], s.worms[1 - seat]; h = s.heights
    dx, dh = en.x - me.x, h[en.x] - h[me.x]
    if dx == 0: return W.GEOMETRY.format(enemy=en.id, dist=0, side="right", dh=dh, los="clear")
    step = 1 if dx > 0 else -1
    rises = [(h[x] - (h[me.x] + dh * (x - me.x) / dx), x) for x in range(me.x + step, en.x, step)]
    top, at = max(rises) if rises else (0, None)
    los = f"blocked, highest obstacle rises {top:.1f} above the line at x={at}" if top > 0 else "clear"
    return W.GEOMETRY.format(enemy=en.id, dist=abs(dx), side="right" if dx > 0 else "left", dh=dh, los=los)


# ---- the previous-round text ------------------------------------------------------------------------------------------------------
def _acts(rec, t, you):  # legacy
    a, sh = rec["actions"][t], rec["shots"][t]; parts = []
    if a.get("move"): parts.append(W.ACT_WALK.format(move=a["move"], x=rec["moves"][t]["move_to"]) + (W.ACT_BLOCKED if rec["moves"][t].get("move_blocked") else ""))
    if a.get("jump"): parts.append(W.ACT_JUMP.format(side=a["jump"].replace("jump-", ""), x=rec["moves"][t]["jump_to"]) + (W.ACT_BLOCKED if rec["moves"][t].get("jump_blocked") else ""))
    fuse = W.ACT_SHOT_FUSE.format(fuse=sh["fuse"]) if "fuse" in sh else ""
    if not sh["fired"]: parts.append(W.ACT_NOSHOT)
    else:
        ix, iy, out = sh["impact"]
        if out in ("out", "timeout"): parts.append(W.ACT_SHOT_LOST.format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse))
        else:
            ex = rec["after_jump"]["x"][1 - t]; target = P_NAMES[1 - t] if you else W.TARGET_YOU
            parts.append((W.ACT_SHOT_COLLIDED if sh.get("collided") else W.ACT_SHOT).format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse, ix=ix, iy=iy,
                                           dist=W.DIST.format(d=abs(ix - (ex + 0.5))), target=target))
    return ", then ".join(parts)




def describe_round_v1(rec, seat, cap):
    """Result block of a round recorded by the FIRST engine (no steps): old wording kept as it was."""
    me, fo = seat, 1 - seat; ids = P_NAMES
    L = [W.HIST_HEADER.format(round=rec["round"] + 1, cap=cap, wind=f"{rec['wind']:+d}".replace("+0", "0")),
         W.LINE_YOU.format(worm=ids[me], acts=_acts(rec, me, True)), W.LINE_ENEMY.format(worm=ids[fo], acts=_acts(rec, fo, False))]
    dm = rec["damage"]; hp0, hp1 = rec["start"]["hp"], rec["end"]["hp"]
    L.append(W.LINE_DAMAGE.format(you=dm.get(ids[me], 0), yid=ids[me], yhp0=hp0[me], yhp1=hp1[me], foe=dm.get(ids[fo], 0), fid=ids[fo], fhp0=hp0[fo], fhp1=hp1[fo]))
    tail = []
    if rec.get("shoved"): tail.append(W.LINE_SHOVED.format(items=", ".join(f"{i} x={a}->{b}".replace("->", " -> ") for i, a, b in rec["shoved"])))
    chain = [c for c in rec["move_chain"] + rec["shot_chain"] if c[3] > 0]
    if chain: tail.append(W.LINE_SETOFF.format(items=", ".join(f"{c[2]} at x={c[0]:.0f}" for c in chain)))
    if rec.get("crates"): tail.append(W.LINE_EXTRA.format(items="Crate taken: " + ", ".join(f"{i} +{sim.CRATE_HP}" for i, _ in rec["crates"])))
    if rec.get("crate_drop") is not None: tail.append(W.LINE_EXTRA.format(items=f"A crate dropped at x={rec['crate_drop']}"))
    k = rec["kills"]
    tail.append(W.LINE_DIED_NONE if not k else W.LINE_DIED_BOTH if len(k) > 1 else W.LINE_DIED_YOU if k[0] == ids[me] else W.LINE_DIED_ENEMY)
    L.append(" ".join(tail))
    L.append(W.LINE_POS.format(yid=ids[me], yx=rec["end"]["x"][me], fid=ids[fo], fx=rec["end"]["x"][fo]))
    return "\n".join(L)

def _step_acts(st, rec, t, you):
    """What worm t did in step st (one action or none), wording section D."""
    kind = st["kinds"][t]; a = rec["actions"][t]
    if st["start"]["hp"][t] <= 0: return W.ACT_DEAD
    if kind is None: return W.ACT_IDLE
    if kind in ("walk", "jump"):
        m = st["moves"][t]; blk = W.ACT_BLOCKED if m and m.get("blocked") else ""; x = m["to"] if m else st["start"]["x"][t]
        if kind == "walk":
            real = x - st["start"]["x"][t]                                  # columns really moved (the requested walk may have been stopped early)
            ask = W.ACT_WALK_ASKED.format(asked=a["move"]) if a.get("move") and a["move"] != real else ""
            return (W.ACT_WALK.format(move=real, x=x) + ask if a.get("move") else W.ACT_WALK0.format(x=x)) + blk
        return W.ACT_JUMP.format(side=a["jump"].replace("jump-", ""), x=x) + blk
    sh = st["shots"][t]; fuse = W.ACT_SHOT_FUSE.format(fuse=sh["fuse"]) if "fuse" in sh else ""
    if not sh["fired"]: return W.ACT_NOSHOT
    ix, iy, out = sh["impact"]
    if out in ("out", "timeout"): return W.ACT_SHOT_LOST.format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse)
    ex = st["after_move"]["x"][1 - t]; target = P_NAMES[1 - t] if you else W.TARGET_YOU
    return (W.ACT_SHOT_COLLIDED if sh.get("collided") else W.ACT_SHOT).format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse, ix=ix, iy=iy,
                                                                           dist=W.DIST.format(d=abs(ix - (ex + 0.5))), target=target)


P_NAMES = ("A1", "B1")


def describe_round(rec, seat, cap):
    """The result block of one round as `seat` sees it, STEP by step (both players' action of each step together). Wording: wording.py section D.
    Facts per step: real final positions, blocked-by-column notes, collisions, damage, shoves, mines set off, deaths; round totals at the end."""
    if "steps" not in rec: return describe_round_v1(rec, seat, cap)
    me, fo = seat, 1 - seat; ids = P_NAMES
    L = [W.HIST_HEADER.format(round=rec["round"] + 1, cap=cap, wind=f"{rec['wind']:+d}".replace("+0", "0"))]
    for st in rec["steps"]:
        L.append(W.STEP_HEAD.format(n=st["step"]) + " " + W.LINE_YOU.format(worm=ids[me], acts=_step_acts(st, rec, me, True)) + " " +
                 W.LINE_ENEMY.format(worm=ids[fo], acts=_step_acts(st, rec, fo, False)))
        sub = []
        dm, h0, h1 = st["damage"], st["start"]["hp"], st["end"]["hp"]
        if dm: sub.append(W.LINE_STEP_DAMAGE.format(you=dm.get(ids[me], 0), yid=ids[me], yhp0=h0[me], yhp1=h1[me], foe=dm.get(ids[fo], 0), fid=ids[fo], fhp0=h0[fo], fhp1=h1[fo]))
        if st.get("shoved"): sub.append(W.LINE_SHOVED.format(items=", ".join(f"{i} x={a} -> {b}" for i, a, b in st["shoved"])))
        chain = [c for c in st["move_chain"] + st["shot_chain"] if c[3] > 0]
        if chain: sub.append(W.LINE_SETOFF.format(items=", ".join(f"{c[2]} at x={c[0]:.0f}" for c in chain)))
        k = st["kills"]
        if k: sub.append(W.LINE_STEP_DIED_BOTH if len(k) > 1 else W.LINE_STEP_DIED_YOU if k[0] == ids[me] else W.LINE_STEP_DIED_ENEMY)
        if sub: L.append("  " + " ".join(sub))
    dm = rec["damage"]; hp0, hp1 = rec["start"]["hp"], rec["end"]["hp"]
    L.append(W.LINE_DAMAGE.format(you=dm.get(ids[me], 0), yid=ids[me], yhp0=hp0[me], yhp1=hp1[me], foe=dm.get(ids[fo], 0), fid=ids[fo], fhp0=hp0[fo], fhp1=hp1[fo]))
    tail = []
    if rec.get("crates"): tail.append(W.LINE_EXTRA.format(items="Crate taken: " + ", ".join(f"{i} +{sim.CRATE_HP}" for i, _ in rec["crates"])))
    if rec.get("crate_drop") is not None: tail.append(W.LINE_EXTRA.format(items=f"A crate dropped at x={rec['crate_drop']}"))
    k = rec["kills"]
    tail.append(W.LINE_DIED_NONE if not k else W.LINE_DIED_BOTH if len(k) > 1 else W.LINE_DIED_YOU if k[0] == ids[me] else W.LINE_DIED_ENEMY)
    L.append(" ".join(tail))
    L.append(W.LINE_POS.format(yid=ids[me], yx=rec["end"]["x"][me], fid=ids[fo], fx=rec["end"]["x"][fo]))
    return "\n".join(L)


def describe_end(end, seat):
    """Result line of an ENDED match (invalid answers); kills/draws are in describe_round."""
    if end["kind"] == "double_invalid": return W.LINE_INVALID_BOTH
    if end["kind"] == "invalid": return W.LINE_INVALID_YOU.format(why=end["invalid"][seat]) if end["invalid"][seat] else W.LINE_INVALID_ENEMY
    return ""


def history_text(rounds, seat, cap, n=HISTORY_ROUNDS):
    rs = rounds[-n:]
    if not rs: return ""
    title = W.HIST_TITLE.format(n=len(rs)) if len(rs) > 1 else W.HIST_TITLE_ONE
    return title + "\n" + "\n\n".join(describe_round(r, seat, cap) for r in rs)


def build_prompt(game, seat, template=DEFAULT_TEMPLATE):
    """-> (prompt text, meta). `game` = par_sim.Game (state at the start of the round, rounds so far)."""
    tpl, meta = load_template(template) if not isinstance(template, tuple) else template
    cap, s = game.cap, game.s
    c = consts(cap); parts = state_parts(s, seat, cap)
    cv = lambda t: fill(fill(t, {"WORMS_APART": W.WORMS_APART, "SHOTS_COLLIDE": W.SHOTS_COLLIDE}), c)
    vals = dict(c); vals.update(parts)
    vals.update(GAME_LINE=W.GAME_LINE, INSTRUCTION=W.INSTRUCTION, YOUR_MOVE=W.YOUR_MOVE.format(worm=parts["ACTIVE"]), RULES_FULL=cv(W.RULES_FULL),
                RULES_SHORT=cv(W.RULES_SHORT), RULES_SHORT_COMPACT=cv(W.RULES_SHORT_COMPACT), ACTIONS=cv(W.ACTIONS), ANSWER_JSON=cv(W.ANSWER_JSON),
                ANSWER_COMPACT=cv(W.ANSWER_COMPACT), ANSWER_COMPACT_SPEC=cv(W.ANSWER_COMPACT_SPEC), TURN_LINE=parts["ROUND_LINE"], HISTORY=history_text(game.rounds, seat, cap), GEOMETRY=geometry_line(s, seat))
    vals["ENEMY_ID"] = P_NAMES[1 - seat]          # used by the PFa/PFb templates (additive)
    vals["LAST_SHOT_AND_HISTORY"] = vals["HISTORY"]
    vals["STATE"] = fill(W.STATE_BLOCK, vals)
    text = re.sub(r"\n{3,}", "\n\n", fill(tpl, vals)).strip("\n")
    return text, meta


def missing_placeholders(template):
    tpl, _ = load_template(template)
    known = set(consts(25)) | {"ROUND_LINE", "WORM_LINES", "OBJECTS", "AMMO", "HEIGHT_TABLE", "ACTIVE", "GAME_LINE", "INSTRUCTION", "YOUR_MOVE", "RULES_FULL", "RULES_SHORT",
             "RULES_SHORT_COMPACT", "ACTIONS", "ANSWER_JSON", "ANSWER_COMPACT", "ANSWER_COMPACT_SPEC", "TURN_LINE", "HISTORY", "GEOMETRY", "LAST_SHOT_AND_HISTORY", "STATE", "ENEMY_ID"}
    return sorted(set(PH.findall(tpl)) - known)
