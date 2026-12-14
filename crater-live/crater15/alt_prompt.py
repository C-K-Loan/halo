"""Crater 1.5 ALTERNATING-TURN prompt builder. Same locked template templates/P1.txt (read only, never edited), same fillers (prompt.consts / state_parts / fill), alternating wording from
alt_wording.py. Every turn is a FRESH prompt: rules + current state (the mover sees the result of the other player's turn) + the last N turns (alt_config.CFG.history_turns, default 2: the
enemy's last turn and your own previous turn, chronological) + your move + instruction. build_prompt(game, seat) takes an alt_sim.AltGame."""
from __future__ import annotations
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import prompt as Pr, wording as S, alt_wording as A
from crater15.alt_config import CFG
from crater import sim

P1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "P1.txt")
NAMES = Pr.P_NAMES


def _act(st, rec, t, you):
    """One action of worm t (the mover) in step st of a turn record, wording.py section D."""
    kind = st["kinds"][t]; a = rec["action"]
    if kind in ("walk", "jump"):
        m = st["moves"][t]; blk = S.ACT_BLOCKED if m and m.get("blocked") else ""; x = m["to"] if m else st["start"]["x"][t]
        if kind == "walk":
            real = x - st["start"]["x"][t]; mv = a.get("move", 0)
            ask = S.ACT_WALK_ASKED.format(asked=mv) if mv and mv != real else ""
            return (S.ACT_WALK.format(move=real, x=x) + ask if mv else S.ACT_WALK0.format(x=x)) + blk
        return S.ACT_JUMP.format(side=a["jump"].replace("jump-", ""), x=x) + blk
    sh = st["shots"][t]; fuse = S.ACT_SHOT_FUSE.format(fuse=sh["fuse"]) if "fuse" in sh else ""
    if not sh["fired"]: return S.ACT_NOSHOT
    ix, iy, out = sh["impact"]
    if out in ("out", "timeout"): return S.ACT_SHOT_LOST.format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse)
    target = NAMES[1 - t] if you else S.TARGET_YOU
    return S.ACT_SHOT.format(weapon=sh["weapon"], angle=sh["angle"], power=sh["power"], fuse=fuse, ix=ix, iy=iy, dist=S.DIST.format(d=abs(ix - (sh["enemy_x"] + 0.5))), target=target)


def describe_turn(rec, viewer, cap):
    """The result block of ONE turn as `viewer` sees it: one line per action in the order played, then damage, shoves, mines set off, crates, deaths, positions."""
    t = rec["team"]; you = t == viewer; me, fo = viewer, 1 - viewer; ids = NAMES; who = A.WHO_YOU if you else A.WHO_ENEMY
    L = [A.HIST_HEADER.format(round=rec["round"] + 1, cap=cap, who=who, worm=ids[t], wind=f"{rec['wind']:+d}".replace("+0", "0"))]
    for st in rec["steps"]: L.append(A.LINE_ACT.format(who=who, worm=ids[t], act=_act(st, rec, t, you)))
    dm = rec["damage"]; hp0, hp1 = rec["start"]["hp"], rec["end"]["hp"]
    L.append(A.LINE_DAMAGE.format(you=dm.get(ids[me], 0), yid=ids[me], yhp0=hp0[me], yhp1=hp1[me], foe=dm.get(ids[fo], 0), fid=ids[fo], fhp0=hp0[fo], fhp1=hp1[fo]))
    tail = []
    if rec.get("shoved"): tail.append(S.LINE_SHOVED.format(items=", ".join(f"{i} x={a} -> {b}" for i, a, b in rec["shoved"])))
    chain = [c for c in rec.get("chain", []) if c[3] > 0]
    if chain: tail.append(S.LINE_SETOFF.format(items=", ".join(f"{c[2]} at x={c[0]:.0f}" for c in chain)))
    if rec.get("crates"): tail.append(S.LINE_EXTRA.format(items="Crate taken: " + ", ".join(f"{i} +{sim.CRATE_HP}" for i, _ in rec["crates"])))
    if rec.get("crate_drop") is not None: tail.append(S.LINE_EXTRA.format(items=f"A crate dropped at x={rec['crate_drop']}"))
    k = rec["kills"]
    tail.append(S.LINE_DIED_NONE if not k else A.LINE_DIED_BOTH if len(k) > 1 else S.LINE_DIED_YOU if k[0] == ids[me] else S.LINE_DIED_ENEMY)
    L.append(" ".join(tail)); L.append(S.LINE_POS.format(yid=ids[me], yx=rec["end"]["x"][me], fid=ids[fo], fx=rec["end"]["x"][fo]))
    return "\n".join(L)


def history_text(game, viewer, n=None):
    ts = game.turns[-(n or CFG.history_turns):]
    if not ts: return ""
    title = A.HIST_TITLE.format(n=len(ts)) if len(ts) > 1 else A.HIST_TITLE_ONE
    return title + "\n" + "\n\n".join(describe_turn(t, viewer, game.cap) for t in ts)


def build_prompt(game, seat, template=P1):
    """-> (prompt text, meta). `game` = alt_sim.AltGame with `seat` to move (its state already holds the other player's turn of this round)."""
    tpl, meta = Pr.load_template(template) if not isinstance(template, tuple) else template
    cap, s = game.cap, game.s; assert s.turn == 2 * (game.ply // 2)
    c = Pr.consts(cap); parts = Pr.state_parts(s, seat, cap); cv = lambda t: Pr.fill(t, c)
    parts["ROUND_LINE"] = parts["ROUND_LINE"] + " " + (A.ROLE_FIRST if seat == game.first else A.ROLE_SECOND)
    vals = dict(c); vals.update(parts)
    vals.update(GAME_LINE=S.GAME_LINE, INSTRUCTION=S.INSTRUCTION, YOUR_MOVE=A.YOUR_MOVE.format(worm=parts["ACTIVE"]), RULES_FULL=cv(A.RULES_FULL), ANSWER_COMPACT=cv(A.ANSWER_COMPACT),
                ANSWER_COMPACT_SPEC=cv(A.ANSWER_COMPACT_SPEC), TURN_LINE=parts["ROUND_LINE"], HISTORY=history_text(game, seat))
    vals["STATE"] = Pr.fill(S.STATE_BLOCK, vals)
    text = re.sub(r"\n{3,}", "\n\n", Pr.fill(tpl, vals)).strip("\n")
    return text, meta
