"""Crater 1.5 ALTERNATING-TURN wording. The simultaneous strings are IMPORTED untouched from wording.py; every alternating sentence is derived from them by an exact-substring replace that is
asserted (so a change of a simultaneous sentence cannot silently desynchronise the two modes). Only the sentences that differ because the players alternate change; everything else (map, walk,
jump, weapons, objects, answer grammar, instruction, state block) is the SAME text as the locked P1.
Changed sentences (see results/crater15_alt_P1_rendered_built.md for the rendered diff): ROUND, WORMS_APART (the 'stops short / same column' clause), SHOTS_COLLIDE (dropped), mine line (6 chars),
WIN (round -> turn), answer line ('run one after the other'), ROUND_LINE (+ You move FIRST / SECOND), YOUR_MOVE (no 'chooses at the same time'), the history block (per TURN)."""
from __future__ import annotations
from . import wording as S

SIM = S                                   # the untouched simultaneous strings (never modified here)

# ---- A. rules ----------------------------------------------------------------------------------------------------------------
ROUND = ("ROUND: the players move one after the other. In every round the first player takes a whole turn, then the second player takes a whole turn and sees what happened. "
         "A turn is at most one walk, one jump and one shot, in the ORDER you choose; they happen one after the other, each from the ground and positions the one before it left. "
         "If a worm dies the match is over at once. Every move must contain exactly one shot.")
WORMS_APART = "Two worms never share a column: a walk or jump that would end on or pass the other worm's column stops in the last free column before it."
MINE_OLD = "also while the worms are moving"; MINE_NEW = "also while a worm is moving"
WIN_OLD = "If both worms die in the same round it is a draw."; WIN_NEW = "If both worms die in the same turn it is a draw."
ANSWER_OLD = "The actions run in the order written: step 1 is the first one, step 2 the second, step 3 the third."
ANSWER_NEW = "The actions run one after the other in the order written."


def _sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:60], text.count(old))
    return text.replace(old, new)


def _rules(full):
    t = _sub(full, S.ROUND_FULL, ROUND)
    t = _sub(t, S.WORMS_APART, WORMS_APART)
    t = _sub(t, " " + S.SHOTS_COLLIDE, "")
    t = _sub(t, MINE_OLD, MINE_NEW)
    return _sub(t, WIN_OLD, WIN_NEW)


RULES_FULL = _rules(S.RULES_FULL)
ANSWER_COMPACT = _sub(S.ANSWER_COMPACT, ANSWER_OLD, ANSWER_NEW)
ANSWER_COMPACT_SPEC = ANSWER_COMPACT.split("\nExamples:")[0]
assert ANSWER_COMPACT_SPEC == _sub(S.ANSWER_COMPACT_SPEC, ANSWER_OLD, ANSWER_NEW)

# ---- state block labels ------------------------------------------------------------------------------------------------------
ROLE_FIRST = "You move FIRST in every round."
ROLE_SECOND = "You move SECOND in every round: the enemy has already played this round."
ROUND_LINE = S.ROUND_LINE + " {ROLE}"
YOUR_MOVE = "Your move for {worm}:"
assert S.YOUR_MOVE.replace(" (the enemy chooses at the same time)", "") == YOUR_MOVE

# ---- D. history, written per TURN (the mover sees what the other player did) -------------------------------------------------------------
HIST_TITLE = "LAST {n} TURNS"
HIST_TITLE_ONE = "PREVIOUS TURN"
HIST_HEADER = "ROUND {round} of {cap}, turn of {who} ({worm}), wind was {wind}:"
WHO_YOU, WHO_ENEMY = "You", "Enemy"
LINE_ACT = "{who} ({worm}) {act}."                                   # one line per action, in the order played (acts: wording.ACT_*)
LINE_DAMAGE = "Damage in this turn: you took {you} ({yid} {yhp0} -> {yhp1}), enemy took {foe} ({fid} {fhp0} -> {fhp1})."
LINE_DIED_BOTH = "Both worms died in this turn: draw."
# reused untouched from wording.py: ACT_*, DIST, TARGET_YOU, LINE_SHOVED, LINE_SETOFF, LINE_EXTRA, LINE_DIED_NONE/ENEMY/YOU, LINE_POS
