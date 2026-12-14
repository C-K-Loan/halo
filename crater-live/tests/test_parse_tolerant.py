#!/usr/bin/env python3
"""Tests of crater_p2/parse_tolerant.py both forms accepted, strict negatives stay invalid, P1/default parser untouched outside the context, log field present, kinds. `python3 tests/test_parse_tolerant.py`"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from crater15 import par_sim as PS, parse
from crater_p2 import parse_tolerant as PT
from crater_p2.bazooka_only import bazooka_only
FAILS = []
def check(n, c, i=""):
    print(("PASS " if c else "FAIL ") + n, i)
    if not c: FAILS.append(n)
box = lambda t: "reasoning\n\\boxed{%s}" % t
with PS.rules(): v = PS.view(PS.Game(3000, cap=15).s, 0)
def P(t, fin="stop", raw=False): return parse.parse_reply(v, t if raw else box(t), fin, "compact")
with PS.rules(): pass
# outside the context: untouched strict behaviour (P1 / default)
with PS.rules(): r = P("angle=45 power=62"); check("outside lineage mode: missing word still invalid, no extra key", r["invalid"] and "weapon_word_missing" not in r)
try:
    with PT.tolerant(): check("tolerant() outside bazooka-only refused", False)
except RuntimeError: check("tolerant() outside bazooka-only refused", True)
orig = (parse.parse_reply, parse.parse_order)
with PT.lineage_mode():
    a, b = P("walk=5 bazooka angle=45 power=62"), P("walk=5 angle=45 power=62")
    check("form 1 with word accepted, flag False", a["invalid"] is None and a["weapon_word_missing"] is False and a["action"]["weapon"] == "bazooka")
    check("form 2 without word accepted as bazooka, flag True", b["invalid"] is None and b["weapon_word_missing"] is True and b["action"]["weapon"] == "bazooka" and b["action"]["angle"] == 45 and b["action"]["power"] == 62)
    check("both forms give the same action", {k: a["action"][k] for k in ("move", "angle", "power", "weapon", "order")} == {k: b["action"][k] for k in ("move", "angle", "power", "weapon", "order")})
    for t, ordr in (("angle=45 power=62", ["shot"]), ("walk=5 angle=45 power=62", ["walk", "shot"]), ("angle=45 power=62 walk=5", ["shot", "walk"]), ("jump=left angle=45 power=62 walk=-3", ["jump", "shot", "walk"]), ("power=62 angle=45", ["shot"])):
        r = P(t); check(f"order kept: {t!r}", r["invalid"] is None and r["action"]["order"] == ordr, str(r["invalid"]))
    check("uppercase ANGLE=45 POWER=62 accepted (case-insensitive as before)", P("ANGLE=45 POWER=62")["invalid"] is None)
    neg = {"range power 101": "angle=45 power=101", "range angle 181": "angle=181 power=5", "range power 0": "angle=45 power=0", "range walk 13": "walk=13 angle=45 power=5", "not whole": "angle=45.5 power=5", "only angle": "angle=45", "only power": "power=50",
           "no shot": "walk=3 jump=left", "braces": "{angle=45 power=5}", "quotes": "angle='45' power=5", "other word": "hello angle=45 power=5", "spaces around =": "angle = 45 power=5", "angle twice": "angle=45 angle=46 power=5",
           "duplicate walk": "walk=1 walk=2 angle=45 power=5", "duplicate jump": "jump=left jump=right angle=45 power=5", "4 actions": "walk=1 jump=left walk=2 angle=45 power=5", "bad jump": "jump=up angle=45 power=5",
           "grenade named": "grenade angle=45 power=5 fuse=3", "grenade no fuse": "grenade angle=45 power=5", "other weapon named": "cluster angle=45 power=5", "word in front of box text": "Bazooka! angle=45 power=5", "angle=<n> placeholder": "angle=<45> power=5", "empty": ""}
    for k, t in neg.items(): r = P(t); check(f"strict negative: {k}", r["invalid"] is not None, str(r["invalid"])[:60])
    check("no box invalid", P("no box here", raw=True)["invalid"] is not None and P("no box here", raw=True)["weapon_word_missing"] is False)
    check("cut-off invalid even with a good box", P("angle=45 power=5", fin="length")["invalid"] is not None)
    check("last box counts (a bad last box after a good one is invalid)", parse.parse_reply(v, "\\boxed{angle=45 power=5} then \\boxed{angle=999 power=5}", "stop", "compact")["invalid"] is not None)
    check("named weapon never touched: 'bazooka angle=45' (no power) invalid, flag False", P("bazooka angle=45")["invalid"] is not None and P("bazooka angle=45")["weapon_word_missing"] is False)
    k = {t: PT.classify(box(t) if "boxed" not in t else t)["kind"] for t in ("angle=45 power=62", "bazooka angle=45 power=62", "angle=45 power=101", "walk=1 walk=2 bazooka angle=4 power=5", "hello bazooka angle=4 power=5", "walk=3", "walk=1 jump=left walk=2 jump=right bazooka angle=4 power=5")}
    check("classify kinds", list(k.values()) == ["ok_weapon_word_missing", "ok", "range", "duplicate_action", "other_word", "no_shot", "duplicate_action"], str(list(k.values())))
    check("classify: no_box / cut_off", PT.classify("hi")["kind"] == "no_box" and PT.classify(box("bazooka angle=4 power=5"), "length")["kind"] == "cut_off")
    check("classify: 4 actions (3 distinct + dup caught as duplicate) / too many", PT.classify(box("walk=1 jump=left bazooka angle=4 power=5 walk=2"))["kind"] in ("duplicate_action", "too_many_actions"))
check("parse functions restored after the context", (parse.parse_reply, parse.parse_order) == orig and PS.ALLOWED == ("bazooka", "grenade"))
with PS.rules(): check("restored: strict again outside", parse.parse_reply(v, box("angle=45 power=62"), "stop", "compact")["invalid"] is not None)
# the env path: P2SeatEpisode inside lineage mode
from crater_p2 import core as K
with PT.lineage_mode():
    ep = K.P2SeatEpisode(20261215, 0, 0, cap=15); r1 = ep.advance(box("angle=90 power=1"), "stop", box("bazooka angle=90 power=1"), "stop")
    check("env crater_p2 (P2SeatEpisode.advance) accepts the no-word reply inside lineage mode", r1["own_valid"] and r1["opp_valid"], str(r1.get("own_invalid")))
print("RESULT", "GREEN" if not FAILS else f"RED {FAILS}"); sys.exit(1 if FAILS else 0)
