"""Tolerant parser mode of the NEW lineage only. NEW FILE; crater15/parse.py, crater_p1* and crater_p2/bazooka_only.py are untouched.
Inside `tolerant()` / `lineage_mode()` (which REQUIRES bazooka-only mode: parse allowed weapons == ('bazooka',)) a box that has angle=<n> and power=<n> but NO weapon word at all is read as a bazooka shot: the word 'bazooka'
is inserted before the first angle=/power= token (so the shot keeps its place in the action order) and the normal strict parser runs. Everything else is exactly as strict as before: ranges, whole numbers, other words, braces,
quotes, duplicates, more than 3 actions, missing box, cut-off, a shot is still required, a named weapon other than bazooka is still invalid (a box that names ANY weapon word is never touched).
(Existing strict behaviour left as is, not tightened: a plus sign like angle=+45 parses, case is ignored.)
parse_reply results get one extra key: weapon_word_missing (True when the word was absent and the tolerance applied). classify(text, finish) -> invalid-reply KIND for the counters / logs:
  ok | ok_weapon_word_missing | no_box | cut_off | range (out of range, not whole, missing value) | duplicate_action | other_word (unknown token, braces, other weapon, bad jump side) | no_shot | too_many_actions | other"""
from __future__ import annotations
import contextlib, os, re, sys, threading
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from crater import sim
from crater15 import par_sim as P, parse
from crater_p2.bazooka_only import bazooka_only

_TL = threading.local()
_STATE = {"depth": 0, "saved": None}
_SPLIT = re.compile(r"[\s,;]+")
KINDS = ("ok", "ok_weapon_word_missing", "no_box", "cut_off", "range", "duplicate_action", "other_word", "no_shot", "too_many_actions", "other")


def _is_weapon(tok): return tok in ("bazooka", "grenade") or tok in sim.WEAPONS


def add_weapon_word(content: str):
    """-> (content with 'bazooka' inserted | None). Only when no token is a weapon word and an angle= and a power= token exist; braces/quotes are left to the strict parser."""
    if any(c in content for c in "{}\"'"): return None
    toks = [t for t in _SPLIT.split(content.strip()) if t]; low = [t.lower() for t in toks]
    if any(_is_weapon(t) for t in low): return None
    first = next((i for i, t in enumerate(low) if t.startswith(("angle=", "power="))), None)
    if first is None or not any(t.startswith("angle=") for t in low) or not any(t.startswith("power=") for t in low): return None
    return " ".join(toks[:first] + ["bazooka"] + toks[first:])


def weapon_word_missing_in(content: str) -> bool:
    return add_weapon_word(content) is not None


def _make(orig_order, orig_reply):
    def parse_order(view, content):
        alt = add_weapon_word(content)
        if alt is None: return orig_order(view, content)
        _TL.missing = True
        a, why, note = orig_order(view, alt)
        return a, why, (note + "; " if note else "") + "weapon word missing: bazooka assumed"
    def parse_reply(view, text, finish=None, grammar="json"):
        _TL.missing = False
        r = orig_reply(view, text, finish, grammar)
        r["weapon_word_missing"] = bool(getattr(_TL, "missing", False)); _TL.missing = False
        return r
    return parse_order, parse_reply


@contextlib.contextmanager
def tolerant():
    """Patch crater15.parse.parse_order / parse_reply (re-entrant). Refuses to run outside bazooka-only mode."""
    if P.ALLOWED != ("bazooka",): raise RuntimeError("parse_tolerant needs bazooka-only mode (crater_p2.bazooka_only.bazooka_only()); use lineage_mode()")
    if _STATE["depth"] == 0:
        _STATE["saved"] = (parse.parse_order, parse.parse_reply); po, pr = _make(*_STATE["saved"]); parse.parse_order, parse.parse_reply = po, pr
    _STATE["depth"] += 1
    try: yield
    finally:
        _STATE["depth"] -= 1
        if _STATE["depth"] == 0: parse.parse_order, parse.parse_reply = _STATE["saved"]; _STATE["saved"] = None


@contextlib.contextmanager
def lineage_mode():
    """bazooka-only engine/parser/bot + weapon-word tolerance: THE context for every stage of the new lineage."""
    if P.ALLOWED == ("bazooka",):             # already inside bazooka_only (not re-entrant itself): only add the tolerance
        with tolerant(): yield
    else:
        with bazooka_only(), tolerant(): yield


_REF = {}
def classify(text, finish="stop", strict=False) -> dict:
    """-> {'kind': one of KINDS, 'reason': str|None, 'weapon_word_missing': bool}. strict=True: no weapon-word tolerance (kinds for runs made before must then be called inside or outside bazooka_only). Runs the tolerant parser on a fixed reference state (rules do not depend on the state)."""
    with (bazooka_only() if strict and P.ALLOWED != ("bazooka",) else lineage_mode() if not strict else contextlib.nullcontext()):    # strict = how the replies of a run WITHOUT the tolerance count
        if "v" not in _REF:
            with P.rules(): _REF["v"] = P.view(P.Game(3000, cap=15).s, 0)
        r = parse.parse_reply(_REF["v"], text, finish, "compact")
    why = r["invalid"]; miss = bool(r.get("weapon_word_missing"))
    if why is None: kind = "ok_weapon_word_missing" if miss else "ok"
    elif why.startswith("reply cut off"): kind = "cut_off"
    elif why.startswith("no \\boxed") or why == "no text": kind = "no_box"
    elif "duplicate" in why or "given twice" in why or "listed twice" in why: kind = "duplicate_action"
    elif why.startswith("no shot"): kind = "no_shot"
    elif why.startswith("more than"): kind = "too_many_actions"
    elif "must be between" in why or "whole number" in why or "outside" in why: kind = "range"
    elif why.startswith(("unknown token", "answer must be plain", "weapon ", "jump must be", "a grenade needs", "fuse is only", "two weapons", "no grenade")): kind = "other_word"
    else: kind = "other"
    return {"kind": kind, "reason": why, "weapon_word_missing": miss}
