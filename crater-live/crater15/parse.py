"""Crater 1.5 answer parsing. A reply is a move only if the LAST \\boxed{...} holds one. NEW ORDER rule): the answer is up to three compact
fields in the order they run: walk=N, jump=left|right, WEAPON angle=N power=N [fuse=N] (each action type at most once, exactly one weapon action) ->
grammar "compact" (strict: no braces/quotes) -> action dict with an "order" list. Grammar "json" = tolerant legacy: compact if the box has no braces/quotes,
else the old JSON object (no order: fixed walk, jump, shot slots). Grammar "compact1" = the old unordered compact grammar. Anything else is INVALID (and an invalid answer ends the match): no box, cut off, unparseable, unknown field value,
skip, a weapon other than bazooka/grenade, a jump other than jump-left/jump-right (flip dropped), walk over 12, no grenade left."""
from __future__ import annotations
import json, re
from . import par_sim as P
from crater import protocol as proto, sim

CUT = ("length", "max_tokens", "max_output_tokens")


def boxed_contents(text):
    """Contents of every brace-matched \\boxed{...}, in order (nested braces counted)."""
    out, i = [], text.find("\\boxed{")
    while i != -1:
        j, depth = i + len("\\boxed{"), 1
        while j < len(text) and depth:
            depth += (text[j] == "{") - (text[j] == "}"); j += 1
        if depth == 0: out.append(text[i + len("\\boxed{"):j - 1])
        i = text.find("\\boxed{", i + 1)
    return out


def _check(action):
    """Restricted-set rules on top of sim.validate: None = fine, else the reason."""
    if action.get("invalid"): return action["invalid"]
    if action.get("weapon") == "skip": return "skip is not allowed"
    if action.get("weapon") not in P.ALLOWED: return f"weapon {action.get('weapon')!r} is not in play"
    return None


def parse_json(view, content):
    """JSON content of the box; the outer braces may be missing (then they are added). -> (action | None, reason | None, note)"""
    a = proto.parse_action_v3(view, content)
    note = ""
    if a.get("invalid") and "{" not in content:
        alt = proto.parse_action_v3(view, "{" + content.strip().strip(",") + "}")
        if not alt.get("invalid"): a, note = alt, "boxed content had no outer braces; added"
    if a.get("invalid") == "no JSON object in the answer":      # message only: a box with a valid JSON object but no weapon is still invalid
        try: obj = json.loads(content if "{" in content else "{" + content.strip().strip(",") + "}")
        except ValueError: obj = None
        if isinstance(obj, dict) and "weapon" not in obj: a = dict(a, invalid="move has no shot (weapon missing)")
    bad = _check(a)
    if bad: return None, bad, note
    a.pop("note", None); a.pop("plan", None)
    return a, None, note


_TOK = re.compile(r"^(walk|move|jump|angle|power|fuse)=(.+)$")


def parse_compact1(view, content):
    """OLD P5 grammar (no order): whitespace (or comma) separated tokens, any order: walk=<int> jump=<left|right> bazooka|grenade angle=<int> power=<int> fuse=<int>."""
    if any(c in content for c in "{}\"'"): return None, "compact answer must not contain braces or quotes", ""
    raw, weapon = {}, None
    for tok in [t for t in re.split(r"[\s,]+", content.strip()) if t]:
        if tok in ("bazooka", "grenade") or tok in sim.WEAPONS:
            if weapon: return None, "two weapons named", ""
            weapon = tok; continue
        m = _TOK.match(tok)
        if not m: return None, f"unknown token {tok!r}", ""
        k, v = m.groups()
        if k in ("walk", "move"): k = "move"
        if k in raw: return None, f"{k} given twice", ""
        if k == "jump":
            side = v.replace("jump-", "")
            if side not in ("left", "right"): return None, f"jump must be left or right, got {v!r}", ""
            raw["jump"] = "jump-" + side
        else:
            try: raw[k] = int(v)
            except ValueError: return None, f"{k} must be a whole number", ""
    if not weapon: return None, "no weapon", ""
    raw["weapon"] = weapon
    a = sim.validate(view, raw)
    bad = _check(a)
    return (None, bad, "") if bad else (a, None, "")


def to_compact(a):
    """Action dict (with optional "order") -> compact box text, fields in execution order (no order: walk, jump, shot)."""
    parts = {"walk": f"walk={a['move']}" if "move" in a else None, "jump": f"jump={a['jump'].replace('jump-', '')}" if a.get("jump") else None,
             "shot": f"{a['weapon']} angle={a['angle']} power={a['power']}" + (f" fuse={a['fuse']}" if "fuse" in a else "")}
    order = a.get("order") or [k for k in ("walk", "jump", "shot") if parts[k]]
    return " ".join(parts[k] or {"walk": "walk=0"}.get(k, "") for k in order)


_FIELD = re.compile(r"^(walk|move|jump|angle|power|fuse)=(.*)$")


def parse_order(view, content):
    """ORDER grammar: whitespace/comma separated tokens; actions run in the order written. Case-insensitive, tolerant of spacing, no braces/quotes.
    -> (action with "order" | None, reason | None, note)"""
    if any(c in content for c in "{}\"'"): return None, "answer must be plain fields: no braces or quotes, no JSON", ""
    raw, order, weapon = {}, [], None
    for tok in [t for t in re.split(r"[\s,;]+", content.lower().strip()) if t]:
        m = _FIELD.match(tok)
        if tok in ("bazooka", "grenade") or tok in sim.WEAPONS:
            if weapon: return None, f"duplicate shot: {weapon} and {tok} (at most one weapon action)", ""
            weapon = tok; order.append("shot"); continue
        if not m: return None, f"unknown token {tok!r}", ""
        k, v = m.groups()
        if k in ("walk", "move"):
            if "walk" in order: return None, "duplicate action: walk listed twice (at most one walk, one jump, one shot)", ""
            order.append("walk"); k = "move"
        elif k == "jump":
            if "jump" in order: return None, "duplicate action: jump listed twice (at most one walk, one jump, one shot)", ""
            order.append("jump")
        elif k in raw: return None, f"{k} given twice", ""
        if k == "jump":
            side = v.replace("jump-", "")
            if side not in ("left", "right"): return None, f"jump must be left or right, got {v!r}", ""
            raw["jump"] = "jump-" + side
        else:
            try: raw[k] = int(v)
            except ValueError: return None, f"{k} must be a whole number, got {v!r}", ""
    if len(order) > P.STEPS: return None, f"more than {P.STEPS} actions", ""
    if not weapon: return None, "no shot: exactly one weapon action (bazooka or grenade) is required", ""
    if weapon == "grenade" and "fuse" not in raw: return None, "a grenade needs fuse=<1..5>", ""
    if weapon != "grenade" and "fuse" in raw: return None, "fuse is only for a grenade", ""
    raw["weapon"] = weapon
    a = sim.validate(view, raw)
    bad = _check(a)
    if bad: return None, bad, ""
    a["order"] = order
    return a, None, ""


def parse_reply(view, text, finish=None, grammar="json"):
    """-> {"action": validated dict | None, "invalid": reason | None, "note": str, "box": last box content | None}. `view` = par_sim.view(state, seat)."""
    with P.rules():
        if finish in CUT: return {"action": None, "invalid": "reply cut off by the output cap", "note": "", "box": None}
        if not isinstance(text, str): return {"action": None, "invalid": "no text", "note": "", "box": None}
        boxes = boxed_contents(text)
        if not boxes: return {"action": None, "invalid": "no \\boxed{} answer", "note": "", "box": None}
        box = boxes[-1]
        if grammar == "compact": fn = parse_order
        elif grammar == "compact1": fn = parse_compact1
        else: fn = parse_order if not any(c in box for c in "{}\"") else parse_json        # "json": tolerant legacy (JSON object = old fixed slots, no order)
        a, why, note = fn(view, box)
        return {"action": a, "invalid": why, "note": note, "box": box}
