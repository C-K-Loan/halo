"""VENDORED COPY (crater_q): the Crater 1.5 answer parser (parse.py), compact grammar only. Do NOT edit by hand: regenerate with crater_q_build/vendor_engine.py. assert_engine_ok() refuses a modified copy.
Original authors/code: the Crater project (crater/sim.py, crater15/par_sim.py, crater15/parse.py); logic copied verbatim except the listed edits.
Sources:
   crater15/parse.py  sha256=f2e5e1cc5c3bca67c7b2d121487390cba7ed576f21f152ab9ef3a138ca0df37e
Edits:
   - imports point at the vendored _par/_sim; the JSON / compact1 grammars (they need crater.protocol) are dropped; parse_reply has no `grammar` argument
   - boxed_contents, _check, to_compact, parse_order verbatim
"""
from __future__ import annotations
import re
from . import _par as P, _sim as sim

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


def parse_reply(view, text, finish=None):
    """Compact (ORDER) grammar only. -> {"action": validated dict | None, "invalid": reason | None, "note": str, "box": last box content | None}.
    `view` = par.view(state, seat)."""
    if finish in CUT: return {"action": None, "invalid": "reply cut off by the output cap", "note": "", "box": None}
    if not isinstance(text, str): return {"action": None, "invalid": "no text", "note": "", "box": None}
    boxes = boxed_contents(text)
    if not boxes: return {"action": None, "invalid": "no \\boxed{} answer", "note": "", "box": None}
    box = boxes[-1]
    a, why, note = parse_order(view, box)
    return {"action": a, "invalid": why, "note": note, "box": box}
