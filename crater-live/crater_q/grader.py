"""grade(row, reply_text) -> {"reward": 0.0|1.0, "parsed": ..., "reason": str, "cpu_ms": float}.
Right-or-wrong only (no format bonus). The LAST brace-matched \\boxed{...} of the reply counts; no box, an unclosed box (cut reply), an unparsable box, a missing/duplicate/unknown key,
a non-integer value => 0. Pass finish="length" (or max_tokens) when the sampler reports a cut-off: always 0.
Forward families: the box is parsed to key=value ints (also 'out') and compared with the stored answer under the row's tol (tolerances.py: 29e 3d).
Goal family (hit_column): the box is parsed with the vendored game grammar and the shot is RUN in the vendored engine on the row's scene; right if the explosion column is within tol.within of tol.target.
Goal family (reach_column, the box holds MOVES ONLY (the game's compact fields: at most one walk=<-12..12> and one jump=left|right, in running order; a shot, JSON or a duplicate action is invalid = 0);
they are RUN in the vendored engine (other worm stands still); right if the mover ends ALIVE in exactly the target column (tol.within = 0). Any sequence the engine confirms is right.
Box syntax accepted: key=value tokens separated by spaces/commas/semicolons, any order, spaces around '=' tolerated, '+' signs, '57.0'; a bare value for a one-key answer ('\\boxed{57}', '\\boxed{out}')."""
from __future__ import annotations

import json
import re
import time

from . import engine as E
from . import _parse as PA
from .tolerances import values_ok

CUT = PA.CUT
_TOKEN = re.compile(r"^([a-z]+)=([+-]?\d+(?:\.0+)?|out)$")
_BARE = re.compile(r"^([+-]?\d+(?:\.0+)?|out)$")
KEYS = {"shot_landing": ("x",), "damage": ("dmga", "dmgb"), "move_outcome": ("x", "hp")}
CANON = {"x": "x", "hp": "hp", "dmga": "dmgA", "dmgb": "dmgB"}
STATS = {"n": 0, "cpu_s": 0.0, "max_ms": 0.0}


def _val(s: str):
    return "out" if s == "out" else int(float(s))


def parse_kv(content: str, family: str):
    """-> (dict canonical key -> int | 'out', None) or (None, reason)."""
    keys = KEYS[family]
    toks = [t for t in re.split(r"[\s,;]+", re.sub(r"\s*=\s*", "=", content.strip().lower())) if t]
    if not toks: return None, "empty box"
    if len(keys) == 1 and len(toks) == 1 and _BARE.match(toks[0]): toks = [f"{keys[0]}={toks[0]}"]
    got = {}
    for t in toks:
        m = _TOKEN.match(t)
        if not m: return None, f"unparsable token {t!r}"
        k, v = m.groups()
        if k not in keys: return None, f"unknown key {k!r}"
        if k in got: return None, f"duplicate key {k!r}"
        if v == "out" and not (family == "shot_landing" and k == "x"): return None, "'out' only allowed for x of shot_landing"
        got[k] = _val(v)
    missing = [k for k in keys if k not in got]
    if missing: return None, f"missing key {missing[0]!r}"
    return {CANON[k]: v for k, v in got.items()}, None


def _result(reward, parsed, reason, t0):
    ms = (time.process_time() - t0) * 1000.0
    STATS["n"] += 1; STATS["cpu_s"] += ms / 1000.0; STATS["max_ms"] = max(STATS["max_ms"], ms)
    return {"reward": float(reward), "parsed": parsed, "reason": reason, "cpu_ms": ms}


def grade(row: dict, reply_text, finish=None) -> dict:
    t0 = time.process_time()
    if finish in CUT: return _result(0, None, "cut off", t0)
    if not isinstance(reply_text, str): return _result(0, None, "no text", t0)
    boxes = PA.boxed_contents(reply_text)
    if not boxes: return _result(0, None, "no closed \\boxed{} answer", t0)
    box = boxes[-1]
    fam, tol = row["family"], row["tol"]
    if isinstance(tol, str): tol = json.loads(tol)
    if fam == "hit_column":
        shooter = E.TEAM_OF[tol["shooter"]]
        a, why = E.parse_shot(row["scene"], shooter, box)
        if a is None: return _result(0, None, "invalid shot: " + str(why), t0)
        x, y, out = E.run_goal_shot(row["scene"], shooter, a)
        col = E.col_of(x, out)
        parsed = {"action": {k: a[k] for k in ("weapon", "angle", "power", "fuse") if k in a}, "outcome": out, "col": col}
        if col == "out": return _result(0, parsed, "shot left the map", t0)
        ok = abs(col - tol["target"]) <= tol["within"]
        return _result(ok, parsed, "hit" if ok else f"missed: column {col}, target {tol['target']}", t0)
    if fam == "reach_column":
        mover = E.TEAM_OF[tol["mover"]]
        acts, why = E.parse_moves(box)
        if acts is None: return _result(0, None, "invalid moves: " + str(why), t0)
        x, alive, _r = E.run_moves_goal(row["scene"], mover, acts)
        parsed = {"actions": [list(a) for a in acts], "col": x, "alive": alive}
        if not alive: return _result(0, parsed, "worm died", t0)
        ok = abs(x - tol["target"]) <= tol.get("within", 0)
        return _result(ok, parsed, "reached" if ok else f"ended in column {x}, target {tol['target']}", t0)
    if fam not in KEYS: raise NotImplementedError(f"family {fam!r} has no grader in the cut-down version")
    got, why = parse_kv(box, fam)
    if got is None: return _result(0, None, why, t0)
    truth, _ = parse_kv(row["answer"], fam)
    ok = values_ok(tol, truth, got)
    return _result(ok, got, "right" if ok else "wrong", t0)
