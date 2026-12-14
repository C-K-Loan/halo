"""Turn a match (start state + actions) into frames a viewer can draw, with the
rubric row for every move."""
from __future__ import annotations

from .oracle import best_action, evaluate
import json

from .protocol import RULES, describe_event, observe
from .rubric import score_match, score_turn
from .sim import State, apply_action


def _worms(state):
    return [[w.id, w.team, w.x, w.hp] for w in state.worms]


def _objects(state):
    return {"barrels": list(state.barrels), "mines": list(state.mines), "crates": list(state.crates),
            "fires": [f[0] for f in state.fires]}


def _thin(path, keep=3):
    pts = path[::keep]
    if path and pts[-1] != path[-1]:
        pts.append(path[-1])
    return [[round(x, 1), round(y, 1)] for x, y in pts]


def build(start: dict, actions: list, players: list, meta: dict | None = None, replies: list | None = None) -> dict:
    state = State.from_dict(start)
    frames, rows = [], ([], [])
    out = {"players": players, "seed": start["seed"], "max_turns": start["max_turns"],
           "heights": list(state.heights), "worms": _worms(state), "frames": frames,
           "kind": state.kind, "objects": _objects(state), "rules": RULES}
    for ai, action in enumerate(actions):
        if state.over():
            break
        team = state.team
        before = state.copy()
        obs = observe(state)                                   # exactly what the player is shown this turn
        clean = {k: v for k, v in action.items() if k != "plan"}
        best_v, best_a = best_action(state)
        val = evaluate(state, clean)
        paths = []
        apply_action(state.copy(), action, paths=paths)      # same move on a copy, only to record flight paths
        paths = [_thin(p) for p in paths]
        ev = apply_action(state, action)
        row = score_turn(before, action, ev, state, val, best_v, best_a)
        rows[team].append(row)
        frames.append({"turn": ev["turn"], "team": team, "worm": ev["worm"], "wind": ev["wind"],
                       "action": clean, "plan": action.get("plan"), "invalid": ev.get("invalid"),
                       "from": [w[2] for w in _worms(before) if w[0] == ev["worm"]][0],
                       "moved_to": ev.get("moved_to"), "paths": paths, "impacts": ev.get("impacts", []),
                       "weapon": ev.get("weapon"), "damage": ev["damage"], "kills": ev["kills"],
                       "heights": list(state.heights), "worms": _worms(state),
                       "objects": _objects(state), "chain": ev.get("chain", []), "beetle": ev.get("beetle"),
                       "text": describe_event(ev), "rubric": row, "oracle": best_a,
                       "obs": obs, "reply": (replies[ai] if replies and ai < len(replies) and replies[ai] else json.dumps({k: v for k, v in [("plan", action.get("plan"))] if v} | clean))})
    w = state.winner()
    out["winner"] = w
    out["over"] = state.over()
    out["hp"] = [state.team_hp(0), state.team_hp(1)]
    out["turns"] = state.turn
    res = lambda t: "draw" if w is None else "win" if w == t else "loss"
    out["cards"] = [score_match(rows[0], res(0)), score_match(rows[1], res(1))]
    if meta:
        out.update(meta)
    return out
