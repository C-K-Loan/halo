"""Score a built-in bot the same way the gym scores an outside player.

    python -m crater.bench L3 --opponent L2 --seeds 1001 1002 1003
"""
from __future__ import annotations

import argparse
import json

from .oracle import best_action, evaluate
from .players import make_bot
from .sim import apply_action, new_match


def score_match(player, opponent, seed: int, team: int = 0, gravity: float = 10.0) -> dict:
    state = new_match(seed, gravity=gravity)
    val = best = self_dmg = turns = invalid = 0
    while not state.over():
        if state.team != team:
            apply_action(state, opponent.act(state, ""))
            continue
        action = player.act(state, "")
        best += best_action(state)[0]
        val += max(0.0, evaluate(state, action))
        mine = {w.id: w.hp for w in state.worms if w.team == team}
        apply_action(state, action)
        self_dmg += sum(mine[w.id] - w.hp for w in state.worms if w.team == team)
        turns += 1
        invalid += bool(action.get("invalid"))
    w = state.winner()
    return {"player": player.name, "opponent": opponent.name, "seed": seed,
            "result": "draw" if w is None else "win" if w == team else "loss",
            "hp": [state.team_hp(0), state.team_hp(1)], "player_turns": turns, "invalid": invalid,
            "oracle_share": round(val / max(1e-9, best), 3), "self_damage": self_dmg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player")
    ap.add_argument("--opponent", default="L2")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    for s in a.seeds:
        print(json.dumps(score_match(make_bot(a.player), make_bot(a.opponent), s)))


if __name__ == "__main__":
    main()
