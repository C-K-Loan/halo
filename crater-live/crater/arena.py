"""Run matches between two players and keep a replay.

    python -m crater.arena L4 L2 --games 10 --seed 1
"""
from __future__ import annotations

import argparse
import json
import time

from .players import Player, make_bot
from .protocol import describe_event, observe
from .sim import apply_action, new_match


def play_match(p0: Player, p1: Player, seed: int, record: bool = True, **match_kw) -> dict:
    state = new_match(seed, **match_kw)
    players = (p0, p1)
    replay = {"seed": seed, "players": [p0.name, p1.name], "start": state.to_dict(), "turns": []}
    while not state.over():
        team = state.team
        obs = observe(state)
        action = players[team].act(state, obs)
        ev = apply_action(state, action)
        if record:
            replay["turns"].append(ev)
    replay.update(winner=state.winner(), hp=[state.team_hp(0), state.team_hp(1)], turns_played=state.turn,
                  invalid=[sum(1 for e in state.log if e.get("invalid") and e["turn"] % 2 == t) for t in (0, 1)])
    return replay


def series(p0: Player, p1: Player, games: int, seed: int = 0) -> dict:
    """Each seed is played twice with sides swapped, so the map favours nobody."""
    wins = [0, 0]
    draws = 0
    for g in range(games):
        s = seed + g // 2
        swap = g % 2 == 1
        r = play_match(p1, p0, s, record=False) if swap else play_match(p0, p1, s, record=False)
        w = r["winner"]
        if w is None:
            draws += 1
        else:
            wins[(1 - w) if swap else w] += 1
    return {"players": [p0.name, p1.name], "games": games, "wins": wins, "draws": draws}


def main():
    ap = argparse.ArgumentParser(description="Play bot-vs-bot matches.")
    ap.add_argument("p0")
    ap.add_argument("p1")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="print one match turn by turn")
    ap.add_argument("--replay", help="write the first match's replay JSON here")
    a = ap.parse_args()
    p0, p1 = make_bot(a.p0), make_bot(a.p1)
    if a.show or a.replay:
        r = play_match(p0, p1, a.seed)
        if a.show:
            for ev in r["turns"]:
                print(describe_event(ev))
            print("winner:", r["winner"], "hp:", r["hp"])
        if a.replay:
            with open(a.replay, "w") as f:
                json.dump(r, f)
        return
    t = time.time()
    res = series(p0, p1, a.games, a.seed)
    res["seconds"] = round(time.time() - t, 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
