"""File-backed matches, so a player that lives outside this process (an agent,
an API model, a human) can play turn by turn.

    python -m crater.gym new --seed 7 --opponent L2 --name haiku     -> match id, rules, first observation
    python -m crater.gym act <id> '{"weapon": "bazooka", "angle": 60, "power": 70}'
    python -m crater.gym obs <id>
    python -m crater.gym result <id>

The opponent bot moves automatically. Each match is one JSON file under --dir.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .oracle import best_action, evaluate
from .players import make_bot
from .protocol import DEFAULT_VARIANT, RULES, describe_event, max_output_tokens, observe, parse_action, rules_for, VARIANTS
from .sim import RULES_VERSION, State, apply_action, new_match

DEFAULT_DIR = os.environ.get("CRATER_RUNS", "runs")


def _path(d, mid):
    return os.path.join(d, f"{mid}.json")


def _load(d, mid):
    with open(_path(d, mid)) as f:
        m = json.load(f)
    return m, State.from_dict(m["state"])


def _save(d, m, state):
    m["state"] = state.to_dict()
    tmp = _path(d, m["id"]) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(m, f)
    os.replace(tmp, _path(d, m["id"]))


def _duel(m):
    return m.get("opponent") == "agent"


def _wait_turn(d, mid, who, timeout):
    """Duel mode: block until it is `who`'s turn or the match is over. Returns (m, state) or None on timeout."""
    t0 = time.time()
    while True:
        m, state = _load(d, mid)
        if state.over() or m["names"][state.team] == who:
            return m, state
        if time.time() - t0 > timeout:
            return None
        time.sleep(1.0)


def _bot_turns(m, state):
    if _duel(m):
        return
    bot = make_bot(m["opponent"])
    while not state.over() and state.team != m["team"]:
        apply_action(state, bot.act(state, ""))


def _duel_summary(m, state):
    w = state.winner()
    per = {}
    for t, name in enumerate(m["names"]):
        sc = [x for x in m["scores"] if x.get("team") == t]
        per[name] = {"turns": len(sc), "invalid": sum(1 for x in sc if x["invalid"]),
                     "oracle_share": round(sum(max(0.0, x["value"]) for x in sc) / max(1e-9, sum(x["best"] for x in sc)), 3) if sc else None,
                     "self_damage": sum(x["self_damage"] for x in sc), "hp": state.team_hp(t)}
    return {"id": m["id"], "players": m["names"], "seed": m["seed"], "over": state.over(), "turns": state.turn,
            "winner": None if not state.over() or w is None else m["names"][w],
            "result": None if not state.over() else "draw" if w is None else f"{m['names'][w]} wins", "per_player": per}


def _token_summary(scores):
    toks = [x["out_tokens"] for x in scores if x.get("out_tokens") is not None]
    cut = [bool(x["truncated"]) for x in scores if "truncated" in x]
    return {"out_tokens_mean": round(sum(toks) / len(toks), 1) if toks else None,
            "truncation_rate": round(sum(cut) / len(cut), 3) if cut else None}


def _summary(m, state):
    if _duel(m):
        return _duel_summary(m, state)
    w = state.winner()
    return {"id": m["id"], "player": m["name"], "opponent": m["opponent"], "seed": m["seed"],
            "team": m["team"], "over": state.over(),
            "result": None if not state.over() else "draw" if w is None else "win" if w == m["team"] else "loss",
            "hp": [state.team_hp(0), state.team_hp(1)], "turns": state.turn,
            "player_turns": len(m["scores"]), "invalid": sum(1 for s in m["scores"] if s["invalid"]),
            "oracle_share": round(sum(max(0.0, s["value"]) for s in m["scores"]) /
                                  max(1e-9, sum(s["best"] for s in m["scores"])), 3) if m["scores"] else None,
            "self_damage": sum(s["self_damage"] for s in m["scores"]),
            **_token_summary(m["scores"])}


def cmd_new(a):
    os.makedirs(a.dir, exist_ok=True)
    duel = a.opponent == "agent"
    if duel and (not a.names or len(a.names) != 2 or a.names[0] == a.names[1]):
        sys.exit("duel mode needs --names <first> <second> (two different names)")
    mid = a.id or (f"{a.names[0]}-vs-{a.names[1]}-s{a.seed}" if duel else
                   f"{a.name}-s{a.seed}-{a.opponent}-t{a.team}-{int(time.time() * 1000) % 100000}")
    state = new_match(a.seed, gravity=a.gravity)
    m = {"id": mid, "name": a.names[0] if duel else a.name, "opponent": a.opponent, "seed": a.seed,
         "team": 0 if duel else a.team, "rules": RULES_VERSION, "start": state.to_dict(), "scores": []}
    if duel:
        m["names"] = list(a.names)
    m["prompt_version"] = "v2" if a.variant in ("default", "short") else a.variant      # shown in the Replay picker
    if a.variant not in ("default", "short"):
        m["variant"], m["max_output_tokens"] = a.variant, max_output_tokens(a.variant)
    if a.variant in ("v3_reason", "v3_noreason"):
        m["condition"] = "prompt-only; hidden thinking not controlled"      # micro ablation R/N: agent path, the model's own thinking is not switched off
    _bot_turns(m, state)
    _save(a.dir, m, state)
    if duel:
        print(f"MATCH {mid} (duel: {a.names[0]} is team A and moves first, {a.names[1]} is team B)")
    else:
        cap = max_output_tokens(a.variant)
        print((f"MAX_OUTPUT_TOKENS {cap} per turn\n" if cap else "") + f"MATCH {mid}\n\n{rules_for(a.variant)}\n\n{observe(state)}")


def _need_as(m, a):
    if not a.who or a.who not in m["names"]:
        sys.exit(f"duel match: pass --as <one of {m['names']}>")


def cmd_obs(a):
    m, state = _load(a.dir, a.id)
    if _duel(m):
        _need_as(m, a)
        got = _wait_turn(a.dir, a.id, a.who, a.timeout)
        if got is None:
            print("TIMEOUT: still the opponent's turn. Run the same obs command again to keep waiting.")
            sys.exit(2)
        m, state = got
        me = m["names"].index(a.who)
        if not any(x.get("team") == me for x in m["scores"]):          # first look: show the rules once
            print(f"{rules_for(m.get('variant', 'default'))}\n")
    print(json.dumps(_summary(m, state)) if state.over() else observe(state))


def cmd_act(a):
    m, state = _load(a.dir, a.id)
    if state.over():
        print("MATCH OVER\n" + json.dumps(_summary(m, state)))
        return
    if _duel(m):
        _need_as(m, a)
        if m["names"][state.team] != a.who:
            print(f"NOT YOUR TURN: {m['names'][state.team]} moves now. Nothing was played. "
                  f"Run `obs {a.id} --as {a.who}` to wait for your turn.")
            sys.exit(3)
    cap = m.get("max_output_tokens")
    cut = a.finish_reason in ("length", "max_tokens") or bool(cap and a.tokens is not None and a.tokens >= cap)
    action = parse_action(state, a.action, m.get("variant"), "length" if cut else None)
    if cut and cap:                                     # time-box: a reply over the cap loses the turn
        action = {"weapon": "skip", "invalid": "reply cut off by the output cap", "truncated": True}
    if m.get("variant") and not action.get("invalid") and not action.get("plan"):
        head = a.action[:a.action.rfind("{")].strip().strip("`").strip()     # v3: the reasoning before the JSON is the transcript
        if head:
            action["plan"] = head[-600:]
    best, _ = best_action(state)                       # oracle yardstick for this exact position
    val = evaluate(state, {k: v for k, v in action.items() if k != "plan"})
    team_before = state.team if _duel(m) else m["team"]
    mine = {w.id: w.hp for w in state.worms if w.team == team_before}
    n = len(state.log)
    apply_action(state, action)
    self_dmg = sum(mine[w.id] - w.hp for w in state.worms if w.team == team_before)
    m["scores"].append({"turn": state.turn - 1, "value": val, "best": best, "team": team_before,
                        "invalid": bool(action.get("invalid")), "self_damage": self_dmg,
                        "raw": a.action[:2000], "out_tokens": a.tokens, "truncated": cut})
    _bot_turns(m, state)
    _save(a.dir, m, state)
    if _duel(m) and not state.over():
        got = _wait_turn(a.dir, a.id, a.who, a.timeout)
        if got is None:
            print("Your move was played. TIMEOUT waiting for the opponent. "
                  f"Run `obs {a.id} --as {a.who}` to keep waiting.")
            sys.exit(2)
        m, state = got
    print("\n".join(describe_event(e) for e in state.log[n:]))
    print()
    print("MATCH OVER\n" + json.dumps(_summary(m, state)) if state.over() else observe(state))


def cmd_result(a):
    m, state = _load(a.dir, a.id)
    print(json.dumps(_summary(m, state)))


def main():
    ap = argparse.ArgumentParser(description="Turn-by-turn matches for outside players.")
    ap.add_argument("--dir", default=DEFAULT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--seed", type=int, required=True)
    n.add_argument("--opponent", default="L2")
    n.add_argument("--name", default="player")
    n.add_argument("--team", type=int, default=0, choices=(0, 1))
    n.add_argument("--gravity", type=float, default=10.0)
    n.add_argument("--id")
    n.add_argument("--variant", default=DEFAULT_VARIANT, choices=VARIANTS, help="prompt variant (default v3 = free reasoning, 1024-token cap; short = the old v2 prompt)")
    n.add_argument("--names", nargs=2, metavar=("FIRST", "SECOND"), help="duel mode (--opponent agent): the two players")
    n.set_defaults(fn=cmd_new)
    for name, fn in (("obs", cmd_obs), ("result", cmd_result)):
        p = sub.add_parser(name)
        p.add_argument("id")
        if name == "obs":
            p.add_argument("--as", dest="who", help="duel mode: your player name")
            p.add_argument("--timeout", type=float, default=600.0, help="duel mode: seconds to wait for your turn")
        p.set_defaults(fn=fn)
    p = sub.add_parser("act")
    p.add_argument("--as", dest="who", help="duel mode: your player name")
    p.add_argument("--timeout", type=float, default=600.0, help="duel mode: seconds to wait for the opponent's reply")
    p.add_argument("--tokens", type=int, default=None, help="output tokens of the reply (for the cap and the report)")
    p.add_argument("--finish-reason", default=None, help='"length" = the reply was cut off by the output cap')
    p.add_argument("id")
    p.add_argument("action", help="the model's reply; the last JSON object in it is used")
    p.set_defaults(fn=cmd_act)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
