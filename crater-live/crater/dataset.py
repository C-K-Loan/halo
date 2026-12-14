"""Training and eval data for Halo.

    python -m crater.dataset shots  --suite 100 --n 2000 --out data/shots-train.jsonl     # GRPO, shot mode
    python -m crater.dataset matches --seed 5000 --n 500 --out data/matches-train.jsonl   # GRPO, match mode
    python -m crater.dataset sft    --suite 200 --n 5000 --out data/sft.jsonl             # SFT warm start

Use a different --suite / --seed for training than for evaluation. Suite 1 is the
public eval suite: never train on it.
"""
from __future__ import annotations

import argparse
import json
import os
import random

from .oracle import noisy
from .protocol import RULES, observe, rules_with_weapons
from .shots import build
from .sim import BALLISTIC, THROWN, State, apply_action, new_match

EVAL_SUITES = {1, 2, 3, 4, 5, 9000}   # shot suites are version 2 (random ammo); old suite-1 results are hidden


def _plan(state: State, act: dict) -> str:
    """A short, truthful plan sentence for an oracle move (SFT targets carry one, like a model's answer).
    It is written from what the move actually does, so it never claims a hit that does not happen."""
    after = state.copy()
    ev = apply_action(after, act)
    mine = "AB"[state.team]
    hit = [k for k in ev["damage"] if not k.startswith(mine)]
    if act["weapon"] == "skip" or not hit:
        return "No useful shot from here."
    now = {w.id: w for w in state.worms}
    who = " and ".join(f"{k} at x={now[k].x}" for k in hit[:2])
    how = {"bazooka": f"bazooka, allowing for wind {state.wind:+d}", "grenade": "a grenade timed to go off beside it",
           "cluster": "a cluster bomb", "bouncer": "the bouncer", "beetle": f"a beetle walking {act.get('dir')}",
           "airstrike": "an airstrike", "punch": f"a punch to the {act.get('dir')}"}[act["weapon"]]
    text = f"Hit {who} with {how}"
    setoff = [c for c in ev.get("chain", []) if c[3] > 0]
    if setoff:
        text += ", setting off the " + " and ".join(sorted({c[2] for c in setoff})) + f" near x={setoff[0][0]:.0f}"
    if ev.get("moved_to") is not None and act["weapon"] != "teleport":
        text += f", after moving to x={ev['moved_to']}"
    return text + "."


def answer(state: State, act: dict) -> str:
    order = ["move", "jump", "weapon", "angle", "power", "fuse", "target", "dir", "timer"]
    body = {"plan": _plan(state, act)}
    body.update({k: act[k] for k in order if k in act})
    return json.dumps(body)


AIMSFT_SUITE = 9000      # seed range 9000*100003+k: apart from eval suites 1-5 and the training suites 100/200/300/400


def aim_working(state: State, act: dict) -> str:
    """One computed line: dx, dy, wind -> angle, power (and fuse). Straight from the state and the oracle's move."""
    me = state.active()
    after = state.copy()
    ev = apply_action(after, act)
    mine = "AB"[state.team]
    hit = {k: v for k, v in ev["damage"].items() if not k.startswith(mine)}
    victim = next(w for w in state.worms if w.id == max(hit, key=hit.get)) if hit else min(
        state.alive(1 - state.team), key=lambda w: abs(w.x - me.x))
    dx, dy = victim.x - me.x, state.heights[victim.x] - state.heights[me.x]
    wind = "ignores wind" if act["weapon"] in THROWN else f"wind {state.wind:+d}"
    fuse = f", fuse {act['fuse']}" if "fuse" in act else ""
    return f"Target {victim.id}: dx={dx:+d}, dy={dy:+d}, {wind} -> {act['weapon']} angle {act['angle']}, power {act['power']}{fuse}."


AIM_ALLOWED = None       # opt-in weapon set for aimsft generation (set by the caller before the pool forks); None = the full game, unchanged


def _aim_row(k):
    from .shots import _position
    pos = _position((AIMSFT_SUITE, k, None, False, True) if AIM_ALLOWED is None else (AIMSFT_SUITE, k, None, False, True, AIM_ALLOWED))
    if not pos:
        return None
    act = pos["oracle"]
    if act.get("weapon") not in BALLISTIC or act.get("move") or act.get("jump"):
        return None
    state = State.from_dict(pos["state"])
    return {"k": k, "state": pos["state"], "act": act, "working": aim_working(state, act)}


def aimsft(a):
    """SFT rows for the aim-learnability diagnostic: oracle aims (ballistic, no walk/jump, no airstrike in the bag) on
    fresh positions. arm "action": the JSON move only. arm "working": the same move plus a computed one-line working
    in the `plan` field. Same positions and order for both arms (same seed), so only the answer text differs."""
    from multiprocessing import Pool
    global AIM_ALLOWED
    from .weaponset import resolve
    AIM_ALLOWED = resolve(getattr(a, "weapon_set", None))          # None (default): the full game, unchanged
    k0 = getattr(a, "k_start", 0) or 0                              # opt-in stream offset (default 0: unchanged)
    rows, k, tried = [], k0, 0
    with Pool(a.procs) as pool:
        while len(rows) < a.n and tried < 40 * a.n:
            batch = pool.map(_aim_row, range(k, k + 4 * a.procs * 4))
            k += len(batch)
            tried += len(batch)
            rows += [r for r in batch if r]
    rows = rows[:a.n]
    order = ["move", "jump", "weapon", "angle", "power", "fuse", "target", "dir", "timer"]
    chars = 0
    with open(a.out, "w") as f:
        for r in rows:
            state = State.from_dict(r["state"])
            body = {"plan": r["working"]} if a.arm == "working" else {}
            body.update({kk: r["act"][kk] for kk in order if kk in r["act"]})
            ans = json.dumps(body)
            chars += len(ans)
            sysm, usr = (RULES, observe(state)) if AIM_ALLOWED is None else (rules_with_weapons(RULES, AIM_ALLOWED), observe(state, allowed=AIM_ALLOWED))
            f.write(json.dumps({"messages": [{"role": "system", "content": sysm},
                                             {"role": "user", "content": usr},
                                             {"role": "assistant", "content": ans}]}) + "\n")
    meta = {"arm": a.arm, "rows": len(rows), "suite_seed_range": AIMSFT_SUITE, "candidates_tried": tried,
            "mean_answer_chars": round(chars / max(1, len(rows)), 1)}
    if k0: meta["k_start"] = k0
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f)
    print(json.dumps({"kind": "aimsft", "out": a.out, **meta}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("shots", "matches", "sft", "stratified", "pools", "aimsft"))
    ap.add_argument("--suite", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--spec", default="probe-v2", help="stratified: probe-v2 or a JSON file of [name, where, count, kind]")
    ap.add_argument("--arm", choices=("action", "working"), default="action", help="aimsft: action only, or action + computed working line")
    ap.add_argument("--aim", action="store_true", help="shots: add aim_best / aim_oracle_weapon (best with no walk or jump) for aim_assist rows")
    ap.add_argument("--k-start", type=int, default=0, help="aimsft: first position index k of the stream (default 0; seed = 9000*100003+k). Rows come from k_start on, same order as the default stream")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--weapon-set", default=None, help="aimsft: opt-in weapon set (W1..W5 or a comma list); default = the full game")
    ap.add_argument("--opponents", default="L1,L2,L2,L3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kind in ("shots", "sft", "stratified", "pools") and a.suite in EVAL_SUITES:
        raise SystemExit(f"suite {a.suite} is an evaluation suite: pick another for training data")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n = 0
    if a.kind == "aimsft":
        return aimsft(a)
    if a.kind in ("stratified", "pools"):
        from . import sampler
        if a.kind == "stratified":
            spec = sampler.PROBE_V2 if a.spec == "probe-v2" else json.load(open(a.spec))
            positions = sampler.build_stratified(spec, a.suite, a.procs, out_path=a.out)
        else:                                   # easy -> hills -> hard, in curriculum order; n rows per pool
            positions, counts = [], {}
            for name in ("easy", "hills", "hard"):
                got = sampler.build_pool(name, a.n, a.suite, a.procs)
                counts[name] = len(got)
                positions += got
            with open(a.out + ".strata.json", "w") as f:
                json.dump({"suite": a.suite, "pools": counts, "schedule": sampler.DEFAULT_SCHEDULE}, f)
        with open(a.out, "w") as f:
            for pos in positions:
                state = State.from_dict(pos["state"])
                f.write(json.dumps({"prompt": observe(state), "mode": "shot", "state": json.dumps(pos["state"]),
                                    "opponent": "", "team": state.team, "best": pos["best"],
                                    "oracle_weapon": pos["oracle"].get("weapon", ""),
                                    "stratum": pos.get("stratum", ""), "pool": pos.get("pool", ""),
                                    "tags": json.dumps(pos["flags"]), "difficulty": json.dumps(sampler.difficulty(pos))}) + "\n")
        print(json.dumps({"kind": a.kind, "rows": len(positions), "out": a.out}))
        return
    with open(a.out, "w") as f:
        if a.kind == "matches":
            opps = a.opponents.split(",")
            for k in range(a.n):
                state = new_match(a.seed + k)
                row = {"prompt": observe(state), "mode": "match", "state": json.dumps(state.to_dict()),
                       "opponent": opps[k % len(opps)], "team": k % 2, "best": 0.0}
                f.write(json.dumps(row) + "\n")
                n += 1
        else:
            for pos in build(a.suite, a.n):
                state = State.from_dict(pos["state"])
                obs = observe(state)
                if a.kind == "shots":
                    row = {"prompt": obs, "mode": "shot", "state": json.dumps(pos["state"]),
                           "opponent": "", "team": state.team, "best": pos["best"],
                           "oracle_weapon": pos["oracle"].get("weapon", "")}
                    if a.aim:                    # aim_assist never walks or jumps: its yardstick is the no-move best
                        from .shots import stay_best
                        v, act = stay_best(state)
                        row.update({"aim_best": v, "aim_oracle_weapon": act.get("weapon", "")})
                else:
                    row = {"messages": [{"role": "system", "content": RULES}, {"role": "user", "content": obs},
                                        {"role": "assistant", "content": answer(state, pos["oracle"])}]}
                f.write(json.dumps(row) + "\n")
                n += 1
    print(json.dumps({"kind": a.kind, "rows": n, "out": a.out}))


if __name__ == "__main__":
    main()
