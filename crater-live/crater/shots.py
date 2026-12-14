"""Shot benchmark: a fixed set of single positions, each scored against the oracle.

    python -m crater.shots build --suite 1 --n 200          # make (and cache) the positions
    python -m crater.shots bots  --suite 1 --n 200          # score the built-in bots
    python -m crater.shots start --suite 1 --n 200 --name haiku   -> session id, rules, first position
    python -m crater.shots answer <id> '<reply>'            # records the reply, prints the next position
    python -m crater.shots result <id>

Positions come from bot matches seeded by the suite number, so anyone can
rebuild the same suite, or a fresh one with another number. A position is kept
only when the oracle has a damaging shot, so every position is answerable.
The player gets no feedback between positions.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from multiprocessing import Pool

from . import oracle as _oracle
from .oracle import best_action, evaluate
from .players import make_bot
from .protocol import DEFAULT_VARIANT, RULES, VARIANTS, max_output_tokens, observe, parse_action, rules_for
from .rubric import move_match, score_turn
from .sim import MOVE_MAX, RULES_VERSION, WEAPONS, State, apply_action, new_match, walk
from .weaponset import check as _ws_check, restrict_ammo
from .tags import flags, tags

# Version 2 gives every position its own random ammo. In version 1 the airstrike (a wind-free shot at a column)
# was always in the bag, so "airstrike the nearest enemy" scored about half of the oracle with no aiming at all.
SHOTS_VERSION = 2
AIRSTRIKE_ODDS = 0.3

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITES = os.path.join(HERE, "report", "suites")
RESULTS = os.environ.get("CRATER_SHOT_RUNS", os.path.join(HERE, "runs-shots"))


def _deal_ammo(state: State, rng: random.Random) -> None:
    """Random ammo for both teams, as left over in the middle of a match. The airstrike is in the bag only some of
    the time, so a model has to aim bazooka and grenade shots when it is not."""
    for bag in state.ammo:
        for name, spec in WEAPONS.items():
            full = spec["ammo"]
            if full is None or name == "teleport":
                continue
            bag[name] = int(rng.random() < AIRSTRIKE_ODDS) if name == "airstrike" else rng.randint(0, full)


def _position(args):
    suite, k = args[:2]
    kind = args[2] if len(args) > 2 else None
    deep = len(args) > 3 and args[3]
    noair = len(args) > 4 and args[4]          # opt-in: no airstrike in the acting team's bag
    allowed = args[5] if len(args) > 5 else None      # opt-in weapon set (crater.weaponset); None = the full game, byte-identical to before
    seed = suite * 100003 + k
    rng = random.Random(seed)
    stop = rng.randint(0, 30)
    state = new_match(seed, kind=kind)
    bots = (make_bot("L3"), make_bot("L2")) if k % 2 else (make_bot("L2"), make_bot("L3"))
    while state.turn < stop and not state.over():
        apply_action(state, bots[state.team].act(state, ""))
    if state.over():
        return None
    _deal_ammo(state, random.Random(seed * 31 + 7))
    if noair:
        state.ammo[state.team]["airstrike"] = 0
    if allowed is not None:
        restrict_ammo(state, allowed)
    if deep:
        best, act, stay = analyse(state, allowed)
    else:
        best, act = best_action(state) if allowed is None else best_action(state, allowed=allowed)
        stay = None
    if best <= 0:
        return None
    pos = {"id": f"s{suite}-{k}", "state": state.to_dict(), "best": best, "oracle": act}
    if allowed is not None:
        pos["weapon_set"] = list(allowed)
    if stay is not None:
        t = tags(state, act, best, stay)
        pos["tags"], pos["flags"] = t, flags(t)
    return pos


def stay_best(state: State, allowed=None):
    """(value, action) of the best turn with no walk and no jump (special weapons still allowed)."""
    saved = _oracle.JUMP_CHOICES
    _oracle.JUMP_CHOICES = ()
    try:
        return best_action(state, moves=(0,)) if allowed is None else best_action(state, moves=(0,), allowed=allowed)
    finally:
        _oracle.JUMP_CHOICES = saved


def analyse(state: State, allowed=None):
    """(best value, best action, stay-put value) with walk AND jump in one turn allowed.
    oracle.best_action tries a walk or a jump, never both; apply_action accepts both (walk first, then jump), so
    here a walk followed by the oracle's best jump-shot is also tried. Stay-put = best action with no move/jump."""
    kw = {} if allowed is None else {"allowed": allowed}
    best, act = best_action(state, **kw)
    for m in (-MOVE_MAX, -3, 3, MOVE_MAX):
        walked = state.copy()
        walk(walked, walked.active(), m, {"damage": {}, "kills": [], "drowned": []})
        if walked.active() is None or walked.active().x == state.active().x:
            continue
        v, a = best_action(walked, moves=(0,), **kw)
        if "jump" in a:
            a = {"move": m, **a}
            v = evaluate(state, a)
            if v > best:
                best, act = v, a
    return best, act, stay_best(state, allowed)[0]


# Fixed suites that mix map types on purpose. role -> (count, terrain kind or None for the usual mix, filter)
# probe20 (suite 2): the game probe. special20 (suite 3): ablations by map type only.
SPECIAL = {
    2: {"name": "probe20", "n": 20, "deep": True, "roles": [("cells", 6, "cells", None), ("mixed", 14, None, None)]},
    3: {"name": "special20", "n": 20, "deep": True,
        "roles": [("cells", 10, "cells", None), ("must-walk", 3, None, "walk"), ("must-jump", 3, None, "jump"),
                  ("must-both", 4, None, "both")]},
}


# probe20-v2 (suite 4): the stratified game probe (crater.sampler.PROBE_V2). Suite 2 (probe20) stays as built.
STRATIFIED = {4: "probe20-v2", 5: "aimprobe100"}


def _accepts(flag_filter, pos):
    f = pos["flags"]
    if flag_filter is None:
        return True
    if not pos["tags"].get("must_move"):
        return False
    w, j = "oracle-walks" in f, "oracle-jumps" in f
    return {"walk": w and not j, "jump": j and not w, "both": w and j}[flag_filter]


def build_special(suite: int, procs: int = 12) -> list:
    spec = SPECIAL[suite]
    out = []
    with Pool(procs) as pool:
        for ri, (role, count, kind, filt) in enumerate(spec["roles"]):
            got, k = [], 0
            while len(got) < count and k < 6000:
                cand = pool.map(_position, [(suite, ri * 100000 + k + i, kind, True) for i in range(24)])
                k += 24
                for p in cand:
                    if p and len(got) < count and _accepts(filt, p) and (kind == "cells" or p["state"]["kind"] != "cells"
                                                                          or role.startswith("must")):
                        p["role"] = role
                        got.append(p)
            out += got
    random.Random(suite).shuffle(out)
    return out


def build(suite: int, n: int, procs: int = 12) -> list:
    path = os.path.join(SUITES, f"suite{suite}-n{n}-rules{RULES_VERSION}-s{SHOTS_VERSION}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if suite in STRATIFIED:
        from .sampler import AIMPROBE_100, PROBE_V2, build_stratified
        out = build_stratified(AIMPROBE_100 if suite == 5 else PROBE_V2, suite, procs, out_path=path,
                               noair=suite == 5)
        os.makedirs(SUITES, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, separators=(",", ":"))
        return out
    if suite in SPECIAL:
        out = build_special(suite, procs)
        os.makedirs(SUITES, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, separators=(",", ":"))
        return out
    out, k = [], 0
    with Pool(procs) as pool:
        while len(out) < n:
            batch = pool.map(_position, [(suite, k + i) for i in range(n)])
            k += n
            out += [p for p in batch if p]
    out = out[:n]
    os.makedirs(SUITES, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    return out


def enforce(pos: dict, action: dict) -> dict:
    """Opt-in weapon set: a position carrying `weapon_set` refuses any weapon outside it (the action becomes an invalid skip). Others: unchanged."""
    why = _ws_check(action, pos.get("weapon_set"))
    return action if why is None else {"weapon": "skip", "invalid": why}


def score(pos: dict, action: dict) -> dict:
    state = State.from_dict(pos["state"])
    action = enforce(pos, action)
    clean = {k: v for k, v in action.items() if k != "plan"}
    val = evaluate(state, clean)
    after = state.copy()
    ev = apply_action(after, action)
    row = score_turn(state, action, ev, after, val, pos["best"], pos["oracle"])
    row["share"] = round(min(1.0, max(0.0, val) / pos["best"]), 3)
    row["id"] = pos["id"]
    if action.get("plan"):                       # kept so the judge pipeline can score written plans later (additive keys)
        row["plan"] = action["plan"]; row["action"] = clean
    return row


def _restrict_one(args):
    pos, allowed = args
    state = State.from_dict(pos["state"]); restrict_ammo(state, allowed)
    best, act = best_action(state, allowed=allowed)
    out = dict(pos); out["state"] = state.to_dict(); out["best_full"] = pos["best"]; out["best"] = best; out["oracle"] = act; out["weapon_set"] = list(allowed)
    out.pop("tags", None); out.pop("flags", None)
    return out


def restrict_positions(positions: list, allowed, procs: int = 8) -> tuple:
    """The SAME positions under a weapon set: limited weapons outside it zeroed, best / oracle recomputed inside the set, `weapon_set` and
    `best_full` recorded. Positions where the set has no useful shot (best <= 0) are dropped; returns (positions, n_dropped). allowed None -> unchanged."""
    if allowed is None:
        return list(positions), 0
    from multiprocessing import Pool
    with Pool(procs) as pool:
        got = pool.map(_restrict_one, [(p, tuple(allowed)) for p in positions], chunksize=4)
    keep = [g for g in got if g["best"] > 0]
    return keep, len(got) - len(keep)


def _oracle_victims(pos: dict) -> list:
    """Enemy worms the oracle's shot damages: the named target counts as a good choice if it is one of them."""
    state = State.from_dict(pos["state"])
    ev = apply_action(state.copy(), pos["oracle"])
    mine = "AB"[state.team]
    return [k for k in ev.get("damage", {}) if not k.startswith(mine)]


def summarize(rows: list) -> dict:
    n = len(rows)
    aims = [r["aim_error"] for r in rows if r["aim_error"] is not None]
    plans = [r["plan_target_ok"] for r in rows if r["plan_target_ok"] is not None]
    return {"positions": n,
            "share": round(sum(r["share"] for r in rows) / n, 3),
            "hit_rate": round(sum(r["hit"] for r in rows) / n, 3),
            "valid_rate": round(sum(r["valid"] for r in rows) / n, 3),
            "aim_error": round(sum(aims) / len(aims), 1) if aims else None,
            "self_hit_rate": round(sum(r["self_damage"] > 0 for r in rows) / n, 3),
            "weapon_match_rate": round(sum(r["weapon_match"] for r in rows) / n, 3),
            "plan_target_rate": round(sum(plans) / len(plans), 3) if plans else None,
            **move_match(rows), **_token_stats(rows)}


def _token_stats(rows: list) -> dict:
    """Mean output tokens and truncation rate over the rows that report them (model sessions; None for older files)."""
    toks = [r["out_tokens"] for r in rows if r.get("out_tokens") is not None]
    cut = [bool(r.get("truncated")) for r in rows if "truncated" in r]
    return {"out_tokens_mean": round(sum(toks) / len(toks), 1) if toks else None,
            "truncation_rate": round(sum(cut) / len(cut), 3) if cut else None}


def _bot_rows(args):
    level, chunk = args
    bot = make_bot(level)
    return [score(p, bot.act(State.from_dict(p["state"]), "")) for p in chunk]


def _save(name, suite, n, rows, done, extra=None):
    os.makedirs(RESULTS, exist_ok=True)
    d = {"name": name, "suite": suite, "n": n, "rules": RULES_VERSION, "shots": SHOTS_VERSION, "done": done,
         "updated": time.time(), "summary": summarize(rows) if rows else None, "rows": rows}
    d.update(extra or {})
    path = os.path.join(RESULTS, f"{name}-suite{suite}-n{n}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    return d


def _session(sid):
    with open(os.path.join(RESULTS, f"{sid}.json")) as f:
        return json.load(f)


def _show(pos, variant="default"):
    return observe(State.from_dict(pos["state"]), variant=variant)


def _estimate_tokens(text):
    """Qwen tokenizer when it is available offline, else a char/4 estimate. Returns (tokens, 'qwen'|'estimate')."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ.get("CRATER_TOKENIZER", "Qwen/Qwen3-0.6B"), local_files_only=True)
        return len(tok(text)["input_ids"]), "qwen"
    except Exception:
        return round(len(text) / 4), "estimate"


HERE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="Shot benchmark.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "bots", "start"):
        p = sub.add_parser(name)
        p.add_argument("--suite", type=int, default=1)
        p.add_argument("--n", type=int, default=200)
        if name == "start":
            p.add_argument("--name", required=True)
            p.add_argument("--skip", type=int, default=0, help="skip the first K positions (replication on later positions)")
            p.add_argument("--variant", default=os.environ.get("CRATER_VARIANT", DEFAULT_VARIANT), choices=VARIANTS)
    p = sub.add_parser("tokens")
    p.add_argument("--variant", default=DEFAULT_VARIANT, choices=VARIANTS)
    p.add_argument("--suite", type=int, default=1)
    p.add_argument("--n", type=int, default=20)
    for name in ("answer", "result", "show"):
        p = sub.add_parser(name)
        p.add_argument("id")
        if name == "answer":
            p.add_argument("reply")
            p.add_argument("--judge", choices=("auto", "off"), default="auto", help="auto: after the last position, judge the written plans of a plan-writing player (default); off: skip")
            p.add_argument("--tokens", type=int, default=None, help="output tokens of the reply (default: estimated)")
            p.add_argument("--finish-reason", default=None, help='"length" marks a reply cut off by the output cap')
    a = ap.parse_args()
    if a.cmd == "build":
        t = time.time()
        pos = build(a.suite, a.n)
        print(json.dumps({"positions": len(pos), "seconds": round(time.time() - t, 1),
                          "mean_oracle_value": round(sum(p["best"] for p in pos) / len(pos), 1)}))
    elif a.cmd == "bots":
        pos = build(a.suite, a.n)
        chunks = [pos[i::12] for i in range(12)]
        with Pool(12) as pool:
            for level in ("L1", "AIR", "L2", "L3", "L4", "SHOW"):
                rows = [r for part in pool.map(_bot_rows, [(level, c) for c in chunks]) for r in part]
                d = _save(make_bot(level).name, a.suite, a.n, rows, True, {"kind": "bot"})
                print(d["name"], json.dumps(d["summary"]))
    elif a.cmd == "tokens":
        pos = build(a.suite, a.n)
        rules, obs = [_estimate_tokens(t) for t in (rules_for(a.variant), "\n".join(_show(p, a.variant) for p in pos))]
        kind = rules[1]
        print(json.dumps({"variant": a.variant, "rules_tokens": rules[0], "observation_tokens_mean": round(obs[0] / len(pos)),
                          "prompt_tokens": rules[0] + round(obs[0] / len(pos)), "counted_with": kind,
                          "is_estimate": kind == "estimate"}))
    elif a.cmd == "start":
        pos = build(a.suite, a.n)[a.skip:]
        cap = max_output_tokens(a.variant)
        d = _save(a.name, a.suite, a.n, [], False, {"kind": "model", "variant": a.variant, "max_output_tokens": cap, "skip": a.skip})
        sid = f"{a.name}-suite{a.suite}-n{a.n}"
        if cap:
            print(f"MAX_OUTPUT_TOKENS {cap}")
        print(f"SESSION {sid}\n\n{rules_for(a.variant)}\n\nPOSITION 1 of {len(pos)}\n\n{_show(pos[0], a.variant)}")
    else:
        d = _session(a.id)
        pos = build(d["suite"], d["n"])[d.get("skip", 0):]
        k = len(d["rows"])
        if a.cmd == "result":
            print(json.dumps({"id": a.id, "done": d["done"], "answered": k, "summary": d["summary"]}))
        elif a.cmd == "show":
            print("ALL POSITIONS ANSWERED" if k >= len(pos) else f"POSITION {k + 1} of {len(pos)}\n\n{_show(pos[k], d.get('variant', 'default'))}")
        elif k >= len(pos):
            print("ALL POSITIONS ANSWERED\n" + json.dumps(d["summary"]))
        else:
            state = State.from_dict(pos[k]["state"])
            if d.get("variant") in ("aimassist", "aimassist_move"):
                from .aimassist import assist
                act, info = assist(state, a.reply)
                row = score(pos[k], act)
                row["target"] = info["target"]
                row["target_ok"] = info["target"] in _oracle_victims(pos[k]) if info["target"] else False
            else:
                row = score(pos[k], parse_action(state, a.reply, d.get("variant"), a.finish_reason))
            cap = d.get("max_output_tokens")
            toks = a.tokens if a.tokens is not None else _estimate_tokens(a.reply)[0]
            row["out_tokens"] = toks
            row["reply"] = a.reply
            row["tokens_estimated"] = a.tokens is None
            row["truncated"] = bool(a.finish_reason in ("length", "max_tokens") or (cap and a.tokens is not None and toks >= cap))
            if cap and row["truncated"] and row["valid"]:        # over the cap: the turn is lost (no repair)
                row = score(pos[k], {"weapon": "skip", "invalid": "reply cut off by the output cap"}) | {
                    "out_tokens": toks, "reply": a.reply, "tokens_estimated": a.tokens is None, "truncated": True}
            rows = d["rows"] + [row]
            d = _save(d["name"], d["suite"], d["n"], rows, len(rows) >= len(pos), {"kind": d.get("kind", "model"), "variant": d.get("variant", "default"), "max_output_tokens": cap, "skip": d.get("skip", 0)})
            if d["done"]:
                print("ALL POSITIONS ANSWERED\n" + json.dumps(d["summary"]))
                if getattr(a, "judge", "auto") != "off" and any(r.get("plan") for r in rows):   # last step for plan-writing players: judge their plans (detached)
                    import subprocess, sys as _sys
                    subprocess.Popen([_sys.executable, "-m", "crater.judge", "run", "--player", d["name"]], cwd=os.path.dirname(HERE_DIR),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    print("JUDGING started in the background (python3 -m crater.judge status)")
            else:
                print(f"Recorded.\n\nPOSITION {len(rows) + 1} of {len(pos)}\n\n{_show(pos[len(rows)], d.get('variant', 'default'))}")


if __name__ == "__main__":
    main()
