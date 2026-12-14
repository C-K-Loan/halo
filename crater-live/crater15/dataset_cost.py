#!/usr/bin/env python3
"""Cost estimate for the Crater 1.5 teacher dataset (240 games = 8 types x 30). CPU only. Reads runs2/P1-tg/calls.jsonl (measured) and the real prompt builder (rendered sizes).
  python3 -m crater15.dataset_cost            prints the tables and writes results/crater15_dataset/cost.json
NOTE: the measured sample was at temperature 0.3; the dataset runs use 0.65, which may change validity, output length and retry share (numbers unchanged).
MEASURED: tokens in/out and USD per call from the 5-round sample (10 calls), chars per input token (request chars / tokens_in).
EXTRAPOLATED: prompt size for rounds > 5 (rendered size x measured chars/token), output tokens per move (sample mean), game length (justified below), retry overhead."""
from __future__ import annotations
import json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, parse, prompt as Pr, policies as Q, selfplay as S, dataset_maps as D

PM_IN, PM_OUT = 0.15, 0.60
CALLS = os.path.join(D.HERE, "runs2", "P1-tg", "calls.jsonl")
MAX_TOKENS = 4096          # the teacher-gen cap of the locked run set (run2)
TEMPLATE = os.path.join(D.HERE, "templates", "P1.txt")


def measured(path=CALLS):
    raw, par = {}, []
    for l in open(path):
        r = json.loads(l)
        if r["kind"] == "raw": raw[r["call"]] = r
        elif r["kind"] == "parsed": par.append(r)
    rows = []
    for p in par:
        q = raw[p["call"]]; chars = sum(len(m["content"]) for m in q["request"]["messages"])
        rows.append({"round": p["round"], "seat": p["seat"], "tin": p["tokens_in"], "tout": p["tokens_out"], "usd": p["cost_usd"], "chars": chars, "valid": p["valid"], "finish": p["finish"]})
    return rows


def rendered_chars(maps=4, rounds=10):
    """Prompt chars per round index (1..), from real P1 prompts on dataset maps with the naive bot playing (bot moves stand in for model moves: history text length is similar)."""
    games = [g for g in json.load(open(os.path.join(D.OUT_DIR, "manifest.json")))["games"]][::max(1, 240 // maps)][:maps]
    by = {}
    P.new_game = D.forced_new_game
    for g in games:
        gm = P.Game(g["map_seed"])
        for r in range(rounds):
            if gm.end: break
            by.setdefault(r + 1, []).append(len(Pr.build_prompt(gm, 0, TEMPLATE)[0]))
            acts = [parse.parse_reply(P.view(gm.s, t), "\\boxed{" + json.dumps(Q.choose("naive", gm.s, t)[0]) + "}") for t in (0, 1)]
            gm.step(acts)
    return {r: st.mean(v) for r, v in by.items()}, {r: len(v) for r, v in by.items()}


def chars_at(rc, r):
    """chars of the round-r prompt: measured-render for r <= 10 where we have it, plateau (mean of rounds 4..10) after: only the last 2 rounds of history are kept."""
    plateau = st.mean(rc[k] for k in rc if k >= 4)
    return rc.get(r, plateau)


def per_call_usd(tin, tout): return (tin * PM_IN + tout * PM_OUT) / 1e6


def game_usd(rounds, rc, cpt, tout, p_fail=0.0, restarts=2):
    """Expected USD of one game of `rounds` rounds, 2 seats per round. p_fail = invalid share per call (a failed call costs input + MAX_TOKENS out: it was cut off at the cap).
    Retries: up to 3 attempts per turn; a turn with 3 failures aborts the run attempt and restarts the game (up to `restarts`), as selfplay.run_tg. Same model as selfplay.estimate_tg."""
    q = p_fail ** 3; turns = []
    for r in range(1, rounds + 1):
        tin = chars_at(rc, r) / cpt; cs = per_call_usd(tin, tout); cf = per_call_usd(tin, MAX_TOKENS)
        t = sum(p_fail ** k for k in range(3)) * ((1 - p_fail) * cs + p_fail * cf); turns += [t, t]
    e_att = sum((1 - q) ** j * t for j, t in enumerate(turns)); p_abort = 1 - (1 - q) ** len(turns)
    return sum(p_abort ** k * e_att for k in range(1 + restarts))


def worst_usd(rounds, rc, cpt, restarts=2):
    """every turn uses 3 attempts all hitting the cap and every run attempt is used (what selfplay.estimate_tg calls worst) with input at the plain measured ratio"""
    one = sum(2 * 3 * per_call_usd(chars_at(rc, r) / cpt, MAX_TOKENS) for r in range(1, rounds + 1))
    return one * (1 + restarts)


def report():
    m = measured(); cpt = sum(r["chars"] for r in m) / sum(r["tin"] for r in m)
    tin_m, tout_m = st.mean(r["tin"] for r in m), st.mean(r["tout"] for r in m)
    rc, n_rc = rendered_chars()
    per_round = {}
    for r in range(1, 6):
        rr = [x for x in m if x["round"] == r]; per_round[r] = {"tin": st.mean(x["tin"] for x in rr), "tout": st.mean(x["tout"] for x in rr), "usd": sum(x["usd"] for x in rr)}
    usd_game5 = sum(x["usd"] for x in m)
    out = {"measured": {"calls": len(m), "valid": sum(x["valid"] for x in m), "tin_per_move": tin_m, "tout_per_move": tout_m, "usd_per_move": st.mean(x["usd"] for x in m),
                        "usd_per_round_2_seats": usd_game5 / 5, "usd_game_5_rounds": usd_game5, "chars_per_token": cpt, "per_round": per_round,
                        "tout_range": [min(x["tout"] for x in m), max(x["tout"] for x in m)]},
           "rendered_chars_by_round": {str(k): round(v) for k, v in rc.items()}, "rendered_games_per_round": n_rc, "max_tokens": MAX_TOKENS, "price_per_M": [PM_IN, PM_OUT], "scenarios": []}
    plateau = st.mean(rc[k] for k in rc if k >= 4); out["plateau_chars"] = plateau; out["plateau_tokens_in"] = plateau / cpt
    for label, rounds, basis in (("measured length", 5, "measured: the sample's own 5 rounds (priced with the real token counts)"),
                                 ("expected mean length", 8, "extrapolated: see note"), ("long game", 15, "extrapolated"), ("worst case: 25-round cap", 25, "extrapolated, plateau prompt")):
        sc = {"label": label, "rounds": rounds, "basis": basis, "calls_per_game": 2 * rounds,
              "usd_game_0pct": game_usd(rounds, rc, cpt, tout_m, 0.0), "usd_game_35pct": game_usd(rounds, rc, cpt, tout_m, 0.35), "usd_game_worst": worst_usd(rounds, rc, cpt)}
        sc["usd_game_capout"] = sum(2 * per_call_usd(chars_at(rc, r) / cpt, MAX_TOKENS) for r in range(1, rounds + 1))     # no retries, but every move runs to the output cap
        if rounds == 5: sc["usd_game_0pct_measured_tokens"] = usd_game5
        for k in ("0pct", "35pct", "worst"): sc[f"usd_70_{k}"] = 240 * sc[f"usd_game_{k}"]
        sc["tokens_in_game"] = sum(chars_at(rc, r) / cpt * 2 for r in range(1, rounds + 1)); sc["tokens_out_game"] = 2 * rounds * tout_m
        out["scenarios"].append(sc)
    return out


if __name__ == "__main__":
    o = report(); json.dump(o, open(os.path.join(D.OUT_DIR, "cost.json"), "w"), indent=1); m = o["measured"]
    print(f"MEASURED ({m['calls']} calls, {m['valid']} valid): {m['tin_per_move']:.0f} in / {m['tout_per_move']:.0f} out per move (out range {m['tout_range']}), {m['usd_per_move']:.5f} USD per move, "
          f"{m['usd_per_round_2_seats']:.5f} per round, {m['usd_game_5_rounds']:.5f} per 5-round game, {m['chars_per_token']:.2f} chars/token")
    for s in o["scenarios"]: print(f"{s['label']:28s} {s['rounds']:3d} rounds {s['calls_per_game']:3d} calls  game {s['usd_game_0pct']:.4f} / {s['usd_game_35pct']:.4f} (35%) / cap-out {s['usd_game_capout']:.4f} / worst {s['usd_game_worst']:.4f}   240 games {s['usd_70_0pct']:.2f} / {s['usd_70_35pct']:.2f} / worst {s['usd_70_worst']:.2f}")
