#!/usr/bin/env python3
"""Crater 1.5 ONE full self-play game of the locked P1 template on a map of a chosen terrain KIND (e.g. cells = T7, walls between compartments).
Wrapper around selfplay.py (NOT edited): reuses its Caller (HTTP, raw logging BEFORE parsing, hard USD cap check before every call) and run_tg (teacher-gen loop:
<=2 retries per turn, restart after 3 failures, max 2 restarts). Adds a map of the given kind from a map seed + a valid start (dataset_maps.check_start rules, read-only import).
  python3 -m crater15.selfplay_kind --kind cells --map-seed 500001 --dry-run        prints round-1 prompts of both seats + the cost estimate; sends nothing; refuses to run without --go
  python3 -m crater15.selfplay_kind --kind cells --map-seed 500001 --go             the paid run (the author only)
Setup: templates/P1.txt (locked, compact ordered grammar), mistral-small-2603, reasoning none, temperature 0.3, max_tokens 4096, up to 25 rounds (until a worm dies / draw / cap),
output crater15/runs3/<kind>-<mapseed>/calls.jsonl. Afterwards: python3 -m crater15.record_llm_kind --run-dir crater15/runs3/cells-500001 --kind cells (replay page JSON).
Start positions: the engine's own cells placement (one worm per cell, middle +-3) if it passes dataset_maps.check_start (solid ground, edge, min distance 16, mine distance 8, no
instant-death probe); otherwise a seeded random draw of two floor columns in different cells until check_start passes."""
from __future__ import annotations
import argparse, json, os, random, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, parse, prompt as Pr, policies as Q, selfplay as S, dataset_maps as D
from crater import sim

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEED, ROUNDS, MAXTOK, HARD = 500001, 25, 4096, 0.15
MEAN_IN, MEAN_OUT = 2300, 1150            # measured mean tokens per call in the 5-round sample


def run_dir(kind, seed): return os.path.join(HERE, "runs3", f"{kind}-{seed}")


def make_start(seed, kind, cap=P.CAP_ROUNDS):
    """-> (state, info). Engine placement if it passes check_start, else a seeded random valid pair."""
    s = D.make_state(seed, kind, cap); bad0 = D.check_start(s); info = {"engine_start": [w.x for w in s.worms], "engine_start_failed": bad0, "draws": 0}
    if bad0:
        rng = random.Random(seed * 31 + 7); h = s.heights; lo = min(h)
        floor = [x for x in range(D.EDGE, sim.W - D.EDGE) if (h[x] == lo if kind == "cells" else h[x] > 0)]     # cells: floor columns only (never on a wall top)
        for n in range(1, 5001):
            xs = rng.sample(floor, 2)
            for w, x in zip(s.worms, xs): w.x = x
            if not D.check_start(s): info["draws"] = n; break
        else: raise SystemExit(f"no valid start found for {kind} seed {seed}")
    info.update(start=[w.x for w in s.worms], ground=[s.heights[w.x] for w in s.worms], mines=list(s.mines), crates=list(s.crates), checks_failed=D.check_start(s),
                rules={"min_dist": D.MIN_DIST, "min_mine_dist": D.MIN_MINE_DIST, "solid_r": D.SOLID_R, "edge": D.EDGE, "source": "dataset_maps.check_start"})
    return s, info


class KindGame(P.Game):
    def __init__(self, seed, cap=P.CAP_ROUNDS, hp=P.HP):
        super().__init__(seed, cap, hp); self.s = make_start(seed, KindGame.kind, cap)[0]


def ascii_map(s):
    h = s.heights; top = max(h); rows = []
    for y in range(top, 0, -2):
        rows.append("".join(("A" if (w := [w for w in s.worms if s.heights[w.x] + 0 >= 0 and w.x == x]) and y - 2 < h[x] <= y + 0 and w[0].team == 0 else
                             "B" if w and y - 2 < h[x] <= y and w[0].team == 1 else "#" if h[x] >= y else " ") for x in range(sim.W)))
    return "\n".join(rows)


def estimate(kind, seed, max_tokens=MAXTOK, rounds=ROUNDS, hard=HARD, restarts=S.TG_MAX_RESTARTS):
    KindGame.kind = kind; g = KindGame(seed); tp = S.template_path("P1"); sizes = []
    for n in (0, 2):
        while len(g.rounds) < n and not g.end:
            acts = [parse.parse_reply(P.view(g.s, t), "\\boxed{" + json.dumps(Q.choose("naive", g.s, t)[0]) + "}") for t in (0, 1)]; g.step(acts)
        sizes.append(len(Pr.build_prompt(g, 0, tp)[0]))
    per = [sizes[0]] + [sizes[1]] * (rounds - 1)
    worst_att = sum(2 * S.TG_ATTEMPTS * ((c / S.CHARS_PER_TOK_WORST) * S.PM_IN + max_tokens * S.PM_OUT) / 1e6 for c in per)
    exp = rounds * 2 * (MEAN_IN * S.PM_IN + MEAN_OUT * S.PM_OUT) / 1e6
    return {"prompt_chars_r1": sizes[0], "prompt_chars_r3": sizes[1], "calls_worst_one_run_attempt": 6 * rounds, "worst_one_run_attempt_usd": worst_att,
            "worst_all_restarts_usd": worst_att * (1 + restarts), "expected_25_rounds_no_retry_usd": exp, "expected_5_rounds_usd": 5 * 2 * (MEAN_IN * S.PM_IN + MEAN_OUT * S.PM_OUT) / 1e6,
            "hard_usd": hard, "hard_cap_binds_worst": worst_att > hard}


def dry_run(a):
    KindGame.kind = a.kind; s, info = make_start(a.map_seed, a.kind); tp = S.template_path("P1"); _, meta = Pr.load_template(tp)
    print(f"DRY RUN: nothing sent, no key read. kind {a.kind} map seed {a.map_seed}; template {tp} (grammar {meta.get('grammar')}); model {S.MODEL} reasoning none temp {S.TEMP} max_tokens {a.max_tokens}; "
          f"<= {a.rounds} rounds; teacher-gen {S.TG_ATTEMPTS - 1} retries/turn, {a.max_restarts} restarts; hard cap {a.hard_usd} USD; output {os.path.relpath(run_dir(a.kind, a.map_seed), HERE)}/calls.jsonl")
    print("start info:", json.dumps({k: v for k, v in info.items() if k != "rules"})); print(ascii_map(s))
    g = KindGame(a.map_seed)
    for seat in (0, 1):
        text, _ = Pr.build_prompt(g, seat, tp); b = S.body(text, a.max_tokens)
        print(f"===== round 1 seat {'AB'[seat]} ({len(text)} chars, worst case {S.worst_usd(b):.5f} USD) =====\n{json.dumps({k: v for k, v in b.items() if k != 'messages'})}\n{text}\n")
    e = estimate(a.kind, a.map_seed, a.max_tokens, a.rounds, a.hard_usd, a.max_restarts)
    print(f"ESTIMATE (input chars/{S.CHARS_PER_TOK_WORST} tok worst, USD per M: in {S.PM_IN}, out {S.PM_OUT}):")
    print(f"  WORST one run attempt: 25 rounds x 2 seats x 3 attempts = {e['calls_worst_one_run_attempt']} calls, every one at {a.max_tokens} out: {e['worst_one_run_attempt_usd']:.4f} USD; with {a.max_restarts} restarts all fully used: {e['worst_all_restarts_usd']:.4f} USD")
    print(f"  hard cap {a.hard_usd} USD is checked before every call (spent + that call's worst case) and BINDS before the worst case is reached: {e['hard_cap_binds_worst']}")
    print(f"  EXPECTED full 25 rounds, 50 calls, no retries (mean {MEAN_IN} in / {MEAN_OUT} out per call from the 5-round sample): {e['expected_25_rounds_no_retry_usd']:.4f} USD (5 rounds: {e['expected_5_rounds_usd']:.4f}); a game that ends by a kill earlier costs proportionally less")
    return e


def run(a, caller=None):
    if not a.go: raise SystemExit("refusing: needs --go (the owner's own go)")
    KindGame.kind = a.kind; tp = S.template_path("P1"); _, meta = Pr.load_template(tp); grammar = meta.get("grammar", "compact")
    d = a.out_dir or run_dir(a.kind, a.map_seed); os.makedirs(d, exist_ok=True); path = os.path.join(d, "calls.jsonl")
    if os.path.exists(path) and os.path.getsize(path): raise SystemExit(f"{path} already has records: move it away on purpose first")
    cl = caller(path) if caller else S.Caller(uuid.uuid4().hex[:8], "P1", path, S.key(), a.hard_usd, tg=True, max_tokens=a.max_tokens)
    cl.tg = True
    s, info = make_start(a.map_seed, a.kind)
    cl.log({"kind": "map_info", "run": cl.run_id, "map_kind": a.kind, "map_seed": a.map_seed, "heights": s.heights, "worms": [[w.id, w.x, w.hp] for w in s.worms], "wind_round1": P.wind_of(a.map_seed, 0), **info})
    orig = P.Game; P.Game = KindGame
    try:
        a.prompt, a.run_set, a.seed = "P1", None, a.map_seed
        summ = S.run_tg(a, cl, tp, grammar, d)
    finally: P.Game = orig
    print(f"P1 {a.kind} seed {a.map_seed} teacher-gen: {summ['status']}, run attempts {summ['run_attempts']}, spent {summ['spent_usd']:.5f} USD of cap {cl.hard}; log {path}")
    return summ


def parse_args(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="cells"); ap.add_argument("--map-seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--go", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--hard-usd", type=float, default=HARD)
    ap.add_argument("--rounds", type=int, default=ROUNDS); ap.add_argument("--max-tokens", type=int, default=MAXTOK); ap.add_argument("--max-restarts", type=int, default=S.TG_MAX_RESTARTS)
    ap.add_argument("--out-dir", default=None, help="tests only; default crater15/runs3/<kind>-<mapseed>")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.dry_run: dry_run(a)
    else: run(a)
