"""Crater 1.5 ALTERNATING-TURN mode: the ONE place for its settings (the author may overrule any default: one-line edit here). Opt-in second mode; the simultaneous mode is untouched.
Defaults = the author defaults of marked (D) = default the author may change."""
from __future__ import annotations
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))


class Cfg:
    mode = "alternating"
    # --- who moves first (D) ---
    first_mover_rule = "fixed within a game, alternating per game, balanced per map type"   # first = (game number - 1 + type number - 1) % 2: 15/15 per type for 30 games, 4/4 in wave 1
    # --- length (D) ---
    cap_rounds = 25                 # a round = one turn each (first mover, then second mover) = 50 turns; the engine ends after the second mover's turn of round cap_rounds
    # --- timing of wind and crates (D): as in the simultaneous mode, per ROUND ---
    wind_per_round = True           # one wind value per round, shared by both turns of the round (par_sim.rules patches sim.wind_for to turn // 2; master turn stays 2 x round in both turns)
    crate_after_rounds = (8, 16, 24)  # crates drop after the second turn of rounds 8, 16, 24 (sim.CRATE_EVERY = 8 rounds)
    # --- a worm that dies (D) ---
    match_ends_when_a_worm_dies = True   # at once: the rest of that turn is not played, a killed worm gets no last turn
    compensation = None             # no hp / ammo compensation for the first-mover advantage (D)
    # --- history in the prompt (D): the last N TURNS (enemy's last turn + your own previous turn, chronological) ---
    history_turns = 2
    # --- teacher settings: IDENTICAL to the simultaneous run (crater15/dataset_gen.py, selfplay.py) ---
    model = "mistral-small-2603"
    reasoning_effort = "none"
    temperature = 0.65
    max_tokens = 4096
    price_in_per_m, price_out_per_m = 0.15, 0.60        # USD per million tokens (= selfplay.PM_IN / PM_OUT)
    attempts_per_turn = 3           # 2 retries per invalid turn
    max_restarts = 2
    template = "P1"                 # templates/P1.txt (locked); the alternating wording is filled into the SAME template
    # --- dataset (separate folders) ---
    sim_manifest = os.path.join(ROOT, "results", "crater15_dataset", "manifest.json")
    out_dir = os.path.join(ROOT, "results", "crater15_dataset_alt")
    run_dir = os.path.join(out_dir, "run")
    manifest = os.path.join(out_dir, "manifest.json")
    kb = os.path.join(ROOT, "research", "kb")
    max_usd_default = 8.0
    concurrency_default = 8
    game_usd_default = 0.15         # per-game cap: the simultaneous wave-1 per-game cap (dataset_gen.WAVES['wave1']['game_usd'])
    wave1_games = 8                 # --wave1: the first game of each map type T1..T8, first mover alternating by type


CFG = Cfg()


def first_mover_for(game_number: int, type_number: int) -> int:
    """Seat (0 = A1, 1 = B1) that moves first in this game: alternates with the game number inside a type and is shifted by the type number, so a type has 15/15 of 30 games and wave 1 has 4/4."""
    return (int(game_number) - 1 + int(type_number) - 1) % 2
