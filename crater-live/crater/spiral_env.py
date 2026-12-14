"""SPIRAL-style Crater environment for Halo async GRPO (step 1: scripted opponent). Zero change to Halo.

One episode is one short match from a suite position. The model plays one team (its ROLE: 0 = team A, 1 = team B);
a scripted opponent (the shot oracle with aim noise) plays the other. Reward = match outcome only: win 1, draw 0.5,
loss 0 (SPIRAL "pure"). The damage share is logged as a fact, not paid.

Prompt SPIRAL template): ONE user turn that holds the game line, the rules, the observation and
"Please reason step by step, and put your final answer within \\boxed{}." The box holds the existing JSON action.
Later turns: the opponent's move and the shot result as an "Observation: ..." user turn. step() appends the
assistant turn itself; this code never hand-appends one.

Parser: the LAST brace-matched \\boxed{...}, then the existing v3 JSON parser on its content. A reply with no box, no
complete JSON with a weapon, or one cut by the token cap is an invalid answer and skips the turn (it is NOT retried:
one assistant turn is always one game turn, so a game has exactly horizon_turns/2 model turns).

Dataset rows (poc/spiral_dataset.py): each seed position twice, role 0 and role 1, adjacent:
  {"prompt": ..., "mode": "match", "state": "<json>", "team": 0|1, "role": 0|1, "opponent": "", "seed_pos": N}
with `context_fields: [mode, state, team, role, opponent, seed_pos]`. A group (num_generations copies of one row)
therefore shares start position AND role.

Register (halo-image/registry.py): register_environment("crater_spiral", lambda c: SpiralCraterEnvironment(**c))
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY,
                                                     LAST_TURN_KEY)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .oracle import best_action, noisy
from .players import RandomBot
from .protocol import RULES, describe_event, observe, parse_action_v3
from .sim import State, apply_action, validate

STATE_KEY = "spiral_state"
STATS_KEY = "spiral_stats"
SEAT_KEY = "role"     # the seat, echoed into the Halo per-sample log
GAME_LINE = "You are playing a two-player artillery game. Make valid moves to win."
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CUT_REASONS = tuple(ENGINE_CUT_FINISH_REASONS) + ("length", "max_tokens")


def spiral_rules() -> str:
    """The Crater rules with the ANSWER block rewritten for a boxed JSON action (no plan field, no length cap)."""
    head = RULES[:RULES.index("ANSWER with")]
    template = RULES[RULES.index("ANSWER with"):].split("\n")[1].replace('"plan": "<one short sentence>", ', "")
    return (head + "ANSWER: your final answer is your move as ONE JSON object inside \\boxed{}. Only the last "
            "\\boxed{} counts. A reply that is cut off, has no \\boxed{}, or has no complete JSON object with a "
            "weapon, skips your turn.\nThe JSON object looks like this:\n" + template +
            "\nOnly include the fields your move needs. An invalid answer skips your turn.")


def first_prompt(obs: str) -> str:
    return f"{GAME_LINE}\n\n{spiral_rules()}\n\nObservation:\n{obs}\n\n{INSTRUCTION}"


def boxed_contents(text: str) -> list[str]:
    """Contents of every brace-matched \\boxed{...} in the text, in order (nested braces counted)."""
    out, i = [], text.find("\\boxed{")
    while i != -1:
        j, depth = i + len("\\boxed{"), 1
        while j < len(text) and depth:
            depth += (text[j] == "{") - (text[j] == "}")
            j += 1
        if depth == 0:
            out.append(text[i + len("\\boxed{"):j - 1])
        i = text.find("\\boxed{", i + 1)
    return out


def parse_boxed_action(state: State, text: str, finish_reason: str | None = None) -> dict:
    if finish_reason in CUT_REASONS:
        return {"weapon": "skip", "invalid": "reply cut off by the output cap", "truncated": True}
    if not isinstance(text, str):
        return {"weapon": "skip", "invalid": "no text"}
    boxes = boxed_contents(text)
    if not boxes:
        return {"weapon": "skip", "invalid": "no \\boxed{} answer"}
    return parse_action_v3(state, boxes[-1])


def _seed_modules():
    """(crater15.seed_ranges, crater15.seed_guard), read-only; clear error if crater15 is not importable on this machine."""
    try:
        from crater15 import seed_guard, seed_ranges
    except ImportError:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.isdir(os.path.join(root, "crater15")) and root not in sys.path:
            sys.path.insert(0, root)
        try:
            from crater15 import seed_guard, seed_ranges
        except ImportError as e:
            raise ImportError("selfplay_seeding needs the `crater15` package (seed_ranges.py, seed_guard.py) on sys.path; "
                              "copy it next to `crater` on the trainer machine") from e
    return seed_ranges, seed_guard


class SpiralCraterEnvironment(EnvironmentBase):
    """One instance serves many episodes: every per-episode value lives in trajectory.info."""

    DEFAULT_MAX_TURNS = 4                           # model turns of the default 6-turn match: 3, plus one spare
    SHAPING_COMPONENTS = ()

    def __init__(self, horizon_turns: int = 6, opp_angle_sd: float = 25.0, opp_power_sd: float = 25.0,
                 opp_miss_prob: float = 0.0, opp_special: bool = False,
                 selfplay_seeding: bool = False, run_seed: int = 0, max_episodes_per_update: int = 256,
                 episodes_per_map: int = 1, **kwargs):
        """horizon_turns: total turns of the match, both teams, counted from the start position (6 = 3 model turns).
        opp_angle_sd / opp_power_sd: aim noise of the scripted opponent (oracle.noisy: Gaussian degrees / power points).
        opp_miss_prob: chance per opponent turn that it plays a random bazooka shot instead of the oracle's.
        opp_special: let the opponent search jumps / cluster / bouncer / beetle / airstrike (dearer, stronger).
        selfplay_seeding default off = the old behaviour, the map comes from the row's `state`): the env builds
        each episode's map itself from the SELFPLAY seed range (see `selfplay_map`). run_seed: the run's seed.
        max_episodes_per_update: stride of the episode index between updates (must be >= the trainer's episode cap).
        episodes_per_map: 1 = every episode its own map; 2 = adjacent slots (the two seats of a game) share a map."""
        super().__init__(**kwargs)
        if horizon_turns < 2 or int(horizon_turns) != horizon_turns:
            raise ValueError(f"horizon_turns must be a whole number >= 2, got {horizon_turns!r}")
        if not 0.0 <= opp_miss_prob <= 1.0 or opp_angle_sd < 0 or opp_power_sd < 0:
            raise ValueError("opp_miss_prob must be in [0, 1] and the aim noise >= 0")
        self.horizon_turns = int(horizon_turns)
        self.opp_angle_sd, self.opp_power_sd = float(opp_angle_sd), float(opp_power_sd)
        self.opp_miss_prob, self.opp_special = float(opp_miss_prob), bool(opp_special)
        self.selfplay_seeding, self.run_seed = bool(selfplay_seeding), int(run_seed)
        self.max_episodes_per_update, self.episodes_per_map = int(max_episodes_per_update), int(episodes_per_map)
        if self.max_episodes_per_update < 1 or self.episodes_per_map < 1:
            raise ValueError("max_episodes_per_update and episodes_per_map must be >= 1")
        self._slot_seen: dict[int, int] = {}
        self._slot_lock = threading.Lock()
        self._warned_fallback = False
        if self.selfplay_seeding:
            _seed_modules()                                     # fail at construction, not mid-run, if crater15 is missing

    # ---- self-play map seeding -------------------------------------------------
    def selfplay_map(self, ctx: dict[str, Any]) -> tuple[int, int]:
        """(seed, map type n) for this episode, from the SELFPLAY range. Episode index idx = update * max_episodes_per_update
        + episode_slot; game index m = idx // episodes_per_map (the two seats of a game share m, so one map). the
        type n is a seeded RANDOM draw per game (random.Random(run_seed, m), uniform T1..T8, independent of global state), NOT
        balanced: small batches (~9 games) will be uneven, which is intended (SPIRAL mixes its games). k = (m + run-seed
        offset) mod 100,000 is distinct for every game, so no (type, k) pair and no seed repeats within a run (up to 100,000
        games). The update index is
        ctx["update_index"] when the trainer stamps one; else the number of earlier episodes seen with the same slot
        (each slot occurs once per update)."""
        R, _ = _seed_modules()
        if "episode_slot" not in ctx:
            raise ValueError("selfplay_seeding needs `episode_slot` in the episode context (moves_per_update stamps it)")
        slot = int(ctx["episode_slot"])
        if not 0 <= slot < self.max_episodes_per_update:
            raise ValueError(f"episode_slot {slot} outside 0..{self.max_episodes_per_update - 1}: raise max_episodes_per_update")
        if ctx.get("update_index") is not None:
            upd = int(ctx["update_index"])                      # preferred: a retried episode gets the same seed
        else:
            if not self._warned_fallback:
                self._warned_fallback = True
                print("[spiral_env] WARNING: no update_index in the episode context; falling back to a per-slot counter "
                      "(a retried episode would get a new map)", file=sys.stderr)
            with self._slot_lock:
                upd = self._slot_seen.get(slot, 0)
                self._slot_seen[slot] = upd + 1
        m = (upd * self.max_episodes_per_update + slot) // self.episodes_per_map        # game index, unique per (update, game)
        if m >= R.BLOCK:
            raise RuntimeError(f"self-play map range exhausted (update {upd}, slot {slot}): {R.BLOCK} games per run")
        n = 1 + random.Random(f"selfplay-type-{self.run_seed}-{m}").randrange(R.N_KINDS)   # uniform T1..T8, random per game
        k = (m + random.Random(f"selfplay-offset-{self.run_seed}").randrange(R.BLOCK)) % R.BLOCK   # distinct for every m
        return R.selfplay_seed(n, k), n

    def _selfplay_state(self, ctx: dict[str, Any]) -> tuple[State, int]:
        _, G = _seed_modules()
        seed, n = self.selfplay_map(ctx)
        G.assert_selfplay_seeds_ok([seed])
        from crater15.dataset_maps import KIND_IDS, make_state
        return make_state(seed, KIND_IDS[f"T{n}"]), n

    # ---- the scripted opponent ------------------------------------------------------------
    def opponent_move(self, state: State) -> dict:
        """The oracle's best one-turn move for the active team (no walking, no refine), with aim noise."""
        rng = random.Random(state.seed * 9176 + state.turn * 131 + 7)
        if self.opp_miss_prob and rng.random() < self.opp_miss_prob:
            return RandomBot().act(state, "")
        _, act = best_action(state, moves=(0,), refine=False, use_special=self.opp_special)
        if act["weapon"] == "skip":
            return validate(state, act)
        return validate(state, noisy(act, rng, self.opp_angle_sd, self.opp_power_sd))

    def _opponent_turns(self, state: State, team: int) -> list:
        events = []
        while not state.over() and state.team != team:
            events.append(apply_action(state, self.opponent_move(state)))
        return events

    # ---- episode lifecycle ------------------------------------------------------------------
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        raw = ctx.get("state")
        map_type = ctx.get("map_type")
        if self.selfplay_seeding:
            state, map_type = self._selfplay_state(ctx)
            if "role" not in ctx and "team" not in ctx:
                ctx = {**ctx, "role": int(ctx["episode_slot"]) % 2}
        elif not raw:
            raise ValueError("crater_spiral needs a `state` context field (add it to context_fields)")
        else:
            state = State.from_dict(json.loads(raw) if isinstance(raw, str) else raw)
        team = int(ctx.get("role", ctx.get("team")) or 0)
        if team not in (0, 1):
            raise ValueError(f"role must be 0 or 1, got {team!r}")
        state.max_turns = min(state.max_turns, state.turn + self.horizon_turns)
        start_hp = [state.team_hp(0), state.team_hp(1)]
        self._opponent_turns(state, team)                       # opponent first when the position has its team to move
        stats = {"team": team, "turns": 0, "valid": 0, "truncated": 0, "out_chars": 0, "start_hp": start_hp,
                 "dealt": 0, "taken": 0, "seed": state.seed, "start_turn": state.turn}
        stats["hp_before_model"] = [state.team_hp(0), state.team_hp(1)]
        stats["opp_pre_dealt"] = start_hp[team] - state.team_hp(team)
        obs = observe(state)
        return self._init_trajectory(first_prompt(obs), context, extra_info={STATE_KEY: state.to_dict(), STATS_KEY: stats,
                                                                                  SEAT_KEY: team, "seed": state.seed,
                                                                                  "map_type": map_type})

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        state = State.from_dict(trajectory.info[STATE_KEY])
        stats = trajectory.info[STATS_KEY]
        team = stats["team"]
        reason = ctx.get("finish_reason")
        cut = reason in CUT_REASONS
        move = parse_boxed_action(state, action, reason if cut else None)
        stats["truncated"] += 1 if cut else 0
        stats["out_chars"] += len(action or "")
        stats["turns"] += 1
        stats["valid"] += 0 if move.get("invalid") else 1
        before = [state.team_hp(0), state.team_hp(1)]
        events = [apply_action(state, move)]
        events += self._opponent_turns(state, team)
        after = [state.team_hp(0), state.team_hp(1)]
        stats["dealt"] += max(0, before[1 - team] - after[1 - team])      # HP the model's team took off the enemy
        stats["taken"] += max(0, before[team] - after[team])              # HP the model's team lost (own blasts included)
        done = state.over()
        trajectory.info[STATE_KEY] = state.to_dict()
        if done:
            trajectory.info[COMPLETED_KEY] = True
        else:
            report = "\n".join(describe_event(e) for e in events)
            trajectory.add_message(Message.user(self._truncate_observation(
                f"Observation: {report}\n\n{observe(state, variant='history0')}")))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    # ---- grading ------------------------------------------------------------------------------
    @staticmethod
    def outcome(trajectory: Trajectory) -> float | None:
        """1 win, 0.5 draw, 0 loss for the model's team; None while the match is not over."""
        stats = trajectory.info.get(STATS_KEY)
        state = State.from_dict(trajectory.info[STATE_KEY]) if trajectory.info.get(STATE_KEY) else None
        if not stats or state is None or not state.over():
            return None
        w = state.winner()
        return 0.5 if w is None else 1.0 if w == stats["team"] else 0.0

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        result = self.outcome(trajectory)
        if result is None:                                   # match not finished (cut by Halo): no signal, leaves the baseline
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "match not finished"
            return EpisodeGrade(0.0)
        trajectory.info["outcome"] = result
        return EpisodeGrade(result)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        for m in reversed(trajectory.messages):
            if m.role == "assistant":
                return m.content
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        stats = trajectory.info.get(STATS_KEY)
        if not stats or not stats["turns"]:
            return metrics
        n = stats["turns"]
        result = self.outcome(trajectory)
        dealt, taken = stats["dealt"], stats["taken"] + stats["opp_pre_dealt"]
        metrics.update({
            "outcome/finished": 0.0 if result is None else 1.0,
            "outcome/win": 1.0 if result == 1.0 else 0.0,
            "outcome/draw": 1.0 if result == 0.5 else 0.0,
            "outcome/loss": 1.0 if result == 0.0 else 0.0,
            "outcome/valid_rate": stats["valid"] / n,
            "outcome/truncation_rate": stats["truncated"] / n,
            "outcome/model_turns": float(n),
            "outcome/damage_share": dealt / (dealt + taken) if dealt + taken else 0.5,      # a fact, not paid
            "outcome/damage_dealt": float(dealt),
            "outcome/damage_taken": float(taken),
            "outcome/out_tokens_est": stats["out_chars"] / 4 / n,
        })
        return metrics
