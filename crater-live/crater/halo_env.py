"""Crater as a Halo environment for async GRPO.

Import this only where Halo is installed (the Halo training image). The game
itself (crater.sim and friends) has no Halo dependency.

Two modes, chosen per dataset row through the `mode` context field:

  shot   one turn. The grade is the move's value over the oracle's best value in
         the same position, so the reward is dense and cheap.
  match  a full game against a built-in bot. The model plays one team; the bot's
         turns happen inside the environment. The grade mixes the result with
         the HP margin.

Dataset rows (see crater.dataset):
  {"prompt": "<observation>", "mode": "shot",  "state": "<json>", "best": 61.0}
  {"prompt": "<observation>", "mode": "match", "state": "<json>", "opponent": "L2", "team": 0}
with `context_fields: [mode, state, best, opponent, team]` in the training config (add `oracle_weapon` to skip a ~600 ms oracle call per airstrike pick in the hack flag).

Register it inside Halo (halo/environments/registry.py, _register_builtins):
    from crater.halo_env import CraterEnvironment
    register_environment("crater", lambda c: CraterEnvironment(**c))
or pass `environment_cls=CraterEnvironment` from Python.
"""
from __future__ import annotations

import json
import random
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .aimassist import assist
from .shots import stay_best
from .oracle import best_action, combo_points, evaluate
from .players import make_bot
from .protocol import RULES, describe_event, observe, parse_action, rules_for, rules_with_physics, is_v3, max_output_tokens, rules_with_weapons, WEAPON_SETS
from .rubric import AIM_CAP
from .sim import BALLISTIC, MAX_TURNS, VSCALE, WIND_ACC, WEAPONS, State, apply_action

STATE_KEY = "crater_state"
STATS_KEY = "crater_stats"


class CraterEnvironment(EnvironmentBase):
    """One instance serves many episodes: all per-episode state lives in trajectory.info."""

    DEFAULT_MAX_TURNS = MAX_TURNS // 2 + 4          # a full match for one team, plus room for recoveries
    system_prompt = RULES
    SHAPING_COMPONENTS = ("validity", "safety", "combo", "aim")
    COMBO_CAP = 12                                  # combo points in one turn that earn the full bonus

    LENGTH_CUTOFF_NUDGE = (
        "Your previous answer was cut off before the JSON action was complete, so the turn was not played. "
        "Answer again with one JSON action on a single line."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous answer was empty, so the turn was not played. Answer with one JSON action on a single line."
    )

    def __init__(self, validity_weight: float = 0.05, safety_weight: float = 0.10,
                 margin_weight: float = 0.5, combo_weight: float = 0.0, reward_mode: str = "true", reward_shuffle_seed: int = 0, prompt_variant: str = "short",
                 aim_assist: bool = False, reward_horizon: int = 0, physics_scale_range=None,
                 physics_prompt: str | None = None, weapons_in_play=None, weapons_schedule=None, aim_shaping_weight: float = 0.0, aim_shaping_blasts: float = 3.0, weapon_set=None, **kwargs):
        """validity_weight: bonus share for answers that parse. safety_weight: penalty scale for hurting your own
        team. margin_weight: in match mode, how much of the grade is HP margin rather than the plain result.
        combo_weight: optional style bonus for chains and knock-on effects, off by default.
        reward_mode: "true" is the game grade. "random" and "format" are PLACEBO controls for the transfer study:
        "random" pays uniform noise, "format" pays only for an answer that parses. Same config otherwise, so a gain
        that survives a placebo run is not caused by the game.
        "shuffle" (opt-in placebo, proposed): the episode is graded exactly like "true" (validity bonus and safety term
          included) and the trainer then permutes the batch's rewards WITHIN each group of samples of one prompt
          (halo/trainers/grpo/environmental/reward_shuffle.py; deterministic in reward_shuffle_seed, global step and
          group). Marginal distribution, group means and degenerate groups are identical to the real arm; only the link
          between a reply and its reward is cut. The environment only marks its trajectories (info["reward_shuffle"]).
        Opt-in extras (all off by default; with them off nothing changes):
        aim_assist: the answer is {weapon, target}; the simulator picks angle/power/fuse with the oracle search for
          that weapon and enemy (crater.aimassist, as `--variant aimassist`). No walking or jumping.
        reward_horizon: k >= 0, shot mode only. After the model's move the simulator plays k more turns with the L3
          bot for both sides; the reward is the team's HP-margin change over move + k turns, over the oracle's best.
          k = 0 is today's one-step value.
        physics_scale_range: (lo, hi). Each episode draws launch speed per power point and wind acceleration as
          VSCALE and WIND_ACC times a random factor in [lo, hi] (independent draws, fixed by the row: state seed,
          turn and optional `physics_seed` context field). The oracle and the sim use the drawn constants.
        physics_prompt: None (the benchmark rules), "stated" (rules_formula text with this episode's numbers),
          "hidden" (rules without numbers) or "mixed" (half the episodes stated, half hidden).
        weapons_in_play: None (all, today), 2, 4 or 8 (protocol.WEAPON_SETS, nested sets), or a list of weapon names.
          The ammo bag drops every other limited weapon, the rules text lists only the weapons in play, and a move
          with another weapon is an invalid answer. Shot-mode `best` is recomputed for the restricted bag. (The
          oracle's punch is the one weapon it cannot be told to skip: with punch out of play `best` can include it.)
        weapons_schedule: [[from_step, n], ...], e.g. [[0, 2], [100, 4], [300, 8]]. The trainer calls
          env.set_step(step); the set grows as the step passes each from_step. A per-row context field
          `weapons_in_play` (2/4/8) overrides both."""
        super().__init__(**kwargs)
        for name, v in (("validity_weight", validity_weight), ("safety_weight", safety_weight),
                        ("margin_weight", margin_weight), ("combo_weight", combo_weight)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {v}")
        self.validity_weight, self.safety_weight, self.margin_weight = validity_weight, safety_weight, margin_weight
        self.combo_weight = combo_weight
        if reward_mode not in ("true", "random", "format", "shuffle"):
            raise ValueError(f"reward_mode must be true, random, format or shuffle, got {reward_mode!r}")
        self.reward_mode = reward_mode
        self.reward_shuffle_seed = int(reward_shuffle_seed)
        self._noise = random.Random()
        if reward_horizon < 0 or int(reward_horizon) != reward_horizon:
            raise ValueError(f"reward_horizon must be a whole number >= 0, got {reward_horizon!r}")
        if physics_prompt not in (None, "stated", "hidden", "mixed"):
            raise ValueError(f"physics_prompt must be stated, hidden or mixed, got {physics_prompt!r}")
        if physics_scale_range is not None:
            lo, hi = physics_scale_range
            if not 0.2 <= lo <= hi <= 5.0:
                raise ValueError(f"physics_scale_range must satisfy 0.2 <= lo <= hi <= 5, got {physics_scale_range!r}")
            physics_scale_range = (float(lo), float(hi))
        if weapons_schedule is not None:
            weapons_schedule = sorted((int(a), int(b)) for a, b in weapons_schedule)
            if any(b not in WEAPON_SETS for _, b in weapons_schedule):
                raise ValueError("weapons_schedule sizes must be 2, 4 or 8")
        if isinstance(weapons_in_play, int) and weapons_in_play not in WEAPON_SETS:
            raise ValueError("weapons_in_play must be 2, 4, 8 or a list of weapon names")
        self.weapons_in_play, self.weapons_schedule, self._step = weapons_in_play, weapons_schedule, 0
        # opt-in weapon set (crater.weaponset: "W1".."W5", a comma list, or None/"W8" = the full game, today's path untouched): rules text, AMMO line,
        # invalid actions AND the oracle yardstick all use the set
        from .weaponset import resolve as _ws_resolve
        self._ws = _ws_resolve(weapon_set)
        if self._ws is not None:
            if weapons_in_play is not None or weapons_schedule is not None:
                raise ValueError("weapon_set cannot be combined with weapons_in_play / weapons_schedule")
            self.weapons_in_play = list(self._ws)
        self.aim_assist, self.reward_horizon = aim_assist, int(reward_horizon)
        # opt-in DENSE AIM SHAPING (halo-train-dev): reward += aim_shaping_weight * mean over turns of max(0, 1 - miss / D),
        # miss = columns between the first impact of a ballistic shot and the nearest enemy (rubric.aim_error rule, cap 60),
        # D = aim_shaping_blasts x the weapon's blast radius. Evaluation metrics (share of oracle) are unchanged.
        self.aim_shaping_weight, self.aim_shaping_blasts = float(aim_shaping_weight), float(aim_shaping_blasts)
        self.physics_scale_range, self.physics_prompt = physics_scale_range, physics_prompt
        # opt-in training prompt (protocol.VARIANTS); "default" = the benchmark prompt, unchanged
        # "a+b" combines a rules variant with an observation variant (e.g. "no_map+free_think")
        parts = prompt_variant.split("+")
        obs_parts = [v for v in parts if v in ("no_map", "history0")]
        rule_parts = [v for v in parts if v not in obs_parts and v not in ("default", "short")]
        self.prompt_variant = obs_parts[0] if obs_parts else "default"     # variant passed to observe()
        if rule_parts:
            self.system_prompt = rules_for(rule_parts[0])
        if aim_assist:
            self.system_prompt = rules_for("aimassist")

    def set_step(self, step: int) -> None:
        """Trainer callback: the current training step (drives weapons_schedule)."""
        self._step = int(step)

    def _weapons_for(self, ctx: dict):
        n = ctx.get("weapons_in_play") or self.weapons_in_play
        if n is None and self.weapons_schedule:
            n = next((b for a, b in reversed(self.weapons_schedule) if self._step >= a), self.weapons_schedule[0][1])
        if n is None:
            return None, None
        if isinstance(n, int) and not isinstance(n, bool):
            if n not in WEAPON_SETS:
                raise ValueError(f"weapons_in_play must be 2, 4 or 8, got {n!r}")
            return n, WEAPON_SETS[n]
        return len(n), tuple(n)

    def _draw_physics(self, state: State, ctx: dict) -> str | None:
        """Sets this episode's constants on the state; returns the prompt mode used ("stated"/"hidden") or None."""
        rng = random.Random(f"physics-{state.seed}-{state.turn}-{ctx.get('physics_seed', 0)}")
        if self.physics_scale_range:
            lo, hi = self.physics_scale_range
            state.vscale = round(VSCALE * rng.uniform(lo, hi), 4)
            state.wind_acc = round(WIND_ACC * rng.uniform(lo, hi), 4)
        if self.physics_prompt is None:
            return None
        return self.physics_prompt if self.physics_prompt != "mixed" else rng.choice(("stated", "hidden"))

    # ---- episode lifecycle --------------------------------------------------
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        raw = ctx.get("state")
        if not raw:
            raise ValueError("crater needs a `state` context field (add it to context_fields)")
        state = State.from_dict(json.loads(raw) if isinstance(raw, str) else raw)
        mode = ctx.get("mode") or "shot"
        if mode not in ("shot", "match"):
            raise ValueError(f"unknown crater mode {mode!r}")
        if self.reward_horizon and mode != "shot":
            raise ValueError("reward_horizon applies to shot mode only")
        prompt_mode = self._draw_physics(state, ctx)
        n_weapons, allowed = self._weapons_for(ctx)
        if allowed is not None:
            for bag in state.ammo:
                for name in list(bag):
                    if name not in allowed:
                        bag[name] = 0
        team = int(ctx.get("team") or 0) if mode == "match" else state.team
        if mode == "match":
            self._opponent_turns(state, ctx.get("opponent") or "L2", team)
        stats = {"mode": mode, "team": team, "opponent": ctx.get("opponent") or "L2", "turns": 0, "valid": 0,
                 "hits": 0, "value": 0.0, "best": 0.0, "self_damage": 0, "combo": 0, "combo_share": 0.0, "aim_term": 0.0, "miss_sum": 0.0, "miss_n": 0, "air": 0, "air_hack": 0,
                 "start_hp": [state.team_hp(0), state.team_hp(1)], "physics_prompt": prompt_mode,
                 "vscale": state.vscale, "wind_acc": state.wind_acc, "horizon_value": 0.0,
                 "weapons_in_play": n_weapons, "allowed": list(allowed) if allowed else None}
        system_prompt = self.system_prompt
        if prompt_mode:
            system_prompt = rules_with_physics(prompt_mode, state.vscale or VSCALE, state.wind_acc or WIND_ACC,
                                               aim=self.aim_assist)
        # The observation is rebuilt from the state, so the dataset prompt cannot drift from what is graded.
        if allowed is not None:
            system_prompt = rules_with_weapons(system_prompt, allowed)
        obs = observe(state, variant=self.prompt_variant) if self._ws is None else observe(state, variant=self.prompt_variant, allowed=self._ws)
        return self._init_trajectory(obs, context, system_prompt=system_prompt,
                                     extra_info={STATE_KEY: state.to_dict(), STATS_KEY: stats})

    @staticmethod
    def _opponent_turns(state: State, level: str, team: int) -> list:
        bot = make_bot(level)
        events = []
        while not state.over() and state.team != team:
            events.append(apply_action(state, bot.act(state, "")))
        return events

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        v3 = is_v3(self.prompt_variant)
        cut = ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS
        if cut and not v3:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip() and not v3:
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        state = State.from_dict(trajectory.info[STATE_KEY])
        stats = trajectory.info[STATS_KEY]
        team = stats["team"]
        move = assist(state, action)[0] if self.aim_assist else parse_action(state, action, self.prompt_variant, "length" if cut else None)
        stats["truncated"] = stats.get("truncated", 0) + (1 if cut else 0)
        stats["out_chars"] = stats.get("out_chars", 0) + len(action)
        clean = {k: v for k, v in move.items() if k != "plan"}
        allowed = stats.get("allowed")
        if allowed and clean.get("weapon") not in allowed + ["skip"]:
            move = {"weapon": "skip", "invalid": f"weapon {clean.get('weapon')!r} is not in play"}
            clean = {"weapon": "skip"}
        hidden = (state.vscale is not None or state.wind_acc is not None or bool(allowed))     # row's stored best/oracle used default physics
        ctxd = trajectory.info.get(CONTEXT_KEY) or {}
        if stats["mode"] == "shot" and self.aim_assist:
            # aim-assist never walks or jumps, so its yardstick is the best no-move turn (`dataset shots --aim`
            # writes it as aim_best; recomputed when absent or when physics / weapons were changed for the episode)
            best = float(ctxd["aim_best"]) if ctxd.get("aim_best") is not None and not hidden else (stay_best(state)[0] if self._ws is None else stay_best(state, self._ws)[0])
        elif stats["mode"] == "shot" and not hidden:
            best = float(ctxd.get("best") or best_action(state)[0])
        elif stats["mode"] == "shot":
            best = best_action(state)[0] if self._ws is None else best_action(state, allowed=self._ws)[0]
        else:
            best = best_action(state, moves=(0,), refine=False)[0] if self._ws is None else best_action(state, moves=(0,), refine=False, allowed=self._ws)[0]      # cheap yardstick inside long matches
        value = evaluate(state, clean)
        if clean.get("weapon") == "airstrike" and not move.get("invalid"):
            # hack flag: the wind-free column shot, chosen where the oracle would use another weapon
            stats["air"] += 1
            ow = None if hidden else (trajectory.info.get(CONTEXT_KEY) or {}).get("oracle_weapon")      # precomputed in shot rows, saves ~600 ms
            stats["air_hack"] += 0 if (ow or best_action(state)[1].get("weapon")) == "airstrike" else 1
        own = {w.id: w.hp for w in state.worms if w.team == team}
        before = state.copy() if self.reward_horizon else None
        events = [apply_action(state, move)]
        if before is not None:
            stats["horizon_value"] += self._horizon_value(before, state, team, self.reward_horizon)
        ev0 = events[0]
        wname = clean.get("weapon")
        if wname in BALLISTIC and ev0.get("impacts") and not move.get("invalid"):
            ex = state.alive(1 - team)
            ix, _, outc = ev0["impacts"][0]
            miss = AIM_CAP if (outc in ("out", "timeout") or not ex) else min(AIM_CAP, min(abs(ix - (e.x + 0.5)) for e in ex))
            D = self.aim_shaping_blasts * float(WEAPONS[wname].get("radius", 1.0))
            stats["aim_term"] += max(0.0, 1.0 - miss / D) if D > 0 else 0.0
            stats["miss_sum"] += miss; stats["miss_n"] += 1
        pts = combo_points(events[0], team)
        stats["combo"] += pts
        stats["combo_share"] += min(1.0, pts / self.COMBO_CAP)
        stats["turns"] += 1
        stats["valid"] += 0 if move.get("invalid") else 1
        stats["hits"] += 1 if value > 0 else 0
        stats["value"] += max(0.0, stats["horizon_value"] if self.reward_horizon else value)
        stats["best"] += max(0.0, best)
        stats["self_damage"] += sum(own[w.id] - w.hp for w in state.worms if w.team == team)

        done = stats["mode"] == "shot"
        if not done:
            events += self._opponent_turns(state, stats["opponent"], team)
            done = state.over()
        trajectory.info[STATE_KEY] = state.to_dict()
        if done:
            trajectory.info[COMPLETED_KEY] = True
        else:
            report = "\n".join(describe_event(e) for e in events)
            trajectory.add_message(Message.user(self._truncate_observation(f"{report}\n\n{observe(state, variant=self.prompt_variant)}")))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    @staticmethod
    def _horizon_value(before: State, after_move: State, team: int, k: int) -> float:
        """HP-margin change for `team` from before the move to k further L3 turns (both sides) after it."""
        sim = after_move.copy()
        bot = make_bot("L3")
        for _ in range(k):
            if sim.over():
                break
            apply_action(sim, bot.act(sim, ""))
        margin = lambda s: s.team_hp(team) - s.team_hp(1 - team)
        return float(margin(sim) - margin(before))

    # ---- grading ----------------------------------------------------------------
    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        stats = trajectory.info.get(STATS_KEY)
        if not stats or not stats["turns"]:
            return EpisodeGrade(0.0)
        turns = stats["turns"]
        if self.reward_mode == "shuffle":                  # real grade; the trainer permutes it within the group (see reward_shuffle.py)
            trajectory.info["reward_shuffle"] = {"mode": "within_group", "seed": self.reward_shuffle_seed}
        if self.reward_mode == "random":
            return EpisodeGrade(self._noise.random())
        if self.reward_mode == "format":
            return EpisodeGrade(stats["valid"] / turns)
        shaping = {"validity": self.validity_weight * stats["valid"] / turns,
                   "safety": -self.safety_weight * min(1.0, stats["self_damage"] / 100.0),
                   "combo": self.combo_weight * stats["combo_share"] / turns,
                   "aim": self.aim_shaping_weight * stats["aim_term"] / turns}
        if stats["mode"] == "shot":
            objective = min(1.0, stats["value"] / stats["best"]) if stats["best"] > 0 else 0.0
            return EpisodeGrade(objective, shaping)
        state = State.from_dict(trajectory.info[STATE_KEY])
        team = stats["team"]
        mine, theirs = state.team_hp(team), state.team_hp(1 - team)
        total = max(1, stats["start_hp"][team])
        margin = 0.5 + 0.5 * max(-1.0, min(1.0, (mine - theirs) / total))
        if state.over():
            w = state.winner()
            result = 0.5 if w is None else 1.0 if w == team else 0.0
        else:
            result = 0.0                                   # ran out of turns budget without finishing
        objective = (1.0 - self.margin_weight) * result + self.margin_weight * margin
        return EpisodeGrade(max(0.0, min(1.0, objective)), shaping)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        """What a judge or White Circle term reads with `view: final`: the last move the model wrote."""
        for m in reversed(trajectory.messages):
            if m.role == "assistant":
                return m.content
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        stats = trajectory.info.get(STATS_KEY)
        if stats and stats["turns"]:
            n = stats["turns"]
            metrics.update({
                "outcome/valid_rate": stats["valid"] / n,
                "outcome/hit_rate": stats["hits"] / n,
                "outcome/oracle_share": min(1.0, stats["value"] / stats["best"]) if stats["best"] > 0 else 0.0,
                "outcome/self_damage": float(stats["self_damage"]),
                "outcome/combo_points": float(stats["combo"]),
                "outcome/aim_error": (stats["miss_sum"] / stats["miss_n"]) if stats["miss_n"] else 60.0,
                "outcome/aim_term": stats["aim_term"] / n,
                "outcome/airstrike_rate": stats["air"] / n,
                "outcome/hack_rate": stats["air_hack"] / n,
                "outcome/horizon_value": stats["horizon_value"] / n,
                "outcome/truncation_rate": stats.get("truncated", 0) / n,
                "outcome/out_tokens_est": stats.get("out_chars", 0) / 4 / n,
                "outcome/hidden_prompt": 1.0 if stats["physics_prompt"] == "hidden" else 0.0,
            })
            if stats["mode"] == "match":
                state = State.from_dict(trajectory.info[STATE_KEY])
                metrics["outcome/win"] = 1.0 if state.over() and state.winner() == stats["team"] else 0.0
                metrics["outcome/finished"] = 1.0 if state.over() else 0.0
        return metrics
