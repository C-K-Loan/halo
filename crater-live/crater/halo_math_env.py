"""Arm 3 of the efficiency study: single-turn verifiable-math RLVR environment (Countdown + arithmetic word problems).

Same compute budget and same Halo config as the Crater arm; only the environment differs. Reward is 1.0 for a correct
final answer (graded with the probe graders), 0.0 otherwise, plus a small format bonus for a parsable \\boxed answer.
Register next to crater:   register_environment("crater_math", lambda c: MathEnvironment(**c))
Context fields per row: grader ("countdown" | "numeric"), answer, meta (json, countdown numbers/target).
"""
from __future__ import annotations

import json
import sys
import os
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe"))
import graders  # noqa: E402

STATS = "math_stats"


class MathEnvironment(EnvironmentBase):
    SHAPING_COMPONENTS = ("format",)
    system_prompt = "Solve the problem. Think step by step, then give the final answer in \\boxed{}."

    def __init__(self, format_weight: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.format_weight = format_weight

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        return self._init_trajectory(ctx["problem"], context, system_prompt=self.system_prompt,
                                     extra_info={STATS: {"correct": 0.0, "boxed": 0.0}})

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = (trajectory.info.get(CONTEXT_KEY) or context or {})
        meta = ctx.get("meta") or {}
        meta = json.loads(meta) if isinstance(meta, str) else meta
        if ctx["grader"] == "countdown":
            ok = graders.grade_countdown(action, meta["numbers"], meta["target"])
        else:
            ok = graders.grade_numeric(action, ctx["answer"])
        trajectory.info[STATS] = {"correct": float(ok), "boxed": float(graders.last_boxed(action) is not None)}
        trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        s = trajectory.info.get(STATS) or {"correct": 0.0, "boxed": 0.0}
        return EpisodeGrade(s["correct"], {"format": self.format_weight * s["boxed"]})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = super().rollout_metrics(trajectory)
        s = trajectory.info.get(STATS) or {}
        m.update({"outcome/correct": s.get("correct", 0.0), "outcome/boxed": s.get("boxed", 0.0)})
        return m
