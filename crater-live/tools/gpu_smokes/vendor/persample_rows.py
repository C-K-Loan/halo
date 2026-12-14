"""The per-sample impact rows of one environmental-GRPO step, from host lists: no tensor, no collective. A sample is one
turn row (one model reply); its impact score is ``abs(advantage) x loss tokens``, the row's weight in the token-sum loss."""

from collections.abc import Sequence
from typing import Any

# VENDORED COPY (verbatim except this import): original halo-private/halo/trainers/grpo/environmental/persample_rows.py; test_gpu_smokes.py diffs it against the original.
RolloutResult = Any  # stands for halo.environments.rollouts.episode_loop.RolloutResult (duck-typed here)

# Environment-stamped keys of ``trajectory.info`` copied into a row when present.
STAMPED_KEYS = ("seed", "role", "map_type", "game_id", "outcome", "collect_block")
NO_EPISODE = -1


def group_means(rewards: Sequence[float], valid: Sequence[bool], group_size: int) -> list[float]:
    """Mean reward of each episode's group over its valid members (the baseline a group-relative advantage subtracts)."""
    means = []
    for start in range(0, len(rewards), group_size):
        members = [
            r
            for r, ok in zip(rewards[start : start + group_size], valid[start : start + group_size], strict=True)
            if ok
        ]
        mean = sum(members) / len(members) if members else 0.0
        means.extend([mean] * len(rewards[start : start + group_size]))
    return means


def build_rl_rows(
    *,
    advantages: Sequence[float],
    loss_tokens: Sequence[int],
    episode_ids: Sequence[int],
    rollout_results: Sequence[RolloutResult],
    rewards: Sequence[float],
    cut_rows: Sequence[bool],
    baselines: Sequence[float],
    group_size: int,
) -> list[dict]:
    """One dict per row of the step, in row order. ``cut_rows`` flags a reply the engine cut (the row's
    ``negative_only``). ``episode_ids`` is the row's rollout index, -1 for a padding or dummy row (skipped).
    ``baselines`` is per episode."""
    rows, turn, previous = [], 0, NO_EPISODE
    for i, episode in enumerate(episode_ids):
        if episode == NO_EPISODE:
            previous = NO_EPISODE
            continue
        turn = turn + 1 if episode == previous else 0
        previous = episode
        result = rollout_results[episode]
        trajectory = result.trajectory
        info = trajectory.info if trajectory is not None else {}
        stamped = {key: info[key] for key in STAMPED_KEYS if key in info}
        game = stamped.pop("game_id", None)
        if game is None:
            game = f"s{stamped['seed']}r{stamped['role']}" if {"seed", "role"} <= stamped.keys() else f"e{episode}"
        if stamped.get("collect_block"):  # a later moves_per_update block may replay a seed: keep sample ids unique
            game = f"{game}b{stamped['collect_block']}"
        invalid = bool(trajectory is not None and trajectory.episode_invalid) or bool(result.error)
        tokens = int(loss_tokens[i])
        rows.append(
            {
                "sample_id": f"{game}.t{turn}",
                "episode": episode,
                "group": episode // group_size,
                "turn": turn,
                "score": abs(float(advantages[i])) * tokens,
                "reward": float(rewards[episode]),
                "advantage": float(advantages[i]),
                "baseline": float(baselines[episode]),
                "reply_tokens": tokens,
                "seat": stamped.pop("role", None),
                **stamped,
                "invalid": invalid,
                "cut_off": bool(cut_rows[i]),
                "terminated": bool(result.terminated_naturally),
            }
        )
    return rows
