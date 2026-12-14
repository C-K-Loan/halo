"""``moves_per_update``: SPIRAL's self-play unit. Whole games are collected until at least N moves (one move = one
assistant reply of a valid episode) exist, then a seeded random pick keeps exactly N of them. Host lists only: no tensor,
no collective. Advantages are group-relative over the WHOLE collected games, so the cut (applied to the turn rows
afterwards) never changes one."""

import dataclasses
import random
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

# VENDORED COPY (verbatim except this import): original halo-private/halo/trainers/grpo/environmental/moves_per_update.py; test_gpu_smokes.py diffs it against the original.
RolloutResult = Any  # stands for halo.environments.rollouts.episode_loop.RolloutResult (duck-typed here)

T = TypeVar("T")
BLOCK_KEY = "collect_block"  # context key and trajectory.info key: the collection block an episode came from
SLOT_KEY = "episode_slot"  # context key: the episode's index in the update (0..episodes-1), unique across blocks
DEFAULT_CAP_BLOCKS = 16


class MoveCapReached(RuntimeError):
    """The episode cap was hit before the target number of moves existed."""


@dataclasses.dataclass(frozen=True)
class MoveStats:
    episodes: int
    blocks: int
    moves: int  # collected, valid episodes only
    kept: int
    dropped: int

    def as_log(self) -> dict[str, int]:
        return {
            "moves_episodes_collected": self.episodes,
            "moves_blocks": self.blocks,
            "moves_collected": self.moves,
            "moves_kept": self.kept,
            "moves_dropped_by_cut": self.dropped,
        }


def count_moves(result: RolloutResult) -> int:
    """Replies that become a training row: assistant turns with sampled ids, in an episode that counts toward the
    baseline (an errored or env-invalid episode trains nothing)."""
    traj = result.trajectory
    if traj is None or not result.counts_toward_baseline:
        return 0
    return sum(m.role == "assistant" and bool(m.token_ids) for m in traj.messages)


def collect_until_moves(
    collect: Callable[[list[str], list[dict | None]], list[RolloutResult]],
    prompts: list[str],
    contexts: list[dict | None],
    target: int,
    max_episodes: int,
) -> tuple[list[RolloutResult], int]:
    """Calls ``collect`` on blocks of ``len(prompts)`` episodes (the config's per-update batch, a whole number of games)
    until the valid moves reach ``target``. Every episode's context carries ``episode_slot`` (its index in the update)
    and ``collect_block``, which the environment can seed its map from. Returns the results in block order and the move
    count; raises :class:`MoveCapReached` when another block would pass ``max_episodes``."""
    block = len(prompts)
    if block < 1:
        raise ValueError("collect_until_moves needs a non-empty block of prompts")
    results: list[RolloutResult] = []
    moves = blocks = 0
    while moves < target:
        if len(results) + block > max_episodes:
            raise MoveCapReached(
                f"moves_per_update={target}: {len(results)} episodes gave {moves} moves and another block of {block} "
                f"would pass max_episodes_per_update={max_episodes}. Raise the cap, or check that games reach the model "
                f"(every game invalid on its first answer gives only 2 moves)."
            )
        stamped = []
        for i, ctx in enumerate(contexts):
            stamped.append({**(ctx or {}), BLOCK_KEY: blocks, SLOT_KEY: len(results) + i})
        got = collect(list(prompts), stamped)
        if len(got) != block:
            raise ValueError(f"collect returned {len(got)} results for a block of {block} prompts")
        for r in got:
            if r.trajectory is not None:
                r.trajectory.info[BLOCK_KEY] = blocks
        results.extend(got)
        moves += sum(count_moves(r) for r in got)
        blocks += 1
    return results, moves


def cut_seed(run_seed: int, step: int) -> str:
    return f"moves-cut-{int(run_seed)}-{int(step)}"


def cut_rows(
    per_trajectory: Sequence[Sequence[T]], is_move: Callable[[T], bool], target: int, seed: Any
) -> tuple[list[list[T]], MoveStats]:
    """Keeps exactly ``target`` of the rows ``is_move`` accepts (a seeded uniform pick over all of them, across
    trajectories), in their original order; rows that are no move (an inert masked fallback row) go too. With fewer than
    ``target`` moves everything that is a move stays. A trajectory may end with no rows."""
    flat = [(t, j) for t, rows in enumerate(per_trajectory) for j, row in enumerate(rows) if is_move(row)]
    chosen = set(flat) if len(flat) <= target else set(random.Random(seed).sample(flat, target))
    kept = [[row for j, row in enumerate(rows) if (t, j) in chosen] for t, rows in enumerate(per_trajectory)]
    stats = MoveStats(0, 0, len(flat), len(chosen), len(flat) - len(chosen))
    return kept, stats
