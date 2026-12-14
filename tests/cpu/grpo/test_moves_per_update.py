#!/usr/bin/env python
"""``moves_per_update`` (SPIRAL's unit): collect whole games until >= N moves, cut to exactly N by a seeded random pick
over the per-reply rows after the advantages, one whole-batch group, logs. Fake episodes, no model."""

import json
import types

import pytest
import torch

from halo.callbacks.run_tables import RunTables
from halo.trainers.grpo.environmental.moves_per_update import (
    BLOCK_KEY,
    SLOT_KEY,
    MoveCapReached,
    collect_until_moves,
    count_moves,
    cut_rows,
    cut_seed,
)
from halo.trainers.grpo.environmental.persample_rows import build_rl_rows
from halo.trainers.grpo.objective.advantages import group_relative_advantages


def _episode(moves, reward=0.0, valid=True, seed=1, role=0):
    messages = [types.SimpleNamespace(role="assistant", token_ids=[1, 2]) for _ in range(moves)]
    messages.append(types.SimpleNamespace(role="user", token_ids=None))
    trajectory = types.SimpleNamespace(
        messages=messages, info={"seed": seed, "role": role}, episode_invalid=not valid, truncated=False
    )
    return types.SimpleNamespace(
        trajectory=trajectory,
        error=None,
        counts_toward_baseline=valid,
        terminated_naturally=True,
        total_reward=reward,
    )


def _collector(lengths, log=None):
    """A fake rollout call: each block's episodes take the next ``block`` lengths (cycled)."""
    state = {"i": 0}

    def collect(prompts, contexts):
        if log is not None:
            log.append(contexts)
        out = []
        for _ in prompts:
            out.append(_episode(lengths[state["i"] % len(lengths)], seed=len(out)))  # blocks replay the same seeds
            state["i"] += 1
        return out

    return collect


def _run(lengths, block=16, target=128, cap=256, log=None):
    return collect_until_moves(_collector(lengths, log), ["p"] * block, [None] * block, target, cap)


def test_late_games_reach_target_in_one_block_and_cut_to_exactly_128():
    results, moves = _run([8])  # 16 episodes x 8 moves = 128
    assert len(results) == 16 and moves == 128
    results, moves = _run([7])  # 112 < 128: a second block
    assert len(results) == 32 and moves == 224
    kept, stats = cut_rows([[object()] * count_moves(r) for r in results], lambda r: True, 128, "s")
    assert sum(map(len, kept)) == stats.kept == 128 and stats.dropped == 96 and stats.moves == 224


def test_early_short_games_need_many_episodes():
    log = []
    results, moves = _run([1, 1], block=16, log=log)  # 1-move episodes: 16 per block
    assert len(results) == 128 and moves == 128 and len(log) == 8
    results, moves = _run([2], block=16)  # 2 moves each: 4 blocks
    assert len(results) == 64 and moves == 128
    # the episode slot is unique across blocks and the block is stamped on context and trajectory
    slots = [c[SLOT_KEY] for ctxs in log for c in ctxs]
    assert slots == list(range(128)) and {c[BLOCK_KEY] for c in log[3]} == {3}
    assert results[40].trajectory.info[BLOCK_KEY] == 2


def test_safety_cap_raises_with_a_clear_message():
    with pytest.raises(MoveCapReached, match="max_episodes_per_update=32"):
        _run([1], block=16, cap=32)
    # exactly enough episodes under the cap still works
    assert _run([4], block=16, cap=32)[1] == 128


def test_invalid_and_rowless_episodes_are_no_moves():
    assert count_moves(_episode(5, valid=False)) == 0
    assert count_moves(types.SimpleNamespace(trajectory=None, counts_toward_baseline=True)) == 0


def test_cut_is_seeded_reproducible_ordered_and_uniform_over_trajectories():
    rows = [[(t, j) for j in range(7)] for t in range(32)]
    a, sa = cut_rows(rows, lambda r: True, 128, cut_seed(7, 10))
    b, _ = cut_rows(rows, lambda r: True, 128, cut_seed(7, 10))
    c, _ = cut_rows(rows, lambda r: True, 128, cut_seed(7, 11))
    d, _ = cut_rows(rows, lambda r: True, 128, cut_seed(8, 10))
    assert a == b and a != c and a != d and sum(map(len, a)) == 128 and sa.dropped == 96
    assert all(x == sorted(x) for x in a)  # original order inside a trajectory
    assert any(len(x) == 0 for x in a) or max(map(len, a)) < 7  # a pick across games, not the first games whole


def test_cut_drops_rows_that_are_no_move_and_keeps_all_below_target():
    rows = [[("a", True), ("pad", False)], [("b", True)]]
    kept, stats = cut_rows(rows, lambda r: r[1], 128, "s")
    assert kept == [[("a", True)], [("b", True)]] and stats.dropped == 0 and stats.kept == 2


def _expand(adv, kept):
    return torch.repeat_interleave(adv, torch.tensor([len(k) for k in kept]))


def test_advantages_are_per_whole_game_and_survive_the_cut():
    rewards = torch.tensor([1.0, -1.0, 1.0, -1.0, 0.5, 0.5])
    adv = group_relative_advantages(rewards, len(rewards), "none", valid_mask=torch.ones(6, dtype=torch.bool))
    moves = [[("m", i, j) for j in range(8)] for i in range(6)]
    kept, _ = cut_rows(moves, lambda r: True, 10, "x")
    rows_adv = _expand(adv, kept)
    assert len(rows_adv) == 10
    for i, k in enumerate(kept):  # each kept row carries the advantage of the full-game batch, not of the kept subset
        assert all(torch.isclose(rows_adv[sum(map(len, kept[:i])) : sum(map(len, kept[: i + 1]))], adv[i]))
    assert torch.allclose(adv, rewards - rewards.mean())


@pytest.mark.parametrize("n", [16, 24, 40])
def test_whole_batch_group_decided_only_has_zero_mean_and_raw_rewards(n):
    rewards = torch.tensor([1.0, -1.0] * (n // 2))  # both seats of each decided game, zero-sum
    valid = torch.ones(n, dtype=torch.bool)
    adv = group_relative_advantages(rewards, n, "none", valid_mask=valid)  # variable episode count: group = n
    assert adv.shape == (n,) and float(rewards.mean()) == 0.0 and torch.equal(adv, rewards)
    assert not torch.allclose(group_relative_advantages(rewards, n, "group", valid_mask=valid), rewards)  # scaling is real


def test_invalid_answer_stays_clearly_worse_than_a_loss():
    rewards = torch.tensor([-1.5, 0.5] + [1.0, -1.0] * 7)  # one invalid pair among seven decided games
    adv = group_relative_advantages(rewards, 16, "none", valid_mask=torch.ones(16, dtype=torch.bool))
    mean = float(rewards.mean())
    assert mean == pytest.approx(-1 / 16)
    assert adv[0] == pytest.approx(-1.5 - mean) and adv[0] < adv[3] < adv[2]  # offender < plain loss < win
    assert adv[0] < -1.0


def test_persample_rows_exclude_dropped_rows_and_ids_stay_unique_across_blocks():
    results, _ = _run([3], block=4, target=24)  # 2 blocks of the same seeds
    kept, _ = cut_rows([[("row", t, j) for j in range(3)] for t in range(8)], lambda r: True, 10, "z")
    episode_ids = [t for t, rows in enumerate(kept) for _ in rows]
    rows = build_rl_rows(
        advantages=[0.0] * len(episode_ids),
        loss_tokens=[5] * len(episode_ids),
        episode_ids=episode_ids,
        rollout_results=results,
        rewards=[0.0] * 8,
        cut_rows=[False] * len(episode_ids),
        baselines=[0.0] * 8,
        group_size=8,
    )
    assert len(rows) == 10 == sum(map(len, kept))  # a dropped row is not a persample row
    assert len({r["sample_id"] for r in rows}) == 10 and {r["group"] for r in rows} == {0}
    assert any("b1." in r["sample_id"] for r in rows)


def test_update_row_carries_the_move_counts_and_group_mean(tmp_path):
    tables = RunTables(str(tmp_path), "rl", run_id="t")
    tables.note_update(5, {"moves_collected": 140, "moves_dropped_by_cut": 12})
    tables.note_update(5, {"group_mean_reward": 0.0, "moves_episodes_collected": 18})
    tables.write_update_row(5, {"lr": 1e-6})  # logged at the step the batch was built for
    row = json.loads((tmp_path / "updates.jsonl").read_text().splitlines()[0])
    assert row["moves_collected"] == 140 and row["moves_dropped_by_cut"] == 12 and row["group_mean_reward"] == 0.0
    assert row["moves_episodes_collected"] == 18 and row["lr"] == 1e-6
    tables.write_update_row(6, {"lr": 1e-6})
    assert "moves_collected" not in json.loads((tmp_path / "updates.jsonl").read_text().splitlines()[1])
