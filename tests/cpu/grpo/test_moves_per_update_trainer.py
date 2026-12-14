#!/usr/bin/env python
"""``moves_per_update`` on the trainer's real methods (fake ``self``): the cut inside ``_rows_for_step``, flag off =
untouched, the construction refusals, and the config fields."""

import types
from collections import defaultdict

import pytest
import torch

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.grpo.environmental.step_batch import StepBatchMixin
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow


def _row():
    return TurnRow(torch.tensor([1, 2]), torch.tensor([3, 4]), torch.ones(2, dtype=torch.long), None, None)


def _result(valid=True):
    return types.SimpleNamespace(counts_toward_baseline=valid)


def _fake(target, per_traj, valid=None):
    me = types.SimpleNamespace(
        _moves_target=target,
        _moves_collect_stats={"blocks": 2},
        _run_tables=None,
        _metrics={"train": defaultdict(list)},
        model=types.SimpleNamespace(training=True),
        args=types.SimpleNamespace(seed=3),
        state=types.SimpleNamespace(global_step=6),
        async_config=types.SimpleNamespace(score_centering_top_k=None),
        _tokenize_step_rows=lambda results: per_traj,
        _masked_trajectory_tensors=lambda: (torch.tensor([0]), torch.tensor([0]), torch.zeros(1, dtype=torch.long)),
    )
    for name in ("_rows_for_step", "_cut_to_moves", "_record_rows_without_candidates"):
        setattr(me, name, types.MethodType(getattr(StepBatchMixin, name), me))
    return me


def test_flag_off_rows_are_untouched():
    per = [[_row(), _row()], [_row()]]
    me = _fake(None, per)
    rows, turns = me._rows_for_step([_result(), _result()], 1, torch.device("cpu"))
    assert turns == [2, 1, 1] and len(rows) == 4 and not me._metrics["train"]


def test_flag_on_cuts_to_exactly_target_and_logs():
    per = [[_row() for _ in range(5)] for _ in range(6)]
    me = _fake(12, per)
    rows, turns = me._rows_for_step([_result() for _ in per], 0, torch.device("cpu"))
    assert len(rows) == 12 == sum(turns) and len(turns) == 6
    m = me._metrics["train"]
    assert m["moves/moves_collected"] == [30.0] and m["moves/moves_kept"] == [12.0]
    assert m["moves/moves_dropped_by_cut"] == [18.0] and m["moves/moves_episodes_collected"] == [6.0]
    assert m["moves/moves_blocks"] == [2.0]


def test_invalid_episode_rows_are_not_moves():
    per = [[_row()] * 4, [_row()] * 4]
    me = _fake(8, per)
    rows, turns = me._rows_for_step([_result(), _result(valid=False)], 0, torch.device("cpu"))
    assert turns == [4, 0] and len(rows) == 4


def _construct(**over):
    cfg = dict(moves_per_update=128, train_on_sampled_tokens=True)
    scale = over.pop("scale_rewards", "none")
    procs, prefetch = over.pop("procs", 1), over.pop("prefetch", False)
    cfg.update(over)
    me = types.SimpleNamespace(
        async_config=types.SimpleNamespace(max_episodes_per_update=None, **cfg),
        args=types.SimpleNamespace(scale_rewards=scale, per_device_train_batch_size=1, steps_per_generation=16),
        accelerator=types.SimpleNamespace(num_processes=procs),
        _prefetch_enabled=prefetch,
        _moves_target=None,
    )
    me._configure_moves_per_update = types.MethodType(
        DistributedAsyncEnvironmentalGRPOTrainer._configure_moves_per_update, me
    )
    return me


def test_construction_accepts_the_selfplay_setup_and_sets_the_cap():
    me = _construct()
    me._configure_moves_per_update()
    assert me._moves_target == 128 and me._moves_max_episodes == 256 and me._block_episodes == 16


@pytest.mark.parametrize(
    "over, match",
    [
        ({"scale_rewards": "group"}, "scale_rewards: none"),
        ({"scale_rewards": "batch"}, "scale_rewards: none"),
        ({"prefetch": True}, "enable_prefetch"),
        ({"procs": 2}, "one training rank"),
        ({"train_on_sampled_tokens": False}, "train_on_sampled_tokens"),
    ],
)
def test_construction_refuses_what_breaks_the_variable_batch(over, match):
    with pytest.raises(ValueError, match=match):
        _construct(**over)._configure_moves_per_update()


def test_flag_unset_is_a_no_op():
    me = _construct(moves_per_update=None, scale_rewards="group", prefetch=True)
    me._configure_moves_per_update()
    assert me._moves_target is None


def test_config_fields_default_off_and_validate():
    assert AsyncRolloutConfig().moves_per_update is None
    assert AsyncRolloutConfig(moves_per_update=128, max_episodes_per_update=64).moves_per_update == 128
    with pytest.raises(ValueError):
        AsyncRolloutConfig(moves_per_update=0)
    with pytest.raises(ValueError, match="moves_per_update"):
        AsyncRolloutConfig(max_episodes_per_update=64)
