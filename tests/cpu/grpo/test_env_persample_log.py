#!/usr/bin/env python
"""Per-sample impact rows of an environmental-GRPO step: the row builder, the real ``_log_persample_rows`` on a fake
trainer (off by default, ids and numbers only, a logging failure never raises)."""

import json
import types

import pytest
import torch

from halo.callbacks.run_tables import RunTables
from halo.trainers.grpo.environmental.persample_rows import build_rl_rows, group_means
from halo.trainers.grpo.environmental.step_batch import TrajectoryRowMap
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer


def _rollout(seed, role, reward, invalid=False):
    info = {"seed": seed, "role": role, "map_type": "hills", "outcome": 1.0}
    trajectory = types.SimpleNamespace(info=info, truncated=False, episode_invalid=invalid)
    return types.SimpleNamespace(trajectory=trajectory, error=None, terminated_naturally=True, total_reward=reward)


def _scenario():
    """Two episodes of one group: A has two reply rows, B one, plus a dummy row."""
    results = [_rollout(3005, 0, 1.0), _rollout(3005, 1, -1.0)]
    return results, TrajectoryRowMap(results, [2, 1], 1, True)


def test_rows_carry_score_baseline_seat_and_ids_only():
    results, _ = _scenario()
    rows = build_rl_rows(
        advantages=[0.5, 0.5, -1.0, 0.0],
        loss_tokens=[100, 40, 200, 7],
        episode_ids=[0, 0, 1, -1],
        rollout_results=results,
        rewards=[1.0, -1.0],
        cut_rows=[False, True, False, False],
        baselines=[0.0, 0.0],
        group_size=2,
    )
    assert [r["sample_id"] for r in rows] == ["s3005r0.t0", "s3005r0.t1", "s3005r1.t0"]
    assert rows[0]["score"] == pytest.approx(50.0) and rows[2]["score"] == pytest.approx(200.0)
    assert rows[1]["cut_off"] is True and rows[1]["seat"] == 0 and rows[2]["reward"] == -1.0
    assert rows[0]["group"] == 0 and rows[0]["map_type"] == "hills" and rows[0]["outcome"] == 1.0
    assert not any(isinstance(v, str) and len(v) > 40 for r in rows for v in r.values())


def test_group_means_over_valid_members():
    assert group_means([1.0, 0.0, 5.0, 3.0], [True, True, False, True], 2) == [0.5, 0.5, 3.0, 3.0]


def _fake_trainer(tables):
    me = types.SimpleNamespace(_run_tables=tables, state=types.SimpleNamespace(global_step=4))
    me._log_persample_rows = types.MethodType(DistributedAsyncEnvironmentalGRPOTrainer._log_persample_rows, me)
    return me


def _call(me, mode="train"):
    results, rows = _scenario()
    step = types.SimpleNamespace(negative_only=torch.tensor([False, True, False, False]))
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    advantages = torch.tensor([0.5, 0.5, -1.0, 0.0])
    me._log_persample_rows(
        rows,
        step,
        torch.tensor([1.0, -1.0, 0.0]),
        torch.tensor([1, 1, -1], dtype=torch.int8),
        mask,
        mask,
        advantages,
        2,
        mode,
    )


def test_the_step_writes_one_shard_with_every_row(tmp_path):
    me = _fake_trainer(RunTables(str(tmp_path), "rl", run_id="t1"))
    _call(me)
    rows = [json.loads(line) for line in (tmp_path / "persample" / "upd-000005.jsonl").read_text().splitlines()]
    assert [r["reply_tokens"] for r in rows] == [3, 2, 4]
    assert [r["score"] for r in rows] == pytest.approx([1.5, 1.0, 4.0])
    assert rows[0]["baseline"] == pytest.approx(0.0) and rows[0]["run_id"] == "t1" and rows[1]["cut_off"]


def test_off_by_default_and_never_in_eval(tmp_path):
    _call(_fake_trainer(None))
    me = _fake_trainer(RunTables(str(tmp_path), "rl"))
    _call(me, mode="eval")
    assert not (tmp_path / "persample").exists()


def test_a_logging_failure_does_not_reach_the_step(tmp_path, caplog):
    tables = RunTables(str(tmp_path), "rl")

    def boom(update, rows):
        raise RuntimeError("injected")

    tables.write_persample = boom
    _call(_fake_trainer(tables))  # must not raise
    assert tables.failures.count == 1 and "per-sample impact rows failed" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
