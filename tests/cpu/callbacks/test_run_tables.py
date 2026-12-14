#!/usr/bin/env python
"""The run tables: atomic per-update shards, a write failure that never stops training, the per-update row with the
grad-norm pair and the update-size probe, and the size of a row."""

import json
import os
import types

import pytest
import torch

from halo.callbacks import run_tables
from halo.callbacks.run_tables import RunTables, RunTablesCallback, merge_persample


def _rows(n, update=1):
    return [
        {
            "sample_id": f"g{i}.t0",
            "score": 1.5 * i,
            "reward": 1.0,
            "advantage": 0.5,
            "reply_tokens": 900 + i,
            "seat": i % 2,
            "seed": 3000 + i,
            "map_type": "hills",
            "invalid": False,
            "cut_off": False,
        }
        for i in range(n)
    ]


def test_a_shard_is_written_whole_and_a_redo_replaces_it(tmp_path):
    tables = RunTables(str(tmp_path), "rl", run_id="r1")
    assert tables.write_persample(3, _rows(4))
    assert tables.write_persample(3, _rows(2))  # a resumed update is redone
    lines = (tmp_path / "persample" / "upd-000003.jsonl").read_text().splitlines()
    assert [json.loads(line)["sample_id"] for line in lines] == ["g0.t0", "g1.t0"]
    assert json.loads(lines[0])["run_id"] == "r1" and json.loads(lines[0])["update"] == 3


def test_a_crash_mid_write_leaves_the_last_complete_shard(tmp_path, monkeypatch):
    tables = RunTables(str(tmp_path), "rl")
    tables.write_persample(1, _rows(3))
    real_replace = os.replace

    def dying_replace(src, dst):
        raise OSError("disk gone before the rename")

    monkeypatch.setattr(run_tables.os, "replace", dying_replace)
    assert tables.write_persample(1, _rows(9)) is False  # swallowed, not raised
    monkeypatch.setattr(run_tables.os, "replace", real_replace)
    kept = (tmp_path / "persample" / "upd-000001.jsonl").read_text().splitlines()
    assert len(kept) == 3  # the old shard is whole, never half of the new one
    assert tables.failures.count == 1


def test_a_failing_serialisation_is_logged_and_training_goes_on(tmp_path, caplog):
    tables = RunTables(str(tmp_path), "rl")
    assert tables.write_persample(1, [{"sample_id": "x", "score": float("nan")}]) is False  # allow_nan=False raises
    assert tables.write_persample(2, _rows(2)) is True
    assert "per-sample log of update 1 failed" in caplog.text
    assert not [n for n in os.listdir(tmp_path / "persample") if n.endswith(".tmp")]


def test_update_rows_overwrite_by_update_and_survive_a_resume(tmp_path):
    first = RunTables(str(tmp_path), "sft", run_id="r")
    first.write_update_row(1, {"grad_norm_pre_clip": 2.0})
    first.write_update_row(2, {"grad_norm_pre_clip": 3.0})
    resumed = RunTables(str(tmp_path), "sft", run_id="r")
    resumed.write_update_row(2, {"grad_norm_pre_clip": 9.0})
    rows = [json.loads(line) for line in (tmp_path / "updates.jsonl").read_text().splitlines()]
    assert [(r["update"], r["grad_norm_pre_clip"]) for r in rows] == [(1, 2.0), (2, 9.0)]


def test_merge_joins_the_shards_in_update_order(tmp_path):
    tables = RunTables(str(tmp_path), "rl")
    for update in (2, 1, 10):
        tables.write_persample(update, _rows(2))
    path = merge_persample(str(tmp_path), compress=False)
    with open(path) as handle:
        assert [json.loads(line)["update"] for line in handle] == [1, 1, 2, 2, 10, 10]
    packed = merge_persample(str(tmp_path))
    assert packed.endswith((".zst", ".gz")) and os.path.getsize(packed) < os.path.getsize(path)


def test_a_row_is_small(tmp_path):
    tables = RunTables(str(tmp_path), "rl", run_id="crater15-sp-t1")
    tables.write_persample(1, _rows(128))
    size = os.path.getsize(tmp_path / "persample" / "upd-000001.jsonl") / 128
    assert 100 < size < 330  # bytes per row: numbers and ids only, no reply text
    assert '"reply"' not in (tmp_path / "persample" / "upd-000001.jsonl").read_text()


def test_the_callback_records_the_clip_pair_the_probe_and_the_metrics(tmp_path):
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tables = RunTables(str(tmp_path), "sft", run_id="r")
    callback = RunTablesCallback(tables, probe_elements=1000)
    args, state, control = types.SimpleNamespace(max_grad_norm=1.0), types.SimpleNamespace(global_step=1), None
    model(torch.ones(2, 4)).sum().backward()
    callback.on_pre_optimizer_step(args, state, control, model=model)
    optimizer.step()
    callback.on_optimizer_step(args, state, control)
    callback.on_log(args, state, control, logs={"loss": 0.7, "grad_norm": 3.5, "learning_rate": 0.1, "note": "x"})
    row = json.loads((tmp_path / "updates.jsonl").read_text())
    assert row["grad_norm_pre_clip"] == 3.5 and row["grad_norm_post_clip"] == 1.0 and row["lr"] == 0.1
    expected = (0.1 * torch.cat([p.grad.flatten() for p in model.parameters()])).norm().item()
    assert row["update_norm_probe"] == pytest.approx(expected, rel=1e-5)
    assert row["metrics"] == {"loss": 0.7, "grad_norm": 3.5, "learning_rate": 0.1}


def test_a_broken_probe_does_not_stop_the_step(tmp_path):
    callback = RunTablesCallback(RunTables(str(tmp_path), "sft"))
    callback.on_pre_optimizer_step(None, None, None, model=object())  # no named_parameters
    callback.on_optimizer_step(None, None, None)
    assert callback.tables.failures.count >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
