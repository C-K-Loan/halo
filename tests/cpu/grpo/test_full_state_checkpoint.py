#!/usr/bin/env python
"""``full_state_at_steps``: the parsing, the callback firing exactly at the listed steps, the files a stub save writes
(full at the listed step, weights-only elsewhere), and the unset default. The stub mimics the base Trainer order:
``on_step_end`` -> save (reads ``args.save_only_model``) -> ``on_save``. Runs without transformers installed."""

import sys
import types

import pytest

try:
    import transformers  # noqa: F401
except ImportError:  # CPU host without transformers: a bare TrainerCallback is all the module needs
    stub = types.ModuleType("transformers")
    stub.TrainerCallback = type("TrainerCallback", (), {})
    sys.modules["transformers"] = stub

from halo.callbacks.full_state_checkpoint import FullStateCheckpointCallback, parse_full_state_steps

WEIGHTS = {"model.safetensors", "trainer_state.json", "scheduler.pt"}
FULL = WEIGHTS | {"optimizer.pt", "rng_state.pth"}


def _run(tmp_path, steps, max_steps=30, save_steps=10, save_only_model=True):
    args = types.SimpleNamespace(save_only_model=save_only_model)
    control = types.SimpleNamespace(should_save=False)
    state = types.SimpleNamespace(global_step=0)
    cb = FullStateCheckpointCallback(steps) if steps is not None else None
    saved = {}
    for step in range(1, max_steps + 1):
        state.global_step = step
        control.should_save = step % save_steps == 0  # DefaultFlowCallback
        if cb:
            cb.on_step_end(args, state, control)
        if control.should_save:
            files = set(WEIGHTS)
            if not args.save_only_model:
                files |= {"optimizer.pt", "rng_state.pth"}
            d = tmp_path / f"checkpoint-{step}"
            d.mkdir()
            for f in files:
                (d / f).write_text("x")
            saved[step] = {p.name for p in d.iterdir()}
            if cb:
                cb.on_save(args, state, control)
    return saved, args


def test_parse():
    assert parse_full_state_steps(None) == () and parse_full_state_steps([]) == ()
    assert parse_full_state_steps([100, 200]) == (100, 200)
    for bad in ([0], [-1], [1.5], [True], "100", 100, [100, 100]):
        with pytest.raises(ValueError):
            parse_full_state_steps(bad)


def test_full_only_at_listed_step_and_model_only_elsewhere(tmp_path):
    saved, args = _run(tmp_path, [20])
    assert saved[10] == WEIGHTS and saved[30] == WEIGHTS
    assert saved[20] == FULL  # same folder: weights + optimizer/scheduler/rng
    assert args.save_only_model is True  # restored after the save


def test_step_off_the_save_grid_still_saves(tmp_path):
    saved, args = _run(tmp_path, [15])
    assert set(saved) == {10, 15, 20, 30} and saved[15] == FULL and saved[20] == WEIGHTS
    assert args.save_only_model is True


def test_unset_is_identical_to_no_callback(tmp_path):
    a, _ = _run(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, None)
    b, _ = _run(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, [])
    assert a == b and all(v == WEIGHTS for v in a.values())


def test_save_only_model_false_is_left_alone(tmp_path):
    saved, args = _run(tmp_path, [20], save_only_model=False)
    assert all(v == FULL for v in saved.values()) and args.save_only_model is False
