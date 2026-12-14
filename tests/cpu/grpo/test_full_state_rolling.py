#!/usr/bin/env python
"""``full_state_every``: rolling full state. Retention (only the newest rolling state keeps its optimizer files, older
ones become weights-only checkpoints), ``full_state_at_steps`` states kept for good, a crash between the write and the
delete, a failed verification keeping the old state, and the resume pick (newest verified). The stub mimics the base
Trainer order on_step_end -> save -> on_save. Runs with pytest or as ``python3 test_full_state_rolling.py`` (no
transformers, no torch)."""

import json
import os
import sys
import tempfile
import types
from pathlib import Path

try:
    import pytest
except ImportError:  # plain-python runner below
    pytest = None
try:
    import transformers  # noqa: F401
except ImportError:
    stub = types.ModuleType("transformers")
    stub.TrainerCallback = type("TrainerCallback", (), {})
    sys.modules["transformers"] = stub

try:
    from halo.callbacks import full_state_checkpoint as fsc
except ImportError:  # no torch on this host (halo/__init__ imports it): the module needs only the stdlib, load it by path
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "full_state_checkpoint", Path(__file__).resolve().parents[3] / "halo/callbacks/full_state_checkpoint.py"
    )
    fsc = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(fsc)
DELETING, FAILED, MANIFEST = fsc.DELETING, fsc.FAILED, fsc.MANIFEST
FullStateCheckpointCallback = fsc.FullStateCheckpointCallback
latest_verified_full_state, list_full_states = fsc.latest_verified_full_state, fsc.list_full_states
parse_full_state_every, verify_full_state = fsc.parse_full_state_every, fsc.verify_full_state

WEIGHTS = {"model.safetensors", "trainer_state.json", "scheduler.pt"}
HEAVY = {"optimizer.pt", "rng_state.pth"}


def _save(out, step, args, break_optimizer=False, corrupt_step=False):
    d = Path(out) / f"checkpoint-{step}"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"w" * 64)
    (d / "scheduler.pt").write_text("s")
    (d / "trainer_state.json").write_text(json.dumps({"global_step": step + 1 if corrupt_step else step}))
    if not args.save_only_model and not break_optimizer:
        (d / "optimizer.pt").write_bytes(b"o" * 256)
        (d / "rng_state.pth").write_bytes(b"r" * 8)
    return d


def _run(out, steps=None, every=None, max_steps=60, save_steps=10, bad=(), crash_on_prune_at=None, start=1):
    args = types.SimpleNamespace(save_only_model=True, output_dir=str(out))
    control = types.SimpleNamespace(should_save=False)
    state = types.SimpleNamespace(global_step=0, is_world_process_zero=True)
    cb = FullStateCheckpointCallback(steps or [], every=every)
    cb.on_train_begin(args, state, control)
    for step in range(start, max_steps + 1):
        state.global_step = step
        control.should_save = step % save_steps == 0
        cb.on_step_end(args, state, control)
        if control.should_save:
            _save(out, step, args, break_optimizer=step in bad)
            if step == crash_on_prune_at:
                real = fsc.demote_full_state
                fsc.demote_full_state = lambda p: (_ for _ in ()).throw(KeyboardInterrupt("crash"))
                try:
                    cb.on_save(args, state, control)
                except KeyboardInterrupt:
                    return cb, args
                finally:
                    fsc.demote_full_state = real
            cb.on_save(args, state, control)
    return cb, args


def _files(out, step):
    return {p.name for p in (Path(out) / f"checkpoint-{step}").iterdir()}


def _tmp(fn):
    def wrapper():
        with tempfile.TemporaryDirectory() as t:
            fn(Path(t))

    wrapper.__name__ = fn.__name__
    return wrapper


def _case(fn):
    return fn if pytest else _tmp(fn)


def test_parse_every():
    assert parse_full_state_every(None) is None and parse_full_state_every(20) == 20
    for bad in (0, -1, 1.5, True, "20", [20]):
        try:
            parse_full_state_every(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


@_case
def test_rolling_retention_only_newest_keeps_optimizer(tmp_path):
    cb, args = _run(tmp_path, every=20)
    assert not cb.failures and args.save_only_model is True
    assert _files(tmp_path, 20) == WEIGHTS and _files(tmp_path, 40) == WEIGHTS  # demoted: weights stay
    assert _files(tmp_path, 60) == WEIGHTS | HEAVY | {MANIFEST}
    for odd in (10, 30, 50):
        assert _files(tmp_path, odd) == WEIGHTS  # never full
    assert [s for s, _, _ in list_full_states(tmp_path)] == [60]
    assert latest_verified_full_state(tmp_path) == str(tmp_path / "checkpoint-60")


@_case
def test_keep_at_100_is_never_demoted(tmp_path):
    _run(tmp_path, steps=[30], every=20, max_steps=80)
    assert _files(tmp_path, 30) == WEIGHTS | HEAVY | {MANIFEST}  # kept: off the every-grid, listed in full_state_at_steps
    assert _files(tmp_path, 20) == WEIGHTS and _files(tmp_path, 40) == WEIGHTS and _files(tmp_path, 60) == WEIGHTS
    assert _files(tmp_path, 80) == WEIGHTS | HEAVY | {MANIFEST}
    assert [(s, k) for s, _, k in list_full_states(tmp_path)] == [(30, "keep"), (80, "rolling")]


@_case
def test_keep_step_on_the_every_grid(tmp_path):
    _run(tmp_path, steps=[40], every=20, max_steps=60)
    assert [(s, k) for s, _, k in list_full_states(tmp_path)] == [(40, "keep"), (60, "rolling")]
    assert _files(tmp_path, 20) == WEIGHTS


@_case
def test_crash_between_write_and_delete(tmp_path):
    _run(tmp_path, every=20, max_steps=40, crash_on_prune_at=40)
    assert [s for s, _, _ in list_full_states(tmp_path)] == [20, 40]  # both verified, nothing lost
    assert latest_verified_full_state(tmp_path) == str(tmp_path / "checkpoint-40")
    # the restarted run (resume from 40) prunes the stale state at its next full save
    _run(tmp_path, every=20, start=41, max_steps=60)
    assert [s for s, _, _ in list_full_states(tmp_path)] == [60] and _files(tmp_path, 20) == WEIGHTS


@_case
def test_crash_half_way_through_a_demotion_is_finished_at_start(tmp_path):
    _run(tmp_path, every=20, max_steps=20)
    d = tmp_path / "checkpoint-20"
    os.replace(d / MANIFEST, d / DELETING)  # killed after the manifest rename, before the unlinks
    assert list_full_states(tmp_path) == []
    args = types.SimpleNamespace(save_only_model=True, output_dir=str(tmp_path))
    FullStateCheckpointCallback([], every=20).on_train_begin(args, None, None)
    assert _files(tmp_path, 20) == WEIGHTS


@_case
def test_verify_failure_keeps_the_old_state(tmp_path):
    cb, _ = _run(tmp_path, every=20, max_steps=40, bad={40})  # step 40's save wrote no optimizer file
    assert [s for s, _ in cb.failures] == [40] and "optimizer" in cb.failures[0][1]
    assert _files(tmp_path, 20) == WEIGHTS | HEAVY | {MANIFEST}  # the old one is untouched
    assert MANIFEST not in _files(tmp_path, 40) and FAILED in _files(tmp_path, 40)
    assert latest_verified_full_state(tmp_path) == str(tmp_path / "checkpoint-20")


@_case
def test_trainer_state_step_mismatch_fails(tmp_path):
    args = types.SimpleNamespace(save_only_model=False, output_dir=str(tmp_path))
    d = _save(tmp_path, 20, args, corrupt_step=True)
    ok, why = fsc.commit_full_state(str(d), 20, "rolling")
    assert not ok and "global_step" in why and not (d / MANIFEST).exists()


@_case
def test_only_verified_state_is_never_deleted(tmp_path):
    _run(tmp_path, every=20, max_steps=20)
    d = tmp_path / "checkpoint-20"
    (d / "optimizer.pt").write_bytes(b"torn")  # torn after the commit: size differs from the manifest
    assert latest_verified_full_state(tmp_path) is None
    # prune with a newest that does not verify must not touch anything
    assert fsc.prune_rolling(str(tmp_path), 20) == []
    assert (d / "rng_state.pth").exists()


@_case
def test_resume_picks_latest_verified_and_skips_a_torn_one(tmp_path):
    _run(tmp_path, steps=[20], every=40, max_steps=80)  # 20 keep, 40 demoted, 80 rolling
    assert latest_verified_full_state(tmp_path) == str(tmp_path / "checkpoint-80")
    (tmp_path / "checkpoint-80" / "optimizer.pt").write_bytes(b"x")  # size no longer as recorded
    assert verify_full_state(str(tmp_path / "checkpoint-80"))[0] is False
    assert latest_verified_full_state(tmp_path) == str(tmp_path / "checkpoint-20")
    deep = tmp_path / "checkpoint-20"
    (deep / "rng_state.pth").write_bytes(b"R" * 8)  # same size, other bytes: only the deep check sees it
    assert verify_full_state(str(deep))[0] is True and verify_full_state(str(deep), deep=True)[0] is False
    assert latest_verified_full_state(tmp_path, deep=True) is None


@_case
def test_off_by_default_changes_nothing(tmp_path):
    _run(tmp_path, steps=[20], max_steps=40)
    assert _files(tmp_path, 20) == WEIGHTS | HEAVY and _files(tmp_path, 40) == WEIGHTS  # no manifest, old behaviour


if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("ok", n)
    print(f"{len(names)} passed")
