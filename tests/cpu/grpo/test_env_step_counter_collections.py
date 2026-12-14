#!/usr/bin/env python
"""Step unit of the environmental GRPO trainer: ``max_steps`` / ``state.global_step`` count OPTIMIZER steps, not collections.

TRL regenerates every ``steps_per_generation * num_iterations`` micro-steps (``on_policy.py`` ``generate_every``); HF takes one optimizer step per
``gradient_accumulation_steps`` micro-steps. With the self-play geometry (16, 2, 16) one collection (``moves_per_update`` rows trained twice) is 2 optimizer
steps, so ``max_steps: 100`` gives 50 collections. The simulation below is the HF loop + TRL cadence; the trainer's own property is checked when torch imports."""

import pathlib
import re
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]


def simulate(max_steps, spg, ni, ga):
    micro = step = 0
    stamps = []  # global_step when each collection starts = the env's update_index stamp (trainer.py _collect_until_moves)
    while step < max_steps:
        if micro % (spg * ni) == 0:
            stamps.append(step)
        micro += 1
        if micro % ga == 0:
            step += 1
    return stamps, step


def test_selfplay_geometry_two_steps_per_collection():
    stamps, steps = simulate(100, 16, 2, 16)
    assert len(stamps) == 50 and steps == 100 and stamps[:3] == [0, 2, 4]
    stamps, steps = simulate(200, 16, 2, 16)
    assert len(stamps) == 100 and len(stamps) * 128 == 12800


def test_question_stage_geometry_one_step_per_collection():
    stamps, steps = simulate(100, 16, 1, 16)
    assert stamps == list(range(100)) and steps == 100


def test_sources_carry_the_cadence_and_global_step_stamps():
    on = (ROOT / "halo/trainers/grpo/on_policy.py").read_text()
    assert "generate_every = self.args.steps_per_generation * self.num_iterations" in on
    tr = (ROOT / "halo/trainers/grpo/environmental/trainer.py").read_text()
    assert '"update_index": self.state.global_step' in tr  # stamps count optimizer steps: 0, 2, 4 ... at num_iterations 2
    assert re.search(r"global_step % self\.async_config\.sync_weights_every_n_steps", (ROOT / "halo/trainers/grpo/environmental/async_rollouts.py").read_text())


def test_trainer_property_flags_a_straddling_accumulation():
    pytest.importorskip("torch")
    from halo.trainers.grpo.on_policy import GenerationRoundMixin  # noqa: PLC0415

    prop = vars(GenerationRoundMixin)["_misaligned_accumulation"]
    me = lambda ga: types.SimpleNamespace(args=types.SimpleNamespace(steps_per_generation=16, gradient_accumulation_steps=ga), num_iterations=2)  # noqa: E731
    assert prop.fget(me(16)) is False and prop.fget(me(12)) is True
