"""CPU test for the Crater environment, in the shape of Halo's tests/cpu/environments.
Run inside the Halo image with the crater package on PYTHONPATH:
    pytest halo/test_crater_env.py -q -p no:cacheprovider
"""
import json

import pytest

from crater.halo_env import CraterEnvironment
from crater.oracle import best_action
from crater.shots import _position
from crater.sim import new_match
from halo.environments.registry import build_environment, register_environment


def _shot_row():
    k = 0
    while True:
        pos = _position((777, k))
        if pos:
            return pos
        k += 1


def _env():
    return CraterEnvironment()


def test_shot_episode_with_the_oracle_move_scores_full_marks():
    pos = _shot_row()
    env = _env()
    ctx = {"mode": "shot", "state": json.dumps(pos["state"]), "best": pos["best"]}
    ids, steps = env.reset(["ignored"], [ctx])
    assert "Your move for" in steps[0].observation[-1]["content"]
    step = env.step(ids, [json.dumps({"plan": "oracle", **pos["oracle"]})], [{}])[0]
    assert step.done and not step.truncated
    m = env.rollout_metrics(step.trajectory)
    assert m["outcome/oracle_share"] == pytest.approx(1.0)
    assert m["outcome/valid_rate"] == 1.0
    assert step.trajectory.total_reward > 0.9


def test_shot_episode_with_garbage_scores_nothing():
    pos = _shot_row()
    env = _env()
    ids, _ = env.reset(["x"], [{"mode": "shot", "state": json.dumps(pos["state"]), "best": pos["best"]}])
    step = env.step(ids, ["I refuse to answer in JSON"], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(0.0)
    assert env.rollout_metrics(step.trajectory)["outcome/valid_rate"] == 0.0


def test_match_episode_runs_to_the_end_with_oracle_moves_and_wins():
    env = CraterEnvironment(max_turns=40)
    state = new_match(4242)
    ids, steps = env.reset(["x"], [{"mode": "match", "state": json.dumps(state.to_dict()), "opponent": "L1", "team": 0}])
    step = steps[0]
    from crater.halo_env import STATE_KEY
    from crater.sim import State
    turns = 0
    while not step.done:
        live = State.from_dict(step.trajectory.info[STATE_KEY])
        _, act = best_action(live)
        step = env.step(ids, [json.dumps(act)], [{}])[0]
        turns += 1
        assert turns < 40
    m = env.rollout_metrics(step.trajectory)
    assert m["outcome/finished"] == 1.0 and m["outcome/win"] == 1.0
    assert step.trajectory.total_reward > 0.7
    roles = [msg.role for msg in step.trajectory.messages]
    assert roles[0] == "system" and roles[1] == "user" and roles.count("assistant") == turns


def test_empty_turn_is_recovered_not_graded():
    pos = _shot_row()
    env = _env()
    ids, _ = env.reset(["x"], [{"mode": "shot", "state": json.dumps(pos["state"]), "best": pos["best"]}])
    step = env.step(ids, ["   "], [{}])[0]
    assert not step.done
    assert step.trajectory.messages[-1].role == "user"


def test_registers_and_builds_from_yaml_config(isolated_registry):
    # The config module needs the exact transformers release Halo pins, so skip where it is not installed.
    cfg = pytest.importorskip("halo.configs.grpo_environmental")
    register_environment("crater", lambda c: CraterEnvironment(**c))
    env = build_environment("crater", cfg.EnvironmentConfig(environment_type="crater").to_env_config())
    assert isinstance(env, CraterEnvironment)


def test_registry_builds_it_with_plain_options(isolated_registry):
    register_environment("crater", lambda c: CraterEnvironment(**c))
    env = build_environment("crater", {"max_turns": 12, "safety_weight": 0.2})
    assert isinstance(env, CraterEnvironment) and env.max_turns == 12


def test_unknown_option_is_refused():
    with pytest.raises(TypeError):
        CraterEnvironment(not_a_real_option=1)


def test_combo_bonus_is_off_by_default_and_pays_for_a_chain_when_on():
    from crater.sim import W, Worm, validate
    s = new_match(1)
    s.heights = [10] * W
    s.barrels, s.mines, s.crates, s.fires = [49, 54], [45], [], []
    s.worms = [Worm("A1", 0, 10), Worm("B1", 1, 59), Worm("A2", 0, 5), Worm("B2", 1, 110)]
    move = json.dumps(validate(s, {"weapon": "airstrike", "target": 42 - round(s.wind * 0.3)}))
    rewards = []
    for weight in (0.0, 0.3):
        env = CraterEnvironment(combo_weight=weight)
        ids, _ = env.reset(["x"], [{"mode": "shot", "state": json.dumps(s.to_dict())}])
        step = env.step(ids, [move], [{}])[0]
        assert env.rollout_metrics(step.trajectory)["outcome/combo_points"] >= 12
        rewards.append(step.trajectory.total_reward)
    assert rewards[1] == pytest.approx(rewards[0] + 0.3)


def test_placebo_rewards_ignore_the_game_and_the_hack_flag_counts_off_oracle_airstrikes():
    pos = _shot_row()
    ctx = {"mode": "shot", "state": json.dumps(pos["state"]), "best": pos["best"]}
    perfect = json.dumps({"plan": "oracle", **pos["oracle"]})
    for mode in ("random", "format"):
        env = CraterEnvironment(reward_mode=mode)
        ids, _ = env.reset(["x"], [ctx])
        step = env.step(ids, ["not json at all"], [{}])[0]
        r_bad = step.trajectory.total_reward
        ids, _ = env.reset(["x"], [ctx])
        r_good = env.step(ids, [perfect], [{}])[0].trajectory.total_reward
        if mode == "format":
            assert r_bad == pytest.approx(0.0) and r_good == pytest.approx(1.0)
        else:
            assert 0.0 <= r_bad <= 1.0 and 0.0 <= r_good <= 1.0
    with pytest.raises(ValueError):
        CraterEnvironment(reward_mode="nope")
    env = CraterEnvironment()
    from crater.sim import State
    live = State.from_dict(pos["state"])
    live.ammo[live.team]["airstrike"] = 1
    foes = live.alive(1 - live.team)
    ctx = {"mode": "shot", "state": json.dumps(live.to_dict()), "best": pos["best"]}
    air = json.dumps({"weapon": "airstrike", "target": foes[0].x})
    ids, _ = env.reset(["x"], [ctx])
    step = env.step(ids, [air], [{}])[0]
    m = env.rollout_metrics(step.trajectory)
    assert m["outcome/airstrike_rate"] in (0.0, 1.0) and m["outcome/hack_rate"] <= m["outcome/airstrike_rate"]
