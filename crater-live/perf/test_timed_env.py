"""Run in the Halo image (CPU is enough):  pytest /crater/perf/test_timed_env.py -q -p no:cacheprovider"""
import glob, json, os

import pytest

from crater.oracle import best_action
from crater.shots import _position
from crater.sim import State, new_match
from perf.timed_env import KEY, TimedCraterEnvironment


def _shot():
    k = 0
    while True:
        pos = _position((777, k))
        if pos:
            return pos
        k += 1


def test_shot_episode_records_stages_and_a_timeline(tmp_path):
    pos = _shot()
    env = TimedCraterEnvironment(perf_dir=str(tmp_path))
    ids, _ = env.reset(["x"], [{"mode": "shot", "state": json.dumps(pos["state"]), "best": pos["best"]}])
    step = env.step(ids, [json.dumps({"plan": "p", **pos["oracle"]})], [{}])[0]
    assert step.done
    m = env.rollout_metrics(step.trajectory)
    for k in ("perf/env_reset_ms", "perf/env_step_ms", "perf/env_grade_ms", "perf/gen_wait_ms",
              "perf/stage_parse_action_ms", "perf/stage_apply_action_ms", "perf/episode_wall_ms"):
        assert k in m and m[k] >= 0, k
    assert m["outcome/oracle_share"] == pytest.approx(1.0)               # timing never changes the grade
    rec = [json.loads(l) for f in glob.glob(str(tmp_path / "episodes-*.jsonl")) for l in open(f)]
    assert len(rec) == 1 and [e[0] for e in rec[0]["events"]] == ["env_reset", "gen_wait", "env_step", "env_grade"] or \
        [e[0] for e in rec[0]["events"]][:3] == ["env_reset", "gen_wait", "env_step"]


def test_match_episode_times_the_oracle_yardstick(tmp_path):
    env = TimedCraterEnvironment(perf_dir=str(tmp_path), max_turns=6)
    state = new_match(4242)
    ids, steps = env.reset(["x"], [{"mode": "match", "state": json.dumps(state.to_dict()), "opponent": "L1", "team": 0}])
    step, turns = steps[0], 0
    from crater.halo_env import STATE_KEY
    while not step.done and turns < 5:
        live = State.from_dict(step.trajectory.info[STATE_KEY])
        step = env.step(ids, [json.dumps(best_action(live)[1])], [{}])[0]
        turns += 1
    m = env.rollout_metrics(step.trajectory)
    assert m["perf/stage_best_action_ms"] > 0 and m["perf/env_step_ms"] >= m["perf/stage_best_action_ms"]
