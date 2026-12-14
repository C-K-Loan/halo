"""Opt-in env features, with the Halo base classes stubbed (halo is only installed in the training image)."""
import json
import sys
import types

import pytest


def _stub_halo():
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
    if "halo" in sys.modules and hasattr(sys.modules["halo"], "__file__"):
        return

    class Traj:
        def __init__(self, info): self.info, self.messages = info, []
        def add_message(self, m): self.messages.append(m)

    class Base:
        def __init__(self, **kw): pass
        def _init_trajectory(self, obs, context, system_prompt=None, extra_info=None):
            t = Traj(dict(extra_info or {}))
            t.system_prompt, t.obs, t.info["ctx"] = system_prompt, obs, context
            return t
        def rollout_metrics(self, t): return {}
        def _truncate_observation(self, x): return x
    for n in ("halo", "halo.environments", "halo.environments.episodes", "halo.inference"):
        mod(n)
    mod("halo.environments.environment_base", EnvironmentBase=Base)
    mod("halo.environments.episodes.episode_keys", COMPLETED_KEY="done", CONTEXT_KEY="ctx", LAST_TURN_KEY="last")
    mod("halo.environments.episodes.episode_scoring", EpisodeGrade=lambda o, s=None: (o, s))
    mod("halo.environments.episodes.messages", Message=types.SimpleNamespace(user=lambda c: c), StepOutcome=lambda **k: k,
        Trajectory=Traj)
    mod("halo.inference.response", ENGINE_CUT_FINISH_REASONS=())


_stub_halo()
from crater.halo_env import CraterEnvironment  # noqa: E402
from crater.oracle import best_action  # noqa: E402
from crater.sim import State, VSCALE, new_match  # noqa: E402


def _row(seed=5):
    s = new_match(seed)
    return {"state": json.dumps(s.to_dict()), "mode": "shot"}


def test_defaults_unchanged():
    s = new_match(3)
    d = s.to_dict()
    assert "vscale" not in d and State.from_dict(d).vscale is None
    t = CraterEnvironment()._reset_single("", _row())
    assert t.system_prompt == CraterEnvironment.system_prompt and t.info["crater_stats"]["vscale"] is None


def test_hidden_physics_changes_flight_and_prompt():
    env = CraterEnvironment(physics_scale_range=(0.6, 1.5), physics_prompt="mixed")
    seen = set()
    for seed in range(12):
        t = env._reset_single("", _row(seed))
        st = t.info["crater_stats"]
        assert 0.6 * VSCALE <= st["vscale"] <= 1.5 * VSCALE
        seen.add(st["physics_prompt"])
        assert ("FLIGHT PHYSICS" in t.system_prompt) == (st["physics_prompt"] == "stated")
        if st["physics_prompt"] == "stated":
            assert f"{st['vscale']:g}" in t.system_prompt
        again = env._reset_single("", _row(seed)).info["crater_stats"]
        assert again["vscale"] == st["vscale"]                 # deterministic per row
    assert seen == {"stated", "hidden"}


def test_hidden_physics_recomputes_best():
    env = CraterEnvironment(physics_scale_range=(0.7, 0.7))
    row = dict(_row(5), best=1e6)                               # a stale best must be ignored
    t = env._reset_single("", row, ) if False else env._reset_single("", None, ) if False else None
    ctx = dict(row)
    t = env._reset_single("", ctx)
    t.info["ctx"] = ctx
    state = State.from_dict(t.info["crater_state"])
    act = best_action(state)[1]
    out = env._step_single(t, json.dumps(act), ctx)
    assert out["done"] and t.info["crater_stats"]["best"] < 1e5


def test_aim_assist_and_horizon():
    env = CraterEnvironment(aim_assist=True, reward_horizon=1)
    assert "target" in env.system_prompt
    ctx = _row(5)
    t = env._reset_single("", ctx)
    state = State.from_dict(t.info["crater_state"])
    foe = state.alive(1 - state.team)[0].id
    t.info["ctx"] = ctx
    out = env._step_single(t, json.dumps({"weapon": "bazooka", "target": foe}), ctx)
    assert out["done"] and t.info["crater_stats"]["valid"] == 1
    assert isinstance(t.info["crater_stats"]["horizon_value"], float)


def test_horizon_rejects_match_mode():
    with pytest.raises(ValueError):
        CraterEnvironment(reward_horizon=2)._reset_single("", dict(_row(), mode="match"))


def test_weapons_in_play():
    from crater.protocol import WEAPON_SETS, rules_with_weapons, RULES
    txt = rules_with_weapons(RULES, WEAPON_SETS[2])
    assert "- grenade:" in txt and "- beetle:" not in txt and "- skip:" in txt and "- bazooka:" in txt
    assert rules_with_weapons(RULES, WEAPON_SETS[8]).count("\n- ") >= RULES.count("\n- ") - 1
    env = CraterEnvironment(weapons_schedule=[[0, 2], [10, 4], [20, 8]])
    ctx = _row(5)
    t = env._reset_single("", ctx)
    assert t.info["crater_stats"]["weapons_in_play"] == 2 and "- beetle:" not in t.system_prompt
    state = State.from_dict(t.info["crater_state"])
    assert all(v == 0 for bag in state.ammo for k, v in bag.items() if k not in WEAPON_SETS[2])
    t.info["ctx"] = ctx
    out = env._step_single(t, json.dumps({"weapon": "airstrike", "target": 10}), ctx)
    assert t.info["crater_stats"]["valid"] == 0                       # not in play
    env.set_step(25)
    assert env._reset_single("", _row(5)).info["crater_stats"]["weapons_in_play"] == 8
    assert env._reset_single("", dict(_row(5), weapons_in_play=4)).info["crater_stats"]["weapons_in_play"] == 4


def test_sampler_adaptive_and_pools():
    from crater.sampler import AdaptiveSampler, pool_at
    pool = [{"id": f"p{i}", "flags": ["a", "b"] if i % 2 else ["a", "c"],
             "tags": {"dist": 10 + i, "wind": i % 5, "obstacle": i % 3}} for i in range(40)]
    s = AdaptiveSampler(pool, seed=1)
    b, info = s.next_batch(10)
    assert len(b) == 10 and set(info["difficulty"]) == {"dist", "wind", "wall"}
    s.update({"b": 0.9, "c": 0.5})                    # b too easy, c in the band
    b2, info2 = s.next_batch(10)
    assert info2["in_band"] == 8 and sum("c" in p["flags"] for p in b2) >= 8
    assert [pool_at(x) for x in (0, 99, 100, 249, 250)] == ["easy", "easy", "hills", "hills", "hard"]


def test_random_reward_placebo_and_default_unchanged():
    """reward_mode 'random' (placebo, card 17): uniform [0,1) noise, no shaping terms (validity bonus off); default grade equals reward_mode='true'."""
    import json as _json
    from crater.halo_env import CraterEnvironment
    from crater.shots import build
    pos = build(1, 2)[0]
    ctx = {"mode": "shot", "state": _json.dumps(pos["state"]), "best": pos["best"], "oracle_weapon": pos["oracle"].get("weapon")}

    def grade(**kw):
        env = CraterEnvironment(**kw)
        tr = env._reset_single("x", ctx)
        env._step_single(tr, '{"weapon":"bazooka","angle":60,"power":55}', ctx)
        return env._grade_episode(tr, ctx)
    assert grade() == grade(reward_mode="true")
    r = [grade(reward_mode="random") for _ in range(100)]
    assert all(0 <= x[0] < 1 and not x[1] for x in r) and len({x[0] for x in r}) > 90


def test_shuffle_reward_mode_grades_like_true_and_marks_the_trajectory():
    """reward_mode 'shuffle' (proposed placebo): the episode grade equals reward_mode='true'; the environment only stamps info['reward_shuffle'] (the trainer permutes within the group)."""
    import json as _json
    from crater.halo_env import CraterEnvironment
    from crater.shots import build
    pos = build(1, 2)[0]
    ctx = {"mode": "shot", "state": _json.dumps(pos["state"]), "best": pos["best"], "oracle_weapon": pos["oracle"].get("weapon")}

    def run(**kw):
        env = CraterEnvironment(**kw); tr = env._reset_single("x", ctx)
        env._step_single(tr, '{"weapon":"bazooka","angle":60,"power":55}', ctx)
        return env._grade_episode(tr, ctx), tr.info
    g_true, i_true = run(); g_shuf, i_shuf = run(reward_mode="shuffle", reward_shuffle_seed=4)
    assert g_shuf == g_true and "reward_shuffle" not in i_true and i_shuf["reward_shuffle"] == {"mode": "within_group", "seed": 4}
