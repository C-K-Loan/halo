import collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
try:
    import halo.environments.environment_base  # noqa: F401
except Exception:                                  # no torch here: load halo's pure environment modules without halo/__init__
    import types
    for k in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]: del sys.modules[k]
    _h = types.ModuleType("halo"); _h.__path__ = [os.path.join(os.path.dirname(__file__), "..", "..", "halo-private", "halo")]
    sys.modules["halo"] = _h
    import importlib.util
    from unittest import mock
    for _m in ("transformers", "torch", "httpx", "openai", "numpy", "jinja2", "pydantic", "yaml"):
        if importlib.util.find_spec(_m) is None: sys.modules[_m] = mock.MagicMock()
from crater.spiral_env import SpiralCraterEnvironment as Env
from crater15 import seed_ranges as R, seed_guard as G

UPD, MAXE = 3, 32


def env(**kw): return Env(selfplay_seeding=True, run_seed=7, max_episodes_per_update=MAXE, **kw)


def seeds_of(e, upd=None, slots=range(MAXE)):
    return [e.selfplay_map({"episode_slot": s, "collect_block": s // 8, **({} if upd is None else {"update_index": upd})})[0]
            for s in slots]


def test_reproducible_and_unique_within_update():
    a, b = seeds_of(env(), 0), seeds_of(env(), 0)
    assert a == b and len(set(a)) == MAXE
    assert seeds_of(Env(selfplay_seeding=True, run_seed=8, max_episodes_per_update=MAXE), 0) != a


def test_disjoint_across_updates_and_blocks_and_guards():
    e = env(); allseeds = [s for u in range(UPD) for s in seeds_of(e, u)]
    assert len(set(allseeds)) == UPD * MAXE
    assert G.assert_selfplay_seeds_ok(allseeds)
    for s in allseeds:
        assert not R.in_range(s, R.EVAL) and not R.in_range(s, R.TRAIN_TEACHER)
    assert G.assert_no_eval_leak({"seeds": allseeds})
    assert {(s - R.SELFPLAY_BASE) // R.BLOCK for s in allseeds} <= set(range(1, 9))


def test_implicit_update_counter_matches_explicit():
    e = env(); first, second = seeds_of(e), seeds_of(e)
    assert first == seeds_of(env(), 0) and second == seeds_of(env(), 1) and not set(first) & set(second)


def test_both_seats_share_map_and_reset():
    e = env(episodes_per_map=2)
    ts = [e._reset_single("p", {"episode_slot": s, "collect_block": 0}) for s in range(4)]
    assert ts[0].info["seed"] == ts[1].info["seed"] != ts[2].info["seed"] == ts[3].info["seed"]
    assert [t.info["role"] for t in ts] == [0, 1, 0, 1]
    assert ts[0].info["map_type"] in range(1, 9) and ts[0].info["map_type"] == ts[1].info["map_type"] and ts[0].info["seed"] in range(R.SELFPLAY[0], R.SELFPLAY[1] + 1)


def test_missing_slot_and_range_errors():
    with pytest.raises(ValueError): env().selfplay_map({})
    with pytest.raises(ValueError): env().selfplay_map({"episode_slot": MAXE})
    with pytest.raises(RuntimeError): env().selfplay_map({"episode_slot": 0, "update_index": R.BLOCK * MAXE})


def test_flag_off_is_old_behaviour():
    e = Env()
    assert not e.selfplay_seeding
    with pytest.raises(ValueError): e._reset_single("p", {"episode_slot": 0})
    from crater15.dataset_maps import KIND_IDS, make_state
    st = make_state(R.selfplay_seed(1, 5), KIND_IDS['T1'])
    t = e._reset_single("p", {"state": json.dumps(st.to_dict()), "role": 1, "map_type": 3})
    assert t.info["seed"] == st.seed and t.info["map_type"] == 3 and t.info["role"] == 1


# ---- random type per game, update_index preferred ----
def test_type_draw_reproducible_independent_of_global_state():
    a = seeds_of(env(), 5)
    random.seed(123); random.random()
    assert seeds_of(env(), 5) == a
    types = lambda e, u: [e.selfplay_map({"episode_slot": s, "update_index": u})[1] for s in range(MAXE)]
    assert types(env(), 5) == types(env(), 5) != types(Env(selfplay_seeding=True, run_seed=8, max_episodes_per_update=MAXE), 5)


def test_type_roughly_uniform_chi_square():
    e = Env(selfplay_seeding=True, run_seed=3, max_episodes_per_update=64, episodes_per_map=2)
    cnt = collections.Counter(e.selfplay_map({"episode_slot": s, "update_index": u})[1] for u in range(400) for s in range(0, 64, 2))
    N = sum(cnt.values()); exp = N / 8
    chi2 = sum((cnt[t] - exp) ** 2 / exp for t in range(1, 9))
    assert set(cnt) == set(range(1, 9)) and chi2 < 24.3        # 7 dof, p = 0.001


def test_small_batch_not_balanced():
    e = env(episodes_per_map=2)
    any_unbalanced = any(len({e.selfplay_map({"episode_slot": s, "update_index": u})[1] for s in range(0, 18, 2)}) < 8 for u in range(5))
    assert any_unbalanced                                      # 9 games rarely cover all 8 types: intended


def test_unique_over_1000_updates_x_16_slots():
    e = Env(selfplay_seeding=True, run_seed=11, max_episodes_per_update=16)
    pairs = [e.selfplay_map({"episode_slot": s, "update_index": u}) for u in range(1000) for s in range(16)]
    seeds = [p[0] for p in pairs]
    assert len(set(seeds)) == 16000 and len({(n, s) for s, n in pairs}) == 16000
    assert G.assert_selfplay_seeds_ok(seeds)


def test_update_index_preferred_and_retry_safe():
    e = env()
    c = {"episode_slot": 4, "update_index": 9}
    assert e.selfplay_map(c) == e.selfplay_map(c) == e.selfplay_map({**c, "collect_block": 3})
    assert e._slot_seen == {}                                  # counter untouched when update_index present
    assert e.selfplay_map({"episode_slot": 4, "update_index": 10}) != e.selfplay_map(c)


def test_fallback_counter_and_one_time_warning(capsys):
    e = env()
    s0 = e.selfplay_map({"episode_slot": 2}); s1 = e.selfplay_map({"episode_slot": 2}); e.selfplay_map({"episode_slot": 3})
    assert s0 == env().selfplay_map({"episode_slot": 2, "update_index": 0}) and s1 == env().selfplay_map({"episode_slot": 2, "update_index": 1})
    assert capsys.readouterr().err.count("WARNING") == 1
