"""Run: python3 -m pytest tests -q   (or python3 tests/test_sim.py)"""
import json
import random
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from crater.arena import play_match, series
from crater.oracle import best_action, evaluate
from crater.players import make_bot
from crater.protocol import observe, parse_action
from crater.oracle import combo_points
from crater.sim import (CRATE_HP, JUMP_CHOICES, MAP_KINDS, MOVE_MAX, START_HP, W, WEAPONS, State, apply_action,
                        new_match, validate)


def random_action(state, rng):
    weapon = rng.choice(list(WEAPONS) + ["bazooka", "punch"])
    return validate(state, {"weapon": weapon, "move": rng.randint(-MOVE_MAX, MOVE_MAX),
                            "jump": rng.choice([None, None] + list(JUMP_CHOICES)),
                            "angle": rng.randint(0, 180), "power": rng.randint(1, 100),
                            "fuse": rng.randint(1, 5), "target": rng.randint(0, W - 1),
                            "dir": rng.choice(["left", "right"]), "timer": rng.randint(1, 6)})


def test_replay_is_deterministic():
    a = play_match(make_bot("L3"), make_bot("L2"), 11)
    b = play_match(make_bot("L3"), make_bot("L2"), 11)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_replay_from_actions_reproduces_the_match():
    r = play_match(make_bot("L2"), make_bot("L1"), 5)
    s = State.from_dict(json.loads(json.dumps(r["start"])))
    for ev in r["turns"]:
        apply_action(s, ev["action"])
    assert [s.team_hp(0), s.team_hp(1)] == r["hp"] and s.winner() == r["winner"]


def test_invariants_under_random_play():
    for seed in range(60):
        rng = random.Random(seed)
        s = new_match(seed)
        assert len(s.heights) == W and all(w.hp == START_HP for w in s.worms)
        while not s.over():
            before = {w.id: w.hp for w in s.worms}
            ammo_before = [dict(a) for a in s.ammo]
            crates = len(s.crates)
            apply_action(s, random_action(s, rng))
            assert all(0 <= h for h in s.heights) and len(s.heights) == W
            assert all(s.heights[x] > 0 for x in s.barrels + s.mines + s.crates), "objects never float on water"
            assert json.dumps(State.from_dict(s.to_dict()).to_dict()) == json.dumps(s.to_dict())
            for w in s.worms:
                assert 0 <= w.x < W
                assert 0 <= w.hp <= before[w.id] + CRATE_HP * crates, "hp only goes up through crates"
                assert not (w.alive and s.heights[w.x] == 0), "nobody stands in water alive"
            for t in (0, 1):
                assert all(0 <= s.ammo[t][k] <= ammo_before[t][k] for k in s.ammo[t])
        assert s.turn <= s.max_turns


def _flat(worms, **kw):
    """A flat test map with hand-placed worms: [(id, team, x), ...]."""
    s = new_match(1)
    s.heights = [10] * W
    s.barrels, s.mines, s.crates, s.fires = [], [], [], []
    from crater.sim import Worm
    s.worms = [Worm(i, t, x) for i, t, x in worms]
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_chain_reaction_and_combo_points():
    s = _flat([("A1", 0, 10), ("B1", 1, 59), ("A2", 0, 5), ("B2", 1, 110)], barrels=[49, 54], mines=[45])
    s.turn = 0
    ev = apply_action(s, validate(s, {"weapon": "airstrike", "target": 42 - round(s.wind * 0.3)}))
    kinds = [(c[2], c[3]) for c in ev["chain"] if c[3] > 0]
    assert ("mine", 1) in kinds and ("barrel", 2) in kinds and ("barrel", 3) in kinds, kinds
    assert "B1" in ev["damage"] and s.fires, "the last barrel reaches B1 and leaves fire"
    assert combo_points(ev, 0) >= 2 * (1 + 2 + 3)
    assert combo_points(ev, 1) == 0, "the victim earns nothing"


def test_plain_hit_is_not_a_combo():
    s = _flat([("A1", 0, 10), ("B1", 1, 12), ("A2", 0, 100), ("B2", 1, 110)])
    ev = apply_action(s, validate(s, {"weapon": "punch", "dir": "right"}))
    assert ev["punched"] == "B1" and ev["damage"] == {"B1": 15}
    assert [x for i, _, x in ev["shoved"] if i == "B1"][-1] == 20
    assert combo_points(ev, 0) == 2, "a long shove scores, the punch itself does not"


def test_punch_into_water_drowns():
    s = _flat([("A1", 0, 10), ("B1", 1, 12), ("A2", 0, 100), ("B2", 1, 110)])
    s.heights[15] = 0
    ev = apply_action(s, validate(s, {"weapon": "punch", "dir": "right"}))
    assert ev["drowned"] == ["B1"] and combo_points(ev, 0) >= 3


def test_jump_clears_a_gap_and_walk_trips_a_mine():
    s = _flat([("A1", 0, 10), ("B1", 1, 60), ("A2", 0, 100), ("B2", 1, 110)], mines=[30])
    s.heights[11] = s.heights[12] = 0
    ev = apply_action(s, validate(s, {"weapon": "skip", "jump": "jump-right"}))
    assert ev["moved_to"] == 14 and not ev["drowned"]
    s = _flat([("A1", 0, 25), ("B1", 1, 60), ("A2", 0, 100), ("B2", 1, 110)], mines=[30])
    ev = apply_action(s, validate(s, {"weapon": "skip", "move": 6}))
    assert ev["moved_to"] == 29 and "A1" in ev["damage"] and not s.mines


def test_crate_heals_and_beetle_turns_at_a_wall():
    s = _flat([("A1", 0, 10), ("B1", 1, 60), ("A2", 0, 100), ("B2", 1, 110)], crates=[13])
    s.worms[0].hp = 50
    ev = apply_action(s, validate(s, {"weapon": "skip", "move": 3}))
    assert s.worms[0].hp == 75 and not s.crates
    from crater.sim import beetle_path
    s.heights[20] = 30
    cols, ok = beetle_path(s, 16, 1, 2)
    assert ok and max(cols) == 19 and cols[-1] < 19


def test_maps_vary_by_seed():
    seen = {new_match(s).kind for s in range(80)}
    assert seen == set(MAP_KINDS)
    assert len({tuple(new_match(s).heights) for s in range(80)}) == 80
    for s in range(80):
        m = new_match(s)
        assert all(m.heights[w.x] > 0 for w in m.worms)
        assert all(abs(w.x - x) >= 4 for w in m.worms for x in m.mines + m.barrels)


def test_bad_input_costs_the_turn_but_never_crashes():
    s = new_match(1)
    for junk in ["", "fire!", "{}", '{"weapon":"nuke"}', '{"weapon":"bazooka","angle":999,"power":5}',
                 '{"weapon":"bazooka","angle":"x","power":5}', '{"weapon":"teleport"}', None, 42,
                 '{"weapon":"bazooka","angle":45.5,"power":50}', '{"weapon":"bazooka","angle":true,"power":50}',
                 '{"weapon":"punch","dir":"up"}', '{"weapon":"beetle","dir":"left","timer":9}',
                 '{"weapon":"skip","jump":"moonwalk"}']:
        a = parse_action(s, junk)
        assert a["weapon"] == "skip" and a["invalid"], junk
    ok = parse_action(s, 'thinking... {"plan":"hit B1","weapon":"bazooka","angle":45,"power":50}')
    assert ok == {"weapon": "bazooka", "angle": 45, "power": 50, "plan": "hit B1"}


def test_out_of_ammo_is_invalid():
    s = new_match(2)
    s.ammo[0]["teleport"] = 0
    assert validate(s, {"weapon": "teleport", "target": 10})["weapon"] == "skip"


def test_copy_is_independent_and_oracle_does_not_mutate():
    s = new_match(4)
    snap = json.dumps(s.to_dict(), sort_keys=True)
    v, act = best_action(s)
    assert json.dumps(s.to_dict(), sort_keys=True) == snap
    assert evaluate(s, act) == v
    assert json.dumps(s.to_dict(), sort_keys=True) == snap


def test_observation_mentions_every_live_worm():
    s = new_match(6)
    obs = observe(s)
    assert all(w.id in obs for w in s.worms) and "GROUND HEIGHT" in obs


def test_bot_ladder_is_ordered():
    for hi, lo in (("L2", "L1"), ("L3", "L2"), ("L4", "L3")):
        r = series(make_bot(hi), make_bot(lo), 24, seed=100)
        assert r["wins"][0] > r["wins"][1], r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
