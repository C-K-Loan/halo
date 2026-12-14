"""Crater 1.5 tests (new; the pinned tests of crater/ are untouched). Run: nice -n 10 taskset -c 4-7,12-15 python3 -m pytest -q crater15/tests"""
import copy, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crater import sim
from crater15 import par_sim as P, parse

UP = {"weapon": "bazooka", "angle": 90, "power": 30}      # straight up: lands back on the shooter


def flat(ax, bx, hp=(100, 100), mines=(), h=20, cap=25):
    g = P.Game(3, cap=cap); s = g.s           # seed 3: wind 0 in round 0, so a shot straight up comes straight down
    s.heights = [h] * sim.W; s.mines = list(mines); s.crates = []
    s.worms[0].x, s.worms[1].x = ax, bx; s.worms[0].hp, s.worms[1].hp = hp
    return g


def ok(a): return {"action": a, "invalid": None}


def snap(s): return json.dumps([s.heights, [(w.x, w.hp) for w in s.worms], s.mines, s.crates], sort_keys=True)


def test_rules_patch_is_restored():
    before = (sim.MOVE_MAX, dict(sim.JUMPS), sim.JUMP_CHOICES)
    with P.rules():
        assert sim.MOVE_MAX == 12 and list(sim.JUMPS) == ["jump"] and sim.JUMP_CHOICES == ("jump-left", "jump-right")
        with P.rules(): pass
        assert sim.MOVE_MAX == 12
    assert (sim.MOVE_MAX, dict(sim.JUMPS), sim.JUMP_CHOICES) == before and "flip" in sim.JUMPS


def test_setup_one_worm_no_barrels_hp100():
    g = P.Game(3005); s = g.s
    assert len(s.worms) == 2 and s.barrels == [] and [w.hp for w in s.worms] == [100, 100]
    ref = sim.new_match(3005, worms_per_team=1)
    assert s.heights == ref.heights and s.mines == ref.mines and [w.x for w in s.worms] == [w.x for w in ref.worms]   # rng order untouched


def test_one_wind_per_round_same_for_both():
    g = P.Game(3005)
    with P.rules():
        for r in range(4):
            assert P.view(g.s, 0).wind == P.view(g.s, 1).wind == P.wind_of(3005, r)
            g.s.turn += 2


def test_combined_blasts_order_independent():
    a = flat(50, 54); b = flat(50, 54)
    bl = [(51.0, 21.0, "bazooka", 0), (53.5, 21.0, "grenade", 0), (30.0, 21.0, "bazooka", 0)]
    for g, order in ((a, bl), (b, bl[::-1])):
        P.blast_many(g.s, list(order), {"damage": {}, "kills": [], "drowned": []})
    assert snap(a.s) == snap(b.s)
    c = flat(50, 54, mines=[52]); d = flat(50, 54, mines=[52])
    for g, order in ((c, bl), (d, bl[::-1])):
        P.blast_waves(g.s, list(order), {"damage": {}, "kills": [], "drowned": []})
    assert snap(c.s) == snap(d.s) and 52 not in c.s.mines


def test_knockback_is_signed_sum():
    g = flat(50, 90)                                  # worm A between two equal blasts one column each side: shoves cancel, damage adds
    w = g.s.worms[0]
    ev = {"damage": {}, "kills": [], "drowned": []}
    P.blast_many(g.s, [(46.5, 21.0, "bazooka", 0), (54.5, 21.0, "bazooka", 0)], ev)
    assert w.x == 50 and ev["damage"]["A1"] > 0
    g2 = flat(50, 90); ev2 = {"damage": {}, "kills": [], "drowned": []}
    P.blast_many(g2.s, [(46.5, 21.0, "bazooka", 0)], ev2)
    assert g2.s.worms[0].x > 50                       # a single blast does shove


SMALL = {"weapon": "bazooka", "angle": 90, "power": 1}


def test_walk_stops_before_the_other_worms_column():
    g = flat(40, 45); rec = g.step([ok({"move": 12, **SMALL}), ok({**SMALL})])
    assert rec["after_move"]["x"] == [44, 45] and rec["moves"][0]["move_blocked"]


def test_both_walk_to_same_column_both_stop_one_short():
    g = flat(40, 50); rec = g.step([ok({"move": 5, **SMALL}), ok({"move": -5, **SMALL})])
    assert rec["after_move"]["x"] == [44, 46]


def test_jump_stops_before_other_worm_and_never_passes_it():
    g = flat(40, 44); rec = g.step([ok({"jump": "jump-right", **SMALL}), ok({**SMALL})])
    assert rec["after_jump"]["x"] == [43, 44]


def test_worms_never_share_a_column_in_random_play():
    for seed in (1, 2, 3):
        g = _script(seed, 6)
        for r in g.rounds:
            for k in ("after_move", "after_jump", "end"):
                if all(h > 0 for h in r[k]["hp"]): assert r[k]["x"][0] != r[k]["x"][1], (seed, r["round"], k)


def test_shoves_do_not_overlap_worms():
    g = flat(50, 52); ev = {"damage": {}, "kills": [], "drowned": []}
    P.shove_all(g.s, [(g.s.worms[0], 3), (g.s.worms[1], -3)], ev)
    assert (g.s.worms[0].x, g.s.worms[1].x) == (50, 52)
    g = flat(50, 52); P.shove_all(g.s, [(g.s.worms[0], 3)], ev); assert g.s.worms[0].x == 51


def test_shots_collide_in_the_air_and_explode_together():
    g = flat(30, 40); rec = g.step([ok({"weapon": "bazooka", "angle": 45, "power": 40}), ok({"weapon": "bazooka", "angle": 135, "power": 40})])
    assert rec["collision"] and abs(rec["collision"]["at"][0] - 35) < 1.5
    assert all(s["impact"][2] == "collision" for s in rec["shots"]) and sum(1 for c in rec["shot_chain"]) == 2
    P.COLLIDE_R, old = None, P.COLLIDE_R
    try:
        g = flat(30, 40); rec = g.step([ok({"weapon": "bazooka", "angle": 45, "power": 40}), ok({"weapon": "bazooka", "angle": 135, "power": 40})])
        assert "collision" not in rec
    finally: P.COLLIDE_R = old


def test_invalid_rewards_are_exposed():
    g = flat(40, 90); g.step([{"action": None, "invalid": "no box"}, ok(UP)])
    assert g.end["rewards"]["spiral"] == [-1.5, 0.5] and g.end["rewards"]["halo01"] == [-0.25, 0.75]
    g = flat(40, 90); g.step([{"action": None, "invalid": "a"}, {"action": None, "invalid": "b"}])
    assert g.end["rewards"]["spiral"] == [-1.5, -1.5]


def test_mine_in_move_phase_goes_off_before_shots_and_hurts_other_worm():
    g = flat(40, 56, mines=[50])
    rec = g.step([ok({"move": 10, "weapon": "bazooka", "angle": 90, "power": 1}), ok({"weapon": "bazooka", "angle": 90, "power": 1})])
    assert 50 not in g.s.mines and any(c[2] == "mine" for c in rec["move_chain"])
    assert rec["moves"][0]["move_to"] == 49 and rec["after_move"]["x"][0] < 49     # the walk stops next to the mine, the blast shoves A back
    assert rec["after_move"]["hp"][0] < 100                      # own mine hurt A before the shot phase


def test_mine_move_phase_second_worm_in_radius():
    g = flat(40, 53, mines=[50])
    rec = g.step([ok({"move": 10, "weapon": "bazooka", "angle": 90, "power": 1}), ok({"weapon": "bazooka", "angle": 90, "power": 1})])
    assert rec["after_move"]["hp"][1] < 100 and rec["after_move"]["hp"][0] < 100


def test_both_trip_same_mine_is_one_blast():
    g = flat(44, 56, mines=[50])
    rec = g.step([ok({"move": 10, **UP}), ok({"move": -10, **UP})])
    assert sum(1 for c in rec["move_chain"] if c[2] == "mine") == 1


def test_move_phase_death_means_no_shot_and_no_ammo_spent():
    g = flat(40, 90, hp=(10, 100), mines=[45])
    ammo = g.s.ammo[0]["grenade"]
    rec = g.step([ok({"move": 5, "weapon": "grenade", "angle": 45, "power": 50, "fuse": 3}), ok({"weapon": "bazooka", "angle": 90, "power": 1})])
    assert g.s.worms[0].hp == 0 and rec["shots"][0]["fired"] is False and g.s.ammo[0]["grenade"] == ammo
    assert g.end["kind"] == "kill" and g.end["winner"] == 1


def test_both_dead_in_one_round_is_a_draw():
    g = flat(50, 53, hp=(5, 5))
    g.step([ok(UP), ok(UP)])
    assert not g.s.worms[0].alive and not g.s.worms[1].alive
    assert g.end["kind"] == "double_kill" and g.end["winner"] is None and g.end["scores"] == [0.5, 0.5]


def test_both_dead_by_move_phase_mine_draw():
    g = flat(44, 56, hp=(10, 10), mines=[50])
    g.step([ok({"move": 10, **UP}), ok({"move": -10, **UP})])
    assert g.end["kind"] == "double_kill" and g.end["winner"] is None


def test_shot_of_a_worm_hit_in_the_same_round_still_lands():
    g = flat(50, 53, hp=(100, 5))                      # B dies from A's shot but its own shot (simultaneous) still lands
    rec = g.step([ok(UP), ok(UP)])
    assert rec["shots"][1]["fired"] and g.s.worms[0].hp < 100 and not g.s.worms[1].alive


def test_invalid_ends_match_round_not_played():
    g = flat(40, 90); t0 = g.s.turn
    assert g.step([{"action": None, "invalid": "no box"}, ok(UP)]) is None
    assert g.end["kind"] == "invalid" and g.end["winner"] == 1 and g.end["scores"] == [0, 1] and g.s.turn == t0 and g.rounds == []
    g = flat(40, 90); g.step([ok(UP), {"action": None, "invalid": "x"}])
    assert g.end["winner"] == 0 and g.end["scores"] == [1, 0]


def test_both_invalid_is_double_loss_not_draw():
    g = flat(40, 90); g.step([{"action": None, "invalid": "a"}, {"action": None, "invalid": "b"}])
    assert g.end["kind"] == "double_invalid" and g.end["winner"] is None and g.end["scores"] == [0, 0]


def test_cap_decides_by_hp_and_equal_is_draw():
    g = flat(20, 100, cap=2, hp=(100, 100))
    far = {"weapon": "bazooka", "angle": 90, "power": 1}
    g.step([ok(far), ok(far)]); assert g.end is None
    g.step([ok(far), ok(far)])
    assert g.end["kind"] in ("cap_draw", "cap") and g.s.over()


def test_brace_less_boxed_parse():
    g = flat(40, 90); v = P.view(g.s, 0)
    with_braces = parse.parse_reply(v, 'ok \\boxed{{"move": 5, "weapon": "bazooka", "angle": 40, "power": 70}}')
    without = parse.parse_reply(v, 'ok \\boxed{"move": 5, "weapon": "bazooka", "angle": 40, "power": 70}')
    assert with_braces["action"] == without["action"] == {"weapon": "bazooka", "move": 5, "angle": 40, "power": 70}
    assert without["note"]


def test_unknown_or_dropped_actions_are_invalid():
    g = flat(40, 90); v = P.view(g.s, 0)
    bad = ['\\boxed{{"weapon": "skip"}}', '\\boxed{{"weapon": "airstrike", "target": 5}}', '\\boxed{{"weapon": "bazooka", "angle": 40, "power": 70, "jump": "flip-left"}}',
           '\\boxed{{"weapon": "bazooka", "angle": 40, "power": 70, "move": 13}}', 'no box here', '\\boxed{banana}', '\\boxed{{"weapon": "bazooka", "angle": 40}}',
           '\\boxed{{"weapon": "teleport", "target": 4}}']
    for t in bad: assert parse.parse_reply(v, t)["action"] is None, t
    assert parse.parse_reply(v, '\\boxed{{"weapon": "bazooka", "angle": 40, "power": 70}}', finish="length")["invalid"]
    g.s.ammo[0]["grenade"] = 0; v = P.view(g.s, 0)
    assert parse.parse_reply(v, '\\boxed{{"weapon": "grenade", "angle": 40, "power": 70}}')["action"] is None
    assert parse.parse_reply(v, 'last box counts \\boxed{{"weapon": "skip"}} then \\boxed{{"weapon": "bazooka", "angle": 1, "power": 2}}')["action"]


def test_compact_grammar_p5():           # the OLD unordered grammar, now called compact1 (new ORDER grammar: test_order.py)
    g = flat(40, 90); v = P.view(g.s, 1)
    r = parse.parse_reply(v, '\\boxed{walk=-3 jump=left grenade angle=60 power=70 fuse=3}', grammar="compact1")
    assert r["action"] == {"weapon": "grenade", "move": -3, "jump": "jump-left", "angle": 60, "power": 70, "fuse": 3}
    assert parse.parse_reply(v, '\\boxed{bazooka angle=45 power=80}', grammar="compact1")["action"]
    for t in ('\\boxed{{"weapon":"bazooka"}}', '\\boxed{angle=45 power=80}', '\\boxed{bazooka grenade angle=1 power=2}', '\\boxed{jump=up bazooka angle=1 power=2}', '\\boxed{skip}'):
        assert parse.parse_reply(v, t, grammar="compact1")["action"] is None, t


def _script(seed, n=5):
    rng = random.Random(seed); g = P.Game(seed)
    for _ in range(n):
        if g.end: break
        acts = []
        for t in (0, 1):
            a = {"weapon": rng.choice(["bazooka", "grenade"]), "angle": rng.randint(0, 180), "power": rng.randint(10, 100), "move": rng.randint(-12, 12)}
            if a["weapon"] == "grenade": a["fuse"] = rng.randint(1, 5)
            if rng.random() < .3: a["jump"] = rng.choice(P.JUMP_CHOICES)
            if a["weapon"] == "grenade" and g.s.ammo[t]["grenade"] <= 0: a = {"weapon": "bazooka", "angle": a["angle"], "power": a["power"]}
            r = parse.parse_reply(P.view(g.s, t), "\\boxed{" + json.dumps(a) + "}"); assert r["action"], r
            acts.append(r)
        g.step(acts)
    return g


def test_determinism_per_seed():
    a, b = _script(3005), _script(3005)
    assert json.dumps(a.rounds, sort_keys=True) == json.dumps(b.rounds, sort_keys=True) and a.end == b.end
    assert json.dumps(_script(3006).rounds, sort_keys=True) != json.dumps(a.rounds, sort_keys=True)


if __name__ == "__main__":          # pytest is not installed here; same runner convention as tests/test_sim.py
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try: fn(); print("ok  ", name)
            except Exception as e:
                import traceback; bad += 1; print("FAIL", name); traceback.print_exc()
    print("FAILED" if bad else "ALL OK", bad); sys.exit(1 if bad else 0)
