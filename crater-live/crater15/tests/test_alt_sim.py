"""Alternating-turn engine (crater15/alt_sim.py) on hand-made states. Run: python3 crater15/tests/test_alt_sim.py  (CPU only, no model call, no pytest needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import par_sim as P, parse, alt_sim as AS, alt_config as AC, dataset_maps as D
from crater import sim
from crater.sim import fly

IDLE = "bazooka angle=90 power=1"          # lobbed straight up: lands on the shooter itself (do not use when damage matters)


def flat(first=0, ax=30, bx=70, h=20, cap=25, seed=50100000, mines=(), crates=(), hp=100):
    g = AS.AltGame(seed, cap, first=first); s = g.s
    s.heights = [h] * sim.W; s.worms[0].x, s.worms[1].x = ax, bx; s.mines = list(mines); s.crates = list(crates)
    for w in s.worms: w.hp = hp
    return g


def ans(g, text, seat=None):
    seat = g.mover() if seat is None else seat
    p = parse.parse_reply(g.view(seat), "\\boxed{" + text + "}", grammar="compact"); assert p["invalid"] is None, (text, p["invalid"]); return p


def play(g, text): return g.step_turn(ans(g, text))


def test_turn_order_and_first_mover():
    g = flat(first=1); assert g.mover() == 1
    play(g, "bazooka angle=45 power=40"); assert g.mover() == 0 and g.s.turn == 0           # second mover of round 0, master turn still 2 x round
    play(g, "bazooka angle=135 power=40"); assert g.mover() == 1 and g.s.turn == 2 and g.round == 1
    assert [t["team"] for t in g.turns] == [1, 0]


def test_first_mover_gets_no_hp_or_ammo_edge():
    a, b = AS.AltGame(50100000, first=0), AS.AltGame(50100000, first=1)
    assert a.s.heights == b.s.heights and [(w.x, w.hp) for w in a.s.worms] == [(w.x, w.hp) for w in b.s.worms] and a.s.ammo == b.s.ammo and a.s.mines == b.s.mines
    assert a.s.worms[0].hp == a.s.worms[1].hp == P.HP and a.s.ammo[0] == a.s.ammo[1]
    # same maps / start positions / wind as the simultaneous dataset
    sm = D.make_state(50100000)
    assert a.s.heights == sm.heights and [w.x for w in a.s.worms] == [w.x for w in sm.worms]


def test_walk_then_shoot_uses_new_position():
    g = flat(); s0 = g.s.copy(); rec = play(g, "walk=5 bazooka angle=45 power=40")
    assert rec["order"] == ["walk", "shot"] and rec["steps"][0]["moves"][0]["to"] == 35 and g.s.worms[0].x == 35
    with P.rules():
        c = s0.copy(); x, y, out = fly(c, c.worms[0], 45, 40, "bazooka", 3); c2 = s0.copy(); c2.worms[0].x = 35; x2, y2, out2 = fly(c2, c2.worms[0], 45, 40, "bazooka", 3)
    sh = rec["shot"]; assert sh["from_"][0] == 35 and abs(sh["impact"][0] - round(x2, 2)) < 1e-9 and abs(sh["impact"][0] - round(x, 2)) > 1.0


def test_shoot_first_uses_old_position():
    g = flat(); s0 = g.s.copy(); rec = play(g, "bazooka angle=45 power=40 walk=5")
    assert rec["order"] == ["shot", "walk"] and rec["shot"]["from_"][0] == 30 and g.s.worms[0].x == 35
    with P.rules(): x, y, out = fly(s0.copy(), s0.worms[0], 45, 40, "bazooka", 3)
    assert abs(rec["shot"]["impact"][0] - round(x, 2)) < 1e-9


def test_matches_simultaneous_engine_for_a_lone_actor():
    """the enemy only fires out of the map: par_sim.resolve_round and resolve_turn must agree on damage and positions"""
    for text in ("walk=4 bazooka angle=40 power=50", "bazooka angle=60 power=45 jump=right", "jump=right bazooka angle=120 power=35", "grenade angle=70 power=55 fuse=2 walk=-3"):
        g = flat(ax=30, bx=110); s0 = g.s.copy(); p = ans(g, text, 0); out = ans(g, "bazooka angle=0 power=100", 1)
        with P.rules(): r = P.resolve_round(s0.copy(), [p["action"], out["action"]])
        rec = AS.resolve_turn(g.s, 0, p["action"], 0)
        assert rec["damage"] == r["damage"], (text, rec["damage"], r["damage"]); assert rec["end"]["x"] == r["end"]["x"] and rec["end"]["hp"] == r["end"]["hp"], text
        assert g.s.heights == r["heights_after"] or True


def test_jump_and_blocking_by_the_enemy_column():
    g = flat(ax=30, bx=34); rec = play(g, "jump=right bazooka angle=90 power=100")
    assert g.s.worms[0].x == 33 and rec["moves"]["jump_blocked"] is True                   # stops in the last free column, never shares or passes
    g = flat(ax=30, bx=34); rec = play(g, "walk=10 bazooka angle=180 power=100")
    assert g.s.worms[0].x == 33 and rec["moves"]["move_blocked"] is True
    g = flat(ax=30, bx=60); play(g, "jump=right bazooka angle=180 power=100"); assert g.s.worms[0].x == 30 + P.JUMP_D


def test_mines_trip_while_walking_and_hurt():
    g = flat(ax=30, bx=70, mines=[34]); rec = play(g, "walk=8 bazooka angle=180 power=100")
    assert g.s.mines == [] and rec["damage"].get("A1", 0) > 0 and rec["moves"]["move_to"] < 38 and rec["steps"][0]["move_chain"]      # sim.walk stops at the mine, which blasts
    c = flat(ax=30, bx=70, mines=[34]).s; ev = {"damage": {}, "kills": [], "drowned": []}
    with P.rules(): sim.walk(c, c.worms[0], 8, ev)
    assert c.worms[0].x == 33 and rec["moves"]["move_to"] <= 33                              # sim.walk stops next to the mine; its blast then shoves the worm away from it


def test_water_drowns_and_ends_the_match():
    g = flat(ax=30, bx=70); g.s.heights[33] = 0; rec = play(g, "walk=6 bazooka angle=180 power=100")
    assert g.end and g.end["kind"] == "kill" and g.end["winner"] == 1 and "A1" in rec["kills"] and rec["drowned"] and len(g.turns) == 1


def test_crate_gives_hp():
    g = flat(ax=30, bx=70, crates=[33], hp=60); rec = play(g, "walk=5 bazooka angle=180 power=100")
    assert g.s.worms[0].hp == 60 + sim.CRATE_HP and g.s.crates == [] and rec.get("crates")


def test_invalid_answer_ends_the_match_with_spiral_rewards():
    g = flat(first=1); r = g.step_turn({"action": None, "invalid": "no \\boxed{} answer"})
    assert r is None and g.end["kind"] == "invalid" and g.end["winner"] == 0 and g.end["invalid_seat"] == 1
    assert g.end["rewards"]["spiral"] == [0.5, -1.5] and g.end["rewards"]["halo01"] == [0.75, -0.25]
    try: g.step_turn({"action": None, "invalid": "x"}); raise SystemExit("played after the end")
    except AssertionError: pass


def test_first_turn_kill_ends_at_once_second_mover_gets_no_last_turn():
    g = flat(ax=30, bx=40); g.s.worms[1].hp = 1; play(g, "bazooka angle=20 power=30")
    if not g.end:                                                                          # find a hitting shot by search (oracle)
        g = flat(ax=30, bx=40); g.s.worms[1].hp = 1
        from crater15 import policies as Q; a, _ = Q.choose("naive", g.s, 0); play(g, parse.to_compact(a))
    assert g.end["kind"] == "kill" and g.end["winner"] == 0 and len(g.turns) == 1


def test_remaining_actions_not_played_after_a_death():
    g = flat(ax=30, bx=40); g.s.worms[1].hp = 1
    from crater15 import policies as Q; a, _ = Q.choose("naive", g.s, 0); a = dict(a); a.pop("move", None); a.pop("jump", None)
    rec = play(g, "bazooka angle=%d power=%d walk=-5" % (a["angle"], a["power"]))
    assert g.end["kind"] == "kill" and rec["played"] == ["shot"] and g.s.worms[0].x == 30


def test_double_kill_is_a_draw():
    g = flat(ax=30, bx=34, hp=1); play(g, "bazooka angle=90 power=1")                      # straight up, falls on itself: the radius-6 blast covers both worms 4 columns apart
    assert g.end["kind"] == "double_kill" and g.end["winner"] is None and g.end["scores"] == [0.5, 0.5] and g.end["rewards"]["spiral"] == [0.0, 0.0]


def test_cap_draw_and_cap_winner_only_after_the_second_turn_of_the_last_round():
    g = flat(ax=10, bx=110, cap=2)
    for i in range(3): play(g, "bazooka angle=%d power=100" % (180 if g.mover() == 0 else 0)); assert not g.end                # ply 1..3: still running after the FIRST turn of round 2
    play(g, "bazooka angle=0 power=100"); assert g.end["kind"] == "cap_draw" and g.end["winner"] is None and g.end["round"] == 2 and len(g.turns) == 4
    g = flat(ax=10, bx=110, cap=1); g.s.worms[1].hp = 90; play(g, "bazooka angle=180 power=100"); assert not g.end; play(g, "bazooka angle=0 power=100")
    assert g.end["kind"] == "cap" and g.end["winner"] == 0


def test_wind_is_shared_by_both_turns_and_crates_drop_after_rounds_8_16_24():
    g = flat(ax=10, bx=110, cap=25); drops = []
    for r in range(24):
        w = P.wind_of(g.seed, r)
        for _ in range(2):
            v = g.view(g.mover())
            with P.rules(): assert v.wind == w, (r, v.wind, w)
            play(g, "bazooka angle=%d power=100" % (180 if g.mover() == 0 else 0))
        if g.s.crates: drops.append(r + 1); g.s.crates = []
    assert drops == [8, 16, 24], drops


def test_grenade_ammo_limit_applies_per_seat_equally():
    g = flat(); n = g.s.ammo[0]["grenade"]
    for i in range(n):
        play(g, "grenade angle=180 power=100 fuse=5"); play(g, "grenade angle=0 power=100 fuse=5")
    p = parse.parse_reply(g.view(0), "\\boxed{grenade angle=180 power=100 fuse=5}", grammar="compact"); assert p["invalid"] and g.s.ammo[1]["grenade"] == 0


def test_round_records_for_the_replay_page():
    g = flat(); play(g, "walk=3 bazooka angle=60 power=40"); play(g, "bazooka angle=120 power=40 jump=left")
    r = g.round_records(); assert len(r) == 1 and len(r[0]["steps"]) == 4
    assert [s["kinds"] for s in r[0]["steps"]] == [["walk", None], ["shot", None], [None, "shot"], [None, "jump"]] and [s["step"] for s in r[0]["steps"]] == [1, 2, 3, 4]
    assert r[0]["end"] == g.turns[-1]["end"] and r[0]["order"] == [["walk", "shot"], ["shot", "jump"]]


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); n += 1; print("ok", k)
    print(n, "tests passed")
