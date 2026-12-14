import os, sys, random, subprocess
os.environ["CRATER_FAKE_MODEL"] = "1"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import maps, flow, model as M, render
from crater15 import par_sim as P, parse, base_wrapper as BW


def test_maps_all_kinds_valid():
    rng = random.Random(1)
    for k in maps.KIND_IDS:
        seed = maps.fresh_seed(k, rng); g = maps.new_game(seed)
        assert not maps.check_start(g.s) and len(g.s.heights) == 120 and maps.kind_of_seed(seed)[0] == k


def test_engine_step_and_parser():
    g = maps.new_game(maps.fresh_seed("T1", random.Random(2)))
    p = parse.parse_reply(P.view(g.s, 0), "thinking...\n\\boxed{walk=3 bazooka angle=50 power=70}", "stop", "compact")
    assert p["action"] and not p["invalid"] and p["action"]["order"] == ["walk", "shot"]
    for bad in ("no box here", "\\boxed{bazooka angle=50}", "\\boxed{grenade angle=50 power=50}", "\\boxed{skip}", "\\boxed{walk=20 bazooka angle=50 power=50}"):
        assert parse.parse_reply(P.view(g.s, 0), bad, "stop", "compact")["invalid"], bad
    assert parse.parse_reply(P.view(g.s, 0), "\\boxed{bazooka angle=50 power=70}", "length", "compact")["invalid"]      # cut = invalid
    a1 = {"action": p["action"], "invalid": None}
    rec = g.step([a1, a1]); assert rec and len(g.rounds) == 1 and g.s.heights is not None


def test_prompt_is_p1_plus_sep():
    g = maps.new_game(maps.fresh_seed("T3", random.Random(3))); t = flow.prompt_for(g, 1)
    assert t.endswith(BW.SEP) and "Observation:" in t and "GROUND HEIGHT" in t and "\\boxed{" in t and "{STATE}" not in t


def test_human_text_roundtrip():
    g = maps.new_game(maps.fresh_seed("T2", random.Random(4)))
    for args in [(0, "none", "bazooka", 45, 60, 3, False), (-5, "left", "grenade", 120, 40, 2, True), (7, "right", "bazooka", 10, 100, 3, True)]:
        a, why = flow.parse_human(g, 0, flow.human_move_text(*args)); assert a and not why, (args, why)


def test_full_fake_game_and_render():
    sess = flow.new_session("T4", 0, random.Random(5)); m = M.FakeModel(); rng = random.Random(6); n = 0
    while not sess["end"] and n < 40:
        txt = flow.human_move_text(rng.choice([-4, 0, 4]), "none", "bazooka", rng.randint(20, 160), rng.randint(30, 95), 3, False)
        sess, g, err = flow.play_round(sess, m, txt); assert not err, err; n += 1
    assert sess["end"] and len(sess["acts"]) == len(sess["model_texts"]) <= 25
    g = flow.replay(sess); assert g.end == sess["end"]
    assert flow.outcome_text(sess, g) and flow.log_text(sess, g)
    assert render.draw(g, 0, g.rounds[-1]).size[0] > 400
    # replay determinism: same acts -> same final HP
    assert [w.hp for w in flow.replay(sess).s.worms] == [w.hp for w in g.s.worms]


def test_invalid_model_ends_match():
    class Bad:
        def generate(self, p, s): return {"text": "I refuse", "finish": "stop", "tokens_out": 2, "seconds": 0.0}
    sess = flow.new_session("T5", 1, random.Random(7))
    sess, g, err = flow.play_round(sess, Bad(), "bazooka angle=130 power=60", friendly=False); assert not err and sess["end"]["kind"] == "invalid"
    assert "You win" in flow.outcome_text(sess, g)


def test_human_invalid_not_consumed():
    sess = flow.new_session("T6", 0, random.Random(8)); sess, g, err = flow.play_round(sess, M.FakeModel(), "bazooka angle=130 power=999")
    assert err and not sess["acts"]


def test_app_builds():
    r = subprocess.run([sys.executable, "-c", "import app"], cwd=HERE, env=dict(os.environ, CRATER_FAKE_MODEL="1"), capture_output=True, text=True); assert r.returncode == 0, r.stderr


def test_friendly_skip():
    class Cut:
        def generate(self, p, s): return {"text": "reasoning...", "finish": "length", "tokens_out": 1500, "seconds": 28.0}
    sess = flow.new_session("T5", 0, random.Random(9))
    sess, g, err = flow.play_round(sess, Cut(), "bazooka angle=50 power=60", friendly=True)
    assert not err and not sess["end"] and len(sess["acts"]) == 1 and sess["model_meta"][-1]["skipped"]
    g = flow.replay(sess); assert g.s.worms[1].x == flow.replay(flow.new_session.__globals__["new_session"] and {**sess, "acts": []}).s.worms[1].x
    sess, g, err = flow.play_round(sess, Cut(), "bazooka angle=50 power=60", friendly=True); assert len(sess["acts"]) == 2 and flow.log_text(sess, g)


def test_preview_matches_engine_exactly():
    import preview
    rng = random.Random(11); n = 0
    for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        for seat in (0, 1):
            sess = flow.new_session(k, seat, rng); g0 = flow.replay(sess)
            for (walk, jump, wp, ang, pw, fz, sf) in ((0, "none", "bazooka", 45, 60, 3, False), (5, "none", "grenade", 120, 70, 4, False), (-7, "right", "bazooka", 30, 90, 3, True),
                                                      (12, "left", "grenade", 80, 55, 2, False), (0, "none", "bazooka", 170, 100, 3, False), (3, "none", "grenade", 10, 40, 5, True)):
                pv = preview.plan(g0, seat, walk, jump, wp, ang, pw, fz, sf)
                g = flow.replay(sess)
                ha, why = flow.parse_human(g, seat, flow.human_move_text(walk, jump, wp, ang, pw, fz, sf)); assert not why, why
                ma = dict(flow.SKIP)                                   # the model stays put: walk 0, no shot
                parsed = [None, None]; parsed[seat] = {"action": ha, "invalid": None}; parsed[1 - seat] = {"action": ma, "invalid": None}
                rec = g.step(parsed); sh = rec["shots"][seat]
                assert sh["fired"] and sh["impact"] == pv["impact"], (k, seat, walk, jump, wp, ang, pw, sh["impact"], pv["impact"])
                assert rec["steps"][-1]["after_move"]["x"][seat] == pv["ghost"]                              # ghost = where the worm really ends up
                n += 1
    assert n == 96


def test_preview_damage_and_readout_known_shot():
    import preview
    g = flow.replay(flow.new_session("T1", 0, random.Random(5))); o = g.s.worms[1]
    # aim at the model's own landing point: find the angle whose bazooka lands nearest to it, then the engine damage must equal the preview's
    best = min(range(0, 181), key=lambda a: abs(preview.plan(g, 0, 0, "none", "bazooka", a, 70, 3)["impact"][0] - (o.x + .5)))
    pv = preview.plan(g, 0, 0, "none", "bazooka", best, 70, 3)
    ha, _ = flow.parse_human(g, 0, flow.human_move_text(0, "none", "bazooka", best, 70, 3, False))
    rec = g.step([{"action": ha, "invalid": None}, {"action": dict(flow.SKIP), "invalid": None}])
    assert rec["damage"].get(o.id, 0) == pv["dmg_model"]
    assert "lands at x=" in preview.readout(pv) and "if the model stays put" in preview.readout(pv)


def test_bot_match_plays_to_end_without_model():
    sess = flow.new_session("T3", 0, random.Random(21), opp="bot"); rng = random.Random(22); n = 0
    while not sess["end"] and n < 40:
        txt = flow.human_move_text(rng.choice([-4, 0, 4]), "none", "bazooka", rng.randint(20, 160), rng.randint(30, 95), 3, False)
        sess, g, err = flow.play_round(sess, None, txt); assert not err, err; n += 1       # model=None: any model call would crash
    assert sess["end"] and len(sess["acts"]) == len(sess["model_texts"]) <= 25 and sess["model_texts"][0].startswith("bot move: walk ")
    assert "bot" in flow.outcome_text(sess, flow.replay(sess)).lower() or "You win" in flow.outcome_text(sess, flow.replay(sess))
    s2 = flow.new_session("T3", 0, random.Random(21), opp="bot"); s2, _, _ = flow.play_round(s2, None, "bazooka angle=45 power=60")
    s1 = flow.new_session("T3", 0, random.Random(21), opp="bot"); s1, _, _ = flow.play_round(s1, None, "bazooka angle=45 power=60")
    assert s1["acts"] == s2["acts"]                                                           # deterministic per match


def test_ai_path_unchanged_with_fake_model_and_app_bot_fire():
    sess = flow.new_session("T4", 0, random.Random(5)); assert sess["opp"] == "ai"
    sess, g, err = flow.play_round(sess, M.FakeModel(), "bazooka angle=45 power=60"); assert not err and sess["model_texts"][0].startswith("(stub)")
    import app
    v = app.new_match("T4 islands", "A", True, app.OPP_LABELS[0]); assert v[0]["opp"] == "bot" and "Bot" in v[2]
    assert app.OPPS == {"VS BOT": "bot", "VS LLM": "ai"}
    v = app.fire(v[0], 0, "none", "bazooka", 45, 60, 3, False, True, app.OPP_LABELS[0]); assert "bot move" in v[4] and "Bot" in v[2]
    v = app.new_match("T4 islands", "A", True, app.OPP_LABELS[1]); v = app.fire(v[0], 0, "none", "bazooka", 45, 60, 3, False, True, app.OPP_LABELS[1]); assert "(stub)" in v[4]


def test_move_before_shooting_checkbox_inversion():
    # UI box 'Move before shooting' (default checked) == old 'Shoot first' unchecked; engine field shoot_first = not box
    import app
    import flow
    box_checked, box_unchecked = True, False
    assert flow.human_move_text(5, "none", "bazooka", 45, 60, 3, not box_checked) == "walk=5 bazooka angle=45 power=60"
    assert flow.human_move_text(5, "none", "bazooka", 45, 60, 3, not box_unchecked) == "bazooka angle=45 power=60 walk=5"
    import preview  # same text, same engine path: fire(..., shoot_first=not box) is unchanged
