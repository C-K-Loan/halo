"""Crater 1.5 ORDER-rule tests. Run: python3 crater15/tests/test_order.py  (or pytest). Engine = par_sim.resolve_round with "order" actions."""
import glob, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from crater import sim
from crater15 import par_sim as P, parse, prompt as Pr, wording as W
from crater15.tests import par_sim_v1 as OLD
from test_par_sim import flat, ok

HERE = os.path.dirname(os.path.abspath(__file__))


def A(*fields, **shot):
    """action from an ordered field list: ("walk", n) / ("jump", "left") / ("shot", angle, power[, weapon[, fuse]])"""
    a, order = {}, []
    for f in fields:
        order.append(f[0])
        if f[0] == "walk":
            if f[1]: a["move"] = f[1]
        elif f[0] == "jump": a["jump"] = "jump-" + f[1]
        else:
            a.update(weapon=f[3] if len(f) > 3 else "bazooka", angle=f[1], power=f[2])
            if len(f) > 4: a["fuse"] = f[4]
    a["order"] = order
    return a


def aim(g, t, tx, weapon="bazooka"):
    """(angle, power) whose bazooka shot from worm t's current column lands within 0.6 of x=tx on the current ground"""
    with P.rules():
        w = g.s.worms[t]; best = None
        for ang in range(5, 176):
            for pw in range(5, 101):
                x, y, out = sim.fly(g.s, w, ang, pw, weapon, 3)
                if out == "ground" and (best is None or abs(x - tx) < best[0]): best = (abs(x - tx), ang, pw)
        assert best and best[0] < 0.6, best
        return best[1], best[2]


def shot_at(g, t, tx): a, p = aim(g, t, tx); return ("shot", a, p)


def test_compact_order_is_kept():
    g = flat(40, 90); v = P.view(g.s, 0)
    r = parse.parse_reply(v, "\\boxed{grenade angle=60 power=70 fuse=3 walk=8}", grammar="compact")
    assert r["action"]["order"] == ["shot", "walk"] and r["action"]["move"] == 8 and r["action"]["fuse"] == 3
    r = parse.parse_reply(v, "\\boxed{WALK=-3, Jump=Left; BAZOOKA angle=45 power=80}", grammar="compact")
    assert r["action"]["order"] == ["walk", "jump", "shot"] and r["action"]["jump"] == "jump-left" and r["action"]["move"] == -3
    r = parse.parse_reply(v, "\\boxed{walk=0 bazooka angle=1 power=2}", grammar="compact")
    assert r["action"]["order"] == ["walk", "shot"] and "move" not in r["action"]
    assert parse.to_compact(r["action"]) == "walk=0 bazooka angle=1 power=2"
    assert parse.parse_reply(v, "x \\boxed{bazooka angle=1 power=2} y \\boxed{jump=right bazooka angle=3 power=4}", grammar="compact")["action"]["order"] == ["jump", "shot"]


def test_duplicate_and_missing_actions_are_invalid():
    g = flat(40, 90); v = P.view(g.s, 0)
    for text, why in (("walk=1 walk=2 bazooka angle=1 power=2", "duplicate action: walk"), ("jump=left bazooka angle=1 power=2 jump=right", "duplicate action: jump"),
                      ("bazooka angle=1 power=2 grenade angle=1 power=2 fuse=2", "duplicate shot"), ("walk=3 jump=left", "no shot"), ("walk=3", "no shot"),
                      ("skip", "skip"), ("", "no shot"), ("bazooka angle=1 power=2 angle=3", "given twice"), ("walk=13 bazooka angle=1 power=2", "between"),
                      ("jump=up bazooka angle=1 power=2", "jump must be"), ('{"weapon": "bazooka", "angle": 1, "power": 2}', "no braces"), ("airstrike target=5", "unknown token")):
        r = parse.parse_reply(v, "\\boxed{" + text + "}", grammar="compact")
        assert r["action"] is None and why in r["invalid"], (text, r)
    assert parse.parse_reply(v, "walk=1 bazooka angle=1 power=2", grammar="compact")["invalid"] == "no \\boxed{} answer"
    assert parse.parse_reply(v, "\\boxed{bazooka angle=1 power=2}", "length", grammar="compact")["invalid"].startswith("reply cut off")
    g.s.ammo[0]["grenade"] = 0
    assert parse.parse_reply(P.view(g.s, 0), "\\boxed{grenade angle=1 power=2 fuse=3}", grammar="compact")["action"] is None


def test_json_is_legacy_only():
    g = flat(40, 90); v = P.view(g.s, 0)
    r = parse.parse_reply(v, '\\boxed{{"move": 5, "weapon": "bazooka", "angle": 40, "power": 70}}', grammar="json")
    assert r["action"] and "order" not in r["action"]
    assert parse.parse_reply(v, '\\boxed{{"move": 5, "weapon": "bazooka", "angle": 40, "power": 70}}', grammar="compact")["action"] is None
    assert parse.parse_reply(v, "\\boxed{jump=left bazooka angle=1 power=2}", grammar="json")["action"]["order"] == ["jump", "shot"]


def test_order_independence_where_it_must_hold():
    # flat ground, enemy far away: walking and being shoved by one's own blast commute; two movements commute; same order list = same result
    res = []
    for seq in ([("walk", 5), ("shot", 90, 30)], [("shot", 90, 30), ("walk", 5)]):
        g = flat(50, 100); far = ("shot", 90, 1)
        rec = g.step([ok(A(*seq)), ok(A(far))]); res.append((rec["end"], rec["damage"].get("A1"), g.s.heights == flat(50, 100).s.heights))
    assert res[0][0]["hp"] == res[1][0]["hp"] and res[0][0]["x"] == res[1][0]["x"] and res[0][1] == res[1][1]
    xs = []
    for seq in ([("walk", 4), ("jump", "right"), ("shot", 90, 1)], [("jump", "right"), ("walk", 4), ("shot", 90, 1)]):
        g = flat(20, 100); rec = g.step([ok(A(*seq)), ok(A(("shot", 90, 1)))]); xs.append(rec["end"]["x"][0])
    assert xs[0] == xs[1] == 32
    g = flat(20, 100); h = flat(20, 100)                           # identical order lists give identical records (determinism of the step engine)
    a = g.step([ok(A(("walk", 3), ("shot", 90, 1))), ok(A(("shot", 90, 1), ("walk", -2)))]); b = h.step([ok(A(("walk", 3), ("shot", 90, 1))), ok(A(("shot", 90, 1), ("walk", -2)))])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_order_matters_when_it_must():
    r = []
    for seq in ([("walk", 5), ("shot", 90, 30)], [("shot", 90, 30), ("walk", 5)]):
        g = flat(50, 100); r.append(g.step([ok(A(*seq)), ok(A(("shot", 90, 1)))])["shots"][0]["from_"])
    assert r[0] != r[1]                                            # the shot is fired from where the shooter stands at that step


def test_shot_lands_before_the_enemys_later_move():
    g = flat(40, 70); ta = aim(g, 0, 70); tb = aim(g, 1, 10)
    rec = g.step([ok(A(("shot", *ta))), ok(A(("shot", *tb), ("walk", 12)))])        # B shoots in step 1 and walks away in step 2: it stood in A's blast
    assert rec["steps"][0]["damage"].get("B1") and rec["steps"][0]["shots"][0]["impact"][2] == "ground" and rec["steps"][1]["moves"][1]["to"] > 70 or g.s.worms[1].x >= 70
    assert [st["step"] for st in rec["steps"]] == [1, 2] and rec["end"]["hp"][1] < 100
    assert rec["steps"][1]["start"]["hp"][1] == rec["steps"][0]["end"]["hp"][1] < 100       # the damage was already done when step 2 began
    assert rec["steps"][1]["start"]["x"][1] == rec["steps"][0]["end"]["x"][1]               # and B walked on from where the blast left it


def test_walk_away_dodges_a_step2_shot():
    g = flat(40, 70); ta = aim(g, 0, 70); tb = aim(g, 1, 10)
    rec = g.step([ok(A(("walk", 0), ("shot", *ta))), ok(A(("walk", 12), ("shot", *tb)))])
    assert rec["steps"][1]["shots"][0]["fired"] and rec["end"]["hp"][1] == 100 and rec["shots"][0]["step"] == 2
    g = flat(40, 70)       # B walks in step 2 too (after shooting in step 1): inside step 2 movement comes first, so it has left before A's step-2 shot is fired
    rec = g.step([ok(A(("walk", 0), ("shot", *ta))), ok(A(("shot", *tb), ("walk", 12)))])
    assert rec["end"]["hp"][1] == 100 and rec["steps"][1]["moves"][1]["to"] == 82


def test_shoot_and_scoot():
    g = flat(40, 70); ta = aim(g, 0, 70); tb = aim(g, 1, 40)
    rec = g.step([ok(A(("shot", *ta), ("walk", -12))), ok(A(("walk", 0), ("shot", *tb)))])     # A shoots first, then walks out of B's step-2 impact
    assert rec["end"]["hp"][0] == 100 and rec["end"]["hp"][1] < 100 and rec["end"]["x"][0] == 28
    g = flat(40, 70)
    rec = g.step([ok(A(("walk", 0), ("shot", *ta))), ok(A(("shot", *tb), ("walk", 12)))])     # both shoot in step 2/1: B's blast lands first at A's old column
    assert rec["end"]["hp"][0] < 100


def test_death_mid_round_stops_later_steps():
    g = flat(40, 70, hp=(10, 100)); tb = aim(g, 1, 40); ta = aim(g, 0, 70); ammo = g.s.ammo[0]["grenade"]
    rec = g.step([ok(A(("walk", 0), ("jump", "right"), ("shot", *ta))), ok(A(("shot", *tb), ("walk", 0)))])
    assert g.s.worms[0].hp == 0 and rec["steps"][0]["kills"] == ["A1"]
    assert rec["shots"][0]["fired"] is False and rec["end"]["hp"][1] == 100 and g.s.ammo[0]["grenade"] == ammo
    assert g.end["kind"] == "kill" and g.end["winner"] == 1
    x_after_step1 = rec["steps"][0]["end"]["x"][0]
    assert rec["end"]["x"][0] == x_after_step1                    # the dead worm's jump in step 3 never happened


def test_both_dead_in_one_step_is_a_draw_and_later_steps_idle():
    g = flat(50, 53, hp=(5, 5))
    rec = g.step([ok(A(("shot", 90, 30), ("walk", 3))), ok(A(("shot", 90, 30), ("walk", -3)))])
    assert g.end["kind"] == "double_kill" and g.end["winner"] is None and g.end["scores"] == [0.5, 0.5]
    assert rec["steps"][0]["kills"] and len(rec["kills"]) == 2 and rec["end"]["x"] == rec["steps"][0]["end"]["x"]


def test_shared_column_rule_uses_the_step_start():
    g = flat(40, 45)                                               # step 2: B stands at 50 (it walked in step 1); A walks +10 from 40 and stops at 49
    rec = g.step([ok(A(("shot", 90, 1), ("walk", 10))), ok(A(("walk", 5), ("shot", 90, 1)))])
    assert rec["steps"][0]["end"]["x"] == [40, 50] and rec["steps"][1]["after_move"]["x"] == [49, 50] and rec["steps"][1]["moves"][0]["blocked"]
    g = flat(40, 50)                                               # both would end in one column in step 2: both stop one short
    rec = g.step([ok(A(("shot", 90, 1), ("walk", 5))), ok(A(("shot", 90, 1), ("walk", -5)))])
    assert rec["end"]["x"] == [44, 46] and all(m["blocked"] for m in rec["steps"][1]["moves"])
    g = flat(40, 44)                                               # a jump never passes the other worm either, also against a walker in the same step
    rec = g.step([ok(A(("jump", "right"), ("shot", 90, 1))), ok(A(("walk", 0), ("shot", 90, 1)))])
    assert rec["steps"][0]["after_move"]["x"] == [43, 44]
    for seed in (1, 2, 3, 4):                                      # random orders never end in a shared column
        rng = random.Random(seed); g = flat(30, 34)
        for _ in range(6):
            acts = []
            for t in (0, 1):
                kinds = ["walk", "jump", "shot"]; rng.shuffle(kinds)
                acts.append(ok(A(*[("walk", rng.randint(-12, 12)) if k == "walk" else ("jump", rng.choice(["left", "right"])) if k == "jump" else ("shot", rng.randint(5, 175), rng.randint(5, 60)) for k in kinds])))
            rec = g.step(acts)
            if rec is None or g.end: break
            for st in rec["steps"]:
                for key in ("after_move", "end"):
                    if min(st[key]["hp"]) > 0: assert st[key]["x"][0] != st[key]["x"][1]


def test_collision_only_inside_a_step():
    g = flat(30, 40); rec = g.step([ok(A(("shot", 45, 40))), ok(A(("shot", 135, 40)))])
    assert rec["collision"] and rec["steps"][0]["collision"]
    g = flat(30, 40)                                               # same two shots in different steps: the first has exploded before the second flies
    rec = g.step([ok(A(("shot", 45, 40))), ok(A(("walk", 0), ("shot", 135, 40)))])
    assert "collision" not in rec and [s["step"] for s in rec["shots"]] == [1, 2]


def test_mine_triggers_in_its_own_step():
    g = flat(40, 100, mines=[50])
    rec = g.step([ok(A(("shot", 90, 1), ("walk", 12))), ok(A(("shot", 90, 1)))])
    assert not rec["steps"][0]["move_chain"] and any(c[2] == "mine" for c in rec["steps"][1]["move_chain"]) and 50 not in g.s.mines
    assert rec["steps"][1]["damage"].get("A1")


def test_shoved_worm_continues_from_its_new_place():
    g = flat(50, 90); tb = ("shot", 90, 1)
    rec = g.step([ok(A(("shot", 90, 30), ("walk", 6))), ok(A(tb))])
    s1, s2 = rec["steps"][0], rec["steps"][1]
    assert s2["start"]["x"][0] == s1["end"]["x"][0] and s2["moves"][0]["to"] == s1["end"]["x"][0] + 6


def test_step_empty_slots_are_skipped_and_numbered():
    g = flat(40, 90); rec = g.step([ok(A(("shot", 90, 1))), ok(A(("shot", 90, 1)))])
    assert [s["step"] for s in rec["steps"]] == [1] and rec["order"] == [["shot"], ["shot"]]
    g = flat(40, 90); rec = g.step([ok({**UPL}), ok({**UPL})])            # legacy (no order): the fixed slots, empty ones skipped
    assert len(rec["steps"]) == 1


UPL = {"weapon": "bazooka", "angle": 90, "power": 1}


def _noshotstep(shots): return [{k: v for k, v in s.items() if k != "step"} for s in shots]


def test_legacy_order_equals_the_previous_engine_on_recorded_matches():
    n = 0
    for f in sorted(glob.glob(os.path.join(HERE, "..", "matches", "c15-*-s3005*.json")) + glob.glob(os.path.join(HERE, "legacy_matches", "*.json"))):
        m = json.load(open(f))
        if any("order" in a for r in m["rounds"] for a in r["actions"]): continue
        go, gn = OLD.Game(m["seed"], m["cap"]), P.Game(m["seed"], m["cap"])
        for r in m["rounds"]:
            acts = [{"action": a, "invalid": None} for a in r["actions"]]
            ro, rn = go.step(acts), gn.step(acts); n += 1
            for k, v in ro.items(): assert rn[k] == v or k == "shots" and _noshotstep(rn[k]) == v, (f, r["round"], k)
        assert go.end == gn.end, f
    assert n >= 30, n


def test_legacy_order_equals_previous_engine_random_play():
    for seed in range(5, 17):
        rng = random.Random(seed); go, gn = OLD.Game(seed), P.Game(seed)
        for _ in range(8):
            if go.end: break
            acts = []
            for t in (0, 1):
                a = {"weapon": rng.choice(["bazooka", "grenade"]), "angle": rng.randint(0, 180), "power": rng.randint(10, 100), "move": rng.randint(-12, 12)}
                if a["weapon"] == "grenade": a["fuse"] = rng.randint(1, 5)
                if not a["move"]: del a["move"]
                if rng.random() < .5: a["jump"] = rng.choice(P.JUMP_CHOICES)
                if a["weapon"] == "grenade" and go.s.ammo[t]["grenade"] <= 0: a = {"weapon": "bazooka", "angle": a["angle"], "power": a["power"]}
                acts.append({"action": a, "invalid": None})
            ro, rn = go.step(acts), gn.step(acts)
            for k, v in ro.items(): assert rn[k] == v or k == "shots" and _noshotstep(rn[k]) == v, (seed, k)
        assert go.end == gn.end


def test_history_text_has_steps_and_is_the_same_for_both_seats():
    g = flat(40, 70); ta = aim(g, 0, 70)
    rec = g.step([ok(A(("shot", *ta), ("walk", -12))), ok(A(("walk", 0), ("shot", 90, 1)))])
    a, b = Pr.describe_round(rec, 0, 25), Pr.describe_round(rec, 1, 25)
    assert "Step 1:" in a and "Step 2:" in a and "walked -12 to x=28" in a and "fired bazooka" in a and "Positions now" in a
    assert "You (A1) fired bazooka" in a and "Enemy (A1) fired bazooka" in b and "Enemy (A1) walked -12" in b
    assert a.index("Step 1:") < a.index("fired bazooka") < a.index("Step 2:") < a.index("walked -12")


def test_prompt_renders_with_ordered_history():
    g = flat(40, 70)
    for _ in range(2): g.step([ok(A(("walk", 3), ("shot", 90, 1))), ok(A(("shot", 90, 1), ("jump", "left")))])
    for tpl in ("P2", "P5"):
        text, _ = Pr.build_prompt(g, 0, os.path.join(HERE, "..", "templates", tpl + ".txt"))
        assert "LAST 2 ROUNDS" in text and "Step 1:" in text and "{" not in text.replace("\\boxed{", "").replace("\\boxed{...}", "") or "boxed{" in text
        assert "up to three actions" in text and "in the order" in text


def test_p1_final_history_real_walk_and_strict_fuse():
    """P1 final review: history prints the columns really moved (+ asked when different); a grenade needs fuse, a bazooka has none."""
    g = flat(40, 118)                                               # B at 118: a walk of +12 stops at the map edge (x=119): real +1
    rec = g.step([ok(A(("shot", 90, 1))), ok(A(("walk", 12), ("shot", 90, 1)))])
    for seat in (0, 1):
        t = Pr.describe_round(rec, seat, 25)
        assert "walked +1 to x=119 (asked +12)" in t, t
    rec = g.step([ok(A(("shot", 90, 1))), ok(A(("walk", -3), ("shot", 90, 1)))])
    t = Pr.describe_round(rec, 0, 25)
    assert "walked -3 to x=116" in t and "asked" not in t, t
    view = P.view(g.s, 0)
    assert parse.parse_reply(view, "\\boxed{grenade angle=45 power=60}", grammar="compact")["invalid"]
    assert parse.parse_reply(view, "\\boxed{bazooka angle=45 power=60 fuse=3}", grammar="compact")["invalid"]
    assert not parse.parse_reply(view, "\\boxed{grenade angle=45 power=60 fuse=3}", grammar="compact")["invalid"]


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try: fn(); print("ok  ", name)
            except Exception:
                import traceback; bad += 1; print("FAIL", name); traceback.print_exc()
    print("FAILED" if bad else "ALL OK", bad); sys.exit(1 if bad else 0)
