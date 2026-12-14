"""Rubric tests on a hand-made round log (no engine, no model) plus one real bot match. Run: python3 crater15/tests/test_rubrics.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crater15 import rubrics as R

BZ = {"weapon": "bazooka", "angle": 45, "power": 50}


def rec(n, xs, acts, shots, damage, collision=None):
    r = {"round": n, "actions": acts, "after_jump": {"x": xs}, "shots": shots, "damage": damage}
    if collision: r["collision"] = collision
    return r


def sh(ix, out="ground"): return {"fired": True, "impact": [ix, 20, out]}


# round 0: A hits B (B at 30, impact 30.5 -> error 0), B's shot left the map (error 60); round 1: both lose hp, shots collided; round 2: nothing
meta = {"seed": 1, "end": {"kind": "cap"}, "rounds": [
    rec(0, [10, 30], [BZ, BZ], [sh(30.5), sh(0, "out")], {"B1": 20}),
    rec(1, [10, 30], [BZ, BZ], [sh(25.5), sh(15.5)], {"A1": 10, "B1": 12}, collision={"step": 4}),
    rec(2, [10, 30], [BZ, BZ], [sh(28.5), sh(12.5)], {})]}


def test_hits_dealt_aim():
    r = R.match_rubrics(meta, oracle=False); A, B = r["seats"][0], r["seats"][1]
    assert A["shots"] == 3 and A["hits"] == 2 and A["dealt"] == 32 and B["hits"] == 1 and B["dealt"] == 10
    assert A["aim"] == [0.0, 5.0, 2.0] and B["aim"] == [60.0, 5.0, 2.0]


def test_collision_and_both_hit():
    r = R.match_rubrics(meta, oracle=False)
    assert r["rounds"] == 3 and r["collisions"] == 1 and r["both_hit"] == 1


def test_bot_match_runs():
    m = json.load(open(os.path.join(os.path.dirname(__file__), "..", "matches", "c15-naive-s3005.json"))); r = R.match_rubrics(m)
    assert r["rounds"] == 6 and r["collisions"] == 1 and r["both_hit"] == 1 and r["seats"][0]["shots"] == 6 and r["seats"][0]["oracle"] >= 0


def tally(**kw):
    T = R.new_tally(); T.update(kw); return T


def test_metrics_formulas():
    # seat with 4 rounds: dealt 20 of oracle 40, 2 hits, aims [0, 20, 40, 60], self-damage 25 in 1 round, 3 of 4 weapons match, 1 wasted grenade, 5 calls / 4 valid
    T = tally(rounds=4, shots=4, hits=2, dealt=20, oracle=40, aim=[0.0, 20.0, 40.0, 60.0], selfdmg=25, selfhits=1, wmatch=3, wn=4, wasted=1, combo=6, combo_best=4, calls=5, valid=4)
    m = R.metrics([(T, 1)])
    assert m["share"]["v"] == 0.5 and m["hit"]["v"] == 0.5 and m["valid"]["v"] == 0.8 and m["weapon"]["v"] == 0.75 and m["safe"]["v"] == 0.75
    assert abs(m["aim"]["v"] - (1 - 30 / 40)) < 1e-9 and abs(m["aim1"]["v"] - (1 - 10 / 40)) < 1e-9 and abs(m["aim2"]["v"] - 0.0) < 1e-9     # 2nd half mean 50 -> capped at 40 -> 0
    assert m["hpkept"]["v"] == 0.75 and m["ammo"]["v"] == 0.8 and m["combo"]["v"] == 6 and m["combobest"]["v"] == 4 and m["aim_raw"]["v"] == 30.0
    # score = 35*0.5 + 20*0.5 + 15*0.8 + 15*0.75 + 15*1 = 17.5 + 10 + 12 + 11.25 + 15
    assert abs(m["score"]["v"] - 65.75) < 1e-9
    assert R.metrics([(T, None)])["score"]["v"] is None                       # unfinished match: no outcome, no score
    assert R.metrics([(tally(), 1)])["share"]["v"] is None                    # no rounds: n/a, never a made-up number


def test_pooled_and_halves():
    A = tally(rounds=2, aim=[0.0, 40.0], dealt=10, oracle=10, calls=2, valid=2, wn=2); B = tally(rounds=1, aim=[20.0], dealt=0, oracle=30, calls=2, valid=1, wn=1)
    m = R.metrics([(A, 1), (B, 0)])
    assert m["share"]["v"] == 0.25 and m["valid"]["v"] == 0.75 and m["aim"]["n"] == 3
    assert m["aim1"]["n"] == 1 and m["aim2"]["n"] == 1                        # B has one shot: no halves (dashboard needs >= 2)


def test_add_round_tally():
    rec = lambda dmg, w, ix: {"actions": [{"weapon": w, "angle": 45, "power": 50}] * 2, "after_jump": {"x": [10, 30]}, "shots": [sh(ix), sh(0, "out")], "damage": dmg}
    T = R.new_tally(); R.add_round(T, rec({"B1": 20}, "grenade", 30.5), 0, {"dmg": 40, "weapon": "bazooka", "self": 0}); R.add_round(T, rec({}, "grenade", 25.5), 0, {"dmg": 10, "weapon": "grenade", "self": 7})
    assert T["rounds"] == 2 and T["hits"] == 1 and T["dealt"] == 20 and T["oracle"] == 50 and T["wmatch"] == 1 and T["wn"] == 2 and T["wasted"] == 1 and T["selfhits"] == 1 and T["aim"] == [0.0, 5.0]




# ---- IDLE is truly idle; own-blast hit / self-damage
def _close_state(gap):
    from crater15 import par_sim as P
    s = P.Game(50100000, 25).s.copy(); s.worms[1].x = s.worms[0].x + gap; return P, s


def test_idle_never_damages_anyone():
    P, s = _close_state(3)                                   # two worms 3 columns apart: inside a bazooka blast (radius 6)
    with P.rules():
        r = P.resolve_round(s.copy(), [dict(R.IDLE), dict(R.IDLE)])
        assert r["damage"] == {} and not any(x and x["fired"] for x in r["shots"])
        # a shooter against an idle enemy: the idler fires nothing and loses hp only to the shooter's blast, the shooter's hp is untouched by the idler
        r2 = P.resolve_round(s.copy(), [{"weapon": "bazooka", "angle": 90, "power": 1}, dict(R.IDLE)])
        assert not r2["shots"][1]["fired"]
        r3 = P.resolve_round(s.copy(), [dict(R.IDLE), {"weapon": "bazooka", "angle": 90, "power": 1}])
        assert r3["damage"].get("B1", 0) > 0 and r3["damage"].get("A1", 0) > 0     # the OTHER (shooting) seat's lob hurts both: it is its own blast, idle did not cause it
        # regression: the old IDLE (no order -> the default shot) was a 1-power lob that damaged the idler (36 hp) AND the other worm
        old = {"weapon": "bazooka", "angle": 90, "power": 1}
        ro = P.resolve_round(s.copy(), [dict(R.IDLE), dict(old)])
        assert ro["shots"][1]["fired"] and ro["damage"].get("A1", 0) > 0
        rn = P.resolve_round(s.copy(), [dict(R.IDLE), dict(R.IDLE)])
        assert rn["damage"].get("A1", 0) == 0 and rn["damage"].get("B1", 0) == 0


def test_oracle_self_damage_not_contaminated_by_idle_enemy():
    P, s = _close_state(3)
    class G_: pass
    g = G_(); g.s = s
    acts = [{"weapon": "bazooka", "angle": 90, "power": 1, "order": ["walk"], "move": 0}, dict(R.IDLE)]       # seat 0 itself idle too: nothing hurts it
    assert R.oracle_round(g, acts, 0)["self"] == 0


def test_own_blast_attribution_and_fallback():
    # a step log: seat 0 fires a bazooka whose blast sits ON worm 1's column (and far from worm 0): only seat 0 has an own-blast hit, seat 1 fired nothing
    h = [50] * 120
    st = {"after_move": {"x": [10, 40], "hp": [100, 100]}, "heights_mid": h, "shots": [{"fired": True, "impact": [40.5, 51.0, "ground"]}, None], "shot_chain": [[40.5, 51.0, "bazooka", 0]]}
    r = {"steps": [st]}
    d, own = R.own_blast(r, 0); assert d > 0 and own == 0
    assert R.own_blast(r, 1) == (0, 0)
    assert R.own_blast({"steps": []}, 0) is None and R.own_blast({}, 0) is None             # no step log: None (legacy hit used)
    # blast on the SHOOTER itself: self-damage, no hit
    st2 = dict(st, shots=[{"fired": True, "impact": [10.5, 51.0, "ground"]}, None], shot_chain=[[10.5, 51.0, "bazooka", 0]])
    d2, own2 = R.own_blast({"steps": [st2]}, 0); assert d2 == 0 and own2 > 0
    T = R.new_tally(); rec = {"shots": [{"fired": True, "impact": [10.5, 51.0, "ground"]}, {"fired": False}], "damage": {"A1": own2, "B1": 5}, "actions": [BZ, BZ], "after_jump": {"x": [10, 40]}, "steps": [st2]}
    R.add_round(T, rec, 0, None)
    m = R.metrics([(T, None)])
    assert T["hits"] == 1 and T["ownhits"] == 0                      # legacy: enemy lost 5 hp (e.g. from its own blast) = a hit; own-blast: no hit
    assert m["hit"]["v"] == 0.0 and m["hitany"]["v"] == 1.0 and m["selfturn"]["v"] == own2


if __name__ == "__main__":
    for k, v in sorted(globals().items()):
        if k.startswith("test_"): v(); print("ok", k)
