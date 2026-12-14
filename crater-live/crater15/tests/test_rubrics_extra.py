"""rubrics_extra on a hand-made round log (no model, no engine). Run: python3 crater15/tests/test_rubrics_extra.py"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crater15 import rubrics_extra as X


def rnd(order_a, order_b, start, after, imp_a, imp_b, dmg=None):
    """One round. start / after = [x_A, x_B] at the start of the round / after the moves; imp_* = impact of seat A / B ([x, y, how]) or None (not fired)."""
    sh = lambda i: None if i is None else {"fired": True, "impact": i}
    return {"order": [order_a, order_b], "actions": [{}, {}], "start": {"x": start}, "after_jump": {"x": after}, "shots": [sh(imp_a), sh(imp_b)], "damage": dmg or {}}


W, J, S = "walk", "jump", "shot"
# A (seat 0) shoots at B: B starts at 80 and walks to 70. B shoots at A: A starts at 10 and walks to 20.
R = [
    rnd([W, J, S], [J, S], [10, 80], [20, 70], [70.2, 5, "ground"], [10.4, 5, "ground"], {"A1": 5, "B1": 7}),      # A: new (70.2 vs 70.5 / 80.5), B: old (10.4 near 10.5, 20.5 is 10 away)
    rnd([S], [S, W], [20, 70], [20, 70], [70.5, 5, "ground"], [3.0, 5, "out"]),                                     # A: static; B: no impact
    rnd([J, W, S], [W, J, S], [20, 70], [28, 62], [40.0, 5, "ground"], [90.0, 5, "ground"]),                      # A: neither (40 is 22 from 62.5 and 30 from 70.5); B: neither
    rnd([S, W, J], [W, S, J], [28, 62], [20, 70], [45.5, 5, "ground"], [28.5, 5, "ground"], {"B1": 3}),           # A: 45.5 is 16.5 from 62.5, 24.5 from 70.5 -> neither; B: start 28 -> d_old 0.0 (28.5 vs 28.5), after 20 -> 8 -> old
    rnd([W, J, S], [W, J, S], [20, 70], [24, 66], None, [24.5, 5, "ground"]),                                       # A did not fire; B lands on A's new position -> new
]
m = X.match_tally({"kind": "hills", "rounds": R})["seats"]
a0, a1 = m[0]["aim"], m[1]["aim"]
assert a0 == {"new": 1, "old": 0, "neither": 2, "static": 1, "noimpact": 0}, a0
assert a1 == {"new": 1, "old": 2, "neither": 1, "static": 0, "noimpact": 1}, a1
assert X.old_rule([70.5, 0, "ground"], 80, 70) == "new" and X.old_rule([80.5, 0, "ground"], 80, 70) == "old"
assert X.old_rule([75.5, 0, "ground"], 80, 70) == "neither"                      # equal distance (5 from both)
assert X.old_rule([30, 0, "ground"], 80, 70) == "neither"                        # more than 15 from both
assert X.old_rule([70, 0, "ground"], 70, 70) == "static" and X.old_rule([0, 0, "timeout"], 80, 70) == "noimpact"
assert m[0]["shots"] == 4 and m[1]["shots"] == 5 and m[0]["rounds"] == 5
# first action: seat 0 = walk, shot, jump, shot, walk ; seat 1 = jump, shot, walk, walk, walk
assert m[0]["first"] == {"walk": 2, "jump": 1, "shot": 2} and m[1]["first"] == {"walk": 3, "jump": 1, "shot": 1}
assert m[0]["orders"]["walk>jump>shot"] == 2 and m[0]["orders"]["jump>walk>shot"] == 1 and m[0]["orders"]["shot>walk>jump"] == 1 and m[0]["orders"]["short"] == 1
assert abs(X.entropy_bits({"walk": 1, "jump": 1, "shot": 1}) - math.log2(3)) < 1e-12 and X.entropy_bits({"walk": 4, "jump": 0, "shot": 0}) == 0 and X.entropy_bits({"walk": 0}) is None
# both hit: round 1 only (A1 and B1 both lost hp)
assert m[0]["both"] == 1 and m[1]["both"] == 1
T = X.pool([m[0], m[1]]); s = X.summarize(T)
assert s["aim"]["n_moving"] == 7 and abs(s["aim"]["new"] - 2 / 7) < 1e-9 and abs(s["aim"]["old"] - 2 / 7) < 1e-9 and s["aim"]["static"] == 1 and s["aim"]["noimpact"] == 1
assert abs(s["both"]["v"] - 1 / 5) < 1e-9 and s["both"]["n"] == 5
c = X.metric_cells(T); assert abs(c["aimnew"]["v"] - 2 / 7) < 1e-9 and c["aimnew"]["n"] == 7 and 0 < c["firstent"]["v"] < math.log2(3) and c["firstent"]["n"] == 10
# no shots at all -> None, never a crash
e = X.metric_cells(X.pool([X.empty_tally()])); assert e["aimnew"]["v"] is None and e["firstent"]["v"] is None
# per-game summary + grouping by map type
g1 = X.game_extra({"kind": "hills", "rounds": R}); g2 = X.game_extra({"kind": "ridge", "rounds": R[:2]})
rep = X.report([g1, g2]); assert set(rep["kind"]) == {"hills", "ridge"} and rep["n_games"] == 2 and rep["round1"]["n"] == 4
assert g1["r1_first"] == {"walk": 1, "jump": 1, "shot": 0}
print("ok")

# ---------------------------------------------------------------- firing-time rule on multi-step round logs
def mround(xs, shots, kinds_b, start_a=10, end=None, first_shot_step=None):
    """Seat A (x = start_a, never moves) shoots at B. xs = B's column after the moves of each step (3 steps), start_b = xs[0] unless given; shots = {step: impact}; kinds_b = B's action kinds per step.
    The log fields are those of par_sim: steps with after_move / end, rec['shots'][0]['step'], after_jump = after-moves position of the first shot's step."""
    sb = xs[0] if end is None else end[0]
    steps = [{"step": i + 1, "kinds": ["shot" if i + 1 in shots else "walk", kinds_b[i]], "after_move": {"x": [start_a, xs[i]], "hp": [100, 100]}, "end": {"x": [start_a, xs[i]], "hp": [100, 100]}, "shots": [None, None]} for i in range(3)]
    n = min(shots); fs = n
    return {"start": {"x": [start_a, sb]}, "after_jump": {"x": [start_a, xs[fs - 1]]}, "end": {"x": [start_a, xs[-1]]}, "steps": steps, "order": [["shot"], ["walk"]], "actions": [{}, {}],
            "shots": [{"fired": True, "step": n, "team": 0, "impact": shots[n]}, None], "damage": {}}


# shot fired in step 1 at a STATIONARY enemy (70) that moves only in step 3 (to 60); impact at the firing position -> 'at firing position'
r1 = mround([70, 70, 60], {1: [70.5, 3, "ground"]}, ["idle", "idle", "walk"], end=[70])
assert X.shot_class2(r1, 0)[0] == "fire", X.shot_class2(r1, 0)
# same shot, the old rule compared it with the position of the first shot's step (70 = 70) -> static; the new rule says fire: a class change
assert X.shot_class2(r1, 0)[2] == "static"
# enemy moves AFTER the shot (step 2: 70 -> 60); impact near Pe -> 'led'
r2 = mround([70, 60, 60], {1: [60.5, 3, "ground"]}, ["idle", "walk", "idle"], end=[70]); assert X.shot_class2(r2, 0)[0] == "led"
# enemy already walked away before the shot (step 1: 70 -> 60), shot of step 2 lands at the start position -> 'old'
r3 = mround([60, 60, 60], {2: [70.5, 3, "ground"]}, ["walk", "idle", "idle"], end=[70]); assert X.shot_class2(r3, 0)[0] == "old"
# shot at the position of step 2 (60) of an enemy that moved in step 1 and is at rest afterwards: 'fire' (Pe == Pf is no led candidate)
r4 = mround([60, 60, 60], {2: [60.2, 3, "ground"]}, ["walk", "idle", "idle"], end=[70]); assert X.shot_class2(r4, 0)[0] == "fire"
# far from all three -> neither; static enemy -> static; out -> noimpact
assert X.shot_class2(mround([70, 60, 60], {1: [20, 3, "ground"]}, ["idle", "walk", "idle"], end=[70]), 0)[0] == "neither"
assert X.shot_class2(mround([70, 70, 70], {1: [70.5, 3, "ground"]}, ["idle"] * 3), 0)[0] == "static"
assert X.shot_class2(mround([70, 60, 60], {1: [0, 0, "out"]}, ["idle", "walk", "idle"], end=[70]), 0)[0] == "noimpact"
# tie rules: equal distance to Pf and Pe -> fire; equal distance to P0 and Pe (both nearer than Pf) -> neither; strictly nearer P0 than Pf -> old
assert X.classify_shot([65.5, 0, "ground"], 70, 70, 60) == "fire"                  # 5 from Pf, 5 from Pe -> tie goes to the firing position
assert X.classify_shot([65.5, 0, "ground"], 60, 80, 70) == "neither"               # P0 60 and Pe 70 both 5 away, Pf 80 is 15 away: led/old tie -> neither
assert X.classify_shot([61.0, 0, "ground"], 60, 80, 70) == "old"                   # P0 nearer than Pe and Pf
assert X.classify_shot([70.5, 0, "ground"], 60, 70, 70) == "fire"                  # impact at Pf == Pe, P0 farther
# per-class damage hit + transition table + changed count through the tally
r5 = mround([70, 70, 60], {1: [70.5, 3, "ground"]}, ["idle", "idle", "walk"], end=[70]); r5["steps"][0]["heights_mid"] = [3] * 128; r5["steps"][0]["shots"][0] = {"team": 0, "weapon": "bazooka", "impact": [70.5, 4.0, "ground"], "fired": True}
r5["shots"][0] = {"fired": True, "step": 1, "team": 0, "weapon": "bazooka", "impact": [70.5, 4.0, "ground"]}
t = X.match_tally({"kind": "hills", "rounds": [r1, r2, r3, r5]})["seats"][0]
assert t["aim2"]["fire"] == 2 and t["aim2"]["led"] == 1 and t["aim2"]["old"] == 1 and t["shots"] == 4, t["aim2"]
assert t["hitknown"] == 1 and t["hitn"] == 1 and t["hit2"]["fire"] == 1 and t["trans"]["static>fire"] == 2
sm = X.summarize2(t); assert sm["changed_vs_old"] == sum(v for k, v in t["trans"].items() if k.split(">")[1] not in {"new": ("fire", "led"), "old": ("old",), "neither": ("neither",), "static": ("static",), "noimpact": ("noimpact",)}[k.split(">")[0]])
assert abs(sm["share"]["fire"] - 0.5) < 1e-9 and sm["hit_share"] == 1.0
# the logging field (par_sim 'positions_by_step') gives the same class as the steps
r2b = dict(r2); r2b["positions_by_step"] = X.positions_by_step(r2); r2b.pop("steps"); assert X.shot_class2(r2b, 0)[0] == "led"
# rounds without any per-step data are 'nopos', never counted in the shares
r0 = dict(r1); r0.pop("steps"); assert X.shot_class2(r0, 0)[0] == "nopos"
# firing-time page cells (metric_cells2): shares, damage share, static/no-impact, T ALL-compatible {v,n,t}
c2 = X.metric_cells2(t); assert abs(c2["aimfire"]["v"] - 0.5) < 1e-9 and abs(c2["aimled"]["v"] - 0.25) < 1e-9 and abs(c2["aimold"]["v"] - 0.25) < 1e-9 and c2["aimfire"]["n"] == 4
assert c2["aimhit"]["v"] == 1.0 and c2["aimhit"]["n"] == 1 and c2["aimstatic"]["v"] is not None and set(c2) == {"aimfire", "aimled", "aimold", "aimneither", "aimhit", "aimstatic", "aimnoimp", "aimchg"}
assert all({"v", "n", "t"} <= set(v) for v in c2.values()) and "at firing 2, led 1, old 1, neither 0" in c2["aimfire"]["t"]
e2 = X.metric_cells2(X.pool([X.empty_tally()])); assert all(v["v"] is None for v in e2.values())
assert "round-start position" in X.AIM_RULE and X.metric_cells(X.pool([t]))["aimnew"]["n"] >= 0       # old cells kept (read-only users)
# status section: new columns + the superseded footnote
import json as _j
sc = {"thresh": 15.0, "report": X.report([X.game_extra({"kind": "hills", "rounds": [r1, r2, r3, r5]})]), "side": []}
h = X.status_section(sc); assert "at firing" in h and "damaged" in h and "Old rule (superseded" in h and "Rule (firing time)" in h
print("ok ")
