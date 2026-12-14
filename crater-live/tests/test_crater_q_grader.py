"""crater_q grader unit tests per family: right, wrong, tolerance edges, malformed box, cut reply, goal graded by running the engine. Run: python3 tests/test_crater_q_grader.py"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q_helpers import ROOT, Skip, run_all, scenes

from crater_q import engine as E
from crater_q.grader import grade, parse_kv
from crater_q.tolerances import tol_for, TOLERANCES
from crater_q.data import to_context

SC = scenes(3)[0][0]


def row(family, answer, **extra):
    return dict({"id": "t", "family": family, "prompt": "", "answer": answer, "scene": SC, "tol": tol_for(family), "map_seed": SC["map_seed"]}, **extra)


def box(s): return f"Let me think.\n\\boxed{{{s}}}"


def r(row_, text, **kw): return grade(row_, text, **kw)["reward"]


# ---- shot_landing: column within 1, out exact
def test_landing_right_wrong_edges():
    w = row("shot_landing", "x=57")
    assert r(w, box("x=57")) == 1 and r(w, box("x=56")) == 1 and r(w, box("x=58")) == 1
    assert r(w, box("x=55")) == 0 and r(w, box("x=59")) == 0 and r(w, box("x=out")) == 0
    assert r(w, box("57")) == 1 and r(w, box("x = +57")) == 1 and r(w, box("X=57.0")) == 1
    o = row("shot_landing", "x=out")
    assert r(o, box("x=out")) == 1 and r(o, box("out")) == 1 and r(o, box("x=119")) == 0 and r(o, box("x=0")) == 0


def test_landing_malformed():
    w = row("shot_landing", "x=57")
    for bad in ("x=57.5", "x=abc", "", "y=57", "x=57 x=57", "x=57 hp=3", "x=", "x=5 7", "hp=57", "bazooka angle=3 power=4"):
        assert r(w, box(bad)) == 0, bad
    assert r(w, "no box here x=57") == 0
    assert r(w, "\\boxed{x=57") == 0                       # unclosed (cut reply)
    assert r(w, box("x=57"), finish="length") == 0        # sampler says cut
    assert r(w, None) == 0 and r(w, "") == 0


def test_last_box_wins_and_nested_braces():
    w = row("shot_landing", "x=57")
    assert r(w, "\\boxed{x=10} then I correct: \\boxed{x=57}") == 1
    assert r(w, "\\boxed{x=57} oops \\boxed{x=10}") == 0
    assert r(w, "\\boxed{\\text{x=57}}") == 0              # nested braces are not a parsable box: wrong, not a crash


# ---- damage: each within 2
def test_damage_edges():
    w = row("damage", "dmgA=23 dmgB=0")
    assert r(w, box("dmgA=23 dmgB=0")) == 1 and r(w, box("dmgA=25 dmgB=2")) == 1 and r(w, box("dmgB=2, dmgA=21")) == 1
    assert r(w, box("dmgA=26 dmgB=0")) == 0 and r(w, box("dmgA=23 dmgB=3")) == 0 and r(w, box("dmgA=20 dmgB=0")) == 0
    assert r(w, box("dmgA=23")) == 0 and r(w, box("dmgA=23 dmgB=0 dmgC=1")) == 0 and r(w, box("23 0")) == 0 and r(w, box("dmgA=out dmgB=0")) == 0


# ---- move_outcome: exact
def test_move_exact():
    w = row("move_outcome", "x=44 hp=100")
    assert r(w, box("x=44 hp=100")) == 1 and r(w, box("hp=100, x=44")) == 1
    assert r(w, box("x=45 hp=100")) == 0 and r(w, box("x=44 hp=99")) == 0 and r(w, box("x=44")) == 0 and r(w, box("x=44 hp=out")) == 0


# ---- hit_column: engine run
def _hit_row():
    s = E.make_state(SC)
    x, y, o = E.shot(s, 0, "bazooka", 50, 60)
    col = E.col_of(x, o)
    ref = "bazooka angle=50 power=60"
    return row("hit_column", ref, tol=dict(tol_for("hit_column"), target=col, shooter="A1")), col


def test_hit_column_reference_and_tolerance():
    w, col = _hit_row()
    assert r(w, box("bazooka angle=50 power=60")) == 1
    # a different shot that lands exactly 2 away is right, 3 away wrong (search for them)
    res = {}
    for ang in range(20, 160):
        for pw in range(20, 100, 3):
            x, y, o = E.shot(E.make_state(SC), 0, "bazooka", ang, pw)
            if o in ("ground", "worm", "fuse"): res.setdefault(abs(E.col_of(x, o) - col), (ang, pw))
    for d, ok in ((2, 1), (3, 0)):
        a, p = res[d]
        assert r(w, box(f"bazooka angle={a} power={p}")) == ok, (d, a, p)


def test_hit_column_invalid_answers():
    w, col = _hit_row()
    for bad in ("bazooka angle=50 power=60 walk=3", "walk=3 bazooka angle=50 power=60", "jump=left bazooka angle=50 power=60", "bazooka angle=50", "bazooka angle=181 power=60",
                "bazooka angle=50 power=0", "grenade angle=50 power=60", "bazooka angle=50 power=60 fuse=3", "cluster angle=50 power=60", "bazooka angle=50.5 power=60",
                "bazooka angle = 50 power=60", '{"weapon":"bazooka","angle":50,"power":60}', "skip", "", "bazooka angle=50 power=60 grenade angle=1 power=1 fuse=1"):
        assert r(w, box(bad)) == 0, bad
    assert r(w, "\\boxed{bazooka angle=50 power=60", ) == 0 and r(w, box("bazooka angle=50 power=60"), finish="length") == 0


def test_hit_column_grenade_needs_ammo_and_out_is_wrong():
    w, col = _hit_row()
    sc0 = json.loads(json.dumps(SC)); sc0["ammo"]["A1"]["grenade"] = 0
    # find a grenade that hits col within 2 with ammo
    found = None
    for ang in range(10, 170, 2):
        for pw in range(20, 100, 4):
            x, y, o = E.shot(E.make_state(SC), 0, "grenade", ang, pw, 3)
            if o in ("ground", "worm", "fuse") and abs(E.col_of(x, o) - col) <= 2: found = (ang, pw); break
        if found: break
    if found:
        ans = f"grenade angle={found[0]} power={found[1]} fuse=3"
        assert r(w, box(ans)) == 1
        w0 = dict(w, scene=sc0); assert r(w0, box(ans)) == 0                    # no grenade left
    out = row("hit_column", "x", tol=dict(tol_for("hit_column"), target=0, shooter="A1"))
    assert r(out, box("bazooka angle=0 power=100")) == 0                         # leaves the map


def test_context_form_scene_and_tol_as_json_strings():
    w, col = _hit_row()
    c = to_context(w)
    assert isinstance(c["scene"], str) and isinstance(c["tol"], str)
    assert r(c, box("bazooka angle=50 power=60")) == 1
    f = to_context(row("damage", "dmgA=1 dmgB=2"))
    assert r(f, box("dmgA=1 dmgB=2")) == 1


def test_tolerance_table_matches_3d():
    assert TOLERANCES["shot_landing"]["within"] == 1 and TOLERANCES["shot_landing"]["out"] == "exact"
    assert TOLERANCES["damage"]["within"] == 2 and TOLERANCES["move_outcome"]["within"] == 0 and TOLERANCES["hit_column"]["within"] == 2


def test_parse_kv_reasons():
    assert parse_kv("x=3", "shot_landing") == ({"x": 3}, None)
    assert parse_kv("x=3 hp=4", "move_outcome") == ({"x": 3, "hp": 4}, None)
    assert parse_kv("dmga=1 dmgb=2", "damage")[0] == {"dmgA": 1, "dmgB": 2}
    assert parse_kv("x=out", "move_outcome")[0] is None


def test_grade_cpu_time_is_small():
    w, col = _hit_row()
    fw = row("shot_landing", "x=57")
    t = time.process_time(); n = 300
    for _ in range(n): grade(fw, box("x=57"))
    fwd = (time.process_time() - t) / n * 1000
    t = time.process_time()
    for _ in range(n): grade(w, box("bazooka angle=50 power=60"))
    goal = (time.process_time() - t) / n * 1000
    print(f"   grade() cpu: forward {fwd:.3f} ms, goal (engine run) {goal:.3f} ms")
    assert fwd < 5 and goal < 50


def test_unimplemented_family_is_loud():
    try:
        grade(dict(row("shot_landing", "x=1"), family="knock_back"), box("x=1")); assert False
    except NotImplementedError:
        pass


if __name__ == "__main__": run_all(globals())
