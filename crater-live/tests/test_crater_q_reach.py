"""reach_column family grader (right / wrong / trivial / invalid shot-in-box / malformed / cut), solvability, shortcut filter, leakage, counts. Run: python3 tests/test_crater_q_reach.py"""
import json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
from crater_q_helpers import ROOT, DATASET, DATASET_V1, Skip, run_all, rows, scenes, small_dataset

from crater_q import engine as E, families as F, generate as G
from crater_q.grader import grade
from crater_q.tolerances import tol_for, TOLERANCES, SHARES_3D


def box(s): return f"Let me think.\n\\boxed{{{s}}}"


def _reach_rows(name="train"): return [r for r in rows(name) if r["family"] == "reach_column"]


def _find_cand():
    """a deterministic kept candidate (and its scene) built in memory, so grader tests do not need the full build"""
    for k, (sc, _) in enumerate(scenes(30)):
        for t in range(6):
            c = F.cand_reach_column(sc, random.Random(f"x{k}|{t}"))
            if c and not c["drop"]: return sc, c
    raise AssertionError("no candidate")


def _row(sc, c):
    return {"id": "t", "family": "reach_column", "prompt": c["prompt"], "answer": c["answer"], "scene": sc, "tol": c["tol"], "map_seed": sc["map_seed"], "params": c["params"]}


def test_grader_right_wrong_and_any_solution():
    sc, c = _find_cand(); r = _row(sc, c)
    assert grade(r, box(c["answer"]))["reward"] == 1.0
    for s in c["truth"]["solutions"]: assert grade(r, box(s))["reward"] == 1.0, s       # ANY sequence the engine confirms
    assert grade(r, box("walk=0"))["reward"] == 0.0
    sols = set(c["truth"]["solutions"])
    wrong = [E.compact_moves(pl) for pl in F.PLANS if E.compact_moves(pl) not in sols]
    n = sum(grade(r, box(w))["reward"] for w in wrong[:60]); assert n == 0
    g = grade(r, box(c["answer"])); assert g["parsed"]["col"] == c["params"]["target"] and g["parsed"]["alive"]


def test_exact_column_no_tolerance():
    sc, c = _find_cand(); r = _row(sc, c); assert TOLERANCES["reach_column"]["within"] == 0 and c["tol"]["within"] == 0
    tgt = c["params"]["target"]; mover = E.TEAM_OF[c["params"]["mover"]]
    near = 0
    for pl in F.PLANS:
        x, alive, _ = E.run_moves_goal(sc, mover, pl)
        if alive and abs(x - tgt) == 1:
            assert grade(r, box(E.compact_moves(pl)))["reward"] == 0.0; near += 1
    assert near > 0


def test_invalid_answers_score_zero():
    sc, c = _find_cand(); r = _row(sc, c); a = c["answer"]
    bad = [a + " bazooka angle=45 power=50", "bazooka angle=45 power=50", "grenade angle=45 power=50 fuse=3", a + " grenade angle=45 power=50 fuse=3", "walk=13", "walk=-13",
           "walk=2 walk=3", "jump=left jump=right", "jump=up", "jump=right walk=x", "", "   ", "walk 5", "angle=40", '{"walk": 5}', "walk=5 'jump=left'", "teleport=3", "walk=3 jump=left walk=2"]
    for b in bad:
        g = grade(r, box(b)); assert g["reward"] == 0.0 and g["parsed"] is None, (b, g)
    assert "shot is not allowed" in grade(r, box(a + " bazooka angle=45 power=50"))["reason"]
    # malformed / cut / not text
    assert grade(r, "no box here")["reward"] == 0 and grade(r, "\\boxed{" + a)["reward"] == 0
    assert grade(r, box(a), finish="length")["reward"] == 0 and grade(r, None)["reward"] == 0
    # the last closed box wins
    assert grade(r, box("walk=0") + "\n" + box(a))["reward"] == 1.0 and grade(r, box(a) + "\n" + box("walk=0"))["reward"] == 0.0
    # format tolerance (game grammar): case, plus sign, spaces around =, commas
    assert grade(r, box(a.upper().replace("WALK=", "Walk = +")))["reward"] in (0.0, 1.0)   # parses (no crash)


def test_trivial_stay_and_single_walk_are_never_kept_questions():
    sc, c = _find_cand(); mover = E.TEAM_OF[c["params"]["mover"]]
    st = sc["start"][c["params"]["mover"]]
    r = _row(sc, c)
    assert grade(r, box("walk=0"))["reward"] == 0.0 and st != c["params"]["target"]
    # a scene whose reachable columns are all trivially reachable (flat, empty) has no eligible target: the family yields nothing
    flat = json.loads(json.dumps(sc)); flat["heights"] = [20] * 120; flat["mines"] = []; flat["crates"] = []
    flat["start"] = {"A1": 30, "B1": 90}
    outs = [F.cand_reach_column(flat, random.Random(k)) for k in range(20)]
    assert all(o["drop"] == "no_eligible_target" for o in outs), Counter(o["drop"] for o in outs)


def test_solvability_every_row_exact_search():
    """Independent search over ALL allowed plans (not the generator's table): every row has >= 1 solution, the reference and the stored list match the search exactly."""
    rs = _reach_rows("train") + _reach_rows("heldout")
    assert len(rs) > 500
    for r in rs:
        sc, mover, tgt = r["scene"], E.TEAM_OF[r["tol"]["mover"]], r["tol"]["target"]
        found = sorted(E.compact_moves(pl) for pl in F.PLANS if (lambda t: t[1] and t[0] == tgt)(E.run_moves_goal(sc, mover, pl)[:2]))
        assert found, r["id"]
        assert len(found) == r["axes"]["n_solutions"], r["id"]
        assert r["answer"] in found and grade(r, box(r["answer"]))["reward"] == 1.0, r["id"]


def test_shortcut_filter_naive_plan_fails_and_no_single_walk():
    """Every kept row: no single walk solves it, and no plan that works in the FLAT world (no terrain, mines, crates) works in the real scene."""
    for r in _reach_rows("train")[:300]:
        sc, mover, tgt = r["scene"], E.TEAM_OF[r["tol"]["mover"]], r["tol"]["target"]
        sx = sc["start"][r["tol"]["mover"]]; assert tgt != sx
        flat = E.make_state(sc, heights=[sc["heights"][sx]] * E.W, mines=[], crates=[], start={**sc["start"], E.IDS[1 - mover]: 0 if sx >= 60 else E.W - 1})
        real = E.make_state(sc)
        for pl in F.PLANS:
            a = E.move_actions(flat, mover, list(pl))
            if a["hp"] > 0 and a["x"] == tgt:
                b = E.move_actions(real, mover, list(pl)); assert not (b["hp"] > 0 and b["x"] == tgt), (r["id"], pl)
            if len(pl) == 1 and pl[0][0] == "walk":
                b = E.move_actions(real, mover, list(pl)); assert not (b["hp"] > 0 and b["x"] == tgt), (r["id"], pl)


def test_obstacles_matter_counterfactual_changes_answer():
    """Removing the terrain/mines (flat world) makes the reference answer stop working in most rows (the answer changes)."""
    n = ch = 0
    for r in _reach_rows("train")[:200]:
        sc, mover, tgt = r["scene"], E.TEAM_OF[r["tol"]["mover"]], r["tol"]["target"]; sx = sc["start"][r["tol"]["mover"]]
        flat = E.make_state(sc, heights=[sc["heights"][sx]] * E.W, mines=[], crates=[], start={**sc["start"], E.IDS[1 - mover]: 0 if sx >= 60 else E.W - 1})
        acts, _ = E.parse_moves(r["answer"]); a = E.move_actions(flat, mover, acts)
        n += 1; ch += not (a["hp"] > 0 and a["x"] == tgt)
    assert ch == n, (ch, n)


def test_no_leak_vs_eval_and_struck_maps_absent():
    from crater15 import seed_guard, seed_guard_unified as U
    for name in ("train", "heldout"):
        p = os.path.join(DATASET, name + ".jsonl")
        if not os.path.exists(p): raise Skip("not built")
        seed_guard.assert_no_eval_leak(p)
        assert not ({r["map_seed"] for r in rows(name)} & set(U.load_struck()))
    # the unified guard on every reach scene (scene level, the question-set feed)
    ev = U._eval_manifest()
    seen = set()
    for r in _reach_rows("train") + _reach_rows("heldout"):
        if r["scene_id"] in seen: continue
        seen.add(r["scene_id"]); assert not seed_guard.eval_leaks(r["scene"], ev), r["scene_id"]


def test_heldout_disjoint_by_map_and_counts_vs_shares():
    tr, ho = _reach_rows("train"), _reach_rows("heldout")
    assert not {r["map_seed"] for r in tr} & {r["map_seed"] for r in ho}
    assert not {r["map_seed"] for r in rows("train")} & {r["map_seed"] for r in rows("heldout")}
    assert abs(len(tr) - 576) <= 64 and abs(len(ho) - 27) <= 9, (len(tr), len(ho))
    assert SHARES_3D == {"shot_landing": 35, "damage": 24, "move_outcome": 19, "hit_column": 13, "reach_column": 9} and sum(SHARES_3D.values()) == 100
    b = Counter(r["band"] for r in tr); assert all(b[x] > 0 for x in ("easy", "medium", "hard")), b
    assert all(r["kind"] == "goal" and r["id"].startswith("cq2-") for r in tr)
    assert len({r["prompt"] for r in tr}) == len(tr)


def test_v1_files_untouched():
    p = os.path.join(DATASET_V1, "manifest.json")
    if not os.path.exists(p): raise Skip("v1 absent")
    import hashlib
    man = json.load(open(p))
    for n in ("train", "heldout"):
        assert hashlib.sha256(open(os.path.join(DATASET_V1, n + ".jsonl"), "rb").read()).hexdigest() == man["files"][n]["sha256"]
    assert "reach_column" not in man["files"]["train"]["counts"]["by_family"]


def test_grade_cpu_time_reach_below_50ms():
    rs = _reach_rows("train")[:300]; mx = 0; tot = 0
    for r in rs:
        g = grade(r, box(r["answer"])); assert g["reward"] == 1.0; mx = max(mx, g["cpu_ms"]); tot += g["cpu_ms"]
    print(f"   reach grade(): mean {tot / len(rs):.3f} ms, max {mx:.3f} ms")
    assert mx < 50


if __name__ == "__main__": run_all(globals())
