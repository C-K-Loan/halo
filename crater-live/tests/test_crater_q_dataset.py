"""crater_q generator / dataset tests: determinism, no eval-map leak, held-out disjoint by map seed, filter effectiveness, distinctness, counts vs shares, every row's own answer grades 1.
Uses the built files in results/crater_q_dataset_v2 where a test needs the full set (SKIP if not built); everything else uses a small in-memory dataset. Run: python3 tests/test_crater_q_dataset.py"""
import hashlib, json, os, subprocess, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q_helpers import DATASET, ROOT, Skip, rows, run_all, scenes, small_dataset

from crater_q import engine as E, generate as G
from crater_q.grader import grade
from crater_q.tolerances import SHARES_3D, TOLERANCES, values_ok
from crater_q.families import BUILDERS, RISE_ACTIVE, WIND_ACTIVE


def _reply(r):
    return f"reasoning\n\\boxed{{{r['answer']}}}"


def test_generator_is_deterministic_in_process_and_across_processes():
    (a, sa), *_ = small_dataset()
    sc = scenes(40)
    tr_seeds, _ = G.split_maps([(s["map_seed"], s["map_type"]) for s, _ in sc], n_heldout=8, seed=7)
    tr = [(s, g) for s, g in sc if s["map_seed"] in set(tr_seeds)]
    b, _ = G.generate(tr, 160, 11, "train")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    code = ("import sys,json,hashlib; sys.path.insert(0,%r); sys.path.insert(0,%r); import scenes_src; from crater_q import generate as G\n"
            "sc=scenes_src.load_scenes(limit=40); s,_=G.split_maps([(x['map_seed'],x['map_type']) for x,_ in sc],n_heldout=8,seed=7); tr=[(x,g) for x,g in sc if x['map_seed'] in set(s)]\n"
            "r,_=G.generate(tr,160,11,'train'); print(hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest())") % (ROOT, os.path.join(ROOT, "crater_q_build"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    assert out == hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()


def test_split_by_map_seed_is_disjoint_and_stratified():
    _, (ho, _), tr_seeds, ho_seeds = small_dataset()
    (tr, _), *_ = small_dataset()
    assert not set(tr_seeds) & set(ho_seeds)
    assert {r["map_seed"] for r in tr} <= set(tr_seeds) and {r["map_seed"] for r in ho} <= set(ho_seeds)
    assert not {r["map_seed"] for r in tr} & {r["map_seed"] for r in ho}
    # the stored-game folders GROW while the teacher refill runs (712 maps now vs 398 when v2 was built), so the split property is checked on the maps of the FROZEN v2 files
    allrows = rows("train") + rows("heldout"); pairs = [(r["map_seed"], r["map_type"]) for r in allrows]
    t, h = G.split_maps(pairs, n_heldout=40, seed=1)
    assert len(h) == 40 and not set(t) & set(h) and len(t) + len(h) == len(set(pairs))
    assert Counter(dict(pairs)[s] for s in h) == {f"T{i}": 5 for i in range(1, 9)}
    assert sorted(h) == json.load(open(os.path.join(DATASET, "manifest.json")))["heldout_map_seeds"]      # the same held-out maps as in the frozen v2 manifest


def test_full_dataset_split_and_no_eval_leak():
    tr, ho = rows("train"), rows("heldout")
    assert not {r["map_seed"] for r in tr} & {r["map_seed"] for r in ho}
    from crater15 import seed_guard, seed_ranges
    for r in tr + ho: assert seed_ranges.in_range(r["map_seed"], seed_ranges.TRAIN_TEACHER) and r["scene"]["map_seed"] == r["map_seed"]
    assert min(r["map_seed"] for r in tr + ho) >= 50_100_000 and max(r["map_seed"] for r in tr + ho) <= 50_899_999
    seed_guard.assert_no_eval_leak(os.path.join(DATASET, "train.jsonl")); seed_guard.assert_no_eval_leak(os.path.join(DATASET, "heldout.jsonl"))
    man = json.load(open(os.path.join(DATASET, "manifest.json")))
    for n in ("train", "heldout"):
        assert hashlib.sha256(open(os.path.join(DATASET, n + ".jsonl"), "rb").read()).hexdigest() == man["files"][n]["sha256"]


def test_seed_guard_would_catch_a_planted_eval_seed():
    try:
        from crater15 import seed_guard
    except Exception as e:
        raise Skip(str(e))
    (tr, _), *_ = small_dataset()
    bad = json.loads(json.dumps(tr[0])); bad["map_seed"] = 90_100_000; bad["scene"]["map_seed"] = 90_100_000
    try:
        seed_guard.assert_no_eval_leak(bad); assert False
    except seed_guard.EvalLeak:
        pass


def test_every_row_own_answer_grades_right_and_a_shifted_answer_wrong():
    (tr, _), *_ = small_dataset()
    for r in tr[:120]:
        assert grade(r, _reply(r))["reward"] == 1.0, (r["family"], r["answer"], r["params"])
    for r in tr[:60]:
        if r["family"] == "shot_landing" and r["answer"] != "x=out":
            x = int(r["answer"][2:]); assert grade(r, f"\\boxed{{x={(x + 5) % 120}}}")["reward"] == 0.0 or abs(((x + 5) % 120) - x) <= 1


def test_rows_have_required_fields_and_types():
    (tr, _), *_ = small_dataset()
    for r in tr:
        for k in ("id", "family", "band", "prompt", "answer", "scene", "tol", "map_seed", "round", "source", "kind"): assert k in r, k
        assert r["band"] in ("easy", "medium", "hard") and r["family"] in SHARES_3D and isinstance(r["scene"], dict) and r["scene"]["map_seed"] == r["map_seed"]
        assert len(r["scene"]["heights"]) == 120 and r["tol"]["rule"] == TOLERANCES[r["family"]]["rule"]
        assert r["kind"] == ("goal" if r["family"] in ("hit_column", "reach_column") else "forward")


def test_distinct_questions():
    (tr, _), (ho, _), *_ = small_dataset()
    for rs in (tr, ho):
        keys = [(r["scene_id"], r["family"], json.dumps(r["params"], sort_keys=True)) for r in rs]
        assert len(set(keys)) == len(keys)
        assert len({r["prompt"] for r in rs}) == len(rs) and len({r["id"] for r in rs}) == len(rs)
        assert max(Counter((r["scene_id"], r["family"]) for r in rs).values()) <= G.PER_SCENE_FAMILY
    assert not {r["prompt"] for r in tr} & {r["prompt"] for r in ho}


def test_full_dataset_distinct_counts_and_shares():
    tr, ho = rows("train"), rows("heldout")
    assert len(tr) == 6400 and 280 <= len(ho) <= 320
    assert len({r["prompt"] for r in tr}) == len(tr) and len({r["id"] for r in tr}) == len(tr)
    keys = [(r["scene_id"], r["family"], json.dumps(r["params"], sort_keys=True)) for r in tr]
    assert len(set(keys)) == len(keys)
    c = Counter(r["family"] for r in tr)
    exp = G.family_counts(6400)
    for f, n in exp.items(): assert abs(c[f] - n) <= 64, (f, c[f], n)         # within 1 percent of the total (64 of 6400)
    assert abs(sum(1 for r in tr if r["kind"] == "goal") / len(tr) - 0.22) < 0.011
    bands = Counter(r["band"] for r in tr)
    for f in exp:
        b = Counter(r["band"] for r in tr if r["family"] == f)
        assert all(b[x] > 0 for x in ("easy", "medium", "hard")), (f, b)
    assert abs(bands["easy"] / len(tr) - 0.40) < 0.06 and abs(bands["hard"] / len(tr) - 0.25) < 0.08, bands
    assert not any(r["map_seed"] in {x["map_seed"] for x in ho} for r in tr)


def test_tolerance_in_prompt_crate_note_and_damage_zero_cap():
    tr = rows("train")
    want = {"move_outcome": "both x and hp are exact", "hit_column": "within 2 columns", "reach_column": "exactly that column"}
    for r in tr:       # the stated tolerance is the row's own (rebound rows: 3 columns / 5 HP)
        w = r["tol"]["within"]
        t = {"shot_landing": f"Graded right if within {w} column" + ("s" if w != 1 else "") + " of", "damage": f"each value is within {w} HP"}.get(r["family"]) or want[r["family"]]
        assert t in r["prompt"], (r["id"], t)
    for r in tr:
        if r["family"] in ("move_outcome", "reach_column"): assert "HP is not capped" in r["prompt"] and "a jump lands only on its last column" in r["prompt"], r["id"]
        assert ("A drop of more than 6 hurts" in r["prompt"]) == (r["family"] in ("damage", "move_outcome", "reach_column"))
    d = [r for r in tr if r["family"] == "damage"]
    assert sum(all(int(v.split("=")[1]) <= r["tol"]["within"] for v in r["answer"].split()) for r in d) <= int(0.03 * len(d)) + 1
    assert sum(r["answer"] == "dmgA=0 dmgB=0" for r in d) <= 0.03 * len(d) + 1


def _split_prompt(t):
    a, b = t.split("\n\nQUESTION\n", 1); q, c = b.split("\n\nANSWER FORMAT\n", 1)
    return a, q, c


def test_actor_label_only_changes_the_question_sentence():
    """player_letter vs worm_id on the same scenes/seeds: same ids, answers, params; intro+RULES+SITUATION and the answer format are byte-identical; 'Worm A1' gone from the question."""
    import copy
    from crater_q import prompts as PR
    sc = small_scenes()
    a, _ = G.generate(sc, 160, 11, "train")                                  # default = worm_id (old behaviour)
    b, _ = G.generate(sc, 160, 11, "train", actor_label="player_letter")
    assert PR.ACTOR_LABEL == "worm_id" and [r["id"] for r in a] == [r["id"] for r in b] and [r["answer"] for r in a] == [r["answer"] for r in b]
    assert [r["params"] for r in a] == [r["params"] for r in b] and [r["tol"] for r in a] == [r["tol"] for r in b]
    import re
    for x, y in zip(a, b):
        ax, aq, ac = _split_prompt(x["prompt"]); bx, bq, bc = _split_prompt(y["prompt"])
        assert ax == bx and ac.split("\n\n")[0] == bc.split("\n\n")[0], x["id"]          # rules + SITUATION + answer format identical
        assert "SITUATION" in bx and "worm" in bx.lower()
        assert not re.search(r"Worm [AB]1|\b[AB]1's loss|does [AB]1 end", bq), bq
        assert "Player" in bq and "Worm" not in bq
        assert x["prompt"] != y["prompt"]
        sit = lambda t: t.split("SITUATION")[1].split("QUESTION")[0]
        assert sit(x["prompt"]) == sit(y["prompt"])
    assert any("keys" not in r for r in a)


def small_scenes():
    from crater_q_helpers import scenes
    return scenes(40)[:200]


def test_out_cap():
    tr = rows("train"); sl = [r for r in tr if r["family"] == "shot_landing"]
    outs = [r for r in sl if r["answer"] == "x=out"]
    assert len(outs) <= int(0.05 * len(sl)), len(outs)
    for b in ("easy", "medium", "hard"):
        nb = sum(r["band"] == b for r in sl); assert sum(r["band"] == b for r in outs) <= 0.08 * nb + 1, b


def test_rebound_tag_band_hard_and_tolerances():
    ho = rows("heldout"); tr = rows("train"); n_reb = 0
    for r in tr + ho:
        assert "rebound" in r
        p = r["params"]
        if r["family"] in ("shot_landing", "damage", "hit_column"):
            sh, w, a, pw, fu = ((E.TEAM_OF[p["shooter"]], p["weapon"], p["angle"], p["power"], p.get("fuse")) if r["family"] != "hit_column"
                                else (E.TEAM_OF[p["shooter"]], p["reference"]["weapon"], p["reference"]["angle"], p["reference"]["power"], p["reference"].get("fuse")))
            truth = w == "grenade" and E.grenade_rebounds(r["scene"], sh, a, pw, fu or 3)
            assert r["rebound"] == truth, r["id"]
        else: assert r["rebound"] is False
        if r["rebound"]:
            n_reb += 1; assert r["band"] == "hard", r["id"]
            assert r["tol"]["rebound"] is True and r["tol"]["within"] == {"shot_landing": 3, "damage": 5, "hit_column": 2}[r["family"]], r["id"]
        else:
            assert "rebound" not in r["tol"] and r["tol"]["within"] == {"shot_landing": 1, "damage": 2, "hit_column": 2, "move_outcome": 0, "reach_column": 0}[r["family"]]
    assert n_reb > 0


def test_rebound_tolerance_in_grader():
    from crater_q.grader import grade
    tr = rows("train")
    for fam, ok_off, bad_off, key in (("shot_landing", 3, 4, "x"), ("damage", 5, 6, "dmg")):
        reb = next(r for r in tr if r["family"] == fam and r["rebound"] and (fam != "shot_landing" or r["answer"] != "x=out") and (fam != "damage" or all(int(v.split("=")[1]) >= 6 for v in r["answer"].split())))
        non = next(r for r in tr if r["family"] == fam and not r["rebound"] and (fam != "shot_landing" or r["answer"] != "x=out") and (fam != "damage" or all(int(v.split("=")[1]) >= 6 for v in r["answer"].split())))
        for r, (okd, badd) in ((reb, (3 if fam == "shot_landing" else 5, 4 if fam == "shot_landing" else 6)), (non, (1 if fam == "shot_landing" else 2, 2 if fam == "shot_landing" else 3))):
            def ans(d):
                if fam == "shot_landing": return f"x={int(r['answer'][2:]) + d}"
                kv = dict(v.split("=") for v in r["answer"].split()); return f"dmgA={int(kv['dmgA']) + d} dmgB={int(kv['dmgB']) - d}"
            assert grade(r, "\\boxed{" + ans(okd) + "}")["reward"] == 1.0, (r["id"], okd)
            assert grade(r, "\\boxed{" + ans(badd) + "}")["reward"] == 0.0, (r["id"], badd)


def test_family_counts_helper():
    assert sum(G.family_counts(6400).values()) == 6400 and G.family_counts(6400) == {"shot_landing": 2240, "damage": 1536, "move_outcome": 1216, "hit_column": 832, "reach_column": 576}
    assert G.family_counts(300) == {"shot_landing": 105, "damage": 72, "move_outcome": 57, "hit_column": 39, "reach_column": 27}
    assert sum(G.family_counts(300).values()) == 300


def test_constant_answers_are_capped():
    tr = rows("train")
    cap = G.CONST_CAP
    for f, n in G.family_counts(6400).items():
        rs = [r for r in tr if r["family"] == f]
        if f == "shot_landing":
            xs = [r["answer"][2:] for r in rs]; cov = Counter()
            for x in xs:
                for k in ([("out")] if x == "out" else range(int(x) - 1, int(x) + 2)): cov[k] += 1
            assert max(cov.values()) <= cap * n + 1, (f, cov.most_common(2))
            own = sum(1 for r in rs if r["answer"] != "x=out" and abs(int(r["answer"][2:]) - r["scene"]["start"][r["params"]["shooter"]]) <= 1)
            assert own <= cap * n + 1
        elif f == "damage":
            zero = sum(1 for r in rs if all(int(v.split("=")[1]) <= 2 for v in r["answer"].split()))
            assert zero <= cap * n + 1, zero
        elif f == "move_outcome":
            cov = Counter(r["answer"] for r in rs); assert max(cov.values()) <= cap * n + 1
            # do nothing is never right
            for r in rs:
                p = r["params"]; assert r["answer"] != f"x={r['scene']['start'][p['mover']]} hp={r['scene']['hp'][p['mover']]}"


def test_shortcut_filter_effectiveness_on_a_sample():
    """Every accepted question whose factor is active must change its answer when the factor is removed (re-checked here independently); dropped candidates exist."""
    (tr, st), *_ = small_dataset()
    n_w = n_t = 0
    for r in tr:
        sc, p, f = r["scene"], r["params"], r["family"]
        if f not in ("shot_landing", "damage"): continue
        sh = E.TEAM_OF[p["shooter"]]
        base = E.shot_with_blast(E.make_state(sc), sh, p["weapon"], p["angle"], p["power"], p.get("fuse", 3))
        if p["weapon"] == "bazooka" and abs(sc["wind"]) >= WIND_ACTIVE:
            nw = E.shot_with_blast(E.make_state(sc, wind=0), sh, p["weapon"], p["angle"], p["power"], p.get("fuse", 3))
            ans = (lambda x: {"x": x["col"]}) if f == "shot_landing" else (lambda x: {"dmgA": x["damage"]["A1"], "dmgB": x["damage"]["B1"]})
            assert not values_ok(r["tol"], ans(base), ans(nw)), ("wind decoy accepted", r["id"]); n_w += 1
    assert n_w > 5
    dropped = sum(v for s in st.values() for k, v in s["factor_dropped"].items())
    tested = sum(v for s in st.values() for k, v in s["factor_tested"].items())
    assert tested > 0 and dropped > 0 and dropped < tested + 1


def test_filter_known_shortcut_is_dropped():
    """A calm-wind question is never wind-tested; a strong-wind bazooka question where removing the wind does not move the landing is dropped by cand_shot_landing."""
    import random
    sc = dict(scenes(3)[1][0]); sc["wind"] = 10
    drops = Counter(); n = 0
    for k in range(200):
        c = BUILDERS["shot_landing"](sc, random.Random(k))
        if c: drops[c["drop"]] += 1; n += 1
    assert drops["shortcut_wind"] > 0 and drops[None] > 0
    sc["wind"] = 0
    assert all((BUILDERS["shot_landing"](sc, random.Random(k)) or {"drop": None})["drop"] != "shortcut_wind" for k in range(60))


def test_hit_column_trivial_presets_never_accepted():
    (tr, _), *_ = small_dataset()
    from crater_q.families import PRESETS
    for r in [x for x in tr if x["family"] == "hit_column"]:
        sc, t = r["scene"], r["tol"]["target"]; sh = E.TEAM_OF[r["tol"]["shooter"]]
        for a, p in PRESETS:
            for ang in (a, 180 - a):
                x, y, o = E.shot(E.make_state(sc), sh, "bazooka", ang, p)
                assert not (o in ("ground", "worm", "fuse") and abs(E.col_of(x, o) - t) <= 2), r["id"]
        assert abs(t - sc["start"][r["tol"]["shooter"]]) > 3


def test_bands_follow_the_documented_rule():
    (tr, _), *_ = small_dataset()
    for r in tr:
        if r["family"] in ("shot_landing", "damage", "hit_column"):
            tot = sum(r["axes"]["ranks"]); assert r["band"] == ("hard" if r.get("rebound") else "easy" if tot <= 1 else "medium" if tot <= 3 else "hard"), r["id"]
        if r["family"] == "reach_column":
            tot = sum(r["axes"]["ranks"]); assert r["band"] == ("easy" if tot <= 1 else "medium" if tot <= 2 else "hard"), r["id"]
        if r["family"] == "move_outcome":
            n = len(r["axes"]["rules"]); assert r["band"] == ("easy", "medium", "hard")[min(n, 3) - 1] and n >= 1


def test_stub_families_raise():
    try:
        G.generate([], 10, 1, families=["knock_back"]); assert False
    except NotImplementedError:
        pass


def test_load_rows_interface():
    from crater_q.data import load_rows
    tr = rows("train")
    for k in ("id", "family", "prompt", "answer", "scene", "tol", "map_seed"): assert k in tr[0]
    assert load_rows(os.path.join(DATASET, "heldout.jsonl"))[0]["id"].startswith("cq2-heldout-")


if __name__ == "__main__": run_all(globals())
