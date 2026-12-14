"""Tests for the evaluation set + leak guard. CPU only. Run: python3 crater15/tests/test_seed_guard.py   (or pytest)"""
import copy, hashlib, json, os, sys, tempfile
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from crater15 import seed_guard as G, seed_ranges as R, eval_maps as E, dataset_maps as D, par_sim as P, policies as POL

TRAIN, EVAL = G.load_manifests()
TM, EM = G._maps(TRAIN), G._maps(EVAL)


def test_counts_and_ids():
    assert len(TM) == 240 and len(EM) == 240
    for n in range(1, 9):
        ids = [g["id"] for g in EM if g["kind_id"] == f"T{n}"]; assert ids == [f"T{n}-e{i:02d}" for i in range(1, 31)]


def test_ranges_disjoint():
    r = list(R.RANGES.values())
    for i in range(3):
        for j in range(i + 1, 3): assert r[i][1] < r[j][0] or r[j][1] < r[i][0]
    ts, es = {g["map_seed"] for g in TM}, {g["map_seed"] for g in EM}
    assert not ts & es and all(R.in_range(s, R.TRAIN_TEACHER) for s in ts) and all(R.in_range(s, R.EVAL) for s in es)
    assert R.split_of(R.selfplay_seed(3, 5)) == "SELFPLAY" and not {R.selfplay_seed(n, k) for n in range(1, 9) for k in range(50)} & (ts | es)


def test_hash_uniqueness():
    h = [g["map_hash"] for g in EM]; assert len(set(h)) == 240 and len({g["terrain_hash"] for g in EM}) == 240
    assert not set(h) & set(G.training_set_hashes(TRAIN)) and len(G.training_set_hashes(TRAIN)) == 240
    assert all(g["map_hash"] == G.map_full_hash(g) for g in EM)


def test_start_validity_all_240():
    for g in EM:
        s, bad = D.describe(g["map_seed"]); assert not bad, (g["id"], bad)
        assert [w.x for w in s.worms] == list(g["start"].values())
    for g in TM: assert not D.describe(g["map_seed"])[1]


def test_near_dup_hand_made():
    a = {"kind_id": "T1", "heights": [10] * 120, "start": {"A1": 20, "B1": 90}}
    b = dict(a, heights=[10] * 60 + [11] * 60); assert G.near_dup(a, b)[0]                                  # MAE 0.5 <= 1
    c = dict(a, heights=[10] * 60 + [13] * 60); assert G.near_dup(a, c)[0]                                  # MAE 1.5 <= 2 with the same starts
    c2 = dict(c, start={"A1": 25, "B1": 90}); assert not G.near_dup(a, c2)[0]                               # starts differ by 5, MAE 1.5 > 1
    d = dict(a, heights=[10] * 60 + [15] * 60); assert not G.near_dup(a, d)[0]                              # MAE 2.5
    e = dict(a, kind_id="T2"); assert not G.near_dup(a, e)[0]                                               # other type
    t7 = dict(a, kind_id="T7"); t7b = dict(t7, heights=[10] * 60 + [11] * 60, start={"A1": 60, "B1": 100}); assert not G.near_dup(t7, t7b)[0]   # T7 exemption: MAE alone is not enough
    t7c = dict(t7b, start={"A1": 21, "B1": 89}); assert G.near_dup(t7, t7c)[0]


def test_eval_not_near_dup_of_train_and_report():
    worst = 9e9
    for g in EM:
        for t in TM:
            nd, m = G.near_dup(g, t); assert not nd, (g["id"], t["id"], m)
            if g["kind_id"] == t["kind_id"] and g["kind_id"] != "T7": worst = min(worst, m)
    assert worst > 1.0


def test_guard_clean_and_injected_leak():
    assert G.assert_no_eval_leak([TRAIN, os.path.join(D.OUT_DIR, "manifest.json")])
    assert G.assert_no_eval_leak({"games": [{"map_seed": g["map_seed"], "heights": g["heights"], "start": g["start"], "mines": g["mines"], "crates": g["crates"]} for g in TM]})
    assert G.assert_selfplay_seeds_ok([R.selfplay_seed(1, 0), R.selfplay_seed(8, 99)])
    def raises(x):
        try: G.assert_no_eval_leak(x)
        except G.EvalLeak: return True
        return False
    e = EM[0]
    assert raises({"meta": {"map_seed": e["map_seed"]}})                                                        # seed leak (SFT row / kept_rows meta)
    assert raises([{"map_seeds": [TM[0]["map_seed"], EM[5]["map_seed"]]}])
    assert raises({"terrain_hash": e["terrain_hash"]}) and raises({"map_hash": e["map_hash"]})
    assert raises({"heights": e["heights"], "mines": e["mines"], "crates": e["crates"], "start": e["start"]})   # exact map
    h = list(e["heights"]); h[10] += 1; assert raises({"kind_id": e["kind_id"], "heights": h, "start": e["start"]})   # near-duplicate
    assert raises({"heights": h})                                                                               # heights alone (type unknown)
    with tempfile.TemporaryDirectory() as d:                                                                    # file inputs: json, jsonl
        p = os.path.join(d, "kept.jsonl"); open(p, "w").write(json.dumps({"meta": {"map_seed": TM[0]["map_seed"]}}) + "\n" + json.dumps({"meta": {"map_seed": e["map_seed"]}}) + "\n")
        assert raises(p) and raises([p]) and raises(d)
        q = os.path.join(d, "ok.json"); json.dump({"map_seed": TM[0]["map_seed"]}, open(q, "w")); assert G.assert_no_eval_leak(q)
    assert raises(R.selfplay_seed(1, 0) + 0 and {"seeds": [R.eval_seed(2, 3)]})
    try: G.assert_selfplay_seeds_ok([e["map_seed"]]); assert False
    except G.EvalLeak: pass


def test_reproducible():
    m1 = E.build(TRAIN); m2 = json.load(open(G.EVAL_MANIFEST))
    assert json.dumps(m1, sort_keys=True, indent=1) == json.dumps(m2, sort_keys=True, indent=1)
    assert json.dumps(E.build(TRAIN), sort_keys=True) == json.dumps(m1, sort_keys=True)


def test_bot_games_on_8_eval_maps():
    for n in range(1, 9):
        g = EM[(n - 1) * 30 + 7]; s = D.make_state(g["map_seed"], g["kind"])
        for _ in range(5):
            acts = [POL.choose("naive", s, t)[0] for t in (0, 1)]
            rec = P.resolve_round(s, acts); assert rec["round"] >= 0
            if any(not w.alive for w in s.worms): break


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f): f(); n += 1; print("ok", k)
    print(n, "tests passed")
