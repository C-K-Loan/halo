"""Unified near-duplicate guard struck list, check_game map + scene level, export_n1 skips struck maps and calls the guard. Run: python3 tests/test_seed_guard_unified.py"""
import json, os, sys, tempfile, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q_helpers import ROOT, run_all
from crater15 import seed_guard as SG, seed_guard_unified as U, export_n1 as X

_ST = None


def stored(seed, mode="simultaneous"): return U.stored_games_by_seed(mode)[seed]


def test_struck_list_file():
    st = U.load_struck(); assert set(st) == {50700084, 50700088}
    for e in st.values(): assert e["reason"] and e["kind_id"] == "T7"


def test_struck_games_flagged_by_check_game_both_modes():
    for seed in (50700084, 50700088):
        scene_hit = False
        for mode in ("simultaneous", "alternating"):
            f = U.check_game(stored(seed, mode), mode)
            assert any(x.startswith("struck") for x in f), f
            f0 = U.check_game(stored(seed, mode), mode, struck={})          # empty struck list: the guard alone
            assert not any(x.startswith("struck") for x in f0)
            scene_hit |= any(x.startswith("scene-level") and "near-duplicate" in x for x in f0)
        assert scene_hit, seed        # the scene-level check flags each struck map in at least one mode (g50 simultaneous, g47 alternating) without the list


def test_clean_game_is_clean_and_manifest_game_gets_map_level_only():
    d = next(g for s, g in U.stored_games_by_seed("simultaneous").items() if s not in U.load_struck())
    assert U.check_game(d, "simultaneous") == []
    m = json.load(open(U.MANIFESTS["sim"]))["games"][0]
    assert U.check_game(m) == [] or all("map-level" in x or x.startswith("struck") for x in U.check_game(m))


def test_planted_leaks_are_caught_map_and_scene_level():
    ev = json.load(open(SG.EVAL_MANIFEST)); e = ev["games"][0]
    d = copy.deepcopy(next(g for s, g in U.stored_games_by_seed("simultaneous").items() if s not in U.load_struck()))
    # plant: round-1 terrain = an eval map (exact), kind T of that eval map
    seed = int(d.get("map_seed", d.get("seed"))); d["rounds"][0]["heights_before"] = list(e["heights"])
    d["rounds"][0]["mines_before"] = list(e.get("mines", [])); d["rounds"][0]["crates_before"] = list(e.get("crates", []))
    d["rounds"][0]["start"] = dict(d["rounds"][0]["start"], x=[e["start"][i] for i in d["names"]])
    f = U.check_game(d, "simultaneous"); assert any(x.startswith("map-level") for x in f) and any(x.startswith("scene-level round 0") for x in f), f
    # plant an eval seed
    d2 = {"map_seed": 90_100_000, "kind_id": "T1", "heights": [10] * 120, "start": {"A1": 5, "B1": 100}, "mines": [], "crates": []}
    assert any("eval-range seed" in x for x in U.check_game(d2))


def test_cli_scan_is_read_only_and_finds_exactly_the_struck_maps():
    mt = {p: os.path.getmtime(p) for p in U.MANIFESTS.values()}
    r = U.scan()
    seeds = set(r["stored_games"]) | {s for m in r["manifest"].values() for s in m}
    PENDING = {50700159}     # a map of the growing stored-game set flagged at scene level (T7-e04, round 3, MAE 1.18): NOT struck, NOT in crater_q v2, awaiting the author's decision (strike list)
    assert {50700084, 50700088} <= seeds and seeds <= {50700084, 50700088} | PENDING, seeds
    assert {p: os.path.getmtime(p) for p in U.MANIFESTS.values()} == mt


def _tiny_fixture(tmp, seeds):
    """sft rows + a moves cache + a manifest for fake games (uses the REAL manifest games for the seeds so map-level data are genuine)."""
    man = json.load(open(U.MANIFESTS["sim"])); mg = {g["map_seed"]: g for g in man["games"]}
    rows, games = [], []
    for s in seeds:
        g = mg[s]; gid = g["id"]
        for rnd in range(2):
            rows.append({"messages": [], "meta": {"game": gid, "kind_id": g["kind_id"], "map_seed": s, "round": rnd, "seat": "A1", "ply": None}})
        games.append({"id": gid, "mode": "sim", "moves": [{}, {}]})
    src = os.path.join(tmp, "sft.jsonl"); open(src, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    mpath = os.path.join(tmp, "manifest.json"); json.dump({"games": [mg[s] for s in seeds]}, open(mpath, "w"))
    return src, {"games": games}, mpath


def test_export_n1_skips_struck_and_runs_guard():
    seeds = [50700084, 50700088] + [g["map_seed"] for g in json.load(open(U.MANIFESTS["sim"]))["games"] if g["kind_id"] == "T1"][:2]
    with tempfile.TemporaryDirectory() as tmp:
        src, cache, mpath = _tiny_fixture(tmp, seeds)
        man = X.export("sim", src, os.path.join(tmp, "out.jsonl"), cache, lambda f, mv: True, man_path=mpath)
        assert man["near_duplicate_guard"]["struck_games"] == ["T7-g47", "T7-g50"] and man["near_duplicate_guard"]["struck_rows"] == 4
        assert man["games"] == 2 and man["rows"] == 4 and man["near_duplicate_guard"]["scene_level_games"] == 2
        assert not any(json.loads(l)["meta"]["map_seed"] in (50700084, 50700088) for l in open(os.path.join(tmp, "out.jsonl")))
        # the guard itself refuses a flagged game that is NOT on the struck list (struck={} -> g47 is flagged by the scene-level check)
        try:
            X.export("sim", src, os.path.join(tmp, "out2.jsonl"), cache, lambda f, mv: True, struck={}, man_path=mpath); assert False
        except SG.EvalLeak as e:
            assert "T7-g47" in str(e) or "T7-g50" in str(e)


if __name__ == "__main__": run_all(globals())
