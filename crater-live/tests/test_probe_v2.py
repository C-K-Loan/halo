"""probe-v2 (union pass): set sizes 312, main/held-out disjoint, seeded sampling deterministic on a mock, config sha and reply text logged. CPU only, no server."""
import hashlib, json, os, random, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "probe"))
import probe_v2 as pv
from crater.protocol import observe
from crater.sim import State

_POS = {}


def pos():
    if not _POS: _POS.update(pv.positions())
    return _POS


def mock(system, user, seed):
    """Deterministic in (prompt, seed): a plausible bazooka answer whose angle/power depend on the seed."""
    r = random.Random(f"{hashlib.sha256(user.encode()).hexdigest()[:12]}-{seed}")
    return json.dumps({"plan": "mock", "move": 0, "weapon": "bazooka", "angle": r.randrange(5, 176), "power": r.randrange(10, 101)})


def test_set_sizes_and_disjoint():
    p = pos(); cfg = pv.config()
    assert len(p["main"]) == 212 and len(p["heldout"]) == 100 and len(p["main"]) + len(p["heldout"]) == cfg["sizes"]["union"] == 312
    assert sum(1 for x in p["main"] if x["id"].startswith("s4-")) == 12 or sum(not x["_noair"] for x in p["main"] if not x["id"].startswith("s1-")) == 0
    assert all(x["_noair"] for x in p["main"] if not x["id"].startswith("s1-")) and all(x["_noair"] for x in p["heldout"])
    ids = [x["id"] for x in p["main"] + p["heldout"]]; assert len(set(ids)) == 312
    h = lambda x: hashlib.sha1(observe(State.from_dict(x["state"])).encode()).hexdigest()
    mo, ho = {h(x) for x in p["main"]}, {h(x) for x in p["heldout"]}
    assert len(mo) == 212 and len(ho) == 100 and not (mo & ho)                                  # no observation overlap main vs held-out
    assert not ({x["state"]["seed"] for x in p["main"]} & {x["state"]["seed"] for x in p["heldout"]})


def test_seeds_are_a_function_of_position_and_sample():
    s = {(x["id"], j): pv.seed_for(x["id"], j) for x in pos()["main"][:50] for j in range(4)}
    assert len(set(s.values())) == len(s) and all(0 <= v < 2 ** 31 for v in s.values()) and pv.seed_for("s1-3", 2) == pv.seed_for("s1-3", 2) != pv.seed_for("s1-3", 3)


def test_seeded_sampling_is_deterministic_and_logs_provenance():
    cfg = pv.config(); small = {"main": pos()["main"][:6] + pos()["main"][-2:], "heldout": pos()["heldout"][:4]}
    with tempfile.TemporaryDirectory() as d:
        a, pa = pv.run_probe("mock-a", mock, "Qwen/Qwen3-0.6B:ad", {"canary": "ok"}, cfg, small, workers=3, out=d)
        b, pb = pv.run_probe("mock-b", mock, "Qwen/Qwen3-0.6B:ad", {"canary": "ok"}, cfg, small, workers=1, out=d)
        stored = json.load(open(pa))
    key = lambda r: [(x["pos"], x["j"], x["seed"], x["reply"]) for x in r["rows"]]
    assert key(a["main"]) == key(b["main"]) and key(a["heldout"]) == key(b["heldout"]) and len(a["main"]["rows"]) == 8 * 4
    assert a["main"]["summary"] == b["main"]["summary"]
    assert stored["config_sha"] == pv.config_sha(cfg) == hashlib.sha256(json.dumps(json.load(open(pv.CONFIG)), sort_keys=True).encode()).hexdigest()
    assert stored["served_model"] == "Qwen/Qwen3-0.6B:ad" and stored["seed_supported"] is True and stored["main"]["rows"][0]["reply"].startswith("{")
    assert set(stored["main"]["summary"]) == {"all", "noair", "air", "turn_scores"} and stored["positions"] == {"main": 8, "heldout": 4}
    assert stored["main"]["summary"]["all"]["samples"] == 32 and "share" in stored["main"]["summary"]["turn_scores"]


def test_seed_not_supported_is_reported():
    cfg = pv.config(); r = random.Random(1)
    flaky = lambda s, u, sd: json.dumps({"plan": "x", "move": 0, "weapon": "bazooka", "angle": r.randrange(5, 176), "power": 50})
    with tempfile.TemporaryDirectory() as d:
        res, _ = pv.run_probe("flaky", flaky, "m", None, cfg, {"main": pos()["main"][:1], "heldout": pos()["heldout"][:1]}, out=d)
    assert str(res["seed_supported"]).startswith("seed not supported")


def test_prompt_is_the_v2_short_rules_with_no_map_observation():
    from crater.protocol import rules_for
    p = pos()["main"][0]; sysm, user = pv.messages(p)
    assert sysm == rules_for("default") and user == observe(State.from_dict(p["state"]), variant="no_map") and "MAP (" not in user
