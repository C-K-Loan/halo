"""Tests for the teacher-dataset prep (validity rule, seed policy, manifest, replace script, generator with a FAKE caller). No network, no key, no model.
Run: python3 crater15/tests/test_dataset.py"""
import copy, json, os, shutil, subprocess, sys, tempfile
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from crater15 import dataset_maps as D, dataset_replace as R, dataset_gen as G, par_sim as P, selfplay as S

MAN = os.path.join(D.OUT_DIR, "manifest.json")


def fresh_valid(n=1):
    k = 0
    while True:
        s, bad = D.describe(D.seed_for(n, k))
        if not bad: return s
        k += 1


def test_valid_start_passes_and_rules_fire():
    s = fresh_valid(1); assert D.check_start(s) == []
    a, b = s.worms
    c = s.copy(); c.worms[0].x, c.worms[1].x = 60, 60 + D.MIN_DIST - 1; c.mines = []; assert "min_dist" in D.check_start(c)
    c = s.copy(); c.mines = [c.worms[0].x + D.MIN_MINE_DIST - 1]; assert "mine_near" in D.check_start(c)
    c = s.copy(); c.mines = [c.worms[0].x + D.MIN_MINE_DIST]; assert "mine_near" not in D.check_start(c)
    c = s.copy(); c.heights[c.worms[0].x + 1] = 0; assert "water" in D.check_start(c)
    c = s.copy(); c.worms[0].x = 3; assert "edge" in D.check_start(c)


def test_instant_death_by_engine():
    s = fresh_valid(1); s.mines = []; a = s.worms[0]
    h = s.heights; x = a.x
    for c in range(max(0, x - 40), min(120, x + 40)): h[c] = 20           # flat plateau, worm safe
    for c in range(x - 40 if x > 40 else 0, max(0, x - 5)): h[c] = 20
    assert "instant_death" not in D.check_start(s)
    for c in range(x + 4, 120): h[c] = 0                                  # water 4 columns to the right: a double blast shoves it in (or the crater drops it)
    bad = D.check_start(s); assert "instant_death" in bad or "water" in bad or "min_dist" in bad
    # mine chain: a mine right at the worm (still far from rule 'mine_near' check disabled by direct probe)
    s2 = fresh_valid(1); s2.mines = [s2.worms[0].x + 1]; ok, hp = D._probe(s2, 0, [s2.worms[0].x, s2.worms[0].x]); assert not ok or hp <= 100 - 30   # mine adds damage in the probe


def test_failure_counts_and_regeneration():
    st = {}; used = set(); seed, k, s = D.draw_valid(4, 0, st, used)
    assert D.check_start(s) == [] and st["T4"]["drawn"] == k and st["T4"]["failed"] == k - 1 and sum(st["T4"]["by_reason"].values()) >= st["T4"]["failed"]


def test_seed_policy():
    t = [D.seed_for(1, 0), D.seed_for(8, 5)]; e = [D.EVAL_BASE + D.BLOCK + 3]
    assert D.check_seed_policy(t, e)
    for bad_t, bad_e in (([e[0]], e), (t, [t[0]]), ([123], []), (t, [5])):
        try: D.check_seed_policy(bad_t, bad_e)
        except ValueError: continue
        raise AssertionError(("no error", bad_t, bad_e))
    try: D.check_seed_policy(t, [], known_eval=[t[0]]); raise AssertionError("known eval overlap not caught")
    except ValueError: pass
    kn = D.known_eval_seeds(); assert 100003 in kn and not set(kn) & {g["map_seed"] for g in json.load(open(MAN))["games"]}


def test_manifest():
    m = json.load(open(MAN)); D.validate_manifest(m); act = [g for g in m["games"] if g["status"] == "active"]
    assert len(act) == 240 and all(sum(g["kind_id"] == f"T{n}" for g in act) == 30 for n in range(1, 9))
    assert len({g["map_seed"] for g in act}) == 240 and len({g["terrain_hash"] for g in act}) == 240 and all(g["split"] == "train" for g in act)
    assert all(D.split_of_seed(g["map_seed"]) == "train" for g in act) and set(m["failures"]) == {f"T{n}" for n in range(1, 9)}
    m2 = copy.deepcopy(m); m2["games"][0]["map_seed"] = D.EVAL_BASE + D.BLOCK
    try: D.validate_manifest(m2); raise AssertionError("eval seed in manifest accepted")
    except ValueError: pass


def test_replace():
    d = tempfile.mkdtemp(); mp = os.path.join(d, "manifest.json"); shutil.copy(MAN, mp)
    out = subprocess.run([sys.executable, "-m", "crater15.dataset_replace", "T1-g03", "T4-g07,T7-g10", "--manifest", mp], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    m = json.load(open(mp)); act = [g for g in m["games"] if g["status"] == "active"]; old = {g["id"]: g for g in json.load(open(MAN))["games"]}
    assert len(act) == 240 and os.path.exists(mp + ".bak1") and len(m["retired"]) == 3
    for i in ("T1-g03", "T4-g07", "T7-g10"):
        g = next(x for x in m["games"] if x["id"] == i); assert g["status"] == "struck" and g["map_seed"] == old[i]["map_seed"]
        n = next(x for x in m["games"] if x.get("replaces") == i); assert n["kind_id"] == g["kind_id"] and n["map_seed"] not in {o["map_seed"] for o in old.values()} and D.check_start(D.make_state(n["map_seed"])) == []
    D.validate_manifest(m)
    for bad in (["T1-g99"], ["T1-g03"]):                                       # unknown id; already struck
        r = subprocess.run([sys.executable, "-m", "crater15.dataset_replace", *bad, "--manifest", mp], cwd=ROOT, capture_output=True, text=True); assert r.returncode != 0
    shutil.rmtree(d)


def test_gen_refuses_without_go():
    for args in ([], ["--go"]):
        r = subprocess.run([sys.executable, "-m", "crater15.dataset_gen", "run", *args], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode != 0 and "refusing" in (r.stderr + r.stdout)


def test_temperature_065_in_body_and_logs():
    assert G.TEACHER_TEMPERATURE == 0.65 and S.TEMP == 0.3 and S.body("x")["temperature"] == 0.3 and S.body("x", 4096, 0.65)["temperature"] == 0.65 and "top_p" not in S.body("x", 4096, 0.65)
    r = subprocess.run([sys.executable, "-m", "crater15.dataset_gen", "run", "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and '"temperature": 0.65' in r.stdout and "top_p" not in json.loads(r.stdout.split("elided):\n")[1].split("\ntemperature")[0])
    r = subprocess.run([sys.executable, "-m", "crater15.dataset_gen", "run", "--dry-run", "--temperature", "1.0"], cwd=ROOT, capture_output=True, text=True); assert '"temperature": 1.0' in r.stdout


OK = lambda i: ('\\boxed{bazooka angle=%d power=%d}' % (20 + 7 * i % 60, 40 + 11 * i % 50))


class Fake(S.Caller):
    n = 0
    def __init__(self, run_id, path, budget, script=None, **kw):
        super().__init__(run_id, "P1", path, "k", budget, tg=True, max_tokens=4096, temperature=G.TEACHER_TEMPERATURE); self.script = list(script or [])
    def transport(self, r):
        Fake.n += 1; kind = self.script.pop(0) if self.script else "ok"
        txt, fin = (OK(Fake.n), "stop") if kind == "ok" else ("no box", "stop")
        return {"choices": [{"message": {"content": txt}, "finish_reason": fin}], "usage": {"prompt_tokens": 2000, "completion_tokens": 900}}


def test_gen_fake_caller_keep_rule_and_cap():
    m = json.load(open(MAN)); d = tempfile.mkdtemp(); old = P.CAP_ROUNDS; P.CAP_ROUNDS = 3
    try:
        only = {g["id"] for g in m["games"] if not g.get("wave")}; only = set(sorted(only)[:6])   # wave-1 games are finished in runs_wave1 and skipped
        rep = G.run_job(m, d, lambda rid, path, b: Fake(rid, path, b), 5.0, only)
        assert rep["games_done"] == 6 and rep["spent_usd"] > 0 and rep["stopped"] is None
        for gid in only:
            for l in open(os.path.join(d, "games", gid, "calls.jsonl")):
                x = json.loads(l)
                if x["kind"] == "raw": assert x["request"]["temperature"] == 0.65 and "top_p" not in x["request"] and x["temperature"] == 0.65 and x["top_p"] is None
                if x["kind"] == "run_start": assert x["temperature"] == 0.65 and x["top_p"] is None
        kept = [json.loads(l) for l in open(os.path.join(d, "kept.jsonl"))] if os.path.exists(os.path.join(d, "kept.jsonl")) else []
        sums = [json.load(open(os.path.join(d, "games", i, "summary.json"))) for i in only]
        assert sum(s["keep"] for s in sums) == rep["kept_games"] and sum(s["kept_rows"] for s in sums) == len(kept) == rep["kept_rows"]
        assert sum(rep["dropped"].values()) + rep["kept_games"] == 6 and set(rep["dropped"]) <= {"draw", "unfinished"}
        for s in sums:                                           # winner's rows only, one per round of that game
            rows = [k for k in kept if k["game"] == s["id"]]
            if s["keep"]: assert {r["seat"] for r in rows} == {"AB"[s["end"]["winner"]]} and len(rows) == s["rounds_played"] and all(r["prompt"] and r["response"] and r["action"] for r in rows)
            else: assert not rows
        raws = [json.loads(l) for i in only for l in open(os.path.join(d, "games", i, "calls.jsonl"))]
        assert all(r["kind"] != "raw" or "request" in r for r in raws) and sum(r["kind"] == "raw" for r in raws) >= 6 * 6      # every call logged raw
        spent = rep["spent_usd"]; rep2 = G.run_job(m, d, lambda rid, path, b: Fake(rid, path, b), 5.0, only); assert rep2["spent_usd"] == spent and rep2["games_done"] == 6     # resume: nothing replayed
        # hard cap: tiny budget stops the job, never exceeds it
        d2 = tempfile.mkdtemp(); rep3 = G.run_job(m, d2, lambda rid, path, b: Fake(rid, path, b), 0.004, only); assert rep3["stopped"] == "hard_cap" and rep3["spent_usd"] <= 0.004 and rep3["games_done"] < 6
        # retries: a failing first answer is replayed, an always-failing seat aborts + restarts (selfplay.run_tg semantics), counted in the summary
        d3 = tempfile.mkdtemp(); one = sorted(only)[:1]; rep4 = G.run_job(m, d3, lambda rid, path, b: Fake(rid, path, b, script=["bad"] * 99), 5.0, set(one), max_restarts=1)
        s4 = json.load(open(os.path.join(d3, "games", one[0], "summary.json"))); assert s4["status"] == "gave_up" and s4["run_attempts"] == 2 and not s4["keep"] and rep4["dropped"] == {"gave_up": 1}
    finally: P.CAP_ROUNDS = old; P.new_game = D._orig_new_game


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f): f(); n += 1; print("ok", k)
    print(n, "tests passed")
