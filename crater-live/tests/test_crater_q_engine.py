"""crater_q engine tests: vendored copy == source engine, golden guard, determinism, prompt clauses. Run: python3 tests/test_crater_q_engine.py"""
import json, os, random, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q_helpers import ROOT, Skip, run_all, scenes

import crater_q
from crater_q import engine as E, guard, _par as VP, _sim as VS, _parse as PA


def _source():
    try:
        from crater import sim as S
        from crater15 import par_sim as PS
        return S, PS
    except Exception as e:
        raise Skip(f"source tree not importable: {e}")


def test_import_runs_the_golden_check():
    assert guard.assert_engine_ok() is True


def test_golden_catches_a_modified_copy():
    tmp = tempfile.mkdtemp()
    try:
        dst = os.path.join(tmp, "crater_q"); shutil.copytree(os.path.join(ROOT, "crater_q"), dst, ignore=shutil.ignore_patterns("__pycache__"))
        ok = subprocess.run([sys.executable, "-c", "import crater_q"], cwd=tmp, env={"PYTHONPATH": tmp, "PATH": os.environ.get("PATH", "")}, capture_output=True, text=True)
        assert ok.returncode == 0, ok.stderr[-400:]                                    # unmodified copy imports from a foreign directory (no ~/Agent path needed)
        p = os.path.join(dst, "_sim.py"); t = open(p).read()
        assert "FALL_DMG = 3 " in t
        open(p, "w").write(t.replace("FALL_DMG = 3 ", "FALL_DMG = 4 "))                # behaviour change
        bad = subprocess.run([sys.executable, "-c", "import crater_q"], cwd=tmp, env={"PYTHONPATH": tmp, "PATH": os.environ.get("PATH", "")}, capture_output=True, text=True)
        assert bad.returncode != 0 and "EngineMismatch" in bad.stderr, bad.stderr[-400:]
        open(p, "w").write(t + "\n# harmless comment\n")                                # even a comment changes the hash: refused
        bad2 = subprocess.run([sys.executable, "-c", "import crater_q"], cwd=tmp, env={"PYTHONPATH": tmp, "PATH": os.environ.get("PATH", "")}, capture_output=True, text=True)
        assert bad2.returncode != 0 and "EngineMismatch" in bad2.stderr
        open(p, "w").write(t)
        # behaviour check alone (hashes updated by an attacker): change the constant and the golden hash, outputs must still differ
        g = json.load(open(os.path.join(dst, "golden.json"))); import hashlib
        open(p, "w").write(t.replace("FALL_DMG = 3 ", "FALL_DMG = 4 ").replace("VSCALE = 0.4 ", "VSCALE = 0.41 "))
        g["files"]["_sim.py"] = hashlib.sha256(open(p, "rb").read()).hexdigest(); json.dump(g, open(os.path.join(dst, "golden.json"), "w"))
        bad3 = subprocess.run([sys.executable, "-c", "import crater_q"], cwd=tmp, env={"PYTHONPATH": tmp, "PATH": os.environ.get("PATH", "")}, capture_output=True, text=True)
        assert bad3.returncode != 0 and "golden outputs differ" in bad3.stderr, bad3.stderr[-400:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_no_home_path_or_sys_path_edit_in_package():
    for n in os.listdir(os.path.join(ROOT, "crater_q")):
        if n.endswith(".py"):
            t = open(os.path.join(ROOT, "crater_q", n)).read()
            assert "sys.path" not in t.replace("no sys.path", "") or n == "__init__.py", n
            assert "expanduser" not in t and "/home/" not in t and "~/Agent" not in t, n


def test_vendored_resolve_round_replays_stored_rounds():
    sc = scenes(int(os.environ.get("CRATER_Q_GAMES", "40")))
    import glob
    n = bad = 0
    from crater_q import _par as P
    seen = {}
    for s, gid in sc:
        if s["mode"] != "simultaneous": continue
        seen.setdefault(gid, []).append(s)
    for gid, ss in seen.items():
        d = json.load(open(next(f for f in glob.glob(os.path.join(ROOT, "results/crater15_dataset_games/*.json")) if os.path.basename(f)[:-5] == gid)))
        by = {r["round"]: r for r in d["rounds"]}
        for s in ss:
            rec = by[s["round"]]
            st = E.make_state(s)
            acts = [dict(a) for a in rec["actions"]]
            out = P.resolve_round(st, acts)
            n += 1
            if out["end"] != rec["end"] or out["heights_after"] != rec["heights_after"] or out["damage"] != rec["damage"] or out["mines_after"] != rec["mines_after"]:
                bad += 1
    assert n > 100 and bad == 0, (n, bad)


def test_vendored_equals_source_on_random_shots_and_moves():
    S, PS = _source()
    sc = [s for s, _ in scenes(25)]
    rng = random.Random(5)

    def src_state(c):
        ids = ("A1", "B1")
        return S.State(c["map_seed"], list(c["heights"]), [S.Worm(i, t, c["start"][i], c["hp"][i]) for t, i in enumerate(ids)], 2 * c["round"], [0, 0],
                       [{"grenade": c["ammo"][i]["grenade"]} for i in ids], [], 10 ** 6, S.GRAV, [], list(c["mines"]), list(c["crates"]), [], c["kind"])
    n = 0
    with PS.rules():
        for k in range(400):
            c = rng.choice(sc); t = rng.randrange(2)
            weapon = rng.choice(("bazooka", "grenade")); a, p, f = rng.randint(0, 180), rng.randint(1, 100), rng.randint(1, 5)
            s = src_state(c); x, y, o = S.fly(s, s.worms[t], a, p, weapon, f); ev = PS._ev()
            if o in ("ground", "worm", "fuse"): PS.blast_waves(s, [(x, y, weapon, 0)], ev)
            r = E.shot_with_blast(E.make_state(c), t, weapon, a, p, f)
            assert (E.col_of(x, o), o) == (r["col"], r["outcome"]) and abs(x - r["x"]) < 1e-9
            assert {w.id: w.x for w in s.worms} == r["x_end"] and {w.id: w.hp for w in s.worms} == r["hp_end"], k
            assert {i: ev["damage"].get(i, 0) for i in ("A1", "B1")} == r["damage"]
            acts = [("walk", rng.randint(-12, 12)), ("jump", rng.choice((-1, 1)))]
            rng.shuffle(acts)
            m = E.move_actions(E.make_state(c), t, acts)
            s2 = src_state(c); ev2 = PS._ev()
            for kind, arg in acts:
                if kind == "walk" and arg == 0: continue
                if not s2.worms[t].alive: break
                mv = [None, None]; mv[t] = (kind, arg); PS.run_moves(s2, mv, ev2, [None, None]); PS.trip_mines(s2, ev2)
            assert (s2.worms[t].x, s2.worms[t].hp) == (m["x"], m["hp"]), (k, acts)
            n += 1
    assert n == 400


def test_determinism_same_process_and_fresh_process():
    sc = scenes(3)[0][0]
    a = E.shot_with_blast(E.make_state(sc), 0, "bazooka", 60, 70)
    b = E.shot_with_blast(E.make_state(sc), 0, "bazooka", 60, 70)
    assert a == b
    code = ("import json,sys; sys.path.insert(0, %r); import crater_q; from crater_q import engine as E; sc=json.loads(sys.stdin.read());"
            "r=E.shot_with_blast(E.make_state(sc),0,'bazooka',60,70); print(json.dumps([r['col'],r['damage'],r['x'],r['y']]))" % ROOT)
    out = subprocess.run([sys.executable, "-c", code], input=json.dumps(sc), capture_output=True, text=True).stdout
    assert json.loads(out) == json.loads(json.dumps([a["col"], a["damage"], a["x"], a["y"]]))


def test_wind_removal_changes_a_bazooka_shot_and_not_a_grenade():
    sc = dict(scenes(3)[0][0]); sc["wind"] = 9
    s0, s1 = E.make_state(sc), E.make_state(sc, wind=0)
    r0, r1 = E.shot(s0, 0, "bazooka", 55, 70), E.shot(s1, 0, "bazooka", 55, 70)
    assert abs(r0[0] - r1[0]) > 3
    g0, g1 = E.shot(s0, 0, "grenade", 55, 70, 3), E.shot(s1, 0, "grenade", 55, 70, 3)
    assert g0 == g1


def test_prompt_clauses_are_verbatim_game_rules():
    try:
        from crater15 import wording as W, prompt as Pr
    except Exception as e:
        raise Skip(str(e))
    from crater_q import prompts as Q
    full = Pr.fill(W.RULES_FULL.replace("{WORMS_APART}", W.WORMS_APART).replace("{SHOTS_COLLIDE}", W.SHOTS_COLLIDE), Pr.consts(25))
    for k, v in Q.CLAUSES.items(): assert v in full, k


def test_prompts_have_no_move_instruction_and_say_question():
    from crater_q import prompts as Q
    sc = scenes(3)[0][0]
    ps = [Q.q_shot_landing(sc, {"shooter": "A1", "weapon": "bazooka", "angle": 50, "power": 60}), Q.q_damage(sc, {"shooter": "A1", "weapon": "grenade", "angle": 50, "power": 60, "fuse": 3}),
          Q.q_move_outcome(sc, {"mover": "A1", "actions": [["walk", 3], ["jump", 1]]}), Q.q_hit_column(sc, {"shooter": "A1", "target": 50})]
    for p in ps:
        assert "This is a question about the game, not a move." in p and "Your move" not in p and not __import__("re").search(r"\bROUND\b", p) and "RESULT" not in p
        assert "\\boxed" in p and len(p) < 6500
    assert "mine:" not in ps[0] and "mine:" in ps[1] and "walk=<n>" in ps[2] and "walk=<n>" not in ps[0]    # only the relevant rules


if __name__ == "__main__": run_all(globals())
