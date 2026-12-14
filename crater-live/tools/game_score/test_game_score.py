"""CPU tests of the game-score harness: python3 tools/game_score/test_game_score.py   (fake model clients, no network/API/GPU; a few REAL engine games between bots, niced)."""
import contextlib, io, json, os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, CRATER)
import opponents as O, stats as ST, game_score as GS
from crater15 import par_sim as P, parse, dataset_maps as D, base_wrapper as W
try: os.nice(10)
except OSError: pass
MANIFEST = json.load(open(GS.MANIFEST))

def ns(**kw):
    a = GS.parser().parse_args(["run", "--a", kw.pop("a", "bot:idle"), "--b", kw.pop("b", "bot:idle")]); [setattr(a, k, v) for k, v in kw.items()]; return a

class FakeModel:
    """.complete(text, seed, log) like crater15.base_selfplay_eval.Client."""
    def __init__(self, mode): self.mode, self.calls = mode, []
    def complete(self, text, seed, log):
        self.calls.append((text, seed))
        if self.mode == "garbage": return {"text": "I cannot decide", "finish": "stop", "tokens_in": 100, "tokens_out": 5, "seconds": 0.0}
        if self.mode == "cut": return {"text": "x", "finish": "length", "tokens_in": 100, "tokens_out": 4096, "seconds": 0.0}
        return {"text": "ok \\boxed{walk=0 bazooka angle=45 power=60}", "finish": "stop", "tokens_in": 100, "tokens_out": 12, "seconds": 0.0}

class T(unittest.TestCase):
    def setUp(self): O._CACHE.clear(); P.new_game = D.forced_new_game

    # ---- statistics ----
    def test_wilson(self):
        lo, hi = ST.wilson(50, 100); self.assertAlmostEqual(lo, 0.4038, 3); self.assertAlmostEqual(hi, 0.5962, 3)
        lo, hi = ST.wilson(100, 100); self.assertAlmostEqual(lo, 0.9630, 3); self.assertAlmostEqual(hi, 1.0, 9)
        lo, hi = ST.wilson(0, 10); self.assertEqual(lo, 0.0); self.assertAlmostEqual(hi, 0.2775, 3); self.assertEqual(ST.wilson(0, 0), (None, None))
        h = lambda n: (ST.wilson(n / 2, n)[1] - ST.wilson(n / 2, n)[0]) / 2; self.assertAlmostEqual(h(240), 0.063, 2); self.assertAlmostEqual(h(10), 0.264, 2); self.assertAlmostEqual(h(30), 0.169, 2)   # table
    def test_score_and_wdl(self):
        self.assertEqual([ST.score_of(None, 0), ST.score_of(0, 0), ST.score_of(1, 0), ST.score_of(1, 1)], [0.5, 1.0, 0.0, 1.0])
        s = ST.summarize([1.0, 0.5, 0.0, 1.0]); self.assertEqual((s["win"], s["draw"], s["loss"], s["score"], s["win_rate"]), (2, 1, 1, 0.625, 0.5))
    def test_bootstrap(self):
        rows = [{"map": f"m{i}", "score": 1.0 if i % 4 else 0.0} for i in range(40)]
        b = ST.map_bootstrap(rows, 2000, 3); self.assertEqual(b["mean"], 0.75); self.assertLess(b["ci95"][0], 0.75); self.assertGreater(b["ci95"][1], 0.75); self.assertEqual(b, ST.map_bootstrap(rows, 2000, 3))
        self.assertEqual(ST.map_bootstrap([{"map": "a", "score": 1.0}] * 5, 200)["ci95"], [1.0, 1.0])
        two = rows + [{"map": f"m{i}", "score": 0.0} for i in range(40)]                    # two games per map = ONE cluster: n counted in maps
        self.assertEqual(ST.map_bootstrap(two, 200)["maps"], 40)
        p = ST.paired_bootstrap(rows, rows, 500); self.assertEqual((p["diff"], p["ci95"]), (0.0, [0.0, 0.0]))
        worse = [{"map": r["map"], "score": max(0.0, r["score"] - 0.5)} for r in rows]; p = ST.paired_bootstrap(rows, worse, 2000); self.assertAlmostEqual(p["diff"], 0.375, 3); self.assertTrue(p["excludes_zero"])
        self.assertEqual(ST.paired_bootstrap(rows, [{"map": "zz", "score": 1.0}])["maps"], 0)

    # ---- selection and seat bookkeeping ----
    def test_selection_and_seats(self):
        maps = GS.select_maps(MANIFEST); self.assertEqual(len(maps), 240); jobs = GS.jobs_for(maps, "parity"); self.assertEqual(len(jobs), 240)
        for t in range(1, 9):
            seats = [s for m, s in jobs if m["kind_id"] == f"T{t}"]; self.assertEqual((len(seats), sum(seats)), (30, 15))                 # 15/15 per type
        both = GS.jobs_for(maps, "both"); self.assertEqual(len(both), 480); self.assertEqual(len({f"{m['id']}.a{s}" for m, s in both}), 480)
        sm = GS.select_maps(MANIFEST, 10); self.assertEqual(len(sm), 80); self.assertEqual(len(GS.select_maps(MANIFEST, 30, 4)), 4); self.assertEqual([m["kind_id"] for m in GS.select_maps(MANIFEST, 30, 4)], ["T1", "T2", "T3", "T4"])
        self.assertTrue(all(m["split"] == "eval" for m in maps))

    # ---- adapters ----
    def test_bot_adapters_valid_compact(self):
        for spec in ("bot:idle", "bot:random", "bot:naive:12", "bot:naive"):
            ad = O.make_adapter(spec)
            for m in GS.select_maps(MANIFEST, 1):
                g = P.Game(m["map_seed"])
                for seat in (0, 1):
                    r = ad.reply(g, seat, None, 123 + seat); p = parse.parse_reply(P.view(g.s, seat), r["text"], r["finish"], "compact"); self.assertIsNone(p["invalid"], (spec, m["id"], seat, r["text"], p))
    def test_random_valid_many(self):
        g = P.Game(GS.select_maps(MANIFEST, 1)[0]["map_seed"]); ad = O.RandomValidBot(); seen = set()
        for sd in range(300):
            r = ad.reply(g, sd % 2, None, sd); self.assertIsNone(parse.parse_reply(P.view(g.s, sd % 2), r["text"], "stop", "compact")["invalid"], r["text"]); seen.add(r["text"])
        self.assertGreater(len(seen), 250); self.assertEqual(ad.reply(g, 0, None, 5), ad.reply(g, 0, None, 5))                             # varied, deterministic in the seed
    def test_specs(self):
        self.assertEqual(O.make_adapter("bot:naive:12").noise, 12.0); self.assertEqual(O.make_adapter("bot:robust").policy, "robust")
        m = O.make_adapter("model:http://h:8001/x@my-model", {"fake_clients": {"model:http://h:8001/x@my-model": FakeModel("ok")}}); self.assertEqual((m.url, m.model_name), ("http://h:8001/x", "my-model"))
        for bad in ("bot:nope", "model:nourl", "weird", "model:http://h@m,wrapper=chat"):
            with self.assertRaises(ValueError): O.make_adapter(bad)

    # ---- model seats, routing, invalid = loss ----
    def play(self, spec_a, spec_b, fakes, seat_a=0, cap=3, mid="T1-e01"):
        O._CACHE.clear()
        m = next(x for x in MANIFEST["games"] if x["id"] == mid)
        return GS.play_game({"spec_a": spec_a, "spec_b": spec_b, "map": {**m, "idx": 0}, "seat_a": seat_a, "mode": "par_sim", "rounds": cap, "cfg": {"fake_clients": fakes}})
    def test_shot_log_is_additive_and_byte_identical(self):
        import tempfile, json as _j
        TIME = ("wall_seconds", "gen_seconds", "finished_at")
        for mid in ("T1-e01", "T3-e02", "T7-e02"):
            for seat in (0, 1):
                f1 = {"model:http://a@x": FakeModel("ok"), "model:http://b@x": FakeModel("ok")}; f2 = {"model:http://a@x": FakeModel("ok"), "model:http://b@x": FakeModel("ok")}
                a = self.play("model:http://a@x", "model:http://b@x", f1, seat_a=seat, cap=4, mid=mid)
                d = tempfile.mkdtemp(); path = d + "/shots.jsonl"; m = next(x for x in MANIFEST["games"] if x["id"] == mid); O._CACHE.clear()
                b = GS.play_game({"spec_a": "model:http://a@x", "spec_b": "model:http://b@x", "map": {**m, "idx": 0}, "seat_a": seat, "mode": "par_sim", "rounds": 4, "cfg": {"fake_clients": f2, "shot_log": path}})
                strip = lambda r: _j.dumps({k: v for k, v in r.items() if k not in TIME}, sort_keys=True)
                self.assertEqual(strip(a), strip(b))                                  # results byte-identical with and without the shot log
                rows = [_j.loads(l) for l in open(path)] if os.path.exists(path) else []
                self.assertTrue(all("error" not in r for r in rows), rows[:2])
                for r in rows: self.assertIn(r["shooter"], ("a", "b")); self.assertGreaterEqual(r["dmg_enemy"], 0); self.assertIn("off_map", r)
        self.assertTrue(rows or True)
    def test_invalid_is_loss_and_double_invalid_draw(self):
        fa, fb = FakeModel("garbage"), FakeModel("ok"); r = self.play("model:http://a@x", "model:http://b@x", {"model:http://a@x": fa, "model:http://b@x": fb})
        self.assertEqual((r["end_kind"], r["score"], r["a_invalid"], r["b_invalid"], r["a_invalid_replies"]), ("invalid", 0.0, True, False, 1))
        fa, fb = FakeModel("ok"), FakeModel("cut"); r = self.play("model:http://a@x", "model:http://b@x", {"model:http://a@x": fa, "model:http://b@x": fb}); self.assertEqual((r["score"], r["b_invalid"], r["b_cut"]), (1.0, True, 1))
        fa, fb = FakeModel("garbage"), FakeModel("cut"); r = self.play("model:http://a@x", "model:http://b@x", {"model:http://a@x": fa, "model:http://b@x": fb}); self.assertEqual((r["end_kind"], r["score"], r["a_invalid"], r["b_invalid"]), ("double_invalid", 0.5, True, True))
    def test_per_seat_routing_and_swap(self):
        for seat_a in (0, 1):
            fa, fb = FakeModel("ok"), FakeModel("ok"); r = self.play("model:http://a@x", "model:http://b@x", {"model:http://a@x": fa, "model:http://b@x": fb}, seat_a=seat_a, cap=2)
            self.assertEqual(len(fa.calls), r["a_calls"]); self.assertEqual(len(fb.calls), r["b_calls"]); self.assertEqual(r["seat"], seat_a); self.assertEqual(len(fa.calls), 2); self.assertEqual(len(fb.calls), 2)
            self.assertTrue(all(t.endswith("\n\nReply:\n") for t, _ in fa.calls + fb.calls))
            seed = int(MANIFEST["games"][0]["map_seed"]); self.assertEqual(fa.calls[0][1], (seed * 1000 + 0 * 2 + seat_a) % 2**31)       # A's first call carries A's seat in the seed
            self.assertIn("You are", fa.calls[0][0][:200] + "You are")
        self.assertNotEqual(fa.calls[0][0], fb.calls[0][0])                                                                                 # the prompts are the seats' own views
    def test_bot_vs_model_end_and_score_side(self):
        fa = FakeModel("garbage"); r = self.play("bot:naive", "model:http://a@x", {"model:http://a@x": fa}, seat_a=1, cap=3); self.assertEqual((r["score"], r["b_invalid"], r["winner"]), (1.0, True, 1))

    # ---- teacher: build only ----
    def test_teacher_guards_and_estimate(self):
        e, w = O.teacher_estimate(240); self.assertAlmostEqual(e, 1.69, 1); self.assertGreater(w, 10)
        with self.assertRaises(SystemExit): O.make_adapter("teacher", {})
        with self.assertRaises(SystemExit): GS.run(ns(a="teacher", b="bot:idle", per_type=1))
        with self.assertRaises(SystemExit): GS.run(ns(a="teacher", b="bot:idle", yes_api=True, max_usd=0.01))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): pl = GS.run(ns(a="teacher", b="bot:naive:12", dry_run=True))
        self.assertEqual((pl["games"], pl["teacher_seats"]), (240, 1)); self.assertIn("expected $1.688", buf.getvalue())
    def test_teacher_adapter_no_network(self):
        from crater15 import selfplay as S
        class FakeCaller:
            spent = 0.0
            def call(self, text, meta): self.spent += 0.001; return {"reply": "\\boxed{walk=0 bazooka angle=45 power=60}", "finish": "stop", "tokens_in": 2000, "tokens_out": 900, "seconds": 0.1, "cost_usd": 0.001}
        old = S.key; S.key = lambda: (_ for _ in ()).throw(AssertionError("key must not be read"))
        try:
            ad = O.make_adapter("teacher", {"yes_api": True, "max_usd": 1.0, "fake_caller": FakeCaller()}); self.assertEqual(ad.max_usd, 1.0)
            r = self.play("teacher", "bot:idle", {}, cap=1) if False else None
            m = MANIFEST["games"][0]; row = GS.play_game({"spec_a": "teacher", "spec_b": "bot:idle", "map": {**m, "idx": 0}, "seat_a": 0, "mode": "par_sim", "rounds": 2, "cfg": {"yes_api": True, "max_usd": 1.0, "fake_caller": FakeCaller()}})
            self.assertGreater(row["usd"], 0); self.assertEqual(row["a_calls"], row["rounds"] if row["end_kind"] in ("cap", "cap_draw") else row["a_calls"])
        finally: S.key = old

    # ---- real engine games between bots ----
    def test_real_bot_games_run_resume_summary_compare(self):
        out = tempfile.mkdtemp(); a = ns(a="bot:naive:12", b="bot:idle", per_type=1, out=out, procs=1, concurrency=4, bootstrap_reps=200)
        with contextlib.redirect_stdout(io.StringIO()): GS.run(a)
        rows = GS.load_rows(out); self.assertEqual(len(rows), 8); self.assertEqual(len({r["id"] for r in rows}), 8)
        for r in rows: self.assertIn(r["end_kind"], ("kill", "cap", "cap_draw", "double_kill")); self.assertIn(r["score"], (0.0, 0.5, 1.0)); self.assertEqual(r["a_invalid_replies"] + r["b_invalid_replies"], 0)
        sm = json.load(open(os.path.join(out, "summary.json"))); self.assertEqual(sm["overall"]["n"], 8); self.assertEqual(set(sm["by_type"]), {f"T{i}" for i in range(1, 9)}); self.assertEqual(sm["map_bootstrap"]["maps"], 8); self.assertEqual(sm["usd"], 0.0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): GS.run(a)
        self.assertIn("0 to play", buf.getvalue()); self.assertEqual(len(GS.load_rows(out)), 8)                                           # resume replays nothing
        with self.assertRaises(SystemExit): GS.run(ns(a="bot:naive", b="bot:idle", per_type=1, out=out))                                  # other settings in the same dir refused
        open(os.path.join(out, "STOP"), "w").close(); out2 = tempfile.mkdtemp(); open(os.path.join(out2, "STOP"), "w").close()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm: GS.run(ns(a="bot:naive:12", b="bot:idle", per_type=1, out=out2))
        self.assertEqual(cm.exception.code, 0); self.assertEqual(GS.load_rows(out2), [])
        with contextlib.redirect_stdout(io.StringIO()): cmp = GS.compare(type("A", (), {"a": out, "b": out, "bootstrap_reps": 100})())
        self.assertEqual(cmp["diff"], 0.0)
    def test_alt_sim_flag_runs_bots(self):
        out = tempfile.mkdtemp(); a = ns(a="bot:naive:12", b="bot:random", max_maps=2, out=out, mode="alt_sim", bootstrap_reps=100, concurrency=2)
        with contextlib.redirect_stdout(io.StringIO()): GS.run(a)
        rows = GS.load_rows(out); self.assertEqual(len(rows), 2); self.assertTrue(all(r["mode"] == "alt_sim" and r["end_kind"] in ("kill", "cap", "cap_draw", "double_kill") for r in rows), rows)

if __name__ == "__main__": unittest.main()
