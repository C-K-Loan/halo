#!/usr/bin/env python3
"""CPU tests for smoke_bench.py / smoke_checks.py / smoke_helpers.py with FAKE stage commands. Run: python3 tools/test_smoke_bench.py"""
import io, json, os, subprocess, sys, tempfile, time, traceback, contextlib, threading
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import smoke_bench as B, smoke_checks as K, smoke_helpers as Hp

OK = "echo '{}' > $D/metrics.json"
def plan(t, stages): p = os.path.join(t, "plan.json"); json.dump(stages, open(p, "w")); return p
def S(name, cmd=OK, deps=(), **kw): d = dict(name=name, cmd=cmd, deps=list(deps), est=[1, 1]); d.update(kw); return d
def run(t, stages, *extra):
    r = os.path.join(t, "root"); a = ["--root", r, "--plan-json", plan(t, stages), "--poll", "0.05", "--grace", "2", "--heartbeat-s", "0.1", "--workdir", t, "--go", *extra]
    return B.main(a), r
def v(r, n):
    for x in ("PASS", "FAIL", "PENDING"):
        if os.path.exists(os.path.join(r, n, x)): return x

def test_no_go_refused():
    with tempfile.TemporaryDirectory() as t:
        assert B.main(["--root", t + "/r", "--plan-json", plan(t, [S("A")])]) == 3 and not os.path.exists(t + "/r")

def test_dry_run_lists_everything_and_writes_nothing():
    with tempfile.TemporaryDirectory() as t:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): rc = B.main(["--dry-run", "--root", t + "/r"])
        out = buf.getvalue(); assert rc == 0 and not os.path.exists(t + "/r")
        for s in ("L0", "S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"): assert f"== {s} " in out, s
        assert out.index("== S0 ") < out.index("== S3 ") < out.index("== S4 ") < out.index("== S8 ")
        assert "HARD CAP 25.0 USD / 180.0 min" in out and "$TS sft" in out and "max_steps=20" in out and "full_state_at_steps=[4]" in out and "TOTAL rented smoke expected" in out and "gpuhost" in out

def test_stage_order_and_stop_on_fail_dependents():
    with tempfile.TemporaryDirectory() as t:
        o = t + "/order.txt"
        st = [S("A", f"echo A >> {o}; {OK}"), S("B", "exit 3", deps=["A"]), S("C", f"echo C >> {o}; {OK}", deps=["B"]), S("D", f"echo D >> {o}; {OK}", deps=["A"])]
        rc, r = run(t, st); assert rc == 1
        assert open(o).read().split() == ["A", "D"], open(o).read()
        assert v(r, "A") == "PASS" and v(r, "B") == "FAIL" and v(r, "C") == "FAIL" and json.load(open(r + "/C/verdict.json")).get("skipped") and v(r, "D") == "PASS"

def test_fail_fast_halts():
    with tempfile.TemporaryDirectory() as t:
        o = t + "/order.txt"; rc, r = run(t, [S("A", "exit 1"), S("D", f"echo D >> {o}; {OK}")], "--fail-fast"); assert rc == 1 and not os.path.exists(o)

def test_resume_skips_pass_and_redo():
    with tempfile.TemporaryDirectory() as t:
        o = t + "/n.txt"; st = [S("A", f"echo A >> {o}; {OK}"), S("B", f"echo B >> {o}; {OK}", deps=["A"])]
        run(t, st); run(t, st); assert open(o).read().split() == ["A", "B"]
        run(t, st, "--redo", "B"); assert open(o).read().split() == ["A", "B", "B"]

def test_missing_metrics_and_criteria_fail():
    with tempfile.TemporaryDirectory() as t:
        rc, r = run(t, [S("A", "true")]); assert rc == 1 and "no metrics" in json.load(open(r + "/A/verdict.json"))["reason"]
    with tempfile.TemporaryDirectory() as t:
        rc, r = run(t, [S("S4", OK, gpus=1)]); assert rc == 1 and v(r, "S4") == "FAIL"      # real criteria applied to name S4: empty metrics fail

def test_pending_propagates_not_fail():
    with tempfile.TemporaryDirectory() as t:
        pj = [S("A", precheck_no=True), S("B", deps=["A"])]
        p = B.load_plan_json(plan(t, [S("A"), S("B", deps=["A"])])); p[0]["precheck"] = lambda: (False, "no generator")
        a = B.parse(["--root", t + "/r", "--poll", "0.05", "--workdir", t, "--go"]); rc = B.Bench(a, p).run()
        assert rc == 0 and v(t + "/r", "A") == "PENDING" and v(t + "/r", "B") == "PENDING"

def test_cap_enforced_kills_stage():
    with tempfile.TemporaryDirectory() as t:
        t0 = time.time(); rc, r = run(t, [S("A", "sleep 30", est=[0, 0]), S("B")], "--max-minutes", "0.03")
        assert rc == 6 and time.time() - t0 < 15 and not os.path.exists(r + "/B/PASS")
        assert json.load(open(r + "/state.json"))["stages"]["A"]["status"] == "CAP"

def test_cap_usd_translates_to_minutes():
    a = B.parse(["--root", "/x", "--max-usd", "4", "--rate", "4", "--machine-gpus", "2", "--max-minutes", "999"]); b = B.Bench(a, []); assert abs(b.cap_s() - 1800) < 1e-6   # 4 USD at 8 USD/h = 30 min

def test_cap_blocks_start_of_next_stage():
    with tempfile.TemporaryDirectory() as t:
        rc, r = run(t, [S("A"), S("B", est=[500, 600], deps=["A"])], "--max-minutes", "5"); assert rc == 6 and v(r, "A") == "PASS" and v(r, "B") is None

def test_stop_file_stops_running_stage():
    with tempfile.TemporaryDirectory() as t:
        r = os.path.join(t, "root"); os.makedirs(r); threading.Timer(1.0, lambda: open(r + "/STOP", "w").write("x")).start()
        t0 = time.time(); rc, _ = run(t, [S("A", "sleep 30")]); assert rc == 7 and time.time() - t0 < 15

def test_heartbeat_written():
    with tempfile.TemporaryDirectory() as t:
        rc, r = run(t, [S("A", f"sleep 1; {OK}")]); hb = json.load(open(r + "/heartbeat")); assert "usd" in hb and "stage" in hb

def test_criteria_with_fabricated_metrics():
    good3 = dict(steps=20, sec_per_step_median=20, tokens_per_s=5000, peak_mem_gb=60, losses=[3, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9], loss_finite=True, persample_rows=5, ckpt10_ok=True, reload_ok=True, reload_samples=5, save_s=30)
    assert K.evaluate("S3", good3)["ok"]
    assert not K.evaluate("S3", dict(good3, losses=[2, 2, 2, 2, 2, 3, 3, 3, 3, 3]))["ok"]          # loss not decreasing
    assert not K.evaluate("S3", dict(good3, reload_ok=False))["ok"]
    s4 = dict(updates=2, rollout_s=[30, 28], train_s=[100, 99], update_s=[140, 135], gen_tok_per_s=8000, games_per_update=[9, 10], moves_per_game=13, invalid_share=.1, moves_kept=[128, 128], update_index=[0, 2], map_seeds_unique=True, persample_rows=256, peak_mem_gb=70, sync_s=5, fullstate_ok=True)
    assert K.evaluate("S4", s4)["ok"] and not K.evaluate("S4", dict(s4, moves_kept=[128, 120]))["ok"] and not K.evaluate("S4", dict(s4, map_seeds_unique=False))["ok"]
    s5 = dict(optimizer_present=True, resume_global_step=4, optimizer_loaded=True, final_global_step=8, update_index=[4, 6], fresh_maps=True, loss_continuity=True, full_state_save_s=60)
    assert K.evaluate("S5", s5)["ok"] and not K.evaluate("S5", dict(s5, optimizer_loaded=False))["ok"] and not K.evaluate("S5", dict(s5, update_index=[0, 1]))["ok"]
    s6 = dict(updates=2, rows_per_step=256, opt_steps_per_update=1, update_s=[200, 190], peak_mem_gb=75, kl_update1=0.0, family_keys=["outcome/correct_f1"], degenerate_group_frac=.3, group_geometry_ok=True)
    assert K.evaluate("S6", s6)["ok"] and not K.evaluate("S6", dict(s6, kl_update1=0.5))["ok"]

def test_collectors_on_fake_halo_output():
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(t + "/log"); os.makedirs(t + "/persample")
        with open(t + "/log/updates.jsonl", "w") as f:
            for i in range(2): f.write(json.dumps({"update_index": i, "phase_time/rollout": 30 + i, "phase_time/train": 100, "phase_time/weight_sync": 4, "moves_kept": 128, "moves_games": 9, "moves_collected": 130}) + "\n")
        with open(t + "/persample/upd-0.jsonl", "w") as f:
            for i in range(4): f.write(json.dumps({"seed": 70100000 + i, "game_id": i, "invalid": i == 0}) + "\n")
        out = t + "/m.json"; assert Hp.main(["collect-sp", "--out-dir", t, "--train-wall-s", "500", "--out", out]) == 0
        m = json.load(open(out)); assert m["updates"] == 2 and m["rollout_s"] == [30, 31] and m["train_s"] == [100, 100] and m["moves_kept"] == [128, 128] and m["invalid_share"] == 0.25 and m["map_seeds_unique"] and m["startup_s"] > 0
        cfg = t + "/tpl.yaml"; open(cfg, "w").write("max_steps: 100\nfull_state_at_steps: [100]\nfoo: 1\ndataset:\n- a\n- b\nz: 2\n")
        assert Hp.main(["render-config", "--template", cfg, "--out", t + "/o.yaml", "--set", "max_steps=2", "--set", "dataset=[\"q\"]"]) == 0
        txt = open(t + "/o.yaml").read(); assert "max_steps: 2" in txt and "- a" not in txt and "z: 2" in txt and 'dataset: ["q"]' in txt

def test_s5k_preempt_drill_plan_and_criteria_and_collector():
    import smoke_bench as SB, smoke_checks as K2
    names = [m["name"] for m in SB.STAGE_META]; assert names.index("S5k") == names.index("S5") + 1
    good = {"kill_after_save_ok": True, "both_verified_after_exit": True, "old_demoted_after_finish": True, "weights_kept_on_demoted": True, "final_global_step": 6,
            "optimizer_loaded": True, "seeds_same_on_replayed_updates": True, "seeds_overlap_exists": True}
    assert K2.evaluate("S5k", good)["ok"]
    for k in ("both_verified_after_exit", "seeds_same_on_replayed_updates", "optimizer_loaded"):
        assert not K2.evaluate("S5k", dict(good, **{k: False}))["ok"]
    assert K2.evaluate("S5k", dict(good, seeds_overlap_exists=False))["ok"]   # soft
    # collector on a fabricated run dir + the real rolling module (loaded by path)
    import importlib
    with tempfile.TemporaryDirectory() as t:
        run = t + "/run"; ck = run + "/ckpt"
        for step, heavy in ((4, True), (6, True), (2, False)):
            d = f"{ck}/checkpoint-{step}"; os.makedirs(d)
            open(d + "/model.safetensors", "w").write("w"); open(d + "/trainer_state.json", "w").write(json.dumps({"global_step": step}))
            if heavy: open(d + "/optimizer.pt", "w").write("o"); open(d + "/rng_state.pth", "w").write("r")
        halo = os.path.normpath((lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(HERE, "..", "..", "halo-private")))
        fsm = Hp._rolling(halo)
        for step in (4, 6): assert fsm.commit_full_state(f"{ck}/checkpoint-{step}", step, "rolling")[0]
        open(t + "/a.json", "w")
        assert Hp.main(["full-states", "--halo-dir", halo, "--dir", ck, "--out", t + "/after_C.json"]) == 0
        r = json.load(open(t + "/after_C.json")); assert r["steps"] == [4, 6] and r["latest"].endswith("checkpoint-6")
        for k in "ABC":
            os.makedirs(f"{t}/seg_{k}"); open(f"{t}/seg_{k}/persample_x.jsonl", "w").write("".join(json.dumps({"update_index": u, "seed": 100 + u}) + "\n" for u in (2, 3)))
        json.dump({"steps": [2], "latest": "x"}, open(t + "/after_A.json", "w")); json.dump({"steps": [2, 4], "latest": "y"}, open(t + "/after_B.json", "w"))
        assert Hp.main(["collect-preempt", "--dir", t, "--run", run, "--out", t + "/m.json", "--final-step", "6"]) == 0
        m = json.load(open(t + "/m.json")); assert m["kill_after_save_ok"] and m["both_verified_after_exit"] and m["seeds_same_on_replayed_updates"] and m["final_global_step"] == 6, m


if __name__ == "__main__":
    bad = 0
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            try: fn(); print("ok  ", n)
            except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
    print("FAILED" if bad else "all passed"); sys.exit(1 if bad else 0)
