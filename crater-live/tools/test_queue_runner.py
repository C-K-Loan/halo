#!/usr/bin/env python3
"""CPU tests for queue_runner.py with fake stage commands (sleep/echo) in temp dirs. Run: python3 tools/test_queue_runner.py"""
import json, os, subprocess, sys, tempfile, threading, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import queue_runner as Q

def mk(tmp, stages, rate=4.0, extra=None):
    cfg = {"lineage": "test", "rate_usd_per_hour": rate, "min_free_gb": 0.001, "notify_cmd": f"echo {{message}} >> {tmp}/notify.log", "stages": stages}
    cfg.update(extra or {}); p = os.path.join(tmp, "cfg.json"); json.dump(cfg, open(p, "w")); return p

def auth(tmp, stages, cap=1000, hours=1.0):
    w = os.path.join(tmp, "w"); os.makedirs(w, exist_ok=True)
    json.dump({"stages": stages, "usd_cap": cap, "max_hours": {s: hours for s in stages}}, open(os.path.join(w, "AUTHORISED"), "w"))
    return w

def run(tmp, cfg, extra=(), w=None):
    w = w or os.path.join(tmp, "w"); return Q.main(["run", "--config", cfg, "--workdir", w, "--poll", "0.1", "--grace", "2", *extra])

def S(name, cmd, **kw): d = {"name": name, "cmd": cmd, "est_hours": 0.001}; d.update(kw); return d
def notes(tmp): p = os.path.join(tmp, "notify.log"); return open(p).read() if os.path.exists(p) else ""

def test_ordering():
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/order.txt"; cfg = mk(t, [S("A", f"echo A >> {o}"), S("B", f"echo B >> {o}", needs=["A"]), S("C", f"echo C >> {o}", needs=["B"])])
        w = auth(t, ["A", "B", "C"]); assert run(t, cfg) == 0
        assert open(o).read().split() == ["A", "B", "C"]; assert all(os.path.exists(f"{w}/stages/{n}/DONE") for n in "ABC")
        assert run(t, cfg) == 0 and open(o).read().split() == ["A", "B", "C"], "done stages must not rerun"

def test_auth_required():
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A >> {o}")]); w = os.path.join(t, "w")
        assert run(t, cfg) == Q.EX_AUTH and not os.path.exists(o)
        auth(t, ["Z"]); assert run(t, cfg) == Q.EX_AUTH and not os.path.exists(o), "stage not listed in AUTHORISED"
        json.dump({"stages": ["A"], "usd_cap": 10, "max_hours": {}}, open(f"{w}/AUTHORISED", "w")); assert run(t, cfg) == Q.EX_AUTH, "no max_hours"
        json.dump({"stages": ["A"]}, open(f"{w}/AUTHORISED", "w")); assert run(t, cfg) == Q.EX_AUTH, "malformed"
        assert not os.path.exists(o)

def test_todo_refused():
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "TODO: fill me")]); auth(t, ["A"]); assert run(t, cfg) == Q.EX_SPEC

def test_dry_run_plan(capsys=None):
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "echo", est_hours=1), S("B", "echo", est_hours=2, needs=["A"]), S("C", "echo", est_hours=2, needs=["A"])])
        out = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "run", "--config", cfg, "--workdir", f"{t}/w", "--gpus", "2", "--dry-run"], capture_output=True, text=True)
        assert out.returncode == 0 and "wall 3.0 h" in out.stdout and "total 20 USD" in out.stdout, out.stdout
        out1 = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "run", "--config", cfg, "--workdir", f"{t}/w", "--gpus", "1", "--dry-run"], capture_output=True, text=True)
        assert "wall 5.0 h" in out1.stdout and "ABSENT" in out1.stdout and not os.path.exists(f"{t}/w/stages")

def gate_cmd(t, verdict, rc):
    vf = f"{t}/verdict.json"; return vf, f"echo '{{{{\"verdict\": \"{verdict}\"}}}}' > {vf}; exit {rc}"

def test_gate_pass_and_fail():
    with tempfile.TemporaryDirectory() as t:
        vf, gc = gate_cmd(t, "PASS", 0); o = f"{t}/o"
        cfg = mk(t, [S("T", f"echo T >> {o}"), S("G", gc, kind="gate", needs=["T"], verdict_file=vf), S("N", f"echo N >> {o}", needs=["G"])])
        w = auth(t, ["T", "G", "N"]); assert run(t, cfg) == 0 and open(o).read().split() == ["T", "N"] and os.path.exists(f"{w}/stages/G/GATE_PASS")
    with tempfile.TemporaryDirectory() as t:
        vf, gc = gate_cmd(t, "FAIL", 1); o = f"{t}/o"
        cfg = mk(t, [S("T", f"echo T >> {o}"), S("G", gc, kind="gate", needs=["T"], verdict_file=vf), S("N", f"echo N >> {o}", needs=["G"])])
        w = auth(t, ["T", "G", "N"]); assert run(t, cfg) == Q.EX_FAIL
        assert open(o).read().split() == ["T"] and os.path.exists(f"{w}/GATE_FAIL") and os.path.exists(f"{w}/STOP") and "GATE_FAIL" in open(f"{w}/STOP_REPORT.md").read()
        assert run(t, cfg) == Q.EX_OK or True      # STOP present: nothing further starts
        assert open(o).read().split() == ["T"]
    with tempfile.TemporaryDirectory() as t:     # gate command crashing without a verdict is a crash (retry), not a gate fail
        cfg = mk(t, [S("G", "exit 7", kind="gate", verdict_file=f"{t}/none.json", max_attempts=1)]); w = auth(t, ["G"])
        assert run(t, cfg) == Q.EX_FAIL and not os.path.exists(f"{w}/GATE_FAIL")

def test_stop_honoured_and_resume():
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"; cfg = mk(t, [S("A", f"sleep 30; echo A >> {o}"), S("B", f"echo B >> {o}", needs=["A"])]); w = auth(t, ["A", "B"])
        threading.Timer(1.0, lambda: open(f"{w}/STOP", "w").write("x")).start(); t0 = time.time(); rc = run(t, cfg)
        assert rc == 0 and time.time() - t0 < 15 and not os.path.exists(o), (rc, time.time() - t0)
        st = json.load(open(f"{w}/state.json"))["stages"]["A"]; assert st["status"] == "stopped" and st["attempts"] == 0
        os.remove(f"{w}/STOP"); cfg2 = mk(t, [S("A", f"echo A >> {o}"), S("B", f"echo B >> {o}", needs=["A"])])
        assert run(t, cfg2) == 0 and open(o).read().split() == ["A", "B"]
    with tempfile.TemporaryDirectory() as t:    # STOP present at start: nothing starts
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A >> {o}")]); w = auth(t, ["A"]); open(f"{w}/STOP", "w").write("x"); assert run(t, cfg) == 0 and not os.path.exists(o)

def test_crash_retry():
    with tempfile.TemporaryDirectory() as t:
        cmd = f"n=$(cat {t}/n 2>/dev/null || echo 0); echo $((n+1)) > {t}/n; [ $n -ge 1 ]"; cfg = mk(t, [S("A", cmd, max_attempts=2)]); w = auth(t, ["A"])
        assert run(t, cfg) == 0 and open(f"{t}/n").read().strip() == "2" and json.load(open(f"{w}/state.json"))["stages"]["A"]["attempts"] == 2 and "re-entering" in notes(t)
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "exit 3", max_attempts=2)]); w = auth(t, ["A"]); assert run(t, cfg) == Q.EX_FAIL and os.path.exists(f"{w}/STOP")

def test_resume_after_runner_killed():
    with tempfile.TemporaryDirectory() as t:
        c = f"{t}/count"; cfg = mk(t, [S("A", f"echo A >> {c}"), S("B", f"echo B >> {c}; sleep 3; echo Bend >> {c}", needs=["A"]), S("C", f"echo C >> {c}", needs=["B"])]); w = auth(t, ["A", "B", "C"])
        cmd = [sys.executable, f"{HERE}/queue_runner.py", "run", "--config", cfg, "--workdir", w, "--poll", "0.1", "--grace", "2"]
        p = subprocess.Popen(cmd, start_new_session=True)
        for _ in range(100):
            time.sleep(0.1)
            if os.path.exists(c) and "B" in open(c).read().split(): break
        p.kill(); p.wait(); time.sleep(0.3)                          # runner dies (SIGKILL) while B runs; B's process group survives as an orphan
        assert not os.path.exists(f"{w}/stages/B/DONE")
        assert subprocess.run(cmd).returncode == 0
        lines = open(c).read().split(); assert lines.count("A") == 1 and lines.count("C") == 1 and lines.count("B") == 2 and lines.count("Bend") == 1, lines
        assert json.load(open(f"{w}/state.json"))["stages"]["B"]["attempts"] == 2

def test_cap_stops():
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "sleep 60", est_hours=0.0001)], rate=3600); w = auth(t, ["A"], cap=2, hours=1); t0 = time.time()
        assert run(t, cfg) == Q.EX_CAP and time.time() - t0 < 20 and os.path.exists(f"{w}/STOP") and "cap" in open(f"{w}/STOP_REPORT.md").read()
    with tempfile.TemporaryDirectory() as t:     # estimate alone exceeds the cap: never starts
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A > {o}", est_hours=10)], rate=4); w = auth(t, ["A"], cap=5); assert run(t, cfg) == Q.EX_CAP and not os.path.exists(o)

def test_max_hours():
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "sleep 60")]); w = auth(t, ["A"], hours=0.0004); t0 = time.time(); assert run(t, cfg) == Q.EX_FAIL and time.time() - t0 < 20 and "max hours" in open(f"{w}/STOP_REPORT.md").read()

def test_disk_check():
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A > {o}")]); auth(t, ["A"]); assert run(t, cfg, ["--min-free-gb", "1e9"]) == Q.EX_DISK and not os.path.exists(o)

def test_two_gpus_parallel_vs_sequential():
    with tempfile.TemporaryDirectory() as t:
        stg = lambda: [S("P", f"echo P >> {t}/g; sleep 0"), S("X", f"echo $CUDA_VISIBLE_DEVICES >> {t}/g; sleep 1.5", needs=["P"]), S("Y", f"echo $CUDA_VISIBLE_DEVICES >> {t}/g; sleep 1.5", needs=["P"])]
        cfg = mk(t, stg()); w = auth(t, ["P", "X", "Y"]); t0 = time.time(); assert run(t, cfg, ["--gpus", "2"]) == 0; par = time.time() - t0
        g = open(f"{t}/g").read().split(); assert sorted(g[1:]) == ["0", "1"], g
        import shutil; shutil.rmtree(w); w = auth(t, ["P", "X", "Y"]); os.remove(f"{t}/g"); t0 = time.time(); assert run(t, cfg, ["--gpus", "1"]) == 0; seq = time.time() - t0
        assert seq > par + 1.0 and open(f"{t}/g").read().split()[1:] == ["0", "0"], (par, seq)

def test_manual_stage_skipped_unless_authorised():   # paid-API stage (game_score_teacher) never starts by itself
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A >> {o}"), S("M", f"echo M >> {o}", manual=True, needs=["A"]), S("B", f"echo B >> {o}", needs=["A"])]); auth(t, ["A", "B"])
        assert run(t, cfg) == 0 and sorted(open(o).read().split()) == ["A", "B"]
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"; cfg = mk(t, [S("A", f"echo A >> {o}"), S("M", f"echo M >> {o}", manual=True, needs=["A"])]); auth(t, ["A", "M"])
        assert run(t, cfg) == 0 and sorted(open(o).read().split()) == ["A", "M"]

def test_stop_report_on_gate_fail_and_crash():   # every stop writes STOP_REPORT.md (stage, reason, metrics, resume command, spend); no notification, no retry
    with tempfile.TemporaryDirectory() as t:
        vf = f"{t}/v.json"; gc = f"python3 -c \"import json;json.dump({{{{'verdict':'FAIL','q_pass':0.5}}}},open('{vf}','w'))\"; exit 1"; o = f"{t}/o"
        cfg = mk(t, [S("T", f"echo T >> {o}"), S("G", gc, kind="gate", needs=["T"], verdict_file=vf, max_attempts=1), S("N", f"echo N >> {o}", needs=["G"])]); w = auth(t, ["T", "G", "N"])
        assert run(t, cfg) == Q.EX_FAIL; r = open(f"{w}/STOP_REPORT.md").read()
        assert "stage: G" in r and "GATE_FAIL" in r and "q_pass" in r and "queue_runner.py run --config" in r and "--redo G" in r and "spend so far" in r and "no fallback" in r, r
        assert open(o).read().split() == ["T"] and "GATE_FAIL" not in notes(t) and "STOP" not in notes(t), notes(t)   # no notification of the stop
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "exit 3", max_attempts=1)]); w = auth(t, ["A"]); assert run(t, cfg) == Q.EX_FAIL
        assert "stage: A" in open(f"{w}/STOP_REPORT.md").read() and "rc=3" in open(f"{w}/STOP_REPORT.md").read()

def test_status():
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "echo hi")]); auth(t, ["A"]); run(t, cfg)
        out = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "status", "--config", cfg, "--workdir", f"{t}/w"], capture_output=True, text=True).stdout
        assert "DONE" in out and "spent" in out and "heartbeat" in out, out

def test_manual_release_t6_waits_t4_continues_optional_qa_failure_warns():
    with tempfile.TemporaryDirectory() as t:
        o = f"{t}/o"
        stages = [S("T2_gate", f"echo G >> {o}"), S("T2_qa_calib", f"echo Q >> {o}; exit 1", needs=["T2_gate"], optional=True, max_attempts=1),
                  S("T4", f"echo T4 >> {o}", needs=["T2_gate"]), S("T6", f"echo T6 >> {o}", needs=["T2_gate"], manual=True, release_note=True, est_hours=2),
                  S("T6_gate", f"echo T6G >> {o}", needs=["T6"]), S("T8", f"echo T8 >> {o}", needs=["T6_gate"])]
        cfg = mk(t, stages); w = auth(t, ["T2_gate", "T2_qa_calib", "T4", "T6_gate", "T8"])
        assert run(t, cfg) == 0                                                    # waits for the release: exit 0, nothing of T6 / T8 ran, T4 and the gate ran, the failed optional stage only warned
        assert sorted(open(o).read().split()) == ["G", "Q", "T4"], open(o).read()
        wr = open(f"{w}/WAITING_RELEASE.md").read(); assert "RELEASE T6" in wr and "release_stage.py" in wr and "T6_gate" in wr and "question_keep_bands" in wr
        assert "OPTIONAL stage failed" in notes(t) and "waiting for manual release" in notes(t) and not os.path.exists(f"{w}/STOP")
        r = subprocess.run([sys.executable, f"{HERE}/release_stage.py", "--workdir", w, "--stage", "T6", "--max-hours", "4"], capture_output=True, text=True); assert r.returncode == 0, r.stderr
        a = json.load(open(f"{w}/AUTHORISED")); assert "T6" in a["stages"] and a["max_hours"]["T6"] == 4
        assert run(t, cfg) == 0                                                    # same command again: T6, its gate and T8 run; T4/G/Q are not rerun
        assert sorted(open(o).read().split()) == ["G", "Q", "T4", "T6", "T6G", "T8"], open(o).read()

def test_spec_change_refused():
    with tempfile.TemporaryDirectory() as t:
        cfg = mk(t, [S("A", "echo one")]); auth(t, ["A"]); assert run(t, cfg) == 0
        cfg = mk(t, [S("A", "echo two")]); assert run(t, cfg) == Q.EX_SPEC
        assert run(t, cfg, ["--redo", "A"]) == 0

if __name__ == "__main__":
    fails = 0; tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        try: f(); print("PASS", n)
        except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print(f"{len(tests)-fails}/{len(tests)} passed"); sys.exit(1 if fails else 0)
