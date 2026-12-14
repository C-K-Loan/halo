#!/usr/bin/env python3
"""CPU tests for (session1 container body, local runner modal_session.py, smoke_bench --modal/--stage-budget, rescaler ingestion). STUB modal. Run: python3 tools/test_modal_session1.py"""
import contextlib, io, json, os, subprocess, sys, tempfile, textwrap, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test_modal_app as T   # installs the stub modal, imports modal_app as T.M
M = T.M
import modal_session as MS, smoke_bench as B

def test_session1_function_shape():
    f = T.App.functions["session1_fn"]; assert f.kw["gpu"].startswith("H100") and ":" not in f.kw["gpu"] and f.kw["timeout"] == 85 * 60 and "retries" not in f.kw
    assert "smoke_cpu" in T.App.functions and "gpu" not in T.App.functions["smoke_cpu"].kw
    c = M.session1_command("/mnt/crater/W/session1/x"); j = " ".join(c)
    for k in ("--stages S0,S1,S2,S3", "--machine-gpus 1", "--max-usd 5.0", "--max-minutes 62.0", "--modal", "--go", "--stage-budget S0=6,S1=5,S2=15,S3=30", "--vllm-venv /opt/vllm-env"): assert k in j, k
    assert sum(float(x.split("=")[1]) for x in M.SESSION1["budgets"].split(",")) <= M.SESSION1["max_minutes"]

def test_smoke_bench_modal_dry_run_and_budget():
    out = io.StringIO()
    with contextlib.redirect_stdout(out): B.main(["--dry-run", "--phase", "rented", "--modal", "--machine-gpus", "1", "--max-usd", "5", "--max-minutes", "70"])
    s = out.getvalue(); assert 'model_name_or_path=\\"$BASE\\"' in s and "effective cap 63 min" in s
    assert "VLLM_CMD:-$VENV/bin/vllm serve" in B.PRE
    with tempfile.TemporaryDirectory() as t:
        plan = os.path.join(t, "p.json"); json.dump([dict(name="A", cmd="sleep 30; echo '{}' > $D/metrics.json", est=[1, 1])], open(plan, "w"))
        t0 = time.time(); rc = B.main(["--root", t + "/r", "--plan-json", plan, "--poll", "0.05", "--grace", "2", "--workdir", t, "--go", "--stage-budget", "A=0.02"])
        assert rc == 1 and time.time() - t0 < 15 and "budget" in json.load(open(t + "/r/A/verdict.json"))["reason"]

def test_execute_session1_streams_and_returns(capfd=None):
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(t + "/base"); root = t + "/W/session1/r"; vol = T.Volume()
        def popen(argv, **k):
            class P:
                n = 0; returncode = 0
                def poll(s):
                    s.n += 1
                    if s.n == 2:
                        for st in ("S0", "S1"):
                            os.makedirs(f"{root}/{st}"); open(f"{root}/{st}/PASS", "w").write("x"); json.dump({"x": 1}, open(f"{root}/{st}/metrics.json", "w")); json.dump({"verdict": "PASS"}, open(f"{root}/{st}/verdict.json", "w"))
                        json.dump({"spent_s": 9, "stages": {"S0": {"seconds": 3.0}, "S1": {"seconds": 4.0}}}, open(f"{root}/state.json", "w"))
                    return None if s.n < 4 else 0
            return P()
        out = io.StringIO()
        with contextlib.redirect_stdout(out): res = M.execute_session1("r", vol, vol=t, popen=popen, sleep=lambda x: None)
        lines = [l for l in out.getvalue().splitlines() if l.startswith("@@")]
        assert [l.split()[0] for l in lines if l.startswith("@@STAGE")] == ["@@STAGE", "@@STAGE"] and lines[0].startswith("@@START") and lines[-1].startswith("@@END")
        assert res["rc"] == 0 and res["stages"] == ["S0", "S1"] and vol.commits >= 3
        assert M.execute_session1("r", T.Volume(), vol=t + "/nobase", popen=popen)["rc"] == 4

FAKE = r'''
import json, sys, time
mode = sys.argv[1]
def e(tag, o): print("@@" + tag + " " + json.dumps(o), flush=True)
if mode == "nostart": time.sleep(60)
e("START", {})
for s in ("S0", "S1", "S2", "S3"):
    if mode == "hang" and s == "S2": time.sleep(60)
    e("STAGE", {"stage": s, "seconds": 10.0 + len(s), "verdict": {"verdict": "FAIL" if mode == "fail" and s == "S3" else "PASS"},
                "metrics": {"sec_per_step_median": 20.0, "startup_s": 100.0, "save_s": 30.0, "tokens_per_s": 5000, "peak_mem_gb": 60.0} if s == "S3" else {"load_s": 90.0}})
e("END", {"gpu_seconds": 2400.0, "rc": 0})
'''
def run_runner(mode, *extra):
    t = tempfile.mkdtemp(); fp = os.path.join(t, "fake.py"); open(fp, "w").write(FAKE)
    argv = ["--root", t + "/root", "--poll", "0.05", "--grace", "2", "--heartbeat-s", "0.05", "--cmd", f"{sys.executable} {fp} {mode}", "--go", *extra]
    out = io.StringIO()
    with contextlib.redirect_stdout(out): rc = MS.main(argv)
    return rc, t + "/root", out.getvalue()

def test_runner_ok_cost_line_measured_json_and_rescaler():
    rc, R, out = run_runner("ok"); assert rc == 0, out
    assert "COST LINE: session1 measured 2400 GPU-seconds (40.0 min) x 1 GPU x 4.75 USD/GPU-h = 3.17 USD" in out
    m = json.load(open(R + "/measured.json")); assert m["usd"] == 3.167 and set(m["stages"]) == {"S0", "S1", "S2", "S3"} and os.path.exists(R + "/heartbeat")
    assert json.load(open(R + "/state.json"))["usd"] == 3.167

def test_runner_fail_exit_1():
    assert run_runner("fail")[0] == 1

def test_runner_cap_kills():
    t0 = time.time(); rc, R, out = run_runner("hang", "--max-minutes", "0.03"); assert rc == 6 and time.time() - t0 < 20 and "killed by CAP" in out and json.load(open(R + "/measured.json"))["killed_by"] == "CAP"
    rc, R, out = run_runner("hang", "--max-usd", "0.04", "--max-minutes", "70"); assert rc == 6   # USD translates into minutes: 0.04 USD = 30 s

def test_runner_stop_file_and_nostart_and_nogo():
    t = tempfile.mkdtemp(); fp = os.path.join(t, "fake.py"); open(fp, "w").write(FAKE); os.makedirs(t + "/root"); open(t + "/root/STOP", "w").write("")
    with contextlib.redirect_stdout(io.StringIO()): rc = MS.main(["--root", t + "/root", "--poll", "0.05", "--grace", "2", "--cmd", f"{sys.executable} {fp} hang", "--go"])
    assert rc == 7
    assert run_runner("nostart", "--start-limit-min", "0.02")[0] == 8
    with contextlib.redirect_stderr(io.StringIO()): assert MS.main(["--root", t + "/r2"]) == 3
    with contextlib.redirect_stdout(io.StringIO()): assert MS.main(["--root", t + "/r2", "--dry-run"]) == 0

def test_session1_upload_proof_after_s3_reports_mb_s():   #
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(t + "/base"); vol = T.Volume()
        def popen(argv, **k):
            class P:
                returncode = 0
                def poll(s): return 0
            return P()
        out = io.StringIO()
        with contextlib.redirect_stdout(out): res = M.execute_session1("r", vol, vol=t, popen=popen, sleep=lambda x: None, proof=lambda root, owner, vo: {"rc": 0, "upload_mb_s": 211.5, "repo": "own/crater-upload-test"}, owner="own")
        assert res["upload_mb_s"] == 211.5 and any(l.startswith("@@UPLOAD") for l in out.getvalue().splitlines()) and res["upload_proof"]["repo"].endswith("upload-test")
        out = io.StringIO()
        with contextlib.redirect_stdout(out): res = M.execute_session1("r2", vol, vol=t, popen=popen, sleep=lambda x: None, upload_proof="no", proof=lambda *a: 1 / 0)
        assert "upload_proof" not in res, "--no-upload-proof skips it"
        r = M.session1_upload_proof(t + "/none", "own", vol=t); assert r["rc"] == 4
        d = t + "/rootx/S3/run/ckpt/checkpoint-10"; os.makedirs(d); open(d + "/model.safetensors", "w").write("w"); open(t + "/rootx/S3/run/FINAL_PATH", "w").write(d)
        calls = []; r = M.session1_upload_proof(t + "/rootx", "own", vol=t, run=lambda argv, **k: (calls.append(argv), type("R", (), {"returncode": 0, "stdout": "ok", "stderr": ""})())[1], loader=lambda *a: (0, "healthy after 7s"))
        assert r["rc"] == 0 and r["pulled_load_s"] == 7.0 and "proof" in calls[0] and "--public" not in calls[0]

if __name__ == "__main__":
    bad = 0
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            try: fn(); print("ok  ", n)
            except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
    print("FAILED" if bad else "all passed"); sys.exit(1 if bad else 0)
