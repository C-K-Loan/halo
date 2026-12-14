#!/usr/bin/env python3
""" CPU simulation of BOTH Modal queues with the REAL queue_runner.py, the REAL yaml files and a STUB `modal` executable on PATH (no Modal, no network): the training chain runs T2 -> T2_gate -> T4/T6 -> T6_gate -> T8
(no stub stage exits 5), uploads/copy-offs are non-blocking and never stop the chain even when they fail, the eval queue is separate and a failing eval cannot stop training. Run: python3 tools/test_modal_queue_sim.py"""
import json, os, stat, subprocess, sys, tempfile, time, traceback, yaml
HERE = os.path.dirname(os.path.abspath(__file__)); CFG = os.path.join(HERE, "..", "results", "configs")
STUB = '''#!/usr/bin/env bash
# stub modal: logs "<entry> <stage>" to $SIM_LOG; FAIL_ON="name1,name2" makes those exit 1; SLEEP seconds per call
[ "$2" = "--detach" ] && shift; ent=$(echo "$2" | sed 's/.*:://'); st=""; while [ $# -gt 0 ]; do [ "$1" = "--stage" ] && st="$2"; shift; done
echo "$(date +%s.%N) $ent $st START" >> "$SIM_LOG"; sleep "${SLEEP:-0.3}"; echo "$(date +%s.%N) $ent $st END" >> "$SIM_LOG"
case ",${FAIL_ON:-}," in *",$ent:$st,"*|*",$ent,"*) exit 1;; esac; exit 0
'''
def setup(config, gpus, fail_on="", extra_auth=None, release_t4=True):
    t = tempfile.mkdtemp(); os.makedirs(t + "/bin"); open(t + "/bin/modal", "w").write(STUB); os.chmod(t + "/bin/modal", 0o755)
    c = yaml.safe_load(open(os.path.join(CFG, config))); W = t + "/W"; os.makedirs(W)
    names = [s["name"] for s in c["stages"] if not s.get("manual")] + (extra_auth or []) + (["T4_selfplay"] if release_t4 and any(x["name"] == "T4_selfplay" for x in c["stages"]) else [])   # T4 is manual (released after gate PASS + T4 mini PASS)
    json.dump({"stages": names, "usd_cap": 1000.0, "max_hours": {s["name"]: max(1.0, 3 * s["est_hours"]) for s in c["stages"]}}, open(W + "/AUTHORISED", "w"))
    env = dict(os.environ, CRATER_SKIP_CLOSING="1", PATH=t + "/bin:" + os.environ["PATH"], SIM_LOG=t + "/sim.log", FAIL_ON=fail_on, SLEEP="0.3")
    r = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "run", "--config", os.path.join(CFG, config), "--workdir", W, "--gpus", str(gpus), "--min-free-gb", "0", "--poll", "0.2", "--grace", "2"], env=env, capture_output=True, text=True, timeout=180)
    log = [l.split() for l in open(t + "/sim.log")] if os.path.exists(t + "/sim.log") else []
    return r, W, [(l[1], l[2], l[3], float(l[0])) for l in log], c
def first(log, ent, st, what="START"): return next(t for e, s, w, t in log if e == ent and s == st and w == what)

def test_t4_waits_for_manual_release_and_is_detached():
    r, W, log, c = setup("lineage_queue_modal.yaml", 2, release_t4=False); assert r.returncode == 0, r.stdout + r.stderr
    runs = [s for e, s, w, t in log if e == "run_stage" and w == "START"]; assert runs == ["T2_sft", "T2_gate"], runs
    assert os.path.exists(W + "/WAITING_RELEASE.md") and "T4_selfplay" in open(W + "/WAITING_RELEASE.md").read()
    t4 = [x for x in c["stages"] if x["name"] == "T4_selfplay"][0]; assert t4["manual"] is True and "--detach" in t4["cmd"]


def test_training_chain_t2_gate_t4_only_no_t6_t8_no_release_wait():   # question branch dropped; T2_qa_calib lives in the EVAL queue (T4 never waits for it)
    r, W, log, c = setup("lineage_queue_modal.yaml", 2); assert r.returncode == 0, r.stdout + r.stderr
    assert "TODO" not in r.stdout + r.stderr and not os.path.exists(W + "/WAITING_RELEASE.md")   # (T4 released in this test)
    runs = [s for e, s, w, t in log if e == "run_stage" and w == "START"]; assert runs == ["T2_sft", "T2_gate", "T4_selfplay"], runs
    names = {s["name"] for s in c["stages"]}; assert not any(("T6" in n or "T8" in n or "qa_calib" in n) for n in names), names
    end = lambda st, e="run_stage": first(log, e, st, "END"); start = lambda st, e="run_stage": first(log, e, st)
    assert start("T2_gate") >= end("T2_sft") and start("T4_selfplay") >= end("T2_gate"), "gate and hand-over ordered"
    for st in ("T2_sft", "T4_selfplay"):
        assert start(st, "upload_weights") >= end(st), "an upload starts only after its stage is DONE"
    assert start("T2_sft", "upload_weights") < end("T4_selfplay"), "T2 upload runs ASYNC beside later stages (does not wait for the chain)"
    assert sorted(s for e, s, w, t in log if e == "copy_off" and w == "START") == sorted(["T2_sft", "T2_gate", "T4_selfplay"])
    st = json.load(open(W + "/state.json"))["stages"]; assert all(v["status"] == "done" for v in st.values()) and len(st) == len(c["stages"])
    assert not any(s["name"].endswith(("_eval_s1", "_eval_s2")) or "game_score" in s["name"] for s in c["stages"]), "no evaluation stage in the training queue"

def test_failed_upload_and_copyoff_never_stop_the_chain():
    r, W, log, c = setup("lineage_queue_modal.yaml", 2, fail_on="upload_weights,copy_off"); assert r.returncode == 0, r.stdout + r.stderr
    assert [s for e, s, w, t in log if e == "run_stage" and w == "START"][-1] == "T4_selfplay"
    assert os.path.exists(W + "/UPLOAD_WARNINGS.md") and "only on the Volume" in open(W + "/UPLOAD_WARNINGS.md").read()

def test_gate_failure_hard_stops_training_chain_only():
    r, W, log, c = setup("lineage_queue_modal.yaml", 2, fail_on="run_stage:T2_gate"); assert r.returncode != 0
    assert [s for e, s, w, t in log if e == "run_stage" and w == "START"] == ["T2_sft", "T2_gate"] and os.path.exists(W + "/STOP") and os.path.exists(W + "/STOP_REPORT.md")

def test_eval_queue_is_separate_and_cannot_stop_training():
    r, W, log, c = setup("lineage_queue_eval_modal.yaml", 1); assert r.returncode == 0, r.stdout + r.stderr
    runs = [s for e, s, w, t in log if e == "run_stage" and w == "START"]
    assert runs == ["T2_eval_s1", "T2_eval_s2", "BASE_eval_transfer", "T2_qa_calib", "T2_curve_s25", "T2_curve_s50", "T2_curve_s100", "T2_curve_s150", "T4_eval_s1", "T4_eval_s2"], runs         # teacher stages are manual: not started; qa_calib (optional measurement) after the T2 evals
    assert all(first(log, "run_stage", f"{m}_eval_s2") >= first(log, "run_stage", f"{m}_eval_s1", "END") for m in ("T2", "T4"))
    assert not any(s.endswith("teacher") for s in runs) and not any("T6" in s or "T8" in s for s in runs)
    r, W, log, c = setup("lineage_queue_eval_modal.yaml", 1, fail_on="run_stage:T2_eval_s1"); assert r.returncode != 0 and os.path.exists(W + "/STOP_REPORT.md"), "eval failure stops only the EVAL queue"
    train = yaml.safe_load(open(os.path.join(CFG, "lineage_queue_modal.yaml"))); assert not set(s["name"] for s in train["stages"]) & {"T2_eval_s1", "T2_eval_s2"}
    assert not any("needs" in s and any(n.endswith(("eval_s1", "eval_s2")) for n in s["needs"]) for s in train["stages"])

def test_qa_calib_optional_failure_never_stops_eval_queue():   #
    r, W, log, c = setup("lineage_queue_eval_modal.yaml", 1, fail_on="run_stage:T2_qa_calib"); assert not os.path.exists(W + "/STOP"), "an optional measurement never writes STOP"
    runs = [s for e, s, w, t in log if e == "run_stage" and w == "START"]; assert "T4_eval_s2" in runs and "T2_qa_calib" in runs
    q = {s["name"]: s for s in c["stages"]}["T2_qa_calib"]; assert q["optional"] is True and q["max_attempts"] == 1 and q["gpus"] == 1

def test_teacher_stage_only_when_authorised_and_budgets():
    c = yaml.safe_load(open(os.path.join(CFG, "lineage_queue_eval_modal.yaml"))); by = {s["name"]: s for s in c["stages"]}
    for m in ("T2", "T4"): assert by[f"{m}_game_score_teacher"]["manual"] is True and by[f"{m}_game_score_teacher"]["max_attempts"] == 1
    t = yaml.safe_load(open(os.path.join(CFG, "lineage_queue_modal.yaml"))); est = {s["name"]: s["est_hours"] for s in t["stages"]}
    assert est["T4_selfplay"] == 8.0 and est["T2_gate"] == 0.25 and "T6_gate" not in est, "per-stage budgets (est_hours -> AUTHORISED max_hours) kept"

if __name__ == "__main__":
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            try: f(); print("PASS", n)
            except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print("all passed" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
