#!/usr/bin/env python3
"""CPU tests for modal_app.py with a STUB `modal` module (no Modal install, no account, no network). Run: python3 tools/test_modal_app.py"""
import json, os, sys, tempfile, time, traceback, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

CALLS = []
class _Chain:   # records every builder call
    def __init__(self, tag, args=(), kw=None): self.tag, self.args, self.kw = tag, args, kw or {}
def _img(name):
    def f(self, *a, **k): CALLS.append((name, a, k)); return self
    return f
class Image:
    @classmethod
    def from_registry(cls, ref, **k): CALLS.append(("from_registry", (ref,), k)); return cls()
for _n in ("entrypoint", "run_commands", "dockerfile_commands", "env", "add_local_dir", "add_local_file", "pip_install"): setattr(Image, _n, _img(_n))
class Volume:
    commits = 0; reloads = 0
    @classmethod
    def from_name(cls, name, **k): CALLS.append(("volume", (name,), k)); return cls()
    def commit(self): self.commits += 1
    def reload(self): self.reloads += 1
class Secret:
    @classmethod
    def from_name(cls, name): CALLS.append(("secret", (name,), {})); return cls()
class Retries:
    def __init__(self, **k): self.kw = k
class _Fn:
    def __init__(self, fn, kw): self.fn, self.kw = fn, kw; self.remote_result = None; self.remote_calls = []
    def remote(self, *a, **k): self.remote_calls.append((a, k)); return self.remote_result if self.remote_result is not None else self.fn(*a, **k)
    def __call__(self, *a, **k): return self.fn(*a, **k)
class App:
    functions = {}
    def __init__(self, name): self.name = name
    def function(self, **kw):
        def deco(fn): f = _Fn(fn, kw); App.functions[fn.__name__] = f; return f
        return deco
    def local_entrypoint(self):
        return lambda fn: fn
stub = types.ModuleType("modal"); stub.Image, stub.Volume, stub.Secret, stub.Retries, stub.App = Image, Volume, Secret, Retries, App
sys.modules["modal"] = stub
import modal_app as M

HALO_PRIVATE = M.LOCAL_HALO
def tmpvol():
    t = tempfile.mkdtemp(); return t

def full_state(ck, step):   # a verified rolling full state via the real module
    d = f"{ck}/checkpoint-{step}"; os.makedirs(d)
    open(d + "/model.safetensors", "w").write("w"); open(d + "/optimizer.pt", "w").write("o"); open(d + "/rng_state.pth", "w").write("r")
    open(d + "/trainer_state.json", "w").write(json.dumps({"global_step": step}))
    assert M.load_rolling(HALO_PRIVATE).commit_full_state(d, step, "rolling")[0]
    return d

class FakeProc:
    def __init__(self, rc=0, side=None): self.rc, self.pid = rc, 999999; self.side = side
    def wait(self):
        if self.side: self.side()
        return self.rc
def fake_popen(rc=0, side=None, seen=None):
    def p(argv, **k):
        if seen is not None: seen.append((argv, k))
        return FakeProc(rc, side)
    return p

def test_image_secret_volume_gpu_timeout():
    names = [c[0] for c in CALLS]
    fr = [c for c in CALLS if c[0] == "from_registry"][0]; assert fr[1][0].endswith("halo:hopper-1.3.0")
    dc = [c for c in CALLS if c[0] == "dockerfile_commands"][0][1][0]; assert any("COPY --from=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in x for x in dc)
    assert ("secret", ("hf-token",), {}) in CALLS and not any("hf_" in json.dumps(c, default=str) for c in CALLS)
    vol = [c for c in CALLS if c[0] == "volume"][0]; assert vol[1] == ("crater",) and vol[2]["version"] == 2 and vol[2]["create_if_missing"] is True
    ad = [c for c in CALLS if c[0] == "add_local_dir"][0]; assert ad[1][1] == "/root/Agent/career/workspace/crater" and ad[2]["copy"] is True and callable(ad[2]["ignore"])
    env = [c for c in CALLS if c[0] == "env"][0][1][0]; assert env["VLLM_CMD"] == "vllm-serve" and env["HOME"] == "/root" and M.CRATER in env["PYTHONPATH"]
    assert any("patch -p1" in x for c in CALLS if c[0] == "run_commands" for x in c[1])
    f2 = App.functions["run_stage_2gpu"]; assert f2.kw["gpu"] == "H100:2" and f2.kw["timeout"] == int(12.7 * 3600) and f2.kw["volumes"].keys() == {"/mnt/crater"} and f2.kw["retries"].kw["max_retries"] == 2
    # every function has a Modal timeout = stage cap + margin (no 24 h function left)
    assert App.functions["run_stage_1gpu"].kw["timeout"] == int(3.4 * 3600) and App.functions["evaluate_fn"].kw["timeout"] == int(0.7 * 3600) and App.functions["eval_fn"].kw["timeout"] == int(2.2 * 3600) and App.functions["fetch_base"].kw["timeout"] == int(1.2 * 3600)
    assert all(M.STAGE_CAP_H[k] * 3600 < t for k, t in (("T2_sft", M.T_1GPU), ("T2_gate", M.T_GATE), ("T4_selfplay", M.T_2GPU), ("T2_eval_s1", M.T_EVAL), ("T2_qa_calib", M.T_EVAL)))
    assert App.functions["run_stage_1gpu"].kw["gpu"].startswith("H100") and "gpu" not in App.functions["fetch_base"].kw

def test_in_container_cap_ledger_refuses_and_kills():
    with tempfile.TemporaryDirectory() as t:
        v = os.path.join(t, "vol"); sd = M.stage_dir("T2_sft", v); os.makedirs(sd); json.dump({"seconds": 3.2 * 3600}, open(sd + "/LEDGER.json", "w"))
        r = M.execute_stage("T2_sft", "r", Volume(), vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(0, None, []), install_signals=False, poll=0.05)
        assert r["rc"] == 6 and "max_hours" in r["error"], r

def test_overlay_files_exist_locally_and_rolling_key_present():
    for local, remote in M.OVERLAYS + [M.PR469_PATCH]: assert os.path.isfile(local), local
    assert "full_state_every" in open(f"{HALO_PRIVATE}/halo/configs/grpo_environmental.py").read()
    assert open(f"{M.LOCAL_CRATER}/halo-image/hopper-1.3.0/registry.py").read().count("RegisteredEnvironment") > 3   # 1.3.0 base, not the rc1 one

def test_crater_ignore():
    L = M.LOCAL_CRATER; ig = lambda r: M.crater_ignore(os.path.join(L, r))
    assert not ig("tools/train_stage.sh") and not ig("crater15/prompt.py") and not ig("results/configs/T4_selfplay.yaml") and not ig("results/crater_q_dataset_v1/train.jsonl")
    assert ig("archive") and ig("runs/x") and ig("results/ablations/a.json") and ig("crater15/x.pyc") and ig("tools/x.py.bak1") and ig("crater15/__pycache__/a.py")

def test_stage_mapping_and_command_lines():
    assert M.function_for("T4_selfplay") is App.functions["run_stage_2gpu"] and M.function_for("T2_sft") is App.functions["run_stage_1gpu"]
    c, env = M.stage_command("T4_selfplay", "/v")
    assert c.startswith(f"bash {M.CRATER}/tools/train_stage.sh rl T4_selfplay {M.CRATER}/results/configs/T4_selfplay.yaml /v/W/stages/{M.STAGE_DIR_ALIAS.get('T4_selfplay', 'T4_selfplay')} /v/W/stages/T2_sft")
    assert env["HALO_DIR"] == "/workspace" and env["VLLM_CMD"] == "vllm-serve" and env["CUDA_VISIBLE_DEVICES"] == "0,1" and "RESUME_FROM" not in env
    c, env = M.stage_command("T4_selfplay", "/v", resume_from="/v/ck/checkpoint-10"); assert env["RESUME_FROM"] == "/v/ck/checkpoint-10"
    c, env = M.stage_command("T2_sft"); assert " sft T2_sft " in c and c.endswith("sft_n1_273.jsonl") and env["CUDA_VISIBLE_DEVICES"] == "0"
    c, _ = M.stage_command("T8_selfplay"); assert c.split()[-1] == f"{M.VOL}/W/stages/T6_question"
    c, _ = M.stage_command("T6_question"); assert c.endswith("heldout.jsonl") and "train.jsonl" in c
    c, _ = M.stage_command("T2_gate"); assert "rented_eval.sh" in c and "--light 40 --two-stage" in c and "T2_sft/FINAL_PATH" in c

def test_queue_config_modal_matches_stage_table():
    import yaml
    cfg = yaml.safe_load(open(f"{M.LOCAL_CRATER}/results/configs/lineage_queue_modal.yaml")); assert cfg["rate_usd_per_hour"] == 4.75 and cfg["min_free_gb"] == 0
    for s in cfg["stages"]:
        if s["name"] in M.STAGES: assert "modal_app.py::run_stage --stage {stage} --run-id" in s["cmd"] and (("--detach" in s["cmd"]) == (s["name"] == "T4_selfplay")) and s["gpus"] == M.STAGES[s["name"]]["gpus"]
    assert yaml.safe_load(open(f"{M.LOCAL_CRATER}/results/configs/lineage_queue.yaml"))["rate_usd_per_hour"] == 4.75

def test_resume_decision():
    v = tmpvol(); H = HALO_PRIVATE
    assert M.decide_resume("T4_selfplay", v, H) == ("fresh", None)
    ck = M.ckpt_dir("T4_selfplay", v); os.makedirs(ck + "/checkpoint-10"); open(ck + "/checkpoint-10/model.safetensors", "w").write("w")
    assert M.decide_resume("T4_selfplay", v, H) == ("restart", ck)                       # weights only: cannot resume exactly
    d = full_state(ck, 20); assert M.decide_resume("T4_selfplay", v, H) == ("resume", d)
    d30 = full_state(ck, 30); assert M.decide_resume("T4_selfplay", v, H) == ("resume", d30)   # latest verified
    open(d30 + "/optimizer.pt", "w").write("torn!"); assert M.decide_resume("T4_selfplay", v, H) == ("resume", d)   # torn newest is skipped
    ck2 = M.ckpt_dir("T2_sft", v); os.makedirs(ck2); full_state(ck2, 25); assert M.decide_resume("T2_sft", v, H)[0] == "restart"   # SFT never resumes
    os.makedirs(M.stage_dir("T4_selfplay", v), exist_ok=True); json.dump({"cmd_hash": M.cmd_hash("T4_selfplay", v), "final": "/f"}, open(M.done_file("T4_selfplay", v), "w"))
    assert M.decide_resume("T4_selfplay", v, H) == ("done", "/f")
    json.dump({"cmd_hash": "other"}, open(M.done_file("T4_selfplay", v), "w")); assert M.decide_resume("T4_selfplay", v, H)[0] == "refuse"

def test_execute_stage_fresh_done_and_idempotent():
    v = tmpvol(); vol = Volume(); seen = []
    def side(): open(M.stage_dir("T4_selfplay", v) + "/FINAL_PATH", "w").write("/v/final\n")
    r = M.execute_stage("T4_selfplay", "r1", vol, vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(0, side, seen), install_signals=False, poll=0.05)
    assert r["rc"] == 0 and r["final"] == "/v/final" and vol.reloads == 1 and vol.commits >= 1 and os.path.exists(M.done_file("T4_selfplay", v))
    assert seen[0][0][:2] == ["bash", "-c"] and seen[0][1]["env"]["VLLM_CMD"] == "vllm-serve" and seen[0][1]["start_new_session"] is True
    r2 = M.execute_stage("T4_selfplay", "r1", vol, vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(1, None, seen), install_signals=False)   # a retry after DONE: no second launch
    assert r2["decision"] == "done" and len(seen) == 1

def test_execute_stage_preempted_then_resumes_from_verified_state():
    v = tmpvol(); vol = Volume(); seen = []; sd = M.stage_dir("T4_selfplay", v)
    r = M.execute_stage("T4_selfplay", "r1", vol, vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(137, lambda: full_state(M.ckpt_dir("T4_selfplay", v), 10), seen), install_signals=False, poll=0.05)
    assert r["rc"] == 137 and not os.path.exists(M.done_file("T4_selfplay", v))          # killed: returned, not raised, no DONE
    r = M.execute_stage("T4_selfplay", "r1", vol, vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(0, None, seen), install_signals=False, poll=0.05)   # Modal's retry
    assert r["decision"] == "resume" and seen[1][1]["env"]["RESUME_FROM"] == f"{sd}/ckpt/checkpoint-10" and r["rc"] == 0
    log = open(sd + "/stage.log").read(); assert log.count("=== attempt") == 2 and "decision=resume" in log

def test_weights_only_leftovers_are_moved_aside_on_restart():
    v = tmpvol(); vol = Volume(); ck = M.ckpt_dir("T4_selfplay", v); os.makedirs(ck + "/checkpoint-10")
    M.execute_stage("T4_selfplay", "r", vol, vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(0), install_signals=False, poll=0.05, now=lambda: 5)
    assert not os.path.exists(ck) and os.path.isdir(ck + ".discarded-5")

def test_committer_commits_on_change():
    v = tmpvol(); vol = Volume(); c = M.Committer(vol, v, poll=0.02, max_idle=999); c.start(); time.sleep(0.1)
    n0 = vol.commits; open(v + "/f", "w").write("x"); time.sleep(0.2); c.stop(); assert vol.commits >= n0 + 2   # change commit + final commit

def test_upload_is_gated():
    calls = []
    def run(argv, **k): calls.append(argv); return types.SimpleNamespace(returncode=1 if "scrub" in argv[-2] and BAD[0] else 0, stdout="x")
    BAD = [True]
    assert M.upload_gate("/d", "o/r", "no", run=run)["rc"] == 3 and calls == []
    assert M.upload_gate("/d", "o/r", "yes", scrub_cmd=["scrub", "/d"], run=run)["rc"] == 1 and all(c[0] != "hf" for c in calls)
    BAD[0] = False; r = M.upload_gate("/d", "o/r", "yes", scrub_cmd=["scrub", "/d"], run=run); assert r["rc"] == 0 and calls[-1][0] == "hf"

def test_local_entrypoint_exit_code():
    f = App.functions["run_stage_2gpu"]; f.remote_result = {"rc": 0}
    try: M.run_stage("T4_selfplay", "r"); raise AssertionError("no exit")
    except SystemExit as e: assert e.code == 0
    f.remote_result = {"rc": 137}
    try: M.run_stage("T4_selfplay", "r"); raise AssertionError
    except SystemExit as e: assert e.code == 137
    f.remote_result = None
    try: M.run_stage("nope"); raise AssertionError
    except SystemExit as e: assert "unknown stage" in str(e.code)

def test_qa_calib_stage_definition():
    import modal_app as M
    s = M.STAGES["T2_qa_calib"]; assert s["kind"] == "eval" and s["phases"] == "qa" and s["of"] == "T2_sft" and s["optional"]
    cmd, env = M.stage_command("T2_qa_calib", vol="/mnt/crater")
    assert "qa_calibration_stage.sh" in cmd and "--k 15 --n 10" in cmd and "/mnt/crater/W/stages/T2_sft/FINAL_PATH" in cmd and "--out /mnt/crater/W/stages/T2_qa_calib/results/qa" in cmd and "--no-setup" in cmd
    assert M.missing_parents.__name__ and M.verify_outputs.__name__


def test_gate_and_eval_stage_commands_and_outputs_verified():   #
    c, env = M.stage_command("T2_gate", "/v"); assert "rented_eval.sh --no-setup" in c and "--light 40 --two-stage check_format serve games gate stop-server" in c and "T2_sft/FINAL_PATH" in c
    assert env["VLLM_CMD"] == "vllm-serve" and env["CLIENT_PY"] == "python3" and env["CRATER_DIR"] == M.CRATER and env["EVAL_OUT"] == "/v/W/stages/T2_gate/results" and env["FRESH_ON_GATE_FAIL"] == "1" and env["KILL_SERVER_ON_EXIT"] == "1"
    c, env = M.stage_command("T4_eval_s1", "/v"); assert "--seed 20261217" in c and "game_score_bot transfer" in c and "game_score_prev" in c and "T2_sft/FINAL_PATH" in c and f"--private-items {M.PRIV}" in c and "&&" in c
    c, _ = M.stage_command("T2_eval_s1", "/v"); assert "--prev-weights /v/base" in c, "T2 vs the base"
    c, _ = M.stage_command("T4_eval_s2", "/v"); assert "--seed 20261218" in c and "game_score" not in c and "transfer" in c
    c, _ = M.stage_command("T4_game_score_teacher", "/v"); assert "--yes-api --max-usd 5" in c and M.STAGES["T4_game_score_teacher"]["manual"] is True
    assert M.STAGES["T4_eval_s1"]["prev"] == "T2_sft" and "T6_eval_s1" not in M.STAGES and "T8_eval_s1" not in M.STAGES, " no T6/T8 evaluation stages"
    v = tmpvol(); assert M.verify_outputs("T2_gate", v)[0] is False
    d = f"{M.stage_dir('T2_gate', v)}/results/crater15_eval_runs/T2g-light"; os.makedirs(d); json.dump({"verdict": "FAIL"}, open(d + "/gate_verdict.json", "w")); assert M.verify_outputs("T2_gate", v)[0] is False
    json.dump({"verdict": "PASS"}, open(d + "/gate_verdict.json", "w")); assert M.verify_outputs("T2_gate", v)[0] is True
    assert M.missing_parents("T4_eval_s1", v) == ["T4_selfplay", "T2_sft"]
    r = M.execute_stage("T4_eval_s1", "r", Volume(), vol=v, halo_dir=HALO_PRIVATE, popen=fake_popen(0, None, []), install_signals=False); assert r["rc"] == 4 and "not DONE" in r["error"]
    ig = lambda r: M.crater_ignore(os.path.join(M.LOCAL_CRATER, r))
    assert not ig("probe/transfer_final/run_base_eval.py") and not ig("probe/graders.py") and not ig("probe/transfer_v3/scorer.py") and not ig("probe/transfer_final/manifest_1275.json")
    assert ig("probe/transfer_final/items_A.jsonl") and ig("probe/transfer_final/items_C.jsonl") and ig("probe/transfer_final/cache/x.json") and ig("probe/transfer_v3/items.jsonl") and ig("probe/probe_v2.json")
    assert M.wait_parents("T4_eval_s1", lambda s: [] if len(calls) > 1 else (calls.append(1) or ["x"]), 100, sleep=lambda x: None) == [] if (calls := []) is not None else False

def test_upload_copyoff_and_provenance_hooks_never_raise():
    vol = Volume(); v = tmpvol(); sd = M.stage_dir("T2_sft", v); os.makedirs(sd); got = []
    def run(argv, **k): got.append(argv); return type("R", (), {"returncode": 0, "stdout": "{}", "stderr": ""})()
    assert M.execute_upload("T2_sft", "own", "no", vol, vol=v, run=run)["rc"] == 4, "upload needs a DONE stage"
    json.dump({"cmd_hash": M.cmd_hash("T2_sft", v), "final": None}, open(M.done_file("T2_sft", v), "w")); r = M.execute_upload("T2_sft", "own", "no", vol, vol=v, run=run)
    assert r["rc"] == 0 and r["warning"] is None and "hf_upload.py" in " ".join(got[-1]) and "--prune" in got[-1] and "--public" not in got[-1]
    run_bad = lambda argv, **k: type("R", (), {"returncode": 1, "stdout": "", "stderr": "x"})(); assert "only on the Volume" in M.execute_upload("T2_sft", "", "no", vol, vol=v, run=run_bad)["warning"]
    assert M.execute_copy_off("T2_sft", "yes", vol, vol=v, run=run)["rc"] == 0 and "--private" in got[-1]
    M.prov_event("T2_sft", v, "attempt", "x=1", run=run); assert got[-1][-2:] == ["attempt", "x=1"] or "provenance.py" in " ".join(got[-1])
    def boom(*a, **k): raise OSError("no")
    M.prov_event("T2_sft", v, "e", run=boom); assert M.audit_stage("T2_gate", v) is None and M.audit_stage("T2_sft", v, run=boom) is None
    seen = []; orig = (M.prov_event, M.audit_stage); M.prov_event = lambda st, vo, *kv, **k: seen.append(kv[0]); M.audit_stage = lambda st, vo, **k: seen.append("audit")
    try:
        v2 = tmpvol(); M.execute_stage("T4_selfplay", "r", Volume(), vol=v2, halo_dir=HALO_PRIVATE, popen=fake_popen(0, None, []), install_signals=False, poll=0.05)
    finally: M.prov_event, M.audit_stage = orig
    assert seen == ["attempt", "container_exit", "audit"], seen

if __name__ == "__main__":
    bad = 0
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            try: fn(); print("ok  ", n)
            except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
    print("FAILED" if bad else "all passed"); sys.exit(1 if bad else 0)
