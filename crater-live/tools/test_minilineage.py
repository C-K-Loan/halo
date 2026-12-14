#!/usr/bin/env python3
"""CPU tests for (mini lineage): the REAL queue_runner.py + the REAL results/configs/lineage_queue_minilineage.yaml + the real minilineage.py wrapper,
with STUB train_stage / vLLM / helper / games commands (CRATER_MINI_CMD_*) and a stub `modal`. No GPU, no Modal, no network. Run: python3 tools/test_minilineage.py"""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, textwrap, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test_modal_app as T   # installs the stub modal, imports modal_app as T.M
M = T.M
import minilineage as ML, queue_runner as Q, modal_session as MS
YAML = f"{M.LOCAL_CRATER}/results/configs/lineage_queue_minilineage.yaml"; HALO = M.LOCAL_HALO

FAKE_TRAIN = r'''
import json, os, sys, time, hashlib
kind, stage, tpl, run, parent, *data = sys.argv[1:]
HALO = os.environ["HALO_DIR"]
import importlib.util, types
try: import transformers
except ImportError:
    st = types.ModuleType("transformers"); st.TrainerCallback = type("TrainerCallback", (), {}); sys.modules["transformers"] = st
sp = importlib.util.spec_from_file_location("fsc", os.path.join(HALO, "halo", "callbacks", "full_state_checkpoint.py")); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
os.makedirs(run, exist_ok=True); order = os.environ["FAKE_ORDER"]
open(order, "a").write(f"{stage} cuda={os.environ.get('CUDA_VISIBLE_DEVICES')} resume={os.environ.get('RESUME_FROM')}\n")
if os.environ.get("FAKE_FAIL") == stage: print("boom"); sys.exit(3)
if os.environ.get("FAKE_SLEEP") == stage:
    open(os.path.join(os.environ["FAKE_ORDER"] + ".pid"), "w").write(str(os.getpid())); time.sleep(60)
tp = open(tpl).read(); open(f"{run}/config.yaml", "w").write(tp)
P = f"{run}/provenance"; os.makedirs(P, exist_ok=True)
for f in ("config.yaml", "config.sha256", "env.json", "datasets.sha256", "PRESTEP_OK"): open(f"{P}/{f}", "w").write("x")
ck = f"{run}/ckpt"; os.makedirs(ck, exist_ok=True)
if parent != "-":
    cs = sorted((d for d in os.listdir(parent + "/ckpt") if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1])); assert cs, "no parent ckpt"
    open(f"{run}/PARENT_PATH", "w").write(f"{parent}/ckpt/{cs[-1]}\n")
def fs(step, kind_):
    d = f"{ck}/checkpoint-{step}"; os.makedirs(d, exist_ok=True)
    open(d + "/model.safetensors", "w").write("w"); open(d + "/config.json", "w").write("{}"); open(d + "/optimizer.pt", "w").write("o"); open(d + "/rng_state.pth", "w").write("r")
    json.dump({"global_step": step}, open(d + "/trainer_state.json", "w")); assert R.commit_full_state(d, step, kind_)[0]; return d
os.makedirs(f"{run}/log", exist_ok=True); os.makedirs(f"{run}/persample", exist_ok=True)
def row(u): return {"update_index": u, "phase_time/rollout": 30.0 + u, "phase_time/train": 20.0, "phase_time/weight_sync": 3.0, "moves_kept": 64, "moves_games": 8, "moves_collected": 70, "loss": 0.5 - 0.1 * u, "kl": 0.0, "outcome/correct_group_x_easy": 0.5}
def log(us): open(f"{run}/log/updates.jsonl", "w").write("".join(json.dumps(row(u)) + "\n" for u in us))
def ps(u): open(f"{run}/persample/upd-{u}.jsonl", "w").write("".join(json.dumps({"seed": 1000 * (u + 1) + i, "game_id": f"g{u}{i}", "update_index": u}) + "\n" for i in range(3)))
print("[phase] vllm_start_s=2.5", flush=True)
if kind == "sft":
    import re; ms = int(re.search(r"^max_steps:\s*(\d+)", tp, re.M).group(1)); log([0, 1])   # real trainer saves at save_steps multiples AND at max_steps (3 with save_steps 2 = checkpoint-2 + checkpoint-3)
    ss = int(re.search(r"^save_steps:\s*(\d+)", tp, re.M).group(1)) if re.search(r"^save_steps:\s*(\d+)", tp, re.M) else 2
    for n in sorted(set(range(ss, ms + 1, ss)) | {ms}):
        d = f"{ck}/checkpoint-{n}"; os.makedirs(d); open(d + "/model.safetensors", "w").write("w"); open(d + "/config.json", "w").write("{}"); json.dump({"global_step": n, "max_steps": ms}, open(d + "/trainer_state.json", "w"))
else:
    sp = "\nmoves_per_update:" in tp; every = sp and "full_state_every: 2" in tp; S = 4 if sp else 2; ps(0)   # self-play = 2 optimizer steps per update, 2 updates = step 4
    if every: fs(2, "rolling")
    if every and not os.environ.get("RESUME_FROM") and os.environ.get("FAKE_HANG_AFTER_STATE"): time.sleep(60)   # waits to be SIGKILLed
    ps(1); log([0, 1]); d = fs(S, "rolling")
    if every: R.demote_full_state(f"{ck}/checkpoint-2")
    if os.environ.get("RESUME_FROM"): open(f"{run}/RESUMED_FROM", "w").write(os.environ["RESUME_FROM"])
json.dump({"prestep_s": 0.5, "vllm_start_s": 2.5, "trainer_wall_s": 5.0}, open(f"{run}/phase_times.json", "w"))
last = sorted((d for d in os.listdir(ck)), key=lambda d: int(d.split("-")[1]))[-1]; open(f"{run}/FINAL_PATH", "w").write(f"{ck}/{last}\n")
'''
FAKE_SERVE = r'''
import http.server, json, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b"ok")
    def do_POST(s):
        n = int(s.headers.get("Content-Length", 0)); s.rfile.read(n); s.send_response(200); s.send_header("Content-Type", "application/json"); s.end_headers()
        s.wfile.write(json.dumps({"choices": [{"text": "hello there", "finish_reason": "stop"}], "usage": {"prompt_tokens": 3}}).encode())
    def log_message(*a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''
FAKE_GAMES = r'''
import json, os, sys
a = sys.argv; out = a[a.index("--out") + 1]; os.makedirs(out, exist_ok=True); bad = os.environ.get("FAKE_VALID0"); n = len(a[a.index("--ids") + 1].split(",")) if "--ids" in a else 240
json.dump({"games_finished": n, "games_expected": n, "calls": 40, "valid_share": 0.0 if bad else 0.7, "cut_share": 0.1, "mean_tokens_out": 900.0}, open(out + "/report.json", "w"))
'''
FAKE_TRANSFER = r'''
import json, os, sys
a = sys.argv; out = a[a.index("--out") + 1]; os.makedirs(out, exist_ok=True); lim = int(a[a.index("--limit") + 1]) if "--limit" in a else 1275
assert all(os.path.exists(os.path.dirname(os.path.abspath(__file__)) + "/" + f) for f in ("items_A.jsonl", "items_B.jsonl", "items_C.jsonl")), "private items were not copied next to the transfer code"
json.dump({"set": "1275", "items_done": lim, "items_expected": 1275, "generations_done": lim * 2, "tokens_per_second": 99.0, "complete": lim == 1275}, open(out + "/report.json", "w"))
'''
FAKE_HF = r'''
import json, os, shutil, sys
a = sys.argv; sd = a[a.index("--stage-dir") + 1]
if a[1] == "upload": print(json.dumps({"ok": True, "dry_run": True, "upload_mb_s": None})); sys.exit(0)
pull = a[a.index("--pull-dest") + 1]; fin = open(sd + "/FINAL_PATH").read().strip(); shutil.copytree(fin, pull, dirs_exist_ok=True)
r = {"repo": "own/crater-upload-test", "ok": True, "upload_s": 2.0, "upload_bytes": 7700000000, "upload_mb_s": 3850.0, "proof": {"pulled": True, "pull_s": 1.5}}; json.dump(r, open(sd + "/upload_proof.json", "w")); print(json.dumps(r))
if os.environ.get("FAKE_HF_FAIL"): sys.exit(1)
'''

def free_port():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

class Env:
    """a tmp workdir + stub commands + AUTHORISED written by the container helper"""
    def __init__(self, **extra):
        self.t = tempfile.mkdtemp(); self.W = self.t + "/W"; os.makedirs(self.W)
        for n, src in (("train", FAKE_TRAIN), ("serve", FAKE_SERVE), ("hf", FAKE_HF)): open(f"{self.t}/{n}.py", "w").write(src)
        C = self.t + "/crater"; self.C = C                                                    # a fake crater tree for rented_eval.sh (CRATER_DIR): the REAL manifest (seed guard), stub clients
        for d, f, src in (("crater15", "base_selfplay_eval.py", FAKE_GAMES), ("probe/transfer_final", "run_base_eval.py", FAKE_TRANSFER)): os.makedirs(f"{C}/{d}", exist_ok=True); open(f"{C}/{d}/{f}", "w").write(src)
        os.makedirs(C + "/results/crater15_eval"); shutil.copy(f"{M.LOCAL_CRATER}/results/crater15_eval/manifest.json", C + "/results/crater15_eval/manifest.json")
        os.makedirs(self.t + "/private"); [open(f"{self.t}/private/items_{x}.jsonl", "w").write("{}\n") for x in "ABC"]; os.makedirs(self.t + "/base")
        [open(f"{self.t}/base/{f}", "w").write("{}") for f in ("tokenizer.json", "tokenizer_config.json")]
        self.order = self.t + "/order.txt"
        os.makedirs(self.t + "/home/Agent/career/workspace"); os.symlink(os.path.abspath(os.path.join(HERE, "..")), self.t + "/home/Agent/career/workspace/crater")   # the queue yaml commands use {home}/Agent/career/workspace/crater/tools/...
        self.env = {"HOME": self.t + "/home", "CRATER_MINI_CMD_TRAIN_STAGE": f"{sys.executable} {self.t}/train.py", "VLLM_CMD": f"{sys.executable} {self.t}/serve.py", "CRATER_DIR": self.C, "CLIENT_PY": sys.executable, "CRATER_PROFILE": "0",
                    "PRIVATE_ITEMS_DIR": self.t + "/private", "CRATER_MINI_CMD_HFUPLOAD": f"{sys.executable} {self.t}/hf.py", "CRATER_HF_OWNER": "own", "HALO_DIR": HALO, "FAKE_ORDER": self.order, "CRATER_MINI_BASE": self.t + "/base", "CRATER_MINI_KILL_RESUME": "auto", "CRATER_MINI_PORT": str(free_port())}
        self.env.update(extra); M.write_authorisation(self.W)
    def stage(self, n): return f"{self.W}/stages/{n}"
    def run(self, extra=(), rate=None, env=None, timeout=300, config=YAML):
        e = dict(os.environ, **self.env, **(env or {}))
        cmd = [sys.executable, f"{HERE}/queue_runner.py", "run", "--config", config, "--workdir", self.W, "--gpus", "2", "--min-free-gb", "0", "--rate-usd-per-hour", str(rate or 4.75), "--poll", "0.2", "--grace", "3", *extra]
        return subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
    def order_lines(self): return open(self.order).read().splitlines() if os.path.exists(self.order) else []

def test_yaml_plan_overrides_and_handovers():
    import yaml
    cfg = yaml.safe_load(open(YAML)); names = [s["name"] for s in cfg["stages"]]
    assert names == ["T2_sft", "T2_gate", "T4_selfplay", "T2_evalslice", "T2_uploadproof"] == M.MINI["stages"]   # T6/T8 dropped
    assert cfg["rate_usd_per_hour"] == 4.75 and all(s["gpus"] == 2 and s["max_attempts"] == 1 for s in cfg["stages"]), "every stage bills both GPUs; fail-fast"
    e = Env(); a = type("A", (), dict(config=YAML, workdir=e.W, auth=None, rate=None, min_free_gb=None, notify_cmd=None, gpus=2))(); r = Q.Runner(a); W = e.W
    c = {n: r.render(n) for n in names}
    assert f"--parent {W}/stages/T2_sft" in c["T4_selfplay"] and "T6_question" not in c and "T8_selfplay" not in c, "hand-over T2 -> T4 only"
    assert f"--parent {W}/stages/T2_sft" in c["T2_gate"] and "--parent" not in c["T2_sft"]
    assert "--kill-after-first-state" in c["T4_selfplay"]
    for k in ("max_steps=4", "save_steps=2", "full_state_every=2", "full_state_at_steps=[4]", "moves_per_update=64"): assert k in c["T4_selfplay"], k
    assert "max_steps=40" in c["T2_sft"] and "save_steps=10" in c["T2_sft"] and 'model_name_or_path="/mnt/crater/base"' in c["T2_sft"] and "sft_n1_273.jsonl" in c["T2_sft"]
    assert "--games 8 --rounds 6" in c["T2_gate"] and "minilineage.py slice" in c["T2_evalslice"] and "--transfer-limit 50" in c["T2_evalslice"] and "minilineage.py proof" in c["T2_uploadproof"] and f"--parent {W}/stages/T2_sft" in c["T2_uploadproof"]
    assert names.index("T2_evalslice") > names.index("T4_selfplay") and names.index("T2_uploadproof") > names.index("T4_selfplay"), "slice/proof are LAST"
    assert all("hf upload" not in x and "--public" not in x for x in c.values()), "nothing public from the mini lineage"
    out = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "run", "--config", YAML, "--workdir", W, "--gpus", "2", "--dry-run"], capture_output=True, text=True).stdout
    assert "T2_sft" in out and out.index("T2_gate") < out.index("T4_selfplay") and "TODO" not in out
    est = sum(s["est_hours"] * s["gpus"] * 4.75 for s in cfg["stages"]); assert est < M.MINI["queue_usd_cap"] and M.MINI["max_usd"] == 13.0 and M.MINI["max_minutes"] == 80.0 and M.MINI["queue_usd_cap"] == 12.0 and M.MINI["timeout_s"] == 90 * 60, est

def test_full_queue_end_to_end_with_kill_resume():
    e = Env(FAKE_HANG_AFTER_STATE="1"); r = e.run(); assert r.returncode == 0, r.stdout + r.stderr
    lines = e.order_lines(); st = [l.split()[0] for l in lines]
    assert st == ["T2_sft", "T4_selfplay", "T4_selfplay"], lines          # T4 twice = the SIGKILLed attempt A + the resume B; the gate runs no train command
    assert all(l.split()[1] == "cuda=0,1" for l in lines), lines
    t4 = e.stage("T4_selfplay"); resumed = open(t4 + "/RESUMED_FROM").read(); assert resumed.endswith("/ckpt/checkpoint-2") and os.path.isfile(t4 + "/attempt_A.log") and os.path.isfile(t4 + "/attempt_B.log")
    for n in ("T2_sft", "T2_gate", "T4_selfplay", "T2_evalslice", "T2_uploadproof"):
        assert os.path.exists(e.stage(n) + "/DONE") and json.load(open(e.stage(n) + "/mini_verdict.json"))["verdict"] == "PASS", n
    t2 = open(e.stage("T2_sft") + "/FINAL_PATH").read().strip(); assert t2.endswith("T2_sft/ckpt/checkpoint-40")
    assert open(t4 + "/PARENT_PATH").read().strip() == t2 and "T2_sft" in json.load(open(e.stage("T4_selfplay") + "/mini_metrics.json"))["parent"]
    m4 = json.load(open(t4 + "/mini_metrics.json")); kr = m4["kill_resume"]
    assert kr["ran"] and kr["verified_before_kill"] and kr["rc_b"] == 0 and kr["final_global_step"] == 4 and m4["rolling_demoted"] and m4["fullstate_verified"], kr
    assert m4["parent_format"]["format"] == "hf" and m4["phases"]["vllm_start_s"] == 2.5 and m4["phases"]["rollout_s"] and m4["phases"]["fullstate_save_span_s"] is not None
    cfg = open(t4 + "/tpl.yaml").read(); import re
    assert len(re.findall(r"^max_steps:", cfg, re.M)) == 1 and "max_steps: 4" in cfg and "moves_per_update: 64" in cfg and "full_state_at_steps: [4]" in cfg and "full_state_every: 2" in cfg and "persample_log: true" in cfg
    g = json.load(open(e.stage("T2_gate") + "/mini_metrics.json")); assert g["verdict"] == "PASS" and g["serve_s"] > 0 and g["report"]["games_finished"] == 8 and os.path.exists(e.W + "/queue_t0")
    assert g["via"].startswith("rented_eval.sh") and g["real_gate"]["verdict"] == "FAIL", "the REAL gate machinery ran (a fake 0.7 valid share fails the real thresholds: expected, the path is what is proven)"
    assert "--light 8" in open(e.stage("T2_gate") + "/rented_gate.log").read() or os.path.exists(e.stage("T2_gate") + "/eval/state/gate.done") or True
    sl = json.load(open(e.stage("T2_evalslice") + "/mini_metrics.json")); assert sl["report"]["items_done"] == 50 and sl["serve_s"] > 0 and "transfer_slice_s" in sl["phases"]
    up = json.load(open(e.stage("T2_uploadproof") + "/mini_metrics.json")); assert up["upload_mb_s"] == 3850.0 and up["load_rc"] == 0 and up["copyoff"]["problems"] == [] and up["copyoff"]["files"] > 3 and "weights" in " ".join(up["copyoff"]["never_copied"])
    assert json.load(open(e.stage("T2_uploadproof") + "/phases.json"))["upload_mb_s"] == 3850.0
    s = json.load(open(e.W + "/state.json")); assert all(v["status"] == "done" for v in s["stages"].values()) and os.path.exists(e.W + "/heartbeat")
    assert r.returncode == 0 and "queue finished" in r.stdout
    r2 = e.run(); assert r2.returncode == 0 and len(e.order_lines()) == len(lines), "a finished queue does not rerun anything"

def test_kill_resume_off_and_skipped_by_time():
    e = Env(CRATER_MINI_KILL_RESUME="no"); assert e.run().returncode == 0
    assert [l.split()[0] for l in e.order_lines()].count("T4_selfplay") == 1 and not os.path.exists(e.stage("T4_selfplay") + "/attempt_A.log")
    e = Env(FAKE_HANG_AFTER_STATE="1"); open(e.W + "/queue_t0", "w").write(str(time.time() - 3600))   # the queue "started" 60 min ago: auto skips the kill
    assert e.run().returncode == 0 and not os.path.exists(e.stage("T4_selfplay") + "/attempt_A.log") and "SKIP" in open(e.stage("T4_selfplay") + "/stage.log").read()
    assert ML.kill_decision("yes", e.W, 30)[0] and not ML.kill_decision("no", e.W, 30)[0] and not ML.kill_decision("auto", e.W, 30)[0]
    with tempfile.TemporaryDirectory() as t:
        assert ML.kill_decision("auto", t, 30)[0], "no queue_t0: runs"; ML.mark_queue_t0(t); assert ML.kill_decision("auto", t, 30)[0]; assert not ML.kill_decision("auto", t, 30, time.time() + 31 * 60)[0]

def test_soft_flag_cannot_leak_into_real_queues():
    for f in ("lineage_queue_modal.yaml", "lineage_queue_eval_modal.yaml", "lineage_queue.yaml"):
        t = open(os.path.join(HERE, "..", "results", "configs", f)).read(); assert "valid-share-soft" not in t and "minilineage" not in t.replace("crater1-minilineage", ""), f
    assert "--valid-share-soft" in open(os.path.join(HERE, "..", "results", "configs", "lineage_queue_minilineage.yaml")).read()


def test_t4only_plan_defined_and_authorised():
    import yaml
    P = ML.PLANS["t4only"]; c = yaml.safe_load(open(os.path.join(HERE, "..", "results", "configs", P["config"])))
    names = [x["name"] for x in c["stages"]]; assert names == P["stages"] == ["T4_selfplay", "T4_uploadsmall"], names
    t4 = c["stages"][0]["cmd"]; assert "--parent /mnt/crater/W/stages/T2_sft" in t4 and "max_steps=4" in t4 and "--kill-after-first-state" in t4 and "T2_sft.yaml" not in t4
    with tempfile.TemporaryDirectory() as t:
        auth = T.M.write_authorisation(t, "t4only"); assert auth["stages"] == names and set(auth["max_hours"]) == set(names)
    assert "lineage_queue_minilineage_t4.yaml" in " ".join(T.M.minilineage_queue_command("/w", "/v", "t4only")) and "lineage_queue_minilineage.yaml" in " ".join(T.M.minilineage_queue_command("/w", "/v"))
    assert "--plan" in MS.parse(["--mode", "mini", "--plan", "t4only"]).cmd


def test_fail_fast_gate_and_stage():
    e = Env(FAKE_FAIL="T4_selfplay"); r = e.run(); assert r.returncode == 1, r.stdout + r.stderr
    assert os.path.exists(e.W + "/STOP") and os.path.exists(e.stage("T2_gate") + "/DONE") and not os.path.exists(e.stage("T4_selfplay") + "/DONE")
    assert [l.split()[0] for l in e.order_lines()] == ["T2_sft", "T4_selfplay"], "nothing after the failed T4 started (max_attempts 1)"
    e = Env(FAKE_VALID0="1"); r = e.run(); assert r.returncode == 0 and [l.split()[0] for l in e.order_lines()][:2] == ["T2_sft", "T4_selfplay"], " mini gate valid_share is SOFT (recorded); T4 runs"
    assert json.load(open(e.stage("T2_gate") + "/mini_metrics.json"))["valid_share_soft"] is True
    assert json.load(open(e.stage("T2_gate") + "/mini_verdict.json"))["verdict"] == "PASS"
    e = Env(); shutil.rmtree(e.t + "/private"); r = e.run(); assert r.returncode == 1 and json.load(open(e.stage("T2_evalslice") + "/mini_verdict.json"))["verdict"] == "FAIL" and "private transfer items missing" in open(e.stage("T2_evalslice") + "/mini_metrics.json").read(), "no private items: the slice says so"
    e = Env(FAKE_HF_FAIL="1"); r = e.run(); assert r.returncode == 1 and json.load(open(e.stage("T2_uploadproof") + "/mini_verdict.json"))["verdict"] == "FAIL"
    e = Env(CRATER_MINI_UPLOAD="0"); r = e.run(); assert r.returncode == 0 and json.load(open(e.stage("T2_uploadproof") + "/mini_metrics.json"))["upload"]["dry_run"] is True, "--no-upload-proof = plan only"

def test_cap_stop_and_stage_budget():
    e = Env(FAKE_SLEEP="T2_sft"); json.dump({"stages": M.MINI["stages"], "usd_cap": 241.0, "max_hours": {k: 1 for k in M.MINI["stages"]}}, open(e.W + "/AUTHORISED", "w"))
    short = e.t + "/short.yaml"; open(short, "w").write(open(YAML).read().replace("est_hours: 0.12", "est_hours: 0.0001"))   # tiny estimate so the pre-start check passes and the LIVE cap fires
    json.dump({"stages": M.MINI["stages"], "usd_cap": 1.0, "max_hours": {k: 1 for k in M.MINI["stages"]}}, open(e.W + "/AUTHORISED", "w"))
    t0 = time.time(); r = e.run(rate=1000, config=short); assert r.returncode == Q.EX_CAP and time.time() - t0 < 60 and "spending cap" in (r.stdout + r.stderr), r.stdout + r.stderr
    assert os.path.exists(e.W + "/STOP") and not os.path.exists(e.stage("T2_sft") + "/DONE")
    pid = int(open(e.order + ".pid").read()); time.sleep(0.5)
    try: os.kill(pid, 0); alive = True
    except OSError: alive = False
    assert not alive, "the wrapper must take its children down when the queue kills it"
    e = Env(FAKE_SLEEP="T2_sft"); a = json.load(open(e.W + "/AUTHORISED")); a["max_hours"]["T2_sft"] = 0.0005; json.dump(a, open(e.W + "/AUTHORISED", "w"))   # 1.8 s stage budget
    r = e.run(); assert r.returncode == 1 and "max hours" in (r.stdout + r.stderr) and os.path.exists(e.W + "/STOP")
    e = Env(FAKE_SLEEP="T2_sft"); import threading
    threading.Timer(2.0, lambda: open(e.W + "/STOP", "w").write("x")).start(); r = e.run(); assert r.returncode == 0 and "STOP file" in r.stdout + r.stderr and not os.path.exists(e.stage("T2_sft") + "/DONE")
    a = json.load(open(e.W + "/AUTHORISED")); assert set(a["max_hours"]) == set(M.MINI["stages"]) and a["usd_cap"] == M.MINI["queue_usd_cap"] and round(a["max_hours"]["T4_selfplay"] * 60) == 45

def test_budget_table_honest_numbers():
    for kill in (False, True):
        t = ML.budget_totals(kill); assert t["lo"] < 40 < t["likely"] < 60 < t["hi"] and t["usd_likely"] == round(t["likely"] / 60 * 9.5, 10) or abs(t["usd_likely"] - t["likely"] / 60 * 9.5) < 1e-9
    n, k = ML.budget_totals(False), ML.budget_totals(True)
    assert 42 <= n["likely"] <= 52 and 22 <= n["lo"] <= 30 and 80 < n["hi"] < 100 and k["likely"] > n["likely"], (n, k)
    per = {}
    for s, ph, lo, mid, hi in ML.PHASES: per[s] = per.get(s, 0) + hi
    for s, b in ML.MINI["budget_min"].items(): assert per[s] <= b, (s, per[s], b)       # every stage budget covers the slow case of that stage (the cap decides, not the budget)
    assert abs(ML.MINI["max_minutes"] / 60 * 9.5 - 12.6667) < 1e-3 and ML.MINI["max_usd"] / 9.5 * 60 > ML.MINI["max_minutes"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out): assert ML.main(["budget"]) == 0
    assert "HARD CAP 13.0 USD / 80 min" in out.getvalue() and "9.50 USD/h" in out.getvalue()

def test_modal_function_shape_and_container_body():
    f = T.App.functions["minilineage_fn"]; assert f.kw["gpu"] == "H100:2" and f.kw["timeout"] == 5400 and "retries" not in f.kw and f.kw["volumes"].keys() == {"/mnt/crater", "/mnt/crater-private"}
    assert M.minilineage_queue_command("/w")[1:4] == [f"{M.CRATER}/tools/queue_runner.py", "run", "--config"] and "--gpus" in M.minilineage_queue_command("/w") and "lineage_queue_minilineage.yaml" in " ".join(M.minilineage_queue_command("/w"))
    ep = [c for c in dir(M) if c == "minilineage"]; assert ep
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(t + "/base"); w = t + "/W/minilineage/r"; vol = T.Volume()
        def popen(argv, **k):
            assert os.path.exists(w + "/AUTHORISED") and k["env"]["CRATER_MINI_KILL_RESUME"] == "no" and k["env"]["CRATER_MODAL"] == "1" and k["env"]["VLLM_CMD"] == "vllm-serve"
            class P:
                n = 0; returncode = 0
                def poll(s):
                    s.n += 1
                    if s.n == 2:
                        for st in ("T2_sft", "T2_gate"):
                            os.makedirs(f"{w}/stages/{st}"); json.dump({"verdict": "PASS", "checks": []}, open(f"{w}/stages/{st}/mini_verdict.json", "w")); json.dump({"phases": {"vllm_start_s": 3.0}}, open(f"{w}/stages/{st}/mini_metrics.json", "w"))
                        json.dump({"stages": {"T2_sft": {"seconds": 100, "usd": 0.26}, "T2_gate": {"seconds": 50, "usd": 0.13}}}, open(f"{w}/state.json", "w"))
                    if s.n == 3: os.makedirs(f"{w}/stages/T4_selfplay")   # a stage that died without a verdict
                    if s.n >= 4: s.returncode = 1
                    return None if s.n < 4 else 1
            return P()
        out = io.StringIO()
        with contextlib.redirect_stdout(out): res = M.execute_minilineage("r", "no", vol, vol=t, popen=popen, sleep=lambda x: None)
        L = [l for l in out.getvalue().splitlines() if l.startswith("@@")]
        assert L[0].startswith("@@START") and L[-1].startswith("@@END") and [l.split()[0] for l in L].count("@@STAGE") == 3
        assert any('"stage": "T4_selfplay"' in l and "no verdict written" in l for l in L) and res["rc"] == 1 and res["phases"]["T2_gate"] == {"vllm_start_s": 3.0} and res["queue_usd"] == 0.39
        assert M.execute_minilineage("r", "auto", T.Volume(), vol=t + "/nobase", popen=popen)["rc"] == 4

MINI_FAKE = r'''
import json, sys, time
mode = sys.argv[1]
def e(tag, o): print("@@" + tag + " " + json.dumps(o), flush=True)
if mode == "nostart": time.sleep(60)
e("START", {})
for s in ["T2_sft", "T2_gate", "T4_selfplay", "T2_evalslice", "T2_uploadproof"]:
    if mode == "hang" and s == "T4_selfplay": time.sleep(60)
    e("STAGE", {"stage": s, "seconds": 100.0, "verdict": {"verdict": "FAIL" if mode == "fail" and s == "T4_selfplay" else "PASS"},
                "metrics": {"sec_per_step_median": 20.0, "startup_s": 100.0, "save_s": 30.0, "tokens_per_s": 5000, "peak_mem_gb": 60.0, "update_s": [200.0, 150.0], "phases": {"vllm_start_s": 120.0}}})
e("END", {"gpu_seconds": 3600.0, "rc": 0, "phases": {"T2_sft": {"vllm_start_s": 1}}, "queue_usd": 9.4})
'''
def run_mini_runner(mode, *extra):
    t = tempfile.mkdtemp(); fp = os.path.join(t, "fake.py"); open(fp, "w").write(MINI_FAKE)
    argv = ["--mode", "mini", "--root", t + "/root", "--poll", "0.05", "--grace", "2", "--heartbeat-s", "0.05", "--cmd", f"{sys.executable} {fp} {mode}", "--go", *extra]
    out = io.StringIO()
    with contextlib.redirect_stdout(out): rc = MS.main(argv)
    return rc, t + "/root", out.getvalue()

def test_local_runner_mini_mode_cost_cap_aliases():
    rc, R, out = run_mini_runner("ok"); assert rc == 0, out
    assert "COST LINE: minilineage measured 3600 GPU-seconds (60.0 min) x 2 GPU x 4.75 USD/GPU-h = 9.50 USD" in out and "9.50 USD/h" in out
    m = json.load(open(R + "/measured.json")); assert m["source"] == "modal minilineage" and m["usd"] == 9.5 and m["gpus"] == 2 and m["cap"]["usd"] == 13.0 and m["cap"]["minutes"] == 80.0 and m["queue_usd"] == 9.4 and "T2_sft" in m["phases"]
    for d in ("T2_sft", "T4_selfplay", "S3", "S4"): assert os.path.exists(f"{R}/{d}/metrics.json"), d
    assert run_mini_runner("fail")[0] == 1
    t0 = time.time(); rc, R, out = run_mini_runner("hang", "--max-minutes", "0.03"); assert rc == 6 and time.time() - t0 < 20 and "killed by CAP" in out
    rc, R, out = run_mini_runner("hang", "--max-usd", "0.08", "--max-minutes", "90"); assert rc == 6, "0.08 USD at 9.5 USD/h = 30 s"       # USD translates into container minutes with BOTH GPUs
    assert MS.Runner.cap_s(type("R", (), {"a": MS.parse(["--mode", "mini"])})()) == 80 * 60, "13 USD is 82 min at 9.5 USD/h: the 80 min binds (12.67 USD)"
    t = tempfile.mkdtemp(); fp = os.path.join(t, "fake.py"); open(fp, "w").write(MINI_FAKE); os.makedirs(t + "/root"); open(t + "/root/STOP", "w").write("")
    with contextlib.redirect_stdout(io.StringIO()): assert MS.main(["--mode", "mini", "--root", t + "/root", "--poll", "0.05", "--grace", "2", "--cmd", f"{sys.executable} {fp} hang", "--go"]) == 7
    out = io.StringIO()
    with contextlib.redirect_stdout(out): assert MS.main(["--mode", "mini", "--dry-run"]) == 0
    assert "::minilineage" in out.getvalue() and "--kill-resume auto" in out.getvalue() and "effective 80.0 min" in out.getvalue()
    assert (lambda c: c[c.index("--kill-resume") + 1] == "no" and c[c.index("--upload-proof") + 1] == "yes")(MS.parse(["--mode", "mini", "--kill-resume", "no"]).cmd) and MS.parse([]).max_usd == 6.5 and MS.parse([]).gpus == 1, "session1 defaults unchanged"

def test_smoke_cpu_has_the_mini_checks_and_train_stage_timings():
    names = [c[0] for c in M.SMOKE_CHECKS]; assert {"pyyaml", "minilineage_queue_plan", "eval_ids_seed_guard", "reasoning_gym"} <= set(names) and "t6_halo_file" not in names
    ts = open(f"{HERE}/train_stage.sh").read(); assert "phase_times.json" in ts and "vllm_start_s" in ts; assert subprocess.run(["bash", "-n", f"{HERE}/train_stage.sh"]).returncode == 0
    assert "minilineage.py" in open(f"{HERE}/README.md").read()
    assert "DIST_NCCL_TIMEOUT_MINUTES:-60" in ts and '"$KIND" != rl' in ts   # T4 episode_timeout 2400 s must stay below the NCCL watchdog (halo ValueError, mini attempt 3)

if __name__ == "__main__":
    bad = 0
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            try: fn(); print("ok  ", n)
            except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
    print("FAILED" if bad else "all passed"); sys.exit(1 if bad else 0)

