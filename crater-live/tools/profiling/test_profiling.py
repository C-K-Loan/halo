#!/usr/bin/env python3
"""CPU tests of tools/profiling with fake logs, a fake vLLM /metrics http.server and a fake nvidia-smi on PATH. Runs under pytest or `python3 test_profiling.py`."""
import csv, json, os, signal, stat, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import importlib.util
def load(name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
UR, SM, ST, SU = load("update_rows"), load("sampler"), load("stage_record"), load("summarize")

METRICS = """# HELP vllm:num_requests_running x
vllm:num_requests_running{model_name="crater"} 3.0
vllm:num_requests_waiting{model_name="crater"} 5.0
vllm:gpu_cache_usage_perc{model_name="crater"} 0.42
vllm:time_to_first_token_seconds_sum{model_name="crater"} 12.5
vllm:time_to_first_token_seconds_count{model_name="crater"} 50.0
vllm:generation_tokens_total{model_name="crater"} 1000.0
vllm:prompt_tokens_total{model_name="crater"} 4000.0
"""
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        b = METRICS.encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass

def fake_smi(d):
    p = os.path.join(d, "nvidia-smi"); open(p, "w").write("#!/bin/sh\necho '0, 87, 55, 30000, 81559, 410.5, 61'\necho '1, 12, 3, 5000, 81559, 90.0, 40'\n"); os.chmod(p, 0o755); return d

def make_run(d, n=4, with_phases=True):
    os.makedirs(f"{d}/ckpt/persample"); t0 = time.time() - 100
    with open(f"{d}/ckpt/updates.jsonl", "w") as fh:
        for u in range(1, n + 1):
            m = {"step_time_seconds": 10.0 + u, "async/total_rollouts": 8.0 * u, "moves_kept": 40, "moves_collected": 44, "step_tokens_per_second": 900.0, "peak_allocated_gb": 20.5, "profile/opp_call_s": 3.0}
            if with_phases: m.update({"phase_time/rollout_s": 6.0, "phase_time/sync_s": 1.0, "phase_time/optimizer_s": 0.5, "phase_time/micro_step_s": 2.0, "phase_time/unaccounted_s": 0.5})
            fh.write(json.dumps({"update": u, "stage": "rl", "metrics": m}) + "\n")
            sp = f"{d}/ckpt/persample/upd-{u:06d}.jsonl"
            with open(sp, "w") as g:
                for e in range(8): g.write(json.dumps({"episode": e, "reply_tokens": 100, "invalid": e == 0}) + "\n")
            os.utime(sp, (t0 + 12 * u,) * 2)
    ck = f"{d}/ckpt/checkpoint-2"; os.makedirs(ck)
    for name, dt in (("model.safetensors", 12 * 2 + 3), ("optimizer.pt", 12 * 2 + 8)):
        open(f"{ck}/{name}", "w").write("x"); os.utime(f"{ck}/{name}", (t0 + dt,) * 2)
    json.dump({"prestep_s": 5.0, "vllm_start_s": 60.0, "trainer_wall_s": 200.0}, open(f"{d}/phase_times.json", "w"))
    open(f"{d}/vllm.log", "w").write("INFO Model loading took 6.02 GiB and 14.5 seconds\n")
    open(f"{d}/train.log", "w").write("Loading checkpoint shards: 100%|##| 2/2 [00:07<00:00,  3.5s/it]\n")

def test_update_rows():
    with tempfile.TemporaryDirectory() as d:
        make_run(d); rows, src = UR.build_rows(d)
        assert len(rows) == 4 and src == "ckpt/updates.jsonl"
        r = rows[1]; assert r["wall_s"] == 12.0 and r["generation_s"] == 6.0 and r["weight_sync_s"] == 1.0 and r["optimizer_s"] == 0.5
        assert r["reply_tokens"] == 800 and r["episodes"] == 8 and r["moves_or_answers"] == 40 and r["gen_tokens_per_s"] == round(800 / 6.0, 1) and r["moves_per_s"] == round(40 / 6.0, 3)
        assert abs(r["save_s_est"] - 3.0) < 0.2 and abs(r["fullstate_save_s_est"] - 5.0) < 0.2, r
        assert rows[0]["save_s_est"] is None and r["opponent_call_s_per_episode"] == 3.0 and r["reward_ms_per_episode"] is None
        out = os.path.join(d, "profile", "updates.jsonl"); UR.write_rows(rows, out); assert len(open(out).read().splitlines()) == 4
def test_steps_merge_into_updates():   # Halo rows are OPTIMIZER steps; 2 per self-play update
    with tempfile.TemporaryDirectory() as d:
        make_run(d); rows, _ = UR.build_rows(d); m = UR.merge_steps(rows, 2)
        assert len(m) == 2 and [r["update"] for r in m] == [1, 2] and m[0]["steps_per_update"] == 2
        assert abs(m[0]["wall_s"] - (rows[0]["wall_s"] + rows[1]["wall_s"])) < 1e-6 and m[1]["episodes"] == next(v for v in (rows[2]["episodes"], rows[3]["episodes"]) if v is not None)
        assert UR.merge_steps(rows, 1) is rows
        open(f"{d}/config.yaml", "w").write("steps_per_generation: 16\nnum_iterations: 2\ngradient_accumulation_steps: 16\nmax_steps: 200\n"); assert UR.detect_steps_per_update(d) == 2
        open(f"{d}/config.yaml", "w").write("steps_per_generation: 16\nnum_iterations: 1\ngradient_accumulation_steps: 16\n"); assert UR.detect_steps_per_update(d) == 1

def test_update_rows_fallback_log_and_no_phases():
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/train.log", "w").write("noise\n{'loss': 0.1, 'step_time_seconds': 9.5, 'async/total_rollouts': 16.0}\n{'step_time_seconds': 8.5}\n")
        rows, src = UR.build_rows(d); assert src == "stdout log dict lines" and len(rows) == 2 and rows[0]["phase_s"] is None and rows[0]["generation_s"] is None and rows[0]["wall_s"] == 9.5
def test_sampler_with_fakes_and_sigterm():
    srv = HTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]; threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as bindir:
        fake_smi(bindir); run = os.path.join(d, "run"); os.makedirs(run)
        env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"]); env.pop("CRATER_PROFILE", None)
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "sampler.py"), run, "--interval", "0.5", "--vllm-port", str(port)], env=env)
        time.sleep(2.2); p.send_signal(signal.SIGTERM); assert p.wait(timeout=10) == 0
        rows = list(csv.DictReader(open(f"{run}/profile/sampler.csv"))); assert len(rows) >= 3, rows
        x = rows[1]; assert x["gpu0_util"] == "87.0" and x["gpu0_mem_util"] == "55.0" and x["gpu1_mem_used_mib"] == "5000.0" and x["vllm_waiting"] == "5.0" and x["vllm_cache_pct"] == "0.42" and x["vllm_prompt_tokens_total"] == "4000.0" and float(x["ram_total_mb"]) > 0 and float(x["disk_total_gb"]) > 0
        hb = json.load(open(f"{run}/profile/sampler.heartbeat")); assert hb["rows"] == len(rows)
        # summarize ingests it
        make_run(run); UR.write_rows(UR.build_rows(run)[0], f"{run}/profile/updates.jsonl"); ST.write(run, ST.build(run, time.time() - 400, 2, 4.75, label="T4_selfplay"))
        b = SU.summarize_run(run); assert b["stage"] == "T4_selfplay" and b["gpu"]["0"]["util_mean"] == 87.0 and b["gpu"]["0"]["mem_peak_mib"] == 30000.0 and b["vllm"]["waiting_max"] == 5.0
        assert b["updates"] == 4 and abs(sum(b["shares"].values()) - 1.0) < 0.02, b["shares"]
        assert "COST LINE" in b["cost"]["cost_line"] and b["stage_record"]["vllm_model_load_s"] == 14.5 and b["stage_record"]["vllm_start_s"] == 60.0
        txt = SU.table([b]); assert "generation" in txt and "gpu0 util 87.0%" in txt
        assert SU.main([run]) == 0 and "T4_selfplay" in json.load(open(f"{run}/profile/bottleneck.json"))["stages"]
    srv.shutdown()
def test_sampler_no_nvidia_smi_no_vllm_and_disable():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as empty:
        bash = "/usr/bin/env"; env = dict(os.environ, PATH=empty + os.pathsep + os.path.dirname(sys.executable)); env.pop("CRATER_PROFILE", None)
        r = subprocess.run([sys.executable, os.path.join(HERE, "sampler.py"), d, "--interval", "0.3", "--max-seconds", "1", "--vllm-port", "1"], env=env, timeout=30); assert r.returncode == 0
        rows = list(csv.DictReader(open(f"{d}/profile/sampler.csv"))); assert rows and "gpu0_util" not in rows[0] and rows[0]["vllm_running"] == "" and rows[0]["ram_total_mb"]
        d2 = os.path.join(d, "off"); os.makedirs(d2); r = subprocess.run([sys.executable, os.path.join(HERE, "sampler.py"), d2], env=dict(env, CRATER_PROFILE="0"), timeout=10); assert r.returncode == 0 and not os.path.exists(d2 + "/profile")
def test_selftest_and_low_disk():
    with tempfile.TemporaryDirectory() as bindir, tempfile.TemporaryDirectory() as d:
        fake_smi(bindir); env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"])
        r = subprocess.run([sys.executable, os.path.join(HERE, "sampler.py"), "--selftest"], env=env, capture_output=True, text=True, timeout=30); assert r.returncode == 0 and "OK" in r.stdout and "gpu1" in r.stdout, r.stdout
        r = subprocess.run([sys.executable, os.path.join(HERE, "sampler.py"), "--selftest"], env=dict(env, PATH=d + os.pathsep + os.path.dirname(sys.executable)), capture_output=True, text=True, timeout=30); assert r.returncode == 2
        r = subprocess.run([sys.executable, os.path.join(HERE, "sampler.py"), d, "--min-free-gb", "1e9", "--interval", "0.2"], env=env, timeout=10); assert r.returncode == 0 and not os.path.exists(d + "/profile/sampler.csv")
def test_stage_record_merge_and_disable():
    with tempfile.TemporaryDirectory() as d:
        make_run(d); rec = ST.build(d, time.time() - 300, 2, 4.75, upload_s=12.0, label="S3"); ST.write(d, rec); j = json.load(open(f"{d}/profile/stage.json"))
        assert j["model_load_s"] == 7 and j["upload_s"] == 12.0 and "COST LINE" in j["cost_line"] and abs(j["usd"] - 300 / 3600 * 4.75 * 2) < 0.01
        ST.write(d, {"extra": 1, "upload_s": None}); j = json.load(open(f"{d}/profile/stage.json")); assert j["upload_s"] == 12.0 and j["extra"] == 1
if __name__ == "__main__":
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try: f(); print("ok  ", n)
            except Exception as e:
                import traceback; traceback.print_exc(); fails += 1; print("FAIL", n)
    print("all passed" if not fails else f"{fails} failed"); sys.exit(1 if fails else 0)
