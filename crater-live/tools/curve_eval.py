#!/usr/bin/env python3
"""Free local curve evaluation on gpuhost (3090). Reads results/curve_eval_list.csv (run,step,repo,revision); per not-yet-done row with a repo:
pause check -> disk guard -> HF snapshot download (token via the existing huggingface_hub mechanism, never read here) -> rented_eval.sh
(check_format serve game_score_bot stop-server: SAME flags/sampling/maps/seed 0 as the Modal 'gs' evals) -> metrics -> results/curve_eval/curve_metrics.csv
-> delete weights -> rsync to privatehost. No transfer stage (GPQA-derived items never touch this path). No paid API."""
import argparse, csv, json, os, shutil, signal, subprocess, sys, threading, time
HOME = os.path.expanduser("~"); CRATER = os.environ.get("CRATER_DIR", os.path.join(HOME, "Agent/career/workspace/crater"))
OUT = os.path.join(CRATER, "results/curve_eval"); LIST = os.path.join(CRATER, "results/curve_eval_list.csv"); METRICS = os.path.join(OUT, "curve_metrics.csv")
EROOT = os.environ.get("CURVE_ROOT", os.path.join(HOME, "crater-eval/curve")); WDIR = os.path.join(EROOT, "weights")
BASE_TOK = os.environ.get("CURVE_BASE_TOK", os.path.join(HOME, "crater-eval/weights/base-tokenizer"))
VENV = os.path.join(HOME, "crater-eval"); STACK = os.environ.get("CURVE_STACK", "gpuhost3090"); SEED = int(os.environ.get("CURVE_SEED", "0"))
PLAY_FILES = [os.path.join(HOME, "GPUHOST_PLAY")]; MIN_FREE_GB = 60; PORT = os.environ.get("CURVE_PORT", "8010")
SYNC = os.environ.get("CURVE_SYNC", "privatehost:crater-modal-stage/curve_eval/")   # gpuhost cannot reach privatehost: the pull cron on privatehost fetches results; set CURVE_SYNC="" (queue does)
FIELDS = ["run", "step_or_update", "metric", "value", "seed", "stack"]

def log(*a): print(time.strftime("[%F %T]"), *a, flush=True)
def free_gb(): s = os.statvfs(HOME); return s.f_bavail * s.f_frsize / 1e9
def paused(): return any(os.path.exists(p) for p in PLAY_FILES)   # the privatehost-side flag is mirrored to ~/GPUHOST_PLAY on gpuhost by the lease keeper (gpuhost cannot reach privatehost)
def sync_flag():   # the private host flag ~/crater-modal-stage/GPUHOST_PLAY (best effort, 8 s timeout)
    try: return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", SYNC.split(":")[0], "test -e crater-modal-stage/GPUHOST_PLAY"], timeout=8).returncode == 0
    except Exception: return False
def wait_unpaused():
    n = 0
    while paused():
        if n % 10 == 0: log("PAUSED (GPUHOST_PLAY present): no server, no games; sleeping")
        n += 1; time.sleep(60)
def rows():
    with open(LIST) as f: return [r for r in csv.DictReader(f)]
def done_keys(phase="bot"):
    key = "score" if phase == "bot" else "transfer_primary"
    if not os.path.exists(METRICS): return set()
    with open(METRICS) as f: return {(r["run"], r["step_or_update"]) for r in csv.DictReader(f) if r["metric"] == key}

def metrics(gdir):
    S = json.load(open(os.path.join(gdir, "summary.json"))); o = S["overall"]; m = {}
    m["score"] = o["score"]; m["win"], m["draw"], m["loss"], m["games"] = o["win"], o["draw"], o["loss"], o["n"]
    G = [json.loads(l) for l in open(os.path.join(gdir, "games.jsonl")) if l.strip()]; n = max(1, len(G))
    m["end_own_invalid"] = sum(1 for g in G if g.get("end_kind") == "invalid" and g.get("a_invalid"))
    m["end_opp_invalid"] = sum(1 for g in G if g.get("end_kind") == "invalid" and not g.get("a_invalid"))
    dealt = taken = 0
    for g in G:
        sd = g.get("seat", 0); hp = g.get("hp", [100, 100]); dealt += max(0, 100 - hp[1 - sd]); taken += max(0, 100 - hp[sd])
    m["damage_dealt_per_game"] = round(dealt / n, 3); m["damage_taken_per_game"] = round(taken / n, 3)
    m["mean_rounds"] = S.get("mean_rounds"); m["a_calls"] = S.get("a_calls")
    m["reply_tokens_per_call"] = round(S["a_tokens_out"] / S["a_calls"], 2) if S.get("a_calls") else None
    m["invalid_reply_share"] = S.get("a_invalid_reply_share")
    sp = os.path.join(gdir, "shots.jsonl")
    if os.path.exists(sp):
        R = [json.loads(l) for l in open(sp) if l.strip()]; A = [r for r in R if r.get("shooter") == "a" and "error" not in r]
        if A:
            k = len(A); m["shots_per_game"] = round(k / n, 3); m["hit_rate"] = round(sum(r["dmg_enemy"] > 0 for r in A) / k, 4)
            m["self_damage_per_game"] = round(sum(r["dmg_self"] for r in A) / n, 3)
            m["net_negative_shot_share"] = round(sum(r["dmg_self"] > r["dmg_enemy"] for r in A) / k, 4)
            m["offmap_shot_share"] = round(sum(bool(r["off_map"]) for r in A) / k, 4)
            for w in sorted({r.get("weapon") for r in A}): m[f"weapon_share_{w}"] = round(sum(r.get("weapon") == w for r in A) / k, 4)
    return m

def save_traces(gdir, tag):
    """the author: keep all traces. gzip replies.jsonl + shots.jsonl of this checkpoint into results/curve_eval/traces/ (pulled with the metrics). Never fails the run."""
    try:
        import gzip
        td = os.path.join(OUT, "traces"); os.makedirs(td, exist_ok=True)
        for f in ("replies.jsonl", "shots.jsonl"):
            src = os.path.join(gdir, f)
            if os.path.exists(src):
                with open(src, "rb") as i, gzip.open(os.path.join(td, f"{tag}.{f}.gz"), "wb", 6) as o: shutil.copyfileobj(i, o)
    except Exception as e: log("trace save failed:", type(e).__name__)

def append(run, step, m, seed=None):
    new = not os.path.exists(METRICS); os.makedirs(OUT, exist_ok=True)
    with open(METRICS, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(FIELDS)
        for k, v in m.items(): w.writerow([run, step, k, v, SEED if seed is None else seed, STACK])

def sync_out():
    if not SYNC: return
    try: subprocess.run(["rsync", "-a", OUT + "/", SYNC], timeout=300, check=True)
    except Exception as e: log("rsync to privatehost failed (retry next pass):", type(e).__name__)

def hf_cache_purge(repo):   # HF cache entries of this repo (blobs/snapshots) under the cache dirs we use
    for base in {os.path.join(VENV, "hf-cache"), os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface"))}:
        shutil.rmtree(os.path.join(base, "hub", "models--" + repo.replace("/", "--")), ignore_errors=True)
def purge_weights():
    if os.path.isdir(WDIR):
        for d in os.listdir(WDIR): shutil.rmtree(os.path.join(WDIR, d), ignore_errors=True)
def _term(*a): purge_weights(); sys.exit(143)
signal.signal(signal.SIGTERM, _term); signal.signal(signal.SIGINT, _term)

def cleanup(apply=False):
    """Leftover OUR weights under ~/crater-eval only (weights/* except base-tokenizer, curve/weights/*, hf-cache/hub/models--*). Listed in CLEANUP.md first."""
    cand = []
    for base in (os.path.join(VENV, "weights"), WDIR):
        if os.path.isdir(base): cand += [os.path.join(base, d) for d in os.listdir(base) if d not in ("base-tokenizer", "ministral3-3b-base")]
    hub = os.path.join(VENV, "hf-cache", "hub")
    if os.path.isdir(hub): cand += [os.path.join(hub, d) for d in os.listdir(hub) if d.startswith("models--")]
    def size(p): return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if os.path.isfile(os.path.join(r, f))) / 1e9
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "CLEANUP.md"), "a") as f:
        f.write(f"\n## {time.strftime('%F %T')} (apply={apply}); scope: only under {VENV}/\n")
        for p in cand: f.write(f"- {p}  ({size(p):.1f} GB)\n")
        if not cand: f.write("- nothing to delete\n")
    if apply:
        for p in cand:
            if os.path.realpath(p).startswith(os.path.realpath(VENV) + os.sep): shutil.rmtree(p, ignore_errors=True)
    log("cleanup", len(cand), "entries", "deleted" if apply else "listed")

CURVE = os.path.join(HOME, "crater-eval/curve"); NEED = os.path.join(CURVE, "NEED_GPU"); GRANTED = os.path.join(CURVE, "GRANTED"); LOST = os.path.join(CURVE, "LEASE_LOST")
def acquire_gpu(wait_s=600):
    """gpuhost cannot reach the GPU register: the keeper (tools/curve_eval_lease.sh, on a host with 'gpu') claims for us. NEED_GPU -> GRANTED."""
    os.makedirs(CURVE, exist_ok=True)
    if os.path.exists(LOST): os.remove(LOST)   # keep an existing GRANTED: the keeper holds the lease across back-to-back checkpoints (90 s grace)
    open(NEED, "w").write(time.strftime("%F %T")); t = time.time()
    while time.time() - t < wait_s:
        if os.path.exists(GRANTED): return True
        time.sleep(5)
    release_gpu(); return False
def release_gpu():
    if os.path.exists(NEED): os.remove(NEED)
PROC = [None]; NOLEASE = [False]
def hard_stop(env):   # graceful STOP did not finish in time: kill the eval process group, then the vLLM server (rented_eval stop-server), so the GPU is free within the 2 min grace
    try:
        if PROC[0] and PROC[0].poll() is None: os.killpg(PROC[0].pid, signal.SIGTERM)
    except Exception: pass
    time.sleep(8)
    try: subprocess.run(["bash", os.path.join(CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", env["CRATER_EVAL_ROOT"], "stop-server"], env=env, timeout=40)
    except Exception: pass
def lease_watch(stopfile, done, env=None):   # lease lost / STOP from the author -> clean stop of the games (rented_eval honours ROOT/STOP; resumable), server killed by its trap
    while not done.wait(5):
        if not os.path.exists(GRANTED) or os.path.exists(LOST) or paused():
            log("lease lost / STOP / GPUHOST_PLAY: stopping cleanly"); open(stopfile, "w").write("lease")
            if not done.wait(45) and env: log("grace: hard stop"); hard_stop(env)
            return

PRIV = os.path.join(HOME, ".crater-private-items"); TSEED = 20261217
# transfer curve calibration first (T4 update 50 vs Modal 0.302), then the plan; ONLY after every vs-bot row is done
TRANSFER_CALIB = [("T4_selfplay_f1", "50")]
TRANSFER_PLAN = [("T4_selfplay_f1", u) for u in ("20", "40", "60", "80")] + [("T4c_hp", u) for u in ("30", "40", "50")] + [("T2", u) for u in ("75", "125", "175", "200")]

def transfer_metrics(rep):
    R = json.load(open(rep)); m = {}; a = R["pooled_all"]
    m["transfer_primary"] = a["mean"]; m["transfer_lo"] = a["lo"]; m["transfer_hi"] = a["hi"]; m["transfer_items"] = a["items"]; m["transfer_cut_share"] = a["cut_share"]
    m["transfer_unparsed_share"] = a["unparsed_share"]; m["transfer_mean_completion_tokens"] = a["mean_completion_tokens"]; m["transfer_complete"] = int(bool(R.get("complete")))
    for t, v in R.get("per_tier", {}).items(): m["transfer_tier_" + t.replace(" ", "_")] = v["pooled_items"]["mean"]
    return m

def evaluate(r, dry=False, phase="bot"):
    run, step, repo, rev = r["run"], r["step"], r["repo"].strip(), (r.get("revision") or "").strip()
    wd0 = wd = os.path.join(WDIR, f"{run}_{step}"); tag = (f"curve-{run}-{step}" if phase == "bot" else f"curvetr-{run}-{step}").replace("/", "_"); t0 = time.time()
    purge_weights()   # never more than ONE checkpoint on disk
    if free_gb() < MIN_FREE_GB: log(f"SKIP/ABORT: free {free_gb():.0f} GB < {MIN_FREE_GB}"); sys.exit(3)
    if dry: log("DRY would eval", run, step, repo); return True
    local = repo.startswith("/")   # a local weights dir (e.g. the base model): used in place, NEVER deleted
    if not acquire_gpu(): log(f"no GPU lease (held by someone else / the author hold): not starting {run} {step}; ending this pass"); NOLEASE[0] = True; return False
    done = threading.Event()
    try:
        if local: wd = repo
        else:
            from huggingface_hub import snapshot_download   # token: HF_TOKEN env or the cached login, handled inside the library
            sub = (r.get("subfolder") or "").strip().strip("/")
            kw = {"allow_patterns": ["*.json", "*.safetensors", "*.jinja"], "ignore_patterns": ["ckpt/*"]} if sub == "." else ({"allow_patterns": [sub + "/*"]} if sub else {})   # "." = the repo ROOT files only (final weights), not the ckpt/ subfolders
            snapshot_download(repo, revision=rev or None, local_dir=wd, **kw)
            if sub and sub != ".": wd = os.path.join(wd, sub)   # the checkpoint dir inside the (public) repo; the whole wd tree is deleted afterwards
    except Exception as e:
        release_gpu()
        log(f"skip {run} {step}: download failed ({type(e).__name__}); retry later"); shutil.rmtree(wd0, ignore_errors=True); hf_cache_purge(repo); return False
    try:
        tr = phase == "transfer"; crater = os.path.join(PRIV, "crater") if tr else CRATER   # transfer: private symlink tree + private (700) outputs, outside every synced dir
        env = dict(os.environ, CRATER_DIR=crater, EVAL_OUT=os.path.join(PRIV, "out") if tr else os.path.join(EROOT, "raw"), CRATER_EVAL_ROOT=os.path.join(EROOT, "state_" + tag), KILL_SERVER_ON_EXIT="1", FRESH_ON_GATE_FAIL="1",
                   VENV_SRV=os.path.join(VENV, "venv-vllm"), VENV_CLI=os.path.join(VENV, "venv-client"), PORT=PORT, HF_HOME=os.path.join(VENV, "hf-cache"))
        pre = ["nice", "-n", "10", "bash", os.path.join(CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", env["CRATER_EVAL_ROOT"], "--base-weights", BASE_TOK, "--weights", wd, "--tag", tag, "--force", "--port", PORT]
        if tr: pre += ["--private-items", os.path.join(PRIV, "items"), "--seed", str(TSEED)]
        if SEED: pre += ["--game-sampling-seed", str(SEED)]
        if not os.path.isdir(BASE_TOK): subprocess.run(["bash", os.path.join(CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", env["CRATER_EVAL_ROOT"], "--base-weights", BASE_TOK, "--hf-cache", env["HF_HOME"], "fetch_tokenizer"], env=env)
        for sf in (os.path.join(env['CRATER_EVAL_ROOT'], 'STOP'), os.path.join(EROOT if False else env['EVAL_OUT'], 'game_score', f"{tag}-vs-bot", 'STOP'), os.path.join(env['EVAL_OUT'], 'crater15_base_eval', 'transfer', tag, 'STOP')):
            try: os.remove(sf)   # stale client STOP files (a past stop must not stop the resumed run)
            except OSError: pass
        threading.Thread(target=lease_watch, args=(os.path.join(env["CRATER_EVAL_ROOT"], "STOP"), done, env), daemon=True).start()
        PROC[0] = subprocess.Popen(pre + (["check_format", "serve", "transfer", "stop-server"] if tr else ["check_format", "serve", "game_score_bot", "stop-server"]), env=env, start_new_session=True); rc = PROC[0].wait()
        if tr:
            rep = os.path.join(PRIV, "out", "crater15_base_eval", "transfer", tag, "report.json")
            if rc != 0 or not os.path.exists(rep): log(f"FAILED transfer {run} {step} rc={rc}"); return False
            m = transfer_metrics(rep)
            if not m["transfer_complete"]: log(f"transfer {run} {step} incomplete (stopped): will resume next pass"); return False
            m["transfer_minutes"] = round((time.time() - t0) / 60, 1); append(run, step, m, TSEED); log(f"done transfer {run} {step} primary={m['transfer_primary']} minutes={m['transfer_minutes']}"); return True
        gdir = os.path.join(EROOT, "raw", "game_score", f"{tag}-vs-bot")
        if rc != 0 or not os.path.exists(os.path.join(gdir, "summary.json")): log(f"FAILED {run} {step} rc={rc}; see {env['CRATER_EVAL_ROOT']}/vllm.log"); return False
        if json.load(open(os.path.join(gdir, "summary.json")))["games"] < 240 or os.path.exists(os.path.join(env["CRATER_EVAL_ROOT"], "STOP")):
            log(f"{run} {step}: games incomplete (stopped): not recorded, resumes next pass"); return False
        save_traces(gdir, tag)
        m = metrics(gdir); m["minutes"] = round((time.time() - t0) / 60, 1); append(run, step, m); log(f"done {run} {step} score={m['score']} minutes={m['minutes']}")
        sync_out(); return True
    finally:
        done.set(); release_gpu()
        if not local: shutil.rmtree(wd0, ignore_errors=True); hf_cache_purge(repo)

PRIORITY = [("T4c_hp", "10", "bot"), ("T4c_hp", "20", "bot"), ("T4c_hp", "10", "transfer"), ("T4c_hp", "20", "transfer"), ("T4_selfplay_f1", "100", "bot"), ("T4_selfplay_f1", "100", "transfer"), ("T4_selfplay_f1", "80", "bot"), ("T4_selfplay_f1", "60", "bot")]   # before everything else

def once(dry=False):
    wait_unpaused(); rs = rows(); by = {(r["run"], r["step"]): r for r in rs}
    def stopped(): return os.path.exists(os.path.join(EROOT, "STOP"))
    for run, step, ph in PRIORITY:
        r = by.get((run, step))
        if r and r["repo"].strip() and (run, step) not in done_keys(ph):
            wait_unpaused()
            if stopped(): log("STOP file"); return 0
            if evaluate(r, dry, ph) and not dry: return 10   # one checkpoint per pass: priorities are re-read between checkpoints
            if NOLEASE[0]: return 0
    done = done_keys("bot")
    todo = [r for r in rs if r["repo"].strip() and (r["run"], r["step"]) not in done]
    todo.sort(key=lambda r: (not (r.get("priority") or "").strip() == "1", not (r["run"] == "T2" and r["step"] == "final")))   # csv priority=1 (T4c_hp) first, then calibration   # calibration first
    for r in todo:
        wait_unpaused()
        if stopped(): log("STOP file"); return 0
        if evaluate(r, dry, "bot") and not dry: return 10
        if NOLEASE[0]: return 0
    tdone = done_keys("transfer")
    for k in TRANSFER_CALIB + TRANSFER_PLAN:
        r = by.get(k)
        if not r or not r["repo"].strip() or k in tdone: continue
        if k not in TRANSFER_CALIB and not all(c in tdone for c in TRANSFER_CALIB if by.get(c, {}).get("repo", "").strip()): continue   # calibration run first
        wait_unpaused()
        if stopped(): log("STOP file"); return 0
        if evaluate(r, dry, "transfer") and not dry: return 10
        if NOLEASE[0]: return 0
    return len(todo)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["once", "metrics", "cleanup", "wipe-private"]); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--apply", action="store_true"); ap.add_argument("--dir"); ap.add_argument("--run", default="x"); ap.add_argument("--step", default="0")
    a = ap.parse_args()
    if a.cmd == "wipe-private":   # run when the curve is done: items + per-item outputs + the private symlink tree; one line appended to PRIVATE_COPY_LOG.md
        tok = os.path.join(PRIV, "hf-token")
        if os.path.exists(tok): subprocess.run(["shred", "-u", tok])
        shutil.rmtree(PRIV, ignore_errors=True); os.makedirs(OUT, exist_ok=True)
        open(os.path.join(OUT, "PRIVATE_COPY_LOG.md"), "a").write(f"- {time.strftime('%F %T')} WIPED {PRIV} (items, per-item outputs, tree, hf-token shredded) on gpuhost; exists now: {os.path.exists(PRIV)}\n"); log("wiped")
    elif a.cmd == "cleanup": cleanup(a.apply)
    elif a.cmd == "metrics": m = metrics(a.dir); print(json.dumps(m, indent=1))
    else: sys.exit(10 if once(a.dry_run) == 10 else 0)
