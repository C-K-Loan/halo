#!/usr/bin/env python3
"""Helpers of smoke_bench.py (run on the rented machine, or on the dev host for the CPU parts). Stdlib only, every output is JSON.
Collectors parse Halo's own output files DEFENSIVELY (key spellings are alternatives; a key that is not found stays None and the stage
verdict then says exactly what is missing). NOTHING here was run on a GPU by its author: the Halo log key names are UNVERIFIED guesses
taken from the docs/prep notes (updates.jsonl, trainer_state.json log_history, persample/upd-N.jsonl, phase_time/*)."""
import argparse, glob, hashlib, importlib, json, os, re, shutil, statistics as st, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))


def jdump(obj, path=None):
    s = json.dumps(obj, indent=1, sort_keys=True, default=str)
    if path: os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); open(path, "w").write(s)
    else: print(s)


def sh(cmd, timeout=60):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as e: return ""


def pick(row, alts, default=None):
    for k in alts:
        if k in row and row[k] is not None: return row[k]
    return default


def read_jsonl(p):
    out = []
    if not os.path.exists(p): return out
    for line in open(p):
        line = line.strip()
        if line:
            try: out.append(json.loads(line))
            except ValueError: pass
    return out


def med(xs): return st.median(xs) if xs else None
def pct(xs, q):
    if not xs: return None
    s = sorted(xs); i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1))))); return s[i]


# ------------------------------------------------------------------ L0: local CPU tests
def cmd_cpu_tests(a):
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py"))) + sorted(glob.glob(os.path.join(CRATER, "tests", "test_*.py")))
    ran = failed = 0; per = {}; qok = None
    for f in files:
        if a.only and a.only not in f: continue
        r = subprocess.run([sys.executable, f], capture_output=True, text=True, timeout=600, cwd=CRATER)
        ran += 1; ok = r.returncode == 0; per[os.path.basename(f)] = ok
        failed += 0 if ok else 1
        if "crater_q" in f: qok = ok if qok is None else (qok and ok)
    jdump({"ran": ran, "failed": failed, "per_file": per, "crater_q_tests_ok": qok}, a.out)
    return 0


# ------------------------------------------------------------------ S0
def cmd_env_check(a):
    m = {"imports": {}, "versions": {}}
    smi = sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    if smi:
        n, d, mem = [x.strip() for x in smi.splitlines()[0].split(",")]
        m.update(gpu_name=n, driver=d, driver_major=int(d.split(".")[0]), gpu_mem_gb=round(float(mem.split()[0]) / 1024, 1), n_gpus=len(smi.splitlines()))
    m["free_gb"] = round(shutil.disk_usage(a.disk_path).free / 1e9, 1)
    m["python"] = sys.version.split()[0]; m["uv"] = sh("uv --version") or None
    m["hf_cache"] = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    m["hf_cache_free_gb"] = round(shutil.disk_usage(os.path.dirname(m["hf_cache"]) if not os.path.isdir(m["hf_cache"]) else m["hf_cache"]).free / 1e9, 1)
    for mod in ("torch", "transformers", "trl", "accelerate", "ray", "liger_kernel", "datasets"):
        try: m["versions"][mod] = getattr(importlib.import_module(mod), "__version__", "?"); m["imports"][mod] = True
        except Exception as e: m["versions"][mod] = None; m["imports"][mod] = False
    try:
        import torch; m["cuda_available"] = bool(torch.cuda.is_available())
    except Exception: m["cuda_available"] = False
    # halo trainer pieces (the files our patches live in)
    sys.path[:0] = [a.halo_dir, a.crater]
    det = {}
    for mod in ("halo.trainers.sft", "halo.configs.grpo_environmental", "halo.trainers.grpo.environmental.step_batch", "halo.trainers.grpo.environmental.moves_per_update",
                "halo.callbacks.full_state_checkpoint", "halo.callbacks.run_tables"):
        try: importlib.import_module(mod); det[mod] = True
        except Exception as e: det[mod] = f"{type(e).__name__}: {str(e)[:120]}"
    m["imports"]["halo"] = all(v is True for v in det.values()); m["imports"]["halo_detail"] = det
    try:
        import crater_q  # golden check runs at import (assert_engine_ok)
        m["imports"]["crater_q"] = True; m["imports"]["crater_q_detail"] = "golden ok at import"
    except Exception as e: m["imports"]["crater_q"] = False; m["imports"]["crater_q_detail"] = f"{type(e).__name__}: {str(e)[:160]}"
    try:
        from crater import spiral_env as S
        ok = hasattr(S, "selfplay_map") or hasattr(S, "SpiralEnvironment") or any(hasattr(S, n) for n in dir(S))
        m["imports"]["spiral_env"] = bool(ok); m["imports"]["spiral_env_detail"] = "imported"
    except Exception as e: m["imports"]["spiral_env"] = False; m["imports"]["spiral_env_detail"] = f"{type(e).__name__}: {str(e)[:160]}"
    vpy = os.path.join(a.vllm_venv, "bin", "python")
    if os.path.exists(vpy):
        v = sh(f"{vpy} -c 'import vllm,sys;print(vllm.__version__)'", 120); m["imports"]["vllm"] = bool(v); m["versions"]["vllm"] = v or None
    else: m["imports"]["vllm"] = False; m["versions"]["vllm"] = None
    m["base_weights"] = a.base_weights
    m["base_weights_ok"] = bool(a.base_weights) and os.path.isdir(a.base_weights) and any(f.endswith((".safetensors", ".json")) for f in os.listdir(a.base_weights))
    jdump(m, a.out); return 0


# ------------------------------------------------------------------ S1
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def eos_check(crater, sft):
    """ tools/check_sft_eos.py on the SFT rows (Halo's own render + mask path, real tokenizer). None = cannot run here (no transformers / tokenizer dir)."""
    tool = os.path.join(HERE, "check_sft_eos.py")
    if not os.path.exists(tool): return {"sft_eos_ok": None, "sft_eos_detail": "tools/check_sft_eos.py missing"}
    cfg = os.path.join(crater, "results", "configs", "T2_sft.yaml")
    try:
        cmd = [sys.executable, tool, "--data", sft, "--config", cfg, "--json-out", sft + ".eos_check.json"]
        tokdir = os.environ.get("CRATER_TOKENIZER_DIR") or ("/mnt/crater/base" if not os.path.isdir(os.path.join(crater, "results", "ministral3_base")) and os.path.isdir("/mnt/crater/base") else "")
        if tokdir: cmd += ["--tokenizer-dir", tokdir]   # Modal image has no results/ministral3_base: the base weights dir on the Volume holds tokenizer.json
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=crater)
    except Exception as e: return {"sft_eos_ok": None, "sft_eos_detail": f"{type(e).__name__}: {e}"[:200]}
    if "cannot run" in (r.stdout + r.stderr) or r.returncode == 2: return {"sft_eos_ok": None, "sft_eos_detail": (r.stdout + r.stderr)[-200:]}
    return {"sft_eos_ok": r.returncode == 0, "sft_eos_detail": r.stdout.strip().splitlines()[-1][:200] if r.stdout.strip() else r.stderr[-200:]}


def cmd_data_check(a):
    m = {"sha256": {}}
    for p in a.files:
        if os.path.exists(p): m["sha256"][p] = sha256(p)
    m["sft_rows"] = sum(1 for _ in open(a.sft)) if os.path.exists(a.sft) else 0
    sys.path[:0] = [a.crater]
    try:
        from crater15 import seed_guard
        seed_guard.assert_no_eval_leak(a.sft); m["eval_leak_ok"] = True; m["eval_leak_detail"] = "assert_no_eval_leak passed"
    except Exception as e: m["eval_leak_ok"] = False; m["eval_leak_detail"] = f"{type(e).__name__}: {str(e)[:200]}"
    try:
        from crater15 import seed_ranges as R
        ok = all(R.in_range(R.selfplay_seed(n, k), (70_100_000, 70_899_999)) for n in range(1, 9) for k in range(0, 5))
        m["selfplay_seed_ok"] = bool(ok)
    except Exception as e: m["selfplay_seed_ok"] = False; m["selfplay_seed_err"] = str(e)[:160]
    m.update(eos_check(a.crater, a.sft))
    pf = os.path.join(HERE, "preflight.py")
    if os.path.exists(pf):
        r = subprocess.run([sys.executable, pf], capture_output=True, text=True, timeout=300, cwd=a.crater); m["preflight_ok"] = r.returncode == 0; m["preflight_tail"] = r.stdout[-300:]
    else: m["preflight_ok"] = None
    jdump(m, a.out); return 0


# ------------------------------------------------------------------ GPU memory sampler
def cmd_sample(a):   # loop until STOP file; one row per interval: unix_ts,used_mib
    stop = a.out + ".stop"
    with open(a.out, "a") as f:
        while not os.path.exists(stop):
            v = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
            if v: f.write(f"{time.time():.1f},{max(int(x) for x in v.split())}\n"); f.flush()
            time.sleep(a.interval)
    return 0


def peak_gb(csv, t0=0.0, t1=1e18):
    best = 0
    if os.path.exists(csv):
        for line in open(csv):
            try: t, u = line.split(","); t = float(t); u = int(u)
            except ValueError: continue
            if t0 <= t <= t1: best = max(best, u)
    return round(best / 1024, 2) if best else None


# ------------------------------------------------------------------ S2 / S3 / S7: vLLM client
def cmd_vllm_gen(a):
    rows = read_jsonl(a.rows)[: a.n]
    t0 = time.time(); toks = cut = valid = 0; n = 0; lens = []
    for r in rows:
        msgs = r.get("messages") or []
        user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
        if user is None: continue
        body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": user}], "temperature": 0.6, "top_p": 0.95, "max_tokens": a.max_tokens}).encode()
        req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        try: d = json.load(urllib.request.urlopen(req, timeout=300))
        except Exception as e:
            print("request failed:", e, file=sys.stderr); continue
        ch = d["choices"][0]; u = d.get("usage", {}); ct = u.get("completion_tokens", 0); toks += ct; lens.append(ct); n += 1
        cut += ch.get("finish_reason") == "length"
        valid += 1 if re.search(r"\{.*\}", ch["message"]["content"] or "", re.S) else 0
    dt = max(time.time() - t0, 1e-9)
    jdump({"n_samples": n, "cut_share": round(cut / n, 3) if n else None, "mean_reply_tokens": round(toks / n, 1) if n else None, "json_like_share": round(valid / n, 3) if n else None,
           "gen_tok_per_s": round(toks / dt, 1), "wall_s": round(dt, 1)}, a.out)
    return 0 if n else 1


# ------------------------------------------------------------------ render-config
def cmd_render_config(a):
    sets = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try: sets[k] = json.loads(v)
        except ValueError: sets[k] = v
    lines = open(a.template).read().splitlines() if a.template else []
    seen = set(); out = []; skipping = False
    for ln in lines:
        if skipping and (ln.startswith((" ", "\t", "-")) and not ln.lstrip().startswith("#") or not ln.strip()):
            continue            # continuation (block list / mapping) of a key we replaced
        skipping = False
        mt = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):(\s|$)", ln)
        if mt and mt.group(1) in sets:
            out.append(f"{mt.group(1)}: {json.dumps(sets[mt.group(1)])}"); seen.add(mt.group(1)); skipping = True
        else: out.append(ln)
    out += ["# --- smoke overrides (smoke_bench.py) ---"] + [f"{k}: {json.dumps(v)}" for k, v in sets.items() if k not in seen]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); open(a.out, "w").write("\n".join(out) + "\n")
    left = [l for l in out if re.search(r"<[A-Z_]+>", l.split("#")[0])]
    if left: print("UNFILLED PLACEHOLDERS:", *left, sep="\n  ", file=sys.stderr); return 1
    return 0


# ------------------------------------------------------------------ collectors
def trainer_state(d):
    ps = sorted(glob.glob(os.path.join(d, "checkpoint-*", "trainer_state.json")), key=lambda p: int(re.findall(r"checkpoint-(\d+)", p)[0]))
    return json.load(open(ps[-1])) if ps else {}


def log_rows(out_dir):
    rows = read_jsonl(os.path.join(out_dir, "log", "updates.jsonl")) or read_jsonl(os.path.join(out_dir, "updates.jsonl")) or read_jsonl(os.path.join(out_dir, "metrics", "updates.jsonl"))  # (m6): the exported copy
    if not rows:
        ts = trainer_state(out_dir); rows = ts.get("log_history", [])
    # Modal run 5: Halo's updates.jsonl rows nest the trainer log under "metrics" and count "update": flatten (outer keys win only where the inner ones are absent)
    rows = [({**r, **r["metrics"], **({"step": r["update"]} if "step" not in r["metrics"] and "update" in r else {})} if isinstance(r.get("metrics"), dict) else r) for r in rows]
    return rows


def persample_rows(out_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "persample", "*.jsonl"))): rows += read_jsonl(p)
    for p in glob.glob(os.path.join(out_dir, "persample*.jsonl")): rows += read_jsonl(p)
    return rows


def dir_gb(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs: t += os.path.getsize(os.path.join(r, f))
    return round(t / 1e9, 2)


def cmd_collect_sft(a):
    rows = [r for r in log_rows(a.out_dir) if "loss" in r]
    sps = [pick(r, ["step_time_seconds", "step_time", "t_step", "time/step", "phase_time/step", "train/step_time"]) for r in rows]; sps = [x for x in sps if x]
    steady = sps[1:] if len(sps) > 3 else sps
    tps = [pick(r, ["step_tokens_per_second", "tok_per_s_train", "tokens_per_s", "efficiency/tokens_per_second", "tokens_per_second"]) for r in rows]; tps = [x for x in tps if x]
    losses = [r["loss"] for r in rows]
    m = {"steps": max([pick(r, ["step", "global_step"], 0) for r in rows] or [0]), "losses": losses,
         "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
         "loss_finite": bool(losses) and all(x == x and abs(x) < 1e9 for x in losses),
         "sec_per_step_median": med(steady), "sec_per_step_p10": pct(steady, .1), "sec_per_step_p90": pct(steady, .9),
         "sec_per_step_min": min(steady) if steady else None, "sec_per_step_max": max(steady) if steady else None, "first_step_s": sps[0] if sps else None,
         "tokens_per_s": med(tps), "tokens_per_step": pick(rows[-1], ["attended_tokens", "tokens_per_step"]) if rows else None,
         "peak_alloc_gb": max([pick(r, ["training_peak_allocated_gb", "peak_allocated_gb", "gpu_mem_peak_gb"], 0) or 0 for r in rows] or [0]) or None,
         "peak_nvsmi_gb": peak_gb(a.gpu_csv) if a.gpu_csv else None}
    m["peak_mem_gb"] = m["peak_nvsmi_gb"] or m["peak_alloc_gb"]
    m["rows"] = a.rows; m["startup_s"] = a.startup_s; m["save_s"] = a.save_s
    if m["startup_s"] is None and a.train_wall_s and sps: m["startup_s"] = round(max(0.0, a.train_wall_s - sum(sps)), 1); m["startup_from"] = "wall minus sum of step times (includes saves)"
    if m["sec_per_step_median"] is None and a.train_wall_s and m["steps"]: m["sec_per_step_median"] = round(a.train_wall_s / m["steps"], 2); m["sec_per_step_from"] = "wall/steps (includes startup)"
    m["persample_rows"] = sum(1 for p in glob.glob(os.path.join(a.out_dir, "**", "persample*"), recursive=True) for _ in ((__import__("gzip").open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")) if os.path.isfile(p) else []))   # Modal run 3: persample files are .gz (UnicodeDecodeError 0x8b)
    c10 = os.path.join(a.out_dir, "checkpoint-10"); fs = sorted(os.listdir(c10)) if os.path.isdir(c10) else []
    m["ckpt10_files"] = fs; m["ckpt10_gb"] = dir_gb(c10) if fs else None
    m["ckpt10_ok"] = any(f.endswith(".safetensors") for f in fs) and "optimizer.pt" not in fs
    if a.reload_json and os.path.exists(a.reload_json):
        r = json.load(open(a.reload_json)); m.update(reload_ok=r.get("n_samples", 0) >= 5, reload_samples=r.get("n_samples"), reload_flags=a.reload_flags, reload_load_s=a.reload_load_s, reload_gen_tok_per_s=r.get("gen_tok_per_s"))
    else: m["reload_ok"] = False
    jdump(m, a.out); return 0


def collect_rl(out_dir, rows_per_update_key=None):
    rows = [r for r in log_rows(out_dir) if any(k in r for k in ("update_index", "phase_time/rollout", "phase_time/train", "loss", "step"))]
    ps = persample_rows(out_dir)
    return rows, ps


def phase_lists(rows):
    g = lambda alts: [x for x in (pick(r, alts) for r in rows) if x is not None]
    return {"rollout_s": g(["phase_time/rollout", "phase_time/generation", "time/rollout", "rollout_s"]),
            "train_s": g(["phase_time/train", "phase_time/training", "time/train", "train_s"]),
            "sync_s": g(["phase_time/weight_sync", "phase_time/sync", "time/weight_sync", "sync_s"]),
            "save_s": g(["phase_time/save", "time/save"]),
            "update_s": g(["phase_time/update", "time/update", "update_s", "step_time"])}


def cmd_collect_sp(a):
    rows, ps = collect_rl(a.out_dir); pl = phase_lists(rows)
    m = dict(pl); m["updates"] = len(rows)
    if not m["update_s"] and pl["rollout_s"] and pl["train_s"]: m["update_s"] = [r + t + (pl["sync_s"][i] if i < len(pl["sync_s"]) else 0) for i, (r, t) in enumerate(zip(pl["rollout_s"], pl["train_s"]))]
    m["sync_s"] = med(pl["sync_s"]) if pl["sync_s"] else None
    m["gen_tokens_per_update"] = [pick(r, ["moves_generated_tokens", "generated_tokens", "rollout/tokens", "completion_tokens"]) for r in rows]
    tot = [x for x in m["gen_tokens_per_update"] if x]
    m["gen_tok_per_s"] = round(sum(tot) / max(sum(pl["rollout_s"][: len(tot)]), 1e-9), 1) if tot and pl["rollout_s"] else None
    m["games_per_update"] = [pick(r, ["moves_games", "games", "episodes", "moves/games"]) for r in rows]
    m["moves_kept"] = [pick(r, ["moves_kept", "moves/kept"]) for r in rows]
    m["update_index"] = [pick(r, ["update_index", "global_step", "step"]) for r in rows]
    stamps = sorted({p["update_index"] for p in ps if isinstance(p.get("update_index"), int)})            # the env stamp = global_step at the collection start = steps_per_update x collection index
    if stamps: m["update_index"] = stamps; m["updates"] = len(stamps)
    m["steps_per_update"] = a.steps_per_update; m["ckpt_step"] = a.ckpt_step
    gm = [(pick(r, ["moves_collected", "moves_total", "moves/collected"]), pick(r, ["moves_games", "games", "episodes"])) for r in rows]
    mv = [x / y for x, y in gm if x and y]; m["moves_per_game"] = round(sum(mv) / len(mv), 2) if mv else None
    inv = [x for x in (pick(r, ["moves_invalid_share", "invalid_share", "outcome/invalid"]) for r in rows) if x is not None]
    if not inv and ps: inv = [sum(1 for p in ps if p.get("invalid")) / len(ps)]
    m["invalid_share"] = round(sum(inv) / len(inv), 4) if inv else None
    seeds = [p.get("seed") for p in ps if p.get("seed") is not None]; games = {(p.get("game_id"), p.get("seed")) for p in ps}
    m["n_map_seeds"] = len(set(seeds)); m["map_seeds_unique"] = bool(seeds) and len({s for s in seeds}) >= len({p.get("game_id") for p in ps if p.get("game_id") is not None} or {0})
    m["map_seed_list"] = sorted(set(seeds))[:200]; m["persample_rows"] = len(ps)
    m["peak_mem_gb"] = peak_gb(a.gpu_csv) if a.gpu_csv else None; m["startup_s"] = a.startup_s
    if m["startup_s"] is None and a.train_wall_s and m["update_s"]: m["startup_s"] = round(max(0.0, a.train_wall_s - sum(m["update_s"])), 1)
    ck = next((c for c in (os.path.join(a.out_dir, "ckpt", "checkpoint-%d" % a.ckpt_step), os.path.join(a.out_dir, "checkpoint-%d" % a.ckpt_step)) if os.path.isdir(c)), os.path.join(a.out_dir, "ckpt", "checkpoint-%d" % a.ckpt_step));   # ckpt/checkpoint-N; N = OPTIMIZER steps (2 updates x 2 = 4)
    fs = sorted(os.listdir(ck)) if os.path.isdir(ck) else []
    m["fullstate_files"] = fs; m["fullstate_ok"] = "optimizer.pt" in fs and any(f.startswith("rng_state") for f in fs)
    m["fullstate_gb"] = dir_gb(ck) if fs else None
    jdump(m, a.out); return 0


def cmd_collect_resume(a):
    rows, ps = collect_rl(a.out_dir); idx = [pick(r, ["update_index", "global_step", "step"]) for r in rows]
    first = json.load(open(a.sp_metrics)) if os.path.exists(a.sp_metrics) else {}
    R0 = a.resume_step     # global_step of the state resumed from = 2 updates x 2 optimizer steps = 4 (stamps after resume: 4, 6)
    ck = next((c for c in (os.path.join(a.out_dir, "ckpt", "checkpoint-%d" % R0), os.path.join(a.out_dir, "checkpoint-%d" % R0)) if os.path.isdir(c)), os.path.join(a.out_dir, "ckpt", "checkpoint-%d" % R0));
    fs = sorted(os.listdir(ck)) if os.path.isdir(ck) else []
    stamps = sorted({p["update_index"] for p in ps if isinstance(p.get("update_index"), int)})
    if stamps: idx = stamps
    after = [r for r in rows if (pick(r, ["update_index", "global_step", "step"], -1) or -1) >= R0]
    old = set(first.get("map_seed_list") or []); new = {p.get("seed") for p in ps if p.get("seed") is not None and (p.get("update_index", R0) or R0) >= R0}
    losses = [pick(r, ["loss"]) for r in rows if pick(r, ["loss"]) is not None]
    cont = None
    if len(losses) >= 3: cont = abs(losses[2] - losses[1]) < 3 * abs(losses[1] - losses[0]) + 0.5
    log = open(a.log).read() if a.log and os.path.exists(a.log) else ""
    m = {"optimizer_present": "optimizer.pt" in fs, "fullstate_files": fs, "update_index": [i for i in idx if i is not None and i >= R0][:2],
         "resume_global_step": a.resume_global_step if a.resume_global_step is not None else (min([i for i in idx if i is not None and i >= R0] or [None])),
         "final_global_step": max([i for i in idx if i is not None] or [0]) + (a.steps_per_update if idx and max(i for i in idx if i is not None) == R0 + a.steps_per_update else 0),
         "optimizer_loaded": ("optimizer.pt" in fs) and not re.search(r"optimizer.*(not found|reinit|missing|fresh)", log, re.I),
         "overlap": sorted(old & new)[:20], "fresh_maps": bool(new) and not (old & new), "losses": losses, "loss_continuity": cont,
         "full_state_save_s": a.full_state_save_s, "update_s": phase_lists(after)["update_s"]}
    jdump(m, a.out); return 0


def _rolling(halo_dir):
    """The rolling-state module loaded by path (halo/__init__ imports torch); transformers stubbed if absent."""
    import importlib.util, types
    try: import transformers  # noqa: F401
    except ImportError:
        stub = types.ModuleType("transformers"); stub.TrainerCallback = type("TrainerCallback", (), {}); sys.modules["transformers"] = stub
    sp = importlib.util.spec_from_file_location("full_state_checkpoint", os.path.join(halo_dir, "halo", "callbacks", "full_state_checkpoint.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def cmd_full_states(a):   # verified full states under --dir smoke S5k): list, newest path
    m = _rolling(a.halo_dir); st = m.list_full_states(a.dir)
    out = {"verified": [{"step": s, "kind": k, "files": sorted(os.listdir(pth))} for s, pth, k in st], "latest": m.latest_verified_full_state(a.dir),
           "steps": [s for s, _, _ in st]}
    jdump(out, a.out)
    if a.print_latest: print(out["latest"] or "")
    return 0


def _seeds_by_update(rows):
    d = {}
    for r in rows:
        u, sd = r.get("update_index"), r.get("seed")
        if u is not None and sd is not None: d.setdefault(u, set()).add(sd)
    return d


def cmd_collect_preempt(a):   # S5k: A = SIGKILL after a rolling save, B = exit between write and delete, C = clean finish
    L = lambda n: json.load(open(os.path.join(a.dir, n))) if os.path.exists(os.path.join(a.dir, n)) else {}
    A, B, C = L("after_A.json"), L("after_B.json"), L("after_C.json")
    segs = {k: _seeds_by_update(persample_rows(os.path.join(a.dir, "seg_" + k))) for k in "ABC"}
    overlap = {}
    for x, y in (("A", "B"), ("B", "C"), ("A", "C")):
        for u in set(segs[x]) & set(segs[y]): overlap.setdefault(u, []).append(segs[x][u] == segs[y][u])
    log = " ".join(open(p).read() for p in glob.glob(os.path.join(a.dir, "log_*.txt")))
    ts = json.load(open(os.path.join(a.run, "ckpt", "checkpoint-%d" % a.final_step, "trainer_state.json"))) if os.path.exists(os.path.join(a.run, "ckpt", "checkpoint-%d" % a.final_step, "trainer_state.json")) else {}
    idx = {k: sorted(segs[k]) for k in "ABC"}
    m = {"after_kill_steps": A.get("steps"), "after_exit_steps": B.get("steps"), "after_finish_steps": C.get("steps"), "latest_after_finish": C.get("latest"),
         "kill_after_save_ok": (A.get("steps") or [])[:1] == [a.first_step], "both_verified_after_exit": B.get("steps") == [a.first_step, a.first_step + a.every],
         "old_demoted_after_finish": a.first_step not in (C.get("steps") or []) and bool(C.get("steps")),
         "weights_kept_on_demoted": os.path.exists(os.path.join(a.run, "ckpt", "checkpoint-%d" % a.first_step, "model.safetensors")),
         "final_global_step": ts.get("global_step"), "update_index_by_segment": idx, "seed_overlap": {str(u): v for u, v in overlap.items()},
         "seeds_same_on_replayed_updates": bool(overlap) and all(all(v) for v in overlap.values()), "seeds_overlap_exists": bool(overlap),
         "optimizer_loaded": not re.search(r"optimizer.*(not found|reinit|missing|fresh)", log, re.I), "resume_log_mentions_checkpoint": bool(re.search(r"resum", log, re.I))}
    jdump(m, a.out); return 0


def cmd_collect_q(a):
    rows, ps = collect_rl(a.out_dir); pl = phase_lists(rows)
    keys = sorted({k for r in rows for k in r if re.match(r"(outcome/correct_|correct/|family/|band/)", k)})
    kl = [pick(r, ["kl", "kl_ref", "train/kl"]) for r in rows]
    cut = [p for p in ps if p.get("cut_off")]
    m = dict(pl); m.update(updates=len(rows), family_keys=keys, kl_update1=kl[0] if kl else None, kl_all=kl,
        degenerate_group_frac=next((pick(r, ["sampling/degenerate_group_frac"]) for r in rows if pick(r, ["sampling/degenerate_group_frac"]) is not None), None),
        rows_per_step=a.rows_per_step, opt_steps_per_update=a.opt_steps_per_update,
        cut_reply_seen=len(cut), cut_reply_reward0=bool(cut) and all((p.get("reward") in (0, 0.0)) for p in cut),
        group_geometry_ok=bool(ps) and all(p.get("group") == (p.get("episode", 0) // 8) for p in ps if "group" in p and "episode" in p),
        peak_mem_gb=peak_gb(a.gpu_csv) if a.gpu_csv else None, startup_s=a.startup_s, persample_rows=len(ps))
    if m["startup_s"] is None and a.train_wall_s and m["update_s"]: m["startup_s"] = round(max(0.0, a.train_wall_s - sum(m["update_s"])), 1)
    jdump(m, a.out); return 0


def cmd_merge(a):
    m = {}
    for p in a.json:
        if os.path.exists(p): m.update(json.load(open(p)))
    for kv in a.kv:
        k, v = kv.split("=", 1)
        try: m[k] = json.loads(v)
        except ValueError: m[k] = v
    jdump(m, a.out); return 0


def cmd_collect_eval(a):
    rep = {}
    for p in glob.glob(os.path.join(a.eval_dir, "**", "report.json"), recursive=True): rep = json.load(open(p)); break
    games = rep.get("games") or rep.get("n_games") or 0
    if isinstance(games, list): games = len(games)
    gate = "NONE"
    for p in glob.glob(os.path.join(a.eval_dir, "**", "gate_verdict.json"), recursive=True):
        g = json.load(open(p)); gate = "PASS" if g.get("pass") or g.get("verdict") == "PASS" else "FAIL"
    m = {"games": games or a.games, "serve_s": a.serve_s, "games_s": a.games_s, "gate": gate, "valid_share": rep.get("valid_share") or rep.get("q")}
    jdump(m, a.out); return 0


def main(argv=None):
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    def add(name, fn, *args, **kw):
        s = sp.add_parser(name); s.set_defaults(fn=fn); s.add_argument("--out")
        for flag, d in args: s.add_argument(flag, **d)
        return s
    add("cpu-tests", cmd_cpu_tests, ("--only", {"default": ""}))
    add("env-check", cmd_env_check, ("--halo-dir", {"required": True}), ("--crater", {"default": CRATER}), ("--vllm-venv", {"required": True}), ("--base-weights", {"default": ""}), ("--disk-path", {"default": os.path.expanduser("~")}))
    add("data-check", cmd_data_check, ("--sft", {"required": True}), ("--crater", {"default": CRATER}), ("--files", {"nargs": "*", "default": []}))
    add("sample", cmd_sample, ("--interval", {"type": float, "default": 2.0}))
    add("vllm-gen", cmd_vllm_gen, ("--url", {"required": True}), ("--model", {"required": True}), ("--rows", {"required": True}), ("--n", {"type": int, "default": 20}), ("--max-tokens", {"type": int, "default": 1024}))
    s = add("render-config", cmd_render_config, ("--template", {}), ("--set", {"action": "append", "default": []}))
    f = lambda t: {"type": t}
    add("collect-sft", cmd_collect_sft, ("--out-dir", {"required": True}), ("--gpu-csv", {}), ("--rows", f(int)), ("--startup-s", f(float)), ("--save-s", f(float)), ("--train-wall-s", f(float)), ("--reload-json", {}), ("--reload-flags", {}), ("--reload-load-s", f(float)))
    add("collect-sp", cmd_collect_sp, ("--out-dir", {"required": True}), ("--gpu-csv", {}), ("--startup-s", f(float)), ("--train-wall-s", f(float)), ("--steps-per-update", {"type": int, "default": 2}), ("--ckpt-step", {"type": int, "default": 4}))
    add("merge", cmd_merge, ("--json", {"nargs": "*", "default": []}), ("--kv", {"nargs": "*", "default": []}))
    add("collect-resume", cmd_collect_resume, ("--out-dir", {"required": True}), ("--sp-metrics", {"required": True}), ("--log", {}), ("--resume-global-step", f(int)), ("--full-state-save-s", f(float)), ("--resume-step", {"type": int, "default": 4}), ("--steps-per-update", {"type": int, "default": 2}))
    add("full-states", cmd_full_states, ("--dir", {"required": True}), ("--halo-dir", {"required": True}), ("--print-latest", {"action": "store_true"}))
    add("collect-preempt", cmd_collect_preempt, ("--dir", {"required": True}), ("--run", {"required": True}), ("--first-step", {"type": int, "default": 2}), ("--every", {"type": int, "default": 2}), ("--final-step", {"type": int, "default": 6}))
    add("collect-q", cmd_collect_q, ("--out-dir", {"required": True}), ("--gpu-csv", {}), ("--startup-s", f(float)), ("--train-wall-s", f(float)), ("--rows-per-step", {"type": int, "default": 256}), ("--opt-steps-per-update", {"type": int, "default": 1}))
    add("collect-eval", cmd_collect_eval, ("--eval-dir", {"required": True}), ("--serve-s", f(float)), ("--games-s", f(float)), ("--games", {"type": int, "default": 40}))
    a = p.parse_args(argv); return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
