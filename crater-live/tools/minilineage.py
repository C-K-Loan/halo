#!/usr/bin/env python3
"""minilineage the END-TO-END MINI LINEAGE T2 -> T2_gate -> T4 T6/T8 dropped with the question branch; their code below stays on disk, unused) through the REAL queue runner (tools/queue_runner.py, no fork) and the REAL hand-overs
(tools/train_stage.sh: parent weights = latest ckpt/checkpoint-* of the parent stage dir), on ONE 2-GPU container. Stdlib only. NOT RUN by its author; needs the author's explicit go.

  minilineage.py stage --stage T4_selfplay --kind rl --tpl FILE --stage-dir D --workdir W [--parent PARENT_DIR] [--data F ...] [--set key=json ...] [--kill-resume auto|yes|no]
        queue stage body: renders the template with the smoke overrides (--set; they live in results/configs/lineage_queue_minilineage.yaml so they are visible and part of the
        spec hash), runs the real train_stage.sh (T4 optionally SIGKILLed after its first verified full state and resumed), then writes D/mini_metrics.json + D/mini_verdict.json
        (+ D/phases.json) and exits 0 only on PASS (fail-fast: the queue has max_attempts 1).
  minilineage.py gate  --stage T2_gate --stage-dir D --workdir W --parent T2_DIR [--games 8 --rounds 6]
        tiny validity check: check-format, vLLM start on the T2 weights (= the reload), a smoke generation, N eval-map games (ids T1..T8 x e01.., seed guard), report.json.
  minilineage.py slice --stage T2_evalslice --stage-dir D --workdir W --parent T2_DIR [--transfer-limit 50] transfer slice on the private items (same rented_eval.sh serve + transfer)
  minilineage.py proof --stage T2_uploadproof --stage-dir D --workdir W --parent T2_DIR [--no-upload] upload proof to a PRIVATE test repo + pull + vLLM load of the pulled copy + copy-off pack/verify
  minilineage.py budget                 time-budget table with RANGES (min), cost and caps
External commands go through CRATER_MINI_CMD_<NAME> (TRAIN_STAGE, SERVE, HELPER, GAMES) so the CPU tests can swap in stubs; production never sets them."""
import argparse, glob, json, os, shlex, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import smoke_helpers as H, smoke_checks as K

RATE = 4.75                       # USD per GPU-hour (Modal H100 4.29 + CPU/memory share 0.44, the rescaler default)
GPUS = 2                          # the container bills BOTH GPUs for the whole wall, whatever a stage uses
MINI = dict(max_usd=13.0, max_minutes=80.0, timeout_s=90 * 60,   # T6/T8 dropped: was 20 USD / 120 min / timeout 130; now 13 USD / 80 min / timeout 90 (same margin over the likely case: 53 min with kill-resume, cap = 1.5 x likely)   # LOCAL hard cap (modal_session.py) and the Modal function timeout. RAISED from 15 USD / 90 min (+ transfer slice, upload proof, copy-off proof): NEEDS the author's go for the new cap
            queue_usd_cap=12.0,   # in-container queue_runner cap (second layer): 12 / 9.5 USD/h = 76 min
            stages=["T2_sft", "T2_gate", "T4_selfplay", "T2_evalslice", "T2_uploadproof"],
            budget_min={"T2_sft": 15, "T2_gate": 20, "T4_selfplay": 45, "T2_evalslice": 20, "T2_uploadproof": 35},   # AUTHORISED max_hours per stage (a stage over its budget is killed, STOP, FAIL)
            kill_skip_after_min=30.0)
# T4-ONLY plan: the REAL T2 final model is the parent (already on the Volume), no mini T2 / gate: 2 updates + kill-resume + small upload proof
PLANS = {"full": dict(config="lineage_queue_minilineage.yaml", stages=MINI["stages"], budget_min=MINI["budget_min"]),
         "t4only": dict(config="lineage_queue_minilineage_t4.yaml", stages=["T4_selfplay", "T4_uploadsmall"], budget_min={"T4_selfplay": 45, "T4_uploadsmall": 5})}  # kill-and-resume is skipped when T4 starts later than this after the queue started (time budget)

# ---- time budget table: (stage, phase, lo, likely, hi) minutes. JUDGEMENT from numbers, NOT measured; session 1 replaces it. ---------------------------
SETUP = [("setup", "image pull to the GPU host (45 GB hopper + vLLM layers; billing UNKNOWN, treated as billed)", 3, 5, 10),
         ("setup", "container start + Volume mount + volume.reload", 0.5, 0.7, 1),
         ("setup", "7.7 GB base weights HF -> Volume (CPU function fetch_base, done BEFORE, not GPU time)", 3, 5, 8)]
PHASES = [("queue", "queue start, AUTHORISED, first stage", 0.3, 0.5, 1),
          ("T2_sft", "prestep (config copy, env.json, snapshot, pip freeze)", 0.3, 0.5, 1),
          ("T2_sft", "model load 7.7 GB from the Volume + trainer init + tokenise 3,885 rows", 1.5, 2.2, 4),
          ("T2_sft", "2 SFT steps (batch 32, ~100k tokens each; first step has warm-up)", 1.5, 2.3, 4),
          ("T2_sft", "weights save 7.7 GB (max_steps 21, save_steps 10: saves at 10, 20 and final 21)", 0.2, 0.5, 1.5),
          ("T2_gate", "REAL rented_eval.sh gate stage check_format + tokenizer copy", 0.1, 0.15, 0.3),
          ("T2_gate", "vLLM start on the T2 weights (cold torch.compile + 7.7 GB read) = the reload", 3, 4, 6),
          ("T2_gate", "smoke generation + 8 games, rounds capped at 6 (T1..T8 x e01)", 1.7, 3, 5.5),
          ("T2_gate", "stop server, GPU memory free", 0.2, 0.3, 0.5),
          ("T4_selfplay", "prestep", 0.3, 0.5, 1),
          ("T4_selfplay", "vLLM start #1 (compile cache warm from the gate)", 1.5, 2.2, 4),
          ("T4_selfplay", "trainer init: model load, NCCL group, first forced weight push", 2, 3, 4.5),
          ("T4_selfplay", "update 1 (= optimizer steps 1-2): rollout (64 moves) + train (64 rows x 2 iterations) + weight sync", 2.2, 4.5, 7.8),
          ("T4_selfplay", "full state save #1 (31 GB optimizer + 7.7 GB weights, rolling every 2 steps = every update)", 0.7, 1.4, 3),
          ("T4_selfplay", "update 2: rollout + train + sync", 2.2, 4.5, 7.8),
          ("T4_selfplay", "full state save #2 (at step 4 = update 2, rolling demotes #1)", 0.7, 1.4, 3),
          ("T4_selfplay", "KILL-RESUME extra: kill + GPU free, vLLM start #2, trainer init + 31 GB resume load (update 1 is NOT repeated)", 4.2, 6.5, 10),
          ("T2_evalslice", "vLLM start on the T2 weights (compile cache warm) + smoke", 1.5, 2.5, 5),   # transfer slice, private items from the private Volume
          ("T2_evalslice", "transfer slice: 50 items (cap 4096 tokens, concurrency 128) + grade + report", 1, 2, 5),
          ("T2_evalslice", "stop server, GPU memory free", 0.2, 0.3, 0.5),
          ("T2_uploadproof", "UPLOAD 7.7 GB to the PRIVATE test repo (unmeasured: 100-300 MB/s = 0.5-1.3 min; the plan allows 3-10 min incl. retries) + verify (list + sha256)", 1, 4, 10),
          ("T2_uploadproof", "pull the copy back (hf download / snapshot_download) + verify sha256", 1, 3, 6),
          ("T2_uploadproof", "vLLM loads the PULLED copy + smoke generation (= the gpuhost-path format proof), stop", 2, 3.5, 6),
          ("T2_uploadproof", "copy-off pack of the T2 stage dir (small files) + tar/manifest verify", 0.1, 0.2, 0.5)]


def budget_totals(kill=True):
    rows = [p for p in PHASES if kill or "KILL-RESUME" not in p[1]]
    lo, mid, hi = (sum(p[i] for p in rows) for i in (2, 3, 4))
    return {"lo": lo, "likely": mid, "hi": hi, "usd_lo": lo / 60 * RATE * GPUS, "usd_likely": mid / 60 * RATE * GPUS, "usd_hi": hi / 60 * RATE * GPUS}


def cmd_budget(a):
    print(f"{'stage':13}{'phase':96}{'lo':>6}{'likely':>8}{'hi':>6}  (minutes of container time; setup rows listed apart)")
    for s, ph, lo, mid, hi in SETUP + PHASES: print(f"{s:13}{ph[:94]:96}{lo:>6}{mid:>8}{hi:>6}")
    for kill in (False, True):
        t = budget_totals(kill); print(f"TOTAL in-container {'with' if kill else 'without'} kill-resume: {t['lo']:.0f} / {t['likely']:.0f} / {t['hi']:.0f} min = {t['usd_lo']:.1f} / {t['usd_likely']:.1f} / {t['usd_hi']:.1f} USD at {GPUS} x {RATE} = {GPUS*RATE:.2f} USD/h")
    print(f"HARD CAP {MINI['max_usd']} USD / {MINI['max_minutes']:.0f} min (local runner, kills `modal run`) = {MINI['max_minutes']/60*RATE*GPUS:.2f} USD at the time cap; in-container queue cap {MINI['queue_usd_cap']} USD; "
          f"stage budgets (min) {MINI['budget_min']}")
    return 0


# ---- helpers --------------------------------------------------------------------------------------------------------------------------------------------------------
def prefix(name, default):
    v = os.environ.get("CRATER_MINI_CMD_" + name); return shlex.split(v) if v else default


def now(): return time.time()
def jwrite(p, o): os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); tmp = p + ".tmp"; json.dump(o, open(tmp, "w"), indent=1, default=str); os.replace(tmp, p)
def jread(p, d=None):
    try: return json.load(open(p))
    except (OSError, ValueError): return d


def killpg(pid, sig):
    try: os.killpg(pid, sig)
    except (OSError, ProcessLookupError): pass


def kill_decision(mode, workdir, skip_after_min, t_now=None):
    """-> (do_kill, reason). mode yes|no|auto; auto skips when T4 starts more than skip_after_min after the queue's first stage began (time budget)."""
    if mode == "no": return False, "kill-resume off (--kill-resume no)"
    if mode == "yes": return True, "kill-resume forced (--kill-resume yes)"
    t0 = os.path.join(workdir, "queue_t0"); t_now = t_now if t_now is not None else now()
    if not os.path.exists(t0): return True, "auto: no queue_t0 recorded, assuming on time"
    el = (t_now - float(open(t0).read().strip())) / 60
    return (el <= skip_after_min), f"auto: {el:.1f} min since the queue started, limit {skip_after_min:.0f} min -> {'run' if el <= skip_after_min else 'SKIP'} the kill-and-resume"


def mark_queue_t0(workdir):
    p = os.path.join(workdir, "queue_t0")
    if not os.path.exists(p): os.makedirs(workdir, exist_ok=True); open(p, "w").write(f"{now():.1f}")


def wait_gpus_free(timeout=60.0, thresh_mib=2000):
    """After a kill: nvidia-smi memory.used below thresh on every GPU (no nvidia-smi = nothing to wait for)."""
    t0 = now()
    while now() - t0 < timeout:
        v = H.sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
        if not v or all(int(x) < thresh_mib for x in v.split()): return round(now() - t0, 1)
        time.sleep(2)
    return None


class Children:
    """Child process groups of a stage; the queue kills only the wrapper's group, so SIGTERM here takes the children down (STOP / cap / max_hours)."""
    def __init__(self): self.pids = []; signal.signal(signal.SIGTERM, self.on_term)
    def add(self, p): self.pids.append(p.pid); return p
    def kill_all(self, sig=signal.SIGTERM):
        for pid in self.pids: killpg(pid, sig)
    def on_term(self, signum, frame):
        self.kill_all(signal.SIGTERM); time.sleep(2); self.kill_all(signal.SIGKILL); os._exit(128 + signum)


def run_attempt(children, argv, env, log_path, label):
    log = open(log_path, "a"); log.write(f"\n=== attempt {label} {time.strftime('%FT%TZ', time.gmtime())}\n"); log.flush()
    return children.add(subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))


def phase_from_log(path, key):
    try: txt = open(path, errors="replace").read()
    except OSError: return None
    import re
    m = re.findall(rf"\[phase\] .*?{key}=([0-9.]+)", txt); return float(m[-1]) if m else None


def write_span_s(d):
    """Seconds the files of a checkpoint dir took to be written: newest mtime - oldest mtime (sequential synchronous saves: an approximation, UNVERIFIED on a Volume)."""
    ts = [os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs] if os.path.isdir(d) else []
    return round(max(ts) - min(ts), 1) if len(ts) > 1 else None


def ckpts(ck): return sorted(glob.glob(os.path.join(ck, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]) if p.rsplit("-", 1)[1].isdigit() else 0)
def listdir(p): return sorted(os.listdir(p)) if os.path.isdir(p) else []


# ---- verdicts ---------------------------------------------------------------------------------------------------------------------------------------------------------
def checks_for(stage, kind, m):
    """Hard checks use only file-system facts and the trainer state; log-key guesses (rollout/sync seconds, kl, family keys) are soft: the mini lineage is about the hand-overs and the pipes."""
    c = K._c
    out = [c("stage command exit 0", m.get("rc") == 0, m.get("rc")),
           c("provenance written (prestep: config.yaml + sha, env.json, datasets.sha256)", m.get("provenance_ok") is True, m.get("provenance_files")),
           c("FINAL_PATH points at an existing checkpoint with weights", m.get("final_has_weights") is True, m.get("final_path")),
           c("global_step == max_steps (%s)" % m.get("max_steps"), m.get("global_step") == m.get("max_steps") and m.get("max_steps"), m.get("global_step")),
           c("loss logged and finite (or rows logged)", m.get("loss_finite") in (True, None), m.get("loss_finite"), hard=False),
           c("run tables written (updates.jsonl / persample)", (m.get("persample_rows") or 0) > 0 or m.get("updates_jsonl") is True, m.get("persample_rows"), hard=False),
           c("peak GPU memory measured", (m.get("peak_mem_gb") or 0) > 0, m.get("peak_mem_gb"), hard=False)]
    if kind == "sft":
        out += [c("SFT step seconds measured", (m.get("sec_per_step_median") or 0) > 0, m.get("sec_per_step_median"), hard=False),
                c("weights-only checkpoint (safetensors, no optimizer)", m.get("final_weights_only") is True, m.get("final_files"))]
        return out
    out += [c("full state at the final step (optimizer + rng + weights)", m.get("fullstate_ok") is True, m.get("fullstate_files")),
            c("full-state manifest verifies (halo verify_full_state)", m.get("fullstate_verified") is True, m.get("fullstate_verify_msg")),
            c("moves/rows as configured exactly moves_per_update KEPT per update, from updates.jsonl; full-size 128 run: must be measured and equal)", (m.get("rows_ok") is True) if m.get("moves_per_update_cfg") == 128 else (m.get("rows_ok") is not False), m.get("rows_note"), hard=m.get("moves_per_update_cfg") == 128),
            c("kept cut-off replies carry the invalid reward -1.5 (trained, not dropped)", m.get("kept_cutoff_all_invalid_reward") is not False, {"cutoff_rows": m.get("kept_cutoff_rows"), "invalid_rows": m.get("kept_invalid_reward_rows"), "kept_rows": m.get("kept_rows")}, hard=stage == "T4_selfplay"),
            c("weight sync seconds measured", m.get("sync_s") is not None, m.get("sync_s"), hard=False),
            c("rollout and train seconds measured", bool(m.get("rollout_s")) and bool(m.get("train_s")), None, hard=False)]
    if stage in ("T4_selfplay", "T8_selfplay"):
        out += [c("map seeds unique across updates", m.get("map_seeds_unique") is not False, m.get("n_map_seeds")),
                c("invalid share measured", m.get("invalid_share") is not None, m.get("invalid_share"), hard=False)]
    if stage == "T4_selfplay":
        out += [c("rolling: the first full state (update 1) was demoted (weights kept, optimizer gone)", m.get("rolling_demoted") is True, m.get("ckpt1_files"))]
    if stage == "T6_question":
        out += [c("kl_ref at update 1 ~ 0 (< 1e-3)", m.get("kl_update1") is not None and abs(m["kl_update1"]) < 1e-3, m.get("kl_update1"), hard=False),
                c("per-family accuracy keys present", len(m.get("family_keys") or []) >= 1, m.get("family_keys"), hard=False)]
    kr = m.get("kill_resume")
    if kr and kr.get("ran"):
        out += [c("kill-resume: a verified full state existed when the SIGKILL fired", kr.get("verified_before_kill") is True, kr.get("state")),
                c("kill-resume: attempt B started from that state (RESUME_FROM) and finished", kr.get("rc_b") == 0, kr.get("rc_b")),
                c("kill-resume: global_step continued %s -> %s (no restart from 0)" % (m.get("first_state_step"), m.get("max_steps")), kr.get("final_global_step") == m.get("max_steps") and m.get("max_steps"), kr.get("final_global_step")),
                c("kill-resume: no warm restart of the optimizer (no reinit/missing message in log B)", kr.get("optimizer_msg_clean") is True, kr.get("optimizer_msg"), hard=False)]
    return out


def verdict(stage, kind, m):
    cs = checks_for(stage, kind, m); return {"verdict": "PASS" if all(x["ok"] or not x["hard"] for x in cs) else "FAIL", "checks": cs}


# ---- stage ------------------------------------------------------------------------------------------------------------------------------------------------------------
def render(tpl, out, sets):
    argv = ["render-config", "--template", tpl, "--out", out]
    for kv in sets: argv += ["--set", kv]
    return H.main(argv)


def setval(sets, key, d=None):
    for kv in sets:
        k, v = kv.split("=", 1)
        if k == key:
            try: return json.loads(v)
            except ValueError: return v
    return d


def collect(stage, kind, D, sets, train_wall_s, gpu_csv):
    run = D; ck = os.path.join(D, "ckpt"); tmp = os.path.join(D, "collect.json"); m = {}
    if kind == "sft":
        H.main(["collect-sft", "--out-dir", ck, "--gpu-csv", gpu_csv, "--train-wall-s", str(train_wall_s), "--out", tmp]); m = jread(tmp, {})
        sps = [r for r in H.log_rows(D) if "loss" in r]; steps = [H.pick(r, ["step_time", "t_step", "time/step", "phase_time/step", "train/step_time"]) for r in sps]; steps = [x for x in steps if x]
        if len(steps) >= 2: m["sec_per_step_median"] = steps[-1]; m["sec_per_step_from"] = "last step only (2-step mini: the first step carries warm-up)"; m["first_step_s"] = steps[0]
    else:
        geo = setval(sets, "gradient_accumulation_steps", 16); extra = ["--rows-per-step", str(16 * geo)] if stage == "T6_question" else []   # micro-batch 16 kept, only GA is reduced
        H.main(["collect-q" if stage == "T6_question" else "collect-sp", "--out-dir", run, "--gpu-csv", gpu_csv, "--train-wall-s", str(train_wall_s), "--out", tmp, *extra]); m = jread(tmp, {})
        rolling = H._rolling(os.environ.get("HALO_DIR", (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(CRATER, "..", "halo-private"))))
        fin = ckpts(ck)[-1] if ckpts(ck) else None
        ok, msg = rolling.verify_full_state(fin) if fin else (False, "no checkpoint")
        m["fullstate_verified"] = bool(ok); m["fullstate_verify_msg"] = msg
        first = int(setval(sets, "full_state_every", 1) or 1); m["first_state_step"] = first                       # the FIRST rolling state is at global_step = full_state_every (T4: step 2 = update 1), not step 1
        c1 = os.path.join(ck, "checkpoint-%d" % first); m["ckpt1_files"] = listdir(c1)
        m["rolling_demoted"] = os.path.isdir(c1) and "optimizer.pt" not in listdir(c1) and any(f.endswith(".safetensors") for f in listdir(c1))
        mpu = setval(sets, "moves_per_update"); m["moves_per_update_cfg"] = mpu
        if mpu and m.get("moves_kept"): m["rows_ok"] = all(x == mpu for x in m["moves_kept"] if x is not None); m["rows_note"] = {"moves_per_update": mpu, "moves_kept": m["moves_kept"]}
        if stage == "T6_question":
            m["rows_note"] = {"rows_per_step": 16 * geo, "questions_per_update": 16 * geo // 8}
        try:   # what the KEPT rows look like: invalid (offender -1.5) rows are trained rows; a reply cut at max tokens must carry the invalid reward (never dropped by mask_truncated_completions)
            rows = []
            for pth in [os.path.join(D, "metrics", "persample.jsonl"), os.path.join(D, "persample.jsonl")] + sorted(glob.glob(os.path.join(D, "persample", "*.jsonl"))):
                if os.path.isfile(pth): rows = [json.loads(l) for l in open(pth) if l.strip()]; break
            rows = [r for r in rows if "reward" in r and "reply_tokens" in r]
            if rows:
                mt = int(setval(sets, "rollout_max_tokens", 4096) or 4096); cut = [r for r in rows if r["reply_tokens"] >= mt]
                m["kept_rows"] = len(rows); m["kept_invalid_reward_rows"] = sum(abs(r["reward"] + 1.5) < 1e-9 for r in rows); m["kept_cutoff_rows"] = len(cut)
                m["kept_cutoff_all_invalid_reward"] = all(abs(r["reward"] + 1.5) < 1e-9 for r in cut); m["kept_invalid_share"] = round(m["kept_invalid_reward_rows"] / len(rows), 4); m["kept_cutoff_share"] = round(len(cut) / len(rows), 4)
                m["kept_reply_tokens_median"] = sorted(r["reply_tokens"] for r in rows)[len(rows) // 2]
        except Exception as e: m["kept_rows_error"] = f"{type(e).__name__}: {e}"
    ts = H.trainer_state(ck); m["global_step"] = ts.get("global_step") or m.get("steps"); m["max_steps"] = setval(sets, "max_steps")
    fin = ckpts(ck)[-1] if ckpts(ck) else None; m["final_files"] = listdir(fin) if fin else []
    if kind == "rl": m["fullstate_files"] = m["final_files"]; m["fullstate_ok"] = "optimizer.pt" in m["final_files"] and any(f.startswith("rng_state") for f in m["final_files"]) and "full_state_manifest.json" in m["final_files"]
    m["final_has_weights"] = bool(fin) and any(f.endswith(".safetensors") for f in m["final_files"]); m["final_weights_only"] = m["final_has_weights"] and "optimizer.pt" not in m["final_files"]
    m["updates_jsonl"] = os.path.exists(os.path.join(D, "log", "updates.jsonl")) or os.path.exists(os.path.join(D, "updates.jsonl"))
    prov = listdir(os.path.join(D, "provenance")); m["provenance_files"] = prov; m["provenance_ok"] = all(x in prov for x in ("config.yaml", "config.sha256", "env.json", "datasets.sha256", "PRESTEP_OK"))
    m["final_path"] = open(os.path.join(D, "FINAL_PATH")).read().strip() if os.path.exists(os.path.join(D, "FINAL_PATH")) else None
    if m["final_path"] and not os.path.isdir(m["final_path"]): m["final_has_weights"] = False
    return m


def phases_of(stage, D, m, attempt_logs):
    pt = jread(os.path.join(D, "phase_times.json"), {}) or {}
    ph = {"prestep_s": pt.get("prestep_s"), "vllm_start_s": pt.get("vllm_start_s") or phase_from_log(attempt_logs[-1], "vllm_start_s") if attempt_logs else None,
          "trainer_wall_s": pt.get("trainer_wall_s"), "startup_s": m.get("startup_s"), "rollout_s": m.get("rollout_s"), "train_s": m.get("train_s"), "sync_s": m.get("sync_s"), "update_s": m.get("update_s"),
          "weights_save_span_s": None, "fullstate_save_span_s": None, "first_step_s": m.get("first_step_s"), "sec_per_step_median": m.get("sec_per_step_median")}
    ck = os.path.join(D, "ckpt"); cs = ckpts(ck)
    if cs: ph["fullstate_save_span_s" if "optimizer.pt" in listdir(cs[-1]) else "weights_save_span_s"] = write_span_s(cs[-1])
    if len(attempt_logs) > 1: ph["vllm_start_s_attempt_A"] = phase_from_log(attempt_logs[0], "vllm_start_s")
    return ph


def cmd_stage(a):
    D = os.path.abspath(a.stage_dir); W = os.path.abspath(a.workdir); os.makedirs(D, exist_ok=True); mark_queue_t0(W); t_stage = now()
    tpl_out = os.path.join(D, "tpl.yaml")
    if render(a.tpl, tpl_out, a.set) != 0: print("render-config failed (unfilled placeholder?)", file=sys.stderr); return 2
    pfmt = None
    if a.parent and a.kind == "rl":   # hand-over check (what the real queue's gate does between stages): the parent checkpoint must be servable by train_stage.sh's vLLM start (config + tokenizer; copied from the base if missing)
        pcs = ckpts(os.path.join(a.parent, "ckpt"))
        if not pcs: print(f"[minilineage] no parent checkpoint under {a.parent}/ckpt", file=sys.stderr); return 2
        r = subprocess.run(prefix("HELPER", [sys.executable, "-I", os.path.join(HERE, "rented_eval_helper.py")]) + ["check-format", "--weights", pcs[-1], "--base", os.environ.get("CRATER_MINI_BASE", "/mnt/crater/base"), "--copy-tokenizer"], capture_output=True, text=True)
        pfmt = dict((jread_str(r.stdout) or {}), rc=r.returncode, parent_ckpt=pcs[-1]); print(f"[minilineage] parent {pcs[-1]}: format {pfmt.get('format')} copied {pfmt.get('copied')} rc {r.returncode}", flush=True)
        if r.returncode != 0: print(r.stdout[-600:], r.stderr[-300:], file=sys.stderr); return 2
    gpu_csv = os.path.join(D, "gpu.csv"); [os.remove(p) for p in (gpu_csv, gpu_csv + ".stop") if os.path.exists(p)]
    children = Children(); sampler = children.add(subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "smoke_helpers.py"), "sample", "--out", gpu_csv, "--interval", "2"], start_new_session=True,
                                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    ts = prefix("TRAIN_STAGE", ["bash", os.path.join(HERE, "train_stage.sh")])
    argv = ts + [a.kind, a.stage, tpl_out, D, a.parent or "-", *a.data]
    env = dict(os.environ); logs = []; rc = 0; kr = {"ran": False}
    do_kill, why = kill_decision(a.kill_resume, W, a.kill_skip_after_min) if a.kill_after_first_state else (False, "no kill-resume for this stage")
    print(f"[minilineage] {a.stage}: {why}", flush=True); kr["decision"] = why
    t_train = now()
    if do_kill:
        halo = os.environ.get("HALO_DIR", (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(CRATER, "..", "halo-private"))); rolling = H._rolling(halo); ck = os.path.join(D, "ckpt")
        logA = os.path.join(D, "attempt_A.log"); logs.append(logA); pa = run_attempt(children, argv, env, logA, "A (to be SIGKILLed after the first verified full state)"); state = None
        while pa.poll() is None:
            time.sleep(1.0); state = rolling.latest_verified_full_state(ck) if os.path.isdir(ck) else None
            if state: break
        kr.update(ran=True, state=state, verified_before_kill=bool(state))
        if state:
            kr["t_killed_after_s"] = round(now() - t_train, 1); killpg(pa.pid, signal.SIGKILL)   # a preemption: no grace
            if os.environ.get("CRATER_MODAL"):   # engine-core children may have left the group (container only); also Ray daemons/actors + the torchrun trainer, which kept the weight-transfer group port (51216) bound: attempt B died "Address already in use"
                for pat in ("vllm", "ray::", "raylet", "gcs_server", "torchrun", "grpo/environmental.py", "EnvironmentActor"): subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)
                time.sleep(8)
            try: pa.wait(timeout=30)
            except subprocess.TimeoutExpired: pass
            kr["gpu_free_wait_s"] = wait_gpus_free(); print(f"[minilineage] SIGKILL after the first verified full state {state}; resuming", flush=True)
            logB = os.path.join(D, "attempt_B.log"); logs.append(logB); envB = dict(env, RESUME_FROM=state); pb = run_attempt(children, argv, envB, logB, "B (RESUME_FROM)"); rc = pb.wait(); kr["rc_b"] = rc
            txt = open(logB, errors="replace").read() if os.path.exists(logB) else ""; import re
            bad = re.search(r"optimizer.*(not found|reinit|missing|fresh)", txt, re.I); kr.update(optimizer_msg_clean=not bad, optimizer_msg=bad.group(0) if bad else None)
            kr["final_global_step"] = H.trainer_state(ck).get("global_step")
        else: rc = pa.returncode if pa.returncode is not None else 1; kr["error"] = "attempt A ended before any verified full state"; print("[minilineage] " + kr["error"], flush=True)
    else:
        log1 = os.path.join(D, "train.log"); logs.append(log1); rc = run_attempt(children, argv, env, log1, "1").wait()
    train_wall = round(now() - t_train, 1)
    open(gpu_csv + ".stop", "w").write("x")
    try: sampler.wait(timeout=10)
    except subprocess.TimeoutExpired: killpg(sampler.pid, signal.SIGKILL)
    sets = a.set; m = {"stage": a.stage, "rc": rc, "train_wall_s": train_wall, "stage_wall_s": round(now() - t_stage, 1), "kill_resume": kr, "overrides": sets, "parent": a.parent, "parent_format": pfmt}
    if rc == 0 or ckpts(os.path.join(D, "ckpt")): m.update(collect(a.stage, a.kind, D, sets, train_wall, gpu_csv)); m["rc"] = rc
    m["phases"] = phases_of(a.stage, D, m, logs); jwrite(os.path.join(D, "phases.json"), m["phases"])
    m["profile"] = jread(os.path.join(D, "profile", "stage.json"))   # written by train_stage.sh (None when CRATER_PROFILE=0)
    v = verdict(a.stage, a.kind, m); m["verdict"] = v["verdict"]
    jwrite(os.path.join(D, "mini_metrics.json"), m); jwrite(os.path.join(D, "mini_verdict.json"), v)
    print(f"[minilineage] {a.stage} {v['verdict']}: " + "; ".join(x["name"] for x in v["checks"] if x["hard"] and not x["ok"]), flush=True)
    return 0 if v["verdict"] == "PASS" and rc == 0 else 1


# ---- gate -------------------------------------------------------------------------------------------------------------------------------------------------------------
def http_ok(url):
    import urllib.request
    try: urllib.request.urlopen(url, timeout=5); return True
    except Exception: return False


def rented_cmd(): return prefix("RENTED_EVAL", ["bash", os.path.join(HERE, "rented_eval.sh")])


def rented_env(D, port, gpu=None):
    """ the container layout of rented_eval.sh (same variables modal_app.RENTED_ENV sets for the REAL gate/eval stages)."""
    e = dict(os.environ, CRATER_DIR=os.environ.get("CRATER_DIR", CRATER), VLLM_CMD=os.environ.get("VLLM_CMD", "vllm serve"), CLIENT_PY=os.environ.get("CLIENT_PY", sys.executable), HF_CLI=os.environ.get("HF_CLI", "hf"),
             EVAL_OUT=os.path.join(D, "results"), FRESH_ON_GATE_FAIL="1", KILL_SERVER_ON_EXIT="1", PORT=str(port), GPU_UTIL="0.85", MAX_SEQS="64", CUDA_VISIBLE_DEVICES=gpu or os.environ.get("CRATER_MINI_SERVER_GPU", "0"))
    return e


def run_rented(D, weights, base, tag, port, args, stages, log_name, extra_env=None):
    """THE REAL rented_eval.sh (same script, same thresholds machinery as T2_gate/T6_gate on Modal), only the game count / rounds are parameters. -> (rc, stdout)."""
    cmd = [*rented_cmd(), "--no-setup", "--root", os.path.join(D, "eval"), "--weights", weights, "--base-weights", base, "--tag", tag, "--hf-cache", os.environ.get("HF_HOME", os.path.join(D, "hf")), "--port", str(port), *args, *stages]
    with open(os.path.join(D, log_name), "a") as lg:
        r = subprocess.run(cmd, env=dict(rented_env(D, port), **(extra_env or {})), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); lg.write(r.stdout)
    return r.returncode, r.stdout


def served_s(out):
    import re
    m = re.search(r"healthy after (\d+)s", out); return float(m.group(1)) if m else None


def cmd_gate(a):
    """ the mini gate IS the real gate stage: rented_eval.sh check_format serve games gate stop-server --light N --rounds R --two-stage (stage 2 = N games). A 2-step model is expected to FAIL the real thresholds; PASS or FAIL
    both prove the path (paths, serve, games, report, thresholds machinery, verdict file). Hard failures = the machinery did not run."""
    D = os.path.abspath(a.stage_dir); W = os.path.abspath(a.workdir); os.makedirs(D, exist_ok=True); mark_queue_t0(W)
    weights = a.weights or open(os.path.join(a.parent, "FINAL_PATH")).read().strip(); tag = f"mini-{a.stage}"; t0 = now(); m = {"stage": a.stage, "weights": weights, "games_asked": a.games, "rounds": a.rounds, "via": "rented_eval.sh (the real gate code path)"}
    rc, out = run_rented(D, weights, a.base, tag, a.port, ["--light", str(a.games), "--rounds", str(a.rounds), "--stage2-games", str(a.games), "--two-stage"], ["check_format", "serve", "games", "gate", "stop-server"], "rented_gate.log")
    if os.environ.get("CRATER_MODAL"): subprocess.run(["pkill", "-9", "-f", "vllm"], capture_output=True)
    m["rc"] = rc; m["serve_s"] = served_s(out); m["games_s"] = round(now() - t0 - (m["serve_s"] or 0), 1); run_dir = os.path.join(D, "results", "crater15_eval_runs", tag + "-light")
    rep = jread(os.path.join(run_dir, "report.json"), {}) or {}; gv = jread(os.path.join(run_dir, "gate_verdict.json")); sm = jread(os.path.join(D, "eval", "smoke.json"))
    m["report"] = {k: rep.get(k) for k in ("games_finished", "games_expected", "calls", "valid_share", "cut_share", "mean_tokens_out")}; m["real_gate"] = gv; m["smoke"] = sm; m["tail"] = out[-600:] if (gv is None) else None
    m["gpu_free_wait_s"] = wait_gpus_free(); c = K._c; soft = bool(getattr(a, "valid_share_soft", False)); m["valid_share_soft"] = soft
    cs = [c("rented_eval.sh served the T2 weights (check_format + vllm start = the reload)", m["serve_s"] is not None and (sm or {}).get("ok") is True, m.get("tail") or sm),
          c("smoke generation non-empty", (sm or {}).get("ok") is True, sm),
          c("all asked games finished", bool(rep) and rep.get("games_finished") == rep.get("games_expected") == a.games, m["report"]),
          c("calls made" if soft else "calls made and some valid replies (valid_share > 0)", (rep.get("calls") or 0) > 0 and (soft or (rep.get("valid_share") or 0) > 0), rep.get("valid_share")),
          c("valid_share RECORDED (smoke-only: PASS/FAIL of the real thresholds does not stop the mini chain; the real gate keeps its hard stop)", True, {"valid_share": rep.get("valid_share"), "cut_share": rep.get("cut_share"), "gate_verdict": (gv or {}).get("verdict"), "fails": (gv or {}).get("fails")}, hard=False) if soft else c("(strict mode)", True, None, hard=False),
          c("server stopped cleanly (GPUs free after stop-server)", m["gpu_free_wait_s"] is not None, m["gpu_free_wait_s"]),
          c("the REAL gate verdict file was written (PASS or FAIL; thresholds machinery ran)", (gv or {}).get("verdict") in ("PASS", "FAIL"), gv),
          c("seconds measured (serve, games)", bool(m.get("serve_s")) and bool(m.get("games_s")), [m.get("serve_s"), m.get("games_s")], hard=False)]
    return finish_verdict(D, a.stage, m, cs, t0, {"vllm_start_s": m.get("serve_s"), "games_s": m.get("games_s")})


def finish_verdict(D, stage, m, cs, t0, phases):
    v = {"verdict": "PASS" if all(x["ok"] or not x["hard"] for x in cs) else "FAIL", "checks": cs}; m["verdict"] = v["verdict"]; m["wall_s"] = round(now() - t0, 1); phases = dict(phases, wall_s=m["wall_s"]); m["phases"] = phases
    jwrite(os.path.join(D, "mini_metrics.json"), m); jwrite(os.path.join(D, "mini_verdict.json"), v); jwrite(os.path.join(D, "phases.json"), phases)
    print(f"[minilineage] {stage} {v['verdict']}: " + "; ".join(x["name"] for x in cs if x["hard"] and not x["ok"]), flush=True)
    return 0 if v["verdict"] == "PASS" else 1


def cmd_slice(a):
    """ ONE real evaluation slice on Modal: the transfer evaluation (private items from the private Volume, --transfer-limit N items) on the T2 weights through the same rented_eval.sh serve + transfer stages. (The 8 games vs the bot are the T2_gate stage.)"""
    D = os.path.abspath(a.stage_dir); os.makedirs(D, exist_ok=True); weights = a.weights or open(os.path.join(a.parent, "FINAL_PATH")).read().strip(); tag = f"mini-{a.stage}"; t0 = now(); m = {"stage": a.stage, "weights": weights, "transfer_items_asked": a.transfer_limit, "private_items_dir": a.private_items}
    have = all(os.path.isfile(os.path.join(a.private_items, f)) for f in ("items_A.jsonl", "items_B.jsonl", "items_C.jsonl"))
    if not have: m["error"] = f"private transfer items missing in {a.private_items}: the author uploads them once with `modal volume put crater-private-items ...` (see tools/README.md)"
    rc, out = (1, "") if not have else run_rented(D, weights, a.base, tag, a.port, ["--seed", "20261217", "--transfer-limit", str(a.transfer_limit), "--private-items", a.private_items], ["check_format", "serve", "transfer", "stop-server"], "rented_slice.log")
    if os.environ.get("CRATER_MODAL"): subprocess.run(["pkill", "-9", "-f", "vllm"], capture_output=True)
    m["rc"] = rc; m["serve_s"] = served_s(out); m["transfer_s"] = round(now() - t0 - (m["serve_s"] or 0), 1); rep = jread(os.path.join(D, "results", "crater15_base_eval", "transfer", tag, "report.json"), {}) or {}
    m["report"] = {k: rep.get(k) for k in ("set", "items_done", "items_expected", "generations_done", "tokens_per_second")}; m["gpu_free_wait_s"] = wait_gpus_free(); c = K._c
    cs = [c("private transfer items present on the private Volume", have, m.get("error")),
          c("vLLM served the weights and the transfer client ran (rc 0)", rc == 0 and m["serve_s"] is not None, out[-400:] if rc else None),
          c("transfer slice graded: items_done == the asked N", rep.get("items_done") == a.transfer_limit, m["report"]),
          c("seconds measured", bool(m.get("serve_s")) and bool(m.get("transfer_s")), [m.get("serve_s"), m.get("transfer_s")], hard=False)]
    return finish_verdict(D, a.stage, m, cs, t0, {"vllm_start_s": m.get("serve_s"), "transfer_slice_s": m.get("transfer_s")})


def cmd_proof(a):
    """ UPLOAD PROOF + COPY-OFF PROOF on the T2 stage dir. 1) hf_upload.py proof: final weights -> PRIVATE test repo (never public), verify sizes + sha256, pull back, verify the pulled copy; upload_mb_s measured.
    2) vLLM loads the PULLED copy (rented_eval.sh check_format serve = load + smoke generation). 3) copy_off.py pack of the T2 stage dir + tar/manifest verify. --no-upload (the author's choice) = plan only (dry run)."""
    D = os.path.abspath(a.stage_dir); os.makedirs(D, exist_ok=True); t0 = now(); pdir = os.path.abspath(a.parent); m = {"stage": a.stage, "parent": pdir, "upload": not a.no_upload}; c = K._c
    hf = prefix("HFUPLOAD", [sys.executable, "-I", os.path.join(HERE, "hf_upload.py")]); pulled = os.path.join(D, "pulled")
    argv = hf + (["upload", "--dry-run"] if a.no_upload else ["proof", "--pull-dest", pulled]) + ["--stage", "T2_sft", "--stage-dir", pdir] + (["--owner", a.owner] if a.owner else [])
    r = subprocess.run(argv, capture_output=True, text=True); pr = jread_str(r.stdout) or {}; m["hf_rc"] = r.returncode; m["upload"] = {k: pr.get(k) for k in ("repo", "ok", "upload_s", "upload_bytes", "upload_mb_s", "verify_s", "proof", "problems", "dry_run")}; m["hf_tail"] = (r.stdout + r.stderr)[-500:] if r.returncode else None
    m["upload_mb_s"] = pr.get("upload_mb_s"); load_rc = None; m["load_s"] = None
    if not a.no_upload and r.returncode == 0:
        t1 = now(); load_rc, out = run_rented(D, pulled, a.base, f"mini-{a.stage}", a.port, [], ["check_format", "serve", "stop-server"], "rented_pulled_load.log"); m["load_s"] = served_s(out) or round(now() - t1, 1); m["load_rc"] = load_rc
        if os.environ.get("CRATER_MODAL"): subprocess.run(["pkill", "-9", "-f", "vllm"], capture_output=True)
    co = prefix("COPYOFF", [sys.executable, "-I", os.path.join(HERE, "copy_off.py")]); r2 = subprocess.run(co + ["pack", "--stage-dir", pdir], capture_output=True, text=True); m["copyoff_rc"] = r2.returncode
    mf = jread(os.path.join(pdir, "COPYOFF_MANIFEST.json"), {}) or {}; bad = ["no manifest"]
    if mf:
        sys.path.insert(0, HERE); import copy_off as CO
        bad = CO.verify_extract(os.path.join(pdir, mf["tar"]), mf["files"], mf["tar_sha256"], os.path.join(D, "copyoff_check"))
    m["copyoff"] = {"files": len(mf.get("files", {})), "problems": bad, "never_copied": mf.get("never_copied")}; m["gpu_free_wait_s"] = wait_gpus_free()
    cs = [c("upload proof: repo verified (sizes + sha256) after the upload and after the pull" if not a.no_upload else "upload dry run (no --upload-proof): plan only", r.returncode == 0 and (pr.get("ok") is True), m.get("hf_tail") or pr.get("problems")),
          c("upload_mb_s measured", a.no_upload or (pr.get("upload_mb_s") or 0) > 0, pr.get("upload_mb_s"), hard=False),
          c("vLLM loaded the PULLED copy (serve + smoke)", a.no_upload or load_rc == 0, load_rc),
          c("copy-off pack: tar + manifest verify, no weights inside", r2.returncode == 0 and not bad and not any(f.endswith((".safetensors", ".pt")) for f in mf.get("files", {})), m["copyoff"])]
    return finish_verdict(D, a.stage, m, cs, t0, {"upload_s": pr.get("upload_s"), "upload_mb_s": pr.get("upload_mb_s"), "pull_s": (pr.get("proof") or {}).get("pull_s"), "pulled_load_s": m.get("load_s")})


def cmd_smallproof(a):
    """ upload proof of ONE SMALL artifact (no 7.7 GB weights; the weights path is proven by session 1 + the real T2 upload): a few-KB JSON + the T4 stage's mini_metrics go to the PRIVATE test repo
    <owner>/crater-upload-test under smoke-small/<run>/, then the repo listing must show the same sizes (verify). Never public."""
    D = os.path.abspath(a.stage_dir); os.makedirs(D, exist_ok=True); t0 = now(); m = {"stage": a.stage}; c = K._c
    sys.path.insert(0, HERE); import hf_upload as HU
    blob = os.path.join(D, "small_artifact.json"); json.dump({"note": " small upload proof", "utc": time.strftime("%FT%TZ", time.gmtime()), "pad": "x" * 2048}, open(blob, "w"))
    files = {f"smoke-small/{a.run}/small_artifact.json": blob}; metrics = os.path.join(os.path.dirname(D), "T4_selfplay", "mini_metrics.json")
    if os.path.isfile(metrics): files[f"smoke-small/{a.run}/t4_mini_metrics.json"] = metrics
    ok, why, repo = False, "", None
    try:
        api = HU.get_api(); owner = a.owner or (api.whoami().get("name") or ""); repo = f"{owner}/crater-upload-test"
        api.create_repo(repo, private=True, exist_ok=True, repo_type="model"); tu = now()
        for rp, lp in files.items(): api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=repo, commit_message=" small proof")
        m["upload_s"] = round(now() - tu, 2); ok, bad = HU.verify(api, repo, files); why = "; ".join(bad)
    except Exception as e: why = f"{type(e).__name__}: {str(e)[:200]}"
    m.update(repo=repo, files={k: os.path.getsize(v) for k, v in files.items()}, verified=ok, problems=why)
    cs = [c("small artifact uploaded to the PRIVATE test repo and verified (listing sizes/sha)", ok is True, why or repo)]
    return finish_verdict(D, a.stage, m, cs, t0, {"upload_s": m.get("upload_s")})


def jread_str(s):
    try: return json.loads(s[s.index("{"):])
    except (ValueError, json.JSONDecodeError): return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stage"); s.set_defaults(fn=cmd_stage); s.add_argument("--stage", required=True); s.add_argument("--kind", choices=["sft", "rl"], required=True); s.add_argument("--tpl", required=True)
    s.add_argument("--stage-dir", required=True); s.add_argument("--workdir", required=True); s.add_argument("--parent"); s.add_argument("--data", nargs="*", default=[]); s.add_argument("--set", action="append", default=[])
    s.add_argument("--kill-resume", choices=["auto", "yes", "no"], default=os.environ.get("CRATER_MINI_KILL_RESUME", "auto")); s.add_argument("--kill-after-first-state", action="store_true", help="this stage is the kill-and-resume stage (T4)")
    s.add_argument("--kill-skip-after-min", type=float, default=MINI["kill_skip_after_min"])
    g = sp.add_parser("gate"); g.set_defaults(fn=cmd_gate); g.add_argument("--stage", required=True); g.add_argument("--stage-dir", required=True); g.add_argument("--workdir", required=True); g.add_argument("--parent", required=True); g.add_argument("--valid-share-soft", action="store_true", help="SMOKE ONLY valid_share is recorded, not a hard check; only the mini queue passes it")
    g.add_argument("--weights"); g.add_argument("--base", default=os.environ.get("CRATER_MINI_BASE", "/mnt/crater/base")); g.add_argument("--games", type=int, default=8); g.add_argument("--rounds", type=int, default=6)
    g.add_argument("--port", type=int, default=int(os.environ.get("CRATER_MINI_PORT", "8000"))); g.add_argument("--serve-timeout", type=float, default=900.0)
    z = sp.add_parser("slice"); z.set_defaults(fn=cmd_slice); z.add_argument("--stage", required=True); z.add_argument("--stage-dir", required=True); z.add_argument("--workdir", required=True); z.add_argument("--parent", required=True)
    z.add_argument("--weights"); z.add_argument("--base", default=os.environ.get("CRATER_MINI_BASE", "/mnt/crater/base")); z.add_argument("--transfer-limit", type=int, default=50); z.add_argument("--private-items", default=os.environ.get("PRIVATE_ITEMS_DIR", "/mnt/crater-private"))
    z.add_argument("--port", type=int, default=int(os.environ.get("CRATER_MINI_PORT", "8000")))
    u = sp.add_parser("proof"); u.set_defaults(fn=cmd_proof); u.add_argument("--stage", required=True); u.add_argument("--stage-dir", required=True); u.add_argument("--workdir", required=True); u.add_argument("--parent", required=True)
    u.add_argument("--base", default=os.environ.get("CRATER_MINI_BASE", "/mnt/crater/base")); u.add_argument("--owner", default=os.environ.get("CRATER_HF_OWNER", "")); u.add_argument("--no-upload", action="store_true", default=os.environ.get("CRATER_MINI_UPLOAD", "1") == "0")
    u.add_argument("--port", type=int, default=int(os.environ.get("CRATER_MINI_PORT", "8000")))
    sm = sp.add_parser("smallproof"); sm.set_defaults(fn=cmd_smallproof); sm.add_argument("--stage", required=True); sm.add_argument("--stage-dir", required=True); sm.add_argument("--workdir", required=True); sm.add_argument("--run", default="m"); sm.add_argument("--owner", default=os.environ.get("CRATER_HF_OWNER", ""))
    b = sp.add_parser("budget"); b.set_defaults(fn=cmd_budget)
    a = ap.parse_args(argv); return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
