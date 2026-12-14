#!/usr/bin/env python3
"""smoke_bench: ONE smoke-and-micro-benchmark for the RENTED GPU box (H100 assumed, Ministral 3 3B Base, full fine-tune). NOT RUN by its author.
Cheapest failures first; each stage measures what the launch sheet only ASSUMES; output feeds tools/rescale_launch_sheet.py.
Needs the author's explicit go: real runs need --go (without it: exit 3). --dry-run prints commands + expected minutes/USD and touches nothing.

  smoke_bench.py [--root R] [--phase local|rented|all] [--stages S0,S3] [--redo S3] [--max-usd 25] [--max-minutes 180] [--rate 4.75] [--machine-gpus 2]
                 [--fail-fast] [--poll 2] [--heartbeat-s 30] [--plan-json FILE (tests)] --dry-run | --go
Files: R/state.json  R/heartbeat  R/STOP  R/<stage>/{cmd.sh,stage.log,metrics.json,verdict.json,PASS|FAIL|PENDING}.
Exit: 0 all done (PASS or PENDING), 1 a stage FAILed, 2 usage, 3 no --go, 6 cap hit, 7 STOP file.
ORDER (the author L0 local CPU tests, then the free gpuhost inference smokes (MANUAL: tools/gpu_smokes/run_gpu_smokes.sh, the author's go), only then S0..S8 on the rented box."""
import argparse, glob, json, os, shlex, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import smoke_checks as K
try: from profiling import ctl as PROF, stage_record as SREC   # profiling hooks (CRATER_PROFILE=0 disables); a failed import never blocks the bench
except Exception: PROF = SREC = None

# est = (min_lo, min_hi) minutes (ASSUMED from speeds, see README); gpus = GPUs the stage itself uses
STAGE_META = [
    dict(name="L0", deps=[], est=(1, 3), gpus=0, rented=False, what="all CPU tests (tools + crater/tests), crater_q grader tests flag"),
    dict(name="S0", deps=["L0"], est=(1, 3), gpus=0, rented=True, what="environment: GPU, driver, disk, python/uv, versions, imports (halo trainer, crater_q golden, spiral_env), HF cache, base weights"),
    dict(name="S1", deps=["S0"], est=(1, 2), gpus=0, rented=True, what="data/CPU: seed guard, eval-leak guard, dataset sha256, SFT EOS/loss-mask/length check (check_sft_eos.py: last id = EOS 2, marker + reply + EOS trained, prompt masked, none over max_length), preflight.py if present"),
    dict(name="S2", deps=["S1"], est=(4, 12), gpus=1, rented=True, what="vLLM loads the BASE weights, 20 samples, checkpoint-format flags, gen tok/s, server load seconds"),
    dict(name="S3", deps=["S1"], est=(12, 28), gpus=1, rented=True, what="SFT micro: 20 steps of the REAL T2 config (batch 32), step 10 weights-only save, reload in vLLM, 5 samples"),
    dict(name="S4", deps=["S2", "S3"], est=(12, 22), gpus=2, rented=True, what="self-play micro: 2 REAL updates = 2 collections x 2 optimizer steps = max_steps 4 (T4 config, 128 moves, seeding), rollout vs train vs sync seconds, full state at step 4"),
    dict(name="S5", deps=["S4"], est=(10, 19), gpus=2, rented=True, what="EXACT RESUME update 2 -> 4 (global_step 4 -> 8) from the full state: step continuity, optimizer loaded, fresh maps"),
    dict(name="S5k", deps=["S4"], est=(14, 26), gpus=2, rented=True, what="PREEMPT drill rolling full state every 2 steps = every update (max_steps 6 = 3 updates); SIGKILL after a save, exit between write and delete, resume twice; same seeds, optimizer loaded, step continuity"),
    dict(name="S6", deps=["S2", "S3"], est=(10, 20), gpus=2, rented=True, what="question-stage micro: 2 REAL updates (T6 config, KL 0.001, ref = S3 weights); PENDING unless generator+grader tested"),
    dict(name="S7", deps=["S2", "S3"], est=(6, 12), gpus=1, rented=True, what="light evaluation: rented_eval.sh --light 40 on the S3 weights: server start + games time"),
    dict(name="S8", deps=["S7"], est=(5, 10), gpus=1, rented=True, what="bot / head-to-head timing if a harness exists (else PENDING)"),
]

PRE = r'''set -euo pipefail
R={R}; C={C}; H={H}; BASE={BASE}; VENV={VENV}; EVROOT={EVROOT}; TS=$C/tools/train_stage.sh; HELP=$C/tools/smoke_helpers.py; REH=$C/tools/rented_eval_helper.py
SFT={SFT}; QDIR=$C/results/crater_q_dataset_v2; export HALO_DIR=$H HALO_PERSAMPLE_LOG=1; D=$R/{S}; mkdir -p $D
now() {{ python3 -c 'import time;print(round(time.time(),2))'; }}
el() {{ python3 -c "print(round($(now)-$1,1))"; }}
gpu_start() {{ rm -f $D/gpu.csv $D/gpu.csv.stop; python3 -I $HELP sample --out $D/gpu.csv --interval 2 & SAMPLER=$!; }}
gpu_stop() {{ touch $D/gpu.csv.stop; wait $SAMPLER 2>/dev/null || true; }}
[ -f $R/base_chat_template.jinja ] || python3 -c "import sys;sys.path.insert(0,'$C');sys.dont_write_bytecode=True;from crater15 import base_wrapper as W;open('$R/base_chat_template.jinja','w').write(W.CHAT_TEMPLATE_JINJA)"
start_server() {{ # $1 weights  $2 gpu-mem-util  -> SERVE_S, flags in $D/server_flags.txt
  FLAGS=$(python3 -I $REH check-format --weights "$1" --base "$BASE" --copy-tokenizer | python3 -I -c 'import json,sys;print(" ".join(json.load(sys.stdin)["flags"]))')
  echo "$FLAGS" > $D/server_flags.txt; T0=$(now)
  VLLM_USE_FLASHINFER_SAMPLER=0 setsid ${{VLLM_CMD:-$VENV/bin/vllm serve}} "$1" --served-model-name smoke-model $FLAGS --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization $2 --max-num-seqs 128 \
    --generation-config vllm --seed 20261206 --chat-template $R/base_chat_template.jinja --limit-mm-per-prompt '{{"image":0}}' --host 127.0.0.1 --port 8000 > $D/vllm.log 2>&1 &
  echo $! > $D/vllm.pid
  until curl -fsS -m 5 http://127.0.0.1:8000/health >/dev/null 2>&1; do sleep 3; kill -0 $(cat $D/vllm.pid) 2>/dev/null || {{ tail -5 $D/vllm.log; exit 11; }}; [ $(python3 -c "print(int($(now)-$T0))") -lt 900 ] || exit 12; done
  SERVE_S=$(el $T0); }}
stop_server() {{ kill -TERM -- -$(cat $D/vllm.pid) 2>/dev/null || true; sleep 5; }}
latest_ckpt() {{ ls -d "$1"/checkpoint-* 2>/dev/null | sort -V | tail -1; }}
render() {{ python3 -I $HELP render-config "$@"; }}
'''


def bodies(ctx):
    sft = ctx["sft"]
    b = {}
    b["L0"] = "python3 -I $HELP cpu-tests --out $D/metrics.json"
    b["S0"] = "python3 -I $HELP env-check --halo-dir $H --crater $C --vllm-venv $VENV --base-weights $BASE --out $D/metrics.json"
    b["S1"] = ("python3 -I $HELP data-check --sft $SFT --crater $C --files $SFT $C/results/crater15_eval/manifest.json $C/results/crater15_dataset/manifest.json "
               "$QDIR/train.jsonl $QDIR/heldout.jsonl --out $D/metrics.json")
    b["S2"] = ("gpu_start; start_server $BASE 0.6\n"
               "python3 -I $HELP vllm-gen --url http://127.0.0.1:8000 --model smoke-model --rows $SFT --n 20 --max-tokens 1024 --out $D/gen.json || true\n"
               "stop_server; gpu_stop\n"
               "python3 -I $HELP merge --json $D/gen.json --kv load_s=$SERVE_S \"flags=$(cat $D/server_flags.txt)\" peak_mem_gb=$(python3 -c \"import sys;sys.path.insert(0,'$C/tools');import smoke_helpers as h;print(h.peak_gb('$D/gpu.csv'))\") --out $D/metrics.json")
    b["S3"] = ("render --template $C/results/configs/T2_sft.yaml --out $D/tpl.yaml --set max_steps=20 --set save_steps=10 --set 'dataset=[\"@@CRATER@@/'\"${SFT#$C/}\"'\"]'" + (" --set \"model_name_or_path=\\\"$BASE\\\"\"" if ctx.get("modal") else "") + "\n"
               "gpu_start; T0=$(now)\n"
               "CUDA_VISIBLE_DEVICES=0 bash $TS sft SMOKE_S3 $D/tpl.yaml $D/run - $SFT\n"
               "WALL=$(el $T0); gpu_stop\n"
               "CK10=$D/run/ckpt/checkpoint-10; CKF=$(latest_ckpt $D/run/ckpt)\n"
               "python3 -I $REH check-format --weights $CK10 --base $BASE --copy-tokenizer > $D/format10.json || true\n"
               "python3 -I $REH check-format --weights $CKF --base $BASE --copy-tokenizer > $D/formatF.json || true\n"
               "start_server $CK10 0.6; python3 -I $HELP vllm-gen --url http://127.0.0.1:8000 --model smoke-model --rows $SFT --n 5 --max-tokens 1024 --out $D/reload.json || true; stop_server\n"
               "python3 -I $HELP collect-sft --out-dir $D/run/ckpt --gpu-csv $D/gpu.csv --rows $(wc -l < $SFT) --train-wall-s $WALL --reload-json $D/reload.json "
               "--reload-flags \"$(cat $D/server_flags.txt)\" --reload-load-s $SERVE_S --out $D/metrics.json")
    b["S4"] = ("render --template $C/results/configs/T4_selfplay.yaml --out $D/tpl.yaml --set max_steps=4 --set save_steps=4 --set 'full_state_at_steps=[4]'\n"
               "gpu_start; T0=$(now)\n"
               "CUDA_VISIBLE_DEVICES=0,1 bash $TS rl SMOKE_S4 $D/tpl.yaml $D/run $R/S3/run\n"
               "WALL=$(el $T0); gpu_stop; cp $D/run/config.yaml $D/config_s4_resolved.yaml\n"
               "python3 -I $HELP collect-sp --out-dir $D/run --gpu-csv $D/gpu.csv --train-wall-s $WALL --out $D/metrics.json")
    b["S5"] = ("test -f $R/S4/run/ckpt/checkpoint-4/optimizer.pt\n"
               "render --template $C/results/configs/T4_selfplay.yaml --out $D/tpl.yaml --set max_steps=8 --set save_steps=4 --set 'full_state_at_steps=[8]' --set 'resume_from_checkpoint=\"@@OUT@@/ckpt/checkpoint-4\"'\n"
               "gpu_start; T0=$(now)\n"
               "CUDA_VISIBLE_DEVICES=0,1 bash $TS rl SMOKE_S5 $D/tpl.yaml $R/S4/run $R/S3/run\n"
               "WALL=$(el $T0); gpu_stop\n"
               "python3 -I $HELP collect-resume --out-dir $R/S4/run --sp-metrics $R/S4/metrics.json --log $R/S4/run/log/run.log --out $D/metrics.json")
    b["S5k"] = ("render --template $C/results/configs/T4_selfplay.yaml --out $D/tpl.yaml --set max_steps=6 --set save_steps=2 --set 'full_state_at_steps=[]' --set full_state_every=2\n"
                "RUN=$D/run; FS=\"python3 -I $HELP full-states --halo-dir $H --dir $RUN/ckpt\"; rm -rf $RUN\n"
                "gpu_start\n"
                "# A: preemption = SIGKILL of the whole process group right after the first rolling full state verified\n"
                "CUDA_VISIBLE_DEVICES=0,1 setsid bash $TS rl SMOKE_S5K $D/tpl.yaml $RUN $R/S3/run > $D/log_A.txt 2>&1 & PG=$!\n"
                "until [ -f $RUN/ckpt/checkpoint-2/full_state_manifest.json ]; do sleep 2; kill -0 $PG 2>/dev/null || break; done\n"
                "kill -9 -$PG 2>/dev/null || true; sleep 5; pkill -9 -f 'vllm serve' || true; sleep 3\n"
                "$FS --out $D/after_A.json; cp -r $RUN/persample $D/seg_A 2>/dev/null || mkdir -p $D/seg_A\n"
                "# B: resume, then die between the write of the next full state and the delete of the old one\n"
                "RF=$($FS --out $D/after_A.json --print-latest)\n"
                "RESUME_FROM=$RF CRATER_SMOKE_EXIT_AFTER_COMMIT=4 CUDA_VISIBLE_DEVICES=0,1 bash $TS rl SMOKE_S5K $D/tpl.yaml $RUN $R/S3/run > $D/log_B.txt 2>&1 || true\n"
                "pkill -9 -f 'vllm serve' || true; sleep 3\n"
                "$FS --out $D/after_B.json; rm -rf $D/seg_B; cp -r $RUN/persample $D/seg_B 2>/dev/null || mkdir -p $D/seg_B\n"
                "# C: resume from the newest verified one and finish\n"
                "RF=$($FS --out $D/after_B.json --print-latest)\n"
                "RESUME_FROM=$RF CUDA_VISIBLE_DEVICES=0,1 bash $TS rl SMOKE_S5K $D/tpl.yaml $RUN $R/S3/run > $D/log_C.txt 2>&1\n"
                "gpu_stop; $FS --out $D/after_C.json; rm -rf $D/seg_C; cp -r $RUN/persample $D/seg_C 2>/dev/null || mkdir -p $D/seg_C\n"
                "python3 -I $HELP collect-preempt --dir $D --run $RUN --first-step 2 --every 2 --final-step 6 --out $D/metrics.json")
    b["S6"] = ("render --template $C/results/configs/question_stage_T6.yaml --out $D/tpl.yaml --set max_steps=2 --set save_steps=2 --set 'full_state_at_steps=[]'\n"
               "gpu_start; T0=$(now)\n"
               "CUDA_VISIBLE_DEVICES=0,1 bash $TS rl SMOKE_S6 $D/tpl.yaml $D/run $R/S3/run $QDIR/train.jsonl $QDIR/heldout.jsonl\n"
               "WALL=$(el $T0); gpu_stop\n"
               "python3 -I $HELP collect-q --out-dir $D/run --gpu-csv $D/gpu.csv --train-wall-s $WALL --out $D/metrics.json")
    b["S7"] = ("CKF=$(latest_ckpt $R/S3/run/ckpt); EV=\"bash $C/tools/rented_eval.sh --root $EVROOT --weights $CKF --base-weights $BASE --tag smoke --light 40\"\n"
               "T0=$(now); $EV check_format serve; SERVE_S=$(el $T0); T1=$(now); $EV games gate || true; GAMES_S=$(el $T1); $EV stop-server || true; rm -f $EVROOT/STOP\n"
               "python3 -I $HELP collect-eval --eval-dir $C/results/crater15_eval_runs/smoke-light --serve-s $SERVE_S --games-s $GAMES_S --games 40 --out $D/metrics.json")
    b["S8"] = "bash \"$C/tools/game_score/smoke_timing.sh\" $D"   # harness absent today: precheck makes this PENDING
    return b


def prechecks(ctx, rootdir):
    """name -> function() -> (ok, reason). ok False = PENDING (not FAIL, no cost)."""
    def l0():
        p = os.path.join(rootdir, "L0", "metrics.json")
        return (json.load(open(p)) if os.path.exists(p) else {})
    def two_gpus():
        p = os.path.join(rootdir, "S0", "metrics.json"); m = json.load(open(p)) if os.path.exists(p) else {}
        if not m: return True, "unknown until S0 has run"
        return (m.get("n_gpus") or 0) >= 2, "RL stages need 2 GPUs (trainer GPU + vLLM server GPU: train_stage.sh); this box has %s" % m.get("n_gpus")
    def q():
        if not os.path.exists(os.path.join(ctx["crater"], "results", "crater_q_dataset_v2", "train.jsonl")): return False, "crater_q dataset not present (results/crater_q_dataset_v2/train.jsonl)"
        if l0().get("crater_q_tests_ok") is not True: return False, "crater_q grader tests not passed (L0 metrics crater_q_tests_ok != true)"
        ok, why = two_gpus(); return ok, why
    def sp():
        return two_gpus()
    def s8():
        cands = glob.glob(os.path.join(ctx["crater"], "tools", "game_score", "smoke_timing.sh"))
        return bool(cands), "no bot/head-to-head harness yet (only tools/game_score/opponents.py + stats.py): PENDING"
    return {"S4": sp, "S5": sp, "S5k": sp, "S6": q, "S8": s8}


def build_plan(ctx, rootdir):
    pre = PRE; plan = []
    bd = bodies(ctx); pc = prechecks(ctx, rootdir)
    for m in STAGE_META:
        s = dict(m); s["body"] = bd[m["name"]]; s["precheck"] = pc.get(m["name"])
        s["preamble"] = pre.format(R=shlex.quote(rootdir), C=shlex.quote(ctx["crater"]), H=shlex.quote(ctx["halo"]), BASE=shlex.quote(ctx["base"]), VENV=shlex.quote(ctx["venv"]),
                                   EVROOT=shlex.quote(ctx["evroot"]), SFT=shlex.quote(ctx["sft"]), S=m["name"])
        plan.append(s)
    return plan


def load_plan_json(path):
    out = []
    for m in json.load(open(path)):
        m.setdefault("deps", []); m.setdefault("est", (1, 1)); m.setdefault("gpus", 1); m.setdefault("rented", True); m.setdefault("what", "test stage")
        m["preamble"] = "set -euo pipefail\nD=$R/%s; mkdir -p $D\n" % m["name"]; m["precheck"] = None; plan_body = m.pop("cmd"); m["body"] = plan_body
        out.append(m)
    return out


class Bench:
    def __init__(self, a, plan):
        self.a = a; self.plan = plan; self.R = os.path.abspath(a.root); self.by = {s["name"]: s for s in plan}
        self.sp = os.path.join(self.R, "state.json"); self.state = json.load(open(self.sp)) if os.path.exists(self.sp) else {"stages": {}, "spent_s": 0.0, "usd": 0.0}
        self.billed_gpus = a.machine_gpus; self.t_start = time.time(); self.last_hb = 0.0

    def save(self):
        os.makedirs(self.R, exist_ok=True); tmp = self.sp + ".tmp"; json.dump(self.state, open(tmp, "w"), indent=1); os.replace(tmp, self.sp)

    def usd(self, seconds): return seconds / 3600.0 * self.a.rate * self.billed_gpus
    def spent_s(self): return self.state["spent_s"]
    def cap_s(self): return min(self.a.max_minutes * 60.0, self.a.max_usd / (self.a.rate * self.billed_gpus) * 3600.0) if self.a.rate * self.billed_gpus > 0 else self.a.max_minutes * 60.0
    def budget(self, n):
        try: return float(dict(x.split("=") for x in self.a.stage_budget.split(",") if x).get(n, 0))
        except ValueError: return 0.0
    def stop(self): return os.path.exists(os.path.join(self.R, "STOP"))
    def verdict(self, n):
        for v in ("PASS", "FAIL", "PENDING"):
            if os.path.exists(os.path.join(self.R, n, v)): return v
        return None

    def heartbeat(self, stage, force=False):
        if force or time.time() - self.last_hb >= self.a.heartbeat_s:
            self.last_hb = time.time(); os.makedirs(self.R, exist_ok=True)
            open(os.path.join(self.R, "heartbeat"), "w").write(json.dumps({"utc": time.strftime("%FT%TZ", time.gmtime()), "stage": stage, "spent_min": round(self.spent_s() / 60, 2), "usd": round(self.usd(self.spent_s()), 2), "cap_min": round(self.cap_s() / 60, 1)}))

    def write_verdict(self, n, v, extra):
        d = os.path.join(self.R, n); os.makedirs(d, exist_ok=True)
        for x in ("PASS", "FAIL", "PENDING"):
            try: os.remove(os.path.join(d, x))
            except OSError: pass
        open(os.path.join(d, v), "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
        json.dump(dict(extra, verdict=v), open(os.path.join(d, "verdict.json"), "w"), indent=1)
        self.state["stages"].setdefault(n, {}).update(status=v, reason=extra.get("reason"))
        self.save()

    def run_stage(self, s):
        n = s["name"]; d = os.path.join(self.R, n); os.makedirs(d, exist_ok=True)
        sh = os.path.join(d, "cmd.sh"); open(sh, "w").write(s["preamble"] + s["body"] + "\n")
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp): os.remove(mp)
        log = open(os.path.join(d, "stage.log"), "w"); t0 = time.time(); psamp = PROF.start(d) if PROF else None   #
        p = subprocess.Popen(["bash", sh], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=self.a.workdir, env=dict(os.environ, R=self.R))
        why = None
        while p.poll() is None:
            time.sleep(self.a.poll); now = time.time(); used = self.spent_s() + (now - t0); self.heartbeat(n)
            if self.stop(): why = "STOP"
            elif used > self.cap_s(): why = "CAP"
            elif self.budget(n) and now - t0 > self.budget(n) * 60: why = "BUDGET"
            if why:
                try: os.killpg(p.pid, signal.SIGTERM)
                except OSError: pass
                try: p.wait(timeout=self.a.grace)
                except subprocess.TimeoutExpired:
                    try: os.killpg(p.pid, signal.SIGKILL)
                    except OSError: pass
                    p.wait()
                break
        if PROF: PROF.stop(psamp)   #
        dt = time.time() - t0; self.state["spent_s"] += dt; self.state["usd"] = round(self.usd(self.state["spent_s"]), 3)
        st = self.state["stages"].setdefault(n, {}); st.update(seconds=round(dt, 1), rc=p.returncode, usd=round(self.usd(dt), 3), gpus_billed=self.billed_gpus, ended=time.strftime("%FT%TZ", time.gmtime()))
        log.close()
        if SREC and PROF and PROF.enabled():   # stage.json (model load, vLLM start, total, COST LINE)
            try: SREC.write(d, SREC.build(d, t0, self.billed_gpus, self.a.rate, label=n))
            except Exception: pass
        if why == "BUDGET": self.write_verdict(n, "FAIL", {"reason": f"stage time budget {self.budget(n)} min exceeded (killed)", "checks": []}); return "FAIL"
        if why: st["status"] = why; self.save(); return why
        m = json.load(open(mp)) if os.path.exists(mp) else None
        if p.returncode != 0: self.write_verdict(n, "FAIL", {"reason": f"command exit {p.returncode} (see {n}/stage.log)", "checks": []}); return "FAIL"
        if m is None: self.write_verdict(n, "FAIL", {"reason": "no metrics.json written", "checks": []}); return "FAIL"
        ev = K.evaluate(n, m); self.write_verdict(n, "PASS" if ev["ok"] else "FAIL", {"reason": None if ev["ok"] else "; ".join(c["name"] for c in ev["checks"] if c["hard"] and not c["ok"]), "checks": ev["checks"]})
        return "PASS" if ev["ok"] else "FAIL"

    def run(self):
        names = [s["name"] for s in self.plan]; todo = [n for n in names if (not self.a.stages or n in self.a.stages)]
        for r in self.a.redo or []:
            for x in ("PASS", "FAIL", "PENDING"):
                try: os.remove(os.path.join(self.R, r, x))
                except OSError: pass
        os.makedirs(self.R, exist_ok=True); self.heartbeat("start", True); rc = 0; dead = set()
        for n in todo:
            s = self.by[n]
            if self.stop(): self.state["stopped"] = True; self.save(); print("STOP file: halting"); return 7
            v = self.verdict(n)
            if v == "PASS": print(f"{n}: PASS already (resume)"); continue
            if v == "PENDING" and n not in (self.a.redo or []): print(f"{n}: PENDING already (use --redo {n})"); continue
            bad, pend = [], []
            for d in s["deps"]:
                dv = self.verdict(d)
                if dv == "PASS": continue
                if d in dead or dv == "FAIL": bad.append(d)
                elif dv == "PENDING": pend.append(d)
                elif d not in names and self.a.skip_local: continue
                else: bad.append(d + "(not run)")
            if bad:
                dead.add(n); self.write_verdict(n, "FAIL", {"reason": f"SKIPPED: depends on failed or missing stage {bad}", "checks": [], "skipped": True}); print(f"{n}: SKIPPED ({bad})"); rc = 1; continue
            if pend:
                self.write_verdict(n, "PENDING", {"reason": f"depends on PENDING stage {pend}", "checks": []}); print(f"{n}: PENDING (dep {pend})"); continue
            if s["precheck"]:
                ok, why = s["precheck"]()
                if not ok: self.write_verdict(n, "PENDING", {"reason": why, "checks": []}); print(f"{n}: PENDING ({why})"); continue
            if self.spent_s() + s["est"][0] * 60 > self.cap_s():
                print(f"{n}: not started, the cap ({self.cap_s()/60:.0f} min, {self.a.max_usd} USD) would be exceeded (spent {self.spent_s()/60:.1f} min)"); self.state["capped"] = True; self.save(); return 6
            print(f"{n}: running ({s['what']})", flush=True); r = self.run_stage(s)
            print(f"{n}: {r}", flush=True)
            if r == "CAP": print("HARD CAP hit, stage killed"); return 6
            if r == "STOP": print("STOP file: stage terminated"); return 7
            if r == "FAIL":
                rc = 1; dead.add(n)
                if self.a.fail_fast: print("fail-fast: halting"); return 1
        self.heartbeat("done", True); return rc


def dry_run(a, plan, ctx):
    rate = a.rate * a.machine_gpus
    print(f"# DRY RUN (nothing executed, nothing written). root={a.root} rate={a.rate} USD/GPU-h x machine_gpus={a.machine_gpus} = {rate} USD/h; cap = {a.max_usd} USD / {a.max_minutes} min "
          f"=> effective cap {min(a.max_minutes, a.max_usd / rate * 60 if rate else 1e9):.0f} min")
    print(f"# GO: {'yes (--go)' if a.go else 'NO: a real run needs --go = the author explicit go'}")
    print("# ORDER: L0 local CPU tests -> gpuhost free inference smokes (MANUAL, the author go): bash %s/tools/gpu_smokes/run_gpu_smokes.sh --dry-run ... -> rented smoke S0..S8" % ctx["crater"])
    tl = th = 0.0
    for s in plan:
        if not s.get("rented", True) and a.phase == "rented": continue
        if s.get("rented", True) and a.phase == "local": continue
        lo, hi = s["est"]; g = a.machine_gpus if s.get("rented", True) and s["gpus"] else 0
        cl, ch = lo / 60 * rate * (1 if s.get("rented", True) else 0), hi / 60 * rate * (1 if s.get("rented", True) else 0)
        tl += lo if s.get("rented", True) else 0; th += hi if s.get("rented", True) else 0
        print(f"\n== {s['name']}  deps={s['deps']}  expected {lo}-{hi} min  ~{cl:.2f}-{ch:.2f} USD (billed {a.machine_gpus} GPUs while on)  stage-GPUs={s['gpus']}\n   {s['what']}")
        pc = s.get("precheck")
        if pc:
            try: ok, why = pc(); print(f"   precheck now: {'ok' if ok else 'PENDING: ' + why}")
            except Exception as e: print(f"   precheck now: unknown ({e})")
        for ln in s["body"].splitlines(): print("   + " + ln)
    print(f"\n# TOTAL rented smoke expected {tl:.0f}-{th:.0f} min = {tl/60:.2f}-{th/60:.2f} h, {tl/60*rate:.1f}-{th/60*rate:.1f} USD (ASSUMED, not measured). HARD CAP {a.max_usd} USD / {a.max_minutes} min / STOP file.")
    return 0


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    h = os.path.expanduser("~")
    p.add_argument("--root", default=os.path.join(h, "smoke-bench")); p.add_argument("--phase", choices=["local", "rented", "all"], default="all")
    p.add_argument("--stages", type=lambda x: x.split(",")); p.add_argument("--redo", type=lambda x: x.split(","))
    p.add_argument("--max-usd", type=float, default=25.0); p.add_argument("--max-minutes", type=float, default=180.0); p.add_argument("--rate", type=float, default=4.75, help="USD per GPU hour (Modal H100 4.29 + CPU/memory share, ASSUMED)")
    p.add_argument("--machine-gpus", type=int, default=2, help="GPUs billed while the smoke runs (RL stages need 2: trainer + server GPU)")
    p.add_argument("--fail-fast", action="store_true"); p.add_argument("--skip-local", action="store_true", help="ignore dependencies on stages not in the plan (phase rented without L0)"); p.add_argument("--poll", type=float, default=2.0); p.add_argument("--heartbeat-s", type=float, default=30.0); p.add_argument("--grace", type=float, default=20.0)
    p.add_argument("--halo-dir", default=os.path.join(CRATER, "..", "halo-private")); p.add_argument("--base-weights", default=os.path.join(h, "crater-eval", "weights", "ministral3-3b-base"))
    p.add_argument("--vllm-venv", default=os.path.join(h, "crater-eval", "venv-vllm")); p.add_argument("--eval-root", default=os.path.join(h, "crater-eval"))
    p.add_argument("--sft-data", default=""); p.add_argument("--workdir", default=CRATER); p.add_argument("--plan-json")
    p.add_argument("--stage-budget", default="", help="per-stage hard time budget in minutes, e.g. S0=6,S1=5,S2=15,S3=30: the stage is killed and FAILs when exceeded)")
    p.add_argument("--modal", action="store_true", help="Modal container: VLLM_CMD wrapper, base weights as a local path in S3, uv/disk checks soft)")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--go", action="store_true", help="the author's explicit go: required for any real run")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    sft = a.sft_data or next((x for x in (os.path.join(CRATER, "results", "crater15_dataset", "sft_n1_273.jsonl"), os.path.join(CRATER, "results", "crater15_dataset", "sft_n1.jsonl"), os.path.join(CRATER, "results", "crater15_dataset", "sft.jsonl")) if os.path.exists(x)),
                              os.path.join(CRATER, "results", "crater15_dataset", "sft_n1.jsonl"))
    ctx = dict(crater=CRATER, halo=os.path.normpath(a.halo_dir), base=a.base_weights, venv=a.vllm_venv, evroot=a.eval_root, sft=sft, modal=a.modal)
    plan = load_plan_json(a.plan_json) if a.plan_json else build_plan(ctx, os.path.abspath(a.root))
    if a.phase == "local": plan = [s for s in plan if not s.get("rented", True)]
    elif a.phase == "rented": plan = [s for s in plan if s.get("rented", True)]
    if a.dry_run: return dry_run(a, plan, ctx)
    if not a.go: print("REFUSED: a real run needs the author's explicit go (--go). Use --dry-run to list the plan.", file=sys.stderr); return 3
    return Bench(a, plan).run()


if __name__ == "__main__":
    sys.exit(main())
