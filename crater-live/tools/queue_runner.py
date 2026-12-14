#!/usr/bin/env python3
"""Queue runner for the CURRENT lineage queue design + gate + lineage). Stdlib (+ PyYAML or a .json config).
Starts NOTHING without an AUTHORISED file (standing rule: every run needs the author's explicit go). Commands in the config are templates:
a command containing 'TODO' is unfilled and the runner refuses to start that stage.

  queue_runner.py run    --config C --workdir W [--auth W/AUTHORISED] [--gpus 1|2] [--rate-usd-per-hour 4] [--min-free-gb 100] [--poll 5] [--dry-run]
  queue_runner.py status --config C --workdir W
  (flags: --redo STAGE  forget one stage's DONE;  --notify-cmd CMD)

Files in W:  AUTHORISED (JSON: {"stages": [...], "usd_cap": N, "max_hours": {stage: h}}), STOP, GATE_FAIL, heartbeat, state.json,
             stages/<name>/{DONE,GATE_PASS,GATE_FAIL,stage.log,cmd.sh}.   Exit codes: 0 finished or STOPped cleanly, 1 gate fail / stage failed,
             2 usage, 3 no/invalid authorisation, 4 disk, 5 spec changed / unfilled TODO, 6 spending cap.
Placeholders in commands: {stage} {stage_dir} {workdir} {attempt} {gpu_ids} {home} {dir[STAGE]} ; literal braces: {{ }}.
"""
import argparse, hashlib, json, os, re, shlex, shutil, signal, subprocess, sys, time

EX_OK, EX_FAIL, EX_USAGE, EX_AUTH, EX_DISK, EX_SPEC, EX_CAP = 0, 1, 2, 3, 4, 5, 6


def load_config(path):
    txt = open(path).read()
    if path.endswith(".json"): cfg = json.loads(txt)
    else:
        try: import yaml
        except ImportError: raise SystemExit("PyYAML missing: `pip install pyyaml` or give a .json config")
        cfg = yaml.safe_load(txt)
    names = [s["name"] for s in cfg["stages"]]
    if len(set(names)) != len(names): raise SystemExit("duplicate stage names")
    for s in cfg["stages"]:
        s.setdefault("kind", "train"); s.setdefault("gpus", 1); s.setdefault("needs", []); s.setdefault("max_attempts", 2); s.setdefault("est_hours", 1.0)
        for n in s["needs"]:
            if n not in names: raise SystemExit(f"{s['name']} needs unknown stage {n}")
    return cfg


def atomic_write(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); tmp = path + ".tmp"; open(tmp, "w").write(text); os.replace(tmp, path)


class Runner:
    def __init__(self, a):
        self.a = a; self.cfg = load_config(a.config); self.W = os.path.abspath(a.workdir); self.stages = {s["name"]: s for s in self.cfg["stages"]}
        self.order = [s["name"] for s in self.cfg["stages"]]; self.sdir = lambda n: os.path.join(self.W, "stages", n)
        self.state_path = os.path.join(self.W, "state.json"); self.rate = a.rate if a.rate is not None else float(self.cfg.get("rate_usd_per_hour", 4.0))
        self.min_free = a.min_free_gb if a.min_free_gb is not None else float(self.cfg.get("min_free_gb", 100))
        self.notify_t = a.notify_cmd if a.notify_cmd is not None else self.cfg.get("notify_cmd", "")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {"stages": {}}
        self.running = {}   # name -> dict(proc, t0, gpu_ids, base_s)

    # ------------------------------------------------------------ helpers
    def save(self): atomic_write(self.state_path, json.dumps(self.state, indent=1))
    def st(self, n): return self.state["stages"].setdefault(n, {"status": "queued", "attempts": 0, "seconds": 0.0, "usd": 0.0})
    def done(self, n): return os.path.exists(os.path.join(self.sdir(n), "DONE"))
    def spent(self): return sum(v.get("usd", 0.0) for v in self.state["stages"].values())
    def notify(self, msg):
        print(f"[notify] {msg}", flush=True)
        if self.notify_t:
            try: subprocess.run(self.notify_t.format(message=shlex.quote(msg)), shell=True, timeout=60)
            except Exception as e: print(f"[notify failed] {e}", flush=True)
    def stop_report(self, n, reason):
        """ EVERY stop of the queue (gate fail, crash, cap, hours, disk) writes STOP + STOP_REPORT.md (stage, reason, last metrics, exact resume command, spend) into the run dir and WAITS for the author:
        no notification call, no retry, no fallback. Resume = remove STOP (and GATE_FAIL after the author decides), rerun the same command."""
        open(os.path.join(self.W, "STOP"), "a").close() if not os.path.exists(os.path.join(self.W, "STOP")) else None
        d = self.sdir(n); tail = ""; lg = os.path.join(d, "stage.log")
        if os.path.exists(lg): tail = "".join(open(lg, errors="replace").readlines()[-15:])
        verdict = ""; vf = self.stages[n].get("verdict_file")
        if vf:
            vp = vf.format(home=os.path.expanduser("~"), stage_dir=d, workdir=self.W, stage=n)
            if os.path.exists(vp): verdict = open(vp, errors="replace").read()[:3000]
        gates = ("rm " + os.path.join(self.W, "GATE_FAIL") + " ; ") if os.path.exists(os.path.join(self.W, "GATE_FAIL")) else ""
        cmd = f"rm {os.path.join(self.W, 'STOP')} ; {gates}python3 {os.path.abspath(__file__)} run --config {os.path.abspath(self.a.config)} --workdir {self.W}" + (f" --auth {self.a.auth}" if self.a.auth else "") + f" --gpus {self.a.gpus}" + (" --redo " + n if self.st(n).get("status") in ("gate_fail", "failed") else "")
        txt = (f"# STOP_REPORT\n\n- time: {time.strftime('%FT%TZ', time.gmtime())}\n- stage: {n}\n- reason: {reason}\n- spend so far: {self.spent():.2f} USD\n- state: {self.st(n)}\n"
               f"- the queue is stopped and WAITS for the author. No notification was sent, no retry, no fallback, no extra pass.\n\n## Last metrics (verdict file)\n```\n{verdict or '(none)'}\n```\n\n## Last log lines\n```\n{tail or '(none)'}\n```\n\n## Exact resume command (only after the author decides)\n```\n{cmd}\n```\n")
        atomic_write(os.path.join(self.W, "STOP_REPORT.md"), txt); print(f"[STOP] {n}: {reason} (STOP_REPORT.md written; waiting for the author)", flush=True)
    def stop_requested(self): return os.path.exists(os.path.join(self.W, "STOP"))
    def heartbeat(self, extra=""):
        atomic_write(os.path.join(self.W, "heartbeat"), json.dumps({"utc": time.strftime("%FT%TZ", time.gmtime()), "running": sorted(self.running), "spent_usd": round(self.spent(), 3), "note": extra}))

    def render(self, n, attempt=1, gpu_ids=""):
        s = self.stages[n]; dirs = {k: self.sdir(k) for k in self.order}
        try: return s["cmd"].format(stage=n, stage_dir=self.sdir(n), workdir=self.W, attempt=attempt, gpu_ids=gpu_ids, home=os.path.expanduser("~"), dir=dirs)
        except (KeyError, IndexError) as e: raise SystemExit(f"stage {n}: unknown placeholder {e} in cmd")
    def spec_sha(self, n): return hashlib.sha256(self.render(n).encode()).hexdigest()[:16]
    def est_usd(self, n): s = self.stages[n]; return s["est_hours"] * s["gpus"] * self.rate

    # ------------------------------------------------------------ authorisation
    def load_auth(self):
        p = self.a.auth or os.path.join(self.W, "AUTHORISED")
        if not os.path.exists(p): return None, f"no authorisation file {p}: refusing to start any stage (every run needs the author's explicit go)"
        try: auth = json.load(open(p))
        except Exception as e: return None, f"authorisation file unreadable: {e}"
        if not isinstance(auth.get("stages"), list) or not isinstance(auth.get("usd_cap"), (int, float)) or not isinstance(auth.get("max_hours"), dict):
            return None, "authorisation needs keys: stages (list), usd_cap (number), max_hours (object)"
        return auth, None

    # ------------------------------------------------------------ plan
    def schedule(self, gpus):
        """Simulated schedule on the stage table: [(name, start_h, end_h)]."""
        t, fin, free_at, out, left = 0.0, {}, [0.0] * gpus, [], list(self.order)
        pending = list(self.order)
        while pending:
            progressed = False
            for n in list(pending):
                s = self.stages[n]
                if all(m in fin for m in s["needs"]):
                    k = min(s["gpus"], gpus); free_at.sort(); ready = max([fin[m] for m in s["needs"]] + [0.0])
                    start = max(ready, free_at[k - 1]); end = start + s["est_hours"]
                    for i in range(k): free_at[i] = end
                    fin[n] = end; out.append((n, start, end)); pending.remove(n); progressed = True
            if not progressed: raise SystemExit("cycle in needs")
        return out

    def plan(self):
        sch = self.schedule(self.a.gpus); tot = sum(self.est_usd(n) for n in self.order); span = max(e for _, _, e in sch)
        print(f"lineage {self.cfg.get('lineage','?')}: gpus={self.a.gpus} rate={self.rate} USD/GPU-h  min_free={self.min_free} GB")
        print(f"{'stage':16}{'kind':7}{'gpu':>4}{'start_h':>9}{'end_h':>7}{'est_USD':>9}  needs / cmd state")
        for n, s0, e in sorted(sch, key=lambda x: (x[1], self.order.index(x[0]))):
            s = self.stages[n]; todo = " [TODO command: not runnable]" if "TODO" in s["cmd"] else ""
            print(f"{n:16}{s['kind']:7}{s['gpus']:>4}{s0:>9.2f}{e:>7.2f}{self.est_usd(n):>9.1f}  {','.join(s['needs']) or '-'}{todo}")
        print(f"ESTIMATE: wall {span:.1f} h, total {tot:.0f} USD (stage table estimates, NOT measured)")
        auth, err = self.load_auth(); print("authorisation: " + (f"present, cap {auth['usd_cap']} USD, stages {auth['stages']}" if auth else f"ABSENT ({err})"))
        return 0

    # ------------------------------------------------------------ run
    def start(self, n, gpu_ids):
        st = self.st(n); st["attempts"] += 1; att = st["attempts"]; d = self.sdir(n); os.makedirs(d, exist_ok=True)
        cmd = self.render(n, att, ",".join(map(str, gpu_ids)))
        if att > 1: self.notify(f"{n}: re-entering (attempt {att}); {self.stages[n].get('resume_note','restart from the last done-file; weights-only restart if no full checkpoint')}")
        open(os.path.join(d, "cmd.sh"), "w").write(cmd + "\n")
        env = dict(os.environ, CRATER_QUEUE_STAGE=n, CRATER_QUEUE_DIR=d, CRATER_QUEUE_ATTEMPT=str(att))
        if gpu_ids: env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        log = open(os.path.join(d, "stage.log"), "a"); log.write(f"\n=== attempt {att} {time.strftime('%FT%TZ', time.gmtime())}\n"); log.flush()
        proc = subprocess.Popen(["bash", "-c", cmd], cwd=self.W, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        st.update(status="running", started=time.strftime("%FT%TZ", time.gmtime()), pid=proc.pid); self.save()
        self.running[n] = {"proc": proc, "t0": time.time(), "gpu_ids": gpu_ids, "base_s": st["seconds"], "last": time.time()}
        self.notify(f"{n}: started (attempt {att}, gpus {gpu_ids})")

    def kill(self, n, why):
        r = self.running[n]; p = r["proc"]
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        t = time.time()
        while p.poll() is None and time.time() - t < self.a.grace: time.sleep(0.2)
        if p.poll() is None:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        self.stop_detached_apps(n)
        self.account(n); st = self.st(n); st.update(status="stopped", reason=why)
        if why in ("STOP", "queue stopped", "authorisation removed", "cap"): st["attempts"] = max(0, st["attempts"] - 1)   # a deliberate stop is not a crash
        self.save(); del self.running[n]

    def stop_detached_apps(self, n):
        """ a `modal run --detach` stage keeps its container when the local client is killed: stop the app(s) named in this attempt's stage.log with `modal app stop` (best effort; the in-container cap is the second line)."""
        try:
            if "--detach" not in self.stages[n]["cmd"]: return
            txt = open(os.path.join(self.sdir(n), "stage.log")).read(); txt = txt[txt.rfind("=== attempt"):]
            for app_id in sorted(set(re.findall(r"\bap-[A-Za-z0-9]{10,}", txt))):
                r = subprocess.run(["modal", "app", "stop", app_id], capture_output=True, text=True, timeout=120); self.notify(f"{n}: modal app stop {app_id} rc={r.returncode}")
        except Exception as e: print(f"stop_detached_apps({n}): {e}", file=sys.stderr)

    def account(self, n):
        r = self.running[n]; now = time.time(); st = self.st(n); dt = now - r["last"]; r["last"] = now
        bf = self.stages[n].get("bill_after_file")   # a stage that first polls on CPU is not billed until its marker file exists (the GPU container is requested after the poll)
        if bf and not os.path.exists(os.path.join(self.sdir(n), bf)): return st["seconds"]
        st["seconds"] += dt; st["usd"] += dt / 3600 * self.rate * len(r["gpu_ids"] or [0])
        return st["seconds"]

    def finish(self, n, rc):
        """Returns None to continue, or an exit code."""
        r = self.running.pop(n); st = self.st(n); s = self.stages[n]; d = self.sdir(n)
        self.account_final(n, r)
        if s["kind"] == "gate":
            v = self.read_verdict(n, r["t0"])
            if rc == 0 and v in (None, "PASS"):
                open(os.path.join(d, "GATE_PASS"), "w").write("PASS\n"); self.mark_done(n, rc); self.notify(f"{n}: GATE_PASS"); return None
            if v == "FAIL":
                open(os.path.join(d, "GATE_FAIL"), "w").write("FAIL\n"); open(os.path.join(self.W, "GATE_FAIL"), "w").write(n + "\n"); open(os.path.join(self.W, "STOP"), "w").write(f"gate fail {n}\n")
                st.update(status="gate_fail"); self.save(); self.stop_report(n, "GATE_FAIL (validity check failed): hard stop, nothing further is started, no fallback, no extra pass"); return EX_FAIL
        if rc == 0:
            self.mark_done(n, rc); self.notify(f"{n}: done ({st['seconds']/3600:.2f} h, {st['usd']:.2f} USD)"); return None
        st.update(status="failed", rc=rc); self.save()
        if s.get("optional") and st["attempts"] >= s["max_attempts"]:      # a measurement stage (T2_qa_calib) that fails WARNS and never stops the chain
            self.notify(f"{n}: OPTIONAL stage failed rc={rc} after {st['attempts']} attempts: warning only, the queue continues"); return None
        if st["attempts"] < s["max_attempts"]: self.notify(f"{n}: crashed rc={rc}; will retry (attempt {st['attempts']+1}/{s['max_attempts']})"); return None
        open(os.path.join(self.W, "STOP"), "w").write(f"{n} failed rc={rc}\n"); self.stop_report(n, f"FAILED rc={rc} after {st['attempts']} attempts"); return EX_FAIL

    def account_final(self, n, r): self.running[n] = r; self.account(n); del self.running[n]
    def read_verdict(self, n, t0):
        f = self.stages[n].get("verdict_file")
        if not f: return None
        p = f.format(home=os.path.expanduser("~"), stage_dir=self.sdir(n), workdir=self.W, stage=n)
        if not os.path.exists(p) or os.path.getmtime(p) < t0 - 1: return None
        try: return json.load(open(p)).get("verdict")
        except Exception: return None
    def mark_done(self, n, rc):
        atomic_write(os.path.join(self.sdir(n), "DONE"), json.dumps({"utc": time.strftime("%FT%TZ", time.gmtime()), "rc": rc, "spec_sha": self.spec_sha(n)}))
        self.st(n).update(status="done"); self.save()

    def run(self):
        if self.a.dry_run: return self.plan()
        old = os.path.join(self.W, "STOP_REPORT.md")
        if os.path.exists(old): os.replace(old, os.path.join(self.W, "STOP_REPORT." + time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + ".md"))   # keep the history of earlier stops
        auth, err = self.load_auth()
        if not auth: print("REFUSED: " + err, file=sys.stderr); return EX_AUTH
        os.makedirs(self.W, exist_ok=True)
        for n in self.a.redo or []:
            p = os.path.join(self.sdir(n), "DONE")
            if os.path.exists(p): os.remove(p); self.st(n).update(status="queued")
        for n in self.order:                                                    # resume checks
            if self.done(n):
                d = json.load(open(os.path.join(self.sdir(n), "DONE")))
                if d.get("spec_sha") != self.spec_sha(n): print(f"REFUSED: spec of {n} changed since it finished (use --redo {n})", file=sys.stderr); return EX_SPEC
                self.st(n)["status"] = "done"
            elif self.st(n)["status"] == "running":
                self.st(n)["status"] = "crashed"; print(f"[resume] {n} was running when the runner died: re-entering (weights-only restart unless the stage command resumes itself)", flush=True)
                pid = self.st(n).get("pid") or 0
                if pid > 1:
                    try: os.killpg(pid, signal.SIGKILL)       # orphan of the dead runner
                    except (ProcessLookupError, PermissionError, OverflowError): pass
        free_gpus = list(range(self.a.gpus)); self.save()
        while True:
            self.heartbeat()
            auth, err = self.load_auth()
            if not auth:
                for n in list(self.running): self.kill(n, "authorisation removed")
                print("REFUSED/STOPPED: " + err, file=sys.stderr); return EX_AUTH
            if self.stop_requested():
                for n in list(self.running): self.kill(n, "STOP")
                if not os.path.exists(os.path.join(self.W, "STOP_REPORT.md")): self.stop_report(next(iter(self.running), self.order[0]), "STOP file present (manual stop)")
                print("STOP file: stopped cleanly (stages re-enterable)", flush=True); return EX_OK if not os.path.exists(os.path.join(self.W, "GATE_FAIL")) else EX_FAIL
            # live checks: hard cap, per-stage max hours
            for n in list(self.running):
                self.account(n)
                if self.spent() > auth["usd_cap"]:
                    self.save(); self.kill(n, "cap")
                    for m in list(self.running): self.kill(m, "cap")
                    open(os.path.join(self.W, "STOP"), "w").write("spending cap\n"); self.stop_report(n, f"spending cap {auth['usd_cap']} USD reached ({self.spent():.2f}): all stages killed"); return EX_CAP
                if self.st(n)["seconds"] > auth["max_hours"].get(n, 0) * 3600:
                    self.kill(n, "max_hours"); self.st(n)["status"] = "failed"; self.save(); open(os.path.join(self.W, "STOP"), "w").write(f"{n} max hours\n"); self.stop_report(n, "max hours exceeded: killed"); return EX_FAIL
            for n in list(self.running):
                rc = self.running[n]["proc"].poll()
                if rc is not None:
                    gids = self.running[n]["gpu_ids"]; out = self.finish(n, rc); free_gpus = sorted(free_gpus + gids)
                    if out is not None:
                        for m in list(self.running): self.kill(m, "queue stopped")
                        return out
            if time.time() - getattr(self, '_pj_t', 0) > 60: self._pj_t = time.time()   #
            # launch
            for n in self.order:
                s = self.stages[n]
                if n in self.running or self.done(n) or self.st(n)["status"] == "gate_fail": continue
                if self.manual_off(n, auth): continue                       # manual stage (paid API) is skipped unless named in AUTHORISED
                if self.st(n)["attempts"] >= s["max_attempts"] and self.st(n)["status"] == "failed": continue
                if not all(self.done(m) for m in s["needs"]): continue
                if len(free_gpus) < s["gpus"]: continue
                if "TODO" in s["cmd"]: print(f"REFUSED: stage {n} has an unfilled TODO command template (author-approved config needed)", file=sys.stderr); return EX_SPEC
                if n not in auth["stages"]: print(f"REFUSED: stage {n} is not in AUTHORISED stages", file=sys.stderr); return EX_AUTH
                if n not in auth["max_hours"]: print(f"REFUSED: no max_hours for {n} in AUTHORISED", file=sys.stderr); return EX_AUTH
                free = shutil.disk_usage(self.W).free / 1e9
                if free < self.min_free: open(os.path.join(self.W, "STOP"), "w").write("disk\n"); self.stop_report(n, f"only {free:.0f} GB free (< {self.min_free})"); return EX_DISK
                if self.spent() + self.est_usd(n) > auth["usd_cap"]: open(os.path.join(self.W, "STOP"), "w").write("cap\n"); self.stop_report(n, f"spent {self.spent():.2f} + estimate {self.est_usd(n):.2f} > cap {auth['usd_cap']}: not started"); return EX_CAP
                gids = [free_gpus.pop(0) for _ in range(s["gpus"])]; self.start(n, gids)
            settled = lambda n: self.done(n) or self.manual_off(n, auth) or (self.stages[n].get("optional") and self.st(n)["status"] == "failed" and self.st(n)["attempts"] >= self.stages[n]["max_attempts"])
            if not self.running and all(settled(n) for n in self.order):
                self.notify(f"queue finished: spent {self.spent():.2f} USD"); return EX_OK
            if not self.running and self.waiting_release(auth): return EX_OK
            if not self.running and not any(self.runnable_left(n) for n in self.order if not self.manual_off(n, auth)): print("nothing runnable left (failed stages)", file=sys.stderr); return EX_FAIL
            self.live_poll()   #
            time.sleep(self.a.poll)

    def live_poll(self):   # tail the running stages' stage.log into tools/live_metrics.py (read-only, exception-safe; CRATER_LIVE=0 switches it off)
        try:
            if os.environ.get("CRATER_LIVE", "1") == "0" or os.path.realpath(self.W).startswith(os.path.realpath(__import__("tempfile").gettempdir()) + os.sep): return   # tests (workdir in /tmp) stay off
            if not hasattr(self, "_lv"): self._lv = {}
            for n, r in self.running.items():
                if n not in self._lv:
                    ng = r["gpu_ids"] and len(r["gpu_ids"]) or 1; a_ = self.load_auth()[0]; mh = (a_ or {}).get("max_hours", {}).get(n)
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import live_metrics
                    self._lv[n] = [live_metrics.Live(os.path.basename(os.path.normpath(self.W)) + "-" + n, n, ng, 4.75, (mh * ng * 4.75 if mh else None)), 0]
                lv, off = self._lv[n]; f = os.path.join(self.sdir(n), "stage.log")
                if os.path.getsize(f) > off:
                    with open(f, "rb") as fh: fh.seek(off); b = fh.read(1 << 20)
                    self._lv[n][1] = off + len(b); lv.feed(b.decode("utf-8", "replace"))
            for n in [k for k in self._lv if k not in self.running]: self._lv.pop(n)[0].finish("done")
        except Exception: pass

    def blocked_by_manual(self, n, auth, seen=None):
        """ stage n cannot start only because a (transitive) need is a manual stage that is not released."""
        return any((not self.done(m)) and (self.manual_off(m, auth) or self.blocked_by_manual(m, auth)) for m in self.stages[n]["needs"])

    def waiting_release(self, auth):
        """ nothing runs and every unfinished stage waits for a manual release (T6): write WAITING_RELEASE.md (calibration report path + the release instruction), exit 0. Re-run the same command after the release."""
        left = [n for n in self.order if not self.done(n) and not self.manual_off(n, auth) and not (self.stages[n].get("optional") and self.st(n)["status"] == "failed")]
        if not left or not all(self.blocked_by_manual(n, auth) for n in left): return False
        manual = [n for n in self.order if self.manual_off(n, auth) and not self.done(n) and self.stages[n].get("release_note")]
        cal = [os.path.join(self.sdir(n), "qa", "calibration_report.md") for n in self.order if n.endswith("qa_calib")]
        lines = ["# Waiting for a manual release", "", f"Everything that can run has run. Waiting: {', '.join(left)}.", "",
                 "Calibration report: " + (", ".join(c for c in cal if os.path.exists(c)) or "(none found; the calibration stage may have failed or not run)"), ""]
        for n in manual:
            lines += [f"RELEASE {n}: `python3 tools/release_stage.py --workdir {self.W} --stage {n} --max-hours {int(self.stages[n].get('est_hours', 6) * 2)}` then run the SAME queue command again (state.json resumes).",
                      "Optional filter: `python3 tools/make_kept_bands.py --report <calibration_report.json> --out results/crater_q_dataset_v2/kept_bands.json` and set environment_kwargs.question_keep_bands in question_stage_T6.yaml (default null = all questions)."]
        atomic_write(os.path.join(self.W, "WAITING_RELEASE.md"), "\n".join(lines) + "\n"); self.notify("waiting for manual release: " + ", ".join(m for m in manual) + " (see WAITING_RELEASE.md)"); print("\n".join(lines), flush=True)
        return True

    def manual_off(self, n, auth):
        """ a stage with `manual: true` (e.g. game_score_teacher = paid API) never starts by itself: only when its name is in AUTHORISED stages."""
        return bool(self.stages[n].get("manual")) and n not in (auth or {}).get("stages", [])

    def runnable_left(self, n):
        s = self.stages[n]; return not self.done(n) and self.st(n)["status"] != "gate_fail" and not (self.st(n)["status"] == "failed" and self.st(n)["attempts"] >= s["max_attempts"]) and all(self.done(m) for m in s["needs"])

    def status(self):
        print(f"workdir {self.W}   spent {self.spent():.2f} USD (rate {self.rate}/GPU-h)")
        for f in ("STOP", "GATE_FAIL", "AUTHORISED"): print(f"  {f}: {'present' if os.path.exists(os.path.join(self.W, f)) else 'absent'}")
        hb = os.path.join(self.W, "heartbeat")
        if os.path.exists(hb): print(f"  heartbeat age {time.time()-os.path.getmtime(hb):.0f}s: {open(hb).read().strip()}")
        for n in self.order:
            st = self.st(n); mark = "DONE" if self.done(n) else st["status"]; extra = " GATE_PASS" if os.path.exists(os.path.join(self.sdir(n), "GATE_PASS")) else (" GATE_FAIL" if os.path.exists(os.path.join(self.sdir(n), "GATE_FAIL")) else "")
            print(f"  {n:16}{mark:10} attempts {st['attempts']}  {st['seconds']/3600:.2f} h  {st['usd']:.2f} USD{extra}")
        rid = self.cfg.get("run_id")   # a Modal run counts as FINISHED only when its results are pulled and verified on the private host (tools/pull_results.sh writes PULLED_OK)
        if rid:
            ok = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "modal_runs", rid, "PULLED_OK"))
            alld = all(self.done(n) or self.stages[n].get("manual") for n in self.order)
            print(f"  run {rid}: " + ("FINISHED (PULLED_OK)" if ok and alld else "stages all done but results NOT pulled (tools/pull_results.sh): NOT finished" if alld else "PULLED_OK present but stages incomplete" if ok else "not finished (PULLED_OK absent)"))
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--config", required=True); ap.add_argument("--workdir", required=True); ap.add_argument("--auth"); ap.add_argument("--gpus", type=int, default=1, choices=[1, 2, 4])
    ap.add_argument("--rate-usd-per-hour", dest="rate", type=float); ap.add_argument("--min-free-gb", type=float); ap.add_argument("--poll", type=float, default=5.0); ap.add_argument("--grace", type=float, default=30.0)
    ap.add_argument("--notify-cmd"); ap.add_argument("--redo", nargs="*"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv); r = Runner(a)
    return r.status() if a.cmd == "status" else r.run()


if __name__ == "__main__":
    sys.exit(main())
