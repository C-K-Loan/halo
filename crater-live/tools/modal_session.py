#!/usr/bin/env python3
"""modal_session: LOCAL runner of the first Modal session. NOT RUN by its author; needs the author's explicit go (--go) and a logged-in `modal` CLI.
Runs `modal run tools/modal_app.py::session1` NOT detached (client dies = app stops = container killed) and enforces, locally:
  HARD CAP 5 USD / 70 min of container time (default; the container also has its own 62 min / 70 min Modal timeout), STOP file, heartbeat file,
  no-container-start limit (--start-limit-min 25: image pull/build without a started container = abort, GPU not billed yet), COST LINE at the end.
Parses '@@START/@@STAGE/@@HB/@@END' lines the container prints and writes the smoke-bench layout the rescaler reads:
  ROOT/<stage>/{metrics.json,verdict.json}, ROOT/state.json {spent_s, usd, stages}, ROOT/measured.json, ROOT/heartbeat, ROOT/STOP (you create it).
Afterwards: python3 tools/rescale_launch_sheet.py --smoke-root ROOT --rate 4.75      (input = ROOT/<stage>/metrics.json + state.json; measured.json is the summary)
  modal_session.py --dry-run | --go [--root ~/smoke-bench-modal] [--run-id s1] [--max-usd 5] [--max-minutes 70] [--rate 4.75] [--gpus 1]
 `--mode mini` = the END-TO-END MINI LINEAGE (modal_app.py::minilineage: T2 -> gate -> T4 (+ eval slice + upload proof; T6/T8 dropped) on ONE H100:2 container, the real queue runner INSIDE it): same runner, defaults root ~/smoke-bench-modal-mini,
  run-id m1, cap 13 USD / 80 min 2 GPUs (container = 2 x 4.75 = 9.50 USD/h, CPU/memory share included in the 4.75), `--kill-resume auto|yes|no`. Writes ROOT/<stage>/metrics.json for T2_sft, T2_gate, T4_selfplay AND the rescaler aliases ROOT/S3 (T2_sft), ROOT/S4 (T4_selfplay); measured.json carries the per-phase table. STOP file ROOT/STOP kills `modal run` (= the container).
Exit: 0 all stages PASS, 1 a stage FAIL, 3 no --go, 6 cap hit, 7 STOP, 8 container never started, 9 modal run failed without a verdict."""
import argparse, json, os, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))


MINI_STAGES = ["T2_sft", "T2_gate", "T4_selfplay", "T2_evalslice", "T2_uploadproof"]   # T6/T8 dropped
ALIAS = {"T2_sft": "S3", "T4_selfplay": "S4"}   # rescaler input names (rescale_launch_sheet.py reads ROOT/S3, S4, S6)


def cost_line(gpu_s, rate, gpus, note="", label="session1"):
    usd = gpu_s / 3600.0 * rate * gpus
    return f"COST LINE: {label} measured {gpu_s:.0f} GPU-seconds ({gpu_s / 60:.1f} min) x {gpus} GPU x {rate} USD/GPU-h = {usd:.2f} USD {note}(container wall; image build and CPU fetch are billed separately, the Modal dashboard is the bill of record)"


class Runner:
    def __init__(self, a):
        self.a = a; self.R = os.path.abspath(os.path.expanduser(a.root)); os.makedirs(self.R, exist_ok=True)
        self.t_launch = time.time(); self.t_start = None; self.t_end = None; self.stages = {}; self.end = None; self.killed = None; self.last_hb = 0.0; self.lock = threading.Lock()

    def cap_s(self):
        rate = self.a.rate * self.a.gpus
        return min(self.a.max_minutes * 60.0, self.a.max_usd / rate * 3600.0 if rate > 0 else 1e18)

    def container_s(self):
        if self.t_start is None: return 0.0
        return (self.t_end or time.time()) - self.t_start

    def live_feed(self, line):   # live loss monitor (tools/live_metrics.py); exception-safe, never reaches the runner logic
        try:
            if os.environ.get("CRATER_LIVE", "1") == "0": return
            if getattr(self, "_live", None) is None:
                sys.path.insert(0, HERE); import live_metrics
                self._live = live_metrics.Live(self.a.run_id or "run", gpus=self.a.gpus or 1, rate=self.a.rate, cap_usd=self.a.max_usd)
            if line.startswith("@@START"): self._live.start = time.time()
            if line.startswith("@@LOG "): o = json.loads(line[6:]); self._live.feed(o["t"], o.get("s"))
            elif line.startswith("@@END"): self._live.finish("done")
            elif not line.startswith("@@"): self._live.feed(line)
        except Exception: self._live = False if getattr(self, "_live", None) is None else self._live

    def handle(self, line):
        if not line.startswith("@@"): return
        tag, _, rest = line[2:].partition(" ")
        try: obj = json.loads(rest)
        except ValueError: return
        with self.lock:
            if tag == "START" and self.t_start is None: self.t_start = time.time()
            elif tag == "STAGE":
                st = obj["stage"]; self.stages[st] = obj; d = os.path.join(self.R, st); os.makedirs(d, exist_ok=True)
                for k in ("metrics", "verdict"):
                    if obj.get(k) is not None: json.dump(obj[k], open(os.path.join(d, k + ".json"), "w"), indent=1)
                if obj.get("profile") is not None and os.environ.get("CRATER_PROFILE", "1") != "0":   # the container's per-stage record
                    os.makedirs(os.path.join(d, "profile"), exist_ok=True); json.dump(obj["profile"], open(os.path.join(d, "profile", "stage.json"), "w"), indent=1)
                if self.a.mode == "mini" and st in ALIAS:   # rescaler names; the 2-step/2-update numbers carry their warm-up (conservative), `note` says so
                    ad = os.path.join(self.R, ALIAS[st]); os.makedirs(ad, exist_ok=True)
                    if obj.get("metrics") is not None: json.dump(dict(obj["metrics"], mini_lineage=True, note="from the mini lineage (2 steps/updates, first one includes warm-up): S3-like 20-step numbers are better for T2 s/step"), open(os.path.join(ad, "metrics.json"), "w"), indent=1)
                    if obj.get("verdict") is not None: json.dump(obj["verdict"], open(os.path.join(ad, "verdict.json"), "w"), indent=1)
            elif tag == "END": self.end = obj

    def heartbeat(self, force=False):
        if force or time.time() - self.last_hb >= self.a.heartbeat_s:
            self.last_hb = time.time()
            open(os.path.join(self.R, "heartbeat"), "w").write(json.dumps({"utc": time.strftime("%FT%TZ", time.gmtime()), "container_min": round(self.container_s() / 60, 2),
                "usd": round(self.container_s() / 3600 * self.a.rate * self.a.gpus, 2), "cap_min": round(self.cap_s() / 60, 1), "stages_done": sorted(self.stages)}))

    def kill(self, p, why):
        self.killed = why
        for sig, wait in ((signal.SIGINT, self.a.grace), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):   # SIGINT first: `modal run` stops the app on Ctrl-C
            try: os.killpg(p.pid, sig)
            except OSError: pass
            try: p.wait(timeout=wait); return
            except subprocess.TimeoutExpired: pass

    def run(self):
        out = open(os.path.join(self.R, "modal_run.log"), "a")
        p = subprocess.Popen(self.a.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        def pump():
            for line in p.stdout:
                out.write(line); out.flush(); self.handle(line.rstrip("\n")); self.live_feed(line)
        th = threading.Thread(target=pump, daemon=True); th.start(); self.heartbeat(True)
        while p.poll() is None:
            time.sleep(self.a.poll); self.heartbeat()
            if os.path.exists(os.path.join(self.R, "STOP")): self.kill(p, "STOP"); break
            if self.t_start is None and time.time() - self.t_launch > self.a.start_limit_min * 60: self.kill(p, "NOSTART"); break
            if self.container_s() > self.cap_s(): self.kill(p, "CAP"); break
        th.join(timeout=10); self.t_end = time.time(); return self.finish(p.returncode)

    def finish(self, rc):
        gpu_s = (self.end or {}).get("gpu_seconds")
        billed_s = max(gpu_s or 0.0, self.container_s()) if self.t_start else 0.0   # the larger of container-reported and local wall: never under-report
        usd = round(billed_s / 3600 * self.a.rate * self.a.gpus, 3)
        verdicts = {s: (o.get("verdict") or {}).get("verdict") for s, o in self.stages.items()}
        cont = {s: o.get("seconds") for s, o in self.stages.items()}
        json.dump({"spent_s": billed_s, "usd": usd, "stages": {s: {"seconds": cont[s], "status": verdicts[s]} for s in self.stages}}, open(os.path.join(self.R, "state.json"), "w"), indent=1)
        ph = (self.end or {}).get("phases") or {}; up = (ph.get("T2_uploadproof") or {}).get("upload_mb_s") or (self.end or {}).get("upload_mb_s")   # measured upload speed -> the plan table and the projection
        json.dump({"source": "modal minilineage" if self.a.mode == "mini" else "modal session1", "upload_mb_s": up, "phases": (self.end or {}).get("phases"), "queue_usd": (self.end or {}).get("queue_usd"), "run_id": self.a.run_id, "gpus": self.a.gpus, "rate_usd_per_gpu_h": self.a.rate, "gpu_seconds": billed_s, "gpu_seconds_reported_by_container": gpu_s,
                   "usd": usd, "killed_by": self.killed, "modal_rc": rc, "cap": {"usd": self.a.max_usd, "minutes": self.a.max_minutes, "effective_s": round(self.cap_s())},
                   "stages": {s: {"seconds": cont[s], "verdict": verdicts[s], "metrics": (self.stages[s].get("metrics") or {}), "profile": self.stages[s].get("profile") or (self.stages[s].get("metrics") or {}).get("profile")} for s in self.stages},
                   "cost_line": cost_line(billed_s, self.a.rate, self.a.gpus, "", "minilineage" if self.a.mode == "mini" else "session1"),   # the COST LINE also in measured.json (tools/profiling/summarize.py ingests it)
                   "note": "ROOT/<stage>/metrics.json + state.json are what rescale_launch_sheet.py --smoke-root reads"}, open(os.path.join(self.R, "measured.json"), "w"), indent=1)
        print(cost_line(billed_s, self.a.rate, self.a.gpus, f"[killed by {self.killed}] " if self.killed else "", "minilineage" if self.a.mode == "mini" else "session1"))
        if self.a.mode == "mini": print(f"  container rate = {self.a.gpus} GPU x {self.a.rate} USD/GPU-h = {self.a.gpus * self.a.rate:.2f} USD/h (the {self.a.rate} includes the CPU/memory share, ASSUMED); queue-side accounting {(self.end or {}).get('queue_usd')} USD")
        for s in sorted(self.stages): print(f"  {s}: {verdicts[s]} {cont[s]} s")
        if self.killed == "CAP": print("HARD CAP hit: modal run killed"); return 6
        if self.killed == "STOP": print("STOP file: modal run killed"); return 7
        if self.killed == "NOSTART": print(f"no container started within {self.a.start_limit_min} min: aborted (GPU not billed)"); return 8
        if not self.stages: print(f"modal run exit {rc} with no stage verdict: see {self.R}/modal_run.log"); return 9
        if self.a.mode == "mini": return 0 if all(verdicts.get(x) == "PASS" for x in (["T4_selfplay", "T4_uploadsmall"] if getattr(self.a, "plan", "full") == "t4only" else MINI_STAGES)) and rc == 0 else 1
        return 0 if all(v == "PASS" for v in verdicts.values()) and len(verdicts) >= 4 and rc == 0 else 1


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["session1", "mini"], default="session1", help="session1 = S0..S3 on 1 GPU mini = end-to-end mini lineage on H100:2)")
    p.add_argument("--plan", choices=["full", "t4only"], default="full", help="mini: full = T2->gate->T4->slice->proof; t4only = T4 with the REAL T2 final as parent + kill-resume + small upload proof")
    p.add_argument("--kill-resume", choices=["auto", "yes", "no"], default="auto", help="mini: SIGKILL T4 after its first full state, then resume (auto = skipped if T4 starts > 30 min after the queue)")
    p.add_argument("--no-upload-proof", action="store_true", help="mini: T2_uploadproof = plan only (no HF upload); default = upload the T2 weights to a PRIVATE test repo <user>/crater-upload-test (needs the Modal secret hf-token)")
    p.add_argument("--owner", default=os.environ.get("CRATER_HF_OWNER", ""), help="HF user/org for the private test repo (default: the token's user)")
    p.add_argument("--root"); p.add_argument("--run-id"); p.add_argument("--max-usd", type=float); p.add_argument("--max-minutes", type=float)
    p.add_argument("--rate", type=float, default=4.75); p.add_argument("--gpus", type=int); p.add_argument("--heartbeat-s", type=float, default=30.0); p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--grace", type=float, default=20.0); p.add_argument("--start-limit-min", type=float, default=25.0)
    p.add_argument("--cmd", type=lambda x: x.split(), help="override the command (tests)"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--go", action="store_true")
    a = p.parse_args(argv); mini = a.mode == "mini"
    for k, v1, v2 in (("root", "~/smoke-bench-modal", "~/smoke-bench-modal-mini"), ("run_id", "s1", "m1"), ("max_usd", 6.5, 13.0), ("max_minutes", 80.0, 80.0), ("gpus", 1, 2)):
        if getattr(a, k) is None: setattr(a, k, v2 if mini else v1)
    a.cmd = a.cmd or (["modal", "run", os.path.join(HERE, "modal_app.py") + "::minilineage", "--run-id", a.run_id, "--kill-resume", a.kill_resume, "--upload-proof", "no" if a.no_upload_proof else "yes", "--owner", a.owner, "--plan", a.plan] if mini else ["modal", "run", os.path.join(HERE, "modal_app.py") + "::session1", "--run-id", a.run_id, "--upload-proof", "no" if a.no_upload_proof else "yes", "--owner", a.owner])
    return a


def main(argv=None):
    a = parse(argv); r = Runner.__new__(Runner); r.a = a
    if a.dry_run:
        print(f"# DRY RUN: would run {' '.join(a.cmd)}\n# cap {a.max_usd} USD / {a.max_minutes} min at {a.rate} x {a.gpus} GPU = effective {Runner.cap_s(r) / 60:.1f} min of container time; "
              f"STOP file {os.path.expanduser(a.root)}/STOP; start limit {a.start_limit_min} min; GO: {'yes' if a.go else 'NO (--go needed)'}"); return 0
    if not a.go: print("REFUSED: a real run needs the author's explicit go (--go).", file=sys.stderr); return 3
    return Runner(a).run()


if __name__ == "__main__":
    sys.exit(main())
