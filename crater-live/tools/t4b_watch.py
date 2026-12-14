#!/usr/bin/env python3
""" START CHECK + auto-STOP watcher for T4b (pure self-play from the base). Runs on the private host (modal CLI), read-only until a trigger fires. Exception-safe.
  every 120 s: modal volume get W/stages/T4b_selfplay_base/ckpt/updates.jsonl (+persample.jsonl).
  after 3 collection updates: ONE STATUS line (seconds/update, own-invalid share, cut-off share, mean reply tokens).
  TRIGGER (graceful stop = STOP file in the T4b workdir + modal app stop of the detached app + STOP_REPORT + STATUS line): an update row with step_time > 900 s, or a collection with moves_collected == 0 / no valid move.
usage: t4b_watch.py --workdir W_T4B --status STATUS.md [--stage-dir T4b_selfplay_base] [--once FILE]   (--once: evaluate a local updates.jsonl and print, for tests)"""
import argparse, json, os, re, subprocess, sys, time, statistics as S

def flat(r): return {**{k: v for k, v in r.items() if k != "metrics"}, **(r.get("metrics") or {})}

def evaluate(rows, persample=None, max_step_s=900.0):
    """-> dict(n_collections, report(str|None), trigger(str|None))"""
    col = [flat(r) for r in rows]; col = [m for m in col if "outcome/own_invalid_end" in m or "moves_collected" in m or "moves/moves_collected" in m]
    trig = None
    for m in [flat(r) for r in rows]:
        if (m.get("step_time") or 0) > max_step_s: trig = f"update {m.get('update')} took {m['step_time']:.0f} s > {max_step_s:.0f} s"; break
    for m in col:
        mc = m.get("moves_collected", m.get("moves/moves_collected"))
        if mc is not None and float(mc) <= 0: trig = trig or f"update {m.get('update')}: no valid move collected"; break
    rep = None
    if len(col) >= 3:
        a = col[:3]; g = lambda k: [x[k] for x in a if x.get(k) is not None]
        cut = None
        if persample:
            ps = [p for p in persample if p.get("update") in {x.get("update") for x in a} or True][:384]
            if ps: cut = round(sum(1 for p in ps if p.get("cut_off")) / len(ps), 3)
        sec = [x.get("step_time") for x in rows and [flat(r) for r in rows][:6] if x.get("step_time")]
        rep = "T4b START CHECK (first 3 collections): seconds/update %s; own-invalid share %s; cut-off share %s; mean reply tokens %s" % (
            [round(v) for v in sec[:6]], round(S.mean(g("outcome/own_invalid_end")), 3) if g("outcome/own_invalid_end") else None, cut,
            round(S.mean(g("outcome/out_tokens_est"))) if g("outcome/out_tokens_est") else None)
    return dict(n_collections=len(col), report=rep, trigger=trig)

def say(path, text, who="T4b watcher"):
    with open(path, "a") as f: f.write(time.strftime("%FT%T%z") + " " + who + ": " + text + "\n")

def check_opp(stage_dir, nrows, state, status, label="t4b-watch", run="T4b"):
    """ the opponent-reply log in the REAL container. Read-only. state = dict(ok=False, alerted=False). After >= 2 update rows (the first collection) the file must exist and hold turns; else ONE alert (STATUS line + notify), log-only: T4b is NOT stopped."""
    if state.get("ok") or nrows < 1: return
    sh = lambda c: subprocess.run(c, capture_output=True, text=True, timeout=100)
    if os.path.exists("/tmp/t4b_marker.txt"): os.remove("/tmp/t4b_marker.txt")           # never read a stale marker of another run
    mk = sh(["modal", "volume", "get", "crater", f"W/stages/{stage_dir}/code_marker.txt", "/tmp/t4b_marker.txt", "--force"]); marker = open("/tmp/t4b_marker.txt").read().strip() if mk.returncode == 0 and os.path.exists("/tmp/t4b_marker.txt") else "marker missing"
    ls = sh(["modal", "volume", "ls", "crater", f"W/stages/{stage_dir}/ckpt/opp_replies"]); files = [l.split()[-1] for l in ls.stdout.splitlines() if "actor-" in l] if ls.returncode == 0 else []
    lines = turns = size = 0
    for f in files[:3]:
        dst = "/tmp/t4b_opp_%d.jsonl" % abs(hash(f)); os.path.exists(dst) and os.remove(dst)
        if sh(["modal", "volume", "get", "crater", f if f.startswith("W/") else f"W/stages/{stage_dir}/ckpt/opp_replies/" + os.path.basename(f), dst, "--force"]).returncode == 0 and os.path.exists(dst):
            size += os.path.getsize(dst)
            for l in open(dst, errors="ignore"):
                try: x = json.loads(l); lines += 1; turns += sum(1 for t in x.get("turns", []) if t.get("reply"))
                except Exception: pass
    if files and lines and turns:
        say(status, "OPP LOG OK in the real container: %d file(s), %d episode lines, %d opponent replies, %d bytes; %s" % (len(files), lines, turns, size, marker)); state["ok"] = True; return
    if nrows >= 2 and not state.get("alerted"):
        msg = "ALERT opponent-reply log missing/empty after %d update rows (files %s, lines %d, replies %d); %s; %s keeps running (log-only)" % (nrows, files, lines, turns, marker, run)
        say(status, msg); state["alerted"] = True
        try: subprocess.run(["echo", msg], capture_output=True, timeout=60)
        except Exception: pass

def main(a):
    if a.once:
        rows = [json.loads(l) for l in open(a.once) if l.strip()]; print(json.dumps(evaluate(rows))); return 0
    tmp = "/tmp/t4b_u.jsonl"; tmpp = "/tmp/t4b_p.jsonl"; reported = False; opp_state = {"ok": False, "alerted": False}
    while True:
        try:
            subprocess.run(["modal", "volume", "get", "crater", f"W/stages/{a.stage_dir}/ckpt/updates.jsonl", tmp, "--force"], capture_output=True, timeout=100)
            rows = [json.loads(l) for l in open(tmp) if l.strip()] if os.path.exists(tmp) else []
            ps = []
            subprocess.run(["modal", "volume", "get", "crater", f"W/stages/{a.stage_dir}/ckpt/persample.jsonl", tmpp, "--force"], capture_output=True, timeout=100)
            if os.path.exists(tmpp): ps = [json.loads(l) for l in open(tmpp) if l.strip()][:2000]
            try: check_opp(a.stage_dir, len(rows), opp_state, a.status)
            except Exception as e: print("opp check error", type(e).__name__, e, flush=True)
            try:   # HARD spend limit for the T4b probe run: its own ledger (LEDGER.json seconds x 2 GPU x 4.75) >= 15 USD -> trigger (STOP + app stop below)
                if subprocess.run(["modal", "volume", "get", "crater", f"W/stages/{a.stage_dir}/LEDGER.json", "/tmp/t4b_ledger.json", "--force"], capture_output=True, timeout=100).returncode == 0:
                    usd = json.load(open("/tmp/t4b_ledger.json")).get("seconds", 0) * 9.5 / 3600
                    if usd >= a.max_usd: ev0 = f"T4b own spend {usd:.2f} USD >= hard limit {a.max_usd} USD)"
                    else: ev0 = None
                else: ev0 = None
            except Exception: ev0 = None
            ev = evaluate(rows, ps)
            if ev0 and not ev["trigger"]: ev["trigger"] = ev0
            if ev["report"] and not reported: say(a.status, ev["report"]); reported = True
            if ev["trigger"]:
                open(os.path.join(a.workdir, "STOP"), "w").write("T4b watcher: " + ev["trigger"] + "\n")
                log = os.path.join(a.workdir, "stages", "T4b_selfplay_base", "stage.log"); ids = []
                if os.path.exists(log): ids = list(dict.fromkeys(re.findall(r"ap-[A-Za-z0-9]+", open(log, errors="ignore").read())))[-1:]
                for i in ids: subprocess.run(["modal", "app", "stop", i], capture_output=True, timeout=100)
                open(os.path.join(a.workdir, "STOP_REPORT.md"), "w").write(f"# STOP_REPORT\n- T4b auto-stop: {ev['trigger']}\n- app stopped: {ids}\n")
                say(a.status, "AUTO-STOP: " + ev["trigger"] + " (needs the author decision)"); return 0
        except Exception as e:
            print("watch error", type(e).__name__, e, flush=True)
        time.sleep(120)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workdir", default=os.path.expanduser("~/crater-modal-stage/W_T4B")); ap.add_argument("--status", default=os.path.expanduser("~/crater-modal-stage/crater/results/modal_runs/STATUS.md"))
    ap.add_argument("--stage-dir", default="T4b_selfplay_base"); ap.add_argument("--once"); ap.add_argument("--max-usd", type=float, default=float(os.environ.get("T4B_MAX_USD", "1e9"))); sys.exit(main(ap.parse_args()))
