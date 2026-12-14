#!/usr/bin/env python3
"""T4d START CHECK + auto-STOP for T4d_min (crater_p1_min: original reward + equal-hp cap -0.5 + off-map term; from T4 f1 update 60). Runs on the private host, read-only until a trigger fires. Reuses t4b_watch (evaluate: >900 s update, no valid move; check_opp: opponent log).
  every 120 s: updates.jsonl, p1_games.jsonl, LEDGER.json, checkpoint listing of W/stages/<stage>/.
  after 3 collections: ONE STATUS line: seconds/step, own-invalid, round-cap share, cap-EQUAL share, off-map shot share, reward parts (outcome / off-map), means over the first 3 collections.
  TRIGGERS (STOP file + modal app stop + STOP_REPORT + STATUS): step_time > 900 s, no valid move, own spend (LEDGER seconds x 9.5/3600) >= --max-usd (16), or checkpoint-<stop_step> saved and settled (= update 20: the planned stop).
usage: t4d_watch.py --workdir W_T4D --stage-dir T4d_min --max-usd 16 --stop-after-step 40 [--once-games FILE]"""
import argparse, json, os, re, subprocess, sys, time, statistics as S
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t4b_watch as B

def parts_report(games, rows):
    """-> report str or None. games: p1_games lines (deduped by (update_index, slot), last wins); first 3 collections = update_index < 6 (2 steps each)."""
    by = {}
    for g in games: by[(g["update_index"], g["slot"])] = g
    G = [g for g in by.values() if g["update_index"] < 6]
    if not G: return None
    mean = lambda xs: round(S.mean(xs), 3) if xs else None
    rc = [g["stats"].get("reward_components") for g in G]; rc = [x for x in rc if x]
    part = lambda k: mean([x[k] for x in rc])
    n = len(G); kinds = [g["stats"].get("end_kind") for g in G]
    cap = sum(k in ("cap", "cap_draw") for k in kinds) / n; cap_eq = sum(k == "cap_draw" for k in kinds) / n
    own_inv = sum(1 for g in G if g["stats"].get("end_kind") == "invalid" and g["stats"].get("invalid_side") == "own") / n
    shots = sum(g["stats"].get("own_shots", 0) for g in G); off = sum(g["stats"].get("own_offmap", 0) for g in G)
    flat = [B.flat(r) for r in rows]; sec = [round(x["step_time"]) for x in flat[:6] if x.get("step_time")]
    ov = [g["stats"].get("own_valid", 0) for g in G]; rounds = [g["stats"].get("rounds", 0) for g in G]
    return ("T4d START CHECK (first 3 collections, %d games): seconds/step %s; own-invalid %.3f; round-cap share %.3f (equal-hp cap %.3f); off-map shot share %s (%d/%d); reward parts mean outcome %s off-map %s; total reward %s; own valid turns/game %s of %s rounds/game" % (
        n, sec, own_inv, cap, cap_eq, round(off / shots, 3) if shots else None, off, shots, part("outcome"), part("offmap"), mean([g["reward"] for g in G]), mean(ov), mean(rounds)))

def main(a):
    if a.once_games:
        print(parts_report([json.loads(l) for l in open(a.once_games) if l.strip()], [])); return 0
    vol = f"W/stages/{a.stage_dir}"; tu, tp, tg, tl = ("/tmp/t4d_" + n for n in ("u.jsonl", "p.jsonl", "g.jsonl", "ledger.json")); reported = False; opp_state = {"ok": False, "alerted": False}
    sh = lambda c, t=100: subprocess.run(c, capture_output=True, text=True, timeout=t)
    def get(src, dst):
        if os.path.exists(dst): os.remove(dst)                                               # a failed get must never leave a STALE file (it made the first alert count the old run's 2 rows)
        return sh(["modal", "volume", "get", "crater", src, dst, "--force"]).returncode == 0
    while True:
        try:
            get(f"{vol}/ckpt/updates.jsonl", tu); rows = [json.loads(l) for l in open(tu) if l.strip()] if os.path.exists(tu) else []
            try: B.check_opp(a.stage_dir, len(rows), opp_state, a.status, label="t4d-watch", run="T4d_min")
            except Exception as e: print("opp check error", type(e).__name__, e, flush=True)
            trig = B.evaluate(rows)["trigger"]
            if get(f"{vol}/LEDGER.json", tl):
                usd = json.load(open(tl)).get("seconds", 0) * 9.5 / 3600
                if usd >= a.max_usd and not trig: trig = f"own spend {usd:.2f} USD >= {a.max_usd} USD cap"
            if not reported and len(rows) >= 3 and get(f"{vol}/p1_games.jsonl", tg):
                rep = parts_report([json.loads(l) for l in open(tg) if l.strip()], rows)
                if rep: B.say(a.status, rep, "T4d watcher"); reported = True
            ls = sh(["modal", "volume", "ls", "crater", f"{vol}/ckpt/checkpoint-{a.stop_after_step}"])
            if not trig and ls.returncode == 0 and "trainer_state.json" in ls.stdout:
                time.sleep(90); trig = f"PLANNED STOP: checkpoint-{a.stop_after_step} (update {a.stop_after_step // 2}) saved; continue only on release"
            if trig:
                open(os.path.join(a.workdir, "STOP"), "w").write("T4d watcher: " + trig + "\n")
                log = os.path.join(a.workdir, "stages", a.local_stage, "stage.log"); ids = []
                if os.path.exists(log): ids = list(dict.fromkeys(re.findall(r"ap-[A-Za-z0-9]+", open(log, errors="ignore").read())))[-1:]
                for i in ids: sh(["modal", "app", "stop", "--yes", i])
                open(os.path.join(a.workdir, "STOP_REPORT.md"), "w").write(f"# STOP_REPORT\n- T4d stop: {trig}\n- app stopped: {ids}\n")
                B.say(a.status, "T4d STOP: " + trig, "T4d watcher"); return 0
        except Exception as e: print("watch error", type(e).__name__, e, flush=True)
        time.sleep(120)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workdir", default=os.path.expanduser("~/crater-modal-stage/W_T4D")); ap.add_argument("--status", default=os.path.expanduser("~/crater-modal-stage/crater/results/modal_runs/STATUS.md"))
    ap.add_argument("--stage-dir", default="T4d_min"); ap.add_argument("--max-usd", type=float, default=16.0); ap.add_argument("--stop-after-step", type=int, default=40); ap.add_argument("--once-games"); ap.add_argument("--local-stage", default="T4d_selfplay_min")
    sys.exit(main(ap.parse_args()))
