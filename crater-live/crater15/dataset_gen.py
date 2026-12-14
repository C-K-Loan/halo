#!/usr/bin/env python3
"""Crater 1.5 teacher dataset generator: 80 self-play games (8 kinds x 10 fresh maps from the manifest), Mistral Small 4 (mistral-small-2603, reasoning none) both seats,
locked prompt templates/P1.txt, 25-round cap. WRITTEN, NEVER RUN with a real key by this code's author: it REFUSES to run without --go.
  python3 -m crater15.dataset_gen run --go --hard-usd 6.0 [--max-usd X] [--game-usd X] [--types T1,T8] [--per-type N] [--limit N] [--ids T1-g01,...] [--concurrency N] [--wave wave1] [--dry-run]
  python3 -m crater15.dataset_gen status [--out DIR ...]       counts per map type + page results/crater15_dataset-status.html (no model call)
  python3 -m crater15.wave1 --go                                 = run --per-type 1 --go --wave wave1 (8 games, one per type; hard cap 0.60 USD total, 0.15 per game)
Calls go through selfplay.Caller (raw request+response logged BEFORE parsing, one network retry on 429/5xx) and selfplay.run_tg (teacher-gen semantics: an invalid turn is
replayed up to 2 times, a seat that fails 3 times aborts the game and the game restarts, max 2 restarts, same seed = same map). selfplay.py is not edited.
RESUME: a game is its manifest id (type + seed). A game with summary.json is FINISHED and skipped on restart (summary.json is written last, atomically = the commit marker).
  Every call and every finished round is appended to the game's calls.jsonl with flush+fsync. A HALF-PLAYED game (calls.jsonl but no summary.json) is DISCARDED and replayed from the
  seed (deterministic, simplest; resuming mid-game would need the teacher history rebuilt): its partial log is renamed to calls.partial-<UTC>.jsonl (kept, never deleted) and its cost is
  counted in the budget forever.
STOP: Ctrl-C (first = clean stop, second = hard exit) or `touch <out folder>/STOP`: no new call is sent, calls already in flight return and are logged, the running games are left
  half-played (discarded + replayed on the next start), all files are written atomically (temp file + rename), so no half-written JSON. Delete STOP before starting again (start refuses while it exists).
BUDGET: --hard-usd = total cap over the run folder (cumulative over restarts: finished games + discarded partials), a call whose worst case would pass it is not sent (backstop, as before).
  --game-usd = per-game cap (a game that hits it is recorded as dropped 'game_cap', the job goes on). --max-usd = checked BEFORE every game: stop when spent + (games in flight + 1) x the
  EXPECTED cost of a clean 25-round game (no retries, measured mean tokens) would pass it. (Worst case is NOT used there: with restarts it is 1.25 USD per game and would stop any job at once.)
KEEP RULE: only the WINNER's accepted moves are kept (prompt, answer, parsed action, round, seat). Dropped and counted: draws (cap with equal hp, double kill), games ended by an invalid
answer, games that gave up after restarts, game-cap stops. Export for SFT: crater15/dataset_export.py."""
from __future__ import annotations
import argparse, datetime, json, os, signal, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, selfplay as S, dataset_maps as D, prompt as Pr

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.path.normpath(os.path.join(HERE, "..", "research", "kb"))
STATUS_PAGE = os.path.join(KB, "crater15-dataset-status.html")
MEAN_IN, MEAN_OUT = 2300, 1150            # measured mean tokens per call (selfplay_kind)
WAVES = {"wave1": {"dir": os.path.join(HERE, "runs_wave1"), "layout": "kind-seed", "per_type": 1, "hard_usd": 0.60, "game_usd": 0.15, "file": os.path.join(D.OUT_DIR, "wave1.json"),
                   "note": "wave 1 = one game per map type T1..T8 (the first manifest game of each type), reviewed by the author before the rest; counts as part of the dataset"}}
PROMPT = "P1"
TEACHER_TEMPERATURE = 0.65   # the author 2026-12-11: more variety between games than 0.3, lower invalid rate than 1.0. top_p is NOT sent (API default). The 5-round and cells samples used 0.3 (selfplay.TEMP).


def classify(end, status):
    """-> (keep, reason). Winner moves kept only for a decided, completed game."""
    if status != "completed": return False, status                         # gave_up | hard_cap | aborted
    if not end: return False, "unfinished"
    if end["kind"] in ("invalid", "double_invalid"): return False, "invalid_end"
    if end.get("winner") is None: return False, "draw"
    return True, "kept"


def winner_rows(calls_path, run, winner, game):
    """Accepted parsed records of the completed `run` for the winner's seat, joined to the raw request/response (join key run+call)."""
    raw, rows = {}, []
    recs = [json.loads(l) for l in open(calls_path)]
    for r in recs:
        if r["kind"] == "raw" and r.get("run") == run: raw[r["call"]] = r
    seat = "AB"[winner]
    for r in recs:
        if r["kind"] == "parsed" and r.get("run") == run and r.get("accepted") and r["seat"] == seat:
            q = raw[r["call"]]; resp = q["response"]["choices"][0]["message"].get("content")
            rows.append({"game": game["id"], "kind_id": game["kind_id"], "map_seed": game["map_seed"], "round": r["round"], "seat": seat, "prompt": q["request"]["messages"][0]["content"],
                         "response": resp, "action": r["action"], "box": r["box"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "split": game.get("split", "train")})
    return rows




# ------------------------------------------------------------------ files, stop, budget helpers
def now_utc(): return datetime.datetime.now(datetime.timezone.utc)
def stamp(): return now_utc().strftime("%Y%m%dT%H%M%S.%fZ")


def atomic_write(path, text):
    """temp file in the same folder + fsync + rename: a reader never sees a half-written file."""
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w") as f: f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj): atomic_write(path, json.dumps(obj, indent=1))


def fsync_append(path, line):
    with open(path, "a") as f: f.write(line + "\n"); f.flush(); os.fsync(f.fileno())


class StopNow(S.HardCap):
    """Raised before a call when a stop was requested (run_tg handles it like a hard cap: logs match_end hard_cap and returns)."""


class Stop:
    """Stop request = Ctrl-C / SIGTERM (first one) or the file <out>/STOP."""
    def __init__(self, path=None): self.ev, self.path, self.old = threading.Event(), path, {}
    def should(self): return self.ev.is_set() or bool(self.path and os.path.exists(self.path))
    def install(self):
        def h(sig, frm):
            if self.ev.is_set(): raise KeyboardInterrupt
            self.ev.set(); print("\nSTOP requested: no new call will be sent; calls in flight finish and are logged; running games are discarded and replayed on the next start (Ctrl-C again = hard exit)", file=sys.stderr)
        for sg in (signal.SIGINT, signal.SIGTERM): self.old[sg] = signal.signal(sg, h)
    def restore(self):
        for sg, o in self.old.items(): signal.signal(sg, o)
        self.old = {}


def game_dir(g, out_dir, layout="games"):
    return os.path.join(out_dir, f"{g['kind']}-{g['map_seed']}") if layout == "kind-seed" else os.path.join(out_dir, "games", g["id"])


def all_dirs(g, out_dir, layout="games"):
    """Every place a finished result of this game may live: this run folder (its layout) and the wave folders (a wave game counts toward the dataset)."""
    ds = [game_dir(g, out_dir, layout)] + [game_dir(g, w["dir"], w["layout"]) for w in WAVES.values()]
    return list(dict.fromkeys(ds))


def read_json(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None


def find_summary(g, out_dir, layout="games"):
    for d in all_dirs(g, out_dir, layout):
        sm = read_json(os.path.join(d, "summary.json"))
        if sm: return sm, d
    return None, None


def log_cost(path):
    """USD of every answered call in a calls file (from the logged usage)."""
    tot = 0.0
    try:
        for l in open(path):
            if '"response"' not in l: continue
            r = json.loads(l); u = (r.get("response") or {}).get("usage") or {}
            tot += (u.get("prompt_tokens", 0) * S.PM_IN + u.get("completion_tokens", 0) * S.PM_OUT) / 1e6
    except OSError: pass
    return tot


def partial_files(d):
    try: return sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("calls.partial-"))
    except OSError: return []


def discard_partial(d):
    """A calls.jsonl without summary.json is a half-played game: keep it under a clearly named file, replay the game from the seed."""
    p = os.path.join(d, "calls.jsonl")
    if os.path.exists(p) and os.path.getsize(p):
        q = os.path.join(d, f"calls.partial-{stamp()}.jsonl"); os.replace(p, q); return q
    return None


def prior_spent(manifest, out_dir, layout):
    """Cumulative cost already in this run folder: finished games + every kept partial log."""
    tot = 0.0
    for g in manifest["games"]:
        d = game_dir(g, out_dir, layout); sm = read_json(os.path.join(d, "summary.json"))
        tot += (sm["spent_usd"] if sm else log_cost(os.path.join(d, "calls.jsonl")) if os.path.exists(os.path.join(d, "calls.jsonl")) else 0.0)
        tot += sum(log_cost(p) for p in partial_files(d))
    return tot


def select_games(manifest, only=None, types=None, per_type=None, limit=None):
    gs = [g for g in manifest["games"] if g.get("status") == "active"]
    if types: gs = [g for g in gs if g["kind_id"] in types]
    if only: gs = [g for g in gs if g["id"] in only]
    if per_type:
        seen, out = {}, []
        for g in gs:
            seen[g["kind_id"]] = seen.get(g["kind_id"], 0) + 1
            if seen[g["kind_id"]] <= per_type: out.append(g)
        gs = out
    return gs[:limit] if limit else gs


def estimate_game(g, rounds=P.CAP_ROUNDS, max_tokens=4096, restarts=S.TG_MAX_RESTARTS, game_usd=None):
    """No model call. first-prompt chars are real (round 1 of this map); later rounds use the measured rendered sizes of cost.json."""
    P.new_game = D.forced_new_game; gm = P.Game(g["map_seed"]); tp = S.template_path(PROMPT)
    c1 = len(Pr.build_prompt(gm, 0, tp)[0]); cj = read_json(os.path.join(D.OUT_DIR, "cost.json")) or {}; rc = cj.get("rendered_chars_by_round", {}); plateau = cj.get("plateau_chars", 6100)
    per = [c1] + [rc.get(str(r), plateau) for r in range(2, rounds + 1)]
    worst_att = sum(2 * S.TG_ATTEMPTS * ((c / S.CHARS_PER_TOK_WORST) * S.PM_IN + max_tokens * S.PM_OUT) / 1e6 for c in per)
    worst_all = worst_att * (1 + restarts); pair = 2 * (MEAN_IN * S.PM_IN + MEAN_OUT * S.PM_OUT) / 1e6
    return {"first_prompt_chars": c1, "worst_usd": min(worst_all, game_usd) if game_usd else worst_all, "worst_uncapped_usd": worst_all, "expected_full_usd": rounds * pair, "expected_typical_usd": 8 * pair}


# ------------------------------------------------------------------ the job
def run_job(manifest, out_dir, factory, hard_usd, only=None, max_restarts=S.TG_MAX_RESTARTS, rounds=P.CAP_ROUNDS, types=None, per_type=None, limit=None, max_usd=None, game_usd=None,
            layout="games", concurrency=1, stop=None, wave=None, say=print, max_tokens=4096):
    """factory(run_id, calls_path, budget) -> a selfplay.Caller (tg=True). Returns the report dict (also written to out_dir/report.json, atomically)."""
    os.makedirs(out_dir, exist_ok=True); tp = S.template_path(PROMPT); _, meta = S.Pr.load_template(tp); grammar = meta.get("grammar", "json")
    P.new_game = D.forced_new_game                                          # kind comes from the seed; Game(seed) in run_tg then builds the dataset map
    stop = stop or Stop(os.path.join(out_dir, "STOP")); lock = threading.Lock(); sel = select_games(manifest, only, types, per_type, limit)
    rep = {"games_total": len(sel), "games_done": 0, "kept_games": 0, "kept_rows": 0, "dropped": {}, "spent_usd": 0.0, "hard_usd": hard_usd, "max_usd": max_usd, "game_usd": game_usd,
           "stopped": None, "failed": [], "interrupted": []}
    st = {"spent": prior_spent(manifest, out_dir, layout), "reserved": 0.0, "inflight": [], "stopped": None}; spent_prior = st["spent"]
    runlog = os.path.join(out_dir, "run_log.jsonl")
    wf = WAVES[wave]["file"] if wave else None

    def event(**kw): fsync_append(runlog, json.dumps({"ts": now_utc().isoformat(), "spent_usd": round(st["spent"], 6), **kw}))
    def state(**kw): atomic_json(os.path.join(out_dir, "state.json"), {"pid": os.getpid(), "updated": now_utc().isoformat(), "running": kw.pop("running", True), "current": list(st["inflight"]), "spent_usd": round(st["spent"], 6),
                                                                  "hard_usd": hard_usd, "max_usd": max_usd, "stopped": st["stopped"], "selected": [g["id"] for g in sel], **kw})
    def wave_status(g, text):
        if not wf: return
        with lock:
            w = read_json(wf)
            if not w: return
            for e in w["games"]:
                if e["id"] == g["id"]: e["status"] = text; e["updated"] = now_utc().isoformat()
            atomic_json(wf, w)

    todo = []
    for g in sel:
        sm, _ = find_summary(g, out_dir, layout)
        if sm: _count(rep, sm); continue                                    # resume: finished game, not played again (its cost is in spent_prior if it lives in this folder)
        todo.append(g)
    exp_cache = {}
    def expected(g):
        if g["id"] not in exp_cache: exp_cache[g["id"]] = estimate_game(g, rounds, max_tokens, max_restarts, game_usd)["expected_full_usd"]
        return exp_cache[g["id"]]

    def play(g):
        with lock:                                                          # budget checks BEFORE the game
            if st["stopped"]: return
            if stop.should(): st["stopped"] = "stop_requested"; return
            remaining = hard_usd - st["spent"] - st["reserved"]
            if remaining <= 0: st["stopped"] = "hard_cap"; return
            if max_usd is not None and st["spent"] + (len(st["inflight"]) + 1) * expected(g) > max_usd:
                st["stopped"] = "max_usd"; return
            share = remaining / max(1, concurrency - len(st["inflight"]))     # fair share of the free budget per free worker slot (concurrency 1: all of it); the sum of reserved shares never passes the hard cap
            budget = min(share, game_usd) if game_usd else share; st["reserved"] += budget; st["inflight"].append(g["id"]); state()
        d = game_dir(g, out_dir, layout); os.makedirs(d, exist_ok=True); sp = os.path.join(d, "summary.json"); calls = os.path.join(d, "calls.jsonl")
        old = discard_partial(d); wave_status(g, "RUNNING"); event(event="game_start", game=g["id"], budget=round(budget, 6), discarded_partial=old)
        cl = None; out = {"status": "error"}
        try:
            cl = factory(uuid.uuid4().hex[:8], calls, budget)
            cl.log = lambda rec, p=calls: fsync_append(p, json.dumps(rec))     # every record (raw call, parsed, finished round) flushed + fsynced at once
            orig_call = cl.call
            def call(text, meta, _o=orig_call):
                if stop.should(): cl.stopped = True; raise StopNow("stop requested")
                return _o(text, meta)
            cl.call = call; cl.stopped = False
            ms = D.make_state(g["map_seed"], g["kind"])
            cl.log({"kind": "map_info", "run": cl.run_id, "game_id": g["id"], "map_kind": g["kind"], "map_seed": g["map_seed"], "heights": ms.heights, "worms": [[w.id, w.x, w.hp] for w in ms.worms],
                    "wind_round1": P.wind_of(g["map_seed"], 0), "wave": wave})
            a = argparse.Namespace(prompt=PROMPT, seed=g["map_seed"], rounds=rounds, max_restarts=max_restarts, run_set=None)
            s = S.run_tg(a, cl, tp, grammar, d)
            recs = [json.loads(l) for l in open(calls)]
            done = next((r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed"), None)
            if cl.stopped: out = {"status": "stopped"}
            elif s["status"] == "hard_cap" and not (game_usd and budget >= game_usd - 1e-12): out = {"status": "job_cap"}
            else:
                if s["status"] == "hard_cap": keep, why = False, "game_cap"
                else: keep, why = classify(done.get("end") if done else None, s["status"])
                rows = winner_rows(calls, done["run"], done["end"]["winner"], g) if keep else []
                atomic_write(os.path.join(d, "kept_rows.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
                sm = {"id": g["id"], "kind_id": g["kind_id"], "kind": g["kind"], "map_seed": g["map_seed"], "status": s["status"], "end": done.get("end") if done else None,
                      "rounds_played": done.get("rounds_played") if done else None, "run_attempts": s["run_attempts"], "restarts": s["restarts"], "keep": keep, "why": why, "kept_rows": len(rows),
                      "spent_usd": s["spent_usd"], "discarded_partials": len(partial_files(d)), "discarded_partial_usd": round(sum(log_cost(p) for p in partial_files(d)), 6),
                      "wave": wave, "finished_at": now_utc().isoformat()}
                atomic_json(sp, sm); out = {"status": "done", "sm": sm}                    # summary.json LAST = the commit marker of a finished game
        except Exception as e:                                              # one failing game never stops the others
            out = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        finally:
            sp_usd = cl.spent if cl is not None else 0.0
            if out["status"] != "done" and os.path.exists(calls): discard_partial(d)    # unfinished: partial log kept under its own name, replayed from the seed next time
            with lock:
                st["reserved"] -= budget; st["spent"] += sp_usd; st["inflight"].remove(g["id"])
                if out["status"] == "done": _count(rep, out["sm"])
                elif out["status"] == "error": rep["failed"].append({"id": g["id"], "error": out["error"]})
                elif out["status"] == "stopped": rep["interrupted"].append(g["id"]); st["stopped"] = st["stopped"] or "stop_requested"
                elif out["status"] == "job_cap": st["stopped"] = "hard_cap"; rep["interrupted"].append(g["id"])
                state()
        text = {"done": lambda: f"{out['sm']['status']} / {out['sm']['why']} ({out['sm']['rounds_played']} rounds)", "error": lambda: "ERROR " + out.get("error", ""), "stopped": lambda: "STOPPED (partial discarded)",
                "job_cap": lambda: "HARD CAP (partial discarded)"}[out["status"]]()
        wave_status(g, text); event(event="game_end", game=g["id"], outcome=out["status"], game_usd=round(sp_usd, 6), detail=text)
        say(f"{g['id']} {g['kind']} seed {g['map_seed']}: {text}; game ${sp_usd:.4f}; RUNNING TOTAL ${st['spent']:.4f} of hard cap ${hard_usd}" + (f" (max-usd {max_usd})" if max_usd else ""))

    state(); event(event="job_start", selected=[g["id"] for g in sel], todo=[g["id"] for g in todo], hard_usd=hard_usd, max_usd=max_usd, concurrency=concurrency)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex: list(ex.map(play, todo))
    rep["stopped"] = st["stopped"]; rep["spent_usd"] = round(st["spent"], 6); rep["spent_this_invocation_usd"] = round(st["spent"] - spent_prior, 6)
    kept = []
    for g in manifest["games"]:                                             # kept.jsonl is rebuilt from the per-game files: re-runnable, never half-written
        d = game_dir(g, out_dir, layout); sm = read_json(os.path.join(d, "summary.json"))
        if sm and sm.get("keep") and os.path.exists(os.path.join(d, "kept_rows.jsonl")): kept.append(open(os.path.join(d, "kept_rows.jsonl")).read())
    atomic_write(os.path.join(out_dir, "kept.jsonl"), "".join(kept))
    atomic_json(os.path.join(out_dir, "report.json"), rep); state(running=False); event(event="job_end", stopped=rep["stopped"], games_done=rep["games_done"])
    return rep


def _count(rep, sm):
    rep["games_done"] += 1
    if sm["keep"]: rep["kept_games"] += 1; rep["kept_rows"] += sm["kept_rows"]
    else: rep["dropped"][sm["why"]] = rep["dropped"].get(sm["why"], 0) + 1


# ------------------------------------------------------------------ wave file, dry run, status
def ensure_wave_file(wave, manifest, games):
    """results/crater15_dataset/wave1.json: which games are in the wave. Created with status NOT RUN YET; never overwritten when it exists."""
    w = WAVES[wave]
    if os.path.exists(w["file"]): return read_json(w["file"])
    obj = {"wave": wave, "note": w["note"], "template": "templates/P1.txt (locked)", "model": "mistral-small-2603, reasoning none", "temperature": TEACHER_TEMPERATURE, "max_tokens": 4096, "round_cap": 25,
           "caps_usd": {"per_game": w["game_usd"], "wave_total": w["hard_usd"]}, "out_dir": os.path.relpath(w["dir"], os.path.dirname(HERE)), "run_command": "python3 -m crater15.wave1 --go",
           "games": [{"id": g["id"], "kind_id": g["kind_id"], "kind": g["kind"], "map_seed": g["map_seed"], "dir": f"{g['kind']}-{g['map_seed']}", "status": "NOT RUN YET"} for g in games]}
    atomic_json(w["file"], obj); return obj


def dry_run_list(m, a, sel, layout, out_dir, game_usd, hard_usd):
    P.new_game = D.forced_new_game; tw = te = tt = 0.0
    print(f"\nGAMES THAT WOULD BE PLAYED ({len(sel)}; finished ones are skipped at start); out folder {out_dir}; layout {layout}; concurrency {a.concurrency}; per-game cap {game_usd}; hard cap {hard_usd}; max-usd {a.max_usd}")
    for g in sel:
        sm, where = find_summary(g, out_dir, layout); e = estimate_game(g, P.CAP_ROUNDS, a.max_tokens, a.max_restarts, game_usd); s = D.make_state(g["map_seed"], g["kind"])
        print(f"- {g['id']} {g['kind_id']} {g['kind']} seed {g['map_seed']}  start {{A1:{s.worms[0].x}, B1:{s.worms[1].x}}}  wind r1 {P.wind_of(g['map_seed'], 0):+d}  first prompt {e['first_prompt_chars']} chars  "
              f"worst ${e['worst_usd']:.4f}  expected typical(8 rounds) ${e['expected_typical_usd']:.4f}  25 rounds ${e['expected_full_usd']:.4f}" + (f"  ALREADY FINISHED ({where}), skipped" if sm else ""))
        if not sm: tw += e["worst_usd"]; te += e["expected_full_usd"]; tt += e["expected_typical_usd"]
    print(f"TOTAL to play: worst ${min(tw, hard_usd):.4f} (sum of per-game worst cases = ${tw:.4f}: every call at max_tokens, 3 attempts, 2 restarts, capped per game; the hard cap {hard_usd} binds first), expected typical ${tt:.4f}, expected if every game runs 25 rounds ${te:.4f}")


def status(manifest, dirs, page=STATUS_PAGE, write=True):
    """Per type: done / running / pending (+ stopped/partial), kept and dropped by reason, rounds, cost. No model call. -> dict; writes the page."""
    types = {}; running_ids = set(); alive = False
    for od, lay in dirs:
        stt = read_json(os.path.join(od, "state.json")) or {}
        try: alive_pid = bool(stt.get("pid")) and stt.get("running") and (os.kill(stt["pid"], 0) or True)
        except OSError: alive_pid = False
        if alive_pid: running_ids |= set(stt.get("current", [])); alive = True
    last = ""
    for g in manifest["games"]:
        if g.get("status") != "active": continue
        t = types.setdefault(g["kind_id"], {"kind": g["kind"], "total": 0, "done": 0, "running": 0, "pending": 0, "partial": 0, "kept": 0, "dropped": {}, "rounds": 0, "usd": 0.0})
        t["total"] += 1; sm, where = find_summary(g, *dirs[0]) if len(dirs) == 1 else (None, None)
        if len(dirs) > 1:
            for od, lay in dirs:
                sm, where = find_summary(g, od, lay)
                if sm: break
        if sm:
            t["done"] += 1; t["rounds"] += sm.get("rounds_played") or 0; t["usd"] += sm["spent_usd"] + sm.get("discarded_partial_usd", 0)
            if sm["keep"]: t["kept"] += 1
            else: t["dropped"][sm["why"]] = t["dropped"].get(sm["why"], 0) + 1
            last = max(last, sm.get("finished_at", ""))
        elif g["id"] in running_ids: t["running"] += 1
        else:
            t["pending"] += 1
            for od, lay in dirs:
                d = game_dir(g, od, lay)
                if partial_files(d) or os.path.exists(os.path.join(d, "calls.jsonl")): t["partial"] += 1; t["usd"] += sum(log_cost(p) for p in partial_files(d)) + (log_cost(os.path.join(d, "calls.jsonl")) if os.path.exists(os.path.join(d, "calls.jsonl")) else 0); break
    tot = {k: sum(t[k] for t in types.values()) for k in ("total", "done", "running", "pending", "partial", "kept", "rounds", "usd")}
    drop = {}
    for t in types.values():
        for k, v in t["dropped"].items(): drop[k] = drop.get(k, 0) + v
    tot["dropped"] = drop; res = {"types": types, "total": tot, "worker_alive": alive, "last_game_finished": last, "updated": now_utc().isoformat(timespec="seconds"), "dirs": [d for d, _ in dirs]}
    if write: atomic_write(page, status_html(res))
    return res


def rx_block():
    """Extra rubrics section (aim at old vs new position, first action, both hit) from the rubrics_extra sidecar; never fails the status page."""
    try:
        from crater15 import rubrics_extra as RX
        return RX.status_section(RX.read_sidecar())
    except Exception as e: return f"<p class=m>extra rubrics unavailable: {e!r}</p>"


def rz_block():
    """Reasoning metrics per map type + T ALL (mean over all maps) from results/crater15_dashboard.json; collapsed table; never fails the status page."""
    try:
        D = json.load(open(os.path.join(KB, "crater15-dashboard.json")))
        def v(m, k, f): c = (m or {}).get(k) or {}; return "n/a" if c.get("v") is None else f(c["v"])
        pc = lambda x: f"{100 * x:.1f}%"; rows = ""
        for r in D["rows"] + ([D["allrow"]] if D.get("allrow") else []):
            m = r.get("m"); nm = "<b>T ALL: mean over all maps</b>" if r.get("all") else f"{r['id']} {r['kind']}"
            rows += f"<tr{' class=tot' if r.get('all') else ''}><td>{nm}</td><td>{r['n_games']}</td><td>{v(m, 'words', lambda x: f'{x:.0f}')}</td><td>{v(m, 'tout', lambda x: f'{x:.0f}')}</td><td>{v(m, 'cut', pc)}</td><td>{v(m, 'retry', lambda x: f'{x:.3f}')}</td><td>{v(m, 'valid', pc)}</td></tr>"
        return ("<h2>Reasoning metrics per map type</h2><p class=m>Words of reasoning per reply, reply tokens per game, share of replies cut off at the token cap, retries per call, valid answers. Length is neutral (not good or bad by itself). The last row is the mean over all maps (each type counts equally). Same numbers as the Reasoning group of <a href='crater15-maps-review.html'>the rubric page</a>.</p>"
                "<details class=tgl id=rz-det><summary style='display:inline-block;cursor:pointer;border:1px solid var(--l);border-radius:8px;padding:4px 12px;font:600 12px monospace;background:var(--s)'>Show / hide table</summary>"
                f"<table><tr><th>map type<th>games<th>words / reply<th>reply tokens / game<th>cut off<th>retries / call<th>valid</tr>{rows}</table></details>")
    except Exception as e: return f"<p class=m>reasoning metrics unavailable: {e!r}</p>"


def status_html(r):
    import html; E = html.escape
    rows = "".join(f"<tr><td>{k}</td><td>{E(t['kind'])}</td><td>{t['done']}</td><td>{t['running']}</td><td>{t['pending']}</td><td>{t['partial']}</td><td>{t['kept']}</td><td>{E(', '.join(f'{a} {b}' for a, b in sorted(t['dropped'].items())) or '-')}</td><td>{t['rounds']}</td><td>${t['usd']:.4f}</td></tr>" for k, t in sorted(r["types"].items()))
    T = r["total"]
    rows += f"<tr class=tot><td colspan=2>total ({T['total']} games)</td><td>{T['done']}</td><td>{T['running']}</td><td>{T['pending']}</td><td>{T['partial']}</td><td>{T['kept']}</td><td>{E(', '.join(f'{a} {b}' for a, b in sorted(T['dropped'].items())) or '-')}</td><td>{T['rounds']}</td><td>${T['usd']:.4f}</td></tr>"
    return ("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Crater 1.5 dataset status</title><style>"
            ":root{--bg:#edf1ec;--s:#fff;--fg:#16201a;--m:#5a6960;--l:#d2dad3;--ok:#1d7a45}@media(prefers-color-scheme:dark){:root{--bg:#0e1411;--s:#161e1a;--fg:#e5ece7;--m:#93a39a;--l:#2a362f;--ok:#58c487;color-scheme:dark}}"
            "body{font:14px/1.45 system-ui,sans-serif;margin:0;background:var(--bg);color:var(--fg)}main{max-width:1100px;margin:0 auto;padding:16px}h1{font-size:19px}table{border-collapse:collapse;width:100%;background:var(--s);border:1px solid var(--l)}"
            "th,td{padding:6px 9px;border-bottom:1px solid var(--l);text-align:right}th:nth-child(-n+2),td:nth-child(-n+2),td:nth-child(8){text-align:left}.tot{font-weight:700}.m{color:var(--m);font-size:12px}h2{font-size:15px;margin:22px 0 6px}table.rx td:first-child,table.rx th:first-child{text-align:left}table.rx th{cursor:help;font-size:12px}</style><main>"
            f"<h1>Crater 1.5 teacher dataset: status</h1><p class=m style='font-size:14px'><b><a href='crater15-dataset-replays.html'>Watch the replays of all {r['total']['total']} teacher games</a></b> &middot; <a href='crater15-maps-review.html'>rubrics per map type</a> &middot; <a href='crater15-edge-cases.html'>edge cases to review</a> &middot; <a href='crater15-questions.html'>browse the questions</a></p><p class=m>Updated {r['updated']} (UTC). Generator running now: <b>{'YES' if r['worker_alive'] else 'no'}</b>. Last game finished: {E(r['last_game_finished'] or '-')}. Run folders: {E(', '.join(r['dirs']))}. Built from files only, no model call.</p>"
            "<table><tr><th>type</th><th>kind</th><th>done</th><th>running</th><th>pending</th><th>of pending: partial log</th><th>kept (winner moves)</th><th>dropped (draw, invalid_end, gave_up, game_cap)</th><th>rounds</th><th>cost</th></tr>" + rows +
            "</table><p class=m>done = summary.json written. pending with a partial log = was interrupted; it is discarded and replayed from its seed on the next start, its cost is counted. Stop: Ctrl-C or touch &lt;run folder&gt;/STOP.</p>" + rx_block() + rz_block() + "</main></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "status")); ap.add_argument("--go", action="store_true"); ap.add_argument("--hard-usd", type=float)
    ap.add_argument("--manifest", default=os.path.join(D.OUT_DIR, "manifest.json")); ap.add_argument("--out", action="append"); ap.add_argument("--only", "--ids", dest="only"); ap.add_argument("--temperature", type=float, default=TEACHER_TEMPERATURE); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=4096); ap.add_argument("--max-restarts", type=int, default=S.TG_MAX_RESTARTS)
    ap.add_argument("--types"); ap.add_argument("--per-type", type=int); ap.add_argument("--limit", type=int); ap.add_argument("--max-usd", type=float); ap.add_argument("--game-usd", type=float)
    ap.add_argument("--concurrency", type=int, default=8); ap.add_argument("--wave", choices=sorted(WAVES)); ap.add_argument("--page", default=STATUS_PAGE)
    a = ap.parse_args(argv); W = WAVES.get(a.wave) if a.wave else None
    layout = W["layout"] if W else "games"; out = (a.out[0] if a.out else (W["dir"] if W else os.path.join(D.OUT_DIR, "run")))
    if a.cmd == "status":
        m = json.load(open(a.manifest)); dirs = [(o, layout) for o in a.out] if a.out else [(os.path.join(D.OUT_DIR, "run"), "games")] + [(w["dir"], w["layout"]) for w in WAVES.values()]
        r = status(m, dirs, a.page); T = r["total"]
        for k, t in sorted(r["types"].items()): print(f"{k} {t['kind']:8s} done {t['done']:2d}/{t['total']}  running {t['running']}  pending {t['pending']}  kept {t['kept']}  dropped {t['dropped'] or '-'}  rounds {t['rounds']}  ${t['usd']:.4f}")
        print(f"TOTAL done {T['done']}/{T['total']} running {T['running']} pending {T['pending']} kept {T['kept']} dropped {T['dropped'] or '-'} rounds {T['rounds']} ${T['usd']:.4f}; generator running: {r['worker_alive']}; page {a.page}"); return r
    hard = a.hard_usd if a.hard_usd is not None else (W["hard_usd"] if W else None); game_usd = a.game_usd if a.game_usd is not None else (W["game_usd"] if W else None)
    per_type = a.per_type if a.per_type is not None else (W["per_type"] if W else None)
    m = json.load(open(a.manifest)); sel = select_games(m, set(a.only.split(",")) if a.only else None, set(a.types.split(",")) if a.types else None, per_type, a.limit)
    if a.dry_run:
        b = S.body("<prompt text of one turn>", a.max_tokens, a.temperature); print("DRY RUN: nothing sent, no key read. Request body (prompt text elided):\n" + json.dumps(b, indent=1)); print(f"temperature {b['temperature']}, top_p not sent (API default)")
        dry_run_list(m, a, sel, layout, out, game_usd, hard if hard else float("nan")); return
    if not a.go: raise SystemExit("refusing: dataset_gen run needs --go (only on the owner's own go; real model calls, real USD)")
    if hard is None or hard <= 0: raise SystemExit("refusing: give an explicit --hard-usd > 0 (total budget over all games)")
    if os.path.exists(os.path.join(out, "STOP")): raise SystemExit(f"refusing: {out}/STOP exists (a stop was requested); delete it to start")
    D.validate_manifest(m)
    if a.wave: ensure_wave_file(a.wave, m, sel)
    k = S.key(); f = lambda run_id, path, budget: S.Caller(run_id, PROMPT, path, k, budget, tg=True, max_tokens=a.max_tokens, temperature=a.temperature)
    stop = Stop(os.path.join(out, "STOP")); stop.install()
    try:
        rep = run_job(m, out, f, hard, set(a.only.split(",")) if a.only else None, a.max_restarts, types=set(a.types.split(",")) if a.types else None, per_type=per_type, limit=a.limit, max_usd=a.max_usd,
                      game_usd=game_usd, layout=layout, concurrency=a.concurrency, stop=stop, wave=a.wave, max_tokens=a.max_tokens)
    finally: stop.restore()
    print(json.dumps(rep, indent=1)); status(m, [(out, layout)], a.page)
    return rep


if __name__ == "__main__": main()
