#!/usr/bin/env python3
"""GAME-SCORE HARNESS (CPU-testable core). Side A against side B on the 240 fixed evaluation maps (results/crater15_eval/manifest.json), seat-balanced, sampling 0.6 / top-p 0.95, cap 4096 tokens, 25 rounds.
Each side is an adapter spec (opponents.py): bot:idle | bot:random | bot:naive[:NOISE] | bot:robust[:NOISE] | model:URL@NAME (vLLM; a second URL = the previous-stage model; the same URL for both sides = "itself")
| teacher (Mistral Small 4 API; needs --yes-api AND --max-usd). Score of A: win 1, draw 0.5, loss 0; an invalid answer ENDS the game and is a loss for that side (both invalid = draw), as par_sim / alt_sim.
Modes: par_sim (default, simultaneous rounds: the code path of crater15/base_selfplay_eval.py with one client per seat) and alt_sim (alternating turns, AltGame + alt_prompt; implemented as a flag, bot-tested only).
Maps: --per-type N takes e01..eN of each type (N=30: all 240 maps, default); --max-maps M = first M maps round-robin over the types (smoke). Seats: --seats parity (default: A's seat alternates with the map index, 15/15 per type;
one game per map = 240 games) | both (each map twice, A at seat 0 and at seat 1: 480 games, the paired design).
Output (--out, default results/game_score/<tag>): run_config.json, games.jsonl (one JSON line per finished game, fsync'd; RESUME skips them), summary.json (win rate, Wilson, per type, per seat, map bootstrap, invalid shares, tokens, usd).
STOP: `touch OUT/STOP` or SIGTERM: no new game, exit 0 (rerun resumes; a half-played game is replayed from its seed).
  python3 tools/game_score/game_score.py run --a bot:naive:12 --b bot:idle --per-type 3 --tag calib --dry-run
  python3 tools/game_score/game_score.py run --a model:http://127.0.0.1:8000@NAME --b bot:random --tag base-vs-random
  python3 tools/game_score/game_score.py summarize --out DIR   |   compare --a DIR1 --b DIR2   (paired bootstrap over maps, A minus B)
No model, API or GPU call is made by this file itself except through the chosen adapters; bots-only runs are pure CPU."""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, signal, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, "..", ".."))
for p in (HERE, CRATER):
    if p not in sys.path: sys.path.insert(0, p)
import opponents as O, stats as ST
from crater15 import par_sim as P, parse, prompt as Pr, dataset_maps as D

MANIFEST = os.path.join(CRATER, "results", "crater15_eval", "manifest.json"); OUT_ROOT = os.path.join(CRATER, "results", "game_score"); TEMPLATE = os.path.join(CRATER, "crater15", "templates", "P1.txt")
TEMP, TOP_P, MAX_TOKENS, ROUNDS = 0.6, 0.95, 4096, 25

class CallFailed(Exception): pass
class StopNow(Exception): pass

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fsync_append(path, rec, lock=threading.Lock()):
    with lock, open(path, "a") as f: f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
def atomic_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"; open(tmp, "w").write(json.dumps(obj, indent=1)); os.replace(tmp, path)

# ---- selection ---------------------------------------------------------------------------------------------------------------------
def select_maps(manifest, per_type=30, max_maps=0):
    gs = [g for g in manifest["games"] if g.get("split", "eval") == "eval"]; seen, out = {}, []
    for g in gs:
        i = seen.get(g["kind_id"], 0); seen[g["kind_id"]] = i + 1
        if i < per_type: out.append({**g, "idx": i})
    out.sort(key=lambda g: (g["idx"], int(g["kind_id"][1:])))                     # round-robin over the types: T1-e01, T2-e01, ...
    return out[:max_maps] if max_maps else out

def jobs_for(maps, seats):
    jobs = []
    for m in maps:
        n = int(m["kind_id"][1:]); par = (m["idx"] + n - 1) % 2                    # A's seat alternates with the map index inside a type, shifted by the type number: 15/15 per type of 30
        for s in ((par,) if seats == "parity" else (0, 1)): jobs.append((m, s))
    return jobs

# ---- one game ---------------------------------------------------------------------------------------------------------------------
class Side:
    def __init__(self): self.calls = self.invalid = self.cut = self.tin = self.tout = 0; self.usd = 0.0; self.secs = 0.0

REPLY_LOG = [None]; _RL_LOCK = threading.Lock()
def _log_reply(ad, game, seat, prompt_fn, seed, rec, p):
    """Additive per-call trace (the author: keep all traces): one JSON row per non-bot call in OUT/replies.jsonl. Never raises, never touches scoring."""
    try:
        if getattr(ad, "kind", "") == "bot": return
        row = {"map_seed": getattr(game, "seed", None), "seat": seat, "round": len(getattr(game, "rounds", None) or getattr(game, "turns", None) or []) + 1, "seed": seed, "prompt": prompt_fn(), "text": rec.get("text"), "finish": rec.get("finish"),
               "tokens_in": rec.get("tokens_in"), "tokens_out": rec.get("tokens_out"), "seconds": rec.get("seconds"), "invalid": p.get("invalid"), "move": p.get("action")}
        data = (json.dumps(row, default=str) + "\n").encode()
        with _RL_LOCK:
            fd = os.open(REPLY_LOG[0], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try: os.write(fd, data)
            finally: os.close(fd)
    except Exception: pass

def ask(ad, game, seat, prompt_fn, seed, view, grammar, side):
    rec = ad.reply(game, seat, prompt_fn, seed)
    if rec.get("error") or rec["finish"] == "error": raise CallFailed(str(rec.get("error"))[:200])
    p = parse.parse_reply(view, rec["text"], rec["finish"], grammar)
    if REPLY_LOG[0]: _log_reply(ad, game, seat, prompt_fn, seed, rec, p)
    side.calls += 1; side.invalid += p["invalid"] is not None; side.cut += rec["finish"] in parse.CUT; side.tin += rec["tokens_in"]; side.tout += rec["tokens_out"]; side.usd += rec.get("usd", 0.0); side.secs += rec["seconds"]
    return p

def play_game(job):
    """job = dict(spec_a, spec_b, map, seat_a, mode, rounds, cfg) -> row dict. Raises CallFailed / StopNow (the game is then not recorded)."""
    spec_a, spec_b, m, seat_a, mode, rounds, cfg = (job[k] for k in ("spec_a", "spec_b", "map", "seat_a", "mode", "rounds", "cfg"))
    P.new_game = D.forced_new_game; stop = cfg.get("stop_file")
    ad = {seat_a: O.make_adapter(spec_a, cfg), 1 - seat_a: O.make_adapter(spec_b, cfg)}; sides = {seat_a: Side(), 1 - seat_a: Side()}; seed = int(m["map_seed"]); t0 = time.time()
    tpl = Pr.load_template(TEMPLATE); grammar = tpl[1].get("grammar", "json")
    if mode == "par_sim":
        game = P.Game(seed, cap=rounds)
        for r in range(rounds):
            parsed = []
            for seat in (0, 1):
                if stop and os.path.exists(stop): raise StopNow()
                parsed.append(ask(ad[seat], game, seat, lambda s=seat: Pr.build_prompt(game, s, tpl)[0], (seed * 1000 + 2 * r + seat + cfg.get("sampling_seed", 0)) % 2**31, P.view(game.s, seat), grammar, sides[seat]))
            game.step(parsed)
            if game.end: break
        end, nrounds, hp = game.end, len(game.rounds), [w.hp for w in game.s.worms]
    elif mode == "alt_sim":
        from crater15 import alt_sim as AS, alt_prompt as AP, alt_config as AC
        first = AC.first_mover_for(m["game"], int(m["kind_id"][1:])); game = AS.AltGame(seed, rounds, first=first); atpl = Pr.load_template(AP.P1)
        while not game.end:
            if stop and os.path.exists(stop): raise StopNow()
            seat = game.mover()
            p = ask(ad[seat], game, seat, lambda s=seat: AP.build_prompt(game, s, atpl)[0], (seed * 1000 + game.ply + cfg.get("sampling_seed", 0)) % 2**31, game.view(seat), grammar, sides[seat]); game.step_turn(p)
        end, nrounds, hp = game.end, game.end.get("round", len(game.turns) // 2), [w.hp for w in game.s.worms]
    else: raise ValueError(f"unknown mode {mode!r}")
    if cfg.get("shot_log"):   # additive extra file only; the result row below is built from the same variables as before
        try:
            from game_score import shot_log as SL
        except ImportError:
            import shot_log as SL
        SL.append_rows(cfg["shot_log"], SL.shot_rows(game, mode, f"{m['id']}.a{seat_a}", seat_a))
    winner = end.get("winner"); bad_seats = [i for i, x in enumerate(end.get("invalid") or []) if x] if end["kind"] in ("invalid", "double_invalid") else []
    if end["kind"] == "invalid" and not bad_seats and end.get("invalid_seat") is not None: bad_seats = [end["invalid_seat"]]
    A, B = sides[seat_a], sides[1 - seat_a]
    return {"id": f"{m['id']}.a{seat_a}", "map": m["id"], "kind": m["kind_id"], "map_seed": seed, "mode": mode, "seat": seat_a, "a": spec_a, "b": spec_b, "end_kind": end["kind"], "winner": winner, "score": ST.score_of(winner, seat_a),
            "a_invalid": seat_a in bad_seats, "b_invalid": (1 - seat_a) in bad_seats, "rounds": nrounds, "hp": hp,
            "a_calls": A.calls, "a_invalid_replies": A.invalid, "a_cut": A.cut, "a_tokens_in": A.tin, "a_tokens_out": A.tout, "b_calls": B.calls, "b_invalid_replies": B.invalid, "b_cut": B.cut, "b_tokens_in": B.tin, "b_tokens_out": B.tout,
            "usd": round(A.usd + B.usd, 6), "gen_seconds": round(A.secs + B.secs, 2), "wall_seconds": round(time.time() - t0, 2), "finished_at": now()}

# ---- the run ----------------------------------------------------------------------------------------------------------------------
def is_bot(spec): return spec.startswith("bot:")

def plan(a, maps, jobs):
    teachers = sum((a.a == "teacher") + (a.b == "teacher") for _ in [0]) ; est = worst = 0.0
    if teachers: e, w = O.teacher_estimate(len(jobs) * teachers, a.expected_rounds, a.max_tokens, a.rounds); est, worst = e, w
    types = {}
    for m, _ in jobs: types[m["kind_id"]] = types.get(m["kind_id"], 0) + 1
    return {"games": len(jobs), "maps": len(maps), "per_type_games": dict(sorted(types.items())), "a": a.a, "b": a.b, "mode": a.mode, "seats": a.seats, "sampling": {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "rounds": a.rounds},
            "teacher_seats": teachers, "teacher_usd_expected": round(est, 3), "teacher_usd_worst": round(worst, 2),
            "model_tokens_est": (sum(not is_bot(s) and s != "teacher" for s in (a.a, a.b)) * len(jobs) * a.expected_rounds * 1000)}

def run(a):
    manifest = json.load(open(a.manifest)); maps = select_maps(manifest, a.per_type, a.max_maps); jobs = jobs_for(maps, a.seats); pl = plan(a, maps, jobs)
    uses_teacher = "teacher" in (a.a, a.b)
    if uses_teacher and not a.dry_run:
        if not a.yes_api or not a.max_usd: raise SystemExit("REFUSED: the teacher opponent spends API money: needs --yes-api AND --max-usd N (the author's explicit go)")
        if pl["teacher_usd_expected"] > a.max_usd: raise SystemExit(f"REFUSED: expected teacher cost ${pl['teacher_usd_expected']} is above --max-usd {a.max_usd}")
    if a.dry_run:
        print(json.dumps(pl, indent=1)); print("DRY RUN: nothing played, no model/API call made." + (f" Teacher: expected ${pl['teacher_usd_expected']}, worst case ${pl['teacher_usd_worst']} (needs --yes-api --max-usd)." if uses_teacher else "")); return pl
    out = a.out or os.path.join(OUT_ROOT, a.tag); os.makedirs(out, exist_ok=True); stopf = os.path.join(out, "STOP"); stop_ev = threading.Event()
    if threading.current_thread() is threading.main_thread(): signal.signal(signal.SIGTERM, lambda *_: stop_ev.set()); signal.signal(signal.SIGINT, lambda *_: stop_ev.set())
    cfgfile = os.path.join(out, "run_config.json"); cfg0 = {k: getattr(a, k) for k in ("a", "b", "mode", "seats", "per_type", "max_maps", "rounds", "temperature", "top_p", "max_tokens")}
    if getattr(a, "sampling_seed", 0): cfg0["sampling_seed"] = a.sampling_seed   # key only when set (old run_config.json still resumes)
    if os.path.exists(cfgfile) and json.load(open(cfgfile)) != cfg0: raise SystemExit(f"resume with different settings refused: use a new --tag/--out ({cfgfile})")
    atomic_json(cfgfile, cfg0); gf = os.path.join(out, "games.jsonl")
    done = {json.loads(l)["id"] for l in open(gf)} if os.path.exists(gf) else set()
    todo = [(m, s) for m, s in jobs if f"{m['id']}.a{s}" not in done]; print(f"{len(jobs)} games selected, {len(todo)} to play (finished ones are skipped)", flush=True)
    cfg = {"sampling_seed": getattr(a, "sampling_seed", 0), "temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "yes_api": a.yes_api, "max_usd": a.max_usd, "out_dir": out, "stop_file": stopf, "fake_clients": getattr(a, "fake_clients", {}), "fake_caller": getattr(a, "fake_caller", None)}
    if getattr(a, "reply_log", False): REPLY_LOG[0] = os.path.join(out, "replies.jsonl")   # additive trace file
    if getattr(a, "shot_log", False): cfg["shot_log"] = os.path.join(out, "shots.jsonl")   # additive extra file
    mk = lambda m, s: {"spec_a": a.a, "spec_b": a.b, "map": m, "seat_a": s, "mode": a.mode, "rounds": a.rounds, "cfg": cfg}; failed = []; t0 = time.time()
    def work(js):
        if stop_ev.is_set() or os.path.exists(stopf): return None
        m, s = js
        try: row = play_game(mk(m, s))
        except StopNow: return None
        except CallFailed as e: failed.append({"id": f"{m['id']}.a{s}", "error": str(e)}); print("call failed:", m["id"], e, flush=True); return None
        fsync_append(gf, row); print(f"[{time.strftime('%H:%M:%S')}] {row['id']} {row['end_kind']} winner={row['winner']} score={row['score']} rounds={row['rounds']}", flush=True); return row
    if a.procs > 1 and is_bot(a.a) and is_bot(a.b):
        with ProcessPoolExecutor(a.procs, initializer=lambda: os.nice(10)) as ex:
            futs = [ex.submit(play_game, mk(m, s)) for m, s in todo]
            for f in futs:
                if stop_ev.is_set() or os.path.exists(stopf): [x.cancel() for x in futs]; break
                try: row = f.result(); fsync_append(gf, row)
                except Exception as e: failed.append({"error": f"{type(e).__name__}: {e}"[:200]})
    else:
        with ThreadPoolExecutor(a.concurrency) as ex: list(ex.map(work, todo))
    summarize(out, a, failed, time.time() - t0, pl)
    if stop_ev.is_set() or os.path.exists(stopf): print("stopped; rerun the same command to resume"); sys.exit(0)

def load_rows(out): return [json.loads(l) for l in open(os.path.join(out, "games.jsonl"))] if os.path.exists(os.path.join(out, "games.jsonl")) else []

def summarize(out, a=None, failed=(), wall=0.0, pl=None):
    rows = load_rows(out); agg = ST.aggregate(rows, getattr(a, "bootstrap_reps", 10000) if a else 10000)
    n = len(rows); cfg = json.load(open(os.path.join(out, "run_config.json"))) if os.path.exists(os.path.join(out, "run_config.json")) else {}
    agg.update({"config": cfg, "failed_calls": list(failed), "usd": round(sum(r["usd"] for r in rows), 4), "a_tokens_out": sum(r["a_tokens_out"] for r in rows), "b_tokens_out": sum(r["b_tokens_out"] for r in rows),
                "a_calls": sum(r["a_calls"] for r in rows), "a_invalid_replies": sum(r["a_invalid_replies"] for r in rows), "wall_seconds_this_session": round(wall, 1), "written": now(), "manifest_sha256": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest()})
    ac = agg["a_calls"]; agg["a_invalid_reply_share"] = round(agg["a_invalid_replies"] / ac, 4) if ac else None
    atomic_json(os.path.join(out, "summary.json"), agg); s = agg["overall"]; print(f"A={cfg.get('a')} vs B={cfg.get('b')}: n={s['n']} W/D/L={s['win']}/{s['draw']}/{s['loss']} score={s['score']} Wilson95={s['wilson95']} map-bootstrap95={agg['map_bootstrap']['ci95']}"); return agg

def compare(a):
    ra, rb = load_rows(a.a), load_rows(a.b); r = ST.paired_bootstrap(ra, rb, a.bootstrap_reps); r["A"], r["B"] = a.a, a.b; print(json.dumps(r, indent=1))
    if getattr(a, "noise_run1", None) or getattr(a, "noise_file", None):   # ONE line with the noise band next to the difference
        import pair_report as PR; nb = json.load(open(a.noise_file)) if a.noise_file and os.path.exists(a.noise_file) else PR.try_noise("games", a.noise_run1, a.noise_run2)
        print(PR.pair_line(a.a, a.b, PR.games_units(a.a), PR.games_units(a.b), nb, a.bootstrap_reps, "games"))
    return r

def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--a", required=True); r.add_argument("--b", required=True); r.add_argument("--tag", default="run"); r.add_argument("--out"); r.add_argument("--manifest", default=MANIFEST)
    r.add_argument("--mode", choices=["par_sim", "alt_sim"], default="par_sim"); r.add_argument("--per-type", type=int, default=30); r.add_argument("--max-maps", type=int, default=0); r.add_argument("--seats", choices=["parity", "both"], default="parity")
    r.add_argument("--rounds", type=int, default=ROUNDS); r.add_argument("--temperature", type=float, default=TEMP); r.add_argument("--top-p", type=float, default=TOP_P); r.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    r.add_argument("--reply-log", action="store_true", help="also write every non-bot call (prompt, raw reply, finish, tokens, parsed move) to OUT/replies.jsonl (additive)")
    r.add_argument("--shot-log", action="store_true", help=" also write per-shot rows to OUT/shots.jsonl (additive; results unchanged)")
    r.add_argument("--sampling-seed", type=int, default=0, help="added to every per-call sampling seed (0 = original; noise band 20261217/20261218)"); r.add_argument("--concurrency", type=int, default=16); r.add_argument("--procs", type=int, default=1, help="processes for bot-vs-bot runs (CPU, niced)"); r.add_argument("--yes-api", action="store_true"); r.add_argument("--max-usd", type=float, default=0.0)
    r.add_argument("--expected-rounds", type=int, default=O.TEACHER_ROUNDS); r.add_argument("--bootstrap-reps", type=int, default=10000); r.add_argument("--dry-run", action="store_true"); r.set_defaults(fn=run)
    s = sp.add_parser("summarize"); s.add_argument("--out", required=True); s.set_defaults(fn=lambda a: summarize(a.out)); 
    c = sp.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True); c.add_argument("--bootstrap-reps", type=int, default=10000); c.add_argument("--noise-file"); c.add_argument("--noise-run1"); c.add_argument("--noise-run2"); c.set_defaults(fn=compare)
    return ap

if __name__ == "__main__":
    a = parser().parse_args(); a.fn(a)
