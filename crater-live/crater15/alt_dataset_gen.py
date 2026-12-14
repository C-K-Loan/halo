#!/usr/bin/env python3
"""Crater 1.5 ALTERNATING-TURN teacher dataset generator (opt-in second mode; the same 240 games / maps / seeds / start positions as results/crater15_dataset/manifest.json, played sequentially).
`run` REFUSES without --go, and the paid run needs the author's explicit go. Everything below `run` is free (no key read, no API call).
  python3 -m crater15.alt_dataset_gen init                          creates results/crater15_dataset_alt/manifest.json (copy of the 240 games + mode + first_mover); never overwrites
  python3 -m crater15.alt_dataset_gen dry-run [--wave1] [--types T1,T8] [--per-type N] [--limit N] [--ids T1-g01,..]     planned games, 3 rendered prompts (file), expected cost; no key, no call
  python3 -m crater15.alt_dataset_gen run --go --hard-usd X [--max-usd 8] [--game-usd 0.15] [--concurrency 8] [--wave1 | --types .. --per-type .. --limit .. --ids ..]
  python3 -m crater15.alt_dataset_gen status                        counts per type + results/crater15_alt-status.html (no model call)
Stop: Ctrl-C (first = clean stop) or `touch results/crater15_dataset_alt/run/STOP`. Resume = run again: a game with summary.json is skipped, a half-played game is replayed from its seed.
Semantics = dataset_gen/selfplay.run_tg: winners' moves only, 2 retries per invalid turn (3 attempts), 3 failures abort and restart the match (max 2 restarts), teacher settings identical
(mistral-small-2603, reasoning off, temperature 0.65, max_tokens 4096, same price constants). dataset_gen.py is only imported."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, selfplay as S, dataset_maps as D, dataset_gen as G
from crater15 import alt_sim as AS, alt_prompt as AP, alt_selfplay as ASP, parse
from crater15.alt_config import CFG, ROOT, first_mover_for

PROMPT = "P1"
FIELDS = ("id", "kind_id", "kind", "game", "map_seed", "start", "ground", "wind_round1", "mines", "crates", "terrain_hash", "heights", "split", "status")


# ------------------------------------------------------------------ manifest
def build_manifest(sim_manifest=None):
    """The alternating manifest: ids / types / seeds / start positions copied from the simultaneous manifest, plus mode and first_mover (15/15 per type)."""
    path = sim_manifest or CFG.sim_manifest; m0 = json.load(open(path)); games = []
    for g in m0["games"]:
        r = {k: g[k] for k in FIELDS if k in g}; fm = first_mover_for(g["game"], int(g["kind_id"][1:]))
        r.update(mode="alternating", first_mover=fm, first_mover_name="AB"[fm] + "1"); games.append(r)
    m = {"schema": 1, "dataset": "crater15-teacher-alt-v1", "mode": "alternating", "source_manifest": os.path.relpath(path, ROOT),
         "source_manifest_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "teacher": f"{CFG.model}, reasoning {CFG.reasoning_effort}", "prompt": "templates/P1.txt (locked) + alt_wording.py",
         "round_cap": CFG.cap_rounds, "first_mover_rule": CFG.first_mover_rule, "seed_policy": m0.get("seed_policy"), "kinds": m0["kinds"], "config": {k: v for k, v in vars(type(CFG)).items() if not k.startswith("_") and isinstance(v, (int, float, str, tuple, type(None)))},
         "games": games, "retired": m0.get("retired", [])}
    return m


def check_manifest(m):
    """Same validity as the simultaneous manifest (seeds, terrain, start positions regenerate identically) + balance 15/15 per type + mode fields."""
    D.validate_manifest(m)
    by = {}
    for g in m["games"]:
        assert g["mode"] == "alternating" and g["first_mover"] in (0, 1)
        by.setdefault(g["kind_id"], [0, 0])[g["first_mover"]] += 1
    for k, (a, b) in by.items(): assert abs(a - b) <= 1, f"{k}: first mover not balanced {a}/{b}"
    return by


def load_manifest(path=None):
    p = path or CFG.manifest
    return json.load(open(p)) if os.path.exists(p) else build_manifest()


# ------------------------------------------------------------------ files / dirs (only THIS run folder; the simultaneous folders are never read as results here)
def game_dir(g, out_dir): return os.path.join(out_dir, "games", g["id"])
def find_summary(g, out_dir):
    sm = G.read_json(os.path.join(game_dir(g, out_dir), "summary.json")); return (sm, game_dir(g, out_dir)) if sm else (None, None)
def prior_spent(manifest, out_dir): return G.prior_spent(manifest, out_dir, "games")


# ------------------------------------------------------------------ cost (no call)
PLATEAU_CACHE = os.path.join(CFG.out_dir, "cost_alt.json")


def measure_prompt_sizes(seeds=(50100000, 50400012, 50700005), refresh=False):
    """Rendered alternating prompt sizes (chars) by turn index, measured on scripted-bot games (CPU only). Cached in cost_alt.json."""
    if not refresh and os.path.exists(PLATEAU_CACHE):
        c = G.read_json(PLATEAU_CACHE)
        if c: return c
    from crater15 import policies as Q; import random
    by = {}
    for seed in seeds:
        g = AS.AltGame(seed, first=0); rng = random.Random(seed)
        while not g.end:
            seat = g.mover(); by.setdefault(g.ply, []).append(len(AP.build_prompt(g, seat)[0]))
            a, _ = Q.choose_ordered("naive", g.s, seat, "fixed", 12.0, rng)
            g.step_turn(parse.parse_reply(g.view(seat), "\\boxed{" + parse.to_compact(a) + "}", grammar="compact"))
    sim_c = G.read_json(os.path.join(D.OUT_DIR, "cost.json")) or {}
    c = {"chars_by_turn_index": {str(k): round(sum(v) / len(v)) for k, v in sorted(by.items())}, "plateau_chars": round(sum(x for k, v in by.items() if k >= 3 for x in v) / max(1, sum(len(v) for k, v in by.items() if k >= 3))),
         "sim_plateau_chars": sim_c.get("plateau_chars"), "seeds": list(seeds), "note": "scripted naive bot with aim noise 12, first mover A; cache of crater15.alt_dataset_gen.measure_prompt_sizes"}
    os.makedirs(os.path.dirname(PLATEAU_CACHE), exist_ok=True); G.atomic_json(PLATEAU_CACHE, c); return c


def sim_actuals():
    """Measured per-game actuals of the finished simultaneous dataset (summary.json files): mean rounds, mean USD per game, calls ~ 2 per round."""
    rs = []
    for g in (json.load(open(CFG.sim_manifest))["games"]):
        sm, _ = G.find_summary(g, os.path.join(D.OUT_DIR, "run"), "games")
        if sm and sm.get("rounds_played"): rs.append(sm)
    if not rs: return {"games": 0, "mean_rounds": 6.8, "mean_usd": 0.0139, "usd_per_call": 0.00102}
    mr = sum(x["rounds_played"] for x in rs) / len(rs); mu = sum(x["spent_usd"] for x in rs) / len(rs)
    return {"games": len(rs), "mean_rounds": mr, "mean_usd": mu, "usd_per_call": mu / (2 * mr)}


def estimate_game(g, rounds=CFG.cap_rounds, max_tokens=CFG.max_tokens, restarts=CFG.max_restarts, game_usd=None, sizes=None):
    """No model call. First prompt chars are real (round 1 as FIRST mover of this map); later turns use the measured sizes. Expected cost = measured simultaneous USD per call scaled by the input-size ratio."""
    sizes = sizes or measure_prompt_sizes(); gm = AS.AltGame(g["map_seed"], first=g["first_mover"]); c1 = len(AP.build_prompt(gm, g["first_mover"])[0])
    by = sizes["chars_by_turn_index"]; plateau = sizes["plateau_chars"]
    per = [c1] + [by.get(str(i), plateau) for i in range(1, 2 * rounds)]
    worst_att = sum(S.TG_ATTEMPTS * ((c / S.CHARS_PER_TOK_WORST) * S.PM_IN + max_tokens * S.PM_OUT) / 1e6 for c in per); worst_all = worst_att * (1 + restarts)
    act = sim_actuals(); sim_in = (sizes.get("sim_plateau_chars") or 6100)
    # per-call USD: input tokens scale with the prompt size, output tokens as measured (the simultaneous call: MEAN_IN/MEAN_OUT tokens)
    call = lambda ch: (G.MEAN_IN * ch / sim_in * S.PM_IN + G.MEAN_OUT * S.PM_OUT) / 1e6 * (act["usd_per_call"] / ((G.MEAN_IN * S.PM_IN + G.MEAN_OUT * S.PM_OUT) / 1e6))
    exp = lambda n_rounds: sum(call(c) for c in per[:2 * n_rounds])
    return {"first_prompt_chars": c1, "worst_usd": min(worst_all, game_usd) if game_usd else worst_all, "worst_uncapped_usd": worst_all, "expected_full_usd": exp(rounds),
            "expected_typical_usd": exp(8), "expected_sim_length_usd": exp(max(1, round(act["mean_rounds"]))), "sim_actuals": act}


# ------------------------------------------------------------------ rows
def winner_rows_alt(calls_path, run, winner, game):
    """The simultaneous winner_rows (accepted parsed records of the winner's seat joined to the raw request/response) + mover role, ply and first mover."""
    rows = G.winner_rows(calls_path, run, winner, game); fm = game["first_mover"]; seat = winner
    for r in rows:
        r["mode"] = "alternating"; r["first_mover"] = fm; r["mover"] = "first" if seat == fm else "second"; r["ply"] = 2 * (r["round"] - 1) + (0 if seat == fm else 1)
    return rows


def _count(rep, sm):
    rep["games_done"] += 1
    if sm["keep"]:
        rep["kept_games"] += 1; rep["kept_rows"] += sm["kept_rows"]
        for k, v in (sm.get("kept_rows_by_mover") or {}).items(): rep["kept_rows_by_mover"][k] = rep["kept_rows_by_mover"].get(k, 0) + v
    else: rep["dropped"][sm["why"]] = rep["dropped"].get(sm["why"], 0) + 1


# ------------------------------------------------------------------ the job (mirror of dataset_gen.run_job, alternating)
def run_job(manifest, out_dir, factory, hard_usd, only=None, max_restarts=CFG.max_restarts, rounds=CFG.cap_rounds, types=None, per_type=None, limit=None, max_usd=None, game_usd=None,
            concurrency=1, stop=None, say=print, max_tokens=CFG.max_tokens, game_factory=None, sizes=None):
    """factory(run_id, calls_path, budget) -> a selfplay.Caller (tg=True) or a fake. Returns the report dict (also written to out_dir/report.json, atomically)."""
    os.makedirs(out_dir, exist_ok=True); tp = S.template_path(PROMPT); _, meta = S.Pr.load_template(tp); grammar = meta.get("grammar", "json")
    stop = stop or G.Stop(os.path.join(out_dir, "STOP")); lock = threading.Lock(); sel = G.select_games(manifest, only, types, per_type, limit)
    rep = {"mode": "alternating", "games_total": len(sel), "games_done": 0, "kept_games": 0, "kept_rows": 0, "kept_rows_by_mover": {}, "dropped": {}, "spent_usd": 0.0, "hard_usd": hard_usd, "max_usd": max_usd, "game_usd": game_usd,
           "stopped": None, "failed": [], "interrupted": []}
    st = {"spent": prior_spent(manifest, out_dir), "reserved": 0.0, "inflight": [], "stopped": None}; spent_prior = st["spent"]; runlog = os.path.join(out_dir, "run_log.jsonl")

    def event(**kw): G.fsync_append(runlog, json.dumps({"ts": G.now_utc().isoformat(), "spent_usd": round(st["spent"], 6), **kw}))
    def state(**kw): G.atomic_json(os.path.join(out_dir, "state.json"), {"pid": os.getpid(), "mode": "alternating", "updated": G.now_utc().isoformat(), "running": kw.pop("running", True), "current": list(st["inflight"]), "spent_usd": round(st["spent"], 6),
                                                                        "hard_usd": hard_usd, "max_usd": max_usd, "stopped": st["stopped"], "selected": [g["id"] for g in sel], **kw})
    todo = []
    for g in sel:
        sm, _ = find_summary(g, out_dir)
        if sm: _count(rep, sm); continue
        todo.append(g)
    exp_cache = {}
    def expected(g):
        if g["id"] not in exp_cache: exp_cache[g["id"]] = estimate_game(g, rounds, max_tokens, max_restarts, game_usd, sizes)["expected_full_usd"]
        return exp_cache[g["id"]]

    def play(g):
        with lock:                                                          # budget checks BEFORE the game (same logic as dataset_gen.run_job)
            if st["stopped"]: return
            if stop.should(): st["stopped"] = "stop_requested"; return
            remaining = hard_usd - st["spent"] - st["reserved"]
            if remaining <= 0: st["stopped"] = "hard_cap"; return
            if max_usd is not None and st["spent"] + (len(st["inflight"]) + 1) * expected(g) > max_usd: st["stopped"] = "max_usd"; return
            share = remaining / max(1, concurrency - len(st["inflight"])); budget = min(share, game_usd) if game_usd else share
            st["reserved"] += budget; st["inflight"].append(g["id"]); state()
        d = game_dir(g, out_dir); os.makedirs(d, exist_ok=True); sp = os.path.join(d, "summary.json"); calls = os.path.join(d, "calls.jsonl")
        old = G.discard_partial(d); event(event="game_start", game=g["id"], first_mover=g["first_mover"], budget=round(budget, 6), discarded_partial=old)
        cl = None; out = {"status": "error"}
        try:
            cl = factory(uuid.uuid4().hex[:8], calls, budget)
            cl.log = lambda rec, p=calls: G.fsync_append(p, json.dumps(rec))
            orig_call = cl.call
            def call(text, meta, _o=orig_call):
                if stop.should(): cl.stopped = True; raise G.StopNow("stop requested")
                return _o(text, meta)
            cl.call = call; cl.stopped = False
            ms = AS.new_state(g["map_seed"])
            cl.log({"kind": "map_info", "run": cl.run_id, "game_id": g["id"], "map_kind": g["kind"], "map_seed": g["map_seed"], "heights": ms.heights, "worms": [[w.id, w.x, w.hp] for w in ms.worms],
                    "wind_round1": P.wind_of(g["map_seed"], 0), "mode": "alternating", "first_mover": g["first_mover"]})
            a = argparse.Namespace(prompt=PROMPT, seed=g["map_seed"], rounds=rounds, max_restarts=max_restarts, run_set=None)
            def gf(seed, cap, first):
                gg = (game_factory or (lambda seed, cap, first: AS.AltGame(seed, cap, first=first)))(seed, cap, first); cl.current_game = gg; return gg
            s = ASP.run_turns(a, cl, tp, grammar, d, g["first_mover"], gf)
            recs = [json.loads(l) for l in open(calls)]
            done = next((r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed"), None)
            if cl.stopped: out = {"status": "stopped"}
            elif s["status"] == "hard_cap" and not (game_usd and budget >= game_usd - 1e-12): out = {"status": "job_cap"}
            else:
                if s["status"] == "hard_cap": keep, why = False, "game_cap"
                else: keep, why = G.classify(done.get("end") if done else None, s["status"])
                rows = winner_rows_alt(calls, done["run"], done["end"]["winner"], g) if keep else []
                G.atomic_write(os.path.join(d, "kept_rows.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
                end = done.get("end") if done else None; fm = g["first_mover"]
                bym = {"first": sum(r["mover"] == "first" for r in rows), "second": sum(r["mover"] == "second" for r in rows)}
                sm = {"id": g["id"], "mode": "alternating", "kind_id": g["kind_id"], "kind": g["kind"], "map_seed": g["map_seed"], "first_mover": fm, "status": s["status"], "end": end,
                      "rounds_played": done.get("rounds_played") if done else None, "turns_played": done.get("turns_played") if done else None, "run_attempts": s["run_attempts"], "restarts": s["restarts"], "keep": keep, "why": why,
                      "winner_role": None if not end or end.get("winner") is None else ("first" if end["winner"] == fm else "second"), "kept_rows": len(rows), "kept_rows_by_mover": bym, "spent_usd": s["spent_usd"],
                      "discarded_partials": len(G.partial_files(d)), "discarded_partial_usd": round(sum(G.log_cost(p) for p in G.partial_files(d)), 6), "wave": None, "finished_at": G.now_utc().isoformat()}
                G.atomic_json(sp, sm); out = {"status": "done", "sm": sm}                    # summary.json LAST = the commit marker
        except Exception as e:
            out = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        finally:
            sp_usd = cl.spent if cl is not None else 0.0
            if out["status"] != "done" and os.path.exists(calls): G.discard_partial(d)
            with lock:
                st["reserved"] -= budget; st["spent"] += sp_usd; st["inflight"].remove(g["id"])
                if out["status"] == "done": _count(rep, out["sm"])
                elif out["status"] == "error": rep["failed"].append({"id": g["id"], "error": out["error"]})
                elif out["status"] == "stopped": rep["interrupted"].append(g["id"]); st["stopped"] = st["stopped"] or "stop_requested"
                elif out["status"] == "job_cap": st["stopped"] = "hard_cap"; rep["interrupted"].append(g["id"])
                state()
        text = {"done": lambda: f"{out['sm']['status']} / {out['sm']['why']} ({out['sm']['rounds_played']} rounds, first mover {'AB'[g['first_mover']]})", "error": lambda: "ERROR " + out.get("error", ""),
                "stopped": lambda: "STOPPED (partial discarded)", "job_cap": lambda: "HARD CAP (partial discarded)"}[out["status"]]()
        event(event="game_end", game=g["id"], outcome=out["status"], game_usd=round(sp_usd, 6), detail=text)
        say(f"{g['id']} {g['kind']} seed {g['map_seed']}: {text}; game ${sp_usd:.4f}; RUNNING TOTAL ${st['spent']:.4f} of hard cap ${hard_usd}" + (f" (max-usd {max_usd})" if max_usd else ""))

    state(); event(event="job_start", selected=[g["id"] for g in sel], todo=[g["id"] for g in todo], hard_usd=hard_usd, max_usd=max_usd, concurrency=concurrency)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex: list(ex.map(play, todo))
    rep["stopped"] = st["stopped"]; rep["spent_usd"] = round(st["spent"], 6); rep["spent_this_invocation_usd"] = round(st["spent"] - spent_prior, 6)
    kept = []
    for g in manifest["games"]:
        d = game_dir(g, out_dir); sm = G.read_json(os.path.join(d, "summary.json"))
        if sm and sm.get("keep") and os.path.exists(os.path.join(d, "kept_rows.jsonl")): kept.append(open(os.path.join(d, "kept_rows.jsonl")).read())
    G.atomic_write(os.path.join(out_dir, "kept.jsonl"), "".join(kept)); G.atomic_json(os.path.join(out_dir, "report.json"), rep); state(running=False); event(event="job_end", stopped=rep["stopped"], games_done=rep["games_done"])
    return rep


# ------------------------------------------------------------------ dry run, status
SAMPLE_STATES = ("round 1, FIRST mover", "round 1, SECOND mover (history = the first mover's turn)", "round 4, SECOND mover (history = own previous turn + the enemy's turn)")


def sample_prompts(g):
    """Three real alternating prompts of game g rendered by the real builder (bot-played turns): [(label, text)]."""
    from crater15 import policies as Q; import random
    gm = AS.AltGame(g["map_seed"], first=g["first_mover"]); rng = random.Random(1); out = [(SAMPLE_STATES[0], AP.build_prompt(gm, gm.first)[0])]
    def turn():
        seat = gm.mover(); a, _ = Q.choose_ordered("naive", gm.s, seat, "fixed", 12.0, rng); gm.step_turn(parse.parse_reply(gm.view(seat), "\\boxed{" + parse.to_compact(a) + "}", grammar="compact"))
    turn(); out.append((SAMPLE_STATES[1], AP.build_prompt(gm, gm.mover())[0]))
    while len(gm.turns) < 7 and not gm.end: turn()
    if not gm.end and gm.mover() != gm.first: out.append((SAMPLE_STATES[2], AP.build_prompt(gm, gm.mover())[0]))
    elif not gm.end: turn(); out.append((SAMPLE_STATES[2], AP.build_prompt(gm, gm.mover())[0])) if not gm.end else None
    return out


def dry_run(m, sel, a, out_dir, game_usd, hard_usd):
    sizes = measure_prompt_sizes(); tw = te = tt = ts_ = 0.0; todo = 0
    print(f"DRY RUN (alternating): nothing sent, no key read. out folder {out_dir}; concurrency {a.concurrency}; per-game cap {game_usd}; hard cap {hard_usd}; max-usd {a.max_usd}")
    b = S.body("<prompt text of one turn>", a.max_tokens, a.temperature); print("Request body (prompt text elided):\n" + json.dumps(b, indent=1)); print(f"temperature {b['temperature']}, top_p not sent (API default)")
    print(f"\nGAMES THAT WOULD BE PLAYED ({len(sel)}; finished ones are skipped at start)")
    for g in sel:
        sm, where = find_summary(g, out_dir); e = estimate_game(g, CFG.cap_rounds, a.max_tokens, a.max_restarts, game_usd, sizes); s = D.make_state(g["map_seed"], g["kind"])
        print(f"- {g['id']} {g['kind_id']} {g['kind']} seed {g['map_seed']} first mover {g['first_mover_name']}  start {{A1:{s.worms[0].x}, B1:{s.worms[1].x}}}  wind r1 {P.wind_of(g['map_seed'], 0):+d}  first prompt {e['first_prompt_chars']} chars  "
              f"worst ${e['worst_usd']:.4f}  expected typical(8 rounds) ${e['expected_typical_usd']:.4f}  25 rounds ${e['expected_full_usd']:.4f}" + ("  ALREADY FINISHED, skipped" if sm else ""))
        if not sm: tw += e["worst_usd"]; te += e["expected_full_usd"]; tt += e["expected_typical_usd"]; ts_ += e["expected_sim_length_usd"]; todo += 1
    act = sim_actuals()
    print(f"TOTAL to play: {todo} games. worst ${min(tw, hard_usd):.4f} (sum of per-game worst cases = ${tw:.4f}; the hard cap binds first), expected at the simultaneous mean length ({act['mean_rounds']:.1f} rounds) ${ts_:.4f}, "
          f"expected typical (8 rounds) ${tt:.4f}, if every game ran 25 rounds ${te:.4f}. Measured simultaneous run: ${act['mean_usd']:.4f} per game over {act['games']} games.")
    ex = sel[0] if sel else m["games"][0]; path = os.path.join(out_dir, "dryrun_prompts.md")
    txt = f"# Alternating dry run: 3 rendered prompts of {ex['id']} (first mover {ex['first_mover_name']}); no call was made\n\n" + "".join(f"## {lab} ({len(t)} chars)\n\n```\n{t}\n```\n\n" for lab, t in sample_prompts(ex))
    os.makedirs(out_dir, exist_ok=True); G.atomic_write(path, txt); print(f"3 rendered prompts written to {path}")
    return {"todo": todo, "worst": tw, "expected_sim_length": ts_, "expected_typical": tt, "expected_full": te}


def status(manifest, out_dir, page=None, write=True):
    """Per type: done / running / pending / partial, kept and dropped by reason, first-mover wins, draws, rounds, cost. No model call."""
    stt = G.read_json(os.path.join(out_dir, "state.json")) or {}
    try: alive = bool(stt.get("pid")) and bool(stt.get("running")) and (os.kill(stt["pid"], 0) or True)
    except OSError: alive = False
    running = set(stt.get("current", [])) if alive else set(); types = {}; last = ""
    for g in manifest["games"]:
        if g.get("status") != "active": continue
        t = types.setdefault(g["kind_id"], {"kind": g["kind"], "total": 0, "done": 0, "running": 0, "pending": 0, "partial": 0, "kept": 0, "dropped": {}, "rounds": 0, "usd": 0.0, "first_wins": 0, "second_wins": 0, "draws": 0,
                                           "rows_first": 0, "rows_second": 0, "first_a": 0})
        t["total"] += 1; t["first_a"] += 1 if g["first_mover"] == 0 else 0; sm, _ = find_summary(g, out_dir)
        if sm:
            t["done"] += 1; t["rounds"] += sm.get("rounds_played") or 0; t["usd"] += sm["spent_usd"] + sm.get("discarded_partial_usd", 0); last = max(last, sm.get("finished_at", ""))
            if sm["keep"]: t["kept"] += 1; t["rows_first"] += sm["kept_rows_by_mover"]["first"]; t["rows_second"] += sm["kept_rows_by_mover"]["second"]
            else: t["dropped"][sm["why"]] = t["dropped"].get(sm["why"], 0) + 1
            w = sm.get("winner_role")
            if w == "first": t["first_wins"] += 1
            elif w == "second": t["second_wins"] += 1
            elif sm["status"] == "completed": t["draws"] += 1
        elif g["id"] in running: t["running"] += 1
        else:
            t["pending"] += 1; d = game_dir(g, out_dir)
            if G.partial_files(d) or os.path.exists(os.path.join(d, "calls.jsonl")):
                t["partial"] += 1; t["usd"] += sum(G.log_cost(p) for p in G.partial_files(d)) + (G.log_cost(os.path.join(d, "calls.jsonl")) if os.path.exists(os.path.join(d, "calls.jsonl")) else 0)
    keys = ("total", "done", "running", "pending", "partial", "kept", "rounds", "usd", "first_wins", "second_wins", "draws", "rows_first", "rows_second", "first_a")
    tot = {k: sum(t[k] for t in types.values()) for k in keys}; drop = {}
    for t in types.values():
        for k, v in t["dropped"].items(): drop[k] = drop.get(k, 0) + v
    tot["dropped"] = drop; res = {"types": types, "total": tot, "worker_alive": alive, "last_game_finished": last, "updated": G.now_utc().isoformat(timespec="seconds"), "dir": out_dir}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("init", "dry-run", "run", "status")); ap.add_argument("--go", action="store_true"); ap.add_argument("--hard-usd", type=float)
    ap.add_argument("--manifest", default=CFG.manifest); ap.add_argument("--out", default=CFG.run_dir); ap.add_argument("--only", "--ids", dest="only"); ap.add_argument("--temperature", type=float, default=CFG.temperature)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--max-tokens", type=int, default=CFG.max_tokens); ap.add_argument("--max-restarts", type=int, default=CFG.max_restarts)
    ap.add_argument("--types"); ap.add_argument("--per-type", type=int); ap.add_argument("--limit", type=int); ap.add_argument("--max-usd", type=float, default=CFG.max_usd_default)
    ap.add_argument("--game-usd", type=float, default=CFG.game_usd_default); ap.add_argument("--concurrency", type=int, default=CFG.concurrency_default)
    ap.add_argument("--wave1", action="store_true", help="the first 8 games, one per map type, first mover alternating by type"); ap.add_argument("--page")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        if os.path.exists(a.manifest): raise SystemExit(f"{a.manifest} exists: refusing to overwrite")
        m = build_manifest(); by = check_manifest(m); os.makedirs(os.path.dirname(a.manifest), exist_ok=True); G.atomic_json(a.manifest, m)
        print(a.manifest, len(m["games"]), "games; first mover A/B per type:", {k: f"{v[0]}/{v[1]}" for k, v in by.items()}); return m
    m = load_manifest(a.manifest)
    if a.cmd == "status":
        r = status(m, a.out, a.page); T = r["total"]
        for k, t in sorted(r["types"].items()): print(f"{k} {t['kind']:8s} done {t['done']:2d}/{t['total']}  running {t['running']}  pending {t['pending']}  kept {t['kept']}  first-mover wins {t['first_wins']} second {t['second_wins']} draws {t['draws']}  dropped {t['dropped'] or '-'}  rounds {t['rounds']}  ${t['usd']:.4f}")
        print(f"TOTAL done {T['done']}/{T['total']} running {T['running']} pending {T['pending']} kept {T['kept']} dropped {T['dropped'] or '-'} rounds {T['rounds']} ${T['usd']:.4f}; generator running: {r['worker_alive']}"); return r
    per_type = 1 if a.wave1 else a.per_type; limit = CFG.wave1_games if a.wave1 else a.limit
    sel = G.select_games(m, set(a.only.split(",")) if a.only else None, set(a.types.split(",")) if a.types else None, per_type, limit)
    if a.cmd == "dry-run" or a.dry_run: return dry_run(m, sel, a, a.out, a.game_usd, a.hard_usd if a.hard_usd else float("nan"))
    if not a.go: raise SystemExit("refusing: alt_dataset_gen run needs --go (only on the author's explicit go; real model calls, real USD)")
    if a.hard_usd is None or a.hard_usd <= 0: raise SystemExit("refusing: give an explicit --hard-usd > 0 (total budget over all games)")
    if os.path.exists(os.path.join(a.out, "STOP")): raise SystemExit(f"refusing: {a.out}/STOP exists (a stop was requested); delete it to start")
    check_manifest(m); k = S.key(); f = lambda run_id, path, budget: S.Caller(run_id, PROMPT, path, k, budget, tg=True, max_tokens=a.max_tokens, temperature=a.temperature)
    stop = G.Stop(os.path.join(a.out, "STOP")); stop.install()
    try: rep = run_job(m, a.out, f, a.hard_usd, set(a.only.split(",")) if a.only else None, a.max_restarts, types=set(a.types.split(",")) if a.types else None, per_type=per_type, limit=limit, max_usd=a.max_usd,
                       game_usd=a.game_usd, concurrency=a.concurrency, stop=stop, max_tokens=a.max_tokens)
    finally: stop.restore()
    print(json.dumps(rep, indent=1)); status(m, a.out, a.page); return rep


if __name__ == "__main__": main()
