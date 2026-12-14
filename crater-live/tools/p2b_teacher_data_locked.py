#!/usr/bin/env python3
"""LOCKED-prompt teacher data. COPY of tools/p2b_teacher_data.py (the original is NOT edited); same controller, filter, seeds, retries (3), caps. Differences only:
  PROMPT   rendered ONLY by crater_p2/lockprompt.render_prompt (lock file crater_p2/PROMPT_LOCK.txt, sha256 in PROMPT_LOCK.sha256) and checked by crater_p2/lockguard.check_prompt (lock file at the start of run(), every
           prompt before it is sent); SFT rows built by lockprompt.sft_row (lock sha256 in every row's meta); lock_info (path, sha256, wrapper) in manifest, progress config and cache pins (resume refuses a changed lock).
  MODE     the whole run is inside crater_p2/bazooka_only.bazooka_only() (engine + parser + bot: bazooka only, no AMMO line, no grenade).
  TARGET   defaults --target-rows 270 --min-rows 135 (33 rows per map type), --batch-games 100: the yield report (rows/game, EUR/game, projected games/EUR for the target) is printed after the FIRST 100 games.
  OUTPUT   results/p2_locked_dataset/{sft_locked.jsonl, rows_prompt_reply.jsonl, manifest.json, progress.json}, games in results/p2_locked_dataset_games/. NEVER mixed with the old partial results/p2b_dataset* (P2b prompt, 57 rows):
           --out/--games-dir under results/p2b_dataset* are refused. Row ids start 'locked:'.
BUILD ONLY: a live run needs the author's own go (--live --yes-api); --dry-run uses a FAKE local server.
  live (NOT RUN):  python3 tools/p2b_teacher_data_locked.py --live --yes-api --batch-games 100 --target-rows 270 --min-rows 135 --max-eur 4.50
  dry-run:         python3 tools/p2b_teacher_data_locked.py --dry-run     (fake local OpenAI-compatible server; no network, no key, no spend)
Everything else (seeds, N1 + shot filter, per-type cap, STOP/resume, cost cap, key handling) is documented in tools/p2b_teacher_data.py."""
from __future__ import annotations
import argparse, collections, datetime, hashlib, http.server, json, os, random, re, shutil, signal, statistics, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from opponent_openai_compat import OpenAICompat
from crater15 import par_sim as P, dataset_maps as D, parse, rubrics as R, rubrics_extra as RX, seed_ranges as SR, seed_guard_unified as U
from crater_p1 import core as C
from crater_p2 import prompt as P2, core as P2C, lockprompt as LK, lockguard as GD
from crater_p2 import parse_tolerant as PT
LOCK = {"path": LK.DEFAULT_LOCK}

MODEL, BASE_URL, KEY_ENV = "mistral-small-2603", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"
PRICE_IN, PRICE_OUT, TEMP, MAXTOK = 0.15, 0.60, 0.65, 4096
EUR_PER_USD = 0.86            # results/credits_table.md: "at an assumed 0.86 EUR/USD" (the repo's own rate; 1 EUR = 1.163 USD)
CAP_ROUNDS = P2C.CAP_ROUNDS   # 15
MAX_RETRIES = 3               # per reply: 1 + 3 attempts, then the game is dropped
K0 = 10_000                   # first draw counter per type (first dataset: k < 382)
SHOT_COLS = 6
FULL_SLACK = 3
EST_GAME_USD = 0.03           # prior for the pre-game budget check until games have finished
OUT, GAMES = os.path.join(ROOT, "results", "p2_locked_dataset"), os.path.join(ROOT, "results", "p2_locked_dataset_games")
SFT_NAME = "sft_locked.jsonl"
TYPES = [f"T{i}" for i in range(1, D.N_KINDS + 1)]
P.new_game = D.forced_new_game          # dataset seeds get their map kind from the seed (same patch as crater15/dataset_gen)


class CapHit(Exception): pass
class Stopped(Exception): pass


# ------------------------------------------------------------------ small io helpers
def now(): return datetime.datetime.now(datetime.timezone.utc)
def stamp(): return now().strftime("%Y%m%dT%H%M%S.%fZ")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def atomic_write(path, text):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f: f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
def atomic_json(path, obj): atomic_write(path, json.dumps(obj, indent=1))
def fsync_append(path, line):
    with open(path, "a") as f: f.write(line + "\n"); f.flush(); os.fsync(f.fileno())
def read_json(p, default=None):
    try: return json.load(open(p))
    except (OSError, ValueError): return default
def rowdump(r): return json.dumps(r, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ seeds
class Seeds:
    """Lazy per-type draw of valid, unused, guard-clean map seeds (deterministic in k)."""
    def __init__(self, k0, first_manifest=os.path.join(ROOT, "results", "crater15_dataset", "manifest.json")):
        m = read_json(first_manifest, {"games": []})
        self.old_seeds = {int(g["map_seed"]) for g in m["games"]} | {int(r["map_seed"]) for r in m.get("retired", [])}
        self.used_hashes = {g["terrain_hash"] for g in m["games"] if g.get("terrain_hash")}
        self.struck = U.load_struck(); self.k0 = k0; self.next_k = {t: k0 for t in TYPES}; self.rejected = {t: collections.Counter() for t in TYPES}; self.drawn = {t: [] for t in TYPES}; self.hashes_new = []

    def restore(self, st):
        self.next_k = {t: int(st["next_k"][t]) for t in TYPES}
        for t in TYPES:
            self.rejected[t] = collections.Counter(st.get("rejected", {}).get(t, {}))
            self.drawn[t] = [int(x) for x in st.get("drawn", {}).get(t, [])]
        self.used_hashes |= set(st.get("hashes", []))
        self.hashes_new = list(st.get("hashes", []))

    def draw(self, t):
        n = int(t[1:])
        while True:
            k = self.next_k[t]; self.next_k[t] += 1; seed = D.seed_for(n, k)
            if SR.split_of(seed) != "TRAIN_TEACHER" or seed in self.old_seeds: self.rejected[t]["range_or_old_seed"] += 1; continue
            with C.ENGINE_LOCK:
                s, bad = D.describe(seed); h = D.terrain_hash(s)
                flags = [] if bad else U.check_game(D.game_record(seed, 0, s), "simultaneous", struck=self.struck, scenes=False)
            if bad: self.rejected[t][bad[0]] += 1; continue
            if h in self.used_hashes: self.rejected[t]["duplicate_terrain"] += 1; continue
            if flags: self.rejected[t]["near_duplicate_guard"] += 1; continue
            self.used_hashes.add(h); self.hashes_new.append(h); self.drawn[t].append(seed)
            return {"id": f"{t}-k{k:05d}", "type": t, "k": k, "map_seed": seed}

    def state(self):
        return {"next_k": self.next_k, "rejected": {t: dict(c) for t, c in self.rejected.items()}, "drawn": self.drawn, "hashes": self.hashes_new}


# ------------------------------------------------------------------ filter
def shot_info(rec, team):
    """-> dict(dealt, selfdmg, fired, impact_dist (None if no landing/position), n1, shot, keep). Pure function of the round record (engine data), no model text."""
    ob = R.own_blast(rec, team); dealt, selfd = ob if ob else (0, 0)
    sh = rec["shots"][team]; fired = bool(sh and sh.get("fired")); dist = None
    if fired and sh.get("impact") and sh["impact"][2] not in ("out", "timeout") and sh["impact"][0] is not None:
        sp = RX.step_positions(rec); n = sh.get("step")
        if sp and n: dist = round(abs(sh["impact"][0] - (sp[1][n - 1][1 - team] + 0.5)), 2)
    n1 = not (selfd > dealt); shot = dealt > 0 or (dist is not None and dist <= SHOT_COLS)
    return {"dealt": dealt, "selfdmg": selfd, "fired": fired, "impact_dist": dist, "n1": n1, "shot": shot, "keep": n1 and shot}


# ------------------------------------------------------------------ one game
def play_game(gd, ad, gdir, stop, grammar):
    """Plays one game to the end. -> summary dict (status kept|draw|dropped_invalid|no_rows). Raises CapHit / Stopped (game left partial)."""
    os.makedirs(gdir, exist_ok=True); calls = os.path.join(gdir, "calls.jsonl"); sp = os.path.join(gdir, "summary.json")
    if os.path.exists(calls) and os.path.getsize(calls):
        os.replace(calls, os.path.join(gdir, f"calls.partial-{stamp()}.jsonl"))
    log = lambda rec: fsync_append(calls, json.dumps(rec, ensure_ascii=False))
    with C.ENGINE_LOCK: g = P.Game(gd["map_seed"], cap=CAP_ROUNDS)
    log({"kind": "game_start", "ts": now().isoformat(), **gd, "cap": CAP_ROUNDS, "model": MODEL, "temperature": TEMP, "max_tokens": MAXTOK, "grammar": grammar})
    cand, usd, n_calls, n_retries, tokens_out_all = [], 0.0, 0, 0, []
    for rnd in range(1, CAP_ROUNDS + 1):
        with C.ENGINE_LOCK: prompts = [LK.render_prompt(g, s, LOCK["path"]) for s in (0, 1)]
        for _p in prompts: GD.check_prompt(_p, LOCK["path"])
        acc = [None, None]
        for seat in (0, 1):
            for att in range(1 + MAX_RETRIES):
                if stop.is_set(): raise Stopped()
                res = ad.reply(g, seat, (lambda p=prompts[seat]: p), gd["map_seed"]); n_calls += 1
                if res.get("error") and str(res["error"]).startswith("HARD_USD"): raise CapHit(res["error"])
                usd += res.get("usd", 0.0)
                if res.get("error"): p = {"action": None, "invalid": "call failed: " + str(res["error"])[:120], "note": "", "box": None}
                else:
                    with C.ENGINE_LOCK: p = parse.parse_reply(P.view(g.s, seat), res["text"], res["finish"], grammar)
                ok = p["invalid"] is None
                log({"kind": "call", "ts": now().isoformat(), "round": rnd, "seat": "AB"[seat], "attempt": att + 1, "prompt": prompts[seat] if att == 0 else None, "same_prompt_as_attempt_1": att > 0,
                     "reply": res.get("text"), "finish": res.get("finish"), "error": res.get("error"), "tokens_in": res.get("tokens_in"), "tokens_out": res.get("tokens_out"), "usd": res.get("usd"),
                     "valid": ok, "weapon_word_missing": bool(p.get("weapon_word_missing")), "invalid_reason": p["invalid"], "action": p["action"], "box": p["box"]})
                if ok: acc[seat] = {"p": p, "prompt": prompts[seat], "reply": res["text"], "res": res, "attempt": att + 1, "wwm": bool(p.get("weapon_word_missing"))}; n_retries += att; break
            else:
                n_retries += MAX_RETRIES
                log({"kind": "game_dropped", "round": rnd, "seat": "AB"[seat], "reason": f"{1 + MAX_RETRIES} attempts all invalid or cut off"})
                return finish_summary(gd, "dropped_invalid", g, cand, usd, n_calls, n_retries, sp, log, f"round {rnd} seat {'AB'[seat]}")
        with C.ENGINE_LOCK:
            rec = g.step([acc[0]["p"], acc[1]["p"]])
            infos = [shot_info(rec, s) for s in (0, 1)] if rec else [None, None]
        for s in (0, 1):
            a = acc[s]; tokens_out_all.append(a["res"].get("tokens_out") or 0)
            cand.append({"round": rnd, "seat": s, "prompt": a["prompt"], "reply": a["reply"], "action": a["p"]["action"], "box": a["p"]["box"], "attempt": a["attempt"], "weapon_word_missing": a["wwm"],
                         "tokens_in": a["res"].get("tokens_in"), "tokens_out": a["res"].get("tokens_out"), **(infos[s] or {})})
        log({"kind": "round", "round": rnd, "hp": [w.hp for w in g.s.worms], "shots": [{k: v for k, v in (i or {}).items()} for i in infos], "end": g.end})
        if g.end: break
    w = g.end.get("winner") if g.end else None
    return finish_summary(gd, "kept" if w is not None else "draw", g, cand, usd, n_calls, n_retries, sp, log, None)


def finish_summary(gd, status, g, cand, usd, n_calls, n_retries, sp, log, why):
    end = g.end; w = end.get("winner") if end else None; rows, wm = [], 0
    if status == "kept":
        for c in cand:
            if c["seat"] != w: continue
            wm += 1
            if not c.get("keep"): continue
            meta = {"game": gd["id"], "kind_id": gd["type"], "map_seed": gd["map_seed"], "round": c["round"], "seat": "AB"[c["seat"]], "action": c["action"], "box": c["box"], "tokens_in": c["tokens_in"],
                    "tokens_out": c["tokens_out"], "split": "train", "row_id": f"locked:{gd['id']}:r{c['round']}:{'AB'[c['seat']]}", "filter": "N1+shot6", "dealt": c["dealt"], "selfdmg": c["selfdmg"],
                    "impact_dist": c["impact_dist"], "attempt": c["attempt"], "round_cap": CAP_ROUNDS, "weapon_word_missing": c.get("weapon_word_missing", False)}
            rows.append(LK.sft_row(c["prompt"], c["reply"], meta, LOCK["path"]))
    sm = {"id": gd["id"], "type": gd["type"], "k": gd["k"], "map_seed": gd["map_seed"], "status": status, "why": why, "end": end, "rounds": len(g.rounds), "winner": w, "winner_moves": wm, "rows": rows,
          "n_rows": len(rows), "n_calls": n_calls, "n_retries": n_retries, "usd": round(usd, 8), "finished": now().isoformat()}
    log({"kind": "summary", **{k: v for k, v in sm.items() if k != "rows"}}); atomic_json(sp, sm)       # summary.json LAST = the commit marker
    return sm


# ------------------------------------------------------------------ dataset assembly (pure, from summaries)
def load_summaries(games_dir):
    out = []
    if os.path.isdir(games_dir):
        for d in sorted(os.listdir(games_dir)):
            s = read_json(os.path.join(games_dir, d, "summary.json"))
            if s: out.append(s)
    return out


def assemble(sums, cap_t):
    """Per type: games in k order, greedy whole games with cum + rows <= cap_t. -> (rows list, per_type rows, per_type games used, full dict)"""
    rows, per, ng, full = [], {t: 0 for t in TYPES}, {t: 0 for t in TYPES}, {}
    for t in TYPES:
        for s in sorted((x for x in sums if x["type"] == t and x["n_rows"]), key=lambda x: x["k"]):
            if per[t] + s["n_rows"] <= cap_t:
                per[t] += s["n_rows"]; ng[t] += 1; rows.extend(s["rows"])
        full[t] = per[t] >= cap_t - FULL_SLACK
    return rows, per, ng, full


def plan_batch(n, need, rpg):
    """Games per type for a batch of n: proportional to remaining row need / rows per game (equal when unknown). Largest remainder."""
    w = {t: (need[t] / max(rpg.get(t, 0) or 1.0, 0.25)) if need[t] > 0 else 0.0 for t in TYPES}; tot = sum(w.values())
    if tot <= 0: return {t: 0 for t in TYPES}
    q = {t: n * w[t] / tot for t in TYPES}; a = {t: int(q[t]) for t in TYPES}
    for t in sorted(TYPES, key=lambda t: (-(q[t] - a[t]), t))[: n - sum(a.values())]: a[t] += 1
    return a


# ------------------------------------------------------------------ controller
def prompt_pins():
    fs = {"crater_p2/lockprompt.py": os.path.join(ROOT, "crater_p2", "lockprompt.py"), "crater_p2/lockguard.py": os.path.join(ROOT, "crater_p2", "lockguard.py"), "crater_p2/core.py": os.path.join(ROOT, "crater_p2", "core.py"),
          "crater_p2/bazooka_only.py": os.path.join(ROOT, "crater_p2", "bazooka_only.py"), os.path.relpath(LOCK["path"], ROOT): LOCK["path"]}
    return {k: sha_file(v) for k, v in fs.items() if os.path.exists(v)}


def get_key():
    if os.environ.get(KEY_ENV): return
    r = subprocess.run(["secret-tool", "get", "shared/mistral_key"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip(): raise SystemExit("no key: set MISTRAL_API_KEY or make `your secret manager (key: shared/mistral_key)` work on this host (value is never printed)")
    os.environ[KEY_ENV] = r.stdout.strip()


def spent_usd(cost_log):
    t = 0.0
    if os.path.exists(cost_log):
        for l in open(cost_log):
            try: t += float(json.loads(l).get("usd") or 0.0)
            except ValueError: pass
    return t


def run(a, base_url, key_env, backoff=5.0, say=print):
    """Guard + bazooka-only wrapper around the controller loop."""
    GD.check_lock_file(LOCK["path"])                                             # guard at the start of the stage: lock file, sha file, forbidden words, one-line intro, wrapper
    for _d in (a.out, a.games_dir):
        if re.search(r"p2b_dataset", os.path.abspath(_d)): raise SystemExit(f"refusing: {_d} is an old P2b-prompt dataset dir; the locked dataset must not be mixed with it (use results/p2_locked_dataset*)")
    with PT.lineage_mode():                                                      # bazooka-only + weapon-word tolerance)
        with C.ENGINE_LOCK: _g = P.Game(50_000_000, cap=CAP_ROUNDS); GD.check_prompt(LK.render_prompt(_g, 0, LOCK["path"]), LOCK["path"])
        return _run(a, base_url, key_env, backoff, say)


def _run(a, base_url, key_env, backoff=5.0, say=print):
    """The controller loop. -> progress dict. a = Namespace (see main)."""
    out, gdir = a.out, a.games_dir; os.makedirs(out, exist_ok=True); os.makedirs(gdir, exist_ok=True)
    stop_file = os.path.join(gdir, "STOP")
    if os.path.exists(stop_file): raise SystemExit(f"refusing: {stop_file} exists (delete it to continue)")
    cfg = {"target_rows": a.target_rows, "min_rows": a.min_rows, "batch_games": a.batch_games, "max_eur": a.max_eur, "eur_per_usd": a.eur_per_usd, "k0": a.k0, "cap_rounds": CAP_ROUNDS,
           "model": MODEL, "temperature": TEMP, "max_tokens": MAXTOK, "max_retries": MAX_RETRIES, "shot_cols": SHOT_COLS, "prompt_lock_sha256": LK.lock_info(LOCK["path"])["prompt_lock_sha256"], "mode": "bazooka_only"}
    pp = os.path.join(out, "progress.json"); prog = read_json(pp)
    if prog:
        old = prog["config"]
        for k in ("target_rows", "k0", "batch_games", "cap_rounds", "model", "temperature", "max_tokens", "max_retries", "shot_cols", "eur_per_usd", "prompt_lock_sha256", "mode"):
            if old.get(k) != cfg[k]: raise SystemExit(f"refusing to resume: config '{k}' differs ({old.get(k)} vs {cfg[k]}); use a new --out")
    cap_t = a.target_rows // len(TYPES); max_usd = a.max_eur / a.eur_per_usd
    seeds = Seeds(a.k0)
    if prog: seeds.restore(prog["seeds"])
    prog = prog or {"config": cfg, "batches_done": 0, "current_batch": None, "first_batch_report": None, "created": now().isoformat()}
    prog["config"] = cfg; cost_log = os.path.join(gdir, "cost.jsonl"); grammar = C.grammar()
    stopev = threading.Event(); old_int = signal.getsignal(signal.SIGINT) if threading.current_thread() is threading.main_thread() else None
    if old_int is not None: signal.signal(signal.SIGINT, lambda s, f: (stopev.set(), say("Ctrl-C: finishing in-flight calls, no new calls")))

    def stop_requested():
        if os.path.exists(stop_file): stopev.set()
        return stopev.is_set()

    class StopProxy:
        def is_set(self): return stop_requested()
    sp_ = StopProxy(); reason = None
    try:
        while True:
            sums = load_summaries(gdir); rows, per, ng, full = assemble(sums, cap_t); spent = spent_usd(cost_log)
            write_outputs(a, prog, seeds, sums, rows, per, ng, full, spent, cfg, cap_t, reason="running")
            if all(full.values()) or len(rows) >= a.target_rows: reason = "target_reached"; break
            if spent >= max_usd - 0.005: reason = "eur_cap"; break
            if stop_requested(): reason = "stop_requested"; break
            if prog["current_batch"] is None:
                fin = collections.defaultdict(int); gm = collections.defaultdict(int)
                for s in sums: fin[s["type"]] += 1; gm[s["type"]] += s["n_rows"]
                rpg = {t: gm[t] / fin[t] for t in TYPES if fin[t]}; need = {t: max(0, cap_t - per[t]) if not full[t] else 0 for t in TYPES}
                alloc = plan_batch(a.batch_games, need, rpg); batch = []
                for t in TYPES:
                    for _ in range(alloc[t]): batch.append(seeds.draw(t))
                prog["current_batch"] = batch; prog["current_batch_index"] = prog["batches_done"] + 1; prog["seeds"] = seeds.state()
                atomic_json(pp, prog); say(f"batch {prog['current_batch_index']}: {len(batch)} games, per type {alloc}, seeds from k {a.k0}")
            batch = prog["current_batch"]; done_ids = {s["id"] for s in sums}; todo = [g for g in batch if g["id"] not in done_ids]
            if todo:
                reason = run_batch(a, todo, base_url, key_env, backoff, cost_log, gdir, sp_, grammar, max_usd, say, prog, seeds, sums)
                if reason: break
            sums = load_summaries(gdir); rows, per, ng, full = assemble(sums, cap_t); spent = spent_usd(cost_log)
            prog["batches_done"] += 1; prog["current_batch"] = None; prog["seeds"] = seeds.state()
            if prog["first_batch_report"] is None: prog["first_batch_report"] = first_batch_report(a, batch, sums, spent, cap_t, say)
            write_outputs(a, prog, seeds, sums, rows, per, ng, full, spent, cfg, cap_t, reason="running")
    finally:
        if old_int is not None: signal.signal(signal.SIGINT, old_int)
    sums = load_summaries(gdir); rows, per, ng, full = assemble(sums, cap_t); spent = spent_usd(cost_log)
    prog["seeds"] = seeds.state(); man = write_outputs(a, prog, seeds, sums, rows, per, ng, full, spent, cfg, cap_t, reason=reason or "done")
    say(f"STOP: {reason}; rows {len(rows)} (per type {per}), spent {spent:.4f} USD = {spent * a.eur_per_usd:.4f} EUR of cap {a.max_eur}")
    prog["rc"] = 0 if len(rows) >= a.min_rows else 3
    return prog


def run_batch(a, todo, base_url, key_env, backoff, cost_log, gdir, stopp, grammar, max_usd, say, prog, seeds, sums_before):
    """Plays the games of `todo` with concurrency a.concurrency. -> None when all done, else a stop reason."""
    prior = spent_usd(cost_log); cap_flag = os.path.join(gdir, "STOP.cap")
    if os.path.exists(cap_flag): os.remove(cap_flag)          # stale flag of an earlier capped run
    ad = OpenAICompat(base_url, MODEL, key_env, PRICE_IN, PRICE_OUT, max(max_usd - prior, 1e-9), TEMP, MAXTOK, 120.0, 1, backoff, cost_log, a.concurrency, os.path.join(gdir, "STOP.cap"), "max_tokens",
                      {"reasoning_effort": "none"})
    st = {"inflight": 0, "done": 0, "usd": 0.0, "games": 0, "reason": None}; lock = threading.Lock()
    fin = [s for s in sums_before if s["usd"] > 0]; st["usd"] = sum(s["usd"] for s in fin); st["games"] = len(fin)
    pp = os.path.join(a.out, "progress.json")

    def mean(): return st["usd"] / st["games"] if st["games"] else EST_GAME_USD

    def one(gd):
        with lock:
            if st["reason"] or stopp.is_set(): return
            if spent_usd(cost_log) + (st["inflight"] + 1) * mean() > max_usd: st["reason"] = "eur_cap"; return
            st["inflight"] += 1
        try:
            sm = play_game(gd, ad, os.path.join(gdir, gd["id"]), stopp, grammar)
            with lock:
                st["usd"] += sm["usd"]; st["games"] += 1; st["done"] += 1
                say(f"  {gd['id']} seed {gd['map_seed']}: {sm['status']} rounds {sm['rounds']} rows {sm['n_rows']}/{sm['winner_moves']} calls {sm['n_calls']} ${sm['usd']:.4f}  [{st['done']}/{len(todo)}]")
        except CapHit:
            with lock: st["reason"] = "eur_cap"
        except Stopped:
            with lock: st["reason"] = st["reason"] or "stop_requested"
        finally:
            with lock: st["inflight"] -= 1

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex: list(ex.map(one, todo))
    if os.path.exists(os.path.join(gdir, "STOP.cap")) and not st["reason"]: st["reason"] = "eur_cap"
    return st["reason"]


def first_batch_report(a, batch, sums, spent, cap_t, say):
    ids = {g["id"] for g in batch}; fs = [s for s in sums if s["id"] in ids]; n = len(fs)
    if not n: return None
    raw = sum(s["n_rows"] for s in fs); usd = sum(s["usd"] for s in fs); kept = sum(s["status"] == "kept" for s in fs); dr = sum(s["status"] == "dropped_invalid" for s in fs); dw = sum(s["status"] == "draw" for s in fs)
    rpg = raw / n; games = a.target_rows / rpg if rpg else float("inf"); usd_game = usd / n; eur = games * usd_game * a.eur_per_usd
    rep = {"games": n, "decided": kept, "draws": dw, "dropped_invalid": dr, "rows_after_filter": raw, "rows_per_game": round(rpg, 3), "usd_per_game": round(usd_game, 5), "eur_per_game": round(usd_game * a.eur_per_usd, 5),
           "projected_games_for_target": None if not rpg else round(games), "projected_eur_for_target": None if not rpg else round(eur, 3), "eur_cap": a.max_eur,
           "rows_reachable_under_cap_est": round(a.max_eur / a.eur_per_usd / usd_game * rpg) if usd_game else None, "spent_eur_so_far": round(spent * a.eur_per_usd, 4)}
    say(f"FIRST BATCH: {n} games ({kept} decided, {dw} draws, {dr} dropped) -> {raw} rows after N1+shot filter = {rpg:.2f} rows/game; {usd_game * a.eur_per_usd:.4f} EUR/game; "
        f"projected for {a.target_rows} rows: ~{rep['projected_games_for_target']} games, ~{rep['projected_eur_for_target']} EUR (cap {a.max_eur}); rows reachable under the cap ~{rep['rows_reachable_under_cap_est']}")
    return rep


def write_outputs(a, prog, seeds, sums, rows, per, ng, full, spent, cfg, cap_t, reason):
    out = a.out; sft, pr = os.path.join(out, SFT_NAME), os.path.join(out, "rows_prompt_reply.jsonl")
    atomic_write(sft, "".join(rowdump(r) + "\n" for r in rows))
    atomic_write(pr, "".join(rowdump({"prompt": r["messages"][0]["content"], "reply": r["messages"][1]["content"], "meta": r["meta"]}) + "\n" for r in rows))
    toks = [r["meta"]["tokens_out"] for r in rows if r["meta"].get("tokens_out") is not None]
    by_status = collections.Counter(s["status"] for s in sums)
    med = {t: statistics.median([r["meta"]["tokens_out"] for r in rows if r["meta"]["kind_id"] == t]) if per[t] else None for t in TYPES}
    used = sorted({r["meta"]["map_seed"] for r in rows}); all_played = sorted(s["map_seed"] for s in sums)
    D.check_seed_policy(all_played, (), D.known_eval_seeds())          # raises on any eval-range / known-eval overlap
    assert not (set(all_played) & seeds.old_seeds), "seed overlap with the first dataset"
    assert all(SR.split_of(s) == "TRAIN_TEACHER" for s in all_played)
    dist = [r["meta"]["impact_dist"] for r in rows if r["meta"]["impact_dist"] is not None]
    man = {"schema": "p2_locked_dataset v1", "status": reason, "updated": now().isoformat(), "teacher": {"model": MODEL, "base_url": BASE_URL, "reasoning": "none", "temperature": TEMP, "top_p": "not sent", "max_tokens": MAXTOK,
           "both_seats_same_model": True, "mode": "simultaneous", "price_usd_per_1M": {"in": PRICE_IN, "out": PRICE_OUT}},
           "prompt": {**LK.lock_info(LOCK["path"]), "module": "crater_p2/lockprompt.py (ONE locked renderer)", "sha256": prompt_pins(), "mode": "bazooka_only"}, "round_cap": CAP_ROUNDS,
           "retry_rule": f"invalid or cut-off reply: asked again (same prompt, fresh sample), max {MAX_RETRIES} retries per reply, then the game is dropped",
           "filter": {"keep": "winner's accepted replies of a decided game (kill / cap with unequal hp) AND N1 AND SHOT", "N1": "not (hp the winner lost to its own blast > hp it dealt), crater15.rubrics.own_blast, same as compute.row_ok('N1')",
                      "SHOT": f"own-blast damage dealt > 0 OR |impact x - (enemy column + 0.5)| <= {SHOT_COLS} columns, enemy column at the step the shot is fired (crater15.rubrics_extra.step_positions); out/timeout never count",
                      "cap_rule": f"per type cap {cap_t} rows (= target_rows // 8), whole games in k order, add a game only if it fits (<= cap), type full at >= cap - {FULL_SLACK}; never exceeds target_rows"},
           "seeds": {"layout": "seed = 50,000,000 + 100,000*n + k, n = type 1..8", "k0": a.k0, "train_teacher_range": list(SR.TRAIN_TEACHER), "played_ranges_per_type": {t: ([min(x for x in all_played if SR.split_of(x) and (x - 50_000_000) // 100_000 == int(t[1:])), max(x for x in all_played if (x - 50_000_000) // 100_000 == int(t[1:]))] if any((x - 50_000_000) // 100_000 == int(t[1:]) for x in all_played) else None) for t in TYPES},
                     "next_k": seeds.next_k, "rejected_per_type": {t: dict(c) for t, c in seeds.rejected.items()}, "games_played": len(all_played), "seeds_in_dataset": len(used),
                     "disjoint_from": {"eval_range": list(SR.EVAL), "selfplay_range": list(SR.SELFPLAY), "first_dataset_manifest_seeds": len(seeds.old_seeds), "struck_seeds": len(seeds.struck)}, "played_seeds_sha256": hashlib.sha256(",".join(map(str, all_played)).encode()).hexdigest()},
           "counts": {"rows": len(rows), "rows_per_type": per, "games_used_per_type": ng, "type_full": full, "target_rows": a.target_rows, "min_rows": a.min_rows, "games_played": len(sums), "games_by_status": dict(by_status),
                      "rows_before_cap": sum(s["n_rows"] for s in sums), "retries": sum(s["n_retries"] for s in sums), "rows_weapon_word_missing": sum(bool(r["meta"].get("weapon_word_missing")) for r in rows), "calls": sum(s["n_calls"] for s in sums)},
           "reply_tokens_out": {"median": statistics.median(toks) if toks else None, "mean": round(statistics.mean(toks), 1) if toks else None, "max": max(toks) if toks else None, "median_per_type": med},
           "impact_dist_median": statistics.median(dist) if dist else None,
           "cost": {"usd": round(spent, 5), "eur": round(spent * a.eur_per_usd, 5), "eur_per_usd": a.eur_per_usd, "rate_source": "results/credits_table.md (assumed 0.86 EUR/USD)", "max_eur": a.max_eur},
           "files": {"sft": {"path": os.path.relpath(sft, ROOT), "sha256": sha_file(sft), "format": "{messages:[user,assistant], meta}, same as results/crater15_dataset/sft_n1.jsonl"},
                     "prompt_reply": {"path": os.path.relpath(pr, ROOT), "sha256": sha_file(pr)}, "games_dir": os.path.relpath(a.games_dir, ROOT)},
           "row_ids_sha256": hashlib.sha256("\n".join(r["meta"]["row_id"] for r in rows).encode()).hexdigest()}
    atomic_json(os.path.join(out, "manifest.json"), man)
    prog_pub = {k: v for k, v in prog.items() if k != "seeds"}; prog_pub.update(status=reason, updated=now().isoformat(), rows=len(rows), rows_per_type=per, spent_usd=round(spent, 5), spent_eur=round(spent * a.eur_per_usd, 5),
                games_finished=len(sums), games_by_status=dict(by_status), seeds=seeds.state() if True else None)
    atomic_json(os.path.join(out, "progress.json"), prog_pub); prog.update({k: prog_pub[k] for k in ("status", "rows", "spent_usd")}); return man


# ------------------------------------------------------------------ dry run: FAKE OpenAI-compatible server
class Fake(http.server.BaseHTTPRequestHandler):
    """Fake chat endpoint playing a crude ballistic 'teacher': reads both worm columns from the prompt, aims 45/135 with noise (some shots hit). Injected faults: random invalid (no box) 12%, random cut-off
    (finish length) 6% (retries succeed), PERMANENTLY invalid for prompts with md5%300==0 (retries fail -> game dropped), a 503 once for every 150th request (retry test)."""
    lock = threading.Lock(); rng = random.Random(7); n = 0; seen503 = set(); stats = collections.Counter()
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); text = body["messages"][0]["content"]
        assert self.headers.get("Authorization", "").startswith("Bearer ") and body["model"] == MODEL and body["temperature"] == TEMP and body.get("reasoning_effort") == "none" and len(body["messages"]) == 1
        assert text.startswith(P2.P2B_INTRO) and "of 15." in text and "FLIGHT PHYSICS" in text, "not the P2b prompt / cap 15"
        h = hashlib.md5(text.encode()).hexdigest()
        with Fake.lock:
            Fake.n += 1; n = Fake.n; r = Fake.rng.random(); r2 = Fake.rng.random(); r3 = Fake.rng.random(); tout = int(Fake.rng.uniform(250, 900))
            if n % 150 == 0 and h not in Fake.seen503: Fake.seen503.add(h); Fake.stats["503"] += 1; self.send_response(503); self.end_headers(); return
        me = int(re.search(r"A1 \(yours\) x=(\d+)|B1 \(yours\) x=(\d+)", text).group(0).split("x=")[1]); en = int(re.search(r"\(enemy\) x=(\d+)", text).group(1))
        dx = abs(en - me); v = (10 * dx) ** 0.5; power = max(10, min(100, round(v / 0.4 * (1 + 0.28 * (r3 - 0.5) * 2)))); angle = 45 if en > me else 135
        good = f"I reason briefly about wind and distance.\n\\boxed{{walk={int(r2 * 4)} bazooka angle={angle} power={power}}}"
        if int(h[6:10], 16) % 4 == 0: good = good.replace("bazooka angle", "angle")          # 25% of the fake replies omit the weapon word (accepted in lineage mode)
        finish = "stop"; txt = good
        if int(h[:6], 16) % 300 == 0: txt = "I cannot decide."; Fake.stats["perm_bad"] += 1
        elif r < 0.12: txt = "I think the wind is strong. No final answer."; Fake.stats["bad"] += 1
        elif r < 0.18: txt = good[:30]; finish = "length"; tout = MAXTOK; Fake.stats["cut"] += 1
        js = {"choices": [{"message": {"content": txt}, "finish_reason": finish}], "usage": {"prompt_tokens": int(len(text) / 2.6), "completion_tokens": tout}}
        data = json.dumps(js).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


def dry(a):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = a.out_root or tempfile.mkdtemp(prefix="p2-locked-dry-"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); ok = True; log = []
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    def ns(**kw):
        d = dict(out=os.path.join(tmp, "ds"), games_dir=os.path.join(tmp, "games"), batch_games=10, target_rows=80, min_rows=20, max_eur=4.50, eur_per_usd=EUR_PER_USD, k0=K0, concurrency=8)
        d.update(kw); return argparse.Namespace(**d)
    quiet = lambda *x: log.append(" ".join(map(str, x)))
    # 1) full run: batches, retries, drops, filter, per-type counts, target stop
    a = ns(); prog = run(a, url, "FAKE_KEY", backoff=0.05, say=quiet); man = json.load(open(os.path.join(a.out, "manifest.json"))); cnt = man["counts"]; sums = load_summaries(a.games_dir)
    print("\n".join(l for l in log if l.startswith(("batch", "FIRST", "STOP"))))
    check("batches of 10 games ran (batches_done >= 2)", prog["batches_done"] >= 2 and all(len(x) for x in [sums]), f"batches {prog['batches_done']}, games {len(sums)}")
    check("retry on invalid / cut-off happened and succeeded", cnt["retries"] > 0 and Fake.stats["bad"] > 0 and Fake.stats["cut"] > 0, f"retries {cnt['retries']}, injected bad {Fake.stats['bad']} cut {Fake.stats['cut']}")
    dropped = [s for s in sums if s["status"] == "dropped_invalid"]; calls = [json.loads(l) for l in open(os.path.join(a.games_dir, dropped[0]["id"], "calls.jsonl"))] if dropped else []
    last = [c for c in calls if c["kind"] == "call"][-4:]
    check("game dropped after 1+3 attempts all invalid, no rows", bool(dropped) and all(s["n_rows"] == 0 for s in dropped) and len(last) == 4 and not any(c["valid"] for c in last) and [c["attempt"] for c in last] == [1, 2, 3, 4], f"dropped {len(dropped)}")
    check("503 retried by the adapter (no failed calls from it)", Fake.stats["503"] > 0 and not any("call failed" in (s.get("why") or "") for s in sums), f"503 injected {Fake.stats['503']}")
    rows = [json.loads(l) for l in open(os.path.join(a.out, SFT_NAME))]
    _bad = 0
    for r in rows:
        try: GD.check_prompt(r["messages"][0]["content"], LOCK["path"])
        except SystemExit: _bad += 1
    check("LOCKED: every SFT row prompt passes lockguard, row meta carries the lock sha256, ids start 'locked:', manifest prompt has lock sha", rows and _bad == 0 and all(r["meta"].get("prompt_lock_sha256") == LK.lock_info(LOCK["path"])["prompt_lock_sha256"] and r["meta"]["row_id"].startswith("locked:") for r in rows)
          and json.load(open(os.path.join(a.out, "manifest.json")))["prompt"]["prompt_lock_sha256"] == LK.lock_info(LOCK["path"])["prompt_lock_sha256"], f"{len(rows)} rows, bad {_bad}")
    try: run(argparse.Namespace(out=os.path.join(ROOT, "results", "p2b_dataset_x"), games_dir=os.path.join(tmp, "g_x")), url, "FAKE_KEY"); _ref = False
    except SystemExit as e: _ref = "must not be mixed" in str(e)
    _wm = sum(bool(r["meta"].get("weapon_word_missing")) for r in rows); _calls = [json.loads(l) for g in os.listdir(a.games_dir) if os.path.isdir(os.path.join(a.games_dir, g)) for l in open(os.path.join(a.games_dir, g, "calls.jsonl")) if '"kind": "call"' in l]
    check("weapon_word_missing logged per call and per row; replies without the word were accepted and became rows", _wm > 0 and all("weapon_word_missing" in c for c in _calls) and sum(c["weapon_word_missing"] and c["valid"] for c in _calls) > 0 and man["counts"]["rows_weapon_word_missing"] == _wm, f"rows with missing word {_wm}/{len(rows)}, calls {len(_calls)}")
    check("old p2b_dataset* dirs refused (no mixing)", _ref)
    check("rows <= target, per-type cap respected", len(rows) <= a.target_rows and all(v <= a.target_rows // 8 for v in cnt["rows_per_type"].values()), f"rows {len(rows)} per type {cnt['rows_per_type']}")
    # filter proof: recompute N1 + shot from each kept game's calls.jsonl round records
    bad = 0; checked = 0
    for r in rows:
        m = r["meta"]; checked += 1
        if not (not (m["selfdmg"] > m["dealt"]) and (m["dealt"] > 0 or (m["impact_dist"] is not None and m["impact_dist"] <= SHOT_COLS))): bad += 1
        sm = read_json(os.path.join(a.games_dir, m["game"], "summary.json"))
        if sm["winner"] is None or "AB"[sm["winner"]] != m["seat"]: bad += 1
    check("every row passes N1 and the shot rule and is the winner's", bad == 0 and checked > 0, f"{checked} rows")
    wm = sum(s["winner_moves"] for s in sums)
    check("filter removed rows (winner moves > rows before cap)", wm > cnt["rows_before_cap"] > 0, f"winner moves {wm} -> {cnt['rows_before_cap']} after N1+shot")
    seeds_all = [s["map_seed"] for s in sums]
    check("seeds unique, train range only, k >= 10000, none in first dataset / eval / self-play", len(set(seeds_all)) == len(seeds_all) and all(SR.split_of(s) == "TRAIN_TEACHER" and (s - 50_000_000) % 100_000 >= K0 for s in seeds_all), f"{len(seeds_all)} games")
    check("manifest has seeds, models, prompt sha, cap 15, filter, counts, sha256", all(k in man for k in ("seeds", "teacher", "prompt", "round_cap", "filter", "counts", "files")) and man["round_cap"] == 15 and man["files"]["sft"]["sha256"] == sha_file(os.path.join(a.out, SFT_NAME)))
    check("raw calls.jsonl per game", all(os.path.getsize(os.path.join(a.games_dir, s["id"], "calls.jsonl")) > 0 for s in sums))
    pr = [json.loads(l) for l in open(os.path.join(a.out, "rows_prompt_reply.jsonl"))]; check("rows_prompt_reply.jsonl has {prompt, reply}", len(pr) == len(rows) and all(set(x) == {"prompt", "reply", "meta"} for x in pr))
    # SFT reader
    check("SFT reader: tools/check_sft_eos.py (Halo tokenize + completion spans) / json loader", sft_reader(os.path.join(a.out, SFT_NAME), len(rows)), "")
    # 2) EUR cap stops it and never exceeds it
    d2 = ns(out=os.path.join(tmp, "ds_cap"), games_dir=os.path.join(tmp, "games_cap"), max_eur=0.05, target_rows=800, batch_games=40, k0=K0); log.clear()
    p2 = run(d2, url, "FAKE_KEY", backoff=0.05, say=quiet); sp = spent_usd(os.path.join(d2.games_dir, "cost.jsonl")) * EUR_PER_USD; m2 = json.load(open(os.path.join(d2.out, "manifest.json")))
    check("EUR cap stops the run (never exceeded)", m2["status"] == "eur_cap" and 0 < sp <= d2.max_eur and m2["counts"]["rows"] < 800 and m2["counts"]["games_played"] > 0, f"spent {sp:.5f} EUR of cap {d2.max_eur}, status {m2['status']}, games {m2['counts']['games_played']}")
    # 3) resume: re-run with a higher cap continues, no duplicated seeds, finished games are not replayed
    before = {s["id"]: s["finished"] for s in load_summaries(d2.games_dir)}; spent_before = sp / EUR_PER_USD
    d3 = ns(out=d2.out, games_dir=d2.games_dir, max_eur=0.25, target_rows=800, batch_games=40, k0=K0); p3 = run(d3, url, "FAKE_KEY", backoff=0.05, say=quiet)
    s3 = load_summaries(d3.games_dir); ids = [s["id"] for s in s3]; seeds3 = [s["map_seed"] for s in s3]
    check("resume continues (more games), same finished games untouched, no duplicated seeds", len(s3) > len(before) and all(next(x for x in s3 if x["id"] == i)["finished"] == f for i, f in before.items()) and len(set(seeds3)) == len(seeds3) == len(set(ids)), f"{len(before)} -> {len(s3)} games")
    check("resume: cumulative cost kept and still under the (new) cap", spent_usd(os.path.join(d3.games_dir, "cost.jsonl")) >= spent_before and spent_usd(os.path.join(d3.games_dir, "cost.jsonl")) * EUR_PER_USD <= d3.max_eur)
    # 4) real kill/resume of a batch: STOP file in the middle
    d4 = ns(out=os.path.join(tmp, "ds_stop"), games_dir=os.path.join(tmp, "games_stop"), target_rows=800, batch_games=16); os.makedirs(d4.games_dir, exist_ok=True)
    def _stopper():
        while len(load_summaries(d4.games_dir)) < 6: time.sleep(0.01)
        open(os.path.join(d4.games_dir, "STOP"), "w").close()
    t = threading.Thread(target=_stopper, daemon=True); t.start(); p4 = run(d4, url, "FAKE_KEY", backoff=0.05, say=quiet)
    m4 = json.load(open(os.path.join(d4.out, "manifest.json"))); os.remove(os.path.join(d4.games_dir, "STOP")); n4 = len(load_summaries(d4.games_dir)); d4b = ns(out=d4.out, games_dir=d4.games_dir, target_rows=800, batch_games=16, max_eur=0.5)
    p4b = run(d4b, url, "FAKE_KEY", backoff=0.05, say=quiet); s4 = load_summaries(d4b.games_dir); parts = sum(f.startswith("calls.partial") for g in os.listdir(d4b.games_dir) if os.path.isdir(os.path.join(d4b.games_dir, g)) for f in os.listdir(os.path.join(d4b.games_dir, g)))
    check("STOP mid-batch then resume: no duplicated seed, partial games replayed", m4["status"] == "stop_requested" and len({s['map_seed'] for s in s4}) == len(s4) > n4 and parts > 0, f"stopped after {n4} games, resumed to {len(s4)}, partial logs {parts}")
    print("DRY-RUN", "GREEN" if ok else "RED", "dir:", tmp); srv.shutdown(); return 0 if ok else 1


def sft_reader(path, nrows):
    """Load the SFT file the way the trainer does: (1) tools/check_sft_eos.py in the Ministral venv (Halo tokenize_training_conversation + completion spans + EOS), else (2) plain json check of the format."""
    rows = [json.loads(l) for l in open(path)]
    fmt = all([m["role"] for m in r["messages"]] == ["user", "assistant"] and isinstance(r["meta"], dict) for r in rows) and len(rows) == nrows
    py = os.path.join(ROOT, "results", "ministral3_base", ".venv", "bin", "python"); tok = os.path.join(ROOT, "results", "ministral3_base")
    if os.path.exists(py) and os.path.exists(os.path.join(tok, "tokenizer.json")):
        r = subprocess.run([py, "-I", os.path.join(HERE, "check_sft_eos.py"), "--data", path, "--max-length", "8192"], capture_output=True, text=True, timeout=600)
        print("   check_sft_eos rc", r.returncode, (r.stdout.strip().splitlines() or [""])[-1][:200], (r.stderr.strip().splitlines() or [""])[-1][:200])
        return fmt and r.returncode == 0
    print("   (tokenizer / venv not present: only the structural reader was run)"); return fmt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--live", action="store_true"); ap.add_argument("--yes-api", action="store_true")
    ap.add_argument("--batch-games", type=int, default=100); ap.add_argument("--target-rows", type=int, default=270); ap.add_argument("--min-rows", type=int, default=135); ap.add_argument("--max-eur", type=float, default=4.50)
    ap.add_argument("--eur-per-usd", type=float, default=EUR_PER_USD); ap.add_argument("--k0", type=int, default=K0); ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=OUT); ap.add_argument("--games-dir", default=GAMES); ap.add_argument("--out-root", default=None, help="dry-run scratch dir"); ap.add_argument("--lock", default=LK.DEFAULT_LOCK)
    a = ap.parse_args(); LOCK["path"] = os.path.abspath(a.lock)
    if a.dry_run: sys.exit(dry(a))
    if not (a.live and a.yes_api): raise SystemExit("REFUSED: a live run spends API money: needs --live --yes-api (the author's own go)")
    if a.max_eur > 7.50: raise SystemExit("--max-eur above the 7.50 cap (the author 12-13 approve)")
    get_key(); a.games_dir = os.path.abspath(a.games_dir); a.out = os.path.abspath(a.out)
    prog = run(a, BASE_URL, KEY_ENV); sys.exit(prog.get("rc", 0))
