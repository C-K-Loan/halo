#!/usr/bin/env python3
"""Crater 1.5 BASE-model self-play on the 240-map EVALUATION set, against a vLLM OpenAI-compatible /v1/completions server (raw completion, base wrapper). NEW FILE; selfplay.py and alt_*.py untouched.
  python3 -m crater15.base_selfplay_eval run --url http://HOST:8000 --model NAME --tag base-ministral3-3b [--temperature 0.6] [--concurrency 16] [--limit N] [--ids T1-e01,..] [--max-tokens 4096] [--rounds 25]
  python3 -m crater15.base_selfplay_eval report --tag TAG          (re-aggregate from the finished games; also done at the end of `run`)
Per round and seat (both seats = the same model): prompt = locked P1 template through crater15.prompt.build_prompt (fresh prompt per round: rules + state + last rounds, no chat history),
text sent = base_wrapper.build_prompt_text(prompt) = prompt + "\\n\\nReply:\\n"; NO stop strings; the model ends with EOS (finish_reason "stop"); finish_reason "length" = cut = invalid (parse.CUT).
temperature default 0.6, top_p default 0.95 (SPIRAL evaluation sampling, both are parameters), max_tokens 4096, cap 25 rounds, seed per call = (map_seed * 1000 + 2 * round + seat) % 2**31.
An invalid answer ENDS the match at once with the same rewards (par_sim.Game.step: invalid / double_invalid, REWARD_SCALES). No retries, no restarts (a network failure retries the same request 3 times, then the game is left unfinished).
Logging: DIR/games/<id>/calls.jsonl, every raw request+response appended with flush+fsync BEFORE parsing; summary.json (atomic, written last) = commit marker. RESUME: finished games are skipped;
a half-played game is renamed calls.partial-<UTC>.jsonl and replayed from the seed. STOP: `touch DIR/STOP` or SIGTERM/SIGINT: no new request, running games are left half-played (replayed on resume), exit 0.
RUBRICS (read-only reuse of rubrics.py / rubrics_extra.py): per finished game rubrics_extra.game_extra + rubrics.match_rubrics are stored in summary.json (errors are recorded, never fatal); report pools them.
Output: results/crater15_eval_runs/<tag>/ . Needs only the stdlib + the crater package; NO model/API call is made by importing or testing this file against the fake server in tests/test_base_selfplay_eval.py."""
from __future__ import annotations
import argparse, datetime, json, os, signal, sys, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, CRATER)
from crater15 import par_sim as P, parse, prompt as Pr, dataset_maps as D, base_wrapper as W, chat_mode   # chat_mode = optional /v1/chat/completions (off unless CHAT_SYSTEM_FILE)

MANIFEST = os.path.join(CRATER, "results", "crater15_eval", "manifest.json"); OUT_ROOT = os.path.join(CRATER, "results", "crater15_eval_runs")
TEMPLATE = os.path.join(HERE, "templates", "P1.txt"); TEMP, TOP_P, MAX_TOKENS, ROUNDS = 0.6, 0.95, 4096, P.CAP_ROUNDS      # SPIRAL evaluation sampling temperature 0.6, top_p 0.95, both parameters

def now(): return datetime.datetime.now(datetime.timezone.utc)
def stamp(): return now().strftime("%Y%m%dT%H%M%S.%fZ")
def append(path, rec):
    with open(path, "a") as f: f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
def atomic_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
def read_json(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None

class StopNow(Exception): pass

class Client:
    def __init__(self, url, model, temperature, top_p, max_tokens, api_key=None, stop=None):
        self.url, self.model, self.t, self.top_p, self.mt, self.key, self.stop = url.rstrip("/"), model, temperature, top_p, max_tokens, api_key, stop
        self.seed_offset = 0   # sampling seed (noise band); 0 = the original per-call seeds (E0 row)
    def transport(self, body):
        h = {"Content-Type": "application/json"}
        if self.key: h["Authorization"] = "Bearer " + self.key
        with urllib.request.urlopen(urllib.request.Request(self.url + ("/v1/chat/completions" if "messages" in body else "/v1/completions"), json.dumps(body).encode(), h), timeout=1800) as r: return json.load(r)
    def complete(self, text, seed, log):
        if self.stop and self.stop(): raise StopNow()
        body = {"model": self.model, "prompt": text, "n": 1, "temperature": self.t, "top_p": self.top_p, "max_tokens": self.mt, "seed": seed}; err = None
        if chat_mode.enabled(): body.pop("prompt"); body["messages"] = chat_mode.messages(text[:-len(W.SEP)] if text.endswith(W.SEP) else text)   # (E0r only)
        for att in range(3):
            t0 = time.time()
            try: js = self.transport(body)
            except Exception as e: err = repr(e)[:300]; log({"kind": "net_error", "attempt": att, "error": err}); time.sleep(min(30, 2 ** att)); continue
            log({"kind": "raw", "ts": time.time(), "seconds": round(time.time() - t0, 3), "request": body, "response": js})      # BEFORE parsing
            c = js["choices"][0]; u = js.get("usage") or {}
            return {"text": c.get("text") or chat_mode.choice_text(c)[0], "reasoning": chat_mode.choice_text(c)[1] if "message" in c else "", "finish": c.get("finish_reason"), "tokens_in": u.get("prompt_tokens", 0), "tokens_out": u.get("completion_tokens", 0), "seconds": round(time.time() - t0, 3)}
        raise RuntimeError("request failed 3 times: " + str(err))

def play_game(g, cl, out_dir, rounds, tp, rubrics=True):
    """-> summary dict (also written as summary.json), or None when stopped/failed (game left half-played)."""
    d = os.path.join(out_dir, "games", g["id"]); os.makedirs(d, exist_ok=True); calls = os.path.join(d, "calls.jsonl")
    if os.path.exists(calls) and os.path.getsize(calls): os.replace(calls, os.path.join(d, f"calls.partial-{stamp()}.jsonl"))
    log = lambda rec: append(calls, rec)
    P.new_game = D.forced_new_game; game = P.Game(g["map_seed"], cap=rounds); seed = int(g["map_seed"]); t0 = time.time()
    log({"kind": "game_start", "id": g["id"], "map_seed": seed, "map_kind": g["kind"], "template": "P1", "temperature": cl.t, "top_p": cl.top_p, "max_tokens": cl.mt, "cap_rounds": rounds, "model": cl.model, "wrapper_sep": W.SEP})
    tot = {"calls": 0, "valid": 0, "cut": 0, "tokens_in": 0, "tokens_out": 0, "gen_seconds": 0.0}
    try:
        for r in range(rounds):
            parsed = []
            for seat in (0, 1):
                text, meta = Pr.build_prompt(game, seat, tp); rec = cl.complete(W.build_prompt_text(text), (seed * 1000 + 2 * r + seat + cl.seed_offset) % 2**31, log)
                p = parse.parse_reply(P.view(game.s, seat), rec["text"], rec["finish"], meta.get("grammar", "json"))
                tot["calls"] += 1; tot["valid"] += p["invalid"] is None; tot["cut"] += rec["finish"] in parse.CUT; tot["tokens_in"] += rec["tokens_in"]; tot["tokens_out"] += rec["tokens_out"]; tot["gen_seconds"] += rec["seconds"]
                log({"kind": "parsed", "round": r + 1, "seat": "AB"[seat], "valid": p["invalid"] is None, "invalid_reason": p["invalid"], "action": p["action"], "note": p["note"], "box": p["box"], "finish": rec["finish"], "tokens_in": rec["tokens_in"], "tokens_out": rec["tokens_out"]})
                parsed.append(p)
            rr = game.step(parsed)
            if rr: log({"kind": "round", "round": r + 1, "damage": rr["damage"], "hp": rr["end"]["hp"], "x": rr["end"]["x"], "collision": rr.get("collision"), "text": Pr.describe_round(rr, 0, game.cap)})
            if game.end: break
    except StopNow: return None
    except Exception as e: log({"kind": "game_error", "error": f"{type(e).__name__}: {e}"[:300]}); return None
    match = {"id": g["id"], "kind": g["kind_id"], "seed": seed, "cap": rounds, "rounds": game.rounds, "end": game.end}
    log({"kind": "match_end", "end": game.end, "rounds_played": len(game.rounds), "hp": [w.hp for w in game.s.worms]})
    sm = {"id": g["id"], "kind_id": g["kind_id"], "map_seed": seed, "end": game.end, "rounds_played": len(game.rounds), "hp": [w.hp for w in game.s.worms], **tot, "wall_seconds": round(time.time() - t0, 1), "finished_at": now().isoformat()}
    if rubrics:
        try:
            from crater15 import rubrics as RB, rubrics_extra as RX
            sm["extra"] = RX.game_extra(match); sm["rubric"] = json.loads(json.dumps(RB.match_rubrics(match), default=lambda o: None))
        except Exception as e: sm["rubric_error"] = f"{type(e).__name__}: {e}"[:300]
    atomic_json(os.path.join(d, "summary.json"), sm)                                                                  # commit marker, LAST
    return sm

def select(a):
    gs = json.load(open(MANIFEST))["games"]
    if a.ids: gs = [g for g in gs if g["id"] in set(a.ids.split(","))]
    if a.limit:
        step = len(gs) / a.limit; gs = [gs[int(i * step)] for i in range(a.limit)]
    return gs

def cmd_run(a):
    out = os.path.join(OUT_ROOT, a.tag) if not a.out else a.out; os.makedirs(os.path.join(out, "games"), exist_ok=True); stopfile = os.path.join(out, "STOP")
    cfg = {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens, "rounds": a.rounds, "template": "P1", "model": a.model}
    if chat_mode.enabled(): cfg["chat_mode"] = "/v1/chat/completions, vendor system prompt chunks, answer=content"
    if a.seed: cfg["sampling_seed"] = a.seed   # key only when set, so old run_config.json files still resume
    cp = os.path.join(out, "run_config.json"); old = read_json(cp)
    if old and {k: old.get(k) for k in ("temperature", "top_p", "max_tokens", "rounds", "sampling_seed")} != {k: cfg.get(k) for k in ("temperature", "top_p", "max_tokens", "rounds", "sampling_seed")}: raise SystemExit(f"resume with different settings refused: {old} vs {cfg}")
    atomic_json(cp, cfg); stop = threading.Event(); signal.signal(signal.SIGTERM, lambda *_: stop.set()); signal.signal(signal.SIGINT, lambda *_: stop.set())
    should = lambda: stop.is_set() or os.path.exists(stopfile)
    cl = Client(a.url, a.model, a.temperature, a.top_p, a.max_tokens, a.api_key or os.environ.get("VLLM_API_KEY"), should); cl.seed_offset = a.seed; tp = Pr.load_template(TEMPLATE)
    todo = [g for g in select(a) if not read_json(os.path.join(out, "games", g["id"], "summary.json"))]
    print(f"{len(select(a))} games selected, {len(todo)} to play (finished ones are skipped)", flush=True); t0 = time.time(); done = []
    def work(g):
        if should(): return
        sm = play_game(g, cl, out, a.rounds, tp, not a.no_rubrics)
        if sm: done.append(sm); print(f"[{time.strftime('%H:%M:%S')}] {g['id']} {sm['end']['kind']} winner={sm['end'].get('winner')} rounds={sm['rounds_played']} valid {sm['valid']}/{sm['calls']} ({len(done)}/{len(todo)})", flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex: list(ex.map(work, todo))
    with open(os.path.join(out, "sessions.jsonl"), "a") as f: f.write(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)), "wall_seconds": round(time.time() - t0, 1), "games_finished": len(done), "tokens_out": sum(s["tokens_out"] for s in done), "stopped": should()}) + "\n")
    if should(): print("stopped; rerun the same command to resume"); sys.exit(0)
    cmd_report(a)

def cmd_report(a):
    out = os.path.join(OUT_ROOT, a.tag) if not a.out else a.out; S = [s for s in (read_json(p) for p in sorted(__import__("glob").glob(os.path.join(out, "games", "*", "summary.json")))) if s]
    sess = [json.loads(l) for l in open(os.path.join(out, "sessions.jsonl"))] if os.path.exists(os.path.join(out, "sessions.jsonl")) else []
    wall = sum(s["wall_seconds"] for s in sess); tout = sum(s["tokens_out"] for s in S); calls = sum(s["calls"] for s in S)
    R = {"tag": a.tag, "games_finished": len(S), "games_expected": len(select(a)), "end_kinds": {}, "by_type": {}, "calls": calls, "valid_share": round(sum(s["valid"] for s in S) / calls, 4) if calls else None, "cut_share": round(sum(s["cut"] for s in S) / calls, 4) if calls else None,
         "mean_tokens_out": round(tout / calls, 1) if calls else None, "mean_rounds": round(sum(s["rounds_played"] for s in S) / len(S), 2) if S else None, "tokens_per_second": round(tout / wall, 1) if wall else None, "wall_seconds_all_sessions": round(wall, 1)}
    for s in S:
        k = s["end"]["kind"]; R["end_kinds"][k] = R["end_kinds"].get(k, 0) + 1; t = R["by_type"].setdefault(s["kind_id"], {"games": 0, "invalid_end": 0, "calls": 0, "valid": 0}); t["games"] += 1; t["invalid_end"] += k in ("invalid", "double_invalid"); t["calls"] += s["calls"]; t["valid"] += s["valid"]
    R["invalid_end_share"] = round(sum(R["end_kinds"].get(k, 0) for k in ("invalid", "double_invalid")) / len(S), 4) if S else None
    try:
        from crater15 import rubrics_extra as RX
        ex = [s["extra"] for s in S if s.get("extra")]; R["rubrics_extra_summary"] = RX.summarize(RX.pool([{int(k): v for k, v in e["seats"].items()}[t] for e in ex for t in (0, 1)])) if ex else None
    except Exception as e: R["rubrics_extra_error"] = f"{type(e).__name__}: {e}"[:200]
    atomic_json(os.path.join(out, "report.json"), R); print(json.dumps({k: v for k, v in R.items() if k != "rubrics_extra_summary"}, indent=1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"]); ap.add_argument("--url", default=os.environ.get("VLLM_URL", "http://localhost:8000")); ap.add_argument("--model", default="mistralai/Ministral-3-3B-Base-2512")
    ap.add_argument("--tag", required=True, help="model tag; results go to results/crater15_eval_runs/<tag>/"); ap.add_argument("--out", default=None, help="override the output dir (tests)"); ap.add_argument("--api-key", default=None)
    ap.add_argument("--temperature", type=float, default=TEMP); ap.add_argument("--top-p", type=float, default=TOP_P); ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS); ap.add_argument("--rounds", type=int, default=ROUNDS); ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed added to every per-call seed (0 = original seeds; noise band: 20261217, 20261218)"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ids", default=None); ap.add_argument("--no-rubrics", action="store_true")
    a = ap.parse_args(); {"run": cmd_run, "report": cmd_report}[a.cmd](a)
if __name__ == "__main__": main()
