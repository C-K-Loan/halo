#!/usr/bin/env python3
"""Teacher (Mistral Small 4, mistral-small-2603, reasoning off) vs bot:naive:12 on the SAME 240 eval maps, seats (parity), bot seed and invalid rule as the student game_score_bot eval.
Thin wrapper: builds tools/opponent_openai_compat.OpenAICompat (one user message = the locked P1 prompt, temperature 0.65, max_tokens 4096, top_p not sent, reasoning_effort none, 1 network retry
after 5 s on 408/429/5xx/net errors = the teacher-data-generation Caller rule) and hands the run to tools/game_score/game_score.py (--a oai --b bot:naive:12, --seats parity, --per-type 30, seed 0, --shot-log).
Invalid reply ends the game (-1.5/+0.5 in crater_p1 terms = loss for the invalid side) exactly as in game_score.play_game; a call that fails after the retry is NOT recorded as a game (failed_calls in summary.json; rerun resumes).
Outputs in --out: run_config.json games.jsonl summary.json shots.jsonl cost.jsonl (+ STOP when the cap is hit). Key: env MISTRAL_API_KEY, else read in-process from `your secret manager (key: shared/mistral_key)` (never printed/logged).
  live:     python3 tools/teacher_vs_bot_240.py --live --yes-api --out results/game_score/teacher-vs-bot240
  dry-run:  python3 tools/teacher_vs_bot_240.py --dry-run [--max-maps 24]   (local FAKE OpenAI-compatible server; no network, no key, no spend)"""
import argparse, json, os, subprocess, sys, threading, http.server, hashlib, tempfile, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "game_score")); sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))
import opponents as O
from opponent_openai_compat import OpenAICompat
import game_score as GS

MODEL, BASE_URL, KEY_ENV = "mistral-small-2603", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"
PRICE_IN, PRICE_OUT, TEMP, MAXTOK, CAP = 0.15, 0.60, 0.65, 4096, 2.60
VALID = "ok \\boxed{walk=0 bazooka angle=45 power=60}"


class Fake(http.server.BaseHTTPRequestHandler):
    """Fake chat endpoint: valid reply, except `bad_pct` percent of prompts (hash of the text) get garbage (-> invalid -> game ends); every 400th request is a 503 once (retry test)."""
    n = 0; lock = threading.Lock(); bad_pct = 3; tin = 2700; tout = 300; fail503 = True; seen503 = set()
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); text = body["messages"][0]["content"]
        assert self.headers.get("Authorization", "").startswith("Bearer ") and body["model"] == MODEL and body["temperature"] == TEMP and body.get("reasoning_effort") == "none" and len(body["messages"]) == 1
        with Fake.lock: Fake.n += 1; n = Fake.n
        h = hashlib.md5(text.encode()).hexdigest()
        if Fake.fail503 and n % 400 == 0 and h not in Fake.seen503: Fake.seen503.add(h); self.send_response(503); self.end_headers(); return
        bad = int(h[:4], 16) % 100 < Fake.bad_pct
        js = {"choices": [{"message": {"content": "I cannot decide" if bad else VALID}, "finish_reason": "stop"}], "usage": {"prompt_tokens": Fake.tin, "completion_tokens": Fake.tout}}
        data = json.dumps(js).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


def get_key():
    if os.environ.get(KEY_ENV): return
    r = subprocess.run(["secret-tool", "get", "shared/mistral_key"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip(): raise SystemExit("no key: set MISTRAL_API_KEY or make `your secret manager (key: shared/mistral_key)` work on this host (value is never printed)")
    os.environ[KEY_ENV] = r.stdout.strip()


def run(base_url, out, max_usd, per_type, max_maps, concurrency, key_env=KEY_ENV, backoff=5.0):
    os.makedirs(out, exist_ok=True)
    ad = OpenAICompat(base_url, MODEL, key_env, PRICE_IN, PRICE_OUT, max_usd, TEMP, MAXTOK, 120.0, 1, backoff, os.path.join(out, "cost.jsonl"), concurrency, os.path.join(out, "STOP"), "max_tokens", {"reasoning_effort": "none"})
    orig = O.make_adapter; O.make_adapter = lambda spec, cfg=None: ad if spec == "oai" else orig(spec, cfg)
    args = GS.parser().parse_args(["run", "--a", "oai", "--b", "bot:naive:12", "--seats", "parity", "--per-type", str(per_type), "--max-maps", str(max_maps), "--concurrency", str(concurrency), "--shot-log", "--out", out, "--bootstrap-reps", "2000"])
    try: args.fn(args)
    except SystemExit as e: print("exit", e.code)
    return ad


def dry(a):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = a.out or tempfile.mkdtemp(prefix="tvb240-dry-"); ok = True
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    d1 = os.path.join(tmp, "full"); shutil.rmtree(d1, ignore_errors=True); Fake.n = 0
    ad = run(url, d1, CAP, 30, a.max_maps, 8, "FAKE_KEY", backoff=0.1); rows = GS.load_rows(d1); want = 240 if not a.max_maps else a.max_maps
    check("games complete", len(rows) == want, f"{len(rows)}/{want}")
    check("same ids as student eval (map.aSEAT, parity seats)", len({r["id"] for r in rows}) == len(rows) and all(r["b"] == "bot:naive:12" and r["a"] == "oai" for r in rows))
    check("shots.jsonl written", os.path.getsize(os.path.join(d1, "shots.jsonl")) > 0)
    inv = [r for r in rows if r["end_kind"] == "invalid" and r["a_invalid"]]; check("invalid reply ends the game as a loss for A", len(inv) > 0 and all(r["score"] == 0.0 for r in inv), f"{len(inv)} own-invalid games")
    check("cost <= cap and logged", 0 < ad.spent() <= CAP and os.path.getsize(os.path.join(d1, "cost.jsonl")) > 0, f"spent {ad.spent():.4f} USD, {Fake.n} requests")
    check("summary.json same format", all(k in json.load(open(os.path.join(d1, "summary.json"))) for k in ("overall", "map_bootstrap", "by_type", "a_calls", "a_tokens_out", "usd")))
    check("503 retried (no failed calls)", json.load(open(os.path.join(d1, "summary.json")))["failed_calls"] == [], f"503 injected {len(Fake.seen503)}x")
    d2 = os.path.join(tmp, "cap"); shutil.rmtree(d2, ignore_errors=True); cap = 0.15; ad2 = run(url, d2, cap, 30, a.max_maps or 240, 8, "FAKE_KEY", backoff=0.1)
    check("cap stops the run (STOP touched, spent <= cap, fewer games)", os.path.exists(os.path.join(d2, "STOP")) and ad2.spent() <= cap and len(GS.load_rows(d2)) < want, f"cap {cap}, spent {ad2.spent():.4f}, games {len(GS.load_rows(d2))}")
    print("DRY-RUN", "GREEN" if ok else "RED", "dirs:", d1, d2); srv.shutdown(); return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--live", action="store_true"); ap.add_argument("--yes-api", action="store_true")
    ap.add_argument("--out", default=None); ap.add_argument("--max-usd", type=float, default=CAP); ap.add_argument("--max-maps", type=int, default=0, help="smoke subset (0 = all 240)"); ap.add_argument("--concurrency", type=int, default=8); a = ap.parse_args()
    if a.dry_run: sys.exit(dry(a))
    if not (a.live and a.yes_api): raise SystemExit("REFUSED: a live run spends API money: needs --live --yes-api (the author's own go)")
    if a.max_usd > CAP: raise SystemExit(f"--max-usd above the {CAP} cap")
    get_key(); out = a.out or os.path.join(GS.OUT_ROOT, "teacher-vs-bot240"); run(BASE_URL, out, a.max_usd, 30, a.max_maps, a.concurrency)
