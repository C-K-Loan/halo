#!/usr/bin/env python3
"""P2 prompt variant for the game-score harness: P1 prompt + the aiming-method block (results/aim_probe/P2_prompt_block.txt), inserted between the ANSWER section and 'Observation:' in EVERY round's prompt.
NEW FILE, nothing existing is edited: crater15.prompt.build_prompt is wrapped in this process only (thin monkeypatch); parser, harness, base wrapper ('\\n\\nReply:\\n'), sampling, seats, bot seed are the P1 ones.
Maps: the FIRST 30 map ids of the 240-game eval IN THE EVALUATION'S OWN ORDER = game_score.select_maps(manifest, 30, max_maps=30) (round-robin over the types: T1-e01 .. T8-e01, T1-e02 .. T8-e02, T1-e03 .. T8-e03, T1-e04 .. T6-e04);
seats parity as in the 240 run (same seats/seeds/bot) -> 30 games. Shot log on. Extra file replies.jsonl (text of every non-bot reply) so the report can check the arithmetic.
  ids      print the 30 ids
  selftest P1 text unchanged when the block is removed again, block position, ids
  teacher  --dry-run  (FAKE local OpenAI-compatible server: no network, no key, no spend)   |   --live --yes-api --out DIR (Mistral teacher via tools/opponent_openai_compat, cap --max-usd, default 0.60)
  local    --runs T2:final BASE:0 T4_selfplay_f1:50 [--go]  (gpuhost: same vLLM serve path as tools/curve_eval.py -> games -> stop-server; without --go it only PRINTS the plan)   |  --dry-run (fake client, no server)"""
import argparse, hashlib, json, math, os, re, shutil, sys, tempfile, threading, http.server
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "game_score")); sys.path.insert(0, CRATER)
import opponents as O
import game_score as GS
from crater15 import prompt as Pr, base_wrapper as W
from opponent_openai_compat import OpenAICompat
import teacher_vs_bot_240 as T

BLOCK_PATH = os.path.join(CRATER, "results", "aim_probe", "P2_prompt_block.txt"); MARK = "Observation:\n"; N_MAPS = 30; BOT = "bot:naive:12"
OUT_TEACHER = os.path.join(GS.OUT_ROOT, "teacher-p2-30")


# ---- the prompt variant ------------------------------------------------------------------------------------------------------------
def load_block(path=BLOCK_PATH): return open(path).read().rstrip("\n") + "\n"
def insert_block(text, block):
    if text.count(MARK) != 1: raise ValueError(f"expected exactly one {MARK.strip()!r} in the prompt, found {text.count(MARK)}")
    return text.replace(MARK, block + "\n" + MARK, 1)
def remove_block(text, block): return text.replace(block + "\n" + MARK, MARK, 1)

_STATE = {"patched": False}
def install_prompt(block):
    """Wrap crater15.prompt.build_prompt (the object game_score.play_game calls as Pr.build_prompt) so every prompt of this process carries the block."""
    if _STATE["patched"]: return
    orig = Pr.build_prompt
    def p2(game, seat, template=Pr.DEFAULT_TEMPLATE):
        text, meta = orig(game, seat, template); return insert_block(text, block), meta
    Pr.build_prompt = p2; _STATE["patched"] = True; _STATE["orig"] = orig


# ---- reply log (additive) ----------------------------------------------------------------------------------------------------------
class Logged:
    """Proxy around an adapter: same reply(), plus one JSON line per non-bot reply in OUT/replies.jsonl."""
    def __init__(self, ad, path): self._ad, self._path, self._lock = ad, path, threading.Lock()
    def __getattr__(self, k): return getattr(self._ad, k)
    def reply(self, game, seat, prompt_fn, seed):
        r = self._ad.reply(game, seat, prompt_fn, seed)
        if self._ad.kind != "bot" and not r.get("error"):
            row = {"map_seed": getattr(game, "seed", None), "seat": seat, "round": len(getattr(game, "rounds", []) or []) + 1, "finish": r.get("finish"), "tokens_out": r.get("tokens_out"), "text": r.get("text")}
            with self._lock, open(self._path, "a") as f: f.write(json.dumps(row) + "\n")
        return r

def install_adapters(out, special=None):
    """O.make_adapter -> Logged(adapter); `special` = {spec: adapter} for pre-built adapters (the oai teacher)."""
    orig = O.make_adapter; cache = {}; lock = threading.Lock(); path = os.path.join(out, "replies.jsonl")
    def mk(spec, cfg=None):
        with lock:
            if spec not in cache: cache[spec] = Logged((special or {}).get(spec) or orig(spec, cfg), path)
            return cache[spec]
    O.make_adapter = mk
    return lambda: setattr(O, "make_adapter", orig)


def first_ids(n=N_MAPS):
    ms = GS.select_maps(json.load(open(GS.MANIFEST)), 30, n); jobs = GS.jobs_for(ms, "parity"); return [f"{m['id']}.a{s}" for m, s in jobs]


def run_games(spec_a, out, concurrency, special=None, fake_clients=None, n=N_MAPS, extra=()):
    os.makedirs(out, exist_ok=True); block = load_block(); install_prompt(block); restore = install_adapters(out, special)
    open(os.path.join(out, "P2_meta.json"), "w").write(json.dumps({"variant": "P2", "block_sha256": hashlib.sha256(block.encode()).hexdigest(), "block_path": os.path.relpath(BLOCK_PATH, CRATER), "marker": MARK.strip(), "max_maps": n, "ids": first_ids(n)}, indent=1))
    args = GS.parser().parse_args(["run", "--a", spec_a, "--b", BOT, "--seats", "parity", "--per-type", "30", "--max-maps", str(n), "--concurrency", str(concurrency), "--shot-log", "--out", out, "--bootstrap-reps", "2000", *extra])
    if fake_clients: args.fake_clients = fake_clients
    try: args.fn(args)
    except SystemExit as e: print("exit", e.code)
    finally: restore()


# ---- fakes (dry runs) --------------------------------------------------------------------------------------------------------------
def power_for(dx, dy, wind, ang):
    a = 0.3 * wind; Tn = math.tan(math.radians(ang)); C = math.cos(math.radians(ang)); d = 5 + 0.5 * a * Tn; num = dx * Tn - dy
    if d <= 0 or num <= 0: return None
    t2 = num / d; t = math.sqrt(t2); sp = (dx - 0.5 * a * t2) / (C * t); return a, Tn, C, t2, t, sp, sp / 0.4

def fake_reply(prompt, bad=False):
    """A P2-style reply computed from the prompt text itself (positions, grounds, wind) with the method of the block; 3% garbage by prompt hash."""
    if bad: return "I cannot decide"
    w = re.findall(r"^(A1|B1) \((yours|enemy)\) x=(\d+) ground=(\d+)", prompt, re.M); wind = int(re.findall(r"Wind: ([+-]?\d+)", prompt)[-1])
    me = next(x for x in w if x[1] == "yours"); en = next(x for x in w if x[1] == "enemy"); mx, mg, ex, eg = int(me[2]), int(me[3]), int(en[2]), int(en[3])
    left = ex < mx; dx = abs(ex - mx); dy = (eg + 1) - (mg + 1.5); wd = -wind if left else wind; ang = 45
    r = power_for(dx, dy, wd, ang)
    if r is None or round(r[6]) > 100: return f"Hard shot, firing anyway.\n\\boxed{{bazooka angle={180 - ang if left else ang} power=100}}"
    a, Tn, C, t2, t, sp, pw = r
    return (f"dx = {dx}, dy = {dy:g}, a = {a:g}\nangle {ang}: T = {Tn:.2f}, C = {C:.3f}\nt2 = ({dx} x {Tn:.2f} - {dy:g}) / (5 + 0.5 x {a:g} x {Tn:.2f}) = {t2:.2f}, t = {t:.2f}\n"
            f"speed = {sp:.2f}, power = {sp:.2f} / 0.4 = {pw:.1f} -> {round(pw)}\n\\boxed{{bazooka angle={180 - ang if left else ang} power={round(pw)}}}")

class FakeClient:
    """Stands in for crater15.base_selfplay_eval.Client (local vLLM path): complete(text, seed, log) -> dict; records every prompt."""
    def __init__(self): self.prompts = []; self.lock = threading.Lock()
    def complete(self, text, seed, log):
        with self.lock: self.prompts.append(text)
        return {"text": fake_reply(text, int(hashlib.md5(text.encode()).hexdigest()[:4], 16) % 100 < 3), "reasoning": "", "finish": "stop", "tokens_in": 3000, "tokens_out": 250, "seconds": 0.01}

class FakeP2(T.Fake):
    """T.Fake with P2-style replies and a record of every sent prompt; bad_pct 3, every 400th request 503 once (as T.Fake)."""
    sent = []
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); text = body["messages"][0]["content"]
        assert self.headers.get("Authorization", "").startswith("Bearer ") and body["model"] == T.MODEL and body["temperature"] == T.TEMP and body.get("reasoning_effort") == "none" and len(body["messages"]) == 1
        with T.Fake.lock: T.Fake.n += 1; n = T.Fake.n; FakeP2.sent.append(text)
        h = hashlib.md5(text.encode()).hexdigest()
        if T.Fake.fail503 and n % 400 == 0 and h not in T.Fake.seen503: T.Fake.seen503.add(h); self.send_response(503); self.end_headers(); return
        bad = int(h[:4], 16) % 100 < T.Fake.bad_pct
        js = {"choices": [{"message": {"content": fake_reply(text, bad)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3100, "completion_tokens": 250}}
        data = json.dumps(js).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


# ---- teacher -----------------------------------------------------------------------------------------------------------------------
def teacher_adapter(base_url, out, max_usd, concurrency, key_env=T.KEY_ENV, backoff=5.0):
    os.makedirs(out, exist_ok=True)
    return OpenAICompat(base_url, T.MODEL, key_env, T.PRICE_IN, T.PRICE_OUT, max_usd, T.TEMP, T.MAXTOK, 120.0, 1, backoff, os.path.join(out, "cost.jsonl"), concurrency, os.path.join(out, "STOP"), "max_tokens", {"reasoning_effort": "none"})

def teacher_run(base_url, out, max_usd, concurrency, key_env=T.KEY_ENV, backoff=5.0):
    ad = teacher_adapter(base_url, out, max_usd, concurrency, key_env, backoff); run_games("oai", out, concurrency, special={"oai": ad}); return ad

def teacher_dry(a):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeP2); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = a.out or tempfile.mkdtemp(prefix="teacher-p2-dry-"); ok = True; block = load_block()
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    d1 = os.path.join(tmp, "full"); shutil.rmtree(d1, ignore_errors=True); T.Fake.n = 0; FakeP2.sent.clear(); ids = first_ids()
    ad = teacher_run(url, d1, a.max_usd, 8, "FAKE_KEY", 0.1); rows = GS.load_rows(d1)
    check("30 games complete", len(rows) == N_MAPS and sorted(r["id"] for r in rows) == sorted(ids), f"{len(rows)}/{N_MAPS}")
    check("P2 block in EVERY sent prompt, after the ANSWER section, before 'Observation:'", len(FakeP2.sent) > 0 and all(block in t and t.index("ANSWER") < t.index("FLIGHT PHYSICS") < t.index(MARK) for t in FakeP2.sent), f"{len(FakeP2.sent)} requests")
    check("removing the block gives back a block-free P1-shaped prompt", all(MARK in remove_block(t, block) and "FLIGHT PHYSICS" not in remove_block(t, block) for t in FakeP2.sent))
    check("shots.jsonl written", os.path.exists(os.path.join(d1, "shots.jsonl")) and os.path.getsize(os.path.join(d1, "shots.jsonl")) > 0)
    check("replies.jsonl written", os.path.exists(os.path.join(d1, "replies.jsonl")) and os.path.getsize(os.path.join(d1, "replies.jsonl")) > 0)
    check("cost <= cap and logged", 0 < ad.spent() <= a.max_usd and os.path.getsize(os.path.join(d1, "cost.jsonl")) > 0, f"spent {ad.spent():.4f} of cap {a.max_usd} USD, {T.Fake.n} requests")
    check("503 retried / no failed calls", json.load(open(os.path.join(d1, "summary.json")))["failed_calls"] == [], f"503 injected {len(T.Fake.seen503)}x")
    d2 = os.path.join(tmp, "cap"); shutil.rmtree(d2, ignore_errors=True); cap = 0.02; ad2 = teacher_run(url, d2, cap, 8, "FAKE_KEY", 0.1)
    check("cap works (STOP touched, spent <= cap, fewer than 30 games)", os.path.exists(os.path.join(d2, "STOP")) and ad2.spent() <= cap and len(GS.load_rows(d2)) < N_MAPS, f"cap {cap}, spent {ad2.spent():.4f}, games {len(GS.load_rows(d2))}")
    print("DRY-RUN", "GREEN" if ok else "RED", "dirs:", d1, d2); srv.shutdown(); return 0 if ok else 1


# ---- gpuhost local model path (same flow as tools/curve_eval.py evaluate()) -------------------------------------------------------------
def local_dry(a):
    fc = FakeClient(); spec = "model:http://127.0.0.1:1@crater-model,wrapper=base"; tmp = a.out or tempfile.mkdtemp(prefix="local-p2-dry-"); out = os.path.join(tmp, "curve-p2-FAKE-0-vs-bot30"); shutil.rmtree(out, ignore_errors=True); ok = True; block = load_block()
    run_games(spec, out, 8, fake_clients={spec: fc}); rows = GS.load_rows(out)
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    check("30 games complete", len(rows) == N_MAPS, f"{len(rows)}")
    check("every model prompt = P2 block + base wrapper suffix", len(fc.prompts) > 0 and all(block in t and t.endswith(W.SEP) for t in fc.prompts), f"{len(fc.prompts)} prompts")
    check("shots.jsonl + replies.jsonl written", all(os.path.getsize(os.path.join(out, f)) > 0 for f in ("shots.jsonl", "replies.jsonl")))
    print("LOCAL DRY-RUN", "GREEN" if ok else "RED", out); return 0 if ok else 1

def local_live(a):
    """gpuhost: for each run:step of --runs, same per-checkpoint flow as curve_eval.evaluate (lease, one checkpoint on disk, rented_eval check_format+serve, games, stop-server, delete weights)."""
    import curve_eval as CE, subprocess
    rows = {(r["run"], r["step"]): r for r in CE.rows()}; os.makedirs(os.path.join(CE.EROOT, "raw"), exist_ok=True)
    for spec in a.runs:
        run, _, step = spec.partition(":"); r = rows.get((run, step))
        if not r or not r["repo"].strip(): CE.log("no repo row for", spec); continue
        tag = f"curve-p2-{run}-{step}".replace("/", "_"); gdir = os.path.join(CE.EROOT, "raw", "game_score", tag + "-vs-bot30"); repo = r["repo"].strip(); local = repo.startswith("/")
        if os.path.exists(os.path.join(gdir, "summary.json")) and len(GS.load_rows(gdir)) >= N_MAPS: CE.log("already done", spec); continue
        wd0 = wd = os.path.join(CE.WDIR, f"{run}_{step}"); CE.purge_weights()
        if CE.free_gb() < CE.MIN_FREE_GB: CE.log("free disk too low"); sys.exit(3)
        if CE.paused(): CE.log("GPUHOST_PLAY present: paused"); sys.exit(0)
        if not CE.acquire_gpu(): CE.log("no GPU lease"); sys.exit(0)
        try:
            if local: wd = repo
            else:
                from huggingface_hub import snapshot_download
                sub = (r.get("subfolder") or "").strip().strip("/")
                kw = {"allow_patterns": ["*.json", "*.safetensors", "*.jinja"], "ignore_patterns": ["ckpt/*"]} if sub == "." else ({"allow_patterns": [sub + "/*"]} if sub else {})
                snapshot_download(repo, revision=(r.get("revision") or "").strip() or None, local_dir=wd, **kw)
                if sub and sub != ".": wd = os.path.join(wd, sub)
            env = dict(os.environ, CRATER_DIR=CE.CRATER, EVAL_OUT=os.path.join(CE.EROOT, "raw"), CRATER_EVAL_ROOT=os.path.join(CE.EROOT, "state_" + tag), KILL_SERVER_ON_EXIT="0", FRESH_ON_GATE_FAIL="1",
                       VENV_SRV=os.path.join(CE.VENV, "venv-vllm"), VENV_CLI=os.path.join(CE.VENV, "venv-client"), PORT=CE.PORT, HF_HOME=os.path.join(CE.VENV, "hf-cache"))
            pre = ["nice", "-n", "10", "bash", os.path.join(CE.CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", env["CRATER_EVAL_ROOT"], "--base-weights", CE.BASE_TOK, "--weights", wd, "--tag", tag, "--force", "--port", CE.PORT]
            rc = subprocess.run(pre + ["check_format", "serve"], env=env).returncode
            if rc != 0: CE.log("serve failed", spec); continue
            import threading; done_ev = threading.Event(); threading.Thread(target=CE.lease_watch, args=(os.path.join(env["CRATER_EVAL_ROOT"], "STOP"), done_ev, env), daemon=True).start()   # lease lost / STOP / GPUHOST_PLAY -> stop-server within 45 s
            try: run_games(f"model:http://127.0.0.1:{CE.PORT}@crater-model,wrapper=base", gdir, a.concurrency)   # served name = rented_eval.sh default crater-model; sampling 0.6/0.95/4096, seed 0 = harness defaults
            finally: done_ev.set(); subprocess.run(pre + ["stop-server"], env=env, timeout=60)
            CE.log("done", spec, gdir)
        finally:
            CE.release_gpu()
            if not local: shutil.rmtree(wd0, ignore_errors=True); CE.hf_cache_purge(repo)

def selftest(_a):
    block = load_block(); ok = True
    from crater15 import par_sim as P
    g = P.Game(3005, cap=25); tpl = Pr.load_template(GS.TEMPLATE); p1 = Pr.build_prompt(g, 0, tpl)[0]; p2 = insert_block(p1, block)
    for name, c in (("P1 text restored by remove_block", remove_block(p2, block) == p1), ("block between ANSWER and Observation", p2.index("ANSWER") < p2.index("FLIGHT PHYSICS") < p2.index("Observation:")), ("one Observation marker", p1.count(MARK) == 1),
                    ("30 ids, parity seats", len(first_ids()) == 30 and len(set(first_ids())) == 30)):
        ok &= bool(c); print(("PASS " if c else "FAIL ") + name)
    print(" ".join(first_ids())); return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("ids"); sp.add_parser("selftest")
    t = sp.add_parser("teacher"); t.add_argument("--dry-run", action="store_true"); t.add_argument("--live", action="store_true"); t.add_argument("--yes-api", action="store_true"); t.add_argument("--out", default=None)
    t.add_argument("--max-usd", type=float, default=0.60); t.add_argument("--concurrency", type=int, default=8)
    l = sp.add_parser("local"); l.add_argument("--runs", nargs="+", default=["T2:final", "BASE:0", "T4_selfplay_f1:50"]); l.add_argument("--go", action="store_true"); l.add_argument("--dry-run", action="store_true"); l.add_argument("--out", default=None); l.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "ids": print("\n".join(first_ids()))
    elif a.cmd == "selftest": sys.exit(selftest(a))
    elif a.cmd == "teacher":
        if a.dry_run: sys.exit(teacher_dry(a))
        if not (a.live and a.yes_api): raise SystemExit("REFUSED: a live run spends API money: needs --live --yes-api (the author's own go)")
        if a.max_usd > 0.60: raise SystemExit("--max-usd above the 0.60 cap")
        T.get_key(); teacher_run(T.BASE_URL, a.out or OUT_TEACHER, a.max_usd, a.concurrency)
    else:
        if a.dry_run: sys.exit(local_dry(a))
        if not a.go: print("PLAN (add --go on gpuhost to run): for", a.runs, "-> serve each checkpoint like tools/curve_eval.py, 30 P2 games vs", BOT, "-> raw/game_score/curve-p2-<run>-<step>-vs-bot30"); sys.exit(0)
        local_live(a)
