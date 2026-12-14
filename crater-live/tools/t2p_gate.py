#!/usr/bin/env python3
"""T2p VALIDITY GATE (NEW file; nothing existing is edited). Mirrors the T2 gate (rented_eval.sh `games` + `gate` stages: crater15/base_selfplay_eval.py, the model plays BOTH seats of 40 maps
(T1..T8 x 5, manifest ids e01..e05), one vLLM server, an invalid move ends the match, one call per move, sampling 0.6 / 0.95 / 4096 tokens, base wrapper prompt + "\\n\\nReply:\\n")
with the T2p differences: every prompt is rendered by crater_p2.lockprompt (lock v3, PROMPT_LOCK.txt, guard on every prompt), BAZOOKA-ONLY lineage_mode (crater_p2.parse_tolerant.lineage_mode:
bazooka-only engine/parser/bot + weapon-word tolerance), round cap 15. Verdict = valid reply share >= 0.80 (calls with a valid move / all calls). cut share + mean tokens + invalid-end share are
REPORTED, not gated. Writes <out>/gate_verdict.json (+ the base_selfplay_eval tree: games/*/calls.jsonl with every raw reply, report.json). Exit 0 PASS, 1 FAIL, 3 incomplete.
  run     --url http://127.0.0.1:8000 --model crater-model --out DIR [--n 40] [--threshold 0.80] [--concurrency 16] [--lock F]
  dry-run [--out DIR]      FAKE local completions server, no model/network/GPU: asserts PASS on a 97%-valid fake, FAIL on an all-garbage fake, lock head in every prompt, cap 15 text, no grenade text
  selftest                 imports + lock guard + 40 ids only"""
import argparse, http.server, json, os, re, shutil, sys, tempfile, threading, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, CRATER); sys.path.insert(0, os.path.join(HERE, "game_score"))
from crater_p2 import lockprompt as L, lockguard as G, lock_adapters as AD, parse_tolerant as PT
CAP, THRESH, N_GAMES = 15, 0.80, 40
MANIFEST = os.path.join(CRATER, "results", "crater15_eval", "manifest.json")

def ids40(n=N_GAMES):
    import rented_eval_helper as H
    return H.make_ids(MANIFEST, n, 1)

def run_gate(url, model, out, n, threshold, concurrency, lock, seed=0):
    from crater15 import base_selfplay_eval as BS
    G.check_lock_file(lock); ids = ",".join(ids40(n)); os.makedirs(out, exist_ok=True)
    a = argparse.Namespace(url=url, model=model, tag="T2pg", out=out, api_key=None, temperature=BS.TEMP, top_p=BS.TOP_P, max_tokens=BS.MAX_TOKENS, rounds=CAP, concurrency=concurrency, seed=seed, limit=0, ids=ids, no_rubrics=True)
    with PT.lineage_mode(), AD.locked(lock, check=True, p2=False, p15=True):
        try: BS.cmd_run(a)
        except SystemExit as e:
            if e.code not in (0, None): raise
    rp = os.path.join(out, "report.json"); rep = json.load(open(rp)) if os.path.exists(rp) else None
    if not rep or rep.get("games_finished", 0) < rep.get("games_expected", 1): v = dict(verdict="INCOMPLETE", reason="games not all finished: rerun the same command (resumes)", exit=3)
    else:
        q = rep["valid_share"]; v = dict(verdict="PASS" if q >= threshold else "FAIL", exit=0 if q >= threshold else 1, valid_share=q, threshold=threshold, cut_share=rep.get("cut_share"), mean_tokens_out=rep.get("mean_tokens_out"),
                                         invalid_end_share=rep.get("invalid_end_share"), end_kinds=rep.get("end_kinds"), calls=rep.get("calls"), games=rep.get("games_finished"), mean_rounds=rep.get("mean_rounds"))
    v.update(round_cap=CAP, mode="bazooka_only+weapon_word_tolerance", **L.lock_info(lock), ids=ids.split(","))
    json.dump(v, open(os.path.join(out, "gate_verdict.json"), "w"), indent=1); print(json.dumps({k: x for k, x in v.items() if k != "ids"}, indent=1)); return v

# ---- fake completions server (dry run only) -----------------------------------------------------------------------------------------
class FakeCompletions(http.server.BaseHTTPRequestHandler):
    sent = []; garbage = 0.03; lock = threading.Lock()
    def log_message(self, *a): pass
    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        import game_score_p2 as P2
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); text = body["prompt"]
        with FakeCompletions.lock: FakeCompletions.sent.append(text)
        bad = int(hashlib.md5(text.encode()).hexdigest()[:4], 16) % 1000 < FakeCompletions.garbage * 1000
        js = {"choices": [{"text": P2.fake_reply(text, bad), "finish_reason": "stop"}], "usage": {"prompt_tokens": 3100, "completion_tokens": 250}}
        d = json.dumps(js).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

def serve_fake():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeCompletions); threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv, f"http://127.0.0.1:{srv.server_address[1]}"

def dry(a):
    lock = a.lock; head = L.load_head(lock); ok = True; tmp = a.out or tempfile.mkdtemp(prefix="t2p-gate-dry-")
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    srv, url = serve_fake(); FakeCompletions.sent.clear(); FakeCompletions.garbage = 0.03
    d1 = os.path.join(tmp, "good"); shutil.rmtree(d1, ignore_errors=True); v = run_gate(url, "fake", d1, N_GAMES, THRESH, 8, lock)
    S = list(FakeCompletions.sent); bad = 0
    for t in S:
        try: G.check_prompt(t[:-len("\n\nReply:\n")] if t.endswith("\n\nReply:\n") else t, lock)
        except SystemExit: bad += 1
    check("40 games finished, verdict PASS on a ~97%-valid fake", v["verdict"] == "PASS" and v["games"] == N_GAMES, f"valid {v.get('valid_share')} calls {v.get('calls')}")
    check("EVERY sent prompt starts with the lock head, passes lockguard, ends with the Reply wrapper", len(S) > 0 and bad == 0 and all(t.startswith(head) and t.endswith("\n\nReply:\n") for t in S), f"{len(S)} requests, bad {bad}")
    check("cap 15 text, no grenade/ammo/fuse/'of 25' in any prompt", all(re.search(r"ROUND \d+ of 15\.", t) and not re.search(r"(?i)grenade|\bammo\b|\bfuse\b|of 25|25 rounds", t) for t in S))
    check("no game past round 15", v["mean_rounds"] is not None and v["mean_rounds"] <= CAP)
    check("gate_verdict.json carries lock sha256 + 40 ids", os.path.exists(os.path.join(d1, "gate_verdict.json")) and v["prompt_lock_sha256"] == L.sha256_file(lock) and len(v["ids"]) == 40)
    check("engine state restored (bazooka-only context exited)", __import__("crater15.par_sim", fromlist=["x"]).ALLOWED == ("bazooka", "grenade"))
    FakeCompletions.garbage = 1.0; d2 = os.path.join(tmp, "garbage"); shutil.rmtree(d2, ignore_errors=True); v2 = run_gate(url, "fake", d2, N_GAMES, THRESH, 8, lock)
    check("verdict FAIL (exit 1) on an all-garbage fake", v2["verdict"] == "FAIL" and v2["exit"] == 1, f"valid {v2.get('valid_share')}")
    srv.shutdown(); print("DRY-RUN T2P GATE", "GREEN" if ok else "RED", "dirs:", d1, d2); return 0 if ok else 1

def selftest(a):
    G.check_lock_file(a.lock); i = ids40(); ok = len(i) == 40 and len(set(i)) == 40
    print(("PASS" if ok else "FAIL"), "lock guard + 40 manifest ids", i[:3], "...", L.lock_info(a.lock)["prompt_lock_sha256"]); return 0 if ok else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--url", required=True); r.add_argument("--model", default="crater-model"); r.add_argument("--out", required=True); r.add_argument("--n", type=int, default=N_GAMES); r.add_argument("--threshold", type=float, default=THRESH)
    r.add_argument("--concurrency", type=int, default=16); r.add_argument("--lock", default=L.DEFAULT_LOCK)
    d = sp.add_parser("dry-run"); d.add_argument("--out", default=None); d.add_argument("--lock", default=L.DEFAULT_LOCK); s = sp.add_parser("selftest"); s.add_argument("--lock", default=L.DEFAULT_LOCK); a = ap.parse_args()
    if a.cmd == "run": sys.exit(run_gate(a.url, a.model, a.out, a.n, a.threshold, a.concurrency, a.lock)["exit"])
    sys.exit(dry(a) if a.cmd == "dry-run" else selftest(a))
