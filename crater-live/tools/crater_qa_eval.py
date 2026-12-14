#!/usr/bin/env python3
"""crater_qa_eval.py: game-knowledge QA of a student model on the Crater question stage (crater_q, held-out maps), graded BY CODE (crater_q.grader.grade: parsed box, engine re-run for the goal families).
Fixed sample: SAMPLE (default 200) items drawn with random.Random(SEED) from the held-out set results/crater_q_dataset_v2/heldout.jsonl (300 items, 40 maps never trained on) after dropping every grenade
question (params.weapon == grenade: 66 items, 234 left). Same items for every model; ids in results/crater_qa_ids_200.txt (written on first run). Two conditions:
  plain    the question as posed
  physics  the lock v3 physics block (FLIGHT PHYSICS + RELEVANT FORMULAS + WORLD CONSTANTS of crater_p2/PROMPT_LOCK.txt, verbatim) in front of the question
Prompt = text + "\\n\\nReply:\\n" on /v1/completions (the base wrapper used for all student evaluations), temperature 0.2, max 2000 tokens, cut-off share reported (a cut reply is wrong).
  python3 tools/crater_qa_eval.py --model base|REPO@folder|DIR --label NAME [--conditions plain,physics] [--url URL] [--fake]
Writes results/crater_qa/<label>__<condition>.json (+ .rows.jsonl)."""
import argparse, json, os, random, re, sys, threading, time, urllib.request, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, CRATER)
DATA = os.path.join(CRATER, "results/crater_q_dataset_v2/heldout.jsonl"); IDS = os.path.join(CRATER, "results/crater_qa_ids_200.txt"); OUT = os.path.join(CRATER, "results/crater_qa")
SEED = 20261214; SERVED = "crater-model"; LOCK = os.path.join(CRATER, "crater_p2/PROMPT_LOCK.txt")

def physics_block():
    t = open(LOCK).read(); a = t.index("FLIGHT PHYSICS"); b = t.index("\nObservation:"); return t[a:b].rstrip("\n")

def load_items(sample=200):
    rows = [json.loads(l) for l in open(DATA) if l.strip()]; ok = [r for r in rows if (r.get("params") or {}).get("weapon") != "grenade"]
    rng = random.Random(SEED); pick = sorted(rng.sample(range(len(ok)), min(sample, len(ok)))); items = [ok[i] for i in pick]
    if sample == 200 and not os.path.exists(IDS): open(IDS, "w").write("\n".join(r["id"] for r in items) + "\n")
    elif sample == 200: assert open(IDS).read().split() == [r["id"] for r in items], "item ids file differs from the seeded draw"
    return items, len(rows), len(ok)

def complete(url, prompt, max_tokens, seed):
    body = json.dumps({"model": SERVED, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.2, "top_p": 0.95, "seed": seed}).encode()
    for k in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=600)); c = r["choices"][0]
            return c["text"], c.get("finish_reason"), r.get("usage", {}).get("completion_tokens", 0)
        except Exception as e: err = e; time.sleep(2)
    return "", "error", 0

def run_condition(url, items, cond, label, max_tokens, conc, seed=None):   # seed None = original behaviour (per-item seed from the id, file <label>__<cond>); seed S = extra sampling run, per-item seed + 100003*S, file <label>__<cond>__s<S>
    from crater_q.grader import grade
    blk = physics_block() + "\n\n" if cond == "physics" else ""
    def one(r):
        text, fin, tok = complete(url, blk + r["prompt"] + "\n\nReply:\n", max_tokens, (int(r["id"].split("-")[-1]) if r["id"].split("-")[-1].isdigit() else 0) + (100003 * seed if seed else 0))
        g = grade(r, text, "length" if fin == "length" else None); return {"id": r["id"], "family": r["family"], "reward": g["reward"], "reason": g.get("reason"), "finish": fin, "tokens": tok, "reply": text}
    with cf.ThreadPoolExecutor(conc) as ex: res = list(ex.map(one, items))
    n = len(res); fam = {}
    for x in res: f = fam.setdefault(x["family"], [0, 0]); f[0] += x["reward"] > 0; f[1] += 1
    out = {"label": label, "condition": cond, "n": n, "correct": sum(x["reward"] > 0 for x in res), "accuracy": round(sum(x["reward"] > 0 for x in res) / n, 4), "cut_off_share": round(sum(x["finish"] == "length" for x in res) / n, 4),
           "median_tokens": sorted(x["tokens"] for x in res)[n // 2], "per_family": {k: f"{v[0]}/{v[1]}" for k, v in sorted(fam.items())}, "max_tokens": max_tokens, "sample_seed": SEED, "ids_file": "results/crater_qa_ids_200.txt", "temperature": 0.2, **({"sampling_seed": seed} if seed else {})}
    sfx = f"__s{seed}" if seed else ""
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, f"{label}__{cond}{sfx}.json"), "w"), indent=1)
    open(os.path.join(OUT, f"{label}__{cond}{sfx}.rows.jsonl"), "w").write("".join(json.dumps(x) + "\n" for x in res)); print("QA_RESULT " + json.dumps(out)); return out

def fake_server():
    import http.server
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); H.sent.append(body["prompt"]); out = json.dumps({"choices": [{"text": "I think \\boxed{x=50}", "finish_reason": "stop"}], "usage": {"completion_tokens": 7}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
    H.sent = []; srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv, f"http://127.0.0.1:{srv.server_address[1]}", H

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--model", default="base"); ap.add_argument("--label", required=True); ap.add_argument("--conditions", default="plain,physics")
    ap.add_argument("--seeds", default="", help="comma list of extra sampling seeds (e.g. 1,2,3,4): runs each, skips existing <label>__<cond>__s<S>.json; empty = original single run")
    ap.add_argument("--url"); ap.add_argument("--fake", action="store_true"); ap.add_argument("--sample", type=int, default=200); ap.add_argument("--max-tokens", type=int, default=2000); ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--workdir", default=os.environ.get("CRATER_EVAL_WORK", os.path.expanduser("~/crater-eval/fresh"))); ap.add_argument("--base-weights", default=os.environ.get("CRATER_BASE_WEIGHTS", "")); a = ap.parse_args()
    items, total, nong = load_items(a.sample); print(f"held-out {total} items, non-grenade {nong}, sample {len(items)}")
    srv = None; stop = None; env = None
    if a.fake:
        global OUT; OUT = os.path.join(os.environ.get("TMPDIR", "/tmp"), "crater_qa_fake"); srv, url, H = fake_server()
    elif a.url: url = a.url
    else:
        import eval_fresh as EF, subprocess
        w = EF.resolve_weights(a.model, a.workdir); base_tok = a.base_weights or (w if a.model == "base" else EF.resolve_weights("base", a.workdir)); port = os.environ.get("PORT", "8010"); root = os.path.join(a.workdir, "state_qa_" + a.label)
        env = dict(os.environ, CRATER_DIR=CRATER, EVAL_OUT=os.path.join(root, "raw"), CRATER_EVAL_ROOT=root, KILL_SERVER_ON_EXIT="0", FRESH_ON_GATE_FAIL="1", PORT=port)
        pre = ["bash", os.path.join(CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", root, "--base-weights", base_tok, "--weights", w, "--tag", "qa-" + a.label, "--force", "--port", port, "--served-name", SERVED]
        stop = pre + ["stop-server"]; url = f"http://127.0.0.1:{port}"
        if subprocess.run(pre + ["check_format", "serve"], env=env).returncode != 0: print("serve failed"); return 2
    try:
        for c in a.conditions.split(","):
            if not a.seeds: run_condition(url, items, c, a.label, a.max_tokens, a.concurrency); continue
            for sd in [int(x) for x in a.seeds.split(",")]:
                if os.path.exists(os.path.join(OUT, f"{a.label}__{c}__s{sd}.json")): print("have", a.label, c, sd); continue
                run_condition(url, items, c, a.label, a.max_tokens, a.concurrency, sd)
    finally:
        if stop: import subprocess; subprocess.run(stop, env=env)
        if srv: srv.shutdown()
    if a.fake:
        assert all(p.endswith("\n\nReply:\n") for p in H.sent); ph = [p for p in H.sent if p.startswith("FLIGHT PHYSICS")]; print("fake: prompts", len(H.sent), "with physics block in front", len(ph))
        assert len(ph) == len(items) * ("physics" in a.conditions) and "WORLD CONSTANTS" in ph[0] and "Observation:" not in ph[0]
    return 0

if __name__ == "__main__": sys.exit(main())
