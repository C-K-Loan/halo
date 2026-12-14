#!/usr/bin/env python3
"""eval_fresh.py: the ONE eval_command of the Crater submission (White Circle Halo Competition).
Scores a model (side A) against bot:naive:12 on FRESH maps drawn from the Crater map generator for the given seed, one game per map, seats by parity,
one of two RULESETS (--ruleset, default from the model's lineage):
  lock3 (T2p_b, T5, base default): prompt lock v3 (crater_p2/PROMPT_LOCK.txt, base wrapper "...\\n\\nReply:\\n"), bazooka only, round cap 15, tolerant weapon-word parser.
  p1    (T2, A1, A2, T4, T4c): the original P1 prompt (crater15/templates/P1.txt) and P1 engine rules: grenade allowed, round cap 25, strict parser.
The map draw depends only on the seed (identical on both rulesets); run the base model on the same ruleset as the model it is compared with. Sampling 0.6 / top-p 0.95 / 4096 tokens, an invalid move ends the match.
Score = (wins + 0.5 draws) / games. Prints one line  EVAL_RESULT {json}  and writes eval_result.json next to the shot log.

  python3 tools/eval_fresh.py --model base --seed 1
  python3 tools/eval_fresh.py --model CKL/agent-armageddon-t5-ckpts@ckpt/step-0100 --seed 1        (HF repo[@subfolder[@revision]])
  python3 tools/eval_fresh.py --model /path/to/hf_checkpoint_dir --seed 1
  python3 tools/eval_fresh.py --model any --seed 1 --url http://127.0.0.1:8010            (server already running: completions endpoint, served name crater-model)
  python3 tools/eval_fresh.py --fake --seed 1                                              (CPU self-test with a fake server, no model)

FRESH MAPS. seed = 60,000,000 + 100,000*n + k (n = map type 1..8), a range no training, self-play, teacher or fixed-eval map ever used (train 50M, self-play 70M, eval 90M). For the eval seed S the draw
starts at k0 = (S mod 490) * 200 and takes the first PER_TYPE (default 12) start-valid maps per type (crater15.dataset_maps start-validity rule), skipping any whose terrain hash occurs in the teacher
or the fixed-eval manifests: 8 types x 12 = 96 games. Different seeds give different maps (S mod 490) and different sampling seeds.
TIME. The non-model work (map draw, scoring) is seconds; serving + 96 games takes about 6-8 min on one RTX 3090 (vLLM, 32 concurrent games)."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, CRATER)
BASE_REPO, BASE_REV = "mistralai/Ministral-3-3B-Base-2512", "6f9c4b12a95b139af68670a6713616b757923735"
FRESH_BASE, PER_TYPE_DEFAULT, BOT, SERVED = 60_000_000, 12, "bot:naive:12", "crater-model"


P1_LINEAGE = re.compile(r"(?:crater|agent-armageddon)-(t2-sft|a1-condensed|a2-moveonly|t4-selfplay|t4-partial|t4c)", re.I)
def ruleset_for(model, ruleset):
    if ruleset != "auto": return ruleset
    return "p1" if P1_LINEAGE.search(model) else "lock3"      # t2p / t5 / base / unknown -> lock3


def log(*a): print(time.strftime("[%F %T]"), *a, flush=True)


def patch_generator():
    """crater15.dataset_maps.kind_of_seed knows the train (50M) and eval (90M) bases; teach it the fresh base (the forced kind comes from the seed)."""
    from crater15 import dataset_maps as D
    orig = D.kind_of_seed
    def kind_of_seed(seed):
        n, k = divmod(seed - FRESH_BASE, D.BLOCK)
        if 1 <= n <= D.N_KINDS and 0 <= k < D.BLOCK: return f"T{n}", D.KIND_IDS[f"T{n}"]
        return orig(seed)
    D.kind_of_seed = kind_of_seed
    return D


def banned_hashes():
    h = set()
    for rel in ("results/crater15_dataset/manifest.json", "results/crater15_eval/manifest.json"):
        p = os.path.join(CRATER, rel)
        if os.path.exists(p):
            m = json.load(open(p)); h |= {g["terrain_hash"] for g in m.get("games", []) if g.get("terrain_hash")}
    return h


def draw_maps(seed, per_type):
    D = patch_generator(); k0 = (int(seed) % 490) * 200; ban = banned_hashes(); games, seen, stats = [], set(), {"rejected_invalid": 0, "rejected_duplicate_terrain": 0}
    for n in range(1, D.N_KINDS + 1):
        got = 0
        for k in range(k0, k0 + 200):
            ms = D.seed_for(n, k, base=FRESH_BASE); s, bad = D.describe(ms)
            if bad: stats["rejected_invalid"] += 1; continue
            th = D.terrain_hash(s)
            if th in ban or th in seen: stats["rejected_duplicate_terrain"] += 1; continue
            seen.add(th); g = D.game_record(ms, got + 1, s); g.update(id=f"T{n}-f{k0}-{got + 1:02d}", split="eval"); games.append(g); got += 1
            if got == per_type: break
        if got < per_type: raise SystemExit(f"could not draw {per_type} valid maps for type T{n} from k {k0}..{k0 + 199}")
    return {"schema": 1, "dataset": f"crater-fresh-eval seed {seed}", "layout": f"seed = {FRESH_BASE} + 100000*n + k, n = type 1..8, k from {k0}", "games": games, "draw_stats": stats}


def resolve_weights(model, workdir):
    """-> dir with the checkpoint (HF format). 'base' = the pinned base model; REPO[@sub[@rev]] = snapshot_download; else a local dir."""
    if model == "base" or model.startswith("mistralai/"):
        d = os.environ.get("CRATER_BASE_WEIGHTS")
        if d and os.path.isdir(d): return d
        from huggingface_hub import snapshot_download
        return snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=os.path.join(workdir, "base"))
    if os.path.isdir(model): return model
    parts = model.split("@"); repo, sub, rev = parts[0], (parts[1] if len(parts) > 1 else ""), (parts[2] if len(parts) > 2 else None)
    from huggingface_hub import snapshot_download
    dest = os.path.join(workdir, re.sub(r"\W+", "_", repo))
    snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=[sub + "/*"] if sub else None)
    return os.path.join(dest, sub) if sub else dest


def sh(cmd, **kw):
    log("+", " ".join(map(str, cmd))[:300]); return subprocess.run(cmd, **kw).returncode


def extra_metrics(out):
    G = [json.loads(l) for l in open(os.path.join(out, "games.jsonl")) if l.strip()]; m = {"own_invalid_games": sum(1 for g in G if g.get("end_kind") == "invalid" and g.get("a_invalid")), "hit_rate": None}
    sp = os.path.join(out, "shots.jsonl")
    if os.path.exists(sp):
        A = [r for r in (json.loads(l) for l in open(sp) if l.strip()) if r.get("shooter") == "a" and "error" not in r]
        if A: m["hit_rate"] = round(sum(r["dmg_enemy"] > 0 for r in A) / len(A), 4)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="base"); ap.add_argument("--ruleset", choices=["auto", "p1", "lock3"], default="auto"); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--per-type", type=int, default=PER_TYPE_DEFAULT)
    ap.add_argument("--out", default=None); ap.add_argument("--concurrency", type=int, default=32); ap.add_argument("--url", default=None); ap.add_argument("--fake", action="store_true")
    ap.add_argument("--workdir", default=os.environ.get("CRATER_EVAL_WORK", os.path.expanduser("~/crater-eval/fresh")))
    ap.add_argument("--base-weights", default=os.environ.get("CRATER_BASE_WEIGHTS", ""), help="dir of the base model (tokenizer files are copied from it into the checkpoint)")
    ap.add_argument("--manifest-only", action="store_true"); a = ap.parse_args()
    rs = ruleset_for(a.model, a.ruleset); tag = re.sub(r"\W+", "_", a.model)[:60] + f"-{rs}-s{a.seed}"; out = a.out or os.path.join(a.workdir, "runs", tag); os.makedirs(out, exist_ok=True); t0 = time.time()
    man = draw_maps(a.seed, a.per_type); mp = os.path.join(out, "fresh_manifest.json"); json.dump(man, open(mp, "w"))
    log(f"drew {len(man['games'])} fresh maps (seed {a.seed}); manifest sha256 {hashlib.sha256(open(mp, 'rb').read()).hexdigest()[:16]}; {man['draw_stats']}")
    if a.manifest_only: return 0
    import game_score_locked as GL, game_score_p2 as P2, t2p_gate as TG
    from crater_p2 import lockprompt as L, lockguard as G
    GS = P2.GS; GS.MANIFEST = mp; lock = L.DEFAULT_LOCK
    if rs == "lock3": G.check_lock_file(lock)
    srv = None; root = os.path.join(a.workdir, "state_" + tag); env = None; serve_cmd = None; stop_cmd = None
    if a.fake: srv, url = TG.serve_fake(); TG.FakeCompletions.garbage = 0.03; TG.FakeCompletions.sent.clear(); model_name = "fake"
    elif a.url: url, model_name = a.url, SERVED
    else:
        w = resolve_weights(a.model, a.workdir); base_tok = a.base_weights or (w if a.model == "base" else resolve_weights("base", a.workdir)); port = os.environ.get("PORT", "8010")
        env = dict(os.environ, CRATER_DIR=CRATER, EVAL_OUT=os.path.join(root, "raw"), CRATER_EVAL_ROOT=root, KILL_SERVER_ON_EXIT="0", FRESH_ON_GATE_FAIL="1", PORT=port)
        for k, v in (("VENV_SRV", os.environ.get("VENV_SRV")), ("VENV_CLI", os.environ.get("VENV_CLI")), ("HF_HOME", os.environ.get("HF_HOME"))):
            if v: env[k] = v
        pre = ["bash", os.path.join(CRATER, "tools/rented_eval.sh"), "--no-setup", "--root", root, "--base-weights", base_tok, "--weights", w, "--tag", "fresh-" + tag, "--force", "--port", port, "--served-name", SERVED]
        serve_cmd, stop_cmd = pre + ["check_format", "serve"], pre + ["stop-server"]; url, model_name = f"http://127.0.0.1:{port}", SERVED
        if sh(serve_cmd, env=env) != 0: log("serve failed"); return 2
    try:
        spec = f"model:{url}@{model_name},wrapper=base"; n = len(man["games"])
        if rs == "lock3": GL.run_locked(spec, out, a.concurrency, lock, n=n)
        else:     # P1 ruleset: the original harness, P1 template, grenade allowed, cap 25 (GS defaults)
            args = GS.parser().parse_args(["run", "--a", spec, "--b", BOT, "--seats", "parity", "--per-type", "30", "--max-maps", str(n), "--concurrency", str(a.concurrency), "--shot-log", "--reply-log", "--out", out, "--manifest", mp, "--rounds", "25"])
            try: args.fn(args)
            except SystemExit as e: print("exit", e.code)
        rows = GS.load_rows(out)
    finally:
        if stop_cmd: sh(stop_cmd, env=env)
        if srv: srv.shutdown()
    if len(rows) < n: log(f"INCOMPLETE {len(rows)}/{n} games"); return 3
    S = json.load(open(os.path.join(out, "summary.json"))); o = S["overall"]
    res = {"model": a.model, "ruleset": rs, "rounds_cap": 15 if rs == "lock3" else 25, "seed": a.seed, "opponent": BOT, "games": o["n"], "win": o["win"], "draw": o["draw"], "loss": o["loss"], "score": o["score"],
           "wilson95": o.get("wilson95"), "map_bootstrap95": (S.get("map_bootstrap") or {}).get("ci95"), "mean_rounds": S.get("mean_rounds"), "invalid_reply_share": S.get("a_invalid_reply_share"),
           "fresh_maps": {"base": FRESH_BASE, "per_type": a.per_type, "manifest_sha256": hashlib.sha256(open(mp, "rb").read()).hexdigest()}, "prompt_lock_sha256": L.sha256_file(lock) if rs == "lock3" else None, **extra_metrics(out),
           "base_model": f"{BASE_REPO}@{BASE_REV}", "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(res, open(os.path.join(out, "eval_result.json"), "w"), indent=1); print("EVAL_RESULT " + json.dumps(res)); return 0


if __name__ == "__main__": sys.exit(main())
