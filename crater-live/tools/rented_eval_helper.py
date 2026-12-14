#!/usr/bin/env python3
"""Python helper of rented_eval.sh (stdlib only; no torch, no network, no GPU). Subcommands:
  unpack      --tar T --dest DIR            create the crater/ layout from a code tarball (strips one leading 'crater/' dir if present)
  mkcodetar   --src DIR --out T             (on the dev host) tar of what the evaluation needs (code + items, NO GPQA archive/caches/weights)
  check-format --weights DIR [--base DIR] [--copy-tokenizer]   detect mistral vs HF format, print JSON incl. the vllm flags
  ids         --manifest M --n N [--stage 1|2]  evaluation-map ids T1..T8 x (N/8) maps; stage 1 = e01.., stage 2 = e06..; seed guard (split == eval)
  smoke       --url U --model NAME          one short completion, must return text (2 min timeout)
  gate        --report R [--report2 R2] [--two-stage] [--out DIR]   validity gate; exit 0 pass, 1 fail, 10 borderline, 3 incomplete
  pack        --root R --tag TAG [...]      tar.gz of the results + REPORT.md for copy-off; optional weights deletion
"""
import argparse, glob, json, os, shutil, sys, tarfile, time, urllib.request

MISTRAL_FILES = ("params.json", "tekken.json", "consolidated.safetensors")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tekken.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja", "tokenizer.model")
FLAGS_MISTRAL = ["--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral"]
FLAGS_HF = ["--tokenizer-mode", "auto", "--config-format", "auto", "--load-format", "auto"]
FLAGS_HF_TEKKEN = ["--tokenizer-mode", "mistral", "--config-format", "auto", "--load-format", "auto"]
GATE = {"q_pass": 0.90, "cut_max": 0.03, "len_lo": 400.0, "len_hi": 2500.0, "stage1_pass": 0.92, "stage1_fail": 0.87}


# ---------------------------------------------------------------- unpack / mkcodetar
def unpack(tar, dest):
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tar) as tf:
        names = tf.getnames()
        strip = bool(names) and all(n == "crater" or n.startswith("crater/") for n in names)
        for m in tf.getmembers():
            n = m.name[len("crater/"):] if strip and m.name.startswith("crater/") else m.name
            if strip and m.name == "crater": continue
            if n.startswith("/") or ".." in n.split("/"): raise SystemExit(f"unsafe member {m.name}")
            m.name = n; tf.extract(m, dest)
    need = ["crater15/base_selfplay_eval.py", "probe/transfer_final/run_base_eval.py", "results/crater15_eval/manifest.json"]
    missing = [p for p in need if not os.path.exists(os.path.join(dest, p))]
    return {"dest": dest, "stripped_top_dir": strip, "members": len(names), "missing": missing}


def mkcodetar(src, out):
    items = ["crater", "crater15", "probe/graders.py", "probe/transfer_v3/mathcheck.py", "probe/transfer_v3/scorer.py", "probe/transfer_final", "results/crater15_eval", "tools/game_score"]
    skip = ("__pycache__", "archive_private", "cache", "legacy_matches", ".git")
    def keep(rel):
        parts = rel.split("/")
        if any(p in skip for p in parts) or ".bak" in parts[-1]: return False
        if rel.startswith("probe/transfer_final/results") or rel.startswith("probe/transfer_v3/results"): return False
        if "gpqa" in rel.lower(): return False
        return True
    n = 0
    with tarfile.open(out, "w:gz") as tf:
        for it in items:
            p = os.path.join(src, it)
            if os.path.isfile(p):
                if keep(it): tf.add(p, arcname=f"crater/{it}"); n += 1
            elif os.path.isdir(p):
                for dp, dns, fns in os.walk(p):
                    dns[:] = [d for d in dns if d not in skip]
                    for fn in fns:
                        full = os.path.join(dp, fn); rel = os.path.relpath(full, src)
                        if keep(rel) and not os.path.islink(full): tf.add(full, arcname=f"crater/{rel}"); n += 1
    return {"out": out, "files": n, "bytes": os.path.getsize(out)}


# ---------------------------------------------------------------- check_format
def check_format(weights, base=None, copy_tokenizer=False):
    r = {"weights": weights, "format": "unknown", "flags": [], "notes": [], "copied": []}
    if not os.path.isdir(weights): r["notes"].append("weights dir missing"); return r
    have = {f for f in os.listdir(weights)}
    st = [f for f in have if f.endswith(".safetensors")]
    hf_w = any(f == "model.safetensors" or f.startswith("model-") for f in st)
    has_tok = bool({"tokenizer.json", "tokenizer_config.json"} & have)
    has_cfg = "config.json" in have
    if all(f in have for f in MISTRAL_FILES):
        r["format"] = "mistral"; r["flags"] = FLAGS_MISTRAL
        if hf_w: r["notes"].append("both mistral files and HF shards present: using the mistral loader (as the base eval)")
        return r
    r["missing_mistral"] = [f for f in MISTRAL_FILES if f not in have]
    if hf_w and has_cfg:
        if copy_tokenizer and base and not (has_tok or "tekken.json" in have):
            for f in TOKENIZER_FILES:
                s = os.path.join(base, f)
                if os.path.isfile(s) and f not in have:
                    shutil.copy2(s, os.path.join(weights, f)); r["copied"].append(f)
            have = set(os.listdir(weights)); has_tok = bool({"tokenizer.json", "tokenizer_config.json"} & have)
        if has_tok:
            r["format"] = "hf"; r["flags"] = FLAGS_HF
        elif "tekken.json" in have:
            r["format"] = "hf_tekken"; r["flags"] = FLAGS_HF_TEKKEN
            r["notes"].append("HF shards + tekken.json only: tokenizer-mode mistral, config/load auto; the smoke generation decides")
        else:
            r["format"] = "hf_no_tokenizer"; r["flags"] = FLAGS_HF
            r["notes"].append("no tokenizer files: rerun with --base DIR --copy-tokenizer (or fetch-tokenizer stage); serve refuses")
        r["notes"].append("trainer-saved weights: a vision-tower or key-prefix mismatch shows up as a load error in vllm.log; the smoke generation is the proof")
    elif st and not has_cfg:
        r["format"] = "hf_no_config"; r["notes"].append("safetensors without config.json: cannot be served; copy config.json (and tokenizer files) from the base")
    return r


# ---------------------------------------------------------------- ids + seed guard
def make_ids(manifest, n, stage=1):
    games = json.load(open(manifest))["games"]; by = {g["id"]: g for g in games}
    if n % 8: raise SystemExit("--light N must be a multiple of 8 (T1..T8 x N/8 maps)")
    per = n // 8; lo = 1 if stage == 1 else 6
    if per > 5: raise SystemExit("light covers 5 maps per type per stage (N<=40)")
    ids = [f"T{t}-e{m:02d}" for t in range(1, 9) for m in range(lo, lo + per)]
    bad = [i for i in ids if i not in by]
    if bad: raise SystemExit(f"seed guard: ids not in the evaluation manifest: {bad[:5]}")
    notev = [i for i in ids if by[i].get("split") != "eval"]
    if notev: raise SystemExit(f"seed guard: ids not in the eval split: {notev[:5]}")
    return ids


# ---------------------------------------------------------------- smoke
def smoke(url, model, timeout=120):
    body = json.dumps({"model": model, "prompt": "Hello world.\n\nReply:\n", "max_tokens": 32, "temperature": 0}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=timeout))
        c = d["choices"][0]; ok = bool(c.get("text", "").strip())
        return {"ok": ok, "text": c.get("text", "")[:200], "finish_reason": c.get("finish_reason"), "prompt_tokens": d.get("usage", {}).get("prompt_tokens"), "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- gate
def _counts(rep):
    calls = rep.get("calls"); 
    if not calls: return None
    return {"games": rep.get("games_finished", 0), "expected": rep.get("games_expected", 0), "calls": calls, "valid": rep["valid_share"] * calls,
            "cut": rep["cut_share"] * calls, "tokens": rep["mean_tokens_out"] * calls}


def gate_verdict(rep1, rep2=None, two_stage=False):
    c1 = _counts(rep1)
    if c1 is None: return {"verdict": "FAIL", "reason": "report has no calls", "exit": 1}
    if c1["games"] < c1["expected"]: return {"verdict": "INCOMPLETE", "reason": f"{c1['games']}/{c1['expected']} games finished: resume the games stage", "exit": 3}
    def metrics(c): return {"q": c["valid"] / c["calls"], "cut": c["cut"] / c["calls"], "mean_tokens": c["tokens"] / c["calls"], "calls": c["calls"], "games": c["games"]}
    def checks(m, qmin):
        fails = []
        if m["q"] < qmin: fails.append(f"valid share {m['q']:.4f} < {qmin}")
        if m["cut"] > GATE["cut_max"]: fails.append(f"cut share {m['cut']:.4f} > {GATE['cut_max']}")
        if not GATE["len_lo"] <= m["mean_tokens"] <= GATE["len_hi"]: fails.append(f"mean reply tokens {m['mean_tokens']:.0f} outside {GATE['len_lo']:.0f}..{GATE['len_hi']:.0f}")
        return fails
    if rep2 is not None:
        c2 = _counts(rep2)
        if c2 is None or c2["games"] < c2["expected"]: return {"verdict": "INCOMPLETE", "reason": "stage 2 report missing calls or games", "exit": 3}
        pool = {k: c1[k] + c2[k] for k in ("games", "calls", "valid", "cut", "tokens")}; m = metrics(pool); f = checks(m, GATE["q_pass"])
        return {"verdict": "FAIL" if f else "PASS", "stage": "pooled", "metrics": m, "fails": f, "exit": 1 if f else 0}
    m = metrics(c1)
    if not two_stage:
        f = checks(m, GATE["q_pass"]); return {"verdict": "FAIL" if f else "PASS", "stage": "single", "metrics": m, "fails": f, "exit": 1 if f else 0}
    if m["q"] < GATE["stage1_fail"]:
        return {"verdict": "FAIL", "stage": 1, "metrics": m, "fails": [f"valid share {m['q']:.4f} < {GATE['stage1_fail']}"], "exit": 1}
    f = checks(m, GATE["stage1_pass"])
    if not f: return {"verdict": "PASS", "stage": 1, "metrics": m, "fails": [], "exit": 0}
    return {"verdict": "BORDERLINE", "stage": 1, "metrics": m, "fails": f, "exit": 10, "next": "play 40 more games (ids e06..e10) and rerun gate with --report2"}


def cmd_gate(a):
    rep1 = json.load(open(a.report)); rep2 = json.load(open(a.report2)) if a.report2 else None
    v = gate_verdict(rep1, rep2, a.two_stage); out = a.out or os.path.dirname(os.path.abspath(a.report))
    print(json.dumps(v, indent=1))
    if v["verdict"] in ("PASS", "FAIL"):
        for f in ("GATE_PASS", "GATE_FAIL"):
            if os.path.exists(os.path.join(out, f)): os.remove(os.path.join(out, f))
        open(os.path.join(out, "GATE_" + v["verdict"]), "w").write(json.dumps(v) + "\n")
    if v["verdict"] != "INCOMPLETE": json.dump(v, open(os.path.join(out, "gate_verdict.json"), "w"), indent=1)
    return v["exit"]


# ---------------------------------------------------------------- pack
def pack(root, tag, crater, extra=(), delete_weights=None):
    runs = os.path.join(crater, "results", "crater15_eval_runs"); tr = os.path.join(crater, "results", "crater15_base_eval", "transfer")
    gs = os.path.join(crater, "results", "game_score")   # game-score runs (<tag>-vs-bot / -vs-prev / -vs-teacher)
    paths = sorted(glob.glob(os.path.join(runs, tag + "*"))) + sorted(glob.glob(os.path.join(tr, tag + "*"))) + sorted(glob.glob(os.path.join(gs, tag + "*")))
    for sub in ("state", "logs"):
        if os.path.isdir(os.path.join(root, sub)): paths.append(os.path.join(root, sub))
    for f in ("vllm.log", "format_check.json", "smoke.json", "pip_freeze.txt"):
        if os.path.exists(os.path.join(root, f)): paths.append(os.path.join(root, f))
    paths += [p for p in extra if os.path.exists(p)]
    os.makedirs(os.path.join(root, "pack"), exist_ok=True); out = os.path.join(root, "pack", f"{tag}-results.tar.gz")
    lines = [f"# Rented evaluation pack: {tag}", f"packed {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", ""]
    for p in paths:
        for g in ("GATE_PASS", "GATE_FAIL"):
            if os.path.exists(os.path.join(p, g)): lines.append(f"- {os.path.basename(p)}: {g}")
        rp = os.path.join(p, "report.json")
        if os.path.exists(rp):
            r = json.load(open(rp)); lines.append(f"- {os.path.basename(p)}: games {r.get('games_finished')}/{r.get('games_expected')}, valid {r.get('valid_share')}, cut {r.get('cut_share')}, mean tokens {r.get('mean_tokens_out')}")
    rep = os.path.join(root, "pack", f"{tag}-REPORT.md"); open(rep, "w").write("\n".join(lines) + "\n")
    with tarfile.open(out, "w:gz") as tf:
        tf.add(rep, arcname="REPORT.md")
        for p in paths: tf.add(p, arcname=os.path.join(tag, os.path.relpath(p, root) if p.startswith(root) else os.path.relpath(p, crater)))
    with tarfile.open(out) as tf: n = len(tf.getnames())      # verify readable
    res = {"pack": out, "bytes": os.path.getsize(out), "members": n, "weights_deleted": False}
    if delete_weights:
        w = os.path.realpath(delete_weights); r = os.path.realpath(root)
        if not w.startswith(r + os.sep): res["delete_refused"] = f"{w} is not under {r}"
        elif n < 2: res["delete_refused"] = "pack looks empty"
        else: shutil.rmtree(w); res["weights_deleted"] = True
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("unpack"); s.add_argument("--tar", required=True); s.add_argument("--dest", required=True)
    s = sp.add_parser("mkcodetar"); s.add_argument("--src", required=True); s.add_argument("--out", required=True)
    s = sp.add_parser("check-format"); s.add_argument("--weights", required=True); s.add_argument("--base"); s.add_argument("--copy-tokenizer", action="store_true")
    s = sp.add_parser("ids"); s.add_argument("--manifest", required=True); s.add_argument("--n", type=int, required=True); s.add_argument("--stage", type=int, default=1, choices=[1, 2])
    s = sp.add_parser("smoke"); s.add_argument("--url", required=True); s.add_argument("--model", required=True); s.add_argument("--timeout", type=int, default=120)
    s = sp.add_parser("gate"); s.add_argument("--report", required=True); s.add_argument("--report2"); s.add_argument("--two-stage", action="store_true"); s.add_argument("--out")
    s = sp.add_parser("pack"); s.add_argument("--root", required=True); s.add_argument("--tag", required=True); s.add_argument("--crater", required=True); s.add_argument("--delete-weights"); s.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "unpack": r = unpack(a.tar, a.dest); print(json.dumps(r)); return 1 if r["missing"] else 0
    if a.cmd == "mkcodetar": print(json.dumps(mkcodetar(a.src, a.out))); return 0
    if a.cmd == "check-format":
        r = check_format(a.weights, a.base, a.copy_tokenizer); print(json.dumps(r, indent=1)); return 0 if r["format"] in ("mistral", "hf", "hf_tekken") else 4
    if a.cmd == "ids": print(",".join(make_ids(a.manifest, a.n, a.stage))); return 0
    if a.cmd == "smoke": r = smoke(a.url, a.model, a.timeout); print(json.dumps(r)); return 0 if r["ok"] else 5
    if a.cmd == "gate": return cmd_gate(a)
    if a.cmd == "pack": r = pack(a.root, a.tag, a.crater, a.extra, a.delete_weights); print(json.dumps(r)); return 0


if __name__ == "__main__":
    sys.exit(main())
