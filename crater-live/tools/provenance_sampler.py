#!/usr/bin/env python3
""" provenance that T2/T4 lacked, logged from the FIRST step of a stage (additive, best effort, never touches training; runs as a background sampler started by train_stage.sh).
  provenance_sampler.py RUN [--once] [--interval 120]
  At start: RUN/provenance/halo_git_sha.txt (git sha of the Halo tree if .git exists, else the stamp baked into the image: tools/halo_git_sha.txt), pip_freeze_training.txt (python3 -m pip freeze),
            pip_freeze_vllm.txt (/opt/vllm-env/bin/python -m pip freeze, when present).
  Loop:     (a) every settled RUN/ckpt/checkpoint-N (trainer_state.json present, all files older than 60 s) -> one line in RUN/ckpt/checkpoint_sha256.jsonl {step, files{name:{sha256,bytes}}, utc} (weights files only; full state files get size only);
            (b) every RUN/ckpt/persample/upd-*.jsonl (older than 30 s) -> RUN/ckpt/tokens_seen.jsonl {update_file, rows, sums{<every numeric *token* field>}, cumulative{...}, utc}; last line per update_file wins on a resume.
  Writes only new files; the trainer's files are read-only here."""
import argparse, glob, hashlib, json, os, subprocess, sys, time

def sh(cmd, timeout=120):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e: return f"# failed: {type(e).__name__}: {e}\n"

def start_files(run, crater):
    pv = os.path.join(run, "provenance"); os.makedirs(pv, exist_ok=True)
    halo = os.environ.get("HALO_DIR") or (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(crater, "..", "halo-private"))
    sha = sh(["git", "-C", halo, "rev-parse", "HEAD"]).strip(); stamp = os.path.join(crater, "tools", "halo_git_sha.txt")
    txt = ("git HEAD: %s\n" % sha if sha and not sha.startswith("#") and len(sha) >= 40 else "git HEAD: (no .git in the image)\n") + (open(stamp).read() if os.path.exists(stamp) else "(no baked stamp)\n")
    open(os.path.join(pv, "halo_git_sha.txt"), "w").write(txt)
    open(os.path.join(pv, "pip_freeze_training.txt"), "w").write(sh([sys.executable, "-m", "pip", "freeze"]))
    if os.path.exists("/opt/vllm-env/bin/python"): open(os.path.join(pv, "pip_freeze_vllm.txt"), "w").write(sh(["/opt/vllm-env/bin/python", "-m", "pip", "freeze"]))

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

def settled(d, secs):
    fs = [os.path.join(d, n) for n in os.listdir(d) if os.path.isfile(os.path.join(d, n))]
    return bool(fs) and all(time.time() - os.path.getmtime(f) > secs for f in fs)

def step_ckpts(run, secs=60):
    out = os.path.join(run, "ckpt", "checkpoint_sha256.jsonl"); done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)["step"])
            except Exception: pass
    for d in sorted(glob.glob(os.path.join(run, "ckpt", "checkpoint-*"))):
        try: st = int(d.rsplit("-", 1)[1])
        except ValueError: continue
        if st in done or not os.path.isfile(os.path.join(d, "trainer_state.json")) or not settled(d, secs): continue
        files = {}
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if os.path.isfile(p) and n.endswith((".safetensors", ".json", ".jinja")): files[n] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
            elif os.path.isfile(p): files[n] = {"bytes": os.path.getsize(p)}
        with open(out, "a") as f: f.write(json.dumps({"step": st, "dir": os.path.basename(d), "files": files, "utc": time.strftime("%FT%TZ", time.gmtime())}) + "\n")

def tokens(run, secs=30):
    out = os.path.join(run, "ckpt", "tokens_seen.jsonl"); last = {}
    if os.path.exists(out):
        for l in open(out):
            try: x = json.loads(l); last[x["update_file"]] = x
            except Exception: pass
    new = {}
    for p in sorted(glob.glob(os.path.join(run, "ckpt", "persample", "upd-*.jsonl"))):
        n = os.path.basename(p)
        if time.time() - os.path.getmtime(p) < secs: continue
        sums, rows = {}, 0
        for l in open(p, errors="ignore"):
            try: r = json.loads(l)
            except ValueError: continue
            rows += 1
            for k, v in r.items():
                if "token" in k and isinstance(v, (int, float)) and not isinstance(v, bool): sums[k] = sums.get(k, 0) + v
        if n in last and last[n].get("rows") == rows and last[n].get("sums") == sums: continue
        new[n] = {"update_file": n, "rows": rows, "sums": sums}
    if not new: return
    allv = {**{k: {"rows": v["rows"], "sums": v["sums"]} for k, v in last.items()}, **{k: {"rows": v["rows"], "sums": v["sums"]} for k, v in new.items()}}
    cum = {}
    for n in sorted(allv):
        for k, v in allv[n]["sums"].items(): cum[k] = cum.get(k, 0) + v
        if n in new: new[n]["cumulative"] = dict(cum)
    with open(out, "a") as f:
        for n in sorted(new): f.write(json.dumps({**new[n], "utc": time.strftime("%FT%TZ", time.gmtime())}) + "\n")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--once", action="store_true"); ap.add_argument("--interval", type=float, default=120.0); ap.add_argument("--settle", type=float, default=60.0)
    a = ap.parse_args(); crater = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try: start_files(a.run, crater)
    except Exception as e: print("provenance start failed", type(e).__name__, e, file=sys.stderr)
    while True:
        for fn in (lambda: step_ckpts(a.run, a.settle), lambda: tokens(a.run, min(30.0, a.settle))):
            try: fn()
            except Exception as e: print("provenance sampler error", type(e).__name__, e, file=sys.stderr)
        if a.once: return 0
        time.sleep(a.interval)

if __name__ == "__main__": sys.exit(main())
