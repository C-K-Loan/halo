#!/usr/bin/env python3
"""T2p pre-launch step (NEW file, offline, no network/GPU/spend). Reads results/p2_locked_dataset/sft_locked.jsonl, counts rows, computes sha256, reads crater_p2/PROMPT_LOCK.sha256 (and checks it equals
the sha256 of PROMPT_LOCK.txt), sets num_train_epochs = ceil(800 / rows) in results/configs/T2p_sft.yaml and fills the T2P_PROVENANCE comment block. Also writes results/configs/T2p_provenance.json
(baked into the Modal image with results/configs; the stage's own provenance/ adds the git sha, crater tree sha, pip freeze, config copy and dataset sha256 at run time).
  python3 tools/t2p_prepare.py [--data F] [--config F] [--samples 800] [--min-rows 100] [--dry-run]
Refuses (exit 2): dataset missing/empty, rows with a wrong shape, a row whose user text does not start with the lock head, lock sha mismatch, fewer rows than --min-rows."""
import argparse, hashlib, json, math, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, CRATER)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def git(*a, cwd=CRATER):
    try: return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception: return None
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(CRATER, "results/p2_locked_dataset/sft_locked.jsonl")); ap.add_argument("--config", default=os.path.join(CRATER, "results/configs/T2p_sft.yaml"))
    ap.add_argument("--samples", type=int, default=800); ap.add_argument("--min-rows", type=int, default=100); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--lock", default=os.path.join(CRATER, "crater_p2/PROMPT_LOCK.txt"))
    a = ap.parse_args()
    if not os.path.isfile(a.data) or os.path.getsize(a.data) == 0: sys.exit(f"REFUSED: dataset missing/empty: {a.data}")
    lock_sha_file = open(os.path.join(os.path.dirname(a.lock), "PROMPT_LOCK.sha256")).read().split()[0]; lock_sha = sha(a.lock)
    if lock_sha != lock_sha_file: sys.exit(f"REFUSED: PROMPT_LOCK.txt sha256 {lock_sha} != PROMPT_LOCK.sha256 {lock_sha_file}")
    try:
        from crater_p2 import lockprompt as L; head = L.load_head(a.lock)
    except Exception as e: head = None; print("WARN: lockprompt head check skipped:", type(e).__name__, e)
    rows = 0
    for i, ln in enumerate(open(a.data)):
        if not ln.strip(): continue
        r = json.loads(ln); m = r.get("messages")
        if not (isinstance(m, list) and len(m) == 2 and m[0].get("role") == "user" and m[1].get("role") == "assistant" and m[1].get("content", "").strip()): sys.exit(f"REFUSED: row {i} not {{messages:[user,assistant]}}")
        if head and not m[0]["content"].startswith(head): sys.exit(f"REFUSED: row {i} user text does not start with the lock head")
        rows += 1
    if rows < a.min_rows: sys.exit(f"REFUSED: {rows} rows < --min-rows {a.min_rows}")
    ep = math.ceil(a.samples / rows); dsha = sha(a.data)
    prov = dict(stage="T2p_sft", prompt_lock_sha256=lock_sha, dataset=os.path.relpath(a.data, CRATER), dataset_sha256=dsha, dataset_rows=rows, samples_target=a.samples, steps=25, batch=32, epochs_cap=ep,
                passes=round(a.samples / rows, 3), halo_private_head=git("rev-parse", "HEAD", cwd=(lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(CRATER, "..", "halo-private"))), crater_git_head=git("rev-parse", "HEAD"))
    print(json.dumps(prov, indent=1))
    if a.dry_run: return
    t = open(a.config).read()
    t, n1 = re.subn(r"^num_train_epochs:.*$", f"num_train_epochs: {ep}                                          # T2P: rewritten by tools/t2p_prepare.py = ceil({a.samples} / {rows} rows); only a cap, max_steps governs", t, flags=re.M); assert n1 == 1
    blk = (f"# >>> T2P_PROVENANCE\n# prompt_lock_sha256: {lock_sha}\n# dataset: {prov['dataset']}\n# dataset_sha256: {dsha}\n# dataset_rows: {rows}\n# epochs: {ep} (passes actually seen: {prov['passes']})\n# <<< T2P_PROVENANCE")
    t, n2 = re.subn(r"# >>> T2P_PROVENANCE.*?# <<< T2P_PROVENANCE", lambda m: blk, t, flags=re.S); assert n2 == 1
    open(a.config, "w").write(t); json.dump(prov, open(os.path.join(os.path.dirname(a.config), "T2p_provenance.json"), "w"), indent=1); print("wrote", a.config)
if __name__ == "__main__": main()
