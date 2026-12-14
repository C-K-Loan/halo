#!/usr/bin/env python3
""" mirror the training logs that Halo writes under RUN/ckpt/ (a directory copy_off.py SKIPS as a whole, because ckpt/ holds the weights) into RUN/metrics/, as small
plain-text files copy_off's KEEP patterns match (*.json, *.jsonl, *.txt, *.log, *.csv). CPU, stdlib, read-only on the sources, idempotent (rewritten whole each call), never raises.
    log_export.py RUN
RUN/metrics/: updates.jsonl                (ckpt/updates.jsonl: one row per update: grad norm pre/post clip, lr, update probe, every logged metric)
              persample.jsonl              (ckpt/persample/upd-*.jsonl shards concatenated in update order, rank shards included; plain text, split at 40 MB into persample.partNN.jsonl)
              trainer_state.json           (newest ckpt/checkpoint-N/trainer_state.json: HF log_history = the stdout log dict per step, incl. keys the table filters)
              run.log.tail.txt             (last 2 MB of ckpt/run.log, Halo's console tee)   train_sample.txt   (ckpt/log/train_sample.txt)
              p1_games.dedup.jsonl         (RUN/p1_games.jsonl, one line per (update_index, slot): the LAST occurrence wins, because the env appends and a resume replays updates)
              completions_index.json       (ckpt/completions/**/*.parquet: path, bytes, sha256; the parquet files hold the reply TEXT: copied to metrics/completions/ when <= 300 MB total; shipped by copy_off only with '*.parquet' in its KEEP, see the prep file)
              EXPORT.json                  (what was copied, counts, utc)"""
import glob, hashlib, json, os, re, shutil, sys, time

MAXPART = 40_000_000


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def dedup_games(src, dst):
    """Keep the last line per (update_index, slot); lines that do not parse are dropped and counted. -> (kept, dropped_dups, bad)"""
    last, order, bad, total = {}, [], 0, 0
    for line in open(src, errors="ignore"):
        if not line.strip(): continue
        total += 1
        try: r = json.loads(line)
        except ValueError: bad += 1; continue
        k = (r.get("update_index"), r.get("slot"))
        if k not in last: order.append(k)
        last[k] = line if line.endswith("\n") else line + "\n"
    with open(dst + ".tmp", "w") as f:
        for k in sorted(order, key=lambda k: (k[0] if k[0] is not None else -1, k[1] if k[1] is not None else -1)): f.write(last[k])
    os.replace(dst + ".tmp", dst)
    return len(last), total - bad - len(last), bad


def shard_key(name):
    m = re.match(r"upd-(\d+)(?:\.rank(\d+))?\.jsonl$", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else None


def export(run):
    run = os.path.abspath(run); ck = os.path.join(run, "ckpt"); out = os.path.join(run, "metrics"); os.makedirs(out, exist_ok=True)
    rec = {"utc": time.strftime("%FT%TZ", time.gmtime()), "files": {}}
    def put(name, src, tail=None):
        try:
            if not os.path.isfile(src): return
            dst = os.path.join(out, name)
            if tail:
                with open(src, "rb") as f:
                    f.seek(0, 2); n = f.tell(); f.seek(max(0, n - tail)); data = f.read()
                open(dst + ".tmp", "wb").write(data); os.replace(dst + ".tmp", dst)
            else: shutil.copyfile(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
            rec["files"][name] = os.path.getsize(dst)
        except Exception as e: rec.setdefault("errors", []).append(f"{name}: {type(e).__name__}: {e}")
    put("updates.jsonl", os.path.join(ck, "updates.jsonl"))
    try:
        shards = sorted((k, n) for n in os.listdir(os.path.join(ck, "persample")) if (k := shard_key(n)))
        for old in glob.glob(os.path.join(out, "persample*.jsonl")): os.remove(old)
        part, size, f, rows = 0, 0, None, 0
        for _, name in shards:
            data = open(os.path.join(ck, "persample", name), "rb").read()
            if f is None or size + len(data) > MAXPART:
                if f: f.close()
                part += 1; fn = "persample.jsonl" if part == 1 else f"persample.part{part:02d}.jsonl"; f = open(os.path.join(out, fn), "wb"); size = 0
            f.write(data); size += len(data); rows += data.count(b"\n")
        if f: f.close()
        if part > 1: os.replace(os.path.join(out, "persample.jsonl"), os.path.join(out, "persample.part01.jsonl"))
        rec["persample_shards"], rec["persample_rows"], rec["persample_parts"] = len(shards), rows, part
    except OSError: pass
    ts = sorted(glob.glob(os.path.join(ck, "checkpoint-*", "trainer_state.json")), key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
    if ts: put("trainer_state.json", ts[-1])
    put("run.log.tail.txt", os.path.join(ck, "run.log"), tail=2_000_000)
    put("train_sample.txt", os.path.join(ck, "log", "train_sample.txt"))
    g = os.path.join(run, "p1_games.jsonl")
    if os.path.isfile(g):
        try: rec["p1_games"] = dict(zip(("kept", "duplicates_dropped", "unparsable"), dedup_games(g, os.path.join(out, "p1_games.dedup.jsonl"))))
        except Exception as e: rec.setdefault("errors", []).append(f"p1_games: {type(e).__name__}: {e}")
    try:
        pq = sorted(glob.glob(os.path.join(ck, "completions", "**", "*.parquet"), recursive=True))
        idx = [{"path": os.path.relpath(p, run), "bytes": os.path.getsize(p), "sha256": sha256_file(p)} for p in pq]
        json.dump({"n": len(idx), "bytes": sum(i["bytes"] for i in idx), "files": idx}, open(os.path.join(out, "completions_index.json"), "w"), indent=0)
        rec["completions_parquet"] = len(idx)
        if sum(i["bytes"] for i in idx) <= 300_000_000:      # copy-off ships only metrics/*.parquet IF "*.parquet" is in copy_off.KEEP (one-line change given in the prep file); text index above is always shipped
            dst = os.path.join(out, "completions"); os.makedirs(dst, exist_ok=True)
            for i in idx:
                t = os.path.join(dst, i["path"].replace(os.sep, "__").replace("ckpt__completions__", ""))
                if not os.path.exists(t) or os.path.getsize(t) != i["bytes"]: shutil.copyfile(os.path.join(run, i["path"]), t)
            rec["completions_copied"] = True
    except Exception as e: rec.setdefault("errors", []).append(f"completions_index: {type(e).__name__}: {e}")
    json.dump(rec, open(os.path.join(out, "EXPORT.json"), "w"), indent=1)
    return rec


if __name__ == "__main__":
    try: r = export(sys.argv[1]); print("log_export ok:", {k: v for k, v in r.items() if k != "utc"})
    except Exception as e: print(f"log_export failed (best effort): {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(0)
