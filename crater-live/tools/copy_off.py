#!/usr/bin/env python3
"""copy_off.py RESULTS COPY-OFF from the Modal Volume (small artifacts only; weights go to Hugging Face via hf_upload.py). stdlib only. NOT RUN against Modal by its author (CPU tests, stub `modal volume get`).

  copy_off.py pack --stage-dir D [--private]      (in the container, CPU function copy_off_fn) writes D/COPYOFF.tar.gz (logs, json/jsonl/yaml/md, STOP/STOP_REPORT, DONE, FINAL_PATH, profile/, provenance/config, eval summaries)
        and D/COPYOFF_MANIFEST.json (per file size + sha256, tar sha256). NEVER in the tar: weights, optimizer/full state, ckpt/, raw model outputs of the TRANSFER evaluation (GPQA-derived, per-item) .
        The transfer per-item outputs (crater15_base_eval/transfer/*) go into a SEPARATE D/COPYOFF_PRIVATE.tar.gz (+ manifest key `private`), only with --private, and are pulled only with `pull --with-private` onto the private host. Never to HF.
  copy_off.py pull --run-id R --stages A,B --dest DIR [--volume crater] [--with-private] [--getcmd 'modal volume get']   (LOCAL, the private host; tools/pull_results.sh)
        per stage: `modal volume get <volume> W/stages/<stage>/COPYOFF_MANIFEST.json` + the tar, verifies the tar sha256 and EVERY file sha256 against the manifest, extracts to DIR/<run_id>/<stage>/, writes DIR/<run_id>/PULLED_OK only if
        all stages verified. A run counts as FINISHED only when PULLED_OK exists (tools/queue_runner.py status prints it)."""
import argparse, fnmatch, hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile, time

MANIFEST, TAR, PTAR = "COPYOFF_MANIFEST.json", "COPYOFF.tar.gz", "COPYOFF_PRIVATE.tar.gz"
SKIP_DIRS = ("ckpt", "weights", "hf-cache", "__pycache__", "venv-vllm", "venv-client")
SKIP_FILES = ("*.safetensors", "*.pt", "*.pth", "*.bin", "optimizer*", "rng_state*", "COPYOFF*", "*.tmp", "vllm.pid")
KEEP = ("*.log", "*.json", "*.jsonl", "*.yaml", "*.yml", "*.md", "*.txt", "*.csv", "STOP*", "DONE", "FINAL_PATH", "PARENT_PATH", "GATE_*", "PASS", "FAIL", "PENDING", "heartbeat", "*.done", "*.sha256", "SHA256SUMS", "*.parquet")
MAX_BYTES = 50_000_000


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def is_private(rel):
    """transfer evaluation per-item outputs: GPQA-derived, the private host only."""
    parts = rel.split("/"); return "transfer" in parts and any(x in parts for x in ("crater15_base_eval", "transfer")) and not rel.endswith("/report.md")


def collect(stage_dir):
    pub, priv, big = [], [], []
    for r, ds, fs in os.walk(stage_dir):
        ds[:] = [d for d in ds if d not in SKIP_DIRS]
        for f in fs:
            p = os.path.join(r, f); rel = os.path.relpath(p, stage_dir).replace(os.sep, "/")
            if any(fnmatch.fnmatch(f, x) for x in SKIP_FILES) or os.path.islink(p): continue
            if is_private(rel): (priv if os.path.getsize(p) <= 5 * MAX_BYTES else big).append(rel); continue
            if not any(fnmatch.fnmatch(f, k) for k in KEEP): continue
            (pub if os.path.getsize(p) <= MAX_BYTES else big).append(rel)
    return sorted(pub), sorted(priv), sorted(big)


def make_tar(stage_dir, rels, out):
    tmp = out + ".tmp"
    with tarfile.open(tmp, "w:gz") as tf:
        for r in rels: tf.add(os.path.join(stage_dir, r), arcname=r)
    os.replace(tmp, out); return sha256_file(out)


def pack(stage_dir, with_private=False, stage=None):
    stage_dir = os.path.abspath(stage_dir); pub, priv, big = collect(stage_dir)
    files = {r: {"size": os.path.getsize(os.path.join(stage_dir, r)), "sha256": sha256_file(os.path.join(stage_dir, r))} for r in pub}
    m = {"stage": stage or os.path.basename(stage_dir), "utc": time.strftime("%FT%TZ", time.gmtime()), "files": files, "tar": TAR, "tar_sha256": make_tar(stage_dir, pub, os.path.join(stage_dir, TAR)),
         "excluded_too_big": big, "never_copied": ["weights", "optimizer/full state", "ckpt/"], "private": None}
    if with_private and priv:
        pf = {r: {"size": os.path.getsize(os.path.join(stage_dir, r)), "sha256": sha256_file(os.path.join(stage_dir, r))} for r in priv}
        m["private"] = {"tar": PTAR, "files": pf, "tar_sha256": make_tar(stage_dir, priv, os.path.join(stage_dir, PTAR)), "note": "GPQA-derived: the private host only, never HF"}
    elif priv: m["private_not_packed"] = len(priv)
    tmp = os.path.join(stage_dir, MANIFEST + ".tmp"); json.dump(m, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(stage_dir, MANIFEST)); return m


def verify_extract(tar, files, expect_tar_sha, dest):
    if sha256_file(tar) != expect_tar_sha: return [f"tar sha256 differs: {tar}"]
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/"): return [f"unsafe member {m.name}"]
        tf.extractall(dest)
    bad = []
    for r, d in files.items():
        p = os.path.join(dest, r)
        if not os.path.isfile(p): bad.append(f"missing after extract: {r}")
        elif os.path.getsize(p) != d["size"] or sha256_file(p) != d["sha256"]: bad.append(f"sha256 differs: {r}")
    return bad


def pull(run_id, stages, dest, volume="crater", with_private=False, getcmd=("modal", "volume", "get"), run=subprocess.run, prefix="W/stages"):
    root = os.path.join(dest, run_id); os.makedirs(root, exist_ok=True); res = {"run_id": run_id, "stages": {}, "ok": True}
    ok_path = os.path.join(root, "PULLED_OK")
    if os.path.exists(ok_path): os.remove(ok_path)
    for st in stages:
        sdir = os.path.join(root, st); tmp = tempfile.mkdtemp(prefix="pull-"); problems = []
        def get(name, to):
            r = run([*getcmd, "--force", volume, f"{prefix}/{st}/{name}", to], capture_output=True, text=True)
            if r.returncode != 0: problems.append(f"modal volume get {name} failed: {(r.stderr or r.stdout)[-200:]}"); return False
            return True
        mp = os.path.join(tmp, MANIFEST)
        if get(MANIFEST, mp) and os.path.isfile(mp):
            m = json.load(open(mp)); tp = os.path.join(tmp, TAR)
            if get(TAR, tp): problems += verify_extract(tp, m["files"], m["tar_sha256"], sdir)
            if with_private and m.get("private"):
                pp = os.path.join(tmp, PTAR)
                if get(PTAR, pp): problems += verify_extract(pp, m["private"]["files"], m["private"]["tar_sha256"], os.path.join(sdir, "private_local_only"))
            if os.path.isfile(mp): shutil.copy(mp, os.path.join(sdir, MANIFEST)) if os.path.isdir(sdir) else None
        else: problems.append("manifest missing on the Volume (copy_off stage not run?)")
        shutil.rmtree(tmp, ignore_errors=True); res["stages"][st] = problems
        if problems: res["ok"] = False
    if res["ok"]: open(ok_path, "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n" + ",".join(stages) + "\n")
    json.dump(res, open(os.path.join(root, "pull_report.json"), "w"), indent=1); return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("pack"); k.add_argument("--stage-dir", required=True); k.add_argument("--private", action="store_true")
    q = sp.add_parser("pull"); q.add_argument("--run-id", required=True); q.add_argument("--stages", required=True); q.add_argument("--dest", required=True); q.add_argument("--volume", default="crater")
    q.add_argument("--with-private", action="store_true"); q.add_argument("--getcmd", default="modal volume get")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        m = pack(a.stage_dir, a.private); print(json.dumps({"files": len(m["files"]), "tar_sha256": m["tar_sha256"], "private": bool(m["private"]), "too_big": m["excluded_too_big"]})); return 0
    import shlex
    r = pull(a.run_id, a.stages.split(","), a.dest, a.volume, a.with_private, tuple(shlex.split(a.getcmd))); print(json.dumps(r, indent=1))
    print("PULLED_OK" if r["ok"] else "NOT PULLED: " + json.dumps({k: v for k, v in r["stages"].items() if v})[:600]); return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
