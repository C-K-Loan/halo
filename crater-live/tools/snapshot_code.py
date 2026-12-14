#!/usr/bin/env python3
"""Launch snapshot: records the state of the uncommitted Halo patches and the crater code at launch time.
CPU only, stdlib only, read-only on the sources (git: rev-parse / status / diff only; no commit/push, no import of torch).

  python3 tools/snapshot_code.py [--out-root DIR] [--crater DIR] [--halo DIR] [--max-mb 200] [--no-pip]

Writes <out-root>/<UTC timestamp>/ with: manifest.json (git info, sha256 of every tar member, dataset sha256, versions, host/time),
<name>.patch (git diff, only if the tree is a git repo), <name>-files.tar.zst (changed/untracked source files, or all source files
for a non-git tree), pip_freeze.txt, and SNAPSHOT_OK. Refuses (exit 2, no SNAPSHOT_OK) if a tar would exceed --max-mb.
Excluded: weights, results, data caches, .git, __pycache__, venvs, *.bak*, big files."""
import argparse, datetime, glob, hashlib, io, json, os, platform, socket, subprocess, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_CRATER = os.path.normpath(os.path.join(HERE, ".."))
DEF_HALO = os.path.normpath(os.path.join((lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(HERE, "..", "..", "halo-private")), "halo"))
SRC_EXT = {".py", ".sh", ".yaml", ".yml", ".md", ".txt", ".toml", ".cfg", ".json", ".service", ".jinja", ".j2"}
PRUNE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "archive", "archive_private", "cache", "caches", "legacy_matches",
              "runs", "runs-judge", "runs-sftb", "runs-shots", "run", "weights", "checkpoints", "wandb", "outputs", ".pytest_cache", "paper", "perf", "hedgewars", "halo-image", "kb", "matches"}
WEIGHT_EXT = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".npz", ".npy", ".parquet", ".zst", ".tar", ".gz"}
MAX_FILE = 2_000_000


def sha256_file(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(buf)
            if not b: break
            h.update(b)
    return h.hexdigest()


def excluded_name(rel):
    parts = rel.split("/")
    base = parts[-1]
    if rel == "halo-image/registry.py": return False   # the env registration file must ship (the rest of halo-image stays pruned)
    if ".bak" in base or base.endswith("~") or base.endswith(".pyc"): return True
    if any(p in PRUNE_DIRS or p.startswith("venv") or p.startswith(".venv") for p in parts[:-1]): return True
    if os.path.splitext(base)[1].lower() in WEIGHT_EXT: return True
    return False


def keep_source(rel, size):
    """Whitelist for crater/ (not a git repo): source/config/docs; results/ only configs, scripts, eval manifest."""
    if excluded_name(rel) or size > MAX_FILE: return False
    ext = os.path.splitext(rel)[1].lower()
    if ext not in SRC_EXT: return False
    if "/results/" in rel: return False            # nested results dirs are outputs
    if rel.startswith("results/"):
        if rel.startswith("results/configs/"): return True
        if rel == "results/crater15_eval/manifest.json": return True
        if ext in (".sh", ".py", ".yaml", ".yml") : return True
        if ext == ".md" and rel.count("/") <= 1: return True
        return False
    if ext == ".json" and size > 300_000: return False   # data-like json
    if ext == ".txt" and size > 300_000: return False
    return True


def git(repo, *args):
    r = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout, r.stderr


def git_toplevel(repo):
    """Repo root containing `repo` (halo-private/halo is a subdir of the halo-private repo), or None."""
    try: rc, out, _ = git(repo, "rev-parse", "--show-toplevel")
    except Exception: return None
    return out.strip() if rc == 0 and out.strip() else None


def git_info(repo):
    """Read-only git: HEAD, porcelain status (list of (code, path)), diff text."""
    rc, head, _ = git(repo, "rev-parse", "HEAD")
    rc2, st, _ = git(repo, "status", "--porcelain", "-uall")
    rc3, diff, _ = git(repo, "diff", "HEAD")
    entries = []
    for line in st.splitlines():
        if len(line) < 4: continue
        code, path = line[:2], line[3:]
        if " -> " in path: path = path.split(" -> ")[1]
        entries.append((code, path.strip('"')))
    return {"head": head.strip() if rc == 0 else None, "status_porcelain": st.splitlines(), "entries": entries, "diff": diff}


def collect_git_files(repo, entries):
    out = []
    for code, rel in entries:
        if "D" in code: continue
        p = os.path.join(repo, rel)
        if not os.path.isfile(p) or os.path.islink(p): continue
        if excluded_name(rel) or os.path.getsize(p) > 5_000_000: continue
        if os.path.splitext(rel)[1].lower() in (".md", ".py", ".sh", ".yaml", ".yml", ".txt", ".json", ".toml", ".cfg", ".service", ".jinja", ".j2", ""):
            out.append(rel)
    return sorted(set(out))


def collect_tree_files(root):
    out = []
    for dp, dns, fns in os.walk(root):
        rd = os.path.relpath(dp, root)
        dns[:] = sorted(d for d in dns if d not in PRUNE_DIRS and not d.startswith("venv") and not d.startswith(".venv"))
        for fn in sorted(fns):
            rel = fn if rd == "." else f"{rd}/{fn}"
            p = os.path.join(dp, fn)
            if os.path.islink(p): continue
            try: sz = os.path.getsize(p)
            except OSError: continue
            if keep_source(rel, sz): out.append(rel)
    return sorted(out)


def make_tar(root, files, dest, max_bytes):
    """tar.zst via the zstd binary when present, else tar.gz (suffix changed). Returns (path, members{rel:sha}, size). Raises SizeError."""
    raw = sum(os.path.getsize(os.path.join(root, f)) for f in files)
    if raw > max_bytes * 4:        # cheap pre-check: compression will not save a 4x blowup of text we refuse to guess about
        raise SizeError(f"source bytes {raw} far exceed the cap {max_bytes}")
    members = {f: sha256_file(os.path.join(root, f)) for f in files}
    have_zstd = subprocess.run(["which", "zstd"], capture_output=True).returncode == 0
    tmp = dest + ".tmp.tar"
    with tarfile.open(tmp, "w") as tf:
        for f in files: tf.add(os.path.join(root, f), arcname=f, recursive=False)
    if have_zstd:
        subprocess.run(["zstd", "-q", "-19", "-T0", "-f", tmp, "-o", dest], check=True); os.remove(tmp)
    else:
        dest = dest.replace(".tar.zst", ".tar.gz")
        subprocess.run(["gzip", "-f", "-9", tmp], check=True); os.replace(tmp + ".gz", dest)
    size = os.path.getsize(dest)
    if size > max_bytes:
        os.remove(dest); raise SizeError(f"tar {size} bytes exceeds the cap {max_bytes}")
    return dest, members, size


class SizeError(Exception): pass


def dataset_hashes(crater):
    pats = ["results/crater15_dataset*/sft*.jsonl", "results/crater_q_dataset_v1/*.jsonl", "crater_q_dataset_v1/*.jsonl", "results/crater_q_dataset_v2/*.jsonl", "crater_q_dataset_v2/*.jsonl", "results/crater15_eval/manifest.json"]
    out = {}
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(crater, pat))):
            if os.path.isfile(p): out[os.path.relpath(p, crater)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    return out


def versions(do_pip):
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    if do_pip:
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120)
            v["pip_freeze"] = r.stdout.splitlines() if r.returncode == 0 else None
            if r.returncode != 0: v["pip_freeze_error"] = r.stderr[-300:]
        except Exception as e: v["pip_freeze_error"] = str(e)[:300]
    return v


def snapshot_tree(name, root, out_dir, max_bytes):
    rec = {"root": root, "is_git": False}; asked = root
    if not os.path.isdir(root): rec["missing"] = True; return rec
    top = git_toplevel(root)
    if top:
        root = top; rec["root"] = top; rec["requested"] = asked
        gi = git_info(root); rec.update(is_git=True, head=gi["head"], status_porcelain=gi["status_porcelain"])
        with open(os.path.join(out_dir, f"{name}.patch"), "w") as f: f.write(gi["diff"])
        rec["patch"] = f"{name}.patch"; rec["patch_sha256"] = sha256_file(os.path.join(out_dir, rec["patch"]))
        files = collect_git_files(root, gi["entries"]); rec["selection"] = "changed+untracked (git status)"
    else:
        files = collect_tree_files(root); rec["selection"] = "all source files (not a git repo)"
    dest = os.path.join(out_dir, f"{name}-files.tar.zst")
    path, members, size = make_tar(root, files, dest, max_bytes)
    rec.update(tar=os.path.basename(path), tar_bytes=size, tar_sha256=sha256_file(path), n_files=len(files), members=members)
    return rec


def run(a):
    ts = a.timestamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(a.out_root, ts); os.makedirs(out_dir, exist_ok=True)
    max_bytes = int(a.max_mb * 1e6)
    man = {"utc": ts, "host": socket.gethostname(), "user_cwd": os.getcwd(), "max_mb": a.max_mb}
    try:
        man["halo"] = snapshot_tree("halo", a.halo, out_dir, max_bytes)
        man["crater"] = snapshot_tree("crater", a.crater, out_dir, max_bytes)
    except SizeError as e:
        print(f"REFUSED: {e}", file=sys.stderr); return 2
    man["datasets"] = dataset_hashes(a.crater) if os.path.isdir(a.crater) else {}
    man["versions"] = versions(not a.no_pip)
    if man["versions"].get("pip_freeze"):
        with open(os.path.join(out_dir, "pip_freeze.txt"), "w") as f: f.write("\n".join(man["versions"]["pip_freeze"]) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f: json.dump(man, f, indent=1)
    with open(os.path.join(out_dir, "SNAPSHOT_OK"), "w") as f: f.write(ts + "\n")
    for k in ("halo", "crater"):
        r = man[k]; print(f"{k}: " + ("MISSING" if r.get("missing") else f"git={r['is_git']} head={str(r.get('head'))[:10]} files={r['n_files']} tar={r['tar_bytes']/1e6:.1f} MB"))
    print(f"datasets hashed: {len(man['datasets'])}; python {man['versions']['python']}; wrote {out_dir}/SNAPSHOT_OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", default=os.path.join(DEF_CRATER, "results", "launch_snapshots"))
    ap.add_argument("--crater", default=DEF_CRATER); ap.add_argument("--halo", default=DEF_HALO)
    ap.add_argument("--max-mb", type=float, default=200); ap.add_argument("--no-pip", action="store_true"); ap.add_argument("--timestamp", default=None)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
