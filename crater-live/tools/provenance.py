#!/usr/bin/env python3
""" run provenance + events (CPU, stdlib, best effort: every call exits 0 unless --strict; a logging failure never stops a stage).
  provenance.py start RUN --stage S --kind sft|rl --config CFG [--resume-from CKPT] [--halo DIR] [--crater DIR] [--seed N --data-seed N --vllm-seed N]
      -> RUN/provenance/run_provenance.json (git sha of halo-private, crater tree sha256, config sha, data file sha256 (every `dataset:` entry of the config + the eval manifest + seeds.yaml),
         model + revision, seeds, hardware (nvidia-smi -L, driver, CUDA, cpu, ram), pip freeze of the trainer env and of the vLLM env), RUN/provenance/resolved_config.json (via resolved_config.py),
         and ONE line in RUN/events.jsonl: `start` or `resume` (with the resume step) -- plus `previous_attempt_no_stop` when the last attempt never wrote `stop` (SIGKILL / preemption / OOM-kill).
  provenance.py stop  RUN --rc N [--why W]     -> events.jsonl `stop` (rc, last update row, last checkpoint step)
  provenance.py event RUN KIND [k=v ...]       -> any event (modal_app: attempt, preempt, ...)
events.jsonl is append-only, one JSON object per line: {utc, t, event, stage, host, pid, attempt, ...}. Stage-level STOP reports stay where queue_runner / modal_app write them (STOP_REPORT)."""
import argparse, glob, hashlib, json, os, platform, re, shutil, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def sh(cmd, timeout=60, cwd=None):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd).stdout.strip()
    except Exception as e: return f"unavailable: {type(e).__name__}"


def utc(): return time.strftime("%FT%TZ", time.gmtime())


# ---------------------------------------------------------------- events
def events_path(run): return os.path.join(run, "events.jsonl")


def read_events(run):
    out = []
    try:
        for line in open(events_path(run), errors="ignore"):
            try: out.append(json.loads(line))
            except ValueError: pass
    except OSError: pass
    return out


def last_update(run):
    """(last update number, number of rows) of RUN/ckpt/updates.jsonl; (None, 0) when absent."""
    p = os.path.join(run, "ckpt", "updates.jsonl"); last, n = None, 0
    try:
        for line in open(p, errors="ignore"):
            try: u = json.loads(line).get("update")
            except ValueError: continue
            if isinstance(u, int): last = u if last is None else max(last, u); n += 1
    except OSError: pass
    return last, n


def ckpt_steps(run):
    return sorted(int(m.group(1)) for d in glob.glob(os.path.join(run, "ckpt", "checkpoint-*")) if (m := re.search(r"checkpoint-(\d+)$", d)))


def append_event(run, kind, **fields):
    """One atomic O_APPEND write of one line (a kill leaves at most a missing last line, never a torn earlier one)."""
    try:
        os.makedirs(run, exist_ok=True)
        ev = [e for e in read_events(run) if e.get("event") in ("start", "resume")]
        rec = {"utc": utc(), "t": round(time.time(), 3), "event": kind, "stage": os.environ.get("HALO_RUN_ID") or os.path.basename(os.path.abspath(run)), "host": socket.gethostname(), "pid": os.getpid(),
               "attempt": len(ev) + (1 if kind in ("start", "resume") else 0), "queue_attempt": os.environ.get("CRATER_QUEUE_ATTEMPT"), **fields}
        fd = os.open(events_path(run), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try: os.write(fd, (json.dumps(rec, default=str) + "\n").encode())
        finally: os.close(fd)
        return rec
    except Exception as e:
        print(f"events: not written ({type(e).__name__}: {e})", file=sys.stderr); return None


def unclosed_attempt(run):
    """The last start/resume event with no later `stop`, else None."""
    last = None
    for e in read_events(run):
        if e.get("event") in ("start", "resume"): last = e
        elif e.get("event") == "stop": last = None
        elif e.get("event") == "previous_attempt_no_stop": last = None
    return last


# ---------------------------------------------------------------- provenance
def read_yaml_scalars(path):
    """Top-level `key: scalar` lines and the `dataset:` list of a (resolved) config, no YAML library needed."""
    kv, dataset, in_ds = {}, [], False
    for line in open(path, errors="ignore"):
        raw = line.rstrip("\n")
        if re.match(r"^dataset:\s*$", raw): in_ds = True; continue
        if in_ds:
            m = re.match(r"^\s*-\s*(.+?)\s*(#.*)?$", raw)
            if m: dataset.append(m.group(1).strip().strip("\"'")); continue
            if raw.strip() and not raw.startswith((" ", "#")): in_ds = False
            else: continue
        m = re.match(r"^([A-Za-z_][\w]*):\s*(.*?)\s*(#.*)?$", raw)
        if m and m.group(2) and not m.group(2).startswith(("[", "{")): kv[m.group(1)] = m.group(2).strip("\"'")
    return kv, dataset


def hardware():
    mem = ""
    try: mem = next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split(":")[1].strip()
    except Exception: pass
    cpu = ""
    try: cpu = next(l for l in open("/proc/cpuinfo") if l.startswith("model name")).split(":")[1].strip()
    except Exception: pass
    smi = sh(["nvidia-smi"])
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", smi)
    return {"nvidia_smi_L": sh(["nvidia-smi", "-L"]).splitlines(), "driver": sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[:1],
            "gpu_mem": sh(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"]).splitlines(), "cuda_version_driver": cuda.group(1) if cuda else None,
            "cpu_model": cpu, "cpu_count": os.cpu_count(), "mem_total": mem, "platform": platform.platform(), "python": sys.version.split()[0], "host": socket.gethostname(),
            "env": {k: os.environ.get(k) for k in ("MODAL_TASK_ID", "MODAL_IMAGE_ID", "MODAL_REGION", "MODAL_CLOUD_PROVIDER", "CUDA_VISIBLE_DEVICES") if os.environ.get(k)}}


def vllm_python():
    """The interpreter of the vLLM env: $VLLM_PYTHON, else the shebang of the `vllm` executable ($VLLM_CMD's first word), else None."""
    if os.environ.get("VLLM_PYTHON"): return os.environ["VLLM_PYTHON"]
    exe = shutil.which((os.environ.get("VLLM_CMD") or "vllm serve").split()[0])
    if exe:
        try:
            first = open(exe, "rb").readline().decode(errors="ignore")
            if first.startswith("#!"): return first[2:].strip().split()[0]
        except OSError: pass
    return None


def pip_freeze(py):
    out = sh([py, "-m", "pip", "freeze"], timeout=120) if py else ""
    return out.splitlines() if out and not out.startswith("unavailable") else None


def crater_tree_sha(crater):
    """sha256 over the sorted (relative path, file sha256) pairs of snapshot_code.collect_tree_files(crater): the tree hash of the source selection the snapshot tars."""
    sys.path.insert(0, HERE)
    import snapshot_code as S
    h, files = hashlib.sha256(), S.collect_tree_files(crater)
    for rel in files: h.update(f"{rel}\0{sha256_file(os.path.join(crater, rel))}\n".encode())
    return h.hexdigest(), len(files)


def halo_git(halo):
    top = sh(["git", "-C", halo, "rev-parse", "--show-toplevel"])
    if not top or top.startswith("unavailable"): return {"is_git": False}
    diff = sh(["git", "-C", top, "diff", "HEAD"], timeout=120)
    return {"is_git": True, "top": top, "head": sh(["git", "-C", top, "rev-parse", "HEAD"]), "dirty_files": len([l for l in sh(["git", "-C", top, "status", "--porcelain"]).splitlines() if l.strip()]),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(), "diff_bytes": len(diff)}


def data_hashes(crater, run, cfg_dataset, extra=()):
    out = {}
    cands = list(cfg_dataset) + [os.path.join(crater, "results/crater15_eval/manifest.json"), os.path.join(crater, "results/configs/seeds.yaml")] + list(extra)
    for p in cands:
        if os.path.isfile(p): out[p] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
        else: out[p] = {"missing": True}
    return out


def start(a):
    run = os.path.abspath(a.run); P = os.path.join(run, "provenance"); os.makedirs(P, exist_ok=True)
    crater = os.path.abspath(a.crater or os.path.join(HERE, "..")); halo = os.path.abspath(a.halo or (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(crater, "..", "halo-private")))
    prev = unclosed_attempt(run)
    lu, nrows = last_update(run); steps = ckpt_steps(run)
    if prev: append_event(run, "previous_attempt_no_stop", of_attempt=prev.get("attempt"), note="no stop line: SIGKILL / preemption / OOM-kill / host loss", last_update_row=lu, last_ckpt_step=steps[-1] if steps else None)
    rstep = None
    if a.resume_from:
        m = re.search(r"checkpoint-(\d+)", a.resume_from); rstep = int(m.group(1)) if m else None
    kv, ds = read_yaml_scalars(a.config) if a.config and os.path.isfile(a.config) else ({}, [])
    rec = {"utc": utc(), "stage": a.stage, "kind": a.kind, "config": a.config, "config_sha256": sha256_file(a.config) if a.config and os.path.isfile(a.config) else None,
           "model": {"name_or_path": kv.get("model_name_or_path"), "revision": kv.get("model_revision"), "parent_path": (open(os.path.join(run, "PARENT_PATH")).read().strip() if os.path.exists(os.path.join(run, "PARENT_PATH")) else None)},
           "seeds": {"seed": kv.get("seed"), "data_seed": kv.get("data_seed"), "cli_seed": a.seed, "cli_data_seed": a.data_seed, "vllm_seed": a.vllm_seed, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                     "seeds_yaml_sha256": sha256_file(os.path.join(crater, "results/configs/seeds.yaml")) if os.path.isfile(os.path.join(crater, "results/configs/seeds.yaml")) else None},
           "halo_git": halo_git(halo), "data": data_hashes(crater, run, ds), "hardware": hardware(), "resume_from": a.resume_from, "resume_step": rstep}
    try: rec["crater_tree_sha256"], rec["crater_tree_files"] = crater_tree_sha(crater)
    except Exception as e: rec["crater_tree_error"] = f"{type(e).__name__}: {e}"
    tp, vp = sys.executable, vllm_python()
    ft, fv = pip_freeze(tp), (pip_freeze(vp) if vp and vp != tp else None)
    rec["python_trainer"], rec["python_vllm"] = tp, vp
    for name, fr in (("pip_freeze_trainer.txt", ft), ("pip_freeze_vllm.txt", fv)):
        if fr: open(os.path.join(P, name), "w").write("\n".join(fr) + "\n")
    rec["pip_freeze_trainer_n"], rec["pip_freeze_vllm_n"] = len(ft or []), (len(fv) if fv else (len(ft or []) if vp == tp else None))
    first = os.path.join(P, "run_provenance.json")
    if os.path.exists(first):                     # a resume: keep the first record, store this attempt beside it and note what changed
        old = json.load(open(first)); diff = [k for k in ("config_sha256", "crater_tree_sha256", "model", "seeds", "pip_freeze_trainer_n") if old.get(k) != rec.get(k)]
        diff += ["halo_git.head"] if old.get("halo_git", {}).get("head") != rec["halo_git"].get("head") else []
        diff += ["data." + k for k in rec["data"] if old.get("data", {}).get(k) != rec["data"][k]]
        n = len(glob.glob(os.path.join(P, "run_provenance.attempt*.json"))) + 2
        json.dump(rec, open(os.path.join(P, f"run_provenance.attempt{n}.json"), "w"), indent=1, default=str)
    else:
        diff = []; json.dump(rec, open(first, "w"), indent=1, default=str)
    if a.resolve and a.config and os.path.isfile(a.config):
        r = subprocess.run([sys.executable, os.path.join(HERE, "resolved_config.py"), a.kind, a.config, os.path.join(P, "resolved_config.json"), "--halo", halo], capture_output=True, text=True, timeout=300)
        if r.returncode != 0: print("resolved_config.py:", r.stdout[-300:], r.stderr[-300:], file=sys.stderr)
    append_event(run, "resume" if a.resume_from else "start", resume_from=a.resume_from, resume_step=rstep, last_update_row=lu, rows_in_updates=nrows, last_ckpt_step=steps[-1] if steps else None,
                 changed_since_first_attempt=diff, halo_head=rec["halo_git"].get("head"), crater_tree_sha256=rec.get("crater_tree_sha256"), config_sha256=rec["config_sha256"])
    print("provenance ok", P); return 0


def stop(a):
    run = os.path.abspath(a.run); lu, n = last_update(run); steps = ckpt_steps(run)
    append_event(run, "stop", rc=a.rc, why=a.why, last_update_row=lu, rows_in_updates=n, last_ckpt_step=steps[-1] if steps else None)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("run"); s.add_argument("--stage", required=True); s.add_argument("--kind", default="rl"); s.add_argument("--config"); s.add_argument("--resume-from")
    s.add_argument("--halo"); s.add_argument("--crater"); s.add_argument("--seed"); s.add_argument("--data-seed"); s.add_argument("--vllm-seed"); s.add_argument("--no-resolve", dest="resolve", action="store_false")
    t = sub.add_parser("stop"); t.add_argument("run"); t.add_argument("--rc", type=int, default=0); t.add_argument("--why", default="")
    e = sub.add_parser("event"); e.add_argument("run"); e.add_argument("kind"); e.add_argument("kv", nargs="*")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "start": return start(a)
        if a.cmd == "stop": return stop(a)
        append_event(a.run, a.kind, **dict(x.split("=", 1) for x in a.kv if "=" in x)); return 0
    except Exception as ex:
        print(f"provenance {a.cmd} failed (best effort, stage continues): {type(ex).__name__}: {ex}", file=sys.stderr); return 0


if __name__ == "__main__": sys.exit(main())
