#!/usr/bin/env python3
""" launch pre-step of every training stage (CPU, stdlib, writes only under --run-dir/provenance). Halo has NO resolved-config dump key,
so this is the config dump: it copies the yaml, records versions, sha256 of the training files and the code snapshot manifest.
  python3 tools/prestep.py --stage T2_sft --run-dir DIR --config FILE.yaml [--files F ...] [--no-snapshot] [--snapshot-out DIR]
Writes DIR/provenance/: config.yaml (verbatim copy) + config.sha256, env.json (python, pip freeze head, nvidia-smi, selected env vars, host, UTC),
datasets.sha256 (sha256sum format, one line per --files path; refuses a missing file), snapshot.json (manifest path + sha256 of snapshot_code.py's manifest.json),
PRESTEP_OK. Exit 0 only if everything was written."""
import argparse, datetime, hashlib, json, os, platform, shutil, socket, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "HALO_PERSAMPLE_LOG", "HALO_RUN_ID", "PYTORCH_CUDA_ALLOC_CONF", "VLLM_USE_FLASHINFER_SAMPLER", "CRATER_QUEUE_STAGE", "CRATER_QUEUE_ATTEMPT")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def run(cmd, timeout=60):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e: return f"unavailable: {type(e).__name__}"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--run-dir", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--no-snapshot", action="store_true"); ap.add_argument("--snapshot-out")
    a = ap.parse_args(argv)
    P = os.path.join(a.run_dir, "provenance"); os.makedirs(P, exist_ok=True)
    for f in a.files:
        if not os.path.isfile(f): print(f"PRESTEP FAIL: training file missing: {f}", file=sys.stderr); return 2
    shutil.copyfile(a.config, os.path.join(P, "config.yaml")); open(os.path.join(P, "config.sha256"), "w").write(sha256_file(a.config) + "  config.yaml\n")
    freeze = run([sys.executable, "-m", "pip", "freeze"]).splitlines()
    json.dump({"stage": a.stage, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "host": socket.gethostname(), "python": sys.version, "platform": platform.platform(),
               "env": {k: os.environ.get(k) for k in ENV_KEYS}, "pip_freeze_n": len(freeze), "pip_freeze": freeze,
               "pip_key_versions": [l for l in freeze if l.split("==")[0].lower() in ("torch", "transformers", "vllm", "mistral_common", "tokenizers", "flash_attn", "ray", "halo")],
               "nvidia_smi": run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]), "cwd": os.getcwd()}, open(os.path.join(P, "env.json"), "w"), indent=1)
    with open(os.path.join(P, "datasets.sha256"), "w") as f:
        for p in a.files: f.write(f"{sha256_file(p)}  {os.path.abspath(p)}\n")
    if not a.no_snapshot:
        out = a.snapshot_out or os.path.join(P, "snapshot")
        r = subprocess.run([sys.executable, os.path.join(HERE, "snapshot_code.py"), "--out-root", out, "--no-pip"], capture_output=True, text=True)
        if r.returncode != 0: print("PRESTEP FAIL: snapshot_code.py exit", r.returncode, r.stderr[-500:], file=sys.stderr); return 3
        runs = sorted(d for d in os.listdir(out) if os.path.exists(os.path.join(out, d, "SNAPSHOT_OK")))
        if not runs: print("PRESTEP FAIL: no SNAPSHOT_OK", file=sys.stderr); return 3
        man = os.path.join(out, runs[-1], "manifest.json")
        json.dump({"manifest": man, "manifest_sha256": sha256_file(man), "stdout_tail": r.stdout[-300:]}, open(os.path.join(P, "snapshot.json"), "w"), indent=1)
    open(os.path.join(P, "PRESTEP_OK"), "w").write("ok\n"); print("prestep ok", P); return 0


if __name__ == "__main__": sys.exit(main())
