#!/usr/bin/env python3
""" ONE record per stage -> RUN_DIR/profile/stage.json (merged if it exists). Stdlib only, best effort.
    python3 tools/profiling/stage_record.py RUN_DIR [--t-start EPOCH] [--gpus N] [--rate 4.75] [--upload-s S] [--label L] [--set key=value ...]
Fields: model_load_s (HF tqdm 'Loading checkpoint shards' elapsed in the trainer log, else null), vllm_model_load_s + vllm_weights_gib (vllm.log 'Model loading took X GiB and Y seconds'),
vllm_start_s / prestep_s / trainer_wall_s (RUN/phase_times.json, written by train_stage.sh), upload_s (given, or measured.json of the upload), total_s (now - t_start), cost_line + usd
(the SAME writer as modal_session.cost_line: GPU-seconds = total_s x gpus x rate). Unknown = null."""
import argparse, glob, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))


def jread(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return {}


def trainer_model_load_s(run):
    best = None
    for p in glob.glob(os.path.join(run, "*.log")):
        if os.path.basename(p) == "vllm.log": continue
        for line in open(p, errors="ignore"):
            if "Loading checkpoint shards" in line and "100%" in line:
                m = re.findall(r"\[(?:(\d+):)?(\d+):(\d+)<", line)
                if m: h, mi, s = m[-1]; best = int(h or 0) * 3600 + int(mi) * 60 + int(s)
    return best


def vllm_load(run):
    try: txt = open(os.path.join(run, "vllm.log"), errors="ignore").read()
    except OSError: return None, None
    m = re.findall(r"(?:Model loading|Loading weights) took ([\d.]+) GiB(?: and ([\d.]+) seconds)?", txt)
    if not m: m2 = re.findall(r"Loading weights took ([\d.]+) seconds", txt); return (float(m2[-1]), None) if m2 else (None, None)
    gib, s = m[-1]; return (float(s) if s else None), float(gib)


def build(run, t_start=None, gpus=1, rate=4.75, upload_s=None, label=None, extra=None):
    pt = jread(os.path.join(run, "phase_times.json")) or jread(os.path.join(run, "run", "phase_times.json")); vs, gib = vllm_load(run) if os.path.exists(os.path.join(run, "vllm.log")) else vllm_load(os.path.join(run, "run"))
    total = round(time.time() - t_start, 1) if t_start else None
    rec = {"stage": label or os.path.basename(run.rstrip("/")), "utc": time.strftime("%FT%TZ", time.gmtime()), "model_load_s": trainer_model_load_s(run), "vllm_model_load_s": vs, "vllm_weights_gib": gib,
           "vllm_start_s": pt.get("vllm_start_s"), "prestep_s": pt.get("prestep_s"), "trainer_wall_s": pt.get("trainer_wall_s"), "upload_s": upload_s, "total_s": total, "gpus": gpus, "rate_usd_per_gpu_h": rate}
    if total is None and pt: rec["total_s"] = round(sum(pt.get(k) or 0 for k in ("prestep_s", "vllm_start_s", "trainer_wall_s")), 1); rec["total_note"] = "sum of phase_times.json parts (no t_start)"
    if rec["total_s"]:
        try:
            import modal_session   # the one COST LINE writer (stdlib only)
            rec["cost_line"] = modal_session.cost_line(rec["total_s"], rate, gpus, label=rec["stage"]); rec["usd"] = round(rec["total_s"] / 3600 * rate * gpus, 3)
        except Exception as e: rec["cost_line_error"] = repr(e)[:120]
    rec.update(extra or {}); return rec


def write(run, rec):
    d = os.path.join(run, "profile"); os.makedirs(d, exist_ok=True); p = os.path.join(d, "stage.json"); old = jread(p)
    old.update({k: v for k, v in rec.items() if v is not None or k not in old}); tmp = p + ".tmp"; json.dump(old, open(tmp, "w"), indent=1, sort_keys=True); os.replace(tmp, p); return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run_dir"); ap.add_argument("--t-start", type=float)
    ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--rate", type=float, default=4.75); ap.add_argument("--upload-s", type=float); ap.add_argument("--label"); ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    if os.environ.get("CRATER_PROFILE", "1") == "0": return 0
    ex = {k: (float(v) if re.fullmatch(r"-?[\d.]+", v) else v) for k, _, v in (s.partition("=") for s in a.set)}
    try: p = write(os.path.abspath(a.run_dir), build(os.path.abspath(a.run_dir), a.t_start, a.gpus, a.rate, a.upload_s, a.label, ex)); print(f"[profile] stage record {p}")
    except Exception as e: print(f"[profile] stage record failed (ignored): {e!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
