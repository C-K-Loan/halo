#!/usr/bin/env python3
""" per-update profile rows, built POST HOC from what Halo already wrote. Nothing is added to the trainer step.
    python3 tools/profiling/update_rows.py RUN_DIR [--out RUN_DIR/profile/updates.jsonl] [--sampler RUN_DIR/profile/sampler.csv]
Sources (all read-only):
  RUN/ckpt/updates.jsonl         Halo run table (HALO_PERSAMPLE_LOG=1, set by train_stage.sh): one row per update, 'metrics' = the logged dict
                                 (step_time_seconds, phase_time/<phase>_s from log_phase_times, async/*, episode/*, moves_*, step_tokens_per_second, peak_allocated_gb, perf/*_ms when env crater_timed)
  RUN/{train,attempt_*,stage,vllm-free}.log  fallback when the table is missing: stdout dict lines that carry step_time_seconds (same keys; update = line order)
  RUN/ckpt/persample/upd-N.jsonl (or persample.jsonl.gz)  per reply row: reply_tokens, episode, invalid -> reply tokens, episodes, answers/moves per update
  mtimes of those shards and of RUN/ckpt/checkpoint-N/*   ESTIMATE of save seconds (weights save = newest weights file - persample shard; full state = newest optimizer file - weights)
  RUN/profile/sampler.csv        vLLM token counters and GPU util inside the update's window (prompt tokens, incl. opponent calls)
Row = {update, wall_s, phase_s{...}, shares, generation_s (= phase rollout: generation + opponent + grading, they overlap inside it), opponent_call_s_per_episode (needs env profile_timers),
reward_ms_per_episode (needs crater_timed), tokens, tokens/s, moves or answers per s, save_s_est, fullstate_save_s_est, ...}. A key that Halo/env does not emit is null, never invented."""
import argparse, ast, csv, glob, gzip, json, os, re, sys

PHASES = ["rollout", "sync", "build", "no_grad", "no_grad_ref", "loss_forward", "micro_step", "post_backward_finish", "reduce", "optimizer", "log_emit", "unaccounted"]
GROUPS = {"generation": ["rollout"], "weight_sync": ["sync"], "build": ["build"], "score_fwd": ["no_grad", "no_grad_ref"], "loss_fwd": ["loss_forward"],
          "backward": ["micro_step", "post_backward_finish"], "optimizer": ["optimizer", "reduce"], "log": ["log_emit"], "unaccounted": ["unaccounted"]}
WEIGHT_PAT = ("*.safetensors", "pytorch_model*.bin")
STATE_PAT = ("optimizer*", "*optim*", "rng_state*", "scheduler*")


def f(x):
    try: v = float(x)
    except (TypeError, ValueError): return None
    return v if v == v else None


def read_halo_table(run):
    p = os.path.join(run, "ckpt", "updates.jsonl"); out = []
    if os.path.exists(p):
        for line in open(p, errors="ignore"):
            try: r = json.loads(line)
            except ValueError: continue
            m = dict(r.get("metrics") or {}); m.update({k: v for k, v in r.items() if k not in ("metrics",) and f(v) is not None}); out.append((int(r.get("update", len(out) + 1)), m))
    return out


def read_log_rows(run):
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "*.log"))):
        if os.path.basename(p) in ("vllm.log",): continue
        for line in open(p, errors="ignore"):
            if "step_time" not in line: continue
            m = re.search(r"\{.*\}", line)
            if not m: continue
            try: d = ast.literal_eval(m.group(0))
            except Exception: continue
            if isinstance(d, dict) and ("step_time_seconds" in d or "step_time" in d): rows.append({k: f(v) for k, v in d.items() if f(v) is not None})
    return [(i + 1, m) for i, m in enumerate(rows)]


def read_persample(run):
    """{update: {rows, episodes, reply_tokens, invalid, mtime}} from shards, else from the merged file (no mtime)."""
    d = os.path.join(run, "ckpt", "persample"); out = {}
    def add(u, r, mt):
        o = out.setdefault(u, {"rows": 0, "eps": set(), "reply_tokens": 0, "invalid": 0, "mtime": mt})
        o["rows"] += 1; o["eps"].add(r.get("episode")); o["reply_tokens"] += int(r.get("reply_tokens") or 0); o["invalid"] += int(bool(r.get("invalid")))
    for p in sorted(glob.glob(os.path.join(d, "upd-*.jsonl"))):
        m = re.search(r"upd-(\d+)(?:\.rank\d+)?\.jsonl$", p)
        if not m: continue
        for line in open(p, errors="ignore"):
            try: add(int(m.group(1)), json.loads(line), os.path.getmtime(p))
            except ValueError: continue
    if not out:
        for p in glob.glob(os.path.join(run, "ckpt", "persample.jsonl*")):
            if not p.endswith((".jsonl", ".gz")): continue
            try:
                for line in (gzip.open(p, "rt", errors="ignore") if p.endswith(".gz") else open(p, errors="ignore")):
                    try: r = json.loads(line)
                    except ValueError: continue
                    add(int(r.get("update", 0)), r, None)
            except OSError: pass
    for o in out.values(): o["episodes"] = len(o.pop("eps"))
    return out


def save_estimates(run, update, t_end):
    """(weights_save_s, fullstate_extra_s) from file mtimes of checkpoint-<update>, relative to the update's persample shard mtime. None when not saved/unknown. An ESTIMATE."""
    d = os.path.join(run, "ckpt", f"checkpoint-{update}")
    if not os.path.isdir(d) or t_end is None: return None, None
    def newest(pats):
        ts_ = [os.path.getmtime(x) for pt in pats for x in glob.glob(os.path.join(d, pt))]
        return max(ts_) if ts_ else None
    tw, ts = newest(WEIGHT_PAT), newest(STATE_PAT)
    w = round(max(0.0, tw - t_end), 2) if tw else None
    fs = round(max(0.0, ts - (tw or t_end)), 2) if ts else None
    return w, fs


def read_sampler(path):
    if not path or not os.path.exists(path): return []
    return [{k: f(v) for k, v in r.items() if k != "utc"} for r in csv.DictReader(open(path))]


def window(samples, t0, t1):
    return [s for s in samples if s.get("t") is not None and t0 is not None and t1 is not None and t0 <= s["t"] <= t1]


def build_rows(run, sampler_path=None):
    table = read_halo_table(run); src = "ckpt/updates.jsonl"
    if not table: table, src = read_log_rows(run), "stdout log dict lines"
    ps = read_persample(run); samples = read_sampler(sampler_path or os.path.join(run, "profile", "sampler.csv")); rows = []; prev_t = None; prev_roll = 0.0
    for u, m in table:
        g = lambda k: f(m.get(k))
        wall = g("step_time_seconds") if g("step_time_seconds") is not None else g("step_time")
        ph = {k: g(f"phase_time/{k}_s") for k in PHASES}; have = any(v is not None for v in ph.values())
        grp = {k: (round(sum(ph[p] or 0.0 for p in ps_), 4) if have else None) for k, ps_ in GROUPS.items()}
        p = ps.get(u, {}); t_end = p.get("mtime")
        ep_n = p.get("episodes") or None; tot = g("async/total_rollouts")
        if ep_n is None and tot is not None: ep_n = int(tot - prev_roll) or None
        prev_roll = tot if tot is not None else prev_roll
        moves = g("moves_kept") if g("moves_kept") is not None else (p.get("rows") or None)
        gen_tok = p.get("reply_tokens") or None
        if gen_tok is None and g("episode/generation_tokens") is not None and ep_n: gen_tok = round(g("episode/generation_tokens") * ep_n * (g("episode/turns") or 1.0))
        roll = grp["generation"]; w_s, fs_s = save_estimates(run, u, t_end)
        win = window(samples, prev_t, t_end); pt = vt = None; gu = {}
        if len(win) >= 2:
            d = lambda k: (win[-1].get(k) - win[0].get(k)) if win[-1].get(k) is not None and win[0].get(k) is not None else None
            pt, vt = d("vllm_prompt_tokens_total"), d("vllm_gen_tokens_total")
            for k in win[0]:
                if k.startswith("gpu") and k.endswith("_util"): gu[k[:-5]] = round(sum(s[k] for s in win if s.get(k) is not None) / len(win), 1)
        eps_s = (lambda a: a / roll if a and roll else None)
        rows.append({"update": u, "source": src, "wall_s": wall, "phase_s": ph if have else None, "group_s": grp if have else None,
                     "share": {k: round(v / wall, 4) for k, v in grp.items() if v is not None and wall} if have else None,
                     "generation_s": roll, "optimizer_s": grp["optimizer"], "weight_sync_s": grp["weight_sync"], "save_s_est": w_s, "fullstate_save_s_est": fs_s,
                     "rollout_latency_mean_s": g("async/mean_rollout_latency"), "opponent_call_s_per_episode": g("profile/opp_call_s"),
                     "reward_ms_per_episode": g("perf/env_grade_ms"), "env_step_ms_per_episode": g("perf/env_step_ms"),
                     "episodes": ep_n, "moves_or_answers": moves, "moves_collected": g("moves_collected"), "moves_dropped": g("moves_dropped_by_cut"),
                     "reply_tokens": gen_tok, "prompt_tokens_vllm": pt, "gen_tokens_vllm": vt,
                     "gen_tokens_per_s": round(gen_tok / roll, 1) if gen_tok and roll else None, "moves_per_s": round(moves / roll, 3) if moves and roll else None,
                     "train_tokens_per_s": g("step_tokens_per_second"), "peak_alloc_gb": g("peak_allocated_gb"), "gpu_util_mean": gu or None})
        if t_end: prev_t = t_end
    return rows, src


SUM_KEYS = ("wall_s", "generation_s", "optimizer_s", "weight_sync_s")


def detect_steps_per_update(run):
    """ Halo's run table and log have ONE ROW PER OPTIMIZER STEP; an update (collection) is steps_per_generation x num_iterations / gradient_accumulation_steps steps
    (self-play 2, question stage 1). Read from the run's resolved config.yaml (or the template); 1 when unknown."""
    for c in (os.path.join(run, "config.yaml"), os.path.join(run, "ckpt", "config.yaml")):
        if os.path.exists(c):
            txt = open(c, errors="ignore").read(); g = lambda k: int(m.group(1)) if (m := re.search(r"^%s:\s*(\d+)" % k, txt, re.M)) else 1
            return max(1, g("steps_per_generation") * g("num_iterations") // max(1, g("gradient_accumulation_steps")))
    return 1


def merge_steps(rows, spu):
    """Group consecutive optimizer-step rows into update rows: times and phase seconds are SUMMED, peak memory maxed, the collection fields (episodes, moves, reply tokens,
    sampler windows) come from the first row that has them, rates are recomputed. update = 1, 2, ... (collections)."""
    if spu <= 1: return rows
    out = []
    for i in range(0, len(rows), spu):
        grp = rows[i:i + spu]; r = {}
        for k in grp[0]:
            vals = [g.get(k) for g in grp]
            if k == "update": r[k] = i // spu + 1
            elif k in SUM_KEYS: nz = [v for v in vals if v is not None]; r[k] = round(sum(nz), 4) if nz else None
            elif k in ("phase_s", "group_s"):
                ds = [v for v in vals if v]; r[k] = {s: round(sum(d.get(s) or 0.0 for d in ds), 4) for s in ds[0]} if ds else None
            elif k == "peak_alloc_gb": nz = [v for v in vals if v is not None]; r[k] = max(nz) if nz else None
            else: r[k] = next((v for v in vals if v is not None), None)
        if r.get("group_s") and r.get("wall_s"): r["share"] = {k: round(v / r["wall_s"], 4) for k, v in r["group_s"].items() if v is not None}
        roll = r.get("generation_s"); gt, mv = r.get("reply_tokens"), r.get("moves_or_answers")
        r["gen_tokens_per_s"] = round(gt / roll, 1) if gt and roll else None; r["moves_per_s"] = round(mv / roll, 3) if mv and roll else None
        r["steps_per_update"] = len(grp); out.append(r)
    return out


def write_rows(rows, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        for r in rows: fh.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir"); p.add_argument("--out"); p.add_argument("--sampler"); p.add_argument("--steps-per-update", type=int, default=None, help="optimizer steps per update (default: from the run's config.yaml)")
    a = p.parse_args(argv); run = os.path.abspath(a.run_dir); out = a.out or os.path.join(run, "profile", "updates.jsonl")
    rows, src = build_rows(run, a.sampler); rows = merge_steps(rows, a.steps_per_update or detect_steps_per_update(run)); write_rows(rows, out)
    print(f"[profile] {len(rows)} update rows from {src} -> {out}"); return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
