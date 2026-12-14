#!/usr/bin/env python3
""" reads RUN/profile/{updates.jsonl, sampler.csv, stage.json} of one or more stage dirs -> a compact table on stdout and RUN/profile/bottleneck.json
(or --out for several runs). Stdlib only.
    python3 tools/profiling/summarize.py RUN_DIR [RUN_DIR ...] [--out bottleneck.json] [--skip 1]
bottleneck.json = {"schema": 1, "stages": {stage: row}}; a row carries the SHARES the cost table needs (same buckets as the generation / optimizer / saves / idle rows of a cost breakdown):
  wall_s (denominator: stage total_s, else trainer_wall_s, else sum of update walls + saves), shares {generation, weight_sync, train_compute, optimizer (part of train_compute), saves, startup, idle_other},
  steady_update_s (mean wall of updates after --skip), gpu {i: {util_mean, util_max, mem_peak_mib, mem_total_mib, power_mean_w}}, vllm {running_mean, waiting_mean, waiting_max, cache_max_pct, ttft_mean_s, gen_tok_s, prompt_tok_s},
  tokens {reply_tokens_per_s, moves_per_s}, cost {usd, cost_line}. idle_other = what no timer holds (unaccounted, log, saves not measured, gaps between updates)."""
import argparse, csv, json, os, sys


def jread(p, d=None):
    try: return json.load(open(p))
    except (OSError, ValueError): return d


def num(x):
    try: v = float(x); return v if v == v else None
    except (TypeError, ValueError): return None


def mean(xs): xs = [x for x in xs if x is not None]; return sum(xs) / len(xs) if xs else None
def r(x, n=3): return None if x is None else round(x, n)


def load_updates(p):
    out = []
    if os.path.exists(p):
        for line in open(p):
            try: out.append(json.loads(line))
            except ValueError: pass
    return out


def load_sampler(p):
    return [{k: num(v) for k, v in row.items() if k != "utc"} for row in csv.DictReader(open(p))] if os.path.exists(p) else []


def summarize_sampler(rows):
    out = {"rows": len(rows), "span_s": None, "gpu": {}, "vllm": None, "cpu_pct_mean": None, "ram_used_peak_mb": None, "disk_used_gb_end": None}
    if not rows: return out
    ts = [x["t"] for x in rows if x.get("t") is not None]; out["span_s"] = r(max(ts) - min(ts), 1) if len(ts) > 1 else 0.0
    out["cpu_pct_mean"] = r(mean([x.get("cpu_pct") for x in rows]), 1); out["ram_used_peak_mb"] = max([x["ram_used_mb"] for x in rows if x.get("ram_used_mb") is not None] or [None], key=lambda v: -1 if v is None else v)
    out["disk_used_gb_end"] = rows[-1].get("disk_used_gb")
    for i in sorted({int(k[3:].split("_")[0]) for k in rows[0] if k.startswith("gpu") and k.endswith("_util")}):
        c = lambda f: [x.get(f"gpu{i}_{f}") for x in rows]
        out["gpu"][str(i)] = {"util_mean": r(mean(c("util")), 1), "util_max": max([v for v in c("util") if v is not None] or [None], key=lambda v: -1 if v is None else v), "mem_peak_mib": max([v for v in c("mem_used_mib") if v is not None] or [None], key=lambda v: -1 if v is None else v),
                              "mem_total_mib": next((v for v in c("mem_total_mib") if v is not None), None), "power_mean_w": r(mean(c("power_w")), 1)}
    if any(x.get("vllm_running") is not None or x.get("vllm_gen_tokens_total") is not None for x in rows):
        v = [x for x in rows if x.get("vllm_gen_tokens_total") is not None]; d = lambda k: (v[-1][k] - v[0][k]) if len(v) > 1 and v[-1].get(k) is not None and v[0].get(k) is not None else None
        dt = (v[-1]["t"] - v[0]["t"]) if len(v) > 1 else None; dc = d("vllm_ttft_count")
        out["vllm"] = {"running_mean": r(mean([x.get("vllm_running") for x in rows]), 2), "waiting_mean": r(mean([x.get("vllm_waiting") for x in rows]), 2),
                       "waiting_max": max([x["vllm_waiting"] for x in rows if x.get("vllm_waiting") is not None] or [None], key=lambda a: -1 if a is None else a),
                       "cache_max_pct": r(100 * max([x["vllm_cache_pct"] for x in rows if x.get("vllm_cache_pct") is not None] or [0]), 1),
                       "ttft_mean_s": r(d("vllm_ttft_sum") / dc, 4) if dc else None, "gen_tok_s": r(d("vllm_gen_tokens_total") / dt, 1) if dt else None,
                       "prompt_tok_s": r(d("vllm_prompt_tokens_total") / dt, 1) if dt and d("vllm_prompt_tokens_total") is not None else None}
    return out


def summarize_run(run, skip=1):
    prof = os.path.join(run, "profile"); st = jread(os.path.join(prof, "stage.json"), {}) or {}; ups = load_updates(os.path.join(prof, "updates.jsonl")); smp = summarize_sampler(load_sampler(os.path.join(prof, "sampler.csv")))
    name = st.get("stage") or os.path.basename(os.path.abspath(run).rstrip("/"))
    S = lambda key: sum(u.get(key) or 0.0 for u in ups); G = lambda g: sum(((u.get("group_s") or {}).get(g)) or 0.0 for u in ups)
    walls = [u["wall_s"] for u in ups if u.get("wall_s") is not None]; saves = S("save_s_est") + S("fullstate_save_s_est")
    startup = sum(st.get(k) or 0.0 for k in ("prestep_s", "vllm_start_s"))
    D = st.get("total_s") or ((st.get("trainer_wall_s") or 0) + startup if st.get("trainer_wall_s") else None) or (sum(walls) + saves) or None
    gen, sync, build, score, lossf, back, opt = (G(k) for k in ("generation", "weight_sync", "build", "score_fwd", "loss_fwd", "backward", "optimizer"))
    train = build + score + lossf + back + opt; known = gen + sync + train + saves + startup
    sec = {"generation": gen, "weight_sync": sync, "train_compute": train, "optimizer": opt, "saves": saves, "startup": startup, "idle_other": max(0.0, (D or 0) - known)}
    steady = walls[skip:] if len(walls) > skip else walls
    roll = sum(u.get("generation_s") or 0.0 for u in ups); rt = sum(u.get("reply_tokens") or 0 for u in ups); mv = sum(u.get("moves_or_answers") or 0 for u in ups)
    row = {"stage": name, "run_dir": os.path.abspath(run), "updates": len(ups), "wall_s": r(D, 1), "seconds": {k: r(v, 1) for k, v in sec.items()}, "shares": {k: r(v / D, 4) for k, v in sec.items()} if D else None,
           "phase_measured": any(u.get("phase_s") for u in ups), "saves_are_mtime_estimates": True, "first_update_s": walls[0] if walls else None, "steady_update_s": r(mean(steady), 2),
           "tokens": {"reply_tokens_per_s": r(rt / roll, 1) if roll else None, "moves_per_s": r(mv / roll, 3) if roll else None, "prompt_tokens_vllm": S("prompt_tokens_vllm") or None},
           "stage_record": {k: st.get(k) for k in ("model_load_s", "vllm_model_load_s", "vllm_start_s", "prestep_s", "trainer_wall_s", "upload_s", "total_s")}, "gpu": smp["gpu"], "vllm": smp["vllm"],
           "host": {"cpu_pct_mean": smp["cpu_pct_mean"], "ram_used_peak_mb": smp["ram_used_peak_mb"], "disk_used_gb_end": smp["disk_used_gb_end"], "sampler_rows": smp["rows"]},
           "cost": {"usd": st.get("usd"), "cost_line": st.get("cost_line")}}
    return row


def table(rows):
    L = []
    for x in rows:
        sh = x["shares"] or {}; pc = lambda k: f"{100 * sh[k]:5.1f}%" if k in sh else "   n/a"
        L.append(f"{x['stage']}: {x['updates']} updates, wall {x['wall_s']} s, steady update {x['steady_update_s']} s" + ("" if x["phase_measured"] else " (no phase_time keys: set log_phase_times: true)"))
        L.append(f"  share of wall: generation {pc('generation')} | weight_sync {pc('weight_sync')} | train_compute {pc('train_compute')} (optimizer {pc('optimizer')}) | saves~ {pc('saves')} | startup {pc('startup')} | idle/other {pc('idle_other')}")
        L.append("  GPU: " + ("; ".join(f"gpu{i} util {g['util_mean']}% (max {g['util_max']}), peak mem {g['mem_peak_mib']}/{g['mem_total_mib']} MiB" for i, g in x["gpu"].items()) or "no nvidia-smi samples"))
        v = x["vllm"]; L.append("  vLLM: " + (f"running {v['running_mean']}, waiting mean {v['waiting_mean']} max {v['waiting_max']}, KV max {v['cache_max_pct']}%, TTFT {v['ttft_mean_s']} s, {v['gen_tok_s']} gen tok/s" if v else "no /metrics samples"))
        t = x["tokens"]; L.append(f"  rollout: {t['reply_tokens_per_s']} reply tok/s, {t['moves_per_s']} moves-or-answers/s;  host CPU {x['host']['cpu_pct_mean']}%, RAM peak {x['host']['ram_used_peak_mb']} MB")
        if x["cost"]["cost_line"]: L.append("  " + x["cost"]["cost_line"])
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run_dirs", nargs="+"); ap.add_argument("--out"); ap.add_argument("--skip", type=int, default=1)
    a = ap.parse_args(argv); rows = [summarize_run(d, a.skip) for d in a.run_dirs]; out = a.out or os.path.join(a.run_dirs[0], "profile", "bottleneck.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump({"schema": 1, "stages": {x["stage"]: x for x in rows}}, open(out, "w"), indent=1)
    print(table(rows)); print(f"[profile] bottleneck.json -> {out}"); return 0


if __name__ == "__main__":
    sys.exit(main())
