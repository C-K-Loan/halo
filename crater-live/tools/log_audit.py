#!/usr/bin/env python3
""" log audit of ONE stage run directory (CPU, stdlib; reads only; pyarrow optional for the completions parquet). Run it on the REAL output of a smoke / a stage:
    python3 tools/log_audit.py RUN_DIR [--kind sft|rl|auto] [--json OUT.json] [--expect-final] [--quiet]
Prints one PASS/FAIL/WARN/NA table (item, status, where, detail), a derived-statistics block, exits 1 if any FAIL.
 PASS = present and well-formed in THIS run.  FAIL = a required file/key/row is missing or the resume invariants are broken.  WARN = present but suspicious, or derivable only post hoc.  NA = does not apply to this stage kind.
Looks in RUN/ckpt/ (Halo's output_dir) first, then RUN/metrics/ (tools/log_export.py mirror, what copy_off ships).
Expected keys come from Halo's own writers (halo/callbacks/run_tables.py, trainers/grpo/environmental/persample_rows.py, callbacks/efficiency.py, agent-docs/training-methods/async-grpo/monitoring.md) and our envs
(crater_q/halo_env.py, crater_p1/halo_env.py); a key Halo does not emit in this version shows up here as FAIL on the smoke, which is the point."""
import argparse, collections, glob, gzip, json, math, os, re, statistics, sys

BASE_REV = "6f9c4b12a95b139af68670a6713616b757923735"
ROWS = []


def add(group, item, status, where, detail=""):
    ROWS.append((group, item, status, where, str(detail)[:170]))


def jl(path):
    out = []
    if not path: return out
    op = gzip.open if path.endswith(".gz") else open
    try:
        with op(path, "rt", errors="ignore") as f:
            for line in f:
                if line.strip():
                    try: out.append(json.loads(line))
                    except ValueError: out.append({"__bad__": line[:80]})
    except OSError: pass
    return out


def first(*paths):
    for p in paths:
        if p and os.path.exists(p): return p
    return None


def num(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pct(vals, q):
    v = sorted(vals)
    if not v: return None
    k = (len(v) - 1) * q / 100; lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def yaml_scalars(path):
    kv = {}
    try:
        for line in open(path, errors="ignore"):
            m = re.match(r"^([A-Za-z_]\w*):\s*(.*?)\s*(#.*)?$", line.rstrip("\n"))
            if m and m.group(2) and not m.group(2).startswith(("[", "{")): kv[m.group(1)] = m.group(2).strip("\"'")
    except OSError: pass
    return kv


def load(run):
    L = {"run": run, "ck": os.path.join(run, "ckpt"), "mx": os.path.join(run, "metrics")}
    up = first(os.path.join(L["ck"], "updates.jsonl"), os.path.join(L["mx"], "updates.jsonl"))
    L["updates_path"], L["updates"] = up, jl(up)
    shards = {}
    sd = os.path.join(L["ck"], "persample")
    if os.path.isdir(sd):
        for n in os.listdir(sd):
            m = re.match(r"upd-(\d+)(?:\.rank(\d+))?\.jsonl$", n)
            if m: shards.setdefault(int(m.group(1)), []).append(os.path.join(sd, n))
        L["persample_where"] = "ckpt/persample/upd-*.jsonl"
    L["shards"] = shards
    rows = {}
    for u, ps in shards.items():
        for p in ps: rows.setdefault(u, []).extend(jl(p))
    if not rows:                                   # fall back: merged file(s)
        merged = sorted(glob.glob(os.path.join(L["ck"], "persample.jsonl*")) + glob.glob(os.path.join(L["mx"], "persample*.jsonl")))
        for p in merged:
            for r in jl(p):
                if isinstance(r.get("update"), int): rows.setdefault(r["update"], []).append(r)
        L["persample_where"] = "persample.jsonl*" if merged else None
    L["ps"] = rows
    L["events"] = jl(os.path.join(run, "events.jsonl"))
    L["prov"] = os.path.join(run, "provenance")
    cfg = first(os.path.join(L["prov"], "config.yaml"), os.path.join(run, "config.yaml"))
    L["cfg_path"], L["cfg"] = cfg, (yaml_scalars(cfg) if cfg else {})
    gp = first(os.path.join(run, "p1_games.jsonl"))
    L["games"] = jl(gp)
    return L


def kind_of(L, forced):
    if forced != "auto": return forced
    c = L["cfg"]
    if "environment_type" in c: return "rl"
    if "num_train_epochs" in c or "assistant_message_template" in c or "train_on_completions_only" in c: return "sft"
    u = L["updates"]
    return "rl" if u and any(k.startswith(("episode/", "sampling/")) for k in (u[0].get("metrics") or {})) else "sft"


def mkeys(updates):
    ks = collections.Counter()
    for r in updates:
        for k in (r.get("metrics") or {}): ks[k] += 1
        for k, v in r.items():
            if k != "metrics" and num(v): ks[k] += 1
    return ks


def has_key(ks, pattern, n):
    """(found keys, coverage of rows) for a literal key or a regex when pattern starts with ~"""
    if pattern.startswith("~"): ms = [k for k in ks if re.search(pattern[1:], k)]
    else: ms = [pattern] if pattern in ks else []
    return ms, (max((ks[k] for k in ms), default=0) / n if n else 0)


# --------------------------------------------------------------------------------------------- the checks
def check_provenance(L, kind, expect_final):
    P, run = L["prov"], L["run"]
    ex = lambda *p: os.path.exists(os.path.join(P, *p))
    add("RUN", "config as given (+sha)", "PASS" if ex("config.yaml") and ex("config.sha256") else "FAIL", "provenance/config.yaml, config.sha256", "tools/prestep.py")
    rc = os.path.join(P, "resolved_config.json")
    if not os.path.exists(rc): add("RUN", "config RESOLVED (defaults incl.)", "FAIL", "provenance/resolved_config.json", "missing: tools/resolved_config.py did not run")
    else:
        try:
            d = json.load(open(rc)); n = sum(len(v) for v in (d.get("resolved") or {}).values())
            add("RUN", "config RESOLVED (defaults incl.)", "PASS" if "error" not in d and n > 50 else "FAIL", "provenance/resolved_config.json", d.get("error") or f"{n} fields in {len(d.get('resolved', {}))} dataclasses")
        except ValueError: add("RUN", "config RESOLVED (defaults incl.)", "FAIL", "provenance/resolved_config.json", "unparsable")
    rp = os.path.join(P, "run_provenance.json"); R = {}
    try: R = json.load(open(rp))
    except (OSError, ValueError): pass
    h = (R.get("halo_git") or {})
    add("RUN", "code: halo-private git sha", "PASS" if re.fullmatch(r"[0-9a-f]{40}", h.get("head") or "") else "FAIL", "provenance/run_provenance.json halo_git.head", f"{(h.get('head') or '')[:12]} dirty_files={h.get('dirty_files')} diff_sha={str(h.get('diff_sha256'))[:10]}")
    add("RUN", "code: crater tree sha256", "PASS" if re.fullmatch(r"[0-9a-f]{64}", R.get("crater_tree_sha256") or "") else "FAIL", "run_provenance.json crater_tree_sha256", f"{R.get('crater_tree_files')} files")
    snap = os.path.join(P, "snapshot.json")
    add("RUN", "code snapshot (tar + manifest sha)", "PASS" if os.path.exists(snap) else "WARN", "provenance/snapshot.json", "prestep.py (absent with --no-snapshot)")
    data = R.get("data") or {}; miss = [k for k, v in data.items() if v.get("missing")]
    add("RUN", "data file sha256 (train files, eval manifest, seeds.yaml)", "PASS" if data and not miss and ex("datasets.sha256") else "FAIL", "run_provenance.json data, datasets.sha256", f"{len(data)} hashed; missing {[os.path.basename(m) for m in miss][:3]}")
    m = R.get("model") or {}; cfg = L["cfg"]
    rev = cfg.get("model_revision")
    if (cfg.get("model_name_or_path") or "").startswith("mistralai/"):
        add("RUN", "model revision", "PASS" if rev == BASE_REV else "FAIL", "config model_revision", rev)
    else:
        add("RUN", "model revision (parent weights path)", "PASS" if m.get("parent_path") or os.path.exists(os.path.join(run, "PARENT_PATH")) else "FAIL", "PARENT_PATH, run_provenance.json model", m.get("parent_path"))
    s = R.get("seeds") or {}
    ok = s.get("seed") == "20261212" and s.get("data_seed") == "20261213" and (kind != "rl" or s.get("vllm_seed") == "20261214") and bool(s.get("seeds_yaml_sha256"))
    add("RUN", "seeds (+ seeds.yaml sha)", "PASS" if ok else "FAIL", "run_provenance.json seeds", s)
    tf = os.path.join(P, "pip_freeze_trainer.txt"); vf = os.path.join(P, "pip_freeze_vllm.txt")
    envj = os.path.join(P, "env.json")
    add("RUN", "pip freeze trainer env", "PASS" if (os.path.exists(tf) and os.path.getsize(tf) > 100) or ex("env.json") else "FAIL", "provenance/pip_freeze_trainer.txt, env.json", "")
    if kind == "rl": add("RUN", "pip freeze vLLM env", "PASS" if os.path.exists(vf) else ("WARN" if R.get("python_vllm") in (None, R.get("python_trainer")) else "FAIL"), "provenance/pip_freeze_vllm.txt", f"vllm python={R.get('python_vllm')} (same env as trainer when equal)")
    else: add("RUN", "pip freeze vLLM env", "NA", "", "SFT has no vLLM")
    hw = R.get("hardware") or {}
    add("RUN", "hardware (nvidia-smi -L, driver, CUDA, cpu, ram)", "PASS" if hw.get("nvidia_smi_L") and hw.get("driver") and hw.get("cpu_model") and hw.get("mem_total") else "FAIL", "run_provenance.json hardware", (hw.get("nvidia_smi_L") or ["-"])[0][:60])
    # events
    ev = L["events"]; kinds = collections.Counter(e.get("event") for e in ev)
    add("RUN", "events.jsonl start/resume/stop", "PASS" if kinds["start"] + kinds["resume"] >= 1 and (kinds["stop"] >= 1 or not expect_final) else "FAIL", "events.jsonl", dict(kinds))
    bad = [e for e in ev if e.get("event") == "resume" and not isinstance(e.get("resume_step"), int)]
    add("RUN", "every resume logged with step", "FAIL" if bad else ("PASS" if kinds["resume"] else "NA"), "events.jsonl resume.resume_step", f"{kinds['resume']} resume(s), {kinds['previous_attempt_no_stop']} attempt(s) ended without stop (kill/preempt)")
    add("RUN", "STOP reports", "PASS" if glob.glob(os.path.join(run, "STOP*")) else "NA", "STOP_REPORT*", "files present" if glob.glob(os.path.join(run, "STOP*")) else "none written (none needed)")
    add("RUN", "phase / wall times", "PASS" if os.path.exists(os.path.join(run, "phase_times.json")) else ("WARN" if not expect_final else "FAIL"), "phase_times.json", "written at the end of train_stage.sh")
    rt = (L["cfg"].get("report_to") or "").lower()
    ext = [d for d in ("wandb", "tensorboard", "runs", "mlruns") if os.path.isdir(os.path.join(run, d)) or os.path.isdir(os.path.join(L["ck"], d))]
    add("RUN", "no external tracker", ("PASS" if L["cfg"] else "WARN") if rt in ("none", "[]", "") and not ext else "FAIL", "config report_to", f"report_to={rt!r} dirs={ext}")


def check_updates(L, kind, expect_final):
    U = L["updates"]; n = len(U); ks = mkeys(U); where = "ckpt/updates.jsonl"
    if not n:
        for it in ("update rows", "step", "wall time", "lr", "loss", "grad norm pre/post clip", "tokens", "GPU memory peak"): add("PER UPDATE", it, "FAIL", where, "no rows (HALO_PERSAMPLE_LOG=1 and logging_steps 1?)")
        return
    nums = [r.get("update") for r in U]
    bad = [r for r in U if "__bad__" in r]
    dup = n - len(set(nums)); mx = max(x for x in nums if isinstance(x, int)); gaps = sorted(set(range(1, mx + 1)) - set(nums))
    ms = L["cfg"].get("max_steps")
    fin = os.path.exists(os.path.join(L["run"], "FINAL_PATH")) or expect_final
    short = bool(fin and ms and mx != int(ms))
    add("PER UPDATE", "step (update) continuity 1..N, no gap, no dup", "FAIL" if bad or dup or gaps or short else "PASS", where + " update", f"rows={n} max={mx} dup={dup} gaps={gaps[:5]} bad={len(bad)}" + (f" max_steps={ms}" if short else ""))
    def need(item, pat, cover=0.95, status_missing="FAIL", src=where):
        found, cov = has_key(ks, pat, n)
        add("PER UPDATE", item, "PASS" if found and cov >= cover else ("WARN" if found else status_missing), f"{src} {pat}", f"{found[:3]} coverage {cov:.0%}")
    need("wall time per update", "step_time_seconds")
    need("learning rate", "lr")
    need("loss", "loss")
    need("grad norm BEFORE clipping", "grad_norm_pre_clip")
    need("grad norm after clip (clipped = pre > post)", "grad_norm_post_clip")
    clipped = sum(1 for r in U if num(r.get("grad_norm_pre_clip")) and num(r.get("grad_norm_post_clip")) and r["grad_norm_pre_clip"] > r["grad_norm_post_clip"] + 1e-9)
    add("PER UPDATE", "clipped flag (derived)", "PASS" if mkeys(U).get("grad_norm_post_clip") else "FAIL", "pre > post", f"{clipped}/{n} updates clipped at max_grad_norm={L['cfg'].get('max_grad_norm')}")
    need("tokens seen (attended, cumulative)", "num_attended_tokens_seen")
    if kind == "sft": need("tokens trained on (loss tokens, cumulative)", "num_unmasked_output_tokens_seen")
    else:
        found, _ = has_key(ks, "~^(num_unmasked|loss_tokens|train_tokens)", n)
        add("PER UPDATE", "tokens trained on", "PASS" if found else "WARN", "persample reply_tokens (sum per update)", "RL: Halo logs attended tokens; loss tokens = sum of persample reply_tokens")
    need("GPU memory peak (step)", "peak_allocated_gb")
    need("GPU memory peak (run)", "training_peak_allocated_gb", 0.95, "WARN")
    need("tokens/s", "step_tokens_per_second", 0.95, "WARN")
    need("update-size probe", "update_norm_probe", 0.5, "WARN")
    # samples + seq length
    P = L["ps"]
    exp_every = int(L["cfg"].get("num_iterations", "1") or 1) if kind == "rl" else 1
    if not P: add("PER UPDATE", "samples per update (persample shard)", "FAIL", "ckpt/persample", "no persample rows (persample_log / HALO_PERSAMPLE_LOG)")
    else:
        want = [u for u in sorted(set(nums)) if isinstance(u, int) and (u - 1) % exp_every == 0]
        missing = [u for u in want if u not in P]
        orphan = [u for u in P if u > mx]
        tmp = glob.glob(os.path.join(L["ck"], "persample", "*.tmp*"))
        add("PER UPDATE", "samples per update (persample shard per update)", "FAIL" if missing else ("WARN" if orphan or tmp else "PASS"), L.get("persample_where") or "", f"shards={len(P)} missing={missing[:5]} orphan(after last row)={orphan[:3]} tmpfiles={len(tmp)} (shards every {exp_every} step(s))")
        cnt = [len(v) for v in P.values()]
        add("PER UPDATE", "samples count (rows per update)", "PASS", "persample rows", f"min {min(cnt)} median {statistics.median(cnt)} max {max(cnt)}")
        lenkey = "n_tokens" if kind == "sft" else "reply_tokens"
        vals = [r[lenkey] for v in P.values() for r in v if num(r.get(lenkey))]
        add("PER UPDATE", "sequence length stats (trained/reply tokens)", "PASS" if vals else "FAIL", f"persample {lenkey}", f"n={len(vals)} mean={statistics.mean(vals):.0f} p50={pct(vals, 50):.0f} p95={pct(vals, 95):.0f} max={max(vals)}" if vals else "")
    if kind == "sft":
        add("PER UPDATE", "prompt/total length per sample", "WARN", "num_attended_tokens_seen delta / rows", "SFT table has trained tokens per sample only; mean total length = delta(num_attended)/rows (derived)")


def check_sft(L):
    P, ks, n = L["ps"], mkeys(L["updates"]), len(L["updates"])
    rows = [r for v in P.values() for r in v]
    ok = rows and all(num(r.get("loss_mean")) and num(r.get("n_tokens")) and isinstance(r.get("sample_id"), str) for r in rows)
    add("T2", "loss on reply tokens per sample", "PASS" if ok else "FAIL", "persample loss_mean, loss_sum, n_tokens, sample_id", f"{len(rows)} rows")
    add("T2", "loss per MAP TYPE", "WARN", "persample sample_id = sha1(trained token ids)[:16]", "no map type in the SFT row: join post hoc (tokenise sft_n1_273 reply+EOS, same hash); needs the tokenizer, skipped here")
    for k in ("mean_token_accuracy", "entropy"):
        f, c = has_key(ks, k, n); add("T2", k, "PASS" if f and c > .9 else "WARN", "updates.jsonl metrics", f"coverage {c:.0%}")
    ck = sorted(int(m.group(1)) for d in glob.glob(os.path.join(L["ck"], "checkpoint-*")) if (m := re.search(r"checkpoint-(\d+)$", d)))
    steps = {r.get("update") for r in L["updates"]}
    add("T2", "loss at the checkpoints (training loss at save steps; no held-out split by design)", "PASS" if ck and all(c in steps for c in ck) else ("WARN" if not ck else "FAIL"), "updates.jsonl rows at checkpoint-N", f"checkpoints {ck[:6]}")


def check_rl(L):
    U, ks, n = L["updates"], mkeys(L["updates"]), len(L["updates"]); P = L["ps"]; cfg = L["cfg"]
    def need(item, pat, status_missing="FAIL", cover=0.9):
        f, c = has_key(ks, pat, n)
        add("RL", item, "PASS" if f and c >= cover else ("WARN" if f else status_missing), f"updates.jsonl metrics {pat}", f"{f[:3]} cov {c:.0%}")
    need("reward mean", "reward"); need("reward std (between)", "reward_std"); need("reward within-group std", "reward/within_group_std")
    add("RL", "reward min / max", "PASS" if any(num(r.get("reward")) for v in P.values() for r in v) else "FAIL", "persample reward (per episode)", "not a Halo metric: derived")
    add("RL", "advantage stats (mean/std/min/max)", "PASS" if any(num(r.get("advantage")) for v in P.values() for r in v) else "FAIL", "persample advantage + metrics advantage/net_token_mass", "derived post hoc")
    need("share invalid episodes", "sampling/invalid_episode_frac", "WARN")
    need("share cut-off (truncated)", "episode/truncation_rate")
    need("share stopped by end token", "episode/natural_termination_rate")
    need("reply length mean (tokens)", "episode/generation_tokens"); need("reply length p90", "episode/generation_tokens_p90"); need("reply length max", "episode/generation_tokens_max")
    add("RL", "reply length median, p95", "PASS" if any(num(r.get("reply_tokens")) for v in P.values() for r in v) else "FAIL", "persample reply_tokens", "derived post hoc (Halo logs mean/p90/max only)")
    need("policy loss (total loss logged)", "loss")
    beta = float(cfg.get("beta", "0") or 0)
    if beta > 0:
        need("KL term value", "kl"); add("RL", "KL share of loss (derived)", "PASS" if has_key(ks, "kl", n)[0] else "FAIL", "beta * kl / |loss|", f"beta={beta}")
    else: add("RL", "KL term value / share", "NA", "", "beta 0")
    need("entropy", "entropy", "WARN"); need("clip ratio", "~^clip_ratio/", "WARN")
    need("groups masked as all-equal (frac)", "sampling/degenerate_group_frac", "FAIL" if cfg.get("drop_degenerate_groups", "true") == "true" else "WARN")
    need("all-pass / all-fail group share", "outcome/all_pass_group_frac", "WARN"); need("advantage token mass", "advantage/net_token_mass", "WARN")
    # per-sample row keys
    rows = [r for v in P.values() for r in v]
    need_keys = ("sample_id", "episode", "group", "turn", "reward", "advantage", "reply_tokens", "invalid", "cut_off", "terminated")
    miss = [k for k in need_keys if not rows or any(k not in r for r in rows[:2000])]
    add("PER SAMPLE", "id, reward, advantage, token count, validity, cut/terminated", "FAIL" if miss or not rows else "PASS", "persample " + ",".join(need_keys), f"missing {miss}")
    dups = sum(1 for u, v in P.items() if len({r.get("sample_id") for r in v}) != len(v))
    add("PER SAMPLE", "sample_id unique within an update", "FAIL" if dups else "PASS", "persample sample_id", f"{dups} update shard(s) with duplicate ids")
    et = cfg.get("environment_type", "")
    ident = [k for k in ("seed", "game_id", "map_type") if rows and k in rows[0]]
    if et == "crater_q":
        has = rows and all("map_type" in r and "outcome" in r for r in rows[:500]) and rows and not str(rows[0].get("sample_id", "")).startswith("e")
        add("PER SAMPLE", "prompt id + family|band + outcome (T6)", "PASS" if has else "FAIL", "persample sample_id=<question id>~n, map_type=family|band, outcome", f"keys {sorted(rows[0]) if rows else []}")
    else:
        add("PER SAMPLE", "map seed / map type / seat / game id (T4,T8)", "PASS" if rows and all(k in rows[0] for k in ("seed", "map_type", "seat", "sample_id")) else "FAIL", "persample seed, map_type, seat, game_id", ident)
    add("PER SAMPLE", "parsed answer / action + finish reason + full reply", "PASS" if completions_ok(L) else "FAIL", "ckpt/completions/completions_<step>/rank*.parquet (completion, reward_details)", completions_detail(L))
    # resume invariants on per-sample rows
    rs = [(u, r.get("update")) for u, v in P.items() for r in v if r.get("update") != u]
    add("RESUME", "per-sample shard rows carry their shard's update number", "FAIL" if rs else "PASS", "persample update", f"{len(rs)} mismatching rows")


def completions_files(L): return sorted(glob.glob(os.path.join(L["ck"], "completions", "**", "*.parquet"), recursive=True))


def completions_ok(L): return bool(completions_files(L))


def completions_detail(L):
    fs = completions_files(L)
    if not fs: return "no parquet"
    try:
        import pyarrow.parquet as pq
        cols = set(pq.read_schema(fs[0]).names); need = {"completion", "environment_reward", "advantage", "reward_details"}
        return f"{len(fs)} files; columns {sorted(cols)[:8]}; missing {sorted(need - cols)}"
    except Exception as e: return f"{len(fs)} files (pyarrow unavailable: columns not checked: {type(e).__name__})"


def check_families(L, kind):
    cfg, U, ks, n = L["cfg"], L["updates"], mkeys(L["updates"]), len(L["updates"]); et = cfg.get("environment_type", "")
    if et == "crater_q":
        f, c = has_key(ks, "~^family/[^/]+/solve_rate$", n); b, cb = has_key(ks, "~^band/[^/]+/solve_rate$", n)
        add("T6", "solve rate per question family", "PASS" if f else "FAIL", "metrics family/<f>/solve_rate", f"{len(f)} families")
        add("T6", "solve rate per difficulty band", "PASS" if b else "FAIL", "metrics band/<b>/solve_rate", f"{len(b)} bands")
        g, _ = has_key(ks, "~^outcome/correct_group_", n)
        add("T6", "right-rate per family x band cell", "PASS" if g else "FAIL", "metrics outcome/correct_group_<family>_<band>", f"{len(g)} cells")
        rows = [r for v in L["ps"].values() for r in v]
        ok = rows and all("|" in str(r.get("map_type", "")) for r in rows[:200]) and "outcome" in rows[0]
        add("T6", "share of MIXED groups per family / band", "PASS" if ok else "FAIL", "persample group + map_type=family|band + outcome (derived)", "Halo logs only the overall all_pass/all_fail share; per family/band it is derived from persample")
    elif et:
        s, _ = has_key(ks, "~^map_type/T\\d+/solve_rate$", n); a, _ = has_key(ks, "~^seat/[AB]/solve_rate$", n)
        add("T4/T8", "win rate per map type (slice)", "PASS" if s else "FAIL", "metrics map_type/T<k>/solve_rate", f"{len(s)} types")
        add("T4/T8", "outcomes per seat A vs B (slice)", "PASS" if len(a) == 2 else "FAIL", "metrics seat/A|B/solve_rate", a)
        g = L["games"]
        add("T4/T8", "per-game log (win/loss/draw, rounds, damage, invalid end)", "PASS" if g else "FAIL", "p1_games.jsonl", f"{len(g)} lines")
        if g:
            keys = ("rounds", "dealt", "taken", "end_kind", "invalid_side", "own_shots", "own_hits", "self_dmg")
            miss = [k for k in keys if k not in (g[0].get("stats") or {})]
            add("T4/T8", "damage dealt/taken, self-damage, hit rate in game log", "FAIL" if miss else "PASS", "p1_games.jsonl stats", f"missing {miss}; direct-blast only")
            keyset = collections.Counter((x.get("update_index"), x.get("slot")) for x in g); d = sum(v - 1 for v in keyset.values())
            add("RESUME", "p1_games.jsonl duplicates (append mode)", "WARN" if d else "PASS", "p1_games.jsonl (update_index, slot)", f"{d} duplicate lines; analyse metrics/p1_games.dedup.jsonl (last wins) -- log_export.py")
    else: add("T6/T4/T8", "per-family / per-map breakdown", "NA", "", "SFT")


def check_resume(L):
    U = L["updates"]; ev = L["events"]
    rs = [e for e in ev if e.get("event") == "resume"]
    if not rs: add("RESUME", "update row continuity across a resume", "NA", "", "no resume in this run (tools/test_log_audit.py simulates it; the Modal smoke S5k proves it live)"); return
    nums = sorted(r.get("update") for r in U if isinstance(r.get("update"), int))
    add("RESUME", "update rows after resume: no gap, no dup", "PASS" if nums == list(range(1, len(nums) + 1)) and len(nums) == len(set(nums)) else "FAIL", "updates.jsonl", f"{len(nums)} rows after {len(rs)} resume(s)")
    for e in rs:
        lu, rstep = e.get("last_update_row"), e.get("resume_step")
        if isinstance(lu, int) and isinstance(rstep, int) and lu < rstep: add("RESUME", "resume step <= rows written", "FAIL", "events.jsonl", f"resume_step {rstep} > last row {lu}")


def derive(L, kind):
    D = {}
    P = L["ps"]; rows = [r for v in P.values() for r in v]
    if kind == "rl" and rows:
        rw = [r["reward"] for r in rows if num(r.get("reward"))]; ad = [r["advantage"] for r in rows if num(r.get("advantage"))]; tk = [r["reply_tokens"] for r in rows if num(r.get("reply_tokens"))]
        D["reward"] = {"min": min(rw), "max": max(rw), "mean": statistics.mean(rw), "std": statistics.pstdev(rw)} if rw else None
        D["advantage"] = {"min": min(ad), "max": max(ad), "mean": statistics.mean(ad), "std": statistics.pstdev(ad), "zero_share": sum(a == 0 for a in ad) / len(ad)} if ad else None
        D["reply_tokens"] = {"mean": statistics.mean(tk), "median": pct(tk, 50), "p95": pct(tk, 95)} if tk else None
        D["share"] = {k: sum(bool(r.get(k)) for r in rows) / len(rows) for k in ("invalid", "cut_off", "terminated")}
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows: by[(r["update"], r.get("group"))]["o"].append(r.get("outcome"))
        cells = collections.defaultdict(lambda: [0, 0, 0])      # [mixed groups, groups with outcome, all rows solved share numerator]
        groups = collections.defaultdict(list)
        for r in rows:
            if "outcome" in r and "|" in str(r.get("map_type", "")): groups[(r["update"], r["group"], r["map_type"])].append(r["outcome"])
        for (u, g, mt), outs in groups.items():
            fam, band = mt.split("|", 1)
            for key in (("family", fam), ("band", band)):
                c = cells[key]; c[1] += 1; c[0] += (0 < sum(outs) < len(outs)); c[2] += sum(outs) / len(outs)
        if cells: D["mixed_group_share"] = {f"{k[0]}/{k[1]}": {"mixed_share": c[0] / c[1], "solve_rate": c[2] / c[1], "groups": c[1]} for k, c in sorted(cells.items())}
    g = {}
    for x in L["games"]: g[(x.get("update_index"), x.get("slot"))] = x          # dedup: last wins
    if g:
        agg = collections.defaultdict(lambda: collections.Counter())
        for x in g.values():
            s = x.get("stats") or {}
            for key in (("map", f"T{x.get('map_type')}"), ("seat", "AB"[x["seat"]] if x.get("seat") in (0, 1) else "?")):
                a = agg[key]; a["games"] += 1; o = x.get("outcome"); a["win" if o == 1.0 else "draw" if o == 0.5 else "loss"] += 1
                a["invalid_end_own"] += s.get("invalid_side") in ("own", "both"); a["rounds"] += s.get("rounds", 0); a["dealt"] += s.get("dealt", 0); a["taken"] += s.get("taken", 0)
                a["shots"] += s.get("own_shots", 0); a["hits"] += s.get("own_hits", 0); a["self_dmg"] += s.get("self_dmg", 0)
        D["games_by"] = {f"{k[0]}/{k[1]}": {"games": a["games"], "win": a["win"], "draw": a["draw"], "loss": a["loss"], "own_invalid_end": a["invalid_end_own"], "mean_rounds": round(a["rounds"] / a["games"], 2),
                                           "dmg_dealt": round(a["dealt"] / a["games"], 1), "dmg_taken": round(a["taken"] / a["games"], 1), "self_dmg_per_shot": round(a["self_dmg"] / a["shots"], 3) if a["shots"] else None,
                                           "hit_rate": round(a["hits"] / a["shots"], 3) if a["shots"] else None} for k, a in sorted(agg.items())}
    return D


def run_audit(run, kind="auto", expect_final=False):
    ROWS.clear(); L = load(run); k = kind_of(L, kind)
    check_provenance(L, k, expect_final); check_updates(L, k, expect_final)
    if k == "sft": check_sft(L)
    else: check_rl(L)
    check_families(L, k); check_resume(L)
    return L, k, list(ROWS), derive(L, k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("run"); ap.add_argument("--kind", default="auto", choices=["auto", "sft", "rl"]); ap.add_argument("--json"); ap.add_argument("--expect-final", action="store_true"); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    L, k, rows, D = run_audit(a.run, a.kind, a.expect_final)
    cnt = collections.Counter(r[2] for r in rows)
    if not a.quiet:
        print(f"log_audit {os.path.abspath(a.run)}  kind={k}  updates_rows={len(L['updates'])}  persample_updates={len(L['ps'])}  events={len(L['events'])}")
        w = max(len(r[1]) for r in rows)
        for g, item, st, where, det in rows: print(f"{st:4}  {g:10} {item:{w}}  [{where}] {det}")
        print("derived:", json.dumps(D, default=str)[:1500])
    print("SUMMARY", dict(cnt), "=> " + ("FAIL" if cnt["FAIL"] else "OK"))
    if a.json: json.dump({"run": a.run, "kind": k, "summary": dict(cnt), "rows": rows, "derived": D}, open(a.json, "w"), indent=1, default=str)
    return 1 if cnt["FAIL"] else 0


if __name__ == "__main__": sys.exit(main())
