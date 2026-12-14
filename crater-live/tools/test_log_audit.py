""" CPU tests (stdlib only; no torch, no GPU, no pytest needed): python3 tools/test_log_audit.py
 1. kill/resume of Halo's REAL halo/callbacks/run_tables.py writer (torch/transformers stubbed, the file itself is executed): updates.jsonl and persample shards survive a SIGKILL-style restart
    from an older checkpoint with no duplicate and no gap; a stale .tmp and an orphan shard are tolerated and flagged.
 2. provenance.py events: start / stop / kill-without-stop / resume lines, previous_attempt_no_stop, step numbers.
 3. log_export.py: persample concatenation, p1_games dedup (last occurrence wins), trainer_state / completions index.
 4. log_audit.py on a synthetic COMPLETE rl run (all PASS) and on degraded copies (each break must give a FAIL)."""
import importlib.util, json, os, shutil, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
HALO = (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(HERE, "..", "..", "halo-private"))
import provenance as PV, log_export as LE, log_audit as LA


def load_run_tables():
    """Execute halo/callbacks/run_tables.py with its three heavy imports replaced by stubs (the writer classes use none of them)."""
    stubs = {"torch": types.ModuleType("torch"), "transformers": types.ModuleType("transformers"), "halo": types.ModuleType("halo"), "halo.env": types.ModuleType("halo.env"), "halo.runtime": types.ModuleType("halo.runtime"),
             "halo.runtime.ranks": types.ModuleType("halo.runtime.ranks")}
    stubs["torch"].Tensor = object; stubs["torch"].zeros = lambda *a, **k: 0; stubs["torch"].float64 = 0
    stubs["transformers"].TrainerCallback = object
    stubs["halo.env"].persample_log_enabled = lambda: True; stubs["halo.env"].persample_run_id = lambda: "T6_test"
    stubs["halo.runtime.ranks"].get_global_rank = lambda: 0
    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("run_tables_under_test", os.path.join(HALO, "halo", "callbacks", "run_tables.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    return m


def rl_rows(update, n=4):
    return [{"sample_id": f"q{update}_{i}~{update * 10 + i}.t0", "episode": i, "group": i // 2, "turn": 0, "score": 1.0, "reward": float(i % 2), "advantage": 0.5 if i % 2 else -0.5, "baseline": 0.5, "reply_tokens": 100 + i,
             "seat": None, "map_type": "shot|easy", "outcome": float(i % 2), "invalid": False, "cut_off": False, "terminated": True} for i in range(n)]


def upd_row(u):
    return {"grad_norm_pre_clip": 2.0, "grad_norm_post_clip": 1.0, "lr": 1e-6, "update_norm_probe": 0.1, "param_norm_probe": 9.0, "update_rel_probe": 0.01, "probe_tensors": 3,
            "metrics": {"loss": 0.1 * u, "kl": 0.001, "reward": 0.5, "reward_std": 0.5, "reward/within_group_std": 0.4, "step_time_seconds": 3.0, "peak_allocated_gb": 40.0, "training_peak_allocated_gb": 41.0,
                        "num_attended_tokens_seen": 1000.0 * u, "episode/generation_tokens": 100.0, "episode/generation_tokens_p90": 150.0, "episode/generation_tokens_max": 200.0, "episode/truncation_rate": 0.0,
                        "episode/natural_termination_rate": 1.0, "sampling/invalid_episode_frac": 0.0, "sampling/degenerate_group_frac": 0.25, "entropy": 1.0, "clip_ratio/region_mean": 0.0,
                        "family/shot/solve_rate": 0.5, "band/easy/solve_rate": 0.5, "outcome/correct_group_shot_easy": 0.5, "outcome/all_pass_group_frac": 0.1, "advantage/net_token_mass": 0.0}}


def write_steps(RT, ck, lo, hi, tables=None):
    t = tables or RT.RunTables(ck, "rl", run_id="T6_test")
    for u in range(lo, hi + 1):
        t.write_persample(u, rl_rows(u)); t.write_update_row(u, upd_row(u))
    return t


def test_kill_resume_run_tables():
    RT = load_run_tables()
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ckpt"); os.makedirs(ck)
        write_steps(RT, ck, 1, 13)                                            # process 1 runs to update 13, last checkpoint at 10, then SIGKILL
        t0 = RT.RunTables(ck, "rl", run_id="T6_test"); t0.write_persample(14, rl_rows(14))   # the batch of update 14 was built (shard written) but its row never was: an ORPHAN shard
        open(os.path.join(ck, "persample", "upd-000015.jsonl.tmp123"), "w").write("{torn")  # a torn temp file from the kill
        shards_before = sorted(os.listdir(os.path.join(ck, "persample")))
        write_steps(RT, ck, 11, 20)                                           # process 2 = a NEW RunTables (fresh in-memory state) resumes at 10 and redoes 11..20
        rows = [json.loads(l) for l in open(os.path.join(ck, "updates.jsonl"))]
        assert [r["update"] for r in rows] == list(range(1, 21)), "update rows: gap or duplicate"
        assert rows[12]["metrics"]["loss"] == 0.1 * 13 and all(r["run_id"] == "T6_test" for r in rows)
        names = [n for n in os.listdir(os.path.join(ck, "persample")) if n.endswith(".jsonl")]
        assert sorted(names) == [f"upd-{u:06d}.jsonl" for u in range(1, 21)], "shards: gap/orphan/duplicate"
        ids = []
        for n in sorted(names):
            ids += [json.loads(l)["sample_id"] for l in open(os.path.join(ck, "persample", n))]
        assert len(ids) == len(set(ids)) == 20 * 4, "sample ids duplicated or missing after the resume"
        assert "upd-000014.jsonl" in shards_before                         # the orphan existed, and was REPLACED (not appended) by the redo
        assert sum(1 for _ in open(os.path.join(ck, "persample", "upd-000014.jsonl"))) == 4
        RT.merge_persample(ck, compress=False)
        assert sum(1 for _ in open(os.path.join(ck, "persample.jsonl"))) == 80
        # the audit sees the stale temp file as a WARN, not as data
        run = d
        L = LA.load(run); LA.ROWS.clear(); LA.check_updates(L, "rl", False)
        st = {r[1]: r[2] for r in LA.ROWS}
        assert st["step (update) continuity 1..N, no gap, no dup"] == "PASS" and st["samples per update (persample shard per update)"] == "WARN", st


def test_killed_before_resume_leaves_flagged_gap():
    RT = load_run_tables()
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ckpt"); os.makedirs(ck); t = write_steps(RT, ck, 1, 6)
        os.remove(os.path.join(ck, "persample", "upd-000003.jsonl"))
        t.write_update_row(8, upd_row(8)); t.write_persample(8, rl_rows(8))      # update 7 missing from the table
        L = LA.load(d); LA.ROWS.clear(); LA.check_updates(L, "rl", False)
        st = {r[1]: r[2] for r in LA.ROWS}
        assert st["step (update) continuity 1..N, no gap, no dup"] == "FAIL" and st["samples per update (persample shard per update)"] == "FAIL", st


def test_events_and_provenance():
    with tempfile.TemporaryDirectory() as d:
        run = os.path.join(d, "run"); os.makedirs(os.path.join(run, "ckpt", "checkpoint-10"))
        cfg = os.path.join(d, "c.yaml"); open(cfg, "w").write("model_name_or_path: x\nseed: 20261212\ndata_seed: 20261213\ndataset:\n- \"%s\"\nreport_to: none\n" % cfg)
        PV.sh = lambda cmd, timeout=60, cwd=None: "GPU 0: Fake (UUID: x)" if cmd[:2] == ["nvidia-smi", "-L"] else ("580.1" if "driver_version" in " ".join(cmd) else "fake")
        assert PV.main(["start", run, "--stage", "T6", "--kind", "rl", "--config", cfg, "--halo", d, "--crater", d, "--no-resolve", "--seed", "20261212", "--data-seed", "20261213", "--vllm-seed", "20261214"]) == 0
        ev = PV.read_events(run); assert [e["event"] for e in ev] == ["start"] and ev[0]["attempt"] == 1
        RT = load_run_tables(); write_steps(RT, os.path.join(run, "ckpt"), 1, 13)
        # SIGKILL: no stop line. The restart (RESUME_FROM checkpoint-10) must notice and log the resume step.
        assert PV.main(["start", run, "--stage", "T6", "--kind", "rl", "--config", cfg, "--halo", d, "--crater", d, "--no-resolve", "--resume-from", os.path.join(run, "ckpt", "checkpoint-10")]) == 0
        ev = PV.read_events(run); kinds = [e["event"] for e in ev]
        assert kinds == ["start", "previous_attempt_no_stop", "resume"], kinds
        assert ev[1]["last_update_row"] == 13 and ev[1]["last_ckpt_step"] == 10 and ev[2]["resume_step"] == 10 and ev[2]["attempt"] == 2 and ev[2]["last_update_row"] == 13
        PV.main(["stop", run, "--rc", "143", "--why", "SIGTERM"])
        ev = PV.read_events(run); assert ev[-1]["event"] == "stop" and ev[-1]["rc"] == 143 and PV.unclosed_attempt(run) is None
        assert os.path.exists(os.path.join(run, "provenance", "run_provenance.json")) and os.path.exists(os.path.join(run, "provenance", "run_provenance.attempt2.json"))
        R = json.load(open(os.path.join(run, "provenance", "run_provenance.json")))
        assert R["seeds"]["cli_vllm_seed"] if False else R["seeds"]["vllm_seed"] == "20261214"
        assert R["data"][cfg]["sha256"] == PV.sha256_file(cfg) and len(R["crater_tree_sha256"]) == 64


def test_export_and_dedup():
    RT = load_run_tables()
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "ckpt"); os.makedirs(ck); write_steps(RT, ck, 1, 5)
        g = [{"update_index": u, "slot": s, "map_type": 1, "seat": s % 2, "outcome": 1.0} for u in (1, 2) for s in (0, 1)]
        with open(os.path.join(d, "p1_games.jsonl"), "w") as f:                 # the env appends; a resume replays update 2 with different content
            for x in g: f.write(json.dumps(x) + "\n")
            for s in (0, 1): f.write(json.dumps({"update_index": 2, "slot": s, "map_type": 1, "seat": s, "outcome": 0.0, "replayed": True}) + "\n")
        os.makedirs(os.path.join(ck, "checkpoint-5")); json.dump({"log_history": [{"step": 1}]}, open(os.path.join(ck, "checkpoint-5", "trainer_state.json"), "w"))
        os.makedirs(os.path.join(ck, "completions", "completions_5")); open(os.path.join(ck, "completions", "completions_5", "rank00.parquet"), "wb").write(b"PAR1")
        rec = LE.export(d); m = os.path.join(d, "metrics")
        assert sum(1 for _ in open(os.path.join(m, "persample.jsonl"))) == 20 and sum(1 for _ in open(os.path.join(m, "updates.jsonl"))) == 5
        dd = [json.loads(l) for l in open(os.path.join(m, "p1_games.dedup.jsonl"))]
        assert len(dd) == 4 and [x.get("replayed") for x in dd if x["update_index"] == 2] == [True, True] and rec["p1_games"]["duplicates_dropped"] == 2
        assert json.load(open(os.path.join(m, "completions_index.json")))["n"] == 1 and os.path.exists(os.path.join(m, "trainer_state.json"))


def make_complete_run(d, kind="rl"):
    RT = load_run_tables(); run = os.path.join(d, "run"); ck = os.path.join(run, "ckpt"); os.makedirs(ck); os.makedirs(os.path.join(run, "provenance"))
    write_steps(RT, ck, 1, 4)
    P = os.path.join(run, "provenance")
    open(os.path.join(P, "config.yaml"), "w").write("environment_type: crater_q\nmax_steps: 4\nbeta: 0.001\nreport_to: none\nmodel_name_or_path: /w/T2\nseed: 20261212\ndata_seed: 20261213\n"); open(os.path.join(P, "config.sha256"), "w").write("x  config.yaml\n")
    shutil.copy(os.path.join(P, "config.yaml"), os.path.join(run, "config.yaml"))
    json.dump({"resolved": {f"C{i}": {f"f{j}": j for j in range(20)} for i in range(4)}}, open(os.path.join(P, "resolved_config.json"), "w"))
    json.dump({"halo_git": {"head": "a" * 40, "dirty_files": 0, "diff_sha256": "b" * 64}, "crater_tree_sha256": "c" * 64, "crater_tree_files": 99, "data": {"x": {"sha256": "d" * 64}}, "model": {"parent_path": "/w/T2"},
               "seeds": {"seed": "20261212", "data_seed": "20261213", "vllm_seed": "20261214", "seeds_yaml_sha256": "e" * 64}, "python_vllm": None, "python_trainer": "py",
               "hardware": {"nvidia_smi_L": ["GPU 0: H100"], "driver": ["580"], "cpu_model": "x", "mem_total": "1 kB"}}, open(os.path.join(P, "run_provenance.json"), "w"))
    for n in ("datasets.sha256", "snapshot.json", "env.json"): open(os.path.join(P, n), "w").write("x" * 10)
    open(os.path.join(P, "pip_freeze_trainer.txt"), "w").write("a==1\n" * 40)
    open(os.path.join(run, "phase_times.json"), "w").write("{}"); open(os.path.join(run, "FINAL_PATH"), "w").write("x")
    os.makedirs(os.path.join(ck, "completions", "completions_4")); open(os.path.join(ck, "completions", "completions_4", "rank00.parquet"), "wb").write(b"PAR1")
    PV.append_event(run, "start"); PV.append_event(run, "stop", rc=0)
    return run


def statuses(run, **kw):
    L, k, rows, D = LA.run_audit(run, "rl", **kw)
    return {r[1]: r[2] for r in rows}, rows, D


def test_audit_complete_and_degraded():
    with tempfile.TemporaryDirectory() as d:
        run = make_complete_run(d)
        st, rows, D = statuses(run, expect_final=True)
        fails = [(r[1], r[4]) for r in rows if r[2] == "FAIL"]
        assert not fails, fails
        assert D["mixed_group_share"]["family/shot"]["groups"] == 8 and D["reward"]["max"] == 1.0
        # break one thing at a time: each must show up as a FAIL
        def broken(mutate, item):
            r2 = os.path.join(d, "b"); shutil.rmtree(r2, ignore_errors=True); shutil.copytree(run, r2); mutate(r2)
            s2, _, _ = statuses(r2, expect_final=True); assert s2[item] == "FAIL", (item, s2[item])
        broken(lambda r: os.remove(os.path.join(r, "provenance", "resolved_config.json")), "config RESOLVED (defaults incl.)")
        broken(lambda r: os.remove(os.path.join(r, "events.jsonl")), "events.jsonl start/resume/stop")
        broken(lambda r: os.remove(os.path.join(r, "ckpt", "persample", "upd-000002.jsonl")), "samples per update (persample shard per update)")
        def short_table(r):
            p = os.path.join(r, "ckpt", "updates.jsonl"); keep = open(p).readlines()[:3]; open(p, "w").write("".join(keep))      # 3 of max_steps 4 rows
        broken(short_table, "step (update) continuity 1..N, no gap, no dup")
        broken(lambda r: shutil.rmtree(os.path.join(r, "ckpt", "completions")), "parsed answer / action + finish reason + full reply")
        def drop_key(r):
            rows = [json.loads(l) for l in open(os.path.join(r, "ckpt", "updates.jsonl"))]
            for x in rows: x["metrics"].pop("peak_allocated_gb")
            open(os.path.join(r, "ckpt", "updates.jsonl"), "w").write("".join(json.dumps(x) + "\n" for x in rows))
        broken(drop_key, "GPU memory peak (step)")
        broken(lambda r: open(os.path.join(r, "provenance", "config.yaml"), "w").write("report_to: wandb\n"), "no external tracker")


def test_env_stamps_and_shot_counters():
    """crater_q stamps (persample game_id / map_type / outcome, parquet reward_details) and crater_p1 shot counters (REAL engine, scripted replies)."""
    sys.path.insert(0, os.path.join(HERE, "..", "tests")); sys.path.insert(0, os.path.join(HERE, ".."))
    import test_crater_q_halo_env as T
    T.install_fake(); env = T.H.CraterQEnvironment()
    t, _ = T.play(env, T.row(1, "shot_landing", band="hard"), "\\boxed{x=5}"); t2, _ = T.play(env, T.row(1, "shot_landing", band="hard"), "no box")
    assert t.info["game_id"].startswith("q1~") and t.info["game_id"] != t2.info["game_id"] and t.info["map_type"] == "shot_landing|hard" and t.info["outcome"] == 1.0 and t2.info["outcome"] == 0.0
    assert t.info["seed"] == 50100001 and t.info["reward_details"]["crater_q"]["parsed"] is True and t2.info["reward_details"]["crater_q"]["reason"] == "wrong"
    import hashlib, random, crater_p1.core as C
    def pol(w, m):
        r = random.Random(hashlib.sha256(w.encode()).hexdigest()); return f"x\n\\boxed{{walk={r.randint(-12, 12)} jump=left bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}}}", "stop"
    tot = collections_counter = {"own_shots": 0, "own_hits": 0, "self_dmg": 0}
    for slot in range(6):
        st = C.play_episode(pol, 20261215, 1, slot)["stats"]
        assert "shot_stats_error" not in st, st
        for k in tot: tot[k] += st[k]
    assert tot["own_shots"] > 20 and (tot["own_hits"] > 0 or tot["self_dmg"] > 0), tot


if __name__ == "__main__":
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v): v(); n += 1; print("ok", k)
    print(n, "passed")
