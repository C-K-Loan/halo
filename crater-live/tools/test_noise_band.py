#!/usr/bin/env python3
"""CPU tests (fake numbers) for the noise band: pair_report line, seed plumbing, queue config. Run: python3 tools/test_noise_band.py"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "game_score"))
import pair_report as PR, yaml

def graded(d, vals):
    os.makedirs(d, exist_ok=True); json.dump({"rows": [{"id": f"i{k}", "pass": v} for k, v in enumerate(vals)]}, open(os.path.join(d, "graded.json"), "w"))

def test_line_and_noise():
    with tempfile.TemporaryDirectory() as t:
        a, b, n1, n2 = (os.path.join(t, x) for x in "a b n1 n2".split())
        graded(a, [1, 1, 0, 1, 1, 0, 1, 1] * 5); graded(b, [1, 0, 0, 1, 0, 0, 1, 1] * 5); graded(n1, [1, 0, 1, 0] * 10); graded(n2, [1, 0, 0, 0] * 10)
        nb = PR.try_noise("transfer", n1, n2); assert nb["n"] == 40 and abs(nb["diff"] - 0.25) < 1e-9 and abs(nb["sd_two_runs"] - 0.25 / 2 ** .5) < 1e-3
        l = PR.pair_line("T2", "base", PR.load_units("transfer", a), PR.load_units("transfer", b), nb, 500)
        assert "\n" not in l and "diff +0.2500" in l and "paired 95% CI" in l and "noise band: seed-to-seed diff +0.2500" in l, l
        l = PR.pair_line("T2", "base", PR.load_units("transfer", a), PR.load_units("transfer", b), None, 500); assert l.endswith("noise band: not measured"), l
        assert PR.try_noise("transfer", n1, os.path.join(t, "missing")) is None
        l = PR.pair_line("T2", "T4", PR.load_units("transfer", a), PR.load_units("transfer", b), nb, 200, "games"); assert l.endswith("noise band: not measured (transfer only)"), l

def test_queue_configs():   # transfer twice for EVERY model, games once, teacher gated
    for f in ("lineage_queue.yaml", "lineage_queue_eval_modal.yaml"):   # the training Modal queue has NO evaluation stage; Modal evals live in the separate eval queue (seeds in modal_app.STAGES)
        c = yaml.safe_load(open(os.path.join(HERE, "..", "results", "configs", f))); nb = c["noise_band"]; st = {s["name"]: s for s in c["stages"]}
        assert nb["transfer_seeds"] == [20261217, 20261218] and nb["base_transfer_seeds"] == [20261206, 20261216] and nb["models"] == ["T2", "T4"]
        for m in nb["models"]:
            if f == "lineage_queue_eval_modal.yaml":
                sys.path.insert(0, HERE); import test_modal_app as T; M = T.M
                assert M.STAGES[f"{m}_eval_s1"]["seed"] == 20261217 and M.STAGES[f"{m}_eval_s2"]["seed"] == 20261218 and "--seed 20261217" in M.stage_command(f"{m}_eval_s1")[0] and "--seed 20261218" in M.stage_command(f"{m}_eval_s2")[0]
                assert "game_score" not in M.stage_command(f"{m}_eval_s2")[0]; t = st[f"{m}_game_score_teacher"]; assert t["manual"] is True and t["max_attempts"] == 1 and "--yes-api --max-usd" in M.stage_command(f"{m}_game_score_teacher")[0]
                continue
            assert "20261217" in st[f"{m}_eval_s1"]["cmd"] and "20261218" in st[f"{m}_eval_s2"]["cmd"]
            assert "game_score" not in st[f"{m}_eval_s2"]["cmd"].replace("TODO", "").split("seed 20261218")[-1] or "TODO" in st[f"{m}_eval_s2"]["cmd"]
            t = st[f"{m}_game_score_teacher"]; assert t["manual"] is True and "--yes-api" in t["cmd"] and "--max-usd" in t["cmd"] and t["max_attempts"] == 1
        assert "final_evals" not in st

def test_mean_of_two_seeds():
    with tempfile.TemporaryDirectory() as t:
        a1, a2, b1, b2 = (os.path.join(t, x) for x in "a1 a2 b1 b2".split())
        graded(a1, [1, 1, 0, 1] * 10); graded(a2, [1, 0, 0, 1] * 10); graded(b1, [0, 1, 0, 0] * 10); graded(b2, [0, 0, 0, 0] * 10)
        u = PR.load_units("transfer", a1 + "," + a2); assert abs(sum(u.values()) / len(u) - 0.625) < 1e-9 and PR.n_runs(a1 + "," + a2) == 2
        nb = PR.try_noise("transfer", a1, a2); l = PR.pair_line("T2", "base", u, PR.load_units("transfer", b1 + "," + b2), nb, 300)
        assert "diff +0.5000" in l and "noise band: seed-to-seed diff" in l, l

def test_rented_eval_seed_dry_run():
    def sh(*a): return subprocess.run(["bash", os.path.join(HERE, "rented_eval.sh"), "--dry-run", "--weights", "/w", *a], capture_output=True, text=True).stdout
    o = sh("--tag", "x", "--seed", "20261218", "games", "transfer"); assert "--seed 20261218" in o and o.count("--seed 20261218") == 1, "seed on transfer only"
    o = sh("--tag", "x", "games", "transfer"); assert "--seed" not in o.replace("--seed 20261206", "")

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("ok", k)
