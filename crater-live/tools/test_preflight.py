"""CPU test of tools/preflight.py. Run: python3 tools/test_preflight.py"""
import os, sys, tempfile, shutil, io, contextlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import preflight as PF
CFG = os.path.join(os.path.dirname(HERE), "results", "configs")


def run(queue):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): rc = PF.main(["--queue", queue])
    return rc, buf.getvalue()


def test_real_queue_only_the_known_blockers():
    rc, out = run(os.path.join(CFG, "lineage_queue.yaml"))
    bl = out.split("BLOCKERS:")[1]
    assert "TODO_PIN_REVISION" not in bl and "unknown token" not in bl and "logging not on" not in bl and "seed" not in bl and "model_revision" not in bl, bl
    assert "BLOCKERS: 0" in out and "pinned to 6f9c4b12a95b" in out and "DERIVED T4_selfplay" in out and rc == 0


def test_base_pin_checked():
    notes, blockers = [], []
    PF.check_base_pin({"model_name_or_path": "mistralai/Ministral-3-3B-Base-2512"}, "X", notes, blockers)
    assert any("model_revision None" in b for b in blockers)
    blockers = []
    PF.check_base_pin({"model_name_or_path": "mistralai/Ministral-3-3B-Base-2512", "model_revision": "0" * 40}, "X", notes, blockers)
    assert blockers
    blockers = []
    PF.check_base_pin({"model_name_or_path": "mistralai/Ministral-3-3B-Base-2512", "model_revision": PF.BASE_REV}, "X", notes, blockers)
    assert not blockers
    blockers = []; PF.check_base_pin_files([], blockers); assert not blockers, blockers


def test_t6_dataset_pins():
    rc, out = run(os.path.join(CFG, "lineage_queue.yaml"))
    bl = out.split("BLOCKERS:")[1]
    assert "sha256" not in bl and "does not point to results/crater_q_dataset_v2" not in bl and "differs from" not in bl, bl
    import json
    notes, blockers = [], []
    PF.check_q_pins({"dataset": ["@@CRATER@@/results/crater_q_dataset_v1/train.halo.jsonl"]}, "T6", notes, blockers)
    assert any("does not point" in b for b in blockers)
    with tempfile.TemporaryDirectory() as d:                                  # a tampered train.jsonl (hash != pin) is a blocker
        for f in ("train.jsonl", "heldout.jsonl", "manifest.json"): shutil.copy(os.path.join(PF.Q_DIR, f), d)
        open(os.path.join(d, "train.jsonl"), "a").write("\n")
        n2, b2 = [], []; PF.check_q_pins({"dataset": ["x/crater_q_dataset_v2/train.halo.jsonl"]}, "T6", n2, b2, qdir=d)
        assert any("train.jsonl sha256" in b for b in b2), b2


def test_detects_broken_configs():
    with tempfile.TemporaryDirectory() as d:
        for f in ("lineage_queue.yaml", "T2_sft.yaml", "T4_selfplay.yaml", "T8_selfplay.yaml", "question_stage_T6.yaml"): shutil.copy(os.path.join(CFG, f), d)
        q = open(d + "/lineage_queue.yaml").read().replace(CFG.replace(os.path.expanduser("~"), "{home}"), d.replace(os.path.expanduser("~"), "{home}") if d.startswith(os.path.expanduser("~")) else d)
        t = open(d + "/T4_selfplay.yaml").read().replace("enable_efficiency_metrics: true", "enable_efficiency_metrics: false").replace("data_seed: 20261213", "").replace("environment_type: crater_p1_selfplay", "environment_type: nope")
        open(d + "/T4_selfplay.yaml", "w").write(t)
        home = os.path.expanduser("~"); pat = "{home}/Agent/career/workspace/crater/results/configs"
        q = open(d + "/lineage_queue.yaml").read().replace(pat, d)
        open(d + "/lineage_queue.yaml", "w").write(q)
        rc, out = run(d + "/lineage_queue.yaml")
        bl = out.split("BLOCKERS:")[1]
        assert "logging not on" in bl and "seed / data_seed not set" in bl and "not in halo-image/registry.py" in bl and rc == 1, bl


def test_seeds_and_eval_checks():
    import tempfile, yaml, preflight as PF
    q = yaml.safe_load(open(PF.os.path.join(PF.CRATER, "results", "configs", "lineage_queue.yaml"))); by = {s["name"]: s for s in q["stages"]}
    n, b = [], []; PF.check_seeds_and_eval(q, by, n, b); assert not b, b
    sd = yaml.safe_load(open(PF.SEEDS_FILE)); sd["training"]["selfplay_run_seed"] = 1; sd["training"]["selfplay_valid_starts"] = False
    with tempfile.TemporaryDirectory() as d:
        yaml.safe_dump(sd, open(d + "/s.yaml", "w")); n, b = [], []; PF.check_seeds_and_eval(q, by, n, b, d + "/s.yaml")
        assert any("run_seed" in x for x in b) and any("valid_starts" in x for x in b), b
    by2 = {k: dict(v) for k, v in by.items()}; by2["T4_game_score_teacher"].pop("manual"); by2["T2_gate"]["max_attempts"] = 2
    n, b = [], []; PF.check_seeds_and_eval(q, by2, n, b); assert any("manual" in x for x in b) and any("hard-stop" in x for x in b), b

if __name__ == "__main__":
    test_seeds_and_eval_checks(); test_real_queue_only_the_known_blockers(); test_t6_dataset_pins(); test_detects_broken_configs(); test_base_pin_checked(); print("5 passed")
