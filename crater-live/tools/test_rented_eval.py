#!/usr/bin/env python3
"""CPU tests for rented_eval.sh (--dry-run) and rented_eval_helper.py. Run: python3 tools/test_rented_eval.py"""
import json, os, subprocess, sys, tarfile, tempfile, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rented_eval_helper as H
MANIFEST = os.path.join(HERE, "..", "results", "crater15_eval", "manifest.json")
SH = os.path.join(HERE, "rented_eval.sh")

def touch(d, *names):
    for n in names: open(os.path.join(d, n), "w").write("x")

def test_check_format_mistral():
    with tempfile.TemporaryDirectory() as d:
        touch(d, "params.json", "tekken.json", "consolidated.safetensors"); r = H.check_format(d)
        assert r["format"] == "mistral" and "--load-format" in r["flags"] and r["flags"][r["flags"].index("--load-format") + 1] == "mistral"

def test_check_format_hf_and_tokenizer_copy():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as b:
        touch(d, "config.json", "model-00001-of-00002.safetensors"); touch(b, "tekken.json", "tokenizer.json", "tokenizer_config.json", "params.json")
        r = H.check_format(d); assert r["format"] == "hf_no_tokenizer"
        r = H.check_format(d, b, copy_tokenizer=True); assert r["format"] == "hf" and "tokenizer.json" in r["copied"] and r["flags"] == H.FLAGS_HF
        assert not os.path.exists(os.path.join(d, "params.json")), "params.json must not be copied (would flip nothing, but never mix)"

def test_check_format_hf_tekken_and_broken():
    with tempfile.TemporaryDirectory() as d:
        touch(d, "config.json", "model.safetensors", "tekken.json"); r = H.check_format(d); assert r["format"] == "hf_tekken" and r["flags"] == H.FLAGS_HF_TEKKEN
    with tempfile.TemporaryDirectory() as d:
        touch(d, "model.safetensors"); assert H.check_format(d)["format"] == "hf_no_config"
    with tempfile.TemporaryDirectory() as d: assert H.check_format(d)["format"] == "unknown"
    assert H.check_format("/nonexistent/zzz")["format"] == "unknown"
    with tempfile.TemporaryDirectory() as d:
        touch(d, "config.json"); assert H.main(["check-format", "--weights", d]) == 4

def rep(calls, valid, cut, toks, games=40, expected=40): return {"calls": calls, "valid_share": valid, "cut_share": cut, "mean_tokens_out": toks, "games_finished": games, "games_expected": expected}

def test_gate_single():
    assert H.gate_verdict(rep(400, 0.93, 0.01, 900))["verdict"] == "PASS"
    assert H.gate_verdict(rep(400, 0.90, 0.03, 400))["verdict"] == "PASS"         # boundaries inclusive
    assert H.gate_verdict(rep(400, 0.89, 0.01, 900))["verdict"] == "FAIL"
    assert H.gate_verdict(rep(400, 0.95, 0.04, 900))["verdict"] == "FAIL"         # cut share
    assert H.gate_verdict(rep(400, 0.95, 0.01, 300))["verdict"] == "FAIL"         # collapsed short
    assert H.gate_verdict(rep(400, 0.95, 0.01, 2600))["verdict"] == "FAIL"        # run-on
    assert H.gate_verdict(rep(0, None, None, None))["verdict"] == "FAIL"
    assert H.gate_verdict(rep(300, 0.95, 0.01, 900, games=30))["verdict"] == "INCOMPLETE"

def test_gate_two_stage_and_pool():
    ts = lambda r, **k: H.gate_verdict(r, None, True, **k)
    assert ts(rep(400, 0.93, 0.01, 900))["verdict"] == "PASS"
    assert ts(rep(400, 0.86, 0.01, 900))["verdict"] == "FAIL"
    v = ts(rep(400, 0.90, 0.01, 900)); assert v["verdict"] == "BORDERLINE" and v["exit"] == 10
    assert ts(rep(400, 0.93, 0.05, 900))["verdict"] == "BORDERLINE"                # q ok but cut share too high: second look
    assert H.gate_verdict(rep(400, 0.90, 0.01, 900), rep(400, 0.91, 0.01, 900))["verdict"] == "PASS"
    assert H.gate_verdict(rep(400, 0.88, 0.01, 900), rep(400, 0.89, 0.01, 900))["verdict"] == "FAIL"
    p = H.gate_verdict(rep(400, 0.88, 0.01, 900), rep(400, 0.93, 0.01, 900)); assert p["verdict"] == "PASS" and abs(p["metrics"]["q"] - 0.905) < 1e-9

def test_gate_cli_files():
    with tempfile.TemporaryDirectory() as d:
        r = os.path.join(d, "report.json")
        json.dump(rep(400, 0.95, 0.01, 900), open(r, "w")); assert H.main(["gate", "--report", r]) == 0 and os.path.exists(f"{d}/GATE_PASS") and not os.path.exists(f"{d}/GATE_FAIL")
        json.dump(rep(400, 0.5, 0.01, 900), open(r, "w")); assert H.main(["gate", "--report", r]) == 1 and os.path.exists(f"{d}/GATE_FAIL") and not os.path.exists(f"{d}/GATE_PASS")
        json.dump(rep(400, 0.90, 0.01, 900), open(r, "w")); assert H.main(["gate", "--report", r, "--two-stage"]) == 10
        assert json.load(open(f"{d}/gate_verdict.json"))["verdict"] == "BORDERLINE"

def test_ids_and_seed_guard():
    ids = H.make_ids(MANIFEST, 40, 1); assert len(ids) == 40 and ids[0] == "T1-e01" and ids[-1] == "T8-e05"
    ids2 = H.make_ids(MANIFEST, 40, 2); assert ids2[0] == "T1-e06" and not set(ids) & set(ids2)
    for bad in (41,):
        try: H.make_ids(MANIFEST, bad); assert False
        except SystemExit: pass
    with tempfile.TemporaryDirectory() as d:
        m = json.load(open(MANIFEST)); m["games"][0]["split"] = "train"; p = os.path.join(d, "m.json"); json.dump(m, open(p, "w"))
        try: H.make_ids(p, 40); assert False
        except SystemExit as e: assert "seed guard" in str(e)

def test_unpack_strip_and_pack_delete():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src"); os.makedirs(f"{src}/crater15"); os.makedirs(f"{src}/probe/transfer_final"); os.makedirs(f"{src}/results/crater15_eval")
        touch(src, "crater15/base_selfplay_eval.py", "probe/transfer_final/run_base_eval.py", "results/crater15_eval/manifest.json")
        t = os.path.join(d, "c.tar"); 
        with tarfile.open(t, "w") as tf: tf.add(src, arcname="crater")
        dest = os.path.join(d, "home/Agent/career/workspace/crater"); r = H.unpack(t, dest); assert r["stripped_top_dir"] and not r["missing"] and os.path.exists(f"{dest}/crater15/base_selfplay_eval.py")
        root = os.path.join(d, "root"); os.makedirs(f"{root}/weights/model"); touch(f"{root}/weights/model", "x.safetensors")
        os.makedirs(f"{dest}/results/crater15_eval_runs/tg-light"); open(f"{dest}/results/crater15_eval_runs/tg-light/report.json", "w").write(json.dumps(rep(400, 0.95, 0.01, 900)))
        p = H.pack(root, "tg", dest); assert os.path.exists(p["pack"]) and not p["weights_deleted"] and os.path.isdir(f"{root}/weights/model")
        p = H.pack(root, "tg", dest, delete_weights="/tmp"); assert "delete_refused" in p and os.path.isdir("/tmp")
        p = H.pack(root, "tg", dest, delete_weights=f"{root}/weights/model"); assert p["weights_deleted"] and not os.path.exists(f"{root}/weights/model")
        with tarfile.open(p["pack"]) as tf: assert any(n.endswith("report.json") for n in tf.getnames()) and "REPORT.md" in tf.getnames()

def sh(*args):
    r = subprocess.run(["bash", SH, *args], capture_output=True, text=True, env=dict(os.environ, HOME="/tmp/fakehome-rented-test")); return r.returncode, r.stdout + r.stderr

def test_arg_parsing_and_dry_run():
    rc, o = sh(); assert rc == 2
    rc, o = sh("--bogus", "all"); assert rc == 2 and "unknown option" in o
    with tempfile.TemporaryDirectory() as d:
        rc, o = sh("--dry-run", "--root", d, "--crater-tar", "/x.tar", "--weights", "/w", "--tag", "t", "--light", "40", "--two-stage", "all")
        assert rc == 0 and "base_selfplay_eval.py run" in o and "--temperature 0.6 --top-p 0.95 --max-tokens 4096" in o and "--ids" in o and "gate --report" in o and "--two-stage" in o
        assert "run_base_eval.py" not in o, "light run must not start the transfer stage"
        assert "vllm==0.32.0" in o and "--python 3.12" in o and "unpack --tar /x.tar --dest /tmp/fakehome-rented-test/Agent/career/workspace/crater" in o
        assert not os.listdir(d), "dry run must write nothing"
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "--tag", "t", "--games", "240", "games", "transfer", "pack", "--delete-weights-after-pack")
        assert rc == 0 and "--limit" not in o and "run_base_eval.py run" in o and "--set 1275" in o and "--max-tokens 4096" in o and "--delete-weights /w" in o
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "--games", "60", "games"); assert "--limit 60" in o
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "pack"); assert "--delete-weights" not in o
        rc, o = sh("--dry-run", "--root", d, "nonsense"); assert rc != 0 and "unknown stage" in o

def test_game_score_stages():
    with tempfile.TemporaryDirectory() as d:
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "--tag", "m", "--prev-weights", "/p", "game_score_bot", "game_score_prev")
        assert rc == 0 and "game_score.py run" in o and "--b bot:naive:12" in o and "--per-type 30 --seats parity" in o and "--b model:http://127.0.0.1:8001@crater-model-prev" in o and "--gpu-memory-utilization 0.42" in o
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "game_score_teacher"); assert rc != 0 and "--yes-api AND --max-usd" in o and "game_score.py" not in o
        rc, o = sh("--dry-run", "--root", d, "--weights", "/w", "--yes-api", "--max-usd", "5", "game_score_teacher"); assert rc == 0 and "--b teacher --tag" in o and "--yes-api --max-usd 5" in o
        rc, o = sh("--dry-run", "--root", d, "--crater-tar", "/x", "--weights", "/w", "all"); assert "game_score" not in o, "all never includes the paid teacher stage"

def test_stop_file_and_done_files():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/state"); open(f"{d}/STOP", "w").write("")
        rc, o = sh("--root", d, "--weights", "/w", "games"); assert rc == 0 and "STOP file present" in o
        os.remove(f"{d}/STOP"); open(f"{d}/state/pack-t.done", "w").write("x")
        rc, o = sh("--root", d, "--weights", "/w", "--tag", "t", "pack"); assert "already done" in o

if __name__ == "__main__":
    fails = 0; tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        try: f(); print("PASS", n)
        except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print(f"{len(tests)-fails}/{len(tests)} passed"); sys.exit(1 if fails else 0)
