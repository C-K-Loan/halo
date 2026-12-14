#!/usr/bin/env python3
"""CPU tests for copy_off.py with a stub `modal volume get`. Run: python3 tools/test_copy_off.py"""
import json, os, shutil, subprocess, sys, tempfile, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import copy_off as C

def mk(t):
    vol = t + "/vol/W/stages"; sd = vol + "/T2_eval_s1"; os.makedirs(sd + "/results/crater15_base_eval/transfer/T2f"); os.makedirs(sd + "/results/game_score/x"); os.makedirs(sd + "/ckpt/checkpoint-1"); os.makedirs(sd + "/profile")
    for p, d in (("stage.log", "log"), ("DONE", "{}"), ("FINAL_PATH", "/x"), ("results/game_score/x/summary.json", "{}"), ("results/crater15_base_eval/transfer/T2f/raw_replies.jsonl", "GPQA text"), ("results/crater15_base_eval/transfer/T2f/report.json", "{}"),
                 ("ckpt/checkpoint-1/model.safetensors", "w"), ("ckpt/checkpoint-1/optimizer.pt", "o"), ("profile/stage.json", "{}"), ("config.yaml", "a: 1")): open(f"{sd}/{p}", "w").write(d)
    return vol, sd

def test_pack_excludes_weights_and_private_and_manifest_verifies():
    with tempfile.TemporaryDirectory() as t:
        vol, sd = mk(t); m = C.pack(sd); names = set(m["files"])
        assert {"stage.log", "DONE", "FINAL_PATH", "results/game_score/x/summary.json", "profile/stage.json", "config.yaml"} <= names, names
        assert not any("safetensors" in n or "optimizer" in n or "raw_replies" in n or "transfer" in n for n in names) and m["private"] is None and m["private_not_packed"] == 2
        m = C.pack(sd, with_private=True); assert set(m["private"]["files"]) == {"results/crater15_base_eval/transfer/T2f/raw_replies.jsonl", "results/crater15_base_eval/transfer/T2f/report.json"}
        assert not any("transfer" in n for n in m["files"]), "private files never in the public tar"

def stub_get(vol):
    def run(argv, capture_output=True, text=True):
        remote, to = argv[-2], argv[-1]; src = os.path.join(vol, remote.split("W/stages/", 1)[1] if "W/stages/" in remote else remote)
        ok = os.path.exists(src)
        if ok: os.makedirs(os.path.dirname(to), exist_ok=True); shutil.copy(src, to)
        return subprocess.CompletedProcess(argv, 0 if ok else 1, "", "" if ok else "not found")
    return run

def test_pull_verifies_sha_and_writes_pulled_ok_only_when_clean():
    with tempfile.TemporaryDirectory() as t:
        vol, sd = mk(t); C.pack(sd, with_private=True); dest = t + "/dest"
        r = C.pull("lineage1", ["T2_eval_s1"], dest, run=stub_get(vol)); assert r["ok"] and os.path.exists(dest + "/lineage1/PULLED_OK") and os.path.exists(dest + "/lineage1/T2_eval_s1/stage.log")
        assert not os.path.exists(dest + "/lineage1/T2_eval_s1/private_local_only"), "private only with --with-private"
        r = C.pull("lineage2", ["T2_eval_s1"], dest, with_private=True, run=stub_get(vol)); assert r["ok"] and os.path.exists(dest + "/lineage2/T2_eval_s1/private_local_only/results/crater15_base_eval/transfer/T2f/raw_replies.jsonl")
        with open(sd + "/COPYOFF.tar.gz", "ab") as f: f.write(b"x")                        # corrupt the tar on the Volume
        r = C.pull("lineage3", ["T2_eval_s1"], dest, run=stub_get(vol)); assert not r["ok"] and not os.path.exists(dest + "/lineage3/PULLED_OK") and "tar sha256" in json.dumps(r)
        r = C.pull("lineage4", ["T9_nothing"], dest, run=stub_get(vol)); assert not r["ok"] and not os.path.exists(dest + "/lineage4/PULLED_OK")

def test_queue_status_prints_finished_only_with_pulled_ok():
    import yaml; cfg = os.path.join(HERE, "..", "results", "configs", "lineage_queue_modal.yaml"); assert yaml.safe_load(open(cfg))["run_id"] == "lineage1"
    out = subprocess.run([sys.executable, f"{HERE}/queue_runner.py", "status", "--config", cfg, "--workdir", tempfile.mkdtemp()], capture_output=True, text=True).stdout
    assert "not finished (PULLED_OK absent)" in out, out[-300:]

if __name__ == "__main__":
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            try: f(); print("PASS", n)
            except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print("all passed" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
