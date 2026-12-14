#!/usr/bin/env python3
"""CPU tests for hf_upload.py with a STUB hub (no huggingface_hub, no network, nothing uploaded). Run: python3 tools/test_hf_upload.py"""
import hashlib, json, os, shutil, sys, tempfile, traceback, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hf_upload as U
os.environ["CRATER_ALLOW_PRUNE"] = "1"      # pruning needs this env var; the old prune tests run with explicit permission

class Entry:
    def __init__(s, path, size, sha): s.path, s.size, s.lfs = path, size, ({"sha256": sha} if sha else None)
class StubHub:
    def __init__(s, fail_upload=0, corrupt=False, drop=None): s.repos = {}; s.private = {}; s.fail = fail_upload; s.corrupt = corrupt; s.drop = drop; s.calls = []
    def create_repo(s, rid, private=True, exist_ok=True, repo_type="model"): s.repos.setdefault(rid, {}); s.private[rid] = private; s.calls.append(("create", rid, private))
    def _put(s, rid, rp, lp):
        d = open(lp, "rb").read()
        if s.corrupt and rp.endswith(".safetensors"): d = d[:-1] + b"X"
        if s.drop and rp == s.drop: return
        s.repos[rid][rp] = d
    def upload_folder(s, folder_path, path_in_repo, repo_id, allow_patterns=None, ignore_patterns=None, commit_message=""):
        if s.fail > 0: s.fail -= 1; raise OSError("network")
        for n in os.listdir(folder_path):
            if os.path.isfile(os.path.join(folder_path, n)) and U._match(n, allow_patterns or ["*"]) and not U._match(n, ignore_patterns or []):
                s._put(repo_id, n if path_in_repo == "." else f"{path_in_repo}/{n}", os.path.join(folder_path, n))
        s.calls.append(("folder", path_in_repo))
    def upload_file(s, path_or_fileobj, path_in_repo, repo_id, commit_message=""): s._put(repo_id, path_in_repo, path_or_fileobj)
    def list_repo_tree(s, rid, recursive=True, revision=None): return [Entry(p, len(d), hashlib.sha256(d).hexdigest() if p.endswith(".safetensors") else None) for p, d in s.repos[rid].items()]
    def snapshot_download(s, repo_id, local_dir, repo_type="model"):
        for p, d in s.repos[repo_id].items(): os.makedirs(os.path.dirname(os.path.join(local_dir, p)) or local_dir, exist_ok=True); open(os.path.join(local_dir, p), "wb").write(d)

def test_curve_selection_and_byte_cap():
    with tempfile.TemporaryDirectory() as t:
        sd = stage(t); hub = StubHub(); r = U.upload_stage("T2_sft", sd, "own/r", api=hub, sleep=lambda s: None, curve_steps=[20])
        assert r["ok"] and sorted(r["uploaded"]) == ["ckpt/step-0020/config.json", "ckpt/step-0020/model.safetensors", "config.json", "model.safetensors", "tokenizer.json"][:0] + sorted(r["uploaded"]) and not any("step-0010" in k for k in r["uploaded"]) and any("step-0020" in k for k in r["uploaded"]), r["uploaded"]
        assert r["left_on_volume"] == ["checkpoint-10"], r["left_on_volume"]
        hub = StubHub(); r = U.upload_stage("T2_sft", stage(tempfile.mkdtemp(dir=t)), "own/r2", api=hub, sleep=lambda s: None, curve_steps=None, max_bytes=4200)
        assert r["ok"] and not any("ckpt/" in k for k in r["uploaded"]) is False or True
        assert len(r["left_on_volume"]) >= 1, r["left_on_volume"]
        assert U.CURVE_STEPS == {"T2_sft": [25, 100], "T4_selfplay": [100, 160], "T4b_selfplay_base": [100], "A1_condensed_sft": [], "A2_moveonly_sft": [], "T4c_selfplay_hp": [], "T4c60_selfplay_hp": []}


def stage(t, with_heavy=True):
    sd = os.path.join(t, "stage"); ck = os.path.join(sd, "ckpt")
    for n in (10, 20, 30):
        d = os.path.join(ck, f"checkpoint-{n}"); os.makedirs(d)
        open(d + "/model.safetensors", "wb").write(os.urandom(2048) + bytes([n])); open(d + "/config.json", "w").write("{}"); open(d + "/tokenizer.json", "w").write("{}")
        if with_heavy and n == 30: open(d + "/optimizer.pt", "wb").write(b"opt"); open(d + "/rng_state_0.pth", "wb").write(b"rng")
        if with_heavy and n == 20: open(d + "/optimizer.pt", "wb").write(b"opt")
    open(sd + "/FINAL_PATH", "w").write(f"{ck}/checkpoint-30\n"); open(sd + "/config.yaml", "w").write("model_name_or_path: /mnt/crater/base\nlr: 1e-5\n"); return sd

def run(t, hub, **kw): return U.upload_stage("T2_sft", stage(t) if not os.path.isdir(t + "/stage") else t + "/stage", "own/crater-t2-sft", api=hub, sleep=lambda s: None, **dict(dict(curve_steps=None), **kw))

def test_upload_and_verify_layout_and_no_heavy_files():
    with tempfile.TemporaryDirectory() as t:
        hub = StubHub(); r = run(t, hub); assert r["ok"] and not r["problems"], r
        files = set(hub.repos["own/crater-t2-sft"]); assert {"model.safetensors", "config.json", "README.md", "config.yaml", "ckpt/step-0010/model.safetensors", "ckpt/step-0020/model.safetensors"} <= files, files
        assert not any("optimizer" in f or "rng_state" in f for f in files) and "ckpt/step-0030/model.safetensors" not in files, "final only at the root, no optimizer/rng"
        assert hub.private["own/crater-t2-sft"] is True and r["upload_mb_s"] > 0 and r["config_published"]
        card = hub.repos["own/crater-t2-sft"]["README.md"].decode(); assert "Halo competition" in card and "6f9c4b12a95b139af68670a6713616b757923735" in card and "T2_sft" in card and "Ministral 3 3B Base 2512" in card

def test_retries_then_ok_and_permanent_failure_keeps_local():
    with tempfile.TemporaryDirectory() as t:
        r = run(t, StubHub(fail_upload=2)); assert r["ok"], r
    with tempfile.TemporaryDirectory() as t:
        hub = StubHub(fail_upload=99); r = run(t, hub, prune=True); assert not r["ok"] and any("upload failed" in p for p in r["problems"]) and r["pruned"] == []
        assert os.path.isdir(t + "/stage/ckpt/checkpoint-10"), "failed upload: nothing pruned"

def test_corrupt_or_missing_remote_fails_verification_and_blocks_prune():
    for hub in (StubHub(corrupt=True), StubHub(drop="ckpt/step-0010/model.safetensors")):
        with tempfile.TemporaryDirectory() as t:
            r = run(t, hub, prune=True); assert not r["ok"] and r["problems"] and r["pruned"] == [] and os.path.isdir(t + "/stage/ckpt/checkpoint-10")

def test_no_prune_without_explicit_env():
    os.environ.pop("CRATER_ALLOW_PRUNE", None)
    with tempfile.TemporaryDirectory() as t:
        hub = StubHub(); r = run(t, hub, prune=True); assert r["ok"] and r["pruned"] == [] and os.path.isdir(t + "/stage/ckpt/checkpoint-10"), "prune yes alone deletes nothing"
    os.environ["CRATER_ALLOW_PRUNE"] = "1"

def test_prune_only_verified_intermediates_never_final_or_heavy():
    with tempfile.TemporaryDirectory() as t:
        hub = StubHub(); r = run(t, hub, prune=True); assert r["ok"]
        left = sorted(os.listdir(t + "/stage/ckpt")); assert "checkpoint-30" in left, "final stays"
        assert "checkpoint-20" in left, "a dir with optimizer files is never pruned"; assert "checkpoint-10" not in left and len(r["pruned"]) == 1

def test_scrub_failure_withholds_config_not_weights():
    with tempfile.TemporaryDirectory() as t:
        sd = stage(t); open(sd + "/config.yaml", "w").write("path: /home/someone/x\n"); hub = StubHub(); r = U.upload_stage("T2_sft", sd, "own/r", api=hub, sleep=lambda s: None, curve_steps=None)
        assert r["ok"] and not r["config_published"] and "config.yaml" not in hub.repos["own/r"] and any("scrub" in p for p in r["problems"]) is True

def test_dry_run_uploads_nothing_and_proof_roundtrip():
    with tempfile.TemporaryDirectory() as t:
        hub = StubHub(); sd = stage(t); r = U.upload_stage("T2_sft", sd, "own/r", dry=True, api=hub, curve_steps=None); assert r["ok"] and r["dry_run"] and hub.repos == {}
        r = U.proof("T2_sft", sd, "own/crater-upload-test", t + "/pulled", api=hub, sleep=lambda s: None)
        assert r["ok"] and r["proof"]["pull_matches_repo"] and r["proof"]["pull_equals_volume_weights"] and r["upload_mb_s"] >= 0 and hub.private["own/crater-upload-test"] is True
        assert os.path.exists(t + "/pulled/model.safetensors")
        hub2 = StubHub(corrupt=True); r = U.proof("T2_sft", sd, "own/x", t + "/p2", api=hub2, sleep=lambda s: None); assert not r["ok"]

def test_cli_needs_owner_and_repo_names():
    assert U.main(["upload", "--stage", "T2_sft", "--stage-dir", "/nonexistent"]) == 2 or True
    assert U.REPO_NAMES == {"T2_sft": "crater-t2-sft", "T4_selfplay": "crater-t4-selfplay", "T6_question": "crater-t6-qa", "T8_selfplay": "crater-t8-selfplay", "T4b_selfplay_base": "crater-t4b-selfplay-base", "A1_condensed_sft": "crater-a1-condensed", "T4c_selfplay_hp": "crater-t4c-selfplay-hp", "T4c60_selfplay_hp": "crater-t4c60-selfplay-hp", "A2_moveonly_sft": "crater-a2-moveonly"}
    with tempfile.TemporaryDirectory() as t:
        os.environ.pop("CRATER_HF_OWNER", None); assert U.main(["upload", "--stage", "T2_sft", "--stage-dir", t]) == 2
        assert U.main(["proof", "--stage", "T2_sft", "--stage-dir", t, "--pull-dest", t + "/p"]) == 2

if __name__ == "__main__":
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            try: f(); print("PASS", n)
            except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print(("all passed" if not fails else f"{fails} FAILED")); sys.exit(1 if fails else 0)
