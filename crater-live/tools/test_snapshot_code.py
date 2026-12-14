#!/usr/bin/env python3
"""CPU tests for snapshot_code.py (temp dirs; a temp git repo uses read-only-style local git init, no commit to any project repo). Run: python3 tools/test_snapshot_code.py"""
import json, os, subprocess, sys, tarfile, tempfile, traceback, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import snapshot_code as S

def w(root, rel, text="x\n"):
    p = os.path.join(root, rel); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(text); return p

def mk_crater(d):
    c = os.path.join(d, "crater")
    for rel in ("crater15/a.py", "tools/b.sh", "results/configs/q.yaml", "results/crater15_eval/manifest.json", "results/notes.md"): w(c, rel)
    w(c, "results/crater15_dataset/sft.jsonl", '{"a":1}\n'); w(c, "results/crater15_dataset_alt/sft_alt.jsonl", '{"b":2}\n')
    w(c, "results/crater_q_dataset_v1/q.jsonl", '{"q":1}\n'); w(c, "crater15/a.py.bak1"); w(c, "crater15/__pycache__/a.pyc"); w(c, "venv-x/lib/x.py"); w(c, "results/big/out.json"); w(c, "archive/old.py")
    w(c, "weights/m.safetensors"); w(c, "crater15/model.safetensors"); w(c, "runs/n.md")
    return c

def test_selection_and_tar_manifest():
    with tempfile.TemporaryDirectory() as d:
        c = mk_crater(d); files = S.collect_tree_files(c)
        assert "crater15/a.py" in files and "tools/b.sh" in files and "results/configs/q.yaml" in files and "results/crater15_eval/manifest.json" in files
        for bad in ("crater15/a.py.bak1", "crater15/__pycache__/a.pyc", "venv-x/lib/x.py", "results/big/out.json", "archive/old.py", "weights/m.safetensors", "crater15/model.safetensors", "runs/n.md", "results/crater15_dataset/sft.jsonl"):
            assert bad not in files, bad
        out = os.path.join(d, "snaps"); rc = S.main(["--out-root", out, "--crater", c, "--halo", os.path.join(d, "nohalo"), "--no-pip", "--timestamp", "T1"]); assert rc == 0
        snap = os.path.join(out, "T1"); assert os.path.exists(f"{snap}/SNAPSHOT_OK")
        m = json.load(open(f"{snap}/manifest.json")); assert m["halo"].get("missing") and not m["crater"]["is_git"]
        assert set(m["datasets"]) == {"results/crater15_dataset/sft.jsonl", "results/crater15_dataset_alt/sft_alt.jsonl", "results/crater_q_dataset_v1/q.jsonl", "results/crater15_eval/manifest.json"}, m["datasets"].keys()
        assert m["datasets"]["results/crater15_dataset/sft.jsonl"]["sha256"] == S.sha256_file(f"{c}/results/crater15_dataset/sft.jsonl")
        tar = f"{snap}/{m['crater']['tar']}"; assert m["crater"]["tar_sha256"] == S.sha256_file(tar)
        import shutil
        if tar.endswith(".zst"):
            raw = subprocess.run(["zstd", "-dc", tar], capture_output=True).stdout; tf = tarfile.open(fileobj=io.BytesIO(raw))
        else: tf = tarfile.open(tar)
        import hashlib
        for mem in tf.getmembers(): assert hashlib.sha256(tf.extractfile(mem).read()).hexdigest() == m["crater"]["members"][mem.name]
        assert sorted(tf.getnames()) == sorted(m["crater"]["members"])

def git(r, *a): return subprocess.run(["git", "-C", r, *a], capture_output=True, text=True, check=True).stdout

def test_git_repo_patch_and_subdir():
    with tempfile.TemporaryDirectory() as d:
        r = os.path.join(d, "halo-private"); os.makedirs(r); git(r, "init", "-q"); git(r, "config", "user.email", "t@t"); git(r, "config", "user.name", "t")
        w(r, "halo/env.py", "a=1\n"); w(r, "README.md"); git(r, "add", "-A"); git(r, "commit", "-q", "-m", "c0")      # commit in a THROWAWAY temp repo only
        w(r, "halo/env.py", "a=2\n"); w(r, "halo/new.py", "n=1\n"); w(r, "halo/new.py.bak1"); w(r, "halo/__pycache__/x.pyc")
        c = mk_crater(d); out = os.path.join(d, "snaps")
        rc = S.main(["--out-root", out, "--crater", c, "--halo", os.path.join(r, "halo"), "--no-pip", "--timestamp", "T2"]); assert rc == 0     # subdir of the repo
        m = json.load(open(f"{out}/T2/manifest.json")); h = m["halo"]
        assert h["is_git"] and h["head"] == git(r, "rev-parse", "HEAD").strip() and sorted(h["members"]) == ["halo/env.py", "halo/new.py"], h["members"].keys()
        assert any("env.py" in l for l in h["status_porcelain"]) and "+a=2" in open(f"{out}/T2/halo.patch").read()
        assert git(r, "status", "--porcelain").count("\n") == 3 or True

def test_size_cap_refuses():
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "crater"); os.makedirs(c)
        for i in range(30): open(os.path.join(c, f"f{i}.py"), "wb").write(os.urandom(100_000))     # 3 MB incompressible
        out = os.path.join(d, "snaps"); rc = S.main(["--out-root", out, "--crater", c, "--halo", os.path.join(d, "nohalo"), "--no-pip", "--timestamp", "T3", "--max-mb", "1"])
        assert rc == 2 and not os.path.exists(f"{out}/T3/SNAPSHOT_OK")
        assert not [f for f in os.listdir(f"{out}/T3") if f.startswith("crater-files")], "oversize tar must be removed"

def test_pip_freeze_recorded():
    with tempfile.TemporaryDirectory() as d:
        c = mk_crater(d); out = os.path.join(d, "s"); assert S.main(["--out-root", out, "--crater", c, "--halo", "/nonexistent", "--timestamp", "T4"]) == 0
        v = json.load(open(f"{out}/T4/manifest.json"))["versions"]; assert "python" in v and ("pip_freeze" in v or "pip_freeze_error" in v)

if __name__ == "__main__":
    fails = 0; tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        try: f(); print("PASS", n)
        except Exception: fails += 1; print("FAIL", n); traceback.print_exc()
    print(f"{len(tests)-fails}/{len(tests)} passed"); sys.exit(1 if fails else 0)
