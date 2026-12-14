"""CPU test of hf_upload.ckpts_stage with a stub hub: only settled weights checkpoints, exclusions, no trainer_state/optimizer files, path-leaking json withheld, manifest, visibility only at creation."""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_upload as U
class Stub:
    token = None
    def __init__(s): s.files = {}; s.created = []
    def create_repo(s, repo, private, exist_ok, repo_type): s.created.append((repo, private))
    def upload_folder(s, folder_path, path_in_repo, repo_id, allow_patterns, ignore_patterns, commit_message):
        for n in os.listdir(folder_path):
            if U._match(n, allow_patterns) and not U._match(n, ignore_patterns): s.files[f"{path_in_repo}/{n}"] = os.path.join(folder_path, n)
    def upload_file(s, path_or_fileobj, path_in_repo, repo_id, commit_message):
        import shutil; keep = tempfile.mkdtemp(); q = os.path.join(keep, path_in_repo.replace('/', '_')); shutil.copy(path_or_fileobj, q); s.files[path_in_repo] = q
    def list_repo_tree(s, repo, recursive=True, revision=None):
        class E:  # noqa
            def __init__(e, p, f): e.path, e.size, e.lfs = p, os.path.getsize(f), {"sha256": U.sha256_file(f)} if p.endswith(".safetensors") else None
        return [E(p, f) for p, f in s.files.items()]
def mk(root, steps, leak=False):
    for st in steps:
        d = os.path.join(root, "W/stages/S/ckpt", f"checkpoint-{st}"); os.makedirs(d)
        open(os.path.join(d, "model.safetensors"), "wb").write(os.urandom(64)); open(os.path.join(d, "trainer_state.json"), "w").write("{}"); open(os.path.join(d, "optimizer.pt"), "wb").write(b"x")
        open(os.path.join(d, "config.json"), "w").write('{"path": "/mnt/crater/x"}' if leak and st == 40 else "{}")
        t = time.time() - 3600; [os.utime(os.path.join(d, n), (t, t)) for n in os.listdir(d)]
def test_all():
    with tempfile.TemporaryDirectory() as r:
        mk(r, [20, 40, 60, 80]); open(os.path.join(r, 'W/stages/S/FINAL_PATH'), 'w').write(os.path.join(r, 'W/stages/S/ckpt/checkpoint-80')); api = Stub()
        res = U.ckpts_stage("S", "S", "O/x-ckpts", r, exclude_steps=[20], public=True, api=api, scrub=lambda p, run=None: (True, ""), sleep=lambda x: None)
        assert res["ok"], res; assert api.created == [("O/x-ckpts", False)]
        names = sorted(api.files); assert "ckpt/step-0040/model.safetensors" in names and "ckpt/step-0060/model.safetensors" in names and not any("step-0020" in n or "step-0080" in n for n in names), names   # 80 = final (newest) -> not here
        assert not any("trainer_state" in n or "optimizer" in n for n in names); assert "MANIFEST.json" in names and "README.md" in names
        m = json.load(open(api.files["MANIFEST.json"])); assert set(m["checkpoints"]) == {"step-0040", "step-0060"} and m["checkpoints"]["step-0040"]["files"]["model.safetensors"]["sha256"]
        import shutil; os.remove(os.path.join(r, 'W/stages/S/FINAL_PATH')); res3 = U.ckpts_stage('S', 'S', 'O/y', r, dry=True, only_steps=[80]); assert [k for k in res3['would_upload'] if 'safetensors' in k] == ['ckpt/step-0080/model.safetensors']   # unfinished stage: newest ckpt is ordinary
        res2 = U.ckpts_stage("S", "S", "O/x-ckpts", r, exclude_steps=[20], public=True, api=api, scrub=lambda p, run=None: (True, ""), sleep=lambda x: None); assert res2["ok"]
def test_unsettled_and_leak_and_include_final():
    with tempfile.TemporaryDirectory() as r:
        mk(r, [20, 40, 60], leak=True); d = os.path.join(r, "W/stages/S/ckpt/checkpoint-20"); os.utime(os.path.join(d, "model.safetensors"), None)
        res = U.ckpts_stage("S", "S", "O/x", r, dry=True, include_final=True)
        assert res["skipped_unsettled"] == ["checkpoint-20"] and any("config.json" in x for x in res["withheld_config_files"]); assert sorted(res["would_upload"]) == ["ckpt/step-0040/model.safetensors", "ckpt/step-0060/config.json", "ckpt/step-0060/model.safetensors"]
        res = U.ckpts_stage("S", "S", "O/x", r, dry=True, only_steps=[60], include_final=True); assert [k for k in res["would_upload"] if "safetensors" in k] == ["ckpt/step-0060/model.safetensors"]
def main():
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
    print("all passed")
if __name__ == "__main__": main()
