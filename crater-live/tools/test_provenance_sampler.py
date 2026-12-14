"""CPU test of provenance_sampler: checkpoint sha256 manifest (settled dirs only, once per step), tokens per update + cumulative (resume-safe), start files."""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provenance_sampler as P
def mk(run):
    for st in (20, 40):
        d = os.path.join(run, "ckpt", f"checkpoint-{st}"); os.makedirs(d); open(os.path.join(d, "model.safetensors"), "wb").write(os.urandom(100 + st)); open(os.path.join(d, "trainer_state.json"), "w").write("{}"); open(os.path.join(d, "optimizer.pt"), "wb").write(b"x")
    old = time.time() - 600; [os.utime(os.path.join(r, f), (old, old)) for r, _, fs in os.walk(os.path.join(run, "ckpt")) for f in fs]
    d = os.path.join(run, "ckpt", "checkpoint-60"); os.makedirs(d); open(os.path.join(d, "model.safetensors"), "wb").write(b"fresh"); open(os.path.join(d, "trainer_state.json"), "w").write("{}")   # not settled
    os.makedirs(os.path.join(run, "ckpt", "persample"))
    for u in (1, 2):
        with open(os.path.join(run, "ckpt", "persample", f"upd-{u:06d}.jsonl"), "w") as f:
            for i in range(3): f.write(json.dumps({"sample_id": i, "reply_tokens": 10 * u, "prompt_tokens": 100, "reward": 1.0, "invalid": False}) + "\n")
        os.utime(os.path.join(run, "ckpt", "persample", f"upd-{u:06d}.jsonl"), (old, old))
def test_all():
    with tempfile.TemporaryDirectory() as run:
        mk(run); P.step_ckpts(run, 60); P.tokens(run, 30); P.step_ckpts(run, 60); P.tokens(run, 30)      # second pass: nothing duplicated
        L = [json.loads(l) for l in open(os.path.join(run, "ckpt", "checkpoint_sha256.jsonl"))]
        assert [x["step"] for x in L] == [20, 40] and L[0]["files"]["model.safetensors"]["sha256"] == P.sha256_file(os.path.join(run, "ckpt", "checkpoint-20", "model.safetensors")) and "sha256" not in L[0]["files"]["optimizer.pt"]
        T = [json.loads(l) for l in open(os.path.join(run, "ckpt", "tokens_seen.jsonl"))]
        assert [t["update_file"] for t in T] == ["upd-000001.jsonl", "upd-000002.jsonl"] and T[0]["sums"] == {"reply_tokens": 30, "prompt_tokens": 300} and T[1]["cumulative"] == {"reply_tokens": 90, "prompt_tokens": 600}
        P.start_files(run, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        assert os.path.exists(os.path.join(run, "provenance", "halo_git_sha.txt")) and os.path.getsize(os.path.join(run, "provenance", "pip_freeze_training.txt")) > 0
if __name__ == "__main__": test_all(); print("all passed")
