#!/usr/bin/env python3
"""math_qa student runner for gpuhost. NEW script, same loading as tools/curve_eval.py: HF snapshot_download of ONE checkpoint at a time (T2 step 25 = CKL/agent-armageddon-t2-sft-ckpts ckpt/step-0025,
T2 final = repo root files via subfolder "."), served with tools/rented_eval.sh (check_format serve ... stop-server, vLLM mistral format flags), then tools/math_qa.py run --free against the local server.
Needs the GPU lease like curve_eval: the script refuses to start if ~/GPUHOST_PLAY exists. 40 requests x 2000 tokens max, minutes. Base = a LOCAL weights dir (--base-weights, default the curve_eval BASE weights dir env CURVE_BASE_W).
  python3 tools/math_qa_student.py --dry-run                 (prints the plan only)
  python3 tools/math_qa_student.py --base-weights ~/crater-eval/weights/base-model [--only base,t2_25,t2_final]"""
import argparse, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CR = os.path.normpath(os.path.join(HERE, "..")); HOME = os.path.expanduser("~")
VENV = os.path.join(HOME, "crater-eval"); BASE_TOK = os.environ.get("CURVE_BASE_TOK", os.path.join(VENV, "weights/base-tokenizer")); PORT = os.environ.get("CURVE_PORT", "8010")
CKPTS = [("base", None, None, None), ("t2_25", "CKL/agent-armageddon-t2-sft-ckpts", "ckpt/step-0025", None), ("t2_final", "CKL/agent-armageddon-t2-sft-ckpts", "ckpt/step-0207", None)]   # confirm the T2 final repo/subfolder in results/curve_eval_list.csv (step=final row)
def sh(cmd, **kw): print("+", " ".join(cmd), flush=True); return subprocess.run(cmd, **kw).returncode
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--base-weights", default=os.environ.get("CURVE_BASE_W", ""))
    ap.add_argument("--max-tokens", default="2000", help="comma list; each value = one pass in the same server session, label suffix _t<N> for N != 2000"); ap.add_argument("--only", default="base,t2_25,t2_final"); ap.add_argument("--out", default=os.path.join(CR, "results/aim_probe")); a = ap.parse_args()
    if os.path.exists(os.path.join(HOME, "GPUHOST_PLAY")): raise SystemExit("~/GPUHOST_PLAY exists: GPU is not ours, not starting")
    for label, repo, sub, rev in CKPTS:
        if label not in a.only.split(","): continue
        root = os.path.join(VENV, "state_mathqa_" + label); wd = os.path.join(VENV, "mathqa_w_" + label)
        env = dict(os.environ, CRATER_EVAL_ROOT=root, VENV_SRV=os.path.join(VENV, "venv-vllm"), VENV_CLI=os.path.join(VENV, "venv-client"), PORT=PORT, HF_HOME=os.path.join(VENV, "hf-cache"), KILL_SERVER_ON_EXIT="0")
        pre = ["bash", os.path.join(CR, "tools/rented_eval.sh"), "--no-setup", "--root", root, "--base-weights", BASE_TOK, "--tag", "mathqa-" + label, "--force", "--port", PORT, "--served-name", "crater-model"]
        if repo is None:
            if not a.base_weights: raise SystemExit("--base-weights (local base model dir) required for 'base'")
            w = os.path.expanduser(a.base_weights)
        elif a.dry_run: w = wd
        else:
            from huggingface_hub import snapshot_download
            kw = {"allow_patterns": ["*.json", "*.safetensors", "*.jinja"], "ignore_patterns": ["ckpt/*"]} if sub == "." else {"allow_patterns": [sub + "/*"]}
            snapshot_download(repo, revision=rev, local_dir=wd, **kw); w = wd if sub == "." else os.path.join(wd, sub)
        qa = [[sys.executable, os.path.join(HERE, "math_qa.py"), "run", "--label", label + ("" if mt == "2000" else "_t" + mt), "--model", "crater-model", "--base-url", f"http://127.0.0.1:{PORT}/v1", "--free", "--max-tokens", "2000", "--out", a.out] for mt in a.max_tokens.split(",")]
        cmds = [pre + ["--weights", w, "check_format", "serve"], qa[0], pre + ["--weights", w, "stop-server"]]
        if a.dry_run: [print("DRY +", " ".join(c)) for c in cmds]; continue
        sys.path.insert(0, HERE); import curve_eval as CE, threading
        if not a.dry_run and not CE.acquire_gpu(): print("no GPU lease: not starting", label); continue
        done_ev = threading.Event()
        if not a.dry_run: threading.Thread(target=CE.lease_watch, args=(os.path.join(root, "STOP"), done_ev, env), daemon=True).start()
        try:
            if sh(cmds[0], env=env) == 0:
                for mt, q in zip(a.max_tokens.split(","), qa): sh(q, env=dict(env, MATHQA_MAXTOK=mt))
        finally:
            done_ev.set(); sh(cmds[2], env=env)
            if not a.dry_run: CE.release_gpu()
            if repo: shutil.rmtree(wd, ignore_errors=True)
if __name__ == "__main__": main()
