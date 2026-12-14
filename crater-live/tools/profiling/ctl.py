""" start/stop the sampler from Python wrappers (modal_app, modal_session, minilineage, smoke_bench). Stdlib only; every call is best effort: a profiling failure NEVER fails a run.
CRATER_PROFILE=0 turns all of it off."""
import os, signal, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def enabled(): return os.environ.get("CRATER_PROFILE", "1") != "0"


def start(run_dir, name="sampler", interval=None, vllm_port=None):
    """Popen of sampler.py in its own process group, or None (disabled / failed)."""
    if not enabled(): return None
    try:
        cmd = [sys.executable, "-I", os.path.join(HERE, "sampler.py"), run_dir, "--name", name]
        if interval: cmd += ["--interval", str(interval)]
        if vllm_port: cmd += ["--vllm-port", str(vllm_port)]
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except Exception: return None


def stop(p, wait=5.0):
    if p is None: return
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=wait)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
