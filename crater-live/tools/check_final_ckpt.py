#!/usr/bin/env python3
""" assert the FINAL SFT checkpoint is complete BEFORE FINAL_PATH is written (so before DONE, the gate and any upload).
Run: check_final_ckpt.py CKPT_DIR [--expect-step N]. Needs config.json + non-empty *.safetensors; trainer_state.json (if present) must have global_step == max_steps
(transformers DefaultFlowCallback.on_step_end saves at global_step >= max_steps even when max_steps % save_steps != 0: trainer_callback.py:602-604). Exit 0 ok, 4 not."""
import glob, json, os, sys


def check(d, expect_step=None):
    """-> (ok, why)"""
    if not os.path.isdir(d): return False, f"{d} is not a directory"
    if not os.path.isfile(os.path.join(d, "config.json")): return False, "config.json missing"
    st = [f for f in glob.glob(os.path.join(d, "*.safetensors"))]
    if not st or any(os.path.getsize(f) == 0 for f in st): return False, "no safetensors, or an empty one"
    p = os.path.join(d, "trainer_state.json")
    if os.path.isfile(p):
        try: s = json.load(open(p))
        except ValueError: return False, "trainer_state.json unreadable"
        if s.get("max_steps") and s.get("global_step") != s["max_steps"]: return False, f"global_step {s.get('global_step')} != max_steps {s['max_steps']}: not the final step"
        if expect_step is not None and s.get("global_step") != expect_step: return False, f"global_step {s.get('global_step')} != expected {expect_step}"
    return True, ""


if __name__ == "__main__":
    a = sys.argv[1:]; es = int(a[a.index("--expect-step") + 1]) if "--expect-step" in a else None
    ok, why = check(a[0], es)
    if not ok: print(f"final checkpoint check FAILED: {why} ({a[0]})", file=sys.stderr); sys.exit(4)
    print(f"final checkpoint ok: {a[0]}")
