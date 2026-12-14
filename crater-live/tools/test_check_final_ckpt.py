""" CPU test. Run: python3 tools/test_check_final_ckpt.py"""
import json, os, sys, tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_final_ckpt as C


def mk(d, cfg=True, w=b"x", gs=207, ms=207):
    os.makedirs(d, exist_ok=True)
    if cfg: open(os.path.join(d, "config.json"), "w").write("{}")
    if w is not None: open(os.path.join(d, "model.safetensors"), "wb").write(w)
    if gs is not None: json.dump({"global_step": gs, "max_steps": ms}, open(os.path.join(d, "trainer_state.json"), "w"))


def test_all():
    t = tempfile.mkdtemp()
    mk(t + "/ok"); assert C.check(t + "/ok", 207) == (True, "")
    assert not C.check(t + "/ok", 200)[0]
    mk(t + "/mid", gs=200); assert not C.check(t + "/mid")[0]                 # checkpoint-200 of 207: no final save
    mk(t + "/nocfg", cfg=False); assert not C.check(t + "/nocfg")[0]
    mk(t + "/empty", w=b""); assert not C.check(t + "/empty")[0]
    mk(t + "/now", w=None); assert not C.check(t + "/now")[0]
    assert not C.check(t + "/missing")[0]


if __name__ == "__main__":
    test_all(); print("ok")
