import sys, os, json, math
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import refill_n1 as R

def mv(sd, dl): return {"sd": sd, "dl": dl, "out": 1, "far": 1, "hit": int(dl > 0)}   # off-map and far stay IN under N1

def cache():
    gs = [{"mode": "sim", "type": t, "moves": [mv(0, 0), mv(5, 3), mv(3, 3), mv(4, 9)]} for t in R.TYPES for _ in range(2)]
    return {"games": gs, "finished": {"sim": {t: 2 for t in R.TYPES}, "alt": {t: 2 for t in R.TYPES}}}

def test_n1_rule():
    c = R.count(cache())
    assert c["sim"]["T1"]["rows"] == 6          # sd 5 > dl 3 dropped; sd == dl kept; off-map kept
    assert c["sim"]["T1"]["yield"] == 3.0 and c["alt"]["T1"]["rows"] == 0

def test_need_and_pairing():
    c = R.count(cache()); n = R.need_games(c)
    assert n["sim"]["T1"] == math.ceil((273 - 6) / 3) and n["alt"]["T1"] is None   # alt has no yield
    p = R.paired({"sim": {t: 5 for t in R.TYPES}, "alt": {t: 0 for t in R.TYPES}})
    assert all(v == 6 for v in p.values())
    assert R.paired({"sim": {t: 0 for t in R.TYPES}, "alt": {t: 0 for t in R.TYPES}})["T4"] == 0
    assert R.TARGET == 273

def test_stop_check():
    c = R.count(cache()); s = R.stop_check(c, target=6)
    assert s["sim"]["T1"]["reached"] and not s["alt"]["T1"]["reached"]

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f()
    print("ok")
