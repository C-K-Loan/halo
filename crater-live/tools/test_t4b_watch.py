import json, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t4b_watch as W
def row(u, own=0.4, mc=150, st=300.0, tok=1500): return {"update": u, "metrics": {"outcome/own_invalid_end": own, "moves_collected": mc, "step_time": st, "outcome/out_tokens_est": tok}}
def test_ok(): e = W.evaluate([row(1), row(3), row(5)]); assert e["trigger"] is None and e["report"] and "0.4" in e["report"]
def test_slow(): assert "900" in W.evaluate([row(1, st=1000.0)])["trigger"]
def test_no_valid(): assert "no valid move" in W.evaluate([row(1, mc=0)])["trigger"]
def test_no_report_before_3(): assert W.evaluate([row(1), row(3)])["report"] is None
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
    print("all passed")
