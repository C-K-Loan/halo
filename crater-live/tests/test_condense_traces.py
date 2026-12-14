import sys, os, json, tempfile, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import condense_traces as C

GAME = "Wind: +9. B1 x=36. A1 x=95. Reply with \\boxed{...}"
PROSE = "Let me think. " + "The distance is 59 columns and wind is +9 so I jump right 8 and shoot at angle 10 power 90. " * 6
TAIL = "\\boxed{jump=right bazooka angle=10 power=90 walk=0}"
def row(i=1): return {"messages": [{"role": "user", "content": GAME}, {"role": "assistant", "content": PROSE + "\n\n" + TAIL}], "meta": {"row_id": f"r{i}", "kind_id": "T1"}}
def args(**k):
    d = dict(inp="", out="", limit=0, target=0, max_sent=3, max_chars=420, move_only=False, no_context=False, on_fail="keep", workers=4, yes_api=True, max_usd=5.0); d.update(k); return types.SimpleNamespace(**d)

class Fake:
    def __init__(self, texts): self.texts = list(texts); self.n = 0
    def complete(self, s, u, m):
        self.n += 1; t = self.texts[min(self.n - 1, len(self.texts) - 1)]
        return {"text": t, "finish": "stop", "tin": 1000, "tout": 100}
GOOD = "Distance is 59 columns and wind +9 helps. So I jump right 8 and shoot angle 10 power 90."

def test_split_and_accept():
    p, t = C.split_reply(row()["messages"][1]["content"]); assert t == TAIL
    ok, why, full = C.accept(GOOD, row(), p, t, 3, 420); assert ok and full.endswith(TAIL), why
    assert not C.accept(GOOD + " \\boxed{x}", row(), p, t, 3, 420)[0]
    assert not C.accept("I shoot at 77.", row(), p, t, 3, 420)[0]            # invented number
    assert not C.accept("Jump.", row(), p, t, 3, 420)[0]                       # too short
    assert not C.accept(PROSE, row(), p, t, 3, 420)[0]                         # too long
    assert not C.accept(GOOD + " One. Two. Three.", row(), p, t, 3, 420)[0]    # >3 sentences

def run_with(texts, **k):
    d = tempfile.mkdtemp(); inp = os.path.join(d, "in.jsonl"); out = os.path.join(d, "out.jsonl")
    open(inp, "w").write("".join(json.dumps(row(i)) + "\n" for i in range(5)))
    cl = Fake(texts); man = C.run(args(inp=inp, out=out, **k), cl)
    return man, [json.loads(l) for l in open(out)] if man else None, cl

def test_ok_run_keeps_answer_and_prompt():
    man, rows, cl = run_with([GOOD])
    assert man["status"] == {"ok": 5} and all(r["meta"]["condensed"] for r in rows)
    for r in rows:
        assert r["messages"][0]["content"] == GAME and r["messages"][1]["content"].endswith("\n\n" + TAIL) and len(r["messages"][1]["content"]) < len(row()["messages"][1]["content"]) * .5

def test_retry_then_keep_original():
    man, rows, cl = run_with(["I shoot at 77."])                                   # always rejected
    assert man["status"] == {"fail:invented numbers": 5} or man["fail_share"] == 1.0
    assert all(r["messages"][1]["content"] == row()["messages"][1]["content"] and r["meta"]["condensed"] is False for r in rows) and cl.n == 15
    man, rows, cl = run_with(["I shoot at 77.", "Bad 77", GOOD]); assert man["fail_share"] == 0 or man["status"].get("ok_retry2") or man["status"].get("fail")

def test_drop_and_cap():
    man, rows, cl = run_with(["x 77"], on_fail="drop"); assert rows == []
    d = tempfile.mkdtemp(); inp = os.path.join(d, "in.jsonl"); open(inp, "w").write(json.dumps(row()) + "\n")
    assert C.run(args(inp=inp, out=os.path.join(d, "o.jsonl"), max_usd=0.0001), Fake([GOOD])) is None

def test_dry_run_sends_nothing(capsys=None):
    d = tempfile.mkdtemp(); inp = os.path.join(d, "in.jsonl"); open(inp, "w").write(json.dumps(row()) + "\n")
    cl = Fake([GOOD]); est = C.run(args(inp=inp, out=os.path.join(d, "o.jsonl"), yes_api=False, max_usd=0), cl)
    assert cl.n == 0 and est["rows"] == 1 and not os.path.exists(os.path.join(d, "o.jsonl"))

def test_move_only():
    d = tempfile.mkdtemp(); inp = os.path.join(d, "in.jsonl"); out = os.path.join(d, "o.jsonl"); open(inp, "w").write(json.dumps(row()) + "\n")
    C.run(args(inp=inp, out=out, move_only=True, yes_api=False), None); assert json.loads(open(out).read())["messages"][1]["content"] == TAIL
