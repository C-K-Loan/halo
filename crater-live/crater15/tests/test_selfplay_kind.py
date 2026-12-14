"""Fake-caller tests for crater15.selfplay_kind (no network, no key). Run: python3 -m crater15.tests.test_selfplay_kind"""
import json, os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from crater15 import selfplay as S, selfplay_kind as SK

class Fake(S.Caller):
    """Transport replaced: replies from a script; invalid_first = list of call numbers (1-based) that answer with an invalid reply."""
    def __init__(self, path, hard, invalid=(), cap_tokens=1150):
        super().__init__("fake000", "P1", path, "KEY", hard, tg=True, max_tokens=4096); self.invalid = set(invalid); self.sent = 0
    def transport(self, r):
        self.sent += 1; n = self.sent
        txt = "no answer here, cut off" if n in self.invalid else "I shoot. \\boxed{walk=2 bazooka angle=%d power=%d}" % (30 + n % 120, 40 + n % 50)
        return {"choices": [{"message": {"content": txt}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2300, "completion_tokens": 1150}}

def args(d, **kw):
    a = SK.parse_args(["--kind", "cells", "--map-seed", "500001", "--go", "--out-dir", d]); a.__dict__.update(kw); return a

def recs(d): return [json.loads(l) for l in open(os.path.join(d, "calls.jsonl"))]

def main():
    tmp = tempfile.mkdtemp()
    try:
        # 0. refuses without --go, creates nothing
        a = args(os.path.join(tmp, "x")); a.go = False
        try: SK.run(a); assert 0
        except SystemExit as e: assert "refusing" in str(e)
        assert not os.path.exists(os.path.join(tmp, "x"))
        # 1. finishes a game (25-round cap or a kill) with a fake caller; every raw record precedes its parsed record; map_info logged
        d = os.path.join(tmp, "full"); a = args(d); cl = Fake(os.path.join(d, "calls.jsonl"), 0.15) if os.makedirs(d) is None else None
        summ = SK.run(a, caller=lambda p: cl); r = recs(d)
        assert summ["status"] == "completed", summ
        assert r[0]["kind"] == "map_info" and r[0]["map_kind"] == "cells" and r[0]["start"] == [55, 21] and r[0]["checks_failed"] == []
        end = [x for x in r if x["kind"] == "match_end"][-1]; print("1: completed, rounds", end["rounds_played"], "end", end["end"]["kind"], "calls", cl.n, "spent", round(cl.spent, 5))
        raws = [i for i, x in enumerate(r) if x["kind"] == "raw"]; pars = [i for i, x in enumerate(r) if x["kind"] == "parsed"]
        assert len(raws) == len(pars) and all(a < b for a, b in zip(raws, pars))
        assert all(x["request"]["max_tokens"] == 4096 and x["request"]["temperature"] == 0.3 and x["request"]["reasoning_effort"] == "none" and x["request"]["model"] == "mistral-small-2603" for x in r if x["kind"] == "raw")
        # 3. hard cap: tiny cap stops before a call that would pass it, logs hard_cap
        d = os.path.join(tmp, "cap"); os.makedirs(d); cl = Fake(os.path.join(d, "calls.jsonl"), 0.01)
        summ = SK.run(args(d, hard_usd=0.01), caller=lambda p: cl); assert summ["status"] == "hard_cap" and cl.spent <= 0.01, (summ, cl.spent)
        print("3: hard cap hit after", cl.n, "calls, spent", round(cl.spent, 5), "<= 0.01"); assert [x for x in recs(d) if x["kind"] == "match_end"][-1]["status"] == "hard_cap"
        # 4. invalid then retry: calls 1 and 3 invalid (seat A round 1 first try; seat A retry) -> A needs 3 attempts, then continues
        d = os.path.join(tmp, "retry"); os.makedirs(d); cl = Fake(os.path.join(d, "calls.jsonl"), 0.15, invalid=(1,))
        SK.run(args(d, rounds=2), caller=lambda p: cl); r = recs(d)
        p = [x for x in r if x["kind"] == "parsed" and x["round"] == 1 and x["seat"] == "A"]
        assert [x["valid"] for x in p] == [False, True] and p[1]["attempt_kind"] == "retry" and p[1]["retry_of"] == p[0]["call"], p
        print("4: invalid then retry OK:", [(x["attempt"], x["valid"]) for x in p])
        # 5. 3 failures -> restart (all invalid for the first 3 calls of seat A)
        d = os.path.join(tmp, "restart"); os.makedirs(d); cl = Fake(os.path.join(d, "calls.jsonl"), 0.15, invalid=(1, 3, 4))
        summ = SK.run(args(d, rounds=2), caller=lambda p: cl); assert summ["restarts"] == 1 and summ["status"] == "completed", summ
        print("5: 3 failures -> restart OK", summ)
        # 6. dry-run estimate numbers
        e = SK.estimate("cells", 500001); print("6: estimate", {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()})
        print("ALL OK")
    finally: shutil.rmtree(tmp)

if __name__ == "__main__": main()
