"""Teacher-gen tests with a FAKE transport (no network, no key, no model). Run: python3 crater15/tests/test_teacher_gen.py"""
import argparse, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crater15 import selfplay as S, prompt as Pr, tg_rubrics as TR

OK = '\\boxed{"weapon":"bazooka","angle":45,"power":50}'


class Fake(S.Caller):
    """script: list of 'ok' | 'cut' | 'bad' | 'illegal', consumed one per call; after the script ends everything is 'ok'."""
    def __init__(self, script, path, hard=5.0, **kw):
        super().__init__("T", "P1", path, "k", hard, tg=True, max_tokens=2048); self.script = list(script); self.sent = []
    def transport(self, r):
        b = json.loads(r.data); self.sent.append(b); kind = self.script.pop(0) if self.script else "ok"
        txt, fin = {"ok": (OK, "stop"), "cut": ("I think the best shot is " * 20, "length"), "bad": ("no box here", "stop"),
                    "illegal": ('\\boxed{"weapon":"bazooka","angle":45,"power":9999}', "stop")}[kind]
        return {"choices": [{"message": {"content": txt}, "finish_reason": fin}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}


def go(script, rounds=2, restarts=2, hard=5.0):
    d = tempfile.mkdtemp(); path = os.path.join(d, "calls.jsonl"); cl = Fake(script, path, hard)
    a = argparse.Namespace(prompt="P1", seed=S.SEED, rounds=rounds, max_restarts=restarts)
    tp = S.template_path("P1"); s = S.run_tg(a, cl, tp, "json", d)
    return s, cl, [json.loads(l) for l in open(path)], path


def kinds(recs, k): return [r for r in recs if r["kind"] == k]


def test_retry_then_valid():
    s, cl, recs, _ = go(["cut"])                                    # round 1 seat A: first attempt cut off, second valid
    assert s["status"] == "completed" and s["restarts"] == 0
    raw = kinds(recs, "raw"); assert len(raw) == 2 * 2 + 1
    assert [(r["attempt"], r["retry_of"], r["attempt_kind"]) for r in raw[:3]] == [(1, None, "first"), (1, None, "first"), (2, 1, "retry")]   # attempt-major: A1, B1, A2
    assert all("response" in r and "net_attempt" in r for r in raw)
    # replay = identical prompt text
    assert cl.sent[0]["messages"] == cl.sent[2]["messages"] and cl.sent[0]["max_tokens"] == 2048 and cl.sent[0]["temperature"] == 0.3
    p = kinds(recs, "parsed"); assert p[0]["accepted"] is False and p[0]["invalid_reason"] == "reply cut off by the output cap" and p[1]["accepted"] is True


def test_only_invalid_seat_reasked():
    s, cl, recs, _ = go(["ok", "bad"], rounds=1)                   # A valid, B bad then valid: A not re-asked
    assert len(kinds(recs, "raw")) == 3 and [r["seat"] for r in kinds(recs, "parsed")] == ["A", "B", "B"]   # A1 ok, B1 bad, B2 ok


def test_all_three_fail_then_restart():
    s, cl, recs, _ = go(["cut", "ok", "bad", "illegal"])        # order A1 B1 A2 A3: round 1 seat A fails 3x (B valid) -> abort, restart, clean run
    assert s["status"] == "completed" and s["restarts"] == 1 and s["run_attempts"] == 2
    me = kinds(recs, "match_end"); assert [m["status"] for m in me] == ["aborted", "completed"] and "seat A" in me[0]["reason"]
    assert me[0]["run"] != me[1]["run"] and me[1]["run_attempt"] == 2 and kinds(recs, "run_start")[1]["restart_of"] == me[0]["run"]
    assert not kinds([r for r in recs if r.get("run") == me[0]["run"]], "round")           # nothing from the aborted attempt entered a game
    # the other seat B was also asked in that failing round? no: B asked in attempt loop each pass (valid at pass 1)
    assert cl.sent[0]["messages"] == cl.sent[2]["messages"]


def test_restart_limit():
    s, cl, recs, _ = go(["cut"] * 99, restarts=2)
    assert s["status"] == "gave_up" and s["run_attempts"] == 3 and s["restarts"] == 2
    assert [m["status"] for m in kinds(recs, "match_end")] == ["aborted"] * 3 and kinds(recs, "tg_summary")[0]["status"] == "gave_up"
    s, cl, recs, _ = go(["cut"] * 99, restarts=0); assert s["run_attempts"] == 1 and s["status"] == "gave_up"


def test_hard_cap_stops_before_call():
    one = S.worst_usd(S.body("x" * 4000, 2048))
    s, cl, recs, _ = go(["cut"] * 99, hard=0.0026)               # a couple of calls only
    assert s["status"] == "hard_cap" and cl.spent <= 0.0026 and kinds(recs, "match_end")[-1]["status"] == "hard_cap"
    n = len(cl.sent); s2, cl2, recs2, _ = go([], hard=0.0001); assert len(cl2.sent) == 0 and s2["status"] == "hard_cap"   # nothing sent when the first call cannot fit


def test_accepted_only_trace_and_rubrics():
    s, cl, recs, path = go(["cut", "ok", "cut", "bad", "cut"] + ["ok"] * 3 + ["cut"] * 3 + ["ok"] * 99, rounds=2)
    # attempt 1: A cut, B ok(consumed), A cut ... compute generically instead of by hand:
    acc = [r for r in kinds(recs, "parsed") if r["accepted"]]
    done = [m["run"] for m in kinds(recs, "match_end") if m["status"] == "completed"]
    trace = [r for r in acc if r.get("run") in done]
    assert len({(r["round"], r["seat"]) for r in trace}) == len(trace) == 4            # exactly one accepted answer per (round, seat)
    assert all(r["valid"] for r in trace) and len(kinds([r for r in recs if r.get("run") in done], "round")) == 2
    R = TR.tg_rubrics(path)["P1"]; a = R["all"]
    assert a["matches"] == 1 and a["matches_completed"] == 1 and a["restarts"] == s["restarts"] and a["run_attempts"] == s["run_attempts"]
    assert abs(a["cost_total_usd"] - cl.spent) < 1e-5 and R["A"]["turns"] + R["B"]["turns"] == a["turns"]
    assert a["cost_accepted_usd"] > 0 and a["mean_attempts"] >= 1.0


def test_rubrics_on_fake_calls_file():
    d = tempfile.mkdtemp(); p = os.path.join(d, "calls.jsonl")
    def run_s(run, ra, st): return {"kind": "run_start", "run": run, "match": "m", "run_attempt": ra, "prompt": "PX"}
    def par(run, rnd, seat, att, acc, cost): return {"kind": "parsed", "run": run, "match": "m", "prompt": "PX", "round": rnd, "seat": seat, "attempt": att, "accepted": acc, "valid": acc, "cost_usd": cost}
    def end(run, st): return {"kind": "match_end", "run": run, "match": "m", "prompt": "PX", "status": st}
    L = [run_s("m-1", 1, 0), par("m-1", 1, "A", 1, False, .1), par("m-1", 1, "A", 2, False, .1), par("m-1", 1, "A", 3, False, .1), par("m-1", 1, "B", 1, True, .01), end("m-1", "aborted"),
         run_s("m-2", 2, 0), par("m-2", 1, "A", 1, False, .2), par("m-2", 1, "A", 2, True, .01), par("m-2", 1, "B", 1, True, .01), end("m-2", "completed")]
    open(p, "w").write("\n".join(json.dumps(x) for x in L) + "\n")
    R = TR.tg_rubrics(p)["PX"]; a, A, B = R["all"], R["A"], R["B"]
    assert (a["turns"], a["turns_with_retry"], a["turns_aborted"]) == (4, 2, 1) and A["turns"] == 2 and B["turns"] == 2 and B["retry_rate"] == 0
    assert abs(a["retry_rate"] - 0.5) < 1e-9 and abs(a["mean_attempts"] - 7 / 4) < 1e-9 and abs(A["mean_attempts"] - 5 / 2) < 1e-9
    assert (a["matches"], a["matches_completed"], a["restarts"], a["restarts_per_completed_match"], a["share_matches_needing_restart"]) == (1, 1, 1, 1.0, 1.0)
    assert abs(a["cost_restart_usd"] - 0.31) < 1e-9 and abs(a["cost_retry_usd"] - 0.2) < 1e-9 and abs(a["cost_accepted_usd"] - 0.02) < 1e-9
    assert abs(a["waste_share"] - 0.51 / 0.53) < 1e-9


def test_default_mode_unchanged():
    assert S.body("x")["max_tokens"] == 1024 and S.Caller("r", "P", "/dev/null", "k", 1).tg is False


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
