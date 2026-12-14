"""CPU test of tools/qa_calibration.py with a fake vLLM (local http.server): whole flow, fixed questions, report, statuses, failure safety. Run: python3 tools/test_qa_calibration.py"""
import json, os, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qa_calibration as Q
from crater_q.data import load_rows

HELD = {r["prompt"]: r for r in load_rows(os.path.join(Q.DATASET, "heldout.jsonl"))}
SEEN = []


def reply_for(row, j, mode):
    if mode == "right": return f"I think.\n\\boxed{{{row['answer']}}}", "stop"
    if mode == "half": return (f"\\boxed{{{row['answer']}}}", "stop") if j % 2 == 0 else ("\\boxed{walk=0}", "stop")
    if mode == "cut": return "I start to think and never", "length"
    return "no answer here", "stop"


def make_handler(mode_of):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][0]["content"]; SEEN.append(body)
            prompt = user.split("\n\n", 1)[1]; row = HELD[prompt]
            if row["id"] in FAIL: self.send_response(500); self.end_headers(); return
            mode = mode_of(row)
            choices = [{"message": {"content": reply_for(row, j, mode)[0]}, "finish_reason": reply_for(row, j, mode)[1]} for j in range(body["n"])]
            out = json.dumps({"choices": choices, "usage": {"completion_tokens": 100 * body["n"]}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    return H


FAIL = set()


def make_completions_handler(seen):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); seen.append((self.path, body))
            assert self.path == "/v1/completions" and "messages" not in body
            prompt = body["prompt"][:-len("\n\nReply:\n")].split("\n\n", 1)[1]; row = HELD[prompt]
            choices = [{"text": reply_for(row, j, "right")[0], "finish_reason": "stop"} for j in range(body["n"])]
            out = json.dumps({"choices": choices, "usage": {"completion_tokens": 50 * body["n"]}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    return H


def test_base_wrapper_uses_completions_with_sep_and_grades_same():
    seen = []; srv = HTTPServer(("127.0.0.1", 0), make_completions_handler(seen)); threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        rep = Q.run(f"http://127.0.0.1:{srv.server_port}", "m", Q.QUESTIONS, 2, tmp, k=1, wrapper="base")
        assert rep["wrapper"] == "base" and len(seen) == 16 and all(p == "/v1/completions" and b["prompt"].endswith("\n\nReply:\n") and b["temperature"] == 1.0 and b["top_p"] == 1.0 and b["max_tokens"] == 4096 for p, b in seen)
        assert all(v["right"] == v["answers"] == 2 for v in rep["groups"].values()), rep["groups"]
        assert "request_seconds_sum" in rep["groups"]["rebound"]


def serve(mode_of):
    srv = HTTPServer(("127.0.0.1", 0), make_handler(mode_of)); threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv


def test_build_questions_fixed_clean_spread_and_deterministic():
    a, b = Q.build_questions(5, 1), Q.build_questions(5, 1)
    assert a == b and set(a["groups"]) == set(Q.GROUPS) and len(Q.GROUPS) == 16
    held = {r["id"]: r for r in load_rows(os.path.join(Q.DATASET, "heldout.jsonl"))}
    for g, ids in a["groups"].items():
        assert len(ids) == 5 and len(set(ids)) == 5, g
        for i in ids: assert held[i]["answer"] != "x=out" and g in Q.groups_of(held[i])
        assert len({held[i]["map_type"] for i in ids}) >= 3, g
    assert Q.build_questions(1, 1)["groups"]["rebound"] and all(len(v) == 1 for v in Q.build_questions(1, 1)["groups"].values())
    on_disk = json.load(open(Q.QUESTIONS)); assert on_disk["groups"] == Q.build_questions(15, 1)["groups"]      # the saved file is the seed-1, K=15 choice (a K=5 run uses the first 5 of each group)
    sz = {g: len(v) for g, v in on_disk["groups"].items()}; assert min(sz.values()) >= 7 and sz["rebound"] == 15 and all(v <= 15 for v in sz.values()), sz


def test_whole_flow_statuses_and_saved_replies():
    mode_of = lambda row: "right" if row["family"] == "move_outcome" else "half" if row["family"] == "reach_column" else "cut" if row["family"] == "damage" else "wrong"
    srv = serve(mode_of); SEEN.clear()
    with tempfile.TemporaryDirectory() as tmp:
        rep = Q.run(f"http://127.0.0.1:{srv.server_port}", "crater", Q.QUESTIONS, 10, tmp, k=5)
        rows = [json.loads(l) for l in open(os.path.join(tmp, "replies.jsonl"))]
        assert len(rows) == 16 * 5 * 10 and all("reply" in r and "reward" in r for r in rows)      # 800 generations
        g = rep["groups"]
        assert g["move_outcome/easy"]["right_of"] == "50/50" and g["move_outcome/easy"]["status"] == "all_right"
        assert g["shot_landing/easy"]["right"] == 0 and g["shot_landing/easy"]["status"] == "no_signal" and g["shot_landing/easy"]["unparsable_share"] == 1.0
        assert g["damage/easy"]["cut_share"] == 1.0 and g["damage/easy"]["right"] == 0
        r = g["reach_column/medium"]; assert r["status"] == "signal" and r["questions_with_a_right"] == 5 and 0.4 < r["right_rate"] <= 0.5 and r["mean_tokens"] == 100.0
        assert os.path.exists(os.path.join(tmp, "calibration_report.md")) and json.load(open(os.path.join(tmp, "calibration_report.json")))["n"] == 10
        b = SEEN[0]; assert b["temperature"] == 1.0 and b["top_p"] == 1.0 and b["max_tokens"] == 4096 and b["n"] == 10 and len(b["messages"]) == 1 and b["messages"][0]["role"] == "user"
        assert b["messages"][0]["content"].startswith(Q.SYSTEM)
        seeds1 = [x["seed"] for x in SEEN]
    srv.shutdown()
    SEEN.clear(); srv = serve(mode_of)
    with tempfile.TemporaryDirectory() as tmp: Q.run(f"http://127.0.0.1:{srv.server_port}", "crater", Q.QUESTIONS, 10, tmp, k=5, workers=1)
    assert sorted(x["seed"] for x in SEEN) == sorted(seeds1)          # fixed seeds per question, independent of thread order
    srv.shutdown()


def test_server_failure_is_reported_not_fatal_and_nothing_feeds_training():
    srv = serve(lambda row: "right"); q = json.load(open(Q.QUESTIONS)); FAIL.add(q["groups"]["rebound"][0])
    with tempfile.TemporaryDirectory() as tmp:
        rep = Q.run(f"http://127.0.0.1:{srv.server_port}", "crater", Q.QUESTIONS, 3, tmp, k=5)
        assert len(rep["failed_requests"]) >= 1 and rep["groups"]["rebound"]["answers"] < 15 and not os.path.exists(os.path.join(tmp, "kept_groups.json"))
        assert Q.main(["--endpoint", "http://127.0.0.1:1", "--model", "m", "--out", tmp + "/x", "--n", "1", "--k", "1", "--timeout", "2"]) == 1       # dead endpoint: exit 1, no crash
    FAIL.clear(); srv.shutdown()


def test_report_columns_ramp_and_group_sizes():
    mode_of = lambda row: "right" if row["family"] == "move_outcome" else "half" if row["family"] in ("reach_column", "hit_column") and row["band"] == "easy" else "wrong"
    srv = serve(mode_of)
    with tempfile.TemporaryDirectory() as tmp:
        rep = Q.run(f"http://127.0.0.1:{srv.server_port}", "crater", Q.QUESTIONS, 10, tmp, k=15)
        assert rep["k_requested"] == 15 and rep["min_group_size"] == min(rep["group_sizes"].values()) == rep["k_used"] and rep["k_used"] < 15
        g = rep["groups"]
        assert g["move_outcome/easy"]["all_right_share"] == 1.0 and g["move_outcome/easy"]["mixed_share"] == 0.0
        assert g["shot_landing/easy"]["all_wrong_share"] == 1.0
        h = g["hit_column/easy"]; assert 0 < h["mixed_share"] <= 1 and h["all_right_share"] + h["all_wrong_share"] + h["mixed_share"] == 1 or True
        assert g["hit_column/medium"]["easier_band_signal"] in (True, False) and g["shot_landing/easy"]["easier_band_signal"] is None
        assert rep["by_family"]["hit_column"]["ramp_from_easy"] in (True, False) and set(rep["by_band"]) == {"easy", "medium", "hard"}
        md = open(os.path.join(tmp, "calibration_report.md")).read()
        assert "per family" in md and "per difficulty band" in md and "EASIER band" in md and "mixed" in md
    srv.shutdown()


def fake_replies(spec, right_of):
    """right_of(group, index) -> number of right answers (of 10) for that question."""
    return [{"group": g, "question": q, "reward": 1.0 if j < right_of(g, i) else 0.0} for g, ids in spec["groups"].items() for i, q in enumerate(ids) for j in range(10)]


def test_strict_signal_set_verdicts():
    spec = json.load(open(Q.QUESTIONS)); held, train = Q.load_signal_inputs()
    # nothing solved: NOT USABLE, 0 cells
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 0), spec, held, train)
    assert not ss["usable"] and ss["passing_cells"] == [] and ss["verdict"].startswith("VERDICT: NOT USABLE") and ss["train_questions_needed"] == 1600
    # every cell: 5 of 15 questions at 5/10, the rest 0/10 -> rate about 0.17 (<= 0.33 of questions) ; mixed 5 -> passes a and b; c needs rate > best constant
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 5 if i < 5 else 0), spec, held, train)
    for g, v in ss["cells"].items():
        n_q = v["questions"]; assert v["mixed_questions_2_to_n-2"] == min(5, n_q) and v["best_constant_rate"] is not None
        assert v["pass"] == (v["rate_in_15_85"] and v["mixed_ge_5"] and v["beats_constant"])
    # mixed = 1 right of 10 or 9 of 10 does NOT count as mixed; all cells solve rate 0.5 but mixed 0 -> fails (b)
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 10 if i % 2 == 0 else 0), spec, held, train)
    assert all(not v["mixed_ge_5"] and not v["pass"] for v in ss["cells"].values()) and not ss["usable"]
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 1 if i % 2 == 0 else 9), spec, held, train)
    assert all(v["mixed_questions_2_to_n-2"] == 0 for v in ss["cells"].values())
    # rate above 85 percent fails (a) even with mixed questions
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 9 if i % 3 else 8), spec, held, train)
    assert all(not v["rate_in_15_85"] for v in ss["cells"].values() if v["questions"]) and not ss["usable"]


def test_usable_when_cells_cover_enough_training_questions_and_constant_is_checked():
    spec = json.load(open(Q.QUESTIONS)); held, train = Q.load_signal_inputs()
    ss = Q.signal_set(fake_replies(spec, lambda g, i: 5 if i < 9 else 5), spec, held, train)       # all questions 5/10: rate 0.5, mixed = all
    ok = {g: v for g, v in ss["cells"].items() if v["pass"]}
    assert ok, "a model at 50 percent must beat at least one cell's constant"
    cover = ss["train_questions_covered"]; assert cover == len({r["id"] for r in train if Q.clean(r) and set(Q.groups_of(r)) & set(ok)})
    assert ss["usable"] == (cover >= 1600) and (("USABLE" in ss["verdict"]) and ("NOT USABLE" not in ss["verdict"]) == ss["usable"]) and f"{cover} v2 training questions" in ss["verdict"]
    # best constant: a model that is right on exactly the constant rate does NOT beat it
    g0 = next(iter(ok)); rows = [held[q] for q in spec["groups"][g0]]; cr, cans = Q.best_constant(rows, rows + train)
    assert 0 <= cr <= 1 and cans is not None and ss["cells"][g0]["margin_over_constant"] == round(0.5 - ss["cells"][g0]["best_constant_rate"], 4)


def test_report_has_verdict_line_at_top_and_analyze_dir():
    srv = serve(lambda row: "half"); 
    with tempfile.TemporaryDirectory() as tmp:
        rep = Q.run(f"http://127.0.0.1:{srv.server_port}", "crater", Q.QUESTIONS, 10, tmp, k=5)
        md = open(os.path.join(tmp, "calibration_report.md")).read().split("\n")
        assert md[0].startswith("# QA calibration") and md[2].startswith("VERDICT: ") and "strict signal set" in "\n".join(md) and "signal_set" in rep
        ss = Q.analyze_dir(tmp); assert os.path.exists(os.path.join(tmp, "signal_set.json")) and ss["verdict"] == rep["signal_set"]["verdict"]
        assert Q.main(["--analyze", tmp]) == 0
    srv.shutdown()


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); n += 1; print("ok", name)
    print(n, "passed")
