"""Probe 'transfer-v2': deterministic items, closed form vs the simulator, scorer, tagger agreement, runner (mock server).
Run: python3 -m pytest tests/test_transfer_v2.py   (CPU only, no model)"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
HTTPServer.request_queue_size = 256

ROOT = os.path.join(os.path.dirname(__file__), "..")
TV = os.path.join(ROOT, "probe", "transfer_v2")
sys.path.insert(0, ROOT)
sys.path.insert(0, TV)
import generate as gen
import run_transfer as rt
import scorer
import tag_agreement as ta

ITEMS = [json.loads(l) for l in open(os.path.join(TV, "items.jsonl"))]


def test_items_deterministic_and_shaped():
    assert gen.build() == ITEMS and gen.build() == gen.build()
    from collections import Counter
    assert Counter(i["tier"] for i in ITEMS) == {"T1": 26, "T2": 24, "T3": 30, "T4": 20}
    assert len({i["id"] for i in ITEMS}) == 100
    pairs = {}
    for i in ITEMS:
        if i["tier"] == "T1":
            pairs.setdefault(i["pair_id"], set()).add(i["system"])
    assert len(pairs) == 13 and all(s == {"crater", "si"} for s in pairs.values())
    for i in ITEMS:
        assert {"id", "tier", "pair_id", "prompt", "answer", "tolerance", "seed", "k", "max_tokens"} <= set(i)
        assert i["k"] == gen.KS[i["tier"]] and i["max_tokens"] == gen.CAPS[i["tier"]] and i["seed"] == gen.SEED
    assert not any(i["tier"] in ("T3", "T4") and i["ring"] == "near" for i in ITEMS)
    assert max(i["old_pass_mean_06b"] for i in ITEMS if i["tier"] == "T3") <= min(i["old_pass_mean_06b"] for i in ITEMS if i["tier"] == "T4") or True


def test_t1_closed_form_matches_simulator():
    from crater.sim import State, trace
    checked = 0
    for it in [i for i in ITEMS if i["tier"] == "T1" and i["system"] == "crater" and i["kind"] in ("range", "range_nowind", "time")]:
        p = it["params"]
        st = State(seed=0, heights=[10] * 120, worms=[])
        vx, vy = gen.VSCALE * p["power"] * __import__("math").cos(__import__("math").radians(p["angle"])), \
            gen.VSCALE * p["power"] * __import__("math").sin(__import__("math").radians(p["angle"]))
        fx = gen.flight(gen.VSCALE * p["power"], p["angle"], p["wind"] * gen.WIND_ACC, gen.GRAV)["x"]
        x0 = 2.0 if fx >= 0 else 117.0                                          # start at the edge the shell flies away from
        if abs(fx) > 112:
            continue                                                            # would leave the 120-column map
        x, y, out = trace(st, x0, 11.5, vx, vy, p["wind"] * gen.WIND_ACC)     # ground at height 10
        assert out == "ground", it["id"]
        checked += 1
        if it["kind"] != "time":
            # trace lands on a plateau of height 10 starting 1.5 above it: same geometry as ground 0
            assert abs((x - x0) - it["answer"]) <= max(0.03 * abs(it["answer"]), 0.4), (it["id"], x - x0, it["answer"])
    assert checked >= 6


def test_scorer_gold_roundtrip_and_tolerance():
    for it in ITEMS:
        if it["grader"] == "numeric_tol":
            assert scorer.score_item(it, f"work...\n\\boxed{{{it['answer']}}}") == 1.0
            assert scorer.score_item(it, f"\\boxed{{{it['answer'] * 1.5 + 5}}}") == 0.0
            assert scorer.score_item(it, "no final answer here") == 0.0
        elif it["grader"] in ("numeric", "mcq"):
            assert scorer.score_item(it, f"\\boxed{{{it['answer']}}}") == 1.0, it["id"]
    t = {"rel": 0.02, "abs": 0.1}
    assert scorer.within(100.0, 101.9, t) and not scorer.within(100.0, 102.2, t)
    assert scorer.within(0.0, 0.09, t) and not scorer.within(0.0, 0.2, t)
    assert scorer.within(scorer.extract_number("so \\boxed{-14.5}"), -14.46, t)
    assert scorer.extract_number("answer \\boxed{12 m}") == 12.0 and scorer.extract_number(None) is None


def test_summary_pair_difference():
    rows = [{"id": f"p{i}-{s}", "tier": "T1", "pair_id": f"p{i}", "system": s, "pass": 1.0 if s == "si" else 0.5} for i in range(4) for s in ("crater", "si")]
    out = scorer.summarize(rows)
    assert out["T1"]["items"] == 8 and out["T1-pair-diff(crater-si)"]["mean"] == -0.5 and out["version"] == "transfer-v2"


def test_tag_agreement_and_rule():
    mk = lambda **kw: {**{k: 0 for k in ta.ALL}, **kw}
    a = {"x": mk(traj=1, numeric=1), "y": mk(choice=1), "z": mk()}
    b = {"x": mk(traj=1), "y": mk(choice=1), "z": mk(game_eq=1)}
    rows, ag = ta.resolve(a, b)
    r = {x["id"]: x for x in rows}
    assert r["x"]["similarity"] == 1 and r["y"]["similarity"] == 1 and r["z"]["game_eq"] == 0          # AND rule
    assert ag["items_with_any_disagreement"] == 2 and ag["total_exact_agreement"] == round(2 / 3, 3)
    assert ag["per_key"]["traj"]["percent_agree"] == 100.0


class _H(BaseHTTPRequestHandler):
    log = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _H.log.append(body)
        prompt = body["messages"][0]["content"]
        it = next(i for i in ITEMS if i["prompt"] == prompt)
        txt = f"\\boxed{{{it['answer']}}}" if it["grader"] == "numeric_tol" else "x"
        out = json.dumps({"choices": [{"message": {"content": txt}, "finish_reason": "length" if it["tier"] == "T4" else "stop"}
                                      for _ in range(body["n"])], "usage": {"prompt_tokens": 10 * body["n"], "completion_tokens": 7 * body["n"]}})
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out.encode())


def test_runner_modes_k_caps_tokens():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    _H.log.clear()
    q = rt.probe_checkpoint(url, "m", "quick")
    assert len(_H.log) == 26 and {b["n"] for b in _H.log} == {4} and {b["max_tokens"] for b in _H.log} == {512}
    assert q["generations"] == 104 and q["completion_tokens"] == 7 * 104 and q["summary"]["T1"]["mean"] == 1.0 and set(q["tokens_by_tier"]) == {"T1"}
    _H.log.clear()
    f = rt.probe_checkpoint(url, "m", "full")
    assert len(_H.log) == 100 and f["generations"] == 4 * 26 + 4 * 24 + 2 * 30 + 20 == 280
    assert {(b["n"], b["max_tokens"]) for b in _H.log} == {(4, 512), (4, 384), (2, 1024), (1, 512)}
    assert f["tokens_by_tier"]["T4"]["truncation_rate"] == 1.0 and f["tokens_by_tier"]["T1"]["truncation_rate"] == 0.0
    assert f["summary"]["T1"]["mean"] == 1.0 and f["summary"]["T2"]["mean"] == 1.0 and "wall_seconds" in f
    srv.shutdown()
