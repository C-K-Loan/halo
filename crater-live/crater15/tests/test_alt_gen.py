"""Alternating dataset generator end to end with the FAKE caller (no key, no network, no model): turn loop and retry rules, restarts, resume, half-played game, STOP file, cost guards,
dataset rows, export, status, rubrics, pages, replay conversion. Run: python3 crater15/tests/test_alt_gen.py   (CPU only, a minute or two)"""
import argparse, json, os, shutil, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import alt_dataset_gen as AG, alt_selfplay as ASP, alt_export as AX, alt_rubrics as AR, dataset_gen as G, selfplay as S, alt_sim as AS
from crater15.alt_config import CFG
from crater15.tests.alt_fake import FakeCaller, factory

TMP = os.path.join(CFG.out_dir, "_test_tmp")
M = AG.build_manifest()
FIRST8 = [g["id"] for g in M["games"] if g["game"] == 1]                    # wave 1 = T1-g01 .. T8-g01
SIZES = {"chars_by_turn_index": {}, "plateau_chars": 4800, "sim_plateau_chars": 6100}      # no oracle bot games needed for the budget tests


def fresh(name):
    d = os.path.join(TMP, name); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); return d


def ns(**kw): return argparse.Namespace(prompt="P1", seed=50100000, rounds=25, max_restarts=2, run_set=None, **kw)


def test_manifest_copies_ids_types_seeds_and_balances():
    m0 = json.load(open(CFG.sim_manifest)); assert len(M["games"]) == 240 and M["mode"] == "alternating"
    for a, b in zip(M["games"], m0["games"]):
        assert (a["id"], a["kind_id"], a["map_seed"], a["start"], a["wind_round1"], a["terrain_hash"], a["heights"]) == (b["id"], b["kind_id"], b["map_seed"], b["start"], b["wind_round1"], b["terrain_hash"], b["heights"])
        assert a["mode"] == "alternating" and a["first_mover"] in (0, 1)
    by = AG.check_manifest(M); assert all(v == [15, 15] for v in by.values()), by            # validate_manifest regenerated all 240 maps from the seeds too
    assert M["source_manifest_sha256"] == __import__("hashlib").sha256(open(CFG.sim_manifest, "rb").read()).hexdigest()


def test_turn_loop_order_and_retry_rules():
    d = fresh("loop"); calls = os.path.join(d, "calls.jsonl"); meta = []
    cl = FakeCaller("r", calls, 5.0, bad_rate=0.2, log_calls=meta); s = ASP.run_turns(ns(), cl, S.template_path("P1"), "compact", d, first=1)
    assert s["status"] == "completed", s
    recs = [json.loads(l) for l in open(calls)]; parsed = [r for r in recs if r["kind"] == "parsed" and r["run"].endswith(f"-{s['run_attempts']}")]
    acc = [r for r in parsed if r["accepted"]]
    assert acc[0]["seat"] == "B" and acc[0]["role"] == "first" and [r["role"] for r in acc[:4]] == ["first", "second", "first", "second"]                      # first mover B1 starts, strictly alternating
    assert [r["ply"] for r in acc] == list(range(len(acc)))
    per = {}
    for r in parsed: per.setdefault(r["ply"], []).append(r)
    assert all(len(v) <= 3 for v in per.values()) and all(sum(x["accepted"] for x in v) == 1 for v in per.values()) and any(len(v) > 1 for v in per.values())      # <= 2 retries, one accepted per turn
    assert [r["attempt"] for v in per.values() for r in v if r["attempt_kind"] == "retry"][:1] in ([2], [])
    me = next(r for r in recs if r["kind"] == "match_end"); assert me["status"] == "completed" and me["first_mover"] == 1 and me["turns_played"] == len(acc)


def test_three_failures_abort_restart_and_give_up_after_two_restarts():
    d = fresh("giveup"); calls = os.path.join(d, "calls.jsonl")
    cl = FakeCaller("r", calls, 5.0, bad_rate=1.0); s = ASP.run_turns(ns(), cl, S.template_path("P1"), "compact", d, first=0)
    assert s["status"] == "gave_up" and s["run_attempts"] == 3 and s["restarts"] == 2 and cl.n == 9                      # 3 attempts per turn x 3 run attempts
    ends = [json.loads(l) for l in open(calls) if '"match_end"' in l]; assert [e["status"] for e in ends] == ["aborted"] * 3


def run(d, only=None, **kw):
    kw.setdefault("hard_usd", 5.0); kw.setdefault("concurrency", 3); fk = kw.pop("fake", {})
    return AG.run_job(M, d, factory(**fk), only=set(only) if only else None, say=lambda *a: None, sizes=SIZES, **kw)


def test_job_resume_partial_stop_and_budget():
    d = fresh("job"); ids = FIRST8[:3]
    rep = run(d, ids)
    assert rep["games_done"] == 3 and not rep["failed"] and rep["stopped"] is None and rep["spent_usd"] > 0
    for i in ids:
        sm = json.load(open(os.path.join(d, "games", i, "summary.json"))); assert sm["mode"] == "alternating" and sm["first_mover"] in (0, 1) and sm["status"] == "completed"
        if sm["keep"]:
            rows = [json.loads(l) for l in open(os.path.join(d, "games", i, "kept_rows.jsonl"))]; w = sm["end"]["winner"]
            assert rows and all(r["seat"] == "AB"[w] and r["mode"] == "alternating" for r in rows) and sm["kept_rows"] == len(rows)       # winners' moves only
            assert {r["mover"] for r in rows} == {"first" if w == sm["first_mover"] else "second"} and sm["winner_role"] == rows[0]["mover"]
    # resume: nothing is played again, cost not double counted
    n_before = rep["spent_usd"]; rep2 = run(d, ids)
    assert rep2["games_done"] == 3 and rep2["spent_usd"] == n_before and rep2["spent_this_invocation_usd"] == 0
    # half-played game: calls.jsonl but no summary -> kept as calls.partial-*, replayed, cost counted forever
    g4 = FIRST8[3]; gd = os.path.join(d, "games", g4); os.makedirs(gd); open(os.path.join(gd, "calls.jsonl"), "w").write(json.dumps({"kind": "raw", "response": {"usage": {"prompt_tokens": 1000, "completion_tokens": 1000}}}) + "\n")
    rep3 = run(d, [g4]); assert any(f.startswith("calls.partial-") for f in os.listdir(gd)) and os.path.exists(os.path.join(gd, "summary.json"))
    assert json.load(open(os.path.join(gd, "summary.json")))["discarded_partials"] == 1
    # STOP file: no call is sent
    d2 = fresh("stop"); open(os.path.join(d2, "STOP"), "w").close(); r = run(d2, FIRST8[:2]); assert r["games_done"] == 0 and r["stopped"] == "stop_requested" and not os.path.exists(os.path.join(d2, "games"))
    # per-game cap: one game cannot spend more than game_usd (it is dropped as game_cap, never kept)
    d3 = fresh("gamecap"); r = run(d3, FIRST8[:2], game_usd=0.004, concurrency=2)
    for i in FIRST8[:2]:
        sm = json.load(open(os.path.join(d3, "games", i, "summary.json"))); assert sm["spent_usd"] <= 0.004 + 1e-9 and sm["keep"] is False and sm["why"] == "game_cap", sm
    # hard cap: stops, never overspends
    d4 = fresh("hardcap"); r = run(d4, FIRST8, hard_usd=0.012, concurrency=2)
    assert r["spent_usd"] <= 0.012 + 1e-9 and r["stopped"] == "hard_cap", r
    # --max-usd: refuses to start a game whose expected cost would pass it
    d5 = fresh("maxusd"); r = run(d5, FIRST8[:2], max_usd=0.0001); assert r["games_done"] == 0 and r["stopped"] == "max_usd"


def test_concurrency_never_asks_the_wrong_seat_and_keeps_games_separate():
    d = fresh("conc"); rep = run(d, FIRST8, concurrency=8)
    assert rep["games_done"] + len(rep["interrupted"]) == 8 and not rep["failed"], rep                          # the fake asserts the turn order on every call
    seen = {json.load(open(os.path.join(d, "games", i, "summary.json")))["first_mover"] for i in FIRST8}; assert seen == {0, 1}   # wave-1 first movers alternate by type


def test_export_status_rubrics_pages_replays_on_the_fake_run():
    d = os.path.join(TMP, "conc")
    c = AX.export(M, d, os.path.join(TMP, "sft.jsonl")); assert c["finished"] == 8 and c["kept_games"] + sum(c["dropped"].values()) == 8 and not c["mismatch"]
    rows = [json.loads(l) for l in open(os.path.join(TMP, "sft.jsonl"))]
    assert len(rows) == c["rows"] and all(r["messages"][0]["role"] == "user" and "\\boxed{" in r["messages"][1]["content"] and r["meta"]["mode"] == "alternating" for r in rows) and (not rows or "mover" in rows[0]["meta"])
    c1 = AX.export(M, d, os.path.join(TMP, "sft_first.jsonl"), mover="first"); assert c1["rows"] == c["rows_by_mover"]["first"]
    st = AG.status(M, d, os.path.join(TMP, "status.html")); assert st["total"]["done"] == 8 and st["total"]["pending"] == 232 and st["total"]["first_wins"] + st["total"]["second_wins"] + st["total"]["draws"] == 8
    comp = AR.compute(d, None); assert not comp["checks"]["alt_replay_mismatch"] and comp["alt"]["games"]["games"] == 8 and comp["alt"]["groups"]["all"]["turns"] > 8
    assert comp["alt"]["groups"]["first"]["turns"] + comp["alt"]["groups"]["second"]["turns"] == comp["alt"]["groups"]["all"]["turns"] and comp["alt"]["tg"]["all"]["turns"] > 0


def test_dry_run_runs_without_a_key_or_network():
    import io, contextlib
    old = S.key
    S.key = lambda: (_ for _ in ()).throw(AssertionError("the dry run must not read a key"))
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): r = AG.main(["dry-run", "--wave1", "--out", os.path.join(TMP, "dry")])
    finally: S.key = old
    out = buf.getvalue(); assert "DRY RUN (alternating)" in out and out.count("\n- T") == 8 and r["todo"] == 8 and "3 rendered prompts written" in out
    try: AG.main(["run", "--wave1", "--out", os.path.join(TMP, "dry")]); raise AssertionError("ran without --go")
    except SystemExit as e: assert "--go" in str(e)


if __name__ == "__main__":
    os.makedirs(TMP, exist_ok=True); n = 0
    try:
        for k, v in list(globals().items()):
            if k.startswith("test_"): v(); n += 1; print("ok", k, flush=True)
    finally: pass
    print(n, "tests passed")
    if "--keep" not in sys.argv: shutil.rmtree(TMP, ignore_errors=True)
