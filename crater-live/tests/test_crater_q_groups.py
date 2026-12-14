""" band-level keep filter (crater_q/groups.py), tools/make_kept_bands.py, halo_env flag. Run: python3 tests/test_crater_q_groups.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q_helpers import ROOT, DATASET, rows, run_all
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_kept_bands as MK
from crater_q import groups as G


def st(right, answers=50, mixed=2): return {"right": right, "answers": answers, "mixed_questions": mixed}


def report(over):
    g = {x: st(0) for x in G.GROUPS}; g.update(over); return {"groups": g}


def test_decide_ramp_signal_and_dropped():
    d = G.decide(report({"shot_landing/easy": st(20), "shot_landing/hard": st(0), "damage/medium": st(5), "move_outcome/easy": st(50, mixed=0), "move_outcome/medium": st(10, mixed=1)})["groups"])
    k, x = d["kept"], d["dropped"]
    assert k["shot_landing/easy"] == "signal" and k["shot_landing/medium"].startswith("ramp-kept") and k["shot_landing/hard"].startswith("ramp-kept")      # easiest band has signal: whole family
    assert k == {**k} and k["damage/medium"] == "signal" and x["damage/easy"].startswith("dropped: no signal and no easier") and x["damage/hard"].startswith("dropped: no signal and no easier")   # band level, no ramp
    assert x["move_outcome/easy"].startswith("dropped") and k["move_outcome/medium"] == "signal"              # all-right easy is no signal
    assert all(x[f"reach_column/{b}"] == "dropped: no signal in any band" for b in G.BANDS) and all(x[f"hit_column/{b}"] == "dropped: no signal in any band" for b in G.BANDS)
    assert k["rebound"].startswith("ramp-kept")                                                                # shot_landing is a ramp family
    d2 = G.decide(report({"rebound": st(3)})["groups"]); assert d2["kept"] == {"rebound": "signal"}
    d3 = G.decide(report({"move_outcome/easy": st(9)})["groups"]); assert d3["dropped"]["rebound"].startswith("dropped")
    assert G.decide(report({"damage/easy": st(5, mixed=0)})["groups"])["kept"] == {}                            # min_mixed 1: no mixed question = no signal
    assert "damage/easy" in G.decide(report({"damage/easy": st(5, mixed=0)})["groups"], min_mixed=0)["kept"]


def test_row_filter_rebound_and_shares_and_heldout_unchanged():
    tr, ho = rows("train"), rows("heldout")
    kept = ["shot_landing/easy", "shot_landing/medium", "damage/easy"]
    out = G.filter_rows(tr, kept)
    assert out and all(G.cell(r) in kept and not r["rebound"] for r in out)                       # rebound rows follow only the `rebound` group
    out2 = G.filter_rows(tr, kept + ["rebound"]); reb = [r for r in tr if r["rebound"]]
    assert len(out2) == len(out) + len(reb) and all(r in out2 for r in reb)
    sh = G.shares(out); assert abs(sum(sh.values()) - 1) < 1e-3 and set(f for f, v in sh.items() if v) == {"shot_landing", "damage"}
    base = {g: n / len(tr) for g, n in G.group_counts(tr).items()}; w = G.reallocate(base, kept)
    assert abs(sum(w.values()) - 1) < 1e-5 and list(w) == sorted(w) and w == G.reallocate(base, kept)          # sums to 1, deterministic
    assert abs(w["shot_landing/easy"] / w["damage/easy"] - base["shot_landing/easy"] / base["damage/easy"]) < 1e-3   # proportional
    G.assert_heldout_unchanged(ho, ho)
    try: G.assert_heldout_unchanged(ho, ho[:-1]); assert False
    except AssertionError as e: assert "held-out" in str(e)


def test_make_kept_bands_tool_and_cli_filter():
    rep = report({"shot_landing/easy": st(20), "damage/medium": st(5)})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json"); json.dump(rep, open(p, "w")); o = os.path.join(d, "kept.json")
        assert MK.main(["--report", p, "--out", o, "--train", os.path.join(DATASET, "train.jsonl")]) == 0
        kb = json.load(open(o)); assert kb["heldout"].startswith("unchanged") and kb["family_shares_after"]["move_outcome"] == 0 and kb["kept_rows"] < kb["train_rows"] and kb["source_report_sha256"]
        assert "rule" in kb and kb["dropped"] and set(kb["kept"]) <= set(G.GROUPS)
        G.main(["filter", "--rows", os.path.join(DATASET, "train.jsonl"), "--kept", o, "--out", os.path.join(d, "f.jsonl")])
        n = sum(1 for _ in open(os.path.join(d, "f.jsonl"))); assert n == kb["kept_rows"]
        rep0 = report({}); json.dump(rep0, open(p, "w")); assert MK.main(["--report", p, "--out", o, "--train", os.path.join(DATASET, "train.jsonl")]) == 1      # nothing kept: exit 1


def test_default_config_is_off():
    t = open(os.path.join(ROOT, "results", "configs", "question_stage_T6.yaml")).read()
    import re
    assert re.search(r"^\s+question_keep_bands:\s*null", t, re.M)


if __name__ == "__main__": run_all(globals())
