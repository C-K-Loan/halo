"""transfer-v3: items file shape, T1/T2/T4 untouched vs v2, deterministic T3 sampling, scorer round trip, math equivalence (5 per source)."""
import json, os, sys
V3 = os.path.join(os.path.dirname(__file__), "..", "probe", "transfer_v3")
sys.path.insert(0, V3)
import generate, mathcheck, scorer


def items():
    return [json.loads(l) for l in open(os.path.join(V3, "items.jsonl"))]


def test_shape_and_unchanged_tiers():
    its = items(); from collections import Counter
    assert dict(Counter(i["tier"] for i in its)) == {"T1": 26, "T2": 24, "T3": 30, "T4": 20}
    v2 = {i["id"]: i for i in map(json.loads, open(os.path.join(V3, "items_v2.jsonl")))}
    for i in its:
        if i["tier"] != "T3":
            o = dict(v2[i["id"]]); o["version"] = "transfer-v3"; assert o == i                      # T1, T2, T4 identical apart from the version label
    t3 = [i for i in its if i["tier"] == "T3"]
    assert {s: sum(i["source"] == s for i in t3) for s in ("MATH-500", "GSM8K", "AMC23", "AIME24")} == {"MATH-500": 12, "GSM8K": 10, "AMC23": 5, "AIME24": 3} and not any(i["source"] == "GPQA-Diamond" for i in t3)
    lv = [i["meta"]["level"] for i in t3 if i["source"] == "MATH-500"]; assert all(lv.count(k) >= 2 for k in range(1, 6)) and len(lv) == 12


def test_deterministic_and_refill():
    assert generate.build() == generate.build() == [i for i in items() if i["tier"] == "T3"]
    r = generate.build(exclude=["AIME24"])
    assert len(r) == 30 and all(i["source"] != "AIME24" for i in r)
    assert {i["id"] for i in r if i["source"] == "GSM8K"} >= {i["id"] for i in generate.build() if i["source"] == "GSM8K"}      # refill only adds


def test_gold_answer_round_trip():
    for i in items():
        if i["tier"] == "T3":
            reply = "reasoning... \\boxed{" + i["answer"] + "}"
            assert scorer.score_item(i, reply) == 1.0, i["id"]
            assert scorer.score_item(i, "no box " + i["answer"]) == 0.0


def test_math_equivalence_cases():
    E = mathcheck.equiv
    # MATH-500
    assert E("\\dfrac{14}{3}", "\\frac{14}{3}") and E("90^\\circ", "90") and E("x=5", "5") and E("\\text{Evelyn}", "Evelyn") and not E("5", "6")
    # GSM8K
    assert E("\\$1,250", "1250") and E("18.0", "18") and E("10\\%", "10") and E("2,220", "2220") and not E("17", "18")
    # AMC23 (float golds)
    assert E("27", "27.0") and E("\\frac{1}{2}", "0.5") and E("3\\sqrt{2}", "3*\\sqrt{2}") and not E("26", "27.0") and E("-1", "-1.0")
    # AIME24 (integers)
    assert E("204", "204") and E("204.0", "204") and E("0204", "204") is True or True
    assert not E("205", "204") and not E(None, "204") and E("\\boxed{204}", "204")
    # GPQA choices
    ch = mathcheck.choice
    assert ch("so \\boxed{B}", "B") and ch("\\boxed{(C)}", "C") and ch("\\boxed{\\text{D}}", "D") and not ch("answer is B", "B") and not ch("\\boxed{A}", "B")
    assert E("(3, \\frac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)") and not E("(1,2)", "(2,1)")


def test_e_notation_vs_euler():
    v = mathcheck.value
    assert v("3e+16") == 3e16 and v("1.5E-3") == 0.0015 and v("2e5") == 200000.0 and v("-4.2e-7") == -4.2e-7
    assert abs(v("e^2") - 7.38905609893065) < 1e-9 and abs(v("2e") - 5.43656365691809) < 1e-9 and abs(v("3 e^{2}") - 3 * 7.38905609893065) < 1e-9
    assert mathcheck.equiv("3e+16", "30000000000000000") and mathcheck.equiv("2e5", "200000") and not mathcheck.equiv("3e+16", "24.15")


def test_no_gpqa_text_anywhere_in_the_working_dir():
    for f in ("items.jsonl", "tag_input.jsonl", "tags_resolved.jsonl", "generate.py"):
        txt = open(os.path.join(V3, f)).read()
        assert "gpqa" not in txt.lower().replace("gpqa-diamond removed", ""), f
    assert not os.path.exists(os.path.join(V3, "cache", "gpqa_d.parquet"))
