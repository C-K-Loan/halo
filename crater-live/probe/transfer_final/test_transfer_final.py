"""Run: python3 -m unittest probe/transfer_final/test_transfer_final.py  (from crater/)"""
import json, os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "transfer_v3")); sys.path.insert(0, HERE)
import mathcheck
def items(p): return [json.loads(l) for l in open(os.path.join(HERE, p))]
class PartA(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.I = items("items_A.jsonl")
    def test_counts(self):
        from collections import Counter
        self.assertEqual(Counter(i["source"] for i in self.I), {"MATH-500": 200, "GSM8K": 150, "MMLU-Pro": 80, "AMC23": 40, "AIME24": 30})
        self.assertEqual(len({i["id"] for i in self.I}), 500)
    def test_ids_file_matches(self):
        want = json.load(open(os.path.join(HERE, "ids_A.json")))["ids"]
        for s, ids in want.items(): self.assertEqual([i["id"] for i in self.I if i["source"] == s], ids)
    def test_math_levels_balanced(self):
        from collections import Counter
        self.assertEqual(set(Counter(i["stratum"] for i in self.I if i["source"] == "MATH-500").values()), {40})
    def test_gold_scores_one_and_wrong_scores_zero(self):
        for i in self.I:
            self.assertEqual(mathcheck.score(i, "\\boxed{%s}" % i["answer"]), 1.0, i["id"])
            self.assertEqual(mathcheck.score(i, "no box " + i["answer"]), 0.0, i["id"])      # SPIRAL: only the box counts
    def test_no_gpqa(self):
        self.assertFalse([i for i in self.I if "gpqa" in i["id"].lower()])
    def test_private_manifest_lists_items(self):
        t = open(os.path.join(HERE, "PRIVATE_FILES")).read(); self.assertIn("items_A.jsonl", t)

import physcheck
class PartB(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.I = items("items_B.jsonl")
    def test_counts(self):
        from collections import Counter
        self.assertEqual(sum(Counter(i["source"] for i in self.I).values()), 250)
        self.assertEqual(Counter(i["source"] for i in self.I), {"JEEBench-physics": 50, "PHYSICS-en": 128, "OlympiadBench-physics": 41, "IPhO": 31})
    def test_gold_scores_one(self):
        for i in self.I:
            gold = i["answer"] if i["grader"] == "phys_mcq" else repr(i["answer"])
            self.assertEqual(physcheck.score(i, "so \\boxed{%s}" % gold), 1.0, i["id"])
            self.assertEqual(physcheck.score(i, "no box"), 0.0)
    def test_known_numeric_forms(self):         # one known answer per source family: the forms the sources write
        n = {"grader": "phys_numeric", "answer": 37500.0, "tol_abs": 0.0, "tol_rel": 0.01}
        for r in ("\\boxed{3.75 \\times 10^{4}}", "\\boxed{3.75 \\times 10^{4}~\\mathrm{J}}", "\\boxed{37500 \\text{ J}}", "\\boxed{37,500}", "\\boxed{3.76\\times10^4}"):
            self.assertEqual(physcheck.score(n, r), 1.0, r)
        for r in ("\\boxed{3.9 \\times 10^{4}}", "\\boxed{x}", "\\boxed{}"): self.assertEqual(physcheck.score(n, r), 0.0, r)
        olymp = {"grader": "phys_numeric", "answer": 2022.2, "tol_abs": 0.1, "tol_rel": 0.0}           # OlympiadBench: absolute 'error' field
        self.assertEqual(physcheck.score(olymp, "\\boxed{2022.25 \\mathrm{~kg/m^3}}"), 1.0); self.assertEqual(physcheck.score(olymp, "\\boxed{2022.4}"), 0.0)
        jee = {"grader": "phys_numeric", "answer": 0.25, "tol_abs": 0.005, "tol_rel": 0.0}               # JEEBench numeric: correct to the 2nd decimal
        self.assertEqual(physcheck.score(jee, "\\boxed{0.25}"), 1.0); self.assertEqual(physcheck.score(jee, "\\boxed{0.27}"), 0.0)
        self.assertEqual(physcheck.score({"grader": "phys_numeric", "answer": 9.0, "tol_abs": 0.0, "tol_rel": 0.0}, "\\boxed{9}"), 1.0)      # JEE integer: exact
    def test_scientific_notation_not_eulers_e(self):
        n = {"grader": "phys_numeric", "answer": 3e16, "tol_abs": 0.0, "tol_rel": 0.01}
        self.assertEqual(physcheck.score(n, "\\boxed{3e+16}"), 1.0); self.assertEqual(physcheck.score(n, "\\boxed{3e16}"), 1.0); self.assertEqual(physcheck.score(n, "\\boxed{3}"), 0.0)
    def test_mcq_sets(self):
        m = {"grader": "phys_mcq", "answer": "ABD"}
        for r in ("\\boxed{ABD}", "\\boxed{A, B, D}", "\\boxed{(D)(B)(A)}"): self.assertEqual(physcheck.score(m, r), 1.0, r)
        for r in ("\\boxed{AB}", "\\boxed{ABCD}", "\\boxed{x}"): self.assertEqual(physcheck.score(m, r), 0.0, r)
        self.assertEqual(physcheck.score({"grader": "phys_mcq", "answer": "B"}, "\\boxed{B}"), 1.0)

class Stats(unittest.TestCase):
    def test_forgetting_flag_and_paired_ci(self):
        import run_final as rf
        rows = [{"id": f"x{i}", "part": "A", "source": "GSM8K", "type": "numeric", "k": 1, "scores": [1.0], "pass": 1.0, "truncated": 0} for i in range(40)]
        worse = [{**r, "pass": 0.0 if i < 10 else 1.0} for i, r in enumerate(rows)]
        c = rf.compare({"rows": rows}, {"rows": worse})
        self.assertIn("flag", c["part A"]); self.assertAlmostEqual(c["part A"]["mean"], -0.25, 3)
        self.assertNotIn("flag", rf.compare({"rows": rows}, {"rows": rows})["part A"])

class Macro(unittest.TestCase):
    def test_macro_is_mean_of_source_means(self):
        import run_final as rf
        rows = [{"id": f"a{i}", "part": "B", "source": "S1", "pass": 1.0} for i in range(90)] + [{"id": f"b{i}", "part": "B", "source": "S2", "pass": 0.0} for i in range(10)]
        self.assertAlmostEqual(rf.b_macro(rows)["mean"], 0.5, 3)                      # micro would be 0.9
        res = {"rows": [{**r, "k": 1, "truncated": 0, "type": "numeric"} for r in rows]}
        self.assertAlmostEqual(rf.report(res)["part B micro"]["mean"], 0.9, 3); self.assertIn("part B MACRO (headline)", rf.report(res))
        self.assertIn("part B MACRO (headline)", rf.compare(res, res))
class PartC(unittest.TestCase):
    def test_numeric_tol_dispatch(self):
        import run_final as rf
        it = {"grader": "numeric_tol", "answer": 100.0, "tolerance": {"rel": 0.01, "abs": 0.1}}
        self.assertEqual(rf.score_one(it, "so \\boxed{100.5}"), 1.0); self.assertEqual(rf.score_one(it, "so \\boxed{102}"), 0.0)
if __name__ == "__main__": unittest.main()
