"""Tests for items_C.jsonl and nearcheck graders. Run with the client venv that has reasoning-gym==0.1.25:
  /path/venv/bin/python -I -m unittest probe/transfer_final/test_near.py   (from crater/)   or   python -I test_near.py"""
import json, os, sys, unittest
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nearcheck
def load(p): return [json.loads(l) for l in open(os.path.join(HERE, p))]
C = load("items_C.jsonl")
def box(x): return "so the answer is \\boxed{%s}" % x
class Counts(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(Counter(i["source"] for i in C), {"Reasoning-Gym": 250, "SpatialEval-text": 125, "ACPBench": 125, "MATH-500": 50})
        self.assertEqual(len({i["id"] for i in C}), 550); self.assertEqual(len({i["prompt"] for i in C}), 550)
    def test_no_overlap_with_AB(self):
        ab = {i["id"] for p in ("items_A.jsonl", "items_B.jsonl") for i in load(p)}; self.assertFalse(ab & {i["id"] for i in C})
        self.assertFalse({i["prompt"] for i in load("items_A.jsonl") + load("items_B.jsonl")} & {i["prompt"] for i in C})
    def test_math_total_250(self):
        self.assertEqual(sum(1 for i in load("items_A.jsonl") + C if i["source"] == "MATH-500"), 250)
    def test_gsm_adjust(self):
        a = json.load(open(os.path.join(HERE, "adjust_1275.json"))); d = set(a["drop_ids"]["GSM8K"])
        self.assertEqual(len(d), 25); self.assertTrue(d <= {i["id"] for i in load("items_A.jsonl") if i["source"] == "GSM8K"})
class Gold(unittest.TestCase):
    def test_gold_scores_one_wrong_zero(self):
        import mathcheck
        for i in C:
            if i["grader"] == "rg_score":
                self.assertEqual(nearcheck.score(i, box(i["answer"])), 1.0, i["id"])
                self.assertEqual(nearcheck.score(i, "no box " + i["answer"]), 0.0, i["id"])
            elif i["grader"] == "mcq_boxed":
                self.assertEqual(nearcheck.score(i, box(i["answer"])), 1.0); wrong = "ABCD".replace(i["answer"], "")[0]
                self.assertEqual(nearcheck.score(i, box(wrong)), 0.0)
            else: self.assertEqual(mathcheck.score(i, box(i["answer"])), 1.0, i["id"])
class HandMade(unittest.TestCase):
    def one(self, task): return next(i for i in C if i["meta"].get("task") == task and i["grader"] == "rg_score")
    def test_rotate_matrix_wrong_and_latex_rows(self):
        i = self.one("rotate_matrix"); g = i["answer"]
        self.assertEqual(nearcheck.score(i, box(g.replace("\n", " \\\\ "))), 1.0)     # LaTeX row breaks accepted
        rows = g.split("\n"); bad = "\n".join(rows[::-1]) if rows[::-1] != rows else g + "\n0"
        self.assertEqual(nearcheck.score(i, box(bad)), 0.0)
    def test_halting_true_false(self):
        i = self.one("game_of_life_halting"); other = "True" if i["answer"] == "False" else "False"
        self.assertEqual(nearcheck.score(i, box("\\text{%s}" % i["answer"])), 1.0); self.assertEqual(nearcheck.score(i, box(other)), 0.0)
    def test_sokoban_bad_moves(self):
        i = self.one("sokoban"); self.assertEqual(nearcheck.score(i, box("U")), 0.0)
    def test_rush_hour_empty_and_junk(self):
        i = self.one("rush_hour"); self.assertEqual(nearcheck.score(i, box("")), 0.0); self.assertEqual(nearcheck.score(i, box("Z+9")), 0.0)
    def test_last_box_counts(self):
        i = self.one("rotten_oranges"); self.assertEqual(nearcheck.score(i, "\\boxed{999} then \\boxed{%s}" % i["answer"]), 1.0)
        self.assertEqual(nearcheck.score(i, "\\boxed{%s} then \\boxed{999}" % i["answer"]), 0.0)
    def test_mcq_forms(self):
        i = next(x for x in C if x["source"] == "ACPBench"); g = i["answer"]
        for f in ("%s", "(%s)", "%s.", "\\text{%s}"): self.assertEqual(nearcheck.score(i, box(f % g)), 1.0, f)
    def test_junk_scores_zero_everywhere(self):
        for i in C:
            if i["grader"] == "rg_score": self.assertEqual(nearcheck.score(i, box("zzz 7 qq")), 0.0, i["id"])
    def test_clean(self): self.assertEqual(nearcheck.clean_rg("\\text{1 2} \\\\ 3 4"), "1 2\n 3 4".replace("\n ", "\n"))
class Reproducible(unittest.TestCase):
    def test_rg_regenerates(self):
        import reasoning_gym as rg
        for i in C:
            if i["grader"] != "rg_score": continue
            m = i["meta"]; e = rg.create_dataset(m["task"], size=m["index"] + 1, seed=m["dataset_seed"], **m["config"])[m["index"]]; self.assertEqual(e["question"], m["entry"]["question"])
if __name__ == "__main__": unittest.main()
