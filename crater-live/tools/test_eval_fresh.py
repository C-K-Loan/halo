import os, subprocess, sys, tempfile, unittest, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_fresh as EF
class T(unittest.TestCase):
    def test_lineage(self):
        for m, rs in [("CKL/agent-armageddon-t2-sft-ckpts@ckpt/step-0207", "p1"), ("CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120", "p1"), ("CKL/agent-armageddon-a1-condensed-ckpts@x", "p1"), ("CKL/agent-armageddon-t4c-hp-ckpts@x", "p1"),
                      ("CKL/agent-armageddon-t2p-ckpts@ckpt/step-0025", "lock3"), ("CKL/agent-armageddon-t5-ckpts@ckpt/step-0100", "lock3"), ("base", "lock3")]:
            self.assertEqual(EF.ruleset_for(m, "auto"), rs, m)
        self.assertEqual(EF.ruleset_for("base", "p1"), "p1")
    def test_draw_independent_of_ruleset_and_deterministic(self):
        a = EF.draw_maps(1, 2); b = EF.draw_maps(1, 2); c = EF.draw_maps(2, 2)
        self.assertEqual([g["map_seed"] for g in a["games"]], [g["map_seed"] for g in b["games"]]); self.assertNotEqual([g["map_seed"] for g in a["games"]], [g["map_seed"] for g in c["games"]])
        self.assertTrue(all(60_100_000 <= g["map_seed"] < 60_900_000 for g in a["games"]))
    def test_fake_both_rulesets(self):
        for rs, cap, grenade in (("p1", "of 25", True), ("lock3", "of 15", False)):
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "eval_fresh.py"), "--fake", "--seed", "1", "--per-type", "1", "--ruleset", rs, "--out", d + "/o", "--workdir", d], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout[-500:] + r.stderr[-500:]); res = json.load(open(d + "/o/eval_result.json"))
                self.assertEqual(res["ruleset"], rs); self.assertEqual(res["games"], 8); self.assertEqual(res["rounds_cap"], 25 if rs == "p1" else 15)
                if rs == "p1":
                    P = [json.loads(l)["prompt"] for l in open(d + "/o/replies.jsonl")]; self.assertTrue(all(cap in p and "grenade" in p.lower() for p in P))
if __name__ == "__main__": unittest.main()
