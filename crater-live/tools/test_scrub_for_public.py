import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(__file__))
import scrub_for_public as s
class T(unittest.TestCase):
    def kinds(self, t): return {k for _, _, k in s.scan_text(t)}
    def test_flags(self):
        self.assertIn("email", self.kinds("mail a.b@example.com"))
        self.assertIn("hf_token", self.kinds("t=hf_" + "a" * 30))
        self.assertIn("sk_token", self.kinds("k=sk-" + "b" * 24))
        self.assertIn("home_path", self.kinds("/home/someone/x"))
        self.assertIn("ckl_marker", self.kinds("c" + "kl"))
        self.assertIn("gpqa_marker", self.kinds("GPQA item 3"))
    def test_clean(self):
        self.assertEqual(self.kinds("win rate 0.55 over 240 games, step 100"), set())
    def test_dir_and_exit(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "a.txt"), "w").write("ok")
            self.assertEqual(s.main([d]), 0)
            open(os.path.join(d, "b.log"), "w").write("/home/x/y")
            self.assertEqual(s.main([d]), 1)
if __name__ == "__main__": unittest.main()
