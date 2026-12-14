import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_metrics as L

HALO = "  5%|▌         | 1/20 [00:01<00:20,  1.10s/it]      {'loss': '11.8', 'grad_norm': '5.875', 'learning_rate': '0.00015', 'num_attended_tokens_seen': '1000', 'epoch': '0.1'}\n"


class T(unittest.TestCase):
    def mk(self, **k):
        self.d = tempfile.mkdtemp(); return L.Live("t", dirs=[self.d], **k)
    def rows(self):
        p = os.path.join(self.d, "t", "metrics_live.jsonl")
        return [json.loads(x) for x in open(p)] if os.path.exists(p) else []
    def test_trl_dict(self):
        lv = self.mk(); self.assertEqual(lv.feed(HALO), 1); r = self.rows()[0]
        self.assertEqual((r["loss"], r["grad_norm"], r["lr"], r["step"], r["total"]), (11.8, 5.875, 0.00015, 1, 20))
    def test_halo_t4_row(self):
        lv = self.mk(); lv.feed("{'step_time_seconds': 12.5, 'step_tokens_per_second': 900.0, 'episode/reward': 0.4, 'valid_rate': 0.9, 'cut_rate': 0.05, 'loss': 0.1, 'update': 7}\n")
        r = self.rows()[0]; self.assertEqual((r["reward_mean"], r["valid_rate"], r["cut_rate"], r["update"], r["tokens_per_s"]), (0.4, 0.9, 0.05, 7, 900.0))
    def test_json_line(self):
        lv = self.mk(); lv.feed('{"loss": 2.5, "learning_rate": 1e-5, "step": 9}\n'); self.assertEqual(self.rows()[0]["step"], 9)
    def test_partial_lines(self):
        lv = self.mk(); a, b = HALO[:60], HALO[60:]
        self.assertEqual(lv.feed(a), 0); self.assertEqual(lv.feed(b), 1)
    def test_two_rows_cr(self):
        lv = self.mk(); self.assertEqual(lv.feed(HALO.rstrip("\n") + "\r" + HALO), 2)
    def test_garbage(self):
        lv = self.mk()
        for g in ["", "\x00\xff{{{", "{'loss': }", "{'loss': 'nan'}\n", "Traceback...\n", "{'a': 1}\n", "{'train_runtime': 3, 'loss': 1}\n", "@@HB {}\n"]:
            self.assertEqual(lv.feed(g), 0)
        self.assertEqual(self.rows(), [])
    def test_never_raises(self):
        lv = L.Live("t", dirs=["/proc/nonexistent/x"]); self.assertEqual(lv.feed(HALO), 0); lv.finish()
        lv = self.mk(); lv.feed(None); lv.feed(123)
    def test_status_and_runs(self):
        lv = self.mk(gpus=2, rate=4.75, cap_usd=9.5); lv.feed(HALO); lv.finish()
        s = json.load(open(os.path.join(self.d, "t", "status.json"))); self.assertEqual((s["gpus"], s["cap_usd"], s["state"], s["step"]), (2, 9.5, "done", 1))
        self.assertEqual(json.load(open(os.path.join(self.d, "runs.json"))), ["t"])
    def test_replay_recorded_smoke(self):
        p = os.path.join(L.ROOT, "results", "gpu_smokes", "tiny_trainer", "run2", "ref.log")
        if not os.path.exists(p): self.skipTest("no recorded log")
        lv = self.mk(); L.follow(lv, p, stop_idle=0.0, speed=1000); r = self.rows()
        self.assertEqual((len(r), r[0]["loss"], r[-1]["step"]), (20, 11.8, 20))


if __name__ == "__main__": unittest.main()
