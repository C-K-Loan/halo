"""Harness test against a LOCAL FAKE /v1/completions server (no model, no network). Run: venv-with-reasoning-gym python -I test_base_eval.py"""
import json, os, subprocess, sys, tempfile, threading, unittest, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_base_eval as R
ITEMS = {R.base_wrapper.build_prompt_text(i["prompt"]): i for i in R.load_set("1275")}
SEEN = []
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); SEEN.append(body); it = ITEMS[body["prompt"]]; ch = []
        for j in range(body["n"]):
            mode = zlib.crc32(f"{it['id']}-{j}".encode()) % 10
            if mode == 0: ch.append({"text": "I keep thinking " * 20, "finish_reason": "length"})                  # cut, no box
            elif mode == 1: ch.append({"text": "answer is 42", "finish_reason": "stop"})                              # no box
            elif mode == 2: ch.append({"text": "\\boxed{zzz}", "finish_reason": "stop"})                              # wrong
            else: ch.append({"text": "think. \\boxed{%s}" % it["answer"], "finish_reason": "stop"})
        out = json.dumps({"choices": [{"index": k, **c} for k, c in enumerate(ch)], "usage": {"prompt_tokens": 100, "completion_tokens": 10 * body["n"]}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=cls.srv.serve_forever, daemon=True).start(); cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()
    def run_h(self, out, *extra):
        return subprocess.run([sys.executable, "-I", os.path.join(HERE, "run_base_eval.py"), *extra, "--url", self.url, "--out", out, "--model", "fake"], capture_output=True, text=True)
    def test_full_flow(self):
        out = tempfile.mkdtemp(); SEEN.clear()
        r = self.run_h(out, "run", "--limit", "60", "--concurrency", "8"); self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        raw = [json.loads(l) for l in open(os.path.join(out, "raw_replies.jsonl"))]; self.assertEqual(len(raw), 60)
        self.assertTrue(all(x["prompt"].endswith("\n\nReply:\n") for x in raw)); self.assertTrue(all(b["temperature"] == 0.6 and b["top_p"] == 0.95 and "stop" not in b for b in SEEN))
        self.assertTrue(all(b["max_tokens"] == 4096 for b in SEEN)); self.assertEqual(sorted({b["n"] for b in SEEN}), [1, 8])
        # resume: same command with a larger limit must not redo done items
        n_before = len(SEEN); r = self.run_h(out, "run", "--limit", "60", "--concurrency", "8"); self.assertIn("0 to run", r.stdout); self.assertEqual(len(SEEN), n_before)
        # settings change on the same dir is refused
        r = self.run_h(out, "run", "--limit", "60", "--temperature", "0.7"); self.assertNotEqual(r.returncode, 0); self.assertIn("different settings", r.stdout + r.stderr)
        rep = json.load(open(os.path.join(out, "report.json"))); self.assertFalse(rep["complete"]); self.assertEqual(rep["items_done"], 60); self.assertEqual(rep["temperature"], 0.6)
        pooled = rep["pooled_all"]; self.assertGreater(pooled["cut_share"], 0); self.assertGreater(pooled["unparsed_share"], pooled["cut_share"] - 1e-9); self.assertGreater(pooled["mean"], 0.3)
        self.assertTrue(rep["tokens_per_second"] is not None and set(rep["per_tier"]) <= set(R.TIER_ORDER))
        self.assertTrue(os.path.exists(os.path.join(out, "report.md")))
    def test_temperature_param_and_stop_file_and_resume_extends(self):
        out = tempfile.mkdtemp(); SEEN.clear(); open(os.path.join(out, "STOP"), "w").close()
        r = self.run_h(out, "run", "--limit", "10", "--temperature", "0.7"); self.assertEqual(r.returncode, 0); self.assertEqual(len(SEEN), 0)       # STOP file: nothing submitted, exit 0
        os.remove(os.path.join(out, "STOP")); r = self.run_h(out, "run", "--limit", "10", "--temperature", "0.7", "--no-grade"); self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(all(b["temperature"] == 0.7 for b in SEEN)); self.assertEqual(len(SEEN), 10)
    def test_set_750_and_1275_counts(self):
        a, b = R.load_set("750"), R.load_set("1275"); self.assertEqual((len(a), sum(i["k"] for i in a)), (750, 1240)); self.assertEqual((len(b), sum(i["k"] for i in b)), (1275, 1765))
        self.assertEqual(len({i["id"] for i in b}), 1275)
if __name__ == "__main__": unittest.main()
