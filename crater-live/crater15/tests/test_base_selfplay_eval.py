"""base_selfplay_eval against a LOCAL FAKE /v1/completions server (no model, no network). Run from crater/: python3 -I crater15/tests/test_base_selfplay_eval.py"""
import json, os, subprocess, sys, tempfile, threading, unittest, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CRATER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SEEN = []
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); SEEN.append(b); h = zlib.crc32(b["prompt"].encode()) % 40
        if "KILLME" in os.environ.get("X", "") : pass
        if h == 0: text, fin = "rambling " * 50, "length"                                  # cut at the cap -> invalid
        elif h == 1: text, fin = "I think shoot. no box", "stop"                           # no box -> invalid
        else: text, fin = "Reasoning.\n\\boxed{bazooka angle=%d power=%d}" % (30 + h, 40 + h), "stop"
        out = json.dumps({"choices": [{"index": 0, "text": text, "finish_reason": fin}], "usage": {"prompt_tokens": 500, "completion_tokens": 30}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=cls.srv.serve_forever, daemon=True).start(); cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()
    def go(self, out, *extra):
        return subprocess.run([sys.executable, "-I", os.path.join(CRATER, "crater15", "base_selfplay_eval.py"), "run", "--url", self.url, "--tag", "t", "--out", out, "--model", "fake", "--concurrency", "4", *extra], capture_output=True, text=True, cwd=CRATER, env={"PYTHONPATH": CRATER})
    def test_flow(self):
        out = tempfile.mkdtemp(); SEEN.clear(); r = self.go(out, "--limit", "6"); self.assertEqual(r.returncode, 0, r.stderr[-2000:] + r.stdout[-1000:])
        S = [json.load(open(os.path.join(out, "games", d, "summary.json"))) for d in os.listdir(os.path.join(out, "games"))]; self.assertEqual(len(S), 6)
        self.assertTrue(all(b["prompt"].endswith("\n\nReply:\n") and b["temperature"] == 0.6 and b["top_p"] == 0.95 and b["max_tokens"] == 4096 and "stop" not in b for b in SEEN))
        for s in S:
            self.assertLessEqual(s["rounds_played"], 25); self.assertIn("rewards", s["end"]) if s["end"]["kind"] in ("invalid", "double_invalid") else None
            self.assertTrue(s["end"]["kind"] in ("kill", "cap", "cap_draw", "double_kill", "invalid", "double_invalid"))
        d = os.path.join(out, "games", S[0]["id"]); recs = [json.loads(l) for l in open(os.path.join(d, "calls.jsonl"))]
        self.assertEqual(recs[0]["kind"], "game_start"); i_raw = next(i for i, x in enumerate(recs) if x["kind"] == "raw"); i_par = next(i for i, x in enumerate(recs) if x["kind"] == "parsed"); self.assertLess(i_raw, i_par)   # raw before parsing
        self.assertEqual([s.get("rubric_error") for s in S if s.get("rubric_error")], []); self.assertTrue(all("rubric" in s and "extra" in s for s in S)); rep = json.load(open(os.path.join(out, "report.json"))); self.assertEqual(rep["games_finished"], 6); self.assertGreater(rep["valid_share"], 0.5)
        n = len(SEEN); r = self.go(out, "--limit", "6"); self.assertIn("0 to play", r.stdout); self.assertEqual(len(SEEN), n)      # resume: nothing replayed
        r = self.go(out, "--limit", "6", "--temperature", "0.7"); self.assertNotEqual(r.returncode, 0)                           # settings change refused
    def test_partial_game_replayed_and_stop_file(self):
        out = tempfile.mkdtemp(); SEEN.clear(); open(os.path.join(out, "STOP"), "w").close(); r = self.go(out, "--limit", "2"); self.assertEqual(r.returncode, 0); self.assertEqual(len(SEEN), 0)
        os.remove(os.path.join(out, "STOP")); gid = json.load(open(os.path.join(CRATER, "results", "crater15_eval", "manifest.json")))["games"][0]["id"]; d = os.path.join(out, "games", gid); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "calls.jsonl"), "w").write('{"kind":"game_start"}\n'); r = self.go(out, "--ids", gid, "--no-rubrics"); self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertTrue([f for f in os.listdir(d) if f.startswith("calls.partial-")]); self.assertTrue(os.path.exists(os.path.join(d, "summary.json")))
if __name__ == "__main__": unittest.main()
