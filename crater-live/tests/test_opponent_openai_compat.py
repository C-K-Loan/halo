"""CPU tests for tools/opponent_openai_compat.py against a FAKE local http server (127.0.0.1, no external network, no key): python3 -m unittest tests/test_opponent_openai_compat.py"""
import http.server, json, os, sys, tempfile, threading, time, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(CRATER, "tools")); sys.path.insert(0, os.path.join(CRATER, "tools", "game_score")); sys.path.insert(0, CRATER)
import opponent_openai_compat as M
from crater15 import par_sim as P, parse

class H(http.server.BaseHTTPRequestHandler):
    mode = "ok"; seen = []; hits = 0; usage = (2000, 1000)
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); H.seen.append((self.headers.get("Authorization"), body)); H.hits += 1
        if H.mode == "timeout": time.sleep(1.0)
        if H.mode == "flaky" and H.hits == 1: self.send_response(503); self.end_headers(); return
        text = {"ok": "think \\boxed{walk=0 bazooka angle=45 power=60}", "invalid": "I refuse to box anything"}.get(H.mode, "think \\boxed{walk=0 bazooka angle=45 power=60}")
        out = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": H.usage[0], "completion_tokens": H.usage[1]}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers()
        try: self.wfile.write(out)
        except OSError: pass

class T(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); c.url = f"http://127.0.0.1:{c.srv.server_address[1]}/v1"; threading.Thread(target=c.srv.serve_all if False else c.srv.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(c): c.srv.shutdown()
    def setUp(self): H.mode, H.seen, H.hits, H.usage = "ok", [], 0, (2000, 1000); self.d = tempfile.mkdtemp(); self.log = os.path.join(self.d, "cost.jsonl")
    def mk(self, **kw):
        a = dict(base_url=self.url, model="m", key_env="X", price_in=1.0, price_out=2.0, max_usd=1.0, cost_log=self.log, key="SECRET-NOT-REAL", backoff=0.01, max_tokens=100); a.update(kw)
        return M.OpenAICompat(a.pop("base_url"), a.pop("model"), a.pop("key_env"), a.pop("price_in"), a.pop("price_out"), a.pop("max_usd"), **a)
    def game(self): return P.Game(12345)

    def test_success_one_user_message_cost_log(self):
        ad = self.mk(); g = self.game(); r = ad.reply(g, 0, lambda: "PROMPT P1", 1)
        self.assertEqual((r["tokens_in"], r["tokens_out"], r["finish"]), (2000, 1000, "stop")); self.assertAlmostEqual(r["usd"], 2000e-6 + 2000e-6)
        auth, body = H.seen[0]; self.assertEqual(body["messages"], [{"role": "user", "content": "PROMPT P1"}]); self.assertEqual(auth, "Bearer SECRET-NOT-REAL")
        rec = [json.loads(l) for l in open(self.log)]; self.assertEqual(len(rec), 1); self.assertAlmostEqual(rec[0]["game_usd"], 0.004); self.assertNotIn("SECRET", open(self.log).read())
        ad.reply(g, 0, lambda: "PROMPT", 2); self.assertAlmostEqual([json.loads(l) for l in open(self.log)][-1]["game_usd"], 0.008)
        view = P.view(g.s, 0); self.assertIsNone(parse.parse_reply(view, r["text"], r["finish"], "compact")["invalid"])      # the harness parser accepts it

    def test_invalid_reply_goes_to_the_shared_parser(self):
        H.mode = "invalid"; ad = self.mk(); g = self.game(); r = ad.reply(g, 0, lambda: "P", 1); self.assertNotIn("error", r)
        self.assertIsNotNone(parse.parse_reply(P.view(g.s, 0), r["text"], r["finish"], "compact")["invalid"])

    def test_timeout_is_exception_safe_and_free(self):
        H.mode = "timeout"; ad = self.mk(timeout=0.2, retries=1); r = ad.reply(self.game(), 0, lambda: "P", 1)
        self.assertEqual(r["finish"], "error"); self.assertIn("error", r); self.assertEqual(ad.spent(), 0.0); self.assertEqual(ad._reserved, 0.0)

    def test_retry_on_503(self):
        H.mode = "flaky"; ad = self.mk(); r = ad.reply(self.game(), 0, lambda: "P", 1); self.assertEqual(r["finish"], "stop"); self.assertEqual(H.hits, 2)

    def test_connection_refused_and_missing_key(self):
        ad = self.mk(base_url="http://127.0.0.1:1/v1", retries=0); self.assertEqual(ad.reply(self.game(), 0, lambda: "P", 1)["finish"], "error")
        os.environ.pop("NOPE_KEY_VAR", None); ad = M.OpenAICompat(self.url, "m", "NOPE_KEY_VAR", 1, 1, 1.0, cost_log=self.log); r = ad.reply(self.game(), 0, lambda: "P", 1); self.assertEqual(r["finish"], "error"); self.assertEqual(H.hits, 0)

    def test_cap_hit_stops(self):
        stop = os.path.join(self.d, "STOP"); H.usage = (100, 50); ad = self.mk(max_usd=0.00045, stop_file=stop, max_tokens=100)      # a call costs 0.0002 (worst case 0.0003): the 2nd call would not fit
        g = self.game(); r1 = ad.reply(g, 0, lambda: "x" * 300, 1); self.assertEqual(r1["finish"], "stop")
        r2 = ad.reply(g, 0, lambda: "x" * 300, 2); self.assertEqual(r2["finish"], "error"); self.assertIn("HARD_USD", r2["error"]); self.assertEqual(H.hits, 1); self.assertTrue(os.path.exists(stop)); self.assertLessEqual(ad.spent(), 0.00045)

    def test_parallel_reservation_never_overshoots(self):
        H.usage = (10, 50); ad = self.mk(max_usd=0.0008, max_tokens=100, concurrency=8); out = []
        ts = [threading.Thread(target=lambda: out.append(ad.reply(self.game(), 0, lambda: "x" * 30, 1))) for _ in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
        self.assertLessEqual(ad.spent(), 0.0008); self.assertGreaterEqual(sum(r["finish"] == "error" for r in out), 1); self.assertGreaterEqual(sum(r["finish"] == "stop" for r in out), 1)

if __name__ == "__main__": unittest.main()
