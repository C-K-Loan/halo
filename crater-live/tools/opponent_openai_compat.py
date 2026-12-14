#!/usr/bin/env python3
"""Opponent adapter for ANY OpenAI-compatible chat endpoint (OpenAI, Gemini compat, OpenRouter, vLLM chat, ...).. BUILD ONLY: nothing here runs by itself.
Same contract as tools/game_score/opponents.py (Adapter.reply -> text/finish/tokens/seconds/usd): the P1 prompt goes out as ONE user message, the harness (game_score.ask) parses the reply with
crater15.parse.parse_reply and applies the invalid-ends-the-game rule exactly as for the Mistral teacher. No parser or rule logic is duplicated or changed here; opponents.py is NOT edited
(the CLI below only wraps O.make_adapter for the spec "oai").
Key: read from the env var NAMED by --key-env at the first call; never stored, logged or echoed.
Cost: --price-in / --price-out are USD per 1M tokens; cost = usage tokens x price. --max-usd is a HARD cap: before every call the worst case (prompt chars/3 tokens x price_in + max_tokens x price_out) is RESERVED
under a lock (so 8 parallel calls cannot overshoot); if spent + reserved + worst > cap the call is refused, the STOP file is touched and the harness ends the run (resume later with a higher cap).
Log: --cost-log JSONL, one line per call with game key, round-independent call number, tokens, usd, game_usd (running total for that game) and total_usd.
Usage: python3 tools/opponent_openai_compat.py --base-url https://openrouter.ai/api/v1 --model vendor/model --key-env OPENROUTER_API_KEY --price-in 0.5 --price-out 2 --max-usd 3 \
         --cost-log results/x/cost.jsonl -- run --a model:http://H:8000@NAME --b oai --out results/game_score/x      (everything after -- goes to game_score.py; `oai` = this adapter)"""
from __future__ import annotations
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "game_score")); sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))
import opponents as O

CHARS_PER_TOK_WORST = 3.0
RETRY_HTTP = (408, 429, 500, 502, 503, 504)


class OpenAICompat(O.Adapter):
    kind = "teacher"; needs_prompt = True          # kind "teacher": the harness treats it as a paid LLM opponent
    def __init__(self, base_url, model, key_env, price_in, price_out, max_usd, temperature=0.6, max_tokens=4096, timeout=120.0, retries=2, backoff=2.0,
                 cost_log=os.devnull, concurrency=8, stop_file=None, token_param="max_tokens", extra_body=None, transport=None, key=None):
        if not max_usd or max_usd <= 0: raise ValueError("max_usd must be > 0")
        self.url = base_url.rstrip("/") + "/chat/completions"; self.model, self.key_env, self.pin, self.pout = model, key_env, float(price_in), float(price_out)
        self.max_usd, self.temperature, self.max_tokens, self.timeout, self.retries, self.backoff = float(max_usd), temperature, max_tokens, timeout, retries, backoff
        self.cost_log, self.stop_file, self.token_param, self.extra, self._transport, self._key = cost_log, stop_file, token_param, extra_body or {}, transport, key
        self.name = f"oai:{model}"; self._spent = 0.0; self._reserved = 0.0; self._n = 0; self._games = {}; self._lock = threading.Lock(); self._sem = threading.BoundedSemaphore(concurrency)

    def spent(self): return self._spent
    def _worst(self, text): return (len(text) / CHARS_PER_TOK_WORST * self.pin + self.max_tokens * self.pout) / 1e6
    def _log(self, rec):
        with self._lock:
            with open(self.cost_log, "a") as f: f.write(json.dumps(rec) + "\n")
    def _get_key(self):
        if self._key is None:
            self._key = os.environ.get(self.key_env, "")
            if not self._key: raise RuntimeError(f"env var {self.key_env} is empty or unset")
        return self._key
    def _post(self, data):
        if self._transport: return self._transport(self.url, data, self.timeout)
        r = urllib.request.Request(self.url, data, {"Content-Type": "application/json", "Authorization": "Bearer " + self._get_key()})
        with urllib.request.urlopen(r, timeout=self.timeout) as resp: return json.load(resp)
    def _fail(self, msg): return {"text": "", "finish": "error", "tokens_in": 0, "tokens_out": 0, "seconds": 0.0, "usd": 0.0, "error": msg[:200]}

    def reply(self, game, seat, prompt_fn, seed):
        text = prompt_fn(); gkey = f"{getattr(game, 'seed', id(game))}.{seat}"
        worst = self._worst(text)
        with self._lock:
            if self._spent + self._reserved + worst > self.max_usd:
                if self.stop_file:
                    try: open(self.stop_file, "a").close()
                    except OSError: pass
                return self._fail(f"HARD_USD {self.max_usd} would be exceeded (spent {self._spent:.5f}, reserved {self._reserved:.5f}, worst {worst:.5f}); stop")
            self._reserved += worst; self._n += 1; n = self._n
        try:
            body = {"model": self.model, "messages": [{"role": "user", "content": text}], self.token_param: self.max_tokens, **self.extra}
            if self.temperature is not None: body["temperature"] = self.temperature
            data = json.dumps(body).encode(); err = None
            with self._sem:
                for attempt in range(self.retries + 1):
                    t0 = time.time()
                    try:
                        js = self._post(data); secs = round(time.time() - t0, 3)
                        ch = js["choices"][0]; cc = (ch.get("message") or {}).get("content") or ""
                        if isinstance(cc, list): cc = "".join(x.get("text", "") for x in cc if isinstance(x, dict) and x.get("type") == "text")
                        u = js.get("usage") or {}; tin, tout = int(u.get("prompt_tokens", 0) or 0), int(u.get("completion_tokens", 0) or 0)
                        cost = (tin * self.pin + tout * self.pout) / 1e6
                        with self._lock: self._spent += cost; g = self._games[gkey] = self._games.get(gkey, 0.0) + cost; tot = self._spent
                        self._log({"call": n, "game": gkey, "attempt": attempt, "tokens_in": tin, "tokens_out": tout, "usd": round(cost, 8), "game_usd": round(g, 8), "total_usd": round(tot, 8), "seconds": secs, "finish": ch.get("finish_reason")})
                        return {"text": cc, "finish": ch.get("finish_reason") or "stop", "tokens_in": tin, "tokens_out": tout, "seconds": secs, "usd": round(cost, 8)}
                    except urllib.error.HTTPError as e:
                        err = f"http {e.code}"; retry = e.code in RETRY_HTTP
                    except Exception as e:                       # timeouts, connection errors, bad JSON, missing fields, missing key
                        err = repr(e); retry = isinstance(e, (TimeoutError, ConnectionError, urllib.error.URLError, json.JSONDecodeError, OSError))
                    self._log({"call": n, "game": gkey, "attempt": attempt, "error": err[:200], "usd": 0.0})
                    if not retry or attempt >= self.retries: break
                    time.sleep(self.backoff * (2 ** attempt))
            return self._fail(err or "unknown")
        finally:
            with self._lock: self._reserved -= worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True); ap.add_argument("--key-env", required=True, help="NAME of the env var holding the key")
    ap.add_argument("--price-in", type=float, required=True, help="USD per 1M input tokens"); ap.add_argument("--price-out", type=float, required=True, help="USD per 1M output tokens"); ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--cost-log", required=True); ap.add_argument("--concurrency", type=int, default=8); ap.add_argument("--timeout", type=float, default=120.0); ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--max-tokens", type=int, default=4096); ap.add_argument("--token-param", default="max_tokens", help="max_tokens or max_completion_tokens")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into the request body (e.g. reasoning settings)"); ap.add_argument("game_score_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv); rest = [x for x in a.game_score_args if x != "--"] if a.game_score_args[:1] == ["--"] else a.game_score_args
    if not rest: raise SystemExit("pass the game_score.py arguments after --")
    os.makedirs(os.path.dirname(os.path.abspath(a.cost_log)), exist_ok=True)
    out = rest[rest.index("--out") + 1] if "--out" in rest else None
    ad = OpenAICompat(a.base_url, a.model, a.key_env, a.price_in, a.price_out, a.max_usd, a.temperature, a.max_tokens, a.timeout, a.retries, cost_log=a.cost_log, concurrency=a.concurrency,
                      stop_file=os.path.join(out, "STOP") if out else None, token_param=a.token_param, extra_body=json.loads(a.extra_body))
    orig = O.make_adapter; O.make_adapter = lambda spec, cfg=None: ad if spec == "oai" else orig(spec, cfg)
    import game_score as GS
    args = GS.parser().parse_args(rest); args.fn(args)


if __name__ == "__main__": main()
