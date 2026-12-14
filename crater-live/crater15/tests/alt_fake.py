"""Test double for selfplay.Caller: NO network, NO key. Replies come from the scripted bots of policies.py applied to the LIVE alternating game (cl.current_game, set by alt_selfplay.run_turns), so the whole
generator (turn loop, retries, restarts, resume, budget, export, rubrics, pages) can be exercised for free. Writes the same raw-record layout as the real Caller."""
import json, os, random, sys, time, zlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import selfplay as S, policies as Q, parse


class FakeCaller:
    def __init__(self, run_id, path, hard, bad_rate=0.0, noise=12.0, tout=900, max_tokens=4096, temperature=0.65, log_calls=None):
        self.run_id, self.prompt, self.path, self.k, self.hard, self.spent, self.n = run_id, "P1", path, "NO-KEY", hard, 0.0, 0
        self.tg, self.max_tokens, self.temperature, self.bad_rate, self.noise, self.tout = True, max_tokens, temperature, bad_rate, noise, tout
        self.current_game = None; self.log_calls = log_calls if log_calls is not None else []
        self.rng = random.Random(zlib.crc32(f"{os.path.basename(os.path.dirname(path))}{bad_rate}".encode()))

    def log(self, rec):
        with open(self.path, "a") as f: f.write(json.dumps(rec) + "\n")

    def call(self, text, meta):
        b = S.body(text, self.max_tokens, self.temperature)
        if self.spent + S.worst_usd(b) > self.hard: raise S.HardCap(f"HARD_USD {self.hard} would be exceeded (spent {self.spent:.5f})")
        self.n += 1; g = self.current_game; seat = "AB".index(meta["seat"]); assert g.mover() == seat, "asked the wrong seat: turn order broken"
        self.log_calls.append(meta)
        if self.rng.random() < self.bad_rate: reply, finish = "I am not sure. No box here.", "stop"
        else:
            a, _ = Q.choose_ordered("naive", g.s, seat, "fixed", self.noise, random.Random(g.seed * 31 + g.ply * 7 + meta["attempt"]))
            reply, finish = "Thinking about the shot...\n\\boxed{" + parse.to_compact(a) + "}", "stop"
        tin, tout = len(text) // 3, self.tout; cost = (tin * S.PM_IN + tout * S.PM_OUT) / 1e6; self.spent += cost
        js = {"choices": [{"message": {"content": reply}, "finish_reason": finish}], "usage": {"prompt_tokens": tin, "completion_tokens": tout}}
        self.log({"kind": "raw", "run": self.run_id, "prompt": self.prompt, "call": self.n, "net_attempt": 0, "ts": time.time(), "seconds": 0.0, "request": b, "response": js, **meta, "temperature": b["temperature"], "top_p": None})
        return {"reply": reply, "finish": finish, "tokens_in": tin, "tokens_out": tout, "seconds": 0.0, "cost_usd": round(cost, 6), "attempt": 0}


def factory(**kw):
    """-> factory(run_id, calls_path, budget) for alt_dataset_gen.run_job"""
    return lambda run_id, path, budget: FakeCaller(run_id, path, budget, **kw)
