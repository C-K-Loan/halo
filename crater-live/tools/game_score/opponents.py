"""Opponent adapters for the game-score harness. ONE interface: an adapter turns (game, seat, round, seed) into a REPLY (text + finish + token counts); the harness parses every reply the same way
(crater15.parse.parse_reply, grammar of the template) so bots, the teacher and models all pass the real validator; invalid = loss for that side (par_sim / alt_sim end rules).
  Adapter.reply(game, seat, prompt_fn, seed) -> {"text", "finish", "tokens_in", "tokens_out", "seconds", "usd"}
  prompt_fn() builds the locked P1 prompt text for this seat/state; bots never call it (adapter.needs_prompt False).
Specs (strings, picklable): bot:idle | bot:random | bot:naive[:NOISE] (naive oracle with aim noise sd NOISE, default 0; "noise-12 naive" = bot:naive:12) | bot:robust[:NOISE]
  | model:URL@NAME[,wrapper=base] (a vLLM OpenAI-compatible server; base wrapper = prompt + "\\n\\nReply:\\n" on /v1/completions) | teacher (Mistral Small 4 API: needs the harness flags --yes-api and --max-usd)
Reused code (nothing in crater15 is edited): crater15.policies (naive/robust/choose), rubrics.IDLE, parse.to_compact, base_selfplay_eval.Client, selfplay.Caller/body."""
from __future__ import annotations
import os, random, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, "..", ".."))
if CRATER not in sys.path: sys.path.insert(0, CRATER)
from crater15 import par_sim as P, parse, policies as Q, base_wrapper as W



def boxed(action): return "\\boxed{" + parse.to_compact(action) + "}"
def bot_reply(text, secs=0.0): return {"text": text, "finish": "stop", "tokens_in": 0, "tokens_out": 0, "seconds": round(secs, 4), "usd": 0.0}


class Adapter:
    name = "?"; kind = "bot"; needs_prompt = False; max_usd = None
    def reply(self, game, seat, prompt_fn, seed): raise NotImplementedError
    def spent(self): return 0.0


class IdleBot(Adapter):
    """The compact grammar REQUIRES exactly one weapon action, so a truly idle answer (walk=0 only, rubrics.IDLE) is invalid and would end the game. The idle bot therefore plays `walk=0` plus a HARMLESS
    shot: the first (angle, power) of a fixed grid whose shot leaves the map (no explosion, no damage, engine rule), found with sim.fly on the real state; if none exists a bazooka angle 90 power 1 lob."""
    name = "bot:idle"
    def reply(self, game, seat, prompt_fn, seed):
        from crater.sim import fly
        with P.rules():
            w = game.s.worms[seat]
            for ang in (0, 180, 10, 170, 20, 160, 30, 150, 40, 140):
                for pw in (100, 90, 80, 70):
                    c = game.s.copy()
                    if fly(c, c.worms[seat], ang, pw, "bazooka", 3)[2] in ("out", "timeout"):
                        return bot_reply(boxed({"order": ["walk", "shot"], "move": 0, "weapon": "bazooka", "angle": ang, "power": pw}))
        return bot_reply(boxed({"order": ["walk", "shot"], "move": 0, "weapon": "bazooka", "angle": 90, "power": 1}))


class RandomValidBot(Adapter):
    """A random but VALID compact answer: random weapon (grenade only with ammo left), angle 0..180, power 1..100, fuse 1..5, an optional walk of up to +-WALK columns. Candidates are checked through
    parse.parse_reply on the real view (up to 30 draws); if none passes, a fixed bazooka lob. Deterministic in `seed`."""
    name = "bot:random"
    def reply(self, game, seat, prompt_fn, seed):
        rng = random.Random(seed * 31 + seat); view = P.view(game.s, seat); t0 = time.time()
        for _ in range(30):
            a = {"weapon": "bazooka" if (view.ammo[seat].get("grenade", 0) <= 0 or rng.random() < 0.6) else "grenade", "angle": rng.randint(0, 180), "power": rng.randint(1, 100)}
            if a["weapon"] == "grenade": a["fuse"] = rng.randint(1, 5)
            if rng.random() < 0.5: a["move"] = rng.randint(-P.WALK, P.WALK)
            text = boxed(a)
            if parse.parse_reply(view, text, "stop", "compact")["invalid"] is None: return bot_reply(text, time.time() - t0)
        return bot_reply(boxed({"weapon": "bazooka", "angle": 45 if view.worms[1 - seat].x >= view.worms[seat].x else 135, "power": 60}), time.time() - t0)


class PolicyBot(Adapter):
    """crater15.policies naive / robust with Gaussian aim noise (oracle.noisy sd `noise` degrees and power points), the same choose() the self-play dry run and alt_botcheck use."""
    def __init__(self, policy="naive", noise=0.0): self.policy, self.noise = policy, float(noise); self.name = f"bot:{policy}" + (f":{noise:g}" if noise else "")
    def reply(self, game, seat, prompt_fn, seed):
        t0 = time.time(); rng = random.Random(seed * 7 + seat); a, _flags = Q.choose(self.policy, game.s, seat, self.noise, rng)
        return bot_reply(boxed(a), time.time() - t0)


class ModelServer(Adapter):
    """A vLLM OpenAI-compatible server, raw completions with the base wrapper (the one the SFT/RL models are trained with). Own client per adapter = per-seat routing (a second server URL = the previous-stage model)."""
    kind = "model"; needs_prompt = True
    def __init__(self, url, model, temperature=0.6, top_p=0.95, max_tokens=4096, api_key=None, stop=None, client=None):
        self.url, self.model_name = url, model; self.name = f"model:{url}@{model}"
        if client is None:
            from crater15.base_selfplay_eval import Client
            client = Client(url, model, temperature, top_p, max_tokens, api_key or os.environ.get("VLLM_API_KEY"), stop)
        self.client = client
    def reply(self, game, seat, prompt_fn, seed):
        r = self.client.complete(W.build_prompt_text(prompt_fn()), seed, lambda rec: None)
        return {"text": r["text"], "finish": r["finish"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "seconds": r["seconds"], "usd": 0.0}


TEACHER_TIN, TEACHER_TOUT, TEACHER_ROUNDS = 2700, 1000, 7        # planning figures (ASSUMED): prompt tokens per call, reply tokens, rounds per game


def teacher_estimate(games, rounds=TEACHER_ROUNDS, max_tokens=4096, cap_rounds=25):
    """-> (expected usd, worst usd) for ONE teacher seat in `games` games. Prices from crater15.selfplay (PM_IN, PM_OUT per million tokens). Worst = every game runs to the round cap with every reply cut at max_tokens."""
    from crater15 import selfplay as S
    per = lambda r, tout: r * (TEACHER_TIN * S.PM_IN + tout * S.PM_OUT) / 1e6
    return games * per(rounds, TEACHER_TOUT), games * per(cap_rounds, max_tokens)


class Teacher(Adapter):
    """Mistral Small 4 through the existing crater15.selfplay.Caller (chat endpoint, reasoning off, hard USD cap). BUILD ONLY: constructing it makes no call; the key is read from secret manager only at the first real call.
    The harness refuses to create it without --yes-api AND --max-usd. top_p is NOT sendable (selfplay.ALLOWED_KEYS), the API default applies. `caller` can be injected (tests)."""
    kind = "teacher"; needs_prompt = True
    def __init__(self, max_usd, temperature=0.6, max_tokens=4096, log_path=os.devnull, caller=None):
        if not max_usd or max_usd <= 0: raise ValueError("Teacher needs max_usd > 0")
        self.name = "teacher"; self.max_usd, self.temperature, self.max_tokens, self.log_path, self._caller, self._lock = float(max_usd), temperature, max_tokens, log_path, caller, threading.Lock()
    def _get(self):
        with self._lock:
            if self._caller is None:
                from crater15 import selfplay as S
                self._caller = S.Caller("game-score", "P1", self.log_path, S.key(), self.max_usd, tg=True, max_tokens=self.max_tokens, temperature=self.temperature)
            return self._caller
    def reply(self, game, seat, prompt_fn, seed):
        c = self._get(); before = c.spent; r = c.call(prompt_fn(), {"seat": "AB"[seat]})
        if r.get("failed"): return {"text": "", "finish": "error", "tokens_in": 0, "tokens_out": 0, "seconds": 0.0, "usd": 0.0, "error": str(r.get("error"))[:200]}
        return {"text": r["reply"], "finish": r["finish"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "seconds": r["seconds"], "usd": round(c.spent - before, 6)}
    def spent(self): return self._caller.spent if self._caller else 0.0


_CACHE = {}
def make_adapter(spec, cfg=None):
    """spec string -> Adapter (cached per process and spec). cfg: dict with temperature, top_p, max_tokens, yes_api, max_usd, out_dir, fake_caller (tests)."""
    cfg = cfg or {}; key = (spec, os.getpid())
    if key in _CACHE: return _CACHE[key]
    if spec == "bot:idle": a = IdleBot()
    elif spec == "bot:random": a = RandomValidBot()
    elif spec.startswith("bot:"):
        parts = spec.split(":"); pol = parts[1]
        if pol not in ("naive", "robust"): raise ValueError(f"unknown bot {spec!r}")
        a = PolicyBot(pol, float(parts[2]) if len(parts) > 2 else 0.0)
    elif spec.startswith("model:"):
        body = spec[len("model:"):]; opts = body.split(",")[1:]; url, _, name = body.split(",")[0].rpartition("@")
        if not url or not name: raise ValueError(f"model spec needs URL@NAME: {spec!r}")
        if any(o != "wrapper=base" for o in opts): raise ValueError("only wrapper=base is implemented (TODO: chat-template models)")
        a = ModelServer(url, name, cfg.get("temperature", 0.6), cfg.get("top_p", 0.95), cfg.get("max_tokens", 4096), stop=cfg.get("stop"), client=cfg.get("fake_clients", {}).get(spec))
    elif spec == "teacher":
        if not cfg.get("yes_api") or not cfg.get("max_usd"): raise SystemExit("teacher opponent refused: needs --yes-api AND --max-usd (an explicit go from the author for spending)")
        a = Teacher(cfg["max_usd"], cfg.get("temperature", 0.6), cfg.get("max_tokens", 4096), os.path.join(cfg.get("out_dir", "."), "teacher_calls.jsonl") if cfg.get("out_dir") else os.devnull, cfg.get("fake_caller"))
    else: raise ValueError(f"unknown opponent spec {spec!r}")
    _CACHE[key] = a; return a
