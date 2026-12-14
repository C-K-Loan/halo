"""Game flow for the Space (no Gradio, no GPU): session dict <-> engine Game, the human's move through the SAME parser as a model answer,
one round = the model's reply (from the same pre-round state, the model never sees the human's move) + resolve. Sessions hold only plain data
(seed, cap, seats, the list of resolved action pairs), so they survive ZeroGPU's process hop; the Game is rebuilt by replay."""
import os, random, sys, time
import maps
from crater15 import par_sim as P, parse, prompt as Pr, base_wrapper as BW, policies as Q

TEMPLATE = os.path.join(maps.ENGINE, "crater15", "templates", "P1.txt")
GRAMMAR = "compact"     # P1.txt: '#% grammar=compact'
KIND_CHOICES = [f"{k} {v}" for k, v in maps.KIND_IDS.items()]


def new_session(kind_id=None, human_seat=0, rng=None, opp="ai"):
    rng = rng or random.Random()
    kind_id = kind_id or f"T{rng.randint(1, 8)}"
    seed = maps.fresh_seed(kind_id, rng)
    return {"seed": seed, "kind": kind_id, "cap": maps.CAP, "human": human_seat, "nonce": rng.randrange(10**6),
            "opp": opp, "acts": [], "model_texts": [], "model_meta": [], "end": None, "msg": ""}


def replay(sess):
    g = maps.new_game(sess["seed"], sess["cap"])
    for a in sess["acts"]: g.step([{"action": x, "invalid": None} for x in a])
    return g


def human_move_text(walk, jump, weapon, angle, power, fuse, shoot_first):
    parts = []
    if walk: parts.append(f"walk={int(walk)}")
    if jump in ("left", "right"): parts.append(f"jump={jump}")
    shot = f"{weapon} angle={int(angle)} power={int(power)}" + (f" fuse={int(fuse)}" if weapon == "grenade" else "")
    return " ".join([shot] + parts if shoot_first else parts + [shot])


def parse_human(game, seat, text):
    """-> (action, None) or (None, reason). Same parser (grammar compact) as the model's boxed answer."""
    p = parse.parse_reply(P.view(game.s, seat), "\\boxed{" + text + "}", None, GRAMMAR)
    return p["action"], p["invalid"]


def prompt_for(game, seat):
    text, _ = Pr.build_prompt(game, seat, TEMPLATE)
    return BW.build_prompt_text(text)


def model_seed(sess, game, seat): return (sess["seed"] * 1000 + 2 * P.round_of(game.s) + seat + sess["nonce"]) % 2**31


SKIP = {"weapon": "bazooka", "angle": 0, "power": 1, "order": ["walk"], "move": 0}     # Friendly mode: no shot, walk 0


BOT_NOISE = 12      # bot:naive:12 of the evals: naive oracle, aim noise sd 12


def bot_text(game, seat, sess):
    """The scripted eval bot (bot:naive:12), deterministic per match/round/seat. -> boxed reply text"""
    import json
    rng = random.Random((sess["seed"] * 1000 + 2 * P.round_of(game.s) + seat + sess["nonce"]) % 2**31)
    a, _ = Q.choose("naive", game.s, seat, BOT_NOISE, rng)
    p = parse.parse_reply(P.view(game.s, seat), "\\boxed{" + json.dumps(a) + "}", None, "json")
    if p["invalid"]:
        a = Q.fallback(game.s, seat); p = parse.parse_reply(P.view(game.s, seat), "\\boxed{" + json.dumps(a) + "}", None, "json")
    return p["action"]


def _bot_desc(a):
    return f"walk {a.get('move') or 0}, weapon {a.get('weapon')}, angle {a.get('angle')}, power {a.get('power')}"


def play_round(sess, model, human_text, friendly=True):
    """One round. Returns (sess, game, error). error = reason if the human's move is invalid (nothing consumed)."""
    game = replay(sess)
    if game.end: return sess, game, "the match is over"
    hs = sess["human"]; ms = 1 - hs
    ha, why = parse_human(game, hs, human_text)
    if why: return sess, game, "invalid move, nothing was played: " + why
    if sess.get("opp", "ai") == "bot":                              # scripted eval bot: instant, no model call, never invalid
        ba = bot_text(game, ms, sess)
        parsed = [None, None]; parsed[hs] = {"action": ha, "invalid": None}; parsed[ms] = {"action": ba, "invalid": None}
        rec = game.step(parsed)
        txt = "bot move: " + _bot_desc(ba)
        sess["model_texts"].append(txt); sess["model_meta"].append({"finish": "bot", "tokens": 0, "seconds": 0.0, "invalid": None, "box": txt, "skipped": None})
        if rec is not None: sess["acts"].append([dict(x) for x in rec["actions"]])
        sess["end"] = game.end
        return sess, game, None
    prompt = prompt_for(game, ms)                                  # model sees the pre-round state only
    t0 = time.time(); r = model.generate(prompt, model_seed(sess, game, ms))
    mp = parse.parse_reply(P.view(game.s, ms), r["text"], r["finish"], GRAMMAR)
    skipped = False
    if friendly and mp["invalid"]: mp = dict(mp, action=dict(SKIP), invalid=None, skipped_reason=mp["invalid"]); skipped = True
    parsed = [None, None]; parsed[hs] = {"action": ha, "invalid": None}; parsed[ms] = {"action": mp["action"], "invalid": mp["invalid"]}
    rec = game.step(parsed)
    sess["model_texts"].append(r["text"]); sess["model_meta"].append({"finish": r["finish"], "tokens": r.get("tokens_out"), "seconds": round(r.get("seconds", time.time() - t0), 1),
                                                                      "invalid": mp["invalid"], "box": mp["box"], "skipped": mp.get("skipped_reason") if skipped else None})
    if rec is not None: sess["acts"].append([dict(x) for x in rec["actions"]])
    sess["end"] = game.end
    return sess, game, None


def outcome_text(sess, game):
    e = game.end
    if e and sess.get("opp") == "bot":
        return outcome_text(dict(sess, opp="ai"), game).replace("The model wins.", "The bot wins.").replace("The model's", "The bot's")
    if not e: return ""
    hs = sess["human"]; w = e.get("winner")
    if e["kind"] in ("invalid", "double_invalid"):
        bad = e["invalid"]
        if bad[1 - hs] and not bad[hs]: return f"**You win.** The model's answer was invalid ({bad[1 - hs]}); an invalid answer ends the match and counts as a loss."
        return "**Match ended: invalid answers.** " + str(bad)
    hp = [x.hp for x in game.s.worms]
    tail = f" (HP you {hp[hs]}, model {hp[1 - hs]})"
    if w is None: return "**Draw**" + tail
    return ("**You win.**" if w == hs else "**The model wins.**") + {"kill": " A worm was destroyed.", "cap": " Round cap reached, more HP wins."}.get(e["kind"], "") + tail


def log_text(sess, game):
    return "\n\n".join(Pr.describe_round(r, sess["human"], sess["cap"]) for r in game.rounds) or "(no rounds yet)"
