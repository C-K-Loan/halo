"""crater_p1.core: the pure-python game logic of the P1 self-play env (no Halo, no torch, no network). Used by halo_env.py (the Halo adapter) and
by the trainer-free collection driver through run_games().

ONE SEAT-EPISODE = one game seen from one seat (slot parity: slot % 2). The seat's own replies come from the caller (Halo's rollout loop, or
policy_fn); the OTHER seat's reply each round comes from an opponent function = the current policy. Both seat-episodes of a map (adjacent slots,
episodes_per_map=2) share the map, but each plays its own game (the opponent samples differ). Only the own seat is trained.
Per round: prompt = crater15.prompt.build_prompt(game, seat, templates/P1.txt) (fresh, no chat history); text sent = prompt + "\\n\\nReply:\\n" (base wrapper;
Halo's chat template adds the separator, so the env sends the bare prompt as ONE user message); parser = crater15.parse.parse_reply(view, text, finish, "compact")
(same as the teacher data); an invalid reply (no box, unparsable, cut by the cap) ENDS the match at once: offender -1.5, opponent +0.5 (par_sim.REWARD_SCALES
"spiral"); win +1, loss -1, draw 0. The seat-episode's reward = Game.end["rewards"]["spiral"][seat]."""
from __future__ import annotations
import os, random, sys, threading
from . import _link
from crater15 import base_wrapper as W, dataset_maps as D, par_sim as P, parse, prompt as Pr, seed_guard as G, seed_ranges as R

TEMPLATE = os.path.join(_link.ROOT, "crater15", "templates", "P1.txt")
CAP_ROUNDS = P.CAP_ROUNDS            # 25
REWARD_SCALE = "spiral"
CUT_REASONS = tuple(parse.CUT) + ("abort",)
SEAT_NAMES = "AB"
ENGINE_LOCK = threading.RLock()      # par_sim.rules() patches module globals (not thread-safe): every engine/prompt/parse call of this package holds it
_TPL: dict = {}


def template():
    if "t" not in _TPL:
        _TPL["t"] = Pr.load_template(TEMPLATE)
    return _TPL["t"]


def grammar() -> str:
    return template()[1].get("grammar", "json")


# ---- self-play map seeding (same function as crater/spiral_env.py selfplay_map, tests assert equality) -------------------------
def game_index(update_index: int, slot: int, max_episodes_per_update: int = 256, episodes_per_map: int = 2) -> int:
    return (int(update_index) * int(max_episodes_per_update) + int(slot)) // int(episodes_per_map)


OPP_LOG_ON = os.environ.get("CRATER_OPP_LOG", "1") != "0"   # record the opponent replies (additive; CRATER_OPP_LOG=0 switches the record off)
OPP_TEXT_MAX = 8000
START_STRIDE = 7        # candidate maps tried per game when valid_starts is on (k = m*7 + j): unique up to 14,285 games per run


def selfplay_map(run_seed: int, update_index: int, slot: int, max_episodes_per_update: int = 256, episodes_per_map: int = 2, *, j: int = 0, stride: int = 1):
    """-> (seed, map type n 1..8, game index m). Uniform random type per game; k distinct for every game; seed in the SELFPLAY range.
    stride=1, j=0 is EXACTLY crater/spiral_env.py's selfplay_map. stride>1: candidate j of game m is k = (m*stride + j + offset) mod BLOCK."""
    if not 0 <= slot < max_episodes_per_update:
        raise ValueError(f"episode_slot {slot} outside 0..{max_episodes_per_update - 1}: raise max_episodes_per_update")
    m = game_index(update_index, slot, max_episodes_per_update, episodes_per_map)
    # (T4 died at step 112 on this check: 14,285 games per run = update_index 112 with 256 reserved slots / 2 per map): with stride > 1 the candidate index k WRAPS modulo BLOCK instead
    # of refusing. Maps of m < BLOCK // stride are EXACTLY as before (resume-safe); beyond it a map repeats only when the random type n also matches (1 in 8), a far-apart repeat of a SELF-PLAY map,
    # no train/eval overlap (the SELFPLAY seed range is unchanged). stride == 1 (spiral_env equality) keeps the hard refusal.
    if stride == 1 and (m + 1) * stride > R.BLOCK:
        raise RuntimeError(f"self-play map range exhausted (update {update_index}, slot {slot}): {R.BLOCK // stride} games per run")
    n = 1 + random.Random(f"selfplay-type-{int(run_seed)}-{m}").randrange(R.N_KINDS)
    k = (m * stride + j + random.Random(f"selfplay-offset-{int(run_seed)}").randrange(R.BLOCK)) % R.BLOCK
    seed = R.selfplay_seed(n, k)
    G.assert_selfplay_seeds_ok([seed])
    return seed, n, m


def new_game(seed: int, n: int, cap: int = CAP_ROUNDS):
    """par_sim.Game on the self-play map: state from dataset_maps.make_state(seed, kind of type n) (no global patching of par_sim.new_game)."""
    with ENGINE_LOCK:
        g = P.Game.__new__(P.Game)
        g.s = D.make_state(seed, D.KIND_IDS[f"T{n}"], cap)
        g.seed, g.cap, g.rounds, g.end = seed, cap, [], None
        return g


def resolve_map(run_seed, update_index, slot, max_episodes_per_update=256, episodes_per_map=2, cap=CAP_ROUNDS, valid_starts=True) -> dict:
    """The game of this slot. valid_starts: the first of START_STRIDE candidate maps whose start passes dataset_maps.check_start (the rule every teacher map met: no water/edge/
    min distance/mine near/instant death; 37 percent of the plain self-play seeds fail it, MEASURED); none valid -> the last candidate, start_ok False. Off = spiral_env seeding exactly.
    -> {"seed","n","m","j","start_ok","game"}."""
    if not valid_starts:
        seed, n, m = selfplay_map(run_seed, update_index, slot, max_episodes_per_update, episodes_per_map)
        return {"seed": seed, "n": n, "m": m, "j": 0, "start_ok": None, "game": new_game(seed, n, cap)}
    for j in range(START_STRIDE):
        seed, n, m = selfplay_map(run_seed, update_index, slot, max_episodes_per_update, episodes_per_map, j=j, stride=START_STRIDE)
        game = new_game(seed, n, cap)
        with ENGINE_LOCK:
            ok = not D.check_start(game.s)
        if ok:
            break
    return {"seed": seed, "n": n, "m": m, "j": j, "start_ok": ok, "game": game}


def is_cut(finish) -> bool:
    return finish in CUT_REASONS


def wrapped(prompt_text: str) -> str:
    """The text a plain-completion client sends: prompt + SEP (crater15.base_wrapper)."""
    return W.build_prompt_text(prompt_text)


class SeatEpisode:
    """One game seen from `seat`. Pure state machine; all engine access under ENGINE_LOCK."""

    def __init__(self, run_seed: int, update_index: int, slot: int, *, cap: int = CAP_ROUNDS, max_episodes_per_update: int = 256, episodes_per_map: int = 2, valid_starts: bool = True):
        self.update_index, self.slot, self.cap = int(update_index), int(slot), int(cap)
        mp = resolve_map(run_seed, update_index, slot, max_episodes_per_update, episodes_per_map, cap, valid_starts)
        self.seed, self.map_type, self.m, self.cand, self.start_ok, self.game = mp["seed"], mp["n"], mp["m"], mp["j"], mp["start_ok"], mp["game"]
        self.seat = self.slot % 2
        self.game_id = f"u{self.update_index}m{self.m}s{self.seat}"
        self.done, self.reward, self.outcome = False, None, None
        self.opp_log = []        # (the author: log BOTH players): one entry per opponent reply (round, text, finish, validity). Pure side record: never read by the game flow, rewards or samples.
        self.stats = {"rounds": 0, "own_valid": 0, "own_cut": 0, "own_out_chars": 0, "opp_calls": 0, "opp_valid": 0, "opp_cut": 0,
                      "end_kind": None, "invalid_side": None, "own_invalid_reason": None, "opp_invalid_reason": None, "dealt": 0, "taken": 0,
                      # (log audit): direct-blast shot accounting (core._shot_stats)
                      "own_shots": 0, "own_offmap": 0, "own_nodmg": 0, "own_hits": 0, "own_direct": 0, "self_dmg": 0, "self_dmg_shots": 0}

    # prompts (the state at the start of the coming round)
    def prompt(self, seat: int) -> str:
        with ENGINE_LOCK:
            return Pr.build_prompt(self.game, seat, template())[0]

    def own_prompt(self) -> str:
        return self.prompt(self.seat)

    def opp_prompt(self) -> str:
        return self.prompt(1 - self.seat)

    def _parse(self, seat: int, text, finish):
        with ENGINE_LOCK:
            return parse.parse_reply(P.view(self.game.s, seat), text, finish, grammar())

    def _finish(self, own_invalid: bool, opp_invalid: bool) -> float:
        """The game is over: the own seat's payoff = Game.end["rewards"]["spiral"][seat], UNCHANGED (win +1, draw 0, loss -1, invalid -1.5 / opponent +0.5, both invalid -1.5)."""
        end, s, seat = self.game.end, self.stats, self.seat
        self.done = True
        self.reward = float(end["rewards"][REWARD_SCALE][seat])
        w = end.get("winner")
        self.outcome = 0.5 if w is None else 1.0 if w == seat else 0.0
        s["end_kind"] = end["kind"]
        s["invalid_side"] = None if end["kind"] not in ("invalid", "double_invalid") else "both" if end["kind"] == "double_invalid" else ("own" if own_invalid else "opp")
        return self.reward

    def _shot_stats(self, rec, seat: int) -> None:
        """ per-step shot accounting from the round record. DIRECT blast only (same formula as crater15/aim_replay.direct_damage, applied to BOTH worms; chain
        reactions, falls and mines are not attributed): own_shots, own_hits (direct damage to the enemy > 0), own_direct (summed), self_dmg (direct blast of the OWN shot
        on the own worm), self_dmg_shots (shots that hurt the shooter). Never raises: a log counter must not break a game."""
        try:
            from crater15 import aim_replay as AR
            s = self.stats
            for st in (rec or {}).get("steps", []):
                sh = (st.get("shots") or [None, None])[seat]
                if not (sh and sh.get("fired")): continue
                ix, iy, how = sh["impact"]; s["own_shots"] += 1
                if how == "out" or (sh["weapon"] == "grenade" and how == "fuse" and st["heights_mid"][min(max(int(ix), 0), len(st["heights_mid"]) - 1)] == 0):
                    s["own_offmap"] += 1; continue                                        # left the map; a grenade ending over water (no blast) counts the same
                if how not in ("ground", "worm", "fuse", "collision"): continue
                sp = AR.BLASTS[sh["weapon"]]; h = st["heights_mid"]; am = st["after_move"]
                def hit(w):
                    if am["hp"][w] <= 0: return 0
                    x = am["x"][w]; d = ((x + 0.5 - ix) ** 2 + (h[x] + 1.0 - iy) ** 2) ** 0.5
                    return max(1, round(sp["damage"] * (1.0 - d / sp["radius"]))) if d < sp["radius"] else 0
                d_opp, d_own = hit(1 - seat), hit(seat)
                s["own_hits"] += d_opp > 0; s["own_direct"] += d_opp
                if d_own > 0: s["self_dmg"] += d_own; s["self_dmg_shots"] += 1
                if d_opp == 0 and d_own == 0: s["own_nodmg"] += 1                       # on the map, direct blast hurt nobody
        except Exception as e:
            self.stats["shot_stats_error"] = f"{type(e).__name__}: {e}"[:120]     # visible in p1_games.jsonl instead of silent zeros

    def own_ok(self, own_text, own_finish) -> bool:
        """Would this own reply be valid (so the opponent's reply is needed)? Pure; does not change the game."""
        return self._parse(self.seat, own_text, own_finish)["invalid"] is None

    def advance(self, own_text, own_finish, opp_text=None, opp_finish=None) -> dict:
        """Play one round. opp_* may be None only when the own reply is invalid (the match ends on it; the opponent is never asked).
        -> {"done", "reward" (own seat, only when done), "own_valid", "own_invalid", "opp_valid", "opp_invalid", "own_cut", "opp_cut"}."""
        if self.done:
            raise RuntimeError("advance() on a finished episode")
        s, seat = self.stats, self.seat
        own = self._parse(seat, own_text, own_finish)
        s["own_out_chars"] += len(own_text or "")
        s["own_cut"] += is_cut(own_finish)
        s["own_valid"] += own["invalid"] is None
        asked = own["invalid"] is None
        if asked:
            if opp_text is None and opp_finish is None:
                raise ValueError("a valid own reply needs the opponent's reply (opp_text/opp_finish) to resolve the round")
            opp = self._parse(1 - seat, opp_text, opp_finish)
            s["opp_calls"] += 1; s["opp_cut"] += is_cut(opp_finish); s["opp_valid"] += opp["invalid"] is None
            if OPP_LOG_ON:
                try: self.opp_log.append({"round": s["rounds"] + 1, "reply": (opp_text or "")[:OPP_TEXT_MAX], "chars": len(opp_text or ""), "finish": opp_finish, "valid": opp["invalid"] is None, "invalid": opp["invalid"]})
                except Exception: pass
        else:                                                  # own invalid: the match ends, offender -1.5, opponent +0.5; the opponent is never asked
            opp = {"action": {"weapon": "bazooka", "angle": 90, "power": 1, "order": ["shot"]}, "invalid": None, "note": "", "box": None}   # placeholder, never resolved
        parsed = [None, None]
        parsed[seat], parsed[1 - seat] = own, opp
        hp0 = [w.hp for w in self.game.s.worms]
        with ENGINE_LOCK:
            rec = self.game.step(parsed)
            hp1 = [w.hp for w in self.game.s.worms]
        self._shot_stats(rec, seat)
        s["rounds"] += 1                                       # rounds asked of the own seat (an invalid-ended round counts, it is a move)
        s["dealt"] += max(0, hp0[1 - seat] - hp1[1 - seat]); s["taken"] += max(0, hp0[seat] - hp1[seat])
        out = {"done": self.game.end is not None, "own_valid": own["invalid"] is None, "own_invalid": own["invalid"], "opp_valid": None if asked is False else opp["invalid"] is None,
               "opp_invalid": opp["invalid"], "own_cut": is_cut(own_finish), "opp_cut": is_cut(opp_finish), "reward": None}
        if own["invalid"] is not None: s["own_invalid_reason"] = own["invalid"]
        if out["opp_invalid"]: s["opp_invalid_reason"] = out["opp_invalid"]
        if out["done"]:
            out["reward"] = self._finish(own["invalid"] is not None, opp["invalid"] is not None and asked)
        return out


def play_episode(policy_fn, run_seed: int, update_index: int, slot: int, *, cap: int = CAP_ROUNDS, max_episodes_per_update: int = 256,
                 episodes_per_map: int = 2, valid_starts: bool = True) -> dict:
    """The whole seat-episode with a plain python policy: policy_fn(wrapped_prompt_text, meta) -> (reply_text, finish_reason). Both the own seat and the opponent
    use it (the current model on both seats). The driver for the collection smoke and the CPU tests; same SeatEpisode as the Halo env."""
    ep = SeatEpisode(run_seed, update_index, slot, cap=cap, max_episodes_per_update=max_episodes_per_update, episodes_per_map=episodes_per_map, valid_starts=valid_starts)
    moves = []
    while not ep.done:
        rnd = len(ep.game.rounds) + 1
        meta = {"seed": ep.seed, "map_type": ep.map_type, "round": rnd, "slot": slot, "update_index": update_index, "game_id": ep.game_id}
        own_p = ep.own_prompt()
        own_t, own_f = policy_fn(wrapped(own_p), {**meta, "who": "own", "seat": ep.seat})
        mv = {"round": rnd, "seat": ep.seat, "prompt": own_p, "reply": own_t, "finish": own_f}
        opp_t = opp_f = None
        if ep.own_ok(own_t, own_f):
            opp_t, opp_f = policy_fn(wrapped(ep.opp_prompt()), {**meta, "who": "opp", "seat": 1 - ep.seat})
        r = ep.advance(own_t, own_f, opp_t, opp_f)
        mv.update(valid=r["own_valid"], invalid_reason=r["own_invalid"], opp_valid=r["opp_valid"], opp_reply=opp_t, opp_finish=opp_f)
        moves.append(mv)
    return {"slot": slot, "seat": ep.seat, "seed": ep.seed, "map_type": f"T{ep.map_type}", "game_index": ep.m, "start_ok": ep.start_ok, "candidate": ep.cand, "game_id": ep.game_id, "update_index": update_index,
            "run_seed": run_seed, "reward": ep.reward, "outcome": ep.outcome, "end": ep.game.end["kind"], "stats": dict(ep.stats), "moves": moves, "n_moves": len(moves)}


def run_games(policy_fn, n_games: int, update_index: int, run_seed: int, *, first_game: int = 0, concurrency: int = 1, cap: int = CAP_ROUNDS,
              max_episodes_per_update: int = 256, episodes_per_map: int = 2, valid_starts: bool = True) -> list[dict]:
    """n_games games = 2 * n_games seat-episodes (slots 2*first_game .. ), both seats of every map played by the current model (policy_fn) as in the Halo
    env: each seat-episode plays its own game against policy_fn replies. -> the episode dicts in slot order. concurrency > 1: threads (policy_fn must be thread-safe)."""
    if episodes_per_map != 2:
        raise ValueError("run_games plays the two seats of each map: episodes_per_map must be 2")
    slots = list(range(2 * first_game, 2 * (first_game + n_games)))
    run = lambda sl: play_episode(policy_fn, run_seed, update_index, sl, cap=cap, max_episodes_per_update=max_episodes_per_update, episodes_per_map=2, valid_starts=valid_starts)
    if concurrency <= 1:
        return [run(sl) for sl in slots]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(run, slots))
