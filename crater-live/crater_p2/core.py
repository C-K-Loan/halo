"""Pure-python core of crater_p2 (see the package docstring for the rules). No Halo, no torch."""
from __future__ import annotations
from crater_p1 import core as C
from . import lockprompt as L, lockguard as G

LOCK_PATH = None                # None = crater_p2/PROMPT_LOCK.txt the ONLY prompt source of this lineage; tests may point it at the stand-in)

CAP_ROUNDS = 15                 # the ONLY round cap of every P2b run (teacher data, SFT, self-play AND eval); all P1 results stay on 25
TRAIN_CAP_ROUNDS = CAP_ROUNDS   # alias kept for readability
INVALID_W = 0.5                 # reward += -0.5 * (invalid replies / all replies of the learner)
THREE_IN_ROW = 3
THREE_OWN_REWARD = -1.5
CAP_DRAW_REWARD = -0.5
DOUBLE_KILL_REWARD = -0.25
SKIP_ACTION = {"move": 0, "order": ["walk"]}     # no weapon, no shot: the worm stands still for the round
def outcome_of(end: dict, seat: int) -> float:
    """Outcome term from a finished game.end of the ENGINE (kill / cap / cap_draw / double_kill)."""
    k = end["kind"]
    if k in ("kill", "cap"): return float(end["rewards"][C.REWARD_SCALE][seat])
    if k == "cap_draw": return CAP_DRAW_REWARD
    if k == "double_kill": return DOUBLE_KILL_REWARD
    raise ValueError(f"unknown end kind {k!r}")


def invalid_penalty(n_invalid: int, n_replies: int) -> float:
    return -INVALID_W * (n_invalid / n_replies) if n_replies else 0.0


class P2SeatEpisode(C.SeatEpisode):
    """SeatEpisode of the P2 lineage: P2b prompt, skip-on-invalid, 3-in-a-row end, simple reward. Everything else (map seeding, parsing, shot stats, opp log) is inherited."""

    def __init__(self, run_seed: int, update_index: int, slot: int, *, cap: int = CAP_ROUNDS, **kw):
        super().__init__(run_seed, update_index, slot, cap=cap, **kw)
        self.own_streak = self.opp_streak = 0
        self.stats.update(prompt_lock_sha256=L.lock_info(LOCK_PATH)["prompt_lock_sha256"], n_replies=0, n_invalid=0, opp_n_invalid=0, invalid_share=0.0, three_in_row=None, cap_end=False, cap_equal=False)

    def prompt(self, seat: int) -> str:
        with C.ENGINE_LOCK:
            text = L.render_prompt(self.game, seat, LOCK_PATH)       # lock file head byte for byte + lockprompt observation; refuses cap != 15
        G.check_prompt(text, LOCK_PATH)                              # sha file, head, sections, forbidden words, per prompt (~1 ms)
        return text

    def own_ok(self, own_text, own_finish) -> bool:
        """The opponent is always needed: an invalid own reply is a skipped round, not the end of the match."""
        return True

    def advance(self, own_text, own_finish, opp_text=None, opp_finish=None) -> dict:
        if self.done:
            raise RuntimeError("advance() on a finished episode")
        if opp_text is None and opp_finish is None:
            raise ValueError("crater_p2 needs the opponent's reply (opp_text/opp_finish) every round")
        s, seat = self.stats, self.seat
        own, opp = self._parse(seat, own_text, own_finish), self._parse(1 - seat, opp_text, opp_finish)
        own_bad, opp_bad = own["invalid"] is not None, opp["invalid"] is not None
        s["own_out_chars"] += len(own_text or ""); s["own_cut"] += C.is_cut(own_finish); s["own_valid"] += not own_bad
        s["opp_calls"] += 1; s["opp_cut"] += C.is_cut(opp_finish); s["opp_valid"] += not opp_bad
        if C.OPP_LOG_ON:
            try: self.opp_log.append({"round": s["rounds"] + 1, "reply": (opp_text or "")[:C.OPP_TEXT_MAX], "chars": len(opp_text or ""), "finish": opp_finish, "valid": not opp_bad, "invalid": opp["invalid"]})
            except Exception: pass
        s["rounds"] += 1; s["n_replies"] += 1; s["n_invalid"] += own_bad; s["opp_n_invalid"] += opp_bad
        s["invalid_share"] = s["n_invalid"] / s["n_replies"]
        self.own_streak = self.own_streak + 1 if own_bad else 0
        self.opp_streak = self.opp_streak + 1 if opp_bad else 0
        if own_bad: s["own_invalid_reason"] = own["invalid"]
        if opp_bad: s["opp_invalid_reason"] = opp["invalid"]
        out = {"done": False, "own_valid": not own_bad, "own_invalid": own["invalid"], "opp_valid": not opp_bad, "opp_invalid": opp["invalid"],
               "own_cut": C.is_cut(own_finish), "opp_cut": C.is_cut(opp_finish), "reward": None, "skipped": own_bad}
        if self.own_streak >= THREE_IN_ROW or self.opp_streak >= THREE_IN_ROW:        # the round is NOT played
            out["done"] = True; out["reward"] = self._finish_three(own_side=self.own_streak >= THREE_IN_ROW)
            return out
        acts = [None, None]
        acts[seat] = {"action": dict(SKIP_ACTION), "invalid": None} if own_bad else own
        acts[1 - seat] = {"action": dict(SKIP_ACTION), "invalid": None} if opp_bad else opp
        hp0 = [w.hp for w in self.game.s.worms]
        with C.ENGINE_LOCK:
            rec = self.game.step(acts)
            hp1 = [w.hp for w in self.game.s.worms]
        self._shot_stats(rec, seat)
        s["dealt"] += max(0, hp0[1 - seat] - hp1[1 - seat]); s["taken"] += max(0, hp0[seat] - hp1[seat])
        if self.game.end is not None:
            out["done"] = True; out["reward"] = self._finish_game()
        return out

    def _record(self, outcome: float, penalty: float, kind: str) -> float:
        s = self.stats
        self.done = True
        self.reward = float(outcome + penalty)
        s["end_kind"] = kind
        s.update(reward_components={"outcome": float(outcome), "invalid_penalty": float(penalty)}, reward_end_kind=kind,
                 cap_end=kind in ("cap", "cap_draw"), cap_equal=kind == "cap_draw")
        return self.reward

    def _finish_game(self) -> float:
        end, s, seat = self.game.end, self.stats, self.seat
        w = end.get("winner"); self.outcome = 0.5 if w is None else 1.0 if w == seat else 0.0
        s["invalid_side"] = None
        return self._record(outcome_of(end, seat), invalid_penalty(s["n_invalid"], s["n_replies"]), end["kind"])

    def _finish_three(self, own_side: bool) -> float:
        s, seat = self.stats, self.seat
        s["three_in_row"] = "own" if own_side else "opp"; s["invalid_side"] = s["three_in_row"]
        if own_side:                                              # learner: terminal -1.5 flat (also when the opponent hit 3 in the same round)
            self.outcome = 0.0
            self.game.end = {"kind": "three_in_row_own", "winner": 1 - seat, "invalid": None, "rewards": {C.REWARD_SCALE: [THREE_OWN_REWARD if i == seat else 0.0 for i in (0, 1)]}}
            return self._record(THREE_OWN_REWARD, 0.0, "three_in_row_own")
        self.outcome = 0.5                                        # opponent failed: no outcome term, learner keeps only its own invalid penalty
        self.game.end = {"kind": "three_in_row_opp", "winner": None, "invalid": None, "rewards": {C.REWARD_SCALE: [0.0, 0.0]}}
        return self._record(0.0, invalid_penalty(s["n_invalid"], s["n_replies"]), "three_in_row_opp")
