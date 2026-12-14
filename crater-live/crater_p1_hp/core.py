"""Pure-python core of crater_p1_hp (see the package docstring for the reward table). No Halo, no torch."""
from __future__ import annotations
from crater_p1 import core as C
from crater15 import par_sim as P

HP = P.HP                       # 100 start hp
SHAPING_SCALE = 0.5
DRAW_PENALTY = -0.5             # equal-hp round cap
DOUBLE_KILL_REWARD = -0.25      # (the author: 'a draw should also be punishment, just as losing, maybe smaller'): both die in the same round = -0.25 each (smaller than the equal-hp round-cap draw -0.5)
OFFMAP_W = 0.2                  # reward -= 0.2 * (share of the learner's shots that left the map)
NODMG_W = 0.1                   # reward -= 0.1 * (share of its shots that stayed on the map and (direct blast) damaged nobody)
SPIRAL = "spiral"


def final_hp(game) -> list:
    return [max(0, int(w.hp)) for w in game.s.worms]


def hp_reward(end: dict, seat: int, hp_final, shots: int = 0, offmap: int = 0, nodmg: int = 0) -> dict:
    """Pure function: -> {"reward", "shaping", "own_hp_lost", "enemy_hp_lost", "terminal"} for the seat from the game.end dict and the final hp of [seat0, seat1]."""
    own_lost, enemy_lost = HP - hp_final[seat], HP - hp_final[1 - seat]
    s = SHAPING_SCALE * (enemy_lost - own_lost) / 100.0
    kind = end["kind"]
    sh = max(0, int(shots)); off_share = (offmap / sh) if sh else 0.0; nod_share = (nodmg / sh) if sh else 0.0
    off_term, nod_term = -OFFMAP_W * off_share, -NODMG_W * nod_share      # shot terms apply on every NON-invalid end; invalid ends keep the terminal only (documented)
    base = float(end["rewards"][SPIRAL][seat])
    if kind == "invalid" and base > 0:                                  # (final): OPPONENT-invalid end: reward = max(0, health term) ONLY (no +0.5 base, no shot terms, no penalties); shares still logged
        h = max(0.0, s)
        return {"reward": float(h), "shaping": float(h), "own_hp_lost": own_lost, "enemy_hp_lost": enemy_lost, "terminal": 0.0, "offmap_term": 0.0, "nodmg_term": 0.0, "offmap_share": off_share, "nodmg_share": nod_share, "shots": sh}
    if kind in ("invalid", "double_invalid"):                           # own-invalid (-1.5) and both-invalid (-1.5): terminal only
        return {"reward": base, "shaping": 0.0, "own_hp_lost": own_lost, "enemy_hp_lost": enemy_lost, "terminal": base, "offmap_term": 0.0, "nodmg_term": 0.0, "offmap_share": off_share, "nodmg_share": nod_share, "shots": sh}
    if kind == "kill":
        r, term = base + s, base
    elif kind == "cap":
        r, term = s, 0.0
    elif kind == "cap_draw":
        r, term = DRAW_PENALTY, DRAW_PENALTY
    elif kind == "double_kill":
        r, term = DOUBLE_KILL_REWARD, DOUBLE_KILL_REWARD
    else:
        raise ValueError(f"unknown end kind {kind!r}")
    r += off_term + nod_term
    return {"reward": float(r), "shaping": float(s), "own_hp_lost": own_lost, "enemy_hp_lost": enemy_lost, "terminal": float(term), "offmap_term": off_term, "nodmg_term": nod_term, "offmap_share": off_share, "nodmg_share": nod_share, "shots": sh}


class HpSeatEpisode(C.SeatEpisode):
    """SeatEpisode whose final reward is the HP-shaped one. Everything else (prompts, parsing, flow, stats) is inherited."""

    def _finish(self, own_invalid: bool, opp_invalid: bool) -> float:
        super()._finish(own_invalid, opp_invalid)           # sets done, outcome, end_kind, invalid_side and the OLD reward
        self.old_reward = self.reward
        st = self.stats; d = hp_reward(self.game.end, self.seat, final_hp(self.game), st.get("own_shots", 0), st.get("own_offmap", 0), st.get("own_nodmg", 0))
        self.reward = d["reward"]
        self.stats.update(hp_own_lost=d["own_hp_lost"], hp_enemy_lost=d["enemy_hp_lost"], hp_shaping=d["shaping"], hp_terminal=d["terminal"], hp_offmap_term=d["offmap_term"], hp_nodmg_term=d["nodmg_term"], offmap_share=d["offmap_share"], nodmg_share=d["nodmg_share"], reward_components={"outcome": d["terminal"], "health": d["shaping"], "offmap": d["offmap_term"], "nodmg": d["nodmg_term"]}, old_reward=self.old_reward, reward_end_kind=self.game.end["kind"])   # the two reward parts (outcome/terminal term, health/shaping term) + ending kind are logged per game (p1_games.jsonl stats)
        return self.reward
